"""Z-Image 的 DiT 面前向单测（M-Z1）：格序几何 + 前向 + 家族钩子契约 + 采样链 + 量化装载。

骨架 = `parts/z_image/dit.py`（本机 ComfyUI `comfy/ldm/lumina/model.py` 的逐式转写）。
判据分两档：
  · CPU 档（小骨架，无 `gpu` 标记）：patchify/unpatchify 的通道序、pad 到 32 的 token 格、
    三轴 RoPE 表形状、前向形状/有限/逐位复现、家族 `predict` 的显式失败面、
    `prepare_latent` 的格与 seed 定档、euler 9 步链的逐位定档；
  · GPU 档（`gpu` 标记 + `disk`）：真件三档装载的量化域账（int8 直挂 / bf16 反量化）。
RoPE/格序口径与 `scripts/spike/zimage_dit_profile.py` 一致：token 数来自 **潜变量格 / patch**，
不是像素 / patch（832x1216 -> 104x152 -> 52x76 = 3952 token，pad 到 32 的倍数 = 3968）。
"""
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import neolab.families  # noqa: F401  import 即注册
from neolab.core import registry
from neolab.core import sampler as sp
from neolab.families import z_image as zf
from neolab.core.schema import GenerateRequest
from neolab.errors import EngineError
from neolab.parts.z_image import dit as zdit
from neolab.parts.z_image import keymap as zk

MODELS = registry.MODEL_ROOT          # 模型根派生（不钉死机器盘符位）
INT8 = MODELS / "diffusion_models" / "zimage" / "z_image_turbo_int8_convrot.safetensors"
BF16 = MODELS / "diffusion_models" / "zimage" / "z_image_turbo_bf16.safetensors"


def _tiny(**over):
    """小骨架（cap 宽 2560 与真件同档，家族 `predict` 的宽度执法才有效）。"""
    arch = {"dim": 96, "heads": 2, "kv_heads": 2, "head_dim": 48,
            "ffn_dim": zdit.zimage_ffn_width(96), "layers": 2, "layer_ids": [0, 1],
            "noise_refiners": 1, "context_refiners": 1, "qk_norm": True,
            "cap_feat_dim": zf.COND_WIDTH, "in_channels": zf.LATENT_CHANNELS,
            "out_channels": zf.LATENT_CHANNELS, "embed_in": zf.PACKED_CHANNELS,
            "patch": zf.PATCH, "mod_in": 96, "mod_tokens": zk.ZIMAGE_MOD_TOKENS,
            "time_freq_dim": zk.ZIMAGE_T_EMBED_DIM, "time_hidden": 96, "time_out": 96,
            "axes_dims": [16, 16, 16], "axes_lens": [513, 256, 256],
            "rope_theta": zk.ZIMAGE_ROPE_THETA, "norm_eps": zk.ZIMAGE_NORM_EPS,
            "time_scale": zk.ZIMAGE_TIME_SCALE, "pad_tokens_multiple": zk.ZIMAGE_PAD_MULTIPLE,
            "latent_channels": zf.LATENT_CHANNELS, "spatial_down": zf.SPATIAL_DOWN}
    arch.update(over)
    torch.manual_seed(0)
    model = zdit.ZImageDiT(arch, dtype=torch.float32).eval()
    for p in model.parameters():
        p.data.normal_(0, 0.02)
    return model


def _need(path, label):
    if not path.is_file():
        pytest.skip(f"{label} 不在本机：{path}")
    return path


# ---- 格序几何（patchify / pad / RoPE）：与参照逐式同 ----

def test_patchify_channel_order_is_lumina_not_flux2():
    """通道序 = `(ph*patch + pw)*C + c`（`model.py:706`），不是 Flux2/MOSS 的 `c*p² + …`。"""
    x = torch.zeros(1, 4, 2, 2)
    for ph in range(2):
        for pw in range(2):
            for c in range(4):
                x[0, c, ph, pw] = (ph * 2 + pw) * 4 + c
    tok = zdit.patchify(x, patch=2)
    assert tuple(tok.shape) == (1, 1, 16)
    assert tok[0, 0].tolist() == [float(i) for i in range(16)]
    assert tuple(zdit.patchify(torch.randn(1, 16, 4, 6), 2).shape) == (1, 6, 64)


def test_patchify_unpatchify_roundtrip_is_bit_exact():
    x = torch.randn(1, 16, 4, 6)
    tok = zdit.patchify(x, 2)
    assert torch.equal(zdit.unpatchify(tok, 4, 6, 2, 16), x)
    with pytest.raises(EngineError) as exc:
        zdit.unpatchify(tok[:, :5], 4, 6, 2, 16)
    assert exc.value.code == "latent_grid_indivisible"
    with pytest.raises(EngineError) as exc:
        zdit.unpatchify(tok[:, :, :32], 4, 6, 2, 16)
    assert exc.value.code == "latent_channels_mismatch"


def test_pad_to_patch_size_is_circular():
    out = zdit.pad_to_patch_size(torch.randn(1, 16, 3, 5), (2, 2))
    assert tuple(out.shape) == (1, 16, 4, 6)
    assert zdit.pad_to_patch_size(torch.randn(1, 16, 4, 6), (2, 2)).shape == (1, 16, 4, 6)


def test_pad_tokens_rounds_up_to_multiple_of_32():
    feats = torch.randn(1, 7, 8)
    pad_token = torch.full((1, 8), 3.0)
    padded, extra = zdit.pad_tokens(feats, pad_token, 32)
    assert extra == 25 and tuple(padded.shape) == (1, 32, 8)
    assert torch.equal(padded[0, 7:], pad_token.expand(25, 8))
    same, extra0 = zdit.pad_tokens(torch.randn(1, 32, 8), pad_token, 32)
    assert extra0 == 0 and tuple(same.shape) == (1, 32, 8)


def test_real_token_grid_is_latent_over_patch():
    """832x1216 -> latent 104x152 -> 52x76 = 3952 token -> pad 到 32 倍数 = 3968。"""
    lh, lw = zf.ZIMAGE.latent.grid(832, 1216)
    assert (lh, lw) == (104, 152)
    assert zf.ZIMAGE.latent.tokens(832, 1216) == 52 * 76 == 3952
    assert (-3952) % zk.ZIMAGE_PAD_MULTIPLE == 16
    assert 3952 + 16 == 3968


def test_pos_ids_and_rope_table_shapes():
    ids = zdit.pos_ids_x(897, 52, 76, 1, torch.device("cpu"))
    assert tuple(ids.shape) == (1, 52 * 76, 3) == (1, 3952, 3)
    assert (ids[:, :, 0] == 897.0).all()                      # 轴0 = cap_len + 1（不居中）
    assert ids[0, 0, 1:].tolist() == [0.0, 0.0] and ids[0, 76, 1:].tolist() == [1.0, 0.0]
    emb = zdit.EmbedND(zk.ZIMAGE_HEAD_DIM, zk.ZIMAGE_ROPE_THETA, list(zk.ZIMAGE_AXES_DIMS))
    pe = emb(ids[:1, :8])
    assert tuple(pe.shape) == (1, 1, 8, zk.ZIMAGE_HEAD_DIM // 2, 2, 2)
    assert pe.dtype == torch.float32 and bool(torch.isfinite(pe).all())


def test_apply_rope1_is_neighbour_pairs():
    """相邻对旋转（`flux/math.py:33` 的 `reshape(...,-1,1,2)`）：与 MOSS 的跨半对不是同一条。"""
    x = torch.randn(1, 2, 4, zk.ZIMAGE_HEAD_DIM)
    cis = torch.eye(2).reshape(1, 1, 1, 1, 2, 2).expand(1, 1, 4, zk.ZIMAGE_HEAD_DIM // 2, 2, 2)
    assert torch.allclose(zdit.apply_rope1(x, cis), x, atol=1e-6)


# ---- 前向（小骨架，CPU）：形状链 / 批式 / 逐位复现 / 无 pad 档 ----

def test_forward_shape_batch_and_determinism():
    model = _tiny()
    x = torch.randn(1, zf.LATENT_CHANNELS, 4, 6)
    ctx = torch.randn(1, 5, zf.COND_WIDTH)
    with torch.no_grad():
        out = model(x, torch.tensor([1.0]), ctx)
        again = model(x, torch.tensor([1.0]), ctx)
        b2 = model(torch.cat([x, x]), torch.tensor([1.0, 0.5]), torch.cat([ctx, ctx]))
    assert tuple(out.shape) == tuple(x.shape)
    assert bool(torch.isfinite(out).all())
    assert torch.equal(out, again)                                   # 同输入逐位同
    assert tuple(b2.shape) == (2, zf.LATENT_CHANNELS, 4, 6)
    assert bool(torch.isfinite(b2).all())
    assert torch.allclose(b2[0], out, atol=1e-5)                      # 批式不扰单条


def test_forward_no_pad_variant_runs():
    """`pad_tokens_multiple=None` 档（Lumina2 同骨架）也要跑通：pad 位不是前向前提。"""
    model = _tiny(pad_tokens_multiple=None)
    x = torch.randn(1, zf.LATENT_CHANNELS, 4, 6)
    with torch.no_grad():
        out = model(x, torch.tensor([1.0]), torch.randn(1, 7, zf.COND_WIDTH))
    assert tuple(out.shape) == tuple(x.shape) and bool(torch.isfinite(out).all())


def test_forward_rejects_axes_head_dim_mismatch():
    with pytest.raises(EngineError) as exc:
        zdit.ZImageDiT(dict(_tiny_arch_for_assert()), dtype=torch.float32)
    assert exc.value.code == "weights_unsupported"


def _tiny_arch_for_assert():
    arch = {"dim": 96, "heads": 2, "kv_heads": 2, "head_dim": 48,
            "ffn_dim": zdit.zimage_ffn_width(96), "layers": 1, "layer_ids": [0],
            "noise_refiners": 1, "context_refiners": 1, "qk_norm": True,
            "cap_feat_dim": zf.COND_WIDTH, "in_channels": 16, "out_channels": 16,
            "embed_in": 64, "patch": 2, "mod_in": 96, "mod_tokens": 4,
            "time_freq_dim": 256, "time_hidden": 96, "time_out": 96,
            "axes_dims": [16, 16, 8], "axes_lens": [513, 256, 256],
            "rope_theta": 256.0, "norm_eps": 1e-5, "time_scale": 1000.0,
            "pad_tokens_multiple": 32, "latent_channels": 16, "spatial_down": 8}
    return arch


# ---- 家族钩子契约：`predict` / `prepare_latent` / 未接面显式失败 ----

def test_family_predict_hook_runs_on_tiny_model():
    model = _tiny()
    x = torch.randn(1, zf.LATENT_CHANNELS, 4, 6)
    cond = {"context": torch.zeros(1, 4, zf.COND_WIDTH)}
    out = zf.predict({"dit": model}, x, 1.0, cond, None, "cpu", torch.float32)
    assert tuple(out.shape) == tuple(x.shape) and bool(torch.isfinite(out).all())
    out_b = zf.predict({"dit": model}, torch.cat([x, x]), 1.0, cond, None, "cpu",
                       torch.float32)
    assert tuple(out_b.shape) == (2, zf.LATENT_CHANNELS, 4, 6)
    # 批式腿的条件段按批重复（参照的 CFG 双批口径），逐条与单批腿同值
    assert torch.allclose(out_b[0], out, atol=1e-5)
    with pytest.raises(EngineError) as exc:                      # 批不成整数倍 = 显式失败
        zf.predict({"dit": model}, torch.cat([x, x, x]), 1.0,
                   {"context": torch.zeros(2, 4, zf.COND_WIDTH)}, None, "cpu", torch.float32)
    assert exc.value.code == "cond_batch_mismatch"



def test_family_predict_hook_failure_faces():
    model = _tiny()
    x = torch.randn(1, zf.LATENT_CHANNELS, 4, 6)
    cond = {"context": torch.zeros(1, 4, zf.COND_WIDTH)}
    with pytest.raises(EngineError) as exc:                                  # 缺 DiT 句柄
        zf.predict({}, x, 1.0, cond, None, "cpu", torch.float32)
    assert exc.value.code == "model_required"
    with pytest.raises(EngineError) as exc:                                  # TE 未接 -> 无 context
        zf.predict({"dit": model}, x, 1.0, {}, None, "cpu", torch.float32)
    assert exc.value.code == "component_not_ready"
    with pytest.raises(EngineError) as exc:                                  # CFG 双支未取证
        zf.predict({"dit": model}, x, 1.0,
                   dict(cond, neg_context=torch.zeros(1, 4, zf.COND_WIDTH)),
                   None, "cpu", torch.float32)
    assert exc.value.code == "component_not_ready"
    with pytest.raises(EngineError) as exc:                                  # 条件宽对不上骨架
        zf.predict({"dit": model}, x, 1.0,
                   {"context": torch.zeros(1, 4, zf.COND_WIDTH - 16)},
                   None, "cpu", torch.float32)
    assert exc.value.code == "cond_width_mismatch"


def test_family_prepare_latent_grid_and_seed():
    req = SimpleNamespace(height=832, width=1216, seed=7)
    x = zf.prepare_latent({}, req, {}, "cpu", torch.float32)
    assert tuple(x.shape) == (1, zf.LATENT_CHANNELS, 104, 152)
    assert torch.equal(x, zf.prepare_latent({}, req, {}, "cpu", torch.float32))
    other = zf.prepare_latent({}, SimpleNamespace(height=832, width=1216, seed=8), {},
                              "cpu", torch.float32)
    assert not torch.equal(x, other)
    assert zf.prepare_latent({}, req, {}, "cpu", torch.bfloat16).dtype == torch.bfloat16


def test_euler_chain_is_bitwise_and_finite():
    """9 步 / shift 3.0 / CFG=1.0 的出厂档在采样器上跑通（sigma 表 + 逐位定档）。"""
    model = _tiny()
    sigmas = zf.SAMPLING.sigmas(zf.DEFAULT_STEPS, 24, zf.SHIFT)
    assert len(sigmas) == zf.DEFAULT_STEPS + 1
    assert sigmas[0] == 1.0 and sigmas[-1] == 0.0
    assert all(a > b for a, b in itertools.pairwise(sigmas))
    assert sigmas == sp.simple_sigmas(zf.DEFAULT_STEPS, zf.SHIFT)
    x = zf.prepare_latent({}, SimpleNamespace(height=64, width=96, seed=3), {},
                          "cpu", torch.float32)
    cond = {"context": torch.zeros(1, 4, zf.COND_WIDTH)}
    fn = lambda xx, sg: zf.predict({"dit": model}, xx, sg, cond, None, "cpu",
                                   torch.float32)
    res = sp.sample(fn, x, sigmas, "euler", check_determinism=True)
    assert tuple(res["x"].shape) == tuple(x.shape)
    assert bool(torch.isfinite(res["x"]).all())
    assert res["first_step_bitwise"] is True


# ---- 装载契约（CPU）：量化档 / 角色面 / 未接面显式失败 ----

@pytest.mark.heavy
def test_load_assets_quant_stage_gate():
    """请求档不在家族 `quant_formats` 里 = 显式 `quant_unsupported`（装载器不嗅探文件名）。"""
    for bad in ("nvfp4", "int4", "mxfp4", "fp16", "gguf_q8"):
        with pytest.raises(EngineError) as exc:
            zf.load_assets({"dit": str(INT8)}, device="cpu", dtype=torch.float32,
                           options={"quant": bad}, roles=("dit",))
        assert exc.value.code == "quant_unsupported", bad
    assert set(zf.QUANT_STAGES) == {"int8", "fp8", "bf16"}
    assert set(zf.ZIMAGE.quant_formats) == set(zf.QUANT_STAGES)
    assert "nvfp4" not in zf.ZIMAGE.quant_formats


@pytest.mark.heavy
def test_load_assets_requires_dit_path():
    with pytest.raises(EngineError) as exc:
        zf.load_assets({}, device="cpu", dtype=torch.float32, roles=("dit",))
    assert exc.value.code == "model_required"


@pytest.mark.heavy
def test_te_and_vae_roles_are_wired_and_paths_required():
    """M-Z2：`te`/`vae` 角色已接线（不再是 `component_not_ready`），缺路径显式 `model_required`。

    "不静默"的口径不变，只是失败点从"阶段未接"变成"角色缺件/件不存在"：
    角色集里没有句柄 = `model_required`；给的路径读不到 = `te_not_found` / `vae_not_found`。
    """
    # 【M-Z2】LoRA 注入位已开 -> 主未接面点名前进到增强相（refiner / 图生图 / 高清 / 补画）
    assert zf.NOT_READY_STAGE == "refiner_faces"
    assert "lora_injection_not_wired" not in zf.NOT_READY_BLOCKERS
    for role, missing_code in (("te", "model_required"), ("vae", "model_required")):
        with pytest.raises(EngineError) as exc:
            zf.load_assets({"dit": str(INT8)}, device="cpu", dtype=torch.float32,
                           roles=(role,))
        assert exc.value.code == missing_code, role
    paths = {"dit": str(INT8), "te": "F:/models/text_encoders/none.safetensors",
             "vae": "F:/models/vae/none.safetensors"}
    for role, code in (("te", "te_not_found"), ("vae", "vae_not_found")):
        with pytest.raises(EngineError) as exc:
            zf.load_assets(paths, device="cpu", dtype=torch.float32, roles=(role,))
        assert exc.value.code == code, role


def test_condition_and_decode_are_wired_not_not_ready():
    """出图钩子已接：缺句柄是 `model_required`（带 blockers 明细的 `component_not_ready` 已退场）。"""
    cases = ((zf.condition, ({}, SimpleNamespace(prompt="p"), "cpu", torch.float32)),
             (zf.decode, ({}, torch.zeros(1, 16, 4, 4),
                          SimpleNamespace(height=64, width=64), "cpu", torch.float32)))
    for fn, args in cases:
        with pytest.raises(EngineError) as exc:
            fn(*args)
        assert exc.value.code == "model_required", fn.__name__
        assert not hasattr(exc.value, "details") or "blockers" not in (exc.value.details or {})


@pytest.mark.disk
def test_default_dit_is_bf16_and_int8_request_is_forced_to_name_file():
    """家族默认 = bf16 件：请求 `quant="int8"` 不给文件 = 显式 `quant_file_mismatch`（不静默换档）。"""
    # 缺 int8 件时 resolve_model 先撞 model_not_found，判不到档位执法 —— 跳过，不假装件在。
    _need(INT8, "Z-Image int8 DiT")
    spec = zf.ZIMAGE
    ok = registry.resolve_models(GenerateRequest(prompt="p", family="z_image", quant="bf16",
                                                 height=64, width=64), spec)
    assert Path(ok["dit"]).name == Path(zf.DIT_DEFAULT).name
    assert Path(ok["dit"]).is_file()
    with pytest.raises(EngineError) as exc:
        registry.resolve_models(GenerateRequest(prompt="p", family="z_image", quant="int8",
                                                height=64, width=64), spec)
    assert exc.value.code == "quant_file_mismatch"
    named = registry.resolve_models(GenerateRequest(prompt="p", family="z_image", quant="int8",
                                                    height=64, width=64,
                                                    models={"dit": "zimage/" + INT8.name}),
                                    spec)
    assert Path(named["dit"]).name == INT8.name
    assert registry.quant_form_of(named["dit"]) in zf.ROLES[0].quant_ok


# ---- 装载验真（GPU + 真件）：量化域直挂 / bf16 反量化 / 三档前向有限 ----

@pytest.mark.gpu
@pytest.mark.disk
@pytest.mark.parametrize("quant,path,form", [
    ("int8", INT8, "int8_convrot"),
    ("fp8", MODELS / "diffusion_models" / "zimage" / "NS" / "ZIT-NSW_Photorealistic_90_fp8.safetensors", "fp8"),
    ("bf16", BF16, "plain"),
], ids=["int8", "fp8", "bf16"])
def test_real_dit_load_forward_and_resident(quant, path, form):
    if not torch.cuda.is_available():
        pytest.skip("无 CUDA 设备")
    path = _need(path, f"Z-Image {quant} DiT")
    model, arch, stats = zdit.load_z_image_dit(path, device="cuda", dtype=torch.bfloat16,
                                               quant=quant)
    assert stats["form"] == form, stats["form"]
    assert arch["layers"] == zk.ZIMAGE_LAYERS_MEASURED and arch["dim"] == zk.ZIMAGE_DIM
    assert stats["unmapped"] == [] and stats["zero_filled"] == []
    assert stats["weight_keys"] > 400 and stats["filled"] == stats["weight_keys"]
    assert stats["file_bytes"] == path.stat().st_size
    assert stats["resident_bytes"] > 0
    if quant == "bf16":
        assert stats["quantized"] == 0 and stats["plain"] > 400
    else:
        assert stats["quantized"] > 100 and stats["plain"] > 0
    x = torch.randn(1, zf.LATENT_CHANNELS, 8, 12, device="cuda", dtype=torch.bfloat16)
    ctx = torch.zeros(1, 4, zf.COND_WIDTH, device="cuda", dtype=torch.bfloat16)
    out = zf.predict({"dit": model}, x, 1.0, {"context": ctx}, None, "cuda", torch.bfloat16)
    assert tuple(out.shape) == tuple(x.shape) and bool(torch.isfinite(out).all())
    del model, x, ctx, out
    torch.cuda.empty_cache()





def test_timestep_embedding_is_plain_sinusoid():
    emb = zdit.timestep_embedding(torch.tensor([0.0, 1.0]))
    assert tuple(emb.shape) == (2, zk.ZIMAGE_T_EMBED_DIM)
    assert torch.isfinite(emb).all()
    assert not torch.allclose(emb[0], emb[1])


# ---------------- 刀1/刀3：家族侧的 DiT<->AE pairing 与角色声明 ----------------

def test_dit_ae_pairing_constants():
    """DiT 与 Flux.1 AE 的对接常数必须同源（latent 16 通道、空间 8 倍、对齐 16）。"""
    from neolab.parts.z_image import vae as zvae

    assert zf.LATENT_CHANNELS == zvae.FLUX1_AE_LATENT == 16
    assert zf.SPATIAL_DOWN == zvae.FLUX1_AE_SPATIAL_DOWN == 8
    assert zf.LATENT_ALIGN == zf.SPATIAL_DOWN * zf.PATCH  # AE /8 x patch 2 = 16
    assert zf.PACKED_CHANNELS == zf.LATENT_CHANNELS * zf.PATCH * zf.PATCH == 64
    assert zf.COND_WIDTH == 2560  # cap_feat_dim == Qwen3-4B hidden 宽


def test_family_declaration_lists_all_three_roles():
    roles = {r.role: r for r in zf.ROLES}
    assert set(roles) == {"dit", "te", "vae", "lora"}
    # 出图路径三件必填，LoRA 可选（探测可见、注入未接）
    assert roles["dit"].required and roles["te"].required and roles["vae"].required
    assert not roles["lora"].required
    # 默认件 = 本机验真的三发真件（registry 按 ROLE_DIRS 解析成绝对路径）
    assert roles["dit"].default == zf.DIT_DEFAULT
    assert roles["te"].default == zf.TE_DEFAULT
    assert roles["vae"].default == zf.VAE_DEFAULT
    # 分阶段装载：条件只 TE、采样只 DiT、解码只 AE
    assert zf.ZIMAGE.condition_roles == ("te",)
    assert zf.ZIMAGE.sampling_roles == ("dit",)
    assert zf.ZIMAGE.decode_roles == ("vae",)
    assert zf.ZIMAGE.te_unload_after_condition and zf.ZIMAGE.unload_dit_before_decode
    assert zf.ZIMAGE.release_role_after_condition == "te"
    assert zf.ZIMAGE.release_role_before_decode == "dit"


# ---------------- 刀5：sigma 表逐位 parity（参照源可考的部分） ----------------

def _ref_flow_sigma_table(steps, shift, timesteps=1000, multiplier=1.0):
    """参照源口径：`comfy/model_sampling.py` 的 `ModelSamplingDiscreteFlow.set_parameters`。

    1000 项表 = `time_snr_shift(shift, (arange(1, 1001)/1000) * multiplier)`
    （`model_sampling.py:298-302`；`time_snr_shift(alpha, t) = alpha*t/(1+(alpha-1)*t)`，同文件 :280-282）。
    Z-Image 的 shift=3.0、multiplier=1.0 出自 `supported_models.py:ZImage.sampling_settings`。
    `BasicScheduler("simple")` 再从这张表按 `int(x*ss)` 取档、末端补 0。
    """
    ts = (torch.arange(1, timesteps + 1, dtype=torch.float64) / timesteps) * multiplier
    tab = shift * ts / (1.0 + (shift - 1.0) * ts)
    ss = timesteps / steps
    out = [float(tab[-(1 + int(x * ss))]) for x in range(steps)]
    return out + [0.0]


def test_sigma_table_bitwise_parity_with_comfy_flow_shift():
    """`simple_sigmas(n, 3.0)` 与参照源的 flow-shift 表逐位同（float64 精确相等）。"""
    assert zf.SHIFT == 3.0 == zf.SAMPLING.shift
    for steps in (1, 4, 9, 20, 50):
        assert sp.simple_sigmas(steps, 3.0) == _ref_flow_sigma_table(steps, 3.0), steps


def test_sigma_table_endpoints_and_monotonic():
    """首档 = shift 后的 `sigma_max`（1.0），末档 = 0；表严格递减；shift=1 退化为线性取值。"""
    s9 = sp.simple_sigmas(9, 3.0)
    assert s9[-1] == 0.0
    assert abs(s9[0] - 1.0) < 1e-12, s9[0]  # t=1.0 → 3*1/(1+2) = 1.0
    assert all(s9[i] > s9[i + 1] for i in range(len(s9) - 1))
    # 第 9 档取的是 1000 项表的第 112 项（`-(1 + int(8*111.111))` → ts[111] = 0.112）
    assert abs(s9[-2] - 3 * 0.112 / (1 + 2 * 0.112)) < 1e-12, s9[-2]
    # shift=1 时 `time_snr_shift` 退化为恒等：表就是均匀取点
    assert sp.simple_sigmas(4, 1.0) == [1.0, 0.75, 0.5, 0.25, 0.0]


def test_sigma_table_rejects_bad_inputs():
    with pytest.raises(EngineError) as e:
        sp.simple_sigmas(0, 3.0)
    assert e.value.code == "steps_invalid"


# ---- 热子核口径（2026-12-04 性能刀）：落档自证 + 逐位闸 ----
# 口径出处 = 本机参照的出厂态（SDPA 优先级 `comfy/ops.py:66-105`、融合 `ck.rms_rope`
# `comfy/ldm/lumina/model.py:159-169`、原生 `F.rms_norm`），实测与逐位证据在
# `reports/perf/zimage_kernel_probe.json`（`scripts/perf/zimage_kernel_probe.py` 复跑）。

def test_hot_path_status_is_self_reporting():
    """落档自证：字段齐 + 优先级序列 = 参照顺序（FLASH > CUDNN > EFFICIENT > MATH）。"""
    st = zdit.hot_path_status()
    assert set(st) == {"off_env", "sdpa_priority", "ck_rms_rope", "rms_norm_native"}
    assert st["rms_norm_native"] is True
    if st["sdpa_priority"] is not None:  # 无 CUDA / 旧 torch 上探测不成立 = 直连（None）
        assert st["sdpa_priority"] == ["FLASH_ATTENTION", "CUDNN_ATTENTION",
                                       "EFFICIENT_ATTENTION", "MATH"], st["sdpa_priority"]
    assert st["ck_rms_rope"] in (True, False, "not_probed"), st["ck_rms_rope"]


def test_hot_path_env_switch_is_import_time():
    """`NEOLAB_ZIMAGE_HOT_PATH=0` 在 import 期把三腿关掉（A/B 刀开关，进程级）。"""
    import subprocess

    code = (
        "import os, sys;"
        f"os.environ['NEOLAB_ZIMAGE_HOT_PATH'] = '0'; sys.path.insert(0, r'{ROOT / 'src'}');"
        "import neolab.parts.z_image.dit as d;"
        "print(d.hot_path_status()['off_env'], d._SDPA_PRIORITY, d._CK_RMS_ROPE)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=180)
    assert out.returncode == 0, out.stderr[-800:]
    flags = out.stdout.strip().splitlines()[-1].split()
    assert flags[0] == "True" and flags[1] == "None", out.stdout[-400:]


def test_rmsnorm_native_dtype_is_bitwise_equal_to_fp32_roundtrip():
    """前处理 RMSNorm 吃模型 dtype = 逐位等于原先的 fp32 往返（探针实测 maxabs=0.0）。"""
    import torch.nn.functional as Fn

    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        x = (torch.randn(3, 17, 48) * 4).to(dtype)
        m = zdit.RMSNorm(48, eps=1e-6, dtype=dtype)
        m.weight.data = (torch.randn(48) * 0.2 + 0.8).to(dtype)
        ref = Fn.rms_norm(x.float(), (48,), weight=m.weight.float(), eps=1e-6).to(dtype)
        assert m(x).dtype == dtype, dtype
        assert torch.equal(m(x), ref), dtype
    # eps 缺席 = `finfo(float32).eps`（参照 model.py:161 的口径，q_norm/k_norm 走的就是它）
    m2 = zdit.RMSNorm(48, eps=None)
    ones = torch.ones(1, 4, 48)
    assert torch.equal(m2(ones), Fn.rms_norm(ones, (48,), weight=torch.ones(48),
                                             eps=torch.finfo(torch.float32).eps))


def test_sdpa_small_input_bypass_is_plain_call():
    """小输入（nelement < 1024*128，参照 ops.py:84）直连 = 与裸 SDPA 逐位同。"""
    import torch.nn.functional as Fn

    q = torch.randn(1, 4, 2, 48)
    k = torch.randn(1, 4, 2, 48)
    v = torch.randn(1, 4, 2, 48)
    assert q.nelement() < zdit._SDPA_SMALL_NELEMENT
    assert torch.equal(zdit._sdpa(q, k, v), Fn.scaled_dot_product_attention(q, k, v))


def test_qk_norm_fused_gate_never_touches_cpu_path():
    """融合核的门：CPU / fp32 / head_dim 不整 / GQA 都走逐式复刻，CPU 数值口径零变化。"""
    import torch.nn.functional as Fn

    attn = zdit.JointAttention(96, 2, qk_norm=True, out_bias=False, dtype=torch.bfloat16)
    pe = zdit.EmbedND(48, zk.ZIMAGE_ROPE_THETA, [16, 16, 16])(
        torch.arange(24).view(1, -1, 3))
    xq = torch.randn(1, 8, 2, 48, dtype=torch.bfloat16)
    xk = torch.randn(1, 8, 2, 48, dtype=torch.bfloat16)
    assert zdit._fused_qk_norm_rope(xq, xk, pe, attn.q_norm.weight,
                                    attn.k_norm.weight) is None
    # 逐式复刻口径逐位钉住：与手算的 `apply_rope1(q_norm(q), pe)` 完全一致
    x = torch.randn(1, 8, 96, dtype=torch.bfloat16)
    qd = attn.n_heads * attn.head_dim
    with torch.no_grad():
        out = attn(x, pe)
        xxq, xxk, xxv = attn.qkv(x).split([qd, qd, qd], dim=-1)
        xxq = xxq.view(1, 8, attn.n_heads, attn.head_dim)
        xxk = xxk.view(1, 8, attn.n_kv_heads, attn.head_dim)
        xxv = xxv.view(1, 8, attn.n_kv_heads, attn.head_dim)
        ref = Fn.scaled_dot_product_attention(
            zdit.apply_rope1(attn.q_norm(xxq), pe).transpose(1, 2).contiguous(),
            zdit.apply_rope1(attn.k_norm(xxk), pe).transpose(1, 2).contiguous(),
            xxv.transpose(1, 2).contiguous())
        ref = attn.out(ref.transpose(1, 2).reshape(1, 8, qd))
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, ref)


@pytest.mark.gpu
def test_qk_norm_fused_kernel_matches_replica_within_bf16_ulp():
    """GPU 档：融合核真的生效，且与逐式复刻的偏离在 bf16 1-ulp 级（探针 maxabs 0.0156）。"""
    import torch.nn.functional as Fn

    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    attn = zdit.JointAttention(96, 2, qk_norm=True, out_bias=False,
                               dtype=torch.bfloat16).cuda()
    pe = zdit.EmbedND(48, zk.ZIMAGE_ROPE_THETA, [16, 16, 16])(
        torch.arange(24).view(1, -1, 3)).cuda()
    x = torch.randn(1, 8, 96, device="cuda", dtype=torch.bfloat16)
    assert zdit.hot_path_status()["ck_rms_rope"] is True
    qd = attn.n_heads * attn.head_dim
    with torch.no_grad():
        out = attn(x, pe)
        xq, xk, xv = attn.qkv(x).split([qd, qd, qd], dim=-1)
        xq = xq.view(1, 8, attn.n_heads, attn.head_dim)
        xk = xk.view(1, 8, attn.n_kv_heads, attn.head_dim)
        xv = xv.view(1, 8, attn.n_kv_heads, attn.head_dim)
        ref = Fn.scaled_dot_product_attention(
            zdit.apply_rope1(attn.q_norm(xq), pe).transpose(1, 2),
            zdit.apply_rope1(attn.k_norm(xk), pe).transpose(1, 2),
            xv.transpose(1, 2))
        ref = attn.out(ref.transpose(1, 2).reshape(1, 8, qd))
    assert bool(torch.isfinite(out).all())
    diff = (out.float() - ref.float()).abs()
    scale = ref.float().abs().max().clamp_min(1e-6)
    assert float(diff.max()) / float(scale) < 0.05, float(diff.max())
    assert float(diff.mean()) / float(scale) < 1e-3, float(diff.mean())

