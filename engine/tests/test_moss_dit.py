"""MOSS-Image DiT 骨架/装载单测（M10 第二刀）：逐键对账 + 落参 + T2I 前向主路。

口径与 `scripts/spike/m10_probe_families.py` 一条线：
  · 正例 = 本机 MOSS DiT 全发（int8 与 fp8 档；`disk` 标记，缺件 skip），负例 = 同前缀控制族
    （Z-Image）与合成假头（宽度篡改、缺层、多余键）；
  · 合成头按**本机真宽度**（hidden 3072 / ffn 8192）建，骨架走 meta（零显存、零内存）——
    真宽度是执法的一部分：`moss_dit_shape_ok` 会拒绝小宽度，所以"小号 MOSS"本来就该被拒；
  · 前向面：T2I 主路已开（数学对账在 `tests/test_moss_dit_forward.py`），
    参图面 / `rope_options` / 注意力偏置继续显式 `component_not_ready`。
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "spike"))

import m10_probe_families as probe  # noqa: E402  控制族靶子清单的单一来源

import neolab.engine.families  # noqa: E402 F401  import 即注册
from neolab.engine.families import moss as moss_family  # noqa: E402
from neolab.errors import EngineError  # noqa: E402
from neolab.parts.moss import dit as moss_dit  # noqa: E402
from neolab.parts.moss import keymap  # noqa: E402
from neolab.parts.moss import qwen35 as moss_qwen35  # noqa: E402
from neolab.parts.moss import te as moss_te  # noqa: E402

MOSS_DIR = probe.ROOT / "diffusion_models" / "MOSS"
D, FFN, HEADS, HD, TEXT_IN, LATENT_IN, TIME_IN, TEXT_BLOCKS = 3072, 8192, 24, 128, 4096, 128, 256, 2


def _need(path, label):
    if not path.is_file():
        pytest.skip(f"{label} 不在本机：{path}")
    return path


def _need_dir(d, label):
    files = sorted(d.glob("*.safetensors"))
    if not files:
        pytest.skip(f"{label} 本机无件：{d}")
    return files


def _shapes(header):
    """header -> (key -> shape)，去掉 `__metadata__`（`moss_dit_arch` 的入档）。"""
    return {k: tuple(v["shape"]) for k, v in header.items() if k != "__metadata__"}


def _hdr(layers=16, prefix="", fused=True, biases=True, extra=None, drop=None):
    """合成 MOSS DiT 头（真宽度）。`drop` 剪键、`extra` 加键，用来钉执法分支。"""
    h = {}

    def put(key, shape, dtype="BF16"):
        h[prefix + key] = {"dtype": dtype, "shape": list(shape)}

    for i in range(layers):
        p = f"layers.{i}."
        put(p + "norm1.weight", (D,))
        put(p + "norm2.weight", (D,))
        put(p + "q_norm.weight", (HD,))
        put(p + "k_norm.weight", (HD,))
        if fused:
            put(p + "proj.qkv.weight", (3 * D, D))
        else:
            for name in ("q", "k", "v"):
                put(p + f"proj.{name}.weight", (D, D))
        put(p + "proj.o.weight", (D, D))
        put(p + "proj.ffn_up_gate.weight", (2 * FFN, D))
        put(p + "proj.ffn_down.weight", (D, FFN))
    for b in range(TEXT_BLOCKS):
        p = f"text_embedder.blocks.{b}."
        put(p + "norm1.weight", (D,))
        put(p + "norm2.weight", (D,))
        put(p + "q_norm.weight", (HD,))
        put(p + "k_norm.weight", (HD,))
        for name, rows, cols in (("qkv", 3 * D, D), ("proj", D, D), ("ffn_gate", FFN, D),
                                 ("ffn_up", FFN, D), ("ffn_down", D, FFN)):
            put(p + f"{name}.weight", (rows, cols))
            if biases:
                put(p + f"{name}.bias", (rows,))
    put("video_embedder.weight", (D, LATENT_IN))
    put("text_embedder.proj.weight", (D, TEXT_IN))
    put("time_embedding.0.weight", (D, TIME_IN))
    put("time_embedding.2.weight", (D, D))
    put("shared_block_modulation.weight", (6 * D, D))
    put("video_head_modulation.weight", (2 * D, D))
    put("final_norm_video.weight", (D,))
    put("final_linear_video.weight", (LATENT_IN, D))
    if biases:
        put("video_embedder.bias", (D,))
        put("text_embedder.proj.bias", (D,))
        put("time_embedding.0.bias", (D,))
        put("time_embedding.2.bias", (D,))
        put("shared_block_modulation.bias", (6 * D,))
        put("video_head_modulation.bias", (2 * D,))
    for key in (drop or ()):
        h.pop(prefix + key, None)
        h.pop(key, None)
    for key, shape in (extra or {}).items():
        h[key] = {"dtype": "BF16", "shape": list(shape)}
    return h


# ---- 骨架反解：层数 / 宽度 / 融合档 ----

def test_arch_from_synthetic_header():
    arch = moss_dit.moss_dit_arch(_shapes(_hdr(layers=16)))
    assert arch["layers"] == 16 and arch["layer_ids"] == list(range(16))
    assert (arch["dim"], arch["ffn_dim"], arch["heads"], arch["head_dim"]) == (D, FFN, HEADS, HD)
    assert arch["fused_qkv"] is True and arch["qkv_width"] == 3 * D
    assert arch["up_gate_width"] == 2 * FFN
    assert (arch["text_dim"], arch["time_in"], arch["latent_in"]) == (TEXT_IN, TIME_IN, LATENT_IN)
    assert (arch["latent_channels"], arch["patch"]) == (keymap.MOSS_LATENT_CHANNELS,
                                                        keymap.MOSS_PATCH)
    assert arch["mod_tokens"] == 6 and arch["head_mod_tokens"] == 2


def test_split_form_header_builds_split_skeleton():
    model, arch = moss_dit.build_moss_dit(_shapes(_hdr(layers=16, fused=False)),
                                          param_device="meta")
    params = dict(model.named_parameters())
    assert arch["fused_qkv"] is False
    for name in ("q", "k", "v", "o"):
        assert f"layers.3.proj.{name}.weight" in params
    assert "layers.3.proj.qkv.weight" not in params


def test_skeleton_param_paths_are_the_weight_keys():
    """骨架参数名逐键等于权重键名：装载侧零改名、零拆分（16 层档 = 16x8 + 42 键）。"""
    header = _hdr(layers=16)
    plan = moss_dit.moss_dit_map(header)
    model, _arch = moss_dit.build_moss_dit(_shapes(header), param_device="meta")
    params = dict(model.named_parameters())
    assert plan["unmapped"] == [] and plan["shape_bad"] == []
    assert set(plan["mapped"]) == set(params)
    assert plan["template_keys"] == len(plan["mapped"]) == 16 * 8 + 42
    # 层内矩阵无 bias（本机 header 事实），文本塔矩阵带 bias
    assert "layers.0.proj.qkv.bias" not in params
    assert "text_embedder.blocks.1.qkv.bias" in params
    assert "layers.0.q_norm.bias" not in params


# ---- 执法：篡改宽度 / 缺层 / 多余键 / 剪枝 bias ----

def test_shape_tamper_is_explicit():
    """锚点宽度被改 = 这不是 MOSS 解剖：`weights_unsupported`，不"看起来像"。"""
    header = _hdr(layers=16)
    header["layers.0.proj.qkv.weight"]["shape"] = [3 * D + 128, D]
    with pytest.raises(EngineError) as exc:
        moss_dit.moss_dit_arch(_shapes(header))
    assert exc.value.code == "weights_unsupported"


def test_non_anchor_width_tamper_shows_in_plan():
    """锚点之外的宽度篡改（文本塔 qkv）进 `shape_bad` 明账，装载期同一张判据。"""
    header = _hdr(layers=16)
    header["text_embedder.blocks.0.qkv.weight"]["shape"] = [3 * D, D - 128]
    plan = moss_dit.moss_dit_map(header)
    assert [b[0] for b in plan["shape_bad"]] == ["text_embedder.blocks.0.qkv.weight"]


def test_incomplete_layer_is_rejected():
    header = _hdr(layers=16, drop=["layers.7.proj.ffn_down.weight"])
    with pytest.raises(EngineError) as exc:
        moss_dit.moss_dit_arch(_shapes(header))
    assert exc.value.code == "weights_unsupported"
    assert 7 in exc.value.details["incomplete"]


def test_foreign_variant_key_is_unmapped():
    """骨架没有的键（MiniMaxH3 剪枝版的查表调制）必须在计划里冒出来，不静默丢。"""
    header = _hdr(layers=16, extra={"adaln_t_table.weight": (6 * D, D)})
    plan = moss_dit.moss_dit_map(header)
    assert "adaln_t_table.weight" in plan["unmapped"]


def test_dropped_keys_are_audited_not_silent():
    header = _hdr(layers=16, extra={
        "layers.0.comfy_attention.config": (16,),
        "layers.0.proj.qkv.comfy_quant": (64,),
        "layers.0.proj.qkv.weight_scale": (9216,),
        "model.diffusion_model.layers.1.proj.qkv.weight_scale": (9216,),
        "rope.bands": (16,),
        "final_norm_video.gamma": (D,),
        "final_norm_video.eps": (),
    })
    plan = moss_dit.moss_dit_map(header)
    assert plan["unmapped"] == [] and plan["shape_bad"] == []
    assert plan["zero_fill"] == []
    for key in ("rope.bands", "final_norm_video.gamma", "final_norm_video.eps",
                "layers.0.comfy_attention.config", "layers.0.proj.qkv.comfy_quant",
                "layers.0.proj.qkv.weight_scale",
                "model.diffusion_model.layers.1.proj.qkv.weight_scale"):
        assert key in plan["dropped"], key
    assert plan["quantized"] == 2  # 带 scale 的 2 把 qkv 记成量化域落参


def test_prefix_mixed_quant_sidecars_stay_in_quant_domain():
    """前缀混记不改量化域分类（真机 `pornmasterMoss_v1` 就是权重带前缀、附属键不带）。"""
    header = _hdr(layers=16, prefix="model.diffusion_model.", extra={
        **{f"layers.{i}.proj.qkv.comfy_quant": (64,) for i in range(16)},
        **{f"layers.{i}.proj.qkv.weight_scale": (3 * D,) for i in range(16)},
    })
    plan = moss_dit.moss_dit_map(header)
    assert plan["template_keys"] == 170
    assert plan["quantized"] == 16 and plan["plain"] == 170 - 16
    assert plan["mapped"]["layers.0.proj.qkv.weight"] == "quant"
    assert plan["mapped"]["layers.0.proj.o.weight"] == "plain"
    # 反向混记：权重裸键 + 附属键带前缀
    header2 = _hdr(layers=16, extra={
        f"model.diffusion_model.layers.{i}.proj.qkv.weight_scale": (3 * D,) for i in range(16)})
    plan2 = moss_dit.moss_dit_map(header2)
    assert plan2["quantized"] == 16
    assert plan2["mapped"]["layers.15.proj.qkv.weight"] == "quant"


def test_pruned_biases_zero_fill_non_fillable_missing():
    """bias 剪掉 = 零偏置口径；非 bias 必需键剪掉 = 缺参数（`<缺参数>` 记账）。"""
    header = _hdr(layers=16, biases=False)
    plan = moss_dit.moss_dit_map(header)
    assert "video_embedder.bias" in plan["zero_fill"]
    assert "shared_block_modulation.bias" in plan["zero_fill"]
    assert not [k for k in plan["unmapped"] if k.startswith("<缺参数>")]
    # 层内必需键剪掉在解剖关就被拒（逐层完整性），块外必需键剪掉才走到"缺参数"账
    header2 = _hdr(layers=16, drop=["text_embedder.blocks.1.proj.weight"])
    plan2 = moss_dit.moss_dit_map(header2)
    assert "<缺参数>text_embedder.blocks.1.proj.weight" in plan2["unmapped"]
    header3 = _hdr(layers=16, drop=["layers.5.proj.o.weight"])
    with pytest.raises(EngineError) as exc:
        moss_dit.moss_dit_map(header3)
    assert exc.value.code == "weights_unsupported"


def test_control_family_header_is_not_moss():
    """Z-Image 同为 `layers.N` 前缀，但没有 MOSS 的块外六件 → `family_unsupported`。"""
    header = {f"layers.{i}.attn.wq.weight": {"dtype": "BF16", "shape": [D, D]}
              for i in range(20)}
    header["adaLN_modulation.1.weight"] = {"dtype": "BF16", "shape": [6 * D, D]}
    with pytest.raises(EngineError) as exc:
        moss_dit.moss_dit_arch(_shapes(header))
    assert exc.value.code == "family_unsupported"


def test_forward_is_open_for_t2i_and_closed_for_refs():
    """前向面记账：参图面 / `rope_options` 面显式 not_ready（meta 骨架零内存就够判）。

    主路真跑不在这里：真宽度真件的前向烟雾在 `test_real_load_int8_direct_mount_cpu`，
    数值对账在 `tests/test_moss_dit_forward.py`（独立转写逐段比）。
    """
    model, _arch = moss_dit.build_moss_dit(_shapes(_hdr(layers=16)))   # meta：零内存
    bf16 = {"dtype": torch.bfloat16}
    with pytest.raises(EngineError) as exc:
        model(torch.zeros(1, LATENT_IN, 2, 2, **bf16), torch.zeros(1, **bf16),
              torch.zeros(1, 4, TEXT_IN, **bf16), ref_latents=[torch.zeros(1, LATENT_IN, 1, 2)])
    assert exc.value.code == "component_not_ready"
    assert exc.value.details["unsupported"] == ["ref_latents"]
    with pytest.raises(EngineError) as exc:
        model(torch.zeros(1, LATENT_IN, 2, 2, **bf16), torch.zeros(1, **bf16),
              torch.zeros(1, 4, TEXT_IN, **bf16), transformer_options={"rope_options":
                                                                       {"scale_x": 1.5}})
    assert exc.value.code == "component_not_ready"
    assert exc.value.details["blocked"] == ["rope_options"]
    assert callable(model.forward) and model.rope_axes_dim == [32, 32, 32, 32]



def test_rmsnorm_matches_f_rms_norm():
    norm = moss_dit.RMSNorm(64, eps=1e-6, dtype=torch.float32)
    norm.weight.data = torch.linspace(-1.0, 1.0, 64)
    x = torch.randn(3, 5, 64, dtype=torch.float32)
    want = F.rms_norm(x, (64,), weight=norm.weight, eps=1e-6)
    assert torch.equal(norm(x), want)

# ---- 本机真件：5 发 DiT 的逐键对账 + 一发真装载 ----

@pytest.mark.disk
def test_real_files_plan_maps_every_weight_key():
    """本机 MOSS DiT 全发（int8 与 fp8 档）：骨架 378 键全落位、零 unmapped、零形状不合、附属进明账。"""
    for path in _need_dir(MOSS_DIR, "MOSS DiT"):
        plan = moss_dit.moss_dit_plan(path)
        arch = plan["arch"]
        assert plan["form"] in ("int8_convrot", "fp8_scaled"), (path.name, plan["form"])
        assert plan["unmapped"] == [], (path.name, plan["unmapped"][:3])
        assert plan["shape_bad"] == [], (path.name, plan["shape_bad"][:3])
        assert plan["zero_fill"] == [], (path.name, plan["zero_fill"][:3])
        assert arch["layers"] == keymap.MOSS_LAYERS_MEASURED
        assert (arch["dim"], arch["ffn_dim"], arch["heads"], arch["latent_in"]) == (D, FFN, HEADS,
                                                                                    LATENT_IN)
        assert plan["plain"] == plan["template_keys"] - plan["quantized"]
        assert plan["template_keys"] == 378
        assert plan["dropped"], path.name
        n_q = sum(1 for k in plan["dropped"] if k.endswith(".comfy_quant"))
        n_s = sum(1 for k in plan["dropped"] if k.endswith(".weight_scale"))
        n_att = sum(1 for k in plan["dropped"] if k.endswith(".comfy_attention.config"))
        if plan["form"] == "int8_convrot":
            # 42 层 x 4 个矩阵 = 168 个量化域落参（`int8_convrot` 逐键档）
            assert plan["quantized"] == arch["layers"] * 4, path.name
            assert (n_q, n_s) == (168, 168), path.name      # 42 层 x 4 矩阵的量化附属
            # 本机事实：repack 有的带 42 份 `.comfy_attention.config`（base/sft 档），
            # 有的不带（LoRA 融合版 pornmasterMoss_v1、snofsMossV1SFT）—— 只允许这两档
            assert n_att in (0, 42), (path.name, n_att)
        else:
            # fp8_scaled 档（本机 Moody 发）：附属只剩逐键 `weight_scale`，无 comfy_quant/attention 档
            assert plan["quantized"] == n_s == 185, (path.name, plan["quantized"], n_s)
            assert (n_q, n_att) == (0, 0), path.name
        # 明账逐键可解释：每条 dropped 都必须是已登记的附属键（不许有"看不懂的键"）
        unexplained = [k for k in plan["dropped"]
                       if not k.endswith((".comfy_quant", ".weight_scale",
                                           ".comfy_attention.config"))
                       and k not in moss_dit.MOSS_DROPPED_KEYS]
        assert unexplained == [], (path.name, unexplained[:3])


@pytest.mark.heavy
@pytest.mark.disk
def test_real_load_int8_direct_mount_cpu():
    """真件真装载（CPU、int8 直挂）：168 个量化矩阵直挂、210 个 plain 落参、零缺失。"""
    path = _need(MOSS_DIR / "moss_image_base_int8_convrot.safetensors", "MOSS base DiT")
    model, arch, stats = moss_dit.load_moss_dit(path, device="cpu", dtype=torch.bfloat16,
                                                quant="int8")
    assert stats["form"] == "int8_convrot" and stats["quant"] == "int8"
    assert stats["unmapped"] == [] and stats["zero_filled"] == []
    assert stats["quantized"] == 42 * 4 and stats["plain"] == 378 - 168
    assert stats["filled"] == 378
    qts = [m.__dict__["weight"] for m in model.modules()
           if type(m.__dict__.get("weight")).__name__ == "QuantizedTensor"]
    assert len(qts) == stats["quantized"]
    params = dict(model.named_parameters())
    assert params and all(not p.is_meta for p in params.values())
    assert len(params) == stats["plain"] + len(stats["zero_filled"])
    assert params["video_embedder.weight"].shape == (D, LATENT_IN)
    assert params["text_embedder.blocks.1.qkv.bias"].shape == (3 * D,)
    # 量化落参不在 `_parameters` 里（`attach_qt` 语义）：从模块属性读形状
    assert model.layers[0].proj.qkv.weight.shape == (3 * D, D)
    assert model.layers[41].proj.ffn_down.weight.shape == (D, FFN)
    # int8 直挂的常驻 = 码 + scale + plain 附属，与文件大小同量级（不展开成 bf16）
    assert 0.95 * stats["file_bytes"] < stats["resident_bytes"] < 1.02 * stats["file_bytes"]
    assert arch["layers"] == 42
    # 真 int8 件真前向（CPU 烟雾）：42 层跑通、形状回格、数值有限（数值 parity 见 forward 测试）
    out = model(torch.zeros(1, LATENT_IN, 4, 4, dtype=torch.bfloat16),
                torch.zeros(1, dtype=torch.bfloat16),
                torch.zeros(1, 8, TEXT_IN, dtype=torch.bfloat16))
    assert out.shape == (1, LATENT_IN, 4, 4) and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()


@pytest.mark.heavy
@pytest.mark.disk
def test_load_assets_role_contract():
    """家族钩子契约：`load_assets(paths, device, dtype, options, roles)` —— 三角色全通。

    dit / vae / te 各自记账（assets + stats）；缺路径 = `model_required`（分角色报，
    静默跳过条件角色 = 后面拿 None 当条件器用，不允许）。
    """
    path = _need(MOSS_DIR / "moss_image_sft_int8_convrot.safetensors", "MOSS sft DiT")
    assets = moss_family.load_assets({"dit": path}, device="cpu", dtype=torch.bfloat16,
                                     options={"quant": "int8"}, roles=("dit",))
    assert "dit" in assets and assets["dit"] is not None
    stats = assets["stats"]["dit"]
    assert stats["resident_bytes"] > 1e9 and stats["file_bytes"] == path.stat().st_size
    assert stats["quantized"] == 168 and stats["layers"] == 42
    # te 角色已接线（Qwen3.5 条件塔）：缺路径 = model_required；真件 = strict 对账 + 直挂记账
    with pytest.raises(EngineError) as exc:
        moss_family.load_assets({"dit": path}, device="cpu", dtype=torch.bfloat16,
                                roles=("te",))
    assert exc.value.code == "model_required"
    te_path = _need(probe.ROOT / "text_encoders" / "qwen3.5_9b_int8_convrot.safetensors",
                    "Qwen3.5-9B int8 TE")
    te_assets = moss_family.load_assets({"te": te_path}, device="cpu", dtype=torch.bfloat16,
                                        roles=("te",))
    te_stats = te_assets["stats"]["te"]
    assert te_stats["profile"] == moss_te.MOSS_TE_PROFILE_LOCAL_QWEN35_9B
    assert te_stats["missing"] == 0 and te_stats["unexpected"] == 0
    assert te_assets["tokenizer"].pad_token_id == moss_te.MOSS_TE_TOKENIZER["pad_id"]
    moss_qwen35.te_release(te_assets["te"])
    with pytest.raises(EngineError) as exc:
        moss_family.load_assets({}, device="cpu", dtype=torch.bfloat16, roles=("vae",))
    assert exc.value.code == "model_required"
    with pytest.raises(EngineError) as exc:
        moss_family.load_assets({}, device="cpu", dtype=torch.bfloat16, roles=("dit",))
    assert exc.value.code == "model_required"


@pytest.mark.disk
def test_real_control_files_are_not_moss():
    """控制族真件不得进 MOSS 骨架（同前缀的 Z-Image 与别族 DiT 全显式拒绝）。"""
    for label, rel in probe.DIT_CONTROLS.items():
        path = probe.ROOT / rel
        if not path.is_file():
            continue
        with pytest.raises(EngineError) as exc:
            moss_dit.moss_dit_plan(path)
        assert exc.value.code == "family_unsupported", (label, exc.value.code)


def test_family_flags_stay_closed():
    """三块板子与能力位：TE/VAE/LoRA 注入全 True；条件件与注入面已开，参图面与采样链 parity 仍挂着。"""
    ready = moss_family.describe_ready()
    assert ready["te_loadable"] is True
    assert ready["vae_loadable"] is True
    assert ready["lora_inject_ready"] is True
    assert "load_assets:te" in ready["ready"] and "load_assets:vae" in ready["ready"]
    assert "condition" in ready["ready"] and "lora_injection" in ready["ready"]
    assert ready["blocked"] == []
    assert "dit_load" in ready["ready"] and "dit_forward_t2i" in ready["ready"]
    assert moss_family.MOSS.capabilities.lora is True
    assert "no_qwen35_te_builder" not in ready["blockers"]
    assert "visual_tower_no_consumer" in ready["blockers"]
    assert "moss_vae_role_wiring_missing" not in ready["blockers"]
    assert "moss_lora_injection_missing" not in ready["blockers"]
    assert "moss_forward_sampling_chain_parity" in ready["blockers"]
    assert "dit_forward_ref_model_parity" in ready["ready"]

