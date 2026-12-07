"""MOSS-Image 的 header 侧单测（M10）：识别面逐条验真，装载面与前向挂钩按角色记账。

口径与 `scripts/spike/m10_probe_families.py` 一条线，不另起炉灶：
  · 合成件（`MOSS_TE_FIXTURE` / `MOSS_AE_FIXTURE`）**从探针 import** —— MOSS 的 TE/AE 本机无件，
    签名面只能由合成键钉住，两处的口径必须是同一份，不各写一份；
  · 正例 = 本机真件（MOSS 的 DiT 5 发 + LoRA 5 发），文件不在本机就 skip（`disk` 标记，
    同 `tests/test_registry_lora_family.py`）；负例 = 同前缀/同骨架的控制族
    （Z-Image 与 MOSS 同为 `layers.N` 前缀；Flux2 官方 AE 与 MOSS AE 同骨架差 latent BatchNorm）；
  · 装载面 = `TE_LOADABLE` / `VAE_LOADABLE` / `LORA_INJECT_READY` 三块板子：三块全 True；
    钩子按角色记账 —— `predict`（T2I 主路前向）、`condition`（Qwen3.5 条件塔）与 LoRA 两条
    （注入 / 卸钩，M10 第三刀）都已落地，未实现的参图面仍抛 `component_not_ready`。
全程只读 header，不载权重、不要 GPU（没有任何 `gpu` 标记）。
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "spike"))

import m10_probe_families as probe

import neolab.engine.families  # noqa: F401  import 即注册
from neolab.engine import pipeline, registry
from neolab.engine.families import moss as moss_family
from neolab.engine.families.base import FAMILIES
from neolab.engine.manifest import manifest
from neolab.engine.sampler import STEP_KERNELS
from neolab.engine.schema import GenerateRequest
from neolab.errors import EngineError
from neolab.parts.moss import dit as moss_dit
from neolab.parts.moss import keymap
from neolab.parts.moss import lora as mlora
from neolab.parts.moss import te as mte
from neolab.parts.moss import vae as mvae
from neolab.quant.header import FORM_QUANT

MOSS_DIR = probe.ROOT / "diffusion_models" / "MOSS"
MOSS_LORA_DIR = probe.ROOT / "loras" / "MOSS"


def _need(path, label):
    if not path.is_file():
        pytest.skip(f"{label} 不在本机：{path}")
    return path


def _need_dir(d, label):
    files = sorted(d.rglob("*.safetensors"))
    if not files:
        pytest.skip(f"{label} 本机无件：{d}")
    return files


# ---- 家族面：preview 状态 + 三块板子 + 七条钩子 ----

def test_moss_registered_as_preview():
    fam = FAMILIES.get("moss")
    assert fam is not None and fam.id == "moss"
    ready = moss_family.describe_ready()
    assert ready["status"] == "preview"
    assert ready["te_loadable"] is True
    assert ready["vae_loadable"] is True
    assert ready["lora_inject_ready"] is True
    assert ready["blocked"] == []
    assert ready["ready"] == list(moss_family.READY_COMPONENTS)
    assert "predict" in ready["ready"] and "dit_forward_t2i" in ready["ready"]
    assert "load_assets:vae" in ready["ready"] and "decode" in ready["ready"]
    assert "lora_injection" in ready["ready"]
    # 能力位：注入刀落地（M10 第三刀，段序 = comfy/lora.py:359-369 的官方行切映射）→ `lora` 位开
    assert fam.capabilities.lora is True
    # 采样口径：shift 5.0 / 25 步 / cfg 2.5 有出处（官方 supported_models.py + 本机官方工作流）
    cfg = moss_family.cfg_from_header({})
    assert cfg["shift"] == 5.0 and cfg["shift_source"] == "comfy_supported_models"
    assert cfg["sampler"] == "er_sde" and cfg["scheduler"] == "simple"
    assert cfg["steps_default"] == 25 and cfg["cfg_scale_default"] == 2.5
    assert moss_family.SAMPLING.shift == 5.0 and moss_family.SAMPLING.default_steps == 25
    # 声明的 kernel 必须是**已实现**的子集：官方工作流用 `er_sde`，现在两条都在（er_sde 已实现）
    assert set(moss_family.SAMPLING.kernels) <= set(STEP_KERNELS)
    assert "er_sde" in moss_family.SAMPLING.kernels and "er_sde" in STEP_KERNELS
    # 官方 sigma 表口径：simple + shift 5.0，首项 1.0、单调降、末端 0
    sig = moss_family.SAMPLING.sigmas(25, 1024, moss_family.SAMPLING.shift)
    assert sig[0] == 1.0 and sig[-1] == 0.0 and all(a > b for a, b in zip(sig, sig[1:]))
    assert cfg["not_ready_stage"] == moss_family.NOT_READY_STAGE


@pytest.mark.heavy
def test_moss_lora_hooks_are_wired_and_zero_lora_is_a_noop():
    """LoRA 两条钩子已落地（M10 第三刀）：空 lora 列表 = 零注入统计，不再抛 `component_not_ready`。

    注入数学 / 段序 / 卸钩还原的判据在 `tests/test_moss_lora.py`（合成解剖 + 本机 7 发真件）。
    """
    state = moss_family.apply_loras({"dit": None}, SimpleNamespace(lora=[]),
                                    "cpu", torch.bfloat16)
    assert state["stats"]["targets"] == 0 and not state["hooks"] and not state["restores"]
    # 空表要与阶段机的 `lora_stats_empty()` 同键（metrics.lora 契约：forms 也在表里）
    assert state["stats"]["forms"] == {} and state["stats"]["unmapped"] == []
    assert set(state["stats"]) >= set(pipeline.lora_stats_empty())
    assert moss_family.release_loras({"dit": None}, state, "cpu",
                                     torch.bfloat16)["hooks"] == 0


@pytest.mark.parametrize("fn,args,code", [
    (moss_family.predict, ({}, None, 1.0, {"ref_latents": [object()]}, None, "cpu",
     torch.bfloat16), "component_not_ready"),
])
def test_moss_ref_side_is_still_explicit_not_ready(fn, args, code):
    """参图条件面（`ref_latents` / `ref_kv`）仍未实现：显式抛 `component_not_ready`，不许静默降级。

    `load_assets`（三角色）/ `condition` / `prepare_latent` / `decode` / LoRA 两条已接线，
    各自契约见 `tests/test_moss_dit.py`、`tests/test_moss_te.py` 与 `tests/test_moss_lora.py`。
    """
    with pytest.raises(EngineError) as exc:
        fn(*args)
    assert exc.value.code == code
    assert "blockers" in exc.value.message


@pytest.mark.heavy
def test_moss_predict_hook_runs_and_rejects_refs():
    """`predict` 挂钩已落地：格序 patchify->模型->unpatchify，参图面仍显式 not_ready。"""
    arch = {"dim": 64, "ffn_dim": 128, "heads": 2, "head_dim": 32, "layers": 1, "fused_qkv": True,
            "qkv_width": 192, "up_gate_width": 256, "text_dim": 32, "text_blocks": 1,
            "time_in": 256, "latent_in": 128, "unpatch_out": 128, "latent_channels": 32,
            "patch": 2, "mod_tokens": 6, "head_mod_tokens": 2, "eps": 1e-6}
    torch.manual_seed(0)
    model = moss_dit.MossDiT(arch, dtype=torch.bfloat16).eval()
    x = torch.randn(1, 32, 4, 6, dtype=torch.bfloat16)          # 引擎格：/16 的 32 通道潜变量
    cond = {"context": torch.randn(1, 5, 32, dtype=torch.bfloat16)}
    out = moss_family.predict({"dit": model}, x, 1.0, cond, None, "cpu", torch.bfloat16)
    assert out.shape == x.shape and torch.isfinite(out).all()
    # CFG 双批腿（采样器契约）：neg_context 在场 + req.cfg>1 才走双批，出口取前一半
    req = SimpleNamespace(cfg=2.5)
    cond_cfg = dict(cond, neg_context=torch.randn(1, 5, 32, dtype=torch.bfloat16))
    out_cfg = moss_family.predict({"dit": model}, x, 1.0, cond_cfg, req, "cpu", torch.bfloat16)
    assert out_cfg.shape == x.shape and torch.isfinite(out_cfg).all()
    # cfg<=1 = 单批（负向腿不参与前向）：与纯正向逐位同
    out_single = moss_family.predict({"dit": model}, x, 1.0, cond_cfg,
                                     SimpleNamespace(cfg=1.0), "cpu", torch.bfloat16)
    assert torch.equal(out_single, out)
    # 批式复用：x 批 b -> 出口批 b（写死 1 的取法在多流/批式上就是静默丢样本）
    x2 = torch.randn(2, 32, 4, 6, dtype=torch.bfloat16)
    out_b2 = moss_family.predict({"dit": model}, x2, 1.0, cond_cfg, req, "cpu", torch.bfloat16)
    assert out_b2.shape == x2.shape and torch.isfinite(out_b2).all()
    # 两条腿的 S 不等 = 装载侧的账没对齐，显式拒（不许 torch 的 cat 抛不透明形状错）
    with pytest.raises(EngineError) as exc:
        moss_family.predict({"dit": model}, x, 1.0,
                            dict(cond, neg_context=torch.randn(1, 7, 32, dtype=torch.bfloat16)),
                            req, "cpu", torch.bfloat16)
    assert exc.value.code == "cond_seq_len_mismatch"
    with pytest.raises(EngineError) as exc:
        moss_family.predict({"dit": model}, x, 1.0,
                            {"context": cond["context"], "ref_latents": [x]}, None,
                            "cpu", torch.bfloat16)
    assert exc.value.code == "component_not_ready"


# ---- DiT：正例（本机真件）+ 负例（控制族）+ 前缀逐键 ----

@pytest.mark.disk
def test_moss_dit_real_files_positive():
    for path in _need_dir(MOSS_DIR, "MOSS DiT"):
        shapes = registry.header_shapes(path)
        keys = list(shapes)
        facts = keymap.classify_moss_dit(keys)
        shape_ok, bad = keymap.moss_dit_shape_ok(shapes)
        cfg = keymap.moss_cfg_from_header(shapes)
        assert keymap.moss_is_dit_keys(keys), path.name
        assert facts["unmapped"] == [], (path.name, facts["unmapped"][:3])
        assert shape_ok and bad == [], (path.name, bad[:3])
        assert facts["n_layers"] == keymap.MOSS_LAYERS_MEASURED
        assert cfg["hidden_size"] == keymap.MOSS_HIDDEN
        assert cfg["ffn_dim"] == keymap.MOSS_FFN_WIDTH
        assert cfg["qkv_fused_width"] == keymap.MOSS_QKV_WIDTH
        assert cfg["up_gate_fused_width"] == keymap.MOSS_UP_GATE_WIDTH
        assert cfg["latent_channels"] == keymap.MOSS_LATENT_CHANNELS
        assert cfg["patch_size"] == keymap.MOSS_PATCH
        assert registry.family_of(path, cache=False) == "moss"


@pytest.mark.disk
def test_moss_dit_control_families_negative():
    """同前缀控制族不得被判进 MOSS（Z-Image 与 MOSS 同为 `layers.N` 层路径）。

    判族零命中在注册表里是显式 `family_unsupported`（不是"返回别的族名"）—— 探针的
    `fam_of` 把这条折成 `unsupported(<code>)`，这里共用同一个口径，不各写一份。
    """
    for label, rel in probe.DIT_CONTROLS.items():
        path = _need(probe.ROOT / rel, label)
        keys = list(registry.header_shapes(path))
        assert not keymap.moss_is_dit_keys(keys), label
        assert probe.fam_of(path) != "moss", label


@pytest.mark.disk
def test_moss_prefixes_are_per_key():
    """前缀逐键归一：同一键集里裸键与 `model.diffusion_model.` 混着也要认（repack 产物）。"""
    path = _need(MOSS_DIR / "moss_image_base_int8_convrot.safetensors", "MOSS base DiT")
    keys = list(registry.header_shapes(path))
    half = len(keys) // 2
    mixed = [k if i < half else "model.diffusion_model." + k for i, k in enumerate(keys)]
    assert keymap.moss_is_dit_keys(mixed)
    assert set(keymap.classify_moss_dit(mixed)["prefixes"]) == {"", "model.diffusion_model."}
    bare = keymap.moss_bare_keys(mixed)
    assert len(bare) == len(keys)
    assert all(not k.startswith("model.diffusion_model.") for k in bare)


# ---- TE：合成件钉签名 + 布局/宽度两条负例 + 本机真件正例 ----

def test_moss_te_fixture_signature_and_facts():
    """本机无 MOSS TE → 合成件就是这条面的验收件（同 `keymap.MOSS_CFG_KEYS` 的地位）。"""
    facts = mte.te_facts(probe.MOSS_TE_FIXTURE)
    assert mte.te_signature(probe.MOSS_TE_FIXTURE)
    assert facts["layout"] == "v5"
    assert facts["layers"] == [0, 7]
    assert facts["n_layers"] == 8
    assert facts["hidden"] == keymap.MOSS_TE_HIDDEN
    assert facts["hidden_ok"] and facts["missing"] == []
    assert facts["linear_attn_tails"] and facts["has_linear_attn"]
    assert facts["has_visual_tower"] and facts["has_mtp"]
    assert facts["vocab"] > 0
    assert facts["loadable"] is True
    assert facts["blockers"] == list(mte.TE_LOAD_BLOCKERS)


def _te_classic_fixture(hidden=2560, vocab=151936):
    """经典布局（Qwen3-VL 形）：`model.layers.N.*`，没有 `model.language_model.` 前缀。"""
    keys = {}
    for i in range(8):
        for tail in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                     "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            keys[f"model.layers.{i}.{tail}.weight"] = (hidden, hidden)
    keys.update({"model.embed_tokens.weight": (vocab, hidden), "model.norm.weight": (hidden,),
                 "lm_head.weight": (vocab, hidden)})
    return keys


def test_moss_te_negative_classic_layout():
    """v5 布局判据不被宽度巧合满足：同 hidden 4096 的经典布局必须判否。"""
    classic = _te_classic_fixture(hidden=keymap.MOSS_TE_HIDDEN)
    facts = mte.te_facts(classic)
    assert facts["layout"] == "classic"
    assert facts["hidden"] == keymap.MOSS_TE_HIDDEN
    assert not mte.te_signature(classic)


def test_moss_te_negative_wrong_width():
    """同 v5 布局、hidden 2560（Qwen3.5-4B 形）必须判否：签名是布局 + 宽度两条。"""
    narrow = _te_classic_fixture(hidden=2560)
    v5_narrow = {"model.language_model." + k[len("model."):]: v for k, v in narrow.items()
                 if k.startswith("model.layers.")}
    v5_narrow.update({"model.language_model.embed_tokens.weight": (151936, 2560),
                      "model.language_model.norm.weight": (2560,),
                      "lm_head.weight": (151936, 2560)})
    facts = mte.te_facts(v5_narrow)
    assert facts["layout"] == "v5"
    assert facts["hidden"] == 2560
    assert facts["hidden_ok"] is False
    assert not mte.te_signature(v5_narrow)


@pytest.mark.disk
def test_moss_te_real_qwen35_positive_and_controls():
    """本机 Qwen3.5-9B TE = MOSS 的条件件布局（正例）；Qwen3-VL / Qwen3.5-4B 必须判否。"""
    nine = _need(probe.ROOT / probe.TE_FILES["qwen3.5_9b_i8"], "Qwen3.5-9B TE")
    shapes = registry.header_shapes(nine)
    facts = mte.te_facts(shapes)
    assert mte.te_signature(shapes)
    assert facts["layout"] == "v5" and facts["hidden"] == keymap.MOSS_TE_HIDDEN
    assert facts["has_linear_attn"] and facts["has_visual_tower"]
    assert facts["loadable"] is True and facts["blockers"] == list(mte.TE_LOAD_BLOCKERS)
    assert probe.fam_of(nine, registry.te_family) == "moss"
    for label in ("qwen3vl_8b_i8", "qwen3.5_4b_fp8"):
        path = _need(probe.ROOT / probe.TE_FILES[label], label)
        assert not mte.te_signature(registry.header_shapes(path)), label


# ---- VAE / AE：合成件钉签名 + 三条负例 + 同骨架控制族 ----

def test_moss_ae_fixture_signature_and_facts():
    facts = mvae.vae_facts(probe.MOSS_AE_FIXTURE)
    assert mvae.vae_signature(probe.MOSS_AE_FIXTURE)
    assert mvae.vae_kind(probe.MOSS_AE_FIXTURE) == "image"
    assert facts["latent_channels"] == keymap.MOSS_LATENT_CHANNELS
    assert facts["quant_conv"] == [64, 64, 1, 1]
    assert facts["post_quant_conv"] == [32, 32, 1, 1]
    assert facts["bn_latent_present"]
    assert facts["missing"] == []
    assert facts["shape_mismatch"] == []
    assert facts["loadable"] is True
    assert facts["blockers"] == list(mvae.VAE_LOAD_BLOCKERS) == []


def test_moss_ae_negative_without_latent_bn():
    """潜空间 BN（`bn.q/z` 仿射 或 `bn.running_*` 统计量）是 MOSS AE 的硬门槛：两种都没有就判否。"""
    no_bn = {k: v for k, v in probe.MOSS_AE_FIXTURE.items() if not k.startswith("bn.")}
    facts = mvae.vae_facts(no_bn)
    assert facts["bn_latent_present"] is False and facts["bn_mode"] is None
    assert not mvae.vae_signature(no_bn)


def test_moss_ae_accepts_affine_false_bn_form():
    """官方 `flux2-vae*` 的 BN 是 `affine=False`（只有 `running_*`）：换形态也要判是。"""
    stats_bn = {k: v for k, v in probe.MOSS_AE_FIXTURE.items() if not k.startswith("bn.")}
    stats_bn.update({"bn.running_mean": (32,), "bn.running_var": (32,),
                     "bn.num_batches_tracked": ()})
    facts = mvae.vae_facts(stats_bn)
    assert facts["bn_mode"] == "running_stats" and facts["missing"] == []
    assert mvae.vae_signature(stats_bn) and mvae.vae_kind(stats_bn) == "image"


def test_moss_ae_negative_audio_and_video_markers():
    """音频入口投影 `dec_in_proj` 是硬标记（判否）；5D 权形本身不判否（Flux2 downsampler）。"""
    audio = dict(probe.MOSS_AE_FIXTURE)
    audio["dec_in_proj.weight"] = (32, 32)
    facts = mvae.vae_facts(audio)
    assert facts["has_dec_in_proj"]
    assert mvae.vae_kind(audio) == "audio"
    assert not mvae.vae_signature(audio)
    video = dict(probe.MOSS_AE_FIXTURE)
    video["encoder.downsampling.0.weight"] = (32, 32, 1, 1, 1)
    facts5 = mvae.vae_facts(video)
    assert facts5["has_5d"] and facts5["conv_dims"] == [4, 5]
    assert mvae.vae_signature(video) and mvae.vae_kind(video) == "image"


def test_moss_ae_negative_wrong_conv_shapes():
    """Flux.1 形 AE（quant 32→32 / 16→16）撞不开 MOSS 的宽度档。"""
    flux1 = dict(probe.MOSS_AE_FIXTURE)
    flux1["quant_conv.weight"] = (32, 32, 1, 1)
    flux1["post_quant_conv.weight"] = (16, 16, 1, 1)
    facts = mvae.vae_facts(flux1)
    assert facts["shape_mismatch"]
    assert not mvae.vae_signature(flux1)


@pytest.mark.disk
def test_moss_ae_control_families_negative():
    """官方 AE = `flux2-vae*`（模板 `VAELoader`）必须判**是**；其余对照件必须判否。"""
    for label, rel in probe.VAE_FILES.items():
        path = _need(probe.ROOT / rel, label)
        shapes = registry.header_shapes(path)
        if label.startswith("MOSS") or label.startswith("flux2"):
            assert mvae.vae_signature(shapes), label
            assert mvae.vae_kind(shapes) == "image", label
            continue
        facts = mvae.vae_facts(shapes)
        assert not mvae.vae_signature(shapes), label
        assert facts["bn_mode"] is None or label.startswith("moss"), label


# ---- LoRA：签名两形 + 配对/融合落点 + 负标记 ----

_LORA_TAILS = keymap.MOSS_LORA_TARGETS


def _lora_keys_diffusers(layers=(0, 1), tails=_LORA_TAILS):
    keys = []
    for i in layers:
        for t in tails:
            base = f"diffusion_model.layers.{i}.{t}"
            keys += [base + ".lora_A.weight", base + ".lora_B.weight"]
    return keys


def _lora_keys_kohya():
    keys = []
    for t in ("q", "k", "v", "o", "qkv", "ffn_up", "ffn_gate", "ffn_up_gate", "ffn_down"):
        base = f"lora_unet_layers_0_proj_{t}"
        keys += [base + ".A", base + ".B", base + ".alpha"]
    return keys


def _pair_keys(bases, prefix="transformer_blocks.0."):
    keys = []
    for t in bases:
        base = prefix + t
        keys += [base + ".lora_A.weight", base + ".lora_B.weight"]
    return keys


def test_moss_lora_signature_two_forms():
    """点号形（diffusers，本机 4 发）与 kohya 平铺形（本机 1 发）都要认。"""
    diffusers, kohya = _lora_keys_diffusers(), _lora_keys_kohya()
    assert mlora.lora_signature(diffusers)
    assert mlora.lora_signature(kohya)
    pairs = mlora.moss_lora_pairs(diffusers)
    assert len(pairs) == 2 * len(_LORA_TAILS)
    assert {v["target"] for v in pairs.values()} == set(_LORA_TAILS)
    assert {v["layer"] for v in pairs.values()} == {0, 1}
    assert all(v["form"] == "diffusers" for v in pairs.values())
    assert all(v["alpha"] is None for v in pairs.values())   # 无 alpha 键 = scale 1.0
    q = pairs["diffusion_model.layers.0.proj.q"]
    assert q["merge"] == ("proj.qkv", mlora.FUSED_SEGMENT_ORDER, 0)
    assert q["param"] == "layers.0.proj.q.weight"
    assert pairs["diffusion_model.layers.0.proj.ffn_up"]["merge"] == \
        ("proj.ffn_up_gate", mlora.FUSED_SEGMENT_ORDER, 0)
    assert pairs["diffusion_model.layers.0.proj.o"]["merge"] is None
    kohya_pairs = mlora.moss_lora_pairs(kohya)
    assert len(kohya_pairs) == len(_LORA_TAILS)
    assert all(v["form"] == "kohya" and v["alpha"] for v in kohya_pairs.values())
    assert all(v["layer"] == 0 for v in kohya_pairs.values())


def test_moss_lora_signature_rejects_foreign_and_unknown_targets():
    """负标记是硬门槛：Z-Image / Q21 的层内键、表外目标都不能判进 MOSS。"""
    assert not mlora.lora_signature(_pair_keys(("attn.to_q", "attn.to_k", "attn.to_v")))
    assert not mlora.lora_signature(_pair_keys(("attn.to_q", "attn.to_k"), prefix="layers.0."))
    assert not mlora.lora_signature(_pair_keys(("feed_forward.w1", "feed_forward.w2"),
                                              prefix="layers.0."))
    assert not mlora.lora_signature(_lora_keys_diffusers(layers=(0,),
                                                        tails=("proj.zzz", "proj.www")))
    assert mlora.moss_lora_param("layers.0.proj.zzz") is None
    assert mlora.moss_lora_param("layers.0.proj.q")["target"] == "proj.q"


def _write_lora(path, specs):
    tensors = {}
    for base, (rank, dim_in, dim_out) in specs.items():
        tensors[base + ".lora_A.weight"] = torch.zeros(rank, dim_in)
        tensors[base + ".lora_B.weight"] = torch.zeros(dim_out, rank)
    save_file(tensors, str(path))


def test_moss_lora_width_enforcement(tmp_path):
    """宽度对账是硬判据：A 行宽 / B 行数逐条对 `MOSS_LORA_WIDTH`，对不上进 `width_mismatch`。"""
    specs = {f"diffusion_model.layers.{i}.{t}": (4, w[1], w[0])
             for i in (0, 1) for t, w in keymap.MOSS_WIDTHS.items()}
    ok = tmp_path / "moss_lora_ok.safetensors"
    bad = tmp_path / "moss_lora_bad.safetensors"
    _write_lora(ok, specs)
    broken = dict(specs)
    broken["diffusion_model.layers.0.proj.ffn_up_gate"] = (4, keymap.MOSS_HIDDEN, 4096)
    _write_lora(bad, broken)
    rep = mlora.read_moss_lora_header(ok)
    assert rep["signature"]
    assert rep["mapped"] == rep["pairs"] and rep["unmapped"] == []
    assert rep["width_mismatch"] == []
    assert rep["ranks"] == {"4": len(specs)}
    assert rep["forms"] == {"diffusers": len(specs)}
    assert rep["prefix"] == "diffusion_model."
    assert rep["layers"] == 2 and rep["layer_range"] == [0, 1]
    assert rep["alpha_keys"] == 0
    assert rep["fused_targets"] == {"proj.qkv": 6, "proj.ffn_up_gate": 4}
    assert rep["fused_segment_order"] == mlora.FUSED_SEGMENT_ORDER
    dit_header = {f"layers.{i}.{t}.weight": (1,) for i in (0, 1)
                  for t in _LORA_TAILS if t not in ("proj.q", "proj.k", "proj.v")}
    rep2 = mlora.read_moss_lora_header(ok, dit_header=dit_header)
    assert rep2["dit_targets_present"] == len(specs) - 6   # 融合 qkv：拆开的 q/k/v 无裸键可落
    rep3 = mlora.read_moss_lora_header(bad)
    assert len(rep3["width_mismatch"]) == 1
    assert rep3["width_mismatch"][0]["tail"] == "layers.0.proj.ffn_up_gate"
    assert rep3["width_mismatch"][0]["expected"] == [keymap.MOSS_HIDDEN, keymap.MOSS_UP_GATE_WIDTH]


def test_moss_lora_widths_single_source():
    """宽度表只有一份：LoRA 侧 = keymap 的 (out,in) 换算，不另抄字面量。"""

# ---- 条件件真件面：官方工作流用的 TE 本机有件；Flux2 AE 是近邻不是 MOSS AE ----

TE_REAL = probe.ROOT / "text_encoders" / "qwen3.5_9b_int8_convrot.safetensors"
FLUX2_AE = probe.ROOT / "vae" / "flux2-vae_small.safetensors"


@pytest.mark.disk
def test_moss_te_real_file_matches_anatomy():
    """官方工作流（CLIPLoader type=`moss_image`）用的 TE 本机有件：v5 / 32 层 / hidden 4096 / vocab 248320。"""
    path = _need(TE_REAL, "MOSS 工作流 TE")
    facts = mte.read_moss_te_header(path)
    assert mte.te_signature(registry.header_shapes(path)) is True
    assert facts["layout"] == "v5" and facts["n_layers"] == 32 and facts["layers"] == [0, 31]
    assert facts["hidden"] == 4096 and facts["hidden_ok"] is True
    assert facts["vocab"] == 248320 and facts["missing"] == []
    assert facts["has_linear_attn"] and facts["has_visual_tower"] and facts["has_mtp"]
    # 装载位已开（M10c）：剩下的 blocker 是视觉塔无消费者（参图条件路），不是"装不进去"
    assert facts["loadable"] is True and facts["blockers"] == list(mte.TE_LOAD_BLOCKERS)
    assert mte.TE_TEXT_HIDDEN == 4096


@pytest.mark.disk
def test_moss_ae_official_file_is_flux2_small():
    """官方模板的 `VAELoader` = `flux2-vae_small.safetensors`：本机有件、签名判是、BN 是 running_stats 档。"""
    path = _need(FLUX2_AE, "官方 MOSS AE（flux2-vae_small）")
    shapes = registry.header_shapes(path)
    facts = mvae.vae_facts(shapes)
    assert mvae.vae_signature(shapes) is True and mvae.vae_kind(shapes) == "image"
    assert facts["latent_channels"] == 32 and facts["packed_channels"] == 64
    assert facts["quant_conv"] == [64, 64, 1, 1] and facts["post_quant_conv"] == [32, 32, 1, 1]
    assert facts["bn_mode"] == "running_stats" and facts["missing"] == []
    # 识别对上了、装载位也开（builder + BN 已通）：VAE 角色是真的能装了
    assert facts["loadable"] is True and facts["blockers"] == list(mvae.VAE_LOAD_BLOCKERS)
    assert mvae.VAE_LOADABLE is True



# ---- VAE 接线：`vae` 角色装载 -> 空潜变量 -> 解码（16x 链）----

@pytest.mark.heavy
@pytest.mark.disk
def test_moss_vae_role_prepare_latent_and_decode():
    """家族接线：`load_assets(vae)` -> `prepare_latent` -> `decode`：形状链、有限值、逐位复现。"""
    path = _need(probe.ROOT / "vae" / "flux2-vae_small.safetensors", "Flux2 AE")
    assets = moss_family.load_assets({"vae": str(path)}, device="cpu", roles=("vae",))
    assert assets["stats"]["vae"]["keys"] == 251
    req = GenerateRequest(prompt="", width=64, height=64, seed=11)
    x = moss_family.prepare_latent(assets, req, {}, "cpu", torch.float32)
    assert x.shape == (1, moss_family.LATENT_CHANNELS, 8, 8)     # 64/8（AE 格）
    assert moss_family.MOSS.latent.tokens(64, 64) == 16          # (64/8)² / 4（打包后 token）
    img = moss_family.decode(assets, x, req, "cpu", torch.float32)
    assert img.shape == (1, 3, 64, 64) and bool(torch.isfinite(img).all())
    # 同 seed 逐位复现；换 seed 变
    x2 = moss_family.prepare_latent(assets, req, {}, "cpu", torch.float32)
    assert torch.equal(x, x2)
    assert torch.equal(img, moss_family.decode(assets, x2, req, "cpu", torch.float32))
    other = moss_family.prepare_latent(assets, GenerateRequest(prompt="", width=64, height=64,
                                                               seed=12), {}, "cpu", torch.float32)
    assert not torch.equal(x, other)


def test_prepare_latent_requires_16_alignment():
    """官方模板：边长必须是 16 的倍数（AE /8 × patch 2）；40 先在格校验里被拒。"""
    req = GenerateRequest(prompt="", width=40, height=64, seed=0)
    with pytest.raises(EngineError) as exc:
        moss_family.prepare_latent({}, req, {}, "cpu", torch.float32)
    assert exc.value.code == "size_not_aligned"

    assert mlora.MOSS_LORA_TARGETS is keymap.MOSS_LORA_TARGETS
    assert mlora.MOSS_LORA_WIDTH == {t: (w[1], w[0]) for t, w in keymap.MOSS_WIDTHS.items()}
    assert mlora.MOSS_LORA_FUSED is keymap.MOSS_FUSED_SEGMENTS
    assert mlora.FUSED_SEGMENT_ORDER.startswith("verified")
    assert "comfy/lora.py:359-369" in mlora.MOSS_LORA_SLICE_EVIDENCE
    assert mlora.LORA_INJECT_READY is True
    assert mlora.MOSS_LORA_REJECT_TARGETS == ("proj.ffn_up", "proj.ffn_gate")


@pytest.mark.disk
def test_moss_lora_real_files_positive():
    dit = _need(MOSS_DIR / "moss_image_base_int8_convrot.safetensors", "MOSS base DiT")
    dit_shapes = registry.header_shapes(dit)
    for path in _need_dir(MOSS_LORA_DIR, "MOSS LoRA"):
        rep = mlora.read_moss_lora_header(path, dit_header=dit_shapes)
        assert rep["signature"], path.name
        assert rep["unmapped"] == [] and rep["mapped"] == rep["pairs"], path.name
        assert rep["width_mismatch"] == [], (path.name, rep["width_mismatch"][:2])
        assert rep["ranks"] and rep["targets"] and rep["forms"], path.name
        assert rep["prefix"] in ("", "diffusion_model.", "lora_unet_"), path.name
        assert rep["fused_segment_order"] == mlora.FUSED_SEGMENT_ORDER, path.name
        assert 0 < rep["dit_targets_present"] <= rep["pairs"], path.name
        # 本机事实：拆开形档（proj.q/k/v）有融合落点计数 -> 落进融合权重时目标键少于源键；
        # 融合形档（proj.qkv/ffn_up_gate 整块目标）无落点计数 -> 目标键数 = 对数
        if rep["fused_targets"]:
            assert rep["dit_targets_present"] < rep["pairs"], (path.name, rep["fused_targets"])
        else:
            assert set(rep["targets"]) == {"proj.qkv", "proj.o", "proj.ffn_up_gate",
                                           "proj.ffn_down"}, (path.name, rep["targets"])
        assert probe.fam_of(path, registry.lora_family) == "moss", path.name


@pytest.mark.disk
def test_moss_lora_fused_form_samples_exist_locally():
    """融合形 LoRA 样本本机已存在（拆开形落进 proj.qkv 的段序也已按源端映射取证）。

    真机事实（本机 `loras/MOSS`）：`moss_pussy_lora_v3.0_8steps`（rank 288，168 对带 alpha）
    与 `moss_pussy_lora_v3.0_face`（rank 32，零 alpha）目标键就是融合四件
    `proj.{qkv,o,ffn_up_gate,ffn_down}`、42 层全覆盖 -> 低秩对整块落在融合权重上，
    不需要段序假设；需要段序的是拆开形 `proj.{q,k,v}`（本机 5 发），落点 = 源端
    `comfy/lora.py:359-369` 的 MOSSImage 行切映射（`(proj.qkv, (0, i*third, third))`），
    等价性由 `tests/test_moss_lora.py` 的拆开形/融合形同权重前向逐位同钉死。
    """
    dit = _need(MOSS_DIR / "moss_image_base_int8_convrot.safetensors", "MOSS base DiT")
    dit_shapes = registry.header_shapes(dit)
    fused_files = []
    for path in _need_dir(MOSS_LORA_DIR, "MOSS LoRA"):
        rep = mlora.read_moss_lora_header(path, dit_header=dit_shapes)
        if "proj.qkv" in rep["targets"]:
            fused_files.append(path.name)
            assert rep["targets"]["proj.qkv"] == keymap.MOSS_LAYERS_MEASURED, path.name
            assert rep["pairs"] == 4 * keymap.MOSS_LAYERS_MEASURED, (path.name, rep["pairs"])
            assert rep["fused_targets"] == {} and rep["width_mismatch"] == [], path.name
    assert fused_files, "本机没有融合形 LoRA 样本（段序验收样本集为空）"
    assert mlora.FUSED_SEGMENT_ORDER.startswith("verified")     # 拆开形 -> 融合：源端映射已取证
    assert "comfy/lora.py:359-369" in mlora.MOSS_LORA_SLICE_EVIDENCE
    assert mlora.MOSS_FUSED_SEGMENT_ORDER_REF["proj.qkv"] == ("proj.q", "proj.k", "proj.v")
    assert mlora.MOSS_FUSED_SEGMENT_ORDER_EVIDENCE.startswith("reference:")


@pytest.mark.disk
def test_moss_lora_control_families_negative():
    for label, rel in probe.LORA_CONTROLS.items():
        path = _need(probe.ROOT / rel, label)
        shapes = registry.header_shapes(path)
        assert not mlora.lora_signature(shapes), label
        assert probe.fam_of(path, registry.lora_family) != "moss", label


# ---- 注册表：MOSS DiT 判族 + cfg 事实（header 反解，不载权重）----

@pytest.mark.disk
def test_moss_registry_dit_cfg_facts():
    dit = _need(MOSS_DIR / "moss_image_base_int8_convrot.safetensors", "MOSS base DiT")
    assert registry.family_of(dit, cache=False) == "moss"
    facts = FAMILIES["moss"].cfg_from_header(registry.header_shapes(dit))
    assert facts["family"] == "moss" and facts["status"] == "preview"
    assert facts["num_layers"] == keymap.MOSS_LAYERS_MEASURED
    assert facts["hidden_size"] == keymap.MOSS_HIDDEN
    assert facts["latent_channels"] == keymap.MOSS_LATENT_CHANNELS
    assert facts["not_ready_blockers"] == list(moss_family.NOT_READY_BLOCKERS)


# ---- 家族默认权重（M10 续）：三档必填角色点名、落盘、签名认得回本族 ----

@pytest.mark.disk
def test_moss_family_defaults_are_named_and_self_family():
    """家族默认 = 请求不给模型时 `resolve_models` 的落点：三档必须点名、在盘、签名回本族。

    真机故障口径（Neo-Studio 侧的「找不到默认模型」）：`ROLES` 不给 `default` 时，
    `registry.resolve_models` 在 `models={}` 上直接 `model_required` —— UI 没有任何可点的默认发；
    默认声明成别族的权重更阴（装载期才炸），所以解析期就按形状签名拦（`check_role_family` 同口径）。
    """
    req = GenerateRequest(family="moss", prompt="x", width=64, height=64)
    resolved = registry.resolve_models(req, FAMILIES["moss"])       # models={} = 全靠家族默认
    assert set(resolved) == {"dit", "te", "vae"}, sorted(resolved)
    for role, path in resolved.items():
        assert path.is_file(), (role, path)
    assert probe.fam_of(resolved["dit"], registry.family_of) == "moss"
    assert probe.fam_of(resolved["te"], registry.te_family) == "moss"
    assert probe.fam_of(resolved["vae"], registry.vae_family) == "moss"
    # 请求出厂档 quant="int8" 与默认 DiT 的 header 码制同源（resolve_models 内已执法，这里点名事实）
    assert FORM_QUANT[registry.quant_form_of(resolved["dit"])] == req.quant
    # manifest 是前端选择器唯一的事实源：三档默认要随表出门（「自动（家族默认）」要点名到文件）
    roles = {r["role"]: r for r in manifest()["families"]["moss"]["roles"]}
    for role in ("dit", "te", "vae"):
        assert roles[role]["default"] == Path(resolved[role]).name, role

