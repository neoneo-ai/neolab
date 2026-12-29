"""Z-Image 的 header 侧单测（M-Z1）：判族签名、逐键归类、骨架反解、形状对账。

口径与 `scripts/spike/zimage_dit_check.py` 一条线，不另起炉灶：
  · 正例 = 本机真件（`F:/models/diffusion_models/zimage` 的 int8 / fp8 / bf16），不在本机 skip；
  · 负例 = 同骨架控制族（MOSS 同为 `layers.N` 前缀，层内是 `proj.*`；Krea2 / Flux2-Klein /
    MiniMaxH3 的 DiT 与 Qwen3.5 文本塔）。判族零命中在注册表里是显式 `family_unsupported`
    （不是"返回别的族名"）—— `x_embedder.weight` 在 QwenImage / MOSS / FLUX 系里都在，
    单靠它认家族必串家族，所以负例是判族面的主验收。
  · 合成件 = 骨架必需键逐条摆出来（CPU 就能跑，钉住 `classify_zimage_dit` / `zimage_dit_arch`
    的读法，以及"看得见但不归类 = unmapped 明账"这条口径）。
全程只读 header，不载权重、不要 GPU（没有任何 `gpu` 标记）。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import neolab.families  # noqa: F401  import 即注册
from neolab.core import registry
from neolab.families import z_image as zf
from neolab.errors import EngineError
from neolab.parts.z_image import dit as zdit
from neolab.parts.z_image import keymap as zk
from neolab.quant.header import read_header

MODELS = registry.MODEL_ROOT          # 模型根派生（不钉死机器盘符位）
ZIMAGE_DIR = MODELS / "diffusion_models" / "zimage"
POS_FILES = (ZIMAGE_DIR / "z_image_turbo_int8_convrot.safetensors",
             ZIMAGE_DIR / "z_image_turbo_bf16.safetensors",
             ZIMAGE_DIR / "NS/ZIT-NSW_Photorealistic_90_fp8.safetensors")
CONTROLS = {
    "moss_dit": "diffusion_models/MOSS/moss_image_base_int8_convrot.safetensors",
    "krea2_dit": "diffusion_models/Krea2/krea2_turbo_int8_convrot.safetensors",
    "flux2klein_dit": "diffusion_models/Flux2-Klein/flux-2-klein-base-9b.safetensors",
    "h3_dit": "diffusion_models/MiniMaxH3/minimax_h3_fl2va_int8_convrot.safetensors",
    "qwen_te": "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
}


def _need(path, label):
    if not path.is_file():
        pytest.skip(f"{label} 不在本机：{path}")
    return path


def _synth_keys(n_layers=30, refiners=2, pad=True, adaln_in_context=False):
    """骨架必需键逐条摆出来（层内尾巴 + 块外全局键 + pad 键）。"""
    keys = list(zk.ZIMAGE_GLOBAL_REQUIRED)
    keys += [f"layers.{i}.adaLN_modulation.0.bias" for i in range(n_layers)]
    if pad:
        keys += list(zk.ZIMAGE_PAD_KEYS)
    for i in range(n_layers):
        keys += [f"layers.{i}.{t}.weight" for t in zk.ZIMAGE_MAIN_REQUIRED]
    for i in range(refiners):
        keys += [f"noise_refiner.{i}.{t}.weight" for t in zk.ZIMAGE_MAIN_REQUIRED]
    tails = zk.ZIMAGE_MAIN_REQUIRED if adaln_in_context else zk.ZIMAGE_LAYER_REQUIRED
    for i in range(refiners):
        keys += [f"context_refiner.{i}.{t}.weight" for t in tails]
    return sorted(set(keys))


def _synth_shapes(n_layers=30, refiners=2):
    """本机真件的宽度档（`ZIMAGE_WIDTHS` 同源）摆成 header 形状表。"""
    sh = {"x_embedder.weight": (zk.ZIMAGE_DIM, zk.ZIMAGE_EMBED_IN),
          "cap_embedder.0.weight": (zk.ZIMAGE_CAP_FEAT_DIM,),
          "cap_embedder.1.weight": (zk.ZIMAGE_DIM, zk.ZIMAGE_CAP_FEAT_DIM),
          "t_embedder.mlp.0.weight": (zk.ZIMAGE_T_HIDDEN, zk.ZIMAGE_T_EMBED_DIM),
          "t_embedder.mlp.2.weight": (zk.ZIMAGE_T_EMBED_DIM, zk.ZIMAGE_T_HIDDEN),
          "final_layer.linear.weight": (zk.ZIMAGE_EMBED_IN, zk.ZIMAGE_DIM),
          "final_layer.adaLN_modulation.1.weight": (zk.ZIMAGE_DIM, zk.ZIMAGE_MOD_IN),
          "x_pad_token": (1, zk.ZIMAGE_DIM),
          "cap_pad_token": (1, zk.ZIMAGE_DIM)}
    for group, n, adaln in (("layers", n_layers, True), ("noise_refiner", refiners, True),
                            ("context_refiner", refiners, False)):
        for i in range(n):
            sh[f"{group}.{i}.attention.qkv.weight"] = (zk.ZIMAGE_DIM * 3, zk.ZIMAGE_DIM)
            sh[f"{group}.{i}.attention.out.weight"] = (zk.ZIMAGE_DIM, zk.ZIMAGE_DIM)
            sh[f"{group}.{i}.attention.q_norm.weight"] = (zk.ZIMAGE_HEAD_DIM,)
            sh[f"{group}.{i}.attention.k_norm.weight"] = (zk.ZIMAGE_HEAD_DIM,)
            sh[f"{group}.{i}.feed_forward.w1.weight"] = (zk.ZIMAGE_FFN_WIDTH, zk.ZIMAGE_DIM)
            sh[f"{group}.{i}.feed_forward.w2.weight"] = (zk.ZIMAGE_DIM, zk.ZIMAGE_FFN_WIDTH)
            sh[f"{group}.{i}.feed_forward.w3.weight"] = (zk.ZIMAGE_FFN_WIDTH, zk.ZIMAGE_DIM)
            for t in ("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"):
                sh[f"{group}.{i}.{t}.weight"] = (zk.ZIMAGE_DIM,)
            if adaln:
                sh[f"{group}.{i}.adaLN_modulation.0.weight"] = \
                    (zk.ZIMAGE_MOD_TOKENS * zk.ZIMAGE_DIM, zk.ZIMAGE_MOD_IN)
                sh[f"{group}.{i}.adaLN_modulation.0.bias"] = (zk.ZIMAGE_MOD_TOKENS * zk.ZIMAGE_DIM,)
    return sh


# ---- 正例：本机真件逐发（判族 + 零 unmapped + 形状对账 + 注册表）----

@pytest.mark.disk
@pytest.mark.parametrize("path", POS_FILES, ids=lambda p: p.name)
def test_real_zimage_dit_files_positive(path):
    path = _need(path, "Z-Image DiT")
    keys = list(read_header(path).keys())
    facts = zk.classify_zimage_dit(keys)
    assert zk.zimage_is_dit_keys(keys), path.name
    assert facts["unmapped"] == [], (path.name, facts["unmapped"][:3])
    assert facts["n_layers"] == zk.ZIMAGE_LAYERS_MEASURED, path.name
    # 真件档 = 裸键；repack 档（社区 fp8）整副带 `model.diffusion_model.` 前缀，逐键剥一样认
    assert set(facts["prefixes"]) <= {"", "model.diffusion_model."}, (path.name, facts["prefixes"])
    ok, bad = zk.zimage_dit_shape_ok(registry.header_shapes(path))
    assert ok and bad == [], (path.name, bad[:3])
    assert registry.family_of(path, cache=False) == "z_image", path.name


@pytest.mark.disk
def test_real_zimage_dit_cfg_from_header():
    path = _need(POS_FILES[1], "Z-Image bf16 DiT")
    cfg = zf.cfg_from_header(registry.header_shapes(path))
    assert cfg["family"] == "z_image" and cfg["status"] == zf.status
    assert cfg["dim"] == zk.ZIMAGE_DIM
    assert cfg["head_dim"] == zk.ZIMAGE_HEAD_DIM
    assert cfg["heads"] == zk.ZIMAGE_HEADS == cfg["kv_heads"]
    assert cfg["ffn_dim"] == zk.ZIMAGE_FFN_WIDTH
    assert cfg["layers"] == zk.ZIMAGE_LAYERS_MEASURED
    assert cfg["cap_feat_dim"] == zf.COND_WIDTH
    assert cfg["embed_in"] == zf.PACKED_CHANNELS
    assert cfg["in_channels"] == cfg["out_channels"] == zf.LATENT_CHANNELS
    assert cfg["patch"] == zf.PATCH
    assert cfg["pad_tokens_multiple"] == zf.PAD_MULTIPLE
    assert sum(cfg["axes_dims"]) == cfg["head_dim"]
    assert cfg["shift"] == zf.SHIFT and cfg["steps_default"] == zf.DEFAULT_STEPS
    assert cfg["cfg_scale_default"] == zf.CFG_MIN
    assert cfg["sampler"] == "euler" and cfg["scheduler"] == "simple"
    assert cfg["latent_channels"] == zf.LATENT_CHANNELS
    assert cfg["not_ready_stage"] == zf.NOT_READY_STAGE
    # keymap 侧的 cfg（`zimage_cfg_from_header`）是 header 反解的宽档视图，两处同源
    facts = zk.zimage_cfg_from_header(registry.header_shapes(path))
    assert facts["hidden_size"] == cfg["dim"] and facts["ffn_dim"] == cfg["ffn_dim"]
    assert facts["qkv_fused_width"] == zk.ZIMAGE_DIM * 3


@pytest.mark.disk
def test_real_int8_header_sidecars_are_counted_not_weights():
    """int8 件的附属键（`.weight_scale` / `.comfy_quant`）是 sidecar：不进骨架、不进 unmapped。"""
    path = _need(POS_FILES[0], "Z-Image int8 DiT")
    keys = list(read_header(path).keys())
    side = [k for k in keys if zk.zimage_is_sidecar(k)]
    assert side, "int8 件应带量化附属键"
    assert all(k.endswith((".weight_scale", ".weight_scale_2", ".comfy_quant")) for k in side[:5])
    facts = zk.classify_zimage_dit(keys)
    assert facts["unmapped"] == [] and facts["sidecars"]
    assert "layers.0.attention.qkv.weight" in keys


# ---- 负例：同骨架控制族不得判进 Z-Image ----

@pytest.mark.disk
@pytest.mark.parametrize("label", sorted(CONTROLS))
def test_control_families_are_not_zimage(label):
    path = _need(MODELS / CONTROLS[label], label)
    keys = list(read_header(path).keys())
    assert not zk.zimage_is_dit_keys(keys), label
    try:
        fam = str(registry.family_of(path, cache=False))
    except EngineError as exc:                      # 判族零命中 = 显式 `family_unsupported`
        fam = f"err:{exc.code}"
    assert fam != "z_image", (label, fam)
    assert fam in {"krea2", "moss", "minimax_h3", "qwen21", "err:family_unsupported"}, (label, fam)


def test_moss_shaped_keys_are_negative():
    """MOSS 与 Z-Image 同为 `layers.N` 前缀：层内是 `proj.*`，判族必须判否（层数窗挡不住它）。"""
    keys = list(zk.ZIMAGE_GLOBAL_REQUIRED) + list(zk.ZIMAGE_PAD_KEYS)
    keys += [f"layers.{i}.proj.{t}.weight" for i in range(30)
             for t in ("qkv", "o", "ffn_up_gate", "ffn_down")]
    keys += [f"layers.{i}.norm1.weight" for i in range(30)]
    facts = zk.classify_zimage_dit(keys)
    assert not zk.zimage_is_dit_keys(keys)
    # `adaLN_modulation.0` 是本族已知键形（全局必需键里带着），其余层内键全部进 unmapped 明账
    assert set(facts["unmapped"]) == {k for k in keys
                                      if k.startswith("layers.")
                                      and "adaLN_modulation" not in k}
    assert facts["n_layers"] == 30          # 层数窗对上，判否靠的是层内键形



def test_pad_tokens_is_the_zimage_interlock():
    """同骨架的 Lumina2 档没有 `x_pad_token`/`cap_pad_token`：这条互锁位必须挡住。"""
    assert zk.zimage_is_dit_keys(_synth_keys())
    assert not zk.zimage_is_dit_keys(_synth_keys(pad=False))


def test_context_refiner_with_adaln_is_negative():
    """`context_refiner` 带 adaLN = 非本族骨架口径（`modulation=False` 是前向硬约束）。"""
    assert zk.zimage_is_dit_keys(_synth_keys())
    assert not zk.zimage_is_dit_keys(_synth_keys(adaln_in_context=True))


def test_layer_count_window_is_enforced():
    assert zk.ZIMAGE_LAYERS[0] <= 30 <= zk.ZIMAGE_LAYERS[1]
    assert not zk.zimage_is_dit_keys(_synth_keys(n_layers=8))
    assert not zk.zimage_is_dit_keys(_synth_keys(n_layers=120))


# ---- 合成件：归类 / 反解 / 形状对账 / 前缀（CPU 全跑）----

def test_synth_classify_is_zero_unmapped():
    facts = zk.classify_zimage_dit(_synth_keys())
    assert facts["n_layers"] == 30 and facts["layers"] == list(range(30))
    assert facts["refiners"] == {"noise_refiner": [0, 1], "context_refiner": [0, 1]}
    assert facts["unmapped"] == []
    assert set(facts["global_keys"]) == {"x_embedder", "cap_embedder", "t_embedder",
                                         "final_layer", "x_pad_token", "cap_pad_token"}
    assert facts["prefix"] == ""
    assert zk.zimage_is_dit_keys(_synth_keys())


def test_synth_arch_roundtrip():
    arch = zdit.zimage_dit_arch(_synth_shapes())
    assert arch["dim"] == zk.ZIMAGE_DIM
    assert arch["heads"] == zk.ZIMAGE_HEADS and arch["kv_heads"] == zk.ZIMAGE_KV_HEADS
    assert arch["head_dim"] == zk.ZIMAGE_HEAD_DIM
    assert arch["ffn_dim"] == zk.ZIMAGE_FFN_WIDTH
    assert arch["layers"] == 30 and arch["noise_refiners"] == 2 and arch["context_refiners"] == 2
    assert arch["cap_feat_dim"] == zk.ZIMAGE_CAP_FEAT_DIM
    assert arch["in_channels"] == arch["out_channels"] == zk.ZIMAGE_LATENT_CHANNELS
    assert arch["embed_in"] == zk.ZIMAGE_EMBED_IN and arch["patch"] == zk.ZIMAGE_PATCH
    assert arch["mod_tokens"] == zk.ZIMAGE_MOD_TOKENS and arch["mod_in"] == zk.ZIMAGE_MOD_IN
    assert arch["pad_tokens_multiple"] == zk.ZIMAGE_PAD_MULTIPLE
    assert arch["time_scale"] == zk.ZIMAGE_TIME_SCALE
    assert sum(arch["axes_dims"]) == arch["head_dim"]
    assert arch["rope_theta"] == zk.ZIMAGE_ROPE_THETA and arch["norm_eps"] == zk.ZIMAGE_NORM_EPS
    assert arch["layer_ids"] == list(range(30))


def test_shape_ok_rejects_wrong_widths():
    """形状对账只看 `layers.0` / 块外锚点：改宽 = 显式对不上（装载期同一条执法）。"""
    shapes = _synth_shapes()
    shapes["layers.0.attention.qkv.weight"] = (zk.ZIMAGE_DIM * 2, zk.ZIMAGE_DIM)
    ok, bad = zk.zimage_dit_shape_ok(shapes)
    assert not ok
    assert [row[0] for row in bad] == ["layers.0.attention.qkv.weight"]
    assert bad[0][2] == (zk.ZIMAGE_DIM * 3, zk.ZIMAGE_DIM)
    shapes2 = _synth_shapes()
    shapes2["x_pad_token"] = (1, zk.ZIMAGE_DIM + 128)
    ok2, bad2 = zk.zimage_dit_shape_ok(shapes2)
    assert not ok2 and bad2[0][0] == "x_pad_token"


def test_shape_facts_accepts_header_entries():
    """`registry.header_shapes` 给的是 `{shape, dtype}` 条目，`zimage_shape_facts` 要吃得下。"""
    entries = {k: {"shape": v, "dtype": "BF16"} for k, v in _synth_shapes().items()}
    ok, bad = zk.zimage_dit_shape_ok(entries)
    assert ok and bad == []
    assert zk.zimage_shape_facts(entries)["layers.0.attention.qkv.weight"] == \
        (zk.ZIMAGE_DIM * 3, zk.ZIMAGE_DIM)
    assert all(not zk.zimage_is_sidecar(k) for k in entries)


def test_unseen_keys_land_in_unmapped_not_silently_dropped():
    keys = _synth_keys() + ["norm_final.weight", "layers.0.attention.qkv.weight_scale",
                            "somebrand.adapter.weight"]
    facts = zk.classify_zimage_dit(keys)
    assert "norm_final.weight" in facts["unmapped"]
    assert "somebrand.adapter.weight" in facts["unmapped"]
    assert zk.zimage_is_sidecar("layers.0.attention.qkv.weight_scale")
    assert facts["sidecars"].get("weight_scale") == 1
    # 探测层容忍：unmapped 不影响"像不像本族"，装载层（`load_z_image_dit`）才是硬闸门
    assert zk.zimage_is_dit_keys(keys)


def test_prefix_stripping_is_per_key():
    """同一键集里裸键与 `model.diffusion_model.` 混着也要认（repack 产物的口径）。"""
    keys = _synth_keys()
    half = len(keys) // 2
    mixed = [k if i < half else "model.diffusion_model." + k for i, k in enumerate(keys)]
    facts = zk.classify_zimage_dit(mixed)
    assert set(facts["prefixes"]) == {"", "model.diffusion_model."}
    assert facts["unmapped"] == []
    assert zk.zimage_is_dit_keys(mixed)
    bare = set(zk.zimage_bare_keys(mixed))
    assert bare == set(zk.zimage_bare_keys(keys))
    assert all(not k.startswith("model.diffusion_model.") for k in bare)
    assert zk.zimage_is_sidecar("model.diffusion_model.x_embedder.weight_scale")
    assert not zk.zimage_is_sidecar("model.diffusion_model.x_embedder.weight")
    assert zk.zimage_dit_prefix(mixed) == ""      # 混前缀时不承诺单前缀


def test_ffn_width_rule_is_source_aligned():
    """FFN 内宽 = `256 * ceil((8/3 * dim) / 256)`（`model.py:206-208`），不是 8/3 直乘。"""
    assert zdit.zimage_ffn_width(zk.ZIMAGE_DIM) == zk.ZIMAGE_FFN_WIDTH
    for dim in (1000, 96, 3072):
        w = zdit.zimage_ffn_width(dim)
        assert w % 256 == 0 and w >= (8.0 / 3.0) * dim, (dim, w)


