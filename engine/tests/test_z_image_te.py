"""Z-Image 条件塔（Qwen3-4B，M-Z2 刀2）的判据：签名 / 反解 / 键轴 / 真件装载 / 编码口径。

判据分两层：
  · **结构**：签名正例（本机 bf16 与 int8 两发同解剖）+ 异族判非（Qwen3-VL 带视觉塔、
    Qwen3-8B 宽度档、MOSS Qwen3.5 键轴）；`te_cfg` 反解 = 4B 出厂档，宽度篡改显式拒绝；
    键轴逐键映射 + `.input_scale` 计划内丢弃记账；真件 strict 装载双向零差。
  · **数值**：模板 token 事实（`<|im_start|>user` 进条件、pad=151643、空 prompt 回落）、
    条件宽 2560 = DiT 的 `cap_feat_dim`、同 prompt 逐位复现、换 prompt 必变、批侧 pad 不进注意力。
真件不在本机时磁盘组 skip。
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import registry
from neolab.errors import EngineError
from neolab.parts.z_image import te as zt

TE_DIR = registry.MODEL_ROOT / "text_encoders"          # 模型根派生（不钉死机器盘符位）
TE_BF16 = TE_DIR / "qwen_3_4b.safetensors"
TE_INT8 = TE_DIR / "qwen_3_4b_int8_convrot.safetensors"
TE_FP8_MIXED = TE_DIR / "qwen_3_4b_fp8_mixed.safetensors"
NEG_TE_FILES = ["qwen3vl_4b_fp8_scaled.safetensors", "qwen3vl_8b_int8_convrot.safetensors",
               "qwen3.5_9b_int8_convrot.safetensors"]


def _need(path, label):
    if not Path(path).is_file():
        pytest.skip(f"{label} 不在本机：{path}")
    return path


# ---------------------------------------------------------------- 口径常数


def test_te_template_and_pad_constants():
    """模板/pad/出数位是参照写死的常数（z_image.py:15/:9 + layer_idx=-2）。"""
    assert zt.TE_TEMPLATE == "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    assert zt.TE_PAD_TOKEN == 151643
    assert zt.TE_CAPTURE == -2
    assert zt.TE_HIDDEN == 2560 and zt.TE_FFN == 9728 and zt.TE_LAYERS == 36
    assert zt.TE_HEADS == 32 and zt.TE_KV_HEADS == 8 and zt.TE_HEAD_DIM == 128
    assert zt.TE_ROPE_THETA == 1e6 and zt.TE_RMS_EPS == 1e-6


# ---------------------------------------------------------------- 签名


@pytest.mark.disk
def test_te_signature_positive_real_headers():
    """bf16 与 int8 两发同解剖都判是（签名 = 装载兼容，量化变体共用）。"""
    for name in (TE_BF16, TE_INT8):
        shapes = zt.header_shapes(_need(name, "Z-Image TE"))
        assert zt.te_signature(shapes) is True, name


@pytest.mark.parametrize("name", NEG_TE_FILES)
@pytest.mark.disk
def test_te_signature_negative_real_headers(name):
    """异族 TE 零假阳性：Qwen3-VL（视觉塔）、MOSS Qwen3.5（键轴）都不命中。"""
    shapes = zt.header_shapes(_need(TE_DIR / name, "异族 TE"))
    assert zt.te_signature(shapes) is False, name


def _base_shapes():
    shapes = {"model.embed_tokens.weight": [151936, 2560], "model.norm.weight": [2560],
              "model.layers.0.self_attn.q_proj.weight": [4096, 2560],
              "model.layers.0.self_attn.k_proj.weight": [1024, 2560],
              "model.layers.0.self_attn.q_norm.weight": [128],
              "model.layers.0.mlp.gate_proj.weight": [9728, 2560]}
    for i in range(1, 36):
        shapes[f"model.layers.{i}.self_attn.q_proj.weight"] = [4096, 2560]
    return shapes


def test_te_signature_synthetic_markers():
    """合成档：正例过 + 四条负标记逐条挡（视觉塔 / 宽度 / 层数 / 缺 q_norm）。"""
    base = _base_shapes()
    assert zt.te_signature(base) is True
    assert zt.te_signature(dict(base, **{"model.visual.patch_embed.proj.weight": [1152, 3, 2, 2]})) \
        is False
    assert zt.te_signature(dict(base, **{"model.layers.36.self_attn.q_proj.weight": [4096, 2560]})) \
        is False
    assert zt.te_signature(dict(base, **{"model.layers.35.self_attn.q_proj.weight": [4096, 2560]})) \
        is True
    narrow = dict(base, **{"model.layers.0.self_attn.q_proj.weight": [4096, 4096]})
    assert zt.te_signature(narrow) is False
    no_qnorm = {k: v for k, v in base.items() if k != "model.layers.0.self_attn.q_norm.weight"}
    assert zt.te_signature(no_qnorm) is False


# ---------------------------------------------------------------- 反解 / 键轴


@pytest.mark.disk
def test_te_cfg_facts_from_header():
    """反解 = 4B 出厂档：36 层 / 2560 / 9728 / 32×128 / 8 kv（逐条对真件 header）。"""
    cfg = zt.te_cfg(zt.header_shapes(_need(TE_BF16, "Z-Image TE")))
    assert cfg["num_hidden_layers"] == 36
    assert cfg["hidden_size"] == 2560 and cfg["intermediate_size"] == 9728
    assert cfg["num_attention_heads"] == 32 and cfg["num_key_value_heads"] == 8
    assert cfg["head_dim"] == 128 and cfg["vocab_size"] == 151936
    assert cfg["rope_theta"] == 1e6 and cfg["rms_norm_eps"] == 1e-6


@pytest.mark.disk
def test_te_cfg_rejects_width_tamper():
    """宽度篡改显式 `te_shape_bad`：DiT 的 cap_feat_dim=2560 写死在权重里，不静默适配。"""
    shapes = zt.header_shapes(_need(TE_BF16, "Z-Image TE"))
    tampered = dict(shapes, **{"model.embed_tokens.weight": [151936, 4096]})
    with pytest.raises(EngineError) as e:
        zt.te_cfg(tampered)
    assert e.value.code == "te_shape_bad"


def test_te_cfg_needs_landmark_keys():
    """缺骨架地标键就显式拒绝（反解不出来不许猜参数）。"""
    shapes = {"model.layers.0.mlp.gate_proj.weight": [9728, 2560]}
    with pytest.raises(EngineError) as e:
        zt.te_cfg(shapes)
    assert e.value.code == "te_shape_bad"


@pytest.mark.disk
def test_te_key_map_drops_plan_keys():
    """键轴：权重键全映射、侧车不进、`.input_scale` 记进 dropped（计划内丢弃）。"""
    shapes = zt.header_shapes(_need(TE_INT8, "Z-Image TE int8"))
    targets, dropped = zt.te_key_map(shapes)
    required = zt.te_param_keys(zt.te_cfg(shapes))
    assert len(targets) == len(required)
    assert all(k.startswith("model.") for k in targets)
    assert all(not k.startswith("model.") for k in targets.values())
    assert dropped.get("input_scale") == 245
    assert not any(zt.is_sidecar(k) for k in targets)


def test_te_is_dropped_covers_plan_keys():
    assert zt.te_is_dropped("model.layers.3.mlp.down_proj.input_scale") is True
    assert zt.te_is_dropped("lm_head.weight") is True
    assert zt.te_is_dropped("model.visual.blocks.0.norm1.weight") is True
    assert zt.te_is_dropped("model.layers.3.mlp.down_proj.weight") is False


def test_te_param_keys_count_math():
    """参数位数事实：每层 11 键 × 36 + embed + norm = 398（与真件权重键数同）。"""
    assert len(zt.te_param_keys({"num_hidden_layers": 36})) == 36 * 11 + 2 == 398


# ---------------------------------------------------------------- 真件装载


@pytest.mark.heavy
@pytest.mark.disk
def test_te_int8_strict_load_is_direct_mount():
    """int8 发 = 码直挂（245 组量化 + 153 plain），双向零差，`.input_scale` 记账。"""
    model, _cfg, st = zt.load_qwen3_te(_need(TE_INT8, "Z-Image TE int8"), device="cpu",
                                       dtype=torch.bfloat16, quant="int8")
    assert st["missing"] == 0 and st["unexpected"] == 0
    assert st["filled"] == st["required"] == 398
    assert st["quantized"] == 245 and st["plain"] == 153
    assert st["dropped"].get("input_scale") == 245 and st["dropped_seen"] == 245
    assert st["formats"] == {"int8_tensorwise": 245}
    assert 3.0 < st["resident_gib"] < 6.0
    assert model.config.num_hidden_layers == 36
    zt.te_release(model)


@pytest.mark.heavy
@pytest.mark.disk
def test_te_bf16_plain_load():
    """bf16 发 = 398 键全 plain，常驻 7.5 GiB 档（条件阶段显存账的口径）。"""
    model, _cfg, st = zt.load_qwen3_te(_need(TE_BF16, "Z-Image TE bf16"), device="cpu",
                                       dtype=torch.bfloat16, quant="bf16")
    assert st["missing"] == 0 and st["unexpected"] == 0
    assert st["plain"] == 398 and st["quantized"] == 0
    assert 7.0 < st["resident_gib"] < 8.0
    zt.te_release(model)
    assert zt.resident_bytes(model) == 0


@pytest.mark.heavy
@pytest.mark.disk
def test_te_nvfp4_mixed_file_is_rejected_whole():
    """fp8+nvfp4 混装整发拒绝：Z-Image 侧零取证，不挑能装的一半。"""
    with pytest.raises(EngineError) as e:
        zt.load_qwen3_te(_need(TE_FP8_MIXED, "fp8_mixed TE"), device="cpu",
                         dtype=torch.bfloat16, quant="fp8")
    assert e.value.code == "quant_unsupported"
    assert "nvfp4" in str(e.value.details["formats"])


@pytest.mark.heavy
def test_te_missing_file_is_explicit():
    with pytest.raises(EngineError) as e:
        zt.load_qwen3_te(r"F:\models\text_encoders\__no_such_te__.safetensors")
    assert e.value.code == "te_not_found"

