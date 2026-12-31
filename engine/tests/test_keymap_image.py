"""keymap_image 覆盖测试（纯函数，不读权重文件）。

键集来自 reports/keys_m5.json（a1 解剖产物，折叠键 .N.）。断言口径：
映射后的目标键集合必须**恰好**等于模板键集合（DiT 允许 gate_up 拆二，
TE 允许 te_4b 缺 lm_head）。
"""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.quant.anatomy import read_header  # noqa: E402
from neolab.parts.q21.keymap import (  # noqa: E402
    GATE_UP, VAE_EXTRA_TAILS, collapse, fit_shape, is_sidecar, map_dit_keys, map_te_keys,
    map_vae_key, map_vae_keys, split_gate_up,
)

REPORT = Path(__file__).resolve().parent.parent / "reports" / "keys_m5.json"
# 证据件在收集期真读盘，缺件 = 整模块红。spike 目录已不入库（.gitignore
# `engine/scripts/spike/`），再生器 `scripts/spike/m5_keys.py` 随之离线 —— 缺件跳过，
# 不假装证据在本机。
if not REPORT.is_file():
    pytest.skip(f"keymap fixture 不在本机：{REPORT}", allow_module_level=True)
_FILES = json.loads(REPORT.read_text(encoding="utf-8"))["files"]


def weight_keys(label):
    """权重文件的真实键（去量化附属键）；折叠键反推会丢下标（resample.1），故直读 header。"""
    path = Path(_FILES[label]["path"])
    if not path.exists():
        pytest.skip(f"权重文件不在本机：{path}")
    header, _, _ = read_header(path)
    return [k for k in header if k != "__metadata__" and not is_sidecar(k)]


def tmpl_keys(ctor, **cfg):
    """小尺寸模板（层数 2）的折叠键集——与全尺寸模板键名一致，CPU 秒级。"""
    model = ctor(**cfg)
    return {collapse(k) for k in model.state_dict()}


def dit_template():
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel

    return tmpl_keys(QwenImage21Transformer2DModel, num_layers=2)


def te_template():
    from transformers.models.qwen3_vl.configuration_qwen3_vl import (
        Qwen3VLConfig,
        Qwen3VLTextConfig,
        Qwen3VLVisionConfig,
    )
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

    text = Qwen3VLTextConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                             tie_word_embeddings=False)
    vision = Qwen3VLVisionConfig(depth=2, hidden_size=16, intermediate_size=32, out_hidden_size=16,
                                 num_position_embeddings=4, patch_size=16, temporal_patch_size=2,
                                 in_channels=3, spatial_merge_size=2, deepstack_visual_indexes=[1])
    return tmpl_keys(Qwen3VLForConditionalGeneration,
                     config=Qwen3VLConfig(text_config=text, vision_config=vision))


def test_dit_full_coverage():
    comfy = weight_keys("q21_dit")
    tmpl = dit_template()
    mapped = map_dit_keys(comfy)
    targets = {collapse(t) for _, t in mapped if t is not None}
    assert not [k for k, t in mapped if t is None], "DiT 不应有未映射键"
    assert targets == tmpl, sorted(targets ^ tmpl)
    pairs = map_dit_keys(["transformer_blocks.7.img_mlp.gate_up.weight"])
    assert {t for _, t in pairs} == {
        "transformer_blocks.7.img_mlp.proj.weight",
        "transformer_blocks.7.img_mlp.gate_layer.weight",
    }
    # 控制网 control_blocks 共用同一条拆分规则（前半 = gate_layer）
    assert map_dit_keys(["control_blocks.3" + GATE_UP])[0][1].endswith("img_mlp.gate_layer.weight")


def test_vae_full_coverage():
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21

    for label, ctor in (("vae_qwen", AutoencoderKLQwenImage), ("vae_q21", AutoencoderKLQwenImage21)):
        keys = weight_keys(label)
        pairs = map_vae_keys(keys)
        unmapped = sorted(collapse(k) for k, t in pairs if t is None)
        targets = {collapse(t) for _, t in pairs if t is not None}
        tmpl = tmpl_keys(ctor)
        assert set(unmapped) <= {collapse(k) for k in VAE_EXTRA_TAILS}, (label, unmapped[:6])
        assert targets == tmpl, (label, sorted(targets ^ tmpl))


def test_vae_rules():
    cases = {
        # 根层量化侧层
        "conv1.weight": "quant_conv.weight",
        "conv2.bias": "post_quant_conv.bias",
        # 进出
        "encoder.conv1.weight": "encoder.conv_in.weight",
        "encoder.head.0.gamma": "encoder.norm_out.gamma",
        "encoder.head.2.bias": "encoder.conv_out.bias",
        "decoder.conv1.bias": "decoder.conv_in.bias",
        "decoder.head.2.weight": "decoder.conv_out.weight",
        # middle：[resnet, attn, resnet]
        "encoder.middle.0.residual.3.gamma": "encoder.mid_block.resnets.0.norm2.gamma",
        "encoder.middle.1.to_qkv.weight": "encoder.mid_block.attentions.0.to_qkv.weight",
        "decoder.middle.2.residual.6.bias": "decoder.mid_block.resnets.1.conv2.bias",
        # 1.0 编码器扁平索引；1.0 解码器 4 槽一组
        "encoder.downsamples.5.time_conv.weight": "encoder.down_blocks.5.time_conv.weight",
        "encoder.downsamples.3.shortcut.weight": "encoder.down_blocks.3.conv_shortcut.weight",
        "decoder.upsamples.3.resample.1.weight": "decoder.up_blocks.0.upsamplers.0.resample.1.weight",
        "decoder.upsamples.11.time_conv.bias": "decoder.up_blocks.2.upsamplers.0.time_conv.bias",
        "decoder.upsamples.4.shortcut.bias": "decoder.up_blocks.1.resnets.0.conv_shortcut.bias",
        # 2.1 嵌套两级
        "encoder.downsamples.2.downsamples.1.residual.2.weight": "encoder.down_blocks.2.resnets.1.conv1.weight",
        "encoder.downsamples.1.downsamples.2.time_conv.bias": "encoder.down_blocks.1.downsampler.time_conv.bias",
        "decoder.upsamples.0.upsamples.3.time_conv.weight": "decoder.up_blocks.0.upsampler.time_conv.weight",
        "decoder.upsamples.2.upsamples.0.shortcut.weight": "decoder.up_blocks.2.resnets.0.conv_shortcut.weight",
    }
    for key, want in cases.items():
        assert map_vae_key(key) == want, (key, map_vae_key(key), want)
    assert map_vae_key("model.layers.0.self_attn.q_proj.weight") is None
    assert map_vae_key("layers.0.comfy_quant") is None
    # 上游 LayerNorm 仿射多余项：显式无对应（装载侧校验 ≈1/0 后丢弃）
    for tail in ("encoder.middle.0.residual.0.weight", "decoder.upsamples.0.residual.0.bias",
                 "encoder.head.0.weight", "decoder.downsamples.1.downsamples.0.residual.0.weight"):
        assert map_vae_key(tail) is None, tail
    # middle 里的 attention 下标按键集结构判定（这里 attention 在第 2 段，序列内序号 0）
    keys = ["encoder.middle.0.residual.2.weight", "encoder.middle.1.residual.2.weight",
            "encoder.middle.2.to_qkv.weight", "encoder.middle.2.norm.gamma"]
    assert map_vae_key("encoder.middle.2.to_qkv.weight", keys) == "encoder.mid_block.attentions.0.to_qkv.weight"
    assert map_vae_key("encoder.middle.1.residual.2.weight", keys) == "encoder.mid_block.resnets.1.conv1.weight"


def test_te_rules():
    keys = [
        "model.layers.3.self_attn.q_proj.weight",
        "model.embed_tokens.weight",
        "model.norm.weight",
        "model.visual.blocks.5.attn.qkv.weight",
        "model.visual.merger.linear_fc2.weight",
        "lm_head.weight",
    ]
    assert map_te_keys(keys) == [
        ("model.layers.3.self_attn.q_proj.weight", "model.language_model.layers.3.self_attn.q_proj.weight"),
        ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight"),
        ("model.norm.weight", "model.language_model.norm.weight"),
        ("model.visual.blocks.5.attn.qkv.weight", "model.visual.blocks.5.attn.qkv.weight"),
        ("model.visual.merger.linear_fc2.weight", "model.visual.merger.linear_fc2.weight"),
        ("lm_head.weight", "lm_head.weight"),
    ]
    tmpl = te_template()
    for label, missing in (("te_8b", set()), ("te_4b", {"lm_head.weight"})):
        targets = {collapse(t) for _, t in map_te_keys(weight_keys(label)) if t is not None}
        assert targets <= tmpl, (label, sorted(targets - tmpl))
        assert tmpl - targets == missing, (label, sorted(tmpl - targets))


def test_split_and_fit_shape():
    w = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    gate, proj = split_gate_up(w)
    assert gate.shape == proj.shape == (3, 4)
    assert gate[0].tolist() == [0, 1, 2, 3] and proj[0].tolist() == [12, 13, 14, 15]

    conv5 = torch.zeros(8, 8, 1, 3, 3)
    assert tuple(fit_shape(conv5, (8, 8, 3, 3)).shape) == (8, 8, 3, 3)
    assert tuple(fit_shape(torch.zeros(8, 8, 3, 3), (8, 8, 3, 3)).shape) == (8, 8, 3, 3)
    try:
        fit_shape(torch.zeros(9, 8, 3, 3), (8, 8, 3, 3))
    except ValueError as exc:
        assert "not loadable" in str(exc)
    else:
        raise AssertionError("fit_shape 应拒绝不可归一的形状")


if __name__ == "__main__":
    for fn in (test_dit_full_coverage, test_vae_full_coverage, test_vae_rules,
               test_te_rules, test_split_and_fit_shape):
        fn()
    print("keymap_image tests passed")
