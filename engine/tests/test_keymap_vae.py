"""keymap_vae 单测：上游 HF 命名 → diffusers 参数名映射 + qkv 三分。"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.parts.h3.keymap_vae import map_vae_key, qkv_split3  # noqa: E402


def test_decoder_mapping():
    assert map_vae_key("decoder.x_embedder.weight") == "decoder.proj_in.weight"
    assert map_vae_key("decoder.x_embedder.bias") == "decoder.proj_in.bias"
    assert map_vae_key("decoder.transformer_blocks.7.attn.to_qkv.weight") == \
        "decoder.transformer_blocks.7.attn.to_q.weight"
    assert map_vae_key("decoder.transformer_blocks.7.attn.to_out.bias") == \
        "decoder.transformer_blocks.7.attn.to_out.0.bias"
    assert map_vae_key("decoder.transformer_blocks.7.ff.w1.weight") == \
        "decoder.transformer_blocks.7.ff.net.0.proj.weight"
    assert map_vae_key("decoder.transformer_blocks.7.ff.w2.bias") == \
        "decoder.transformer_blocks.7.ff.net.2.bias"
    assert map_vae_key("decoder.norm_out.weight") == "decoder.norm_out.weight"
    assert map_vae_key("decoder.scale1") == "decoder.scale1"


def test_encoder_mapping():
    assert map_vae_key("encoder.down.2.block.1.conv1.weight") == \
        "encoder.down_blocks.2.resnets.1.conv1.weight"
    assert map_vae_key("encoder.down.2.block.1.nin_shortcut.bias") == \
        "encoder.down_blocks.2.resnets.1.conv_shortcut.bias"
    assert map_vae_key("encoder.down.2.downsample.conv.weight") == \
        "encoder.down_blocks.2.downsamplers.0.conv.weight"
    assert map_vae_key("encoder.conv_in.weight") == "encoder.conv_in.weight"


def test_dropped_keys():
    assert map_vae_key("decoder.mask_token") is None
    assert map_vae_key("latents_mean") is None
    assert map_vae_key("latents_std") is None


def test_qkv_split3():
    fused = torch.arange(3 * 6 * 4, dtype=torch.float32).reshape(18, 4)
    q, k, v = qkv_split3(fused)
    assert q.shape == k.shape == v.shape == (6, 4)
    torch.testing.assert_close(torch.cat([q, k, v]), fused)


if __name__ == "__main__":
    import tempfile

    test_decoder_mapping()
    test_encoder_mapping()
    test_dropped_keys()
    test_qkv_split3()
    print("keymap_vae tests passed")
