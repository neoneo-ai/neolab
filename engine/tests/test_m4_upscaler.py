"""M4 latent upscaler 单测：键覆盖、块排布、归一化包装、scale 调制生效。"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.core import registry  # noqa: E402
from neolab.parts.h3.upscaler import latent_stats, load_upscaler  # noqa: E402
from neolab.quant.dequant import read_header  # noqa: E402  # noqa: E402

# 重件：每条都真载 latent upscaler 权重并在 CPU 上前向整批 latent，是这台机器常驻大模型时的
# 卡死源 —— 显存/内存余量不足时由 `tests/conftest.py` 的 RAM window 闸摘出默认队列。
pytestmark = [pytest.mark.heavy]

# 真件按模型根解析（R6：零件不再自带盘符缺省；缺件优雅 skip，不钉死机器位）。
UPSCALER = registry.MODEL_ROOT / "latent_upscale_models" / \
    "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"
VIDEO_VAE = registry.MODEL_ROOT / "vae" / "minimax_h3_video_vae_fp16.safetensors"


def _need(path):
    if not path.is_file():
        pytest.skip(f"权重文件不在本机：{path}")
    return path


def test_full_key_coverage():
    _need(UPSCALER)
    model = load_upscaler(_need(UPSCALER), device="cpu")
    file_keys = {k for k in read_header(UPSCALER) if k != "__metadata__"}
    assert set(model.state_dict()) == file_keys


def test_block_layout():
    model = load_upscaler(_need(UPSCALER), device="cpu")
    assert len(model.in_blocks) == len(model.out_blocks) == 18
    # 检查点时间块的索引就是 1,4,7,10,13,16（残差块、时间块、残差块……每 3 块一轮）
    temporal_at = [i for i, b in enumerate(model.in_blocks) if hasattr(b, "dwconv")]
    assert temporal_at == [1, 4, 7, 10, 13, 16]
    for i in temporal_at:
        b = model.in_blocks[i]
        assert b.dwconv.weight.shape == (512, 1, 5, 1, 1)
        assert b.dwconv.padding == (2, 0, 0) and b.dwconv.groups == 512
    first = model.in_blocks[0]
    assert first.in_layers[0].num_groups == 32
    assert first.emb_layers[1].in_features == 64
    assert first.emb_layers[1].out_features == 1024  # scale 与 shift 各占一半
    assert model.conv_in.weight.shape == (512, 24, 3, 3, 3)


def test_upscale_shape_and_finite():
    _need(VIDEO_VAE)
    model = load_upscaler(_need(UPSCALER), device="cpu")
    mean, std = latent_stats(device="cpu", dtype=torch.float16, path=str(_need(VIDEO_VAE)))
    out = model(torch.randn(1, 24, 3, 4, 6, dtype=torch.float16), (3, 8, 12), mean, std)
    assert out.shape == (1, 24, 3, 8, 12)
    assert out.dtype == torch.float16 and torch.isfinite(out).all()


def test_denorm_wrapper_exact():
    """二次归一化包装是精确的：mean + raw*std 等于带 stats 的前向。"""
    _need(VIDEO_VAE)
    model = load_upscaler(_need(UPSCALER), device="cpu", dtype=torch.float32)
    mean, std = latent_stats(device="cpu", dtype=torch.float32, path=str(_need(VIDEO_VAE)))
    z, size = torch.randn(1, 24, 2, 4, 5), (2, 8, 10)
    out = model(z, size, mean, std)
    raw = model((z - mean) / std, size, torch.zeros_like(mean), torch.ones_like(std))
    torch.testing.assert_close(out, mean + raw * std, atol=1e-3, rtol=1e-3)


def test_scale_conditioning_changes_output():
    """同一个 latent，2x 与 3x 的目标尺寸给出不同结果（scale 嵌入真的进网络）。"""
    _need(VIDEO_VAE)
    model = load_upscaler(_need(UPSCALER), device="cpu", dtype=torch.float32)
    mean, std = latent_stats(device="cpu", dtype=torch.float32, path=str(_need(VIDEO_VAE)))
    z = torch.randn(1, 24, 2, 4, 5)
    out2 = model(z, (2, 8, 10), mean, std)
    out3 = model(z, (2, 12, 15), mean, std)
    assert out2.shape == (1, 24, 2, 8, 10) and out3.shape == (1, 24, 2, 12, 15)
    # 2x 结果与把 3x 结果缩回 2x 不一致：不是纯几何放大
    back = F.interpolate(out2, size=(2, 12, 15), mode="trilinear", align_corners=False)
    assert (back - out3).abs().mean() > 1e-3


if __name__ == "__main__":
    test_full_key_coverage()
    test_block_layout()
    test_upscale_shape_and_finite()
    test_denorm_wrapper_exact()
    test_scale_conditioning_changes_output()
    print("m4 upscaler tests passed")
