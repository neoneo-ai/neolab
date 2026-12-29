"""M4 taeh3 单测：扁平索引重建、4 次空间 2x 上采样、逐帧与整批等价、输出落在 [0,1]。"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.core import registry  # noqa: E402
from neolab.parts.h3.tae import decode_video, load_tae  # noqa: E402
from neolab.parts.h3.upscaler import latent_stats, load_upscaler  # noqa: E402
from neolab.quant.dequant import read_header  # noqa: E402  # noqa: E402

# 重件：每条都真载 taeh3/upscaler 权重并在 CPU 上前向解码整帧，是这台机器常驻大模型时的卡死源
# —— 显存/内存余量不足时由 `tests/conftest.py` 的 RAM window 闸摘出默认队列。
pytestmark = [pytest.mark.heavy]

# 真件按模型根解析（R6：零件不再自带盘符缺省；缺件优雅 skip，不钉死机器位）。
TAE = registry.MODEL_ROOT / "vae_approx" / "taeh3.safetensors"
UPSCALER = registry.MODEL_ROOT / "latent_upscale_models" / \
    "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"
VIDEO_VAE = registry.MODEL_ROOT / "vae" / "minimax_h3_video_vae_fp16.safetensors"


def _need(path):
    if not path.is_file():
        pytest.skip(f"权重文件不在本机：{path}")
    return path


def test_key_coverage():
    _need(TAE)
    model = load_tae(_need(TAE), device="cpu")
    file_keys = {k for k in read_header(TAE) if k != "__metadata__"}
    assert set(model.state_dict()) == file_keys


def test_graph_is_flat_2d():
    model = load_tae(_need(TAE), device="cpu")
    assert len(model) == 24
    # 无形参模块的索引：0=Clamp、2=ReLU，其余缺号是 2x 上采样
    assert [i for i, m in enumerate(model) if isinstance(m, nn.Upsample)] == [6, 11, 16, 20]
    assert model[1].weight.shape == (96, 24, 3, 3)
    assert model[-1].weight.shape[0] == 3  # 无 patch 洗牌，直接出 3 通道


def test_decodes_16x_spatial_in_range():
    model = load_tae(_need(TAE), device="cpu", dtype=torch.float32)
    frames = decode_video(model, torch.randn(1, 24, 3, 4, 5))
    assert frames.shape == (1, 3, 3, 64, 80)
    assert frames.min() >= 0 and frames.max() <= 1


def test_normalized_latent_is_the_tae_input():
    """TAE 首层是 Clamp(±3)（tanh(x/3)*3）：归一化 latent 基本在钳位内，去归一化后顶到钳位的比例
    涨一个数量级（14.8% vs 1.0%），预览泛黄的条纹就来自这里。插件 decode_frame 把 latent 直接喂进
    模型，所以引擎不能在解码前去归一化。"""
    _need(VIDEO_VAE)
    model = load_tae(_need(TAE), device="cpu", dtype=torch.float32)
    mean, std = latent_stats(device="cpu", dtype=torch.float32, path=str(_need(VIDEO_VAE)))
    torch.manual_seed(0)
    z = torch.randn(1, 24, 2, 3, 4)
    raw = z * std + mean
    assert (raw.abs() > 3).float().mean() > 10 * (z.abs() > 3).float().mean()


def test_frame_batched_equals_per_frame():
    """逐帧 2D 解与整批解等价：插件预览是逐帧解的，引擎整批解必须同结果。"""
    model = load_tae(_need(TAE), device="cpu", dtype=torch.float32)
    z = torch.randn(1, 24, 3, 4, 5)
    batched = decode_video(model, z)
    per_frame = torch.cat([decode_video(model, z[:, :, i:i + 1])
                           for i in range(z.shape[2])], dim=2)
    torch.testing.assert_close(batched, per_frame, atol=1e-4, rtol=1e-4)


def test_upscaled_latent_decodes_to_preview():
    """链路：upscaler 2x 的 latent 再走 taeh3 → 预览帧是目标 latent 尺寸的 16 倍。"""
    _need(UPSCALER)
    _need(VIDEO_VAE)
    up = load_upscaler(_need(UPSCALER), device="cpu", dtype=torch.float32)
    tae = load_tae(_need(TAE), device="cpu", dtype=torch.float32)
    mean, std = latent_stats(device="cpu", dtype=torch.float32, path=str(_need(VIDEO_VAE)))
    z = torch.randn(1, 24, 2, 3, 4)
    up_z = up(z, (2, 6, 8), mean, std)
    frames = decode_video(tae, up_z)
    assert frames.shape == (1, 3, 2, 96, 128)
    assert torch.isfinite(frames).all() and frames.min() >= 0 and frames.max() <= 1


if __name__ == "__main__":
    test_key_coverage()
    test_graph_is_flat_2d()
    test_decodes_16x_spatial_in_range()
    test_normalized_latent_is_the_tae_input()
    test_frame_batched_equals_per_frame()
    test_upscaled_latent_decodes_to_preview()
    print("m4 taeh3 tests passed")
