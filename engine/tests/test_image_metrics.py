"""image_metrics 单测：SSIM / PSNR 纯 torch 实现的口径与边界。"""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.metrics.image import psnr, ssim  # noqa: E402


def _grad(b=2, hw=64):
    """确定性渐变图 [B,3,H,W]，值域 [0,1]。"""
    ramp = torch.linspace(0, 1, hw, dtype=torch.float64)
    img = (ramp[None, :, None] + ramp[None, None, :]) / 2  # [1,H,W]
    return img[None].expand(b, 3, hw, hw).contiguous().float()


def test_identical_images():
    a = _grad()
    ones = torch.ones(2, dtype=torch.float64)
    assert torch.allclose(ssim(a, a), ones, atol=1e-6)
    assert torch.equal(psnr(a, a), torch.full((2,), float("inf"), dtype=torch.float64))


def test_shape_mismatch_raises():
    try:
        ssim(_grad(1), _grad(2))
    except ValueError:
        pass
    else:
        raise AssertionError("ssim 形状不符必须报错")
    try:
        psnr(_grad(1, 32), _grad(1, 64))
    except ValueError:
        pass
    else:
        raise AssertionError("psnr 形状不符必须报错")


def test_psnr_analytic():
    a = _grad()
    b = a + 0.1  # 均匀偏移 -> mse = 0.01 -> 20 dB（data_range=1，不做 clamp 以保证 mse 精确）
    assert torch.allclose(psnr(a, b), torch.full((2,), 20.0, dtype=torch.float64), atol=1e-6)
    # data_range 翻倍 -> +10*log10(4) dB
    assert torch.allclose(psnr(a, b, data_range=2.0),
                          psnr(a, b) + 10 * math.log10(4), atol=1e-6)


def test_ssim_bounds_symmetry_and_order():
    a = _grad()
    g = torch.Generator(device="cpu").manual_seed(0)
    noisy = (a + 0.25 * torch.randn(a.shape, generator=g)).clamp(0, 1)
    s_same = ssim(a, a)[0]
    s_noisy = ssim(a, noisy)[0]
    assert -1.001 <= float(s_noisy) <= 1.001
    assert s_same > s_noisy
    assert torch.allclose(ssim(a, noisy), ssim(noisy, a), atol=1e-6)


def test_ssim_extremes_and_blur():
    a = _grad()
    black = torch.zeros_like(a)
    # 常数图对常数图（同值）= 1；对全黑渐变图结构差异大
    assert torch.allclose(ssim(black, black), torch.ones(2, dtype=torch.float64), atol=1e-6)
    assert float(ssim(a, black)[0]) < 0.1
    # 轻模糊比强噪声更接近原图
    blur = torch.nn.functional.avg_pool2d(a, 5, stride=1, padding=2)
    g = torch.Generator(device="cpu").manual_seed(1)
    noisy = (a + 0.3 * torch.randn(a.shape, generator=g)).clamp(0, 1)
    assert ssim(a, blur)[0] > ssim(a, noisy)[0]


def test_batch_dimension_independent():
    a = _grad(1)
    g = torch.Generator(device="cpu").manual_seed(2)
    b = (a + 0.1 * torch.randn(a.shape, generator=g)).clamp(0, 1)
    one = ssim(a, b)
    many = ssim(a.expand(3, -1, -1, -1).contiguous(),
                b.expand(3, -1, -1, -1).contiguous())
    assert one.shape == (1,) and many.shape == (3,)
    assert torch.allclose(one.expand(3), many, atol=1e-6)