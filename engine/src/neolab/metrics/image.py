"""图像质量指标（纯函数）：SSIM / PSNR，纯 torch 实现，无第三方依赖。

口径与 scikit-image 默认对齐：SSIM 用 11x11 高斯窗（sigma 1.5），输入 [B,C,H,W]，
值域默认 [0,1]。M5 的出图判据（VAE 往返 SSIM、量化变体互比）都走这里，
数值判定落 reports，本模块只保证函数纯且可测。
"""
import torch
import torch.nn.functional as F

__all__ = ["psnr", "ssim"]


def _gaussian_window(k=11, sigma=1.5, device=None, dtype=torch.float64):
    coords = torch.arange(k, device=device, dtype=torch.float64) - (k - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :])[None, None]  # [1,1,k,k]
    return w.to(dtype)


def ssim(img0, img1, data_range=1.0, k=11, sigma=1.5):
    """逐样本 SSIM，返回 [B]。形状不符直接报错，不做静默广播。"""
    if img0.shape != img1.shape:
        raise ValueError(f"shape mismatch {tuple(img0.shape)} vs {tuple(img1.shape)}")
    x, y = img0.double(), img1.double()
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    groups = x.shape[1]
    w = _gaussian_window(k, sigma, x.device, x.dtype).expand(groups, 1, k, k)
    pad = k // 2
    args = dict(padding=pad, groups=groups)
    mu_x = F.conv2d(x, w, **args)
    mu_y = F.conv2d(y, w, **args)
    sig2x = F.conv2d(x * x, w, **args) - mu_x * mu_x
    sig2y = F.conv2d(y * y, w, **args) - mu_y * mu_y
    sigxy = F.conv2d(x * y, w, **args) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sigxy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig2x + sig2y + c2)
    return (num / den).flatten(1).mean(dim=1)


def psnr(img0, img1, data_range=1.0):
    """逐样本 PSNR（dB），返回 [B]；完全相同给 float('inf')。"""
    if img0.shape != img1.shape:
        raise ValueError(f"shape mismatch {tuple(img0.shape)} vs {tuple(img1.shape)}")
    mse = (img0.double() - img1.double()).pow(2).flatten(1).mean(dim=1)
    return torch.where(mse > 0, 10 * torch.log10(data_range ** 2 / mse),
                       torch.full_like(mse, float("inf")))