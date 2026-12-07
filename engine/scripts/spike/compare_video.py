"""两段 mp4 的逐帧 PSNR/SSIM 对比（灰度，帧数取较小者）。"""

import sys

import av
import numpy as np
import torch


def load_frames(path):
    with av.open(path) as c:
        return [f.to_ndarray(format="rgb24").astype("float32") / 255.0
                for f in c.decode(video=0)]


def _window(win, sigma, device):
    x = torch.arange(win, dtype=torch.float32, device=device) - (win - 1) / 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    return (g / g.sum())


def _filter(img, g):
    k1 = g.view(1, 1, 1, -1)
    k2 = g.view(1, 1, -1, 1)
    pad = g.numel() // 2
    x = torch.nn.functional.pad(img[None, None], (pad, pad, 0, 0), mode="reflect")
    x = torch.nn.functional.conv2d(x, k1)
    x = torch.nn.functional.pad(x, (0, 0, pad, pad), mode="reflect")
    return torch.nn.functional.conv2d(x, k2)


def ssim(a, b, win=11, sigma=1.5, device="cuda"):
    ga = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).to(device)
    gb = (0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]).to(device)
    g = _window(win, sigma, device)
    mu_a, mu_b = _filter(ga, g), _filter(gb, g)
    va = _filter(ga * ga, g) - mu_a ** 2
    vb = _filter(gb * gb, g) - mu_b ** 2
    cov = _filter(ga * gb, g) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return s.mean().item()


def main(a_path, b_path):
    fa, fb = load_frames(a_path), load_frames(b_path)
    n = min(len(fa), len(fb))
    print(f"frames: {len(fa)} vs {len(fb)}, comparing {n}")
    psnrs, ssims = [], []
    for i in range(n):
        a = torch.from_numpy(fa[i])
        b = torch.from_numpy(fb[i])
        mse = torch.mean((a.to("cuda") - b.to("cuda")) ** 2).item()
        psnrs.append(10 * np.log10(1.0 / max(mse, 1e-10)))
        ssims.append(ssim(a, b))
    print(f"PSNR mean {np.mean(psnrs):.2f} dB  (min {np.min(psnrs):.2f})")
    print(f"SSIM mean {np.mean(ssims):.4f}  (min {np.min(ssims):.4f})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])