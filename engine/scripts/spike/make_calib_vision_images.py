"""plato 视觉支标定参考图：画一批多样合成图到 data/calib_vision/。

为什么用合成图：标定语料必须可复现、可重画，不依赖仓库外素材（与 make_ref_inputs.py 同理）。
视觉支的数学只要求「两塔看同一份像素」；内容多样性决定学到的仿射覆盖多宽。本批覆盖
多频纹理 / 同心环 / 几何色带 / 平滑噪声场 / 复合 五族 × 三种宽高比（token 数随几何变）。
换真实照片：语料 `reference_images:` 字段直接指真实路径即可（工具不挑图不裁图，
几何由 `parts/h3/visual.py:reference_pixels` 统一），见 docs/plato_keys.md。

用法：python scripts/spike/make_calib_vision_images.py   （幂等重画，确定性种子）
"""
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[2] / "data" / "calib_vision"
SIZES = ((576, 576), (768, 576), (576, 768))   # (w, h)：方 / 4:3 / 3:4
COUNT = 16
GRAIN = 0.02


def _grid(w, h):
    y, x = np.mgrid[0:h, 0:w].astype("float32")
    return x / w, y / h


def _palette(rng):
    return tuple(rng.uniform(0.15, 0.85, 3) for _ in range(3))


def _ramp3(a, b, c, t):
    """t [0,1] 过三 stop 色带线性插值 -> [h,w,3]。"""
    t = np.clip(t, 0.0, 1.0)[..., None]
    lo = a + (b - a) * np.clip(t * 2.0, 0.0, 1.0)
    hi = b + (c - b) * np.clip(t * 2.0 - 1.0, 0.0, 1.0)
    return np.where(t < 0.5, lo, hi)


def sine_texture(seed, w, h):
    """多频正弦干涉纹理（每通道随机频率/相位）。"""
    rng = np.random.default_rng(seed)
    u, v = _grid(w, h)
    img = np.zeros((h, w, 3), "float32")
    for c in range(3):
        fx, fy = rng.uniform(3, 24), rng.uniform(3, 24)
        img[..., c] = np.sin(2 * np.pi * (fx * u + fy * v) + rng.uniform(0, 6.28))
    img = img * 0.35 + 0.5
    img += rng.normal(0, GRAIN, img.shape)
    return img


def rings(seed, w, h):
    """同心环 + 径向渐变，环频随机。"""
    rng = np.random.default_rng(seed)
    u, v = _grid(w, h)
    cx, cy = rng.uniform(0.3, 0.7, 2)
    r = np.sqrt((u - cx) ** 2 + ((v - cy) * h / w) ** 2)
    freq = rng.uniform(8, 40)
    img = np.stack([np.sin(2 * np.pi * freq * r), r, np.cos(np.pi * freq * r)], -1)
    img = img * 0.4 + 0.5
    img += rng.normal(0, GRAIN, img.shape)
    return img


def bands(seed, w, h):
    """几何色带：竖/横/对角条纹 × 棋盘掩码，过随机色带。"""
    rng = np.random.default_rng(seed)
    u, v = _grid(w, h)
    w1, w2, w3 = rng.uniform(0.02, 0.1), rng.uniform(0.03, 0.12), rng.uniform(0.05, 0.2)
    mode = int(rng.integers(0, 3))
    coord = (u + v) if mode == 2 else (u if mode == 0 else v)
    stripe = np.floor(coord / w1) % 2
    check = (np.floor(u / w2) + np.floor(v / w3)) % 2 * rng.uniform(0.3, 1.0)
    t = (stripe + check) / 2.0
    img = _ramp3(*_palette(rng), t)
    img += rng.normal(0, GRAIN, img.shape)
    return img


def noise_field(seed, w, h):
    """平滑噪声场：低分辨率随机 -> BICUBIC 上采 -> 归一 -> 色带。"""
    rng = np.random.default_rng(seed)
    cell = int(rng.integers(16, 64))
    small = rng.normal(0.0, 1.0, (max(2, h // cell), max(2, w // cell))).astype("float32")
    up = np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC), "float32")
    span = float(up.max() - up.min())
    t = (up - up.min()) / max(1e-6, span)
    img = _ramp3(*_palette(rng), t)
    img += rng.normal(0, GRAIN, img.shape)
    return img


def composite(seed, w, h):
    """复合：噪声场 × 正弦纹理混合。"""
    img = 0.6 * noise_field(seed, w, h) + 0.4 * sine_texture(seed + 1, w, h)
    img += np.random.default_rng(seed + 2).normal(0, GRAIN, img.shape)
    return img


FAMILIES = (sine_texture, rings, bands, noise_field, composite)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for i in range(COUNT):
        w, h = SIZES[i % len(SIZES)]
        arr = FAMILIES[i % len(FAMILIES)](100 + i, w, h)
        p = OUT / f"cv_{i:02d}.png"
        Image.fromarray((np.clip(arr, 0, 1) * 255).round().astype("uint8"),
                        mode="RGB").save(p)
        print(f"{p.name} {w}x{h} {p.stat().st_size // 1024} KiB mean={arr.mean():.3f}")


if __name__ == "__main__":
    main()