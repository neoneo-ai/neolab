"""b3 参考图输入：画两张合成"参考风格图"（暖色油画调 / 冷色几何调），存到 data/。

用合成图而不是真实照片：参考腿只验参考 token 进循环这条通路，输入必须可复现、可重画，
不能依赖仓库外的版权素材。`m5_b12.py --ref=data/ref_style_a.png` 消费它们。
"""
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[2] / "data"
SIZE = 576


def warm():
    """暖色油画调：中心亮、边缘暗的径向渐变 + 斜向笔触 + 圆。"""
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype("float32")
    r = np.sqrt((x - SIZE / 2) ** 2 + (y - SIZE / 2) ** 2) / (SIZE / 2)
    base = np.clip(1.0 - r, 0, 1)
    stroke = np.sin((x + y) * 0.06) * 0.18
    px = np.stack([base + stroke, 0.62 * base + stroke * 0.6, 0.35 * base - stroke], -1)
    circle = ((x - 190) ** 2 + (y - 380) ** 2) < 120 ** 2
    px[circle] = [0.92, 0.72, 0.25]
    rng = np.random.default_rng(7)
    px += rng.normal(0, 0.03, px.shape)
    return ((np.clip(px, 0, 1) * 255).round().astype("uint8"))


def cool():
    """冷色几何调：竖条纹 + 方块棋盘 + 对角色带。"""
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype("float32")
    band = np.floor(x / 48) % 2
    checker = (np.floor(x / 96) + np.floor(y / 96)) % 2
    diag = np.floor((x + y) / 96) % 3
    px = np.stack([0.15 + 0.25 * band, 0.45 + 0.35 * checker, 0.6 + 0.3 * diag], -1)
    rng = np.random.default_rng(11)
    px += rng.normal(0, 0.02, px.shape)
    return ((np.clip(px, 0, 1) * 255).round().astype("uint8"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, arr in (("ref_style_a.png", warm()), ("ref_style_b.png", cool())):
        p = OUT / name
        Image.fromarray(arr, mode="RGB").save(p)
        print(f"{p} {arr.shape} mean={arr.mean(axis=(0, 1)).round(1)} bytes={p.stat().st_size}")


if __name__ == "__main__":
    main()
