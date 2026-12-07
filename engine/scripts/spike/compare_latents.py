"""同 seed 两次渲染的 latent 对比：验证文本条件确实改变输出。"""

import sys

import torch


def main(a_path, b_path):
    a, b = torch.load(a_path), torch.load(b_path)
    for key in ("video_rows", "audio_rows"):
        diff = (a[key] - b[key]).abs().mean().item()
        scale = b[key].abs().mean().item()
        print(f"{key}: mean|A-B| {diff:.4f}, |B| {scale:.4f}, rel {100 * diff / max(scale, 1e-9):.1f}%")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])