"""M3 关键回归：patchify ↔ unpack 互逆；VAE qkv 按 head 交错切分。"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.parts.h3.keymap_vae import qkv_split_heads  # noqa: E402


def unpack_video(rows, t, h, w):
    r = rows.reshape(1, t, h // 2, w // 2, 24, 1, 2, 2)
    return r.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, t, h, w)


def test_patchify_roundtrip():
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents

    lat = torch.randn(1, 24, 7, 16, 30)
    rows = patchify_video_latents(lat, (1, 2, 2))
    back = unpack_video(rows, 7, 16, 30)
    assert torch.equal(back, lat)


def test_qkv_split_heads_interleaved():
    heads, dim_head, in_dim = 32, 64, 128
    fused = torch.arange(heads * 3 * dim_head * in_dim, dtype=torch.float32)
    fused = fused.reshape(heads * 3 * dim_head, in_dim)
    q, k, v = qkv_split_heads(fused, heads)
    assert q.shape == k.shape == v.shape == (heads * dim_head, in_dim)
    # 交错布局：每 head 的 q 应在 fused 的第 head*192 段的前 64 行
    for hid in (0, 7, 31):
        base = hid * 3 * dim_head
        assert torch.equal(q[hid * dim_head:(hid + 1) * dim_head], fused[base:base + dim_head])
        assert torch.equal(k[hid * dim_head:(hid + 1) * dim_head],
                           fused[base + dim_head:base + 2 * dim_head])
        assert torch.equal(v[hid * dim_head:(hid + 1) * dim_head],
                           fused[base + 2 * dim_head:base + 3 * dim_head])


def test_comfy_simple_sigmas():
    from neolab.parts.h3.sigmas import comfy_simple_sigmas, time_shift_sigma

    s = comfy_simple_sigmas(8, shift=12.0)
    assert len(s) == 9 and s[0] == 1.0 and s[-1] == 0.0
    assert all(a >= b for a, b in zip(s, s[1:]))
    assert abs(time_shift_sigma(1.0, 12.0, 3.0) - 1.0) < 1e-9
    assert abs(time_shift_sigma(0.0, 12.0, 3.0)) < 1e-9


if __name__ == "__main__":
    test_patchify_roundtrip()
    test_qkv_split_heads_interleaved()
    test_comfy_simple_sigmas()
    print("m3 parity regressions passed")
