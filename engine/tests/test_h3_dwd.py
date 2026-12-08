r"""pi-H3 DWD 移植单测（`parts/h3/dwd.py`，纯 CPU，fast lane）。

覆盖：_rotate_ vs 朴素 rotate_half（含非旋转维不动 + bf16 就地纪律）；
_window_rows / _global_rows 索引结构 vs 手搭期望（两种平移变体）；
SolBlock._attention vs 全独立朴素参照（rope 从常量重推、窗/全局键集手搭、
softmax 手算——装配与 mask 逻辑的独立校验，含共享索引路径）；
FFN token 分块恒等；解码帧几何（5→17、7→22、10→34、投影合成 124）；
forward_dwd_pixels 端到端小样；DwdNormOut 黄金值（scale-先 + silu + LayerNorm）；
rgb_color_decode 往返 + clamp；build_dwd_modules 键形表（meta 设备，107 条）。
"""
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.parts.h3.dwd import (  # noqa: E402
    BLOCK, DIM, FRAMES_TO_TRIM, HEAD_DIM, NUM_HEADS, NUM_REGISTER_TOKENS, OUT_CH,
    PATCH, PATCH_T, ROPE_DIM, ROPE_THETA, T_SHIFT, TIME_NORM, WINDOW, DWD_ADALN_RANK,
    DWD_FIRST_FRAME_PIXEL_PATCH, DWD_HIDDEN, DWD_PIXEL_PATCH, DWD_REFINER_LAYERS,
    RGB_AFFINE_MEAN, RGB_AFFINE_STD, DwdNormOut, SolBlock, SolDWDHead,
    _global_rows, _rope, _rotate_, _window_rows, build_dwd_modules,
    expected_dwd_module_shapes, forward_dwd_pixels, rgb_color_decode)

# 小网格：T=10（2 个 5 潜帧块）、H=W=2、nb=2、S=5 —— 窗/全局结构都非平凡
GT, GH, GW, GNB, GS = 10, 2, 2, 2, 5


def small_head(in_channels=16, num_layers=1):
    return SolDWDHead(in_channels=in_channels, src_patch_size=DWD_PIXEL_PATCH,
                      first_frame_src_patch_size=DWD_FIRST_FRAME_PIXEL_PATCH,
                      first_frame_period=BLOCK, num_layers=num_layers)


# ---------------- rope / rotate ----------------

def test_rope_shapes_and_unit_circle():
    cos, sin = _rope(GT, GH, GW, 0, 0, "cpu")
    assert cos.shape == (1, GT * GH * GW, 1, ROPE_DIM // 2)
    assert torch.allclose(cos ** 2 + sin ** 2, torch.ones_like(cos), atol=1e-6)


def test_rotate_naive_equivalence():
    torch.manual_seed(1)
    x = torch.randn(2, GT * GH * GW, NUM_HEADS, HEAD_DIM)
    cos, sin = _rope(GT, GH, GW, 0, 0, "cpu")
    xc = x.clone()
    _rotate_(xc, (cos, sin))
    first, second = x[..., :ROPE_DIM // 2], x[..., ROPE_DIM // 2:ROPE_DIM]
    expect = torch.cat([first * cos - second * sin,
                        second * cos + first * sin,
                        x[..., ROPE_DIM:]], -1)
    assert torch.allclose(xc, expect, atol=1e-6)
    # 旋转维之外逐位不动
    assert torch.equal(xc[..., ROPE_DIM:], x[..., ROPE_DIM:])
    # bf16 就地纪律：cos/sin cast 到 x dtype，不炸类型
    xb = x.to(torch.bfloat16)
    _rotate_(xb, (cos, sin))
    assert xb.dtype == torch.bfloat16 and torch.isfinite(xb).all()


# ---------------- 窗 / 全局索引结构（手搭期望） ----------------

def naive_window_rows(B, T, H, W, nb, S, s, st):
    N = T * H * W
    Tp = ((T + st + BLOCK - 1) // BLOCK) * BLOCK
    Hp = ((H + s + WINDOW - 1) // WINDOW) * WINDOW
    Wp = ((W + s + WINDOW - 1) // WINDOW) * WINDOW
    nt, nh, nw = Tp // BLOCK, Hp // WINDOW, Wp // WINDOW
    q_rows, k_rows, key_mask, out_rows = [], [], [], []
    for b in range(B):
        for jt in range(nt):
            for jy in range(nh):
                for jx in range(nw):
                    slots = []
                    for tl in range(BLOCK):
                        for yl in range(WINDOW):
                            for xl in range(WINDOW):
                                t = jt * BLOCK - st + tl
                                y = jy * WINDOW - s + yl
                                xx = jx * WINDOW - s + xl
                                ok = 0 <= t < T and 0 <= y < H and 0 <= xx < W
                                slots.append((b * N + t * H * W + y * W + xx if ok else 0, ok))
                    q_rows += [r for r, _ in slots]
                    b0 = max(jt * BLOCK - st, 0) // BLOCK
                    b1 = (min((jt + 1) * BLOCK - st, T) - 1) // BLOCK
                    glob = [(N + b * nb * S + b0 * S + i, True) for i in range(S)]
                    glob += [(N + b * nb * S + b1 * S + i, b1 != b0) for i in range(S)]
                    for r, ok in slots:
                        k_rows.append(r if ok else 0)
                        key_mask.append(ok)
                    for (gr, gok) in glob:
                        k_rows.append(gr if gok else 0)
                        key_mask.append(gok)
    for b in range(B):
        for t in range(T):
            for y in range(H):
                for xx in range(W):
                    jt, jy, jx = (t + st) // BLOCK, (y + s) // WINDOW, (xx + s) // WINDOW
                    tl, yl, xl = (t + st) % BLOCK, (y + s) % WINDOW, (xx + s) % WINDOW
                    w = ((b * nt + jt) * nh + jy) * nw + jx
                    out_rows.append(w * BLOCK * WINDOW * WINDOW
                                    + tl * WINDOW * WINDOW + yl * WINDOW + xl)
    return (torch.tensor(q_rows), torch.tensor(k_rows),
            torch.tensor(key_mask), torch.tensor(out_rows))


def naive_global_rows(B, T, H, W, nb, S):
    N = T * H * W
    rows, mask = [], []
    for b in range(B):
        for nbp in range(nb):
            for t in range(nbp * BLOCK, (nbp + 1) * BLOCK):
                for y in range(H):
                    for xx in range(W):
                        ok = t < T
                        rows.append(b * N + t * H * W + y * W + xx if ok else 0)
                        mask.append(ok)
            for i in range(S):
                rows.append(N + b * nb * S + nbp * S + i)
                mask.append(True)
    return torch.tensor(rows), torch.tensor(mask)


@pytest.mark.parametrize("s,st", [(0, 0), (WINDOW // 2, T_SHIFT)])
def test_window_rows_structure(s, st):
    got = _window_rows(1, GT, GH, GW, GNB, GS, s, st, "cpu")
    q_rows, k_rows, key_mask, out_rows = naive_window_rows(1, GT, GH, GW, GNB, GS, s, st)
    # 引擎返回 (nWin, 1280) / (nWin, 1280+2S) 二维 + 平铺 output_rows；naive 按窗序平铺
    assert torch.equal(got[0], q_rows.view(-1, BLOCK * WINDOW * WINDOW))
    assert torch.equal(got[1], k_rows.view(-1, BLOCK * WINDOW * WINDOW + 2 * GS))
    assert torch.equal(got[2], key_mask.view(-1, BLOCK * WINDOW * WINDOW + 2 * GS))
    assert torch.equal(got[3], out_rows)


def test_global_rows_structure():
    got_rows, got_mask = _global_rows(1, GT, GH, GW, GNB, GS, "cpu")
    exp_rows, exp_mask = naive_global_rows(1, GT, GH, GW, GNB, GS)
    K = BLOCK * GH * GW + GS
    # 引擎返回 (B*nb, K) 二维；naive 按 (b, nbp, 槽位) 序平铺
    assert torch.equal(got_rows, exp_rows.view(-1, K))
    assert torch.equal(got_mask, exp_mask.view(-1, K))


# ---------------- 注意力语义 vs 全独立朴素参照 ----------------

def naive_sol_attention(block, x, g, shifted):
    """全独立参照：rope 从常量重推（不调 `_rope`）、窗/全局键集手搭、softmax 手算；
    qkv/norm/to_out/残差用 block 自身权重（各件已有独立单测）。"""
    B, T, H, W, _ = x.shape
    nb, S = g.shape[1:3]
    s, st = (WINDOW // 2, T_SHIFT) if shifted else (0, 0)
    dtype = x.dtype
    N = B * T * H * W
    rows = torch.cat([x.flatten(0, 3), g.flatten(0, 2)], 0)
    qkv = block.attn.to_qkv(block.norm1(rows.float()).to(dtype)).view(-1, NUM_HEADS, 3, HEAD_DIM)
    q = block.attn.norm_q(qkv[:, :, 0].float()).to(dtype).clone()
    k = block.attn.norm_k(qkv[:, :, 1].float()).to(dtype).clone()
    v = qkv[:, :, 2]
    inv_freq = 1.0 / ROPE_THETA ** torch.arange(0, 1, 6 / ROPE_DIM, dtype=torch.float32)

    def rotate(row, t, y, xx):
        lt, ly, lx = (t + st) % BLOCK, (y + s) % WINDOW, (xx + s) % WINDOW
        ids = torch.tensor([(lt + 0.5) / TIME_NORM * 2 - 1,
                            (ly + 0.5) / WINDOW * 2 - 1,
                            (lx + 0.5) / WINDOW * 2 - 1])
        ang = (2 * math.pi * ids[:, None] * inv_freq[None, :]).flatten()
        cos, sin = ang.cos().to(dtype), ang.sin().to(dtype)
        first, second = row[..., :ROPE_DIM // 2], row[..., ROPE_DIM // 2:ROPE_DIM]
        return torch.cat([first * cos - second * sin,
                          second * cos + first * sin,
                          row[..., ROPE_DIM:]], -1)

    for b in range(B):
        for t in range(T):
            for y in range(H):
                for xx in range(W):
                    r = b * T * H * W + t * H * W + y * W + xx
                    q[r] = rotate(q[r], t, y, xx)
                    k[r] = rotate(k[r], t, y, xx)

    def attend(qr, keys):
        kmat, vm = k[keys], v[keys]
        scores = torch.einsum("hd,mhd->hm", qr, kmat) / math.sqrt(HEAD_DIM)
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("hm,mhd->hd", probs, vm)

    o_tok = []
    for b in range(B):
        for t in range(T):
            for y in range(H):
                for xx in range(W):
                    jt, jy, jx = (t + st) // BLOCK, (y + s) // WINDOW, (xx + s) // WINDOW
                    keys = [b * T * H * W + tt * H * W + yy * W + xxx
                            for tt in range(max(jt * BLOCK - st, 0),
                                            min((jt + 1) * BLOCK - st, T))
                            for yy in range(max(jy * WINDOW - s, 0),
                                            min((jy + 1) * WINDOW - s, H))
                            for xxx in range(max(jx * WINDOW - s, 0),
                                             min((jx + 1) * WINDOW - s, W))]
                    b0 = max(jt * BLOCK - st, 0) // BLOCK
                    b1 = (min((jt + 1) * BLOCK - st, T) - 1) // BLOCK
                    keys += [N + b * nb * S + b0 * S + i for i in range(S)]
                    if b1 != b0:
                        keys += [N + b * nb * S + b1 * S + i for i in range(S)]
                    r = b * T * H * W + t * H * W + y * W + xx
                    o_tok.append(attend(q[r], keys))
    o_glob = []
    for b in range(B):
        for nbp in range(nb):
            for i in range(S):
                keys = [b * T * H * W + t * H * W + y * W + xx
                        for t in range(nbp * BLOCK, min((nbp + 1) * BLOCK, T))
                        for y in range(H) for xx in range(W)]
                keys += [N + b * nb * S + nbp * S + j for j in range(S)]
                r = N + b * nb * S + nbp * S + i
                o_glob.append(attend(q[r], keys))
    o_tok = torch.stack(o_tok)
    o_glob = torch.stack(o_glob)
    x_out = x + block.attn.to_out(o_tok.flatten(1)).view_as(x) * block.scale1
    g_out = g + block.attn.to_out(o_glob.flatten(1)).view_as(g) * block.scale1
    return x_out, g_out


@pytest.mark.parametrize("shifted", [False, True])
def test_attention_vs_naive_reference(shifted):
    torch.manual_seed(0)
    block = SolBlock()
    x = torch.randn(1, GT, GH, GW, DIM)
    g = torch.randn(1, GNB, GS, DIM)
    with torch.no_grad():
        got_x, got_g = block._attention(x.clone(), g.clone(), shifted)
        ref_x, ref_g = naive_sol_attention(block, x, g, shifted)
    assert torch.allclose(got_x, ref_x, atol=2e-4, rtol=2e-4)
    assert torch.allclose(got_g, ref_g, atol=2e-4, rtol=2e-4)
    # 共享索引路径（block_args 口径）与内部自建一致
    gi = _global_rows(1, GT, GH, GW, GNB, GS, "cpu")
    wi = _window_rows(1, GT, GH, GW, GNB, GS,
                      (WINDOW // 2 if shifted else 0), (T_SHIFT if shifted else 0), "cpu")
    with torch.no_grad():
        sh_x, sh_g = block._attention(x.clone(), g.clone(), shifted, gi, wi)
    assert torch.allclose(sh_x, got_x, atol=1e-6)
    assert torch.allclose(sh_g, got_g, atol=1e-6)


# ---------------- FFN 分块恒等 ----------------

def test_ffn_chunking_equivalence():
    torch.manual_seed(0)
    block = SolBlock(ffn_chunk_tokens=7)
    x = torch.randn(1, 4, 3, 3, DIM)
    with torch.no_grad():
        chunked = block._ff(x)
        block.ffn_chunk_tokens = 10 ** 9
        unchunked = block._ff(x)
    assert torch.allclose(chunked, unchunked, atol=1e-5)
    # 全 forward：同 seed 同权重，分块只改 FFN 路径
    torch.manual_seed(0)
    a = SolBlock(ffn_chunk_tokens=7)
    torch.manual_seed(0)
    b = SolBlock(ffn_chunk_tokens=10 ** 9)
    g = torch.randn(1, 1, GS, DIM)
    with torch.no_grad():
        xa, ga = a(x, g, False)
        xb, gb = b(x, g, False)
    assert torch.allclose(xa, xb, atol=1e-5)
    assert torch.allclose(ga, gb, atol=1e-5)


# ---------------- 解码帧几何 ----------------

@pytest.mark.parametrize("t,frames", [(5, 17), (7, 22), (10, 34)])
def test_decode_frame_geometry(t, frames):
    head = small_head()
    features = torch.randn(1, t * GH * GW, 16)
    with torch.no_grad():
        px = head(None, features, (t, GH, GW))
    # Sol 网格 (t, 4, 4) → 像素 16×4 = 64
    assert px.shape == (1, frames, 3, 64, 64)
    assert torch.isfinite(px).all()


def test_project_pixels_124_composition():
    """37 潜帧 = 7×5 块 + 尾 2 → 7×17 + 5 = 124 帧（生产几何，不跑注意力）。"""
    head = small_head()
    with torch.no_grad():
        x = torch.randn(1, 37, GH, GW, DIM)
        chunks = head._project_pixels(x[:, :35].unflatten(1, (7, BLOCK))).flatten(1, 2)
        tail = head._project_pixels(x[:, 35:].unsqueeze(1)).flatten(1, 2)
        px = torch.cat((chunks, tail), dim=1)
    assert px.shape == (1, 124, 3, 16 * GH, 16 * GW)
    assert torch.isfinite(px).all()


def test_forward_dwd_pixels_endtoend():
    head = small_head()
    features = torch.randn(1, 5 * GH * GW, 16)
    with torch.no_grad():
        px = forward_dwd_pixels(head, features, (5, GH, GW))
    assert px.shape == (1, 3, 17, 64, 64)  # (B, 3, F, H, W)
    assert torch.isfinite(px).all()


def test_head_rejects_residual_and_pixels():
    head = small_head()
    with pytest.raises(AssertionError):
        SolDWDHead(in_channels=16, src_patch_size=DWD_PIXEL_PATCH,
                   first_frame_src_patch_size=DWD_FIRST_FRAME_PIXEL_PATCH,
                   first_frame_period=BLOCK, residual=True, num_layers=1)
    with pytest.raises(AssertionError):
        head(torch.randn(1, 4), torch.randn(1, 20, 16), (5, GH, GW))


# ---------------- dwd_norm_out 黄金值 ----------------

def test_dwd_norm_out_golden():
    torch.manual_seed(3)
    mod = DwdNormOut(hidden_size=8, conditioning_dim=4, eps=1e-2)
    hs = torch.randn(2, 5, 8)
    temb = torch.randn(3, 4)
    ti = torch.tensor([0, 2, 1, 2, 0])
    with torch.no_grad():
        emb = mod.linear(F.silu(temb))
        scale, shift = emb.chunk(2, dim=-1)
        mu = hs.mean(-1, keepdim=True)
        var = hs.var(-1, unbiased=False, keepdim=True)
        normed = (hs - mu) / torch.sqrt(var + 1e-2)
        expected = normed * (1 + scale[ti]) + shift[ti]
    out = mod(hs, temb, ti)
    assert torch.allclose(out, expected, atol=1e-6)
    # scale-先 / silu / LayerNorm（去均值）三件任一缺席都会偏离黄金值
    wrong_order = normed * (1 + shift[ti]) + scale[ti]
    assert not torch.allclose(out, wrong_order, atol=1e-3)
    rms = hs / torch.sqrt((hs ** 2).mean(-1, keepdim=True) + 1e-2)
    wrong_norm = rms * (1 + scale[ti]) + shift[ti]
    assert not torch.allclose(out, wrong_norm, atol=1e-3)


def test_dwd_norm_out_shapes():
    mod = DwdNormOut()
    assert tuple(mod.linear.weight.shape) == (2 * DWD_HIDDEN, DWD_ADALN_RANK)
    assert tuple(mod.linear.bias.shape) == (2 * DWD_HIDDEN,)
    # elementwise_affine=False：norm 无参数（adapter 也无 dwd_norm_out.norm.* 键）
    assert list(mod.norm.parameters()) == []


# ---------------- 色彩 codec ----------------

def test_rgb_color_decode_roundtrip_and_clamp():
    rgb = torch.rand(1, 3, 2, 4, 4)
    m = torch.tensor(RGB_AFFINE_MEAN).view(3, 1, 1, 1)
    s = torch.tensor(RGB_AFFINE_STD).view(3, 1, 1, 1)
    img = (2 * rgb - 1 - m) / s
    assert torch.allclose(rgb_color_decode(img), rgb, atol=1e-6)
    hi = rgb_color_decode(torch.full((1, 3, 2, 2, 2), 10.0))
    lo = rgb_color_decode(torch.full((1, 3, 2, 2, 2), -10.0))
    assert torch.allclose(hi, torch.ones_like(hi)) and torch.allclose(lo, torch.zeros_like(lo))
    # 4D (N, C, H, W)：参照 dim-2 广播口径 = 通道维在 dim-(ndim-1)（尾 2 维空间）
    rgb4 = torch.rand(2, 3, 4, 4)
    m4 = torch.tensor(RGB_AFFINE_MEAN).view(3, 1, 1)
    s4 = torch.tensor(RGB_AFFINE_STD).view(3, 1, 1)
    assert torch.allclose(rgb_color_decode((2 * rgb4 - 1 - m4) / s4), rgb4, atol=1e-6)


# ---------------- 构建 + 键形表 ----------------

def test_build_dwd_modules_shapes():
    with torch.device("meta"):
        norm_out, refiner = build_dwd_modules(device="meta")
    expected = expected_dwd_module_shapes()
    actual = {}
    for name, p in norm_out.state_dict().items():
        actual["dwd_norm_out." + name] = tuple(p.shape)
    for name, p in refiner.state_dict().items():
        actual["dwd_pixel_refiner." + name] = tuple(p.shape)
    assert set(actual) == set(expected)
    for key in expected:
        assert actual[key] == expected[key], key
    assert len(expected) == 2 + DWD_REFINER_LAYERS * 12 + 9  # 107 条
    # 几何断言：refiner 扩展 (2, 2)、feature_expand 出维 8192
    assert refiner.expansion == (DWD_PIXEL_PATCH[1] // PATCH, DWD_PIXEL_PATCH[2] // PATCH)
    assert expected["dwd_pixel_refiner.feature_expand.weight"] == (DIM * 4, DWD_HIDDEN)
    assert expected["dwd_pixel_refiner.proj_out.weight"] == (OUT_CH * PATCH_T * PATCH * PATCH, DIM)
    assert expected["dwd_pixel_refiner.first_frame_proj_out.weight"] == (
        OUT_CH * (PATCH_T - FRAMES_TO_TRIM) * PATCH * PATCH, DIM)
    assert expected["dwd_pixel_refiner.register_tokens"] == (1, NUM_REGISTER_TOKENS, DIM)