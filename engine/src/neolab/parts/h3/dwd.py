"""pi-H3 DWD（Decoding Without a Decoder）像素精修器移植（MiniMaxH3 家族）。

源 = LakonLab（Apache-2.0）`lakonlab/models/architectures/sol_h3/sol_h3.py`
（`SolH3DWDHead`）与 `sol_h3/model.py`（Sol 解码器窗注意力；该文件自述 adapted from
Efficient-Large-Model/Sol-H3-VAE 的 Apache-2.0 参考解码器），逐式复刻；
`dwd_norm_out` 对应 `diffusers/minimax_h3.py:MiniMaxH3DWDAdaLayerNormOut`（:350）。

移植范围 = pi-H3 1.5 DWD 实测形态（`linear_head=false`、refiner=SolH3DWDHead）：
  - 窗注意力只走 padded SDPA 支（参照的 `_window_rows/_global_rows` padded=True 路径），
    varlen / flash-3 kernel 不移植（引擎单 batch 口径）；注意力 = 原生
    `F.scaled_dot_product_attention`（bool key mask，参照经 dispatch 落到同一语义）；
  - FFN / fp32-norm 做 token 维分块：norm2/ff/scale2 逐 token 独立，分块 = 数学恒等
    （GEMM 分批允许末位舍入差），消除 149k token 下 ~4.9GiB 的 w1 隐层尖峰；
  - `linear_head=true` 的通用路径（`DWDHeadMixin` 线性头、`ConvRefiner`、
    `_unpack_and_repatch` / `_first_frame_layout`）不移植——DWD adapter 键集校验
    对非 1.5 形态显式拒（见 `parts/h3/adapter.py`）。

几何（768×1344×124 实测口径，portrait H=1344/W=768）：latent 网格 (37, 84, 48)
→ packed token 网格 (37, 42, 24) = 37,296 行；Sol 精修 expansion (2, 2)（32/16）
→ Sol token 网格 (37, 84, 48)；像素 = 16 × Sol 网格 = (1344, 768)。
帧数：每 5 潜帧块出 17 像素帧（块首潜帧 1 帧、其余 4 潜帧各 4 帧，
FRAMES_TO_TRIM=3），尾 r 潜帧出 4r−3 帧：37 = 7×5+2 → 7×17+5 = 124 帧
（与 H3 的 17n+5 帧规则自洽：frames≡5 mod 17 ⇔ lt≡2 mod 5）。

色彩：输出经 affine RGB codec（`RGBColorEncoder` 口径，mean/std 常量出自官方 demo）
decode → clamp[-1,1] → add(1).mul(0.5) → [0,1]（引擎 frames 值域）。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.modeling_utils import get_parameter_dtype

# Sol-H3-VAE 解码器常量（源 `sol_h3/model.py`，= MiniMax-H3 vae/config.json 口径）
NUM_HEADS = 32
HEAD_DIM = 64
DIM = NUM_HEADS * HEAD_DIM
FFN_MULT = 4
NUM_LAYERS = 24
NORM_EPS = 1e-5
NUM_REGISTER_TOKENS = 4
ROPE_THETA = 100.0
ROPE_DIM = int(HEAD_DIM * 0.75)
WINDOW = 16
BLOCK = 5
T_SHIFT = 2
TIME_NORM = 5
PATCH, PATCH_T, OUT_CH = 16, 4, 3
FRAMES_TO_TRIM = 3

# pi-H3 1.5 DWD 实测几何（adapter config.json `dwd_head_config`；平铺落位不带 config，
# 由 `expected_dwd_module_shapes` 键形强校验兜底，别种几何显式拒）
DWD_PIXEL_PATCH = (PATCH_T, 32, 32)
DWD_FIRST_FRAME_PIXEL_PATCH = (PATCH_T - FRAMES_TO_TRIM, 32, 32)
DWD_FIRST_FRAME_PERIOD = BLOCK
DWD_REFINER_LAYERS = 8
DWD_HIDDEN = 5376
DWD_ADALN_RANK = 8
DWD_FINAL_NORM_EPS = 1e-5
# affine RGB codec 常量（官方 demo `example_pih3_pipeline.py` 的 RGBColorEncoder 实参）
RGB_AFFINE_MEAN = (-0.03, -0.088, -0.188)
RGB_AFFINE_STD = (0.458, 0.448, 0.45)
# FFN token 维分块起点（32k tokens × 16384 × 2B ≈ 1.0GiB w1 隐层/块；T5 实测调）
DEFAULT_FFN_CHUNK_TOKENS = 32768


def _rope(T, H, W, s, st, device):
    """cos/sin (1, T*H*W, 1, ROPE_DIM // 2)：(T, H, W) 序 token 的窗口局部时空 id，
    旋转维两半共享（源 `sol_h3/model.py:_rope`，diffusers MiniMaxH3VideoRotaryPosEmbed 同式）。"""
    lt = ((torch.arange(T, device=device) + st) % BLOCK).float()
    ly = ((torch.arange(H, device=device) + s) % WINDOW).float()
    lx = ((torch.arange(W, device=device) + s) % WINDOW).float()
    t = (lt + 0.5) / TIME_NORM * 2 - 1
    hy = (ly + 0.5) / WINDOW * 2 - 1
    wx = (lx + 0.5) / WINDOW * 2 - 1
    grid = torch.stack(torch.meshgrid(t, hy, wx, indexing='ij'), -1).reshape(1, -1, 3)
    inv_freq = 1.0 / ROPE_THETA ** torch.arange(0, 1, 6 / ROPE_DIM, dtype=torch.float32,
                                                device=device)
    angles = 2.0 * math.pi * grid[:, :, :, None] * inv_freq[None, None, None, :]
    angles = angles.flatten(2, 3).unsqueeze(2)
    return angles.cos(), angles.sin()


def _rotate_(x, emb):
    """就地施加旋转（源 `_rotate_`）：与 out-of-place 的 `x*cos + rotate_half(x)*sin`
    同值同舍入；cos/sin 先 cast 到 x 的 dtype（in-place 纪律）。只转前 ROPE_DIM 维。"""
    cos, sin = (t.to(x.dtype) for t in emb)
    half = cos.size(-1)
    first, second = x[..., :half], x[..., half:2 * half]
    first_sin, second_sin = first * sin, second * sin
    first.mul_(cos).sub_(second_sin)
    second.mul_(cos).add_(first_sin)


def _partition(x, s, st):
    """x: (B, T, H, W, ...) -> 窗口行 (B*nW, BLOCK*WINDOW*WINDOW, ...) + 有效位 + 尺寸信息。
    窗口序 = (batch, 时间窗, 行窗, 列窗)，窗内序 = (t_local, y_local, x_local)（源 `_partition`；
    `_pack` varlen 支不移植，padded 路径只需本函数 + 有效位）。"""
    B, T, H, W = x.shape[:4]
    ws, tb = WINDOW, BLOCK
    rest = x.shape[4:]
    Tp = ((T + st + tb - 1) // tb) * tb
    Hp = ((H + s + ws - 1) // ws) * ws
    Wp = ((W + s + ws - 1) // ws) * ws
    xp = x.new_zeros(B, Tp, Hp, Wp, *rest)
    xp[:, st:st + T, s:s + H, s:s + W] = x
    valid = torch.zeros(Tp, Hp, Wp, dtype=torch.bool, device=x.device)
    valid[st:st + T, s:s + H, s:s + W] = True
    nt, nh, nw = Tp // tb, Hp // ws, Wp // ws
    r = len(rest)
    xw = xp.view(B, nt, tb, nh, ws, nw, ws, *rest).permute(0, 1, 3, 5, 2, 4, 6, *range(7, 7 + r))
    xw = xw.reshape(B * nt * nh * nw, tb * ws * ws, *rest)
    vw = valid.view(nt, tb, nh, ws, nw, ws).permute(0, 2, 4, 1, 3, 5).reshape(
        nt * nh * nw, tb * ws * ws)
    return xw, vw, (B, T, H, W, Tp, Hp, Wp, nt, nh, nw)


def _window_rows(B, T, H, W, nb, S, s, st, device):
    """padded 窗注意力索引（源 `_window_rows` padded 支）：每窗 1280 查询行（无效位指行 0，
    算完按 `output_rows` 收回 token 序），键 = 本窗有效 token + 重叠原生块的全局 token
    （b0 恒在，b1≠b0 才追加）。返回 (q_rows, k_rows, key_mask, output_rows)。"""
    N = T * H * W
    tokens, valid, info = _partition(torch.arange(1, N + 1, device=device).view(1, T, H, W),
                                     s, st)
    Tp, Hp, Wp, nt, nh, nw = info[4:]
    blocks = [(max(j * BLOCK - st, 0) // BLOCK,
               (min((j + 1) * BLOCK - st, T) - 1) // BLOCK) for j in range(nt)]
    global_rows = torch.tensor([[b * S + i for b in pair for i in range(S)] for pair in blocks],
                               device=device)
    global_valid = torch.tensor([[True] * S + [b1 != b0] * S for b0, b1 in blocks], device=device)
    global_rows, global_valid = (
        t[:, None, None].expand(nt, nh, nw, 2 * S).reshape(-1, 2 * S)
        for t in (global_rows, global_valid))
    batch = torch.arange(B, device=device)[:, None, None]
    token_rows = batch * N + tokens - 1
    key_rows = torch.cat([token_rows, B * N + batch * nb * S + global_rows], -1)
    key_valid = torch.cat([valid, global_valid], -1)
    output_rows = torch.arange(token_rows.numel(), device=device).view(
        B, nt, nh, nw, BLOCK, WINDOW, WINDOW).permute(0, 1, 4, 2, 5, 3, 6).reshape(B, Tp, Hp, Wp)
    output_rows = output_rows[:, st:st + T, s:s + H, s:s + W].reshape(-1)
    return (token_rows.masked_fill(~valid, 0).flatten(0, 1),
            key_rows.masked_fill(~key_valid, 0).flatten(0, 1),
            key_valid.expand_as(key_rows).flatten(0, 1).contiguous(), output_rows)


def _global_rows(B, T, H, W, nb, S, device):
    """padded 全局注意力索引（源 `_global_rows` padded 支）：全局 token (b, nb', i) 的键 =
    其原生块的全部有效 token（尾部块按 T 截断）+ 本块全局 token。返回 (rows, key_mask)。"""
    N = T * H * W
    tokens = torch.arange(nb * BLOCK * H * W, device=device).view(nb, -1)
    batch = torch.arange(B, device=device)[:, None, None]
    globals_ = torch.arange(nb * S, device=device).view(nb, S)
    rows = torch.cat([batch * N + tokens, B * N + batch * nb * S + globals_], -1)
    valid = torch.cat([tokens < N, torch.ones(nb, S, dtype=torch.bool, device=device)], -1)
    return rows.masked_fill(~valid, 0).flatten(0, 1), valid.expand_as(rows).flatten(0, 1).contiguous()


class SolAttention(nn.Module):
    """qkv 融合 + 逐 head RMSNorm + 输出投影（源 `SolH3Attention`；dispatch/processor 层不移植）。
    to_qkv 行布局 = (heads, 3, dh) 展平。入参 (batch, seq, heads, dh)（diffusers dispatch 口径），
    原生 SDPA 要 (batch, heads, seq, dh) —— 转置进出；bool key mask (batch, 1, 1, K) 跨 head 广播。"""

    def __init__(self):
        super().__init__()
        self.to_qkv = nn.Linear(DIM, 3 * DIM)
        self.to_out = nn.Linear(DIM, DIM)
        self.norm_q = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS, elementwise_affine=False)
        self.norm_k = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS, elementwise_affine=False)

    def forward(self, q, k, v, attn_mask):
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                             v.transpose(1, 2), attn_mask=attn_mask)
        return out.transpose(1, 2)


class SolSwiGLU(nn.Module):
    """SwiGLU 前馈（源 `SolH3SwiGLU`）：推理路径 = `w2(silu(gate) * up)`（参照的
    `swiglu_linear` 融合核不移植，数学同式）。"""

    def __init__(self, dim, hidden):
        super().__init__()
        self.w1 = nn.Linear(dim, 2 * hidden)
        self.w2 = nn.Linear(hidden, dim)

    def forward(self, x):
        x = self.w1(x)
        gate, up = x.chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class SolBlock(nn.Module):
    """一层 Sol 解码器（源 `SolH3Block`）：token x (B, T, H, W, D) + 逐块全局 token
    g (B, nb, S, D)。窗注意力（padded SDPA，奇数层空间窗平移半窗 + 时间窗移 T_SHIFT）
    + 逐 token FFN。引擎差异：FFN/fp32-norm token 维分块（`ffn_chunk_tokens`，D8）。"""

    def __init__(self, ffn_chunk_tokens=DEFAULT_FFN_CHUNK_TOKENS):
        super().__init__()
        self.ffn_chunk_tokens = ffn_chunk_tokens
        self.norm1 = nn.RMSNorm(DIM, eps=NORM_EPS)
        self.norm2 = nn.RMSNorm(DIM, eps=NORM_EPS)
        # 推理-only 移植：全部权重由 adapter 覆盖（107 键强校验），
        # 确定性初始化（参照为 torch.empty + checkpoint 加载）保单测可复现
        self.scale1 = nn.Parameter(torch.ones(DIM))
        self.scale2 = nn.Parameter(torch.ones(DIM))
        self.attn = SolAttention()
        self.ff = SolSwiGLU(DIM, DIM * FFN_MULT)

    def forward(self, x, g, shifted, global_indices=None, window_indices=None):
        # 注意力瞬态先死，FFN 再分配隐层（源注释同纪律）
        x, g = self._attention(x, g, shifted, global_indices, window_indices)
        x = x + self._ff(x) * self.scale2
        g = g + self.ff(self.norm2(g.float()).to(x.dtype)) * self.scale2
        return x, g

    def _ff(self, x):
        """token 维分块的 `ff(norm2(fp32))`：逐 token 独立 = 数学恒等（D8）。"""
        dtype = x.dtype
        tokens = x.flatten(0, 3)
        chunks = [self.ff(self.norm2(c.float()).to(dtype))
                  for c in tokens.split(self.ffn_chunk_tokens)]
        return torch.cat(chunks, 0).view(x.shape)

    def _attention(self, x, g, shifted, global_indices=None, window_indices=None):
        """窗注意力 + 全局注意力（padded SDPA 支；源 `SolH3Block._attention` 的 padded 路径，
        varlen 支不移植）。索引由 `SolDWDHead.block_args` 跨层共享。"""
        B, T, H, W, _ = x.shape
        nb, S = g.shape[1:3]
        N = B * T * H * W
        heads, dh = NUM_HEADS, HEAD_DIM
        s, st = (WINDOW // 2, T_SHIFT) if shifted else (0, 0)
        qkv = self.attn.to_qkv(self.norm1(torch.cat([x.flatten(0, 3), g.flatten(0, 2)]).float())
                               .to(x.dtype))
        qkv = qkv.view(-1, heads, 3, dh)
        q = self.attn.norm_q(qkv[:, :, 0].float()).to(x.dtype)
        k = self.attn.norm_k(qkv[:, :, 1].float()).to(x.dtype)
        v = qkv[:, :, 2]
        rope = _rope(T, H, W, s, st, x.device)
        _rotate_(q[:N].view(B, -1, heads, dh), rope)
        _rotate_(k[:N].view(B, -1, heads, dh), rope)
        if global_indices is None:
            global_indices = _global_rows(B, T, H, W, nb, S, x.device)
        rows, key_mask = global_indices
        og = self.attn(q[N:].unflatten(0, (B * nb, S)), k[rows], v[rows],
                       key_mask[:, None, None, :])
        og = og.flatten(0, 1)
        if window_indices is None:
            window_indices = _window_rows(B, T, H, W, nb, S, s, st, x.device)
        q_rows, k_rows, win_mask, output_rows = window_indices
        q = q[q_rows]
        k = k[k_rows]
        v = v[k_rows]
        del qkv
        o = self.attn(q, k, v, win_mask[:, None, None, :]).flatten(0, 1)
        del q, k, v
        o = o[output_rows]
        x = x + self.attn.to_out(o.flatten(1)).view_as(x) * self.scale1
        g = g + self.attn.to_out(og.flatten(1)).view_as(g) * self.scale1
        return x, g


class SolDWDHead(nn.Module):
    """Sol-H3-VAE 解码器最后 num_layers 层 + final norm + 像素投影（源 `SolH3DWDHead`）。

    全秩线性扩展把每个 token 映到 16 像素 Sol token（每潜帧一个），整条潜序列一次性
    过原生 Sol 窗注意力：平移 5 潜帧 × 16×16 token 窗 + 逐块全局 token（初始 = 预训练
    register + 零 class token）。潜帧 0 必须起始于原生 5 潜帧块。输出 Sol 原生 RGB
    （ImageNet 归一口径），(B, F, 3, 16H, 16W)，用 affine RGB codec 映射到像素。
    引擎要求 `linear_head=false`（pi-H3 1.5 DWD 实测形态；`pretrained` / `checkpointing`
    不移植——权重全部来自 adapter，无训练路径）。
    """

    def __init__(self, in_channels, src_patch_size, first_frame_src_patch_size,
                 first_frame_period, residual=False, pixel_channels=OUT_CH,
                 num_layers=DWD_REFINER_LAYERS, ffn_chunk_tokens=DEFAULT_FFN_CHUNK_TOKENS):
        super().__init__()
        assert not residual, 'SolDWDHead 要求 DWD 头 linear_head=False（pi-H3 1.5 实测形态）'
        _, src_h, src_w = src_patch_size
        assert int(src_patch_size[0]) == PATCH_T and src_h % PATCH == 0 and src_w % PATCH == 0, \
            f'token 必须覆盖一个潜帧与整 Sol token，got src_patch_size {tuple(src_patch_size)}'
        assert first_frame_src_patch_size is not None \
            and tuple(first_frame_src_patch_size) == (PATCH_T - FRAMES_TO_TRIM, src_h, src_w) \
            and int(first_frame_period) == BLOCK and pixel_channels == OUT_CH, \
            '像素几何必须跟随 Sol 在每 5 潜帧块处的帧修剪'
        self.expansion = (src_h // PATCH, src_w // PATCH)
        self.feature_expand = nn.Linear(in_channels, DIM * self.expansion[0] * self.expansion[1])
        self.register_tokens = nn.Parameter(torch.zeros(1, NUM_REGISTER_TOKENS, DIM))
        self.blocks = nn.ModuleList(
            [SolBlock(ffn_chunk_tokens=ffn_chunk_tokens) for _ in range(num_layers)])
        self.norm_out = nn.LayerNorm(DIM, eps=NORM_EPS)
        self.proj_out = nn.Linear(DIM, OUT_CH * PATCH_T * PATCH * PATCH)
        self.first_frame_proj_out = nn.Linear(
            DIM, OUT_CH * (PATCH_T - FRAMES_TO_TRIM) * PATCH * PATCH)

    def forward(self, pixels, features, token_grid_size, global_tokens=None):
        """(B, t*h*w, in_channels) features 在 (t, h, w) token 网格上解码；pixels 必须为 None。
        `global_tokens` (B, ceil(t/5), S, D) 可覆盖初始全局 token（引擎路径不用，参照默认同）。"""
        assert pixels is None, 'SolDWDHead 只接受 linear_head=False（pixels=None）'
        B = features.size(0)
        t, h, w = token_grid_size
        e_h, e_w = self.expansion
        x = self.feature_expand(features.to(self.register_tokens.dtype))
        x = x.view(B, t, h, w, e_h, e_w, DIM).permute(0, 1, 2, 4, 3, 5, 6) \
            .reshape(B, t, h * e_h, w * e_w, DIM)
        return self.decode(x, global_tokens)

    def decode(self, x, global_tokens=None):
        """Sol 层跑 (B, T, H, W, D) 激活；返回 (B, F, 3, 16H, 16W)。"""
        B, T, H, W, _ = x.shape
        if global_tokens is None:
            global_tokens = torch.cat(
                [self.register_tokens.expand(B, -1, -1), x.new_zeros(B, 1, DIM)], 1)
            global_tokens = global_tokens.unsqueeze(1) \
                .expand(B, (T + BLOCK - 1) // BLOCK, -1, -1).contiguous()
        g = global_tokens.to(x.dtype)
        for block, args in self.block_args(x.shape, g.shape, x.device, x.dtype):
            x, g = block(x, g, *args)
        x = self.norm_out(x).to(self.proj_out.weight.dtype)
        num_chunks, tail = divmod(T, BLOCK)
        if num_chunks:
            out = self._project_pixels(
                x[:, :num_chunks * BLOCK].unflatten(1, (num_chunks, BLOCK))).flatten(1, 2)
        if tail:
            end = self._project_pixels(x[:, num_chunks * BLOCK:].unsqueeze(1)).flatten(1, 2)
            out = torch.cat((out, end), dim=1) if num_chunks else end
        return out

    def block_args(self, x_shape, g_shape, device, dtype):
        """逐层 yield (block, (shifted, global_indices, window_indices))：注意力索引建一次、
        跨层共享（源 `SolH3DWDHead.block_args`；padded 恒定，varlen 判定不移植）。
        层序号从 NUM_LAYERS − len(self.blocks) 起（平移奇偶须与训练一致：块 16–23）。"""
        B, T, H, W, _ = x_shape
        nb, S = g_shape[1:3]
        global_indices = _global_rows(B, T, H, W, nb, S, device)
        window_indices = {}
        for index, block in enumerate(self.blocks, NUM_LAYERS - len(self.blocks)):
            shifted = index % 2 == 1
            if shifted not in window_indices:
                s, st = (WINDOW // 2, T_SHIFT) if shifted else (0, 0)
                window_indices[shifted] = _window_rows(B, T, H, W, nb, S, s, st, device)
            yield block, (shifted, global_indices, window_indices[shifted])

    def _project_pixels(self, x):
        """块 (B, n, t, H, W, D) → (B, n, F, 3, 16H, 16W)：每块首潜帧 1 帧、其余各 4 帧。"""
        B, n, t, H, W, _ = x.shape
        first = self.first_frame_proj_out(x[:, :, :1])
        first = first.view(B, n, H, W, OUT_CH, PATCH_T - FRAMES_TO_TRIM, PATCH, PATCH) \
            .permute(0, 1, 5, 4, 2, 6, 3, 7) \
            .reshape(B, n, PATCH_T - FRAMES_TO_TRIM, OUT_CH, H * PATCH, W * PATCH)
        if t > 1:
            rest = self.proj_out(x[:, :, 1:])
            rest = rest.view(B, n, t - 1, H, W, OUT_CH, PATCH_T, PATCH, PATCH) \
                .permute(0, 1, 2, 6, 5, 3, 7, 4, 8) \
                .reshape(B, n, (t - 1) * PATCH_T, OUT_CH, H * PATCH, W * PATCH)
            first = torch.cat((first, rest), dim=2)
        return first


class DwdNormOut(nn.Module):
    """`dwd_norm_out`（源 `MiniMaxH3DWDAdaLayerNormOut`，diffusers `AdaLayerNormContinuous`
    口径）：LayerNorm(elementwise_affine=False) + silu(temb) + **scale-先** chunk——
    与 pruned `norm_out` 的 RMSNorm / shift-先 / 无 silu 不同，勿混。
    引擎 temb 是 fp32（查表出口），linear 入口按 pruned.py 纪律 cast（参照在 Mod.forward
    里 `type_as` 统一 cast，效果同）。forward 签名与 diffusers `norm_out` 一致
    （hidden_states, temb, timestep_indices），pre-hook 捕获后可直接换算 features。"""

    def __init__(self, hidden_size=DWD_HIDDEN, conditioning_dim=DWD_ADALN_RANK,
                 eps=DWD_FINAL_NORM_EPS):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(conditioning_dim, hidden_size * 2, bias=True)
        self.norm = nn.LayerNorm(hidden_size, eps=eps, elementwise_affine=False, bias=False)

    def forward(self, hidden_states, temb, timestep_indices):
        scale, shift = self.linear(
            self.silu(temb.to(get_parameter_dtype(self.linear)))).chunk(2, dim=-1)
        return self.norm(hidden_states) * (1 + scale.index_select(0, timestep_indices)) \
            + shift.index_select(0, timestep_indices)


def forward_dwd_pixels(refiner, features, token_grid_size):
    """`DWDHeadMixin.forward_dwd_head` 的 linear_head=false 路径（源 :381-420 精简）：
    features → SolDWDHead（pixels=None）→ transpose → (B, 3, F, H, W)。"""
    return refiner(None, features, token_grid_size).transpose(1, 2)


def rgb_color_decode(img, mean=RGB_AFFINE_MEAN, std=RGB_AFFINE_STD):
    """affine RGB codec（源 `RGBColorEncoder.decode`，use_affine_norm=True）+ 官方 demo 的
    `add_(1).mul_(0.5)`：decode → clamp[-1,1] → [0,1]（引擎 frames 值域）。
    通道维广播口径同参照：mean/std reshape 到 `img.dim()-2` 个尾随维。"""
    n = img.dim() - 2
    m = torch.tensor(mean, device=img.device, dtype=img.dtype).reshape(-1, *([1] * n))
    s = torch.tensor(std, device=img.device, dtype=img.dtype).reshape(-1, *([1] * n))
    return (img * s + m).clamp(-1, 1).add(1).mul(0.5)


def build_dwd_modules(hidden_size=DWD_HIDDEN, adaln_rank=DWD_ADALN_RANK,
                      dtype=torch.bfloat16, device="cpu",
                      ffn_chunk_tokens=DEFAULT_FFN_CHUNK_TOKENS):
    """按 pi-H3 1.5 DWD 实测几何建 `dwd_norm_out` + `dwd_pixel_refiner`（D2：几何内置，
    键形由 `expected_dwd_module_shapes` 强校验）。缺省 CPU 建（D6：refiner 解码才上卡，
    `dwd_norm_out` 采样期要用、由调用方上卡）。返回 (norm_out, refiner)。"""
    norm_out = DwdNormOut(hidden_size, adaln_rank)
    refiner = SolDWDHead(in_channels=hidden_size, src_patch_size=DWD_PIXEL_PATCH,
                         first_frame_src_patch_size=DWD_FIRST_FRAME_PIXEL_PATCH,
                         first_frame_period=DWD_FIRST_FRAME_PERIOD, residual=False,
                         pixel_channels=OUT_CH, num_layers=DWD_REFINER_LAYERS,
                         ffn_chunk_tokens=ffn_chunk_tokens)
    # meta 设备（单测键形校验）无底层数据、`.to()` 不可用：跳过转换原样返回
    if str(device) != "meta":
        norm_out, refiner = norm_out.to(dtype).to(device), refiner.to(dtype).to(device)
    return norm_out, refiner


def expected_dwd_module_shapes():
    """`dwd_norm_out` + `dwd_pixel_refiner` 的期望键形全量（107 条 = 2 + 105）。
    adapter 装载器按此表强校验（D2：形状/键集任何不符 = 显式拒，不静默丢）。"""
    e_h, e_w = DWD_PIXEL_PATCH[1] // PATCH, DWD_PIXEL_PATCH[2] // PATCH
    shapes = {
        "dwd_norm_out.linear.weight": (2 * DWD_HIDDEN, DWD_ADALN_RANK),
        "dwd_norm_out.linear.bias": (2 * DWD_HIDDEN,),
        "dwd_pixel_refiner.feature_expand.weight": (DIM * e_h * e_w, DWD_HIDDEN),
        "dwd_pixel_refiner.feature_expand.bias": (DIM * e_h * e_w,),
        "dwd_pixel_refiner.register_tokens": (1, NUM_REGISTER_TOKENS, DIM),
        "dwd_pixel_refiner.norm_out.weight": (DIM,),
        "dwd_pixel_refiner.norm_out.bias": (DIM,),
        "dwd_pixel_refiner.proj_out.weight": (OUT_CH * PATCH_T * PATCH * PATCH, DIM),
        "dwd_pixel_refiner.proj_out.bias": (OUT_CH * PATCH_T * PATCH * PATCH,),
        "dwd_pixel_refiner.first_frame_proj_out.weight":
            (OUT_CH * (PATCH_T - FRAMES_TO_TRIM) * PATCH * PATCH, DIM),
        "dwd_pixel_refiner.first_frame_proj_out.bias":
            (OUT_CH * (PATCH_T - FRAMES_TO_TRIM) * PATCH * PATCH,),
    }
    for n in range(DWD_REFINER_LAYERS):
        p = f"dwd_pixel_refiner.blocks.{n}."
        shapes[p + "attn.to_qkv.weight"] = (3 * DIM, DIM)
        shapes[p + "attn.to_qkv.bias"] = (3 * DIM,)
        shapes[p + "attn.to_out.weight"] = (DIM, DIM)
        shapes[p + "attn.to_out.bias"] = (DIM,)
        shapes[p + "ff.w1.weight"] = (2 * FFN_MULT * DIM, DIM)
        shapes[p + "ff.w1.bias"] = (2 * FFN_MULT * DIM,)
        shapes[p + "ff.w2.weight"] = (DIM, FFN_MULT * DIM)
        shapes[p + "ff.w2.bias"] = (DIM,)
        shapes[p + "norm1.weight"] = (DIM,)
        shapes[p + "norm2.weight"] = (DIM,)
        shapes[p + "scale1"] = (DIM,)
        shapes[p + "scale2"] = (DIM,)
    return shapes