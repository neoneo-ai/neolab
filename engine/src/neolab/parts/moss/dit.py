"""MOSS-Image DiT 骨架、装载与前向（M10 第二刀）：header 驱动构图 + 量化直挂 + 逐键对账 + T2I 前向。

**第一层 = 骨架 + 装载 + 逐键对账；第二层 = T2I 主路前向**（`MossDiT.forward`）。
前向每一段数学都对着本机参照源件 `reports/spike/upstream/ldm_moss_image_model.py` 逐行抄公式
（只读、不 import、不搬源码），由 `tests/test_moss_dit_forward.py` 用一份**独立转写**逐项对账；
参照**运行器**（ComfyUI 采样链 + 量化 kernel + shift 真值）的逐位 parity 仍记在板上
（`moss_forward_reference_run_parity`）。参图（`ref_latents`/`ref_kv`）、文本注意力偏置
（`context_attention_bias`）与 `rope_options` 未实现 → 显式 `component_not_ready`，不静默降级。

结构事实 = 本机 5 发真 DiT 的 header 逐键形状（`reports/spike/m10_moss_dit_keys.txt`：
base 发 758 键 = 381 权重键 + 377 附属键）+ 参照读法（ComfyUI 侧 MOSS 源件只读公式、
不 import、不搬源码）。骨架参数名逐键对齐权重键名（`layers.N.proj.qkv` /
`text_embedder.blocks.N.ffn_up` / `time_embedding.2`），装载侧零改名、零拆分：
  · 单流联合序列 = `cat([video_embedder(patchify 后的潜变量), text_embedder(context)])`，
    42 层共享，出口只取图像段（`final_norm_video` -> `final_linear_video`）；
  · 层内矩阵全 `bias=False`：融合 `proj.qkv`(3xhidden = q|k|v 三段) + `proj.o` +
    融合 `proj.ffn_up_gate`(2xffn = up|gate 两段) + `proj.ffn_down`(hidden, ffn)；
    逐头 `q_norm`/`k_norm` = 头宽 128 的 RMS 归一，`norm1`/`norm2` = 隐藏宽的 RMS 归一，
    本机 header 里这一族 RMSNorm **只有 weight 一个参数**（无 bias、无 eps 键）；
  · 调制 = `shared_block_modulation`(6xhidden) 六段，语义顺序按参照读法钉住：
    `shift1 | scale1 | gate1 | shift2 | scale2 | gate2`（norm1 吃 0/1，注意力残差吃 2，
    norm2 吃 3/4，FFN 残差吃 5）；出口 `video_head_modulation`(2xhidden) = `shift | scale`；
  · 融合段顺序 = **参照取证**：`proj.qkv` 按 `chunk(3, dim=-1)` 取 q|k|v（参照 `:144`）、
    `proj.ffn_up_gate` 按 `[hidden | gate]` 两半取 up|gate 再 `situ(up, gate)`（参照 `:153-155`）；
    LoRA 侧本机仍无融合形样本可对账 → 注入刀继续记 unverified（`parts/moss/lora.py`）；
  · 时间路 `time_embedding = Linear(256->hidden) + SiLU + Linear(hidden->hidden)`；
    文本路 `text_embedder.proj`(4096->hidden, 带 bias) + 2 层 in-DiT 文本塔（全带 bias）；
  · `video_embedder` 入口宽 = 128 = patch² x latent_channels(32) —— patchify 在装载/采样侧做，
    骨架按**已 patchify 的入口宽**建模（`latent_in`）。

附属键与"看得见但不进骨架"的键一律进 `dropped` 明账，不静默丢：
`.comfy_quant` / `.weight_scale` / `.comfy_attention.config` / `rope.bands` / `rope.theta` /
`final_norm_video.gamma` / `final_norm_video.eps`。骨架没有的其它键 = 架构变体 →
`weights_unsupported` 显式拒绝（与 MiniMaxH3 的 `unmapped_variant_keys` 同一条口径）。
"""
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from neolab.errors import EngineError
from neolab.parts.moss.keymap import (
    MOSS_HEAD_DIM,
    MOSS_LATENT_CHANNELS,
    MOSS_LAYER_REQUIRED,
    MOSS_LAYER_REQUIRED_SPLIT,
    MOSS_LAYERS,
    MOSS_PATCH,
    moss_bare_key,
    moss_dit_shape_ok,
    moss_is_dit_keys,
    moss_is_sidecar,
    moss_layers,
    moss_prefixes,
    moss_shape_facts,
)
from neolab.quant.dequant import iter_entries
from neolab.quant.header import (
    detect_quant_form,
    int4_packed_keys,
    logical_weight_shape,
    read_header,
)
from neolab.quant.mount import (
    attach_qt,
    build_empty,
    put_param,
    qt_from,
    qt_nvfp4_from,
    resident_bytes,
)

MOSS_EMBED_EPS = 1e-6          # RMSNorm eps（本机 header 无 eps 键，参照实现钉 1e-6）
MOSS_MOD_TOKENS = 6            # shared_block_modulation 的段数
MOSS_HEAD_MOD_TOKENS = 2       # video_head_modulation 的段数
MOSS_MOD_ORDER = ("shift1", "scale1", "gate1", "shift2", "scale2", "gate2")
MOSS_HEAD_MOD_ORDER = ("shift", "scale")
# 看得见、但不进骨架的键（参照实现的非参数元数据 / 另一套参数化的残留）
MOSS_DROPPED_KEYS = ("rope.bands", "rope.theta", "final_norm_video.gamma", "final_norm_video.eps")
# 本机真发里可以被剪掉的参数：bias 剪掉 = 零偏置，final_norm_video.weight 剪掉 = 恒等权重
MOSS_ZERO_FILL_SUFFIX = ".bias"
MOSS_ONE_FILL_KEYS = ("final_norm_video.weight",)

_LAYER_RE = re.compile(r"^layers\.(\d+)\.")
_TEXT_BLOCK_RE = re.compile(r"^text_embedder\.blocks\.(\d+)\.")


def moss_dit_shapes(path):
    """权重文件的 header -> (裸键 -> 逻辑形状)。

    逐键剥 repack 前缀（真机 `pornmasterMoss_v1` 是裸权重键 + 带前缀的 scale 键），
    量化附属键不进表，nvfp4/int4 的打包存储还原成逻辑形状（骨架按逻辑宽度建）。
    """
    header = read_header(path)
    packed = int4_packed_keys(path, header)
    out = {}
    for key in header:
        if key == "__metadata__" or moss_is_sidecar(key):
            continue
        out[moss_bare_key(key)] = logical_weight_shape(header, key, packed)
    return out


def _layer_tails(shapes, idx):
    pref = f"layers.{idx}."
    return {k[len(pref):] for k in shapes if k.startswith(pref)}


def _has(tails, required):
    return all(any(t == s or t.startswith(s + ".") for t in tails) for s in required)



def moss_dit_arch(shapes):
    """header 形状 -> 骨架参数。读不到就显式失败，不猜默认值。

    三道执法（判据全部来自本机 5 发真件的 header 事实，与识别面共用同一份 keymap）：
      1. 签名：不是 MOSS DiT 就是 `family_unsupported`（`moss_is_dit_keys` 同一条判据）；
      2. 宽度：锚点形状对不上 `keymap.MOSS_WIDTHS` 就是 `weights_unsupported`
         （`moss_dit_shape_ok` 同一条对账），并且逐层矩阵宽度必须一致；
      3. 层完整性：每一层必须凑齐融合档（qkv/o/ffn_up_gate/ffn_down/norm1/norm2/q_norm/k_norm）
         或拆开档（q/k/v/o/ffn_down/norm1/norm2/q_norm/k_norm）的键形。缺一层就显式拒绝 ——
         半副骨架跑起来就是"少一整层"的静默错模型。
    """
    keys = list(shapes)
    if not moss_is_dit_keys(keys):
        roots = sorted({k.split(".")[0] for k in keys})[:8]
        raise EngineError("family_unsupported",
                          f"这发不是 MOSS DiT（根键 {roots}）：MOSS 签名要 "
                          f"{MOSS_LAYERS[0]}-{MOSS_LAYERS[1]} 层 + 块外六件必需键",
                          details={"roots": roots, "keys": len(keys)})
    sh = moss_shape_facts(shapes)
    layers = moss_layers(sh)
    if not layers:
        raise EngineError("weights_unsupported", "MOSS DiT 的 header 里没有任何层键")
    ok, bad = moss_dit_shape_ok(shapes)
    if not ok:
        raise EngineError("weights_unsupported",
                          f"MOSS DiT 解剖形状对不上本机事实（{len(bad)} 处）：{bad[:3]}",
                          details={"mismatches": bad[:12], "total": len(bad)})

    fused = f"layers.{layers[0]}.proj.qkv.weight" in sh
    required = MOSS_LAYER_REQUIRED if fused else MOSS_LAYER_REQUIRED_SPLIT
    incomplete = [i for i in layers if not _has(_layer_tails(sh, i), required)]
    if incomplete:
        raise EngineError("weights_unsupported",
                          f"MOSS DiT 有 {len(incomplete)} 层键形不齐全（前 5 层 {incomplete[:5]}）："
                          f"骨架要求每一层都凑齐{'融合档' if fused else '拆开档'}必需键",
                          details={"incomplete": incomplete[:12], "layers": len(layers)})

    def w(name):
        return sh[name if name.endswith(".weight") else name + ".weight"]

    qkv = sh.get(f"layers.{layers[0]}.proj.qkv.weight")
    o = w(f"layers.{layers[0]}.proj.o")
    ffn_down = w(f"layers.{layers[0]}.proj.ffn_down")
    up_gate = w(f"layers.{layers[0]}.proj.ffn_up_gate")
    embed = w("video_embedder.weight")
    final = w("final_linear_video.weight")
    txt = w("text_embedder.proj.weight")
    t0 = w("time_embedding.0.weight")
    widths = sorted({(sh[k][0], sh[k][1]) for k in sh
                     if _LAYER_RE.match(k) and k.endswith((".proj.qkv.weight", ".proj.ffn_down.weight",
                                                           ".proj.ffn_up_gate.weight", ".proj.o.weight"))})
    if len(widths) > 4:
        raise EngineError("weights_unsupported",
                          f"MOSS DiT 各层的矩阵宽度不一致：{widths[:4]}",
                          details={"widths": widths[:12]})
    text_blocks = sorted({int(m.group(1)) for k in sh if (m := _TEXT_BLOCK_RE.match(k))})
    dim = qkv[1] if qkv else o[0]
    return {
        "dim": int(dim),
        "ffn_dim": int(ffn_down[1]),
        "heads": int(dim) // MOSS_HEAD_DIM,
        "head_dim": MOSS_HEAD_DIM,
        "layers": len(layers),
        "layer_ids": layers,
        "fused_qkv": bool(fused),
        "qkv_width": int(qkv[0]) if qkv else 3 * int(dim),
        "up_gate_width": int(up_gate[0]),
        "text_dim": int(txt[1]),
        "text_blocks": len(text_blocks),
        "time_in": int(t0[1]),
        "latent_in": int(embed[1]),
        "unpatch_out": int(final[0]),
        "latent_channels": MOSS_LATENT_CHANNELS,
        "patch": MOSS_PATCH,
        "mod_tokens": MOSS_MOD_TOKENS,
        "head_mod_tokens": MOSS_HEAD_MOD_TOKENS,
        "eps": MOSS_EMBED_EPS,
    }


# ==== 前向数学（M10 第二刀·第二层）====
# 参照 = `reports/spike/upstream/ldm_moss_image_model.py`（本机只读源件：抄公式，不 import、不搬源码）。
# 右侧行号就是参照出处；`tests/test_moss_dit_forward.py` 里有一份独立转写，逐段与这里对账。

MOSS_ROPE_AXES_NAMES = ("r", "f", "h", "w")   # 四轴顺序（参照 `:164` 的 [head_dim//4]*4 与 `:174` 注释）


def situ(hidden, gate):
    """软封顶门控激活（参照 `:15-17`，逐字同式）。

    `hidden` = 融合 `proj.ffn_up_gate` 的**前半**（= `proj.ffn_up`）、`gate` = 后半
    （= `proj.ffn_gate`）：与参照 `:153-155` 的 `[hidden | gate]` 切分一一对应。
    """
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def timestep_embedding(t, dim, max_period=10000, time_factor=1000.0):
    """flux 口径 sinusoid 时间嵌入（参照 `:11` 从 `comfy.ldm.flux.layers` 导入的那一只）。

    与 `parts/krea2/dit.py:timestep_embedding` 同一条口径：`time_factor=1000` 在模型内乘回，
    采样侧因此传 sigma 本体；输出 `[cos | sin]` 拼接（反了就换相位，时间路整条错位）。
    """
    t = time_factor * t.float()
    half = dim // 2
    freqs = torch.exp(-math.log(max_period)
                      * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    return emb.to(t) if torch.is_floating_point(t) else emb


def rope_axis(pos, dim, theta):
    """单轴旋转矩阵 `(..., dim/2, 2, 2)`（flux `rope` 口径，与 `parts/krea2/dit.py:rope` 同式）。

    频率在 CPU 上用 fp64 算（参照与 flux 一致：非 fp64 设备也走 CPU），再搬回 pos 的设备。
    """
    scale = torch.linspace(0, (dim - 2) / dim, steps=dim // 2, dtype=torch.float64)
    omega = 1.0 / (theta ** scale)
    out = torch.einsum("...n,d->...nd", pos.to(dtype=torch.float32, device="cpu"), omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    return out.reshape(*out.shape[:-1], 2, 2).to(torch.float32).to(pos.device)


def rope_ids(h, w, text_len, device="cpu", f_offset=0.0, ref_shapes=()):
    """四轴 `(r, f, h, w)` 坐标表（参照 `:174-196` 的 ids 构造）。

    坐标事实（全部来自参照，不是推的）：
      · 图像段：整幅共用一个 `f = text_len + f_offset`（时间轴在文本之后），
        `h` 居中 `-(h-1)/2 .. +(h-1)/2` 后 `repeat_interleave(w)`，`w` 居中后 `repeat(h)`；
      · 文本段：`f = 0..text_len-1 + f_offset`，`r = h = w = 0`；
      · 参图 `i`：`r = i + 1`、`f = 0`，行列各自居中（参照注释：参图停在 f = 0，
        它的 k/v 就是在那里算好的）。
    """
    n = h * w + text_len
    ids = torch.zeros(1, n + sum(rh * rw for rh, rw in ref_shapes), 4,
                      device=device, dtype=torch.float32)
    ids[0, :h * w, 1] = text_len + f_offset
    ids[0, :h * w, 2] = (torch.arange(h, device=device, dtype=torch.float32)
                         - (h - 1) / 2).repeat_interleave(w)
    ids[0, :h * w, 3] = (torch.arange(w, device=device, dtype=torch.float32)
                         - (w - 1) / 2).repeat(h)
    ids[0, h * w:n, 1] = torch.arange(text_len, device=device, dtype=torch.float32) + f_offset
    start = n
    for i, (rh, rw) in enumerate(ref_shapes):
        ref = ids[0, start:start + rh * rw]
        ref[:, 0] = i + 1
        ref[:, 2] = (torch.arange(rh, device=device, dtype=torch.float32)
                     - (rh - 1) / 2).repeat_interleave(rw)
        ref[:, 3] = (torch.arange(rw, device=device, dtype=torch.float32)
                     - (rw - 1) / 2).repeat(rh)
        start += rh * rw
    return ids


def rope_pe(ids, axes_dim, scales=None):
    """四轴旋转表：`ids (1,n,4)` -> `(1,n,1,sum(axes/2),2,2)`（参照 `:192-196`）。

    逐轴 `theta = 10000 * (s or 1.0) ** (-d/(d-2))`（NTK 轴缩放；`s = 0` 把该轴压平，
    参照在 ids 侧同步用 `float(s != 0)` 归零坐标）。四轴 `sum(d_i/2) = head_dim/2` 是硬关系。
    """
    scales = tuple(scales or (1.0,) * len(axes_dim))
    pe = torch.cat([rope_axis(ids[..., i], d, 10000.0 * (s or 1.0) ** (-d / (d - 2)))
                    for i, (d, s) in enumerate(zip(axes_dim, scales))], dim=-3)
    return pe.unsqueeze(1).transpose(1, 2).contiguous()


def rope_split_half(x, pe):
    """split-half RoPE（参照 `:56-59` 逐字同式）：第 j 个旋转对吃 `x[j]` 与 `x[j+head_dim/2]`。

    符号口径（本机量出来的，不是推的）：pe 的 2x2 = `[[c, -s], [s, c]]`，展开成
    `out[:half] = c*a - s*b`、`out[half:] = s*a + c*b` —— 跨半对、旋转 `-theta`
    （flux/LLaMA 那一条 `q*cos + rotate_half(q)*sin` 约定）。
    与 krea2 的 `apply_rope1`（相邻对 `(2j, 2j+1)`）**不是同一条口径** —— 这里的对是跨半的，
    接错就是整层 RoPE 错位（`tests/test_moss_dit_forward.py` 钉这一条）。
    """
    x_ = x.to(pe.dtype).unflatten(-1, (2, -1)).movedim(-2, -1).unsqueeze(-2)
    return (pe[..., 0] * x_[..., 0] + pe[..., 1] * x_[..., 1]).movedim(-1, -2).flatten(-2).type_as(x)


def modulated_rms_norm(x, norm, scale, shift):
    """`rms_norm(x) * (1 + scale) + shift`（参照 `:20-27`：norm 权重**不**折进 scale 的写法）。"""
    return norm(x) * (1 + scale) + shift


def attention(q, k, v, q_norm, k_norm, pe, heads):
    """联合注意力（参照 `:62-82` 主路：无 mask / 无 `ref_kv` / 无 `kv_out`）。

    顺序钉死：先逐头 `q_norm`/`k_norm`（头宽 RMS），后 split-half RoPE（参照 `:67`），
    再摊平头维走 SDPA（默认 `1/sqrt(head_dim)` 缩放，与 ComfyUI `optimized_attention` 同口径）。
    """
    b, n, _ = q.shape
    q = q.view(b, n, heads, -1)
    k = k.view(b, n, heads, -1)
    q, k = rope_split_half(q_norm(q), pe), rope_split_half(k_norm(k), pe)
    head_dim = int(q.shape[-1])
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.view(b, n, heads, head_dim).transpose(1, 2)
    out = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())
    return out.transpose(1, 2).reshape(b, n, heads * head_dim)


def patchify(x, patch=2):
    """`(B, C, h*patch, w*patch)` -> `(B, C*patch², h, w)`，通道序 = `c*patch² + ph*patch + pw`。

    与 ComfyUI `model_base` 的 patchify 同一条格序（`b c (h ph) (w pw) -> b (c ph pw) h w`）；
    MOSS 的 `video_embedder` 入口宽 128 = 32 x 2² 就是这一格的产物。
    """
    b, c, h, w = x.shape
    return x.reshape(b, c, h // patch, patch, w // patch, patch).permute(0, 1, 3, 5, 2, 4) \
             .reshape(b, c * patch * patch, h // patch, w // patch)


def unpatchify(x, patch=2):
    """`patchify` 的逆格：`(B, C*patch², h, w)` -> `(B, C, h*patch, w*patch)`。"""
    b, cc, h, w = x.shape
    c = cc // (patch * patch)
    return x.reshape(b, c, patch, patch, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c, h * patch, w * patch)


class RMSNorm(nn.Module):
    """MOSS 的 RMSNorm：只有 `weight` 一个参数（本机 header 里没有 bias/eps 键）。

    口径 `x * rsqrt(mean(x^2) + eps) * weight`，与 `F.rms_norm` 逐位同式（单测钉这一条）。
    """

    def __init__(self, dim, eps=MOSS_EMBED_EPS, device=None, dtype=None):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, device=device, dtype=dtype))

    def forward(self, x):
        import torch.nn.functional as F

        return F.rms_norm(x.float(), (self.weight.shape[0],),
                          weight=self.weight.float(), eps=self.eps).to(x.dtype)


class MossBlock(nn.Module):
    """主干一层：融合/拆开两档都认，层内矩阵全 `bias=False`（本机 header 事实）。

    `proj` 用 ModuleDict，参数路径就是权重键名（`layers.7.proj.ffn_up_gate.weight`），
    装载侧零改名、零拆分。
    """

    def __init__(self, dim, ffn_dim, heads, fused_qkv=True, device=None, dtype=None):
        super().__init__()
        head_dim = dim // heads
        self.fused_qkv = bool(fused_qkv)
        self.norm1 = RMSNorm(dim, device=device, dtype=dtype)
        self.norm2 = RMSNorm(dim, device=device, dtype=dtype)
        self.q_norm = RMSNorm(head_dim, device=device, dtype=dtype)
        self.k_norm = RMSNorm(head_dim, device=device, dtype=dtype)
        names = ("qkv", "o") if fused_qkv else ("q", "k", "v", "o")
        self.proj = nn.ModuleDict({
            name: nn.Linear(dim, 3 * dim if name == "qkv" else dim, bias=False,
                            device=device, dtype=dtype)
            for name in names})
        self.proj["ffn_up_gate"] = nn.Linear(dim, 2 * ffn_dim, bias=False,
                                             device=device, dtype=dtype)
        self.proj["ffn_down"] = nn.Linear(ffn_dim, dim, bias=False, device=device, dtype=dtype)
        self.heads = int(heads)

    def forward(self, x, mod, pe):
        """主干一层（参照 `:140-155`）：6 段调制槽位 + 融合/拆开两档 + situ 门控。

        槽位语义（参照 `:142/:150/:152/:155` 的 `mod[i]`/`mod[i+1]` = shift/scale）：
        `norm1` 吃 `(shift=mod[0], scale=mod[1])`、注意力残差门吃 `mod[2]`、
        `norm2` 吃 `(shift=mod[3], scale=mod[4])`、FFN 残差门吃 `mod[5]`。
        """
        y = modulated_rms_norm(x, self.norm1, mod[1], mod[0])
        if self.fused_qkv:
            q, k, v = self.proj["qkv"](y).chunk(3, dim=-1)
        else:
            q, k, v = self.proj["q"](y), self.proj["k"](y), self.proj["v"](y)
        x = x + self.proj["o"](attention(q, k, v, self.q_norm, self.k_norm, pe, self.heads)) * mod[2]
        y = modulated_rms_norm(x, self.norm2, mod[4], mod[3])
        up, gate = self.proj["ffn_up_gate"](y).chunk(2, dim=-1)
        return x + self.proj["ffn_down"](situ(up, gate)) * mod[5]


class MossTextBlock(nn.Module):
    """in-DiT 文本塔的一层（带 bias 档：本机 header 里 qkv/proj/ffn_* 全带 bias）。"""

    def __init__(self, dim, ffn_dim, heads, device=None, dtype=None):
        super().__init__()
        head_dim = dim // heads
        self.norm1 = RMSNorm(dim, device=device, dtype=dtype)
        self.norm2 = RMSNorm(dim, device=device, dtype=dtype)
        self.q_norm = RMSNorm(head_dim, device=device, dtype=dtype)
        self.k_norm = RMSNorm(head_dim, device=device, dtype=dtype)
        self.qkv = nn.Linear(dim, 3 * dim, device=device, dtype=dtype)
        self.proj = nn.Linear(dim, dim, device=device, dtype=dtype)
        self.ffn_gate = nn.Linear(dim, ffn_dim, device=device, dtype=dtype)
        self.ffn_up = nn.Linear(dim, ffn_dim, device=device, dtype=dtype)
        self.ffn_down = nn.Linear(ffn_dim, dim, device=device, dtype=dtype)
        self.heads = int(heads)

    def forward(self, x, pe):
        """文本塔一层（参照 `:100-105`）：**无调制**（ adaLN 只进主干层），norm 直进 qkv。"""
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        x = x + self.proj(attention(q, k, v, self.q_norm, self.k_norm, pe, self.heads))
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class MossTextEmbedder(nn.Module):
    """`text_embedder.proj`(4096->hidden) + 2 层 in-DiT 文本前处理塔。"""

    def __init__(self, text_dim, dim, ffn_dim, heads, blocks=2, device=None, dtype=None):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim, device=device, dtype=dtype)
        self.blocks = nn.ModuleList([MossTextBlock(dim, ffn_dim, heads, device=device,
                                                   dtype=dtype) for _ in range(blocks)])

    def forward(self, x, pe):
        """文本前处理（参照 `:114-121`）：`proj`(text_dim->hidden) 后进 2 层塔，pe 只吃文本段。"""
        x = self.proj(x)
        for block in self.blocks:
            x = block(x, pe)
        return x


class MossDiT(nn.Module):
    """MOSS-Image DiT 骨架（本机档：42 层 / hidden 3072 / ffn 8192 / 24 头 x 头宽 128 / 入口 128）。

    前向**未实现**：`forward` 显式抛 `component_not_ready`。本层交付的是"装得下、对得上"
    （骨架 + 落参 + 量化直挂 + 逐键对账），前向数值口径要对着参考实现对账（下一刀）。
    """

    def __init__(self, arch, device=None, dtype=None):
        super().__init__()
        dim, ffn, heads = int(arch["dim"]), int(arch["ffn_dim"]), int(arch["heads"])
        self.arch = dict(arch)
        self.dim, self.ffn_dim, self.heads = dim, ffn, heads
        self.head_dim = int(arch["head_dim"])
        self.latent_in = int(arch["latent_in"])
        self.patch = int(arch["patch"])
        self.latent_channels = int(arch["latent_channels"])
        self.time_in = int(arch["time_in"])
        self.mod_tokens = int(arch["mod_tokens"])
        self.head_mod_tokens = int(arch["head_mod_tokens"])
        # 四轴 RoPE 的轴宽事实（head_dim/4 x 4 轴）：前向刀用，本层只记进骨架
        self.rope_axes_dim = [self.head_dim // 4] * 4
        self.video_embedder = nn.Linear(self.latent_in, dim, device=device, dtype=dtype)
        self.text_embedder = MossTextEmbedder(int(arch["text_dim"]), dim, ffn, heads,
                                              int(arch["text_blocks"]), device=device, dtype=dtype)
        self.time_embedding = nn.Sequential(
            nn.Linear(int(arch["time_in"]), dim, device=device, dtype=dtype),
            nn.SiLU(),
            nn.Linear(dim, dim, device=device, dtype=dtype))
        self.shared_block_modulation = nn.Linear(dim, int(arch["mod_tokens"]) * dim,
                                                 device=device, dtype=dtype)
        self.layers = nn.ModuleList([
            MossBlock(dim, ffn, heads, fused_qkv=bool(arch["fused_qkv"]),
                      device=device, dtype=dtype)
            for _ in range(int(arch["layers"]))])
        self.final_norm_video = RMSNorm(dim, device=device, dtype=dtype)
        self.final_linear_video = nn.Linear(dim, self.latent_in, bias=False,
                                            device=device, dtype=dtype)
        self.video_head_modulation = nn.Linear(dim, int(arch["head_mod_tokens"]) * dim,
                                               device=device, dtype=dtype)

    def forward(self, x, timestep, context, transformer_options=None, **kwargs):
        """T2I 主路前向（参照 `:220-274` 的 `_forward`，砍掉参图 / mask / ComfyUI 钩子面）。

        输入 `x` = **已 patchify** 的潜变量 `(B, latent_in, h, w)`（`latent_in = 32 x patch²`，
        格序见 `patchify`）、`context` = TE 出的文本条件 `(B, text_len, text_dim)`；
        输出同形状 `(B, latent_in, h, w)`（出口只取图像段 `x[:, :h*w]`，参照 `:273`）。
        联合序列 = `cat([图像段, 文本段])`（参照 `:253`：图像在前、文本在后），42 层共享。

        未实现面显式失败，不静默降级：`ref_latents` / `ref_kv` / `ref_latents_method` /
        `context_attention_bias`（参照 `:198-211` 的参图预处理与 `:246-249` 的文本注意力偏置）、
        `transformer_options["rope_options"]`（NTK 轴缩放/平移）与 `patches_replace`（钩子面）。
        """
        def present(value):
            """kwargs 的"给了且非空"判定：张量不能进 `if`（真值歧义），空 list 视作没给。"""
            if value is None:
                return False
            if isinstance(value, (list, tuple)):
                return len(value) > 0
            if isinstance(value, torch.Tensor):
                return value.numel() > 0
            return bool(value)

        unsupported = [k for k in ("ref_latents", "ref_kv", "ref_latents_method",
                                   "context_attention_bias") if present(kwargs.get(k))]
        if unsupported:
            raise EngineError("component_not_ready",
                              f"MOSS 前向未实现参图/注意力偏置面（{unsupported}）："
                              f"参照的 preprocess_refs 与 ref_kv 联合序列段未对账",
                              details={"unsupported": unsupported})
        options = dict(transformer_options or {})
        blocked = [k for k in ("rope_options", "patches_replace") if options.get(k)]
        if blocked:
            raise EngineError("component_not_ready",
                              f"MOSS 前向未实现 transformer_options 面（{blocked}）",
                              details={"blocked": blocked})
        b, _, h, w = x.shape
        hw = h * w
        text_len = int(context.shape[1])
        dtype = x.dtype
        pe = rope_pe(rope_ids(h, w, text_len, device=x.device), self.rope_axes_dim)
        vec = self.time_embedding(timestep_embedding(timestep, self.time_in).to(dtype))
        mod = self.shared_block_modulation(vec).unflatten(-1, (self.mod_tokens, -1)).unsqueeze(2).unbind(1)
        head_shift, head_scale = self.video_head_modulation(vec).unflatten(-1, (self.head_mod_tokens, -1)) \
            .unsqueeze(2).unbind(1)
        txt = self.text_embedder(context, pe[:, hw:hw + text_len])
        x = torch.cat([self.video_embedder(x.flatten(2).transpose(1, 2)), txt], dim=1)
        del txt
        for block in self.layers:
            x = block(x, mod, pe)
        out = self.final_linear_video(modulated_rms_norm(x[:, :hw], self.final_norm_video,
                                                         head_scale, head_shift))
        return out.transpose(1, 2).reshape(b, self.latent_in, h, w)

def build_moss_dit(shapes, device="cpu", dtype=torch.bfloat16, param_device="meta"):
    """按 header 反解的宽度建骨架（meta 构图、参数不实体化），返回 (model, arch)。

    骨架走 meta：42 层 x 3072 的 bf16 整副骨架实体化 = 装载瞬态 ≈ 2x 常驻，逐张量落地
    （`put_param`/`attach_qt`）才是本引擎的装载口径（`quant/mount.py:build_empty`）。
    """
    arch = moss_dit_arch(shapes)
    ctor_device = "meta" if str(param_device) == "meta" else device
    model = build_empty(lambda: MossDiT(arch, device=ctor_device, dtype=dtype),
                        device=device, dtype=dtype, param_device=param_device)
    return model, arch


def _quant_pair(header, key, bare):
    """这组键在不在逐键量化域（`.comfy_quant` 档，带前缀/裸键两种记账都查）。"""
    from neolab.quant.header import quant_keys

    for candidate in (key, bare):
        qk, scale_key = quant_keys(header, candidate)
        if qk is not None:
            return qk, scale_key
    return None, None


def _has_layer_table_scale(header, key, bare):
    """层表系量化（无逐键 `.comfy_quant`，scale 挂在去 `.weight` 的前缀上）。"""
    for k in (key.removesuffix(".weight"), bare.removesuffix(".weight")):
        if k + ".weight_scale" in header:
            return True
    return False


def _prefix_mixed_quant(bare, scale_bases, quant_bases):
    """前缀混记的量化附属：把附属键也逐键剥前缀后再对一次账。

    真机 `pornmasterMoss_v1` 就是混记档 —— 权重键带 `model.diffusion_model.`、
    `.comfy_quant` 不带。`quant`/`plain` 分类只取决于"这键在不在量化域"，
    不能被 repack 前缀左右（落参侧同样逐键剥前缀，见 `load_moss_dit`）。
    """
    stem = bare.removesuffix(".weight")
    return (bare + ".weight_scale" in scale_bases
            or stem + ".weight_scale" in scale_bases
            or stem + ".comfy_quant" in quant_bases)


def _logical_shape(header, key, packed=None):
    """header 声明形状 -> 骨架要的逻辑形状（打包存储的 nvfp4/int4 行宽还原）。"""
    shape = tuple(header[key]["shape"])
    base = key.removesuffix(".weight")
    if header[key].get("dtype") == "U8" and base + ".weight_scale_2" in header:
        return (shape[0], shape[1] * 2)
    if packed and key in packed:
        return (shape[0], shape[1] * 2)
    return shape


def moss_dit_map(header, path="", form="", packed=None):
    """(header -> 对账计划)：装载会怎么落参、落多少。header-only，不载权重、不要 GPU。

    `mapped` = 裸键 -> 落参方式（quant = 量化域直挂 / plain = 落 Parameter）；
    `zero_fill` = 文件里没有、骨架要补恒等值的参数（bias 补零、`final_norm_video.weight` 补一）
    —— 本机 5 发真件全带 bias，这一支是为"只存权重的剪枝档"准备的口径，本机无样本可验装载级；
    `dropped` = 附属键与"看得见但不进骨架"的元数据键（明账，不静默丢）；
    `unmapped` = 骨架没有的键 + 缺了又不能补的参数 —— 装载期同一张判据（`weights_unsupported`）。
    """
    shapes = {}
    for key in header:
        if key == "__metadata__" or moss_is_sidecar(key):
            continue
        shapes[moss_bare_key(key)] = _logical_shape(header, key, packed)
    model, arch = build_moss_dit(shapes, device="cpu", dtype=torch.bfloat16,
                                 param_device="meta")
    params = dict(model.named_parameters())
    scale_bases = {moss_bare_key(k) for k in header if k.endswith(".weight_scale")}
    quant_bases = {moss_bare_key(k) for k in header if k.endswith(".comfy_quant")}
    mapped, dropped, unmapped, shape_bad = {}, [], [], []
    for key in header:
        if key == "__metadata__":
            continue
        if moss_is_sidecar(key):
            dropped.append(key)
            continue
        bare = moss_bare_key(key)
        if bare in MOSS_DROPPED_KEYS:
            dropped.append(bare)
            continue
        if bare not in params:
            unmapped.append(key)
            continue
        want, got = tuple(params[bare].shape), _logical_shape(header, key, packed)
        if got != want:
            shape_bad.append([bare, got, want])
            continue
        in_quant = (_quant_pair(header, key, bare)[0] is not None
                    or _has_layer_table_scale(header, key, bare)
                    or _prefix_mixed_quant(bare, scale_bases, quant_bases))
        mapped[bare] = "quant" if in_quant else "plain"
    zero_fill = sorted(set(params) - set(mapped))
    for key in zero_fill:
        if not (key.endswith(MOSS_ZERO_FILL_SUFFIX) or key in MOSS_ONE_FILL_KEYS):
            unmapped.append(f"<缺参数>{key}")
    return {
        "path": str(path), "form": form, "arch": arch,
        "weight_keys": len(shapes), "template_keys": len(params), "mapped": mapped,
        "quantized": sum(1 for v in mapped.values() if v == "quant"),
        "plain": sum(1 for v in mapped.values() if v == "plain"),
        "zero_fill": zero_fill, "dropped": sorted(dropped), "unmapped": sorted(unmapped),
        "shape_bad": shape_bad, "prefixes": moss_prefixes(list(header)),
    }


def moss_dit_plan(path):
    """文件版对账计划：读 header（含打包存储的逻辑形状还原）+ 量化形态，交给 `moss_dit_map`。"""
    header = read_header(path)
    return moss_dit_map(header, path=path, form=detect_quant_form(path),
                        packed=int4_packed_keys(path, header))





def load_moss_dit(path, device="cpu", dtype=torch.bfloat16, quant="int8", strict=True):
    """装载 MOSS DiT，返回 (model, arch, stats)。

    `quant` 是**请求档**（家族 `quant_formats = ("int8", "bf16")`，schema 侧已验收，
    装载器不嗅探文件名）：
      int8 = int8 码直挂量化域（`F.linear` 走 int8 核），plain 键原样落参；
      bf16 = 连 int8 码一起反量化成 bf16 前向（常驻变大，GEMM 走 bf16 核）。
    骨架走 meta、逐张量落地：装载瞬态 = 单张量。前向未实现（`MossDiT.forward` 显式 not_ready）。
    """
    plan = moss_dit_plan(path)
    name = Path(str(path)).name
    if plan["unmapped"]:
        raise EngineError("weights_unsupported",
                          f"{name} 带 {len(plan['unmapped'])} 条骨架对不上的键"
                          f"（前 3 条：{plan['unmapped'][:3]}）—— 架构变体或缺必需参数，显式拒绝",
                          details={"unmapped": plan["unmapped"][:12], "form": plan["form"]})
    if plan["shape_bad"]:
        raise EngineError("weights_unsupported",
                          f"{name} 有 {len(plan['shape_bad'])} 处形状对不上骨架"
                          f"（前 3 处：{plan['shape_bad'][:3]}）",
                          details={"shape_bad": plan["shape_bad"][:12]})
    model, arch = build_moss_dit(moss_dit_shapes(path), device=device, dtype=dtype)
    params = dict(model.named_parameters())
    injected, quantized, zero_filled = set(), 0, []
    on_gpu = torch.device(device).type != "cpu"
    dequant_int8 = str(quant) == "bf16"

    def put(key, tensor, as_quant=None):
        target = params[key]
        if tuple(tensor.shape) != tuple(target.shape):
            raise EngineError("weights_unsupported",
                              f"{key}: 权重形状 {tuple(tensor.shape)} 对不上骨架 "
                              f"{tuple(target.shape)}",
                              details={"key": key, "got": tuple(tensor.shape),
                                       "want": tuple(target.shape)})
        out = tensor.to(target.dtype)
        if on_gpu:
            out = out.to(device)
        if as_quant is None:
            put_param(model, key, out, requires_grad=False)
        else:
            attach_qt(model, key, as_quant)

    for entry in iter_entries(path, dtype, dequant_int8=dequant_int8, strip_prefix=False):
        kind, raw = entry[0], entry[1]
        if moss_is_sidecar(raw):
            continue
        key = moss_bare_key(raw)
        if key not in params or key in MOSS_DROPPED_KEYS:
            continue
        if kind == "int8":
            _, _, tensor, scale, convrot, group = entry
            if convrot and not group:
                raise EngineError("weights_unsupported", f"{key}: convrot 缺 group size")
            put(key, tensor, as_quant=qt_from(tensor, scale, dtype, convrot, group).to(device))
            quantized += 1
        elif kind == "nvfp4":
            _, _, tensor, block, global_scale = entry
            put(key, tensor, as_quant=qt_nvfp4_from(tensor, block, global_scale, dtype).to(device))
            quantized += 1
        else:
            put(key, entry[2])
        injected.add(key)

    for key in sorted(set(params) - injected):
        if key.endswith(MOSS_ZERO_FILL_SUFFIX):
            put(key, torch.zeros(params[key].shape))
            zero_filled.append(key)
        elif key in MOSS_ONE_FILL_KEYS:
            put(key, torch.ones(params[key].shape))
            zero_filled.append(key)
    missing = sorted(set(params) - injected - set(zero_filled))
    if strict and missing:
        raise EngineError("weights_unsupported",
                          f"{name} 有 {len(missing)} 条骨架参数没有权重（前 4 条：{missing[:4]}）",
                          details={"missing": missing[:12]})
    model.eval()
    stats = {"weight_keys": plan["weight_keys"], "template_keys": plan["template_keys"],
             "filled": len(injected) + len(zero_filled), "quantized": quantized,
             "plain": len(injected) - quantized, "zero_filled": zero_filled,
             "dropped": plan["dropped"], "unmapped": plan["unmapped"],
             "form": plan["form"], "quant": str(quant), "prefixes": plan["prefixes"],
             "layers": arch["layers"], "dim": arch["dim"], "ffn_dim": arch["ffn_dim"],
             "heads": arch["heads"], "head_dim": arch["head_dim"],
             "latent_in": arch["latent_in"], "text_dim": arch["text_dim"],
             "file_bytes": Path(str(path)).stat().st_size,
             "resident_bytes": resident_bytes(model)}
    return model, arch, stats

__all__ = [
    "MOSS_DROPPED_KEYS",
    "MOSS_HEAD_MOD_ORDER",
    "MOSS_MOD_ORDER",
    "MOSS_ROPE_AXES_NAMES",
    "MOSS_ZERO_FILL_SUFFIX",
    "MossBlock",
    "MossDiT",
    "MossTextBlock",
    "MossTextEmbedder",
    "RMSNorm",
    "attention",
    "build_moss_dit",
    "load_moss_dit",
    "modulated_rms_norm",
    "moss_dit_arch",
    "moss_dit_map",
    "moss_dit_plan",
    "moss_dit_shapes",
    "patchify",
    "rope_axis",
    "rope_ids",
    "rope_pe",
    "rope_split_half",
    "situ",
    "timestep_embedding",
    "unpatchify",
]

