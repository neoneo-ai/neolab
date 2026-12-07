"""Z-Image DiT（Lumina/NextDiT 骨架）+ 装载 + T2I 前向（M-Z1）。

前向数学 = 本机 ComfyUI 源件 `comfy/ldm/lumina/model.py` 的逐式转写（只读公式，
不 import ComfyUI、不搬源码）：`JointAttention` / `FeedForward`(SwiGLU) /
`JointTransformerBlock`(4 段 adaLN + tanh 门) / `FinalLayer` / `pad_tokens`
(`pad_zimage`) / `pos_ids_x` / `EmbedND`(`comfy/ldm/flux/layers.py`) /
`apply_rope1`(`comfy/ldm/flux/math.py`) / `TimestepEmbedder`(`mmdit.py:209-229`)。
骨架参数名逐键等于权重键名（`layers.7.attention.qkv` / `adaLN_modulation.0` /
`cap_embedder.1` / `final_layer.linear`），装载侧零改名、零拆分。

前向口径（全部有出处，不是推的）：
  · 时间 = `t = 1 - timesteps` 再过 `t_embedder(t * time_scale)`，`time_scale=1000`
    （`model.py:830`/`:841` + `model_detection.py:585`）-> 引擎侧传 sigma 本体；
  · 联合序列 = `cat([cap 段, x 段])`（`model.py:807`），出口只取图像段
    （`unpatchify` 的 `begin = cap_size[i]`，`model.py:640-642`）；
  · adaLN 四段 = `scale_msa | gate_msa | scale_mlp | gate_mlp`（`model.py:336`），
    门过 `tanh`（`model.py:338/346`），调制 = `x * (1 + scale)`（`model.py:40`）；
  · z_image_modulation：块的 adaLN 是 `Linear(min(dim,256), 4*dim)`，**无 SiLU**
    （`model.py:291-300`）；`FinalLayer` 的 adaLN 带 SiLU（`model.py:396-405`）；
  · `context_refiner` 的 `modulation=False`（`model.py:506-522`）：骨架不建 adaLN；
  · pad token：cap 段与 x 段各自 pad 到 `pad_tokens_multiple=32` 的倍数
    （`model.py:414-416`/`:658-662`/`:708-710`），pad 位参与注意力
    （`cap_mask` 在 `model.py:721` 被钉成 None，`mask=None` 在 `:813`）；
  · 出口取负：`return -img`（`model.py:874`）—— 引擎 euler 的 `x += (σ_next-σ)·v`
    里 v = x1 - x0，模型出数就是这个 v，家族 `predict` 原样交回。

未实现面显式失败（不静默降级）：`ref_latents`/`ref_contexts`（omni 多参考流的 offset 链，
`model.py:730-748`）、`siglip_feats`（Z-Image omni 视觉侧）、`clip_text_pooled`（NewBie 分支）、
`transformer_options["rope_options"]` 与 `patches`（ComfyUI 钩子面）。

热子核口径（2026-12-04 性能刀，逐位/耗时自证 = `reports/perf/zimage_kernel_probe.json`，
复跑 = `scripts/perf/zimage_kernel_probe.py`；A/B 开关 = 环境变量 `NEOLAB_ZIMAGE_HOT_PATH=0`
关掉全部三腿回到逐式复刻口径，不改变对外契约）：三条口径全部**照本机参照的出厂态**走，
只换实现、不改数值语义 —— 参照用的就是这几只核。
  · SDPA 后端优先级 = `comfy/ops.py:66-105`：FLASH > CUDNN > EFFICIENT > MATH
    （`set_priority`），小输入（nelement < 1024*128）直连旁路。torch 出厂优先级不含 cuDNN、
    本机 torch 无 FLASH → 直连落 mem-efficient：真几何 (1,4864,30,128) bf16 实测
    直连 0.299 ms/层，参照优先级 0.17–0.23 ms/层。口径 = 参照的**优先级队列**，不是"指定 cuDNN"：
    同一只 cuDNN 腿在两个窗里给出 2.51 ms 与 0.23 ms（首用图构建的热身次序），倍数只信整网腿。
    （参照出厂封装 `comfy.ops.scaled_dot_product_attention` 的正面对表在参照侧脚本
    `tools/reference/zimage_ref_attention.py`——M2 红线让引擎侧与 comfy 保持零接触，
    探针只读它的 JSON 产物；跨解释器只比量级不比逐位。）
  · qk_norm + RoPE 融合核 = `comfy/ldm/lumina/model.py:159-169` 的 `ck.rms_rope`
    （头内 RMS 与相邻对旋转一核做完，eps = `finfo(float32).eps`）。与逐式复刻的偏离 =
    maxabs 0.0156 / meanabs 2e-8（bf16 1 ulp 级）；0.64–1.17 → 0.157–0.159 ms/层（4.0–7.5×）。
    ck 缺席（无 CUDA / 无该核）时走逐式复刻——落档由 `hot_path_status()` 自证，不静默。
  · RMSNorm 吃模型 dtype = `comfy/ops.py` 的 `RMSNorm`（torch 原生 `F.rms_norm`）：
    原先的 fp32 往返在 bf16 上逐位多余（实测 maxabs=0.0，逐位同），0.031 → 0.030 ms/层×4 只。
整网净效应（int8 真载 + 832×1216 真几何，B=1，干净窗 `--perf --hold-down` 实测）：单步 226.2 → 148.2 ms
（1.53×），9 步整链 0.2264 → 0.1491 s/步（1.52×）；链终去噪值与改前口径 top-100 重合 60/100
（bf16 1-ulp 级偏离在 9 步噪声链上的自然放大，同种子同噪声重跑逐位同 = 探针 `hot_on_repeat_bitwise`）。
"""
from __future__ import annotations

import inspect
import math
import os
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from neolab.errors import EngineError
from neolab.parts.z_image.keymap import (
    ZIMAGE_AXES_DIMS,
    ZIMAGE_AXES_LENS,
    ZIMAGE_LATENT_CHANNELS,
    ZIMAGE_LAYER_REQUIRED,
    ZIMAGE_LAYERS,
    ZIMAGE_MAIN_REQUIRED,
    ZIMAGE_MOD_IN,
    ZIMAGE_MOD_TOKENS,
    ZIMAGE_NORM_EPS,
    ZIMAGE_PAD_KEYS,
    ZIMAGE_PAD_MULTIPLE,
    ZIMAGE_PATCH,
    ZIMAGE_REFINER_LAYERS,
    ZIMAGE_ROPE_THETA,
    ZIMAGE_SPATIAL_DOWN,
    ZIMAGE_T_EMBED_DIM,
    ZIMAGE_TIME_SCALE,
    classify_zimage_dit,
    zimage_bare_key,
    zimage_dit_shape_ok,
    zimage_is_dit_keys,
    zimage_is_sidecar,
    zimage_prefixes,
    zimage_shape_facts,
)
from neolab.quant.dequant import iter_entries
from neolab.quant.header import (
    detect_quant_form,
    int4_packed_keys,
    quant_keys,
    read_header,
)
from neolab.quant.mount import (
    attach_qt,
    build_empty,
    put_param,
    qt_from,
    resident_bytes,
)

# ================= 热子核落档（三腿，出处与实测见模块 docstring）=================
# 三条口径全部照本机参照的出厂态走：只换实现，不改数值语义 —— 参照用的就是这几只核。
# 对外契约不因此改变：家族契约里没有任何"注意力用哪个后端"的字段，数值口径在 A/B 探针里记账。

_HOT_PATH_OFF = os.environ.get("NEOLAB_ZIMAGE_HOT_PATH", "1").strip().lower() in (
    "0", "false", "off", "no")

# SDPA 后端优先级 = comfy/ops.py:66-105 出厂态；探测不成立（无 sdpa_kernel 的旧 torch）= 直连。
_SDPA_PRIORITY: list | None = None
if not _HOT_PATH_OFF and torch.cuda.is_available():
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel as _sdpa_kernel

        if "set_priority" in inspect.signature(_sdpa_kernel).parameters:
            _SDPA_PRIORITY = [
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.CUDNN_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.MATH,
            ]
    except (ModuleNotFoundError, TypeError, AttributeError):
        _SDPA_PRIORITY = None

# 小输入直连阈值 = ops.py:84 的 `1024 * 128` 元素。换算到本家族（30 头 ×128 维）= 序列 < 34 token
# 才触发：真图几何（S≥3968）恒走优先级，只有极小几何（测试/缩略）省掉调度开销。
_SDPA_SMALL_NELEMENT = 1024 * 128

# ck.rms_rope 惰性探一次：None=未探 / False=缺席（走逐式复刻）/ callable=融合核。
_CK_RMS_ROPE: object | None = None


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """注意力核走参照的后端优先级（cuDNN 在本机是真最快路径，实测见 docstring）。"""
    if _SDPA_PRIORITY is None or q.nelement() < _SDPA_SMALL_NELEMENT:
        return F.scaled_dot_product_attention(q, k, v)
    with _sdpa_kernel(_SDPA_PRIORITY, set_priority=True):
        return F.scaled_dot_product_attention(q, k, v)


def _fused_qk_norm_rope(xq, xk, freqs_cis, q_norm_weight, k_norm_weight):
    """qk_norm + RoPE 一核做完（参照 model.py:164 的 `ck.rms_rope`）；门不成立返回 None。

    门（全在调用方形状上，不靠运气）：热口径没关 + q/k 头数相等（`n_rep == 1`，参照也是
    这一支走 `rms_rope`）+ CUDA 上的 bf16/fp16 + head_dim 吃 4 对齐 + 旋转表是 fp32。
    任何一条不成立 = 走逐式复刻（CPU 与 fp32 的数值口径因此逐位不变）。
    """
    global _CK_RMS_ROPE
    if _HOT_PATH_OFF:
        return None
    if (xq.shape[-2] != xk.shape[-2] or not xq.is_cuda
            or xq.dtype not in (torch.bfloat16, torch.float16)
            or xq.shape[-1] % 4 or freqs_cis.dtype != torch.float32):
        return None
    if _CK_RMS_ROPE is None:
        try:
            import comfy_kitchen as _ck

            _CK_RMS_ROPE = getattr(_ck, "rms_rope", False)
        except Exception:  # noqa: BLE001 - ck 缺席走逐式复刻，落档由 hot_path_status() 自证
            _CK_RMS_ROPE = False
    if not callable(_CK_RMS_ROPE):
        return None
    return _CK_RMS_ROPE(xq, xk, freqs_cis, q_norm_weight, k_norm_weight,
                        torch.finfo(torch.float32).eps)


def hot_path_status() -> dict:
    """热子核落档自证：这台机器上三腿各自落在哪条实现（探针/账本读它，不靠嘴说）。"""
    return {
        "off_env": _HOT_PATH_OFF,
        "sdpa_priority": None if _SDPA_PRIORITY is None else [b.name for b in _SDPA_PRIORITY],
        "ck_rms_rope": ("not_probed" if _CK_RMS_ROPE is None
                        else callable(_CK_RMS_ROPE)),
        "rms_norm_native": True,
    }


# 看得见但不进骨架的键：Lumina 2.0 的 `norm_final`，ComfyUI 自己在 `lumina/model.py:614-615`
# 注释掉了（"isn't actually used for anything"）。写者侧留着 -> 进 `dropped` 明账，不静默丢。
ZIMAGE_DROPPED_KEYS = ("norm_final.weight",)
ZIMAGE_ZERO_FILL_SUFFIX = ".bias"
_LAYER_RE = re.compile(r"^(layers|noise_refiner|context_refiner)\.(\d+)\.")


def pad_to_patch_size(x, patch_size=(2, 2), padding_mode="circular"):
    """把空间边长补到 patch 的倍数（`common_dit.py:5-13` 同式，circular pad）。"""
    pad = ()
    for i in range(x.ndim - 2):
        pad = (0, (patch_size[i] - x.shape[i + 2] % patch_size[i]) % patch_size[i]) + pad
    if not pad:
        return x
    return F.pad(x, pad, mode=padding_mode)


def patchify(x, patch=ZIMAGE_PATCH):
    """`(B,C,H,W)` -> `(B, H'*W', patch^2*C)`，通道序 `(ph*pW + pw)*C + c`。

    逐式 = `model.py:706` 的 `view(B,C,H',pH,W',pW).permute(0,2,4,3,5,1).flatten(3).flatten(1,2)`。
    与引擎里 Flux2/MOSS 那条 `c*patch^2 + ph*patch + pw` 的通道序**不是同一格** ——
    Lumina 把 (ph,pw) 放在通道序高位，接错就是整张图 2x2 打乱。
    """
    b, c, h, w = x.shape
    ph = pw = int(patch)
    return (x.view(b, c, h // ph, ph, w // pw, pw).permute(0, 2, 4, 3, 5, 1)
            .flatten(3).flatten(1, 2))


def unpatchify(x, height, width, patch=ZIMAGE_PATCH, channels=16):
    """`patchify` 的逆格：`(B, N, patch^2*C)` -> `(B, C, height, width)`（`model.py:640-647`）。"""
    b, n, cc = x.shape
    ph = pw = int(patch)
    h, w = int(height) // ph, int(width) // pw
    if n < h * w:
        raise EngineError("latent_grid_indivisible", f"unpatchify 要 {h * w} 个 token，收到 {n}")
    if cc != channels * ph * pw:
        raise EngineError("latent_channels_mismatch",
                          f"unpatchify 通道宽 {cc} != {channels} x patch^2 {ph * pw}")
    return x[:, :h * w].view(b, h, w, ph, pw, channels).permute(0, 5, 1, 3, 2, 4) \
             .reshape(b, channels, int(height), int(width))


def pad_tokens(feats, pad_token, multiple):
    """pad 到 `multiple` 的倍数（`model.py:414-416` 的 `pad_zimage`）-> `(padded, pad_extra)`。"""
    pad_extra = (-feats.shape[1]) % int(multiple)
    if pad_extra == 0:
        return feats, 0
    fill = pad_token.to(device=feats.device, dtype=feats.dtype, copy=True)
    fill = fill.unsqueeze(0).repeat(feats.shape[0], pad_extra, 1)
    return torch.cat((feats, fill), dim=1), pad_extra


def timestep_embedding(t, dim=ZIMAGE_T_EMBED_DIM, max_period=10000):
    """标准 DiT sinusoid（`mmdit.py:9` 从 `.util` 导入的那一只，**无 time_factor**）。

    与 `parts/krea2/dit.py:timestep_embedding`（flux `layers.py` 那条 `time_factor=1000`）
    不是同一条口径：Z-Image 的 1000 倍在模型里显式写成 `t * time_scale`（`model.py:841`）。
    """
    half = int(dim) // 2
    freqs = torch.exp(-math.log(max_period)
                      * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if int(dim) % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb.to(t) if torch.is_floating_point(t) else emb


def _supports_fp64(device):
    """设备吃不吃 fp64（`model_management.supports_fp64` 的同口径探测，CPU 恒真）。"""
    device = torch.device(device)
    if device.type == "cpu":
        return True
    try:
        torch.zeros(1, dtype=torch.float64, device=device)
        return True
    except (RuntimeError, TypeError):
        return False


def rope(pos, dim, theta):
    """单轴旋转表 `(..., dim/2, 2, 2)`（`flux/math.py:17-29` 同式）。

    `omega = 1 / theta**linspace(0,(dim-2)/dim)`；频率在 fp64 上算（不支持 fp64 的设备
    退回 CPU），落回 fp32。旋转矩阵 `[[c,-s],[s,c]]` 是**相邻对**口径（`flux/math.py:33`
    的 `reshape(...,-1,1,2)`）—— 与 MOSS 的跨半对 split-half 不是同一条，接错整层 RoPE 错位。
    """
    device = pos.device if _supports_fp64(pos.device) else torch.device("cpu")
    scale = torch.linspace(0, (int(dim) - 2) / float(dim), steps=int(dim) // 2,
                           dtype=torch.float64, device=device)
    omega = 1.0 / (theta ** scale)
    out = torch.einsum("...n,d->...nd", pos.to(dtype=torch.float32, device=device), omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    out = out.reshape(*out.shape[:-1], 2, 2)
    return out.to(dtype=torch.float32, device=pos.device)


class EmbedND(nn.Module):
    """三轴 RoPE 表（`flux/layers.py:12-26`）：`ids (B,N,3)` -> `(B,1,N,sum(axes/2),2,2)`。"""

    def __init__(self, dim, theta, axes_dim):
        super().__init__()
        self.dim = int(dim)
        self.theta = float(theta)
        self.axes_dim = [int(a) for a in axes_dim]

    def forward(self, ids):
        emb = torch.cat([rope(ids[..., i], self.axes_dim[i], self.theta)
                         for i in range(ids.shape[-1])], dim=-3)
        return emb.unsqueeze(1)


def apply_rope1(x, freqs_cis):
    """相邻对旋转（`flux/math.py:32-40` 的 `_apply_rope1` 逐式）：第 j 对 = `x[2j], x[2j+1]`。"""
    x_ = x.to(dtype=freqs_cis.dtype).reshape(*x.shape[:-1], -1, 1, 2)
    if x_.shape[2] != 1 and freqs_cis.shape[2] != 1 and x_.shape[2] != freqs_cis.shape[2]:
        freqs_cis = freqs_cis[:, :, :x_.shape[2]]
    out = freqs_cis[..., 0] * x_[..., 0]
    out = out.addcmul_(freqs_cis[..., 1], x_[..., 1])
    return out.reshape(*x.shape).type_as(x)


def modulate(x, scale):
    """`x * (1 + scale.unsqueeze(1))`（`model.py:38-40` 的无 timestep_zero 分支）。"""
    return x * (1 + scale.unsqueeze(1))


def apply_gate(gate, x):
    """`gate * x`（`model.py:53-65` 的无 timestep_zero 分支；调用侧的 gate 已过 `tanh`）。"""
    return gate * x


class RMSNorm(nn.Module):
    """ComfyUI `ops.RMSNorm` 口径：参图只有 `weight`（`eps` 是构造参数，不是参数）。

    实现吃模型 dtype（torch 原生 `F.rms_norm`，torch 内部对 bf16/fp16 用 fp32 累加器）——
    参照就是这条路径；原先的 `x.float() -> 算 -> 落回` 往返在 bf16 上逐位多余
    （实测 maxabs=0.0，前处理腿 0.263 -> 0.029 ms/层×4 只，探针腿 pre_norm）。
    """

    def __init__(self, dim, eps=None, device=None, dtype=None):
        super().__init__()
        self.eps = None if eps is None else float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim), device=device, dtype=dtype))

    def forward(self, x):
        eps = self.eps if self.eps is not None else torch.finfo(torch.float32).eps
        return F.rms_norm(x, (self.weight.shape[0],), weight=self.weight, eps=eps)


def zimage_ffn_width(dim, multiple_of=256, multiplier=8.0 / 3.0):
    """FFN 内宽 = `multiple_of * ceil(multiplier*dim / multiple_of)`（`model.py:206-208`）。"""
    hidden = int(float(multiplier) * int(dim))
    m = int(multiple_of)
    return m * ((hidden + m - 1) // m)


class JointAttention(nn.Module):
    """融合 QKV 联合注意力（`model.py:76-180`）：q|k|v 行切三段 + 头内 RMS + 相邻对 RoPE。

    Z-Image 的 `n_kv_heads == n_heads`（本机 header：qkv 宽 = 3*dim）-> `n_rep = 1`，
    k/v 不重复；表式按 `n_heads/n_kv_heads` 建，带 GQA 的 Lumina 变体同一条路走得通。
    """

    def __init__(self, dim, n_heads, n_kv_heads=None, qk_norm=True, out_bias=False,
                 device=None, dtype=None):
        super().__init__()
        self.n_heads = int(n_heads)
        self.n_kv_heads = self.n_heads if n_kv_heads is None else int(n_kv_heads)
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = int(dim) // self.n_heads
        self.qk_norm = bool(qk_norm)
        self.qkv = nn.Linear(dim, (self.n_heads + 2 * self.n_kv_heads) * self.head_dim,
                             bias=False, device=device, dtype=dtype)
        self.out = nn.Linear(self.n_heads * self.head_dim, int(dim), bias=out_bias,
                             device=device, dtype=dtype)
        if self.qk_norm:
            # 头内 RMS 不给 eps（`model.py:121-122`），前向的 epsilon = `finfo(eps)`（`:161`）
            self.q_norm = RMSNorm(self.head_dim, eps=None, device=device, dtype=dtype)
            self.k_norm = RMSNorm(self.head_dim, eps=None, device=device, dtype=dtype)
        else:
            self.q_norm = self.k_norm = nn.Identity()

    def forward(self, x, freqs_cis):
        bsz, seqlen, _ = x.shape
        qd, kd = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim
        xq, xk, xv = self.qkv(x).split([qd, kd, kd], dim=-1)
        xq = xq.view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        if self.qk_norm:
            # 口径 = 参照的融合核 `ck.rms_rope`（`model.py:159-169`）：头内 RMS 与相邻对旋转
            # 一核做完，epsilon = `finfo(float32).eps`（`:161`）。核缺席（无 CUDA / 无 ck）时
            # 走逐式等价复刻 —— 归一在 fp32 域做，旋转表是 fp32；落档 `hot_path_status()` 可见。
            fused = None
            if self.n_rep == 1:
                fused = _fused_qk_norm_rope(xq, xk, freqs_cis,
                                            self.q_norm.weight, self.k_norm.weight)
            if fused is None:
                xq = apply_rope1(self.q_norm(xq), freqs_cis)
                xk = apply_rope1(self.k_norm(xk), freqs_cis)
            else:
                xq, xk = fused
        if self.n_rep > 1:
            xk = xk.unsqueeze(3).repeat(1, 1, 1, self.n_rep, 1).flatten(2, 3)
            xv = xv.unsqueeze(3).repeat(1, 1, 1, self.n_rep, 1).flatten(2, 3)
        # 不强制 contiguous：transpose 后末维连续，cuDNN/mem-efficient/math 都吃（实测逐位同，
        # 探针腿 attn_block/nocontig）；每次 transpose 都拷一份 60 MB 是白付的。
        out = _sdpa(xq.transpose(1, 2), xk.transpose(1, 2), xv.transpose(1, 2))
        return self.out(out.transpose(1, 2).reshape(bsz, seqlen, qd))


class FeedForward(nn.Module):
    """SwiGLU（`model.py:183-237`）：`w2(silu(w1(x)) * w3(x))`，三件全 `bias=False`。"""

    def __init__(self, dim, hidden_dim, device=None, dtype=None):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False, device=device, dtype=dtype)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False, device=device, dtype=dtype)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False, device=device, dtype=dtype)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class JointTransformerBlock(nn.Module):
    """一层联合块（`model.py:240-366`）：`modulation=True` 建 adaLN，`False` 不建。

    `z_image_modulation` 档 = adaLN 是 `Sequential(Linear(min(dim,256), 4*dim, bias))`，
    **无 SiLU**（`model.py:291-300`）。四段语义 = `scale_msa | gate_msa | scale_mlp | gate_mlp`。
    """

    def __init__(self, dim, ffn_dim, n_heads, n_kv_heads=None, norm_eps=ZIMAGE_NORM_EPS,
                 qk_norm=True, modulation=True, device=None, dtype=None):
        super().__init__()
        self.modulation = bool(modulation)
        self.attention = JointAttention(dim, n_heads, n_kv_heads, qk_norm=qk_norm,
                                        out_bias=False, device=device, dtype=dtype)
        self.feed_forward = FeedForward(dim, ffn_dim, device=device, dtype=dtype)
        self.attention_norm1 = RMSNorm(dim, eps=norm_eps, device=device, dtype=dtype)
        self.ffn_norm1 = RMSNorm(dim, eps=norm_eps, device=device, dtype=dtype)
        self.attention_norm2 = RMSNorm(dim, eps=norm_eps, device=device, dtype=dtype)
        self.ffn_norm2 = RMSNorm(dim, eps=norm_eps, device=device, dtype=dtype)
        if self.modulation:
            self.adaLN_modulation = nn.Sequential(
                nn.Linear(min(int(dim), ZIMAGE_MOD_IN), ZIMAGE_MOD_TOKENS * int(dim),
                          bias=True, device=device, dtype=dtype))

    def forward(self, x, freqs_cis, adaln_input=None):
        if self.modulation:
            if adaln_input is None:
                raise EngineError("cond_missing",
                                  "本层带 adaLN，前向必须给 adaln_input（时间嵌入向量）")
            scale_msa, gate_msa, scale_mlp, gate_mlp = \
                self.adaLN_modulation(adaln_input).chunk(ZIMAGE_MOD_TOKENS, dim=1)
            x = x + apply_gate(gate_msa.tanh().unsqueeze(1), self.attention_norm2(
                self.attention(modulate(self.attention_norm1(x), scale_msa), freqs_cis)))
            return x + apply_gate(gate_mlp.tanh().unsqueeze(1), self.ffn_norm2(
                self.feed_forward(modulate(self.ffn_norm1(x), scale_mlp))))
        if adaln_input is not None:
            raise EngineError("cond_unsupported",
                              "context_refiner 层 modulation=False，前向不该传 adaln_input")
        x = x + self.attention_norm2(self.attention(self.attention_norm1(x), freqs_cis))
        return x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))


class FinalLayer(nn.Module):
    """输出头（`model.py:369-411`）：LayerNorm(无仿射) -> `x*(1+scale)` -> Linear(patch²*C)。"""

    def __init__(self, dim, patch_size, out_channels, device=None, dtype=None):
        super().__init__()
        self.norm_final = nn.LayerNorm(int(dim), elementwise_affine=False, eps=1e-6,
                                       device=device, dtype=dtype)
        self.linear = nn.Linear(dim, int(patch_size) * int(patch_size) * int(out_channels),
                                bias=True, device=device, dtype=dtype)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(min(int(dim), ZIMAGE_MOD_IN), int(dim), bias=True,
                      device=device, dtype=dtype))

    def forward(self, x, adaln_input):
        return self.linear(modulate(self.norm_final(x), self.adaLN_modulation(adaln_input)))


def pos_ids_x(start_t, h_tokens, w_tokens, batch_size, device):
    """图像段的三轴坐标表（`model.py:419-435` 的 `pos_ids_x` 无 rope_options 分支）。

    坐标事实（全部来自参照，不是推的）：轴0 = `cap_feats_len + 1`（图像整幅共用一个时间轴位，
    排在 cap 段之后），轴1 = 行 `0..H'-1`，轴2 = 列 `0..W'-1`。**不居中**（与 MOSS 的
    `-(h-1)/2` 居中口径不同），也没有 rope_options 的缩放/平移（未实现面）。
    """
    ids = torch.zeros(int(batch_size), int(h_tokens) * int(w_tokens), 3,
                      dtype=torch.float32, device=device)
    ids[:, :, 0] = float(start_t)
    ids[:, :, 1] = torch.arange(int(h_tokens), dtype=torch.float32, device=device) \
        .view(-1, 1).repeat(1, int(w_tokens)).flatten()
    ids[:, :, 2] = torch.arange(int(w_tokens), dtype=torch.float32, device=device) \
        .view(1, -1).repeat(int(h_tokens), 1).flatten()
    return ids


class TimestepEmbedder(nn.Module):
    """`mmdit.py:209-229` 同式：`Linear(256,1024) -> SiLU -> Linear(1024,256)`，全带 bias。"""

    def __init__(self, hidden_size, frequency_embedding_size=ZIMAGE_T_EMBED_DIM,
                 output_size=None, device=None, dtype=None):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.frequency_embedding_size = int(frequency_embedding_size)
        self.output_size = int(output_size) if output_size else int(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(self.frequency_embedding_size, self.hidden_size, bias=True,
                      device=device, dtype=dtype),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.output_size, bias=True,
                      device=device, dtype=dtype))

    def forward(self, t, dtype=None):
        dtype = dtype or self.mlp[0].weight.dtype
        return self.mlp(timestep_embedding(t, self.frequency_embedding_size).to(dtype))


class ZImageDiT(nn.Module):
    """Z-Image 的 DiT 骨架（本机档：30 层 / dim 3840 / 30 头 x 128 / FFN 10240 / 入口 64）。

    骨架参数名逐键等于权重键名（`layers.7.attention.qkv` / `cap_embedder.1` /
    `final_layer.adaLN_modulation.1` / `x_pad_token`），装载侧零改名、零拆分。
    """

    def __init__(self, arch, device=None, dtype=None):
        super().__init__()
        self.arch = dict(arch)
        dim = int(arch["dim"])
        heads, kv = int(arch["heads"]), int(arch["kv_heads"])
        self.dim, self.heads, self.kv_heads = dim, heads, kv
        self.head_dim = int(arch["head_dim"])
        self.patch = int(arch["patch"])
        self.in_channels = int(arch["in_channels"])
        self.out_channels = int(arch["out_channels"])
        self.embed_in = int(arch["embed_in"])
        self.cap_feat_dim = int(arch["cap_feat_dim"])
        self.time_scale = float(arch["time_scale"])
        self.pad_multiple = int(arch["pad_tokens_multiple"]) if arch["pad_tokens_multiple"] else None
        eps, qk, ffn = float(arch["norm_eps"]), bool(arch["qk_norm"]), int(arch["ffn_dim"])
        self.x_embedder = nn.Linear(self.embed_in, dim, bias=True, device=device, dtype=dtype)
        self.t_embedder = TimestepEmbedder(int(arch["time_hidden"]), int(arch["time_freq_dim"]),
                                           output_size=int(arch["time_out"]),
                                           device=device, dtype=dtype)
        self.cap_embedder = nn.Sequential(
            RMSNorm(self.cap_feat_dim, eps=eps, device=device, dtype=dtype),
            nn.Linear(self.cap_feat_dim, dim, bias=True, device=device, dtype=dtype))
        self.noise_refiner = nn.ModuleList([
            JointTransformerBlock(dim, ffn, heads, kv, eps, qk, modulation=True,
                                  device=device, dtype=dtype)
            for _ in range(int(arch["noise_refiners"]))])
        self.context_refiner = nn.ModuleList([
            JointTransformerBlock(dim, ffn, heads, kv, eps, qk, modulation=False,
                                  device=device, dtype=dtype)
            for _ in range(int(arch["context_refiners"]))])
        self.layers = nn.ModuleList([
            JointTransformerBlock(dim, ffn, heads, kv, eps, qk, modulation=True,
                                  device=device, dtype=dtype)
            for _ in range(int(arch["layers"]))])
        self.final_layer = FinalLayer(dim, self.patch, self.out_channels,
                                      device=device, dtype=dtype)
        if self.pad_multiple:
            self.x_pad_token = nn.Parameter(torch.empty(1, dim, device=device, dtype=dtype))
            self.cap_pad_token = nn.Parameter(torch.empty(1, dim, device=device, dtype=dtype))
        else:
            self.x_pad_token = self.cap_pad_token = None
        axes = [int(a) for a in arch["axes_dims"]]
        if sum(axes) != self.head_dim:
            raise EngineError("weights_unsupported",
                              f"axes_dims 之和 {sum(axes)} != head_dim {self.head_dim}")
        self.rope_embedder = EmbedND(self.head_dim, float(arch["rope_theta"]), axes)

    def forward(self, x, timesteps, context, num_tokens=None, attention_mask=None,
                transformer_options=None, **kwargs):
        """T2I 主路（`model.py:825-874` 的 `_forward`，砍掉 omni 与钩子面）。

        输入 `x` = AE 格潜变量 `(B,16,H/8,W/8)`（patchify 在模型内做，与参照同）；
        `timesteps` = sigma 本体（模型内 `t = 1-t` 再乘 `time_scale=1000`）；
        `context` = TE 出的 `(B,S,2560)`；输出与 `x` 同形 = 速度场 v = x1 - x0（`-img`）。
        `attention_mask` / `num_tokens` 收下不用：参照把 `cap_mask` 钉成 None（`model.py:721`）、
        `mask=None`（`:813`），pad 位本来就参与注意力。
        """
        unsupported = [k for k in ("ref_latents", "ref_contexts", "siglip_feats",
                                   "clip_text_pooled") if kwargs.get(k) not in (None, [], (), {})]
        if unsupported:
            raise EngineError("component_not_ready",
                              f"Z-Image 前向未实现 omni 参考面（{unsupported}）："
                              "参照 embed_all 的 offset 链与 siglip 支路未对账",
                              details={"unsupported": unsupported})
        options = dict(transformer_options or {})
        blocked = [k for k in ("rope_options", "patches") if options.get(k)]
        if blocked:
            raise EngineError("component_not_ready",
                              f"Z-Image 前向未实现 transformer_options 面（{blocked}）",
                              details={"blocked": blocked})
        bs, _, h, w = x.shape
        patch = self.patch
        x = pad_to_patch_size(x, (patch, patch))
        t = 1.0 - timesteps.to(device=x.device, dtype=x.dtype)
        adaln_input = self.t_embedder(t * self.time_scale, dtype=x.dtype)

        cap = self.cap_embedder(context.to(device=x.device, dtype=x.dtype))
        # 条件段与图像段同批：参照（ComfyUI）在采样侧就把 cond 重复到批上（CFG 双批 = 批 2）。
        # 这里显式对齐并执法（批不成整数倍 = 显式失败），绝不让 `cap_pe`（批 bs）与 `cap`（批 1）
        # 靠 torch 的隐式广播对上——那条路会在 `apply_rope1` 的 reshape 上炸出形状墙。
        cap_b = int(cap.shape[0])
        if cap_b != bs:
            if cap_b <= 0 or bs % cap_b:
                raise EngineError("cond_batch_mismatch",
                                  f"条件批 {cap_b} 与潜变量批 {bs} 不成整数倍，无法对齐联合序列",
                                  details={"cond_batch": cap_b, "latent_batch": bs})
            cap = cap.repeat(bs // cap_b, 1, 1)
        cap_len = int(cap.shape[1])
        if self.pad_multiple:
            cap, _ = pad_tokens(cap, self.cap_pad_token, self.pad_multiple)
        cap_ids = torch.zeros(bs, cap.shape[1], 3, dtype=torch.float32, device=x.device)
        cap_ids[:, :, 0] = torch.arange(cap.shape[1], dtype=torch.float32,
                                        device=x.device) + 1.0
        cap_pe = self.rope_embedder(cap_ids).movedim(1, 2)

        x = self.x_embedder(patchify(x, patch))
        h_tokens, w_tokens = h // patch, w // patch
        x_ids = pos_ids_x(cap_len + 1, h_tokens, w_tokens, bs, x.device)
        if self.pad_multiple:
            x, pad_extra = pad_tokens(x, self.x_pad_token, self.pad_multiple)
            if pad_extra:
                x_ids = F.pad(x_ids, (0, 0, 0, pad_extra))
        x_pe = self.rope_embedder(x_ids).movedim(1, 2)

        for layer in self.context_refiner:
            cap = layer(cap, cap_pe)
        for layer in self.noise_refiner:
            x = layer(x, x_pe, adaln_input)
        img = torch.cat([cap, x], dim=1)
        pe = torch.cat([cap_pe, x_pe], dim=1)
        for layer in self.layers:
            img = layer(img, pe, adaln_input)
        # 出口只取图像段（参照 `unpatchify` 的 `begin = cap_size[i]`，`model.py:640-642`）：
        # FinalLayer 是逐位的，先切后过与参照先过后切逐位同，省下 cap 段的输出投影。
        out = self.final_layer(img[:, cap.shape[1]:], adaln_input)
        return -unpatchify(out, h, w, patch, self.out_channels)


def zimage_dit_shapes(path):
    """权重文件 header -> (裸键 -> 逻辑形状)：逐键剥前缀、去附属键、还原 int4/nvfp4 打包行宽。"""
    from neolab.quant.header import logical_weight_shape

    header = read_header(path)
    packed = int4_packed_keys(path, header)
    out = {}
    for key in header:
        if key == "__metadata__" or zimage_is_sidecar(key):
            continue
        out[zimage_bare_key(key)] = logical_weight_shape(header, key, packed)
    return out


def _tails(shapes, group, idx):
    pref = f"{group}.{idx}."
    return {k[len(pref):] for k in shapes if k.startswith(pref)}


def _complete(shapes, group, idx, required, no_adaln=False):
    tails = _tails(shapes, group, idx)
    ok = all(any(t == s or t.startswith(s + ".") for t in tails) for s in required)
    if no_adaln and any(t.startswith("adaLN_modulation") for t in tails):
        return False
    return ok


def zimage_dit_arch(shapes):
    """header 形状 -> 骨架参数。读不到就显式失败，不猜默认值。

    三道执法（判据全部来自本机 16 发真件的 header 事实，与识别面共用同一份 keymap）：
      1. 签名：不是 Z-Image DiT 就是 `family_unsupported`；
      2. 宽度：锚点形状对不上 `keymap` 事实就是 `weights_unsupported`，且各层矩阵宽度必须一致；
      3. 层完整性：主干/noise_refiner 每层凑齐 adaLN 档，context_refiner 每层凑齐无 adaLN 档
         （带 adaLN = 架构变体，显式拒）。
    """
    if not zimage_is_dit_keys(list(shapes)):
        roots = sorted({k.split(".")[0] for k in shapes})[:8]
        raise EngineError("family_unsupported",
                          f"这发不是 Z-Image DiT（根键 {roots}）：签名要 {ZIMAGE_LAYERS[0]}"
                          f"-{ZIMAGE_LAYERS[1]} 层 + adaLN_modulation.0 + pad token + 双 refiner",
                          details={"roots": roots, "keys": len(shapes)})
    sh = zimage_shape_facts(shapes)
    ok, bad = zimage_dit_shape_ok(sh)
    if not ok:
        raise EngineError("weights_unsupported",
                          f"Z-Image DiT 解剖形状对不上本机事实（{len(bad)} 处）：{bad[:3]}",
                          details={"mismatches": bad[:12], "total": len(bad)})
    info = classify_zimage_dit(list(sh))
    layers, refiners = info["layers"], info["refiners"]
    if not layers:
        raise EngineError("weights_unsupported", "Z-Image DiT 的 header 里没有任何层键")
    incomplete = [i for i in layers if not _complete(sh, "layers", i, ZIMAGE_MAIN_REQUIRED)]
    incomplete += [(g, i) for g in ("noise_refiner", "context_refiner")
                   for i in refiners[g]
                   if not _complete(sh, g, i, ZIMAGE_MAIN_REQUIRED if g == "noise_refiner"
                                    else ZIMAGE_LAYER_REQUIRED,
                                    no_adaln=(g == "context_refiner"))]
    if incomplete:
        raise EngineError("weights_unsupported",
                          f"Z-Image DiT 有 {len(incomplete)} 层键形不齐全（前 5 处 {incomplete[:5]}）："
                          "主干与 noise_refiner 要 adaLN 档，context_refiner 要无 adaLN 档",
                          details={"incomplete": incomplete[:12], "layers": len(layers)})
    if not (ZIMAGE_LAYERS[0] <= len(layers) <= ZIMAGE_LAYERS[1]):
        raise EngineError("weights_unsupported", f"层数 {len(layers)} 不在合理窗 {ZIMAGE_LAYERS}")
    for g, idxs in refiners.items():
        if not (ZIMAGE_REFINER_LAYERS[0] <= len(idxs) <= ZIMAGE_REFINER_LAYERS[1]):
            raise EngineError("weights_unsupported",
                              f"{g} 层数 {len(idxs)} 不在合理窗 {ZIMAGE_REFINER_LAYERS}")

    def w(name):
        return sh[name if name.endswith(".weight") else name + ".weight"]

    cap = w("cap_embedder.1")
    qkv = w("layers.0.attention.qkv")
    q_norm = w("layers.0.attention.q_norm")
    ffn_w2 = w("layers.0.feed_forward.w2")
    ada = w("layers.0.adaLN_modulation.0")
    embed = w("x_embedder")
    final = w("final_layer.linear")
    t0, t2 = w("t_embedder.mlp.0"), w("t_embedder.mlp.2")
    widths = sorted({tuple(sh[k]) for k in sh
                     if _LAYER_RE.match(k) and k.endswith((".attention.qkv.weight",
                                                           ".feed_forward.w1.weight",
                                                           ".feed_forward.w2.weight",
                                                           ".attention.out.weight"))})
    if len(widths) > 4:
        raise EngineError("weights_unsupported",
                          f"Z-Image DiT 各层的矩阵宽度不一致：{widths[:4]}",
                          details={"widths": widths[:12]})
    dim = int(cap[0])
    head_dim = int(q_norm[0])
    heads = dim // head_dim
    kv = (int(qkv[0]) // head_dim - heads) // 2
    ffn = int(ffn_w2[1])
    want_ffn = zimage_ffn_width(dim)
    if ffn != want_ffn:
        raise EngineError("weights_unsupported",
                          f"FFN 内宽 {ffn} != multiple_of/multiplier 口径的 {want_ffn}"
                          f"（dim={dim}, multiple_of=256, multiplier=8/3）",
                          details={"ffn": ffn, "want": want_ffn})
    pad_multiple = ZIMAGE_PAD_MULTIPLE if all(k in sh for k in ZIMAGE_PAD_KEYS) else None
    return {
        "dim": dim, "heads": heads, "kv_heads": kv, "head_dim": head_dim,
        "ffn_dim": ffn, "layers": len(layers), "layer_ids": layers,
        "noise_refiners": len(refiners["noise_refiner"]),
        "context_refiners": len(refiners["context_refiner"]),
        "qk_norm": True, "cap_feat_dim": int(cap[1]),
        "in_channels": int(embed[1]) // (ZIMAGE_PATCH ** 2),
        "out_channels": int(final[0]) // (ZIMAGE_PATCH ** 2),
        "embed_in": int(embed[1]), "patch": ZIMAGE_PATCH,
        "mod_in": int(ada[1]), "mod_tokens": int(ada[0]) // dim,
        "time_freq_dim": int(t0[1]), "time_hidden": int(t0[0]), "time_out": int(t2[0]),
        "axes_dims": list(ZIMAGE_AXES_DIMS), "axes_lens": [int(a) for a in ZIMAGE_AXES_LENS],
        "rope_theta": ZIMAGE_ROPE_THETA, "norm_eps": ZIMAGE_NORM_EPS,
        "time_scale": ZIMAGE_TIME_SCALE, "pad_tokens_multiple": pad_multiple,
        "latent_channels": ZIMAGE_LATENT_CHANNELS, "spatial_down": ZIMAGE_SPATIAL_DOWN,
    }


def build_z_image_dit(shapes, device="cpu", dtype=torch.bfloat16, param_device="meta"):
    """按 header 反解的宽度建骨架（meta 构图、参数不实体化），返回 (model, arch)。

    骨架走 meta：30 层 x 3840 的 bf16 整副骨架实体化 = 装载瞬态 ≈ 2x 常驻；逐张量落地
    （`put_param`/`attach_qt`）才是本引擎的装载口径（`quant/mount.py:build_empty`）。
    """
    arch = zimage_dit_arch(shapes)
    ctor_device = "meta" if str(param_device) == "meta" else device
    model = build_empty(lambda: ZImageDiT(arch, device=ctor_device, dtype=dtype),
                        device=device, dtype=dtype, param_device=param_device)
    return model, arch


def qt_fp8_from(qdata, scale, dtype):
    """fp8 码直挂：E4M3 权重留在量化域，`F.linear` 走 comfy_kitchen 的 fp8 核。

    与 `parts/krea2/dit.py:qt_fp8_from` 同一份 layout 口径（R7 不许零件互相 import，
    两族各自持有自己的挂载件）；`scale` 对 plain fp8 文件恒 1（`iter_entries` 给的一标量）。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor
    from comfy_kitchen.tensor.fp8 import TensorCoreFP8Layout

    params = TensorCoreFP8Layout.Params(scale=scale.reshape(-1)[0].float().to("cpu"),
                                        orig_dtype=dtype, orig_shape=tuple(qdata.shape))
    return QuantizedTensor(qdata.contiguous(), "TensorCoreFP8Layout", params)


def _quant_pair(header, key, bare):
    """这组键在不在逐键量化域（`.comfy_quant` 档，带前缀/裸键两种记账都查）。"""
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


def _logical_shape(header, key, packed=None):
    """header 声明形状 -> 骨架要的逻辑形状（打包存储的 nvfp4/int4 行宽还原）。"""
    from neolab.quant.header import logical_weight_shape

    return logical_weight_shape(header, key, packed)


def _fp8_plain_keys(header):
    """E4M3 直存、无量化附属键的**权重**键集（fp8 档的直挂面；bias 不在内，落 Parameter）。"""
    out = set()
    for key, info in header.items():
        if key == "__metadata__" or zimage_is_sidecar(key):
            continue
        bare = zimage_bare_key(key)
        if (bare.endswith(".weight") and info.get("dtype") == "F8_E4M3"
                and _quant_pair(header, key, bare)[0] is None):
            out.add(bare)
    return out


def zimage_dit_map(header, path="", form="", packed=None):
    """(header -> 对账计划)：装载会怎么落参、落多少。header-only，不载权重、不要 GPU。

    `mapped` = 裸键 -> 落参方式（quant = 量化域直挂 / plain = 落 Parameter）；
    `zero_fill` = 文件里没有、骨架要补恒等值的参数（bias 补零）；
    `dropped` = 附属键与"看得见但不进骨架"的键（`ZIMAGE_DROPPED_KEYS`，明账不静默丢）；
    `unmapped` = 骨架没有的键 + 缺了又不能补的参数 —— 装载期同一张判据（`weights_unsupported`）。
    """
    shapes = {}
    for key in header:
        if key == "__metadata__" or zimage_is_sidecar(key):
            continue
        shapes[zimage_bare_key(key)] = _logical_shape(header, key, packed)
    model, arch = build_z_image_dit(shapes, device="cpu", dtype=torch.bfloat16,
                                    param_device="meta")
    params = dict(model.named_parameters())
    scale_bases = {zimage_bare_key(k) for k in header if k.endswith(".weight_scale")}
    quant_bases = {zimage_bare_key(k) for k in header if k.endswith(".comfy_quant")}
    mapped, dropped, unmapped, shape_bad = {}, [], [], []
    for key in header:
        if key == "__metadata__":
            continue
        if zimage_is_sidecar(key):
            dropped.append(key)
            continue
        bare = zimage_bare_key(key)
        if bare in ZIMAGE_DROPPED_KEYS:
            dropped.append(bare)
            continue
        if bare not in params:
            unmapped.append(key)
            continue
        want, got = tuple(params[bare].shape), _logical_shape(header, key, packed)
        if got != want:
            shape_bad.append([bare, got, want])
            continue
        stem = bare.removesuffix(".weight")
        in_quant = (_quant_pair(header, key, bare)[0] is not None
                    or _has_layer_table_scale(header, key, bare)
                    or bare + ".weight_scale" in scale_bases
                    or stem + ".weight_scale" in scale_bases
                    or stem + ".comfy_quant" in quant_bases
                    or bare in _fp8_plain_keys(header))
        mapped[bare] = "quant" if in_quant else "plain"
    zero_fill = sorted(set(params) - set(mapped))
    for key in zero_fill:
        if not key.endswith(ZIMAGE_ZERO_FILL_SUFFIX):
            unmapped.append(f"<缺参数>{key}")
    return {
        "path": str(path), "form": form, "arch": arch,
        "weight_keys": len(shapes), "template_keys": len(params), "mapped": mapped,
        "quantized": sum(1 for v in mapped.values() if v == "quant"),
        "plain": sum(1 for v in mapped.values() if v == "plain"),
        "zero_fill": zero_fill, "dropped": sorted(dropped), "unmapped": sorted(unmapped),
        "shape_bad": shape_bad, "prefixes": zimage_prefixes(list(header)),
    }


def zimage_dit_plan(path):
    """文件版对账计划：读 header（含打包存储的逻辑形状还原）+ 量化形态，交给 `zimage_dit_map`。"""
    header = read_header(path)
    return zimage_dit_map(header, path=path, form=detect_quant_form(path),
                          packed=int4_packed_keys(path, header))


def load_z_image_dit(path, device="cpu", dtype=torch.bfloat16, quant="int8", strict=True):
    """装载 Z-Image DiT，返回 (model, arch, stats)。

    `quant` 是**请求档**（家族 `quant_formats`，schema 侧已验收，装载器不嗅探文件名）：
      int8 = int8 码直挂量化域（`F.linear` 走 int8 核），plain 原样落参；
      fp8  = fp8 码直挂（含无 scale 附属键的 E4M3 直存件，scale 恒 1），int8 码留在 int8 域；
      bf16 = 连 int8/fp8 码一起反量化成 bf16 前向（常驻变大，GEMM 走 bf16 核）。
    骨架走 meta、逐张量落地：装载瞬态 = 单张量。
    """
    plan = zimage_dit_plan(path)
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
    model, arch = build_z_image_dit(zimage_dit_shapes(path), device=device, dtype=dtype)
    params = dict(model.named_parameters())
    quant = str(quant)
    dequant_int8 = quant == "bf16"
    keep_fp8 = quant == "fp8"
    injected, quantized, zero_filled = set(), 0, []
    on_gpu = torch.device(device).type != "cpu"

    def put(key, tensor, as_quant=None):
        target = params[key]
        if tuple(tensor.shape) != tuple(target.shape):
            raise EngineError("weights_unsupported",
                              f"{key}: 权重形状 {tuple(tensor.shape)} 对不上骨架 "
                              f"{tuple(target.shape)}",
                              details={"key": key, "got": tuple(tensor.shape),
                                       "want": tuple(target.shape)})
        out = tensor if as_quant is not None else tensor.to(target.dtype)
        if on_gpu:
            out = out.to(device)
        if as_quant is None:
            put_param(model, key, out, requires_grad=False)
        else:
            attach_qt(model, key, as_quant)

    for entry in iter_entries(path, dtype, dequant_int8=dequant_int8, keep_fp8=keep_fp8,
                              keep_nvfp4=False, strip_prefix=False):
        kind, raw = entry[0], entry[1]
        if zimage_is_sidecar(raw):
            continue
        key = zimage_bare_key(raw)
        if key not in params or key in ZIMAGE_DROPPED_KEYS:
            continue
        if kind == "int8":
            _, _, tensor, scale, convrot, group = entry
            if convrot and not group:
                raise EngineError("weights_unsupported", f"{key}: convrot 缺 group size")
            put(key, tensor, as_quant=qt_from(tensor, scale, dtype, convrot, group).to(device))
            quantized += 1
        elif kind == "fp8":
            _, _, tensor, scale = entry
            put(key, tensor, as_quant=qt_fp8_from(tensor, scale, dtype).to(device))
            quantized += 1
        else:
            put(key, entry[2])
        injected.add(key)

    for key in sorted(set(params) - injected):
        if key.endswith(ZIMAGE_ZERO_FILL_SUFFIX):
            put(key, torch.zeros(params[key].shape))
            zero_filled.append(key)
    missing = sorted(set(params) - injected - set(zero_filled))
    if strict and missing:
        raise EngineError("weights_unsupported",
                          f"{name} 有 {len(missing)} 条骨架参数没有权重（前 4 条：{missing[:4]}）",
                          details={"missing": missing[:12]})
    model.eval()
    model.requires_grad_(False)
    stats = {"weight_keys": plan["weight_keys"], "template_keys": plan["template_keys"],
             "filled": len(injected) + len(zero_filled), "quantized": quantized,
             "plain": len(injected) - quantized, "zero_filled": zero_filled,
             "dropped": plan["dropped"], "unmapped": plan["unmapped"],
             "form": plan["form"], "quant": quant, "prefixes": plan["prefixes"],
             "layers": arch["layers"], "dim": arch["dim"], "ffn_dim": arch["ffn_dim"],
             "heads": arch["heads"], "kv_heads": arch["kv_heads"],
             "head_dim": arch["head_dim"], "embed_in": arch["embed_in"],
             "cap_feat_dim": arch["cap_feat_dim"],
             "pad_tokens_multiple": arch["pad_tokens_multiple"],
             "hot_path": hot_path_status(),
             "file_bytes": Path(str(path)).stat().st_size,
             "resident_bytes": resident_bytes(model)}
    return model, arch, stats


__all__ = [
    "ZIMAGE_DROPPED_KEYS",
    "ZIMAGE_ZERO_FILL_SUFFIX",
    "EmbedND",
    "FeedForward",
    "FinalLayer",
    "JointAttention",
    "JointTransformerBlock",
    "RMSNorm",
    "TimestepEmbedder",
    "ZImageDiT",
    "apply_gate",
    "apply_rope1",
    "build_z_image_dit",
    "load_z_image_dit",
    "modulate",
    "pad_to_patch_size",
    "pad_tokens",
    "patchify",
    "pos_ids_x",
    "qt_fp8_from",
    "rope",
    "timestep_embedding",
    "unpatchify",
    "zimage_dit_arch",
    "zimage_dit_map",
    "zimage_dit_plan",
    "zimage_dit_shapes",
    "zimage_ffn_width",
]










