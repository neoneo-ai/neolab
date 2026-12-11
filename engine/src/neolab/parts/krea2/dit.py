"""Krea2 自研单流 DiT（M5b-b1/b2）：430 键 1:1 建模，零 comfy import。

结构事实 = 权重 header 直读 + 参照读法（`comfy/ldm/krea2/model.py`、`comfy/text_encoders/krea2.py`
只读公式，不 import，见 reports/images/keymap.md 第 3 节）：
  图像流 28 blocks：hidden 6144、GQA 48q/12kv（head_dim 128）、逐 head RMS QK-norm、
  sigmoid 门控注意力（`wo(out * sigmoid(gate))`）、SwiGLU ffn 16384、每块 `mod.lin[6x6144]`
  AdaLN-single 调制，6 段顺序 = prescale/preshift/pregate/postscale/postshift/postgate；
  时间路 `tmlp(256->6144->6144)` + `tproj(6144->6x6144)`，sinusoid 的 time_factor=1000，
  即模型侧吃的是 sigma（与 ComfyUI 采样器给的 t 一致），不是 sigma*1000；
  文本路 hidden 2560（Krea2 配 4B TE）：`txtfusion` = 2 x layerwise（把 12 个 tap 当序列做注意力）
  + projector(12->1，12 个 tap 的混合权重) + 2 x refiner（把 token 序列当序列做注意力），
  再 `txtmlp`(RMSNorm, 2560->6144, GELU, 6144->6144) 一次跨域 —— b2 的投影口径就是这一条；
  进出：`first[6144,64]`（16ch latent x 2x2 patch）、`last.linear[64,6144]` + `last.modulation[2,6144]`；
  权重内没有位置参数 -> 3 轴 RoPE（32/48/48）纯计算，文本位全 0，图像位 (index, h, w)。
RMSNorm 的 scale 是零中心存储，用 (1 + scale)，与参照一致。
"""
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from neolab.parts.q21.keymap import is_sidecar
from neolab.quant.mount import (attach_qt, build_empty, put_param, qt_from, qt_nvfp4_from,
                                resident_bytes)
from neolab.quant.header import (logical_weight_shape, read_header, strip_model_prefix,
                                 strip_prefix_key)
from neolab.quant.dequant import iter_entries

# 量化变体文件表（b4 档位对比用同一张表；`int8` 是 convrot 基线，`fp8_scaled` 留量化域装载）
KREA2_DIT_FILES = {
    "int8": r"F:\models\diffusion_models\Krea2\krea2_turbo_int8_convrot.safetensors",
    "fp8": r"F:\models\diffusion_models\Krea2\krea2_turbo_fp8.safetensors",
    "fp8_scaled": r"F:\models\diffusion_models\Krea2\krea2_turbo_fp8_scaled.safetensors",
}


def krea2_cfg(shapes):
    """从 header 推结构参数（层数 / heads / kvheads / tdim / txtdim / txtlayers / ffn 倍数）。

    ffn 宽度 = int(2*features/3)*multiplier 再上取整到 128 的倍数，所以 multiplier 只能反解：
    6144 -> 16384、2560 -> 6912（取整后不是整除关系）。
    """
    layers = len(sorted({int(m.group(1)) for k in shapes
                         if (m := re.search(r"^blocks\.(\d+)\.", k))}))
    features = shapes["first.weight"][0]
    patch = 2
    head_dim = shapes["blocks.0.attn.qknorm.qnorm.scale"][0]
    txtdim = shapes["txtfusion.layerwise_blocks.0.prenorm.scale"][0]
    return {
        "layers": layers, "features": features, "patch": patch,
        "channels": shapes["first.weight"][1] // (patch * patch),
        "heads": shapes["blocks.0.attn.wq.weight"][0] // head_dim,
        "kvheads": shapes["blocks.0.attn.wk.weight"][0] // head_dim,
        "tdim": shapes["tmlp.0.weight"][1],
        "txtdim": txtdim,
        "txtheads": shapes["txtfusion.layerwise_blocks.0.attn.wq.weight"][0] // head_dim,
        "txtlayers": shapes["txtfusion.projector.weight"][1],
        "multiplier": round(shapes["blocks.0.mlp.gate.weight"][0] * 3 / (2 * features)),
        "theta": 1000,
    }


def simple_sigmas(steps, shift=1.0):
    """ComfyUI `simple_scheduler` + `ModelSamplingDiscreteFlow` 的 sigma 表（Krea2 检查无采样元数据
    -> shift=1.0，即无 shift）：在 [1.0, 1/1000] 的 1000 点表上按步取值，末尾补 0（末步直接落 x0）。"""
    ts = torch.arange(1, 1001, dtype=torch.float64) / 1000
    sigmas = shift * ts / (1 + (shift - 1) * ts)
    ss = len(sigmas) / steps
    out = [float(sigmas[-(1 + int(x * ss))]) for x in range(steps)]
    return out + [0.0]


def timestep_embedding(t, dim, max_period=10000, time_factor=1000.0):
    """sinusoid 时间嵌入（flux 口径：模型侧收到 sigma，time_factor 乘回 1000）。"""
    t = time_factor * t
    half = dim // 2
    freqs = torch.exp(-math.log(max_period)
                      * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if torch.is_floating_point(t):
        emb = emb.to(t)
    return emb


def rope(pos, dim, theta):
    """3 轴 RoPE 的单轴旋转矩阵：(b, n, dim/2, 2, 2)，fp32 计算（权重里没有位置参数）。

    频率在 CPU 上用 fp64 算（与参照一致：非 fp64 设备也走 CPU），再整体搬到 pos 的设备，
    这样 GPU 上的 q/k 与 freqs 同设备。
    """
    scale = torch.linspace(0, (dim - 2) / dim, steps=dim // 2, dtype=torch.float64)
    omega = 1.0 / (theta ** scale)
    out = torch.einsum("...n,d->...nd", pos.to(dtype=torch.float32, device="cpu"), omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    return out.reshape(*out.shape[:-1], 2, 2).to(torch.float32).to(pos.device)


def apply_rope1(x, freqs):
    x_ = x.to(freqs.dtype).reshape(*x.shape[:-1], -1, 1, 2)
    x_out = freqs[..., 0] * x_[..., 0]
    x_out.addcmul_(freqs[..., 1], x_[..., 1])
    return x_out.reshape(*x.shape).type_as(x)


def apply_rope(xq, xk, freqs):
    return apply_rope1(xq, freqs), apply_rope1(xk, freqs)


class EmbedND(nn.Module):
    """3 轴位置旋转表：ids (b, n, 3) -> (b, 1, n, head_dim/2, 2, 2)。"""

    def __init__(self, dim, theta, axes_dim):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids):
        emb = torch.cat([rope(ids[..., i], self.axes_dim[i], self.theta)
                         for i in range(len(self.axes_dim))], dim=-3)
        return emb.unsqueeze(1)


class RMSNorm(nn.Module):
    """零中心 scale 存储的 RMSNorm（用 1 + scale）。"""

    def __init__(self, features, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.empty(features, device=device, dtype=dtype))

    def forward(self, x):
        weight = self.scale.to(torch.float32) + 1.0
        return F.rms_norm(x.float(), (x.shape[-1],), weight=weight, eps=self.eps).to(x.dtype)


class QKNorm(nn.Module):
    def __init__(self, dim, device=None, dtype=None):
        super().__init__()
        self.qnorm = RMSNorm(dim, device=device, dtype=dtype)
        self.knorm = RMSNorm(dim, device=device, dtype=dtype)

    def forward(self, q, k):
        return self.qnorm(q), self.knorm(k)


class SwiGLU(nn.Module):
    def __init__(self, features, multiplier, bias=False, multiple=128, device=None, dtype=None):
        super().__init__()
        mlpdim = int(2 * features / 3) * multiplier
        mlpdim = multiple * ((mlpdim + multiple - 1) // multiple)
        self.gate = nn.Linear(features, mlpdim, bias=bias, device=device, dtype=dtype)
        self.up = nn.Linear(features, mlpdim, bias=bias, device=device, dtype=dtype)
        self.down = nn.Linear(mlpdim, features, bias=bias, device=device, dtype=dtype)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Attention(nn.Module):
    """GQA + 逐 head RMS QK-norm + sigmoid 门控输出（`wo(out * sigmoid(gate))`）。"""

    def __init__(self, dim, heads, kvheads=None, bias=False, device=None, dtype=None):
        super().__init__()
        self.heads = heads
        self.kvheads = kvheads if kvheads is not None else heads
        self.headdim = dim // self.heads
        self.wq = nn.Linear(dim, self.headdim * self.heads, bias=bias, device=device, dtype=dtype)
        self.wk = nn.Linear(dim, self.headdim * self.kvheads, bias=bias, device=device, dtype=dtype)
        self.wv = nn.Linear(dim, self.headdim * self.kvheads, bias=bias, device=device, dtype=dtype)
        self.gate = nn.Linear(dim, dim, bias=bias, device=device, dtype=dtype)
        self.qknorm = QKNorm(self.headdim, device=device, dtype=dtype)
        self.wo = nn.Linear(dim, dim, bias=bias, device=device, dtype=dtype)

    def forward(self, x, freqs=None):
        b, n, _ = x.shape
        q = self.wq(x).view(b, n, self.heads, self.headdim).transpose(1, 2)
        k = self.wk(x).view(b, n, self.kvheads, self.headdim).transpose(1, 2)
        v = self.wv(x).view(b, n, self.kvheads, self.headdim).transpose(1, 2)
        q, k = self.qknorm(q, k)
        if freqs is not None:
            q, k = apply_rope(q, k, freqs)
        if self.kvheads != self.heads:
            rep = self.heads // self.kvheads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())
        return self.wo(out.transpose(1, 2).reshape(b, n, self.heads * self.headdim)
                       * torch.sigmoid(self.gate(x)))



class SimpleModulation(nn.Module):
    """`last.modulation.lin[2, dim]` -> (scale, shift)。"""

    def __init__(self, dim, device=None, dtype=None):
        super().__init__()
        self.lin = nn.Parameter(torch.empty(2, dim, device=device, dtype=dtype))

    def forward(self, vec):
        out = vec + self.lin.to(vec.dtype).unsqueeze(0)
        return out.chunk(2, dim=1)


class DoubleSharedModulation(nn.Module):
    """`mod.lin[6*dim]` -> 6 段（prescale/preshift/pregate/postscale/postshift/postgate）。"""

    def __init__(self, dim, device=None, dtype=None):
        super().__init__()
        self.lin = nn.Parameter(torch.empty(6 * dim, device=device, dtype=dtype))

    def forward(self, vec):
        return (vec + self.lin.to(vec.dtype)).chunk(6, dim=-1)


class TextFusionBlock(nn.Module):
    def __init__(self, features, heads, multiplier, bias=False, kvheads=None,
                 device=None, dtype=None):
        super().__init__()
        self.prenorm = RMSNorm(features, device=device, dtype=dtype)
        self.postnorm = RMSNorm(features, device=device, dtype=dtype)
        self.attn = Attention(features, heads, kvheads, bias, device=device, dtype=dtype)
        self.mlp = SwiGLU(features, multiplier, bias, device=device, dtype=dtype)

    def forward(self, x, mask=None):
        x = x + self.attn(self.prenorm(x), None)
        return x + self.mlp(self.postnorm(x))


class TextFusionTransformer(nn.Module):
    """12 个 TE tap -> 文本条件（b2 的注入点）。

    `x` 是 (b, seq, txtlayers, txtdim)。layerwise 块把 **12 个 tap 当序列** 做注意力（每个 token
    的 12 层表示互相融合），projector 在 tap 轴做 12->1 加权和，refiner 块再在 token 序列轴做注意力。
    mask 只给 refiner（padding 位）。
    """

    def __init__(self, txtlayers, txtdim, heads, multiplier, bias=False, kvheads=None,
                 device=None, dtype=None):
        super().__init__()
        self.layerwise_blocks = nn.ModuleList([
            TextFusionBlock(txtdim, heads, multiplier, bias, kvheads, device=device, dtype=dtype)
            for _ in range(2)])
        self.projector = nn.Linear(txtlayers, 1, bias=bias, device=device, dtype=dtype)
        self.refiner_blocks = nn.ModuleList([
            TextFusionBlock(txtdim, heads, multiplier, bias, kvheads, device=device, dtype=dtype)
            for _ in range(2)])

    def forward(self, x, mask=None):
        b, seq, l, d = x.shape
        y = x.reshape(b * seq, l, d)
        for block in self.layerwise_blocks:
            y = block(y.contiguous())
        y = y.reshape(b, seq, l, d).permute(0, 1, 3, 2)  # tap 轴落到最后一轴，projector 才吃得下
        y = self.projector(y).squeeze(-1)
        for block in self.refiner_blocks:
            y = block(y, mask=mask)
        return y


class SingleStreamBlock(nn.Module):
    def __init__(self, features, heads, multiplier, bias=False, kvheads=None,
                 device=None, dtype=None):
        super().__init__()
        self.mod = DoubleSharedModulation(features, device=device, dtype=dtype)
        self.prenorm = RMSNorm(features, device=device, dtype=dtype)
        self.postnorm = RMSNorm(features, device=device, dtype=dtype)
        self.attn = Attention(features, heads, kvheads, bias, device=device, dtype=dtype)
        self.mlp = SwiGLU(features, multiplier, bias, device=device, dtype=dtype)

    def forward(self, x, vec, freqs, timestep_zero_index=None):
        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        if timestep_zero_index is not None:
            # `index_timestep_zero` 参考法：tvec 的前 bs 行是目标图（当前 sigma），后 bs 行是 t=0，
            # 参考 token 段吃 t=0 那行的调制。`vec` 是 (2*bs, 6*features)。
            bs = x.shape[0]
            ref = (prescale[bs:], preshift[bs:], pregate[bs:],
                   postscale[bs:], postshift[bs:], postgate[bs:])
            prescale, preshift, pregate = prescale[:bs], preshift[:bs], pregate[:bs]
            postscale, postshift, postgate = postscale[:bs], postshift[:bs], postgate[:bs]
            pre = self.prenorm(x)
            pre[:, :timestep_zero_index].mul_(1 + prescale).add_(preshift)
            pre[:, timestep_zero_index:].mul_(1 + ref[0]).add_(ref[1])
            attn = self.attn(pre, freqs)
            attn[:, :timestep_zero_index].mul_(pregate)
            attn[:, timestep_zero_index:].mul_(ref[2])
            x = x + attn
            post = self.postnorm(x)
            post[:, :timestep_zero_index].mul_(1 + postscale).add_(postshift)
            post[:, timestep_zero_index:].mul_(1 + ref[3]).add_(ref[4])
            mlp = self.mlp(post)
            mlp[:, :timestep_zero_index].mul_(postgate)
            mlp[:, timestep_zero_index:].mul_(ref[5])
            return x + mlp
        x = x + pregate * self.attn((1 + prescale) * self.prenorm(x) + preshift, freqs)
        return x + postgate * self.mlp((1 + postscale) * self.postnorm(x) + postshift)


class LastLayer(nn.Module):
    def __init__(self, features, patch, channels, device=None, dtype=None):
        super().__init__()
        self.norm = RMSNorm(features, device=device, dtype=dtype)
        self.linear = nn.Linear(features, patch * patch * channels, bias=True,
                                device=device, dtype=dtype)
        self.modulation = SimpleModulation(features, device=device, dtype=dtype)

    def forward(self, x, tvec):
        scale, shift = self.modulation(tvec)
        return self.linear((1 + scale) * self.norm(x) + shift)



class Krea2DiT(nn.Module):
    """单流 MMDiT：文本 token 在前、图像 token 在后，28 块共享，输出取图像段速度场。"""

    def __init__(self, cfg, device=None, dtype=None):
        super().__init__()
        f, heads, kv = cfg["features"], cfg["heads"], cfg["kvheads"]
        self.patch = cfg["patch"]
        self.channels = cfg["channels"]
        self.tdim = cfg["tdim"]
        self.txtdim = cfg["txtdim"]
        self.txtlayers = cfg["txtlayers"]
        headdim = f // heads
        axes = [headdim - 12 * (headdim // 16), 6 * (headdim // 16), 6 * (headdim // 16)]
        assert sum(axes) == headdim, f"axes {axes} sum != headdim {headdim}"
        self.pe_embedder = EmbedND(headdim, cfg["theta"], axes)
        self.first = nn.Linear(self.channels * self.patch ** 2, f, bias=True,
                               device=device, dtype=dtype)
        self.blocks = nn.ModuleList([
            SingleStreamBlock(f, heads, cfg["multiplier"], False, kv, device=device, dtype=dtype)
            for _ in range(cfg["layers"])])
        self.tmlp = nn.Sequential(
            nn.Linear(self.tdim, f, bias=True, device=device, dtype=dtype),
            nn.GELU(approximate="tanh"),
            nn.Linear(f, f, bias=True, device=device, dtype=dtype))
        self.txtfusion = TextFusionTransformer(cfg["txtlayers"], self.txtdim, cfg["txtheads"],
                                               cfg["multiplier"], False, cfg["txtheads"],
                                               device=device, dtype=dtype)
        self.txtmlp = nn.Sequential(
            RMSNorm(self.txtdim, device=device, dtype=dtype),
            nn.Linear(self.txtdim, f, bias=True, device=device, dtype=dtype),
            nn.GELU(approximate="tanh"),
            nn.Linear(f, f, bias=True, device=device, dtype=dtype))
        self.last = LastLayer(f, self.patch, self.channels, device=device, dtype=dtype)
        self.tproj = nn.Sequential(
            nn.GELU(approximate="tanh"),
            nn.Linear(f, f * 6, bias=True, device=device, dtype=dtype))
        # RoPE 频率表缓存（见 `_cached_freqs`）：键是结构元组（纯形状，零 sync），值在采样设备上。
        self._freqs_cache: dict = {}
        self._freqs_cache_cap = 16

    def _cached_freqs(self, ids, b, txtlen, h, w, ref_latents):
        """RoPE 频率表按结构键缓存：freqs 只依赖 ids 的形状（图像网格 h/w + 文本长 txtlen +
        各参考网格），每请求恒定，`rope()` 却每步在 CPU 上跑 fp64 einsum 再搬回卡（本文件
        `rope`）。缓存命中即复用同一张量——逐位同（同值），省每步开销，也是 CUDA graph 捕获的
        前置（CPU 搬移进不了图）。实测见 reports/dit_compile_spike.md。键不含设备：模型实例
        单设备（会话内采样恒在采样设备），meta 单测每发新建实例，天然隔离。上限 LRU（超员逐最旧）。"""
        key = (b, txtlen, h, w,
               tuple((r.shape[-2], r.shape[-1]) for r in (ref_latents or ())))
        cache = self._freqs_cache
        if key in cache:
            return cache[key]
        freqs = self.pe_embedder(ids)
        cache[key] = freqs
        if len(cache) > self._freqs_cache_cap:
            cache.pop(next(iter(cache)))
        return freqs

    def process_img(self, x, index=0):
        """[B,C,H,W] -> (tokens, 3 轴位置 ids)；H/W 必须已是 patch 的倍数（VAE /8 x patch 2 -> /16）。

        `index` 是参考图编号（目标图 0，第 1 张参考图 1 …），落在 RoPE 的第一轴上。
        """
        patch = self.patch
        b, c, H, W = x.shape
        h, w = H // patch, W // patch
        img = x.reshape(b, c, h, patch, w, patch).permute(0, 2, 4, 1, 3, 5)
        img = img.reshape(b, h * w, c * patch * patch)
        ids = torch.zeros(h, w, 3, device=x.device, dtype=torch.float32)
        ids[..., 0] = index
        ids[..., 1] = torch.arange(h, device=x.device, dtype=torch.float32)[:, None]
        ids[..., 2] = torch.arange(w, device=x.device, dtype=torch.float32)[None, :]
        return img, ids.reshape(1, h * w, 3).repeat(b, 1, 1), h, w


    @torch.no_grad()
    def forward(self, x, timesteps, context, mask=None, ref_latents=None, ref_method=None):
        """x [B,16,H,W] 归一潜变量，timesteps = sigma（bf16），context [B,seq,txtlayers*txtdim]。

        返回与 x 同形状的速度场（flow-match 口径：x0 = x - sigma * out）。
        `ref_latents` 是 [B,16,h,w] 列表，接在目标图 token 之后，RoPE 第一轴 = 参考图编号（1,2,…）。
        `ref_method="index_timestep_zero"` 时参考 token 段用 t=0 的调制行（检查点没有
        `__index_timestep_zero__` 标记，所以由调用方选：ComfyUI 的 FluxReferenceLatentMethod 同源）。
        """
        b = x.shape[0]
        context = context.reshape(b, context.shape[1], self.txtlayers, self.txtdim)
        img, imgpos, h, w = self.process_img(x)
        img_tokens = img.shape[1]
        timestep_zero_index = None
        if ref_latents:
            refs, pos = [img], [imgpos]
            for i, ref in enumerate(ref_latents, 1):
                ref = ref.expand(b, -1, -1, -1) if ref.shape[0] == 1 and b > 1 else ref
                ref_img, ref_pos, _, _ = self.process_img(ref, index=i)
                refs.append(ref_img)
                pos.append(ref_pos)
            img = torch.cat(refs, dim=1)
            imgpos = torch.cat(pos, dim=1)
            if ref_method == "index_timestep_zero":
                timestep_zero_index = img_tokens
        img = self.first(img)
        t = self.tmlp(timestep_embedding(timesteps, self.tdim).unsqueeze(1).to(img.dtype))
        tvec = self.tproj(t)
        if timestep_zero_index is not None:
            t0 = self.tmlp(timestep_embedding(torch.zeros_like(timesteps), self.tdim)
                           .unsqueeze(1).to(img.dtype))
            tvec = torch.cat((tvec, self.tproj(t0)), dim=0)
        context = self.txtmlp(self.txtfusion(context, mask=mask))
        txtlen = context.shape[1]
        # 位置：文本位全 0，图像位 (index, h_idx, w_idx)
        txtpos = torch.zeros(b, txtlen, 3, device=context.device, dtype=torch.float32)
        combined = torch.cat((context, img), dim=1)
        freqs = self._cached_freqs(torch.cat((txtpos, imgpos), dim=1), b, txtlen, h, w, ref_latents)
        if timestep_zero_index is not None:
            timestep_zero_index += txtlen  # 序列里文本在前，切点要跟着后移
        for block in self.blocks:
            combined = block(combined, tvec, freqs, timestep_zero_index)
        out = self.last(combined, t)[:, txtlen:txtlen + img_tokens, :]
        out = out.reshape(b, h, w, self.channels, self.patch, self.patch)
        return out.permute(0, 3, 1, 4, 2, 5).reshape(b, self.channels, h * self.patch, w * self.patch)


def krea2_weight_keys(path):
    """header 里的权重键（去 __metadata__ 与量化附属键，前缀归一）。"""
    header = read_header(path)
    return strip_model_prefix([k for k in header
                               if k != "__metadata__" and not is_sidecar(k)])[0]


def krea2_header_prefix(path):
    """整副权重键的 ComfyUI repack 前缀（`model.diffusion_model.` 等）；裸键文件给空串。"""
    header = read_header(path)
    return strip_model_prefix([k for k in header
                               if k != "__metadata__" and not is_sidecar(k)])[1]


def krea2_header_shapes(path):
    """header 里的权重键 -> 逻辑形状（去附属键、前缀归一、nvfp4 打包形状还原）。

    骨架按裸键建模：ComfyUI repack 的 `model.diffusion_model.` 前缀在这里剥掉（整副同前缀
    才剥 —— 真机 Krea2 目录 17 发 repack 剥完与已验裸键文件逐键相等）。nvfp4 的权重在文件里
    是打包存储（`[rows, cols/2]` 的 U8），形状要还原成 `[rows, cols]` 才能反解 cfg（`krea2_cfg`
    从 `tmlp.0.weight[1]` 这类键取宽度）与落参。
    """
    header = read_header(path)
    prefix = strip_model_prefix([k for k in header
                                 if k != "__metadata__" and not is_sidecar(k)])[1]
    return {strip_prefix_key(k, prefix): logical_weight_shape(header, k)
            for k in header if k != "__metadata__" and not is_sidecar(k)}


def build_krea2_dit(shapes, device="cpu", dtype=torch.bfloat16, param_device="meta"):
    """按 header 推出的维度建骨架（meta 构图 + 参数不实体化），返回 (model, cfg)。

    骨架构造侧也走 meta（`ctor_device="meta"`）：`nn.Linear(device="cuda")` 会逐参数
    cudaMalloc 再被 meta 替换掉，等于把要消掉的装载瞬态搬到构造期（峰值只剩单参数，
    但 24 GiB 的 cudaMalloc/cudaFree 抖动留在卡上）。
    """
    cfg = krea2_cfg(shapes)
    ctor_device = "meta" if str(param_device) == "meta" else device
    model = build_empty(lambda: Krea2DiT(cfg, device=ctor_device, dtype=dtype),
                        device=device, dtype=dtype, param_device=param_device)
    return model, cfg


def load_krea2_dit(path, device="cpu", dtype=torch.bfloat16, strict=True, keep_fp8=False,
                   keep_nvfp4=False):
    """装载 Krea2 DiT，返回 (model, cfg, 统计)。int8/fp8/nvfp4 直挂量化域，plain 注入 Parameter。

    430 键与骨架 1:1（自研类按权重命名建模：无改名、无拆分，与 2.1 的 gate_up 拆二不同）。

    骨架在 meta 上建、逐张量落卡（`put_param`）：Krea2 是 12.1B 参数，bf16 整骨架
    24 GiB 装不进 24G 卡；2.1 的 7B 骨架 14 GiB 虽然装得下，但那是 ≈2x 常驻的装载
    瞬态，两边现在走同一条 meta 口径（`quant/mount.py:build_empty` 的 `param_device`）。
    这里逐张量落地：plain 参数直接建在 device 上，量化权重挂 QuantizedTensor（不展开成 bf16）。
    `keep_fp8=True` 时 fp8_scaled 的权重留在 fp8 量化域（显存 12 GiB 级）；False 时按
    `.weight_scale` 反量化成 bf16（显存 24 GiB 级，这张卡装不下）。
    `keep_nvfp4=True` 时 nvfp4 码留在 fp4 量化域（显存 7 GiB 级，Blackwell fp4 核）；
    层表 `full_precision_matrix_mult` 为真的层由 `iter_entries` 反量化成 bf16 交过来
    （ComfyUI 同口径）。False 时整副反量化（12 GiB 级，非 Blackwell 卡的唯一出路）。
    键名前缀归一在 `krea2_header_shapes`/`iter_entries(strip_prefix=True)` 两侧同一条规则。
    """
    shapes = krea2_header_shapes(path)
    model, cfg = build_krea2_dit(shapes, device=device, dtype=dtype)
    params = dict(model.named_parameters())
    injected, unexpected, quantized = set(), [], 0
    nvfp4 = 0

    def put(key, tensor):
        """把 meta 参数换成真张量（沿 meta 参数的 dtype，逐键落 device）。"""
        put_param(model, key, tensor.to(params[key].dtype).to(device), requires_grad=False)

    for entry in iter_entries(path, dtype, keep_fp8=keep_fp8, keep_nvfp4=keep_nvfp4,
                              strip_prefix=True):
        kind, key = entry[0], entry[1]
        if key not in params:
            unexpected.append([key, key])
            continue
        if kind == "int8":
            _, _, tensor, scale, convrot, group = entry
            if convrot and not group:
                raise ValueError(f"{key}: convrot 缺 group size")
            attach_qt(model, key, qt_from(tensor, scale, dtype, convrot, group).to(device))
            quantized += 1
        elif kind == "fp8":
            _, _, tensor, scale = entry
            attach_qt(model, key, qt_fp8_from(tensor, scale, dtype).to(device))
            quantized += 1
        elif kind == "nvfp4":
            _, _, tensor, block, global_scale = entry
            attach_qt(model, key, qt_nvfp4_from(tensor, block, global_scale, dtype).to(device))
            quantized += 1
            nvfp4 += 1
        else:
            put(key, entry[2])
        injected.add(key)

    missing = sorted(set(params) - injected)
    if strict and (missing or unexpected):
        raise KeyError(f"Krea2 DiT 装载不严格：missing={missing[:4]} unexpected={unexpected[:4]}")
    model.eval()
    stats = {"weight_keys": len(shapes), "template_keys": len(params), "filled": len(injected),
             "quantized": quantized, "plain": len(injected) - quantized,
             "nvfp4": nvfp4, "missing": missing, "unexpected": unexpected,
             "keep_fp8": keep_fp8, "keep_nvfp4": keep_nvfp4,
             "prefix": krea2_header_prefix(path),
             "file_bytes": Path(path).stat().st_size, "resident_bytes": resident_bytes(model)}
    return model, cfg, stats


def qt_fp8_from(qdata, scale, dtype):
    """fp8_scaled 直挂：fp8 权重留在量化域，`F.linear` 走 comfy_kitchen 的 fp8 核。"""
    from comfy_kitchen.tensor.base import QuantizedTensor
    from comfy_kitchen.tensor.fp8 import TensorCoreFP8Layout

    params = TensorCoreFP8Layout.Params(scale=scale.reshape(-1)[0].to("cpu"),
                                        orig_dtype=dtype, orig_shape=tuple(qdata.shape))
    return QuantizedTensor(qdata.contiguous(), "TensorCoreFP8Layout", params)


