"""Flux.1 AE（Z-Image 的图像编解码件，M-Z2 刀1）：header 驱动装载 + 后验取均值。

真件 = `F:/models/vae/ae.safetensors`（Flux.1 官方 AE，`modelspec.architecture = Flux.1-AE`）：
  245 键 = 244 权重键 + `__metadata__`，全 F32，**没有 `quant_conv`/`post_quant_conv`、没有 BN**
  （逐键见 `reports/spike/zimage_ae_keys.txt`，形状档见 `reports/spike/m10_facts_dump.txt`）。
  键名是 ldm/flux repo 那一套（`encoder.down.N.block.M.conv1` / `nin_shortcut` / `mid.attn_1.norm`），
  骨架侧对到 diffusers `Encoder`/`Decoder` 的参数名（`map_ae_key` 逐键解释，解释不了就记明账）。

解剖档位（`vae_signature`，本机实测，判据全是形状不是文件名）：
  正：`encoder.conv_in (128,3,3,3)` + `encoder.conv_out (32,512,3,3)` +
      `decoder.conv_in (512,16,3,3)` + `decoder.conv_out (3,128,3,3)` + 全 4D + 无 quant/bn 键；
  负：q1 谱系（`conv1 (32,32,1,1,1)` + 5D 因果 conv3d）、Flux2 AE（quant_conv 64 + `bn.*`）、
      wan2.1/2.2（5D）、SD15（4 潜通道 -> `decoder.conv_in (256,4,3,3)`）、SD3（带 quant_conv）
      —— 全不命中。

潜空间口径（上游 `comfy/latent_formats.py:Flux` + `comfy/ldm/models/autoencoder.py:AutoencodingEngine`）：
  encode：`encoder(x)` -> 32 通道 -> 取**前 16 通道 = 后验均值**（`DiagonalGaussianRegularizer` 的
          mode，推理侧不采样）-> `process_in = (z - 0.1159) * 0.3611`；
  decode：`process_out = z / 0.3611 + 0.1159` -> `decoder(16ch)` -> `[-1,1]` 像素。
  DiT 侧常驻的就是归一化域的 latent（初始噪声直接 `randn`，与家族 `prepare_latent` 同域）。
"""
from __future__ import annotations

import re
from pathlib import Path

import torch

from neolab.errors import EngineError
from neolab.quant.header import read_header
from neolab.quant.mount import resident_bytes

# 出厂解剖常数（本机真件实测 + 上游 latent_formats.Flux 口径）
FLUX1_AE_BLOCK_OUT = (128, 256, 512, 512)
FLUX1_AE_LATENT = 16
FLUX1_AE_IMAGE_CHANNELS = 3
FLUX1_AE_SPATIAL_DOWN = 8
FLUX1_AE_LAYERS_PER_BLOCK = 2
FLUX1_AE_NORM_GROUPS = 32
FLUX1_AE_SCALE_FACTOR = 0.3611        # latent_formats.Flux.scale_factor
FLUX1_AE_SHIFT_FACTOR = 0.1159        # latent_formats.Flux.shift_factor

# 资产路径不在零件层落地（体系闸 R6：唯一真源 = `engine/registry.py`）：装载一律要调用方给路径。

_SIDECAR_SUFFIX = (".comfy_quant", ".weight_scale", ".weight_scale_2")
_SIDE = re.compile(r"^(encoder|decoder)\.")
_DOWN = re.compile(r"^(encoder|decoder)\.down\.(\d+)\.block\.(\d+)\.(.+)$")
_UP = re.compile(r"^(encoder|decoder)\.up\.(\d+)\.block\.(\d+)\.(.+)$")
_MID_BLOCK = re.compile(r"^(encoder|decoder)\.mid\.block_(\d+)\.(.+)$")
_MID_ATTN = re.compile(r"^(encoder|decoder)\.mid\.attn_(\d+)\.(.+)$")
_DOWN_SAMPLE = re.compile(r"^(encoder|decoder)\.down\.(\d+)\.downsample\.(.+)$")
_UP_SAMPLE = re.compile(r"^(encoder|decoder)\.up\.(\d+)\.upsample\.(.+)$")
_NORM_OUT = re.compile(r"^(encoder|decoder)\.(?:conv_)?norm_out\.(weight|bias)$")
_CONV_IO = re.compile(r"^(encoder|decoder)\.conv_(in|out)\.(weight|bias)$")
# diffusers 拼写（本机 `Z-image-UltraFlux-v1_vae.safetensors` 就是这一套）：先折叠成 ldm/flux
# 的正字形，`map_ae_key` 与 `vae_signature` 都只认一条名字轴 —— 两套拼写共用同一份判据。
_D_BLOCKS = re.compile(r"^(encoder|decoder)\.(down|up)_blocks\.(\d+)\.(resnets|attentions)\.(\d+)\.(.+)$")
_D_SAMPLERS = re.compile(r"^(encoder|decoder)\.(down|up)_blocks\.(\d+)\.(downsamplers|upsamplers)\.(\d+)\.(.+)$")
_D_MID = re.compile(r"^(encoder|decoder)\.mid_block\.(resnets|attentions)\.(\d+)\.(.+)$")
_D_NORM_OUT = re.compile(r"^(encoder|decoder)\.norm_out\.group_norm\.(weight|bias)$")
_AE_LEVELS = len(FLUX1_AE_BLOCK_OUT)     # 4 段（编码器/解码器各 4 段）
_TAIL_FOLD = {"conv_shortcut": "nin_shortcut", "group_norm": "norm", "out_proj": "proj_out",
              "to_out": "proj_out", "to_q": "q", "to_k": "k", "to_v": "v"}


def canonicalize_ae_key(key):
    """diffusers 键名 -> ldm/flux 键名（已是 ldm 拼写的原样返回）。

    本机两份真件各写一套：`ae.safetensors` = ldm/flux（`down.N.block.M` / `nin_shortcut` /
    `mid.attn_1.norm` / `norm_out`），`Z-image-UltraFlux-v1_vae.safetensors` = diffusers
    （`down_blocks.N.resnets.M` / `conv_shortcut` / `mid_block.attentions.0.group_norm` /
    `norm_out.group_norm`）。判据与装载只走一条名字轴，出处不参与判断。
    """
    if (m := _D_BLOCKS.match(key)) and m.group(4) == "resnets":
        tail = m.group(6).split(".")[0]
        suffix = m.group(6).split(".")[-1]
        tail = _TAIL_FOLD.get(tail, tail)
        idx = int(m.group(3)) if m.group(2) == "down" else _AE_LEVELS - 1 - int(m.group(3))
        return f"{m.group(1)}.{m.group(2)}.{idx}.block.{m.group(5)}.{tail}.{suffix}"
    if (m := _D_SAMPLERS.match(key)):
        name = "downsample" if m.group(4) == "downsamplers" else "upsample"
        idx = int(m.group(3))
        idx = idx if m.group(2) == "down" else _AE_LEVELS - 1 - idx
        suffix = m.group(6).split(".")[-1]
        return f"{m.group(1)}.{m.group(2)}.{idx}.{name}.conv.{suffix}"

    if (m := _D_MID.match(key)):
        tail = m.group(4).split(".")[0]
        suffix = m.group(4).split(".")[-1]
        if m.group(2) == "resnets":
            return f"{m.group(1)}.mid.block_{int(m.group(3)) + 1}.{tail}.{suffix}"
        tail = _TAIL_FOLD.get(tail, tail)
        return f"{m.group(1)}.mid.attn_{int(m.group(3)) + 1}.{tail}.{suffix}"
    if (m := _D_NORM_OUT.match(key)):
        return f"{m.group(1)}.norm_out.{m.group(2)}"
    if key.startswith(("encoder.conv_norm_out.", "decoder.conv_norm_out.")):
        side, tail = key.split(".", 1)
        return f"{side}.norm_out.{tail.split('.')[-1]}"
    return key



def header_shapes(path):
    """header -> `{键: 形状}`（去掉 `__metadata__` 与量化附属键）。"""
    header = read_header(path)
    return {k: tuple(v["shape"]) for k, v in header.items()
            if k != "__metadata__" and not k.endswith(_SIDECAR_SUFFIX)}


_KNOWN_KEY = re.compile(
    r"^(encoder|decoder)\.(?:"
    r"conv_(?:in|out)"
    r"|down\.\d+\.block\.\d+\.(?:conv1|conv2|norm1|norm2|nin_shortcut)"
    r"|up\.\d+\.block\.\d+\.(?:conv1|conv2|norm1|norm2|nin_shortcut)"
    r"|down\.\d+\.downsample\.conv"
    r"|up\.\d+\.upsample\.conv"
    r"|mid\.block_[12]\.(?:conv1|conv2|norm1|norm2)"
    r"|mid\.attn_1\.(?:norm|q|k|v|proj_out)"
    r"|norm_out)\.(?:weight|bias)$")


def map_ae_key(key):
    """header 键名 -> 骨架参数名；认不出给 None（明账，不猜）。

    骨架就是按 header 的形状档位建的（ldm 的 `Encoder`/`Decoder` 语义），所以键名轴只有两条：
      · ldm/flux 拼写（本机 `ae.safetensors`）：`down.N.block.M.conv1` / `nin_shortcut` /
        `mid.attn_1.norm` / `norm_out` —— **原样即参数名**；
      · diffusers 拼写（本机 `Z-image-UltraFlux-v1_vae.safetensors`）：`down_blocks.N.resnets.M` /
        `conv_shortcut` / `mid_block.attentions.0.group_norm` / `norm_out.group_norm` —— 先由
        `canonicalize_ae_key` 折叠成 ldm 正字形，参数名轴只有一条。
    语法外的键（异族解剖 / 量化卷积 / BN）一律 None，由装载侧记进 `unexpected`。
    """
    canon = canonicalize_ae_key(key)
    return canon if _KNOWN_KEY.match(canon) else None




def vae_signature(shapes):
    """这发 header 是不是 Flux.1 AE 的解剖（家族判族口径 = **装载兼容**，不判出处）。

    判据全是形状档位（量化/微调变体键名会变、形状不变）：
      `encoder.conv_in (128,3,3,3)` + `encoder.conv_out (2z,512,3,3)` +
      `decoder.conv_in (512,z,3,3)` + `decoder.conv_out (3,128,3,3)` +
      4 段链（`down.3` / `up.3` 在、`up.3.upsample` 在）+ mid 双 resnet + 单 attention +
      全 4D + 无 `quant_conv`/`post_quant_conv` + 无 `bn.*` + 每个键都能被 `map_ae_key` 解释。
    与 q1 谱系互斥（16 潜通道、5D 因果 conv3d + quant_conv）：这里 2z 是 3x3 卷积出的、
    归一化走进 latent 常数而不是网络里的 BN —— 两条路在同一条签名上分开了。
    """
    z = FLUX1_AE_LATENT
    shapes = {canonicalize_ae_key(k): tuple(s) for k, s in shapes.items()}
    want = {
        "encoder.conv_in.weight": [(128, 3, 3, 3)],
        "encoder.conv_out.weight": [(2 * z, 512, 3, 3)],
        "decoder.conv_in.weight": [(512, z, 3, 3)],
        "decoder.conv_out.weight": [(3, 128, 3, 3)],
        "encoder.down.2.downsample.conv.weight": [(512, 512, 3, 3)],
        "decoder.up.3.upsample.conv.weight": [(512, 512, 3, 3)],
        # 1x1 conv 与 Linear 是同一矩阵的两种存法（本机两份真件各写一种，装载侧 reshape 对上）
        "encoder.mid.attn_1.q.weight": [(512, 512, 1, 1), (512, 512)],
    }
    for k, allowed in want.items():
        if shapes.get(k) not in allowed:
            return False
    if "decoder.norm_out.weight" not in shapes:
        return False
    for k in shapes:
        if k.endswith(("quant_conv.weight", "post_quant_conv.weight")):
            return False
        if k.startswith("bn."):
            return False
    if any(len(s) > 4 for s in shapes.values()):    # 5D = 视频 VAE 的因果 conv3d
        return False
    return all(map_ae_key(k) is not None for k in shapes)


def vae_kind(shapes):
    """形状 kind：Flux.1 AE 是图像 AE -> "image"；不是这套解剖给空串（不猜）。"""
    return "image" if vae_signature(shapes) else ""


def ae_arch(shapes):
    """header -> 骨架事实（段数/通道/潜通道/下采样倍率逐条从形状反解，层数不硬编码）。"""
    shapes = {canonicalize_ae_key(k): tuple(s) for k, s in shapes.items()}
    downs = sorted({int(m.group(2)) for k in shapes if (m := _DOWN.match(k))})
    ups = sorted({int(m.group(2)) for k in shapes if (m := _UP.match(k))})
    if not downs or not ups:
        raise EngineError("vae_shape_bad", f"AE 缺下/上采样链（down={downs} up={ups}）")
    z = int(shapes["decoder.conv_in.weight"][1])
    ch = int(shapes["encoder.conv_in.weight"][0])
    mult = [int(shapes[f"encoder.down.{i}.block.0.conv1.weight"][0]) // ch for i in downs]
    blocks = max(int(m.group(3)) for k in shapes if (m := _DOWN.match(k))) + 1
    n_down = sum(1 for k in shapes if _DOWN_SAMPLE.match(k) and k.endswith(".conv.weight"))
    conv_out_ch = int(shapes["encoder.conv_out.weight"][0])
    if conv_out_ch != 2 * z:
        raise EngineError("vae_shape_bad",
                          f"encoder.conv_out 通道 {conv_out_ch} != 2x 潜通道 {z}（不是 double_z 档）")
    return {"in_channels": int(shapes["encoder.conv_in.weight"][1]),
            "out_channels": int(shapes["decoder.conv_out.weight"][0]),
            "latent_channels": z, "ch": ch, "ch_mult": tuple(mult),
            "block_out_channels": tuple(ch * m for m in mult),
            "layers_per_block": blocks, "spatial_down": 2 ** n_down,
            "double_z": True,
            "mid_attention": "encoder.mid.attn_1.q.weight" in shapes}


class _ResnetBlock(torch.nn.Module):
    """ldm ResnetBlock：GroupNorm+SiLU 两段卷积，通道变了才上 `nin_shortcut`（header 事实）。"""

    def __init__(self, in_channels, out_channels, groups=FLUX1_AE_NORM_GROUPS):
        super().__init__()
        self.norm1 = torch.nn.GroupNorm(groups, in_channels)
        self.conv1 = torch.nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = torch.nn.GroupNorm(groups, out_channels)
        self.conv2 = torch.nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.nin_shortcut = (torch.nn.Conv2d(in_channels, out_channels, 1)
                             if in_channels != out_channels else None)

    def forward(self, x):
        h = self.conv1(torch.nn.functional.silu(self.norm1(x)))
        h = self.conv2(torch.nn.functional.silu(self.norm2(h)))
        if self.nin_shortcut is not None:
            x = self.nin_shortcut(x)
        return x + h


class _AttnBlock(torch.nn.Module):
    """ldm 单头自注意力：1x1 q/k/v + proj_out，**无 1/sqrt(c) 缩放**（ldm 原式，逐位口径）。

    注意力在 fp32 里算（softmax 累加），出块回原 dtype —— bf16 直算 softmax 是画质杀手。
    """

    def __init__(self, channels, groups=FLUX1_AE_NORM_GROUPS):
        super().__init__()
        self.norm = torch.nn.GroupNorm(groups, channels)
        self.q = torch.nn.Conv2d(channels, channels, 1)
        self.k = torch.nn.Conv2d(channels, channels, 1)
        self.v = torch.nn.Conv2d(channels, channels, 1)
        self.proj_out = torch.nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.norm(x)
        # 卷积留在模型 dtype（bf16 权重吃 fp32 输入是硬错），注意力的 softmax/bmm 在 fp32 里算
        q = self.q(y).reshape(b, c, h * w).permute(0, 2, 1).to(torch.float32)
        k = self.k(y).reshape(b, c, h * w).to(torch.float32)
        v = self.v(y).reshape(b, c, h * w).to(torch.float32)
        attn = torch.softmax(torch.bmm(q, k), dim=-1)            # (b, hw, hw)
        out = torch.bmm(v, attn.permute(0, 2, 1)).reshape(b, c, h, w)
        return x + self.proj_out(out.to(x.dtype))


class _Downsample(torch.nn.Module):
    """ldm 下采样：stride-2 卷积 + 非对称补零（`(0,1,0,1)`），不是 `padding=1` 的对齐版。"""

    def __init__(self, channels):
        super().__init__()
        self.conv = torch.nn.Conv2d(channels, channels, 3, stride=2, padding=0)

    def forward(self, x):
        x = torch.nn.functional.pad(x, (0, 1, 0, 1), mode="constant", value=0)
        return self.conv(x)


class _Upsample(torch.nn.Module):
    """ldm 上采样：nearest 2x 后再过 3x3 卷积。"""

    def __init__(self, channels):
        super().__init__()
        self.conv = torch.nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return self.conv(torch.nn.functional.interpolate(x, scale_factor=2.0, mode="nearest"))


class _Encoder(torch.nn.Module):
    """ldm 编码端：`conv_in` -> 4 段 `down`（每段 2 个 resnet，末段无上采样的下采样）-> mid ->
    `norm_out` -> `conv_out(2z)`。键形与 header 逐字同（`down.N.block.M.conv1`）。"""

    def __init__(self, in_channels=3, ch=128, ch_mult=(1, 2, 4, 4), num_res_blocks=2,
                 z_channels=FLUX1_AE_LATENT, groups=FLUX1_AE_NORM_GROUPS):
        super().__init__()
        self.conv_in = torch.nn.Conv2d(in_channels, ch, 3, padding=1)
        blocks, in_c = [], ch
        for i, m in enumerate(ch_mult):
            out_c = ch * m
            blks = []
            for _ in range(num_res_blocks):
                blks.append(_ResnetBlock(in_c, out_c, groups))
                in_c = out_c          # ldm：段内首块换通道，后续块同通道（header 实测）
            blk = torch.nn.Module()
            blk.block = torch.nn.ModuleList(blks)
            blk.downsample = _Downsample(out_c) if i != len(ch_mult) - 1 else None
            blocks.append(blk)
        self.down = torch.nn.ModuleList(blocks)
        self.mid = torch.nn.Module()
        self.mid.block_1 = _ResnetBlock(in_c, in_c, groups)
        self.mid.attn_1 = _AttnBlock(in_c, groups)
        self.mid.block_2 = _ResnetBlock(in_c, in_c, groups)
        self.norm_out = torch.nn.GroupNorm(groups, in_c)
        self.conv_out = torch.nn.Conv2d(in_c, 2 * z_channels, 3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        for blk in self.down:
            for rb in blk.block:
                x = rb(x)
            if blk.downsample is not None:
                x = blk.downsample(x)
        x = self.mid.block_2(self.mid.attn_1(self.mid.block_1(x)))
        return self.conv_out(torch.nn.functional.silu(self.norm_out(x)))


class _Decoder(torch.nn.Module):
    """ldm 解码端：**每个 up 段 3 个 resnet**（`num_res_blocks + 1`，本机 header 实测 4×3）。

    `up.N` 按通道档位编号（与 header 同轴）：`up.3` = 512→512（进）、`up.0` = 256→128（出），
    上采样在 `up.1..3`（`up.0` 无）—— 与 diffusers `Decoder` 的两处不同就是这里：
    段内 resnet 数与索引方向，所以骨架自己建，不借 diffusers 的。
    """

    def __init__(self, ch=128, ch_mult=(1, 2, 4, 4), num_res_blocks=2,
                 z_channels=FLUX1_AE_LATENT, out_channels=3, groups=FLUX1_AE_NORM_GROUPS):
        super().__init__()
        block_in = ch * ch_mult[-1]
        self.conv_in = torch.nn.Conv2d(z_channels, block_in, 3, padding=1)
        self.mid = torch.nn.Module()
        self.mid.block_1 = _ResnetBlock(block_in, block_in, groups)
        self.mid.attn_1 = _AttnBlock(block_in, groups)
        self.mid.block_2 = _ResnetBlock(block_in, block_in, groups)
        blocks, in_c = [None] * len(ch_mult), block_in
        for i in reversed(range(len(ch_mult))):
            out_c = ch * ch_mult[i]
            blks = []
            for _ in range(num_res_blocks + 1):
                blks.append(_ResnetBlock(in_c, out_c, groups))
                in_c = out_c          # ldm：首块换通道（带 nin_shortcut），后续同通道
            blk = torch.nn.Module()
            blk.block = torch.nn.ModuleList(blks)
            blk.upsample = _Upsample(out_c) if i != 0 else None
            blocks[i] = blk
        self.up = torch.nn.ModuleList(blocks)
        self.norm_out = torch.nn.GroupNorm(groups, in_c)
        self.conv_out = torch.nn.Conv2d(in_c, out_channels, 3, padding=1)

    def forward(self, z):
        x = self.conv_in(z)
        x = self.mid.block_2(self.mid.attn_1(self.mid.block_1(x)))
        for i in reversed(range(len(self.up))):
            blk = self.up[i]
            for rb in blk.block:
                x = rb(x)
            if blk.upsample is not None:
                x = blk.upsample(x)
        return self.conv_out(torch.nn.functional.silu(self.norm_out(x)))


def build_flux1_ae(device="cpu", dtype=torch.float32, latent_channels=FLUX1_AE_LATENT,
                   block_out=FLUX1_AE_BLOCK_OUT):
    """空骨架（ldm 语义的 `_Encoder`/`_Decoder`，编码端与解码端同宽 = 本机真件事实）。"""

    class Flux1AE(torch.nn.Module):
        """Flux.1 AE：无 quant_conv，后验取均值 + 常数归一化（口径见模块 docstring）。"""

        def __init__(self):
            super().__init__()
            ch = block_out[0]
            mult = tuple(c // ch for c in block_out)
            self.encoder = _Encoder(in_channels=3, ch=ch, ch_mult=mult,
                                    num_res_blocks=FLUX1_AE_LAYERS_PER_BLOCK,
                                    z_channels=latent_channels)
            self.decoder = _Decoder(ch=ch, ch_mult=mult,
                                    num_res_blocks=FLUX1_AE_LAYERS_PER_BLOCK,
                                    z_channels=latent_channels)
            self.latent_channels = latent_channels
            self.spatial_down = 2 ** (len(block_out) - 1)
            self.scale_factor = FLUX1_AE_SCALE_FACTOR
            self.shift_factor = FLUX1_AE_SHIFT_FACTOR

        def moments(self, image):
            """`(B,3,H,W)` -> `(B,2z,H/8,W/8)`（后验 mean / logvar 两半）。"""
            return self.encoder(image)

        def encode_image(self, image, sample=False, generator=None):
            """图像 `[-1,1]` -> 归一化潜变量。后验取**均值** = 上游推理口径（出图判据要确定性）。"""
            mom = self.moments(image)
            mean, logvar = mom[:, : self.latent_channels], mom[:, self.latent_channels:]
            z = mean
            if sample:
                std = torch.exp(0.5 * logvar.clamp(max=20.0))
                gen = generator if generator is not None else torch.Generator(
                    device=mean.device).manual_seed(0)
                z = mean + std * torch.randn(mean.shape, device=mean.device,
                                             dtype=mean.dtype, generator=gen)
            return self.process_in(z)

        def decode_latent(self, latent):
            """归一化潜变量 -> 像素 `(B,3,8h,8w)`（值域 `[-1,1]`，不夹取，交给出图侧）。"""
            return self.decoder(self.process_out(latent))

        def process_in(self, z):
            return (z - self.shift_factor) * self.scale_factor

        def process_out(self, z):
            return z / self.scale_factor + self.shift_factor

    return Flux1AE().to(device=device, dtype=dtype)


def load_flux1_ae(path, device="cpu", dtype=torch.float32, strict=True):
    """真件装载（strict：键集与骨架参图**双向**零差），返回 `(model, stats)`。

    路径由调用方给（家族/registry 解析角色路径）；不给 = `vae_path_required`，不猜默认件。

    口径：`map_ae_key` 逐键映射 -> `load_state_dict(strict=False)` -> 双向对账
    （骨架缺键 = missing，文件里映射不到 / 映射不上的键 = unexpected，任一非空即
    `vae_load_mismatch`）。少一层权重 = 静默的垃圾图，这里不放过。
    签名不通过的文件在装载位就 `component_family_mismatch`（与 registry 的解析期执法同一条）。
    """
    from safetensors.torch import load_file

    if path is None:
        raise EngineError("vae_path_required",
                          "Flux.1 AE 装载要显式路径（资产路径唯一真源 = engine/registry.py，"
                          "零件层不带默认件）")
    p = Path(path)
    if not p.is_file():
        raise EngineError("vae_not_found", f"Flux.1 AE 文件不存在：{p}")
    shapes = header_shapes(p)
    if strict and not vae_signature(shapes):
        raise EngineError("component_family_mismatch",
                          f"{p.name} 不是 Flux.1 AE 解剖（签名不通过 -> z_image 的 vae 角色装不下）",
                          details={"keys": len(shapes),
                                   "heads": sorted({k.split(".")[0] for k in shapes})[:8]})
    sd = {k: v for k, v in load_file(str(p)).items()
          if k != "__metadata__" and not k.endswith(_SIDECAR_SUFFIX)}
    mapped, unmapped = {}, []
    for k, tensor in sd.items():
        target = map_ae_key(k)
        if target is None:
            unmapped.append(k)
        else:
            mapped[target] = tensor
    model = build_flux1_ae(device=device, dtype=dtype)
    params = dict(model.named_parameters())
    reshaped = 0
    for target, tensor in mapped.items():
        want = tuple(params[target].shape) if target in params else None
        if want is not None and tuple(tensor.shape) != want and tensor.numel() == int(
                torch.tensor(want).prod()):
            # 1x1 conv <-> Linear：同一矩阵的两种存法（本机 UltraFlux 的 mid attn 就是 Linear 档）
            mapped[target] = tensor.reshape(want)
            reshaped += 1
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    missing, unexpected = list(missing), list(unexpected) + unmapped
    if strict and (missing or unexpected):
        raise EngineError("vae_load_mismatch",
                          f"Flux.1 AE 参图对账失败：骨架缺 {len(missing)} 键、"
                          f"文件多余/不可解释 {len(unexpected)} 键",
                          details={"missing": missing[:20], "unexpected": unexpected[:20],
                                   "file": str(p)})
    model.eval()
    for t in model.parameters():
        t.requires_grad_(False)
    arch = ae_arch(shapes)
    stats = {"path": str(p), "file_bytes": int(p.stat().st_size),
             "keys_in_file": len(shapes), "mapped": len(mapped),
             "model_keys": len(model.state_dict()),
             "missing": len(missing), "unexpected": len(unexpected),
             "reshaped_linear": reshaped,
             "latent_channels": model.latent_channels, "spatial_down": model.spatial_down,
             "scale_factor": model.scale_factor, "shift_factor": model.shift_factor,
             "arch": arch,
             "resident_bytes": resident_bytes(model),
             "resident_gib": round(resident_bytes(model) / 2 ** 30, 3),
             "device": str(device), "dtype": str(dtype)}
    return model, stats


def latent_shape(height, width, latent_channels=FLUX1_AE_LATENT, down=FLUX1_AE_SPATIAL_DOWN):
    """像素 -> 潜变量格（纯函数：出图侧与测试共用一条形状口径）。"""
    if height % down or width % down:
        raise EngineError("size_not_aligned", f"{height}x{width} 不能被 AE 的 {down}x 整除")
    return (1, latent_channels, height // down, width // down)


def image_tensor(source, width, height, dtype=torch.float32, device="cpu", channels=3):
    """PIL/文件 -> `(1,3,H,W)`，值域 `[-1,1]`。

    通道位不放过（在动手取字节之前判）：Flux.1 AE 的 `conv_in` 是 3 通道，RGBA 图要先
    `convert("RGB")` —— 让 4 通道走到底只会撞 `view` 的 RuntimeError，那不是口径。
    归一在 fp32 里做完才转 dtype（先 bf16 再归一会差 1 ULP，与 q21 的 image_tensor 同口径）。
    """
    from PIL import Image

    if channels != FLUX1_AE_IMAGE_CHANNELS:
        raise EngineError("vae_shape_bad",
                          f"Flux.1 AE 的 conv_in 只吃 {FLUX1_AE_IMAGE_CHANNELS} 通道"
                          f"（收到 channels={channels}）")
    img = Image.open(source) if isinstance(source, (str, bytes, Path)) else source
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize((int(width), int(height)), Image.LANCZOS)
    x = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
    x = x.view(int(height), int(width), channels).permute(2, 0, 1).unsqueeze(0)
    x = (x.to(torch.float32) / 255.0) * 2.0 - 1.0
    return x.to(dtype=dtype, device=device)


@torch.no_grad()
def decode_latent(model, latent, device=None, dtype=None):
    """归一化潜变量 `(B,16,h,w)` -> 像素 `(B,3,8h,8w)`（值域 `[-1,1]`）。"""
    if latent.dim() != 4:
        raise EngineError("latent_shape_mismatch",
                          f"Flux.1 AE 吃 4 维潜变量 (B,16,h,w)，收到 {tuple(latent.shape)}")
    if latent.shape[1] != model.latent_channels:
        raise EngineError("latent_shape_mismatch",
                          f"潜变量通道 {latent.shape[1]} != AE 的 {model.latent_channels}")
    w = next(model.parameters())
    dev = w.device if device is None else torch.device(device)
    dt = w.dtype if dtype is None else dtype
    return model.decode_latent(latent.to(device=dev, dtype=dt))


@torch.no_grad()
def encode_image(model, image, device=None, dtype=None):
    """像素 `(B,3,H,W)`（`[-1,1]`）-> 归一化潜变量 `(B,16,H/8,W/8)`（后验均值，确定性）。"""
    w = next(model.parameters())
    dev = w.device if device is None else torch.device(device)
    dt = w.dtype if dtype is None else dtype
    if image.dim() != 4 or image.shape[1] != FLUX1_AE_IMAGE_CHANNELS:
        raise EngineError("vae_shape_bad",
                          f"Flux.1 AE 编码吃 (B,{FLUX1_AE_IMAGE_CHANNELS},H,W)，"
                          f"收到 {tuple(image.shape)}")
    return model.encode_image(image.to(device=dev, dtype=dt))


__all__ = ["FLUX1_AE_BLOCK_OUT", "FLUX1_AE_IMAGE_CHANNELS", "FLUX1_AE_LATENT",
           "FLUX1_AE_SCALE_FACTOR", "FLUX1_AE_SHIFT_FACTOR", "FLUX1_AE_SPATIAL_DOWN",
           "ae_arch", "build_flux1_ae", "decode_latent", "encode_image", "header_shapes",
           "image_tensor", "latent_shape", "load_flux1_ae", "map_ae_key", "vae_kind",
           "vae_signature"]
