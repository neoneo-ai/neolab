"""Qwen 生图 VAE 装载（M5a-a2b）：ComfyUI 检查 -> diffusers AutoencoderKLQwenImage / AutoencoderKLQwenImage21。

两套 VAE 同族不同层级（reports/images/keymap.md 第 2 节、reports/images/shapes.md 全绿）：
  q1  = Qwen-Image 1.0：3 通道输入、16 通道潜变量、空间 /8；权重是 5D 因果 conv3d。
  q21 = Qwen-Image 2.1：4 通道输入（RGBA，diffusers pipeline 把图 convert("RGBA")）、
        64 通道潜变量、空间 /16；权重时序维恒为 1（视频版打包），diffusers 的 2.1 类
        用 2D 卷积（QwenImage21CausalConv3d 实为 nn.Conv2d 子类）-> 注入时 fit_shape 5D->4D。
装载判据：map_vae_key + fit_shape 后严格填满（missing 与 unexpected 双零），
量化附属键由 neolab.quant_bridge 自动消费。潜变量口径与 QwenImage21Pipeline 一致：
norm=(raw-mean)/std、denorm=norm*std+mean，逐通道 mean/std 在 vae.config 里。
"""
import importlib
import os
import re

import torch

from neolab.parts.q21.keymap import fit_shape, is_sidecar, map_vae_key
from neolab.quant.mount import build_empty, set_param
from neolab.quant.header import read_header
from neolab.quant.dequant import iter_weights

VAE_FILES = {
    "q1": r"F:\models\vae\qwen_image_vae.safetensors",
    "q21": r"F:\models\vae\qwen_image_2.1_vae_bf16.safetensors",
}
VAE_MODULES = {
    "q1": ("diffusers.models.autoencoders.autoencoder_kl_qwenimage", "AutoencoderKLQwenImage"),
    "q21": ("diffusers.models.autoencoders.autoencoder_kl_qwenimage21", "AutoencoderKLQwenImage21"),
}
# 图像侧通道数 / 潜变量通道数 / 空间下采样倍率（diffusers 类默认值与权重 header 一致）
VAE_SPEC = {
    "q1": {"image_channels": 3, "latent_channels": 16, "spatial_down": 8},
    "q21": {"image_channels": 4, "latent_channels": 64, "spatial_down": 16},
}

_NESTED = re.compile(r"(encoder|decoder)\.(?:down|up)samples\.\d+\.(?:down|up)samples\.\d+\.")


def header_keys(header):
    """去掉 __metadata__ 与量化附属键的权重键集。"""
    return [k for k in header if k != "__metadata__" and not is_sidecar(k)]


def vae_variant(shapes):
    """两套 VAE 的自动判别：2.1 的 downsamples/upsamples 是两级嵌套索引。"""
    nested = any(_NESTED.match(k) for k in shapes)
    z = shapes.get("conv1.weight", (0, 0))[0]  # quant_conv 输入通道 = 2*z_dim
    variant = "q21" if nested else "q1"
    expect = 2 * VAE_SPEC[variant]["latent_channels"]
    if z and z != expect:
        raise ValueError(f"header quant_conv 通道 {z} 与判别变体 {variant}（期望 {expect}）不符")
    return variant


def vae_signature(shapes, variant):
    """这发 VAE header 是不是 `variant` 的解剖（家族判族口径 = **装载兼容**，不抛错、不判出处）。

    判据（本机 header 实测）：
      conv1.weight = (2z, 2z, 1, 1, 1) 且 conv2.weight = (z, z, 1, 1, 1)，z = 潜通道数（16/64）；
      `downsamples/upsamples` 的两级嵌套索引 == (variant == "q21")。
    互斥（本机实测）：q1 解剖 conv1=32 + 一级索引；q21 解剖 conv1=128 + 两级嵌套；
    wan2.2 是 conv1=96 + 两级嵌套 —— 靠 conv1 通道互斥。
    口径要说清：q1 解剖是 **Wan2.1 / Qwen-Image 1.0 / Krea2 三支共用的谱系**
    （`qwen_image_vae` 就是 Wan2.1 VAE 的衍生，`Krea2-HD-vae`/`krea2RealVae_v10` 与之逐键同形），
    结构判据分不出来源也不该分 —— `load_qwen_vae(path, variant="q1")` 三者都装得下。
    """
    spec = VAE_SPEC[variant]
    z = spec["latent_channels"]
    if shapes.get("conv1.weight") != (2 * z, 2 * z, 1, 1, 1):
        return False
    if shapes.get("conv2.weight") != (z, z, 1, 1, 1):
        return False
    nested = any(_NESTED.match(k) for k in shapes)
    return nested == (variant == "q21")


def vae_kind(shapes):
    """这发 VAE header 是不是 q1/q21 图像解剖（二者都是"image"）："image" 或 ""。

    判据复用 `vae_signature`：conv1 = 2z（16/64）与两级嵌套索引分得开 q1/q21，两者同为
    图像谱系 —— 图像 VAE 没有 video/audio 之分，kind 就是 "image"。
    """
    if vae_signature(shapes, "q1") or vae_signature(shapes, "q21"):
        return "image"
    return ""


def vae_class(variant):
    mod, name = VAE_MODULES[variant]
    return getattr(importlib.import_module(mod), name)


def load_qwen_vae(path, variant=None, device="cpu", dtype=torch.bfloat16):
    """装载单文件 VAE，返回 (model, 统计)。variant=None 时按 header 自动判别。"""
    header = read_header(path)
    shapes = {k: tuple(header[k]["shape"]) for k in header_keys(header)}
    variant = variant or vae_variant(shapes)
    ctor = vae_class(variant)
    model = build_empty(ctor, device=device, dtype=dtype)

    params = dict(model.named_parameters())
    all_keys = list(shapes)
    injected, dropped, squeezed = set(), [], 0
    for key, tensor in iter_weights(path, out_dtype=dtype):
        target = map_vae_key(key, all_keys)
        if target is None:
            dropped.append(key)
            continue
        if target not in params:
            raise KeyError(f"vae key {key} -> {target} 不在 {ctor.__name__} 模板里")
        fitted = fit_shape(tensor, params[target].shape)
        squeezed += int(fitted.dim() != tensor.dim())
        set_param(model, target, fitted)
        injected.add(target)

    missing = sorted(set(params) - injected)
    if missing:
        raise KeyError(f"VAE {variant}: {len(missing)} 个参数未填满，如 {missing[:4]}")
    model.eval()
    stats = {"variant": variant, "template": ctor.__name__, "weight_keys": len(shapes),
             "filled": len(injected), "dropped": dropped, "squeezed_5d": squeezed,
             "missing": missing}
    return model, stats


def latent_shape(variant, height, width):
    """[B,C,1,h,w] 潜变量形状（纯函数，装载侧与出图侧共用）。"""
    spec = VAE_SPEC[variant]
    down = spec["spatial_down"]
    if height % down or width % down:
        raise ValueError(f"{height}x{width} 不能被 {variant} 的 {down}x 整除")
    return (1, spec["latent_channels"], 1, height // down, width // down)


def _latent_stats(vae, latent, dtype):
    mean = torch.tensor(vae.config.latents_mean, dtype=dtype,
                        device=latent.device).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, dtype=dtype,
                       device=latent.device).view(1, -1, 1, 1, 1)
    if mean.numel() != latent.shape[1]:
        raise ValueError(f"latents_mean 长度 {mean.numel()} 与潜变量通道 {latent.shape[1]} 不符")
    return mean, std


def normalize_latent(latent, vae):
    """raw -> DiT 侧归一潜变量（(raw-mean)/std），口径同 QwenImage21Pipeline._encode_vae_image。"""
    mean, std = _latent_stats(vae, latent, latent.dtype)
    return (latent - mean) / std


def denormalize_latent(latent, vae):
    """归一潜变量 -> raw（decode 前的一步），口径同 QwenImage21Pipeline.__call__。"""
    mean, std = _latent_stats(vae, latent, latent.dtype)
    return latent * std + mean


def decode_latent(vae, latent, device="cuda"):
    """归一潜变量 [B,16,1,T,H,W] -> 像素图 [B,3,T,H,W]（值域 [-1,1]），decode 不建梯度。"""
    with torch.no_grad():
        return vae.decode(denormalize_latent(latent, vae).to(vae.dtype), return_dict=False)[0]


def to_image_tensor(source, size=1024, channels=3, device="cpu", dtype=torch.bfloat16):
    """图片文件/PIL -> [1,C,1,size,size]，值域 [-1,1]；channels=4 时补 alpha=1（2.1 VAE 口径）。

    正方形化用中心裁切（不拉伸），再 LANCZOS 缩放到 size。
    """
    from PIL import Image

    if isinstance(source, (str, bytes, os.PathLike)):
        img = Image.open(source)
    else:
        img = source
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side))
    if side != size:
        img = img.resize((size, size), Image.LANCZOS)
    x = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
    x = x.to(dtype).view(size, size, 3).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
    x = x / 127.5 - 1.0
    if channels == 4:
        x = torch.cat([x, torch.ones(1, 1, 1, size, size, dtype=dtype)], dim=1)
    return x.to(device)


def image_tensor(source, width, height, dtype=torch.bfloat16, device="cpu", channels=4):
    """PIL -> [1,C,1,H,W]，值域 [-1,1]。口径 = pipeline 的 image_processor.preprocess：
    LANCZOS 缩放到 (width,height)，/255 后 2x-1，float32 算完才转 dtype（管线里也是先 fp32 再
    `.to(prompt_embeds.dtype)`，先转 bf16 再归一会差 1 ULP）。

    `channels` 决定喂给 VAE 的像素通道数，**没有默认放过**：2.1 的 VAE `conv_in` 是 4 通道
    （RGBA），q1 的 VAE 是 3 通道（RGB）。普通参考图是 RGB，原样透传会直接撞
    `expected input[1,3,H,W] to have 4 channels`——引擎自己的输出是 RGBA，所以这条只在外部
    参考图上暴露（`data/ref_style_*.png` 就是 RGB）。
    """
    from PIL import Image

    img = source
    mode = "RGBA" if channels == 4 else "RGB"
    if img.mode != mode:
        img = img.convert(mode)
    img = img.resize((width, height), Image.LANCZOS)
    bands = len(img.getbands())
    x = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
    x = x.view(height, width, bands).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
    x = (x.to(torch.float32) / 255.0) * 2.0 - 1.0
    return x.to(dtype).to(device)


@torch.no_grad()
def vae_roundtrip(vae, image, variant, sample_mode="mode"):
    """encode -> decode 往返。image [B,C,1,H,W]（值域 [-1,1]），返回 (raw latent, 重建图)。

    sample_mode="mode" 取后验均值（确定性，出图判据用）；"sample" 走采样（出图侧真实用法）。
    """
    spec = VAE_SPEC[variant]
    if image.shape[1] != spec["image_channels"]:
        raise ValueError(f"{variant} VAE 需要 {spec['image_channels']} 通道输入，收到 {image.shape[1]}")
    weight = next(vae.parameters())
    image = image.to(device=weight.device, dtype=weight.dtype)
    dist = vae.encode(image).latent_dist
    latent = dist.mode() if sample_mode == "mode" else dist.sample()
    recon = vae.decode(latent).sample
    return latent, recon