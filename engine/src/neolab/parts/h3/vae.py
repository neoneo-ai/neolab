"""H3 视频 / 音频 VAE 进程内装配（无 ComfyUI）。

权重键即 diffusers 命名（ComfyUI 导出未改名）；latents_mean/std 从
文件 metadata 的 JSON 读进 config —— decode 的反归一化靠它们。
"""

import json

import torch

from neolab.parts.h3.keymap_vae import map_vae_key, qkv_split_heads
from neolab.quant.mount import build_empty, set_param
from neolab.quant.header import read_header
from neolab.quant.dequant import iter_weights


def _meta_stats(path, key):
    stats = json.loads(read_header(path)["__metadata__"][key])
    return stats["latents_mean"], stats["latents_std"]


def vae_kind(shapes):
    """这发 VAE header 到底是哪种 H3 解剖："video"（视频解码器）/ "audio"（音频解码器）/ ""（都不是）。

    视频 VAE（`load_video_vae`）：quant_conv (48,48,1,1,1) -> post_quant_conv (24,24,1,1,1)
    （24 潜通道）+ `decoder.mask_token`（transformer 解码器）。
    音频 VAE（`load_audio_vae`）：dec_in_proj (2048,32,1)（32 潜通道 -> 2048 hidden）
    + `pre_block.proj`(32,2048) + `mean_proj`/`logs_proj`（声码器头）。
    负标记（本机实测）：flux2 VAE（quant_conv 64 / post_quant_conv 32）、
    `minimax_music3_dav`（dec_in_proj (1024,64,1)，无 pre_block/mean_proj/logs_proj）都不命中。
    """
    video = (shapes.get("quant_conv.weight") == (48, 48, 1, 1, 1)
             and shapes.get("post_quant_conv.weight") == (24, 24, 1, 1, 1)
             and "decoder.mask_token" in shapes)
    audio = (shapes.get("dec_in_proj.weight") == (2048, 32, 1)
             and shapes.get("pre_block.proj.weight") == (32, 2048)
             and "mean_proj.weight" in shapes and "logs_proj.weight" in shapes)
    if video:
        return "video"
    if audio:
        return "audio"
    return ""


def vae_signature(shapes):
    """这发 VAE header 是不是 H3 双 VAE 之一的解剖（家族判族口径 = **装载兼容**）。

    判据在 `vae_kind`：视频解剖（quant_conv 48 -> post_quant_conv 24）与音频解剖
    （dec_in_proj 2048 <- 32）互斥，`vae_signature` 只问「二者之一」。
    """
    return bool(vae_kind(shapes))


def _inject(module, path, dtype, mapper=lambda k: k, strict=True, qkv_heads=32):
    seen = set()
    model_keys = set(module.state_dict().keys())
    for key, tensor in iter_weights(path, out_dtype=dtype):
        target = mapper(key)
        if target is None:
            continue  # 上游独有条目（mask_token 等）在 diffusers 图里没有对应
        if ".attn.to_q." in target:
            stem, _, suffix = target.rsplit(".", 2)
            for part, name in zip(qkv_split_heads(tensor, qkv_heads), ("to_q", "to_k", "to_v")):
                full = f"{stem}.{name}.{suffix}"
                set_param(module, full, part)
                seen.add(full)
            continue
        if ".ff.net.0.proj." in target:
            from neolab.parts.h3.keymap import swiglu_fused

            tensor = swiglu_fused(tensor)  # 文件 w1 与 diffusers SwiGLU 半区顺序相反
        if target not in model_keys:
            raise KeyError(f"vae key {key} -> {target} not in model")
        set_param(module, target, tensor)
        seen.add(target)
    missing = sorted(model_keys - seen)
    if strict and missing:
        raise KeyError(f"{path.rsplit(chr(92), 1)[-1]}: {len(missing)} params not filled, e.g. {missing[:4]}")
    return seen


def load_video_vae(path, device="cpu"):
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3


    mean, std = _meta_stats(path, "minimax_h3_video_vae")
    vae = build_empty(AutoencoderKLMiniMaxH3, device=device, dtype=torch.float16)
    vae.config.latents_mean = mean
    vae.config.latents_std = std
    _inject(vae, path, torch.float16, mapper=map_vae_key)
    return vae


def load_audio_vae(path, device="cpu"):
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import AutoencoderKLMiniMaxH3Audio
    from torch.nn.utils import remove_weight_norm


    mean, std = _meta_stats(path, "minimax_h3_audio_vae")
    vae = build_empty(AutoencoderKLMiniMaxH3Audio, device=device, dtype=torch.float32)
    # diffusers 移植用 legacy weight_norm（键为 weight_g/weight_v）；
    # 检查文件存的是合成后的裸 weight，去掉参数化后键名直接对齐。
    for mod in vae.modules():
        if isinstance(getattr(mod, "weight_g", None), torch.nn.Parameter):
            remove_weight_norm(mod)
    vae.config.latents_mean = mean
    vae.config.latents_std = std
    _inject(vae, path, torch.float32,
            mapper=lambda k: None if k in ("latents_mean", "latents_std") else k)
    return vae
