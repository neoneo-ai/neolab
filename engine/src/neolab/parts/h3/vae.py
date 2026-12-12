"""H3 视频 / 音频 VAE 进程内装配（无 ComfyUI）。

权重键即 diffusers 命名（ComfyUI 导出未改名）；latents_mean/std 从
文件 metadata 的 JSON 读进 config —— decode 的反归一化靠它们。
"""

import json

import torch

from neolab.parts.h3.keymap_vae import map_vae_key, qkv_split_heads
from neolab.quant.mount import attach_qt, build_empty, module_and_name, qt_from, set_param
from neolab.quant.header import read_header
from neolab.quant.dequant import iter_entries, iter_weights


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


def _attach_linear_qt(module, target, qt):
    """int8 码只能挂 nn.Linear（F.linear 派发 comfy_kitchen int8 核）；别的模块显式拒。"""
    mod, _pname = module_and_name(module, target)
    if not isinstance(mod, torch.nn.Linear):
        raise ValueError(f"{target}: int8 直挂只支持 nn.Linear，实际 {type(mod).__name__}"
                         f"（VAE 的 conv 权重若被量化，需要 int8 conv 核，本引擎没有）")
    attach_qt(module, target, qt)


def _qkv_qts(qdata, scale, dtype, convrot, group, heads=32):
    """融合 qkv int8 码 [heads*3*dim_head, in] → q/k/v 三个 QT（上游 per-head [q|k|v] 布局）。"""
    rows = qdata.shape[0]
    dim_head = rows // (3 * heads)
    if dim_head * 3 * heads != rows:
        raise ValueError(f"to_qkv rows {rows} 不是 heads={heads} 的 3 倍整数倍")
    x = qdata.reshape(heads, 3, dim_head, *qdata.shape[1:])
    rowwise = scale.numel() == rows
    sx = scale.reshape(heads, 3, dim_head) if rowwise else None
    out = []
    for i in range(3):
        q = x[:, i].reshape(heads * dim_head, *qdata.shape[1:]).contiguous()
        s = sx[:, i].reshape(-1) if sx is not None else scale
        out.append(qt_from(q, s, dtype, convrot, group))
    return out


def _swiglu_qt(qdata, scale, dtype, convrot, group):
    """文件 w1 = [gate; up] int8 码 → diffusers [main; gate]（交换两半行，scale 同步）。"""
    half = qdata.shape[0] // 2
    q = torch.cat([qdata.narrow(0, half, half), qdata.narrow(0, 0, half)], dim=0).contiguous()
    s = (torch.cat([scale.narrow(0, half, half), scale.narrow(0, 0, half)], dim=0)
         if scale.numel() == qdata.shape[0] else scale)
    return qt_from(q, s, dtype, convrot, group)


def _inject_quant(module, path, dtype, mapper=map_vae_key, strict=True, qkv_heads=32):
    """按码制直挂（不反量化）：int8 条目保持 QuantizedTensor 走 int8 GEMM，plain 条目照常
    落 Parameter。fp16 原文件整份 plain，行为与 `_inject` 等价。

    视频 VAE 的量化键全是 2D Linear（36 块 × to_qkv/to_out/w1/w2 = 144 条），
    conv/norm 是 plain fp16 —— 所以不需要 int8 卷积核。to_qkv 按 per-head 三分，
    w1 按 SwiGLU 半区交换，两者都对 qdata 行做同样变换（scale rowwise 时同步）。
    """
    from neolab.parts.h3.keymap import swiglu_fused

    seen = set()
    model_keys = set(module.state_dict().keys())
    for entry in iter_entries(path, dtype):
        kind, key = entry[0], entry[1]
        target = mapper(key)
        if target is None:
            continue  # 上游独有条目（mask_token 等）在 diffusers 图里没有对应
        is_qkv = ".attn.to_q." in target
        is_swiglu = ".ff.net.0.proj." in target
        if kind == "int8":
            _kind, _key, qdata, scale, convrot, group = entry
            if is_qkv:
                stem, _, suffix = target.rsplit(".", 2)
                for qt, name in zip(_qkv_qts(qdata, scale, dtype, convrot, group, qkv_heads),
                                    ("to_q", "to_k", "to_v")):
                    full = f"{stem}.{name}.{suffix}"
                    _attach_linear_qt(module, full, qt)
                    seen.add(full)
                continue
            qt = (_swiglu_qt(qdata, scale, dtype, convrot, group) if is_swiglu
                  else qt_from(qdata, scale, dtype, convrot, group))
            if target not in model_keys:
                raise KeyError(f"vae key {key} -> {target} not in model")
            _attach_linear_qt(module, target, qt)
            seen.add(target)
            continue
        if kind != "fp":
            raise ValueError(f"VAE int8 直挂不认的条目 {kind}：{key}")
        tensor = entry[2]
        if is_qkv:
            stem, _, suffix = target.rsplit(".", 2)
            for part, name in zip(qkv_split_heads(tensor, qkv_heads), ("to_q", "to_k", "to_v")):
                full = f"{stem}.{name}.{suffix}"
                set_param(module, full, part)
                seen.add(full)
            continue
        if is_swiglu:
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
    # 码直挂：int8 文件不反量化（144 条 2D Linear 保持 int8），plain 文件照常注入。
    _inject_quant(vae, path, torch.float16, mapper=map_vae_key)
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
