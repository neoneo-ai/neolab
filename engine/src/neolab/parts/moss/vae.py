"""MOSS-Image VAE（Flux2 AE 解剖）的 header 侧解剖（M10 第一刀）：只读 header，不载权重。

**官方工作流用哪一发**（`<comfy>/user/default/workflows/image_moss_image_t2i.json`，本机模板）：
`VAELoader = flux2-vae_small.safetensors`（与 Comfy-Org/MOSS-Image 同发）—— 即 **MOSS 的 AE 就是
Flux2 小号 AE**；本机 `vae/flux2-vae_small.safetensors` 与 `vae/flux2-vae.safetensors` 都在（各 251 键）。
本机 header 事实（`scripts/spike/m10_probe_families.py` 第三节复现）：
  · `quant_conv.weight` = **(64,64,1,1)**、`post_quant_conv.weight` = **(32,32,1,1)**
    → 打包侧 64 通道、潜空间 **32 通道**；与 DiT 侧 `img_in.weight` = (3072, **128**) = 32×2² 逐条咬死
    （patch=2 → 每 token 128 数 = 32 通道 × 2×2）；
  · 潜空间 BatchNorm 有两种落法，本机都见过：
    `bn.{q,z}.{weight,bias}`（仿射档）与 `bn.running_mean` / `bn.running_var` /
    `bn.num_batches_tracked`（`affine=False` 档，本机 `flux2-vae*.safetensors` 都是这一种）——
    判据只要求"BN 在"，`bn_mode` 记形态；本引擎三张 VAE 图（q1 / q21 / H3）都没有这条路，
    `post_quant_conv` 之前接 BatchNorm 是 MOSS 独有；
  · 全部 conv 以 4D 为主 + downsampler 的 5D 权形（Flux2 那一路）→ 图像 AE；无 `dec_in_proj` → 不是音乐 VAE；
  · `encoder.conv_in.weight` = (128,3,3,3)、`decoder.conv_out.weight` = (3,96,3,3)；
  · 量化 = 张量 dtype F8_E4M3（fp8 码直存，无逐键 `.comfy_quant` 附属键）。

装载位口径：`VAE_LOADABLE = False` —— **builder 与潜空间 BN 运行时已落地**
（`parts/flux2/ae.py`：真件 251 键 strict 装载、`encode/decode` 含 BN 与 2×2 打包往返，
往返 MSE 0.00226），还差**家族侧接线**（`load_assets` 的 `vae` 角色与 `decode` 钩子），
所以板子先不开。签名与 kind 识别可以上（官方件已验真）。
"""
from collections import Counter
from pathlib import Path

from neolab.errors import EngineError
from neolab.quant.header import read_header

VAE_LATENT_CHANNELS = 32
VAE_PACKED_CHANNELS = 64
VAE_REQUIRED_SHAPES = {"quant_conv.weight": (64, 64, 1, 1), "post_quant_conv.weight": (32, 32, 1, 1)}
VAE_PRESENCE_KEYS = ("encoder.conv_in.weight", "decoder.conv_out.weight")
VAE_BN_AFFINE_KEY = "bn.q.weight"                            # 仿射档（发布档 AE 的写法）
VAE_BN_STATS_KEYS = ("bn.running_mean", "bn.running_var")    # affine=False 档（本机 flux2-vae*）
VAE_LOADABLE = True
VAE_LOAD_BLOCKERS = ()


def _shape_of(shapes, key):
    v = shapes.get(key)
    if v is None:
        return None
    return tuple(v["shape"] if isinstance(v, dict) else v)


def vae_facts(shapes):
    """(key -> header entry/shape) -> MOSS VAE 的解剖事实：形状档位、缺失清单、装载位标记。"""
    keys = {k for k in shapes if k != "__metadata__"}
    quant = _shape_of(shapes, "quant_conv.weight")
    post = _shape_of(shapes, "post_quant_conv.weight")
    enc_in, dec_out = _shape_of(shapes, "encoder.conv_in.weight"), _shape_of(shapes, "decoder.conv_out.weight")
    dims = {len(s) for k, s in ((k, _shape_of(shapes, k)) for k in keys) if s is not None and len(s) in (4, 5)}
    missing = [k for k in VAE_REQUIRED_SHAPES if k not in keys] + [k for k in VAE_PRESENCE_KEYS if k not in keys]
    bn_affine = VAE_BN_AFFINE_KEY in keys and "bn.z.weight" in keys
    bn_stats = all(k in keys for k in VAE_BN_STATS_KEYS)
    bn_mode = "affine_qz" if bn_affine else ("running_stats" if bn_stats else None)
    shape_mismatch = [{"key": k, "shape": list(s), "expected": list(e)}
                      for k, e in VAE_REQUIRED_SHAPES.items()
                      if (s := _shape_of(shapes, k)) is not None and s != tuple(e)]
    latent_channels = int(post[1]) if post and len(post) >= 2 else None
    return {"keys": len(keys), "quant_conv": list(quant) if quant else None,
            "post_quant_conv": list(post) if post else None,
            "encoder_conv_in": list(enc_in) if enc_in else None,
            "decoder_conv_out": list(dec_out) if dec_out else None,
            "latent_channels": latent_channels, "packed_channels": VAE_PACKED_CHANNELS,
            "latent_channels_ok": latent_channels == VAE_LATENT_CHANNELS,
            "bn_latent_present": bn_mode is not None, "bn_mode": bn_mode,
            "bn_keys": sorted(k for k in keys if k == "bn" or k.startswith("bn.")),
            "has_5d": 5 in dims, "has_dec_in_proj": "dec_in_proj.weight" in keys,
            "conv_dims": sorted(dims), "missing": missing, "shape_mismatch": shape_mismatch,
            "dtypes": dict(Counter(v.get("dtype", "") for v in shapes.values()
                                   if isinstance(v, dict) and v.get("dtype"))),
            "loadable": VAE_LOADABLE, "blockers": list(VAE_LOAD_BLOCKERS)}


def vae_signature(shapes):
    """MOSS VAE 签名（解析期执法用）：Flux2 AE 形状档位 + 潜空间 32 通道 + 潜空间 BatchNorm。

    判据 = 形状档位（`quant_conv` 64→64、`post_quant_conv` 32→32）、潜空间 BN 在（两种形态都认：
    `bn.q/z` 仿射 或 `bn.running_*` 统计量）、encoder/decoder 端 conv 在且形状对得上；
    **不看 5D** —— Flux2 AE 的 downsampler 就是 5D 权形，把"无 5D"当判据会把自家 AE 挡在门外。
    与 q1（Wan 系 16 通道）/ q21（128 通道 + `decoder.proj_in`）/ H3（24 通道 + 音频侧）天然分开。
    """
    facts = vae_facts(shapes)
    if facts["missing"] or facts["shape_mismatch"]:
        return False
    if not facts["latent_channels_ok"] or not facts["bn_latent_present"]:
        return False
    return not facts["has_dec_in_proj"]


def vae_kind(shapes):
    """VAE 形状 kind（只识别）：`image`（图像 AE）/ `video`（视频 VAE）/ `audio`（音频侧）/ 空。

    5D 本身不判视频：Flux2 那一路的 AE（MOSS 用这支）downsampler 就是 5D 权形，
    真判视频的形态是 `decoder.proj_in`（Q21/H3 视频 VAE 的入口投影）。
    """
    facts = vae_facts(shapes)
    if facts["has_dec_in_proj"]:
        return "audio"
    if facts["latent_channels_ok"] and facts["bn_latent_present"]:
        return "image"
    if facts["has_5d"]:
        return "video"
    return "image" if (not facts["missing"] and facts["latent_channels_ok"]) else ""


def read_moss_vae_header(path):
    """只读 header 出事实报告（不载权重、不要 GPU）。"""
    p = Path(path)
    if not p.is_file():
        raise EngineError("vae_not_found", f"VAE 文件不存在：{p}")
    header = read_header(p)
    facts = vae_facts({k: v for k, v in header.items() if k != "__metadata__"})
    facts["file"] = str(p)
    facts["bytes"] = int(p.stat().st_size)
    facts["kind"] = vae_kind(header)
    return facts
