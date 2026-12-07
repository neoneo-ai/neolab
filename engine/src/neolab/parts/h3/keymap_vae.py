"""视频 VAE 键映射：上游 HF 命名 safetensors → diffusers AutoencoderKLMiniMaxH3。

header 解剖结论（reports/quant/anatomy.md）：本地 fp16 VAE 权重是上游 HF 参考命名，
diffusers 移植改了 decoder ViT 与 encoder 块名；映射是纯键名变换 +
qkv 三分，形状全部可预演校验。
"""

import re


def map_vae_key(key):
    """返回 diffusers 参数名；None = 该键在 diffusers 图里不存在。"""
    k = key
    if k == "decoder.mask_token" or k in ("latents_mean", "latents_std"):
        return None  # 无对应参数；latents 统计已写进 config
    k = k.replace("decoder.x_embedder.", "decoder.proj_in.")
    # to_qkv → to_q 是约定落点：调用方（load_vae）识别后三分注入 q/k/v
    k = k.replace("attn.to_qkv.", "attn.to_q.")
    k = k.replace("attn.to_out.", "attn.to_out.0.")
    k = k.replace("ff.w1.", "ff.net.0.proj.")
    k = k.replace("ff.w2.", "ff.net.2.")
    k = re.sub(r"^encoder\.down\.(\d+)\.block\.(\d+)\.", r"encoder.down_blocks.\1.resnets.\2.", k)
    k = re.sub(r"^encoder\.down\.(\d+)\.downsample\.", r"encoder.down_blocks.\1.downsamplers.0.", k)
    k = k.replace("nin_shortcut.", "conv_shortcut.")
    return k


def qkv_split3(tensor):
    """[3*dim, in] 融合 qkv → q/k/v 三块（连续三段，DiT 布局）。"""
    third = tensor.shape[0] // 3
    return [tensor[i * third:(i + 1) * third] for i in range(3)]


def qkv_split_heads(tensor, heads):
    """[heads*3*dim_head, in] 融合 qkv → q/k/v（按 head 交错，VAE 布局）。

    上游 VAE 存的是 per-head [q|k|v]：view(heads, 3, dim_head, in) 后按轴 1 取。
    """
    rest = tensor.shape[1:]
    dim_head = tensor.shape[0] // (3 * heads)
    x = tensor.reshape(heads, 3, dim_head, *rest)
    return [x[:, i].reshape(heads * dim_head, *rest) for i in range(3)]