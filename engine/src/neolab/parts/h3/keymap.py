"""ComfyUI H3 检查键 → diffusers MiniMaxH3Transformer3DModel 键。

映射规则来自 M1 双侧键解剖（reports/keys.json）。量化附属键（.comfy_quant /
.weight_scale）随基键走：dequant 后作为同名 diffusers 键的 FP 权重交给
comfy_kitchen layout，不进 keymap 值。
"""
import re

import torch

# ComfyUI pruned（AdaLN 输入 8 步表 + 门压缩）与 diffusers 官方图不兼容；
# 出现这些键必须显式报错，不允许静默丢权重。condition_proj 是两侧都有的文本投影，不算剪枝。
PRUNED_KEYS = ("adaln_t_table", "to_gate_compress")

BLOCK_PREFIX = {
    "blocks.": "transformer_blocks.",
    "token_refiner.blocks.": "token_refiner.refiner_blocks.",
}


def pruned_keys(keys):
    return [k for k in keys if any(p in k for p in PRUNED_KEYS)]


def map_keys(keys):
    """逐键映射；qkv_proj 一拆三，mlp fc1/fc2 合并进 fused swiglu proj。"""
    pairs = []
    for key in keys:
        if key.endswith((".comfy_quant", ".weight_scale")):
            continue
        pairs.extend(_map_one(key))
    return pairs


def _prefix(key):
    for comfy, diffusers in BLOCK_PREFIX.items():
        if key.startswith(comfy):
            return diffusers + key[len(comfy):]
    return key


def _map_one(key):
    key = _prefix(key)
    SUBFIX = {
        ".attn.qkv_proj.weight": ("attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight"),
        ".attn.out_proj.weight": ("attn.to_out.0.weight",),
        ".attn.q_norm.weight": ("attn.norm_q.weight",),
        ".attn.k_norm.weight": ("attn.norm_k.weight",),
        # diffusers SwiGLU.proj = fused [main; gate]，ComfyUI fc1 = fused [gate; up]，装载时交换半行
        ".mlp.fc1.weight": ("ff.net.0.proj.weight",),
        ".mlp.fc2.weight": ("ff.net.2.weight",),
    }
    for suffix, targets in SUBFIX.items():
        if key.endswith(suffix):
            root = key[: -len(suffix)]
            return [(key, root + "." + t) for t in targets]
    if key.endswith(".attn.to_gate_compress.weight"):
        return [(key, None)]  # gate_compress 是社区剪枝变体，diffusers 无此模块
    ROOT = {
        "video_patch_proj": "proj_in",
        "audio_patch_proj": "audio_proj_in",
        "condition_proj": "context_embedder",  # 社区命名：文本条件投影
        "time_embedder.proj_in": "time_embedder.linear_1",
        "time_embedder.proj_out": "time_embedder.linear_2",
        "final_layer.norm": "norm_out.norm",
        "final_layer.adaln_proj": "norm_out",  # 子键 .linear 正好对上 norm_out.linear（shift-then-scale）
        "final_layer.video_out": "proj_out",
        "final_layer.audio_out": "audio_proj_out",
        "adaln_t_table": None,  # 8 步预计算表，官方图是 time_embedder MLP，结构不同
    }
    for comfy, diffusers in ROOT.items():
        if key == comfy or key.startswith(comfy + "."):
            if diffusers is None:
                return [(key, None)]
            return [(key, key.replace(comfy, diffusers, 1))]
    return [(key, key)]  # 透传：norm1/norm2/token_refiner.final_norm/rope.inv_freq 两侧同名


def swiglu_fused(fc1):
    """ComfyUI fused fc1 [gate; up] → diffusers SwiGLU.proj [main; gate]，交换两半。"""
    half = fc1.shape[0] // 2
    return torch.cat([fc1.narrow(0, half, half), fc1.narrow(0, 0, half)], dim=0)


def qkv_split(qkv, hidden=None):
    """qkv_proj 行拼 [q; k; v]（ComfyUI fused）→ 三矩阵。"""
    third = qkv.shape[0] // 3
    return qkv.narrow(0, 0, third), qkv.narrow(0, third, third), qkv.narrow(0, 2 * third, third)