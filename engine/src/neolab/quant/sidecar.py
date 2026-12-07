"""量化附属键判定：码在 `<key>.weight`，量化声明与 scale 是这两条附属键，不进权重映射表。

见 docs/architecture.md §2。此前住在 `keymap_image.py`（生图家族键映射件）里，
导致引擎的 `registry.py` 为一个通用判定去 import 家族件 —— 迁到 quant/ 后依赖方向归正。
"""

# `.weight_scale_2` 是 nvfp4 的逐张量全局 scale（`weight_scale` 是逐 16 格 block scale）：
# 不列进附属键就会被当权重键，strict 装载直接 unexpected（Krea2 nvfp4 repack 实测）。
# `.comfy_attention.config` 是 ComfyUI 自定义注意力节点的层配置（真机
# `qwen_image_2.1_turbo_int8_convrot.safetensors` 每块一条，共 31 条），不是权重。
# `asym_w4a8_int8`（ComfyUI Kitchen 的分组 int4 码）把 scale 拆成三条附属键
# （真机 `MiniMaxH3/int4/minimax_h3_fl2va_pruned_w4a8_mixed.safetensors` 实测）：
# `_s_rel` 逐组相对 scale、`_s_channel` 逐行 scale、`_codebook` 16 级码表。
QUANT_SIDECAR = (".comfy_quant", ".weight_scale", ".weight_scale_2",
                 ".comfy_attention.config",
                 ".weight_s_rel", ".weight_s_channel", ".weight_codebook",
                 ".weight_correction")


def is_sidecar(key):
    return key.endswith(QUANT_SIDECAR)
