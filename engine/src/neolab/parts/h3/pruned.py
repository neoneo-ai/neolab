"""MiniMax H3 pruned 骨架（AdaLN rank-8 查表档）：子模块替换，不分叉 forward。

Comfy-Org pruned 件（`*_pruned_int8_convrot` 等；multimodalart/MiniMax-H3-Pruned 的
`transformer/` 分区同源——其 `adaln_t_table` 与 Comfy-Org 件逐字节相同）把时间嵌入 MLP
换成 `[table_size, rank]` 查表（线性插值），51 个 AdaLN 投影全部改吃 rank-8 输入
（`Linear(rank, 6*hidden*3)` / `Linear(rank, 2*hidden)`），且**无 silu**（表存的是
预折叠坐标）。公式来源 = LakonLab `lakonlab/models/architectures/diffusers/minimax_h3.py`
（Apache-2.0，adapted from multimodalart `modeling_minimax_h3_pruned.py`），逐式复刻。

与 LakonLab 的唯一形态差异：引擎走 diffusers 0.42.1 标准 forward（`temb =
time_embedder(time_proj(timestep))`，temb 精度 = `get_parameter_dtype(time_embedder)`），
LakonLab 在 Mod.forward 里 `type_as(hidden_states)` 统一 cast。这里把 cast 放进各 pruned
模块的 linear 入口（效果同：linear 吃自身参数 dtype 的输入），forward 本体一行不动。

`adaln_t_table` 由 `dit.py:load_transformer` 经 `read_pruned_table` 单独按 **fp32** 落进
查表 buffer：`iter_entries`/`iter_weights` 主循环会把 plain 张量 cast 到请求 dtype，
查表必须留 fp32（参照档口径；1025×8×4B = 32KB，代价可忽略）。主循环里该键仍走
keymap 的 None 映射 + 家族 `PRUNED_ALLOWED` 白名单（消费与跳过是两本账）。

判定是 header 事实（`is_pruned_header`：有 `adaln_t_table` 且块内
`adaln_proj.linear.weight` 入维 == 表秩），不看文件名。
"""
import mmap

import torch
import torch.nn as nn
from diffusers.models.modeling_utils import get_parameter_dtype
from diffusers.models.transformers.transformer_minimax_h3 import MINIMAX_H3_MODALITY_NUM

from neolab.quant.header import strip_model_prefix, strip_prefix_key
from neolab.quant.sidecar import is_sidecar

TABLE_KEY = "adaln_t_table"


def _header_prefix(header):
    """整副键共用同一个 ComfyUI repack 前缀时返回它，否则空串（逐键剥见 `strip_prefix_key`）。"""
    keys = [k for k in header if k != "__metadata__" and not is_sidecar(k)]
    return strip_model_prefix(keys)[1]


def is_pruned_header(header):
    """这发检查点是不是 pruned 档（rank-8 查表）：header 事实判定，不看文件名。

    判据 = 有 `adaln_t_table`（二维）且任一 `blocks.N.adaln_proj.linear.weight` 的
    入维 == 表秩。标准档（time_embedder MLP + Linear(2688, ·)）不命中。
    ComfyUI repack 的整副 `model.diffusion_model.` 前缀先归一（与装载/签名同一条规则）。
    """
    prefix = _header_prefix(header)
    table = header.get(prefix + TABLE_KEY)
    if not isinstance(table, dict):
        return False
    shape = table.get("shape") or []
    if len(shape) != 2:
        return False
    rank = int(shape[1])
    for key, info in header.items():
        if key == "__metadata__" or is_sidecar(key):
            continue
        bare = strip_prefix_key(key, prefix)
        if bare.startswith("blocks.") and bare.endswith("adaln_proj.linear.weight"):
            wshape = info.get("shape") or []
            return len(wshape) == 2 and int(wshape[1]) == rank
    return False


def read_pruned_table(path):
    """`adaln_t_table` -> fp32 [table_size, rank] 张量；标准档（无此键）返回 None。

    单独 mmap 按文件原 dtype 读（主循环会 cast 到请求 dtype，查表不行）；
    读法与 `dit.py:_pin_fp32` 同一路数。ComfyUI repack 前缀先归一。
    """
    from neolab.quant.dequant import DTYPES
    from neolab.quant.header import data_base, read_header

    header = read_header(path)
    table_key = _header_prefix(header) + TABLE_KEY
    if table_key not in header:
        return None
    info = header[table_key]
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        off0 = data_base(path)
        try:
            start, end = info["data_offsets"]
            tensor = torch.frombuffer(bytearray(mm[off0 + start: off0 + end]),
                                      dtype=DTYPES[info["dtype"]])
            return tensor.reshape(list(info["shape"])).clone().float()
        finally:
            mm.close()


class PrunedIdentity(nn.Module):
    """`time_proj`（Timesteps 正弦编码）替换位：恒等直通，查表 embedder 吃原始 timestep。"""

    def forward(self, x):
        return x


class PrunedTimeEmbedder(nn.Module):
    """pruned 时间嵌入：查表 + 相邻行线性插值（式 = LakonLab `MiniMaxH3PrunedTimeEmbedder`）。

    输入 timestep 是 t 域（引擎口径 t = 1-σ ∈ [0,1]），`position = t·(table_size-1)`；
    输出 [n, rank] fp32。buffer 注册名 `table`（multimodalart 同名）。
    """

    def __init__(self, table: torch.Tensor):
        super().__init__()
        self.register_buffer("table", table)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        steps = self.table.shape[0] - 1
        position = timestep.float().flatten().clamp(0, 1) * steps
        lower = position.floor().clamp(max=steps - 1).long()
        return torch.lerp(self.table[lower].float(), self.table[lower + 1].float(),
                          (position - lower).unsqueeze(-1))


class PrunedAdaLayerNormModulation(nn.Module):
    """块级 AdaLN 调制：`Linear(rank, 6*hidden*3)`，**无 silu**（表存预折叠坐标）。

    输出行布局与标准 `MiniMaxH3AdaLayerNormModulation` 逐位同（`[t0_mod0, t0_mod1, ...]`，
    由 `timestep_indices * MODALITY_NUM + token_tags` 寻址），block 侧零改动。
    """

    def __init__(self, adaln_rank: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(adaln_rank, 6 * hidden_size * MINIMAX_H3_MODALITY_NUM,
                                bias=True)

    def forward(self, temb: torch.Tensor):
        temb = self.linear(temb.to(get_parameter_dtype(self.linear)))
        temb = temb.view(-1, 6 * self.hidden_size)
        return temb.chunk(6, dim=-1)


class PrunedAdaLayerNormOut(nn.Module):
    """`norm_out` pruned 版：RMSNorm + `Linear(rank, 2*hidden)`，无 silu，shift-then-scale 顺序不变。

    forward 签名与标准 `MiniMaxH3AdaLayerNormOut` 逐位同（diffusers 标准 forward 直接调）。
    """

    def __init__(self, adaln_rank: int, hidden_size: int, eps: float):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.linear = nn.Linear(adaln_rank, 2 * hidden_size, bias=True)

    def forward(self, hidden_states, temb, timestep_indices):
        shift, scale = self.linear(temb.to(get_parameter_dtype(self.linear))).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) \
            + shift.index_select(0, timestep_indices)


def make_pruned(model, table: torch.Tensor):
    """标准骨架（`build_empty`）原位换 pruned 子模块；返回同一 model。

    换四支：`time_proj`→恒等、`time_embedder`→查表（fp32 buffer）、
    50 × `blocks.N.adaln_proj`→pruned 调制、`norm_out`→pruned 输出 norm。
    新模块 dtype 跟骨架参数（build_empty 的请求档），与参照档（bf16 linear 吃
    cast 后的 temb）一致；其余子模块（attn/ff/norms/proj_in/proj_out/rope/token_refiner）
    两侧同名同形，零改动。
    """
    hidden = int(model.config.hidden_size)
    rank = int(table.shape[1])
    dtype = model.transformer_blocks[0].adaln_proj.linear.weight.dtype
    eps = float(model.norm_out.norm.eps)
    model.time_proj = PrunedIdentity()
    model.time_embedder = PrunedTimeEmbedder(table.float())
    for block in model.transformer_blocks:
        block.adaln_proj = PrunedAdaLayerNormModulation(rank, hidden).to(dtype)
    model.norm_out = PrunedAdaLayerNormOut(rank, hidden, eps).to(dtype)
    return model