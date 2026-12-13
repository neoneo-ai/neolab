"""MiniMaxH3 / pi-H3 注意力后端（sage / sol，parts 层）——全部基于 comfy_kitchen 核。

sage —— INT8 稠密 SDPA，一个档名两条核路径（环境探测决定，hot_path_status /
        stats["dit"]["attn_kernel"] 自证，不静默）：
        · pip `sageattention>=2.1.1` 在位且 diffusers 认账 -> diffusers 原生 sage 后端
          （模型侧零改动：MiniMaxH3AttnProcessor 走 dispatch_attention_fn，
          `attention_backend("sage")` 上下文即可切）——可选增强路径，在位即优先；
        · 否则 -> comfy_kitchen `int8_attention`（SageAttention2 式 INT8 SDPA，零额外安装）：
          装载期引擎自有 `MiniMaxHInt8AttnProcessor` 换掉 transformer_blocks 与
          token_refiner 的注意力（qkv/norm/rope 与原生处理器逐行一致，只换注意力核）。
sol  —— comfy_kitchen `sol_attn` 块稀疏注意力（arXiv 2607.24027，CUDA sm_80+，Windows 可用）：
        装载期引擎自有 `MiniMaxHSolAttnProcessor` 换 blocks[2:]（pi-H3 模型卡配方：前 2 块
        保持稠密原生）；qkv/norm/rope 与原生处理器逐行一致，注意力核走 ck.sol_attn
        （tau=1.0 路由，与已退役 LakonLab 配方的默认 tau 一致）；条件前缀行（text + 锚点/
        参考行 = packed 序列连续头部，行数 = num_text + n_cond_v + n_cond_a，家族经
        `sol_sink` 逐发提供）走 sink_blocks/sink_q 精确通道。
        旧 LakonLab 处理器路径已退役：其 `lakonlab.models` 初始化链硬依赖 mmcv 1.x
        （`mmcv.utils.Registry`），Windows + Python 3.13 上装不上。

两档都只依赖 comfy-kitchen（钉版硬依赖），无需新装包；pip sageattention 是可选增强。
探测两档（与 quant 的 nvfp4_supported 同构）：
  · 便宜探测（find_spec / 包元数据 / 核可用性，不触发重 import）-> manifest 透出；
  · 权威探测（sage pip 路径经 diffusers `_check_attention_backend_requirements`；
    sol/int8 经 ck 核可用性探测）-> 请求侧执法。
"""

import contextlib
import importlib.util
import re

from neolab.errors import EngineError

# diffusers 的 `_REQUIRED_SAGE_VERSION`：低于 2.1.1 版本也拒（不只是"装没装"）。
SAGE_MIN_VERSION = (2, 1, 1)
# sol 路由阈值：pi-H3 模型卡配方（与已退役 LakonLab 处理器的默认 tau 一致；越高越稀）。
SOL_TAU = 1.0
# sol_attn 核的块尺寸：64-token key/query 块（核口径，sink_blocks/sink_q 按它计）。
SOL_BLOCK = 64


def _version_tuple(text):
    parts = re.split(r"[.\-+]", str(text).strip())
    out = []
    for part in parts:
        out.append(int(part) if part.isdigit() else 0)
        if len(out) >= 3:
            break
    while len(out) < 3:
        out.append(0)
    return tuple(out)


# ---------- sage pip 路径（可选增强）：包 + diffusers 后端两级探测 ----------

def sage_package_available():
    """便宜探测（pip 路径）：sageattention 包装没装且版本 >= 2.1.1。返回 (ok, reason)。"""
    if importlib.util.find_spec("sageattention") is None:
        return False, ("pip sageattention>=2.1.1 未安装（可选增强路径，非必需：缺席时 sage 档"
                       "自动走 comfy_kitchen int8_attention 核；2.x 不在 PyPI——Windows 装 "
                       "woct0rdho/SageAttention 预编译 wheel，Linux 源码编 thu-ml/SageAttention）")
    try:
        from importlib.metadata import version
        got = _version_tuple(version("sageattention"))
    except Exception:
        return False, "sageattention 包元数据读不出（importlib.metadata）"
    if got < SAGE_MIN_VERSION:
        return False, f"sageattention 版本过老：{got} < {SAGE_MIN_VERSION}（diffusers 要求 >=2.1.1）"
    return True, ""


def sage_backend_available():
    """权威探测（pip 路径）：diffusers 侧 sage 后端认不认 pip 包。返回 (ok, reason)。

    真跑 diffusers 的 requirements 检查（import + 版本 + 核在位）：装了但 import 失败 /
    版本过老也抓，不是只看 find_spec。请求侧执法口径（家族 _resolve_attn_backend /
    _check_attn_available 与 validate 同源）。"""
    try:
        from diffusers.models.attention_dispatch import (
            AttentionBackendName,
            _check_attention_backend_requirements,
        )
    except Exception as exc:  # diffusers 太老，没有这个后端面
        return False, f"diffusers 没有 sage 后端面：{exc}"
    try:
        _check_attention_backend_requirements(AttentionBackendName.SAGE)
    except Exception as exc:
        return False, f"sage 后端不可用：{exc}"
    return True, ""


# ---------- comfy_kitchen 核探测（sage 兜底核 & sol 核；comfy-kitchen 是钉版硬依赖） ----------

def int8_attention_available():
    """便宜探测（sage 兜底核）：comfy_kitchen INT8 SDPA 核在当前 GPU 上跑不跑得动。返回 (ok, reason)。"""
    try:
        import comfy_kitchen as ck
        if not ck.int8_attention_is_available():
            return False, ("comfy_kitchen int8_attention 核不可用（需 NVIDIA tensor-core / "
                           "HIP 矩阵核 GPU；pip sageattention>=2.1.1 也可承载 sage 档）")
        return True, ""
    except Exception as exc:
        return False, f"comfy_kitchen int8_attention 探测失败：{exc}"


def sol_available():
    """便宜探测（sol 档）：comfy_kitchen sol_attn 核可用性（CUDA sm_80+ / HIP 矩阵核 GPU）。

    不再看 lakonlab——旧路径的 `lakonlab.models` 初始化链硬依赖 mmcv 1.x，Windows 装不上。"""
    try:
        import comfy_kitchen as ck
        if not ck.sol_attn_is_available():
            return False, ("comfy_kitchen sol_attn 核不可用（需 CUDA sm_80+ 或 HIP 矩阵核 GPU；"
                           "核契约 head_dim=128、bf16/fp16）")
        return True, ""
    except Exception as exc:
        return False, f"comfy_kitchen sol_attn 探测失败：{exc}"


def fused_available():
    """便宜探测（flex_fused 档）：comfy_kitchen 融合核 + CUDA 计算设备。

    融合档是**显式参数**（`attn="flex_fused"`），不是环境变量；缺省 flex 不受影响。
    """
    try:
        import comfy_kitchen as ck
    except Exception as exc:
        return False, f"comfy_kitchen 不可用：{exc}"
    if not hasattr(ck, "rms_rope_split_half_"):
        return False, "comfy_kitchen 无 rms_rope_split_half_ 融合核"
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "fused flex 要 CUDA（当前无 CUDA）"
    except Exception as exc:
        return False, f"CUDA 探测失败：{exc}"
    return True, ""


# ---------- sol sink：条件前缀行（家族逐发提供，见 sol_sink） ----------

_SOL_SINK_ROWS = None   # 当前请求的条件前缀行数；None = 没挂 sol_sink 上下文


def sol_sink_blocks(prefix_rows, seq_len):
    """条件前缀行 -> (sink_blocks, sink_q) 块区间（核口径 [start, end)，64-token 块）。

    prefix <= 0 -> (None, None)（没有条件行，无 sink）；prefix > seq_len 显式拒（打包布局
    记账错，不让核静默吞掉）。"""
    rows = int(prefix_rows)
    seq_len = int(seq_len)
    if rows <= 0:
        return None, None
    if rows > seq_len:
        raise EngineError("sol_sink_missing",
                          f"sol sink 前缀行数 {rows} 超过序列长度 {seq_len}——packed 布局记账错",
                          details={"attn": "sol", "prefix_rows": rows, "seq_len": seq_len})
    end = -(-rows // SOL_BLOCK)
    return [0, end], [0, end]


@contextlib.contextmanager
def sol_sink(prefix_rows):
    """家族在采样期逐发挂条件前缀行（packed 序列连续头部：text + 锚点/参考行 =
    num_text + n_cond_v + n_cond_a），sol 处理器据此算 sink_blocks/sink_q。
    必须包住 model(...) 调用；退出恢复原值（会话复用零残留）。"""
    global _SOL_SINK_ROWS
    previous = _SOL_SINK_ROWS
    _SOL_SINK_ROWS = None if prefix_rows is None else int(prefix_rows)
    try:
        yield
    finally:
        _SOL_SINK_ROWS = previous


def _require_sol_sink(seq_len):
    """处理器侧消费：没上下文 = 家族没挂 sol_sink = 显式拒，不静默跑无 sink（条件行
    会被稀疏化，文本遵循/锚点/音频保真无自证地受损）。"""
    if _SOL_SINK_ROWS is None:
        raise EngineError(
            "sol_sink_missing",
            "sol processor 未收到条件前缀行（家族须在 model(...) 调用外裹 "
            "sol_sink(num_text + n_cond_v + n_cond_a)）——显式拒，不静默无 sink 回退",
            details={"attn": "sol"})
    rows = int(_SOL_SINK_ROWS)
    if rows > int(seq_len):
        raise EngineError("sol_sink_missing",
                          f"sol sink 前缀行数 {rows} 超过序列长度 {seq_len}",
                          details={"attn": "sol", "prefix_rows": rows, "seq_len": int(seq_len)})
    return rows


# ---------- 引擎自有处理器：qkv/norm/rope 与 diffusers 原生逐行一致，只换注意力核 ----------

def _h3_qkv_norm(attn, hidden_states):
    """qkv 投影 + qk-norm + unflatten -> (B, T, H, D)，与原生 MiniMaxH3AttnProcessor 逐行一致。

    fused_projections 分支照原生保留兼容（引擎骨架当前是分离 to_q/to_k/to_v）。"""
    if getattr(attn, "fused_projections", False):
        query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
    else:
        query, key, value = (attn.to_q(hidden_states), attn.to_k(hidden_states),
                             attn.to_v(hidden_states))
    query = query.unflatten(-1, (attn.heads, -1))
    key = key.unflatten(-1, (attn.heads, -1))
    value = value.unflatten(-1, (attn.heads, -1))
    return attn.norm_q(query), attn.norm_k(key), value


def _h3_rope(query, key, rotary_emb):
    """旋转位置与原生处理器同源（diffusers 官方 `_apply_rotary_emb`，不逐式复刻）。"""
    if rotary_emb is None:
        return query, key
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
    return _apply_rotary_emb(query, *rotary_emb), _apply_rotary_emb(key, *rotary_emb)


def _h3_out(attn, out, query):
    out = out.flatten(2, 3).type_as(query)
    out = attn.to_out[0](out)
    return attn.to_out[1](out)


class MiniMaxHSolAttnProcessor:
    """原生处理器骨架 + comfy_kitchen sol_attn 核（sol 档）。

    契约（违约显式拒，不静默回退）：无 mask（H3 打包单文档）、无 context parallel、
    head_dim=128、bf16/fp16、条件前缀行须由家族逐发经 sol_sink 提供
    （sink_blocks/sink_q = 前缀块区间，条件行对全部查询保持精确 KV）。"""

    _attention_backend = None
    _parallel_config = None

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        if attention_mask is not None or self._parallel_config is not None:
            raise EngineError("attn_unsupported",
                              "sol attention requires unmasked attention without context parallelism")
        import torch
        import comfy_kitchen as ck
        query, key, value = _h3_qkv_norm(attn, hidden_states)
        query, key = _h3_rope(query, key, rotary_emb)
        if int(attn.head_dim) != 128 or query.dtype not in (torch.bfloat16, torch.float16):
            raise EngineError("attn_unsupported",
                              f"sol_attn 核契约：head_dim=128、bf16/fp16"
                              f"（实到 head_dim={attn.head_dim}、dtype={query.dtype}）",
                              details={"attn": "sol"})
        rows = _require_sol_sink(query.shape[1])
        sink_blocks, sink_q = sol_sink_blocks(rows, query.shape[1])
        out = ck.sol_attn(query, key, value, tau=SOL_TAU,
                          sink_blocks=sink_blocks, sink_q=sink_q)
        return _h3_out(attn, out, query)


class MiniMaxHInt8AttnProcessor:
    """原生处理器骨架 + comfy_kitchen int8_attention 核（sage 档 comfy_kitchen 路径）。

    核布局 BHSD（核口径），进出各转一次置；稠密无 sink；head_dim 128 走核原生 tile。
    qkv/norm/rope 与原生处理器逐行一致。"""

    _attention_backend = None
    _parallel_config = None

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        if attention_mask is not None or self._parallel_config is not None:
            raise EngineError("attn_unsupported",
                              "int8 attention requires unmasked attention without context parallelism")
        import comfy_kitchen as ck
        query, key, value = _h3_qkv_norm(attn, hidden_states)
        query, key = _h3_rope(query, key, rotary_emb)
        out = ck.int8_attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
        return _h3_out(attn, out.transpose(1, 2), query)


def _h3_rotary_table(rotary_emb, dtype):
    """diffusers 的 (cos, sin)[S, rot_dim] -> `rms_rope_split_half_` 的 freqs_cis。

    与 ComfyUI `rope_rotation_table` 同构：取每对的前半角，堆 [c,-s,s,c] 成
    [1, S, 1, rot_dim/2, 2, 2]。模型把 48 份角度复制成 96 的两半，故 `[:, :half]`
    就是逐对角度（数值校验：与 diffusers `norm+_apply_rotary_emb` 差 ≤ bf16 舍入）。
    """
    import torch
    cos, sin = rotary_emb
    half = cos.shape[-1] // 2
    c = cos[:, :half]
    s = sin[:, :half]
    table = torch.stack([c, -s, s, c], dim=-1).reshape(1, cos.shape[0], 1, half, 2, 2)
    return table.to(dtype)


class MiniMaxHFusedAttnProcessor:
    """原生处理器骨架 + comfy_kitchen `rms_rope_split_half_`（flex 档融合版）。

    把原生 `norm_q`/`norm_k` + 两次 `_apply_rotary_emb`（内部各 2 次 `cat`）替换成
    一次融合核（per-head RMSNorm + split-half RoPE），注意力核仍是同一 SDPA（走当前
    `attention_backend` 上下文，与原生 flex 完全同核）。数值与原处理器差 ≤ bf16 舍入。"""

    _attention_backend = None
    _parallel_config = None

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        import torch
        import comfy_kitchen as ck
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        if getattr(attn, "fused_projections", False):
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        if rotary_emb is not None and query.dtype in (torch.bfloat16, torch.float16):
            table = _h3_rotary_table(rotary_emb, query.dtype)
            # q_scale/k_scale 走 detach（Parameter 恒 requires_grad；核的 in-place 检查把
            # readonly 权重也纳入 requires_grad 判定——ComfyUI 用 cast_to 拿非梯度副本同理）。
            query, key = ck.rms_rope_split_half_(
                query, key, table, attn.norm_q.weight.detach(), attn.norm_k.weight.detach(),
                epsilon=float(attn.norm_q.eps), rot_dim=int(rotary_emb[0].shape[-1]))
        else:                                  # 无 rope / fp32：退回原生两步（同一数值路径）
            query, key = _h3_rope(attn.norm_q(query), attn.norm_k(key), rotary_emb)
        out = dispatch_attention_fn(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False,
            backend=self._attention_backend, parallel_config=self._parallel_config)
        return _h3_out(attn, out, query)


# ---------- 装载期施加（模型态改动；会话缓存键含 attn，不同档模型不互相复用） ----------

def _h3_attn_targets(model, kernel, device):
    """契约检查 + 目标块列表。显式拒：结构缺 / attn 面不符 / 核不可用 / head_dim 不符
    （sol 核固定 128）/ 计算设备不在 CUDA 上。

    设备口径 = **计算设备**（家族 load_assets 的 device 入参），不是参数驻留地：H3 的
    transformer_blocks 块级流式（主权重宿主常驻、forward pre-hook 逐块 `to("cuda")`、
    算完回搬），装载期参数 .device 恒为 cpu——拿驻留地当判据会把流式布局误判成
    "模型在 CPU 上"而拒掉本可在 GPU 上跑的核。"""
    blocks = list(getattr(model, "transformer_blocks", None) or [])
    if not blocks:
        raise EngineError("attn_unsupported",
                          f"{kernel} attention：模型没有 transformer_blocks（模型结构以 "
                          "diffusers MiniMaxH3Transformer3DModel 为准）")
    attn0 = blocks[0].attn
    for attr in ("to_q", "norm_q", "to_out", "heads", "head_dim"):
        if not hasattr(attn0, attr):
            raise EngineError("attn_unsupported",
                              f"{kernel} attention：transformer_blocks[0].attn 缺 {attr} 面"
                              "（模型结构以 diffusers MiniMaxH3Attention 为准）")
    if kernel == "sol" and int(attn0.head_dim) != 128:
        raise EngineError("attn_unsupported",
                          f"sol_attn 核 head_dim 固定 128，模型是 {attn0.head_dim}",
                          details={"attn": "sol", "head_dim": int(attn0.head_dim)})
    dev_type = getattr(device, "type", None) or str(device).split(":", 1)[0]
    if dev_type != "cuda":
        raise EngineError("attn_unsupported",
                          f"{kernel} 核要 CUDA（计算设备 {device}）",
                          details={"attn": kernel, "device": str(device)})
    ok, reason = sol_available() if kernel == "sol" else int8_attention_available()
    if not ok:
        raise EngineError("attn_unsupported", f"{kernel} attention 不可用：{reason}",
                          details={"attn": kernel, "reason": reason})
    return blocks


def apply_sol_attn(model, device):
    """装载期给 blocks[2:] 换引擎自有 sol 处理器（pi-H3 模型卡配方：前 2 块保持稠密原生）。

    标记 model._neolab_attn="sol"——家族据此逐发挂 sol_sink 条件前缀行；核/几何/设备
    契约违约显式拒（attn_unsupported），不静默回退。device = 家族的计算设备
    （块级流式下主权重在宿主，前向逐块上卡，核在 GPU 上跑）。"""
    blocks = _h3_attn_targets(model, "sol", device)
    for block in blocks[2:]:
        block.attn.set_processor(MiniMaxHSolAttnProcessor())
    model._neolab_attn = "sol"
    return model


def apply_int8_attn(model, device):
    """装载期 sage 档 comfy_kitchen 路径：全部 transformer_blocks + token_refiner.refiner_blocks
    换 int8 处理器。

    覆盖面与 pip 路径对齐（attention_backend 上下文影响模型内全部 dispatch 注意力）；
    标记 model._neolab_attn="sage-ck"。device = 家族的计算设备（口径同 apply_sol_attn）。"""
    blocks = _h3_attn_targets(model, "int8", device)
    refiner = getattr(model, "token_refiner", None)
    ref_blocks = list(getattr(refiner, "refiner_blocks", None) or [])
    for block in blocks + ref_blocks:
        block.attn.set_processor(MiniMaxHInt8AttnProcessor())
    model._neolab_attn = "sage-ck"
    return model


_FUSED_BLOCK_DONE = False


def _install_fused_block():
    """把 diffusers `MiniMaxH3TransformerBlock.forward` 换成融合版（进程内一次，幂等）。

    `rms_adaln` 把 norm+调制合成一次核（替代 norm + index_select + mul + add）；
    门控残差用 `addcmul`（替代 index_select + mul + add）。数值与原生同式（差在 bf16
    舍入），仅显式 `attn="flex_fused"` 档施加。"""
    global _FUSED_BLOCK_DONE
    if _FUSED_BLOCK_DONE:
        return
    import torch
    import comfy_kitchen as ck
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock

    def forward(self, hidden_states, temb, adaln_indices, rotary_emb, attention_mask=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(temb)
        idx = adaln_indices
        h = ck.rms_adaln(hidden_states, scale_msa.index_select(0, idx),
                         shift_msa.index_select(0, idx), eps=float(self.norm1.eps))
        attn_out = self.attn(h, rotary_emb, attention_mask)
        hidden_states = torch.addcmul(hidden_states, gate_msa.index_select(0, idx), attn_out)
        h = ck.rms_adaln(hidden_states, scale_mlp.index_select(0, idx),
                         shift_mlp.index_select(0, idx), eps=float(self.norm2.eps))
        ff_out = self.ff(h)
        hidden_states = torch.addcmul(hidden_states, gate_mlp.index_select(0, idx), ff_out)
        return hidden_states

    MiniMaxH3TransformerBlock.forward = forward
    _FUSED_BLOCK_DONE = True


def apply_fused_attn(model, device):
    """flex 档融合版（2026-12-12）：全部 transformer_blocks + token_refiner.refiner_blocks
    换 `MiniMaxHFusedAttnProcessor`——用 comfy_kitchen `rms_rope_split_half_` 把
    norm_q/norm_k + 两次 `_apply_rotary_emb`（含 4 次 `cat`）融合成一次核；注意力仍是
    同一 SDPA（当前 attention_backend 上下文）。标 `_neolab_attn="fused-flex"`。"""
    import comfy_kitchen as ck
    if not hasattr(ck, "rms_rope_split_half_"):
        raise EngineError("attn_unsupported",
                          "fused flex：comfy_kitchen 无 rms_rope_split_half_ 融合核")
    blocks = list(getattr(model, "transformer_blocks", None) or [])
    if not blocks:
        raise EngineError("attn_unsupported",
                          "fused flex：模型没有 transformer_blocks（结构以 diffusers "
                          "MiniMaxH3Transformer3DModel 为准）")
    attn0 = blocks[0].attn
    for attr in ("to_q", "norm_q", "norm_k", "to_out", "heads", "head_dim"):
        if not hasattr(attn0, attr):
            raise EngineError("attn_unsupported",
                              f"fused flex：transformer_blocks[0].attn 缺 {attr} 面")
    dev_type = getattr(device, "type", None) or str(device).split(":", 1)[0]
    if dev_type != "cuda":
        raise EngineError("attn_unsupported", f"fused flex 要 CUDA（计算设备 {device}）",
                          details={"attn": "fused", "device": str(device)})
    refiner = getattr(model, "token_refiner", None)
    ref_blocks = list(getattr(refiner, "refiner_blocks", None) or [])
    for block in blocks + ref_blocks:
        block.attn.set_processor(MiniMaxHFusedAttnProcessor())
    _install_fused_block()
    model._neolab_attn = "fused-flex"
    return model