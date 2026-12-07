"""MOSS-Image LoRA：签名 / 键表 / 配对 / 形状对账（header 侧）+ 注入刀（M10 第二、三刀）。

**识别与注入都在本文件**：第二刀把判据钉在 header 事实上，第三刀把注入刀落地 ——
`apply_moss_loras` / `release_moss_loras`（板子 = `:89 LORA_INJECT_READY`）：拆开形
`proj.{q,k,v}` 按源端段序行切进融合 `proj.qkv`，量化基座走前向旁路、bf16 基座 bake + 还原。
本文件每一行判据都从本机 7 发真 MOSS LoRA 的 header 里来（`scripts/spike/m10_probe_families.py`
第四节复现，不载权重、不要 GPU），注入数学的判据在 `tests/test_moss_lora.py`。

真机事实（本机 7 发，`loras/MOSS`）：
  · 前缀 = `diffusion_model.`（ComfyUI 档 6 发）与 `lora_unet_`（kohya 平铺档 1 发）；
  · 尾巴 = `layers.N.proj.{q,k,v,o,ffn_up_gate,ffn_down}`（点号形，拆开形 q/k/v 5 发）与
    `layers.N.proj.{qkv,o,ffn_up_gate,ffn_down}`（**融合形 2 发**：`moss_pussy_lora_v3.0_*`），
    kohya 档是 `lora_unet_layers_N_proj_q.{A,B,alpha}`（下划线平铺形，42 层 × 6 目标 = 756 键）；
  · rank = 1 / 16 / 18 / 32 / 288 全谱；**零 alpha 键**（ComfyUI 档 5 发全没有 → scale = 1.0，
    源端 `comfy/lora_mixdata.py:248` 口径，与本机 3 发 Q21 LoRA 同形）；kohya 档与
    `moss_pussy_lora_v3.0_8steps` 每目标带标量 `.alpha`（168 个）；
  · 形状 = A 行宽 3072（`proj.ffn_down` 是 8192）、B 行数 3072 / 9216 / 16384：与 DiT header 里
    `proj.q`(3072,3072)、`proj.qkv`(9216,3072)、`proj.ffn_up_gate`(16384,3072)、
    `proj.ffn_down`(3072,8192) 逐条吻合 → 宽度对账是硬判据，不是"看起来像"。

融合落点（**DiT 侧与 LoRA 侧都已取证**，注入刀照这一条落参）：
  DiT 存**融合**权重 `proj.qkv`（q/k/v 三段）与 `proj.ffn_up_gate`（up/gate 两段），
  真机 LoRA 多数训的是**拆开**的 `proj.q/k/v`。低秩对落进融合权重要知道段顺序，取证两条：
    · **源端映射表**（本机 `comfy/lora.py:359-369` 的 MOSSImage 分支）：融合 `proj.qkv`
      对 LoRA 侧的 `proj.{q,k,v}` 写成 `key_map[...] = (proj.qkv, (0, i*third, third))`，
      i = 0/1/2 依次给 q/k/v、`third = 融合权重行宽 // 3` —— 融合权重**按行切三段**、
      顺序就是 `q|k|v`（kohya 平铺形 `lora_unet_layers_N_proj_q` 同一条落点）；
      同一节里 MOSSImage **不给 `proj.ffn_up`/`proj.ffn_gate` 任何映射**（拆开形 FFN
      在源端落不进融合 `proj.ffn_up_gate`，是 "lora key not loaded" 的静默跳过档）
      -> 引擎对这两条形目标显式 `lora_target_unsupported`，不替源端猜段序；
    · **DiT 侧读法**（`parts/moss/dit.py` 的 `chunk(3)` / `chunk(2)`，参照
      `ldm_moss_image_model.py:144/:153-155`，由 `tests/test_moss_dit_forward.py` 与
      `tests/test_moss_ref_runner_parity.py` 逐位对账）：`proj.qkv` 的前三分之一就是喂给 q
      的那一段 —— 与源端行切是同一份事实。
  本机 7 发的落点全在取证覆盖里：融合形 2 发整块直落、拆开形 5 发走行切片；
  `proj.ffn_up`/`proj.ffn_gate` 本机零样本（引擎侧显式拒绝，见 `MOSS_LORA_REJECT_TARGETS`）。
"""
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from comfy_kitchen.tensor.base import (
    QuantizedTensor,  # 与 q21/h3 同一判据（量化域走旁路）
)
from safetensors.torch import load_file

from neolab.errors import EngineError
from neolab.parts.moss.keymap import (
    MOSS_FUSED_SEGMENTS,
    MOSS_LORA_TARGETS,
    MOSS_WIDTHS,
    moss_bare_key,
)
from neolab.quant.header import (
    is_sidecar,
    lora_dit_tails,
    lora_tail_marks,
    read_header,
    strip_model_prefix,
    strip_prefix_key,
)

# ---- 键表：DiT 侧可注入目标（裸键尾巴，`keymap.MOSS_LAYER_FACTS` 的 Linear 子集）----
# 目标表 / 融合段顺序 / 宽度都在 `parts/moss/keymap.py` 一份（DiT 整权重 header = 真值源），
# LoRA 侧只消费：这里只做"形状方向"的换算（MOSS_WIDTHS 是 (out, in)，对账要 (in, out)）。
# 段顺序取证 = 源端映射表 + DiT 侧读法互锁（出处见 `MOSS_LORA_SLICE_EVIDENCE`）：
# 融合 `proj.qkv` 按行切三段、顺序 q|k|v；源端对 MOSSImage **不映射** `proj.ffn_up/ffn_gate`
# -> 那一档在引擎侧显式拒绝（`MOSS_LORA_REJECT_TARGETS`），不替源端猜段序。
FUSED_SEGMENT_ORDER = "verified:comfy_lora_map_row_slice_qkv"
MOSS_LORA_SLICE_EVIDENCE = ("comfy/lora.py:359-369 (MOSSImage: proj.{q,k,v} -> "
                            "(proj.qkv, (0, i*third, third)))")
MOSS_LORA_REJECT_TARGETS = ("proj.ffn_up", "proj.ffn_gate")
STRENGTH_LIMIT = 2.0          # 源端 LoraLoader 的 strength 窗口 [-2, 2]（与 q21/krea2 同）
# DiT 侧段序 = 参照取证（`:144` 的 chunk(3) 与 `:153-155` 的 [hidden|gate]）；LoRA 侧的
# 落点段序 = 源端映射表（`MOSS_LORA_SLICE_EVIDENCE`）—— 注入刀用的是后者。
MOSS_FUSED_SEGMENT_ORDER_REF = {"proj.qkv": ("proj.q", "proj.k", "proj.v"),
                                "proj.ffn_up_gate": ("proj.ffn_up", "proj.ffn_gate")}
MOSS_FUSED_SEGMENT_ORDER_EVIDENCE = ("reference:ldm_moss_image_model.py:144/153-155 + "
                                     "comfy/lora.py:359-369")
MOSS_LORA_MERGE = {"proj.q": ("proj.qkv", FUSED_SEGMENT_ORDER, 0),
                   "proj.k": ("proj.qkv", FUSED_SEGMENT_ORDER, 1),
                   "proj.v": ("proj.qkv", FUSED_SEGMENT_ORDER, 2),
                   "proj.ffn_up": ("proj.ffn_up_gate", FUSED_SEGMENT_ORDER, 0),
                   "proj.ffn_gate": ("proj.ffn_up_gate", FUSED_SEGMENT_ORDER, 1)}
MOSS_LORA_FUSED = MOSS_FUSED_SEGMENTS
MOSS_LORA_WIDTH = {t: (MOSS_WIDTHS[t][1], MOSS_WIDTHS[t][0]) for t in MOSS_LORA_TARGETS}
# 装载侧的硬标记（与 `te.TE_LOADABLE` / `vae.VAE_LOADABLE` 同一条口径）：签名、配对、
# 宽度对账与**注入刀**（`apply_moss_loras`/`release_moss_loras`）全通 → True。
LORA_INJECT_READY = True

# ---- LoRA 家族签名（只识别"这发 LoRA 属于 MOSS"）----
MOSS_LORA_MARKS = tuple(f"proj.{t.split('.')[1]}" for t in MOSS_LORA_TARGETS) + \
    tuple(f"proj_{t.split('.')[1]}" for t in MOSS_LORA_TARGETS)   # 点号形 + kohya 平铺形
MOSS_LORA_PATHS = ("layers.", "lora_unet_layers_")
# 负标记 = 别族的层内键（M10 验收点：Z-Image 同为 `layers.N` 前缀、FFN 命名还和 MOSS 撞，
# 只靠 `layers.` 路径判族会把 Z-Image LoRA 判进 MOSS）
MOSS_LORA_FOREIGN_MARKS = ("attention.qkv", "attention.to_q", "attention.to_k", "attention.to_v",
                           "attention.to_out", "attention.to_out.N", "attention.out",
                           "feed_forward.w1", "feed_forward.w2", "feed_forward.w3",
                           "adaLN_modulation.N", "attention_normN", "ffn_normN",
                           "attn.to_gate", "ff.gate", "ff.up", "ff.down", "attn.wq", "attn.wk",
                           "attn.wv", "attn.wo", "attn.gate", "mlp.gate", "mlp.up", "mlp.down",
                           "img_mlp.gate_up", "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out",
                           "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
                           "attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2",
                           "self_attn.q", "cross_attn.q", "ffn.N")
MOSS_LORA_FOREIGN_PATHS = ("transformer_blocks", "double_blocks", "single_blocks", "refiner",
                           "context_refiner", "token_refiner", "txtfusion", "text_fusion",
                           "time_mod_proj", "blocks.")

_B_SUFFIXES = (".lora_B.weight", ".lora_B.default.weight", ".lora_up.weight",
               ".lora_up.default.weight", ".B", ".lokr_w2")
_A_SUFFIXES = (".lora_A.weight", ".lora_A.default.weight", ".lora_down.weight",
               ".lora_down.default.weight", ".A", ".lokr_w1")
_KOHYA_PREFIX = "lora_unet_"
_TARGET_ALT = "q|k|v|qkv|o|ffn_up|ffn_gate|ffn_up_gate|ffn_down"
_TAIL_RE = re.compile(rf"^layers\.(\d+|N)\.proj\.({_TARGET_ALT})$")
_KOHYA_RE = re.compile(rf"^lora_unet_layers_(\d+|N)_proj_({_TARGET_ALT})$")



def moss_lora_targets(layers):
    """基模可注入的权重键全集（header 校验与 manifest 用，裸键形）。"""
    return [f"layers.{i}.{t}.weight" for i in range(int(layers)) for t in MOSS_LORA_TARGETS]


def moss_lora_tail_ok(tail):
    """尾巴在不在 MOSS 的注入键表里（点号形与 kohya 平铺形都认；签名与配对共用判据）。"""
    return bool(_TAIL_RE.match(tail) or _KOHYA_RE.match(tail))


def moss_lora_param(tail):
    """尾巴 -> {param, target, layer, merge}；越表返回 None（这发不是 MOSS 的 LoRA）。

    层号段为折叠后的 `N`（尾段来自 lora_dit_tails）时 layer 给 None —— 签名够用，
    配对/切片必须拿真层号（真键形自带数字，不会走到这条分支）。
    """
    m = _TAIL_RE.match(tail) or _KOHYA_RE.match(tail)
    if m is None:
        return None
    sub = f"proj.{m.group(2)}"
    idx = m.group(1)
    layer = int(idx) if idx.isdigit() else None
    return {"param": f"layers.{idx}.{sub}.weight", "target": sub,
            "layer": layer, "merge": MOSS_LORA_MERGE.get(sub)}


def lora_signature(keys):
    """LoRA 键签名：这发 LoRA 是不是 MOSS 的（只读键名，不载权重、不要 GPU）。

    三条判据（与 q21/h3/krea2 同一条口径：尾巴先过 `quant.header.lora_dit_tails` 归一 =
    剥 repack 前缀 → 剥 LoRA 尾巴四档 + LoKr/LoCon/alpha → 数字段折 N → 去掉文本塔侧尾巴）：
      路 = 尾巴走在 `layers.N.` / `lora_unet_layers_N_` 两条层路径上；
      正 = 至少两条尾巴命中 `layers.N.proj.{q,k,v,qkv,o,ffn_*}`（单条野键不判族）；
      负 = 没有任何一条尾巴命中别族键（Z-Image 的 `attention.qkv`/`feed_forward.w1`/
          `adaLN_modulation.N`、Flux.1 的 `img_attn.qkv`、Krea2/Q21/H3 的层内键）。
    """
    tails = lora_dit_tails(keys)
    if not tails:
        return False
    marks = [lora_tail_marks(t) for t in tails]
    if any(m & set(MOSS_LORA_FOREIGN_MARKS) for m in marks):
        return False
    if any(p in t for t in tails for p in MOSS_LORA_FOREIGN_PATHS):
        return False
    return sum(1 for t in tails if moss_lora_tail_ok(t)) >= 2


def moss_lora_pairs(keys):
    """LoRA 键集合 -> {基模权重基键: 低秩对描述}（rank 与形状在取张量时校验，这里只看 header）。

    认五条尾巴档（源端 `LoRAAdapter.load` 的集合 + kohya 平铺档 + LoKr 档）：
      `diffusion_model.layers.0.proj.q.lora_A/B.weight`（diffusers 档，本机 4 发全是这条）、
      `...lora_A/B.default.weight`（qwen 默认档）、`...lora_down/up.weight`（ComfyUI 原生档）、
      `lora_unet_layers_0_proj_q.A/B`（kohya 平铺档，本机 1 发）、`...lokr_w1/w2`（LoKr 档）。
    alpha 键两条写法都认（`<base>.weight.alpha` 源端口径 与 `<base>.alpha` kohya 口径）；
    **没有 alpha 键 = scale 1.0**（源端 `calculate_weight:248`，本机 ComfyUI 档 4 发全没有）。
    """
    keys = [k for k in keys if k != "__metadata__" and not is_sidecar(k)]
    _, prefix = strip_model_prefix(keys)
    keyset = set(keys)
    out = {}
    for b_key in keys:
        suffix = next((s for s in _B_SUFFIXES if b_key.endswith(s)), None)
        if suffix is None:
            continue
        base = b_key[: -len(suffix)]
        a_key = next((base + s for s in _A_SUFFIXES if base + s in keyset), None)
        if a_key is None:
            continue
        # 逐键剥 repack 前缀（MOSS 的真发就是混前缀的：`diffusion_model.` + 裸键 + `lora_unet_`
        # 平铺形在同一条款里出现时，整副共用前缀的口径会把 `diffusion_model.` 留在尾巴上）
        tail = strip_prefix_key(moss_bare_key(base), prefix)
        info = moss_lora_param(tail) or {}
        alpha_key = next((c for c in (base + ".weight.alpha", base + ".alpha") if c in keyset), None)
        out[base] = {"A": a_key, "B": b_key, "alpha": alpha_key, "tail": tail, "prefix": prefix,
                     "form": ("kohya" if tail.startswith(_KOHYA_PREFIX) else
                              ("lokr" if "lokr" in b_key else
                               ("diffusers" if ".lora_" in b_key else "comfy"))),
                     "param": info.get("param"), "target": info.get("target"),
                     "layer": info.get("layer"), "merge": info.get("merge")}
    return out


def read_moss_lora_header(path, dit_header=None):
    """只读 header（不载权重、不要 GPU）：键表覆盖、rank 分布、alpha 档、宽度对账。

    宽度对账 = A 行宽 / B 行数与 `MOSS_LORA_WIDTH` 的实测宽度逐条比（本机 5 发全吻合）。
    `dit_header` 给了基模 DiT header 时再对一层"目标在不在基模里"（`dit_targets_present`）。
    与基模权重的最终对账在装载刀（`apply_moss_loras`，M10 第三刀，**未实现**）。
    """
    p = Path(path)
    if not p.is_file():
        raise EngineError("lora_not_found", f"LoRA 文件不存在：{p}")
    header = read_header(p)
    keys = list(header.keys())
    pairs = moss_lora_pairs(keys)
    ranks, targets, blocks, unmapped, width_mismatch = {}, Counter(), set(), [], []
    fused_targets, forms, alpha_keys, quant_sidecars = Counter(), Counter(), 0, 0
    for info in pairs.values():
        forms[info["form"]] += 1
        a_shape, b_shape = header[info["A"]]["shape"], header[info["B"]]["shape"]
        if len(a_shape) != 2 or len(b_shape) != 2 or int(a_shape[0]) != int(b_shape[1]):
            unmapped.append({"tail": info["tail"], "reason": "lora_rank_mismatch",
                             "A": list(a_shape), "B": list(b_shape)})
            continue
        if info["param"] is None:
            unmapped.append({"tail": info["tail"], "reason": "lora_target_unsupported"})
            continue
        rank = int(a_shape[0])
        ranks[str(rank)] = ranks.get(str(rank), 0) + 1
        targets[info["target"]] += 1
        blocks.add(info["layer"])
        alpha_keys += 1 if info["alpha"] else 0
        if info["merge"]:
            fused_targets[info["merge"][0]] += 1
        exp_in, exp_out = MOSS_LORA_WIDTH[info["target"]]
        if int(a_shape[-1]) != exp_in or int(b_shape[0]) != exp_out:
            width_mismatch.append({"tail": info["tail"], "A": list(a_shape), "B": list(b_shape),
                                   "expected": [exp_in, exp_out]})
    quant_sidecars = sum(1 for k in keys if k != "__metadata__" and is_sidecar(k))
    _, prefix = strip_model_prefix([k for k in keys if k != "__metadata__"])
    report = {"file": str(p), "bytes": int(p.stat().st_size), "keys": len(keys),
              "pairs": len(pairs), "mapped": len(pairs) - len(unmapped), "unmapped": unmapped,
              "ranks": ranks, "alpha_keys": alpha_keys, "targets": dict(targets),
              "layers": len(blocks), "layer_range": [min(blocks), max(blocks)] if blocks else [],
              "prefix": prefix, "forms": dict(forms), "fused_targets": dict(fused_targets),
              "fused_segment_order": FUSED_SEGMENT_ORDER, "width_mismatch": width_mismatch,
              "quant_sidecars": quant_sidecars, "signature": lora_signature(keys)}
    if dit_header is not None:
        dit_bases = {k.removesuffix(".weight") for k in dit_header}
        report["dit_targets_present"] = sum(1 for info in pairs.values()
                                            if info["param"] and
                                            info["param"].removesuffix(".weight") in dit_bases)
    return report



# ==== 注入刀（M10 第三刀）：段切片落参 + bake / 前向旁路两条路径 ====
# 数学口径 = 源端两条：`comfy/lora.py:359-369`（MOSSImage 的融合段切片映射 = 行切三段 q|k|v）
# 与 `comfy/weight_adapter/lora.py`（`calculate_weight` 的 bake 式：ΔW 在 fp32 里算、
# scale = alpha/rank、**无 alpha 键 = 1.0**；`LoRAAdapter.h` 的旁路式：`out += (x@Aᵀ@Bᵀ)·scale`）。
# 引擎侧与 `parts/q21/lora.py` 同一条口径：量化基座（QuantizedTensor）走**前向旁路**
# （基座 int8 GEMM 逐位不变，低秩支路在激活侧相加），bf16 基座 **bake + 还原**。
# 生命周期硬口径：注入只准发生在 `apply_moss_loras`，卸钩只准发生在 `release_moss_loras`
# （`engine/pipeline.py` 的采样段 `finally` 卸钩，会话复用不跨请求残留）。


def moss_lora_segment(target):
    """LoRA 目标 -> (落点权重尾巴, 段序号, 段数)；段序出处见 `MOSS_LORA_SLICE_EVIDENCE`。

    融合形目标（`proj.qkv` / `proj.ffn_up_gate` / `proj.o` / `proj.ffn_down`）整块直落
    （段数 1）；拆开形 `proj.q/k/v` 落进融合 `proj.qkv` 的第 0/1/2 段 —— 就是源端
    `(proj.qkv, (0, i*third, third))` 的那一条行切。`proj.ffn_up`/`proj.ffn_gate` 在源端
    对 MOSSImage 无映射（静默跳过档）-> 显式拒绝，不替源端猜段序。
    """
    if target not in MOSS_WIDTHS:
        raise EngineError("lora_target_unsupported",
                          f"LoRA 目标 {target!r} 不在 MOSS DiT 的注入键表（{list(MOSS_LORA_TARGETS)}）")
    if target in MOSS_LORA_REJECT_TARGETS:
        raise EngineError("lora_target_unsupported",
                          f"LoRA 目标 {target!r} 落不进融合 proj.ffn_up_gate：ComfyUI 对 MOSSImage 只"
                          f"映射 proj.{{q,k,v}} -> proj.qkv 的行切三段（comfy/lora.py:359-369），"
                          f"拆开形 FFN 在源端是 'lora key not loaded' 的静默跳过档 —— "
                          f"引擎显式拒绝，不替源端猜段序（本机 7 发零样本）")
    merge = MOSS_LORA_MERGE.get(target)
    if merge is None:
        return target, 0, 1
    fused, _order, idx = merge
    segments = MOSS_FUSED_SEGMENTS[fused]
    seg = MOSS_WIDTHS[fused][0] // len(segments)
    if seg != MOSS_WIDTHS[target][0]:
        raise EngineError("lora_shape_mismatch",
                          f"{target} 段宽 {MOSS_WIDTHS[target][0]} 对不上融合 {fused} 的 "
                          f"{MOSS_WIDTHS[fused][0]} / {len(segments)} = {seg}")
    return fused, int(idx), len(segments)


def moss_lora_expand(target, layer, a, b, scale, source, form="lora"):
    """一条 LoRA 对 -> 注入条目（落点 = 融合权重键，段号与段数随行切片用）。

    这里只做**结构**对账（rank：A 行数 == B 列数）；与基座权重的宽度对账在
    `apply_moss_loras`（那里才有模型，段宽由基座行宽除出来，不写死 3072）。
    `form` = 写者档（`moss_lora_pairs` 的 `diffusers` / `kohya`）-> 进 `metrics.lora.forms`。
    """
    if layer is None:
        raise EngineError("lora_target_unsupported",
                          f"{source} 的 LoRA 目标 {target!r} 没有真层号（层号段必须是数字）")
    fused, idx, nseg = moss_lora_segment(target)
    rank = int(a.shape[0])
    if len(a.shape) != 2 or len(b.shape) != 2 or int(b.shape[1]) != rank:
        raise EngineError("lora_rank_mismatch",
                          f"{source} 的 layers.{layer}.{target} rank 不符：A={tuple(a.shape)} "
                          f"B={tuple(b.shape)}")
    return {"param": f"layers.{int(layer)}.{fused}.weight", "A": a, "B": b,
            "scale": float(scale), "source": source, "rank": rank, "target": target,
            "form": str(form),
            "layer": int(layer), "fused": "" if fused == target else fused,
            "segment_index": idx, "segments": nseg}


def load_moss_loras(loras, device="cpu", dtype=torch.bfloat16):
    """`[{"path","strength"}]` -> 注入表（读文件、按段展开，不碰模型）。

    scale = (alpha/rank 或 1.0) × strength：无 alpha 键恒 1.0（源端 `calculate_weight:248`，
    本机 ComfyUI 档 5 发全没有 alpha 键），kohya 发与 `moss_pussy_lora_v3.0_8steps` 每目标带
    `.alpha`（252 / 168 个）；strength 0 = 不注入（源端跳过），窗口 [-2, 2]（源端 LoraLoader）。
    签名不过 = 这发不是 MOSS 的 LoRA（Z-Image 同为 `layers.N` 前缀，靠负标记挡住，见模块头）。
    A/B 落到 device/dtype —— 旁路支路要和激活同 dtype 相乘，bake 侧在 fp32 里算 ΔW。
    """
    entries = []
    for item in loras:
        if not isinstance(item, dict):
            raise EngineError("lora_entry_invalid",
                              f"lora 条目必须是 {{path, strength}} 字典，收到 {type(item).__name__}")
        path = str(item.get("path", "")).strip()
        if not path:
            raise EngineError("lora_not_found", "lora 条目缺 path")
        strength = float(item.get("strength", 1.0))
        if abs(strength) > STRENGTH_LIMIT:
            raise EngineError("lora_strength_invalid",
                              f"strength={strength} 不在 [{-STRENGTH_LIMIT}, {STRENGTH_LIMIT}]")
        p = Path(path)
        if not p.is_file():
            raise EngineError("lora_not_found", f"LoRA 文件不存在：{p}")
        if strength == 0.0:
            continue
        sd = load_file(str(p))
        keys = [k for k in sd if k != "__metadata__" and not is_sidecar(k)]
        pairs = moss_lora_pairs(keys)
        if not pairs:
            raise EngineError("lora_key_unmapped",
                              f"{p.name} 没有可映射到 MOSS DiT 的 LoRA 键（需要 "
                              f"layers.N.proj.* 的 lora_A/lora_B 对，收到 {len(sd)} 键）")
        # 族判定在注册表侧（`lora_detect` = `lora_signature`）；装载侧按注入键表**逐条**执法
        # （与 `parts/q21/lora.py` 同一条口径）：别族尾巴（Z-Image 的 `attention.qkv` /
        # `feed_forward.w1`、Flux 的 `img_attn.qkv`…）对不到 MOSS 目标表 = `lora_target_unsupported`。
        for base, info in sorted(pairs.items()):
            target, layer = info["target"], info["layer"]
            if target is None:
                raise EngineError("lora_target_unsupported",
                                  f"{p.name} 的 {base!r} 尾巴不在 MOSS 的注入键表")
            a, b = sd[info["A"]], sd[info["B"]]
            alpha = float(sd[info["alpha"]].item()) if info["alpha"] else None
            rank = int(a.shape[0])
            scale = (alpha / rank * strength) if alpha is not None else strength
            entries.append(moss_lora_expand(target, layer, a, b, scale, p.name, info["form"]))
        del sd
    return [{"param": e["param"], "A": e["A"].to(device=device, dtype=dtype),
             "B": e["B"].to(device=device, dtype=dtype), "scale": float(e["scale"]),
             "source": e["source"], "rank": int(e["rank"]), "target": e["target"],
             "form": str(e.get("form", "lora")),
             "layer": int(e["layer"]), "fused": e["fused"],
             "segment_index": int(e["segment_index"]), "segments": int(e["segments"])}
            for e in entries]


def _resolve(model, param):
    """权重键 -> module（骨架的 `proj` 是 ModuleDict，参数路径就是权重键名，零改名）。"""
    try:
        return model.get_submodule(param[: -len(".weight")])
    except AttributeError:
        return None



def attach_bypass(mod, entry):
    """前向旁路钩子：`out += (F.linear(F.linear(x, A), B) · scale).to(out.dtype)`。

    段目标（拆开形 q/k/v）只加在融合输出的对应段上（沿最后一维 `index_add`，与 DiT 的
    `chunk(3, dim=-1)` 读法同一份段序）；整块目标（融合形 qkv / o / ffn_*）直接相加。
    基座权重（QuantizedTensor）不动 —— int8 GEMM 逐位不变，低秩支路在激活侧相加
    （源端 `LoRAAdapter.h` + `BypassForwardHook` 的 Linear 分支逐式同：down -> up -> *scale）。
    """
    a, b, scale = entry["A"], entry["B"], float(entry["scale"])
    off, size = _slice_rows(entry, int(mod.weight.shape[0]))

    def hook(module, inputs, output):
        x = inputs[0]
        term = (F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype)) * scale).to(output.dtype)
        if size == int(output.shape[-1]):
            return output + term
        idx = torch.arange(off, off + size, device=output.device)
        return output.index_add(-1, idx, term)

    return (mod, mod.register_forward_hook(hook))


def apply_moss_loras(model, entries):
    """注入表挂到 DiT：普通权重 bake（行切片加进融合权重），量化权重走前向旁路。

    返回 {"stats":{…},"hooks":[…],"restores":[…]}，`release_moss_loras` 还原。
    同一条融合权重上的多段 / 多发 LoRA：bake 侧把每段 ΔW 加进各自的行切片、一次落参
    （源端多 LoRA 串成一条 patch 链同效），旁路侧逐条挂钩（相加天然满足）。
    基座权重形状对不上（段宽 / 输入宽）= 显式 `lora_shape_mismatch`；
    骨架里没有的落点（层号越界）进 `unmapped` 明账，不静默丢。
    """
    baked, bypass, unmapped, modes, rows = [], [], [], {}, {}
    hooks, restores = [], []
    by_param = {}
    for e in entries:
        by_param.setdefault(e["param"], []).append(e)
    for param, group in sorted(by_param.items()):
        mod = _resolve(model, param)
        if mod is None or getattr(mod, "weight", None) is None:
            unmapped.extend({"param": param, "source": e["source"], "target": e["target"]}
                            for e in group)
            continue
        w = mod.weight
        for e in group:
            off, size = _slice_rows(e, int(w.shape[0]))
            rows[id(e)] = [off, size]
            if int(e["B"].shape[0]) != size or int(e["A"].shape[1]) != int(w.shape[1]):
                raise EngineError("lora_shape_mismatch",
                                  f"{e['source']} 注入 {param}（段 {e['segment_index']}/"
                                  f"{e['segments']}，行切片 [{off}, {off + size})）："
                                  f"B={tuple(e['B'].shape)} A={tuple(e['A'].shape)} "
                                  f"与基座权重 {tuple(w.shape)} 不符")
        if isinstance(w, QuantizedTensor):
            for e in group:
                hooks.append(attach_bypass(mod, e))
                modes[id(e)] = "bypass"
                bypass.append({"param": param, "source": e["source"], "target": e["target"],
                               "rank": e["rank"], "scale": e["scale"],
                               "row": rows[id(e)], "mode": "bypass"})
            continue
        delta = torch.zeros(w.shape, dtype=torch.float32, device=w.device)
        for e in group:
            off, size = rows[id(e)]
            delta[off:off + size] += e["scale"] * (e["B"].to(torch.float32) @ e["A"].to(torch.float32))
        restores.append((mod, w.detach().clone()))
        with torch.no_grad():
            w.data = w.detach() + delta.to(w.dtype)
        for e in group:
            modes[id(e)] = "bake"
            baked.append({"param": param, "source": e["source"], "target": e["target"],
                          "rank": e["rank"], "scale": e["scale"], "row": rows[id(e)],
                          "mode": "bake"})
    stats = {"targets": len(baked) + len(bypass), "baked": len(baked), "bypass": len(bypass),
             "segmented": sum(1 for e in entries if e["fused"]),
             "forms": dict(Counter(str(e.get("form", "lora")) for e in entries)),
             "sources": sorted({e["source"] for e in entries}), "unmapped": unmapped,
             "entries": [{"param": e["param"], "source": e["source"], "target": e["target"],
                          "form": str(e.get("form", "lora")),
                          "rank": e["rank"], "scale": round(e["scale"], 6), "fused": e["fused"],
                          "row": rows.get(id(e)), "mode": modes.get(id(e), "unmapped")}
                         for e in entries]}
    return {"stats": stats, "hooks": hooks, "restores": restores}


def release_moss_loras(model, state):
    """卸旁路钩子 + 还原 baked 权重：下一发请求回到基座权重（会话复用不残留）。"""
    for mod, handle in state.get("hooks", []):
        handle.remove()
    for mod, orig in state.get("restores", []):
        mod.weight.data = orig
    return {"hooks": len(state.get("hooks", [])), "restores": len(state.get("restores", []))}

def _slice_rows(entry, out_width):
    """注入条目 -> (行偏移, 行数)：段宽由**基座权重行宽**除出来（不写死 3072/8192）。"""
    seg = int(out_width) // int(entry["segments"])
    return int(entry["segment_index"]) * seg, seg

