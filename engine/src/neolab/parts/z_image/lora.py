"""Z-Image 的 LoRA 键签名与配对（header-only：不载权重、不要 GPU）。

本机事实来源 = `reports/spike/zimage_facts.txt`（探针 `scripts/spike/zimage_facts.py`：
139 发 `F:\\models\\loras\\zimage` 的键表/尾巴/rank/宽度 + 60 发非 zimage 目录的负例根键）：

    写者档     `diffusion_model.` 124 发 / 裸键 15 发 / kohya 平铺 `lora_unet_layers_0_attention_to_q`
    低秩对     `layers.0.attention.to_q.lora_A.weight` (rank, in) + `.lora_B.weight` (out, rank)
    尾巴集     layers.N.attention.{to_q,to_k,to_v,to_out.0,out,qkv,q_norm,k_norm}
               layers.N.feed_forward.{w1,w2,w3} + layers.N.adaLN_modulation.0
               noise_refiner.N.* / context_refiner.N.*（context_refiner 的 adaLN 不在基模里）
               x_embedder / cap_embedder.N / t_embedder.mlp.N / final_layer.linear（块外 4 条）
    alpha 键   19/139 发带（`<基模键>.weight.alpha`；**没有 alpha 键 = scale 1.0**，源端
               `comfy/lora.py:248` 与 q21/krea2/moss 同一条口径）

目标表 / 融合段序 / 宽度 / 改名在 `parts/z_image/keymap.py` 一份（这里是 LoRA 侧的消费方）。
块外两条尾巴（`cap_embedder.N`、`t_embedder.mlp.N`）折叠后**分不开档**（`cap_embedder.1` 与
`t_embedder.mlp.0/2` 都折成 `.N`）：`zimage_lora_param` 只判"族内合法"，具体落点由
`zimage_lora_global_target` 按 A/B 宽度定档（in=2560 -> cap_embedder.1，(256->1024) -> mlp.0，
(1024->256) -> mlp.2）。

M-Z1 只交付检测 API（签名 + 配对 + header 对账）；M-Z2 交付注入刀
（`load_zimage_loras` / `apply_zimage_loras` / `release_zimage_loras`）：
`LORA_INJECT_READY=True`，落点段序 / bake / 前向旁路 / 卸钩还原的口径在本节末。
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from comfy_kitchen.tensor.base import (
    QuantizedTensor,  # 与 MOSS/q21/h3 同一判据（量化域走前向旁路）
)
from safetensors.torch import load_file

from neolab.errors import EngineError
from neolab.parts.z_image.keymap import (
    ZIMAGE_FUSED_SEGMENTS,
    ZIMAGE_LORA_GLOBAL_TARGETS,
    ZIMAGE_LORA_LAYER_TARGETS,
    ZIMAGE_LORA_MERGE,
    ZIMAGE_LORA_RENAME,
    ZIMAGE_WIDTHS,
)
from neolab.quant.header import (
    MODEL_PREFIXES,
    is_sidecar,
    lora_dit_tails,
    lora_tail_marks,
    read_header,
    strip_model_prefix,
    strip_prefix_key,
)

# 段序取证 = `comfy/utils.py:z_image_to_diffusers`（`to_q/to_k/to_v -> (qkv, (0, i*hidden, hidden))`
# = 行切三段、顺序 q|k|v）与 DiT 侧读法 `comfy/ldm/lumina/model.py:145-153`（`torch.split` 三段）互锁
FUSED_SEGMENT_ORDER = "verified:comfy_lora_map_row_slice_qkv"
ZIMAGE_LORA_FUSED = ZIMAGE_FUSED_SEGMENTS
ZIMAGE_LORA_WIDTH = {t: (w[1], w[0]) for t, w in ZIMAGE_WIDTHS.items()}      # (out,in) -> (in,out)
ZIMAGE_LORA_TARGETS = tuple(ZIMAGE_WIDTHS)
# 装载侧硬标记：签名 + 配对 + 宽度对账 + 注入刀全通才 True（M-Z2 注入刀已落地）
LORA_INJECT_READY = True
STRENGTH_LIMIT = 2.0            # 源端 LoraLoader 的 strength 窗口 [-2, 2]（与 q21/krea2/moss 同）

# ---- 家族签名（只识别"这发 LoRA 属于 Z-Image"，不做注入）----
# 正标记必须落在**层路径**里：`attention.*`/`feed_forward.*`/`adaLN_modulation.*` 这套命名与
# Lumina2 同源（同一副骨架）—— Lumina2 的 LoRA 判进 Z-Image 不是 bug，骨架就是同一副。
# 真正要挡的是 MOSS（同为 `layers.N` 前缀，层内是 `proj.*`）、Q21/Krea2/H3（`transformer_blocks`
# /`blocks`/`double_blocks`）、Flux.1（`img_attn.*`）、WAN（`self_attn`/`ffn`）与 LLM
# （`model.layers.N.mlp.fc1`，fc1/fc2 是通用名）。
ZIMAGE_LORA_MARKS = ("attention.to_q", "attention.to_k", "attention.to_v", "attention.qkv",
                     "attention.out", "attention.to_out.N", "attention.to_out.0",
                     "attention.q_norm", "attention.k_norm",
                     "feed_forward.w1", "feed_forward.w2", "feed_forward.w3",
                     "adaLN_modulation.0", "adaLN_modulation.N",
                     "attention_to_q", "attention_to_k", "attention_to_v", "attention_qkv",
                     "attention_out", "attention_to_out_N", "attention_to_out_0",
                     "attention_q_norm", "attention_k_norm",
                     "feed_forward_w1", "feed_forward_w2", "feed_forward_w3",
                     "adaLN_modulation_0", "adaLN_modulation_N")
ZIMAGE_LORA_PATHS = ("layers.", "noise_refiner.", "context_refiner.",
                     "lora_unet_layers_", "lora_unet_noise_refiner_", "lora_unet_context_refiner_")
ZIMAGE_LORA_GLOBAL_TAILS = ("x_embedder", "cap_embedder.N", "t_embedder.mlp.N",
                            "final_layer.linear", "final_layer.adaLN_modulation.N")
# 真件里块外尾巴常写成**带索引**的形（`cap_embedder.1` / `t_embedder.mlp.2` /
# `final_layer.adaLN_modulation.1`）：`_fold_digits` 把数字段折成 `N` 后进同一张表，
# 落点由 `ZIMAGE_LORA_GLOBAL_BY_WIDTH` 按实测 (in, out) 定档（签名层没有形状）。
ZIMAGE_LORA_GLOBAL_BY_WIDTH = {"cap_embedder.N": {"cap_embedder.1": (2560, 3840)},
                               "t_embedder.mlp.N": {"t_embedder.mlp.0": (256, 1024),
                                                    "t_embedder.mlp.2": (1024, 256)},
                               "x_embedder": {"x_embedder": (64, 3840)},
                               "final_layer.linear": {"final_layer.linear": (3840, 64)},
                               "final_layer.adaLN_modulation.N":
                                   {"final_layer.adaLN_modulation.1": (256, 3840)}}
ZIMAGE_LORA_GLOBAL_KOHYA = {"lora_unet_x_embedder": "x_embedder",
                            "lora_unet_cap_embedder_N": "cap_embedder.N",
                            "lora_unet_t_embedder_mlp_N": "t_embedder.mlp.N",
                            "lora_unet_final_layer_linear": "final_layer.linear"}

ZIMAGE_LORA_FOREIGN_MARKS = ("proj.q", "proj.k", "proj.v", "proj.qkv", "proj.o",
                             "proj.ffn_up", "proj.ffn_gate", "proj.ffn_up_gate", "proj.ffn_down",
                             "proj_qkv", "proj_ffn_up_gate", "shared_block_modulation",
                             "shared_modulation", "img_mlp.gate_up", "img_mlp.gate_layer",
                             "img_mlp.proj", "img_mlp.out", "attn.to_q", "attn.to_k", "attn.to_v",
                             "attn.to_out.N", "attn.to_gate", "attn.to_add_out", "attn.add_q_proj",
                             "attn.add_k_proj", "attn.add_v_proj", "attn.qkv_proj", "attn.out_proj",
                             "attn.wq", "attn.wk", "attn.wv", "attn.wo", "attn.gate",
                             "mlp.gate", "mlp.up", "mlp.down", "mlp.fc1", "mlp.fc2",
                             "ff.gate", "ff.up", "ff.down", "net.N.proj", "txt_mod.N", "img_mod.N",
                             "tmlp.N", "tproj.N", "self_attn.q", "cross_attn.q", "ffn.N",
                             "img_attn.qkv", "txt_attn.qkv", "img_attn.proj", "attn.to_qkv_mlp_proj",
                             "attn_qkv_proj", "mlp_fc1", "mlp_fc2", "attn_to_q", "attn_to_out_N",
                             "img_mlp_gate_up", "to_add_out", "add_q_proj")
ZIMAGE_LORA_FOREIGN_PATHS = ("transformer_blocks", "single_transformer_blocks", "double_blocks",
                             "single_blocks", "txtfusion", "text_fusion", "token_refiner",
                             "time_mod_proj", "lora_te", "text_encoder", "model.layers",
                             "self_attn", "cross_attn", "img_attn", "txt_attn", "blocks.")

_B_SUFFIXES = (".lora_B.weight", ".lora_B.default.weight", ".lora_up.weight",
               ".lora_up.default.weight", ".B", ".lokr_w2")
_A_SUFFIXES = (".lora_A.weight", ".lora_A.default.weight", ".lora_down.weight",
               ".lora_down.default.weight", ".A", ".lokr_w1")
_KOHYA_PREFIX = "lora_unet_"

_TARGET_ALT = (r"attention\.(?:to_q|to_k|to_v|qkv|out|q_norm|k_norm|to_out\.(?:N|0))"
               r"|feed_forward\.(?:w1|w2|w3)|adaLN_modulation\.(?:N|0)")
_KOHYA_ALT = (r"attention_(?:to_q|to_k|to_v|qkv|out|q_norm|k_norm|to_out_N|to_out_0)"
              r"|feed_forward_(?:w1|w2|w3)|adaLN_modulation_(?:N|0)")
_TAIL_RE = re.compile(rf"^(layers|noise_refiner|context_refiner)\.(\d+|N)\.({_TARGET_ALT})$")
# kohya 平铺档在 `lora_dit_tails` 里是一整条下划线串（`lora_unet_layers_0_attention_to_q`）
_KOHYA_RE = re.compile(rf"^lora_unet_(layers|noise_refiner|context_refiner)_(\d+|N)"
                       rf"_({_KOHYA_ALT})$")
_KOHYA_TARGET = {"attention_to_q": "attention.to_q", "attention_to_k": "attention.to_k",
                 "attention_to_v": "attention.to_v", "attention_qkv": "attention.qkv",
                 "attention_out": "attention.out", "attention_q_norm": "attention.q_norm",
                 "attention_k_norm": "attention.k_norm", "attention_to_out_N": "attention.to_out.N",
                 "attention_to_out_0": "attention.to_out.0", "feed_forward_w1": "feed_forward.w1",
                 "feed_forward_w2": "feed_forward.w2", "feed_forward_w3": "feed_forward.w3",
                 "adaLN_modulation_N": "adaLN_modulation.N", "adaLN_modulation_0": "adaLN_modulation.0"}


def _bare(key):
    """单键剥已知 repack 前缀（`MODEL_PREFIXES` 同一张表，LoRA 侧逐键用）。"""
    return strip_prefix_key(key, next((p for p in MODEL_PREFIXES if key.startswith(p)), ""))


def zimage_lora_targets(layers, refiners=2):
    """基模可注入的权重键全集（header 校验与 manifest 用，裸键形）。

    层内 10 件 x（主干 + 两支 refiner）+ 块外 6 条：`context_refiner` 没有 adaLN 位
    （骨架 `modulation=False`）-> 它的 adaLN 目标不进表。层路径只吃层内表，
    块外键不带层号前缀（`x_embedder` / `final_layer.adaLN_modulation.1`）。
    """
    out = [f"layers.{i}.{t}.weight" for i in range(int(layers))
           for t in ZIMAGE_LORA_LAYER_TARGETS]
    for group in ("noise_refiner", "context_refiner"):
        for i in range(int(refiners)):
            for t in ZIMAGE_LORA_LAYER_TARGETS:
                if group == "context_refiner" and t.startswith("adaLN_modulation"):
                    continue
                out.append(f"{group}.{i}.{t}.weight")
    out += [f"{t}.weight" for t in ZIMAGE_LORA_GLOBAL_TARGETS]
    return out


def _fold_digits(tail):
    """数字段折成 `N`（`cap_embedder.1` -> `cap_embedder.N`，`final_layer.adaLN_modulation.1` -> `.N`）。

    块外尾巴在真件里常带索引写；签名表是折叠形一档，落点由宽度表按实测 (in, out) 定档。
    """
    return ".".join("N" if seg.isdigit() else seg for seg in str(tail).split("."))


def _tail_target(tail):
    """尾巴 -> (group, idx, target)；块外尾巴 group=None。越表返回 None。"""
    if (m := _TAIL_RE.match(tail)) is not None:
        group, idx, raw = m.group(1), m.group(2), m.group(3)
    elif (m := _KOHYA_RE.match(tail)) is not None:
        group, idx, raw = m.group(1), m.group(2), _KOHYA_TARGET[m.group(3)]
    elif tail in ZIMAGE_LORA_GLOBAL_TAILS:
        return None, None, tail
    elif _fold_digits(tail) in ZIMAGE_LORA_GLOBAL_TAILS:
        return None, None, _fold_digits(tail)
    elif tail in ZIMAGE_LORA_GLOBAL_KOHYA:
        return None, None, ZIMAGE_LORA_GLOBAL_KOHYA[tail]
    else:
        return None
    return group, idx, ZIMAGE_LORA_RENAME.get(raw, raw)


def zimage_lora_tail_ok(tail):
    """尾巴在不在 Z-Image 的注入键表里（签名与配对共用判据；`.N` 折叠形与 kohya 平铺形同判）。"""
    return _tail_target(tail) is not None


def zimage_lora_param(tail):
    """尾巴 -> {param, target, layer, merge}；越表返回 None（这发不是 Z-Image 的 LoRA）。

    块外的两条折叠尾巴（`cap_embedder.N` / `t_embedder.mlp.N`）param 给 None：落点由
    `zimage_lora_global_target` 按宽度定档（配对层有形状，签名层没有）。
    """
    got = _tail_target(tail)
    if got is None:
        return None
    group, idx, target = got
    merge = ZIMAGE_LORA_MERGE.get(target)
    if group is None:
        width = ZIMAGE_LORA_GLOBAL_BY_WIDTH.get(target, {}).get(target)
        return {"param": None if width is None else f"{target}.weight",
                "target": target, "layer": None, "merge": merge}
    layer = int(idx) if idx.isdigit() else None
    return {"param": f"{group}.{idx}.{target}.weight", "target": target,
            "layer": layer, "merge": merge}


def zimage_lora_global_target(tail, in_features, out_features):
    """块外尾巴 + 实测 (in, out) -> 具体落点键；宽度对不上返回 None（显式落 unmapped）。"""
    table = ZIMAGE_LORA_GLOBAL_BY_WIDTH.get(tail)
    if not table:
        return None
    for target, (exp_in, exp_out) in table.items():
        if (int(in_features), int(out_features)) == (exp_in, exp_out):
            return f"{target}.weight"
    return None


def lora_signature(keys):
    """LoRA 键签名：这发 LoRA 是不是 Z-Image 的（只读键名，不载权重、不要 GPU）。

    三条判据（与 q21/krea2/h3/moss 同一条口径，尾巴先过 `quant.header.lora_dit_tails` 归一 =
    剥 repack 前缀 -> 剥 LoRA 尾巴四档 + LoKr/LoCon/alpha -> 数字段折 N -> 去掉文本塔侧尾巴）：
      路 = 尾巴走在 `layers.` / `noise_refiner.` / `context_refiner.` 三条层路径
          （kohya 平铺档 `lora_unet_layers_N_...` 同判）或块外 4 条；
      正 = 至少两条尾巴命中本族键表（单条野键不判族）；
      负 = 没有任何一条尾巴命中别族键（MOSS 的 `proj.*`、Q21 的 `img_mlp.*`/`attn.to_q`、
          Krea2 的 `attn.wq`/`mlp.gate`、H3 的 `attn.qkv_proj`/`mlp.fc1`、Flux.1 的
          `img_attn.qkv`、WAN 的 `self_attn`、LLM 的 `model.layers`…）。
    """
    tails = lora_dit_tails(keys)
    if not tails:
        return False
    marks = [lora_tail_marks(t) for t in tails]
    if any(m & set(ZIMAGE_LORA_FOREIGN_MARKS) for m in marks):
        return False
    if any(p in t for t in tails for p in ZIMAGE_LORA_FOREIGN_PATHS):
        return False
    return sum(1 for t in tails if zimage_lora_tail_ok(t)) >= 2


def _pair_form(b_key, tail):
    """低秩对的写法档：kohya 平铺 / LoKr / diffusers 点号（`lora_A|B`）/ ComfyUI 原生（`lora_down|up`、`A|B`）。

    判据只看尾巴：`.lora_A/.lora_B` 是 diffusers 档，`.lora_down/.lora_up` 与裸 `.A/.B`
    是 ComfyUI 原生档 —— 两条都带 `.lora_` 子串时按具体尾巴分，否则 `lora_down/up` 会被
    记成 diffusers（forms 账就说谎了）。
    """
    if tail.startswith(_KOHYA_PREFIX):
        return "kohya"
    if "lokr" in b_key:
        return "lokr"
    if ".lora_A" in b_key or ".lora_B" in b_key:
        return "diffusers"
    return "comfy"


def zimage_lora_pairs(keys):
    """LoRA 键集合 -> {基模权重基键: 低秩对描述}（rank 与形状在取张量时校验，这里只看 header）。

    认五条尾巴档（源端 `LoRAAdapter.load` 的集合 + kohya 平铺档 + LoKr 档），与 MOSS 同源：
      `diffusion_model.layers.0.attention.to_q.lora_A/B.weight`（本机 124/139 发这一档）、
      `...lora_A/B.default.weight`（qwen 默认档）、`...lora_down/up.weight`（ComfyUI 原生档）、
      `lora_unet_layers_0_attention_to_q.A/B`（kohya 平铺档）、`...lokr_w1/w2`（LoKr 档）。
    alpha 两条写法都认（`<base>.weight.alpha` 源端口径 与 `<base>.alpha` kohya 口径）；
    **没有 alpha 键 = scale 1.0**（源端 `comfy/lora.py:248`，本机 120/139 发没有 alpha 键）。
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
        # 逐键剥 repack 前缀（本机 zimage 目录就是混前缀的：`diffusion_model.` 124 发 + 裸键 15 发）
        tail = strip_prefix_key(_bare(base), prefix)
        info = zimage_lora_param(tail) or {}
        alpha_key = next((c for c in (base + ".weight.alpha", base + ".alpha") if c in keyset), None)
        out[base] = {"A": a_key, "B": b_key, "alpha": alpha_key, "tail": tail, "prefix": prefix,
                     "form": _pair_form(b_key, tail),
                     "param": info.get("param"), "target": info.get("target"),
                     "layer": info.get("layer"), "merge": info.get("merge")}
    return out


def read_zimage_lora_header(path, dit_header=None):
    """只读 header（不载权重、不要 GPU）：键表覆盖、rank 分布、alpha 档、宽度对账。

    宽度对账 = A 的列宽 / B 的行数与 `ZIMAGE_LORA_WIDTH` 逐条比；块外的折叠尾巴
    （`cap_embedder.N` / `t_embedder.mlp.N`）在这里按实测 (in, out) 定档。`dit_header` 给了
    基模 DiT header 时再对一层"目标在不在基模里"。与基模权重的最终对账在注入刀
    （M-Z2 已落地：`apply_zimage_loras` 按基座行宽逐条执法）。
    """
    p = Path(path)
    if not p.is_file():
        raise EngineError("lora_not_found", f"LoRA 文件不存在：{p}")
    header = read_header(p)
    keys = list(header.keys())
    pairs = zimage_lora_pairs(keys)
    ranks, targets, blocks, unmapped, width_mismatch = {}, Counter(), set(), [], []
    fused_targets, forms, alpha_keys = Counter(), Counter(), 0
    for info in pairs.values():
        forms[info["form"]] += 1
        a_shape, b_shape = header[info["A"]]["shape"], header[info["B"]]["shape"]
        if len(a_shape) != 2 or len(b_shape) != 2 or int(a_shape[0]) != int(b_shape[1]):
            unmapped.append({"tail": info["tail"], "reason": "lora_rank_mismatch",
                             "A": list(a_shape), "B": list(b_shape)})
            continue
        in_features, out_features = int(a_shape[-1]), int(b_shape[0])
        target = info["target"]
        if target is None:
            unmapped.append({"tail": info["tail"], "reason": "lora_target_unsupported"})
            continue
        if target in ZIMAGE_LORA_GLOBAL_BY_WIDTH:
            info["param"] = zimage_lora_global_target(target, in_features, out_features)
            if info["param"] is None:
                unmapped.append({"tail": info["tail"], "reason": "lora_target_unsupported",
                                 "in": in_features, "out": out_features})
                continue
            target = info["param"].removesuffix(".weight")
            info["target"] = target
        if target not in ZIMAGE_LORA_WIDTH:
            # `.N` 折叠形（`attention.to_out.N` / `adaLN_modulation.N`）在签名层合法
            # （`lora_dit_tails` 把数字段折成 N），但没有实测宽度档 -> 落 unmapped 明账，
            # 绝不让宽度对账在这里 KeyError（真件里 adaLN 只有 `.0` 形，`.N` 是合成/改名件）。
            unmapped.append({"tail": info["tail"], "reason": "lora_target_unresolved",
                             "target": target})
            continue
        rank = int(a_shape[0])
        ranks[str(rank)] = ranks.get(str(rank), 0) + 1
        targets[target] += 1
        blocks.add(info["layer"])
        alpha_keys += 1 if info["alpha"] else 0
        if info["merge"]:
            fused_targets[info["merge"][0]] += 1
        exp_in, exp_out = ZIMAGE_LORA_WIDTH[target]
        if in_features != exp_in or out_features != exp_out:
            width_mismatch.append({"tail": info["tail"], "A": list(a_shape), "B": list(b_shape),
                                   "expected": [exp_in, exp_out]})
    sidecars = sum(1 for k in keys if k != "__metadata__" and is_sidecar(k))
    _, prefix = strip_model_prefix([k for k in keys if k != "__metadata__"])
    layers_seen = sorted({b for b in blocks if b is not None})
    report = {"file": str(p), "bytes": int(p.stat().st_size), "keys": len(keys),
              "pairs": len(pairs), "mapped": len(pairs) - len(unmapped), "unmapped": unmapped,
              "ranks": ranks, "alpha_keys": alpha_keys, "targets": dict(targets),
              "layers": len(layers_seen),
              "layer_range": [layers_seen[0], layers_seen[-1]] if layers_seen else [],
              "prefix": prefix, "forms": dict(forms), "fused_targets": dict(fused_targets),
              "fused_segment_order": FUSED_SEGMENT_ORDER, "width_mismatch": width_mismatch,
              "quant_sidecars": sidecars, "signature": lora_signature(keys),
              "inject_ready": LORA_INJECT_READY}
    if dit_header is not None:
        dit_bases = {k.removesuffix(".weight") for k in dit_header}
        report["dit_targets_present"] = sum(1 for info in pairs.values()
                                            if info["param"] and
                                            info["param"].removesuffix(".weight") in dit_bases)
    return report


# ================================================================== 注入刀（M-Z2）
#
# 口径与 MOSS 第三刀逐式同源（`parts/moss/lora.py`）：
#   · bake：`ΔW = scale · (B @ A)`（源端 `comfy/weight_adapter/lora.py:calculate_weight`；
#     零 alpha 键 -> `alpha = rank` -> scale = strength，`comfy/lora_mixdata.py:248`）；
#   · 旁路：基座权重是 QuantizedTensor（int8/fp8 码直挂）时不动基座 GEMM，低秩支路在激活侧
#     相加（源端 `LoRAAdapter.h` + `BypassForwardHook` 的 Linear 分支：down -> up -> *scale）；
#   · 段序：拆开形 `attention.to_q/to_k/to_v` 按行切三段落进融合 `attention.qkv` 的 0/1/2 段
#     （`ZIMAGE_LORA_MERGE`），与 DiT 侧读法 `JointAttention` 的 `split([qd, kd, kd], dim=-1)`
#     互锁 —— 段的行切片与输出的列切片是同一条顺序（`n_heads*hd == n_kv*hd == dim`）。
ZIMAGE_LORA_SLICE_EVIDENCE = (
    "comfy/utils.py:z_image_to_diffusers -> ('diffusion_model.layers.%d.attention.qkv', "
    "(0, i*hidden, hidden)) 行切三段 q|k|v；DiT 侧 comfy/ldm/lumina/model.py:145-153 的 "
    "torch.split(qkv, [n_heads*head_dim, n_kv*head_dim, n_kv*head_dim]) 是同一条段序")


def zimage_lora_segment(target):
    """目标 -> (融合落点, 段号, 段数)：拆开形 q/k/v 走行切三段，其余整块直落。

    段序出处见 `ZIMAGE_LORA_SLICE_EVIDENCE`；越表目标（q_norm / 别族尾巴）显式拒绝，不猜落点。
    """
    if target not in ZIMAGE_LORA_WIDTH:
        raise EngineError("lora_target_unsupported",
                          f"LoRA 目标 {target!r} 不在 Z-Image DiT 的注入键表（{len(ZIMAGE_LORA_TARGETS)} 条）")
    seg = ZIMAGE_LORA_MERGE.get(target)
    if seg is None:
        return target, 0, 1
    fused, idx = seg
    nseg = len(ZIMAGE_FUSED_SEGMENTS[fused])
    seg_w, fused_w = int(ZIMAGE_LORA_WIDTH[target][1]), int(ZIMAGE_LORA_WIDTH[fused][1])
    if fused_w % nseg or seg_w != fused_w // nseg:
        raise EngineError("lora_target_unsupported",
                          f"{target} 的段宽 {seg_w} 对不上融合 {fused} 的 {fused_w} / {nseg}")
    return fused, int(idx), nseg


def zimage_lora_entry(info, a, b, scale, source):
    """配对描述 + 低秩张量 -> 注入条目（落点键 / 段号 / 段数 / rank / scale 全明账）。

    落点三条路：块外折叠档（`to_k.N` 之类）按实测 `(A 列宽, B 行数)` 定档；拆开形 q/k/v
    把落点换成融合 `attention.qkv` 并带段号；`.N` 形没有宽度档的一律显式 `lora_target_unresolved`。
    """
    target, tail = info["target"], info["tail"]
    if target is None:
        raise EngineError("lora_target_unsupported",
                          f"{source} 的 {tail!r} 尾巴不在 Z-Image 的注入键表（不猜映射）")
    in_f, out_f = int(a.shape[-1]), int(b.shape[0])
    if target in ZIMAGE_LORA_GLOBAL_BY_WIDTH:
        param = zimage_lora_global_target(target, in_f, out_f)
        if param is None:
            raise EngineError("lora_target_unsupported",
                              f"{source} 的 {tail!r} 宽度 ({in_f},{out_f}) 对不上块外任何一条落点")
        target = param[: -len(".weight")]                  # 定档后的具体落点 = 整块目标（无段）
        fused, idx, nseg = target, 0, 1
    elif target not in ZIMAGE_LORA_WIDTH:
        raise EngineError("lora_target_unresolved",
                          f"{source} 的 {tail!r} 落点 {target!r} 没有实测宽度档"
                          f"（.N 折叠形只在签名层合法，装载要具体层号）")
    else:
        if info["param"] is None:
            raise EngineError("lora_target_unresolved", f"{source} 的 {tail!r} 落点键未解析")
        fused, idx, nseg = zimage_lora_segment(target)
        param = info["param"][: -len(f"{target}.weight")] + f"{fused}.weight"
    rank = int(a.shape[0])
    if len(a.shape) != 2 or len(b.shape) != 2 or int(b.shape[1]) != rank:
        raise EngineError("lora_rank_mismatch",
                          f"{source} 的 {tail} rank 不符：A={tuple(a.shape)} B={tuple(b.shape)}")
    return {"param": param, "A": a, "B": b, "scale": float(scale), "source": source,
            "rank": rank, "target": target, "form": str(info.get("form", "lora")),
            "layer": info["layer"], "fused": "" if fused == target else fused,
            "segment_index": idx, "segments": nseg}


def load_zimage_loras(loras, device="cpu", dtype=torch.bfloat16):
    """`[{"path": …, "strength": …}]` -> 注入表（读文件、按段展开，不碰模型）。

    alpha 口径：带 alpha 键 -> `scale = alpha / rank · strength`；零 alpha（本机 Z-Image 档常态）
    -> `alpha = rank` -> `scale = strength`。量化基座的低秩支路 dtype 必须与基座计算 dtype 同域，
    调用方传 `model.dtype`（旁路支路走 `F.linear`，bf16 域不混精度）。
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
            continue                                        # 源端 LoraLoader：strength 0 = 不注入
        sd = load_file(str(p))
        keys = [k for k in sd if k != "__metadata__" and not is_sidecar(k)]
        pairs = zimage_lora_pairs(keys)
        if not pairs:
            raise EngineError("lora_key_unmapped",
                              f"{p.name} 没有可映射到 Z-Image DiT 的 LoRA 键（需要 "
                              f"layers.N.attention.* / feed_forward.* 的低秩对，收到 {len(sd)} 键）")
        for base, info in sorted(pairs.items()):
            a, b = sd[info["A"]], sd[info["B"]]
            alpha = float(sd[info["alpha"]].item()) if info["alpha"] else None
            rank = int(a.shape[0])
            scale = (alpha / rank * strength) if alpha is not None else strength
            entries.append(zimage_lora_entry(info, a, b, scale, p.name))
        del sd
    return [{"param": e["param"], "A": e["A"].to(device=device, dtype=dtype),
             "B": e["B"].to(device=device, dtype=dtype), "scale": e["scale"],
             "source": e["source"], "rank": e["rank"], "target": e["target"],
             "form": e["form"], "layer": e["layer"], "fused": e["fused"],
             "segment_index": e["segment_index"], "segments": e["segments"]}
            for e in entries]



# ---------------------------------------------------------------- 注入与卸钩（落参）

def _resolve(model, param):
    """权重键 -> module：Z-Image 的注入目标全是 Linear，参数路径就是权重键名（零改名）。"""
    try:
        return model.get_submodule(param[: -len(".weight")])
    except AttributeError:
        return None


def _slice_rows(entry, out_width):
    """注入条目 -> (行偏移, 行数)：段宽由**基座权重行宽**除出来（不写死 3840/11520）。"""
    segs = int(entry["segments"])
    if int(out_width) % segs:
        raise EngineError("lora_shape_mismatch",
                          f"{entry['param']}（{entry['target']}）基座行宽 {out_width} 切不进 {segs} 段")
    seg = int(out_width) // segs
    return int(entry["segment_index"]) * seg, seg


def attach_bypass(mod, entry):
    """前向旁路钩子：`out += (F.linear(F.linear(x, A), B) · scale).to(out.dtype)`。

    段目标（拆开形 `attention.to_q/to_k/to_v`）只加在融合输出的对应段上（沿最后一维
    `index_add`，与 `JointAttention` 的 `split([qd, kd, kd], dim=-1)` 同一份段序）；
    整块目标（`attention.qkv` / `feed_forward.w1` / `adaLN_modulation.0` …）直接相加。
    基座权重（QuantizedTensor 的 int8/fp8 码）一字不动 —— 低秩支路在激活侧相加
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


def apply_zimage_loras(model, entries):
    """注入表挂到 DiT：bf16 基座 bake（行切片加进融合权重），量化基座走前向旁路。

    返回 `{"stats":{…},"hooks":[…],"restores":[…]}`（`pipeline.sampling` 取 `state["stats"]`
    进 `metrics.lora`，`release_zimage_loras` 凭 state 还原）。
    同一条融合权重上的多段 / 多发：bake 侧把每段 ΔW 加进各自的行切片、一次落参
    （源端多 LoRA 串成一条 patch 链同效），旁路侧逐条挂钩（相加天然满足）。
    基座宽度对不上（段宽 / 输入宽）= 显式 `lora_shape_mismatch`；骨架里没有的落点
    （层号越界 / 该层无此模块）进 `unmapped` 明账，不静默丢。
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
        if isinstance(w, QuantizedTensor):    # 码直挂基座：前向旁路，不碰码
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


def release_zimage_loras(model, state):
    """卸旁路钩子 + 还原 baked 权重：下一发请求回到基座权重（会话复用不残留）。"""
    state = state or {}
    for mod, handle in state.get("hooks", []):
        handle.remove()
    for mod, orig in state.get("restores", []):
        mod.weight.data = orig
    return {"hooks": len(state.get("hooks", [])), "restores": len(state.get("restores", []))}

