"""Qwen-Image 2.1 LoRA 注入件（M9）：键表、alpha 口径、bake 与 bypass 两条注入路径。

口径来源 = 源端 ComfyUI 的 LoRA 机制（`comfy/weight_adapter/lora.py` + `comfy/sd.py:145`）：
  scale = alpha / rank（文件带 `.alpha` 键时），**无 alpha 键 = 1.0**（`calculate_weight:248` 与
        `h:314` 同式；本机三个 Q21 LoRA 都没有 alpha 键，所以恒 1.0），再乘请求 strength。
  普通权重（nn.Parameter）：`W += (strength·scale · B@A).to(W.dtype)`，ΔW 在 fp32 里算
        （`calculate_weight:268-283`：mat1/mat2 先转 intermediate_dtype=fp32，ΔW 算完才回权重 dtype）。
  量化权重（QuantizedTensor）：基座权重不可加，走前向旁路
        `out += (F.linear(F.linear(x, A), B) · (scale·strength)).to(out.dtype)`
        （`LoRAAdapter.h` + `BypassForwardHook`：`bypass(f)(x) = f(x) + h(x)`；
        `sd.py:145 load_bypass_lora_for_models` 就是给量化权重用的那条路）。
基座是 int8 convrot 的 QuantizedTensor（`load_dit_image.load_q21_dit` 直挂），所以 2.1 的 LoRA
**默认走旁路**：基座 int8 GEMM 逐位不变，低秩支路在激活侧以 bf16 相加。bf16 权重才走 bake。

键表 = 2.1 DiT 的 state_dict 键（`transformer_blocks.N.{attn.to_q,to_k,to_v,to_out.0,
img_mlp.gate_up,img_mlp.out}.weight`），LoRA 文件带 `diffusion_model.` 前缀。
`img_mlp.gate_up` 是融合权重（2·hidden 行 = gate 段 + proj 段），基模里拆成 `gate_layer`/`proj`
两个 Linear（`load_dit_image.GATE_UP_TARGETS`）：注入时把 B 按行对半拆、A 共用
（与 H3 的 qkv 拆分同族，`parts/h3/lora.split_qkv_lora`）。
"""
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from neolab.errors import EngineError
from neolab.quant.header import lora_dit_tails, lora_tail_marks, read_header

from comfy_kitchen.tensor.base import QuantizedTensor   # 与 load_dit_image 同一判据（量化域直挂）


Q21_LORA_PREFIX = "diffusion_model."
# LoRA 尾巴 -> 基模权重尾巴（认 diffusers2 与 qwen 默认档两种后缀，源端 LoRAAdapter.load 同集合）
Q21_LORA_TARGETS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
                    "img_mlp.gate_up", "img_mlp.out")
GATE_UP_FUSED = "img_mlp.gate_up"
GATE_UP_TARGETS = ("img_mlp.gate_layer", "img_mlp.proj")   # 融合 B 的行序 = 这两段

# ---- LoRA 家族签名（只识别"这发 LoRA 是哪族的"，不做注入）----
# 正标记 = 2.1 独有的 MLP 命名：融合 `img_mlp.gate_up` 与拆开的 `gate_layer`/`proj`
# （本机 18 发 2.1 LoRA 实测：11 发融合形、7 发拆开形，两支都在）。
# 负标记 = 别的家族的同形键：Qwen-Image 1.x（2511/2512）的键形同为 `transformer_blocks`，
# 只靠 `diffusion_model.` 前缀判家族会把它们判成 2.1（旧 header 口径实测 mapped 840/840）。
Q21_LORA_MLP_MARKS = ("img_mlp.gate_up", "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out")
Q21_LORA_FOREIGN_MARKS = (
    "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_add_out",   # 1.x 双流
    "txt_mod.N", "img_mod.N", "net.N.proj",                                       # 1.x 调制/MLP
    "attn.to_gate", "ff.gate", "ff.up", "ff.down",                                # Krea2
    "attn.wq", "attn.wk", "attn.wv", "attn.wo", "attn.gate", "mlp.gate", "mlp.up", "mlp.down",
    "attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2",                      # MiniMax H3
    "attention.to_q", "attention.qkv", "feed_forward.w1", "adaLN_modulation.N",  # Z-Image
    "self_attn.q", "cross_attn.q", "ffn.N",                                      # WAN
    "img_attn.qkv", "txt_attn.qkv", "img_attn.proj")                             # Flux 系
Q21_LORA_FOREIGN_PATHS = ("txtfusion", "text_fusion", "lora_unet", "lora_te", "double_blocks",
                          "context_refiner", "single_blocks", "token_refiner", "time_mod_proj")
LORA_B_SUFFIXES = (".lora_B.weight", ".lora_B.default.weight", ".lora_up.weight")
STRENGTH_LIMIT = 2.0        # 源端 LoraLoader 的 strength 窗口 [-2, 2]


def q21_lora_targets(layers):
    """基模可注入的权重键全集（header 校验与 manifest 用）。"""
    return [f"transformer_blocks.{i}.{t}.weight" for i in range(int(layers))
            for t in Q21_LORA_TARGETS]


def _strip_prefix(key):
    return key[len(Q21_LORA_PREFIX):] if key.startswith(Q21_LORA_PREFIX) else key


def lora_pairs(keys):
    """键集合 -> {基模权重键: (A 键, B 键, alpha 键|None)}；rank 与形状在取张量时校验。

    认三种后缀（源端 `LoRAAdapter.load` 的同一集合里 Q21 用得上的三条）：
      `diffusion_model.<tail>.lora_B.weight`（diffusers2，本机三个 LoRA 都是这条）、
      `diffusion_model.<tail>.lora_B.default.weight`（qwen 默认档）、
      `diffusion_model.<tail>.lora_up.weight`（ComfyUI 原生 / LoCon）。
    alpha 键 = `<base>.weight.alpha`（源端 `lora.py:45 alpha_name = "{}.alpha".format(x)`，
    x 就是带 `.weight` 的基模键）；**没有 alpha 键时 scale = 1.0**（`calculate_weight:248`）。
    """
    keyset = set(keys)
    pairs = {}
    for b_key in keys:
        suffix = next((s for s in LORA_B_SUFFIXES if b_key.endswith(s)), None)
        if suffix is None:
            continue
        base = b_key[: -len(suffix)]                      # diffusion_model.<tail>（不含 .weight）
        a_key = next((c for c in (f"{base}.lora_A.weight", f"{base}.lora_A.default.weight",
                                  f"{base}.lora_down.weight", f"{base}.lora_down.default.weight")
                      if c in keyset), None)
        if a_key is None:
            continue
        alpha_key = f"{base}.weight.alpha"
        pairs[_strip_prefix(base) + ".weight"] = (a_key, b_key,
                                                  alpha_key if alpha_key in keyset else None)
    return pairs


def _target_tail(tail):
    """`transformer_blocks.0.attn.to_q.weight` -> (块号, 尾巴)；越表目标显式失败。"""
    parts = tail[: -len(".weight")].split(".") if tail.endswith(".weight") else tail.split(".")
    if len(parts) < 3 or parts[0] != "transformer_blocks" or not parts[1].isdigit():
        raise EngineError("lora_target_unsupported",
                          f"LoRA 目标 {tail!r} 不在 2.1 DiT 的键表（前缀 {Q21_LORA_PREFIX}、"
                          f"尾巴 {list(Q21_LORA_TARGETS)}）")
    sub = ".".join(parts[2:])
    if sub not in Q21_LORA_TARGETS:
        # 尾巴越表 = 这发不是 2.1 的 LoRA（1.x 双流、Krea2、H3 的键都落在这里）。
        # header 探针过去只看前缀与块号，双流 LoRA 会报 mapped == pairs 的假阳性。
        raise EngineError("lora_target_unsupported",
                          f"LoRA 目标 {tail!r} 的尾巴 {sub!r} 不在 2.1 DiT 的键表 "
                          f"（前缀 {Q21_LORA_PREFIX}、尾巴 {list(Q21_LORA_TARGETS)}）")
    return int(parts[1]), sub


def lora_tail_ok(tail):
    """尾巴在不在 2.1 的注入键表里（`_target_tail` 的无异常版：header 探针与签名共用判据）。"""
    try:
        _target_tail(tail)
        return True
    except EngineError:
        return False


def lora_signature(keys):
    """LoRA 键签名：这发 LoRA 是不是 2.1 家族的（只读键名，不载权重、不要 GPU）。

    判据两条，缺一不可：
      正 = 至少一条尾巴命中 2.1 独有的 MLP 命名（`img_mlp.gate_up` 融合形 / `gate_layer`+`proj`
          拆开形）—— Krea2 的 repack 也有 `transformer_blocks.N.attn.to_q`，只看 attn 尾巴会撞；
      负 = 没有任何一条尾巴命中别族的键（1.x 的 `attn.add_*`/`to_add_out`/`net.N.proj`、
          Krea2 的 `attn.to_gate`/`ff.*`、H3 的 `attn.qkv_proj`/`mlp.fc1`…）。
    尾巴先经 `quant/header.lora_dit_tails` 归一（剥 repack 前缀、剥 LoRA 尾巴、数字段折 N、
    去掉文本塔侧附属尾巴），所以 `diffusion_model.` / `model.diffusion_model.` / `transformer.`
    三种写者同判，kohya 顺带训的 TE 侧键不参与判族。
    """
    tails = lora_dit_tails(keys)
    if not tails:
        return False
    marks = [lora_tail_marks(t) for t in tails]
    if any(m & set(Q21_LORA_FOREIGN_MARKS) for m in marks):
        return False
    if any(p in t for t in tails for p in Q21_LORA_FOREIGN_PATHS):
        return False
    return bool(marks) and any(m & set(Q21_LORA_MLP_MARKS) for m in marks)


def _expand(tail, a, b, scale, source):
    """一条 LoRA 对 -> 注入条目；gate_up 的融合 B 按行对半拆给 gate_layer/proj（A 共用）。"""
    block, sub = _target_tail(tail)
    rank = int(a.shape[0])
    if int(b.shape[1]) != rank:
        raise EngineError("lora_rank_mismatch",
                          f"{source} 的 {tail} rank 不符：A={tuple(a.shape)} B={tuple(b.shape)}")
    if sub == GATE_UP_FUSED:
        rows = int(b.shape[0])
        if rows % 2:
            raise EngineError("lora_shape_mismatch",
                              f"{source} 的 {tail} B 行数 {rows} 是奇数，拆不出 gate/proj 两半")
        half = rows // 2
        return [{"param": f"transformer_blocks.{block}.{GATE_UP_TARGETS[i]}.weight",
                 "A": a, "B": b[i * half:(i + 1) * half], "scale": scale,
                 "source": source, "rank": rank, "fused": GATE_UP_FUSED}
                for i in range(len(GATE_UP_TARGETS))]
    if sub not in Q21_LORA_TARGETS:
        raise EngineError("lora_target_unsupported",
                          f"{source} 的 {tail} 目标 {sub!r} 不在 2.1 DiT 的键表 "
                          f"{list(Q21_LORA_TARGETS)}")
    return [{"param": f"transformer_blocks.{block}.{sub}.weight", "A": a, "B": b,
             "scale": scale, "source": source, "rank": rank, "fused": ""}]


def read_q21_lora_header(path):
    """只读 header（不载权重、不要 GPU）：键表覆盖、rank 分布、alpha 键、gate_up 融合形状。

    选 LoRA 时就能判的静态判据；与基座权重的形状对账在 `apply_q21_loras`（那里才有模型）。
    `mapped` 是**真 2.1 兼容数**：尾巴不在键表里的对（双流 1.x、别族键）记进 `unmapped`，
    不再算 mapped —— 旧口径只看前缀与块号，本机 2511 LoRA 曾报 mapped 840/840 的假阳性。
    """
    p = Path(path)
    if not p.is_file():
        raise EngineError("lora_not_found", f"LoRA 文件不存在：{p}")
    header = read_header(p)
    pairs = lora_pairs(list(header.keys()))
    ranks, fused, alpha_keys, unmapped, blocks = {}, set(), [], [], set()
    for tail, (a_key, b_key, alpha_key) in pairs.items():
        try:
            block, sub = _target_tail(tail)
        except EngineError as exc:
            unmapped.append({"tail": tail, "reason": exc.code})
            continue
        blocks.add(block)
        a_shape, b_shape = header[a_key]["shape"], header[b_key]["shape"]
        if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[0] != b_shape[1]:
            unmapped.append({"tail": tail, "reason": "lora_rank_mismatch"})
            continue
        ranks[str(a_shape[0])] = ranks.get(str(a_shape[0]), 0) + 1
        if sub == GATE_UP_FUSED:
            fused.add(f"transformer_blocks.{block}.{GATE_UP_FUSED}")
        if alpha_key:
            alpha_keys.append(tail)
    return {"file": str(p), "bytes": int(p.stat().st_size), "keys": len(header),
            "pairs": len(pairs), "mapped": len(pairs) - len(unmapped), "unmapped": unmapped,
            "ranks": ranks, "alpha_keys": len(alpha_keys), "fused_gate_up": len(fused),
            "blocks": len(blocks), "block_range": [min(blocks), max(blocks)] if blocks else [],
            "prefix_ok": any(k.startswith(Q21_LORA_PREFIX) for k in header)}


def load_q21_loras(loras, device="cpu", dtype=torch.bfloat16):
    """`[{"path","strength"}]` -> 注入表 `[{param, A, B, scale, source, rank, fused}]`。

    scale = (alpha/rank 或 1.0) × strength；strength=0 的条目跳过（源端 strength 0 = 不注入）。
    A/B 落到 device/dtype —— 旁路支路要和 bf16 激活同 dtype 相乘。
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
        pairs = lora_pairs(list(sd.keys()))
        if not pairs:
            raise EngineError("lora_key_unmapped",
                              f"{p.name} 没有可映射到 2.1 DiT 的 LoRA 键"
                              f"（需要 {Q21_LORA_PREFIX}*.lora_A/lora_B，收到 {len(sd)} 键）")
        for tail, (a_key, b_key, alpha_key) in sorted(pairs.items()):
            a, b = sd[a_key], sd[b_key]
            alpha = float(sd[alpha_key].item()) if alpha_key else None
            scale = (alpha / int(a.shape[0]) * strength) if alpha is not None else 1.0 * strength
            entries.extend(_expand(tail, a, b, scale, p.name))
        del sd
    return [{"param": e["param"], "A": e["A"].to(device=device, dtype=dtype),
             "B": e["B"].to(device=device, dtype=dtype), "scale": float(e["scale"]),
             "source": e["source"], "rank": int(e["rank"]), "fused": e["fused"]}
            for e in entries]


def _resolve(model, param):
    """权重键 -> module（`gate_up` 的条目已在 `load_q21_loras` 拆成 gate_layer/proj）。"""
    try:
        return model.get_submodule(param[: -len(".weight")])
    except AttributeError:
        return None


def attach_bypass(mod, entry):
    """前向旁路钩子：`out += (F.linear(F.linear(x, A), B) · scale).to(out.dtype)`。

    基座权重（QuantizedTensor）不动 —— int8 GEMM 逐位不变，低秩支路在激活侧以 bf16 相加
    （源端 `LoRAAdapter.h` 的 Linear 分支逐式同：down -> up -> *scale）。
    """
    a, b, scale = entry["A"], entry["B"], float(entry["scale"])

    def hook(module, inputs, output):
        x = inputs[0]
        term = F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))
        return output + (term * scale).to(output.dtype)

    return (mod, mod.register_forward_hook(hook))


def apply_q21_loras(model, entries):
    """注入表挂到 DiT：普通权重 bake，量化权重走前向旁路。

    返回 {"stats":{可进 metrics},"hooks":[...],"restores":[...]}，`release_q21_loras` 还原。
    同一条权重上的多个 LoRA：bake 侧把 ΔW 求和后一次加（源端多 LoRA 串成一条 patch 链同效），
    旁路侧逐条挂钩（相加天然满足）。
    """
    baked, bypass, unmapped, modes = [], [], [], {}
    hooks, restores = [], []
    by_param = {}
    for e in entries:
        by_param.setdefault(e["param"], []).append(e)
    for param, group in sorted(by_param.items()):
        mod = _resolve(model, param)
        if mod is None or getattr(mod, "weight", None) is None:
            unmapped.extend({"param": param, "source": e["source"]} for e in group)
            continue
        w = mod.weight
        for e in group:
            if int(e["B"].shape[0]) != int(w.shape[0]) or int(e["A"].shape[1]) != int(w.shape[1]):
                raise EngineError("lora_shape_mismatch",
                                  f"{e['source']} 注入 {param}：B={tuple(e['B'].shape)} "
                                  f"A={tuple(e['A'].shape)} 与基座权重 {tuple(w.shape)} 不符")
        if isinstance(w, QuantizedTensor):
            for e in group:
                hooks.append(attach_bypass(mod, e))
                modes[id(e)] = "bypass"
                bypass.append({"param": param, "source": e["source"], "rank": e["rank"],
                               "scale": e["scale"], "mode": "bypass"})
            continue
        delta = torch.zeros(w.shape, dtype=torch.float32, device=w.device)
        for e in group:
            delta += e["scale"] * (e["B"].to(torch.float32) @ e["A"].to(torch.float32))
        restores.append((mod, w.detach().clone()))
        with torch.no_grad():
            w.data = w.detach() + delta.to(w.dtype)
        for e in group:
            modes[id(e)] = "bake"
        baked.extend({"param": param, "source": e["source"], "rank": e["rank"],
                      "scale": e["scale"], "mode": "bake"} for e in group)
    stats = {"targets": len(baked) + len(bypass), "baked": len(baked), "bypass": len(bypass),
             "unmapped": unmapped,
             "entries": [{"param": e["param"], "source": e["source"], "rank": e["rank"],
                          "scale": round(e["scale"], 6), "fused": e["fused"],
                          "mode": modes.get(id(e), "unmapped")} for e in entries]}
    return {"stats": stats, "hooks": hooks, "restores": restores}



def release_q21_loras(model, state):
    """卸旁路钩子 + 还原 baked 权重：下一发请求回到基座权重（会话复用不残留）。"""
    for mod, handle in state.get("hooks", []):
        handle.remove()
    for mod, orig in state.get("restores", []):
        mod.weight.data = orig
    return {"hooks": len(state.get("hooks", [])), "restores": len(state.get("restores", []))}


def q21_lora_stats(entries):
    """注入表 -> 可进 metrics 的摘要（按来源文件聚合）。"""
    by_source = {}
    for e in entries:
        s = by_source.setdefault(e["source"], {"file": e["source"], "targets": 0,
                                               "rank": e["rank"], "fused_gate_up": 0,
                                               "scale_max": 0.0})
        s["targets"] += 1
        s["fused_gate_up"] += 1 if e["fused"] else 0
        s["scale_max"] = max(s["scale_max"], abs(float(e["scale"])))
    return {"sources": sorted(by_source.values(), key=lambda x: x["file"]),
            "entries": len(entries)}


__all__ = ["Q21_LORA_PREFIX", "Q21_LORA_TARGETS", "Q21_LORA_MLP_MARKS", "GATE_UP_TARGETS",
           "STRENGTH_LIMIT",
           "apply_q21_loras", "load_q21_loras", "lora_signature", "lora_tail_ok",
           "q21_lora_stats", "q21_lora_targets",
           "read_q21_lora_header", "release_q21_loras"]

