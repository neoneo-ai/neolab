"""pi-H3 蒸馏 adapter 装载（diffusers 原生名：LoRA 旁路 + 整权重覆盖）。

工件形态（Lakonik/pi-H3 1.5 非 DWD 实测，357 键 / 503MB）：
  - 300 条 LoRA（rank 64，F16）：`transformer_blocks.N.{attn.to_out.0, ff.net.0.proj,
    ff.net.2}.lora_{A,B}.weight` —— 键名已是 diffusers 模块路径（无 ComfyUI 前缀、
    无 qkv 三分、无 fc1 行交换：LakonLab `SwiGLUFeedForward` 就是 diffusers 的
    [main; gate] 序，已核其源码）；无 alpha 键 → eff = scale = 1.0，与 peft
    `lora_alpha=rank`、`lora_scale=1.0` 的语义一致；
  - 57 条整权重覆盖：`transformer_blocks.N.adaln_proj.linear.weight` ×50
    （pruned rank-8 [96768, 8]）+ `proj_out.{weight,bias}` +
    `norm_out.{linear.weight, linear.bias, norm.weight}` +
    `audio_proj_out.{weight,bias}`；adaln 的 **bias 不在 adapter 里**（用基座
    folded bias，Comfy-Org 布局是 fp16）。

与 `lora.py`（ComfyUI 格式）的差别：
  - 键名直解（`get_submodule`，`to_out.0` 的尾段 `.0` 不能走 `module_and_name`）；
  - 覆盖 dtype 跟随目标参数现有 dtype（保 `proj_out` 等 fp32 pinning；F16→fp32
    无损，F16→bf16 与参照档 LakonLab 同档）；
  - 覆盖还原带值快照：`bias` 走 in-place 写入，还原必须 clone 快照
    （`lora.py:_apply_overrides` 的非 weight 分支记的是原对象引用，in-place 改完
    快照即失效——这里不复用那条分支）；
  - 两阶段：先全量校验（键集 + 形状，零改动），再落改动——中途失败不留半挂状态
    （会话缓存复用纪律）。

生命周期与 LoRA 一致：attach 前向旁路 + 可还原 state 表，采样完由核心 `finally`
调 `release_adapter` 逆序还原。
"""
import re
from pathlib import Path

import torch

from neolab.errors import EngineError
from neolab.parts.h3.lora import attach_branch
from neolab.quant.mount import module_and_name, set_param

# LoRA 只挂这三处（实测键集）；块内其余模块（qkv 等）无 LoRA
LORA_MODULES = ("attn.to_out.0", "ff.net.0.proj", "ff.net.2")
# 根级整权重覆盖（实测 7 键）；块级覆盖只有 adaln_proj.linear.weight（bias 不在包内）
ROOT_OVERRIDES = ("proj_out.weight", "proj_out.bias",
                  "norm_out.linear.weight", "norm_out.linear.bias",
                  "norm_out.norm.weight",
                  "audio_proj_out.weight", "audio_proj_out.bias")

_NATIVE_LORA_RE = re.compile(
    r"transformer_blocks\.\d+\.(?:attn\.to_out\.0|ff\.net\.0\.proj|ff\.net\.2)\.lora_[AB]\.weight")
_NATIVE_ADALN_RE = re.compile(r"transformer_blocks\.\d+\.adaln_proj\.linear\.weight")
# 负标记：ComfyUI / kohya / 别族的 LoRA 形态（出现即不是 pi-H3 原生名 adapter）
FOREIGN_MARKS = ("diffusion_model.", "lora_down", "lora_up", "lora_unet",
                 ".qkv_proj.lora_", ".out_proj.lora_", ".mlp.fc1.lora_", ".mlp.fc2.lora_",
                 "img_mlp.", "attention.qkv", "feed_forward.")


def adapter_signature(keys):
    """这发文件是不是 pi-H3 原生名 adapter（只读键名，不载权重、不要 GPU）。

    正 = 原生块路径 LoRA（`transformer_blocks.N.<三模块>.lora_A/B.weight`）与
    rank-8 adaln 覆盖键同时在；负 = 任何 ComfyUI / kohya / 别族标记，或缺任何一支。
    与 `lora.py:lora_signature`（ComfyUI 格式判族）互斥：那边认 `qkv_proj`/`fc1`，
    这边只认 `to_out.0`/`ff.net.*` 原生名。
    """
    ks = list(keys)
    if any(mark in k for k in ks for mark in FOREIGN_MARKS):
        return False
    has_lora = any(_NATIVE_LORA_RE.fullmatch(k) for k in ks)
    has_adaln = any(_NATIVE_ADALN_RE.fullmatch(k) for k in ks)
    return bool(has_lora and has_adaln)


def expected_adapter_keys(num_blocks):
    """期望键集全量（块数 × 7 + 根级 7）：多键/缺键都显式拒，不静默丢。"""
    keys = set(ROOT_OVERRIDES)
    for n in range(num_blocks):
        for mod in LORA_MODULES:
            keys.add(f"transformer_blocks.{n}.{mod}.lora_A.weight")
            keys.add(f"transformer_blocks.{n}.{mod}.lora_B.weight")
        keys.add(f"transformer_blocks.{n}.adaln_proj.linear.weight")
    return keys


def _current_weight(module):
    """模块当前权重：QuantizedTensor 挂 `__dict__`，Parameter 挂 `_parameters`。"""
    weight = module.__dict__.get("weight")
    if weight is None:
        weight = module._parameters.get("weight")
    return weight


def _validate_and_plan(path, model, safe_open):
    """阶段一：键集 + 形状全量校验（零改动）。返回 (lora 计划, 覆盖计划)。"""
    keys = list(safe_open.keys())
    name = Path(str(path)).name
    if not adapter_signature(keys):
        raise EngineError(
            "adapter_unsupported",
            f"{name} 不是 pi-H3 原生名 adapter（块路径 LoRA + rank-8 adaln 覆盖）——"
            f"ComfyUI 格式 LoRA 走 --lora，别族 adapter 本引擎未验收",
            details={"file": name, "keys_total": len(keys)})
    num_blocks = len(model.transformer_blocks)
    expected = expected_adapter_keys(num_blocks)
    missing = sorted(expected - set(keys))
    extra = sorted(set(keys) - expected)
    if missing or extra:
        raise EngineError(
            "adapter_keys_mismatch",
            f"{name} 键集与期望不符（骨架 {num_blocks} 块，期望 {len(expected)} 键）："
            f"缺 {len(missing)}（前 3：{missing[:3]}）、多 {len(extra)}（前 3：{extra[:3]}）"
            f"—— 缺键 = 半截 adapter，多键 = 没验收的形态（DWD 等），都显式拒",
            details={"file": name, "missing": missing[:12], "extra": extra[:12],
                     "missing_total": len(missing), "extra_total": len(extra)})
    lora_keys = {f"transformer_blocks.{n}.{mod}.{side}"
                 for n in range(num_blocks) for mod in LORA_MODULES
                 for side in ("lora_A.weight", "lora_B.weight")}
    lora_plan = []
    for n in range(num_blocks):
        for mod in LORA_MODULES:
            base = f"transformer_blocks.{n}.{mod}"
            a = safe_open.get_tensor(base + ".lora_A.weight")
            b = safe_open.get_tensor(base + ".lora_B.weight")
            module = model.get_submodule(f"transformer_blocks.{n}.{mod}")
            weight = _current_weight(module)
            if weight is None:
                raise EngineError("adapter_shape_mismatch",
                                  f"{base}：骨架上没有 weight，adapter 无处可挂")
            out_features, in_features = tuple(weight.shape)
            if tuple(a.shape) != (a.shape[0], in_features) or tuple(b.shape) != (out_features, a.shape[0]):
                raise EngineError(
                    "adapter_shape_mismatch",
                    f"{base}：LoRA 形状与骨架不符（A {tuple(a.shape)} / B {tuple(b.shape)} / "
                    f"weight {tuple(weight.shape)}）——基座与 adapter 不配对",
                    details={"module": base, "a": list(a.shape), "b": list(b.shape),
                             "weight": list(weight.shape)})
            lora_plan.append((module, a, b))
    override_plan = []
    for target in sorted(expected - lora_keys):
        tensor = safe_open.get_tensor(target)
        module, pname = module_and_name(model, target)
        current = _current_weight(module) if pname == "weight" else module._parameters.get(pname)
        if current is None:
            raise EngineError("adapter_shape_mismatch", f"{target}：骨架上没有这个参数")
        if tuple(current.shape) != tuple(tensor.shape):
            raise EngineError(
                "adapter_shape_mismatch",
                f"{target}：覆盖张量形状 {tuple(tensor.shape)} != 骨架 {tuple(current.shape)}"
                f"—— 典型是标准骨架（adaln 入维 2688）配了 pruned adapter（入维 8），显式拒",
                details={"target": target, "tensor": list(tensor.shape),
                         "param": list(current.shape)})
        override_plan.append((target, module, pname, tensor))
    return lora_plan, override_plan


def _apply_override(model, target, module, pname, tensor, state):
    """阶段二之一：整权重覆盖（dtype 跟随目标参数；state 带可还原快照）。"""
    from comfy_kitchen.tensor.base import QuantizedTensor

    current = _current_weight(module) if pname == "weight" else module._parameters.get(pname)
    if pname == "weight":
        if isinstance(current, QuantizedTensor):
            del module.__dict__["weight"]
        module.weight = torch.nn.Parameter(tensor.to(current), requires_grad=False)
        state.append({"kind": "override_weight", "module": module, "value": current})
    else:
        prev = current.detach().clone()          # in-place 写入必须值快照（引用会失效）
        set_param(model, target, tensor)
        state.append({"kind": "override_param", "module": module, "pname": pname,
                      "value": prev})


def load_adapter(path, model, device="cuda", state=None, scale=1.0):
    """把一份 pi-H3 adapter 挂到模型上（两阶段：先校验后改动）。

    返回统计 {"file", "lora", "overrides", "scale"}；`state` 传列表时产出还原表
    （`release_adapter` 逆序还原）。校验失败 = EngineError，模型零改动、state 零残留。
    """
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        lora_plan, override_plan = _validate_and_plan(path, model, f)
        for module, a, b in lora_plan:
            attach_branch(module, a, b, None, scale, device=device, state=state)
        for target, module, pname, tensor in override_plan:
            _apply_override(model, target, module, pname, tensor, state)
    return {"file": Path(str(path)).name, "lora": len(lora_plan),
            "overrides": len(override_plan), "scale": float(scale)}


def release_adapter(model, state):
    """还原 `load_adapter` 的全部改动（逆序）：卸前向旁路 + 回滚覆盖。

    与 `lora.py:release_lora` 同纪律（会话复用：下一发请求回到基座权重），
    另补 in-place 覆盖的值快照还原（`override_param`）。返回还原条目数。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor

    for item in reversed(list(state or [])):
        module, kind = item["module"], item["kind"]
        if kind == "forward":
            module.forward = item["forward"]
        elif kind == "override_weight":
            prev = item["value"]
            module.__dict__.pop("weight", None)
            if isinstance(prev, QuantizedTensor):
                module.__dict__["weight"] = prev
            else:
                module._parameters["weight"] = prev
        elif kind == "override_param":
            module._parameters[item["pname"]].data.copy_(item["value"])
    return len(list(state or []))