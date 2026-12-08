"""pi-H3 蒸馏 adapter 装载（diffusers 原生名：LoRA 旁路 + 整权重覆盖）。

两种工件形态（Lakonik/pi-H3 1.5 实测；键名都是 diffusers 模块路径——无 ComfyUI 前缀、
无 qkv 三分、无 fc1 行交换：LakonLab `SwiGLUFeedForward` 就是 diffusers 的
[main; gate] 序，已核其源码）：

**phase1（357 键 / 503MB，少步蒸馏）**：
  - 300 条 LoRA（rank 64，F16）：`transformer_blocks.N.{attn.to_out.0, ff.net.0.proj,
    ff.net.2}.lora_{A,B}.weight`；无 alpha 键 → eff = scale = 1.0，与 peft
    `lora_alpha=rank`、`lora_scale=1.0` 的语义一致；
  - 57 条整权重覆盖：`transformer_blocks.N.adaln_proj.linear.weight` ×50
    （pruned rank-8 [96768, 8]）+ `proj_out.{weight,bias}` +
    `norm_out.{linear.weight, linear.bias, norm.weight}` +
    `audio_proj_out.{weight,bias}`；adaln 的 **bias 不在 adapter 里**（用基座
    folded bias，Comfy-Org 布局是 fp16）。

**dwd（456 键 / 3.55GiB，像素精修器，Phase 2；refiner 本体 = `parts/h3/dwd.py`）**：
  - blocks 0–45 × 7 键：与 phase1 同形态（LoRA ×6 + adaln weight）；
  - blocks 46–49 × 5 键：`adaln_proj.linear.{weight,bias}` + `attn.to_out.0.weight` +
    `ff.net.0.proj.weight` + `ff.net.2.weight` 整权重覆盖（替代该四块的 LoRA；
    qkv 不覆盖 = 基座 int8 原样）。int8 基座下这三处是 QuantizedTensor：覆盖 =
    显式 bf16 Parameter 替换（QT 快照留还原表；`dit.py:attach_qt_streaming` 的
    类型守卫认它，否则流式 hook 会把覆盖静默打回基座量化权重）；
  - `dwd_norm_out.linear.{weight,bias}` ×2 + `dwd_pixel_refiner.*` ×105：新建模块
    （`build_dwd_modules` 几何内置、键形表强校验——任何不符显式拒，不依赖
    config.json，D2）；`dwd_norm_out` 上卡（采样期要换算 features），
    `dwd_pixel_refiner` 留 CPU（解码分支才上卡，D6）；
  - 块分类**由键集派生**（含 lora_A = LoRA 块 / 含整权重 to_out·ff = 覆盖块，
    `classify_dwd_blocks`），46/4 分界不写死——将来变体自适应；
  - 捕获钩子（D3）：`norm_out` pre-hook 把入参元组 (hidden_states, temb,
    timestep_indices) 存进 `model.__dict__[DWD_CAPTURE_ATTR]["inputs"]`，家族侧在
    最后一步换算 features 后即清（diffusers 0.42.1 :660 位置调用已核，forward
    本体零改动）。

与 `lora.py`（ComfyUI 格式）的差别：
  - 键名直解（`get_submodule`，`to_out.0` 的尾段 `.0` 不能走 `module_and_name`）；
  - 覆盖 dtype 跟随目标参数现有 dtype（保 `proj_out` 等 fp32 pinning；F16→fp32
    无损，F16→bf16 与参照 LakonLab 同档）；QT 目标例外 = 显式 bf16 Parameter（D5）；
  - 覆盖还原带值快照：`bias` 走 in-place 写入，还原必须 clone 快照
    （`lora.py:_apply_overrides` 的非 weight 分支记的是原对象引用，in-place 改完
    快照即失效——这里不复用那条分支）；
  - 两阶段：先全量校验（键集 + 形状，零改动），再落改动——中途失败不留半挂状态
    （会话缓存复用纪律）；落改动阶段异常自回滚后再抛。

生命周期与 LoRA 一致：attach 前向旁路 + 可还原 state 表，采样完由核心 `finally`
调 `release_adapter` 逆序还原；DWD 另卸捕获钩子、删新建模块、清捕获存储
（会话复用零残留）。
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
# DWD 形态（pi-H3 1.5 实测 456 键）：新建模块键 + 覆盖块 5 键形态
DWD_REFINER_PREFIX = "dwd_pixel_refiner."
DWD_NORM_OUT_KEYS = ("dwd_norm_out.linear.weight", "dwd_norm_out.linear.bias")
DWD_OVERRIDE_BLOCK_KEYS = ("adaln_proj.linear.weight", "adaln_proj.linear.bias",
                           "attn.to_out.0.weight", "ff.net.0.proj.weight", "ff.net.2.weight")
# norm_out 捕获钩子的存储属性（家族侧读/清；plain dict 走 __dict__，不进模块树）
DWD_CAPTURE_ATTR = "_neolab_dwd_capture"

_NATIVE_LORA_RE = re.compile(
    r"transformer_blocks\.\d+\.(?:attn\.to_out\.0|ff\.net\.0\.proj|ff\.net\.2)\.lora_[AB]\.weight")
_NATIVE_ADALN_RE = re.compile(r"transformer_blocks\.\d+\.adaln_proj\.linear\.weight")
_DWD_BLOCK_RE = re.compile(r"transformer_blocks\.(\d+)\.")
# 负标记：ComfyUI / kohya / 别族的 LoRA 形态（出现即不是 pi-H3 原生名 adapter）
FOREIGN_MARKS = ("diffusion_model.", "lora_down", "lora_up", "lora_unet",
                 ".qkv_proj.lora_", ".out_proj.lora_", ".mlp.fc1.lora_", ".mlp.fc2.lora_",
                 "img_mlp.", "attention.qkv", "feed_forward.")


def adapter_variant(keys):
    """三态判定（只读键名，不载权重、不要 GPU）：'phase1' / 'dwd' / None。

    正 = 原生块路径 LoRA（`transformer_blocks.N.<三模块>.lora_A/B.weight`）与
    rank-8 adaln 覆盖键同时在（pi-H3 原生名标记）；其内出现 `dwd_norm_out.*` /
    `dwd_pixel_refiner.*` 标记 → 'dwd'（半截 dwd 也归 dwd——键集校验会显式拒，
    错误信息比误判成 phase1 准）；负 = 任何 ComfyUI / kohya / 别族标记，或原生
    标记不齐。与 `lora.py:lora_signature`（ComfyUI 格式判族）互斥：那边认
    `qkv_proj`/`fc1`，这边只认 `to_out.0`/`ff.net.*` 原生名。
    """
    ks = list(keys)
    if any(mark in k for k in ks for mark in FOREIGN_MARKS):
        return None
    has_lora = any(_NATIVE_LORA_RE.fullmatch(k) for k in ks)
    has_adaln = any(_NATIVE_ADALN_RE.fullmatch(k) for k in ks)
    if not (has_lora and has_adaln):
        return None
    if any(k.startswith(DWD_REFINER_PREFIX) or k in DWD_NORM_OUT_KEYS for k in ks):
        return "dwd"
    return "phase1"


def adapter_signature(keys):
    """这发文件是不是 pi-H3 原生名 adapter（phase1 或 dwd 形态）。"""
    return adapter_variant(keys) is not None


def _lora_block_keys(n):
    """LoRA 形态块的 7 键：三模块 lora_A/B + adaln weight。"""
    keys = {f"transformer_blocks.{n}.adaln_proj.linear.weight"}
    for mod in LORA_MODULES:
        keys.add(f"transformer_blocks.{n}.{mod}.lora_A.weight")
        keys.add(f"transformer_blocks.{n}.{mod}.lora_B.weight")
    return keys


def _override_block_keys(n):
    """DWD 覆盖形态块的 5 键：adaln weight+bias + to_out/ff 整权重（无 LoRA）。"""
    return {f"transformer_blocks.{n}.{k}" for k in DWD_OVERRIDE_BLOCK_KEYS}


def classify_dwd_blocks(keys, num_blocks):
    """块分类由键集派生：{块号: "lora"|"override"}（46/4 分界不写死，将来变体自适应）。

    每块必须恰命中一种规范形态；混形 / 缺键 / 缺块 / 块号越界 = 显式拒
    （adapter_keys_mismatch），不静默丢。"""
    per_block = {}
    for k in keys:
        m = _DWD_BLOCK_RE.match(k)
        if m:
            n = int(m.group(1))
            if n >= num_blocks:
                raise EngineError(
                    "adapter_keys_mismatch",
                    f"adapter 块号 {n} 越界（骨架 {num_blocks} 块）——基座与 adapter 不配对",
                    details={"block": n, "num_blocks": num_blocks, "key": k})
            per_block.setdefault(n, set()).add(k)
    forms = {}
    for n in range(num_blocks):
        got = per_block.get(n)
        if got is None:
            raise EngineError(
                "adapter_keys_mismatch",
                f"adapter 缺块 {n} 的全部键——半截 adapter，显式拒",
                details={"block": n, "num_blocks": num_blocks})
        if got == _lora_block_keys(n):
            forms[n] = "lora"
        elif got == _override_block_keys(n):
            forms[n] = "override"
        else:
            raise EngineError(
                "adapter_keys_mismatch",
                f"adapter 块 {n} 键集不符任一种规范形态（lora 形 7 键 / 覆盖形 5 键）："
                f"实际 {len(got)} 键（前 3：{sorted(got)[:3]}）",
                details={"block": n, "got": sorted(got)[:12], "got_total": len(got)})
    return forms


def expected_adapter_keys(num_blocks, dwd=False, block_forms=None):
    """期望键集全量：多键/缺键都显式拒，不静默丢。

    phase1 = 块数×7 + 根级×7（357 @ 50 块）。
    dwd = 固定 114（根级×7 + dwd_norm_out×2 + refiner×105，键形表见
    `dwd.py:expected_dwd_module_shapes`）+ 逐块规范形态键；`block_forms` =
    {块号: "lora"|"override"}（`classify_dwd_blocks` 由键集派生）。"""
    keys = set(ROOT_OVERRIDES)
    if not dwd:
        for n in range(num_blocks):
            keys |= _lora_block_keys(n)
        return keys
    from neolab.parts.h3.dwd import expected_dwd_module_shapes
    keys |= set(expected_dwd_module_shapes())
    for n, form in (block_forms or {}).items():
        keys |= _lora_block_keys(n) if form == "lora" else _override_block_keys(n)
    return keys


def _current_weight(module):
    """模块当前权重：QuantizedTensor 挂 `__dict__`，Parameter 挂 `_parameters`。"""
    weight = module.__dict__.get("weight")
    if weight is None:
        weight = module._parameters.get("weight")
    return weight


def _plan_lora(model, safe_open, blocks):
    """LoRA 计划（只读键集 + 形状仲裁，零改动）：[(module, A, B)]。"""
    plan = []
    for n in blocks:
        for mod in LORA_MODULES:
            base = f"transformer_blocks.{n}.{mod}"
            a = safe_open.get_tensor(base + ".lora_A.weight")
            b = safe_open.get_tensor(base + ".lora_B.weight")
            module = model.get_submodule(base)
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
            plan.append((module, a, b))
    return plan


def _plan_overrides(model, safe_open, targets):
    """整权重覆盖计划（只读键集 + 形状仲裁，零改动）：[(target, module, pname, tensor)]。"""
    plan = []
    for target in targets:
        tensor = safe_open.get_tensor(target)
        module, pname = module_and_name(model, target)
        current = _current_weight(module) if pname == "weight" else module._parameters.get(pname)
        if current is None:
            raise EngineError("adapter_shape_mismatch", f"{target}：骨架上没有这个参数")
        if tuple(current.shape) != tuple(tensor.shape):
            raise EngineError(
                "adapter_shape_mismatch",
                f"{target}：覆盖张量形状 {tuple(tensor.shape)} != 骨架 {tuple(current.shape)}"
                f" —— 典型是标准骨架（adaln 入维 2688）配了 pruned adapter（入维 8），显式拒",
                details={"target": target, "tensor": list(tensor.shape),
                         "param": list(current.shape)})
        plan.append((target, module, pname, tensor))
    return plan


def _validate_and_plan(path, model, safe_open):
    """阶段一：键集 + 形状全量校验（零改动）。返回 (lora 计划, 覆盖计划, dwd 计划)。

    dwd 计划 = None 是 phase1 形态；非 None = 新建模块键列表（dwd_norm_out ×2 +
    refiner ×105，形状按内置键形表 get_slice 零载强校验，D2；张量落改动阶段才读）。"""
    # dwd.py 惰性取：它连 diffusers.modeling_utils 一起拖——引擎门面 import 预算
    # （test_startup_import_budget）不许 diffusers 在导入期起来，真碰到 dwd 键集才取
    from neolab.parts.h3.dwd import expected_dwd_module_shapes
    keys = list(safe_open.keys())
    name = Path(str(path)).name
    variant = adapter_variant(keys)
    if variant is None:
        raise EngineError(
            "adapter_unsupported",
            f"{name} 不是 pi-H3 原生名 adapter（块路径 LoRA + rank-8 adaln 覆盖）——"
            f"ComfyUI 格式 LoRA 走 --lora，别族 adapter 本引擎未验收",
            details={"file": name, "keys_total": len(keys)})
    num_blocks = len(model.transformer_blocks)
    if variant == "phase1":
        expected = expected_adapter_keys(num_blocks)
        missing = sorted(expected - set(keys))
        extra = sorted(set(keys) - expected)
        if missing or extra:
            raise EngineError(
                "adapter_keys_mismatch",
                f"{name} 键集与期望不符（骨架 {num_blocks} 块，期望 {len(expected)} 键）："
                f"缺 {len(missing)}（前 3：{missing[:3]}）、多 {len(extra)}（前 3：{extra[:3]}）"
                f" —— 缺键 = 半截 adapter，多键 = 没验收的形态，都显式拒",
                details={"file": name, "missing": missing[:12], "extra": extra[:12],
                         "missing_total": len(missing), "extra_total": len(extra)})
        lora_keys = {f"transformer_blocks.{n}.{mod}.{side}"
                     for n in range(num_blocks) for mod in LORA_MODULES
                     for side in ("lora_A.weight", "lora_B.weight")}
        return (_plan_lora(model, safe_open, range(num_blocks)),
                _plan_overrides(model, safe_open, sorted(expected - lora_keys)),
                None)
    # ---- dwd 形态 ----
    observed = set(keys)
    module_shapes = expected_dwd_module_shapes()
    fixed = set(ROOT_OVERRIDES) | set(module_shapes)
    missing = sorted(fixed - observed)
    extra = sorted(k for k in observed - fixed if not _DWD_BLOCK_RE.match(k))
    if missing or extra:
        raise EngineError(
            "adapter_keys_mismatch",
            f"{name} DWD 固定键集与期望不符（期望 {len(fixed)} 键 = 根级×7 + "
            f"dwd_norm_out×2 + refiner×105）：缺 {len(missing)}（前 3：{missing[:3]}）、"
            f"多 {len(extra)}（前 3：{extra[:3]}）—— 都显式拒",
            details={"file": name, "missing": missing[:12], "extra": extra[:12],
                     "missing_total": len(missing), "extra_total": len(extra)})
    forms = classify_dwd_blocks(keys, num_blocks)
    lora_blocks = [n for n in sorted(forms) if forms[n] == "lora"]
    # 排除项只是 LoRA 的 A/B 键（6/块）：LoRA 块的 adaln weight 仍是覆盖目标（phase1 同口径）
    lora_ab_keys = {f"transformer_blocks.{n}.{mod}.{side}"
                    for n in lora_blocks for mod in LORA_MODULES
                    for side in ("lora_A.weight", "lora_B.weight")}
    override_targets = sorted((set(ROOT_OVERRIDES)
                               | {k for k in observed if _DWD_BLOCK_RE.match(k)}) - lora_ab_keys)
    dwd_plan = []
    for target in sorted(module_shapes):
        shape = tuple(safe_open.get_slice(target).get_shape())
        if shape != tuple(module_shapes[target]):
            raise EngineError(
                "adapter_shape_mismatch",
                f"{target}：形状 {shape} != 内置 DWD 键形表 {tuple(module_shapes[target])}"
                f" —— pi-H3 1.5 DWD 几何唯一，别种几何未验收（D2），显式拒",
                details={"target": target, "tensor": list(shape),
                         "expected": list(module_shapes[target])})
        dwd_plan.append(target)
    return (_plan_lora(model, safe_open, lora_blocks),
            _plan_overrides(model, safe_open, override_targets),
            dwd_plan)


def _apply_override(model, target, module, pname, tensor, state, dtype=None):
    """阶段二之一：整权重覆盖（state 带可还原快照）。

    dtype 跟随目标参数现有 dtype（保 fp32 pinning）；QT 目标例外（DWD blocks
    46–49 的 to_out/ff）：QuantizedTensor 没有参数 dtype 可跟，显式 bf16
    Parameter 替换（D5，F16→bf16 与 Phase 1 参照同档），QT 快照留还原表、
    流式 hook 类型守卫认它（`dit.py:attach_qt_streaming`）。"""
    from comfy_kitchen.tensor.base import QuantizedTensor

    current = _current_weight(module) if pname == "weight" else module._parameters.get(pname)
    if pname == "weight":
        if isinstance(current, QuantizedTensor):
            del module.__dict__["weight"]
            module.weight = torch.nn.Parameter(
                tensor.to(dtype or torch.bfloat16), requires_grad=False)
        else:
            module.weight = torch.nn.Parameter(tensor.to(current), requires_grad=False)
        if state is not None:
            state.append({"kind": "override_weight", "module": module, "value": current})
    else:
        prev = current.detach().clone()          # in-place 写入必须值快照（引用会失效）
        set_param(model, target, tensor)
        if state is not None:
            state.append({"kind": "override_param", "module": module, "pname": pname,
                          "value": prev})


def _apply_dwd(model, dwd_plan, safe_open, device, dtype, state):
    """阶段二之二：DWD 新建模块落地（D2/D6）。

    几何内置构建（CPU）→ 挂上模型（`dwd_norm_out` 上卡、`dwd_pixel_refiner` 留
    CPU 解码分支才上卡）→ 107 键权重落位 → `norm_out` 捕获 pre-hook（D3：入参
    元组存 `model.__dict__[DWD_CAPTURE_ATTR]`，家族侧最后一步换算 features 即清）。
    每步改动即记 state（应用阶段异常由 `load_adapter` 自回滚，不留半挂状态）。"""
    from neolab.parts.h3.dwd import build_dwd_modules
    mod_dtype = dtype or torch.bfloat16
    norm_out, refiner = build_dwd_modules(dtype=mod_dtype, device="cpu")
    model.dwd_norm_out = norm_out.to(device)
    if state is not None:
        state.append({"kind": "dwd_module", "model": model, "name": "dwd_norm_out"})
    model.dwd_pixel_refiner = refiner
    if state is not None:
        state.append({"kind": "dwd_module", "model": model, "name": "dwd_pixel_refiner"})
    for target in dwd_plan:
        tensor = safe_open.get_tensor(target)
        module, pname = module_and_name(model, target)
        param = _current_weight(module) if pname == "weight" else module._parameters.get(pname)
        if param is None or tuple(param.shape) != tuple(tensor.shape):
            raise EngineError(
                "adapter_shape_mismatch",
                f"{target}：新建模块落位时形状不符（校验已过、落位失败 = 文件异常）",
                details={"target": target})
        param.data.copy_(tensor)
    capture = {}

    def _capture_inputs(mod, inputs):
        capture["inputs"] = inputs

    handle = model.norm_out.register_forward_pre_hook(_capture_inputs)
    if state is not None:
        state.append({"kind": "dwd_hook", "handle": handle})
        model.__dict__[DWD_CAPTURE_ATTR] = capture
        state.append({"kind": "dwd_capture", "model": model})


def load_adapter(path, model, device="cuda", state=None, scale=1.0, dtype=None):
    """把一份 pi-H3 adapter 挂到模型上（两阶段：先校验后改动）。

    返回统计 {"file", "lora", "overrides", "scale"}（dwd 形态另带 "dwd" 字段：
    新建模块键数 + 捕获钩子数）；`state` 传列表时产出还原表（`release_adapter`
    逆序还原）。校验失败 = EngineError，模型零改动、state 零残留；落改动阶段
    异常自回滚后再抛（同样不留半挂状态）。`dtype` = DWD 新建模块与 QT 覆盖的
    dtype（缺省 bf16）。
    """
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        lora_plan, override_plan, dwd_plan = _validate_and_plan(path, model, f)
        try:
            if dwd_plan is not None:
                _apply_dwd(model, dwd_plan, f, device, dtype, state)
            for module, a, b in lora_plan:
                attach_branch(module, a, b, None, scale, device=device, state=state)
            for target, module, pname, tensor in override_plan:
                _apply_override(model, target, module, pname, tensor, state, dtype=dtype)
        except BaseException:
            if state is not None:
                release_adapter(model, state)
            raise
    stats = {"file": Path(str(path)).name, "lora": len(lora_plan),
             "overrides": len(override_plan), "scale": float(scale)}
    if dwd_plan is not None:
        stats["dwd"] = {"module_keys": len(dwd_plan), "capture_hooks": 1}
    return stats


def release_adapter(model, state):
    """还原 `load_adapter` 的全部改动（逆序）：卸前向旁路 + 回滚覆盖。

    与 `lora.py:release_lora` 同纪律（会话复用：下一发请求回到基座权重），
    另补 in-place 覆盖的值快照还原（`override_param`）与 DWD 三件
    （`dwd_hook` 卸钩 / `dwd_module` 删新建模块 / `dwd_capture` 清捕获存储；
    还原后 blocks 46–49 QT 权重回快照，流式守卫自适应、照常搬运）。
    返回还原条目数。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor

    for item in reversed(list(state or [])):
        kind = item["kind"]
        if kind == "forward":
            item["module"].forward = item["forward"]
        elif kind == "override_weight":
            module = item["module"]
            prev = item["value"]
            # 覆盖时 QT 出了 __dict__、新 Parameter 进了 _parameters：还原必须两边都清，
            # 留 stale Parameter 会让下一次 `module.weight = qt`（流式 hook / 再覆盖）炸
            # TypeError（cannot assign ... as parameter）——DWD blocks 46–49 实走此路
            module.__dict__.pop("weight", None)
            module._parameters.pop("weight", None)
            if isinstance(prev, QuantizedTensor):
                module.__dict__["weight"] = prev
            else:
                module._parameters["weight"] = prev
        elif kind == "override_param":
            item["module"]._parameters[item["pname"]].data.copy_(item["value"])
        elif kind == "dwd_hook":
            item["handle"].remove()
        elif kind == "dwd_module":
            item["model"]._modules.pop(item["name"], None)
        elif kind == "dwd_capture":
            item["model"].__dict__.pop(DWD_CAPTURE_ATTR, None)
    return len(list(state or []))