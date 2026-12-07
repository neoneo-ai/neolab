"""H3 LoRA 注入（ComfyUI 通用 LoRA 格式 → diffusers MiniMaxH3Transformer3DModel）。

键布局（comfy turbo / ali / pika 的转换结果一致）：
  ...attn.qkv_proj.lora_A.weight  [3r, in]（三段拼接）
  ...attn.qkv_proj.lora_B.weight  [3*inner, 3r]（块对角，行按 q|k|v 连续三段）
  ...mlp.fc1.lora_B.weight        [2*ffn, r]（ComfyUI [gate;value]，与基座一起半区交换）
  *.alpha 标量（缺省 1.0）；另有少量整权重（proj_out / audio_proj_out）直接覆盖。

运行时低秩分支叠加：y = base(x) + scale*(alpha/r)*(x @ A^T @ B^T)，
base 可为 bf16 Linear 或 int8 GEMM（QuantizedTensor 权重）。
"""

import re

import torch

from neolab.parts.h3.keymap import map_keys, swiglu_fused
from neolab.quant.header import lora_dit_tails, lora_tail_marks
from neolab.quant.mount import module_and_name, set_param
from neolab.quant.dequant import iter_weights


def is_block_diag(a, b):
    """qkv B 是否块对角（列数 == 3r 且非对角块近零）。"""
    if b.shape[1] != a.shape[0] or a.shape[0] % 3:
        return False
    r, inner = a.shape[0] // 3, b.shape[0] // 3
    off = 0.0
    for i in range(3):
        for j in range(3):
            if i != j:
                off = max(off, b[i * inner:(i + 1) * inner, j * r:(j + 1) * r].abs().max().item())
    diag = b[0:inner, 0:r].abs().max().item()
    return off < 0.02 * max(diag, 1e-6)


def split_qkv_lora(a, b):
    inner = b.shape[0] // 3
    if is_block_diag(a, b):
        r = a.shape[0] // 3
        return [(a[i * r:(i + 1) * r], b[i * inner:(i + 1) * inner, i * r:(i + 1) * r])
                for i in range(3)]
    return [(a, b[i * inner:(i + 1) * inner]) for i in range(3)]


def attach_branch(module, a, b, alpha, scale, device="cuda", state=None):
    a = a.to(device=device, dtype=torch.bfloat16).contiguous()
    b = b.to(device=device, dtype=torch.bfloat16).contiguous()
    eff = scale * (alpha / a.shape[0]) if alpha is not None else scale
    base_forward = module.forward

    def forward(x):
        y = base_forward(x)
        z = (x.to(torch.bfloat16) @ a.t()) @ b.t()
        return y + (eff * z).to(y.dtype)

    module.forward = forward
    if state is not None:
        # 还原表：会话复用下采样完必须卸钩子，下一发请求回到基座前向
        state.append({"kind": "forward", "module": module, "forward": base_forward})


def apply_lora(model, path, scale=1.0, fc1_swap=True, device="cuda", state=None):
    """把一份 LoRA 叠到模型上；返回 (分支数, 整权重覆盖数, 未映射键)。

    `state` 传列表时同时产出还原表（见 `release_lora`）——引擎路径要求注入可还原。
    """
    entries, overrides = collect_entries(path)
    patched, unmapped = 0, []
    for base_key, item in entries.items():
        if "a" not in item or "b" not in item:
            continue
        a, b, alpha = item["a"], item["b"], item.get("alpha")
        targets = [t for _, t in map_keys([base_key + ".weight"])]
        if targets == [None] or not targets:
            unmapped.append(base_key)
            continue
        if base_key.endswith(".attn.qkv_proj"):
            if len(targets) != 3:
                unmapped.append(base_key)
                continue
            for (ai, bi), target in zip(split_qkv_lora(a, b), targets):
                module, _ = module_and_name(model, target)
                attach_branch(module, ai, bi, alpha, scale, device, state)
                patched += 1
        elif base_key.endswith(".mlp.fc1"):
            if fc1_swap:
                b = swiglu_fused(b)
            module, _ = module_and_name(model, targets[0])
            attach_branch(module, a, b, alpha, scale, device, state)
            patched += 1
        else:
            if len(targets) != 1:
                unmapped.append(base_key)
                continue
            module, _ = module_and_name(model, targets[0])
            attach_branch(module, a, b, alpha, scale, device, state)
            patched += 1

    return patched, _apply_overrides(model, overrides, unmapped, state), unmapped


def release_lora(model, state):
    """还原 `apply_lora(state=...)` 的全部改动：卸前向旁路钩子 + 还原被覆盖的整权重。

    逆序还原（同一模块叠多条 LoRA 时逐层退回基座）。返回还原条目数。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor

    for item in reversed(list(state or [])):
        module, pname = item["module"], item.get("pname")
        if item["kind"] == "forward":
            module.forward = item["forward"]
            continue
        module.__dict__.pop(pname, None)
        prev = item["value"]
        if prev is None:
            continue
        if pname == "weight" and isinstance(prev, QuantizedTensor):
            module.__dict__["weight"] = prev
        else:
            module._parameters[pname] = prev
    return len(list(state or []))


def bake_lora(model, path, scale=1.0, fc1_swap=True):
    """把 LoRA 合并进基权重（W' = W + eff·B@A），运行期不再挂低秩分支。

    int8 基权重必须先反量化才能相加，合并后权重离开量化域，int8 GEMM 派发就此失效；
    DiT 合并成 bf16 后要配块级流式才进得来 24GB 卡。
    返回 (合并数, 整权重覆盖数, 未映射键)。
    """
    entries, overrides = collect_entries(path)
    merged, unmapped = 0, []
    for base_key, item in entries.items():
        if "a" not in item or "b" not in item:
            continue
        a, b, alpha = item["a"], item["b"], item.get("alpha")
        # 与运行期分支同一算法（attach_branch）：eff = scale·alpha/rank，缺 alpha 时为 scale
        targets = [t for _, t in map_keys([base_key + ".weight"])]
        if targets == [None] or not targets:
            unmapped.append(base_key)
            continue
        if base_key.endswith(".attn.qkv_proj"):
            if len(targets) != 3:
                unmapped.append(base_key)
                continue
            pairs = [(ai, bi, t, a.shape[0]) for (ai, bi), t in zip(split_qkv_lora(a, b), targets)]
        elif base_key.endswith(".mlp.fc1"):
            if len(targets) != 1:
                unmapped.append(base_key)
                continue
            pairs = [(a, swiglu_fused(b) if fc1_swap else b, targets[0], a.shape[0])]
        elif len(targets) == 1:
            pairs = [(a, b, targets[0], a.shape[0])]
        else:
            unmapped.append(base_key)
            continue
        for ai, bi, target, rank in pairs:
            try:
                module, pname = module_and_name(model, target)
            except AttributeError:
                # LoRA 来自块数更少的剪枝基模：越界块号报未映射，不抛异常
                unmapped.append(f"missing {target}")
                continue
            eff = scale * alpha / rank if alpha is not None else scale
            if not _merge_into(module, pname, ai, bi, eff):
                unmapped.append(f"merge {target}")
            else:
                merged += 1
    return merged, _apply_overrides(model, overrides, unmapped), unmapped


def collect_entries(path, out_dtype=torch.bfloat16):
    """LoRA 文件 → ({base_key: {a,b,alpha}}, 整权重覆盖列表)，去掉 diffusion_model. 前缀。"""
    entries, overrides = {}, []
    for key, tensor in iter_weights(path, out_dtype=out_dtype):
        if key.startswith("diffusion_model."):
            key = key[len("diffusion_model."):]
        if key.endswith(".lora_A.weight"):
            entries.setdefault(key[:-len(".lora_A.weight")], {})["a"] = tensor
        elif key.endswith(".lora_B.weight"):
            entries.setdefault(key[:-len(".lora_B.weight")], {})["b"] = tensor
        elif key.endswith(".alpha"):
            entries.setdefault(key[:-len(".alpha")], {})["alpha"] = float(tensor.reshape(-1)[0])
        else:
            overrides.append((key, tensor))
    return entries, overrides


def _apply_overrides(model, overrides, unmapped, state=None):
    """整权重覆盖做形状校验后写入；ali PDD 的 32 头 [32,32,5376] 语义不同，在这里被跳过。

    `state` 传列表时记录被覆盖前的权重（含 QuantizedTensor），`release_lora` 据此还原。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor

    replaced = 0
    for key, tensor in overrides:
        targets = [t for _, t in map_keys([key])]
        if targets == [None] or not targets:
            unmapped.append(key)
            continue
        target = targets[0]
        module, pname = module_and_name(model, target)
        if pname == "weight":
            current = module.__dict__.get("weight")
            if current is None:
                current = module._parameters.get("weight")
            if current is None or tuple(current.shape) != tuple(tensor.shape):
                unmapped.append(f"override {target} shape {tuple(tensor.shape)}")
                continue
            prev = current
            if isinstance(current, QuantizedTensor):
                del module.__dict__["weight"]
            module.weight = torch.nn.Parameter(tensor.to(torch.bfloat16), requires_grad=False)
        else:
            param = getattr(module, pname, None)
            if param is None or tuple(param.shape) != tuple(tensor.shape):
                unmapped.append(f"override {target} shape {tuple(tensor.shape)}")
                continue
            prev = param
            set_param(model, target, tensor)
        if state is not None:
            state.append({"kind": "override", "module": module, "pname": pname, "value": prev})
        replaced += 1
    return replaced


def _merge_into(module, pname, a, b, eff):
    """W' = W + eff·(B@A)，float32 累加后回 bf16。

    int8 QuantizedTensor 先 dequant：加了低秩项的权重不在量化域，原来的 int8 GEMM
    派发不再适用，所以整权重属性要换成 Parameter。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor

    current = module.__dict__.get(pname)
    if current is None:
        current = module._parameters.get(pname)
    if current is None or tuple(current.shape) != (b.shape[0], a.shape[1]):
        return False
    if isinstance(current, QuantizedTensor):
        current = current.dequantize()
    merged = current.float() + eff * (b.to(torch.float32) @ a.to(torch.float32))
    module.__dict__.pop(pname, None)
    module._parameters.pop(pname, None)
    setattr(module, pname, torch.nn.Parameter(merged.to(torch.bfloat16), requires_grad=False))
    return True


# ---- LoRA 家族签名（只识别"这发 LoRA 是哪族的"，不做注入）----
# 正标记 = H3 骨架独有的权重命名：qkv 三合一 `attn.qkv_proj`（2.1 是 to_q/to_k/to_v 三条独立键）、
# `attn.out_proj`、`mlp.fc1`/`fc2`（2.1 是融合 `img_mlp.gate_up`，Krea2 是 `mlp.gate/up/down`）。
# kohya 平铺档（`lora_unet_blocks_0_attn_qkv_proj.lora_down.weight`）没有点号分段，
# `lora_tail_marks` 额外给下划线形，所以两种写者同判。
# 正标记必须落在**块路径**里：LLM 的 LoRA（Gemma/VLM 的 `model.layers.N.mlp.fc1`）用的也是
# `fc1/fc2` 这套通用名，本机实测有一发 LLM LoRA 落在 loras 目录里，只看末段会判成 H3。
H3_LORA_MARKS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2",
                 "attn_qkv_proj", "attn_out_proj", "mlp_fc1", "mlp_fc2")
# 块路径判据：点号档是 `blocks.N.`，kohya 平铺档是 `blocks_0_`（数字在段内，collapse 不折它）。
H3_LORA_BLOCK_PATH = re.compile(r"blocks[._](?:\d+|N)[._]")
H3_LORA_FOREIGN_MARKS = ("img_mlp.gate_up", "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out",
                         "attn.to_gate", "attn.wq", "attn.wk", "attn.wv", "attn.wo", "attn.gate",
                         "mlp.gate", "mlp.up", "mlp.down", "ff.gate", "ff.up", "ff.down",
                         "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.N",
                         "attention.qkv", "feed_forward.w1", "adaLN_modulation.N",
                         "self_attn.q", "cross_attn.q", "ffn.N",
                         "img_attn.qkv", "txt_attn.qkv", "add_q_proj", "to_add_out")
H3_LORA_FOREIGN_PATHS = ("txtfusion", "text_fusion", "double_blocks", "context_refiner", "layers.N")


def lora_signature(keys):
    """LoRA 键签名：这发 LoRA 是不是 MiniMax H3 的（只读键名，不载权重、不要 GPU）。

    正 = 至少一条尾巴落在块路径里并命中 H3 的权重命名（qkv 三合一 + fc1/fc2）；
    负 = 没有任何一条尾巴命中别族的键（2.1 的 `img_mlp.*`、Krea2 的 `attn.wq`/`mlp.gate`、
    Z-Image 的 `attention.qkv`/`feed_forward.*`、WAN 的 `self_attn`/`ffn`、LLM 的 `layers.N`…）。
    两条同判才返回 True —— 三族的签名互斥由这两支负标记执法（见 tests/test_engine_families.py）。
    尾巴只看 DiT 侧（`lora_dit_tails`）：kohya 顺带训进同一文件的 TE 侧键不参与判族。
    """
    tails = lora_dit_tails(keys)
    if not tails:
        return False
    marks = [lora_tail_marks(t) for t in tails]
    if any(m & set(H3_LORA_FOREIGN_MARKS) for m in marks):
        return False
    if any(p in t for t in tails for p in H3_LORA_FOREIGN_PATHS):
        return False
    return any(H3_LORA_BLOCK_PATH.search(t) and m & set(H3_LORA_MARKS)
               for t, m in zip(tails, marks))


