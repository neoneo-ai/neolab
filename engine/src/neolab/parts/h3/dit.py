"""MiniMax H3 DiT 进程内装配（无 ComfyUI）。

路径：本地 ComfyUI 检查（int8_convrot / plain）→ quant_bridge 反量化
→ keymap_h3 映射 → 逐参数注入 diffusers MiniMaxH3Transformer3DModel。
块级流式 hook 让 24GB 显存跑 31.7GB 模型：前向时逐块搬运，逐块归还。
"""

import torch

from neolab.parts.h3.keymap import map_keys, qkv_split, swiglu_fused
from neolab.quant.header import data_base
from neolab.quant.sidecar import is_sidecar
from neolab.quant.mount import (attach_qt, build_empty, module_and_name, move_qt_weights,
                                qt_from, qt_nvfp4_from, qt_w4a4_from, qt_w4a8_from,
                                resident_bytes, set_param)
from neolab.quant.dequant import iter_entries, iter_weights

# 旧私有名别名（S4 删）：挂载原语已迁到 neolab.quant.mount，见 docs/architecture.md §2
_set_param = set_param
_attach_qt = attach_qt
_qt_from = qt_from
_module_and_name = module_and_name


def _build_model(path, device, dtype, pruned_table=None):
    """默认 diffusers config 构图（meta config 的别名有坑：text_dim/timestep_input_dim 是
    TimestepEmbedding 内部维度，不能当 transformer 的 freq_dim/text_dim 用）。
    权重注入按形状仲裁，config 不一致的派生值会在注入时报 shape 冲突。
    `pruned_table` 非 None = pruned 档：标准骨架上原位换 rank-8 查表子模块
    （`parts/h3/pruned.py:make_pruned`，不分叉 forward）。"""
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel

    model = build_empty(MiniMaxH3Transformer3DModel, device=device, dtype=dtype)
    if pruned_table is not None:
        from neolab.parts.h3.pruned import make_pruned
        make_pruned(model, pruned_table)
    return model


def load_transformer(path, device="cpu", dtype=torch.bfloat16, verify=False, int8=False,
                     quant=None):
    """装配并返回 (model, 注入统计)。

    装载档（`quant`，家族 quant_formats 的口径）：
      int8  = int8 码直挂 GEMM（plain 张量照常注入）；
      int4  = convrot_w4a4 / asym_w4a8_int8 码直挂 int4 核；
      nvfp4 = nvfp4 码直挂 fp4 核（Blackwell）；
      bf16  = 全量反量化后前向（任何码制都跑得动，显存换正确性）。
    `int8=True` 是旧口径别名（等价 quant="int8"），保留给已验脚本。

    pruned 档（header 有 `adaln_t_table` 且块内 adaln 入维 == 表秩）自动走 pruned 骨架：
    查表按 fp32 单独落 buffer（主循环会 cast plain 张量，查表不行），其余键同一条注入路。
    """
    from neolab.parts.h3.pruned import read_pruned_table

    pruned_table = read_pruned_table(path)
    model = _build_model(path, device, dtype, pruned_table=pruned_table)
    params = dict(model.named_parameters())
    mode = str(quant or ("int8" if int8 else "bf16")).lower()

    if mode in ("int8", "int4", "nvfp4"):
        injected, pruned_seen = _inject_quant(
            model, path, dtype, keep_int4=(mode == "int4"), keep_nvfp4=(mode == "nvfp4"))
    else:
        injected, pruned_seen = set(), []
        for comfy_key, tensor in iter_weights(path, out_dtype=dtype):
            mapped = map_keys([comfy_key])
            targets = [t for _, t in mapped]
            if targets == [None]:
                pruned_seen.append(comfy_key)
                continue
            if comfy_key.endswith(".attn.qkv_proj.weight"):
                assert len(targets) == 3, targets
                for part, param_name in zip(qkv_split(tensor), targets):
                    set_param(model, param_name, part)
                    injected.add(param_name)
            elif comfy_key.endswith(".mlp.fc1.weight"):
                fused = swiglu_fused(tensor)
                set_param(model, targets[0], fused)
                injected.add(targets[0])
            else:
                assert len(targets) == 1, targets
                set_param(model, targets[0], tensor)
                injected.add(targets[0])

    _pin_fp32(model, path)

    if verify:
        # 量化权重不是 Parameter，缺失检查只针对剩余 bf16 参数（norm/bias 等）
        missing = sorted(set(params) - injected) if mode != "bf16" else []
        return model, injected, missing, pruned_seen
    return model, injected


# 官方 `MiniMaxH3Transformer3DModel._keep_in_fp32_modules`：两个 patch 投影、时间嵌入与
# 两个输出头在检查点里就是 fp32（int8 文件里它们确实是 F32，见 `video_patch_proj` /
# `final_layer.video_out` / `time_embedder.proj_*`）。`iter_weights(out_dtype=bf16)` 会把
# 它们降成 bf16，而参照 forward 用 `get_parameter_dtype(module)` 把激活对齐到模块参数
# dtype —— 降精度会连带把 streams 拖进 bf16，参照的 streams 全程 fp32。
FP32_PINNED = ("proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out")


def _pin_fp32(model, path=None):
    """把参照 pinned 的 fp32 模块升回 fp32（`rope.inv_freq` 一并保证）。

    当提供 path 时，从检查点重新读取原始 fp32 张量并重建为 fp32 Parameter，避免
    bf16 降精后再升回的尾数损失。不提供 path 时只做 bf16→fp32 的 dtype 升级。
    """
    import mmap

    from neolab.parts.h3.keymap import map_keys
    from neolab.quant.dequant import DTYPES
    from neolab.quant.header import data_base, read_header

    ckpt_fp32 = {}
    if path is not None:
        header = read_header(path)
        # 收集检查点里 dtype=F32 的 pinned 模块键（量化附属键不是权重，跳过）
        pinned_ckpt_keys = set()
        for name in FP32_PINNED:
            for k in header:
                if k == "__metadata__" or is_sidecar(k):
                    continue
                targets = [t for _, t in map_keys([k])]
                if targets != [None] and targets[0].split(".")[0] == name:
                    if header[k]["dtype"] == "F32":
                        pinned_ckpt_keys.add(k)

        if pinned_ckpt_keys:
            with open(path, "rb") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                off0 = data_base(path)
                try:
                    for k in pinned_ckpt_keys:
                        info = header[k]
                        s, e = info["data_offsets"]
                        t = torch.frombuffer(bytearray(mm[off0 + s: off0 + e]), dtype=DTYPES[info["dtype"]])
                        ckpt_fp32[k] = t.reshape(list(info["shape"])).clone()
                finally:
                    mm.close()

    for name in FP32_PINNED:
        mod = getattr(model, name, None)
        if mod is None:
            continue
        for p_name, p in list(mod.named_parameters()):
            target = f"{name}.{p_name}"
            ckpt_key = None
            for k, v in ckpt_fp32.items():
                targets = [t for _, t in map_keys([k])]
                if targets != [None] and targets[0] == target:
                    ckpt_key = k
                    break
            if ckpt_key is not None:
                # 用检查点原始 fp32 值重建为 fp32 Parameter，写回所属子模块
                new_p = torch.nn.Parameter(
                    ckpt_fp32[ckpt_key].to(device=p.device),
                    requires_grad=p.requires_grad)
                parts = p_name.split(".")
                sub = mod
                for part in parts[:-1]:
                    sub = getattr(sub, part)
                sub._parameters[parts[-1]] = new_p
            elif p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)

    rope = getattr(model, "rope", None)
    inv = getattr(rope, "inv_freq", None) if rope is not None else None
    if inv is not None and inv.dtype != torch.float32:
        rope.inv_freq = inv.to(torch.float32)


def _qt_maker(entry, dtype):
    """一条量化条目 -> 「按行索引造 QuantizedTensor」的工厂。

    行索引（LongTensor）统一表达三种取法：整条（`None` = 免拷贝直引）、qkv 三分（连续段）、
    SwiGLU 行交换（前后半对调）。scale 侧跟着同一套行索引走，逐组 scale 与逐行 scale
    都是行维，w4a8 的 `correction` 是 `[groups, rows]`（列维 = 行维）。

    `idx=None`（P1b-3）：整行直挂，跳过 `index_select` 的整趟 memcpy——条目张量是本次
    装载新读的私有堆缓冲（`dequant.py:read` 的 frombuffer），QT 直接持有无别名风险；
    qkv/fc1 的拆行与换序仍走 index_select（那才是真拷贝）。
    """
    kind = entry[0]
    if kind == "int8":
        _, _, qdata, scale, convrot, group = entry
        return lambda idx: qt_from(
            qdata if idx is None else qdata.index_select(0, idx),
            scale if idx is None else scale.index_select(0, idx),
            dtype, convrot, group)
    if kind == "w4a4":
        _, _, qdata, scale, convrot_group = entry
        return lambda idx: qt_w4a4_from(
            qdata if idx is None else qdata.index_select(0, idx),
            scale if idx is None else scale.index_select(0, idx),
            dtype, convrot_group)
    if kind == "w4a8":
        _, _, qdata, s_rel, s_ch, codebook, correction, group_size, convrot_group = entry
        return lambda idx: qt_w4a8_from(
            qdata if idx is None else qdata.index_select(0, idx),
            s_rel if idx is None else s_rel.index_select(0, idx),
            s_ch if idx is None else s_ch.index_select(0, idx),
            codebook,
            (correction if correction is None or idx is None
             else correction.index_select(1, idx)),
            dtype, group_size, convrot_group)
    if kind == "nvfp4":
        _, _, qdata, block, global_scale = entry
        return lambda idx: qt_nvfp4_from(
            qdata if idx is None else qdata.index_select(0, idx),
            block if idx is None else block.index_select(0, idx),
            global_scale, dtype)
    return None


def _inject_quant(model, path, dtype, keep_int4=False, keep_nvfp4=False):
    """量化直挂：qdata/scale 留在量化域；plain 张量照常注入。
    qkv 三分与 SwiGLU 行交换对每种码制一视同仁（同步作用 qdata 与全部 scale 侧）。"""
    injected, pruned_seen = set(), []
    for entry in iter_entries(path, dtype, keep_nvfp4=keep_nvfp4, keep_int4=keep_int4):
        kind, key = entry[0], entry[1]
        targets = [t for _, t in map_keys([key])]
        if targets == [None]:
            pruned_seen.append(key)
            continue
        if kind == "fp":
            if len(targets) != 1:
                # token_refiner 也有 fused qkv_proj -> 3 targets，按行拆分
                if key.endswith(".attn.qkv_proj.weight"):
                    assert len(targets) == 3, targets
                    third = entry[2].shape[0] // 3
                    for i, target in enumerate(targets):
                        part = entry[2].narrow(0, i * third, third)
                        set_param(model, target, part)
                        injected.add(target)
                    continue
                raise KeyError(f"{kind} key {key} mapped to {len(targets)} targets")
            if key.endswith(".mlp.fc1.weight"):
                set_param(model, targets[0], swiglu_fused(entry[2]))
            else:
                set_param(model, targets[0], entry[2])
            injected.add(targets[0])
            continue
        maker = _qt_maker(entry, dtype)
        if maker is None:
            raise KeyError(f"未认的量化条目 {kind}：{key}")
        rows = int(entry[2].shape[0])
        if key.endswith(".attn.qkv_proj.weight"):
            assert len(targets) == 3, targets
            third = rows // 3
            for i, target in enumerate(targets):
                attach_qt(model, target,
                          maker(torch.arange(i * third, (i + 1) * third)))
                injected.add(target)
        elif key.endswith(".mlp.fc1.weight"):
            half = rows // 2
            swapped = torch.cat([torch.arange(half, rows), torch.arange(0, half)])
            attach_qt(model, targets[0], maker(swapped))
            injected.add(targets[0])
        else:
            if len(targets) != 1:
                raise KeyError(f"{kind} key {key} mapped to {len(targets)} targets")
            attach_qt(model, targets[0], maker(None))
            injected.add(targets[0])
    return injected, pruned_seen


def _inject_int8(model, path, dtype):
    """int8 直挂（旧名别名）：等价 `_inject_quant` 的 int8 档。"""
    return _inject_quant(model, path, dtype)


def move_qt_weights(module, device):
    """把模块树里的 QuantizedTensor 权重搬到 device（module.to() 不会动它们）。"""
    from comfy_kitchen.tensor.base import QuantizedTensor

    target = torch.device(device)
    for m in module.modules():
        w = m.__dict__.get("weight")
        if isinstance(w, QuantizedTensor) and w.device != target:
            m.weight = w.to(device)


def _pin_host_qt(qt):
    try:
        pinned = qt._copy_with(qdata=qt._qdata.pin_memory(), clone_params=False)
    except (RuntimeError, NotImplementedError):
        return qt
    return pinned if pinned.is_pinned() else qt


class H3QtStreaming:
    """int8 DiT 的 partial residency 控制器（2026-12-11，对标 ComfyUI"能留多少块留多少"）。

    52 个块组（50 transformer_blocks + token_refiner + norm_out）**全部**挂 pre/post hook：
    `resident` 集合里的块两个 hook 直接放行（权重常驻卡上、零搬运），其余块算前上卡、
    算完回宿主。**pin 是懒的**（2026-12-12 P1a）：构造时不页锁定，`rebalance` 定档后只把
    被流块（非 resident）的宿主 QT pin 起来——它们每发都升回，pinned DMA 是热路径；
    常驻块的宿主副本保持 pageable（D2：promote 是一次性动作，整副 19.5 GiB 页锁定的
    装载成本远大于差价）。这样常驻块数能在会话内动态调整：

      · `rebalance(budget_mib)`：按字节预算重选常驻前缀（形状变了 K 跟着变，不重建会话）；
      · `offload()` / `promote()`：解码前把常驻子集落 CPU、下一发升回（只动常驻子集，
        流式块本来就在宿主）；
      · `set_all_resident()`：门禁判整副驻留时走这条；
      · `remove()`：卸 hook（角色释放 / 会话拆除）。

    数值路径不动：搬的是权重位置，不碰计算顺序或 dtype（既有驻留/流式互验 sha 逐位同）。
    单块字节按 `resident_bytes(block)` 实算（组大小略不均，不用整副均值）。
    """
    def __init__(self, model, device="cuda", buffer_device="cpu"):
        from comfy_kitchen.tensor.base import QuantizedTensor

        self.model = model
        self.device = device
        self.buffer_device = buffer_device
        self.blocks = list(model.transformer_blocks) + [model.token_refiner, model.norm_out]
        self._bytes = {id(b): resident_bytes(b) for b in self.blocks}
        self._per_block = {}
        self._pinned = True
        self._pin_host = torch.device(device).type != "cpu"
        self._pin_tried = set()
        for block in self.blocks:
            entries = []
            for m in block.modules():
                w = m.__dict__.get("weight")
                if isinstance(w, QuantizedTensor):
                    entries.append((m, w))
            self._per_block[id(block)] = entries
        self.resident = set()
        self._on_device = False
        self.handles = []
        for block in self.blocks:
            self.handles.append(block.register_forward_pre_hook(self._pre))
            self.handles.append(block.register_forward_hook(self._post))

    # ---- 搬运原语（类型守卫：adapter 可把块内 QT 覆盖成 bf16 Parameter，随 mod.to() 走）----
    def _to_device(self, block):
        from comfy_kitchen.tensor.base import QuantizedTensor

        block.to(self.device)
        for m, qt in self._per_block[id(block)]:
            if isinstance(m.__dict__.get("weight"), QuantizedTensor):
                m.weight = qt.to(self.device)

    def _to_host(self, block):
        from comfy_kitchen.tensor.base import QuantizedTensor

        block.to(self.buffer_device)
        for m, qt in self._per_block[id(block)]:
            if isinstance(m.__dict__.get("weight"), QuantizedTensor):
                m.weight = qt

    def _pin_block(self, block):
        """被流块的宿主 QT 页锁定（幂等，只由 `rebalance` 对非 resident 块调用）。

        pinned 宿主副本既是流式升回的 DMA 源，也是降档落点；`_pin_tried` 保证同一块
        只 pin 一次（`rebalance` 每发起点都调）。adapter 把 QT 覆盖成 bf16 Parameter
        （D5 类型守卫）的条目不再走流式 DMA，跳过不 pin——页锁定配额不浪费在死副本上。
        pin 失败（Windows 锁页配额）记进 `_pinned`，随 `offload()` 透出，不静默。
        """
        bid = id(block)
        if not self._pin_host or bid in self._pin_tried:
            return
        self._pin_tried.add(bid)
        updated = []
        for m, qt in self._per_block[bid]:
            if m.__dict__.get("weight") is not qt:
                updated.append((m, qt))
                continue
            pinned = _pin_host_qt(qt)
            if pinned is not qt:
                m.weight = pinned
            self._pinned = self._pinned and bool(pinned.is_pinned())
            updated.append((m, pinned))
        self._per_block[bid] = updated

    def _pre(self, mod, inputs):
        if mod in self.resident:
            return None
        self._to_device(mod)
        return None

    def _post(self, mod, inputs, output):
        if mod in self.resident:
            return output
        self._to_host(mod)
        return output

    # ---- 常驻档位 ----
    def __iter__(self):
        """兼容旧契约（返回值可当 hook handle 列表用：`for h in ctl: h.remove()`）。"""
        return iter(self.handles)

    def __len__(self):
        return len(self.handles)

    @property
    def total_blocks(self):
        return len(self.blocks)

    @property
    def resident_blocks(self):
        return len(self.resident)

    def set_all_resident(self):
        for block in self.blocks:
            if block not in self.resident or not self._on_device:
                self._to_device(block)
        self.resident = set(self.blocks)
        self._on_device = True
        return len(self.resident)

    def rebalance(self, budget_mib):
        """按预算重选常驻前缀（先降后升，避免瞬时超卡）；预算 <= 0 = 全流（故障安全）。

        `_on_device=False`（上一发解码前 offload 过）时对**全部**目标块补升回，
        不能只升 delta——resident 集合在 offload 时是保留的，只升 delta 会让"标记常驻、
        权重却在宿主"的块直接进前向（设备错位）。
        """
        budget = max(0, int(budget_mib)) * 2**20
        target, used = set(), 0
        for block in self.blocks:
            nbytes = self._bytes[id(block)]
            if used + nbytes > budget:
                break
            target.add(block)
            used += nbytes
        for block in [b for b in self.resident if b not in target]:
            self._to_host(block)
        if self._on_device:
            promote = [b for b in target if b not in self.resident]
        else:
            promote = list(target)
        for block in promote:
            self._to_device(block)
        self.resident = target
        self._on_device = bool(target)
        for block in self.blocks:
            if block not in target:
                self._pin_block(block)
        return len(target)

    def offload(self):
        """常驻子集落 CPU（解码前腾卡）；返回 (搬走字节, 宿主是否 pinned)。

        `pinned` = 「pin 尝试全部成功」（P1a 懒 pin 口径）：被流块的宿主副本已页锁定、
        没有失败的尝试；cpu 档（无 pin 需求）恒 True。常驻块宿主副本 pageable 不影响
        这个标志——它们不走流式 DMA 热路径（D2）。
        """
        freed = 0
        for block in self.resident:
            self._to_host(block)
            freed += self._bytes[id(block)]
        self._on_device = False
        return freed, self._pinned

    def promote(self):
        for block in self.resident:
            self._to_device(block)
        self._on_device = bool(self.resident)

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def attach_qt_streaming(model, device="cuda", buffer_device="cpu"):
    """int8 模式 partial-residency 控制器（见 `H3QtStreaming`）。

    返回控制器；调用方负责设定初始常驻档（`set_all_resident` / `rebalance`）。
    """
    return H3QtStreaming(model, device=device, buffer_device=buffer_device)


def attach_block_streaming(model, buffer_device="cpu"):
    """块级流式：每个 transformer block / refiner block 前向前上卡、算完回 CPU。

    峰值显存 ≈ 单块权重 + 激活，与模型总大小解耦。torch 原生实现。
    norm_out 的 AdaLayerNorm final_norm 是调用时惰性生成的子模块，
    挂在 norm_out 设备所在处，因此 norm_out 也被流式搬运。
    """
    import os

    debug = os.environ.get("NEO_DEBUG_VRAM") == "1"
    blocks = list(model.transformer_blocks) + [model.token_refiner, model.norm_out]

    def live_mib():
        return sum(p.numel() * p.element_size() for p in model.parameters()
                   if p.device.type == "cuda") / 2**20

    def make_hook(block):
        def hook(mod, inputs):
            mod.to("cuda")
            return None
        return hook

    handles = []
    for block in blocks:
        handles.append(block.register_forward_pre_hook(make_hook(block)))

    def _move_back_after(module, inputs, output):
        module.to(buffer_device)

    for i, block in enumerate(blocks):
        if debug:
            def dbg(mod, inputs, output, idx=i):
                _move_back_after(mod, inputs, output)
                print(f"[vram] after block {idx}: live {live_mib():.0f} MiB, "
                      f"allocated {torch.cuda.memory_allocated()/2**20:.0f} MiB")
                return None
            handles.append(block.register_forward_hook(dbg))
        else:
            handles.append(block.register_forward_hook(_move_back_after))
    return handles
