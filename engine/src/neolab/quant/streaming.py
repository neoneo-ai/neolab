"""块级流式基座（docs/architecture.md §2）：家族中立的前向期块搬运。

与 H3 / q21 既有 `attach_*_streaming` 同一口径：每组模块算前整组上卡（Parameter / buffer
走 `module.to()`；直挂 `QuantizedTensor` 不是 Parameter，`.to()` 搬不动，需显式 `.to()`），
算完回 `buffer_device`（宿主内存）。峰值显存 ≈ 单组权重 + 激活，与模型总大小解耦。

这是「显存不足自动降档流式」的执行基座：核心侧（`core/pipeline.py`）按
「角色常驻体积 vs 可用显存」决定 `dit_streaming` / `te_streaming`，家族据此把块组交给这里挂
hook。**家族中立**：只认「模块组 + 目标设备」，不认模型结构——流哪些模块由家族决定
（DiT 的 transformer_blocks / blocks / layers，TE 的 decoder 层）。

常驻小块（入口 / 出口 / 时间路 / 文本融合等）不在组里：家族装载时把它们 `.to(device)` 留在
卡上，只把块组留在宿主内存逐组流式（与 H3 `minimaxh3.py` 的 root 常驻同构）。

预取档（`prefetch=True` 或 `NEO_STREAM_PREFETCH=1`，借 ComfyUI WF `model_prefetch` 的
"单块前瞻 DMA 与计算重叠"概念——那边是专用加速器集成，这里只借概念不借实现）：
组 i 计算期间，组 i+1 的权重在专用 copy stream 上从 pinned 宿主 staging 异步 DMA 上卡，
组 i+1 计算前由计算流 wait 其 event。**峰值显存 ≈ 两组权重 + 激活**（比同步档多一组头寸
——流式门禁的余量要盖住它，标定见 P3；未标定前小卡优先同步档）。纯搬运优化：张量值、
计算顺序、归还时序与同步档一致——GPU 验收判据 = PNG 逐位同。默认关：验证走环境开关
（与 `NEO_<ROLE>_STREAM` 同一口径，不进请求契约）。
"""
import os

import torch


def _qt_in(group):
    """组内直挂的 QuantizedTensor 权重 [(module, qt)]。

    直挂量化码不是 Parameter，`module.to()` 搬不动它——上卡要逐条 `qt.to(device)`，
    回宿主时重新指回宿主那份（卡上副本交给分配器回收）。bf16 组没有 QT，返回空表。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor

    return [(m, m.__dict__["weight"]) for m in group.modules()
            if isinstance(m.__dict__.get("weight"), QuantizedTensor)]


def attach_streamed_groups(groups, device="cuda", buffer_device="cpu", prefetch=False,
                           pin_budget=None):
    """给 `groups` 里每个模块挂 forward pre/post hook：算前上 `device`、算完回 `buffer_device`。

    返回 hook handle 列表（卸载 / 会话拆除时 `.remove()`）。bf16 组只搬 Parameter / buffer；
    int8 / fp8 / nvfp4 / int4 直挂组额外显式搬 QuantizedTensor。组内嵌套子模块的 QT 一并收
    （`group.modules()` 全子树）。

    输入 / 输出张量留在调用方设备（常驻小块产出的激活本就在卡上），hook 只搬权重。
    每发前向逐组上卡 / 归还，卡上副本用完即弃（缓存住就等于整副驻卡，流式失去意义）。

    `prefetch`（或 `NEO_STREAM_PREFETCH=1`）切双流预取变体：组 i 的 pre 里为组 i+1 发
    异步上卡（copy stream + event + pinned staging），组 i 的计算与组 i+1 的 DMA 重叠。
    见模块 docstring 的预取档段（峰值多一组、默认关、验收判据逐位同）。

    `pin_budget`（`quant.pin_budget.PinBudget`，plan §9 Phase 1）：预取档 pinned staging 的
    预算记账——超预算的缓冲不锁（退 pageable，显式落账）。None = 无限额（既往行为）；
    同步档不建 staging，本参数对它无作用。读数端由 families 层注入（R3）。
    """
    target = torch.device(device)
    groups = list(groups)
    per_group = {id(g): _qt_in(g) for g in groups}
    if _prefetch_wanted(prefetch, target, buffer_device):
        return _attach_prefetched(groups, per_group, target, buffer_device, pin_budget)

    def pre(mod, inputs):
        mod.to(target)
        for m, qt in per_group[id(mod)]:
            m.weight = qt.to(target)

    def post(mod, inputs, output):
        mod.to(buffer_device)
        for m, qt in per_group[id(mod)]:
            m.weight = qt
        return output

    handles = []
    for group in groups:
        handles.append(group.register_forward_pre_hook(pre))
        handles.append(group.register_forward_hook(post))
    return handles


def remove_streaming(handles):
    """卸掉 `attach_streamed_groups` 挂的 hook（会话拆除 / 角色释放时调）。

    预取档的 handle 同为普通 hook handle，无需特殊拆除：下一组的 DMA 只在上一组
    forward 成功收尾（post hook）后才发出，半途异常不会新挂在飞搬运；已发出的在飞
    DMA 由分配器的同流池序 + 驱动对 cudaFree 的延迟物理复用兜住（与同步档"半途异常
    权重滞留卡上"同一暴露面，会话卸载统一收口）。
    """
    for h in handles:
        h.remove()


PREFETCH_ENV = "NEO_STREAM_PREFETCH"


def _prefetch_wanted(prefetch, target, buffer_device):
    """预取开关：显式参数或 `NEO_STREAM_PREFETCH=1`。只对 CUDA 目标 + 宿主缓冲有意义：
    预取是 H2D DMA 与计算的重叠，非 CUDA 搬运是 no-op、缓冲已在卡上时没有"回宿主"可言
    ——退化同步路径（优化开关不是能力契约，失手模式是"没提速"，不是"算错"）。"""
    on = bool(prefetch) or os.environ.get(PREFETCH_ENV, "") == "1"
    return (on and target.type == "cuda" and torch.cuda.is_available()
            and torch.device(buffer_device).type == "cpu")


def _pinned_like(t, pin_budget=None):
    """同形同 dtype 的空 CPU 缓冲，能页锁定就锁定（配额不足退 pageable——预取收益降级，
    正确性不变；与 mount._to_cpu_pinned / parts/h3 `_pin_host_qt` 同一退让口径）。
    `pin_budget`（plan §9 Phase 1）：接入且超预算 = 不锁（返回 pageable 缓冲，D4 只慢不错）。"""
    buf = torch.empty(t.shape, dtype=t.dtype, device="cpu")
    if pin_budget is not None and not pin_budget.admit(buf.nbytes):
        return buf
    try:
        return buf.pin_memory()
    except (RuntimeError, NotImplementedError):
        return buf


def _pin_qt_host(qt, pin_budget=None):
    """宿主 QT 权重页锁定（qdata 是字节大头；scale 小件不锁——parts/h3 `_pin_host_qt`
    同构，`_qdata`/`_copy_with` 是钉版依赖的既有借道）。锁不成退原 QT。
    `pin_budget`：接入且超预算 = 不锁（返回原 QT，D4）。"""
    if pin_budget is not None and not pin_budget.admit(qt._qdata.nbytes):
        return qt
    try:
        pinned = qt._copy_with(qdata=qt._qdata.pin_memory(), clone_params=False)
    except (RuntimeError, NotImplementedError):
        return qt
    return pinned if pinned.is_pinned() else qt


def _qt_to_device(qt, target, non_blocking):
    """QT 上卡。同步档走库口径 `qt.to(target)`；预取档 qdata（字节大头）显式
    `non_blocking=True`（pinned 源才有真异步 DMA），params（scale，KB 级）同步搬——
    与 comfy_kitchen `_handle_to` 的 needs_device 分支同构，只多一个 non_blocking。"""
    if not non_blocking:
        return qt.to(target)
    return qt._copy_with(qdata=qt._qdata.to(target, non_blocking=True),
                         params=qt._params.to_device(target), clone_params=False)


def _attach_prefetched(groups, per_group, target, buffer_device, pin_budget=None):
    """双流预取变体（见模块 docstring）。组序 = 前向调用序的假设下收益完整；乱序 /
    重复调用退化为同步搬运（event 未命中即同步上卡），正确性不变。
    `pin_budget`：staging 页锁定的预算记账（plan §9 Phase 1）；None = 无限额（既往行为）。"""
    copy_stream = torch.cuda.Stream(device=target)
    events = {id(g): torch.cuda.Event() for g in groups[1:]}   # 每组一个，跨发重记录（不逐发分配）
    pending = {}          # id(group) -> Event：拷贝已挂 copy stream、计算流还没等
    staging = {}          # id(group) -> {"params"/"buffers": {名: pinned 缓冲}, "qt": [pinned QT]}
    next_of = {id(groups[i]): groups[i + 1] for i in range(len(groups) - 1)}

    def device_copy(mod, key, non_blocking):
        st = staging.get(key)
        for p in mod.parameters(recurse=True):
            p.data = p.data.to(target, non_blocking=non_blocking)
        for b in mod.buffers(recurse=True):
            b.data = b.data.to(target, non_blocking=non_blocking)
        for idx, (m, qt) in enumerate(per_group.get(key, ())):
            src = qt
            if st is not None and idx < len(st["qt"]) and st["qt"][idx] is not None:
                src = st["qt"][idx]        # 规范宿主源 = pinned 那份（post 归还时也指回它）
            m.weight = _qt_to_device(src, target, non_blocking)

    def canonicalize(mod, key):
        """把组的宿主权重规范进 pinned staging（惰性建、幂等；连发复用同一块，
        与 mount.py 宿主影子同口径）。此后 DMA 源恒为 pinned 缓冲。

        幂等判据用 storage（data_ptr）不用对象身份：`t.data` 每次访问都返回新的
        包装对象，拿 `is` 判会把稳态（宿主件就是 staging 缓冲）误判成"另一块"，
        每发白付一次全组自拷贝——预取收益直接归零。"""
        st = staging.setdefault(key, {"params": {}, "buffers": {}, "qt": []})
        for table, items in (("params", mod.named_parameters()),
                             ("buffers", mod.named_buffers())):
            for name, t in items:
                cur = t.data
                if cur.device.type != "cpu":
                    continue              # 已在卡上（半途异常滞留 / 防御）：不动
                buf = st[table].get(name)
                if buf is None:
                    buf = _pinned_like(cur, pin_budget)
                    st[table][name] = buf
                    if buf.data_ptr() != cur.data_ptr():
                        buf.copy_(cur)
                        t.data = buf
                elif (buf.data_ptr() != cur.data_ptr()
                        and buf.shape == cur.shape and buf.dtype == cur.dtype):
                    buf.copy_(cur)        # 防御：缓存已在而宿主件是另一块存储，跟当前值走
                    t.data = buf
        for idx, (_m, qt) in enumerate(per_group.get(key, ())):
            while len(st["qt"]) <= idx:
                st["qt"].append(None)
            if st["qt"][idx] is None:
                st["qt"][idx] = _pin_qt_host(qt, pin_budget)

    def issue_prefetch(mod):
        key = id(mod)
        canonicalize(mod, key)
        # 双流纪律①：copy stream 的后续写必须排在计算流已入队的读之后——上一组权重
        # 可能还被计算流读着（forward(i-1) 已入队未跑完），分配器把 post 释放的块回给
        # copy stream 池，不挡就会写读相踩。屏障只挡"已入队"的计算，预取重叠不受损
        # （copy(i+1) 与 forward(i) 分属 DMA / SM 两个引擎，照常并行）。
        copy_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(copy_stream):
            device_copy(mod, key, non_blocking=True)
            events[key].record()          # 记在 current stream（= copy stream）
        pending[key] = events[key]

    def return_to_host(mod, key):
        """算完归还：D2H 落 pinned staging 缓冲（同步拷贝，排在 forward 之后同流有序），
        模块宿主件指回缓冲——下一发的 DMA 源就此备好。QT 指回规范（pinned）那份。"""
        st = staging.setdefault(key, {"params": {}, "buffers": {}, "qt": []})
        for table, items in (("params", mod.named_parameters()),
                             ("buffers", mod.named_buffers())):
            for name, t in items:
                cur = t.data
                buf = st[table].get(name)
                if buf is None or buf.shape != cur.shape or buf.dtype != cur.dtype:
                    buf = _pinned_like(cur, pin_budget)
                    st[table][name] = buf
                # 常规路径 cur 在卡上（pre 搬走过），D2H 必付；同存储的跳过只是防御
                # （跨设备 data_ptr 可能撞值，先比 device 再比指针）
                if cur.device.type == "cpu" and cur.data_ptr() == buf.data_ptr():
                    continue
                buf.copy_(cur)
                t.data = buf
        for idx, (m, qt) in enumerate(per_group.get(key, ())):
            pinned_qt = st["qt"][idx] if idx < len(st["qt"]) else None
            m.weight = pinned_qt if pinned_qt is not None else qt

    def pre(mod, inputs):
        key = id(mod)
        ev = pending.pop(key, None)
        if ev is not None:
            # 双流纪律②：计算流等拷贝完成再读组权重
            torch.cuda.current_stream().wait_event(ev)
        else:
            device_copy(mod, key, non_blocking=False)   # 首组 / 未预取兜底：同步上卡
        nxt = next_of.get(key)
        if nxt is not None:
            issue_prefetch(nxt)

    def post(mod, inputs, output):
        return_to_host(mod, id(mod))
        return output

    handles = []
    for group in groups:
        handles.append(group.register_forward_pre_hook(pre))
        handles.append(group.register_forward_hook(post))
    return handles


def place_streaming(model, device, stream_attrs, buffer_device="cpu", prefetch=False,
                    pin_budget=None):
    """DiT 流式装载的一站式安置（家族以 `device="cpu"` 装载后调这里）。

    两步（与 H3 `minimaxh3.py` 的 root 常驻 + 逐块流式同构）：
      1. 除 `stream_attrs` 点名的直接子模块外，其余直接子模块 + 根挂 Parameter/buffer
         全部上 `device`（常驻小块：入口 / 出口 / 时间路 / 位置路等）。`module.to()` 搬不动
         直挂 `QuantizedTensor`（非 Parameter），QT 码用 `move_qt_weights` 显式搬。
      2. `stream_attrs` 点名的 ModuleList 逐块（或非列表模块整体）交给
         `attach_streamed_groups` 挂 hook：算前上卡、算完回 `buffer_device`。

    `stream_attrs` 是家族知识（DiT 的大块组叫什么：`transformer_blocks` / `blocks` /
    `layers`），助手只认「模块名 + 设备」，不认模型结构。TE 的组是嵌套路径
    （`model.model.language_model.layers` 这类），不走这里——家族自己给
    `attach_streamed_groups` 拼组 + 手动安置常驻件（embed_tokens）。

    `prefetch` 透传 `attach_streamed_groups` 的预取档（家族不传 = 环境开关
    `NEO_STREAM_PREFETCH` 说了算）。`pin_budget` 同法透传（预取档 staging 的预算记账，
    plan §9 Phase 1；None = 无限额）。

    返回 hook handle 列表（会话拆除时 `remove_streaming`）。
    """
    from neolab.quant.mount import move_qt_weights

    streamed = set(stream_attrs)
    for name, child in list(model.named_children()):
        if name in streamed:
            continue
        child.to(device)
        move_qt_weights(child, device)
    for p in model.parameters(recurse=False):     # 根挂参数（如 Z-Image 的 pad token）
        p.data = p.data.to(device)
    for b in model.buffers(recurse=False):
        b.data = b.data.to(device)
    groups = []
    for name in stream_attrs:
        child = getattr(model, name)
        if isinstance(child, torch.nn.ModuleList):
            groups.extend(child)
        else:
            groups.append(child)
    return attach_streamed_groups(groups, device=device, buffer_device=buffer_device,
                                  prefetch=prefetch, pin_budget=pin_budget)