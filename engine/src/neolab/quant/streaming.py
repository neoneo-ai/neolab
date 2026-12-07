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
"""
import torch


def _qt_in(group):
    """组内直挂的 QuantizedTensor 权重 [(module, qt)]。

    直挂量化码不是 Parameter，`module.to()` 搬不动它——上卡要逐条 `qt.to(device)`，
    回宿主时重新指回宿主那份（卡上副本交给分配器回收）。bf16 组没有 QT，返回空表。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor

    return [(m, m.__dict__["weight"]) for m in group.modules()
            if isinstance(m.__dict__.get("weight"), QuantizedTensor)]


def attach_streamed_groups(groups, device="cuda", buffer_device="cpu"):
    """给 `groups` 里每个模块挂 forward pre/post hook：算前上 `device`、算完回 `buffer_device`。

    返回 hook handle 列表（卸载 / 会话拆除时 `.remove()`）。bf16 组只搬 Parameter / buffer；
    int8 / fp8 / nvfp4 / int4 直挂组额外显式搬 QuantizedTensor。组内嵌套子模块的 QT 一并收
    （`group.modules()` 全子树）。

    输入 / 输出张量留在调用方设备（常驻小块产出的激活本就在卡上），hook 只搬权重。
    每发前向逐组上卡 / 归还，卡上副本用完即弃（缓存住就等于整副驻卡，流式失去意义）。
    """
    target = torch.device(device)
    per_group = {id(g): _qt_in(g) for g in groups}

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
    """卸掉 `attach_streamed_groups` 挂的 hook（会话拆除 / 角色释放时调）。"""
    for h in handles:
        h.remove()


def place_streaming(model, device, stream_attrs, buffer_device="cpu"):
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
    return attach_streamed_groups(groups, device=device, buffer_device=buffer_device)