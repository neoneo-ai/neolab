"""挂载基座（docs/architecture.md §2）：空壳构图 + 权重注入 + 量化直挂 + 常驻字节。

**不含任何模型知识** —— 只认「nn.Module + 目标参数名 + 张量 / QuantizedTensor」。

此前这些原语住在 `load_h3.py`（H3 装载器）里、名字带下划线，`resident_bytes` 还住在
`load_dit_image.py`：于是 12 处跨模块私有 import（`_set_param` 被 10 个模块借道）。
S2 公开化并迁到 `quant/`；`load_h3.py` / `load_dit_image.py` 保留旧名别名到 S4。
"""
import torch


def build_empty(ctor, device="cpu", dtype=torch.bfloat16, param_device=None):
    """meta 构造 + 只实体化参数。

    关键：`to_empty()` 会连 `__init__` 里算好的非持久 buffer（rope 的 inv_freq 等）
    一起清成未初始化内存，位置编码就变垃圾。这里用 accelerate 的
    `include_buffers=False` 让 buffer 保持真实初始值，再只给参数分配空存储。

    `param_device="meta"` 时参数**不实体化**（骨架零显存：7B 骨架构造期实测只涨 ~280 MiB
    CPU RSS，卡上零分配），由 `put_param` 与 `attach_qt` 逐张量落地。整副 bf16 骨架整块
    落卡 = 装载瞬态 ≈ 2x 常驻（reports/engine-core/families-api.md §4 的装载瞬态就是它，与反量化无关）。
    骨架走 meta 时 `dtype` 照样钉在参数声明上（meta 参数默认 float32，落参沿声明的
    dtype，不钉住就跑成 float32）。
    buffer 永远落 `device` 且保留 `__init__` 真值：骨架走 meta 时把 buffer 一起搬进
    meta，等于把 rope 清成垃圾（reports/h3/heartbeat.md 第 1 条同一个坑）。
    """
    from accelerate import init_empty_weights

    param_dev = param_device if param_device is not None else device
    materialize = torch.device(param_dev).type != "meta"
    with init_empty_weights(include_buffers=False):
        model = ctor()
    # meta 参数不能直接 .data 赋值（tensor type 不兼容），整对象替换
    for module in model.modules():
        for name, p in list(module._parameters.items()):
            if p is None or not p.is_meta:
                continue
            if materialize:
                module._parameters[name] = torch.nn.Parameter(
                    torch.empty(p.shape, dtype=dtype, device=param_dev),
                    requires_grad=p.requires_grad)
            elif p.dtype != dtype:
                # 骨架不实体化时也要把 dtype 钉住：meta 参数默认 float32，而 `put_param`
                # 落参时沿目标参数声明的 dtype——不钉住就会把 bf16 请求跑成 float32 权重
                module._parameters[name] = torch.nn.Parameter(
                    torch.empty(p.shape, dtype=dtype, device="meta"),
                    requires_grad=p.requires_grad)
        # buffer 保留 __init__ 计算值，但设备要跟随（decode 里 rope 用得到）
        for name, buf in list(module._buffers.items()):
            if buf is not None and buf.device.type != torch.device(device).type:
                module._buffers[name] = buf.to(device)
    return model


def module_and_name(model, target):
    """目标参数名 "a.b.weight" -> (子模块, 参数名)。"""
    parts = target.split(".")
    mod_path, pname = ".".join(parts[:-1]), parts[-1]
    return (model.get_submodule(mod_path) if mod_path else model), pname


def set_param(model, target, tensor):
    """把张量写进目标 Parameter（形状/类型显式失败，不静默 reshape）。

    meta 参数直接拒：`copy_` 在 meta 上**静默成功**（实测不写任何存储），骨架走 meta 时
    走这条路等于参数留在 meta 而 `injected` 已记账——strict 抓不到，`.to(device)` 才炸。
    骨架侧落参一律用 `put_param`。
    """
    module, pname = module_and_name(model, target)
    param = getattr(module, pname, None)
    if param is None:
        raise KeyError(f"target {target} not found")
    if not torch.is_tensor(param):
        raise KeyError(f"target {target} is not a parameter: {type(param).__name__}")
    if param.is_meta:
        raise TypeError(f"{target}: 目标参数在 meta 上（无存储，copy_ 静默无效），"
                        f"骨架侧落参用 put_param")
    if param.shape != tensor.shape:
        raise ValueError(f"{target}: shape {tuple(tensor.shape)} != {tuple(param.shape)}")
    param.data.copy_(tensor.reshape(param.shape).to(param.dtype))


def put_param(model, target, tensor, dtype=None, requires_grad=None):
    """把目标 Parameter 整体换成真张量（骨架在 meta 上时唯一的落参路径）。

    `set_param` 走 `param.data.copy_()`，meta 上没有存储、copy_ 只会静默无效；这里沿目标
    参数声明的 shape/dtype 建真 Parameter 落 tensor 所在设备。骨架不实体化
    （`build_empty(param_device="meta")`）时逐张量落地，装载瞬态 = 单张量，不是整副 bf16 骨架。
    dtype 默认取目标参数声明的 dtype（骨架侧 config 说了算）；requires_grad 默认继承
    目标参数。
    """
    module, pname = module_and_name(model, target)
    param = getattr(module, pname, None)
    if param is None:
        raise KeyError(f"target {target} not found")
    if not torch.is_tensor(param):
        raise KeyError(f"target {target} is not a parameter: {type(param).__name__}")
    if param.shape != tensor.shape:
        raise ValueError(f"{target}: shape {tuple(tensor.shape)} != {tuple(param.shape)}")
    out = tensor.to(dtype if dtype is not None else param.dtype)
    module._parameters[pname] = torch.nn.Parameter(
        out, requires_grad=param.requires_grad if requires_grad is None else requires_grad)


def attach_qt(model, target, qt):
    """把 QuantizedTensor 挂成 Linear.weight（非 Parameter 属性，F.linear 走 int8 核）。"""
    module, pname = module_and_name(model, target)
    if pname != "weight":
        raise KeyError(f"int8 target must be weight, got {target}")
    if pname in module._parameters:
        del module._parameters[pname]
    module.weight = qt


def qt_from(qdata, scale, dtype, convrot=True, group=256):
    """int8 码 + scale -> comfy_kitchen QuantizedTensor（TensorWiseINT8Layout）。"""
    from comfy_kitchen.tensor.base import QuantizedTensor
    from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

    if scale.dim() == 1 and scale.numel() == qdata.shape[0]:
        scale = scale.reshape(-1, 1)  # Params 约定 [rows,1]
    params = TensorWiseINT8Layout.Params(
        scale=scale, orig_dtype=dtype, orig_shape=tuple(qdata.shape),
        is_weight=True, convrot=convrot, convrot_groupsize=group)
    return QuantizedTensor(qdata.contiguous(), "TensorWiseINT8Layout", params)


def move_qt_weights(module, device):
    """把模块树里的 QuantizedTensor 权重搬到 device（module.to() 不会动它们）。"""
    from comfy_kitchen.tensor.base import QuantizedTensor

    target = torch.device(device)
    for m in module.modules():
        w = m.__dict__.get("weight")
        if isinstance(w, QuantizedTensor) and w.device != target:
            m.weight = w.to(device)


def _to_cpu_pinned(tensor, pin):
    """张量落 CPU：页锁定优先（非阻塞上传吃它才有带宽），配额不足退非锁定。"""
    out = tensor.detach().to("cpu")
    if pin:
        try:
            out = out.pin_memory()
        except (RuntimeError, NotImplementedError):
            pin = False
    return out, pin


# 宿主影子表（pinned CPU 常驻缓冲，按参数名挂在模块上）：驻留政策在 CPU 侧的"账"与"复用面"。
# 为什么需要它：`p.data.to("cpu").pin_memory()` 每搬一次都要重新分配 + 重新页锁定，而搬回卡上时
# `p.data.to(device)` 会把那份 pinned 缓冲变成垃圾 —— 连发出图时每发都要重付一次"分配 + 页锁定 +
# 拷贝"。影子表把缓冲留住：落 CPU = `shadow.copy_(p)`（一次拷贝），升回 = 从 pinned 缓冲异步上传，
# 下一发再落时还是同一块内存。释放只走 `drop_host_shadow`（角色真正卸掉 / 会话卸载时）。
HOST_SHADOW_ATTR = "_neolab_host_shadow"


def _shadow_registry(model):
    reg = model.__dict__.get(HOST_SHADOW_ATTR)
    if not isinstance(reg, dict):
        reg = {}
        model.__dict__[HOST_SHADOW_ATTR] = reg
    return reg


def host_shadow_bytes(model):
    """宿主影子缓冲的字节数（pinned 常驻 CPU 内存 —— CPU 侧驻留成本要能被读到）。"""
    return sum(int(t.numel()) * int(t.element_size()) for t in _shadow_registry(model).values())


def drop_host_shadow(model):
    """释放宿主影子缓冲（驻留档落 "off" / 会话卸载时）：页锁定内存要还给系统。返回释放字节。"""
    reg = _shadow_registry(model)
    freed = host_shadow_bytes(model)
    reg.clear()
    return freed


def module_to_cpu(model, pin=True):
    """整模块落 CPU 常驻（参数 / buffer / 直挂 QuantizedTensor），失败整发回滚。

    驻留政策的落地动作（`engine/session.py:keep_role`）：条件塔 / DiT 编完不落盘重读，而是留在
    CPU 等下一发升回卡上。`QuantizedTensor.to("cpu")` 已探针验真（int8 直挂码可落 CPU），
    所以 int8 档的 4.2 GiB 常驻走得通。pinned 失败（Windows 页锁定配额）退非锁定，
    量化件落不了 CPU 就整发回滚 —— 绝不留在"半卡半 CPU"的中间态。

    **宿主影子复用**（M21 批次 3）：普通参数/buffer 落 CPU 走 `HOST_SHADOW_ATTR` 里那块常驻
    pinned 缓冲（同形状同 dtype 就原地 `copy_`），所以第二次、第三次落 CPU 不再重新分配、
    不再重新页锁定 —— 连发出图时每发的"落 CPU → 升回"只付两次纯拷贝。
    返回 `(moved, pinned)`。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor

    undo, pinned = [], pin
    shadows = _shadow_registry(model)
    try:
        for module in model.modules():
            weight = module.__dict__.get("weight")
            if isinstance(weight, QuantizedTensor):
                moved = weight.to("cpu")
                if torch.device(moved.device).type != "cpu":
                    raise RuntimeError("QuantizedTensor 落不到 CPU")
                module.weight = moved
                undo.append((module, "weight", weight))
        for name, p in list(model.named_parameters()):
            old = p.data
            shadow = shadows.get(name)
            if (isinstance(shadow, torch.Tensor) and shadow.shape == old.shape
                    and shadow.dtype == old.dtype and (not pin or shadow.is_pinned())):
                shadow.copy_(old)          # 复用常驻 pinned 缓冲：一次拷贝，不重新页锁定
                moved = shadow
            else:
                moved, pinned = _to_cpu_pinned(old, pinned)
                if pin and pinned and moved.is_pinned():
                    shadows[name] = moved
            p.data = moved
            undo.append((p, "data", old))
        for name, b in list(model.named_buffers()):
            old = b.data
            shadow = shadows.get(name)
            if (isinstance(shadow, torch.Tensor) and shadow.shape == old.shape
                    and shadow.dtype == old.dtype and (not pin or shadow.is_pinned())):
                shadow.copy_(old)
                moved = shadow
            else:
                moved, pinned = _to_cpu_pinned(old, pinned)
                if pin and pinned and moved.is_pinned():
                    shadows[name] = moved
            b.data = moved
            undo.append((b, "data", old))
        return True, pinned
    except (RuntimeError, TypeError, NotImplementedError):
        for target, attr, old in undo:
            setattr(target, attr, old)
        return False, False


def module_to_device(model, device, non_blocking=True):
    """把 `module_to_cpu` 落下的模块升回目标设备（pinned + 非阻塞上传）。"""
    target = torch.device(device)
    move_qt_weights(model, target)
    for p in model.parameters():
        if p.data.device != target:
            p.data = p.data.to(target, non_blocking=non_blocking)
    for b in model.buffers():
        if b.data.device != target:
            b.data = b.data.to(target, non_blocking=non_blocking)


def same_device(a, b):
    """`cuda` 与 `cuda:0` 是同一个设备（`torch.device` 的 `==` 会判不等，别拿它当判据）。"""
    da, db = torch.device(a), torch.device(b)
    if da.type != db.type:
        return False
    return db.index is None or da.index == db.index


def module_on_device(model, device):
    """模块是不是**整副**都在目标设备上（含直挂 QuantizedTensor）。

    驻留判据要用它：角色本来就在卡上时，"留在卡上"这套动作**零分配**，不该拿
    "空闲显存够不够再装一份"去门控（M21 批次 3 实测：bf16 档就是这么被误降级的）。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor

    for p in model.parameters():
        if not p.is_meta and not same_device(p.data.device, device):
            return False
    for b in model.buffers():
        if not same_device(b.data.device, device):
            return False
    for mod in model.modules():
        w = mod.__dict__.get("weight")
        if isinstance(w, QuantizedTensor) and not same_device(w.device, device):
            return False
    return True



def tensor_blob_bytes(obj):
    """QuantizedTensor 内部张量（qdata/scales 列表等）的字节数（常驻显存口径）。"""
    total = 0
    for value in vars(obj).values():
        if torch.is_tensor(value):
            total += value.numel() * value.element_size()
        elif isinstance(value, (list, tuple)):
            for item in value:
                if torch.is_tensor(item):
                    total += item.numel() * item.element_size()
    return total


def resident_bytes(model):
    """常驻字节：Parameter + 直挂 QuantizedTensor（含量化附属）。int8 直挂时远小于 bf16 展开。

    meta 参数无存储、不计数：骨架走 meta 时把 meta 参数按体积计入，等于把装载瞬态
    读成常驻（`session.py` 的预算门与 metrics 的 resident_bytes 都吃这个数）。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor

    total = sum(p.numel() * p.element_size() for p in model.parameters() if not p.is_meta)
    for mod in model.modules():
        weight = mod.__dict__.get("weight")
        if isinstance(weight, QuantizedTensor):
            total += tensor_blob_bytes(weight)
        elif torch.is_tensor(weight) and not isinstance(weight, torch.nn.Parameter):
            total += weight.numel() * weight.element_size()
    return total


def qt_nvfp4_from(qdata, block_scale, global_scale, dtype):
    """nvfp4 码直挂：E2M1 码 + 逐 16 格 fp8 block scale + 逐张量全局 scale（`TensorCoreNVFP4Layout`）。

    文件侧的 `qdata` 是打包存储（`[rows, cols/2]` uint8），逻辑形状由 layout 反推
    （`get_logical_shape_from_storage`）：`QuantizedTensor.shape` 就是骨架参数声明的形状，
    `F.linear` 走 comfy_kitchen 的 fp4 核（要求 Blackwell：`nvfp4_supported()` 先判，
    非 Blackwell 显式失败，不静默反量化 —— 12.1B 反量化成 bf16 是 24 GiB 级）。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor
    from comfy_kitchen.tensor.nvfp4 import TensorCoreNVFP4Layout

    logical = TensorCoreNVFP4Layout.get_logical_shape_from_storage(tuple(qdata.shape))
    params = TensorCoreNVFP4Layout.Params(
        scale=global_scale.reshape(()).float(), orig_dtype=dtype, orig_shape=logical,
        block_scale=block_scale)
    return QuantizedTensor(qdata.contiguous(), "TensorCoreNVFP4Layout", params)


def qt_fp8_from(qdata, scale, dtype):
    """fp8 码直挂：E4M3 权重留在量化域，`F.linear` 走 comfy_kitchen 的 fp8 核
    （`TensorCoreFP8Layout`）。

    `scale` 对 plain fp8 件恒 1（`iter_entries` 给的一标量），`fp8_scaled` 件给逐张量 scale。
    能直挂就不展开：反量化成 bf16 只是把尺寸翻倍换一次前向档。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor
    from comfy_kitchen.tensor.fp8 import TensorCoreFP8Layout

    params = TensorCoreFP8Layout.Params(scale=scale.reshape(-1)[0].float().to("cpu"),
                                        orig_dtype=dtype, orig_shape=tuple(qdata.shape))
    return QuantizedTensor(qdata.contiguous(), "TensorCoreFP8Layout", params)


def nvfp4_supported():
    """本机能不能跑 nvfp4 直挂（`MIN_SM_VERSION = (10, 0)`：Blackwell 起）。"""
    from comfy_kitchen.tensor.nvfp4 import TensorCoreNVFP4Layout

    return TensorCoreNVFP4Layout.supports_fast_matmul()


def qt_w4a4_from(qdata, scale, dtype, convrot_groupsize=256, quant_group_size=64):
    """convrot_w4a4 码直挂：打包 int4（`[rows, cols/2]` 的 I8）+ 逐行 scale。

    逻辑形状 = `[rows, cols*2]`（`TensorCoreConvRotW4A4Layout`，int4 核，sm_75 起）：
    骨架按逻辑形状建模，`F.linear` 走 comfy_kitchen 的 int4 MMA（内部做激活侧 Hadamard 旋转）。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor
    from comfy_kitchen.tensor.convrot_w4a4 import TensorCoreConvRotW4A4Layout

    params = TensorCoreConvRotW4A4Layout.Params(
        scale=scale.float().reshape(-1), orig_dtype=dtype,
        orig_shape=(int(qdata.shape[0]), int(qdata.shape[1]) * 2),
        convrot_groupsize=int(convrot_groupsize or 256),
        quant_group_size=int(quant_group_size or 64), linear_dtype="int4")
    return QuantizedTensor(qdata.contiguous(), "TensorCoreConvRotW4A4Layout", params)


def qt_w4a8_from(qdata, s_rel, s_channel, codebook=None, correction=None, dtype=torch.bfloat16,
                 group_size=16, convrot_groupsize=256):
    """asym_w4a8_int8 / w6a8_int8 码直挂：打包权重 + 逐组相对 scale + 逐行 scale。

    逻辑形状由 `s_rel` 的分组数和 `group_size` 还原；4/6 bit 都共用同一 layout。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor
    from comfy_kitchen.tensor.w4a8_int8 import AsymW4A8Int8Layout

    group_size = int(group_size or 16)
    logical_k = int(s_rel.shape[1]) * group_size
    if logical_k <= 0:
        raise ValueError("packed weight has an empty scale grid")
    bits = (int(qdata.shape[1]) * 8) // logical_k
    if bits not in (4, 6) or logical_k * bits != int(qdata.shape[1]) * 8:
        raise ValueError("packed row width does not match W4A8/W6A8 geometry")
    if bits == 6 and (codebook is not None or correction is not None):
        raise ValueError("6-bit storage is uniform and symmetric")
    params = AsymW4A8Int8Layout.Params(
        scale=s_rel, s_channel=s_channel.float().reshape(-1),
        correction=(correction.float() if correction is not None else None),
        codebook=(codebook.float() if codebook is not None else None),
        group_size=group_size, convrot_groupsize=int(convrot_groupsize or 256),
        orig_dtype=dtype, orig_shape=(int(qdata.shape[0]), logical_k))
    return QuantizedTensor(qdata.contiguous(), "AsymW4A8Int8Layout", params)


def int4_supported():
    """本机能不能跑 int4 直挂（w4a4 = sm_75 起，w4a8 = sm_80 起；取严的那条 = sm_80）。"""
    from comfy_kitchen.tensor.convrot_w4a4 import TensorCoreConvRotW4A4Layout
    from comfy_kitchen.tensor.w4a8_int8 import AsymW4A8Int8Layout

    return (TensorCoreConvRotW4A4Layout.supports_fast_matmul()
            and AsymW4A8Int8Layout.supports_fast_matmul())


_NVFP4_W4A4 = False


def nvfp4_activation_quant_enabled():
    """W4A4 快路在不在位（`enable_nvfp4_activation_quant()` 装过就是真）。"""
    return _NVFP4_W4A4


def _is_nvfp4_qt(t):
    from comfy_kitchen.tensor.base import QuantizedTensor

    return isinstance(t, QuantizedTensor) and t._layout_cls == "TensorCoreNVFP4Layout"


def _nvfp4_w4a4_mm(a, b, n_out, bias, out_dtype):
    """`a @ b_logical`（b 是 nvfp4 权重码）走 fp4 核：激活侧现量化成 fp4。

    激活的逐张量 scale 按 amax 现算（与 `TensorCoreNVFP4Layout.quantize` 同一公式），
    全零激活把 scale 夹到 1e-12（除零会出 NaN）。核吃 16 对齐的填充，输出切回原形状。
    """
    import comfy_kitchen as ck
    from comfy_kitchen.float_utils import F4_E2M1_MAX, F8_E4M3_MAX
    from comfy_kitchen.tensor.nvfp4 import TensorCoreNVFP4Layout

    if _is_nvfp4_qt(a):
        a_qdata, scale_a, block_a = TensorCoreNVFP4Layout.get_plain_tensors(a)
        m = a._params.orig_shape[0]
    else:
        x = a.contiguous().reshape(-1, a.shape[-1])
        shape = tuple(x.shape)
        scale_a = torch.clamp(x.abs().amax().to(torch.float32) / (F8_E4M3_MAX * F4_E2M1_MAX),
                              min=1e-12)
        pad_16x = TensorCoreNVFP4Layout.get_padded_shape(shape) != shape
        a_qdata, block_a = ck.quantize_nvfp4(x, scale_a, pad_16x=pad_16x)
        m = shape[0]
    b_qdata, scale_b, block_b = TensorCoreNVFP4Layout.get_plain_tensors(b)
    out = ck.scaled_mm_nvfp4(a_qdata, b_qdata, tensor_scale_a=scale_a, tensor_scale_b=scale_b,
                             block_scale_a=block_a, block_scale_b=block_b,
                             bias=bias, out_dtype=out_dtype)
    return out[: m, : n_out]


def enable_nvfp4_activation_quant():
    """把 nvfp4 直挂的矩阵乘换成 W4A4 快路：激活侧现量化成 fp4 + `scaled_mm_nvfp4`。

    comfy_kitchen 的 fp4 核快路（`tensor/nvfp4.py`）要求**两个操作数都是 fp4 量化张量**：
    直挂只把权重挂成 `TensorCoreNVFP4Layout`，激活仍是 bf16，那一档每次矩阵乘都落
    `_handle_nvfp4_mm` 的反量化兜底（逐次把权重反量化成 bf16 再 mm）。真机
    `Krea2/NVFP4/krea2_turbo_nvfp4` 同尺寸（576x576 / 8 步 / seed 0）：装快路 **0.913 s/步**
    （`reports/M17_nvfp4_w4a4.json`，峰值 24.26 GiB），不装快路 **8.93 s/步**；int8 同尺寸
    基线 0.903 s/步（`reports/M17_packed_int8.json`，int8 核自己吃 bf16 激活的动态量化，
    不需要这一层）。首测那次的 49.9 s/步（`reports/M17_nvfp4.json`）是卡上有负载时测的，
    不作口径。

    钉在 `aten.mm` / `aten.addmm` 上（不是 `aten.linear`）：`F.linear(x, w)` 到 torch 分发层
    已经拆成 `mm(x, w.t())` / `addmm(bias, x, w.t())`，真机探针里 `aten.linear` 的 handler
    一次都不触发（comfy_kitchen 自己的 nvfp4 linear handler 同样吃不到）。口径与 ComfyUI 的
    nvfp4 前向一致（W4A4），代价是激活侧多一层 fp4 量化噪声，换来不再逐次反量化权重。
    进程级、幂等，只在 Blackwell 上装得成。
    """
    global _NVFP4_W4A4
    if _NVFP4_W4A4:
        return True
    if not nvfp4_supported():
        return False
    from comfy_kitchen.tensor.base import register_layout_op
    from comfy_kitchen.tensor.nvfp4 import TensorCoreNVFP4Layout

    for op, handler in ((torch.ops.aten.mm.default, _nvfp4_mm_w4a4),
                        (torch.ops.aten.addmm.default, _nvfp4_addmm_w4a4),
                        (torch.ops.aten.linear.default, _nvfp4_linear_w4a4)):
        register_layout_op(op, TensorCoreNVFP4Layout)(handler)
    _NVFP4_W4A4 = True
    return True


def _nvfp4_mm_w4a4(qt, args, kwargs):
    """`mm(激活, 权重.t())`：激活现量化进 fp4 核；形态不合就交回反量化兜底。"""
    from comfy_kitchen.tensor.base import dequantize_args

    a, b = args[0], args[1]
    if not _is_nvfp4_qt(b) or not getattr(b._params, "transposed", False) or not a.is_cuda:
        return torch.mm(*dequantize_args(args), **dequantize_args(kwargs))
    return _nvfp4_w4a4_mm(a, b, b._params.orig_shape[1], None, b._params.orig_dtype)


def _nvfp4_addmm_w4a4(qt, args, kwargs):
    """`addmm(bias, 激活, 权重.t())` = 带 bias 的线性：同上，beta/alpha 非 1 就退回。"""
    from comfy_kitchen.tensor.base import dequantize_args

    bias, a, b = args[0], args[1], args[2]
    if kwargs.get("beta", 1) != 1 or kwargs.get("alpha", 1) != 1:
        return torch.addmm(*dequantize_args(args), **dequantize_args(kwargs))
    if not _is_nvfp4_qt(b) or not getattr(b._params, "transposed", False) or not a.is_cuda:
        return torch.addmm(*dequantize_args(args), **dequantize_args(kwargs))
    return _nvfp4_w4a4_mm(a, b, b._params.orig_shape[1], bias, b._params.orig_dtype)


def _nvfp4_linear_w4a4(qt, args, kwargs):
    """`linear(激活, 权重, bias)` 直达时（torch.compile 等形态）的同一条快路。"""
    from comfy_kitchen.tensor.base import dequantize_args

    a, weight = args[0], args[1]
    bias = args[2] if len(args) > 2 else None
    if not _is_nvfp4_qt(weight) or getattr(weight._params, "transposed", False) \
            or not a.is_cuda:
        return torch.nn.functional.linear(*dequantize_args(args), **dequantize_args(kwargs))
    out = _nvfp4_w4a4_mm(a, weight, weight._params.orig_shape[0], bias,
                         kwargs.get("out_dtype", weight._params.orig_dtype))
    leading = tuple(a.shape[:-1])
    return out.reshape(*leading, out.shape[-1])
