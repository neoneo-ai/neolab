"""ComfyUI 量化 safetensors -> 真 FP 权重（dequant 桥）+ 流式装载条目。

签名规则（header 解剖，reports/quant/anatomy.md）：
  <key>            基键，I8 码 / F8 码 / plain FP
  <key>.comfy_quant  U8 张量内 JSON {format, grid, convrot:{group}}
  <key>.weight_scale  F32 scale（tensorwise 标量或 rowwise）
dequant 复用 comfy_kitchen eager 实现（Apache，纯 torch，CPU 可跑）。
"""
import json
import queue
import threading
import warnings
from pathlib import Path

import torch

# f.read 返回的 bytes 是只读缓冲，torch 会警告"buffer 不可写"。这是私有副本、引擎从不原地写，
# 而每副模型 300+ 张量各刷一行会把 stderr 淹没 —— 只过滤这条精确消息，不屏蔽其它警告。
warnings.filterwarnings("ignore", message=r"The given buffer is not writable.*",
                        category=UserWarning)

from neolab.quant.header import (data_base, entry_span, grouped_weight_info, is_nvfp4_entry,
                                 layer_spec, nvfp4_full_precision_layers, parse_quant, quant_keys,
                                 quant_layers_meta, read_header, strip_model_prefix,
                                 strip_prefix_key)
from neolab.quant.sidecar import QUANT_SIDECAR, is_sidecar

DTYPES = {
    "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
    "F16": torch.float16, "BF16": torch.bfloat16,
    "F32": torch.float32, "F64": torch.float64,
    "I32": torch.int32, "I64": torch.int64,
}


def dequant_int8_weight(w, scale, convrot, group, out_dtype=torch.bfloat16, key=""):
    """int8 码 -> 真 FP：convrot 走逆变换，rowwise scale 广播到 [rows,1,...]。

    `iter_entries(dequant_int8=True)` 与 `dequant_group` 共用这一份口径（请求档 bf16
    要把 int8 权重反量化成 bf16 前向，与 header 反量化必须逐位同一路数）。
    """
    from comfy_kitchen.backends.eager.quantization import (
        dequantize_int8_convrot_weight,
        dequantize_int8_simple,
    )

    if scale.numel() != 1 and scale.numel() == w.shape[0]:
        # rowwise scale 存 [rows]，广播需 [rows,1,...]
        scale = scale.reshape(w.shape[0], *(1,) * (w.dim() - 1))
    if convrot:
        if not group:
            raise ValueError(f"convrot without group size on {key}")
        return dequantize_int8_convrot_weight(w, scale, group).to(out_dtype)
    return dequantize_int8_simple(w, scale).to(out_dtype)


def dequant_nvfp4(qdata, block_scale, global_scale, out_dtype=torch.bfloat16):
    """nvfp4（E2M1）码 -> 真 FP：逐 16 格 fp8 block scale + 逐张量全局 scale。

    直挂走 `quant/mount.py:qt_nvfp4_from`（Blackwell fp4 核）；这一条是反量化档
    （`keep_nvfp4=False`）与层表 `full_precision_matrix_mult` 那些层的落点。
    """
    import comfy_kitchen as ck

    return ck.dequantize_nvfp4(qdata.contiguous(), global_scale.reshape(()).float(),
                               block_scale, out_dtype)


def dequant_w4a4_weight(qdata, scale, convrot_groupsize=256, out_dtype=torch.bfloat16, key=""):
    """convrot_w4a4 码 -> 真 FP：打包 int4（`[rows, cols/2]` 的 I8）+ 逐行 scale + 逆 Hadamard。

    直挂走 `quant/mount.py:qt_w4a4_from`（comfy_kitchen 的 int4 核，sm_75 起）。
    `quant_group_size` 钉 64：int4 MMA 核只吃 64 列一组（comfy_kitchen 的硬约束）。
    """
    from comfy_kitchen import dequantize_convrot_w4a4_weight

    return dequantize_convrot_w4a4_weight(
        qdata.contiguous(), scale.float(), convrot_groupsize=int(convrot_groupsize or 256),
        quant_group_size=64, output_dtype=torch.float32).to(out_dtype)


def dequant_w4a8_weight(qdata, s_rel, s_channel, codebook=None, correction=None,
                        group_size=16, convrot_groupsize=256, out_dtype=torch.bfloat16):
    """asym_w4a8_int8 码 -> 真 FP：打包 int4 + 逐组相对 scale + 逐行 scale + 16 级码表。

    直挂走 `quant/mount.py:qt_w4a8_from`（comfy_kitchen 的分组 int4/int8 核，sm_80 起）。
    """
    from comfy_kitchen.tensor.w4a8_int8 import dequantize_w4a8_int8_weight

    return dequantize_w4a8_int8_weight(
        qdata.contiguous(), s_rel, s_channel.float(), codebook=codebook, correction=correction,
        group_size=int(group_size or 16), convrot_groupsize=int(convrot_groupsize or 256),
        output_dtype=torch.float32).to(out_dtype)


# ComfyUI-QuantFunc 的运行时码制（真机 `MiniMaxH3/turbo/minimax_h3_ref2va_8steps_quantfunc_int4_r128`）：
# 权重是 `qweight` + `proj_up/proj_down`（rank-128 残差）+ `smooth_factor` + `wgsums/wscales`，
# 前向要 QuantFunc 那套运行时。本引擎没有它 —— 装载侧显式拒绝，不许静默读成 bf16 垃圾。
QUANTFUNC_SUFFIX = (".qweight", ".proj_up", ".proj_down", ".resq_vr", ".smooth_factor",
                    ".smooth_factor_orig", ".wgsums", ".wscales")


def is_quantfunc_key(key):
    return key.endswith(QUANTFUNC_SUFFIX)


def quantfunc_reject(path, header):
    """这发是 quantfunc 容器吗（`__metadata__.quantfunc_model_id`）？是就显式抛。"""
    meta = header.get("__metadata__", {})
    if "quantfunc_model_id" in meta:
        raise ValueError(
            f"quantfunc 码制无装载路：{Path(path).name} 是 ComfyUI-QuantFunc 的运行时容器"
            f"（quantfunc_model_id={meta['quantfunc_model_id']}），需要 qweight/proj_up/"
            f"smooth_factor 那套运行时；本引擎只认 comfy_quant/层表系码制")


def dequant_group(mm_read, header, key, out_dtype=torch.bfloat16):
    """单组反量化：自动识别 plain / int8 convrot / int8 tensorwise / fp8_scaled / nvfp4 /
    convrot_w4a4 / asym_w4a8_int8 / w6a8_int8。"""
    base = key.removesuffix(".weight")
    layers = quant_layers_meta(header)
    quant_key, scale_key = quant_keys(header, key)
    quant = None
    if quant_key is not None:
        quant = json.loads(bytes(mm_read(quant_key).tolist()).decode("utf-8"))
    spec = quant or layer_spec(header, key, layers)
    if base + ".weight_s_rel" in header:
        packed = grouped_weight_info(header, key, spec)
        return dequant_w4a8_weight(
            mm_read(key), mm_read(base + ".weight_s_rel"), mm_read(base + ".weight_s_channel"),
            codebook=(mm_read(base + ".weight_codebook").float()
                      if base + ".weight_codebook" in header else None),
            correction=(mm_read(base + ".weight_correction").float()
                        if base + ".weight_correction" in header else None),
            group_size=packed["group_size"],
            convrot_groupsize=spec.get("convrot_groupsize", 256), out_dtype=out_dtype)
    if is_nvfp4_entry(header, key):
        return dequant_nvfp4(mm_read(key), mm_read(base + ".weight_scale"),
                             mm_read(base + ".weight_scale_2"), out_dtype)
    w = mm_read(key)
    if quant is None:
        # 层表系 int8（无逐键 `.comfy_quant`，scale 挂在去 `.weight` 的前缀上）：
        # 真机 10Eros 两发实测。旧口径在这里把 I8 码直接 `.to(bf16)` = 逐位错值。
        if base + ".weight_scale" in header:
            spec = layer_spec(header, key, layers)
            scale = mm_read(base + ".weight_scale").float()
            fmt = spec.get("format", "")
            if fmt.startswith("int8") or w.dtype == torch.int8:
                return dequant_int8_weight(w, scale, bool(spec.get("convrot")),
                                           int(spec.get("convrot_groupsize", 0)), out_dtype, key)
            return (w.float() * scale.reshape(-1)[0]).to(out_dtype)
        return w.to(out_dtype)
    fmt, convrot, group = parse_quant(quant)
    scale = mm_read(scale_key).float()
    if fmt.startswith("nvfp4"):
        if base + ".weight_scale_2" not in header:
            raise ValueError(f"nvfp4 without weight_scale_2 on {key}")
        return dequant_nvfp4(w, scale, mm_read(base + ".weight_scale_2"), out_dtype)
    if fmt == "convrot_w4a4":
        return dequant_w4a4_weight(w, scale, group, out_dtype, key)
    if fmt.startswith("int8"):
        return dequant_int8_weight(w, scale, convrot, group, out_dtype, key)
    if fmt == "fp8_scaled" or w.dtype == torch.float8_e4m3fn:
        return (w.float() * scale.reshape(-1)[0]).to(out_dtype)
    raise ValueError(f"unsupported quant format {fmt} on {key}")


# ---------------- iter_entries 的 reader 线程装载流水 ----------------
# 装载原本是「读一段、反序列化/挂载一段」串行：25 GiB 的 TE 侧句柄顺序读实测 3.67 GiB/s，
# 整段装载却要 14.9 s —— IO 与主线程的活（json 解析、frombuffer、家族挂载）不重叠。
# 这里把读搬进 daemon 线程：按「基键 + 附属键」分组取字节，主线程仍按 header 基键序消费，
# 产出序列与顺序读逐位一致。字节级流控（`_ByteGate`）把在途队列钉在 1 GiB，
# reader 线程不会抢跑把整副读进内存。

_READER_LIMIT = 1 << 30        # 队列里「已读未消费」字节的封顶（1 GiB）
_READER_JOIN = 5.0             # stop 后主线程等 reader 线程退场的上限（秒）


class _ReaderStopped(Exception):
    """主线程已退场（生成器被 close/抛错）：reader 线程据此安静退出，不再往队列放东西。"""


class _ByteGate:
    """字节级流控：reserve 等空间、release 还空间、stop 唤醒所有等待者退出。

    `reserve` 在队列空时恒放行一组 —— 单组可以大于封顶，不放行就死锁：
    主线程没 bundle 可消费，reader 线程没空间可读。
    """

    def __init__(self, limit):
        self._cond = threading.Condition()
        self._limit = limit
        self._used = 0
        self._queued = 0
        self._stopped = False

    def reserve(self, nbytes):
        with self._cond:
            while self._queued and self._used + nbytes > self._limit and not self._stopped:
                self._cond.wait()
            if self._stopped:
                raise _ReaderStopped()
            self._used += nbytes
            self._queued += 1

    def release(self, nbytes):
        with self._cond:
            self._used -= nbytes
            self._queued -= 1
            self._cond.notify_all()

    def stop(self):
        with self._cond:
            self._stopped = True
            self._cond.notify_all()


def _read_plan(header, keys):
    """读取计划分组：每个基键一组 = 基键 + 它的量化附属键（组内按 offset 排序）。

    附属键不都排在基键之前（TE 侧实测 sidecar→基键 offset 差最大 ~27 GB），整副文件
    靠不住纯顺序读；按键归属分组，组内成员顺序读、组间跳转。
    """
    plan = []
    for k in keys:
        base = k.removesuffix(".weight")
        names = {k}
        for sfx in QUANT_SIDECAR:
            for cand in (k + sfx, base + sfx):
                if cand in header:
                    names.add(cand)
        members, total = [], 0
        for name in names:
            s, e = entry_span(header[name])
            members.append((name, s, e))
            total += e - s
        members.sort(key=lambda m: m[1])
        plan.append((k, members, total))
    return plan


def _read_worker(path, plan, off0, gate, bundles):
    """reader 线程：独占文件句柄，按计划取字节组放进队列 —— `(group, None)` / `(None, exc)`。

    任何异常原样送回主线程重抛（不静默降级）；短读（文件截断）显式抛 OSError；
    正常读完放 `(None, None)`。顺序 IO 口径沿用此前实测：Windows 句柄顺序读 3.67 GiB/s
    快于 mmap 逐段切片（~1.3 GiB/s）；直读 pinned 实测更慢（ReadFile→锁页比 page-cache
    读慢），不走。
    """
    try:
        with open(path, "rb") as f:
            for _k, members, nbytes in plan:
                gate.reserve(nbytes)
                group = {}
                for key, s, e in members:
                    f.seek(off0 + s)
                    blob = f.read(e - s)
                    if len(blob) != e - s:
                        raise OSError(f"safetensors 截断：{key} 短读 "
                                      f"{len(blob)} != {e - s} 字节")
                    group[key] = blob
                bundles.put((group, None))
        bundles.put((None, None))
    except _ReaderStopped:
        pass
    except BaseException as exc:      # noqa: BLE001 - 主线程侧重抛，这里不处理
        bundles.put((None, exc))


def iter_entries(path, dtype=torch.bfloat16, keep_fp8=False, dequant_int8=False,
                 keep_nvfp4=False, strip_prefix=False, device=None, keep_int4=False):
    """流式产出条目，保留量化域（供 GPU int8/fp8/fp4 GEMM 直接用）：

      ("int8",  key, qdata int8, scale float, convrot, group)
      ("fp8",   key, qdata fp8, scale float)                  # 仅 keep_fp8=True
      ("nvfp4", key, qdata uint8, block_scale fp8, global_scale float)  # 仅 keep_nvfp4=True
      ("w4a4",  key, qdata int8, scale float, convrot_groupsize)        # 仅 keep_int4=True
      ("w4a8"/"w6a8", key, qdata int8, s_rel, s_channel, codebook, correction,
               group_size, convrot_groupsize)                           # 仅 keep_int4=True
      ("fp",    key, tensor dtype)                            # plain 或已反量化的量化码

    `dequant_int8=True`：int8 码也走反量化（请求档 bf16 = 反量化后前向，见家族 quant_formats）。
    `keep_nvfp4=False`：nvfp4 码反量化成 fp —— 层表 `full_precision_matrix_mult` 为真的层
    永远走这一条（ComfyUI 同口径：那些层用 fp 前向）。
    `keep_int4=True`：grouped 码（convrot_w4a4 / asym_w4a8_int8 / w6a8_int8）留在量化域，False 时反量化成 fp。
    `strip_prefix=True`：ComfyUI repack 的 `model.diffusion_model.` 前缀剥掉后产出键名
    （家族按裸键建模，见 `quant/header.py:strip_model_prefix`）。默认不剥：TE 侧键名
    （`model.*`）与 2.1 的键映射都吃原键形，全局剥会撞车。
    量化附属键（.comfy_quant/.weight_scale/.weight_scale_2/.weight_s_*）自动跳过。

    `.gguf` 容器交给 `quant/gguf.py:iter_gguf_entries`：Q8_0 码在容器件里**装载期重量化**
    成 int8_convrot（`int8_linear` 只吃标量/逐行 scale，逐 32 的 Q8_0 scale 直挂必抛），
    `device` 就是重量化的计算设备。

    quantfunc 容器（ComfyUI-QuantFunc）显式拒绝：本引擎没有那套运行时，读进来就是静默错值。

    装载走 reader 线程流水（见 `_ByteGate`/`_read_worker`）：产出序与顺序读逐位一致；
    截断文件显式抛 OSError，不静默降级。
    """
    if str(path).lower().endswith(".gguf"):
        from neolab.quant.gguf import iter_gguf_entries
        yield from iter_gguf_entries(path, dtype=dtype, dequant_int8=dequant_int8,
                                     device=device)
        return
    header = read_header(path)
    quantfunc_reject(path, header)
    keys = [k for k in header if k != "__metadata__" and not is_sidecar(k)]
    prefix = strip_model_prefix(keys)[1] if strip_prefix else ""
    # ComfyUI 官方 fp8_scaled / nvfp4 把量化表写在 __metadata__ 的层表里，没有逐键 .comfy_quant
    layers = quant_layers_meta(header)
    full_fp = nvfp4_full_precision_layers(header)
    # reader 线程流水装载：IO 取下一组字节的同时，主线程反序列化/挂载当前组；
    # 产出序 = header 基键序，与顺序读逐位一致（sha 级对账不受影响）。
    plan = _read_plan(header, keys)
    off0 = data_base(path)
    gate = _ByteGate(_READER_LIMIT)
    bundles = queue.Queue()
    prod = threading.Thread(target=_read_worker, args=(path, plan, off0, gate, bundles),
                            daemon=True, name="neolab-quant-reader")
    prod.start()
    try:
        for k, _members, nbytes in plan:
            group, err = bundles.get()
            if err is not None:
                raise err

            def read(key, _group=group):
                info = header[key]
                t = torch.frombuffer(_group[key], dtype=DTYPES[info["dtype"]])
                return t.reshape(list(info["shape"]))

            try:
                key = strip_prefix_key(k, prefix)
                base = k.removesuffix(".weight")
                quant_key, scale_key = quant_keys(header, k)
                quant = None
                if quant_key is not None:
                    quant = json.loads(bytes(read(quant_key).tolist()).decode("utf-8"))
                if base + ".weight_s_rel" in header:
                    spec = quant or layer_spec(header, k, layers)
                    packed = grouped_weight_info(header, k, spec)
                    w = read(k)
                    s_rel, s_ch = read(base + ".weight_s_rel"), read(base + ".weight_s_channel")
                    cb = (read(base + ".weight_codebook").float()
                          if base + ".weight_codebook" in header else None)
                    corr = (read(base + ".weight_correction").float()
                            if base + ".weight_correction" in header else None)
                    gs = packed["group_size"]
                    cg = int(spec.get("convrot_groupsize", 256))
                    if keep_int4:
                        kind = "w6a8" if packed["bits"] == 6 else "w4a8"
                        yield (kind, key, w, s_rel, s_ch, cb, corr, gs, cg)
                    else:
                        yield ("fp", key, dequant_w4a8_weight(w, s_rel, s_ch, cb, corr,
                                                               gs, cg, dtype))
                    continue
                if is_nvfp4_entry(header, k):
                    # nvfp4：全局 scale 在 `.weight_scale_2`，`weight_scale` 是逐 16 格 block scale
                    w = read(k)
                    block, glob = read(base + ".weight_scale"), read(base + ".weight_scale_2")
                    if keep_nvfp4 and base not in full_fp:
                        yield ("nvfp4", key, w, block, glob)
                    else:
                        yield ("fp", key, dequant_nvfp4(w, block, glob, dtype))
                    continue
                if quant_key is None:
                    # fp8_scaled / 层表系 int8 没有逐键 .comfy_quant，scale 挂在去 `.weight` 的前缀上
                    if base + ".weight_scale" in header:
                        spec = layer_spec(header, k, layers)
                        fmt = spec.get("format", "float8_e4m3fn")
                        w, scale = read(k), read(base + ".weight_scale").float()
                        if fmt.startswith("int8") or w.dtype == torch.int8:
                            conv = bool(spec.get("convrot"))
                            group = int(spec.get("convrot_groupsize", 0))
                            if dequant_int8:
                                yield ("fp", key, dequant_int8_weight(w, scale, conv, group,
                                                                       dtype, k))
                            else:
                                yield ("int8", key, w, scale, conv, group)
                            continue
                        if keep_fp8 and fmt == "float8_e4m3fn":
                            yield ("fp8", key, w, scale)
                        else:
                            yield ("fp", key, (w.float() * scale.reshape(-1)[0]).to(dtype))
                        continue
                    # 无量化附属键的 plain 张量：`keep_fp8` 时让 **fp8 码直存**（E4M3、无 scale
                    # 附属键，ComfyUI 生态一批 `..._fp8.safetensors` 是这一形）留在量化域，
                    # scale 恒 1 —— 请求档 fp8 要的就是"权重常驻 = 码字节"，不展开成 bf16。
                    # 只针对 `.weight`：fp8 直存件里的 bias 也是 F8_E4M3，落 Parameter 要反成 bf16
                    # （量化域挂载只允许 weight，`quant/mount.py:attach_qt` 会直接拒 bias）。
                    plain = read(k)
                    if keep_fp8 and k.endswith(".weight") and plain.dtype == torch.float8_e4m3fn:
                        yield ("fp8", key, plain, torch.ones((), dtype=torch.float32))
                        continue
                    yield ("fp", key, plain.to(dtype))
                    continue
                fmt, convrot, group = parse_quant(quant)
                w = read(k)
                scale = read(scale_key).float()
                if fmt.startswith("nvfp4"):
                    if base + ".weight_scale_2" not in header:
                        raise ValueError(f"nvfp4 without weight_scale_2 on {k}")
                    glob = read(base + ".weight_scale_2")
                    if keep_nvfp4 and base not in full_fp:
                        yield ("nvfp4", key, w, scale, glob)
                    else:
                        yield ("fp", key, dequant_nvfp4(w, scale, glob, dtype))
                elif fmt == "convrot_w4a4":
                    if keep_int4:
                        yield ("w4a4", key, w, scale, int(group or 256))
                    else:
                        yield ("fp", key, dequant_w4a4_weight(w, scale, group, dtype, k))
                elif fmt.startswith("int8"):
                    if dequant_int8:
                        yield ("fp", key, dequant_int8_weight(w, scale, convrot, group, dtype, k))
                    else:
                        yield ("int8", key, w, scale, convrot, group)
                elif keep_fp8:
                    yield ("fp8", key, w, scale)
                else:
                    yield ("fp", key, (w.float() * scale.reshape(-1)[0]).to(dtype))
            finally:
                gate.release(nbytes)
    finally:
        gate.stop()
        prod.join(timeout=_READER_JOIN)


def iter_weights(path, out_dtype=torch.bfloat16, strip_prefix=False):
    """流式产出 (基键, 真 FP 权重)；量化附属键自动跳过（见 `quant/sidecar.py`）。

    `strip_prefix=True` 与 `iter_entries` 同一条规则：整副键同前缀时剥掉 ComfyUI
    repack 的 `model.diffusion_model.`（家族按裸键建模），默认不剥（TE 侧吃原键形）。
    """
    header = read_header(path)
    quantfunc_reject(path, header)
    keys = [k for k in header if k != "__metadata__" and not is_sidecar(k)]
    prefix = strip_model_prefix(keys)[1] if strip_prefix else ""
    with open(path, "rb") as f:
        off0 = data_base(path)
        def read(k):
            info = header[k]
            s, e = info["data_offsets"]
            # 顺序读（同 iter_entries）：句柄顺序读 > Windows mmap 逐段切片。
            f.seek(off0 + s)
            t = torch.frombuffer(f.read(e - s), dtype=DTYPES[info["dtype"]])
            return t.reshape(list(info["shape"]))

        try:
            for k in keys:
                yield strip_prefix_key(k, prefix), dequant_group(read, header, k, out_dtype)
        finally:
            f.close()
