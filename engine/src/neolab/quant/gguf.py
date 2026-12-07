r"""GGUF 容器读取：ComfyUI-GGUF 的扩散模型导出（纯张量容器）+ 装载期重量化。

四条实测事实（真机 `F:\models\diffusion_models\QwenImage2.1\qwen-image-2.1-Q8_0.gguf`）：
  1. **类型号会骗人**：写者把 Q8_0 声明成 8（标准 ggml 枚举里 8=Q2_K）、把 16 bit 声明成
     30（标准枚举里 30=Q4_0_4_8）。布局一律**按字节跨度认**：34 B/32 参数 = Q8_0、
     2 B/参数 = 16 bit、4 B/参数 = f32；类型号只进报错文本。
  2. **跨度含对齐填充**：每个张量的数据起点按 `general.alignment`（默认 32）对齐，
     跨度 = 真实尺寸 + 至多 align-1 的填充（实测 `attn.norm_k` 128 参数 = 136 B 码 +
     24 B 填充 = 跨度 160）。判布局用「跨度 - 尺寸 < align」，读数据只读尺寸。
  3. Q8_0 块内是「2 B fp16 scale 在前 + 32 B int8 在后」（实测反量化统计量正常）。
  4. GGUF 的 dims 是 ggml 序（ne[0] 最快变），torch 形状 = dims 反序 —— 与 q21 模板
     297/297 逐形状全等。

为什么必须重量化：我们的 int8 快路 `int8_linear` 只接受标量或逐行权重 scale
（`comfy_kitchen/backends/eager/quantization.py:1000`），Q8_0 是逐 32 参数一块
（7.115 B 参数 → 2.2 亿个 scale），直挂必抛。所以 Q8_0 走「反量化成 fp → Hadamard
旋转 → 逐行 int8」的装载期重量化，产物与原生 int8_convrot 文件同构，前向吃同一个
int8 核（速度/显存与原生 int8 同档）。K-quant（Q2_K/Q3_K/Q4_K/Q5_K/Q6_K）与 IQ 码显式拒绝。
"""
import struct
from pathlib import Path
from typing import NamedTuple

import torch

GGUF_MAGIC = b"GGUF"
ALIGN_DEFAULT = 32
Q8_0_BLOCK = 32   # 逐 32 参数一块
Q8_0_BYTES = 34   # 2B fp16 scale（在前）+ 32B int8
UNSUPPORTED_NOTE = ("只支持 Q8_0 与 16 bit 直存；K-quant（Q2_K/Q3_K/Q4_K/Q5_K/Q6_K）"
                    "与 IQ 码需要各自的反量化核，暂不接（报错里带跨度与类型号）")

_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
            10: "<Q", 11: "<q", 12: "<d"}


class GgufTensor(NamedTuple):
    name: str
    shape: tuple   # torch 序（GGUF dims 反序）
    type_id: int   # 写者声明的 ggml 类型号（只进报错，不作判据）
    offset: int    # 相对数据段起点
    span: int      # 字节跨度（含对齐填充，判布局用）
    size: int      # 真实字节尺寸（读数据用）
    layout: str    # "q8_0" | "bf16" | "f16" | "f32"


def _rstr(fh):
    n = struct.unpack("<Q", fh.read(8))[0]
    if n > (1 << 20):
        raise ValueError(f"GGUF 字符串长度异常：{n}")
    return fh.read(n).decode("utf-8", "replace")


def _read_value(fh, vtype, depth=0):
    """一条 KV 值（数组递归）：n_kv=0 的纯张量容器走不到这里，走到了也不能撞。"""
    if vtype == 8:
        return _rstr(fh)
    if vtype == 7:
        return struct.unpack("<B", fh.read(1))[0]
    if vtype == 9:
        elem = struct.unpack("<I", fh.read(4))[0]
        n = struct.unpack("<Q", fh.read(8))[0]
        if depth > 2 or n > (1 << 20):
            raise ValueError(f"GGUF KV 数组异常：elem {elem} n {n}")
        return [_read_value(fh, elem, depth + 1) for _ in range(n)]
    if vtype in _SCALARS:
        fmt = _SCALARS[vtype]
        return struct.unpack(fmt, fh.read(struct.calcsize(fmt)))[0]
    raise ValueError(f"GGUF KV 类型 {vtype} 不支持")


def _numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def _layout_of(shape, span, type_id, align, fname):
    """按字节跨度认布局（类型号只进报错）：跨度 = 尺寸 + 至多 align-1 的对齐填充。

    跨度对不上任何已知布局（含填充容差）= 显式拒绝，不猜。
    """
    numel = _numel(shape)
    cands = [("f16" if type_id == 1 else "bf16", numel * 2)]
    if numel % Q8_0_BLOCK == 0:
        cands.append(("q8_0", (numel // Q8_0_BLOCK) * Q8_0_BYTES))
    cands.append(("f32", numel * 4))
    for layout, size in cands:
        if 0 <= span - size < align:
            return layout, size
    raise ValueError(f"GGUF 张量 {fname} 的码制不支持：{shape} 声明类型号 {type_id}，"
                     f"跨度 {span} B / {numel} 参数（{span / max(numel, 1):.3f} B/参数，"
                     f"对齐 {align}）。{UNSUPPORTED_NOTE}")


def read_gguf_index(path):
    """解析张量表 -> (按 offset 排序的 GgufTensor 列表, 数据段起点)。"""
    path = Path(path)
    with open(path, "rb") as fh:
        head = fh.read(24)
        if head[:4] != GGUF_MAGIC:
            raise ValueError(f"不是 GGUF 容器：{path.name}")
        version = struct.unpack("<I", head[4:8])[0]
        n_tensors = struct.unpack("<Q", head[8:16])[0]
        n_kv = struct.unpack("<Q", head[16:24])[0]
        if version < 2:
            raise ValueError(f"GGUF 版本 {version} 不支持（只认 v2/v3 张量表）")
        align = ALIGN_DEFAULT
        for _ in range(n_kv):
            key = _rstr(fh)
            val = _read_value(fh, struct.unpack("<I", fh.read(4))[0])
            if key == "general.alignment" and isinstance(val, int):
                align = int(val)
        raw = []
        for _ in range(n_tensors):
            name = _rstr(fh)
            n_dims = struct.unpack("<I", fh.read(4))[0]
            dims = [struct.unpack("<Q", fh.read(8))[0] for _ in range(n_dims)]
            type_id = struct.unpack("<I", fh.read(4))[0]
            offset = struct.unpack("<Q", fh.read(8))[0]
            raw.append((name, tuple(reversed(dims)), type_id, offset))
        hdr_end = fh.tell()
    data_base = (hdr_end + align - 1) // align * align
    file_size = path.stat().st_size
    raw.sort(key=lambda c: c[3])
    out = []
    data_end = file_size - data_base   # 数据段末尾（最后一个张量的跨度终点）
    for i, (name, shape, type_id, offset) in enumerate(raw):
        nxt = raw[i + 1][3] if i + 1 < len(raw) else data_end
        span = nxt - offset
        layout, tsize = _layout_of(shape, span, type_id, align, f"{path.name}:{name}")
        out.append(GgufTensor(name, shape, type_id, offset, span, tsize, layout))
    return out, data_base


def gguf_shapes(path):
    """张量表 -> {裸键: torch 形状}（家族签名与装载层用；GGUF 导出是裸键，无前缀）。"""
    infos, _ = read_gguf_index(path)
    return {t.name: t.shape for t in infos}


def gguf_quant_form(path):
    """码制形态：有 Q8_0 码 -> `gguf_q8`（装载期重量化成 int8_convrot）；纯 16 bit -> `gguf_fp`。"""
    infos, _ = read_gguf_index(path)
    return "gguf_q8" if any(t.layout == "q8_0" for t in infos) else "gguf_fp"


def dequant_gguf(fh, data_base, t, dtype=torch.bfloat16):
    """单张量反量化成 fp：Q8_0 逐 32 块（scale 在前），16 bit / f32 直读。

    只读 `t.size` 字节 —— 跨度尾部是对齐填充，读进来会多出一截垃圾块。
    """
    fh.seek(data_base + t.offset)
    raw = fh.read(t.size)
    if t.layout == "q8_0":
        blk = _numel(t.shape) // Q8_0_BLOCK
        u = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        u = u[:blk * Q8_0_BYTES].reshape(blk, Q8_0_BYTES)
        scale = u[:, :2].contiguous().view(torch.float16).float().reshape(-1, 1)
        q = u[:, 2:].contiguous().view(torch.int8).float()
        return (q * scale).reshape(list(t.shape)).to(dtype)
    dt = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32}[t.layout]
    return torch.frombuffer(bytearray(raw), dtype=dt).reshape(list(t.shape)).to(dtype)


def gguf_entry_policy(t, convrot_group=256):
    """这张量是重量化直挂（"int8"）还是 fp 直通（"fp"）：

    - 非 Q8_0 源（16 bit / f32）：直通 —— 社区导出刻意把入口/norm 层留成高精度；
    - 1-D（norm 权重）：不是 Linear 权重，直挂无意义；
    - `K % convrot_group != 0`：int8 核要求整除（`quantization.py:1007`），直通。
    """
    if t.layout != "q8_0":
        return "fp"
    if len(t.shape) < 2:
        return "fp"
    if t.shape[-1] % convrot_group:
        return "fp"
    return "int8"


def iter_gguf_entries(path, dtype=torch.bfloat16, dequant_int8=False,
                      convrot_group=256, device=None):
    """流式产出与 `quant/dequant.py:iter_entries` 同构的条目（GGUF 是裸键，键名原样）：

      ("int8", key, qdata int8, scale float[rows,1], True, convrot_group)   # Q8_0 重量化产物
      ("fp",   key, tensor dtype)                                           # 16 bit 源 / 不能整除的层

    `dequant_int8=True`（请求档 bf16）：Q8_0 也反量化成 fp 前向，不做重量化。
    `device`：重量化的计算设备 —— Hadamard 旋转是 7.1 B 参数 × 256 MAC 量级，给 cuda 才快。
    """
    infos, data_base = read_gguf_index(path)
    with open(path, "rb") as fh:
        for t in infos:
            if gguf_entry_policy(t, convrot_group) == "fp" or dequant_int8:
                w = dequant_gguf(fh, data_base, t, dtype)
                yield ("fp", t.name, w.to(device) if device else w)
                continue
            w = dequant_gguf(fh, data_base, t, torch.float32)
            if device:
                w = w.to(device)
            from comfy_kitchen.backends.eager.quantization import quantize_int8_convrot_weight
            qdata, qscale = quantize_int8_convrot_weight(w, convrot_group, stochastic_rounding=0)
            yield ("int8", t.name, qdata, qscale, True, convrot_group)
