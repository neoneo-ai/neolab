"""角色常驻体积估计（自动降档判据用）：读 safetensors header 估某装载档下的常驻字节。

**粗估，不是精确账**：降档判据只问「装不装得下」，`core/pipeline.py` 的 margin 吸收误差。
- 直挂档（int8 / fp8 / nvfp4 / int4）：resident ≈ header 存储张量字节和（码 + scale，≤ 文件尺寸）。
- bf16 反量化档：按参数量 × 2 字节折算，参数字节宽取 header 的 dtype——plain bf16/fp16 件
  ≈ 存储字节（不再翻倍，翻倍会让 24G 卡的 plain 件误降档），fp32 件减半，1 字节码件
  （int8 / fp8）×2；int4 / nvfp4 打包件（两码一字节）按此口径低估一半——罕见组合，margin 兜底。

口径与 `quant/mount.py:resident_bytes`（装载后实算）同源：都数 Parameter + 直挂 QT blob 的字节，
这里用 header 的 data_offsets 跨度近似（不装载、不读张量本体，一次 header 读就够）。
"""
from neolab.quant.header import entry_span, read_header

# safetensors dtype -> 字节宽（bf16 档折算参数数用）；未知 dtype 按 1 字节算 = 保守高估。
_DTYPE_WIDTH = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4,
                "BF16": 2, "F16": 2, "I16": 2, "U16": 2,
                "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1}


def estimate_resident_bytes(path, quant_tier):
    """估某权重文件在 `quant_tier` 装载档下的常驻字节。

    `quant_tier="bf16"` = 反量化档（每参数 2 字节，按 dtype 宽折算）；其余（int8 / fp8 /
    nvfp4 / int4）= 直挂档（码留量化域，≈ 存储字节）。返回字节数（int）。
    """
    header = read_header(path)
    dequant = str(quant_tier) == "bf16"
    total = 0
    for key, info in header.items():
        if key == "__metadata__":
            continue
        span = entry_span(info)
        if span is None:
            continue
        nbytes = span[1] - span[0]
        if dequant:
            total += nbytes // _DTYPE_WIDTH.get(info.get("dtype"), 1) * 2
        else:
            total += nbytes
    return total