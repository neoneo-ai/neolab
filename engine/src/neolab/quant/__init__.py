"""量化与挂载基座（docs/architecture.md §2）：不含模型知识，只认量化格式 + 挂载协议。

- `header`  safetensors header 读取（全库唯一一份）+ 量化元数据解析
- `sidecar` 量化附属键判定
- `dequant` 反量化与流式装载条目
"""
from neolab.quant.dequant import DTYPES, dequant_group, iter_entries, iter_weights
from neolab.quant.header import (data_base, entry_span, header_len, parse_quant,
                                 quant_keys, read_header, read_header_ex)
from neolab.quant.sidecar import QUANT_SIDECAR, is_sidecar

__all__ = ["DTYPES", "QUANT_SIDECAR", "data_base", "dequant_group", "entry_span",
           "header_len", "is_sidecar", "iter_entries", "iter_weights", "parse_quant",
           "quant_keys", "read_header", "read_header_ex"]
