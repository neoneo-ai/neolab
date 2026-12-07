"""safetensors header 解剖：家族签名 + 量化格式分类。纯 stdlib，不需要 torch / ComfyUI。

header 读取本身住在 neolab.quant.header（全库唯一一份），这里做签名与分类。
CLI 外壳在 `tools/inspect_files.py`（docs/architecture.md §2：tools 不是库，不被 import）。

注意：`family()` 返回的是**解剖标签**（`h3_dit` / `tae` / `text_encoder` ...），
用于模型库清点；它不是引擎家族 id —— 引擎的家族识别走 `neolab.families.base.detect_family`。
"""
import json
from collections import Counter
from pathlib import Path

from neolab.quant.header import entry_span, read_header_ex

# scale 附属键后缀 → 量化 layout 签名。ComfyUI 量化工具链把逐张量 JSON 元数据
# 存成 U8 张量（<key>.comfy_quant），weight_scale 是 F32 scale，码在 <key>.weight。
SUFFIX_SIGNATURES = [
    (".comfy_quant", "comfy_quant"),
    ("w Codes", "nvfp4_codes"),
    ("w Arrangement", "nvfp4_arrangement"),
    (".scale_weight", "fp8_scaled"),
    (".w_scale", "w4a16"),
    (".int8_tensorwise", "int8_tensorwise"),
    (".absmax", "fp8_absmax"),
    (".scale_inv", "scale_inv"),
    (".weight_scale", "weight_scale"),
    (".scale", "scale"),
]

QUANT_DETAIL_LIMIT = 4  # 每文件最多解析几份 comfy_quant JSON，避免全文件扫描


def read_header(path: Path):
    """解剖侧口径：(header 去 __metadata__, metadata, 数据基址)。实现在 neolab.quant.header。"""
    return read_header_ex(path)


def suffix_groups(names):
    groups = Counter()
    for name in names:
        for suffix, label in SUFFIX_SIGNATURES:
            if name.endswith(suffix):
                groups[label] += 1
                break
    return dict(groups)


def family(names):
    tops = Counter(name.split(".")[0] for name in names).most_common(3)
    roots = {name.split(".")[0] for name in names}
    if any(".lora" in name for name in names):
        return "lora", tops
    if "control_blocks" in roots:
        return "controlnet", tops
    if "in_blocks" in roots and "out_blocks" in roots:
        return "upscaler", tops
    if "lm_head" in roots or any(n.startswith(("model.layers", "model.visual")) for n in names):
        return "text_encoder", tops
    if "pos_embed" in roots or any(name.startswith("audio_") for name in names):
        return "h3_dit", tops
    if "encoder" in roots and "decoder" in roots:
        return "vae", tops
    if any(name.startswith("taes") for name in names):
        return "tae", tops
    if all(root.isdigit() for root in roots):
        return "tae", tops  # TAEHV 的 nn.Sequential 数字键
    return "unknown", tops


def quant_format(meta, groups, dtypes):
    fmt = str(meta.get("format", ""))
    if fmt and fmt != "pt":
        return fmt
    if groups.get("comfy_quant"):
        return "comfy_quant(" + "+".join(sorted(dtypes)) + ")"
    for label in ("nvfp4_codes", "int8_tensorwise", "fp8_scaled", "w4a16"):
        if groups.get(label):
            return label
    if "F8_E4M3" in dtypes:
        return "fp8_plain"
    if fmt == "pt":
        return "pt(" + "+".join(sorted(dtypes)) + ")"
    return "plain-" + "+".join(sorted(dtypes))


def quant_details(path: Path, header, base: int):
    """comfy_quant 是 U8 张量里的 JSON 文本，按 data_off 直接读出量化算法声明。"""
    details = []
    with open(path, "rb") as fh:
        for name, entry in header.items():
            if not name.endswith(".comfy_quant") or len(details) >= QUANT_DETAIL_LIMIT:
                continue
            start, end = entry_span(entry)
            fh.seek(base + start)
            blob = fh.read(end - start)
            try:
                details.append({"key": name, "quant": json.loads(blob)})
            except (json.JSONDecodeError, UnicodeDecodeError):
                details.append({"key": name, "raw": blob[:120].decode("utf-8", "replace")})
            if start == 0 and end == 0:
                break
    return details


def inspect(path: Path):
    header, meta, header_bytes = read_header(path)
    names = sorted(header)
    dtypes = Counter(v["dtype"] for v in header.values())
    groups = suffix_groups(names)
    fam, tops = family(names)
    # 量化工具链的写者偶有缺 data_off，总字节退回文件尺寸
    spans = [entry_span(v) for v in header.values()]
    total = sum(e[1] - e[0] for e in spans) if all(spans) else path.stat().st_size - header_bytes
    return {
        "path": str(path),
        "family": fam,
        "format": quant_format(meta, groups, dtypes),
        "metadata": meta,
        "tensors": len(names),
        "bytes": total,
        "dtypes": dict(dtypes),
        "scale_groups": groups,
        "top_prefixes": tops,
        "quant_details": quant_details(path, header, header_bytes),
        "sample_keys": names[:12] + names[-6:],
    }
