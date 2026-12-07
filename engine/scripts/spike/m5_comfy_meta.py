"""Q21 参考图元数据探针（临时，跑完删）。

解析口径同 Neo-Studio `studio/util.py:_extract_media_metadata`：
ComfyUI 保存 PNG 时把 API 格式 prompt / 完整 workflow 写进 tEXt 块。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

OUT = Path(r"F:\comfy\Comfyui-WF-2026.8.8\ComfyUI\output")


def png_texts(path: Path) -> dict:
    """PNG tEXt 块 → {key: value}（IDAT 前停止，同 util._extract_media_metadata）。"""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return {}
    texts, off = {}, 8
    while off + 12 <= len(data):
        size = int.from_bytes(data[off:off + 4], "big")
        if size <= 0 or off + 12 + size > len(data):
            break
        ctype = data[off + 4:off + 8]
        if ctype == b"tEXt":
            key, _, val = data[off + 8:off + 8 + size].partition(b"\x00")
            texts[key.decode("latin1", "replace")] = val.decode("utf-8", "replace")
        elif ctype == b"IDAT":
            break
        off += 12 + size
    return texts


def graph_summary(nodes: dict) -> list:
    """按节点顺序打印 class_type + 关键参数（模型名/采样参数/尺寸/种子/文本）。"""
    lines = []
    for nid, node in sorted(nodes.items(), key=lambda kv: str(kv[0])):
        if not isinstance(node, dict):
            continue
        ct = node.get("class_type") or node.get("type", "?")
        bits = []
        inputs = node.get("inputs")
        if isinstance(inputs, dict):        # API prompt 格式：值直接给
            for k, v in inputs.items():
                if isinstance(v, (int, float, str)) and not isinstance(v, bool):
                    s = str(v)
                    if len(s) > 70:
                        s = s[:70] + "…"
                    bits.append(f"{k}={s}")
                elif isinstance(v, list):
                    bits.append(f"{k}<-{v[1] if len(v) > 1 else '?'}")
        widgets = node.get("widgets_values")  # workflow 格式：小部件值列表
        if widgets:
            for v in widgets:
                if isinstance(v, (int, float, str)) and not isinstance(v, bool):
                    s = str(v)
                    if len(s) > 70:
                        s = s[:70] + "…"
                    bits.append(s)
        lines.append(f"  [{nid}] {ct}: " + ", ".join(bits[:14]))
    return lines


for arg in sys.argv[1:]:
    try:
        p = Path(arg)
        if not p.is_absolute():
            p = OUT / arg
        if not p.exists():
            print(f"== {arg}: MISSING")
            continue
        texts = png_texts(p)
        print(f"== {arg}  keys={list(texts)}  "
              f"size={int.from_bytes(p.read_bytes()[16:20],'big')}x"
              f"{int.from_bytes(p.read_bytes()[20:24],'big')}")
        for key in ("prompt", "workflow"):
            raw = texts.get(key)
            if not raw:
                continue
            try:
                doc = json.loads(raw)
            except ValueError:
                print(f"  {key}: JSON 解析失败 len={len(raw)}")
                continue
            nodes = doc
            if key == "workflow" and isinstance(doc.get("nodes"), list):
                nodes = {n.get("id", i): n for i, n in enumerate(doc["nodes"])
                         if isinstance(n, dict)}
            if not isinstance(nodes, dict):
                continue
            print(f"  {key}: {len(nodes)} nodes")
            for ln in graph_summary(nodes):
                print(ln)
    except Exception as exc:                            # noqa: BLE001
        print(f"== {arg}: 解析异常 {type(exc).__name__}: {exc}")
