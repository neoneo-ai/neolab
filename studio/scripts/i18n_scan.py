"""i18n 清单抽取：扫 web/src 里每一处含中文的字符串字面量。

中文原文就是 i18n 的 key（源端 i18n.js 口径）。这份清单用来：
1. 生成英文字典的准确条目；
2. 闸测「漏包 / 漏译」——源码里出现的中文字面量必须在字典里有项。

模板串里的 `${expr}` 归一成 `{0}` `{1}` …，与 tf() 的占位符同形。
注释里的中文不算 UI 文案，跳过。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "web" / "src"
CJK = re.compile(r"[\u4e00-\u9fff]")


def scan_text(text: str) -> list:
    """状态机扫一遍源码，返回含中文的字面量（模板串的插值归一为 {i}）。"""
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i = text.find("\n", i)
            i = n if i < 0 else i
            continue
        if ch == "/" and nxt == "*":
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            j = i + 1
            buf = []
            parts = []  # 模板串里 ${...} 之间的静态片段
            depth = 0
            while j < n:
                c = text[j]
                if c == "\\":
                    nxt2 = text[j + 1] if j + 1 < n else ""
                    if quote == "`" and nxt2 == "$":
                        buf.append("${")
                        j += 2
                        continue
                    buf.append(nxt2)
                    j += 2
                    continue
                if depth > 0:
                    if c == "{":
                        depth += 1
                    elif c == "}":
                        depth -= 1
                    j += 1
                    continue
                if quote == "`" and c == "$" and j + 1 < n and text[j + 1] == "{":
                    parts.append("".join(buf))
                    buf = []
                    depth = 1
                    j += 2
                    continue
                if c == quote:
                    parts.append("".join(buf))
                    break
                buf.append(c)
                j += 1
            # 占位符在片段之间：`A${x}B` -> "A{0}B"（尾部静态片段后面不补占位符）。
            if quote == "`" and len(parts) > 1:
                key = parts[0] + "".join(f"{{{k}}}{parts[k + 1]}" for k in range(len(parts) - 1))
            else:
                key = "".join(parts)
            if CJK.search(key):
                out.append(key)
            i = j + 1
            continue
        i += 1
    return out


def main() -> int:
    rows = {}
    for path in sorted(SRC.rglob("*.ts")):
        for key in scan_text(path.read_text(encoding="utf-8")):
            hit = rows.setdefault(key, {"count": 0, "files": []})
            hit["count"] += 1
            rel = path.relative_to(SRC).as_posix()
            if rel not in hit["files"]:
                hit["files"].append(rel)
    ordered = dict(sorted(rows.items(), key=lambda kv: (kv[0], kv[1]["files"][0])))
    out = SRC.parent / ".i18n-strings.json"
    out.write_text(json.dumps(ordered, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"unique={len(ordered)} total={sum(v['count'] for v in ordered.values())} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
