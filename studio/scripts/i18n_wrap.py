"""i18n 机械包裹：把 web/src 里含中文的字符串字面量换成 t("…") / tf("…", a, b)。

与 scripts/i18n_scan.py 同一套状态机：注释里的中文不动，转义与模板串插值都保住。
模板串 `已加载 ${x} / ${y} 项` -> tf("已加载 {0} / {1} 项", x, y)。
已包过的（t( / tf( 紧跟字面量）跳过，脚本可重复跑。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "web" / "src"
CJK = re.compile(r"[\u4e00-\u9fff]")
SKIP_FILES = {"lib/i18n.ts", "lib/i18n-en.ts"}


def literals(text: str) -> list:
    """扫出 (start, end, quote, key, exprs)：模板串的插值原样带出源码片段。"""
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            nl = text.find("\n", i)
            i = n if nl < 0 else nl
            continue
        if ch == "/" and nxt == "*":
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            j = i + 1
            statics = []
            exprs = []
            buf = []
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
                if quote == "`" and c == "$" and j + 1 < n and text[j + 1] == "{":
                    statics.append("".join(buf))
                    buf = []
                    depth = 1
                    k = j + 2
                    while k < n and depth > 0:
                        cc = text[k]
                        if cc == "{":
                            depth += 1
                        elif cc == "}":
                            depth -= 1
                            if depth == 0:
                                break
                        k += 1
                    exprs.append(text[j + 2:k])
                    j = k + 1
                    continue
                if c == quote:
                    statics.append("".join(buf))
                    break
                buf.append(c)
                j += 1
            # 占位符在片段之间：`A${x}B` -> "A{0}B"（尾部静态片段后面不补占位符）。
            if quote == "`" and len(statics) > 1:
                key = statics[0] + "".join(f"{{{idx}}}{statics[idx + 1]}" for idx in range(len(statics) - 1))
            else:
                key = "".join(statics)
            if CJK.search(key):
                out.append((i, j + 1, quote, key, exprs))
            i = j + 1
            continue
        i += 1
    return out


def emit_key(key: str) -> str:
    return '"' + key.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def wrap_file(path: Path) -> int:
    text = path.read_text(encoding="utf-8")
    hits = literals(text)
    if not hits:
        return 0
    uses_tf = False
    pieces = text
    for start, end, quote, key, exprs in reversed(hits):
        head = text[:start].rstrip()
        # 幂等：只认「t( / tf( 作为独立调用」——toast( 这类以 t 结尾的函数名不算包过。
        if re.search(r"(?:^|[^\w$.])(?:tf|t)\($", head):
            continue  # 已包过
        if exprs:
            uses_tf = True
            args = ", ".join(e.strip() for e in exprs)
            repl = f"tf({emit_key(key)}{', ' + args if args else ''})"
        else:
            repl = f"t({emit_key(key)})"
        pieces = pieces[:start] + repl + pieces[end:]
    if pieces == text:
        return 0
    rel = path.relative_to(SRC).as_posix()
    mod = "./i18n" if rel.startswith("lib/") else ("../lib/i18n" if rel.startswith("views/") else "./lib/i18n")
    # 名字按包裹后的实际用量给：只用了 tf 的文件不 import t（未用 import 会被 tsc 判死）。
    names = set()
    if re.search(r"(?:^|[^\w$.])tf\(", pieces):
        names.add("tf")
    if re.search(r"(?:^|[^\w$.])t\(", pieces):
        names.add("t")
    if not names:
        return 0
    lines = pieces.split("\n")
    # 已有 i18n import 就并名（重复跑不叠 import），没有才插到最后一发 import 之后。
    pattern = re.compile(r'^import \{ ([^}]*) \} from "(?:\./|\.\./)+(?:lib/)?i18n";$')
    hit = next((idx for idx, line in enumerate(lines) if pattern.match(line)), None)
    if hit is not None:
        lines[hit] = f'import {{ {", ".join(sorted(names))} }} from "{mod}";'
    else:
        # 落点 = 最后一发 import 语句的收尾行之后（多行 import 块要整块走完）。
        last_import = -1
        idx = 0
        while idx < 40 and idx < len(lines):
            if lines[idx].startswith("import "):
                while idx < len(lines) and not lines[idx].rstrip().endswith('";'):
                    idx += 1
                last_import = idx
            idx += 1
        lines.insert(last_import + 1, f'import {{ {", ".join(sorted(names))} }} from "{mod}";')
    path.write_text("\n".join(lines), encoding="utf-8")
    return len(hits)


def main() -> int:
    total = 0
    touched = []
    for path in sorted(SRC.rglob("*.ts")):
        rel = path.relative_to(SRC).as_posix()
        if rel in SKIP_FILES:
            continue
        count = wrap_file(path)
        if count:
            touched.append(f"{rel}:{count}")
            total += count
    print(f"wrapped={total} files={len(touched)}")
    print(" ".join(touched))
    return 0


if __name__ == "__main__":
    sys.exit(main())
