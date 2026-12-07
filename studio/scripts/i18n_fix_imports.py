"""修 i18n_wrap 的 import 落点：多行 import 块中间插进去的那一行挪到块尾之后。"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "web" / "src"
INJECTED = re.compile(r'^import \{ (?:tf, t|t) \} from "\.{1,2}[^"]*";$')


def fix_file(path: Path) -> bool:
    lines = path.read_text(encoding="utf-8").split("\n")
    moved = False
    for idx, line in enumerate(lines):
        if not INJECTED.match(line):
            continue
        prev = lines[idx - 1].strip() if idx > 0 else ""
        if not (prev.startswith("import {") and not prev.endswith('";')):
            continue
        injected = line
        # 往上找这一发 import 的收尾行（`} from "...";`），把注入行挪到它后面。
        tail = idx + 1
        while tail < len(lines) and not lines[tail].strip().endswith('";'):
            tail += 1
        lines.pop(idx)
        lines.insert(tail, injected)
        moved = True
        break
    if moved:
        path.write_text("\n".join(lines), encoding="utf-8")
    return moved


def main() -> int:
    fixed = [p.relative_to(SRC).as_posix() for p in sorted(SRC.rglob("*.ts")) if fix_file(p)]
    print(f"fixed={len(fixed)}")
    print(" ".join(fixed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
