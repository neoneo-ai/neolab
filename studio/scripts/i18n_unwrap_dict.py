"""修 i18n-en.ts 的误伤：字典本体不该被 t() 包裹（key 就是中文原文）。"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parent.parent / "web" / "src" / "lib" / "i18n-en.ts"
KEY_LINE = re.compile(r'^  t\("(.*)"\): ', re.M)
IMPORT = re.compile(r'^import \{ t \} from "\./i18n";\n')


def main() -> int:
    text = TARGET.read_text(encoding="utf-8")
    stripped = len(IMPORT.findall(text))
    text = IMPORT.sub("", text)
    hits = len(KEY_LINE.findall(text))
    text = KEY_LINE.sub('  "\\1": ', text)
    TARGET.write_text(text, encoding="utf-8")
    print(f"unwrapped_keys={hits} removed_imports={stripped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
