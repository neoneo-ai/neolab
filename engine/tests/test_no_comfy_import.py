"""M2 硬约束：src/neolab 与 scripts 一律不得 import ComfyUI。"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMFY_IMPORT = re.compile(r"^\s*(?:import\s+comfy\b|from\s+comfy\b|from\s+comfy\.)")


def test_no_comfy_imports():
    offenders = []
    for base in (ROOT / "src", ROOT / "scripts"):
        for path in base.rglob("*.py"):
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if COMFY_IMPORT.match(line):
                    offenders.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
    assert not offenders, "ComfyUI imports found:\n" + "\n".join(offenders)


if __name__ == "__main__":
    test_no_comfy_imports()
    print("no-comfy check passed")
