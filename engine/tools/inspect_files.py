"""模型文件解剖 CLI（tools 层，不是库）：清点 safetensors 的家族签名与量化格式。

分类逻辑在 `neolab.quant.anatomy`（可被测试 import）；这里只有命令行外壳。

用法：
  python tools/inspect_files.py [--out reports/x.json] <path.safetensors> ...
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neolab.quant.anatomy import inspect  # noqa: E402


def main(argv):
    out = None
    paths = []
    i = 0
    while i < len(argv):
        if argv[i] == "--out":
            out = Path(argv[i + 1])
            i += 2
        else:
            paths.append(argv[i])
            i += 1
    report = [inspect(Path(p)) for p in paths]
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
