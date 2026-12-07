"""把 inspect 报告渲染成判定表。"""
import json
import sys
from pathlib import Path


def main(argv):
    rows = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    for r in rows:
        name = Path(r["path"]).name
        quant = "; ".join(
            str(d.get("quant", d.get("raw"))) for d in r["quant_details"][:2]
        )
        print(f"{r['family']:13s} | {r['format']:34s} | {r['tensors']:5d}t | {r['bytes']/1024**3:7.2f}GB | {name[:46]}")
        if quant:
            print(f"{'':13s} | quant: {quant[:150]}")


if __name__ == "__main__":
    main(sys.argv[1:])
