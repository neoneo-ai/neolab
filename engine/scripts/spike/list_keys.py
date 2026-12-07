"""导出两侧键集合：diffusers MiniMaxH3Transformer3DModel 模板键 + ComfyUI 检查实际键。"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def collapse(key: str) -> str:
    return re.sub(r"(\.\d+\.)", ".N.", key)


def diffusers_template():
    from diffusers import MiniMaxH3Transformer3DModel

    model = MiniMaxH3Transformer3DModel(num_layers=2, num_refiner_layers=2)
    return sorted({collapse(k) for k in model.state_dict()})


def comfy_keys(path: Path):
    from neolab.quant.anatomy import read_header

    header, meta, _ = read_header(path)
    names = [n for n in header if not n.endswith((".comfy_quant", ".weight_scale"))]
    return sorted({collapse(n) for n in names}), meta


def main(argv):
    out = Path(argv[1]) if len(argv) > 1 else Path(r"D:\Work\projects\neo-engine-lab\reports\keys.json")
    template = diffusers_template()
    comfy, meta = comfy_keys(Path(argv[0]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"diffusers": template, "comfy": comfy, "meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"diffusers {len(template)} | comfy {len(comfy)} -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
