"""探针：processor 现场装配 + 参考图的 pad 展开与 grid（不加载模型，纯口径检查）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from PIL import Image

from neolab.load_te import load_tokenizer
from neolab.load_te_image import PROMPT_TEMPLATE_TI2I, build_processor, ref_size

SRC = sys.argv[1] if len(sys.argv) > 1 else "reports/samples/ours_int8_512x512_enprompt.png"
RES = int(sys.argv[2]) if len(sys.argv) > 2 else 1024

p = Image.open(SRC)
w, h = ref_size(p, RES)
resized = p.resize((w, h), Image.LANCZOS)
tok = load_tokenizer()
derived = {"vision_patch_size": 16, "vision_temporal_patch_size": 2}
proc = build_processor(tok, derived)
template = PROMPT_TEMPLATE_TI2I
inp = proc(text=[template.format("a red cube on a white table")], images=[resized],
           padding=True, padding_side="left", return_tensors="pt")
print("src", p.size, "ref", (w, h), "resized", resized.size, "mode", p.mode)
print("keys", sorted(inp.keys()))
print("grid", inp["image_grid_thw"].tolist(), "pixel_values", tuple(inp["pixel_values"].shape),
      "dtype", inp["pixel_values"].dtype)
print("ids", tuple(inp["input_ids"].shape), "mm_true", int(inp["mm_token_type_ids"].sum()))
pad = tok.convert_tokens_to_ids("<|image_pad|>")
print("pad_id", pad, "pad_count", int((inp["input_ids"][0] == pad).sum()))
print("decoded", tok.decode(inp["input_ids"][0][:40], skip_special_tokens=False))
