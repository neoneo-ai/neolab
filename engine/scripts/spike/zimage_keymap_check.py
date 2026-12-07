"""keymap 面的逐发验真（只读 header）：Z-Image 8 发正例 + 别族 DiT 负例 + cfg 反解快照。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.parts.z_image.keymap import (classify_zimage_dit, zimage_cfg_from_header,
                                          zimage_dit_shape_ok, zimage_is_dit_keys,
                                          zimage_shape_facts)
from neolab.quant.header import read_header

POS = sorted(Path(r"F:/models/diffusion_models/zimage").rglob("*.safetensors"))
NEG = [r"F:/models/diffusion_models/MOSS/moss_image_base_int8_convrot.safetensors",
       r"F:/models/diffusion_models/Krea2/krea2_turbo_int8_convrot.safetensors",
       r"F:/models/diffusion_models/QwenImage2.1/qwen_image_2.1_int8_convrot.safetensors",
       r"F:/models/diffusion_models/MiniMaxH3/minimax_h3_ref2va_int8_convrot.safetensors"]
out = []
for path in POS + NEG:
    p = Path(path)
    header = read_header(p)
    keys = set(header)
    sh = zimage_shape_facts({k: v["shape"] for k, v in header.items() if k != "__metadata__"})
    cfg = zimage_cfg_from_header(sh)
    info = classify_zimage_dit(keys)
    out.append(f"{p.name[:46]:48s} hit={zimage_is_dit_keys(keys)!s:5s} "
               f"L={cfg['num_layers']} nr={cfg['noise_refiner_layers']} "
               f"cr={cfg['context_refiner_layers']} dim={cfg['hidden_size']} "
               f"heads={cfg['num_heads']}/{cfg['num_kv_heads']} ffn={cfg['ffn_dim']} "
               f"cap={cfg['cap_feat_dim']} mod={cfg['modulation_tokens']}x{cfg['modulation_in']} "
               f"pad={cfg['pad_tokens_multiple']} shape_ok={zimage_dit_shape_ok(sh)[0]} "
               f"unmapped={len(info['unmapped'])} prefixes={info['prefixes']}")
    ok, bad = zimage_dit_shape_ok(sh)
    if bad:
        out.append(f"    bad={bad[:3]}")
Path(ROOT / "reports/spike/zimage_keymap_check.txt").write_text("\n".join(out), encoding="utf-8")
print(f"wrote {len(out)} lines")
