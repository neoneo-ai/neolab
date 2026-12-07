"""DiT 装载 + 前向的真件验真：int8_convrot / plain fp8 / bf16 三档，CPU 建 + GPU 跑。

跑法：`python scripts/spike/zimage_dit_load.py [int8|fp8|bf16]`（默认 int8）。
"""
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.parts.z_image.dit import (  # noqa: E402
    load_z_image_dit,
    zimage_dit_plan,
)

QUANT = sys.argv[1] if len(sys.argv) > 1 else "int8"
FILES = {
    "int8": r"F:/models/diffusion_models/zimage/z_image_turbo_int8_convrot.safetensors",
    "fp8": r"F:/models/diffusion_models/zimage/NS/ZIT-NSW_Photorealistic_90_fp8.safetensors",
    "bf16": r"F:/models/diffusion_models/zimage/z_image_turbo_bf16.safetensors",
}
path = FILES[QUANT]
out = [f"== {QUANT}: {Path(path).name}"]
plan = zimage_dit_plan(path)
a = plan["arch"]
out.append(f"plan form={plan['form']} w={plan['weight_keys']} tmpl={plan['template_keys']} "
           f"quant={plan['quantized']} plain={plan['plain']} zero={len(plan['zero_fill'])} "
           f"dropped={len(plan['dropped'])} unmapped={len(plan['unmapped'])} "
           f"shape_bad={len(plan['shape_bad'])} prefixes={plan['prefixes']}")
out.append(f"arch dim={a['dim']} heads={a['heads']}/{a['kv_heads']} hd={a['head_dim']} "
           f"ffn={a['ffn_dim']} L={a['layers']} nr={a['noise_refiners']} "
           f"cr={a['context_refiners']} in={a['in_channels']} out={a['out_channels']} "
           f"embed_in={a['embed_in']} cap={a['cap_feat_dim']} pad={a['pad_tokens_multiple']}")

device = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.perf_counter()
model, arch, stats = load_z_image_dit(path, device=device, dtype=torch.bfloat16, quant=QUANT)
out.append(f"load device={device} t={time.perf_counter() - t0:.1f}s "
           f"filled={stats['filled']} quantized={stats['quantized']} "
           f"plain={stats['plain']} zero={len(stats['zero_filled'])} "
           f"file={stats['file_bytes'] / 2**30:.2f}GiB "
           f"resident={stats['resident_bytes'] / 2**30:.2f}GiB")

H, W, S = 832, 1216, 896
lat = torch.randn(1, arch["latent_channels"], H // 8, W // 8, device=device, dtype=torch.bfloat16)
ctx = torch.randn(1, S, arch["cap_feat_dim"], device=device, dtype=torch.bfloat16)
torch.cuda.reset_peak_memory_stats() if device == "cuda" else None
with torch.no_grad():
    t0 = time.perf_counter()
    v = model(lat, torch.tensor([1.0], device=device, dtype=torch.bfloat16), ctx)
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    t1 = time.perf_counter()
    v2 = model(lat, torch.tensor([1.0], device=device, dtype=torch.bfloat16), ctx)
    if device == "cuda":
        torch.cuda.synchronize()
    dt2 = time.perf_counter() - t1
out.append(f"forward sigma=1.0 {H}x{W} ctx={S} out={tuple(v.shape)} "
           f"finite={bool(torch.isfinite(v).all())} rms={float(v.float().square().mean().sqrt()):.4f} "
           f"first={dt:.2f}s steady={dt2:.2f}s "
           f"peak={(torch.cuda.max_memory_allocated() / 2**30):.2f}GiB"
           if device == "cuda" else f"forward out={tuple(v.shape)} first={dt:.2f}s")
with torch.no_grad():
    for sigma in (0.5, 0.0):
        vv = model(lat, torch.tensor([sigma], device=device, dtype=torch.bfloat16), ctx)
        out.append(f"forward sigma={sigma} finite={bool(torch.isfinite(vv).all())} "
                   f"rms={float(vv.float().square().mean().sqrt()):.4f}")

Path(ROOT / "reports/spike/zimage_dit_load.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
