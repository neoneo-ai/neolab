"""DiT 面的逐发验真：对账计划（header-only）+ 小骨架前向（CPU，不载权重）。"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.parts.z_image.dit import (ZImageDiT, zimage_dit_map, zimage_ffn_width,  # noqa: E402
                                       zimage_dit_shapes)
from neolab.quant.header import read_header  # noqa: E402

OUT = []
POS = sorted(Path(r"F:/models/diffusion_models/zimage").rglob("*.safetensors"))
for p in POS:
    header = read_header(p)
    plan = zimage_dit_map(header, path=p, form="x", packed=set())
    a = plan["arch"]
    OUT.append(f"{p.name[:44]:46s} w={plan['weight_keys']} tmpl={plan['template_keys']} "
               f"quant={plan['quantized']} plain={plan['plain']} zero={len(plan['zero_fill'])} "
               f"dropped={len(plan['dropped'])} unmapped={len(plan['unmapped'])} "
               f"shape_bad={len(plan['shape_bad'])} L={a['layers']} nr={a['noise_refiners']} "
               f"cr={a['context_refiners']} heads={a['heads']}/{a['kv_heads']} ffn={a['ffn_dim']} "
               f"cap={a['cap_feat_dim']} in={a['in_channels']} out={a['out_channels']} "
               f"pad={a['pad_tokens_multiple']} mod={a['mod_tokens']}x{a['mod_in']}")
    if plan["unmapped"] or plan["shape_bad"]:
        OUT.append(f"    unmapped={plan['unmapped'][:3]} shape_bad={plan['shape_bad'][:3]}")
    if plan["zero_fill"]:
        OUT.append(f"    zero_fill={plan['zero_fill'][:4]}")

# 小骨架前向：形状链 + pad 到 32 + 联合序列 + -img 出口
arch = {"dim": 64, "heads": 2, "kv_heads": 2, "head_dim": 32, "ffn_dim": zimage_ffn_width(64),
        "layers": 2, "layer_ids": [0, 1], "noise_refiners": 1, "context_refiners": 1,
        "qk_norm": True, "cap_feat_dim": 32, "in_channels": 16, "out_channels": 16,
        "embed_in": 64, "patch": 2, "mod_in": 64, "mod_tokens": 4, "time_freq_dim": 256,
        "time_hidden": 64, "time_out": 64, "axes_dims": [8, 12, 12], "axes_lens": [513, 256, 256],
        "rope_theta": 256.0, "norm_eps": 1e-5, "time_scale": 1000.0, "pad_tokens_multiple": 32,
        "latent_channels": 16, "spatial_down": 8}
torch.manual_seed(0)
model = ZImageDiT(arch, dtype=torch.float32).eval()
for k, p in model.named_parameters():
    p.data.normal_(0, 0.02)
x = torch.randn(1, 16, 4, 6)
ctx = torch.randn(1, 7, 32)
with torch.no_grad():
    out = model(x, torch.tensor([1.0]), ctx)
    out2 = model(torch.cat([x, x]), torch.tensor([1.0, 0.5]),
                 torch.cat([ctx, ctx]))
OUT.append(f"forward out={tuple(out.shape)} finite={bool(torch.isfinite(out).all())} "
           f"rms={float(out.square().mean().sqrt()):.4f}")
OUT.append(f"forward b2={tuple(out2.shape)} finite={bool(torch.isfinite(out2).all())}")
# 无 pad 档（pad_tokens_multiple=None）也要跑得通（Lumina2 同一条骨架）
arch2 = dict(arch, pad_tokens_multiple=None)
m2 = ZImageDiT(arch2, dtype=torch.float32).eval()
for k, p in m2.named_parameters():
    p.data.normal_(0, 0.02)
with torch.no_grad():
    o2 = m2(x, torch.tensor([1.0]), ctx)
OUT.append(f"no_pad out={tuple(o2.shape)} finite={bool(torch.isfinite(o2).all())}")

Path(ROOT / "reports/spike/zimage_dit_check.txt").write_text("\n".join(OUT), encoding="utf-8")
print(f"wrote {len(OUT)} lines")
