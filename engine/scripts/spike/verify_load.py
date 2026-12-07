"""M2 装配验证：真 ref2va_int8_convrot 文件 → diffusers 模型注入完整性。"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from neolab.parts.h3.dit import load_transformer  # noqa: E402

CKPT = r"F:\models\diffusion_models\MiniMaxH3\minimax_h3_ref2va_int8_convrot.safetensors"

model, injected, missing, pruned = load_transformer(CKPT, verify=True)
print(f"injected {len(injected)} params; pruned {pruned}")
print("missing params:", missing[:20] if missing else "none")
total = sum(p.numel() for p in model.parameters())
print(f"model params total {total/1e9:.2f}B, bf16 {total*2/2**30:.1f} GiB")
sys.exit(0 if not missing and not pruned else 1)