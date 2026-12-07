"""ComfyUI 参考出图 vs 我方复现出图：逐图 SSIM / PSNR / 色彩统计。

口径：两侧 PNG 同尺寸（参考侧尺寸取自工作流元数据，见 scripts/m5_comfy_meta.py），
值域归一到 [0,1] 后走 neolab.image_metrics（SSIM 11x11 高斯窗 sigma 1.5，逐通道）。
结果并入 reports/M5_a3_comfy_compare.json（按参考文件名累积，互不覆盖）。

用法：python scripts/m5_comfy_compare.py <ours.png> <reference.png> [标签]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))
from neolab.metrics.image import psnr, ssim  # noqa: E402


def load(path: str) -> torch.Tensor:
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0)  # [1,3,H,W]


def stats(t: torch.Tensor) -> dict:
    f = t[0]
    lum = (0.299 * f[0] + 0.587 * f[1] + 0.114 * f[2])
    return {"mean_rgb": [round(float(f[c].mean()), 5) for c in range(3)],
            "std_rgb": [round(float(f[c].std()), 5) for c in range(3)],
            "lum_mean": round(float(lum.mean()), 5),
            "lum_std": round(float(lum.std()), 5),
            "rb_bias": round(float(f[0].mean() - f[2].mean()), 5)}


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    ours, ref = load(sys.argv[1]), load(sys.argv[2])
    label = sys.argv[3] if len(sys.argv) > 3 else Path(sys.argv[2]).name
    if ours.shape != ref.shape:
        print(f"形状不符 ours={tuple(ours.shape)} ref={tuple(ref.shape)}（先按参考尺寸出图）")
        return 1
    s = float(ssim(ours, ref, data_range=1.0)[0])
    p = float(psnr(ours, ref, data_range=1.0)[0])
    res = {"ours": str(sys.argv[1]), "reference": str(sys.argv[2]),
           "shape": list(ours.shape[2:]), "ssim": round(s, 5),
           "psnr_db": round(p, 3),
           "identical": bool(torch.equal(ours, ref)),
           "ours_stats": stats(ours), "ref_stats": stats(ref)}
    out = REPORT / "M5_a3_comfy_compare.json"
    doc = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    doc[label] = res
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{label}] shape={res['shape']} SSIM={res['ssim']:.5f} PSNR={res['psnr_db']}dB "
          f"identical={res['identical']}")
    print(f"  ours lum={res['ours_stats']['lum_mean']}±{res['ours_stats']['lum_std']} "
          f"R-B={res['ours_stats']['rb_bias']} | ref lum={res['ref_stats']['lum_mean']}±"
          f"{res['ref_stats']['lum_std']} R-B={res['ref_stats']['rb_bias']}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
