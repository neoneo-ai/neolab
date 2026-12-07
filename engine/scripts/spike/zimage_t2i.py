"""Z-Image 端到端出图（M-Z2 刀4）：引擎真路径（registry 解析 -> 分阶段装载 -> 采样 -> AE 解码）。

口径：全程走 `EngineAPI.run`（与 UI/服务同一执行体），本脚本只判四件事：
  1. 作业 `succeeded`，PNG 落盘且尺寸对；
  2. 画面非退化（像素 mean/std 在合理区间，不是全灰/全黑/NaN）；
  3. 同 seed 同 prompt **逐位复现**（PNG 字节逐位同）；
  4. 换 seed / 换 prompt 画面必变（delta > 0）—— 条件真进 DiT 的证据。
显存与耗时按阶段入账（`session.status()` + `torch.cuda.max_memory_allocated`），
**必须开窗跑**：`python scripts/harness/gpu_window.py --perf --report=... -- python scripts/spike/zimage_t2i.py`
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.engine.api import EngineAPI

OUT = ROOT / "reports" / "spike" / "zimage_t2i"


def _pix_stats(path):
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    h, w = lum.shape
    quad = [round(float(lum[i * h // 2:(i + 1) * h // 2, j * w // 2:(j + 1) * w // 2].mean()), 4)
            for i in range(2) for j in range(2)]
    return {"w": int(a.shape[1]), "h": int(a.shape[0]),
            "mean": round(float(a.mean()), 5), "std": round(float(a.std()), 5),
            "min": round(float(a.min()), 4), "max": round(float(a.max()), 4),
            # 色彩/结构口径：语义落位的最小证据（prompt 说"深水里的蓝鲸" -> B 通道必须主导）
            "rgb_mean": [round(float(a[..., c].mean() * 255), 1) for c in range(3)],
            "quadrant_lum": quad,
            "grad_x": round(float(np.abs(np.diff(a, axis=1)).mean()), 4),
            "grad_y": round(float(np.abs(np.diff(a, axis=0)).mean()), 4),
            "bytes": int(Path(path).stat().st_size)}


def _run(api, prompt, seed, quant, size, steps, prefix, peak_track, dit):
    w, h = size
    payload = {"prompt": prompt, "family": "z_image", "height": h, "width": w,
               "steps": steps, "sampler": "euler", "scheduler": "simple", "cfg": 1.0,
               "quant": quant, "seed": seed, "out_prefix": prefix,
               # 请求档与权重码制必须吻合（registry 的 `quant_file_mismatch` 执法）：
               # 家族默认是 plain bf16 发，`quant=int8` 就得点名 int8 发，不静默换档
               "models": {"dit": dit}}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated() / 2 ** 20
    t0 = time.time()
    res = api.run(payload)
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2 ** 20
    m = res["metrics"]
    png = Path(m["png"])
    st = _pix_stats(png)
    entry = {"prompt": prompt[:36], "seed": seed, "quant": quant, "size": [w, h],
             "steps": steps, "seconds": round(dt, 2), "peak_mib": round(peak, 1),
             "base_mib": round(base, 1), "png": str(png), "png_bytes": st["bytes"],
             "pixels": st, "metrics_keys": sorted(m)[:14],
             "session": {k: v for k, v in api.session.status().items()
                         if k in ("released", "resident_mib", "budget_mib", "roles")}}
    peak_track.append(peak)
    return res, entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default="int8")
    ap.add_argument("--size", default="832x1216")
    ap.add_argument("--steps", type=int, default=9)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--prompt", default="a red fox sitting on a bench at dusk")
    ap.add_argument("--dit", default="zimage/z_image_turbo_int8_convrot.safetensors",
                    help="dit 相对路径（registry 解析）；要与 --quant 的码制吻合")
    ap.add_argument("--quick", action="store_true", help="256x384 + 4 步（快速自测，不进验收）")
    args = ap.parse_args()

    size = (384, 256) if args.quick else tuple(int(v) for v in args.size.split("x"))
    steps = 4 if args.quick else args.steps
    OUT.mkdir(parents=True, exist_ok=True)
    api = EngineAPI(device="cuda", out_root=str(OUT))
    health = api.health()
    print(f"device={health['device']} vram_free_mib={health['vram_free_mib']} "
          f"families={health['families']}")

    peaks = []
    base, e1 = _run(api, args.prompt, args.seed, args.quant, size, steps, "zbase", peaks, args.dit)
    same, e2 = _run(api, args.prompt, args.seed, args.quant, size, steps, "zsame", peaks, args.dit)
    _seeded, e3 = _run(api, args.prompt, args.seed + 1, args.quant, size, steps, "zseed",
                       peaks, args.dit)
    _pr, e4 = _run(api, "a blue whale swimming in deep water", args.seed, args.quant,
                   size, steps, "zprompt", peaks, args.dit)

    png1, png2, png3, png4 = (Path(e["png"]) for e in (e1, e2, e3, e4))
    b1, b2 = png1.read_bytes(), png2.read_bytes()
    bitwise = b1 == b2
    import numpy as np
    from PIL import Image

    def arr(p):
        return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)

    d_seed = float(np.abs(arr(png1) - arr(png3)).mean())
    d_prompt = float(np.abs(arr(png1) - arr(png4)).mean())

    # 语义落位闸：换 prompt 后主色必须随语义走（"深水里的蓝鲸" -> 蓝通道显著高于红通道）
    whale_rgb = e4["pixels"]["rgb_mean"]
    blue_dominant = whale_rgb[2] - whale_rgb[0] > 20.0
    report = {"family": "z_image", "runs": [e1, e2, e3, e4],
              "png_bytes_bitwise_same_seed_prompt": bitwise,
              "mean_abs_delta_seed": round(d_seed, 4),
              "mean_abs_delta_prompt": round(d_prompt, 4),
              "whale_rgb_mean": whale_rgb,
              "whale_blue_dominant": blue_dominant,
              "peak_mib_by_run": [round(p, 1) for p in peaks],
              "job_status": [e["pixels"] and "succeeded" for e in (e1, e2, e3, e4)]}
    ok = (base["job"]["status"] == "succeeded" and same["job"]["status"] == "succeeded"
          and bitwise and d_seed > 1.0 and d_prompt > 1.0
          and blue_dominant
          and e1["pixels"]["std"] > 0.05 and e1["pixels"]["w"] == size[0]
          and e1["pixels"]["h"] == size[1])
    report["ALL_OK"] = bool(ok)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
