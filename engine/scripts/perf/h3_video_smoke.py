"""MiniMaxH3 出片冒烟（TE int8 档验证用）：跑一发真权重出片，落逐段墙钟与产物判据。

默认档 = 部署口径：480x256 / 56 帧（≈2.3s @24fps，17n+5 网格 n=3）/ 20 步 / seed 0 / t2va。
8 步只对 turbo 权重或加 LoRA 成立；22 帧（0.9s）太短看不出效果，冒烟要跑 2~3 秒成片。
与 `reports/h3/validation.md` 的 G5 基线（22 帧 / 8 步）对照时显式传 `--frames=22 --steps=8`；
差别是这里直接吃 `EngineAPI.run_video` 的 metrics（stage_seconds / step_seconds / peak_bytes），
不经过冒烟脚本的汇总层。

用法：
  python scripts/perf/h3_video_smoke.py                          # 56 帧 / 20 步（部署口径）
  python scripts/perf/h3_video_smoke.py --frames=22 --steps=8    # 对齐 G5 基线的对照档
  python scripts/perf/h3_video_smoke.py --width=768 --height=768 --frames=124
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.core.api import EngineAPI

PROMPT = "古装美女在烛光下比心，浅景深，电影感"


def main(argv=None):
    ap = argparse.ArgumentParser(description="MiniMaxH3 出片冒烟")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--frames", type=int, default=56)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quant", default="int8")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--out-prefix", default="H3TE_int8")
    ap.add_argument("--out-root", default=str(ROOT / "reports" / "perf" / "smoke"))
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("no CUDA")
        return 1
    api = EngineAPI(device="cuda", out_root=args.out_root)
    payload = {"prompt": args.prompt, "family": "minimax_h3", "models": {},
               "width": args.width, "height": args.height, "frames": args.frames,
               "steps": args.steps, "seed": args.seed, "quant": args.quant,
               "cfg": 1.0, "fps": 24, "audio": True, "lora": [],
               "ref_images": [], "ref_videos": [], "ref_audios": [],
               "first_frame": "", "last_frame": "", "tae": False, "upscale": 0,
               "out_prefix": args.out_prefix}
    print(f"[smoke] {args.width}x{args.height} x{args.frames} frames, {args.steps} steps, "
          f"quant={args.quant}", flush=True)
    t0 = time.perf_counter()
    res = api.run_video(payload)
    wall = time.perf_counter() - t0
    m = res["metrics"]
    v = m.get("video") or {}
    brief = {k: m.get(k) for k in ("family", "mean_step_seconds", "step_seconds",
                                   "stage_seconds", "peak_bytes", "condition_seconds",
                                   "frames", "te_residency", "dit_residency",
                                   "load_counts", "embeds_source", "mp4")}
    brief["video"] = {k: v.get(k) for k in ("flat", "static", "motion", "rms", "nan", "inf",
                                            "audio_rms", "audio_silent")}
    print(f"[smoke] wall={wall:.2f}s", flush=True)
    print(json.dumps(brief, ensure_ascii=False, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())