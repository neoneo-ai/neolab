"""T8 batch leg: one batch_video job carrying N prompts (shared session load).

Writes the same leg-shaped JSON as `h3_video_bench.py` so the T10 aggregator
reads one schema. Batch-level evidence: `load_counts` per role must be 1 and
the session-reuse strategy line must be present.

  python scripts/perf/vp_batch_leg.py --sizes 864x480 --frames 56 --steps 8 \
      --prompts "a,..." --label vp_p8_batch2 --out reports/perf/video_perf
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description="batch_video leg (T8)")
    ap.add_argument("--sizes", default="864x480")
    ap.add_argument("--frames", type=int, default=56)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--prompt", dest="prompts", action="append", default=None,
                    help="repeatable prompt (N repetitions = batch size N)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quant", default="int8")
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--scheduler", default="simple")
    ap.add_argument("--attn", default="flex")
    ap.add_argument("--label", default="vp_batch")
    ap.add_argument("--out", default=str(ROOT / "reports" / "perf" / "video_perf"))
    args = ap.parse_args(argv)

    from neolab.core.api import EngineAPI

    prompts = [str(p).strip() for p in (args.prompts or []) if str(p).strip()]
    if not prompts:
        raise SystemExit("at least one --prompt is required")
    width, height = (int(x) for x in args.sizes.split("x"))

    api = EngineAPI(device="cuda", out_root=args.out)
    payload = {"prompts": prompts, "family": "minimax_h3", "models": {},
               "width": width, "height": height, "frames": args.frames,
               "steps": args.steps, "seed": args.seed, "quant": args.quant,
               "cfg": 1.0, "fps": 24, "audio": True,
               "sampler": args.sampler, "scheduler": args.scheduler,
               "attn": args.attn, "step_cache": "off", "step_cache_threshold": 0.0,
               "lora": [], "ref_images": [], "ref_videos": [], "ref_audios": [],
               "first_frame": "", "last_frame": "", "tae": False, "upscale": 0,
               "out_prefix": args.label}

    t0 = time.time()
    try:
        res = api.run_batch_video(payload)
    except Exception as exc:  # explicit failure, not silent
        res = {"error": type(exc).__name__, "error_message": str(exc)}
    wall = time.time() - t0

    job = res.get("job") or {}
    metrics = res.get("metrics") or {}
    shots = metrics.get("shots") or []

    leg = {
        "label": args.label, "kind": "batch_video", "n_prompts": len(prompts),
        "size": f"{width}x{height}", "frames": args.frames, "steps": args.steps,
        "seed": args.seed, "quant": args.quant, "sampler": args.sampler,
        "scheduler": args.scheduler, "attn": args.attn,
        "wall_seconds": round(wall, 3),
        "error": res.get("error"), "error_message": res.get("error_message"),
        "batch": {"count": metrics.get("count"), "succeeded": metrics.get("succeeded"),
                  "failed": metrics.get("failed")},
        "load_counts": metrics.get("load_counts"),
        "promote_counts": metrics.get("promote_counts"),
        "te_residency": metrics.get("te_residency"),
        "dit_residency": metrics.get("dit_residency"),
        "peak_bytes": metrics.get("peak_bytes"),
        "stage_seconds": metrics.get("stage_seconds"),
        "session": metrics.get("session"),
        "shots": [{"index": s.get("index"), "mp4": s.get("mp4"),
                   "sha256": sha256_file(s["mp4"]) if s.get("mp4") else None,
                   "video": s.get("video"), "error": s.get("error")} for s in shots],
    }

    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"vp_batch_{stamp}.json"
    out_path.write_text(json.dumps({
        "meta": {"stamp": stamp, "kind": "t8-batch", "label": args.label,
                 "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                 "gpu_total_mib": (torch.cuda.get_device_properties(0).total_memory >> 20)
                 if torch.cuda.is_available() else None,
                 "platform": platform.platform(),
                 "env_neo": {k: v for k, v in os.environ.items() if k.startswith("NEO_")}},
        "legs": [leg]}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(leg, ensure_ascii=False, indent=2))
    print(f"\nWROTE {out_path}")
    return 0 if not leg["error"] else 1


if __name__ == "__main__":
    raise SystemExit(main())