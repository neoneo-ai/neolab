"""T10 aggregator: read every leg JSON under reports/perf/video_perf and print one table.

Single schema across the single-shot harness (`h3_video_bench.py`) and the batch
leg (`vp_batch_leg.py`): a leg is either a wall-clock measurement or an explicit
error code. No silent rows.

  python scripts/perf/vp_summarize.py [--dir reports/perf/video_perf]
"""
import argparse
import glob
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Leg order matches the plan's T3..T9 tables; anything unlisted still prints.
ORDER = [
    "vp_p1_cold20", "vp_p1_cold8", "vp_p1_warm", "vp_p1_noaudio",
    "vp_p2_pi4", "vp_p2_pi2", "vp_p2_dwd4", "vp_p2_dwd2", "vp_p2_turbo4", "vp_p2_vdn8",
    "vp_p3_w6a8", "vp_p3_w4a8", "vp_p3_bf16", "vp_p3_nvfp4",
    "vp_p4_flex", "vp_p4_flexfused", "vp_p4_sage", "vp_p4_sol", "vp_p4_tea",
    "vp_p5_plato", "vp_p6_dwd_upscale", "vp_p7_vdn_standard",
    "vp_p8_batch2", "vp_t9_portrait", "vp_t9_twopass",
]


def leg_key(leg, meta):
    # 存量 JSON 的腿级账没有 label（harness 后补的字段）；meta.label 是逐文件同值的兜底。
    return str(leg.get("label") or meta.get("label") or "")


def main(argv=None):
    ap = argparse.ArgumentParser(description="summarize video-perf legs")
    ap.add_argument("--dir", default=str(ROOT / "reports" / "perf" / "video_perf"))
    args = ap.parse_args(argv)

    rows = []
    for path in sorted(glob.glob(os.path.join(args.dir, "*.json"))):
        try:
            doc = json.load(open(path, encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        meta = doc.get("meta") or {}
        for leg in doc.get("legs") or []:
            rows.append((leg_key(leg, meta), leg, os.path.basename(path)))

    rows.sort(key=lambda r: (ORDER.index(r[0]) if r[0] in ORDER else len(ORDER), r[0]))

    print(f"{'leg':20s} {'geometry':16s} {'st':>3s} {'wall_s':>9s} {'step_s':>8s} "
          f"{'peak_MiB':>9s} {'tokens':>7s}  result")
    print("-" * 96)
    for label, leg, fname in rows:
        geom = f"{leg.get('size')}x{leg.get('frames')}f"
        steps = leg.get("steps")
        wall = leg.get("wall_seconds")
        step = leg.get("mean_step_seconds")
        peak = (leg.get("peak_bytes") or 0) / 2 ** 20
        tokens = leg.get("tokens")
        if leg.get("error"):
            result = f"BLOCKED {leg['error']}"
        elif leg.get("kind") == "batch_video":
            b = leg.get("batch") or {}
            result = f"batch n={b.get('count')} ok={b.get('succeeded')} fail={b.get('failed')}"
        else:
            result = "ok"
        fmt = lambda v, w=9, p=3: (f"{v:.{p}f}" if isinstance(v, (int, float)) else "-")
        print(f"{label:20s} {geom:16s} {str(steps):>3s} {fmt(wall):>9s} {fmt(step, 8):>8s} "
              f"{fmt(peak):>9s} {str(tokens) if tokens is not None else '-':>7s}  {result}")

    n_ok = sum(1 for _, leg, _ in rows if not leg.get("error"))
    n_blocked = sum(1 for _, leg, _ in rows if leg.get("error"))
    print(f"\n{len(rows)} legs: {n_ok} measured, {n_blocked} blocked/explicit-reject")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())