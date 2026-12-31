"""T0.2 decision mapping: run `neolab plan video` over the geometry x scheduler matrix.

Free leg (no GPU burn): plan reads the real card for the residency decision but
loads nothing. One JSON ledger per leg, plus a summary table on stdout.

  python scripts/perf/vp_t0_matrix.py
  python scripts/perf/vp_t0_matrix.py --out reports/perf/t0
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = Path(sys.executable)

# (label, width, height, frames, steps, scheduler, extra model roles)
GEOMETRY = [
    ("T1-360p-39f", 640, 352, 39),
    ("T1-360p-56f", 640, 352, 56),
    ("T2-480p-39f", 864, 480, 39),
    ("T2-480p-56f", 864, 480, 56),
    ("T2-480p-73f", 864, 480, 73),
    ("T3-480p-124f", 864, 480, 124),
    ("T3-portrait-124f", 768, 1344, 124),
]

SCHEDULERS = [
    ("simple-8", 8, "simple"),
    ("simple-20", 20, "simple"),
    ("piflow-4", 4, "pi_flow"),
    ("beta-8", 8, "beta"),
]

PROMPT = "A red paper boat drifting down a rain-soaked city street at night, neon reflections"


def run_plan(width, height, frames, steps, scheduler):
    cmd = [str(PY), "-m", "neolab.core", "plan", "video",
           "--family", "minimax_h3",
           "--size", f"{width}x{height}", "--frames", str(frames),
           "--steps", str(steps), "--scheduler", scheduler,
           "--prompt", PROMPT]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    try:
        body = json.loads(proc.stdout)
    except json.JSONDecodeError:
        body = {"_raw_stdout": proc.stdout[:2000], "_raw_stderr": proc.stderr[:2000]}
    return proc.returncode, body


def summarize(code, body):
    dec = body.get("decisions") or {}
    budget = dec.get("budget") or {}
    roles = dec.get("roles") or {}
    residency = dec.get("residency") or {}
    resolved = body.get("resolved") or {}
    dit = roles.get("dit") or {}
    return {
        "exit": code,
        "ok": body.get("ok"),
        "code": body.get("code"),
        "error": (body.get("error") or {}).get("message") if isinstance(body.get("error"), dict) else body.get("error"),
        "tokens": resolved.get("tokens"),
        "grid": resolved.get("grid"),
        "tier": budget.get("tier"),
        "predicted_peak_mib": budget.get("predicted_peak_mib"),
        "usable_mib": budget.get("usable_mib"),
        "over_mib": budget.get("over_mib"),
        "dit_mode": dit.get("mode"),
        "dit_est_resident_mib": dit.get("est_resident_mib"),
        "dit_reason": dit.get("reason"),
        "host_ram": dit.get("host_ram"),
        "residency": {k: (v or {}).get("predicted") for k, v in residency.items()},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="T0.2 plan matrix")
    ap.add_argument("--out", default=str(ROOT / "reports" / "perf" / "t0"))
    ap.add_argument("--prompt", default=PROMPT)
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")

    legs = []
    for label, width, height, frames in GEOMETRY:
        for sched_label, steps, scheduler in SCHEDULERS:
            name = f"{label}__{sched_label}"
            code, body = run_plan(width, height, frames, steps, scheduler)
            row = {"leg": name, "size": f"{width}x{height}", "frames": frames,
                   "steps": steps, "scheduler": scheduler}
            row.update(summarize(code, body))
            legs.append(row)
            (out_dir / f"vp_t0_{stamp}_{name}.json").write_text(
                json.dumps({"leg": name, "exit": code, "body": body},
                           ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{name:26s} exit={code} ok={row['ok']} "
                  f"tier={row['tier']} over={row['over_mib']} "
                  f"dit={row['dit_mode']} est={row['dit_est_resident_mib']} "
                  f"tokens={row['tokens']} residency={row['residency']}", flush=True)

    summary = {
        "meta": {"stamp": stamp, "kind": "t0-plan-matrix", "prompt": args.prompt,
                 "geometry": [g[0] for g in GEOMETRY],
                 "schedulers": [s[0] for s in SCHEDULERS]},
        "legs": legs,
    }
    out_path = out_dir / f"vp_t0_matrix_{stamp}.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWROTE {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())