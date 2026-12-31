"""T0.2 re-run: pi_flow legs once the pi-H3 adapters are on disk.

Free leg (plan only). Writes reports/perf/t0/vp_t0_matrix_piflow.json.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
PROMPT = ("A red paper boat drifting down a rain-soaked city street at night, "
          "neon reflections")

GEO = [("T1-360p-39f", 640, 352, 39), ("T1-360p-56f", 640, 352, 56),
       ("T2-480p-39f", 864, 480, 39), ("T2-480p-56f", 864, 480, 56),
       ("T2-480p-73f", 864, 480, 73), ("T3-480p-124f", 864, 480, 124),
       ("T3-portrait-124f", 768, 1344, 124)]

VARIANTS = [("pi_flow", 4, "pi_h3_1_5_4step_adapter.safetensors"),
            ("pi_flow", 2, "pi_h3_1_5_2step_adapter.safetensors")]


def main():
    rows = []
    for label, width, height, frames in GEO:
        for scheduler, steps, adapter in VARIANTS:
            cmd = [PY, "-m", "neolab.core", "plan", "video", "--family", "minimax_h3",
                   "--size", f"{width}x{height}", "--frames", str(frames),
                   "--steps", str(steps), "--scheduler", scheduler,
                   "--model", f"adapter={adapter}", "--prompt", PROMPT]
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True,
                                  text=True, encoding="utf-8", errors="replace")
            try:
                body = json.loads(proc.stdout)
            except json.JSONDecodeError:
                body = {"_raw": proc.stdout[:500]}
            dec = body.get("decisions") or {}
            budget = dec.get("budget") or {}
            resolved = body.get("resolved") or {}
            row = {"leg": f"{label}__{scheduler}{steps}", "exit": proc.returncode,
                   "ok": body.get("ok"), "code": body.get("code"),
                   "message": body.get("message"),
                   "tokens": resolved.get("tokens"), "grid": resolved.get("grid"),
                   "over_mib": budget.get("over_mib"),
                   "usable_mib": budget.get("usable_mib")}
            rows.append(row)
            print(f"{row['leg']:34s} exit={row['exit']} ok={row['ok']} "
                  f"code={row['code']} tokens={row['tokens']} "
                  f"over={row['over_mib']} usable={row['usable_mib']}", flush=True)

    out = ROOT / "reports" / "perf" / "t0" / "vp_t0_matrix_piflow.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWROTE {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())