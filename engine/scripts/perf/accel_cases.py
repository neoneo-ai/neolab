"""Acceleration case matrix for MiniMax-H3 video.

One test case per acceleration method, each expanding to an `h3_video_bench.py`
(or `vp_batch_leg.py`) invocation against a fixed reference geometry, so every
leg is comparable to the others and to the measured ledger in
`reports/perf/video-perf-report.md`.

Free leg (no GPU burn): print the commands without running them.

    python scripts/perf/accel_cases.py --dry
    python scripts/perf/accel_cases.py --only base,attn-sol,tea
    python scripts/perf/accel_cases.py                 # all cases, GPU

Leg JSONs land in `reports/perf/video_perf/` (same schema `h3_video_bench.py`
writes), so `python scripts/perf/vp_summarize.py` reads them back as one table.

Reference geometry is 864x480x56f at 8 steps unless a case says otherwise: that
is the geometry the existing measured ledger uses, so a fresh run is directly
comparable to the published numbers.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
BENCH = str(ROOT / "scripts" / "perf" / "h3_video_bench.py")
BATCH = str(ROOT / "scripts" / "perf" / "vp_batch_leg.py")

# Model root resolution mirrors the engine's own precedence:
# --model-root > NEO_MODEL_ROOT > derived <repo root>/models. ROOT is the engine
# subtree, so the repo root is its parent.
MODEL_ROOT = Path(os.environ.get("NEO_MODEL_ROOT") or (ROOT.parent / "models"))

# The TE tokenizer is a separate knob (NEO_TE_TOKENIZER, default unset). The
# in-process bench does not go through the studio's resolution, so resolve it
# here from the model root when the caller has not set it.
if not os.environ.get("NEO_TE_TOKENIZER"):
    cand = MODEL_ROOT / "tokenizers" / "qwen25_tokenizer"
    if (cand / "vocab.json").is_file():
        os.environ["NEO_TE_TOKENIZER"] = str(cand)

PROMPT = ("A red paper boat drifting down a rain-soaked city street at night, "
          "neon signs reflecting in puddles, slow dolly forward, shallow focus.")

# Shared reference geometry for every case.
SIZE = "864x480"
FRAMES = 56
STEPS = 8
SEED = 0

TURBO4 = "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
TURBO8 = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
PI4 = "pi_h3_1_5_4step_adapter.safetensors"
PI2 = "pi_h3_1_5_2step_adapter.safetensors"
PI4_DWD = "pi_h3_1_5_4step_dwd_adapter.safetensors"
PI2_DWD = "pi_h3_1_5_2step_dwd_adapter.safetensors"

# Quantisation is a property of the DiT file, not a flag alone: requesting a
# quant the DiT header does not carry is an explicit `quant_file_mismatch`.
# Point each quant case at a DiT file that actually carries that quant.
DIT_W6A8 = "minimax_h3_fl2va_pruned_w6a8.safetensors"
DIT_W4A8 = "Minimax-h3_Singularity_ref2va_v1.3_Pruned_w4a8.safetensors"

# id -> (method label, extra bench flags, notes)
CASES = {
    "base": ("baseline: int8 + flex + simple, 8 steps", [], "the reference every other case is read against"),
    "attn-flexfused": ("attn flex_fused", ["--attn", "flex_fused"], "fused flex kernel"),
    "attn-sage": ("attn sage", ["--attn", "sage"], "SageAttention"),
    "attn-sol": ("attn sol", ["--attn", "sol"], "SOL attention"),
    "tea": ("step cache: TeaCache", ["--step-cache", "tea"], "skip-recompute across steps"),
    "quant-w6a8": ("quant w6a8", ["--quant", "w6a8", "--dit", DIT_W6A8],
                   "weight 6-bit / activation 8-bit; DiT must carry that quant"),
    "quant-w4a8": ("quant w4a8", ["--quant", "w4a8", "--dit", DIT_W4A8],
                   "weight 4-bit / activation 8-bit; ref2va DiT (no fl2va w4a8 on disk)"),
    "quant-bf16": ("quant bf16", ["--quant", "bf16"],
                   "no quantisation; needs a bf16 DiT — none for fl2va on this machine"),
    "piflow-4": ("distill pi-H3, pi_flow 4 steps",
                 ["--scheduler", "pi_flow", "--steps", "4", "--adapter", PI4],
                 "few-step distillation adapter"),
    "piflow-2": ("distill pi-H3, pi_flow 2 steps",
                 ["--scheduler", "pi_flow", "--steps", "2", "--adapter", PI2],
                 "few-step distillation adapter"),
    "dwd-4": ("DWD pixel refinement, pi_flow 4 steps",
              ["--scheduler", "pi_flow", "--steps", "4", "--adapter", PI4_DWD],
              "DWD variant of the pi-H3 adapter"),
    "dwd-2": ("DWD pixel refinement, pi_flow 2 steps",
              ["--scheduler", "pi_flow", "--steps", "2", "--adapter", PI2_DWD],
              "DWD variant of the pi-H3 adapter"),
    "turbo4": ("turbo LoRA, 4 steps", ["--lora", TURBO4, "--steps", "4"], "Comfy-Org fl2v turbo LoRA"),
    "turbo8": ("turbo LoRA, 8 steps", ["--lora", TURBO8, "--steps", "8"], "Comfy-Org fl2v turbo LoRA"),
    "twopass": ("two-pass upsampling", ["--two-pass"], "second pass refines the latent"),
    "res-off": ("residency off", ["--residency", "off"], "release weights between legs"),
    "res-cpu": ("residency cpu", ["--residency", "cpu"], "keep weights on CPU"),
}

# Cases that go through the batch harness instead of the single-shot one.
BATCH_CASES = {
    "batch2": ("batch n=2 (shared session load)",
               ["--sizes", SIZE, "--frames", str(FRAMES), "--steps", str(STEPS),
                "--prompts", PROMPT + ",A lone figure with an umbrella crosses the same street, handheld camera"],
               "one batch_video job carrying two prompts"),
}


# Cases that need a geometry other than the reference one. two_pass v1 requires
# target width and height both %64==0; 864x480 is not (864/64=13.5), 896x512 is.
GEOM_OVERRIDE = {
    "twopass": ("896x512", 56),
}


def bench_cmd(case_id: str, label: str, extra: list, out_dir: Path) -> list:
    size, frames = GEOM_OVERRIDE.get(case_id, (SIZE, FRAMES))
    return [PY, BENCH, "--sizes", size, "--frames", str(frames), "--steps", str(STEPS),
            "--seed", str(SEED), "--prompt", PROMPT, "--rounds", "1",
            "--label", f"vp_{case_id}", "--out", str(out_dir)] + extra


def batch_cmd(case_id: str, extra: list, out_dir: Path) -> list:
    return [PY, BATCH, "--sizes", SIZE, "--frames", str(FRAMES), "--steps", str(STEPS),
            "--label", f"vp_{case_id}", "--out", str(out_dir)] + extra


def main(argv=None):
    ap = argparse.ArgumentParser(description="MiniMax-H3 acceleration case matrix")
    ap.add_argument("--only", default="", help="comma-separated case ids; default = all")
    ap.add_argument("--dry", action="store_true", help="print commands, do not run")
    ap.add_argument("--out", default=str(ROOT / "reports" / "perf" / "video_perf"))
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = [c.strip() for c in args.only.split(",") if c.strip()] if args.only else list(CASES)
    unknown = [c for c in wanted if c not in CASES and c not in BATCH_CASES]
    if unknown:
        print(f"unknown case ids: {', '.join(unknown)}")
        print(f"known: {', '.join(sorted(CASES))} {', '.join(sorted(BATCH_CASES))}")
        return 2

    rows = []
    for case_id in wanted:
        if case_id in CASES:
            label, extra, note = CASES[case_id]
            cmd = bench_cmd(case_id, label, extra, out_dir)
        else:
            label, extra, note = BATCH_CASES[case_id]
            cmd = batch_cmd(case_id, extra, out_dir)
        rows.append((case_id, label, note, cmd))

    if args.dry:
        for case_id, label, note, cmd in rows:
            print(f"## {case_id}  {label}")
            print(f"   # {note}")
            print("   " + " ".join(cmd))
            print()
        print(f"{len(rows)} cases; reference geometry {SIZE}x{FRAMES}f @ {STEPS} steps, seed {SEED}")
        return 0

    for case_id, label, note, cmd in rows:
        print(f"== {case_id}  {label}")
        proc = subprocess.run(cmd, cwd=str(ROOT))
        print(f"   exit={proc.returncode}")
    print("\nrun `python scripts/perf/vp_summarize.py` to fold the new legs into one table")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())