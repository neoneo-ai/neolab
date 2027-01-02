"""Quality loss of an acceleration leg against a reference leg.

Reads two MiniMax-H3 mp4s (same seed, same prompt, same geometry), decodes both
to frames, and reports per-frame SSIM / PSNR between corresponding frames.
SSIM / PSNR come from the engine's own pure-torch metrics
(`neolab.metrics.image`), same conventions as scikit-image defaults.

    python scripts/perf/accel_quality.py --ref <base.mp4> --cand <tea.mp4>
    python scripts/perf/accel_quality.py --pair vp_base:vp_tea

Frames are compared one-to-one by index; a length mismatch is an explicit error,
not a truncation.
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.metrics.image import psnr, ssim  # noqa: E402

PERF = ROOT / "reports" / "perf" / "video_perf"


def find_mp4(label: str) -> str:
    """Resolve a leg label to its mp4 via the leg JSONs in reports/perf/video_perf."""
    hits = []
    for path in sorted(glob.glob(str(PERF / "*.json"))):
        try:
            doc = json.load(open(path, encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for leg in doc.get("legs", []) or []:
            if leg.get("label") == label and leg.get("mp4"):
                hits.append(leg["mp4"])
    if not hits:
        raise SystemExit(f"no mp4 for label {label!r}")
    # Latest wins.
    return max(hits, key=lambda p: os.path.getmtime(p))


def load_frames(path: str) -> torch.Tensor:
    """Decode an mp4 to [T,C,H,W] float in [0,1]."""
    import av
    container = av.open(path)
    stream = container.streams.video[0]
    frames = []
    for frame in container.decode(stream):
        arr = frame.to_ndarray(format="rgb24")
        t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        frames.append(t)
    container.close()
    if not frames:
        raise SystemExit(f"no frames decoded from {path}")
    return torch.stack(frames)


def main(argv=None):
    ap = argparse.ArgumentParser(description="acceleration leg quality loss vs a reference leg")
    ap.add_argument("--ref", default="", help="reference mp4 path")
    ap.add_argument("--cand", default="", help="candidate mp4 path")
    ap.add_argument("--pair", default="", help="ref_label:cand_label (resolved via leg JSONs)")
    args = ap.parse_args(argv)

    ref = args.ref
    cand = args.cand
    if args.pair:
        a, _, b = args.pair.partition(":")
        ref = ref or find_mp4(a.strip())
        cand = cand or find_mp4(b.strip())
    if not ref or not cand:
        raise SystemExit("give --ref/--cand or --pair ref:cand")

    a = load_frames(ref)
    b = load_frames(cand)
    if a.shape != b.shape:
        raise SystemExit(f"shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")

    n = a.shape[0]
    # [T,C,H,W] -> [T,C,H,W]; ssim/psnr are per-sample over the batch dim.
    s = ssim(a, b, data_range=1.0)
    p = psnr(a, b, data_range=1.0)

    print(f"ref  : {ref}")
    print(f"cand : {cand}")
    print(f"frames: {n}  shape: {tuple(a.shape)}")
    print(f"SSIM  mean={s.mean().item():.4f}  min={s.min().item():.4f}  max={s.max().item():.4f}")
    print(f"PSNR  mean={p.mean().item():.2f} dB  min={p.min().item():.2f} dB  max={p.max().item():.2f} dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())