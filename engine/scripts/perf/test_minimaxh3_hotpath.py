"""Quick MiniMaxH3 inference test with hot path optimization."""
import os
os.environ['NEOLAB_MINIMAX_HOT_PATH'] = '1'

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.engine.api import EngineAPI

# Simple test: run one inference with and without hot path
device = "cuda"
api = EngineAPI(device=device)

# Test payload for MiniMaxH3 (t2va)
payload = {
    "prompt": "A beautiful sunset over the ocean, cinematic lighting",
    "family": "minimax_h3",
    "models": {
        "dit": r"F:/models/diffusion_models/MiniMaxH3/minimax_h3_fl2va_int8_convrot.safetensors",
        "te": r"F:/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        "video_vae": r"F:/models/vae/minimax_h3_video_vae_int8_convrot.safetensors",
        "audio_vae": r"F:/models/vae/minimax_h3_audio_vae_fp32.safetensors",
    },
    "width": 320,
    "height": 320,
    "frames": 22,  # minimum for MiniMaxH3
    "steps": 4,
    "seed": 42,
    "cfg": 1.0,
    "fps": 24,
    "quant": "int8",
    "lora": [],
    "ref_images": [],
    "ref_videos": [],
    "ref_audios": [],
    "first_frame": "",
    "last_frame": "",
    "tae": False,
    "upscale": 0,
    "audio": True,
}

print(f"Testing MiniMaxH3 with hot path ON (NEOLAB_MINIMAX_HOT_PATH=1)")
print(f"Device: {device}")
print(f"VRAM free: {torch.cuda.mem_get_info()[0] / 2**20:.0f} MiB")

# Warmup
print("Warmup run...")
try:
    res = api.run_video(payload)
    print(f"Warmup done: {res['metrics'].get('mean_step_seconds', 'N/A')} s/step")
except Exception as e:
    print(f"Warmup failed: {e}")
    # Try to see what models are needed
    import traceback
    traceback.print_exc()

# Timed runs
times = []
for i in range(3):
    print(f"\nRun {i+1}/3...")
    t0 = time.perf_counter()
    try:
        res = api.run_video(payload)
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        print(f"  Total: {elapsed:.2f}s, Per step: {res['metrics'].get('mean_step_seconds', 'N/A')}s")
        print(f"  Peak VRAM: {res['metrics'].get('peak_bytes', 0) / 2**20:.0f} MiB")
    except Exception as e:
        print(f"  Failed: {e}")
        import traceback
        traceback.print_exc()

if times:
    print(f"\n=== RESULTS (hot path ON) ===")
    print(f"Mean total time: {sum(times)/len(times):.2f}s")
    print(f"Mean step time: {sum(times)/len(times)/4:.4f}s/step")

# Now test with hot path OFF
print("\n\n=== Testing with hot path OFF ===")
os.environ['NEOLAB_MINIMAX_HOT_PATH'] = '0'

# Need to reload the module to pick up the env var
import importlib
import neolab.engine.families.minimaxh3 as mh3
importlib.reload(mh3)

# Create new API instance
api2 = EngineAPI(device=device)

times_off = []
for i in range(3):
    print(f"\nRun {i+1}/3 (hot path OFF)...")
    t0 = time.perf_counter()
    try:
        res = api2.run_video(payload)
        elapsed = time.perf_counter() - t0
        times_off.append(elapsed)
        print(f"  Total: {elapsed:.2f}s, Per step: {res['metrics'].get('mean_step_seconds', 'N/A')}s")
    except Exception as e:
        print(f"  Failed: {e}")

if times_off:
    print(f"\n=== RESULTS (hot path OFF) ===")
    print(f"Mean total time: {sum(times_off)/len(times_off):.2f}s")
    print(f"Mean step time: {sum(times_off)/len(times_off)/4:.4f}s/step")

if times and times_off:
    speedup = (sum(times_off)/len(times_off)) / (sum(times)/len(times))
    print(f"\n=== SPEEDUP: {speedup:.2f}x ===")