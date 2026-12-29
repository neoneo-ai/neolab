"""two_pass 生产路径冒烟（plan .kilo/plans/1797589013243 Phase 2）：硬门三枚。

腿（各跑独立子进程，宿主内存由 OS 回收——同 spike 口径）：
  P0  标准单遍 @672x384（首遍 parity 参照，解码侧 upscale=2 目检）
  P1  two_pass @1344x768（生产路径：api.run_video + two_pass=True）
  P2  P1 同参重放（确定性：最终 video+audio 行逐位）
  P1s P1 换 ref_style_b（生效代理：换参考逐帧差 > 12，M8 同口径）

硬门（父进程聚合，账落 reports/two_pass_smoke.json）：
  first_pass_parity  P1 meta.two_pass_first ≡ P0 latents 逐位
  determinism        P2 ≡ P1 最终行逐位
  ref_swap_gt12      P1 vs P1s 逐帧平均绝对差 > 12
另落音频削波附注（audio_peak / audio_rms，报告 §5/§7.5 口径）。

用法（GPU 窗口纪律）：
  ..\\.venv\\Scripts\\python scripts\\harness\\gpu_window.py --dirty-above-mib=24300 -- ^
      ..\\.venv\\Scripts\\python scripts\\harness\\two_pass_smoke.py
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import os  # noqa: E402

import torch  # noqa: E402

REPO_ROOT = ROOT.parent
# Model root: env override, else derived <repo root>/models (portable default, no drive letter).
MODEL_ROOT = Path(os.environ.get("NEO_MODEL_ROOT", "").strip() or (REPO_ROOT / "models"))
OUT_ROOT = ROOT / "reports" / "samples"
SMOKE_ROOT = ROOT / "reports"
SEED = 7
FRAMES = 39
TARGET = (1344, 768)
FIRST = (672, 384)
PROMPT = ("a young woman in ornate ancient oriental dress with jeweled golden headdress and "
          "flowing veil, soft warm light, gentle motion as she turns toward the camera, "
          "delicate fabric and jewelry details")
REF2VA_DIT = "minimax_h3_ref2va_int8_convrot.safetensors"
# Derived from the model root / repo root (no machine-local drive letters):
PIKA_LORA_REF = str(MODEL_ROOT / "loras" / "MMH3" / "pika_h3_flex_ref2va_v1_bf16.safetensors")
REF_A = str(REPO_ROOT / "studio" / "data" / "input" / "东方异域古风人像写真.jpg")
REF_B = str(ROOT / "data" / "ref_style_b.png")


def _payload(name):
    """腿配方：ref2va dit + 配对 pika + 参考图；P0 首遍画布、P1/P2/P1s 目标画布 two_pass。"""
    if name == "P0":
        width, height, two_pass, upscale = FIRST[0], FIRST[1], False, 2.0
    else:
        width, height, two_pass, upscale = TARGET[0], TARGET[1], True, 0.0
    ref = REF_B if name.upper() == "P1S" else REF_A
    return {"prompt": PROMPT, "seed": SEED, "frames": FRAMES, "fps": 24,
            "steps": 8, "sampler": "euler", "scheduler": "simple",
            "quant": "int8", "attn": "flex", "width": width, "height": height,
            "models": {"dit": REF2VA_DIT},
            "lora": [{"path": PIKA_LORA_REF, "strength": 1.0}],
            "ref_images": [ref], "two_pass": two_pass, "upscale": upscale,
            "out_prefix": f"tp_smoke_{name.lower()}"}


def _leg(name):
    from neolab.core.api import EngineAPI
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    api = EngineAPI(device=device, out_root=str(OUT_ROOT))
    t0 = time.perf_counter()
    res = api.run_video(_payload(name))
    seconds = round(time.perf_counter() - t0, 2)
    m = res["metrics"]
    out = {"name": name, "seconds": seconds, "mp4": m.get("mp4"),
           "latents_pt": m.get("latents_pt"), "video": m["video"],
           "peak_bytes": m["peak_bytes"], "dit_load_mode": m.get("dit_load_mode"),
           "dit_resident_blocks": m.get("dit_resident_blocks")}
    if name == "P2":
        p1_lat = torch.load(OUT_ROOT / "tp_smoke_p1_minimax_h3_latents.pt", map_location="cpu")
        p2_lat = torch.load(OUT_ROOT / "tp_smoke_p2_minimax_h3_latents.pt", map_location="cpu")
        out["determinism"] = bool(
            torch.equal(p1_lat["video_rows"], p2_lat["video_rows"])
            and torch.equal(p1_lat["audio_rows"], p2_lat["audio_rows"]))
    try:
        api.unload()
    except Exception:
        pass
    leg_path = SMOKE_ROOT / f"two_pass_smoke_leg_{name}.json"
    leg_path.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
    print(f"[{name}] {seconds}s peak={m['peak_bytes'] / 2**20:.0f}MiB -> {leg_path.name}",
          flush=True)
    return 0


def _aggregate(ledger):
    sys.path.insert(0, str(ROOT / "scripts" / "harness"))
    from m7_video_smoke import mean_abs_video_diff, read_mp4_frames

    legs = ledger["legs"]
    checks = {}
    p1 = torch.load(legs["P1"]["latents_pt"], map_location="cpu")
    p0 = torch.load(legs["P0"]["latents_pt"], map_location="cpu")
    first = p1["meta"]["two_pass_first"]
    checks["first_pass_parity"] = bool(
        torch.equal(p0["video_rows"], first["video_rows"])
        and torch.equal(p0["audio_rows"], first["audio_rows"]))
    checks["determinism"] = bool(legs["P2"]["determinism"])
    d_swap = mean_abs_video_diff(read_mp4_frames(Path(legs["P1"]["mp4"])),
                                 read_mp4_frames(Path(legs["P1S"]["mp4"])))
    ledger["ref_swap_delta"] = round(d_swap, 3)
    checks["ref_swap_gt12"] = bool(d_swap > 12.0)
    ledger["audio_note"] = {"P1_peak": legs["P1"]["video"]["audio_peak"],
                            "P1_rms": legs["P1"]["video"]["audio_rms"]}
    ledger["hard_checks"] = checks
    ledger["pass"] = all(checks.values())
    (SMOKE_ROOT / "two_pass_smoke.json").write_text(
        json.dumps(ledger, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[OVERALL] hard_checks={checks} pass={ledger['pass']}")
    return 0 if ledger["pass"] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leg", default=None, help="internal: run one leg (P0/P1/P2/P1S)")
    args = ap.parse_args()
    if args.leg:
        return _leg(args.leg)
    ledger = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__,
              "legs": {}, "hard_checks": {}}
    for name in ("P0", "P1", "P2", "P1S"):
        rc = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                             f"--leg={name}"])
        if rc.returncode != 0:
            ledger["failed_leg"] = name
            return 1
        ledger["legs"][name] = json.loads(
            (SMOKE_ROOT / f"two_pass_smoke_leg_{name}.json").read_text(encoding="utf-8"))
    return _aggregate(ledger)


if __name__ == "__main__":
    sys.exit(main())