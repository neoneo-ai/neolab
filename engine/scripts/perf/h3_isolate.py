"""MiniMaxH3 出片隔离对照：把 M7 G5 t2va 基线的三个变量逐个拨回，定位画质/一致性归谁。

背景：M7 基线 `reports/samples/M7_g5_t2va_0_minimax_h3_latents.pt` 跑在
ref2va DiT + fp16 视频 VAE + bf16 TE 上；此后出厂档改过两处（DiT 默认 ref2va→fl2va、
TE 默认 bf16 反量化→int8 码直挂），视频 VAE 默认也换过 int8。直接拿新默认发跟基线比
是三个变量一起动，差多少说不清谁的责任。

本脚本按 `--dit` / `--vae` / `--te-quant` 显式拨档，跑同一 prompt / seed / 几何，
把 latent 与基线逐段对照（cos / rel_l2 / maxabs），让「换了哪一档、动了多少」落在数上。

用法：
  # 全拨回基线档（应当与基线逐位/近逐位同 —— 管线完整性的判据）
  python scripts/perf/h3_isolate.py --dit=ref2va --vae=fp16 --te-quant=bf16 --tag=ISObase
  # 只换 TE 档（DiT/VAE 保持基线档）
  python scripts/perf/h3_isolate.py --dit=ref2va --vae=fp16 --te-quant=int8 --tag=ISOte8
  # 只换 DiT 档
  python scripts/perf/h3_isolate.py --dit=fl2va --vae=fp16 --te-quant=bf16 --tag=ISOf2v
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import registry
from neolab.core.api import EngineAPI
from neolab.core.schema import validate_video
from neolab.core.video import generate_video
from neolab.core.schema import VideoRequest

DIT = {"ref2va": "minimax_h3_ref2va_int8_convrot.safetensors",
       "fl2va": "minimax_h3_fl2va_int8_convrot.safetensors"}
VAE = {"fp16": "minimax_h3_video_vae_fp16.safetensors",
       "int8": "minimax_h3_video_vae_int8_convrot.safetensors"}
BASELINE = ROOT / "reports" / "samples" / "M7_g5_t2va_0_minimax_h3_latents.pt"
PROMPT = "a portrait of an elderly woman with silver hair, warm window light, shot on 85mm"


def main(argv=None):
    ap = argparse.ArgumentParser(description="MiniMaxH3 出片隔离对照")
    ap.add_argument("--dit", default="ref2va", choices=sorted(DIT))
    ap.add_argument("--vae", default="fp16", choices=sorted(VAE))
    ap.add_argument("--te-quant", default="bf16", choices=("int8", "bf16"))
    ap.add_argument("--tag", default="ISO")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--frames", type=int, default=22)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compare", default=str(BASELINE))
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("no CUDA")
        return 1
    out_root = ROOT / "reports" / "perf" / "isolate"
    api = EngineAPI(device="cuda", out_root=str(out_root))
    payload = {"prompt": PROMPT, "family": "minimax_h3",
               "models": {"dit": DIT[args.dit], "video_vae": VAE[args.vae]},
               "width": 480, "height": 256, "frames": args.frames, "steps": args.steps,
               "seed": args.seed, "quant": "int8", "cfg": 1.0, "fps": 24, "audio": True,
               "lora": [], "ref_images": [], "ref_videos": [], "ref_audios": [],
               "first_frame": "", "last_frame": "", "tae": False, "upscale": 0,
               "out_prefix": args.tag}
    req = VideoRequest.from_dict(payload)
    spec, paths = registry.resolve_video_request(req)
    validate_video(req, spec)
    print(f"[iso] dit={args.dit} vae={args.vae} te_quant={args.te_quant} "
          f"-> {Path(paths['dit']).name} / {Path(paths['video_vae']).name}", flush=True)

    t0 = time.perf_counter()
    out = generate_video(req, spec, api.session, paths, out_dir=out_root,
                         options={"quant": req.quant, "lora": req.lora,
                                  "te_quant": args.te_quant, "save_latents": True})
    wall = time.perf_counter() - t0
    m = out["metrics"]
    print(f"[iso] wall={wall:.2f}s condition_load="
          f"{m.get('stage_seconds', {}).get('condition_load')}s "
          f"mean_step={m.get('mean_step_seconds')}s", flush=True)

    lat = out.get("paths", {}).get("latents") or next(iter(out_root.glob(f"{args.tag}_minimax_h3_latents.pt")), None)
    if lat is None or not Path(lat).is_file():
        print("[iso] no latents file found", flush=True)
        return 1
    new = torch.load(lat, map_location="cpu", weights_only=False)
    ref = torch.load(args.compare, map_location="cpu", weights_only=False)
    report = {"tag": args.tag, "dit": args.dit, "vae": args.vae, "te_quant": args.te_quant,
              "wall_seconds": round(wall, 2), "latents": str(lat), "rows": {}}
    for key in ("video_rows", "audio_rows"):
        if key not in new or key not in ref:
            continue
        x, y = ref[key].float(), new[key].float()
        d = (x - y).abs()
        cos = float(torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0))
        report["rows"][key] = {"cos": round(cos, 6), "maxabs": round(float(d.max()), 4),
                               "meanabs": round(float(d.mean()), 4),
                               "rel_l2": round(float(d.norm() / x.norm()), 6),
                               "bitwise": bool(torch.equal(x, y))}
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    dest = out_root / f"{args.tag}_isolate.json"
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())