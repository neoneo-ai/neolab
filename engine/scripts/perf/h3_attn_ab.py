"""MiniMaxH3 注意力档（flex/sage/sol）时间+质量对比：同几何/同种子/同量化，只换 attn。

时间：逐腿 wall / mean_step_seconds / stage_seconds（会话缓存键含 attn，每腿整卸重装，
装载成本逐段落账、不混进步时；首腿可能付 TE embeds，后续腿吃 embeds 缓存，
embeds_source 自证）。
质量：对首腿（基线，默认 flex）的 latent 余弦 / 相对 L2 / 平均绝对差（video_rows +
audio_rows，与 h3_prompt_ab 同口径）+ 引擎出片侧判据（flat/static/motion/rms/nan/inf/
audio_rms/audio_silent）。sage = INT8 稠密 SDPA（pip sageattention 优先，缺席落
comfy_kitchen int8 核），sol = comfy_kitchen sol_attn 块稀疏（tau=1.0，条件前缀行走
sink 精确通道）；两档相对稠密都有数值偏移，取舍就是本脚本要测的。

非基线腿显式失败 = 落账进报告继续跑下一腿（失败原因不吞）；基线腿失败 = 整发终止。

用法：
  python scripts/perf/h3_attn_ab.py                          # 部署口径：480x256 x56 帧 / 20 步 / int8
  python scripts/perf/h3_attn_ab.py --attn=flex,sol --frames=22 --steps=8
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
from neolab.errors import EngineError
from neolab.families.minimaxh3 import hot_path_status

PROMPT = "古装美女在烛光下比心，浅景深，电影感"
VIDEO_KEYS = ("flat", "static", "motion", "rms", "nan", "inf",
              "audio_rms", "audio_peak", "audio_silent")


def run_leg(api, attn, args):
    payload = {"prompt": PROMPT, "family": "minimax_h3", "models": {},
               "width": args.width, "height": args.height, "frames": args.frames,
               "steps": args.steps, "seed": args.seed, "quant": args.quant,
               "cfg": 1.0, "fps": 24, "audio": True, "lora": [],
               "ref_images": [], "ref_videos": [], "ref_audios": [],
               "first_frame": "", "last_frame": "", "tae": False, "upscale": 0,
               "attn": attn, "out_prefix": f"ATTN_{attn}"}
    t0 = time.perf_counter()
    try:
        res = api.run_video(payload)
    except EngineError as exc:
        return {"attn": attn, "error": {"code": exc.code, "message": str(exc),
                                        "details": exc.details}}
    wall = time.perf_counter() - t0
    m = res["metrics"]
    v = m.get("video") or {}
    leg = {"attn": attn, "wall_s": round(wall, 2),
           "mean_step_s": m.get("mean_step_seconds"),
           "step_seconds": m.get("step_seconds"),
           "stage_seconds": m.get("stage_seconds"),
           "peak_bytes": m.get("peak_bytes"),
           "peak_gib": round((m.get("peak_bytes") or 0) / 2**30, 2),
           "condition_seconds": m.get("condition_seconds"),
           "embeds_source": m.get("embeds_source"),
           "load_counts": m.get("load_counts"),
           "video": {k: v.get(k) for k in VIDEO_KEYS},
           "mp4": m.get("mp4"), "latents_pt": m.get("latents_pt")}
    print(f"[attn] {attn}: wall={leg['wall_s']}s mean_step={leg['mean_step_s']}s "
          f"embeds={leg['embeds_source']} peak={leg['peak_gib']}GiB", flush=True)
    return leg


def load_latents(leg):
    p = leg.get("latents_pt")
    if not p or not Path(p).exists():
        return None
    return torch.load(p, map_location="cpu", weights_only=False)


def latent_diff(base, other):
    out = {}
    for key in ("video_rows", "audio_rows"):
        x, y = base[key].float(), other[key].float()
        d = (x - y).abs()
        out[key] = {"cos": round(float(torch.nn.functional.cosine_similarity(
                        x.flatten(), y.flatten(), dim=0)), 6),
                    "rel_l2": round(float(d.norm() / x.norm()), 6),
                    "meanabs": round(float(d.mean()), 4)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="MiniMaxH3 注意力档时间+质量对比")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--frames", type=int, default=56)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quant", default="int8")
    ap.add_argument("--attn", default="flex,sage,sol")
    ap.add_argument("--out-root", default=str(ROOT / "reports" / "perf" / "attn"),
                    help="产物与报告根（换几何要换目录：latents.pt 名不带几何，同目录会互相覆盖）")
    args = ap.parse_args(argv)

    modes = [m.strip() for m in args.attn.split(",") if m.strip()]
    if len(modes) < 2:
        print("对比至少要两档 --attn=a,b", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("no CUDA", file=sys.stderr)
        return 1

    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    api = EngineAPI(device="cuda", out_root=str(out_root))

    hp = hot_path_status()
    print(f"[attn] hot_path: sage_kernel={hp.get('sage_kernel')} sol={hp.get('sol')} "
          f"optimal={hp.get('optimal_backend')} backends={hp.get('available_backends')}",
          flush=True)

    legs, latents = {}, {}
    for i, attn in enumerate(modes):
        legs[attn] = run_leg(api, attn, args)
        if "error" in legs[attn]:
            err = legs[attn]["error"]
            print(f"[attn] {attn} FAILED: {err['code']} {err['message']}", flush=True)
            if i == 0:
                return 3
            continue
        latents[attn] = load_latents(legs[attn])

    baseline = modes[0]
    quality = {}
    for attn in modes[1:]:
        if latents.get(baseline) is not None and latents.get(attn) is not None:
            quality[attn] = {"baseline": baseline,
                             **latent_diff(latents[baseline], latents[attn])}

    report = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
              "config": {"width": args.width, "height": args.height, "frames": args.frames,
                         "steps": args.steps, "seed": args.seed, "quant": args.quant,
                         "prompt": PROMPT, "cfg": 1.0, "fps": 24, "audio": True},
              "hot_path": {"sage_kernel": hp.get("sage_kernel"), "sol": hp.get("sol"),
                           "available_backends": hp.get("available_backends"),
                           "optimal_backend": hp.get("optimal_backend")},
              "legs": legs, "quality_vs_baseline": quality}
    rep = out_root / "h3_attn_ab.json"
    rep.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
                   encoding="utf-8")
    print(json.dumps({"quality_vs_baseline": quality,
                      "legs": {k: {"wall_s": v.get("wall_s"), "mean_step_s": v.get("mean_step_s"),
                                   "peak_gib": v.get("peak_gib"), "error": v.get("error")}
                               for k, v in legs.items()}},
                     ensure_ascii=False, indent=2), flush=True)
    print(f"[attn] report -> {rep}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())