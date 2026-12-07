"""提示词敏感性 A/B：同几何/同种子/同档，只换 prompt，比 video_rows latent。

「出片跟提示词无关」要先分清两件事：条件没进 DiT（换 prompt latent 几乎不动），
还是条件进了但模型在冒烟几何下渲染不出对应内容（latent 动、画面对不上）。
本脚本只判第一件：两发 latent 的余弦/相对距离。

用法：python scripts/perf/h3_prompt_ab.py [--frames=22] [--steps=20]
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
from neolab.core.schema import VideoRequest, validate_video
from neolab.core.video import generate_video

PROMPTS = {"a": "古装美女在烛光下比心，浅景深，电影感",
           "b": "a red cube on a white table, static camera, no people"}


def run(api, prompt, tag, out_root, frames, steps, quant):
    payload = {"prompt": prompt, "family": "minimax_h3", "models": {},
               "width": 480, "height": 256, "frames": frames, "steps": steps,
               "seed": 0, "quant": quant, "cfg": 1.0, "fps": 24, "audio": True,
               "lora": [], "ref_images": [], "ref_videos": [], "ref_audios": [],
               "first_frame": "", "last_frame": "", "tae": False, "upscale": 0,
               "out_prefix": f"AB_{tag}"}
    req = VideoRequest.from_dict(payload)
    spec, paths = registry.resolve_video_request(req)
    validate_video(req, spec)
    t0 = time.perf_counter()
    out = generate_video(req, spec, api.session, paths, out_dir=out_root,
                         options={"quant": req.quant, "lora": req.lora,
                                  "save_latents": True})
    wall = time.perf_counter() - t0
    m = out["metrics"]
    lat = out.get("paths", {}).get("latents") or next(iter(out_root.glob(f"AB_{tag}_minimax_h3_latents.pt")), None)
    print(f"[ab] {tag} wall={wall:.1f}s embeds={m.get('embeds_source')} "
          f"mean_step={m.get('mean_step_seconds')} latents={lat}", flush=True)
    return torch.load(lat, map_location="cpu", weights_only=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description="H3 提示词敏感性 A/B")
    ap.add_argument("--frames", type=int, default=22)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--quant", default="int8", choices=("int8", "bf16"))
    args = ap.parse_args(argv)
    out_root = ROOT / "reports" / "perf" / "ab"
    out_root.mkdir(parents=True, exist_ok=True)
    api = EngineAPI(device="cuda", out_root=str(out_root))
    la = run(api, PROMPTS["a"], f"a_{args.quant}", out_root, args.frames, args.steps, args.quant)
    lb = run(api, PROMPTS["b"], f"b_{args.quant}", out_root, args.frames, args.steps, args.quant)
    report = {"frames": args.frames, "steps": args.steps, "quant": args.quant, "rows": {}}
    for key in ("video_rows", "audio_rows"):
        x, y = la[key].float(), lb[key].float()
        d = (x - y).abs()
        report["rows"][key] = {
            "cos": round(float(torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0)), 6),
            "rel_l2": round(float(d.norm() / x.norm()), 6),
            "meanabs": round(float(d.mean()), 4)}
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    (out_root / f"AB_ab_{args.quant}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())