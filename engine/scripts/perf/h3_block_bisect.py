"""块级发散二分：同 prompt/seed/几何下 int8 与 bf16 两档逐块前向指纹对比。

quant_sweep 已证 GEMM 层面等价（全 250 条 int8 张量 native vs eager worst rel_l2 ~0.0095），
本脚本把对比上移到整模前向：逐块记录输入/输出指纹（norm/mean/std/absmax + 跨步采样），
找「输入一致但输出跳出发散」的第一个块 —— 那就是 int8 直挂前向装配层（attach_qt_streaming
的 pre/post 钩子、QT 在 diffusers 前向里的分派）的发散点，而不是量化噪声。

用法：python scripts/perf/h3_block_bisect.py [--frames=22] [--steps=8] [--record-steps=3]
产物：reports/perf/block_bisect.json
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

PROMPT = "古装美女在烛光下比心，浅景深，电影感"
SAMPLE = 8192
FLAG = 0.10


class Recorder:
    def __init__(self, max_steps):
        self.max_steps = max_steps
        self.blocks = {}
        self._counts = {}

    def attach(self, model):
        blocks = list(model.transformer_blocks) + [model.token_refiner, model.norm_out]
        self.n_blocks = len(blocks)
        self.handles = [b.register_forward_hook(self._make(idx)) for idx, b in enumerate(blocks)]

    def _finger(self, t):
        flat = t.detach().float().reshape(-1)
        stride = max(1, flat.numel() // SAMPLE)
        sample = flat[::stride][:SAMPLE].cpu()
        return {"shape": list(t.shape), "numel": int(flat.numel()),
                "norm": float(flat.norm()), "mean": float(flat.mean()),
                "std": float(flat.std()), "absmax": float(flat.abs().max()),
                "sample": sample}

    def _make(self, idx):
        def hook(mod, args, output):
            step = self._counts.get(idx, 0)
            self._counts[idx] = step + 1
            if step >= self.max_steps:
                return
            rec = self.blocks.setdefault(idx, {"in": {}, "out": {}})
            tin = next((a for a in args if torch.is_tensor(a)), None)
            if tin is not None:
                rec["in"][step] = self._finger(tin)
            tout = output
            if isinstance(tout, (tuple, list)):
                tout = next((o for o in tout if torch.is_tensor(o)), None)
            if torch.is_tensor(tout):
                rec["out"][step] = self._finger(tout)
        return hook


def run_leg(api, quant, recorder, frames, steps, out_root):
    payload = {"prompt": PROMPT, "family": "minimax_h3", "models": {},
               "width": 480, "height": 256, "frames": frames, "steps": steps,
               "seed": 0, "quant": quant, "cfg": 1.0, "fps": 24, "audio": True,
               "lora": [], "ref_images": [], "ref_videos": [], "ref_audios": [],
               "first_frame": "", "last_frame": "", "tae": False, "upscale": 0,
               "out_prefix": f"Bisect_{quant}"}
    req = VideoRequest.from_dict(payload)
    spec, paths = registry.resolve_video_request(req)
    validate_video(req, spec)
    t0 = time.perf_counter()
    out = generate_video(req, spec, api.session, paths, out_dir=out_root,
                         options={"quant": req.quant, "lora": req.lora})
    wall = time.perf_counter() - t0
    print(f"[bisect] {quant} wall={wall:.1f}s steps={out['metrics'].get('steps')} "
          f"blocks_recorded={len(recorder.blocks)}", flush=True)
    return {"quant": quant, "wall_s": round(wall, 1), "blocks": recorder.blocks}


def rel_l2(a, b):
    if a is None or b is None:
        return None
    d = a - b
    return float(d.norm() / a.norm()) if float(a.norm()) > 0 else None


def compare(la, lb):
    rows, first_div = [], None
    for idx in sorted(set(la["blocks"]) | set(lb["blocks"])):
        a = la["blocks"].get(idx, {})
        b = lb["blocks"].get(idx, {})
        steps = (set(a.get("in", {})) | set(a.get("out", {}))
                 | set(b.get("in", {})) | set(b.get("out", {})))
        for step in sorted(steps):
            ia = a.get("in", {}).get(step)
            ib = b.get("in", {}).get(step)
            oa = a.get("out", {}).get(step)
            ob = b.get("out", {}).get(step)
            ri = rel_l2(ia["sample"] if ia else None, ib["sample"] if ib else None)
            ro = rel_l2(oa["sample"] if oa else None, ob["sample"] if ob else None)
            nr = (float(ob["norm"] / oa["norm"])
                  if oa and ob and float(oa["norm"]) > 0 else None)
            rows.append({"block": idx, "step": step,
                         "rel_in": None if ri is None else round(ri, 6),
                         "rel_out": None if ro is None else round(ro, 6),
                         "norm_ratio": None if nr is None else round(nr, 6)})
            if ro is not None and ro > FLAG and (ri is None or ri < FLAG / 2):
                if first_div is None or (step, idx) < (first_div["step"], first_div["block"]):
                    first_div = {"block": idx, "step": step, "rel_in": ri, "rel_out": ro,
                                 "norm_ratio": nr,
                                 "shape_a": oa["shape"], "shape_b": ob["shape"],
                                 "norm_a": oa["norm"], "norm_b": ob["norm"]}
    return rows, first_div


def main(argv=None):
    ap = argparse.ArgumentParser(description="H3 int8 vs bf16 块级发散二分")
    ap.add_argument("--frames", type=int, default=22)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--record-steps", type=int, default=3)
    args = ap.parse_args(argv)
    out_root = ROOT / "reports" / "perf"
    out_root.mkdir(parents=True, exist_ok=True)

    import neolab.families.minimaxh3 as fam
    legs = {}
    for quant in ("int8", "bf16"):
        rec = Recorder(args.record_steps)
        orig = fam.load_transformer

        def wrapper(*a, _rec=rec, _orig=orig, **kw):
            model, *rest = _orig(*a, **kw)
            _rec.attach(model)
            return (model, *rest)

        fam.load_transformer = wrapper
        try:
            api = EngineAPI(device="cuda", out_root=str(out_root))
            legs[quant] = run_leg(api, quant, rec, args.frames, args.steps, out_root)
        finally:
            fam.load_transformer = orig

    fp_path = out_root / "block_bisect_fingerprints.pt"
    torch.save({q: v["blocks"] for q, v in legs.items()}, fp_path)
    print("fingerprints saved", fp_path, flush=True)
    rows, first_div = compare(legs["int8"], legs["bf16"])
    per_block = {}
    for r in rows:
        cur = per_block.get(r["block"])
        if cur is None or (r["rel_out"] or 0) > (cur["rel_out"] or 0):
            per_block[r["block"]] = r
    report = {"flag": FLAG, "frames": args.frames, "steps": args.steps,
              "record_steps": args.record_steps,
              "legs": {q: {"wall_s": v["wall_s"], "n_blocks_recorded": len(v["blocks"])}
                       for q, v in legs.items()},
              "first_divergence": first_div,
              "per_block_worst": [per_block[k] for k in sorted(per_block)],
              "rows_step0": [r for r in rows if r["step"] == 0]}
    (out_root / "block_bisect.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    step0 = [r["rel_out"] for r in rows if r["step"] == 0 and r["rel_out"] is not None]
    print(json.dumps({"first_divergence": first_div,
                      "n_rows": len(rows),
                      "step0_max_rel_out": max(step0) if step0 else None},
                     ensure_ascii=False, indent=2), flush=True)
    print("saved", out_root / "block_bisect.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())