"""M6-P1 引擎冒烟（G5 出图判据）：用引擎核心出图，判非平图 / 换 prompt 画面变 / 逐位可复现。

用法：
  python scripts/m6_engine_smoke.py --family=krea2 --size=576x576 --steps=8 --seed=0
  python scripts/m6_engine_smoke.py --family=qwen21 --size=512x512 --steps=25 --seed=0 --attn=segmented
  python scripts/m6_engine_smoke.py --family=krea2 --size=256x256 --steps=4 --ref=data/ref_style_a.png
  --models=dit=x.safetensors,te=y.safetensors,vae=z.safetensors 换量化档（int8/fp8 自洽对比用）
  --lora=F:/models/loras/krea2/a.safetensors:0.8,b.safetensors:0.5 注入 LoRA/LoKr（强度缺省 1.0）
  --baseline 带 --lora 时加跑一条无 LoRA 对照腿（同 seed 同 prompt），报画面差与步时/显存差
  显存不够就先开窗口：python scripts/harness/gpu_window.py --perf -- python scripts/harness/m6_engine_smoke.py ...

判据（计划 G5）：
  1 非平图：核心已把平坦图当显式失败（`image_flat`），这里复核逐通道 std；
  2 同 seed 换 prompt：逐像素平均绝对差 > 12；
  3 逐位可复现：同参数跑两遍，PNG 字节逐位同；
  4 首步双前向逐位同（`first_step_bitwise`）；
  5 带参考时同 prompt 的无参考腿画面必须显著不同（参考 token 真进了循环）；
  6 显存账：峰值显存 + 各角色常驻字节写进 metrics（响应 JSON / 作业快照）。
"""
import copy
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from neolab.core.api import EngineAPI  # noqa: E402
from neolab.core.image import mean_abs_pixel_diff  # noqa: E402

OUT_ROOT = ROOT / "reports" / "samples"


def parse_size(v):
    if "x" in v:
        w, h = v.split("x", 1)
        return int(w), int(h)
    s = int(v)
    return s, s


def parse_loras(v):
    """`--lora=a.safetensors:0.8,b.safetensors` -> [{"path","strength"}]（强度缺省 1.0）。

    Windows 路径带盘符（`F:\\...`），所以只有尾段能当浮点数时才拆成强度，否则整串都是路径。
    """
    out = []
    for item in v.split(","):
        item = item.strip()
        if not item:
            continue
        head, sep, tail = item.rpartition(":")
        strength, path = 1.0, item
        if sep and head and tail.replace(".", "", 1).replace("-", "", 1).isdigit():
            strength, path = float(tail), head
        p = Path(path).expanduser()
        out.append({"path": str(p if p.is_absolute() else ROOT / p), "strength": strength})
    return out


def lora_summary(st):
    """metrics.lora 的摘要（targets/baked/bypass/forms/unmapped）：判读 LoRA/LoKr 真进没进循环。"""
    st = st or {}
    entries = st.get("entries") or []
    return {"targets": st.get("targets", 0), "baked": st.get("baked", 0), "bypass": st.get("bypass", 0),
            "forms": st.get("forms", {}), "unmapped": list(st.get("unmapped") or []),
            "sample": entries[:4]}


def main():
    family, size, steps, seed, cfg, neg, attn = "krea2", "576x576", 8, 0, 1.0, "", "flex"
    quant = "int8"
    out, prompts_file, limit = "M6_smoke", "data/prompts.txt", 2
    check_det = True
    refs, models, ref_res = [], {}, 1024
    loras, baseline = [], False
    for a in sys.argv[1:]:
        if a.startswith("--family="):
            family = a.split("=", 1)[1]
        elif a.startswith("--check-det="):
            check_det = a.split("=", 1)[1].lower() in ("1", "true", "yes")
        elif a.startswith("--size="):
            size = a.split("=", 1)[1]
        elif a.startswith("--steps="):
            steps = int(a.split("=", 1)[1])
        elif a.startswith("--seed="):
            seed = int(a.split("=", 1)[1])
        elif a.startswith("--cfg="):
            cfg = float(a.split("=", 1)[1])
        elif a.startswith("--neg="):
            neg = a.split("=", 1)[1]
        elif a.startswith("--attn="):
            attn = a.split("=", 1)[1]
        elif a.startswith("--quant="):
            quant = a.split("=", 1)[1]
        elif a.startswith("--out="):
            out = a.split("=", 1)[1]
        elif a.startswith("--limit="):
            limit = int(a.split("=", 1)[1])
        elif a.startswith("--prompts-file="):
            prompts_file = a.split("=", 1)[1]
        elif a.startswith("--ref="):
            refs = [str(ROOT / p.strip()) for p in a.split("=", 1)[1].split(",") if p.strip()]
        elif a.startswith("--ref-resolution="):
            ref_res = int(a.split("=", 1)[1])
        elif a.startswith("--models="):
            for kv in a.split("=", 1)[1].split(","):
                if "=" in kv:
                    r, n = kv.split("=", 1)
                    models[r.strip()] = n.strip()
        elif a.startswith("--lora="):
            loras = parse_loras(a.split("=", 1)[1])
        elif a == "--baseline":
            baseline = True
    w, h = parse_size(size)
    prompts = [l.strip() for l in (ROOT / prompts_file).read_text(encoding="utf-8-sig").splitlines()
               if l.strip() and not l.strip().startswith("#")][:limit]
    for p in refs:
        if not Path(p).is_file():
            raise SystemExit(f"参考图不存在: {p}")
    for e in loras:
        if not Path(e["path"]).is_file():
            raise SystemExit(f"LoRA 文件不存在: {e['path']}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    free = torch.cuda.mem_get_info()[0] if device == "cuda" else 0
    print(f"device={device} vram_free={free / 2**20:.0f}MiB family={family} size={w}x{h} "
          f"steps={steps} seed={seed} cfg={cfg} attn={attn} quant={quant} refs={len(refs)} "
          f"ref_res={ref_res} prompts={len(prompts)} lora={len(loras)} baseline={baseline}", flush=True)
    api = EngineAPI(device=device, out_root=OUT_ROOT)
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "family": family, "size": [h, w],
           "steps": steps, "seed": seed, "cfg": cfg, "attn": attn, "quant": quant,
           "models": models, "lora": loras,
           "refs": refs, "prompts": prompts, "torch": torch.__version__, "legs": []}
    ok = {}

    def payload(p, prefix, use_refs=True, use_lora=True):
        return {"prompt": p, "family": family, "models": models, "negative": neg,
                "width": w, "height": h, "steps": steps, "seed": seed, "cfg": cfg,
                "refs": refs if use_refs else [], "attn": attn, "quant": quant,
                "ref_resolution": ref_res, "lora": loras if use_lora else [],
                "out_prefix": prefix, "check_determinism": check_det}

    legs = []
    for i, p in enumerate(prompts):
        t0 = time.perf_counter()
        try:
            res = api.run(payload(p, f"{out}_{i}"))
        except Exception:
            stages = api.session.info.get("stages", [])
            for s in stages:
                print(f"  [stage {s['stage']}] allocated={s['allocated'] // 2**20}MiB "
                      f"reserved={s['reserved'] // 2**20}MiB free={s['free'] // 2**20}MiB",
                      flush=True)
            raise
        m = res["metrics"]
        png = Path(m["png"])
        arr = np.array(Image.open(png).convert("RGB"))
        legs.append((p, m, arr, png))
        rep["legs"].append({"prompt": p, "png": str(png), "png_bytes": m["png_bytes"],
                            "tokens": m["tokens"], "grid": m["grid"], "sigmas": m["sigmas"],
                            "shift": m["shift"], "mean_step_seconds": m["mean_step_seconds"],
                            "condition_seconds": m["condition_seconds"],
                            "first_step_bitwise": m["first_step_bitwise"],
                            "peak_bytes": m["peak_bytes"],
                            "lora": lora_summary(m.get("lora")),
                            "stages": m["session"].get("stages", []),
                            "channel_std": [c["std"] for c in m["image"]["channel_stats"]],
                            # 快照必须深拷贝：`session.info` 是活 dict，下一腿会就地改它，
                            # 存引用等于把 leg0 的记录改写成 leg1 的终值（判读会错位）
                            "session": copy.deepcopy(m["session"]),
                            "seconds": round(time.perf_counter() - t0, 2)})
        stages = " ".join(f"{s['stage']}={s['reserved'] // 2**20}MiB"
                          for s in m["session"].get("stages", []))
        print(f"[leg {i}] {p[:36]}... png={m['png_bytes'] / 1024:.0f}KiB "
              f"mean={m['mean_step_seconds']}s/step cond={m['condition_seconds']}s "
              f"bitwise={m['first_step_bitwise']} peak={m['peak_bytes'] / 2**20:.0f}MiB {stages}",
              flush=True)
    ok["not_flat"] = all(not l[1]["image"]["flat"] and l[1]["png_bytes"] > 1000 for l in legs)
    if check_det:                       # --check-det=false 时首步只跑一条前向，逐位判据不适用
        ok["bitwise_first_step"] = all(l[1]["first_step_bitwise"] is True for l in legs)
    if len(legs) >= 2:
        d = mean_abs_pixel_diff(legs[0][2], legs[1][2])
        rep["prompt_pixel_delta"] = round(d, 3)
        ok["prompt_delta_gt12"] = d > 12.0
    res2 = api.run(payload(prompts[0], f"{out}_rep"))
    repro = Path(res2["metrics"]["png"]).read_bytes() == legs[0][3].read_bytes()
    ok["bitwise_reproducible"] = repro
    if loras:
        lm = [l[1].get("lora") or {} for l in legs]
        ok["lora_targets_gt0"] = all((s.get("targets") or 0) > 0 for s in lm)
        ok["lora_no_unmapped"] = all(not (s.get("unmapped") or []) for s in lm)
        rep["lora_forms"] = dict(Counter(f for s in lm for f in (s.get("forms") or {})))
    if loras and baseline:
        bm = api.run(payload(prompts[0], f"{out}_base", use_lora=False))["metrics"]
        d3 = mean_abs_pixel_diff(legs[0][2], np.array(Image.open(bm["png"]).convert("RGB")))
        rep["baseline"] = {"png": bm["png"], "lora": lora_summary(bm.get("lora")),
                           "mean_step_seconds": bm["mean_step_seconds"], "peak_bytes": bm["peak_bytes"]}
        rep["lora_pixel_delta"] = round(d3, 3)
        rep["lora_step_delta_s"] = round(legs[0][1]["mean_step_seconds"] - bm["mean_step_seconds"], 4)
        rep["lora_peak_delta_mib"] = round((legs[0][1]["peak_bytes"] - bm["peak_bytes"]) / 2**20, 1)
        ok["lora_changed_image_gt1"] = d3 > 1.0   # LoRA 是细粒度效果（>12 是参考图口径，本机实测 0.8 强度 LoKr = 4.6）
    rep["reproducible_png"] = res2["metrics"]["png"]
    if refs:
        res3 = api.run(payload(prompts[0], f"{out}_noref", use_refs=False))
        d2 = mean_abs_pixel_diff(legs[0][2],
                                 np.array(Image.open(res3["metrics"]["png"]).convert("RGB")))
        rep["ref_vs_noref_pixel_delta"] = round(d2, 3)
        ok["ref_changed_image_gt12"] = d2 > 12.0
    rep["ok"] = ok
    rep["pass"] = all(ok.values())
    (ROOT / "reports" / f"{out}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2,
                                                            default=str), encoding="utf-8")
    print(f"\n[OVERALL] {'PASS' if rep['pass'] else 'FAIL'} {ok} -> reports/{out}.json")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())