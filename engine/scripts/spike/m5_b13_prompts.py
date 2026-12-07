"""M5b13：批量出图——一个提示词文件跑一遍，每条 prompt 出一张 PNG。

`data/prompts.txt` 一行一个提示词（`#` 行与空行跳过，UTF-8）：中文提示词写在文件里，
因为命令行传中文会被 Windows 代码页转码打碎。装载件与采样数学全部复用 `m5_b12.py`：
TE 编码一次、DiT 装载一次、VAE 解码，6 条 prompt 只付一次 12GiB 装载开销。
判据沿用 b12：骨架覆盖 + 装载无 missing/unexpected + 首步逐位可复现 + 出图非平坦 +
同 seed 换 prompt 画面必须变（每条与 prompt a 的逐像素平均绝对差 > 12）。
产物 `reports/samples/krea2_prompts_<dit>_<key>.png` 与 `reports/M5_b13_prompts.json`。

跑法：`python scripts/m5_b13_prompts.py`
     `python scripts/m5_b13_prompts.py --size=1024x576 --steps=8 --seed=7 --dit=fp8_scaled`
     `python scripts/m5_b13_prompts.py --ref=data/ref_style_a.png --ref-method=index_timestep_zero`
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_b12 as B  # noqa: E402

REPORT = ROOT / "reports"
PROMPTS_FILE = ROOT / "data" / "prompts.txt"
OUT_PREFIX = "samples/krea2_prompts"
OUT_JSON = REPORT / "M5_b13_prompts.json"
MIN_PIXEL_DIFF = 12.0  # b12 语义门限：同 seed 换 prompt 画面必须变


def read_prompts(path):
    lines = [x.strip() for x in Path(path).read_text(encoding="utf-8-sig").splitlines()]
    return [x for x in lines if x and not x.startswith("#")]


def main():
    prompts_file, out_prefix, out_json = PROMPTS_FILE, OUT_PREFIX, OUT_JSON
    for a in sys.argv[1:]:
        if a.startswith("--prompts-file="):
            prompts_file = Path(a.split("=", 1)[1])
        elif a.startswith("--out="):
            out_prefix = a.split("=", 1)[1]
        elif a.startswith("--json="):
            out_json = Path(a.split("=", 1)[1])
        elif a.startswith("--size="):
            w, h = a.split("=", 1)[1].split("x", 1)
            B.WIDTH, B.HEIGHT, B.SIZE = int(w), int(h), int(h)
        elif a.startswith("--steps="):
            B.STEPS = int(a.split("=", 1)[1])
        elif a.startswith("--seed="):
            B.SEED = int(a.split("=", 1)[1])
        elif a.startswith("--shift="):
            B.SHIFT = float(a.split("=", 1)[1])
        elif a.startswith("--dit="):
            B.DIT_KEY = a.split("=", 1)[1]
        elif a.startswith("--ref-method="):
            B.REF_METHOD = a.split("=", 1)[1]
        elif a.startswith("--ref="):
            B.REF_IMAGES = [p.strip() for p in a.split("=", 1)[1].split(",") if p.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("需要 CUDA（int8 核 + 显存门槛）")
        return 1
    prompts = read_prompts(prompts_file)
    if len(prompts) < 2:
        print(f"{prompts_file} 至少两条 prompt：语义门拿第一条当基准")
        return 1
    keys = {chr(ord("a") + i): p for i, p in enumerate(prompts)}
    B.OUT_PREFIX = out_prefix
    (REPORT / out_prefix).parent.mkdir(parents=True, exist_ok=True)
    print(f"device=cuda size={B.WIDTH}x{B.HEIGHT} steps={B.STEPS} seed={B.SEED} "
          f"dit={B.DIT_KEY} shift={B.SHIFT} prompts={len(prompts)} "
          f"ref={len(B.REF_IMAGES)}x{B.REF_METHOD if B.REF_IMAGES else 'none'}")
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "prompts_file": str(prompts_file),
           "size": [B.HEIGHT, B.WIDTH], "steps": B.STEPS, "seed": B.SEED, "shift": B.SHIFT,
           "te": B.TE_KEY, "dit": B.DIT_KEY, "vae": B.VAE_KEY,
           "ref_images": B.REF_IMAGES, "ref_method": B.REF_METHOD if B.REF_IMAGES else None,
           "sections": {}}
    ok = {"coverage": False, "te": False, "ref": not B.REF_IMAGES, "dit": False,
          "vae": False, "semantic": False}
    rep["sections"]["coverage"] = B.coverage_phase()
    ok["coverage"] = rep["sections"]["coverage"]["pass"]
    encs = latents = refs = None
    if ok["coverage"] and B.need("te", vram_gib=6.0, ram_gib=2.0):
        encs, rep["sections"]["te"] = B.te_phase(device, keys)
        ok["te"] = rep["sections"]["te"]["pass"]
        B.release()
    if ok["te"] and B.REF_IMAGES and B.need("ref", vram_gib=6.0, ram_gib=2.0):
        refs, rep["sections"]["ref"] = B.ref_phase(B.REF_IMAGES, device)
        ok["ref"] = rep["sections"]["ref"]["pass"]
        B.release()
    if ok["te"] and ok["ref"] and B.need("dit", vram_gib=14.0, ram_gib=2.0):
        latents, rep["sections"]["dit"] = B.dit_phase(
            {n: e["context"] for n, e in encs.items()}, device, refs)
        ok["dit"] = rep["sections"]["dit"]["pass"]
        B.release()
    arrays = None
    if latents is not None and B.need("vae", vram_gib=6.0, ram_gib=2.0):
        vres, arrays = B.vae_phase(latents, device)
        rep["sections"]["vae"] = vres
        ok["vae"] = vres["pass"]
        B.release()
    if ok["dit"] and ok["vae"]:
        dit, vae_sec = rep["sections"]["dit"], rep["sections"]["vae"]
        base = arrays["a"].astype("int32")
        detail = {}
        for k, p in keys.items():
            v, st = vae_sec["detail"][k], dit["latents_stats"][k]
            d = 0.0 if k == "a" else float(abs(arrays[k].astype("int32") - base).mean())
            detail[k] = {"prompt": p, "seq_len": encs[k]["seq_len"],
                         "tokens": dit["leg_tokens"][k], "lat_rms": st["rms"],
                         "lat_nan": st["nan"], "lat_inf": st["inf"],
                         "decode_seconds": v["seconds"], "flat": v["flat"],
                         "png": v["png"], "png_bytes": v["png_bytes"],
                         "mean_abs_pixel_diff_vs_a": round(d, 3),
                         "pass": bool(not v["flat"] and v["png_bytes"] > 1000
                                      and st["nan"] == 0 and st["inf"] == 0
                                      and (k == "a" or d > MIN_PIXEL_DIFF))}
        for k in sorted(detail):
            d = detail[k]
            print(f"[{'PASS' if d['pass'] else 'FAIL'}] {k}: {d['prompt'][:52]} "
                  f"seq={d['seq_len']} tokens={d['tokens']} png={d['png_bytes'] // 1024}KiB "
                  f"flat={d['flat']} diff_vs_a={d['mean_abs_pixel_diff_vs_a']}")
        ok["semantic"] = all(d["pass"] for d in detail.values())
        rep["sections"]["semantic"] = {"threshold": MIN_PIXEL_DIFF, "pass": ok["semantic"]}
        rep["prompts"] = detail
    rep["section_pass"] = ok
    rep["pass"] = all(ok.values())
    out_json.write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
    print(f"\n[OVERALL] {'PASS' if rep['pass'] else 'FAIL'} sections={ok} -> {out_json}")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
