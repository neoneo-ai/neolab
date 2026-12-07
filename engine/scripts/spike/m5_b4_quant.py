"""M5b4：fp8_scaled 量化档位 + int8 / fp8_scaled 同 seed 同 prompt 对比。

`krea2_turbo_fp8_scaled.safetensors`（800 个 fp8 张量 + 800 个 `.weight_scale`，2.7GiB 字节，
21 个 bf16 非量化权重）留在量化域装载：`TensorCoreFP8Layout` 让 `F.linear` 直接吃
`Float8_e4m3fn` 权重。脚本量出装载覆盖、驻留字节、每步耗时与显存峰值，再与 int8 基线比
潜变量轨迹逐位差和出图画面差。复用 `m5_b12.py` 的常量与装载件（同目录 import）。

跑法（约 2 分钟，14GiB 显存门槛）：`python scripts/m5_b4_quant.py`（默认 8 步 seed 0 1024）。
产物 `reports/M5_b4_quant.json` 与 `reports/images/quant-tiers/<key>.png`。
"""
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m5_b12 import (KREA2_DIT_FILES, PROMPT, PROMPT2, SEED, SHIFT, SIZE, STEPS, TE_KEY,
                    TE_FILES, VAE_FILES, VAE_KEY, encode_krea2, finite, latent_shape,
                    load_qwen3vl_te, load_qwen_vae, load_tokenizer, simple_sigmas)
from neolab.parts.q21.vae import decode_latent
from neolab.parts.krea2.dit import load_krea2_dit

REPORT = Path(__file__).resolve().parents[2] / "reports"
KEYS = ["fp8_scaled", "int8"]


def te_contexts(device):
    """TE 编码一次，两条量化腿共用同一组条件张量。"""
    tok = load_tokenizer()
    model, derived, stats = load_qwen3vl_te(TE_FILES[TE_KEY], device=device)
    encs = {n: encode_krea2(model, tok, p, device=device)
            for n, p in (("a", PROMPT), ("b", PROMPT2))}
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {n: e["context"] for n, e in encs.items()}, stats, derived


def leg(dit_key, contexts, device):
    """一条量化腿：装载 -> 8 步 euler/simple -> 潜变量轨迹 + 计时 + 显存峰值。"""
    t_load0 = time.perf_counter()
    model, cfg, stats = load_krea2_dit(KREA2_DIT_FILES[dit_key], device=device,
                                       keep_fp8=dit_key.startswith("fp8"))
    load_sec = time.perf_counter() - t_load0
    lh, lw = latent_shape(VAE_KEY, SIZE, SIZE)[3:]
    g = torch.Generator(device="cpu").manual_seed(SEED)
    x = torch.randn(1, cfg["channels"], lh, lw, generator=g).to(device=device, dtype=torch.bfloat16)
    sigmas = simple_sigmas(STEPS, SHIFT)
    torch.cuda.reset_peak_memory_stats(device)
    per_step, traj = [], []
    deterministic = False
    for i, s in enumerate(sigmas[:-1]):
        t = torch.full((1,), float(s), device=device, dtype=torch.bfloat16)
        t0 = time.perf_counter()
        p = model(x, t, contexts["a"])
        if i == 0:
            deterministic = bool(torch.equal(p, model(x, t, contexts["a"])))
        x = x + (sigmas[i + 1] - s) * p
        per_step.append(time.perf_counter() - t0)
        traj.append({"x": finite(x), "pred": finite(p)})
    peak = torch.cuda.max_memory_allocated(device)
    out = {"dit": dit_key, "keep_fp8": dit_key.startswith("fp8"),
           "filled": stats["filled"], "quantized": stats["quantized"], "plain": stats["plain"],
           "missing": stats["missing"], "unexpected": stats["unexpected"],
           "weight_keys": stats["weight_keys"], "resident_bytes": stats["resident_bytes"],
           "file_bytes": stats["file_bytes"],
           "resident_vs_file": round(stats["resident_bytes"] / stats["file_bytes"], 4),
           "load_seconds": round(load_sec, 3), "first_step_bitwise": deterministic,
           "mean_step_seconds": round(float(sum(per_step) / len(per_step)), 3),
           "peak_bytes": peak, "final": finite(x), "trajectory": traj}
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return x, out



def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("需要 CUDA（fp8/int8 核 + 显存门槛）")
        return 1
    print(f"device=cuda size={SIZE}x{SIZE} steps={STEPS} seed={SEED} shift={SHIFT} keys={KEYS}")
    contexts, te_stats, te_derived = te_contexts(device)
    print(f"[TE] filled={te_stats['filled']} hidden={te_derived['hidden_size']} "
          f"seq={contexts['a'].shape[1]}")
    lats, legs = {}, {}
    for key in KEYS:
        lat, out = leg(key, contexts, device)
        lats[key], legs[key] = lat, out
        print(f"[{'PASS' if out['first_step_bitwise'] else 'FAIL'}] DiT {key}: "
              f"filled={out['filled']} qt={out['quantized']} plain={out['plain']} "
              f"resident={out['resident_vs_file']} ({out['resident_bytes'] / 2**30:.2f}GiB) "
              f"load={out['load_seconds']}s mean={out['mean_step_seconds']}s/step "
              f"peak={out['peak_bytes'] / 2**20:.0f}MiB bitwise={out['first_step_bitwise']} "
              f"lat_rms={out['final']['rms']}")
    a, b = lats["int8"], lats["fp8_scaled"]
    lat_diff = float((a.float() - b.float()).abs().mean())
    lat_max = float((a.float() - b.float()).abs().max())
    for i in range(len(legs["int8"]["trajectory"])):
        legs["int8"]["trajectory"][i]["rms_minus_fp8"] = round(
            legs["int8"]["trajectory"][i]["x"]["rms"] - legs["fp8_scaled"]["trajectory"][i]["x"]["rms"], 6)
    vae, vae_stats = load_qwen_vae(VAE_FILES[VAE_KEY], variant=VAE_KEY, device=device)
    imgs = {k: decode_latent(vae, lat.unsqueeze(2), device)[:, :, 0] for k, lat in lats.items()}
    pixel_diff = float((imgs["int8"].float() - imgs["fp8_scaled"].float()).abs().mean())
    out_dir = REPORT / "images" / "quant-tiers"
    out_dir.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    png_bytes = {}
    for k, im in imgs.items():
        arr = im[0, :3].permute(1, 2, 0).clamp(-1, 1).float()
        arr = ((arr + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        p = out_dir / f"{k}.png"
        Image.fromarray(arr, mode="RGB").save(p)
        png_bytes[k] = p.stat().st_size
    int8_res = legs["int8"]["resident_bytes"]
    fp8_res = legs["fp8_scaled"]["resident_bytes"]
    cov_ok = {k: bool(legs[k]["filled"] == 430
                      and legs[k]["quantized"] + legs[k]["plain"] == legs[k]["weight_keys"]
                      and not legs[k]["missing"] and not legs[k]["unexpected"]) for k in KEYS}
    leg_ok = {k: bool(cov_ok[k] and legs[k]["first_step_bitwise"]
                      and legs[k]["final"]["nan"] == 0 and legs[k]["final"]["inf"] == 0
                      and all(t["x"]["nan"] == 0 and t["pred"]["nan"] == 0
                              for t in legs[k]["trajectory"])) for k in KEYS}
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "size": [SIZE, SIZE],
           "steps": STEPS, "seed": SEED, "shift": SHIFT, "te": TE_KEY, "vae": VAE_KEY,
           "prompt_a": PROMPT, "prompt_b": PROMPT2,
           "te_seq": int(contexts["a"].shape[1]),
           "vae_missing": vae_stats["missing"],
           "legs": legs, "latent_mean_abs_diff": round(lat_diff, 6),
           "latent_max_abs_diff": round(lat_max, 6),
           "pixel_mean_abs_diff": round(pixel_diff, 3),
           "png_bytes": png_bytes,
           "fp8_minus_int8_resident_bytes": fp8_res - int8_res,
           "coverage_ok": cov_ok, "leg_pass": leg_ok,
           "pass": bool(leg_ok["int8"] and leg_ok["fp8_scaled"]
                        and fp8_res < int8_res
                        and all(legs[k]["resident_vs_file"] < 1.02 for k in KEYS)
                        and pixel_diff < 60.0 and lat_diff < 1.0)}
    print(f"[{'PASS' if res['pass'] else 'FAIL'}] 量化对比: 潜变量平均绝对差={round(lat_diff, 6)} "
          f"最大={round(lat_max, 6)} 画面差={round(pixel_diff, 3)} "
          f"fp8-int8驻留={res['fp8_minus_int8_resident_bytes'] / 2**30:.2f}GiB png={png_bytes}")
    (REPORT / "M5_b4_quant.json").write_text(json.dumps(res, ensure_ascii=False, indent=2,
                                                        default=str), encoding="utf-8")
    print(f"\n[OVERALL] {'PASS' if res['pass'] else 'FAIL'} -> reports/M5_b4_quant.json")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())