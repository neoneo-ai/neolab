"""M5a-a3 参照 A：安装版 diffusers `QwenImage21Pipeline` 直跑，与 e2e 逐位对账。

链路口径 = 范本自身（采样循环、scheduler.step、img_mask 拼接、timestep 传法都由 pipeline 执行），
transformer / TE / VAE 用 neolab 装载件 —— 这样两条腿只差"谁在跑循环"。
`use_kv_cache=False`（默认关）：范本自述 kv 缓存让首块差 1 ULP 并被 32 层与每步放大，逐位比必须先固定这条。

用法（与 e2e 同参数即逐位比）：
  python scripts/m5_a3_refA.py bf16 --size=512 --steps=28 --seed=0
  python scripts/m5_a3_refA.py bf16 --seg --no-gate --size=864x1280 --steps=25 --shift=0.69 `
    --seed=3661503154834421156 --prompt-file=reports/images/_prompt_refA.txt
逐位对账（复用 e2e 的探针，traj 布局同 x/pred）：
  python reports/images/_cmp_refA.py reports/M5_a3_refA_bf16_864x1280_traj.pt reports/_comfy_latents_refA_bf16.pt
产物：reports/M5_a3_refA_{tag}.png + _latents.pt + _traj.pt + .json
"""
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neolab.parts.q21.dit import DIT_FILES, load_q21_dit, pack_latents, unpack_latents  # noqa: E402
from neolab.parts.h3.te import load_tokenizer  # noqa: E402
from neolab.parts.qwen3vl.te import SYS_PROMPT, TE_FILES, encode_te, load_qwen3vl_te  # noqa: E402
from neolab.parts.q21.vae import VAE_FILES, VAE_SPEC, denormalize_latent, latent_shape, load_qwen_vae  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports"
PROMPT = "a red cube on a white table"
SIZE, STEPS, SEED = 512, 28, 0
HEIGHT, WIDTH = SIZE, SIZE
TE_KEY, DIT_KEY, VAE_KEY = "8b", "int8", "q21"
SEG = False  # --seg：分段 SDPA 处理器（全分辨率用，同 e2e）
SHIFT = 0.0  # --shift=S：ComfyUI ModelSamplingDiscreteFlow 的固定 shift（Q21 出厂 0.69）
NO_SHIFT = False  # --no-shift：linspace 直给，不做 mu 动态 shift
INIT_LATENTS = ""  # --init-latents=<pt>：5D 参考噪声（ComfyUI Philox）
KV_CACHE = False  # --kv-cache：范本默认开缓存；逐位对账口径必须关


def free_ram_bytes():
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64)]

    s = MS()
    s.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return int(s.ullAvailPhys)


def need(label, vram_gib=0.0, ram_gib=0.0):
    free_v = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
    free_r = free_ram_bytes()
    if vram_gib and free_v < vram_gib * 2**30:
        print(f"[SKIP] {label}: 需 {vram_gib:.1f}GiB 空闲显存，现 {free_v / 2**30:.1f}GiB")
        return False
    if ram_gib and free_r < ram_gib * 2**30:
        print(f"[SKIP] {label}: 需 {ram_gib:.1f}GiB 空闲内存，现 {free_r / 2**30:.1f}GiB")
        return False
    return True


def finite(t):
    f = t.detach().float()
    return {"shape": list(t.shape), "nan": int(torch.isnan(f).sum()),
            "inf": int(torch.isinf(f).sum()),
            "rms": round(float(f.square().mean().sqrt()), 6),
            "absmax": round(float(f.abs().max()), 6)}


def release():
    gc.collect()
    torch.cuda.empty_cache()


def tag():
    base = DIT_KEY + (f"_{WIDTH}x{HEIGHT}" if (HEIGHT, WIDTH) != (SIZE, SIZE) else "")
    return base + ("_shift" if SHIFT > 0 else "")


def shim_processor(tok):
    """pipeline.__init__ 只用 apply_chat_template（量 system 前缀长度）与 tokenizer.encode；
    传 prompt_embeds 时 t2i 路径不再碰它。前缀串与 neolab 的 system_prefix_len 同源。"""

    class Shim:
        def __init__(self):
            self.tokenizer = tok

        def apply_chat_template(self, messages, tokenize=True, return_dict=False):
            sys_txt = f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
            return [tok(sys_txt, add_special_tokens=False)["input_ids"]]

    return Shim()


def te_phase(device):
    tok = load_tokenizer()
    model, derived, stats = load_qwen3vl_te(TE_FILES[TE_KEY], device=device)
    r = encode_te(model, tok, PROMPT, device=device)
    print(f"[TE {TE_KEY}] hidden={tuple(r['hidden'].shape)} rms={finite(r['hidden'])['rms']} "
          f"mask_true={int(r['img_mask'].sum())}")
    del model
    release()
    return r


def run_phase(r, device):
    from diffusers import QwenImage21Pipeline
    from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

    model, stats = load_q21_dit(DIT_FILES[DIT_KEY], device=device)
    if SEG:
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21AttnProcessor

        model.set_attn_processor(QwenImage21AttnProcessor())

    lh, lw = latent_shape(VAE_KEY, HEIGHT, WIDTH)[3:]
    if INIT_LATENTS:
        noise = torch.load(INIT_LATENTS, map_location=device).to(torch.bfloat16)
        if noise.ndim != 5:
            raise ValueError(f"--init-latents 需 5D [B,C,1,h,w]，收到 {tuple(noise.shape)}")
    else:
        g = torch.Generator(device="cpu").manual_seed(SEED)
        noise = torch.randn(1, 64, 1, lh, lw, generator=g).to(device=device, dtype=torch.bfloat16)
    latents0 = pack_latents(noise)

    # shift=1.0 + 非动态：传进的 sigmas 原样成为阶梯（范本的 mu 分支被跳过）；
    # 动态模式让范本自己算 mu，与 e2e 的 calc_shift 同公式。
    dyn = SHIFT == 0 and not NO_SHIFT
    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, use_dynamic_shifting=dyn, shift=1.0)
    lin = np.linspace(1.0, 1.0 / STEPS, STEPS)
    sigmas = None
    if SHIFT > 0:
        e = math.exp(SHIFT)
        sigmas = e * lin / (e * lin + 1.0 - lin)
    elif NO_SHIFT:
        sigmas = lin

    pipe = QwenImage21Pipeline(scheduler=sched, vae=None, text_encoder=None,
                               processor=shim_processor(load_tokenizer()), transformer=model)
    # 抓模型输出的速度场（不是从 bf16 潜变量差值反解：x1-x0 是近等数相消，
    # 舍入噪声被 sigma 步长放大，读数会假到 1e-3）
    preds = []
    handle = model.register_forward_hook(
        lambda m, i, o: preds.append(o[0][:, -latents0.shape[1]:].float().cpu()))
    xs = [latents0]
    per_step, times = [], []
    tmark = [time.perf_counter()]

    def cb(_p, i, t, kwargs):
        x, x_next = xs[-1], kwargs["latents"]
        xs.append(x_next)
        per_step.append((x, preds[i]))
        now = time.perf_counter()
        times.append(now - tmark[0])
        tmark[0] = now
        # pipeline 把回调返回值当 dict 取 latents/prompt_embeds，返回 None 会炸
        return kwargs

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    out = pipe(prompt=None, prompt_embeds=r["hidden"], prompt_embeds_mask=None,
               height=HEIGHT, width=WIDTH, num_inference_steps=STEPS,
               sigmas=list(sigmas) if sigmas is not None else None, latents=latents0,
               true_cfg_scale=1.0, output_type="latent", use_kv_cache=KV_CACHE,
               callback_on_step_end=cb, callback_on_step_end_tensor_inputs=["latents"],
               return_dict=False)[0]
    handle.remove()
    sec = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(device)

    dump = [{"x": x.float().cpu(), "pred": v} for x, v in per_step]
    torch.save(dump, REPORT / f"M5_a3_refA_{tag()}_traj.pt")
    st = finite(out)
    res = {"filled": stats["filled"], "quantized": stats["quantized"], "plain": stats["plain"],
           "missing": stats["missing"], "unexpected": stats["unexpected"],
           "kv_cache": KV_CACHE, "attn": "segmented" if SEG else "flex",
           "shift": SHIFT, "dynamic_mu": dyn, "init_latents": INIT_LATENTS or f"randn(seed={SEED})",
           "sigmas": [round(float(s), 6) for s in sched.sigmas], "tokens": out.shape[1],
           "seconds": round(sec, 2), "mean_step_seconds": round(float(np.mean(times)), 3),
           "peak_bytes": peak, "latents_stats": st,
           "pass": bool(not stats["missing"] and not stats["unexpected"] and st["nan"] == 0
                        and st["inf"] == 0 and out.shape[1] == lh * lw)}
    print(f"[{'PASS' if res['pass'] else 'FAIL'}] pipeline {DIT_KEY}: {res['tokens']} token "
          f"{res['mean_step_seconds']}s/step 总 {res['seconds']}s peak={peak / 2**20:.0f}MiB "
          f"kv={KV_CACHE} lat_rms={st['rms']}")
    del pipe, model
    release()
    return out, res


def vae_phase(latents, device):
    vae, stats = load_qwen_vae(VAE_FILES[VAE_KEY], variant=VAE_KEY, device=device)
    lh, lw = latent_shape(VAE_KEY, HEIGHT, WIDTH)[3:]
    with torch.no_grad():
        raw = denormalize_latent(unpack_latents(latents, lh, lw).to(vae.dtype), vae)
        img = vae.decode(raw, return_dict=False)[0][:, :, 0]
    ch = VAE_SPEC[VAE_KEY]["image_channels"]
    arr = img[0, :ch].permute(1, 2, 0).clamp(-1, 1).float()
    arr = ((arr + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    from PIL import Image

    png = REPORT / f"M5_a3_refA_{tag()}.png"
    Image.fromarray(arr, mode="RGBA" if ch == 4 else "RGB").save(png)
    st = finite(img)
    res = {"decode_shape": list(img.shape), "image_stats": st, "png_bytes": png.stat().st_size,
           "pass": bool(list(img.shape) == [1, ch, HEIGHT, WIDTH] and st["nan"] == 0
                        and png.stat().st_size > 1000)}
    print(f"[{'PASS' if res['pass'] else 'FAIL'}] VAE {VAE_KEY}: decode={tuple(img.shape)} "
          f"png={res['png_bytes'] / 1024:.0f}KiB")
    return res


def main():
    global SIZE, HEIGHT, WIDTH, STEPS, SEED, DIT_KEY, PROMPT, SEG, SHIFT, NO_SHIFT, INIT_LATENTS, KV_CACHE
    for a in sys.argv[1:]:
        if a == "bf16":
            DIT_KEY = "bf16"
        elif a == "int8":
            DIT_KEY = "int8"
        elif a == "--seg":
            SEG = True
        elif a == "--no-shift":
            NO_SHIFT = True
        elif a == "--kv-cache":
            KV_CACHE = True
        elif a.startswith("--shift="):
            SHIFT = float(a.split("=", 1)[1])
        elif a.startswith("--init-latents="):
            INIT_LATENTS = a.split("=", 1)[1]
        elif a.startswith("--size="):
            v = a.split("=", 1)[1]
            if "x" in v:
                w, h = v.split("x", 1)
                WIDTH, HEIGHT = int(w), int(h)
                SIZE = HEIGHT
            else:
                SIZE = int(v)
                HEIGHT = WIDTH = SIZE
        elif a.startswith("--steps="):
            STEPS = int(a.split("=", 1)[1])
        elif a.startswith("--seed="):
            SEED = int(a.split("=", 1)[1])
        elif a.startswith("--prompt="):
            PROMPT = a.split("=", 1)[1]
        elif a.startswith("--prompt-file="):
            PROMPT = Path(a.split("=", 1)[1]).read_text(encoding="utf-8-sig").strip()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("需要 CUDA（int8 核 + 显存门槛）")
        return 1
    free, total = torch.cuda.mem_get_info()
    print(f"device=cuda vram={total / 2**30:.1f}GiB free={free / 2**20:.0f}MiB prompt={PROMPT!r} "
          f"size={WIDTH}x{HEIGHT} steps={STEPS} seed={SEED} dit={DIT_KEY} shift={SHIFT} "
          f"kv={KV_CACHE} attn={'segmented' if SEG else 'flex'}")
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "prompt": PROMPT, "size": [HEIGHT, WIDTH],
           "steps": STEPS, "seed": SEED, "te": TE_KEY, "dit": DIT_KEY, "vae": VAE_KEY,
           "torch": torch.__version__, "diffusers": __import__("diffusers").__version__, "sections": {}}
    if not need("te", vram_gib=11.0, ram_gib=2.0):
        return 1
    r = te_phase(device)
    if not need("pipeline", vram_gib=22.0 if DIT_KEY == "bf16" else 11.0, ram_gib=2.0):
        return 1
    latents, res = run_phase(r, device)
    ok = {"pipeline": res["pass"]}
    rep["sections"]["pipeline"] = res
    torch.save(latents.float().cpu(), REPORT / f"M5_a3_refA_{tag()}_latents.pt")
    if need("vae", vram_gib=6.0, ram_gib=2.0):
        rep["sections"]["vae"] = vae_phase(latents, device)
        ok["vae"] = rep["sections"]["vae"]["pass"]
    rep["pass"] = all(ok.values())
    (REPORT / f"M5_a3_refA_{tag()}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2,
                                                     default=str), encoding="utf-8")
    print(f"\n[OVERALL] {'PASS' if rep['pass'] else 'FAIL'} sections={ok} "
          f"-> reports/M5_a3_refA_{tag()}.json")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

