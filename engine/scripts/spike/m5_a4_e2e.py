"""M5a-a4 参考编辑端到端（不走 ComfyUI 运行时）：参考图 -> TE 视觉塔 -> Q21 DiT(int8) -> Q21 VAE。

链路口径 = 安装版 diffusers QwenImage21Pipeline 的 image= 分支（逐条对齐，来源见注释）：
  参考图   : ref_size = calculate_dimensions(resolution^2, w/h) 32 对齐 + LANCZOS；
             视觉这一路 RGBA 压白底读 3 通道，VAE 这一路读 4 通道（neolab.image_tensor）
  条件     : encode_te_image（processor 展开 <|image_pad|> + 视觉塔 + deepstack + M-RoPE），丢 system 前缀
  参考潜变量: vae.encode -> argmax(= 后验均值 mode) -> (raw-mean)/std -> pack，接在噪声 token 之前
  循环     : x = cat([image_latents, latents])，img_mask = TE 的 pad 位 + 目标槽（4x 展开 = 范本 transformer），
             img_shapes = [参考格..., 目标格]，timestep = bf16(t)/1000，pred 取后段，
             scheduler.step 只作用在目标段（范本 latent 数组就是目标段）
  解码     : 目标潜变量 unpack -> *std+mean -> decode[:,:,0]
逐段记录峰值显存/耗时；资源门槛同 m5_a3。
对账：python reports/images/_cmp_refA.py reports/M5_a4_e2e_<tag>_traj.pt reports/M5_a4_refA_<tag>_traj.pt --grid=WxH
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
from neolab.parts.q21.dit import (  # noqa: E402
    DIT_FILES, append_target_slots, load_q21_dit, pack_latents, unpack_latents,
)
from neolab.parts.h3.te import load_tokenizer  # noqa: E402
from neolab.parts.qwen3vl.te import (  # noqa: E402
    TE_FILES, build_processor, encode_te_image, load_qwen3vl_te, ref_size,
)
from neolab.parts.q21.vae import (  # noqa: E402
    VAE_FILES, VAE_SPEC, denormalize_latent, image_tensor, latent_shape, load_qwen_vae,
    normalize_latent,
)

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports"
PROMPT = "a red cube on a white table"
SIZE, STEPS, SEED = 512, 28, 0
HEIGHT, WIDTH = SIZE, SIZE   # 目标画幅（--size=WxH）
TE_KEY, DIT_KEY, VAE_KEY = "8b", "int8", "q21"
SEG = False  # --seg：分段 SDPA 处理器（全分辨率用）
NO_SHIFT = False  # --no-shift：不做 mu 动态 shift（sigmas = linspace(1,1/N,N)）
SHIFT = 0.0  # --shift=S：ComfyUI ModelSamplingDiscreteFlow 的固定 shift（Q21 出厂 0.69）
INIT_LATENTS = ""  # --init-latents=<pt>：用外部初始潜变量（ComfyUI 噪声）替代 torch.randn
NO_GATE = False  # --no-gate：功能验证，忽略显存门槛（超分），耗时不作性能判据
DUMP_TRAJ = False  # --dump-traj：逐步 x/pred 张量落盘，供与参照 A 轨迹逐位对账
DUMP_EMBEDS = False  # --dump-embeds：条件编码（hidden+img_mask）落盘，供与参照 A 逐位对账
RESOLUTION = 1024  # --resolution=S：参考图归一面积（范本的 output_resolution）
IMAGES = []  # --image=a.png,b.png：参考图
NEG = ""  # --neg=...：负 prompt（走范本 do_true_cfg 的第二路，同节点同参考图）
CFG_SCALE = 2.0  # 范本 true_cfg_scale：合成 pred = neg + scale*(pos - neg)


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
        if NO_GATE:
            print(f"[GATE-OFF] {label}: 需 {vram_gib:.1f}GiB 空闲显存，现 {free_v / 2**30:.1f}GiB"
                  f"（功能验证，显存超分；耗时不作性能判据）")
        else:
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


def calc_shift(seq_len, base_seq=256, max_seq=4096, base_shift=0.5, max_shift=1.15):
    """pipeline.calculate_shift：mu 随目标 token 数线性插值。"""
    m = (max_shift - base_shift) / (max_seq - base_seq)
    return base_shift - m * base_seq + m * seq_len


def release():
    gc.collect()
    torch.cuda.empty_cache()


def tag():
    """产物后缀：变体 + 尺寸（int8_512x512 / bf16_864x1280_shift），与参照 A 同名即逐位比。"""
    base = DIT_KEY + (f"_{WIDTH}x{HEIGHT}" if (HEIGHT, WIDTH) != (SIZE, SIZE) else "")
    return base + ("_shift" if SHIFT > 0 else "")


def te_phase(device):
    """参考图条件编码：processor 展开 pad token -> 视觉塔 -> 丢 system 前缀 -> final norm 前的最后一层。"""
    from PIL import Image

    tok = load_tokenizer()
    model, derived, stats = load_qwen3vl_te(TE_FILES[TE_KEY], device=device)
    proc = build_processor(tok, derived)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    pils = [Image.open(p) for p in IMAGES]
    resized = []
    for p in pils:
        w, h = ref_size(p, RESOLUTION)
        resized.append(p.resize((w, h), Image.LANCZOS))
    r = encode_te_image(model, tok, proc, PROMPT, resized, device=device,
                        neg=NEG or None)
    if DUMP_EMBEDS:
        torch.save({"hidden": r["hidden"].cpu(), "img_mask": r["img_mask"].cpu()},
                   REPORT / f"M5_a4_e2e_{tag()}_embeds.pt")
    torch.cuda.synchronize()
    sec, peak = time.perf_counter() - t0, torch.cuda.max_memory_allocated(device)
    vision_tokens = sum(math.prod(g) // 4 for g in r["grids"])
    res = {"filled": stats["filled"], "quantized": stats["quantized"], "plain": stats["plain"],
           "missing": stats["missing"], "hidden_shape": list(r["hidden"].shape),
           "hidden_stats": finite(r["hidden"]), "seq_len": len(r["input_ids"]),
           "grids": r["grids"], "img_mask_true": int(r["img_mask"].sum()),
           "neg": NEG, "neg_hidden_shape": list(r["neg_hidden"].shape) if NEG else None,
           "neg_mask_true": int(r["neg_img_mask"].sum()) if NEG else None,
           "seconds": round(sec, 3), "peak_bytes": peak,
           "pass": bool(not stats["missing"] and not stats["unexpected"]
                        and r["hidden"].shape[-1] == derived["hidden_size"]
                        and finite(r["hidden"])["nan"] == 0
                        and int(r["img_mask"].sum()) == vision_tokens)}
    print(f"[{'PASS' if res['pass'] else 'FAIL'}] TE {TE_KEY}: grids={r['grids']} "
          f"hidden={tuple(r['hidden'].shape)} seq={res['seq_len']} "
          f"mask_true={res['img_mask_true']} {res['seconds']}s peak={peak / 2**20:.0f}MiB")
    return dict(r, resized=resized), res


def dit_phase(r, device):
    from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

    model, stats = load_q21_dit(DIT_FILES[DIT_KEY], device=device)
    if SEG:
        # 默认 flex 处理器未编译时会张开全量注意力矩阵；分段处理器把 block-causal 拆成逐段 SDPA。
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21AttnProcessor

        model.set_attn_processor(QwenImage21AttnProcessor())
    vae, vstats = load_qwen_vae(VAE_FILES[VAE_KEY], variant=VAE_KEY, device=device)
    # 参考图潜变量（范本 prepare_latents/_encode_vae_image：argmax 就是后验均值，确定性）
    image_latents, img_grid = [], []
    for pil in r["resized"]:
        w, h = pil.size
        x = image_tensor(pil, w, h, dtype=torch.bfloat16, device=device)
        with torch.no_grad():
            enc = vae.encode(x).latent_dist.mode()
        image_latents.append(pack_latents(normalize_latent(enc, vae)))
        img_grid.append((h // 16, w // 16))
    image_latents = torch.cat(image_latents, dim=1)
    # 参考潜变量落盘，供参照 A 注入（--image-latents），把 VAE 编码的分配噪声从循环对账里隔离出去
    torch.save(image_latents.float().cpu(), REPORT / f"M5_a4_e2e_{tag()}_imglat.pt")
    del vae
    release()

    hidden = r["hidden"]
    text_len = hidden.shape[1]
    lh, lw = latent_shape(VAE_KEY, HEIGHT, WIDTH)[3:]
    if INIT_LATENTS:
        noise = torch.load(INIT_LATENTS, map_location=device).to(torch.bfloat16)
        if noise.ndim != 5:
            raise ValueError(f"--init-latents 需 5D [B,C,1,h,w]，收到 {tuple(noise.shape)}")
    else:
        g = torch.Generator(device="cpu").manual_seed(SEED)
        noise = torch.randn(1, 64, 1, lh, lw, generator=g).to(device=device, dtype=torch.bfloat16)
    latents = pack_latents(noise)
    joint_mask = append_target_slots(r["img_mask"], latents.shape[1]).to(device)
    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, use_dynamic_shifting=True,
                                           base_image_seq_len=256, max_image_seq_len=4096,
                                           base_shift=0.5, max_shift=1.15)
    sigmas = np.linspace(1.0, 1.0 / STEPS, STEPS)
    if SHIFT > 0:
        # ComfyUI 的 ModelSamplingDiscreteFlow：sigma = e^S*t/(e^S*t + 1 - t)（shift 参数取 exp）
        e = math.exp(SHIFT)
        sigmas = e * sigmas / (e * sigmas + 1.0 - sigmas)
    # mu=0 让 FlowMatch 的 time_shift 变恒等；shift 已由上面的 sigma 公式给出。
    mu = 0.0 if (NO_SHIFT or SHIFT > 0) else calc_shift(latents.shape[1])
    sched.set_timesteps(sigmas=list(sigmas), mu=mu, device=device)
    img_shapes = [[(1, gh, gw) for gh, gw in img_grid] + [(1, lh, lw)]]
    kw = dict(encoder_hidden_states=hidden, img_shapes=img_shapes,
              img_mask=joint_mask, encoder_hidden_states_mask=None, return_dict=False)
    negkw = None
    if NEG:
        negkw = dict(encoder_hidden_states=r["neg_hidden"], img_shapes=img_shapes,
                     img_mask=append_target_slots(r["neg_img_mask"], latents.shape[1]).to(device),
                     encoder_hidden_states_mask=None, return_dict=False)

    def step(lat1, t, cond):
        # timestep 传范本口径：先把 t(=sigma*1000) 转 bf16 再除 1000（同 pipeline 与 ComfyUI
        # `qwen_image21/model.py:440`）。模型内部 time_factor=1000 再乘回。
        x = torch.cat([image_latents, lat1], dim=1)
        return model(hidden_states=x, timestep=t.to(torch.bfloat16).expand(1) / 1000,
                     **cond)[0][:, -lat1.shape[1]:]

    def pred(lat1, t):
        p = step(lat1, t, kw)
        if negkw is not None:
            # 范本 do_true_cfg 的合成式，bf16 逐位比的就是这个合并 pred
            n = step(lat1, t, negkw)
            return n + CFG_SCALE * (p - n)
        return p

    torch.cuda.reset_peak_memory_stats(device)
    per_step, traj, steps_dump = [], [], []
    with torch.no_grad():
        t = sched.timesteps[0]
        t0 = time.perf_counter()
        p1, p2 = pred(latents, t), pred(latents, t)
        per_step.append(time.perf_counter() - t0)
        deterministic = bool(torch.equal(p1, p2))
        if DUMP_TRAJ:
            steps_dump.append({"x": latents.float().cpu(), "pred": p1.float().cpu()})
        latents = sched.step(p1, t, latents, return_dict=False)[0]
        traj.append([round(float(latents.float().mean()), 6),
                     round(float(latents.float().square().mean().sqrt()), 6),
                     round(float(p1.float().square().mean().sqrt()), 6)])
        for i, t in enumerate(sched.timesteps[1:]):
            t0 = time.perf_counter()
            p = pred(latents, t)
            if DUMP_TRAJ:
                steps_dump.append({"x": latents.float().cpu(), "pred": p.float().cpu()})
            latents = sched.step(p, t, latents, return_dict=False)[0]
            per_step.append(time.perf_counter() - t0)
            traj.append([round(float(latents.float().mean()), 6),
                         round(float(latents.float().square().mean().sqrt()), 6),
                         round(float(p.float().square().mean().sqrt()), 6)])
    peak = torch.cuda.max_memory_allocated(device)
    ratio = stats["resident_bytes"] / stats["file_bytes"]
    if DUMP_TRAJ:
        # 逐步 x（目标段步前潜变量，packed (1,seq,64)）与 pred（速度场），与参照 A 同布局。
        torch.save(steps_dump, REPORT / f"M5_a4_e2e_{tag()}_traj.pt")
    st = finite(latents)
    img_tokens = image_latents.shape[1]
    res = {"filled": stats["filled"], "quantized": stats["quantized"], "plain": stats["plain"],
           "missing": stats["missing"], "unexpected": stats["unexpected"],
           "resident_vs_file": round(ratio, 4), "text_len": text_len,
           "grid": [lh, lw], "img_grid": img_grid, "image_tokens": img_tokens,
           "tokens": latents.shape[1], "mu": round(mu, 6),
           "sigmas": [round(float(s), 6) for s in sigmas],
           "sched_sigmas": [round(float(s), 6) for s in sched.sigmas],
           "image_latents_stats": finite(image_latents),
           "neg": NEG, "cfg": CFG_SCALE if NEG else 1.0,
           "init_latents": INIT_LATENTS or f"randn(seed={SEED})",
           "first_step_bitwise": deterministic,
           "step_seconds": [round(s, 3) for s in per_step],
           "mean_step_seconds": round(float(np.mean(per_step)), 3), "peak_bytes": peak,
           "latents_stats": st, "trajectory": traj,
           "pass": bool(not stats["missing"] and not stats["unexpected"]
                        and (DIT_KEY != "int8" or stats["quantized"] > 0)
                        and deterministic and st["nan"] == 0 and st["inf"] == 0
                        and latents.shape[1] == lh * lw
                        and finite(image_latents)["nan"] == 0
                        and img_tokens == sum(gh * gw for gh, gw in img_grid))}
    print(f"[{'PASS' if res['pass'] else 'FAIL'}] DiT {DIT_KEY}: filled={stats['filled']} "
          f"qt={stats['quantized']} resident={ratio} joint={text_len}+{img_tokens}+{res['tokens']} "
          f"mu={res['mu']} mean={res['mean_step_seconds']}s/step peak={peak / 2**20:.0f}MiB "
          f"bitwise={deterministic} lat_rms={st['rms']}")
    return latents, res


def vae_phase(latents, device):
    vae, stats = load_qwen_vae(VAE_FILES[VAE_KEY], variant=VAE_KEY, device=device)
    lh, lw = latent_shape(VAE_KEY, HEIGHT, WIDTH)[3:]
    with torch.no_grad():
        raw = denormalize_latent(unpack_latents(latents, lh, lw).to(vae.dtype), vae)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        img = vae.decode(raw, return_dict=False)[0][:, :, 0]
        torch.cuda.synchronize()
        sec, peak = time.perf_counter() - t0, torch.cuda.max_memory_allocated(device)
    ch = VAE_SPEC[VAE_KEY]["image_channels"]
    f = img.float()
    ch_stats = [{"mean": round(float(f[0, c].mean()), 6), "std": round(float(f[0, c].std()), 6),
                 "min": round(float(f[0, c].min()), 6), "max": round(float(f[0, c].max()), 6),
                 "p95_abs": round(float(f[0, c].abs().quantile(0.95)), 6)} for c in range(ch)]
    flat = bool(max(s["std"] for s in ch_stats) < 1e-3)
    arr = img[0, :ch].permute(1, 2, 0).clamp(-1, 1).float()
    arr = ((arr + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    assert arr.shape == (HEIGHT, WIDTH, ch), f"PNG 数组形状 {arr.shape} != {(HEIGHT, WIDTH, ch)}"
    from PIL import Image

    png = REPORT / f"M5_a4_e2e_{tag()}.png"
    Image.fromarray(arr, mode="RGBA" if ch == 4 else "RGB").save(png)
    st = finite(img)
    png_bytes = png.stat().st_size
    res = {"filled": stats["filled"], "decode_shape": list(img.shape), "seconds": round(sec, 3),
           "peak_bytes": peak, "image_stats": st, "channel_stats": ch_stats, "flat": flat,
           "png": str(png), "png_bytes": png_bytes,
           "pass": bool(not stats["missing"] and list(img.shape) == [1, ch, HEIGHT, WIDTH]
                        and st["nan"] == 0 and png_bytes > 1000 and not flat)}
    print(f"[{'PASS' if res['pass'] else 'FAIL'}] VAE {VAE_KEY}: decode={tuple(img.shape)} "
          f"{res['seconds']}s peak={peak / 2**20:.0f}MiB png={res['png_bytes'] / 1024:.0f}KiB")
    return res


def main():
    global SIZE, HEIGHT, WIDTH, STEPS, SEED, DIT_KEY, PROMPT, SEG, NO_SHIFT, SHIFT, \
        INIT_LATENTS, NO_GATE, DUMP_TRAJ, DUMP_EMBEDS, RESOLUTION, IMAGES, NEG
    for a in sys.argv[1:]:
        if a == "bf16":
            DIT_KEY = "bf16"
        elif a == "int8":
            DIT_KEY = "int8"
        elif a == "--seg":
            SEG = True
        elif a == "--no-shift":
            NO_SHIFT = True
        elif a.startswith("--shift="):
            SHIFT = float(a.split("=", 1)[1])
        elif a.startswith("--init-latents="):
            INIT_LATENTS = a.split("=", 1)[1]
        elif a.startswith("--image="):
            IMAGES = [p for p in a.split("=", 1)[1].split(",") if p]
        elif a.startswith("--resolution="):
            RESOLUTION = int(a.split("=", 1)[1])
        elif a == "--no-gate":
            globals()["NO_GATE"] = True
        elif a == "--dump-traj":
            globals()["DUMP_TRAJ"] = True
        elif a == "--dump-embeds":
            globals()["DUMP_EMBEDS"] = True
        elif a.startswith("--size="):
            v = a.split("=", 1)[1]
            if "x" in v:                     # --size=WxH（ComfyUI 口径：宽 x 高）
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
        elif a.startswith("--neg="):
            NEG = a.split("=", 1)[1]
        elif a.startswith("--prompt="):
            PROMPT = a.split("=", 1)[1]
        elif a.startswith("--prompt-file="):
            # 中文提示词经命令行传参会被代码页转码打碎（Windows 分离进程），走 UTF-8 文件
            PROMPT = Path(a.split("=", 1)[1]).read_text(encoding="utf-8-sig").strip()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("需要 CUDA（int8 核 + 显存门槛）")
        return 1
    if not IMAGES:
        print("--image=<png[,png]> 是 a4 的入口（参考图）")
        return 1
    free, total = torch.cuda.mem_get_info()
    print(f"device=cuda vram={total / 2**30:.1f}GiB free={free / 2**20:.0f}MiB "
          f"prompt={PROMPT!r} target={WIDTH}x{HEIGHT} steps={STEPS} seed={SEED} "
          f"dit={DIT_KEY} resolution={RESOLUTION} images={IMAGES}")
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "prompt": PROMPT,
           "target": [HEIGHT, WIDTH], "steps": STEPS, "seed": SEED,
           "te": TE_KEY, "dit": DIT_KEY, "vae": VAE_KEY, "resolution": RESOLUTION,
           "images": IMAGES, "torch": torch.__version__,
           "gate": "off(functional)" if NO_GATE else "on",
           "attn": "segmented" if SEG else "flex",
           "sections": {}}
    ok = {"te": False, "dit": False, "vae": False}
    r = latents = None
    if need("te", vram_gib=11.0, ram_gib=2.0):
        r, rep["sections"]["te"] = te_phase(device)
        ok["te"] = rep["sections"]["te"]["pass"]
        release()
    if ok["te"] and need("dit", vram_gib=16.0 if DIT_KEY == "bf16" else 12.0, ram_gib=2.0):
        latents, rep["sections"]["dit"] = dit_phase(r, device)
        ok["dit"] = rep["sections"]["dit"]["pass"]
        release()
    if latents is not None and need("vae", vram_gib=6.0, ram_gib=2.0):
        rep["sections"]["vae"] = vae_phase(latents, device)
        ok["vae"] = rep["sections"]["vae"]["pass"]
        release()
    rep["section_pass"] = ok
    rep["pass"] = all(ok.values())
    if latents is not None:
        torch.save(latents.float().cpu(), REPORT / f"M5_a4_e2e_{tag()}_latents.pt")
    (REPORT / f"M5_a4_e2e_{tag()}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2,
                                                      default=str), encoding="utf-8")
    print(f"\n[OVERALL] {'PASS' if rep['pass'] else 'FAIL'} sections={ok} "
          f"-> reports/M5_a4_e2e_{tag()}.json")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
