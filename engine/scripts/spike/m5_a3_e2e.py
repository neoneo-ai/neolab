"""M5a-a3 端到端文生图（不走 ComfyUI 运行时）：TE -> Q21 DiT(int8) -> Q21 VAE。

链路口径 = 安装版 diffusers QwenImage21Pipeline（逐条对齐，来源见注释）：
  条件   : encode_te（raw 模板 + 丢 system 前缀 + final RMSNorm 前的最后一层输出）
  潜变量 : randn(1,1,64,h,w) 原样 pack（txt2img 初始噪声不做 mean/std 归一，prepare_latents）
  调度   : FlowMatchEulerDiscreteScheduler + calculate_shift(base 256 / max 4096, 0.5 / 1.15)，
           sigmas = linspace(1, 1/N, N)（pipeline.__call__ 第 4 步）
  循环   : timestep = `bf16(t)/1000`（t = sigma*1000）。ComfyUI `qwen_image21/model.py:440` 与
           pipeline 都是这个值；传 `bf16(t/1000)` 会让 sinusoid 自变量差 1 ULP（见 step() 注释）；
           noise_pred = out[:, -latents.size(1):]（pipeline 第 5 步）；无 CFG
  解码   : unpack -> latents*std+mean -> vae.decode(...)[:,:,0]（pipeline 解码段）
逐段记录峰值显存/耗时；资源门槛同 m5_a2b。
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
from neolab.parts.qwen3vl.te import TE_FILES, encode_te, load_qwen3vl_te  # noqa: E402
from neolab.parts.q21.vae import (  # noqa: E402
    VAE_FILES, VAE_SPEC, denormalize_latent, latent_shape, load_qwen_vae,
)

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports"
PROMPT = "a red cube on a white table"
SIZE, STEPS, SEED = 512, 28, 0
HEIGHT, WIDTH = SIZE, SIZE   # --size=WxH 时非方形（同 ComfyUI 参考口径）
TE_KEY, DIT_KEY, VAE_KEY = "8b", "int8", "q21"
SEG = False  # --seg：分段 SDPA 处理器（全分辨率用）
CFG, NEG_PROMPT = 0.0, ""  # --cfg=W：diffusers 口径负向批引导（W>0 生效）
NO_SHIFT = False  # --no-shift：不做 mu 动态 shift（sigma 空间线性插值，sigmas = linspace(1,1/N,N)）
SHIFT = 0.0  # --shift=S：按 ComfyUI ModelSamplingDiscreteFlow 的固定 shift（Q21 出厂 0.69）
             # sigma = S*t/(S*t + 1 - t)，t = linspace(1,1/N,N)；与 diffusers 的 mu 动态 shift 不同
INIT_LATENTS = ""  # --init-latents=<pt>：用外部初始潜变量（ComfyUI 噪声）替代 torch.randn
NO_GATE = False  # --no-gate：功能验证，忽略显存门槛（超分），耗时不作性能判据
DUMP_TRAJ = False  # --dump-traj：逐步 x/pred 张量落盘，供与 ComfyUI 参考轨迹逐位对账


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
    """产物后缀：变体 + CFG + 尺寸（int8 / int8_cfg4 / bf16 / int8_864x1280），互不覆盖。"""
    base = DIT_KEY + (f"_cfg{CFG:g}" if CFG > 0 else "")
    return base + (f"_{WIDTH}x{HEIGHT}" if (HEIGHT, WIDTH) != (SIZE, SIZE) else "")


def te_phase(device):
    tok = load_tokenizer()
    model, derived, stats = load_qwen3vl_te(TE_FILES[TE_KEY], device=device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    r = encode_te(model, tok, PROMPT, device=device)
    if CFG > 0:
        # CFG：负向批与正向批拼 batch。序列不等长时 0-padding，
        # 有效位由 encoder_hidden_states_mask 标 True（模型在注意力里排除 pad）。
        rn = encode_te(model, tok, NEG_PROMPT, device=device)
        dev = r["hidden"].device
        ln, l = r["hidden"].shape[1], rn["hidden"].shape[1]
        L = max(ln, l)
        def pad(h, n):
            return (torch.nn.functional.pad(h, (0, 0, 0, L - n)),
                    torch.cat([torch.ones(1, n, dtype=torch.bool, device=dev),
                               torch.zeros(1, L - n, dtype=torch.bool, device=dev)], dim=1))
        hp, mp = pad(r["hidden"], ln)
        hn, mn = pad(rn["hidden"], l)
        r = dict(r, hidden_cfg=torch.cat([hp, hn], dim=0).contiguous(),
                 mask_cfg=torch.cat([mp, mn], dim=0), neg_seq_len=int(l))
    torch.cuda.synchronize()
    sec, peak = time.perf_counter() - t0, torch.cuda.max_memory_allocated(device)
    res = {"filled": stats["filled"], "quantized": stats["quantized"], "plain": stats["plain"],
           "missing": stats["missing"], "hidden_shape": list(r["hidden"].shape),
           "hidden_stats": finite(r["hidden"]), "seq_len": len(r["input_ids"]),
           "img_mask_true": int(r["img_mask"].sum()), "seconds": round(sec, 3),
           "peak_bytes": peak,
           "pass": bool(not stats["missing"] and not stats["unexpected"]
                        and r["hidden"].shape[-1] == derived["hidden_size"]
                        and finite(r["hidden"])["nan"] == 0 and int(r["img_mask"].sum()) == 0)}
    print(f"[{'PASS' if res['pass'] else 'FAIL'}] TE {TE_KEY}: hidden={tuple(r['hidden'].shape)} "
          f"seq={res['seq_len']} mask_true={res['img_mask_true']} {res['seconds']}s "
          f"peak={peak / 2**20:.0f}MiB")
    return r, res


def dit_phase(r, device):
    from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

    model, stats = load_q21_dit(DIT_FILES[DIT_KEY], device=device)
    if SEG:
        # 默认 flex 处理器未编译时会张开全量注意力矩阵（4096 token ≈ 40GB）；
        # 分段处理器把 block-causal 结构拆成逐段 SDPA，全分辨率可用。
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21AttnProcessor

        model.set_attn_processor(QwenImage21AttnProcessor())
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
    # mu=0 让 FlowMatch 的 time_shift 变恒等：shift 已由上面的 sigma 公式给出。
    mu = 0.0 if (NO_SHIFT or SHIFT > 0) else calc_shift(latents.shape[1])
    sched.set_timesteps(sigmas=list(sigmas), mu=mu, device=device)
    use_cfg = CFG > 0 and "hidden_cfg" in r
    bsz = 2 if use_cfg else 1
    kw = dict(encoder_hidden_states=r["hidden_cfg"] if use_cfg else hidden,
              img_shapes=[[(1, lh, lw)]] * bsz, img_mask=joint_mask.expand(bsz, -1),
              encoder_hidden_states_mask=r["mask_cfg"] if use_cfg else None,
              return_dict=False)

    def step(lat1, t):
        # timestep 传范本口径：先把 t(=sigma*1000) 转 bf16 再除 1000。ComfyUI `qwen_image21/model.py:440`
        # 的 `((timesteps * 1000).to(dtype) / 1000)` 与 pipeline 的 `timestep.to(dtype)/1000` 都是这个值；
        # 传 float32 的 t/1000 得到 1000*bf16(sigma)，与 bf16(1000*sigma) 差 1 ULP（512px 28 步累积到
        # 末步 v cos 0.9996、最终 latent cos 0.999987）。模型内部 time_factor=1000 再乘回。
        lat = lat1.repeat(bsz, 1, 1) if bsz > 1 else lat1
        pred = model(hidden_states=lat, timestep=t.to(torch.bfloat16).expand(bsz) / 1000,
                     **kw)[0][:, -lat1.shape[1]:]
        if use_cfg:
            pos, neg = pred[0], pred[1]
            pred = (neg + CFG * (pos - neg)).unsqueeze(0)
        return pred

    torch.cuda.reset_peak_memory_stats(device)
    per_step, traj, steps_dump = [], [], []
    with torch.no_grad():
        t = sched.timesteps[0]
        t0 = time.perf_counter()
        p1, p2 = step(latents, t), step(latents, t)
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
            p = step(latents, t)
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
        # 逐步 x（步前潜变量，packed (1,seq,64)）与 pred（速度场）落盘，
        # 对账口径 v = (x - x0)/sigma，ComfyUI 的 cb 给的是 unpacked 4D。
        torch.save(steps_dump, REPORT / f"M5_a3_e2e_{tag()}_traj.pt")
    st = finite(latents)
    res = {"filled": stats["filled"], "quantized": stats["quantized"], "plain": stats["plain"],
           "missing": stats["missing"], "unexpected": stats["unexpected"],
           "resident_vs_file": round(ratio, 4), "text_len": text_len, "grid": [lh, lw],
           "tokens": latents.shape[1], "mu": round(mu, 6),
           "sigmas": [round(float(s), 6) for s in sigmas],
           "sched_sigmas": [round(float(s), 6) for s in sched.sigmas],
           "init_latents": INIT_LATENTS or f"randn(seed={SEED})",
           "first_step_bitwise": deterministic,
           "step_seconds": [round(s, 3) for s in per_step],
           "mean_step_seconds": round(float(np.mean(per_step)), 3), "peak_bytes": peak,
           "latents_stats": st, "trajectory": traj,
           "pass": bool(not stats["missing"] and not stats["unexpected"] and stats["quantized"] > 0
                        and deterministic and st["nan"] == 0 and st["inf"] == 0
                        and latents.shape[1] == lh * lw)}
    print(f"[{'PASS' if res['pass'] else 'FAIL'}] DiT {DIT_KEY}: filled={stats['filled']} "
          f"qt={stats['quantized']} resident={ratio} joint={text_len}+{res['tokens']} "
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
    # img 是 4 维 (1, ch, H, W)：img[0, :ch] 先取批次再切通道（写成 img[0, :, :ch] 会把 :ch 落到高度维）
    arr = img[0, :ch].permute(1, 2, 0).clamp(-1, 1).float()
    arr = ((arr + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    assert arr.shape == (HEIGHT, WIDTH, ch), f"PNG 数组形状 {arr.shape} != {(HEIGHT, WIDTH, ch)}"
    from PIL import Image
    png = REPORT / f"M5_a3_e2e_{tag()}.png"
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
    global SIZE, HEIGHT, WIDTH, STEPS, SEED, DIT_KEY, PROMPT, SEG, CFG, NO_SHIFT, INIT_LATENTS, SHIFT
    for a in sys.argv[1:]:
        if a == "bf16":
            DIT_KEY = "bf16"
        elif a == "--seg":
            SEG = True
        elif a == "--no-shift":
            NO_SHIFT = True
        elif a.startswith("--shift="):
            SHIFT = float(a.split("=", 1)[1])
        elif a.startswith("--init-latents="):
            # 用外部初始潜变量（如 ComfyUI 的 Philox 噪声）替代 torch.randn，做逐图对齐
            INIT_LATENTS = a.split("=", 1)[1]
        elif a == "--no-gate":
            globals()["NO_GATE"] = True
        elif a == "--dump-traj":
            globals()["DUMP_TRAJ"] = True
        elif a.startswith("--cfg="):
            CFG = float(a.split("=", 1)[1])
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
        elif a.startswith("--prompt="):
            PROMPT = a.split("=", 1)[1]
        elif a.startswith("--prompt-file="):
            # 中文提示词经命令行传参会被代码页转码打碎（Windows 分离进程），走 UTF-8 文件
            PROMPT = Path(a.split("=", 1)[1]).read_text(encoding="utf-8-sig").strip()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("需要 CUDA（int8 核 + 显存门槛）")
        return 1
    free, total = torch.cuda.mem_get_info()
    print(f"device=cuda vram={total / 2**30:.1f}GiB free={free / 2**20:.0f}MiB "
          f"prompt={PROMPT!r} size={WIDTH}x{HEIGHT} steps={STEPS} seed={SEED} "
          f"dit={DIT_KEY} cfg={CFG}")
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "prompt": PROMPT,
           "size": [HEIGHT, WIDTH],
           "steps": STEPS, "seed": SEED, "te": TE_KEY, "dit": DIT_KEY, "vae": VAE_KEY,
           "cfg": CFG, "attn": "segmented" if SEG else "flex",
           "gate": "off(functional)" if NO_GATE else "on",
           "torch": torch.__version__, "sections": {}}
    ok = {"te": False, "dit": False, "vae": False}
    r = latents = None
    # `vae` 参数：跳过 TE/DiT，从已存潜变量只跑解码段（定位用）
    if "vae" in sys.argv[1:]:
        pt = REPORT / f"M5_a3_e2e_{tag()}_latents.pt"
        latents = torch.load(pt, map_location=device).to(torch.bfloat16)
        rep["resumed_from"] = str(pt)
        if need("vae", vram_gib=6.0, ram_gib=2.0):
            rep["sections"]["vae"] = vae_phase(latents, device)
            ok = {"vae": rep["sections"]["vae"]["pass"]}
        rep["section_pass"] = ok
        rep["pass"] = all(ok.values())
        (REPORT / f"M5_a3_e2e_{tag()}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2,
                                                         default=str), encoding="utf-8")
        print(f"\n[OVERALL] {'PASS' if rep['pass'] else 'FAIL'} sections={ok} "
              f"-> reports/M5_a3_e2e_{tag()}.json（仅 VAE 段）")
        return 0 if rep["pass"] else 1
    if need("te", vram_gib=11.0, ram_gib=2.0):
        r, rep["sections"]["te"] = te_phase(device)
        ok["te"] = rep["sections"]["te"]["pass"]
        release()
    if ok["te"] and need("dit", vram_gib=22.0 if DIT_KEY == "bf16" else 11.0, ram_gib=2.0):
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
        torch.save(latents.float().cpu(), REPORT / f"M5_a3_e2e_{tag()}_latents.pt")
    (REPORT / f"M5_a3_e2e_{tag()}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2,
                                                      default=str), encoding="utf-8")
    print(f"\n[OVERALL] {'PASS' if rep['pass'] else 'FAIL'} sections={ok} "
          f"-> reports/M5_a3_e2e_{tag()}.json")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())


