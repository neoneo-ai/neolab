"""M5b-b1/b2/b3 基础验证：Krea2 自研 DiT（430 键 1:1 装载 + 12-tap 条件注入 + 参考编辑）端到端出图。

Krea2 无 bf16 金标准（reports/images/plan.md 的量化档判据：量化档自洽 + 语义出图），本脚本先把
链路跑通并立五条判据：
  b1  骨架覆盖：header 430 键 vs 自研骨架，missing / unexpected / shape_bad 全零；
  b2  条件路：4B TE 12 tap（hidden_states[2,5,...,35]）-> txtfusion + projector(12->1) + txtmlp
      -> 6144 域，与图像 token 拼成单流序列；
  b3  参考编辑（--ref=a.png[,b.png]）：参考图 -> q1 VAE 编码 -> 归一潜变量接在目标图 token 之后，
      RoPE 第一轴 = 参考图编号（1,2,…），`--ref-method=index_timestep_zero` 时参考段用 t=0 调制行
      （与 comfy/ldm/krea2/model.py 的 timestep_zero_index 切分逐条对齐）；同 seed 同 prompt 的
      无参考腿必须与参考腿画面不同（参考确实进了循环）；
  出图：8 步 euler/simple（shift=1.0，Krea2 检查无采样元数据）+ q1 VAE（16ch）解码，
      出图非平坦、PNG 体积正常；
  确定性 + 语义：首步两次前向逐位同；同 seed 换 prompt 画面必须变（两图逐像素平均绝对差）。
逐段记录峰值显存/耗时。资源门槛同 m5_a3。
量化档自洽（b4）：--dit=int8 与 --dit=fp8_scaled 同 seed 同尺寸各跑一遍，产物用
scripts/m5_b4_quant.py 互比。
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neolab.parts.h3.te import load_tokenizer  # noqa: E402
from neolab.parts.qwen3vl.te import KREA2_TAP_LAYERS, TE_FILES, encode_krea2, load_qwen3vl_te  # noqa: E402
from neolab.parts.q21.vae import (  # noqa: E402
    VAE_FILES, VAE_SPEC, decode_latent, denormalize_latent, image_tensor, latent_shape, load_qwen_vae,
    normalize_latent,
)
from neolab.parts.krea2.dit import (  # noqa: E402
    KREA2_DIT_FILES, Krea2DiT, krea2_cfg, krea2_header_shapes, load_krea2_dit, simple_sigmas,
)

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports"
PROMPT = "a red cube on a white table"
PROMPT2 = "a blue sphere on a wooden desk at sunset"
SIZE, STEPS, SEED = 576, 8, 0
HEIGHT, WIDTH = SIZE, SIZE   # --size=WxH（Krea2 基线 1024 长边、16:9 -> 1024x576）
SHIFT = 1.0  # Krea2 检查无 sampler 元数据 -> ComfyUI 默认 ModelSamplingDiscreteFlow(shift=1.0)
TE_KEY, DIT_KEY, VAE_KEY = "4b", "int8", "q1"
REF_IMAGES = []  # --ref=a.png,b.png：参考图（b3）
REF_METHOD = "none"  # --ref-method=none|index_timestep_zero（Krea2 检查无 default_ref_method）
NO_GATE = False
DUMP_TRAJ = False
OUT_PREFIX = "M5_b12"  # --out=person1：产物前缀，换 prompt 跑不覆盖 b4 基线产物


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


def release():
    gc.collect()
    torch.cuda.empty_cache()


def tag():
    """产物后缀：变体 + 尺寸 + 参考标记（int8 / int8_1024x576_refindex），互不覆盖。"""
    base = DIT_KEY + (f"_{WIDTH}x{HEIGHT}" if (HEIGHT, WIDTH) != (SIZE, SIZE) else "")
    return base + (f"_ref{REF_METHOD}" if REF_IMAGES else "")


def coverage_phase():
    """b1：meta 骨架逐键比对 header（不载权重，CPU 秒级）。"""
    from accelerate import init_empty_weights

    shapes = krea2_header_shapes(KREA2_DIT_FILES[DIT_KEY])
    cfg = krea2_cfg(shapes)
    with init_empty_weights(include_buffers=False):
        model = Krea2DiT(cfg, device="meta", dtype=torch.bfloat16)
    params = {n: tuple(p.shape) for n, p in model.named_parameters()}
    missing = sorted(set(params) - set(shapes))
    unexpected = sorted(set(shapes) - set(params))
    shape_bad = [[k, list(shapes[k]), list(params[k])]
                 for k in shapes if k in params and shapes[k] != params[k]]
    axes = [cfg["features"] // cfg["heads"] - 12 * ((cfg["features"] // cfg["heads"]) // 16),
            6 * ((cfg["features"] // cfg["heads"]) // 16), 6 * ((cfg["features"] // cfg["heads"]) // 16)]
    res = {"cfg": cfg, "header_keys": len(shapes), "template_keys": len(params),
           "missing": missing, "unexpected": unexpected, "shape_bad": shape_bad,
           "rope_axes": axes,
           "pass": bool(not missing and not unexpected and not shape_bad
                        and cfg["layers"] == 28 and cfg["features"] == 6144
                        and cfg["heads"] == 48 and cfg["kvheads"] == 12
                        and cfg["channels"] == 16 and cfg["txtdim"] == 2560
                        and cfg["txtlayers"] == 12 and sum(axes) == cfg["features"] // cfg["heads"])}
    print(f"[{'PASS' if res['pass'] else 'FAIL'}] b1 骨架覆盖: header={res['header_keys']} "
          f"template={res['template_keys']} missing={len(missing)} unexpected={len(unexpected)} "
          f"shape_bad={len(shape_bad)} cfg={cfg}")
    return res


def te_phase(device, prompts):
    """b2 的条件腿：4B TE 出 12 层 tap 展平成 [1, seq, 12*2560]。"""
    tok = load_tokenizer()
    model, derived, stats = load_qwen3vl_te(TE_FILES[TE_KEY], device=device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    encs = {name: encode_krea2(model, tok, p, device=device) for name, p in prompts.items()}
    torch.cuda.synchronize()
    sec, peak = time.perf_counter() - t0, torch.cuda.max_memory_allocated(device)
    want = len(KREA2_TAP_LAYERS) * derived["hidden_size"]
    # te_4b 检查没有 lm_head.weight（编码只走 model.model），装载件显式允许它缺失
    lm_ok = stats["missing"] in ([], ["lm_head.weight"])
    res = {"te_file": TE_FILES[TE_KEY], "hidden_size": derived["hidden_size"],
           "filled": stats["filled"], "quantized": stats["quantized"],
           "missing": stats["missing"], "unexpected": stats["unexpected"],
           "prefix_drop": encs["a"]["prefix_drop"], "taps": encs["a"]["taps"],
           "seconds": round(sec, 3), "peak_bytes": peak,
           "context": {n: {"seq_len": e["seq_len"], "stats": finite(e["context"])}
                       for n, e in encs.items()},
           "pass": bool(lm_ok and not stats["unexpected"]
                        and derived["hidden_size"] == 2560 and want == 30720
                        and all(e["context"].shape[-1] == want and finite(e["context"])["nan"] == 0
                                and e["seq_len"] > 0 for e in encs.values()))}
    print(f"[{'PASS' if res['pass'] else 'FAIL'}] TE {TE_KEY}: taps={len(KREA2_TAP_LAYERS)} "
          f"hidden={derived['hidden_size']} seq={res['context']['a']['seq_len']} "
          f"drop={res['prefix_drop']} {res['seconds']}s peak={peak / 2**20:.0f}MiB")
    return encs, res


def ref_phase(paths, device):
    """b3 参考腿：参考图 -> q1 VAE 编码（后验均值）-> 归一潜变量 [1,16,h,w]。

    参考格必须能被 patch=2 整除（`process_img` 的 2x2 切块），像素值域 [-1,1] 走 `image_tensor`。
    """
    from PIL import Image

    for p in paths:
        if not Path(p).is_file():
            raise SystemExit(f"参考图不存在: {p}")
    vae, stats = load_qwen_vae(VAE_FILES[VAE_KEY], variant=VAE_KEY, device=device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    refs, grids = [], []
    for p in paths:
        x = image_tensor(Image.open(p).convert("RGB"), WIDTH, HEIGHT,
                         dtype=torch.bfloat16, device=device, channels=3)
        lat = normalize_latent(vae.encode(x).latent_dist.mode(), vae).squeeze(2)
        refs.append(lat)
        grids.append(list(lat.shape[2:]))
    torch.cuda.synchronize()
    sec, peak = time.perf_counter() - t0, torch.cuda.max_memory_allocated(device)
    st = {f"ref{i + 1}": finite(r) for i, r in enumerate(refs)}
    patch = 2
    res = {"images": paths, "ref_method": REF_METHOD, "grids": grids,
           "ref_tokens": sum(g[0] * g[1] // patch ** 2 for g in grids),
           "ref_stats": st, "seconds": round(sec, 3), "peak_bytes": peak,
           "pass": bool(not stats["missing"]
                        and all(g[0] % patch == 0 and g[1] % patch == 0 for g in grids)
                        and all(list(r.shape) == [1, 16, g[0], g[1]] for r, g in zip(refs, grids))
                        and all(s["nan"] == 0 and s["inf"] == 0 for s in st.values()))}
    print(f"[{'PASS' if res['pass'] else 'FAIL'}] 参考图 b3: method={REF_METHOD} grids={grids} "
          f"tokens={res['ref_tokens']} {res['seconds']}s peak={peak / 2**20:.0f}MiB "
          f"ref_rms={[s['rms'] for s in st.values()]}")
    return refs, res


def dit_phase(contexts, device, refs=None):
    """b2/b3 端到端：8 步 euler/simple（x += (sigma_next - sigma) * 速度场）。

    `refs` = 参考图归一潜变量列表；带参考时额外跑一条 prompt A 的无参考腿——参考 token
    没进循环的话两条腿是逐位同的，语义侧比这两条腿的画面差。
    """
    model, cfg, stats = load_krea2_dit(KREA2_DIT_FILES[DIT_KEY], device=device,
                                       keep_fp8=DIT_KEY.startswith("fp8"))
    lh, lw = latent_shape(VAE_KEY, HEIGHT, WIDTH)[3:]
    g = torch.Generator(device="cpu").manual_seed(SEED)
    noise = torch.randn(1, cfg["channels"], lh, lw, generator=g)
    noise = noise.to(device=device, dtype=torch.bfloat16)
    sigmas = simple_sigmas(STEPS, SHIFT)
    patch = cfg["patch"]
    ref_tokens = sum(r.shape[2] * r.shape[3] // patch ** 2 for r in (refs or []))

    def step(x, sigma, ctx, ref_latents):
        # 模型侧的 time_factor=1000 会乘回，所以这里给 sigma 本体（与 ComfyUI 采样器给的 t 一致）
        t = torch.full((1,), float(sigma), device=device, dtype=torch.bfloat16)
        return model(x, t, ctx, ref_latents=ref_latents,
                     ref_method=REF_METHOD if ref_latents else None)

    legs = [(n, ctx, refs) for n, ctx in contexts.items()]
    if refs:
        legs.append(("a_noref", contexts["a"], None))
    torch.cuda.reset_peak_memory_stats(device)
    latents, per_step, traj, dumps = {}, [], [], []
    leg_tokens, leg_ref, deterministic = {}, {}, False
    base_tokens = lh * lw // patch ** 2
    for name, ctx, ref_latents in legs:
        x = noise.clone()
        leg_tokens[name] = base_tokens + (ref_tokens if ref_latents else 0)
        leg_ref[name] = bool(ref_latents)
        for i, s in enumerate(sigmas[:-1]):
            t0 = time.perf_counter()
            p = step(x, s, ctx, ref_latents)
            if i == 0 and name == "a":
                deterministic = bool(torch.equal(p, step(x, s, ctx, ref_latents)))
            if DUMP_TRAJ:
                dumps.append({"x": x.float().cpu(), "pred": p.float().cpu()})
            x = x + (sigmas[i + 1] - s) * p
            per_step.append(time.perf_counter() - t0)
            traj.append([round(float(x.float().mean()), 6),
                         round(float(x.float().square().mean().sqrt()), 6),
                         round(float(p.float().square().mean().sqrt()), 6)])
        latents[name] = x
    peak = torch.cuda.max_memory_allocated(device)
    ratio = stats["resident_bytes"] / stats["file_bytes"]
    if DUMP_TRAJ:
        torch.save(dumps, REPORT / f"{OUT_PREFIX}_{tag()}_traj.pt")
    st = {n: finite(v) for n, v in latents.items()}
    res = {"filled": stats["filled"], "quantized": stats["quantized"], "plain": stats["plain"],
           "missing": stats["missing"], "unexpected": stats["unexpected"],
           "resident_vs_file": round(ratio, 4), "grid": [lh, lw],
           "tokens": base_tokens, "ref_tokens": ref_tokens,
           "ref_method": REF_METHOD if refs else None, "leg_tokens": leg_tokens,
           "text_seq": {n: c.shape[1] for n, c in contexts.items()},
           "sigmas": [round(s, 6) for s in sigmas], "shift": SHIFT,
           "first_step_bitwise": deterministic,
           "step_seconds": [round(s, 3) for s in per_step],
           "mean_step_seconds": round(float(sum(per_step) / len(per_step)), 3),
           "peak_bytes": peak, "latents_stats": st, "trajectory": traj,
           "pass": bool(not stats["missing"] and not stats["unexpected"]
                        and stats["quantized"] + stats["plain"] == stats["weight_keys"]
                        and deterministic and all(s["nan"] == 0 and s["inf"] == 0 for s in st.values())
                        and latents["a"].shape == (1, 16, lh, lw)
                        and all(v == base_tokens + ref_tokens * leg_ref[k]
                                for k, v in leg_tokens.items()))}
    print(f"[{'PASS' if res['pass'] else 'FAIL'}] DiT {DIT_KEY}: filled={stats['filled']} "
          f"qt={stats['quantized']} resident={ratio} tokens={res['tokens']} "
          f"ref={res['ref_tokens']} text={res['text_seq']['a']} "
          f"mean={res['mean_step_seconds']}s/step peak={peak / 2**20:.0f}MiB "
          f"bitwise={deterministic} lat_rms={st['a']['rms']}")
    return latents, res


def vae_phase(latents, device):
    """q1 VAE（16ch、空间 /8）解码：归一 latent -> raw -> decode，出 PNG 与逐通道统计。"""
    vae, stats = load_qwen_vae(VAE_FILES[VAE_KEY], variant=VAE_KEY, device=device)
    ch = VAE_SPEC[VAE_KEY]["image_channels"]
    arrays, out = {}, {}
    for name, lat in latents.items():
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        img = decode_latent(vae, lat.unsqueeze(2), device)[:, :, 0]
        torch.cuda.synchronize()
        sec, peak = time.perf_counter() - t0, torch.cuda.max_memory_allocated(device)
        f = img.float()
        ch_stats = [{"mean": round(float(f[0, c].mean()), 6), "std": round(float(f[0, c].std()), 6),
                     "min": round(float(f[0, c].min()), 6), "max": round(float(f[0, c].max()), 6)}
                    for c in range(ch)]
        flat = bool(max(s["std"] for s in ch_stats) < 1e-3)
        arr = img[0, :ch].permute(1, 2, 0).clamp(-1, 1).float()
        arr = ((arr + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        assert arr.shape == (HEIGHT, WIDTH, ch), f"PNG 数组形状 {arr.shape} != {(HEIGHT, WIDTH, ch)}"
        from PIL import Image
        png = REPORT / f"{OUT_PREFIX}_{tag()}_{name}.png"
        Image.fromarray(arr, mode="RGB").save(png)
        arrays[name] = arr
        out[name] = {"decode_shape": list(img.shape), "seconds": round(sec, 3), "peak_bytes": peak,
                     "image_stats": finite(img), "channel_stats": ch_stats, "flat": flat,
                     "png": str(png), "png_bytes": png.stat().st_size}
    res = {"filled": stats["filled"], "missing": stats["missing"], "variant": stats["variant"],
           "passes": {n: (not o["flat"] and o["png_bytes"] > 1000
                          and o["decode_shape"] == [1, ch, HEIGHT, WIDTH]
                          and o["image_stats"]["nan"] == 0) for n, o in out.items()},
           "detail": out}
    res["pass"] = bool(all(res["passes"].values())) and not stats["missing"]
    for n, o in out.items():
        print(f"[{'PASS' if res['passes'][n] else 'FAIL'}] VAE {VAE_KEY}/{n}: "
              f"decode={tuple(o['decode_shape'])} {o['seconds']}s "
              f"peak={o['peak_bytes'] / 2**20:.0f}MiB png={o['png_bytes'] / 1024:.0f}KiB "
              f"flat={o['flat']}")
    return res, arrays


def semantic(arrays):
    """同 seed 换 prompt 的画面差：逐像素平均绝对差（0-255 尺度）。

    带参考的跑法多一条 prompt A 无参考腿（`a_noref`）：参考 token 真进了循环的话两条腿
    画面必须显著不同，PNG 字节也必须不同——逐位同就意味着参考腿的 tvec 行是空转。
    """
    a = arrays["a"].astype("int32")
    diff = float(abs(a - arrays["b"].astype("int32")).mean())
    res = {"mean_abs_pixel_diff": round(diff, 3), "pass": bool(diff > 12.0)}
    if "a_noref" in arrays:
        d_ref = float(abs(a - arrays["a_noref"].astype("int32")).mean())
        res["ref_vs_no_ref_pixel_diff"] = round(d_ref, 3)
        res["pass"] = res["pass"] and d_ref > 12.0
    note = f" ref_vs_noref={res['ref_vs_no_ref_pixel_diff']}" if "a_noref" in arrays else ""
    print(f"[{'PASS' if res['pass'] else 'FAIL'}] 语义: prompt A/B 逐像素平均绝对差="
          f"{res['mean_abs_pixel_diff']}{note}")
    return res


def main():
    global SIZE, HEIGHT, WIDTH, STEPS, SEED, DIT_KEY, PROMPT, PROMPT2, SHIFT, NO_GATE, DUMP_TRAJ
    global REF_IMAGES, REF_METHOD, OUT_PREFIX
    for a in sys.argv[1:]:
        if a == "int8":
            DIT_KEY = "int8"
        elif a.startswith("--dit="):
            DIT_KEY = a.split("=", 1)[1]
        elif a.startswith("--ref-method="):
            REF_METHOD = a.split("=", 1)[1]
        elif a.startswith("--ref="):
            # 参考图走 VAE 编码进 token 序列；逗号分隔多图
            REF_IMAGES = [p.strip() for p in a.split("=", 1)[1].split(",") if p.strip()]
        elif a == "--no-gate":
            NO_GATE = True
        elif a == "--dump-traj":
            DUMP_TRAJ = True
        elif a.startswith("--out="):
            OUT_PREFIX = a.split("=", 1)[1]
        elif a.startswith("--shift="):
            SHIFT = float(a.split("=", 1)[1])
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
        elif a.startswith("--prompt2-file="):
            # 中文提示词经命令行传参会被代码页转码打碎（Windows 分离进程），走 UTF-8 文件
            PROMPT2 = Path(a.split("=", 1)[1]).read_text(encoding="utf-8-sig").strip()
        elif a.startswith("--prompt2="):
            PROMPT2 = a.split("=", 1)[1]
        elif a.startswith("--prompt-file="):
            PROMPT = Path(a.split("=", 1)[1]).read_text(encoding="utf-8-sig").strip()
        elif a.startswith("--prompt="):
            PROMPT = a.split("=", 1)[1]
    (REPORT / OUT_PREFIX).parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("需要 CUDA（int8 核 + 显存门槛）")
        return 1
    free, total = torch.cuda.mem_get_info()
    print(f"device=cuda vram={total / 2**20:.0f}MiB free={free / 2**20:.0f}MiB "
          f"prompt={PROMPT!r} size={WIDTH}x{HEIGHT} steps={STEPS} seed={SEED} "
          f"dit={DIT_KEY} shift={SHIFT} ref={len(REF_IMAGES)}x"
          f"{REF_METHOD if REF_IMAGES else 'none'}")
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "prompt_a": PROMPT, "prompt_b": PROMPT2, "size": [HEIGHT, WIDTH],
           "steps": STEPS, "seed": SEED, "te": TE_KEY, "dit": DIT_KEY, "vae": VAE_KEY,
           "ref_images": REF_IMAGES, "ref_method": REF_METHOD if REF_IMAGES else None,
           "shift": SHIFT, "gate": "off(functional)" if NO_GATE else "on",
           "torch": torch.__version__, "sections": {}}
    ok = {"coverage": False, "te": False, "ref": not REF_IMAGES, "dit": False,
          "vae": False, "semantic": False}
    rep["sections"]["coverage"] = coverage_phase()
    ok["coverage"] = rep["sections"]["coverage"]["pass"]
    latents = None
    refs = None
    if ok["coverage"] and need("te", vram_gib=6.0, ram_gib=2.0):
        encs, rep["sections"]["te"] = te_phase(device, {"a": PROMPT, "b": PROMPT2})
        ok["te"] = rep["sections"]["te"]["pass"]
        release()
    if ok["te"] and REF_IMAGES and need("ref", vram_gib=6.0, ram_gib=2.0):
        refs, rep["sections"]["ref"] = ref_phase(REF_IMAGES, device)
        ok["ref"] = rep["sections"]["ref"]["pass"]
        release()
    if ok["te"] and ok["ref"] and need("dit", vram_gib=14.0, ram_gib=2.0):
        contexts = {n: e["context"] for n, e in encs.items()}
        latents, rep["sections"]["dit"] = dit_phase(contexts, device, refs)
        ok["dit"] = rep["sections"]["dit"]["pass"]
        release()
    if latents is not None and need("vae", vram_gib=6.0, ram_gib=2.0):
        vres, arrays = vae_phase(latents, device)
        rep["sections"]["vae"] = vres
        ok["vae"] = vres["pass"]
        release()
        if ok["vae"]:
            rep["sections"]["semantic"] = semantic(arrays)
            ok["semantic"] = rep["sections"]["semantic"]["pass"]
    for name, lat in (latents or {}).items():
        torch.save(lat.float().cpu(), REPORT / f"{OUT_PREFIX}_{tag()}_{name}_latents.pt")
    rep["section_pass"] = ok
    rep["pass"] = all(ok.values())
    out_json = REPORT / f"{OUT_PREFIX}_{tag()}.json"
    out_json.write_text(json.dumps(rep, ensure_ascii=False, indent=2,
                                   default=str), encoding="utf-8")
    print(f"\n[OVERALL] {'PASS' if rep['pass'] else 'FAIL'} sections={ok} "
          f"-> {out_json}")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())



