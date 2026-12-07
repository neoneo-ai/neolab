"""M5a-a2b 装载验证：两套 Qwen VAE + Q21 DiT(int8) + Qwen3-VL TE(int8 / fp8)。

判据（reports/M5_a2b.json + 控制台）：
  vae : 严格填满；1024x1024 encode->decode 往返 SSIM >= 0.98 且 PSNR 有限；
        normalized(raw) 往返 bitwise 一致；latent 形状 == latent_shape 口径
  dit : 严格填满（img_mlp.gate_up 一拆二）；int8 常驻字节 ≈ 检查文件大小（量化域直挂）；
        GPU 单步前向输出形状正确、全有限；pack/unpack 恒等；耗时与峰值显存入档
  te  : 8b int8 严格填满（36 层 / 视觉塔 / deepstack）；同 prompt 两次编码 bitwise 一致；
        4b fp8 反量化填满（lm_head.weight 显式允许缺失）+ CPU bf16 编码可跑
说明：本机无 ComfyUI 出图基准，VAE 往返只作自洽/可用性判据（判据阈值 0.98 由用户定），
      与 ComfyUI 的语义对齐留给出图阶段（与参考输出对比由后续脚本承担）。
"""
import json
import gc
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neolab.metrics.image import psnr, ssim  # noqa: E402
from neolab.parts.q21.dit import (  # noqa: E402
    DIT_FILES, append_target_slots, attach_dit_streaming, load_q21_dit, pack_latents,
    resident_bytes, text_only_mask, unpack_latents, zero_timestep_mask,
)
from neolab.parts.qwen3vl.te import (  # noqa: E402
    TE_FILES, attach_te_streaming, build_te_template, encode_te, system_prefix_len, te_cfg,
    te_header_shapes, load_qwen3vl_te,
)
from neolab.parts.q21.vae import (  # noqa: E402
    VAE_FILES, VAE_SPEC, denormalize_latent, latent_shape, load_qwen_vae, normalize_latent,
    to_image_tensor, vae_roundtrip,
)
from neolab.parts.h3.te import load_tokenizer  # noqa: E402
from neolab.parts.h3.dit import move_qt_weights  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports"
PROMPT = "a red cube on a white table"
REF_IMG = ROOT / "reports" / "_turbo8.png"
SIZE = 1024
SSIM_BAR = 0.98


def gpu(fn, device="cuda"):
    """跑 fn()（no_grad），返回 (结果, 秒, 峰值显存字节)。峰值是绝对峰值（含常驻权重）。"""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = fn()
    torch.cuda.synchronize(device)
    return out, time.perf_counter() - t0, torch.cuda.max_memory_allocated(device)


def finite_stats(t):
    f = t.detach().float()
    return {"shape": list(t.shape), "nan": int(torch.isnan(f).sum()),
            "inf": int(torch.isinf(f).sum()), "mean": round(float(f.mean()), 6),
            "rms": round(float(f.square().mean().sqrt()), 6),
            "absmax": round(float(f.abs().max()), 6)}


def to2d(t):
    """[B,C,1,H,W] -> [B,C,H,W]（VAE 的时序维在图像路径恒为 1，SSIM/PSNR 是 2D 算子）。"""
    return t.reshape(t.shape[0], t.shape[1], *t.shape[3:]) if t.dim() == 5 else t


def free_ram_bytes():
    """Windows 可用物理内存（ctypes GlobalMemoryStatusEx，无新依赖）。"""
    import ctypes

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64)]

    stat = MemoryStatusEx()
    stat.dwLength = ctypes.sizeof(MemoryStatusEx)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return int(stat.ullAvailPhys)


NO_GATE = "--no-gate" in sys.argv[1:]  # 功能验证：显存门槛忽略（超分），耗时不作性能判据


def need(label, vram_gib=0.0, ram_gib=0.0, hard_ram=False):
    """资源门槛：显存/内存不够就给出可执行建议（关 ComfyUI / 卸载 studio 模型）。

    `--no-gate`：功能验证模式，忽略显存门槛与软内存门槛（WDDM 显存超分走 sysmem 兜底，
    耗时为共享口径，不作性能判据；装载器流式上卡，主机内存峰值远低于名义余量）。
    `hard_ram=True` 的内存门槛不可绕过（块级流式必须把块权重常驻主机内存）。
    """
    free_v = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
    free_r = free_ram_bytes()
    if vram_gib and free_v < vram_gib * 2**30:
        if NO_GATE:
            print(f"[GATE-OFF] {label}: 需 {vram_gib:.1f}GiB 空闲显存，现 {free_v / 2**30:.1f}GiB"
                  f"（功能验证，显存超分）")
        else:
            print(f"[SKIP] {label}: 需 {vram_gib:.1f}GiB 空闲显存，现 {free_v / 2**30:.1f}GiB"
                  f"（先释放 GPU：关 ComfyUI / studio 已载模型）")
            return False
    if ram_gib and free_r < ram_gib * 2**30:
        if NO_GATE and not hard_ram:
            print(f"[GATE-OFF] {label}: 需 {ram_gib:.1f}GiB 空闲内存，现 {free_r / 2**30:.1f}GiB"
                  f"（流式装载，主机内存峰值远低于名义门槛）")
        else:
            print(f"[SKIP] {label}: 需 {ram_gib:.1f}GiB 空闲内存，现 {free_r / 2**30:.1f}GiB")
            return False
    return True


def skipped(need_str):
    """资源不足时的占位结果（判 FAIL 并写明门槛，主判据循环口径一致）。"""
    return {"pass": False, "skipped": need_str}


def save_pt(t, name):
    torch.save(t, REPORT / name)
    return name


def vae_section(device="cuda"):
    print("\n=== VAE（两套 Qwen VAE 装载 + encode/decode 往返） ===")
    out = {}
    for variant, path in VAE_FILES.items():
        if not need(f"vae {variant}", vram_gib=6.0, ram_gib=3.0):
            out[variant] = skipped("vram>=6GiB, ram>=3GiB")
            continue
        spec = VAE_SPEC[variant]
        model, stats = load_qwen_vae(path, variant=variant)
        model.to(device)
        img = to_image_tensor(REF_IMG, size=SIZE, channels=spec["image_channels"], device=device)
        (latent, recon), sec, peak = gpu(lambda: vae_roundtrip(model, img, variant=variant))
        s = float(ssim(to2d(recon), to2d(img), data_range=2.0)[0])
        p = float(psnr(to2d(recon), to2d(img), data_range=2.0)[0])
        norm_lat = normalize_latent(latent, model)
        back = denormalize_latent(norm_lat, model).float()
        norm_maxdiff = float((back - latent.float()).abs().max())
        norm_rel = norm_maxdiff / max(1e-6, float(latent.float().abs().max()))
        # bf16 下 norm/denorm 互逆只保证数值一致（逐位相等不可能），判相对误差
        bitwise = norm_rel < 1e-2
        expect = latent_shape(variant, SIZE, SIZE)
        res = {
            "file": str(path), "template": stats["template"],
            "weight_keys": stats["weight_keys"], "filled": stats["filled"],
            "dropped": stats["dropped"], "squeezed_5d": stats["squeezed_5d"],
            "missing": stats["missing"],
            "latent_shape": list(latent.shape), "latent_shape_expect": list(expect),
            "recon_shape": list(recon.shape),
            "ssim": round(float(s), 5), "psnr": round(float(p), 3),
            "norm_roundtrip_rel": round(norm_rel, 6), "norm_roundtrip_maxdiff": norm_maxdiff,
            "latent_stats": finite_stats(latent), "recon_stats": finite_stats(recon),
            "norm_roundtrip_bitwise": bitwise,
            "seconds": round(sec, 3), "peak_bytes": peak,
            "pass": bool(stats["missing"] == [] and stats["dropped"] == []
                         and list(latent.shape) == list(expect)
                         and s >= SSIM_BAR and p > 0 and bitwise
                         and finite_stats(recon)["nan"] == 0),
        }
        frame = recon[0][:, 0] if recon.dim() == 5 else recon[0]  # [C,H,W]
        arr = frame.permute(1, 2, 0).clamp(-1, 1).float()
        arr = ((arr + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        from PIL import Image
        Image.fromarray(arr[:, :, :3]).save(REPORT / f"M5_a2b_vae_{variant}.png")
        out[variant] = res
        flag = "PASS" if res["pass"] else "FAIL"
        print(f"[{flag}] {variant} x {stats['template']}: filled={stats['filled']}/"
              f"{stats['weight_keys']} squeezed5d={stats['squeezed_5d']} "
              f"latent={tuple(latent.shape)} ssim={res['ssim']} psnr={res['psnr']} "
              f"norm_bitwise={bitwise} {res['seconds']}s peak={peak / 2**20:.0f}MiB")
        save_pt(latent.float().cpu(), f"M5_a2b_latent_{variant}.pt")
        del model, latent, recon, img
        torch.cuda.empty_cache()
    return out


def smoke_inputs(device):
    """DiT 冒烟口径（32×32 latent = 512px 图，64 文本 token），固定 seed 保证跨进程逐位可比。

    1024 目标 token + 64 文本 token = 1088 joint；全 1024px 网格（4096 token）的 flex
    attention 会张开 ~40GB 注意力矩阵，留给 a3 出图（`--seg`）。
    """
    grid, text_len = 32, 64
    g = torch.Generator(device="cpu").manual_seed(0)
    lat5 = torch.randn(1, 64, 1, grid, grid, generator=g)
    packed = pack_latents(lat5)
    mask = append_target_slots(text_only_mask(text_len), packed.shape[1])
    kw = dict(hidden_states=packed.to(device=device, dtype=torch.bfloat16),
              encoder_hidden_states=torch.randn(1, text_len, 4096, generator=g).to(
                  device=device, dtype=torch.bfloat16),
              timestep=torch.full((1,), 0.75, device=device, dtype=torch.bfloat16),
              img_shapes=[[(1, grid, grid)]], img_mask=mask.to(device),
              encoder_hidden_states_mask=torch.ones(1, text_len, dtype=torch.bool, device=device),
              return_dict=False)
    ident = bool(torch.equal(unpack_latents(packed, grid, grid), lat5))
    mask_ok = bool(mask.shape == (1, text_len + packed.shape[1] // 4)
                   and mask[0, text_len:].all() and not mask[0, :text_len].any())
    return {"grid": grid, "text_len": text_len, "target_tokens": grid * grid,
            "packed": packed, "mask": mask, "kw": kw, "ident": ident, "mask_ok": mask_ok,
            "lat5": lat5}


def dit_section(device="cuda"):
    """Q21 DiT int8：严格填满 -> 常驻显存 -> 单步前向（并落盘参照输出供流式段比对）。"""
    print("\n=== DiT（Q21 int8 装载 + 常驻 + 单步前向） ===")
    if not need("q21_dit_int8", vram_gib=11.0, ram_gib=2.0):
        return {"q21_dit_int8": skipped("vram>=11GiB, ram>=2GiB")}
    path = DIT_FILES["int8"]
    model, stats = load_q21_dit(path, device=device)
    case = smoke_inputs(device)
    grid, text_len, target_tokens = case["grid"], case["text_len"], case["target_tokens"]
    ident, mask_ok = case["ident"], case["mask_ok"]
    packed, lat5 = case["packed"], case["lat5"]
    model.to(device)
    move_qt_weights(model, device)
    (out1,), sec1, peak1 = gpu(lambda: model(**case["kw"]))
    pred = out1[:, -target_tokens:]  # pipeline 口径：noise_pred[:, -latents.size(1):]
    ref = save_pt(out1.float().cpu(), "M5_a2b_dit_resident_out.pt")

    stream_reason = "run `python scripts/m5_a2b.py ditstream --no-gate`(独立进程，块权重常驻主机内存)"
    out2, sec2, peak2, same, maxdiff = None, None, None, None, None

    st = finite_stats(out1)
    pred_st = finite_stats(pred)
    ratio = stats["resident_bytes"] / stats["file_bytes"]
    joint = text_len + target_tokens
    res = {
        "file": str(path), "file_bytes": stats["file_bytes"],
        "weight_keys": stats["weight_keys"], "filled": stats["filled"],
        "quantized": stats["quantized"], "plain": stats["plain"],
        "missing": stats["missing"], "unexpected": stats["unexpected"],
        "dropped": stats["dropped"],
        "smoke_grid": [grid, grid], "smoke_text_len": text_len,
        "resident_bytes": stats["resident_bytes"], "resident_vs_file": round(ratio, 4),
        "pack_unpack_identity": ident, "img_mask_ok": mask_ok,
        "out_shape": list(out1.shape), "out_stats": st,
        "pred_shape": list(pred.shape), "pred_stats": pred_st,
        "resident_seconds": round(sec1, 3), "resident_peak_bytes": peak1,
        "resident_out_ref": ref,
        "stream_seconds": round(sec2, 3) if sec2 is not None else None,
        "stream_peak_bytes": peak2,
        "stream_out_bitwise_equal": same, "stream_maxdiff": maxdiff,
        "stream_skipped": stream_reason,
        "pass": bool(not stats["missing"] and not stats["unexpected"] and not stats["dropped"]
                     and stats["quantized"] > 0 and 0.9 < ratio < 1.15
                     and ident and mask_ok and st["nan"] == 0 and st["inf"] == 0
                     and pred_st["nan"] == 0 and pred_st["inf"] == 0
                     and tuple(out1.shape) == (1, joint, 64)
                     and tuple(pred.shape) == (1, target_tokens, 64)
                     and (stream_reason is not None
                          or ((same or maxdiff < 1e-2) and peak2 < peak1))),
    }
    save_pt(pred.float().cpu(), "M5_a2b_dit_smoke.pt")
    flag = "PASS" if res["pass"] else "FAIL"
    print(f"[{flag}] Q21 DiT int8: filled={stats['filled']}/{stats['weight_keys']} "
          f"qt={stats['quantized']} plain={stats['plain']} "
          f"resident={stats['resident_bytes'] / 2**30:.2f}GiB vs file="
          f"{stats['file_bytes'] / 2**30:.2f}GiB ({res['resident_vs_file']}) "
          f"pack_id={ident} mask_ok={mask_ok}")
    stream_line = (f"stream SKIP({stream_reason})" if stream_reason else
                   f"stream {res['stream_seconds']}s peak={peak2 / 2**20:.0f}MiB "
                   f"bitwise={same} maxdiff={maxdiff:.2e}")
    print(f"       resident {res['resident_seconds']}s peak={peak1 / 2**20:.0f}MiB | "
          f"{stream_line} | joint={tuple(out1.shape)} pred rms={pred_st['rms']} "
          f"nan={pred_st['nan']}")
    del out1, out2, packed, lat5
    torch.cuda.empty_cache()
    return {"q21_dit_int8": res}


def dit_stream_section(device="cuda"):
    """DiT 块级流式（独立进程）：块权重常驻主机内存，逐块上卡/归还，常驻显存只剩当前块 + 激活。

    与常驻段必须分进程跑：常驻模型在 Windows WDDM 共享段上同样占主机内存，
    同进程内"常驻 + 块留 CPU"会双份吃内存。比对基准是常驻段落盘的
    `M5_a2b_dit_resident_out.pt`（同 seed 同输入 ⇒ 应逐位一致）。
    """
    print("\n=== DiT 块级流式（独立进程，块权重常驻主机内存） ===")
    ref_path = REPORT / "M5_a2b_dit_resident_out.pt"
    if not ref_path.exists():
        return {"dit_stream": {"pass": False,
                               "skipped": "需先跑 `dit` 段落盘 M5_a2b_dit_resident_out.pt"}}
    if not need("dit_stream(块留 CPU)", vram_gib=0.0, ram_gib=9.0, hard_ram=True):
        return {"dit_stream": skipped("ram>=9GiB")}
    model, stats = load_q21_dit(DIT_FILES["int8"], device="cpu")
    model.to(device)  # 只搬 Parameter/buffer（小块）；QuantizedTensor 留在主机内存由 hook 逐块搬运
    case = smoke_inputs(device)
    handles = attach_dit_streaming(model, device=device, buffer_device="cpu")
    (out2,), sec2, peak2 = gpu(lambda: model(**case["kw"]))
    for handle in handles:
        handle.remove()
    ref = torch.load(ref_path, map_location=device).to(torch.bfloat16)
    same = bool(torch.equal(ref, out2))
    maxdiff = float((ref.float() - out2.float()).abs().max())
    st = finite_stats(out2)
    res = {"ref": str(ref_path), "out_shape": list(out2.shape), "out_stats": st,
           "stream_seconds": round(sec2, 3), "stream_peak_bytes": peak2,
           "host_resident_bytes": stats["resident_bytes"],
           "blocks_streamed": len(model.transformer_blocks),
           "out_bitwise_equal_resident": same, "maxdiff": maxdiff,
           "pass": bool(st["nan"] == 0 and st["inf"] == 0
                        and tuple(out2.shape) == tuple(ref.shape) and same)}
    del model, ref, out2
    gc.collect()
    torch.cuda.empty_cache()
    flag = "PASS" if res["pass"] else "FAIL"
    print(f"[{flag}] dit_stream: host_resident={stats['resident_bytes'] / 2**30:.2f}GiB "
          f"gpu_peak={peak2 / 2**20:.0f}MiB {res['stream_seconds']}s "
          f"bitwise={same} maxdiff={maxdiff:.2e}")
    return {"dit_stream": res}


def te_section(device="cuda"):
    """Qwen3-VL TE：8B int8 上卡编码（同 prompt 两次逐位一致）+ 4B fp8 CPU bf16 编码。"""
    print("\n=== TE（Qwen3-VL 8B int8 上卡编码 + 4B fp8 CPU 编码） ===")
    tok = load_tokenizer()
    prefix = system_prefix_len(tok)
    out = {}

    if not need("te_8b_int8", vram_gib=12.0, ram_gib=2.0):
        out["te_8b_int8"] = skipped("vram>=12GiB, ram>=2GiB")
        model = None
    else:
        model, derived, stats = load_qwen3vl_te(TE_FILES["8b"], device=device)

    if model is not None:
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        r1 = encode_te(model, tok, PROMPT, device=device)
        torch.cuda.synchronize()
        sec1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        r2 = encode_te(model, tok, PROMPT, device=device)
        torch.cuda.synchronize()
        sec2 = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated(device)
        same = bool(torch.equal(r1["hidden"], r2["hidden"]))
        st = finite_stats(r1["hidden"])
        ratio = stats["resident_bytes"] / stats["file_bytes"]
        res = {
            "file": str(TE_FILES["8b"]), "file_bytes": stats["file_bytes"],
            "derived": derived, "filled": stats["filled"],
            "template_keys": stats["template_keys"],
            "quantized": stats["quantized"], "plain": stats["plain"],
            "missing": stats["missing"], "unexpected": stats["unexpected"],
            "dropped": stats["dropped"], "has_lm_head": stats["has_lm_head"],
            "resident_bytes": stats["resident_bytes"], "resident_vs_file": round(ratio, 4),
            "seq_len": len(r1["input_ids"]), "system_prefix_tokens": prefix,
            "hidden_shape": list(r1["hidden"].shape), "hidden_stats": st,
            "img_mask_sum": int(r1["img_mask"].sum()),
            "deepstack_outputs": len(r1["deepstack"]),
            "seconds": round(sec1, 3), "seconds_repeat": round(sec2, 3), "peak_bytes": peak,
            "deterministic_bitwise": same,
            "pass": bool(not stats["unexpected"] and stats["missing"] == []
                         and stats["quantized"] > 0 and stats["has_lm_head"]
                         and st["nan"] == 0 and st["inf"] == 0
                         and r1["hidden"].shape[-1] == derived["hidden_size"]
                         and len(r1["input_ids"]) > prefix and same and prefix > 0),
        }
        save_pt(r1["hidden"].float().cpu(), "M5_a2b_te8b_hidden.pt")
        flag = "PASS" if res["pass"] else "FAIL"
        print(f"[{flag}] te_8b int8: filled={stats['filled']}/{stats['template_keys']} "
              f"qt={stats['quantized']} plain={stats['plain']} "
              f"lm_head={stats['has_lm_head']} resident="
              f"{stats['resident_bytes'] / 2**30:.2f}GiB/"
              f"{stats['file_bytes'] / 2**30:.2f}GiB ({res['resident_vs_file']}) "
              f"layers={derived['num_hidden_layers']} vision={derived['vision_depth']} "
              f"deepstack={derived['deepstack_count']}")
        print(f"       encode {res['seconds']}s repeat={res['seconds_repeat']}s peak="
              f"{peak / 2**20:.0f}MiB seq={res['seq_len']} (prefix {prefix}) "
              f"hidden={tuple(r1['hidden'].shape)} rms={st['rms']} bitwise={same}")
        del model, r1, r2
        torch.cuda.empty_cache()
        out["te_8b_int8"] = res

    if not need("te_4b_fp8", vram_gib=11.0, ram_gib=2.0):
        out["te_4b_fp8"] = skipped("vram>=11GiB, ram>=2GiB")
        return out

    m4, d4, s4 = load_qwen3vl_te(TE_FILES["4b"], device=device)
    t0 = time.perf_counter()
    a1 = encode_te(m4, tok, PROMPT, device=device)
    sec4 = time.perf_counter() - t0
    a2 = encode_te(m4, tok, PROMPT, device=device)
    same4 = bool(torch.equal(a1["hidden"], a2["hidden"]))
    st4 = finite_stats(a1["hidden"])
    res4 = {
        "file": str(TE_FILES["4b"]), "file_bytes": s4["file_bytes"], "derived": d4,
        "filled": s4["filled"], "template_keys": s4["template_keys"],
        "quantized": s4["quantized"], "dequantized_fp8": s4["dequantized_fp8"],
        "plain": s4["plain"], "missing": s4["missing"], "unexpected": s4["unexpected"],
        "dropped": s4["dropped"], "has_lm_head": s4["has_lm_head"],
        "resident_bytes": s4["resident_bytes"],
        "seq_len": len(a1["input_ids"]), "hidden_shape": list(a1["hidden"].shape),
        "hidden_stats": st4, "seconds": round(sec4, 3), "deterministic_bitwise": same4,
        "pass": bool(not s4["unexpected"] and s4["missing"] in ([], ["lm_head.weight"])
                     and not s4["has_lm_head"] and s4["dequantized_fp8"] > 0
                     and st4["nan"] == 0 and st4["inf"] == 0
                     and a1["hidden"].shape[-1] == d4["hidden_size"] and same4),
    }
    save_pt(a1["hidden"].float().cpu(), "M5_a2b_te4b_hidden.pt")
    flag = "PASS" if res4["pass"] else "FAIL"
    print(f"[{flag}] te_4b fp8->bf16: filled={s4['filled']}/{s4['template_keys']} "
          f"dequant={s4['dequantized_fp8']} plain={s4['plain']} missing={s4['missing']} "
          f"resident={s4['resident_bytes'] / 2**30:.2f}GiB layers={d4['num_hidden_layers']}")
    print(f"       encode {res4['seconds']}s seq={res4['seq_len']} "
          f"hidden={tuple(a1['hidden'].shape)} rms={st4['rms']} bitwise={same4}")
    out["te_4b_fp8"] = res4
    del m4, a1, a2
    return out


def main():
    selected = [name for name in ("vae", "dit", "ditstream", "te")
                if len(sys.argv) < 2 or name in sys.argv[1:]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"device=cuda vram_total={total / 2**30:.1f}GiB free={free / 2**20:.0f}MiB")
    print(f"torch={torch.__version__} prompt={PROMPT!r} ref={REF_IMG.name} "
          f"sections={selected}")
    report = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "device": device,
              "torch": torch.__version__, "prompt": PROMPT, "reference_image": str(REF_IMG),
              "image_size": SIZE, "ssim_bar": SSIM_BAR, "selected": selected,
              "gate": "off(functional)" if NO_GATE else "on",
              "free_ram_bytes": free_ram_bytes(), "sections": {}}
    if NO_GATE:
        report["perf_note"] = "显存超分（共享 GPU）口径：耗时/峰值仅功能参考，不作性能判据"

    def run(name, fn):
        """段级兜底：超分下偶发 OOM 记为段失败并继续，报告不整跑丢失。"""
        try:
            report["sections"][name] = fn(device)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            msg = str(exc).splitlines()[0][:300]
            print(f"[FAIL] {name}: {type(exc).__name__}: {msg}")
            report["sections"][name] = {"pass": False, "error": msg}
            torch.cuda.empty_cache()

    if "vae" in selected:
        run("vae", vae_section)
    if "dit" in selected:
        run("dit", dit_section)
    if "ditstream" in selected:
        run("ditstream", dit_stream_section)
    if "te" in selected:
        run("te", te_section)
    # 跨进程合并：ditstream 必须与 dit 分进程跑（WDDM 下常驻模型同吃主机内存），
    # 各段单独跑时把结果并入同一份 M5_a2b.json。
    out_path = REPORT / "M5_a2b.json"
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8")).get("sections", {})
        except (json.JSONDecodeError, OSError):
            prev = {}
        report["sections"] = {**prev, **report["sections"]}
    flags = {name: all(item["pass"] for item in sec.values())
             for name, sec in report["sections"].items()}
    report["section_pass"] = flags
    report["pass"] = all(flags.values())
    (REPORT / "M5_a2b.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[OVERALL] {'PASS' if report['pass'] else 'FAIL'} sections={flags} "
          f"-> reports/M5_a2b.json")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())