"""Z-Image DiT 热子核探针（性能 + 逐位子句同发记账）：SDPA 后端 / 融合 rms_rope / norm 腿 / contiguous。

口径（为什么是这几条腿）：
  · 几何 = 真件（dim 3840 / heads 30 / head_dim 128 / 30+2+2 层）+ 真 token 格：
    832x1216 -> 潜变量 104x152 -> patch 2 = 3952 token -> pad 到 32 倍数 = 3968；
    联合序列 = cap(padded) + x(padded)。探针不吃玩具形状，腿的毫秒数才能乘层数说话。
  · 参照口径逐条点名（全部是本机 ComfyUI 的出厂态）：
      - SDPA 后端优先级 = `comfy/ops.py:66-105`：FLASH > CUDNN > EFFICIENT > MATH，
        `set_priority=True`，小输入（nelement < 1024*128）直连旁路；
      - qk_norm + RoPE 融合核 = `comfy/ldm/lumina/model.py:159-169`：
        `ck.rms_rope(xq, xk, freqs_cis, q_scale, k_scale, epsilon)`，epsilon = finfo(finfo eps)；
      - 前处理 RMSNorm = `comfy/ops.py` 的 `RMSNorm`（torch 原生 `F.rms_norm` 吃模型 dtype）。
      - 参照**出厂封装**（`comfy.ops.attention`）的正面对表不在本探针里：M2 红线让 `src/`+`scripts/`
        与 comfy 全家（`comfy.model_management` → `comfy_aimdo`，引擎解释器没有）保持零接触 → 参照腿在
        `tools/reference/zimage_ref_attention.py`（整合包 python 跑，同种子同形状），
        本探针的 `reference_sdpa` 腿只读它的 JSON 产物；产物没跑就如实记 "参照腿未跑"。
  · 每腿 warmup=2 reps=5 取**中位**（均值被 Windows 调度尾巴拖）；逐位子句 = 与该组基线的
    maxabs / meanabs / maxrel；整网腿另记"去噪 top-100 位序重合"（同图率口径的潜变量版）。
  · 数字只代表本机（本机实测：RTX 5090D v2 / cuDNN 92000 / torch 2.13.0+cu132 / ck 在场），换机必重跑。
    测前必上干净卡，且把脏窗阈值按本腿预算给（int8 真载 + 激活本来就 17 GB 级）：
    `python scripts/harness/gpu_window.py --perf --hold-down --dirty-above-mib=20000 -- python scripts/perf/zimage_kernel_probe.py`

用法：
  python scripts/perf/zimage_kernel_probe.py
  python scripts/perf/zimage_kernel_probe.py --quants=int8 --reps=7 --out=reports/perf/probe.json
"""
import argparse
import contextlib
import inspect
import json
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.engine import sampler as sp
from neolab.engine.families import z_image as zf
from neolab.parts.z_image import dit as zdit
from neolab.parts.z_image import keymap as zk

try:
    import comfy_kitchen as ck
except Exception:  # noqa: BLE001 - ck 缺席时探针照跑，融合腿记 not_available 不装懂
    ck = None

FILES = {"int8": r"F:/models/diffusion_models/zimage/z_image_turbo_int8_convrot.safetensors",
         "fp8": r"F:/models/diffusion_models/zimage/NS/ZIT-NSW_Photorealistic_90_fp8.safetensors",
         "bf16": r"F:/models/diffusion_models/zimage/z_image_turbo_bf16.safetensors"}

# 参照的 SDPA 后端优先级（comfy/ops.py:70-75）：本机 FLASH 编译缺席 = 实际落 cuDNN
REF_PRIORITY = [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
HAS_SET_PRIORITY = "set_priority" in inspect.signature(sdpa_kernel).parameters
SMALL_INPUT_NELEMENT = 1024 * 128  # ops.py:84 的"小输入 cuDNN 更慢"旁路阈值
FINFO_EPS = torch.finfo(torch.float32).eps


def bench(fn, warmup=2, reps=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return round(statistics.median(ts) * 1000, 4)


def parity(base, cand):
    """逐位子句：候选相对基线的偏离（fp32 域算，不吃 bf16 比较的假精度）。"""
    a, b = base.float(), cand.float()
    d = (a - b).abs()
    return {"maxabs": round(float(d.max()), 6),
            "meanabs": round(float(d.mean()), 8),
            "maxrel": round(float((d / a.abs().clamp_min(1e-6)).max()), 6)}


def rank_overlap(base, cand, top=100):
    """去噪结果的 top-K 位序重合（同图率口径的潜变量版：只看哪些位置最大）。"""
    k = min(top, base.numel())
    ra = set(torch.topk(base.flatten().float(), k).indices.tolist())
    rb = set(torch.topk(cand.flatten().float(), k).indices.tolist())
    return len(ra & rb)


def sdpa_ctx(priority=False, backend=None):
    if backend is not None:
        return sdpa_kernel([backend])
    if priority:
        return (sdpa_kernel(REF_PRIORITY, set_priority=True) if HAS_SET_PRIORITY
                else sdpa_kernel(REF_PRIORITY))
    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                        SDPBackend.MATH])  # torch 的出厂优先级（cuDNN 不在内）


def pad32(n):
    return n + (-n) % zk.ZIMAGE_PAD_MULTIPLE


def rope_table(b, cap_tokens, h_tokens, w_tokens, dev):
    """联合序列旋转表：cap 段 + 图像段（与 ZImageDiT.forward 同一建表口径）。"""
    emb = zdit.EmbedND(zk.ZIMAGE_HEAD_DIM, zk.ZIMAGE_ROPE_THETA, list(zk.ZIMAGE_AXES_DIMS))
    cap_ids = torch.zeros(b, cap_tokens, 3, device=dev)
    cap_ids[:, :, 0] = torch.arange(cap_tokens, device=dev, dtype=torch.float32) + 1.0
    x_ids = zdit.pos_ids_x(cap_tokens + 1, h_tokens, w_tokens, b, dev)
    n_pad = (-x_ids.shape[1]) % zk.ZIMAGE_PAD_MULTIPLE
    if n_pad:
        x_ids = F.pad(x_ids, (0, 0, 0, n_pad))
    return torch.cat([emb(cap_ids).movedim(1, 2), emb(x_ids).movedim(1, 2)], dim=1)


# ---------------------------------------------------------------- 腿 1：SDPA 后端选择

def leg_sdpa(args, dev, dt):
    rows = []
    variants = [("auto", None, False),
                ("flash", SDPBackend.FLASH_ATTENTION, False),
                ("mem_eff", SDPBackend.EFFICIENT_ATTENTION, False),
                ("cudnn", SDPBackend.CUDNN_ATTENTION, False),
                ("math", SDPBackend.MATH, False),
                ("ref_priority", None, True)]
    for b in args.batches:
        g = torch.Generator(device=dev).manual_seed(0)
        shape = (b, args.joint_tokens, args.heads, args.head_dim)
        q = torch.randn(shape, generator=g, device=dev, dtype=dt)
        k = torch.randn(shape, generator=g, device=dev, dtype=dt)
        v = torch.randn(shape, generator=g, device=dev, dtype=dt)
        base = None
        for tag, backend, priority in variants:
            def run(backend=backend, priority=priority):
                with sdpa_ctx(priority=priority, backend=backend):
                    return F.scaled_dot_product_attention(q, k, v)
            try:
                with torch.no_grad():
                    out = run()
                row = {"leg": "sdpa", "batch": b, "tokens": args.joint_tokens,
                       "variant": tag, "ms": bench(run, args.warmup, args.reps)}
                if base is None:
                    base, row["baseline"] = out, True
                else:
                    row["baseline"] = False
                    row["parity_vs_auto"] = parity(base, out)
                rows.append(row)
            except Exception as exc:  # noqa: BLE001 - 后端缺席是事实，写进账不吞
                rows.append({"leg": "sdpa", "batch": b, "tokens": args.joint_tokens,
                             "variant": tag,
                             "error": f"{type(exc).__name__}: {str(exc)[:150]}"})
    return rows


# ---------------------------------------------------------------- 腿 2：qk_norm + RoPE

def leg_qk_rope(args, attn, pe, dev, dt):
    """融合核 vs 引擎逐式：`ck.rms_rope` 是参照的出厂路（lumina/model.py:164）。"""
    b, n = 1, pe.shape[1]
    g = torch.Generator(device=dev).manual_seed(1)
    q = torch.randn(b, n, args.heads, args.head_dim, generator=g, device=dev, dtype=dt)
    k = torch.randn(b, n, args.heads, args.head_dim, generator=g, device=dev, dtype=dt)
    wq, wk = attn.q_norm.weight, attn.k_norm.weight
    rows = []
    with torch.no_grad():
        def engine_leg():
            return (zdit.apply_rope1(attn.q_norm(q), pe),
                    zdit.apply_rope1(attn.k_norm(k), pe))

        eq, ek = engine_leg()
        rows.append({"leg": "qk_rope", "variant": "engine_fp32",
                     "ms": bench(engine_leg, args.warmup, args.reps), "baseline": True})
        if ck is not None:
            def ck_leg():
                return ck.rms_rope(q, k, pe, wq, wk, FINFO_EPS)

            cq, ck_k = ck_leg()
            rows.append({"leg": "qk_rope", "variant": "ck_rms_rope",
                         "ms": bench(ck_leg, args.warmup, args.reps), "baseline": False,
                         "parity_q": parity(eq, cq), "parity_k": parity(ek, ck_k),
                         "out_dtype": str(cq.dtype)})

        def native_leg():
            return (zdit.apply_rope1(F.rms_norm(q, (q.shape[-1],), weight=wq, eps=FINFO_EPS), pe),
                    zdit.apply_rope1(F.rms_norm(k, (k.shape[-1],), weight=wk, eps=FINFO_EPS), pe))

        bq, bk = native_leg()
        rows.append({"leg": "qk_rope", "variant": "native_bf16",
                     "ms": bench(native_leg, args.warmup, args.reps), "baseline": False,
                     "parity_q": parity(eq, bq), "parity_k": parity(ek, bk)})
    return rows



# ---------------------------------------------------------------- 腿 3：前处理 RMSNorm

def leg_pre_norm(args, model, dev, dt):
    x = torch.randn(1, args.joint_tokens, zk.ZIMAGE_DIM, device=dev, dtype=dt)
    norm = model.layers[0].attention_norm1
    rows = []
    with torch.no_grad():
        def engine_norm():
            return norm(x)

        def native_norm():
            return F.rms_norm(x, (x.shape[-1],), weight=norm.weight, eps=norm.eps)

        base = engine_norm()
        rows.append({"leg": "pre_norm", "variant": "engine_fp32_upcast",
                     "ms": bench(engine_norm, args.warmup, args.reps), "baseline": True})
        out = native_norm()
        rows.append({"leg": "pre_norm", "variant": "native_bf16",
                     "ms": bench(native_norm, args.warmup, args.reps), "baseline": False,
                     "parity": parity(base, out)})
    return rows


# ---------------------------------------------------------------- 腿 4：整条联合注意力块

def attn_variant(attn, x, pe, *, fused, priority, contiguous):
    """`JointAttention.forward` 的开关式复刻：融合核 / 后端优先级 / 是否强制 contiguous。"""
    bsz, seqlen, _ = x.shape
    qd, kd = attn.n_heads * attn.head_dim, attn.n_kv_heads * attn.head_dim
    xq, xk, xv = attn.qkv(x).split([qd, kd, kd], dim=-1)
    xq = xq.view(bsz, seqlen, attn.n_heads, attn.head_dim)
    xk = xk.view(bsz, seqlen, attn.n_kv_heads, attn.head_dim)
    xv = xv.view(bsz, seqlen, attn.n_kv_heads, attn.head_dim)
    if attn.qk_norm:
        if fused:
            xq, xk = ck.rms_rope(xq, xk, pe, attn.q_norm.weight, attn.k_norm.weight, FINFO_EPS)
        else:
            xq = zdit.apply_rope1(attn.q_norm(xq), pe)
            xk = zdit.apply_rope1(attn.k_norm(xk), pe)
    q, k, v = xq.transpose(1, 2), xk.transpose(1, 2), xv.transpose(1, 2)
    if contiguous:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    with sdpa_ctx(priority=priority):
        out = F.scaled_dot_product_attention(q, k, v)
    return attn.out(out.transpose(1, 2).reshape(bsz, seqlen, qd))


def leg_attention_block(args, model, pe, dev, dt):
    x = torch.randn(1, pe.shape[1], zk.ZIMAGE_DIM, device=dev, dtype=dt)
    attn = model.layers[0].attention
    variants = [("engine_current", False, False, True),
                ("sdpa_priority", False, True, True),
                ("sdpa_priority_nocontig", False, True, False),
                ("ck_rope_sdpa_priority", True, True, True),
                ("ck_rope_priority_nocontig", True, True, False)]
    rows = []
    with torch.no_grad():
        base = attn(x, pe)
        for tag, fused, priority, contiguous in variants:
            if fused and ck is None:
                rows.append({"leg": "attention_block", "variant": tag, "error": "comfy_kitchen 缺席"})
                continue

            def run(fused=fused, priority=priority, contiguous=contiguous):
                return attn_variant(attn, x, pe, fused=fused, priority=priority,
                                    contiguous=contiguous)

            ms = bench(run, args.warmup, args.reps)
            rows.append({"leg": "attention_block", "variant": tag, "ms_per_layer": ms,
                         "ms_x34": round(ms * zk.ZIMAGE_LAYERS_MEASURED, 3),
                         "parity": parity(base, run())})
    return rows



# ---------------------------------------------------------------- 整网 / 整链

@contextlib.contextmanager
def hot_path_ctx(off: bool):
    """临时把引擎的热口径全局关掉（= 改前口径），用来同进程对拍，不改文件。"""
    if not off:
        yield
        return
    sp, cr = zdit._SDPA_PRIORITY, zdit._CK_RMS_ROPE
    zdit._SDPA_PRIORITY, zdit._CK_RMS_ROPE = None, False
    try:
        yield
    finally:
        zdit._SDPA_PRIORITY, zdit._CK_RMS_ROPE = sp, cr


def leg_reference_sdpa(args):
    """参照侧对表 = 读本工具链的参照腿产物，**引擎侧不 import comfy**。

    M2 红线（`tests/test_no_comfy_import.py`）：`src/` 与 `scripts/` 一律不得 import comfy。
    参照出厂封装 `comfy.ops.attention` 要 comfy 全家（`comfy.model_management` → `comfy_aimdo`，
    引擎解释器没有），只能在整合包 python 里跑 —— 正面对表因此落在
    `tools/reference/zimage_ref_attention.py`（同种子同形状），本腿只读它的 JSON 产物。
    跨解释器对表要连 torch/cudnn 版本一起读（两环境版本不同，逐位对表只在同环境内成立）。
    """
    label = "reference_sdpa"
    path = Path(str(args.reference_json))
    if not path.is_file():
        return [{"leg": label, "variant": "comfy.ops",
                 "note": (f"参照腿未跑（产物不存在：{path}）。复跑 = "
                          "F:\\comfy\\Comfyui-WF-2026.8.8\\python\\python.exe "
                          "tools\\reference\\zimage_ref_attention.py "
                          f"--tokens={args.joint_tokens} --heads={args.heads} "
                          f"--head-dim={args.head_dim} --out={path}")}]
    doc = json.loads(path.read_text(encoding="utf-8"))
    meta = doc.get("meta", {})
    rows = []
    for r in doc.get("legs", []):
        rows.append({"leg": label,
                     "variant": f"ref:{r.get('variant')}",
                     "ms": r.get("ms", r.get("error")),
                     "parity_vs_ref": r.get("parity_vs_ref"),
                     "bitwise_same_ref": r.get("bitwise_same_ref"),
                     "ref_stamp": meta.get("stamp"),
                     "ref_torch": meta.get("torch"),
                     "ref_device": meta.get("device"),
                     "note": "参照侧产物 = 整合包 python 跑的 tools/reference/zimage_ref_attention.py"
                             "（同种子同形状，跨解释器只比量级不比逐位）"})
    return rows


def leg_dit_forward(args, model, dev, dt):
    gen = torch.Generator(device=dev).manual_seed(42)
    x = torch.randn(1, zf.LATENT_CHANNELS, 104, 152, generator=gen, device=dev, dtype=dt)
    cap = torch.randn(1, args.cap_tokens, zf.COND_WIDTH, generator=gen, device=dev, dtype=dt)
    t = torch.tensor([1.0], device=dev, dtype=dt)
    rows = []
    with torch.no_grad():
        def base_fwd():
            return model(x, t, cap)

        base = base_fwd()
        base_x0 = x - base  # sigma=1.0 的去噪一档（v = x1 - x0）
        rows.append({"leg": "dit_forward", "variant": "shipped",
                     "ms_per_step": bench(base_fwd, args.warmup, args.reps), "baseline": True,
                     "hot_path": dict(zdit.hot_path_status())})

        def off_fwd():
            with hot_path_ctx(off=True):
                return model(x, t, cap)

        out_off = off_fwd()
        rows.append({"leg": "dit_forward", "variant": "hot_off",
                     "ms_per_step": bench(off_fwd, args.warmup, args.reps), "baseline": False,
                     "parity": parity(base, out_off),
                     "denoised_top100_overlap": rank_overlap(base_x0, x - out_off),
                     "note": "改前口径（直连 SDPA + 逐式 qk_norm + fp32 往返 RMSNorm）的整网单步"})

        def prio_fwd():
            with sdpa_ctx(priority=True):
                return model(x, t, cap)

        out = prio_fwd()
        rows.append({"leg": "dit_forward", "variant": "sdpa_priority",
                     "ms_per_step": bench(prio_fwd, args.warmup, args.reps), "baseline": False,
                     "parity": parity(base, out),
                     "denoised_top100_overlap": rank_overlap(base_x0, x - out)})

        if ck is not None:
            orig = zdit.JointAttention.forward
            zdit.JointAttention.forward = lambda self, xx, pe: attn_variant(
                self, xx, pe, fused=True, priority=True, contiguous=True)
            try:
                def fused_fwd():
                    return model(x, t, cap)

                out2 = fused_fwd()
                rows.append({"leg": "dit_forward", "variant": "ck_rope_sdpa_priority",
                             "ms_per_step": bench(fused_fwd, args.warmup, args.reps),
                             "baseline": False,
                             "parity": parity(base, out2),
                             "denoised_top100_overlap": rank_overlap(base_x0, x - out2)})
            finally:
                zdit.JointAttention.forward = orig
    return rows


def leg_chain_pair(args, model, dev, dt):
    """9 步 Euler 整链：出厂热口径 vs 把热口径关掉（= 改前口径），同 seed 同噪声。

    这是引擎自对拍的最终闸：潜变量层面的 `同图率` 口径（top-100 重合），
    不是单层张量的自洽 —— 噪声链上 1-ulp 的偏离会放大，看的就是放大后还剩多少。
    """
    gen = torch.Generator(device=dev).manual_seed(42)
    x0 = torch.randn(1, zf.LATENT_CHANNELS, 104, 152, generator=gen, device=dev, dtype=dt)
    cap = torch.randn(1, args.cap_tokens, zf.COND_WIDTH, generator=gen, device=dev, dtype=dt)
    sigmas = zf.SAMPLING.sigmas(zf.DEFAULT_STEPS, 24, zf.SHIFT)
    out = {}
    for mode in ("hot_on", "hot_off"):
        def fn(xx, sg, mode=mode):
            with hot_path_ctx(off=(mode == "hot_off")):
                return model(xx, torch.tensor([sg], device=dev, dtype=dt), cap)

        t0 = time.perf_counter()
        with torch.no_grad():
            res = sp.sample(fn, x0.clone(), sigmas, "euler")
        wall = time.perf_counter() - t0
        out[mode] = {"wall_seconds": round(wall, 3),
                     "mean_step_seconds": round(wall / len(sigmas[:-1]), 4),
                     "x0_absmean": round(float(res["x"].abs().mean()), 6),
                     "x0": res["x"]}
    a, b = out["hot_on"], out["hot_off"]
    # 逐位复现闸：同种子同噪声把出厂口径再跑一遍，逐位必须同（cuDNN/融合核的确定性自证）
    def fn_on(xx, sg):
        with hot_path_ctx(off=False):
            return model(xx, torch.tensor([sg], device=dev, dtype=dt), cap)

    t0 = time.perf_counter()
    with torch.no_grad():
        res2 = sp.sample(fn_on, x0.clone(), sigmas, "euler")
    out["hot_on_repeat_bitwise"] = bool(torch.equal(res2["x"], a["x0"]))
    out["hot_on_repeat_wall_seconds"] = round(time.perf_counter() - t0, 3)
    out["parity"] = parity(a["x0"], b["x0"])
    out["x0_top100_overlap"] = rank_overlap(a["x0"], b["x0"])
    for item in (a, b):
        item.pop("x0")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Z-Image DiT 热子核探针")
    ap.add_argument("--quants", default="int8", help="探针骨架装载档：int8 / fp8 / bf16")
    ap.add_argument("--batches", default="1,2")
    ap.add_argument("--heads", type=int, default=zk.ZIMAGE_HEADS)
    ap.add_argument("--head-dim", type=int, default=zk.ZIMAGE_HEAD_DIM)
    ap.add_argument("--x-tokens", type=int, default=3952)
    ap.add_argument("--cap-tokens", type=int, default=5)
    ap.add_argument("--joint-tokens", type=int, default=4864)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--skip-chain", action="store_true")
    ap.add_argument("--reference-json", default=str(ROOT / "reports" / "perf" / "zimage_ref_attention.json"),
                    help="参照侧产物（tools/reference/zimage_ref_attention.py 用整合包 python 跑的 JSON）")
    ap.add_argument("--no-reference", action="store_true", help="跳过参照口径腿")
    ap.add_argument("--out", default=str(ROOT / "reports" / "perf" / "zimage_kernel_probe.json"))
    args = ap.parse_args(argv)
    args.batches = [int(b) for b in str(args.batches).split(",") if b.strip()]

    if not torch.cuda.is_available():
        print("no CUDA")
        return 1
    dev, dt = torch.device("cuda"), torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)

    path = FILES[args.quants]
    ref_rows = [] if args.no_reference else leg_reference_sdpa(args)
    model, arch, stats = zdit.load_z_image_dit(path, device=dev, dtype=dt, quant=args.quants)
    pe = rope_table(1, pad32(args.cap_tokens), 52, 76, dev)
    print(f"[probe] quant={args.quants} layers={arch['layers']} pe={tuple(pe.shape)} "
          f"ck={'yes' if ck else 'no'} set_priority={HAS_SET_PRIORITY}", flush=True)
    print(f"[probe] 出厂热口径 = {json.dumps(zdit.hot_path_status(), ensure_ascii=False)}",
          flush=True)

    rows = leg_sdpa(args, dev, dt) + ref_rows
    rows += leg_qk_rope(args, model.layers[0].attention, pe, dev, dt)
    rows += leg_pre_norm(args, model, dev, dt)
    rows += leg_attention_block(args, model, pe, dev, dt)
    rows += leg_dit_forward(args, model, dev, dt)
    chain = None if args.skip_chain else leg_chain_pair(args, model, dev, dt)

    payload = {"meta": {"stamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                        "python": platform.python_version(), "torch": torch.__version__,
                        "device": torch.cuda.get_device_name(0),
                        "cudnn": torch.backends.cudnn.version(),
                        "comfy_kitchen": getattr(ck, "__version__", None) if ck else None,
                        "sdpa_set_priority": HAS_SET_PRIORITY,
                        "ref_priority": [b.name for b in REF_PRIORITY],
                        "small_input_bypass_elements": SMALL_INPUT_NELEMENT,
                        "quant": args.quants, "dit_path": path,
                        "layers": arch.get("layers"), "form": stats.get("form"),
                        "hot_path": dict(zdit.hot_path_status()),
                        "joint_tokens": args.joint_tokens, "x_tokens": args.x_tokens,
                        "cap_tokens": args.cap_tokens,
                        "probe_note": ("参照口径 = 本机 ComfyUI 出厂态：SDPA 优先级 comfy/ops.py:66-105、"
                                       "融合 rms_rope comfy/ldm/lumina/model.py:159-169、"
                                       "前处理 norm comfy/ops.py:237-260；数字只代表本机")},
               "legs": rows,
               "chain9": chain}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in rows:
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if chain:
        print(json.dumps(chain, ensure_ascii=False), flush=True)
    print(f"WROTE {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

