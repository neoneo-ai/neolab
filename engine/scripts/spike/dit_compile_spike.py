"""Spike（一次性驱动，归档不进门禁）：resident krea2 DiT 前向能不能吃 basalt 式「图捕获重放 / 融合核」。

问题来源：basalt（LLM Blackwell 引擎）的快有一半来自「图捕获重放 + 手动融合核」
（docs/architecture/batching.md 的 captured-graph replay、src/kernels/cuda/dense_ops.cu 的 fused norm）。
neolab 出图是 eager Python + 逐步逐核 launch。本 spike 量四件事（每腿跑完即落盘，防慢腿丢前果）：

  1. eager 基线：resident int8 krea2 DiT 前向逐步墙钟（cuda-sync）+ pe_embedder（RoPE 频率表）
     每步重算单测——它只依赖形状、每请求恒定，却在 forward 里每步重算（dit.py:97 还在 CPU 跑 fp64）。
  2. rope_hoist：pe_embedder 换形状缓存（freqs 恒定），eager 提速多少。不用 compile 的便宜收益，
     也是任何 CUDA graph 捕获的前置（CPU 搬移进不了图）。
  3. manual_cudagraph（basalt 杠杆本体）：把 rope-hoist 后的 eager 前向手动捕获成 CUDA graph，
     逐步重放（新 sigma 拷进静态缓冲）。不经 inductor、不要 cl。量：量化前向是否 capture-safe、
     重放每步省多少、输出与 eager 是否一致。
  4. compile_default（inductor 融合）：bootstrap MSVC 后量图断裂数 + 融合提速 + 一致性。
     预期：QuantizedTensor.__torch_dispatch__ 的 224 个量化 linear 是图断裂点（comfy_kitchen 无
     fake-tensor 注册、QT 未实现 _stable_hash_for_caching），融合收益被吃光。

口径：合成形状正确的输入（不装 TE/VAE，隔离 DiT 前向）；各腿喂同一批输入比输出。bf16 下融合可能改
reduction 次序 -> 逐位未必同，故同时报 torch.equal 与 max/rel 误差。

用法（必须在干净卡上测，显存窗口纪律）：
  ..\\.venv\\Scripts\\python.exe scripts\\harness\\gpu_window.py --perf -- `
    "D:\\Work\\projects\\neolab\\.venv\\Scripts\\python.exe" scripts\\spike\\dit_compile_spike.py `
    --size=512 --steps=8 --quant=int8
干跑（不碰 GPU，只验 header/形状/计划）：
  ..\\.venv\\Scripts\\python.exe scripts\\spike\\dit_compile_spike.py --dry-run
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.parts.krea2.dit import (KREA2_DIT_FILES, krea2_cfg, krea2_header_shapes,
                                    load_krea2_dit, simple_sigmas)  # noqa: E402

DTYPES = {"int8": ("int8", False, False), "fp8": ("fp8", True, False),
          "nvfp4": ("nvfp4", False, True)}


def log(msg):
    print(msg, flush=True)


def bootstrap_msvc():
    """inductor 编生成的 C++ wrapper 要 host 编译器（Windows=cl/MSVC）。venv 的 PATH 没有 cl；
    找 VS BuildTools 的 vcvarsall，跑 `call vcvarsall x64 && set`（shell=True，路径带空格）把
    INCLUDE/LIB/PATH 灌进本进程 os.environ——inductor 之后 fork 的 cl 子进程继承。找不到就原样报。"""
    if shutil.which("cl"):
        return "cl already on PATH"
    patterns = [
        r"C:\Program Files (x86)\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvarsall.bat",
        r"C:\Program Files\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvarsall.bat",
        r"D:\Program Files (x86)\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvarsall.bat",
        r"D:\Program Files\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvarsall.bat",
    ]
    cands = []
    for p in patterns:
        cands.extend(glob.glob(p))
    if not cands:
        return "vcvarsall not found (compile leg will fail with cl-not-found)"
    cands.sort(key=lambda s: ("2022" not in s, s))
    vc = cands[0]
    try:
        out = subprocess.run(f'call "{vc}" x64 && set', shell=True,
                             capture_output=True, text=True, timeout=180).stdout
    except Exception as e:  # noqa: BLE001
        return f"vcvars run failed: {type(e).__name__}: {e}"
    n = 0
    for line in out.splitlines():
        if "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip()
        if not k or not k.replace("_", "").isalnum():
            continue
        os.environ[k] = v
        n += 1
    found = shutil.which("cl")
    return f"vcvars={Path(vc).parts[-3]} applied={n} cl={'yes' if found else 'NOT FOUND'}"


def build_inputs(cfg, size, steps, seq, device, dtype):
    down = 8
    lh = lw = size // down
    channels = cfg["channels"]
    txtdim, txtlayers = cfg["txtdim"], cfg["txtlayers"]
    g = torch.Generator(device="cpu").manual_seed(1234)
    x = torch.randn(1, channels, lh, lw, generator=g).to(device=device, dtype=dtype)
    context = torch.randn(1, seq, txtlayers * txtdim, generator=g).to(device=device, dtype=dtype)
    sigmas = simple_sigmas(steps, 1.0)
    ts = [torch.full((1,), float(s), device=device, dtype=dtype) for s in sigmas[:-1]]
    return x, context, ts


class RopeHoist:
    """把 pe_embedder 的每步重算换成形状缓存（freqs 只依赖 ids 形状，每请求恒定）。
    进入即 patch、退出还原；缓存张量在首次调用时算（之后零计算、零 CPU 搬移）。"""

    def __init__(self, dit):
        self.dit = dit
        self.pe = dit.pe_embedder
        self.orig = self.pe.forward
        self.cache = {}

    def _cached(self, ids):
        key = tuple(ids.shape)
        if key not in self.cache:
            self.cache[key] = self.orig(ids)
        return self.cache[key]

    def __enter__(self):
        self.pe.forward = self._cached
        return self.dit

    def __exit__(self, *a):
        self.pe.forward = self.orig
        self.cache.clear()


def rope_cost(dit, x, context, device, reps=20):
    img, imgpos, _h, _w = dit.process_img(x)
    txtpos = torch.zeros(1, context.shape[1], 3, device=device, dtype=torch.float32)
    ids = torch.cat((txtpos, imgpos), dim=1)
    with torch.no_grad():
        dit.pe_embedder(ids)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            dit.pe_embedder(ids)
        torch.cuda.synchronize()
    return round((time.perf_counter() - t0) / reps * 1000, 3)


def time_leg(fn, inputs, n_warmup=3):
    with torch.no_grad():
        for i in range(n_warmup):
            x, t, ctx = inputs[i % len(inputs)]
            fn(x, t, ctx)
        torch.cuda.synchronize()
        times, out = [], None
        for x, t, ctx in inputs:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn(x, t, ctx)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    return times, out


def compare(a, b):
    af, bf = a.detach().float(), b.detach().float()
    bitwise = bool(torch.equal(a, b))
    max_abs = float((af - bf).abs().max())
    denom = float(af.abs().max()) or 1.0
    return {"bitwise": bitwise, "max_abs": round(max_abs, 6), "rel": round(max_abs / denom, 6)}


def dynamo_snapshot():
    try:
        from torch._dynamo.utils import counters
        snap = {}
        for k in ("graph_break", "graphs", "oks", "unique_graphs", "frame_count"):
            v = counters.get(k)
            if isinstance(v, dict):
                snap[k] = {kk: int(vv) for kk, vv in v.items() if isinstance(vv, int)}
            elif isinstance(v, int):
                snap[k] = int(v)
        return snap or None
    except Exception:  # noqa: BLE001
        return None


def reset_dynamo():
    try:
        import torch._dynamo
        torch._dynamo.reset()
    except Exception:  # noqa: BLE001
        pass
    try:
        from torch._dynamo.utils import counters
        counters.clear()
    except Exception:  # noqa: BLE001
        pass


def manual_cudagraph_leg(dit, inputs, x, context, ts, ref_out):
    """basalt 杠杆本体：rope-hoist 后的 eager 前向手动捕获成 CUDA graph，逐步重放。
    不经 inductor、不要 cl。返回 (leg_dict)。capture-safe 与否、重放提速、输出一致性都在这量。"""
    leg = {"mode": "manual_cudagraph", "rope_hoisted": True}
    try:
        with RopeHoist(dit):
            static_x, static_t, static_ctx = x.clone(), ts[0].clone(), context.clone()

            def fwd():
                return dit(static_x, static_t, static_ctx, ref_latents=[], ref_method=None)

            # 侧流热身（填 rope 缓存 + 预热量化核）
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):
                    fwd()
            torch.cuda.current_stream().wait_stream(s)
            with torch.no_grad():
                fwd()
            torch.cuda.synchronize()
            # 捕获
            t_cap = time.perf_counter()
            g = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(g):
                static_out = fwd()
            leg["capture_seconds"] = round(time.perf_counter() - t_cap, 3)
            # 重放计时：每步把新 sigma 拷进静态缓冲再 replay
            times = []
            with torch.no_grad():
                for i in range(3):
                    static_t.copy_(ts[i % len(ts)]); g.replay()
                torch.cuda.synchronize()
                for t in ts:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    static_t.copy_(t)
                    g.replay()
                    torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000)
            # 一致性：重放末步 vs eager 末步
            static_t.copy_(ts[-1]); g.replay(); torch.cuda.synchronize()
            leg.update({"step_ms": [round(t, 2) for t in times],
                        "mean_step_ms": round(sum(times) / len(times), 2),
                        "correctness": compare(ref_out, static_out), "error": None})
    except Exception as e:  # noqa: BLE001
        leg["error"] = f"{type(e).__name__}: {e}"
    return leg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--quant", default="int8", choices=list(DTYPES))
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--reps", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    quant, keep_fp8, keep_nvfp4 = DTYPES[args.quant]
    dit_path = KREA2_DIT_FILES[quant]
    log(f"[spike] quant={args.quant} file={dit_path} exists={Path(dit_path).is_file()}")
    if not Path(dit_path).is_file():
        raise SystemExit(f"DiT file missing: {dit_path}")

    shapes = krea2_header_shapes(dit_path)
    cfg = krea2_cfg(shapes)
    lh = lw = args.size // 8
    log(f"[spike] cfg: layers={cfg['layers']} features={cfg['features']} heads={cfg['heads']} "
        f"kvheads={cfg['kvheads']} txtdim={cfg['txtdim']} txtlayers={cfg['txtlayers']}")
    log(f"[spike] inputs: latent [1,{cfg['channels']},{lh},{lh}] tokens={(lh//2)*(lh//2)} "
        f"context [1,{args.seq},{cfg['txtlayers']*cfg['txtdim']}] steps={args.steps}")
    if args.dry_run:
        log("[spike] DRY RUN -> no GPU. legs: eager / rope_hoist / manual_cudagraph / compile_default.")
        return 0

    if not torch.cuda.is_available():
        raise SystemExit("need CUDA (clean card via gpu_window --perf)")
    device, dtype = "cuda", torch.bfloat16
    free_mib = torch.cuda.mem_get_info()[0] // 2**20
    log(f"[spike] vram_free={free_mib}MiB")
    log(f"[spike] msvc bootstrap: {bootstrap_msvc()}")

    out_path = Path(args.out) if args.out else ROOT / "reports" / f"dit_compile_spike_{args.quant}_{args.size}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    dit, _c2, stats = load_krea2_dit(dit_path, device=device, dtype=dtype,
                                     keep_fp8=keep_fp8, keep_nvfp4=keep_nvfp4)
    load_s = round(time.perf_counter() - t_load, 2)
    log(f"[spike] DiT load {load_s}s resident={stats['resident_bytes']/2**30:.2f}GiB "
        f"quantized={stats['quantized']} plain={stats['plain']}")

    x, context, ts = build_inputs(cfg, args.size, args.steps, args.seq, device, dtype)
    inputs = [(x, t, context) for t in ts]
    if args.reps:
        inputs = inputs[:args.reps]

    def eager(x_, t_, ctx_):
        return dit(x_, t_, ctx_, ref_latents=[], ref_method=None)

    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "quant": args.quant, "size": args.size,
           "steps": args.steps, "seq": args.seq, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0), "cap": list(torch.cuda.get_device_capability(0)),
           "vram_free_mib_at_start": free_mib, "dit_load_seconds": load_s,
           "dit_resident_gib": round(stats["resident_bytes"] / 2**30, 2),
           "dit_quantized_layers": stats["quantized"], "dit_plain_layers": stats["plain"],
           "shape": {"latent": [1, cfg["channels"], lh, lh],
                     "context": [1, args.seq, cfg["txtlayers"] * cfg["txtdim"]],
                     "tokens": (lh // 2) * (lh // 2)}, "legs": {}, "summary": {}}

    def save():
        out_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # 腿 1：eager
    reset_dynamo()
    rope_ms = rope_cost(dit, x, context, device)
    eager_times, eager_out = time_leg(eager, inputs)
    eager_mean = round(sum(eager_times) / len(eager_times), 2)
    rep["legs"]["eager"] = {"step_ms": [round(t, 2) for t in eager_times], "mean_step_ms": eager_mean,
                            "rope_pe_embedder_ms_per_step": rope_ms,
                            "rope_share_pct": round(rope_ms / eager_mean * 100, 2)}
    log(f"[eager] mean={eager_mean}ms/step rope={rope_ms}ms ({rep['legs']['eager']['rope_share_pct']}%)")
    save()

    # 腿 2：rope hoist
    with RopeHoist(dit):
        hoist_times, hoist_out = time_leg(eager, inputs)
    hoist_mean = round(sum(hoist_times) / len(hoist_times), 2)
    rep["legs"]["rope_hoist"] = {"step_ms": [round(t, 2) for t in hoist_times], "mean_step_ms": hoist_mean,
                                 "speedup_vs_eager": round(eager_mean / hoist_mean, 3),
                                 "correctness": compare(eager_out, hoist_out)}
    log(f"[rope_hoist] mean={hoist_mean}ms speedup={rep['legs']['rope_hoist']['speedup_vs_eager']}x "
        f"correctness={rep['legs']['rope_hoist']['correctness']}")
    save()

    # 腿 3：manual CUDA graph（basalt 杠杆本体，rope-hoist 前向）
    cg = manual_cudagraph_leg(dit, inputs, x, context, ts, eager_out)
    rep["legs"]["manual_cudagraph"] = cg
    if cg.get("error") is None:
        cg["speedup_vs_eager"] = round(eager_mean / cg["mean_step_ms"], 3)
        log(f"[manual_cudagraph] mean={cg['mean_step_ms']}ms speedup={cg['speedup_vs_eager']}x "
            f"capture={cg.get('capture_seconds')}s correctness={cg['correctness']}")
    else:
        log(f"[manual_cudagraph] FAILED {cg['error']}")
    save()

    # 腿 4：inductor 融合（cl 已 bootstrap）
    reset_dynamo()
    leg4 = {"mode": "default", "fullgraph": False}
    try:
        compiled = torch.compile(dit, dynamic=False)
        t_c = time.perf_counter()
        with torch.no_grad():
            compiled(x, ts[0], context, ref_latents=[], ref_method=None)
        leg4["compile_seconds"] = round(time.perf_counter() - t_c, 2)

        def comp_fn(x_, t_, ctx_):
            return compiled(x_, t_, ctx_, ref_latents=[], ref_method=None)

        comp_times, comp_out = time_leg(comp_fn, inputs)
        comp_mean = round(sum(comp_times) / len(comp_times), 2)
        leg4.update({"step_ms": [round(t, 2) for t in comp_times], "mean_step_ms": comp_mean,
                     "speedup_vs_eager": round(eager_mean / comp_mean, 3),
                     "correctness": compare(eager_out, comp_out),
                     "dynamo": dynamo_snapshot(), "error": None})
    except Exception as e:  # noqa: BLE001
        leg4["error"] = f"{type(e).__name__}: {e}".splitlines()[0]
        log(f"[compile-default] FAILED {leg4['error']}")
    rep["legs"]["compile_default"] = leg4
    if leg4.get("error") is None:
        log(f"[compile-default] mean={leg4['mean_step_ms']}ms speedup={leg4['speedup_vs_eager']}x "
            f"compile={leg4.get('compile_seconds')}s correctness={leg4['correctness']} "
            f"graph_break={ (leg4.get('dynamo') or {}).get('graph_break') }")
    save()
    reset_dynamo()

    # 汇总
    rep["summary"] = {
        "eager_mean_step_ms": eager_mean,
        "rope_pe_embedder_ms": rope_ms,
        "rope_hoist": {"mean_step_ms": hoist_mean, "speedup": rep["legs"]["rope_hoist"]["speedup_vs_eager"],
                       "bitwise": rep["legs"]["rope_hoist"]["correctness"]["bitwise"]},
        "manual_cudagraph": (("error: " + cg["error"]) if cg.get("error") else
                             {"mean_step_ms": cg["mean_step_ms"], "speedup": cg.get("speedup_vs_eager"),
                              "bitwise": cg["correctness"]["bitwise"], "max_abs": cg["correctness"]["max_abs"]}),
        "compile_default": (("error: " + leg4["error"]) if leg4.get("error") else
                            {"mean_step_ms": leg4["mean_step_ms"], "speedup": leg4["speedup_vs_eager"],
                             "bitwise": leg4["correctness"]["bitwise"],
                             "graph_break": (leg4.get("dynamo") or {}).get("graph_break")}),
    }
    log("\n[summary] " + json.dumps(rep["summary"], ensure_ascii=False))
    save()
    log(f"[spike] report -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())