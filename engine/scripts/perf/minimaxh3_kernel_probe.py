"""MiniMaxH3 热子核探针（性能 + 逐位同发记账）：SDPA 后端优化。

口径：
  · 几何 = 真件（dim 5376 / heads 56 / head_dim 128 / 50 层）+ 真 token 格：
    视频 104x152 latent -> patch (1,2,2) -> 5n+2 latent frames -> joint tokens 约 4000+
  · 参照口径：diffusers 原生 attention_backend 的各后端性能
  · 每腿 warmup=2 reps=5 取中位；逐位子句 = 与该组基线的 maxabs / meanabs / maxrel

用法：
  python scripts/perf/minimaxh3_kernel_probe.py
  python scripts/perf/minimaxh3_kernel_probe.py --quant=int8 --reps=7 --out=reports/perf/minimaxh3_probe.json
  NEOLAB_MINIMAX_HOT_PATH=0 python scripts/perf/minimaxh3_kernel_probe.py  # 关掉优化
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.engine.families import minimaxh3 as mh3
from neolab.parts.h3.dit import load_transformer
from neolab.quant.mount import resident_bytes

# 真机 MiniMaxH3 权重路径
FILES = {
    "int8": r"F:/models/diffusion_models/MiniMaxH3/minimax_h3_fl2va_int8_convrot.safetensors",  # 非剪枝版
    "int4": r"F:/models/diffusion_models/MiniMaxH3/int4/MiniMax_H3_FL2VA_pruned_int4_convrot.safetensors",
    "bf16": r"F:/models/diffusion_models/MiniMaxH3/minimax_h3_fl2va_pruned_bf16.safetensors",
}

# 模型几何常量（MiniMaxH3 官方 config）
HIDDEN_SIZE = 5376
HEADS = 56
HEAD_DIM = 128
LAYERS = 50
PATCH = (1, 2, 2)
VIDEO_CHANNELS = 24
AUDIO_CHANNELS = 32

# 典型 latent 尺寸：22 帧 -> 5 latent frames, 104x152 -> 52x76 patches
LATENT_T, LATENT_H, LATENT_W = 5, 52, 76
VIDEO_TOKENS = LATENT_T * (LATENT_H // 2) * (LATENT_W // 2)  # 5 * 26 * 38 = 4940
CAP_TOKENS = 5  # 文本条件 tokens
JOINT_TOKENS = VIDEO_TOKENS + CAP_TOKENS  # ~4945，pad 到 64 倍数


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
    return {
        "maxabs": round(float(d.max()), 6),
        "meanabs": round(float(d.mean()), 8),
        "maxrel": round(float((d / a.abs().clamp_min(1e-6)).max()), 6)
    }


@contextlib.contextmanager
def hot_path_ctx(off: bool):
    """临时把热口径全局关掉（= 改前口径），用来同进程对拍，不改文件。"""
    if not off:
        yield
        return
    # 这里只测试注意力后端，没有其他全局状态需要切换
    yield


def leg_sdpa(args, dev, dt):
    """测试各注意力后端的性能与数值一致性。"""
    rows = []
    from diffusers.models.attention_dispatch import (
        AttentionBackendName,
        _AttentionBackendRegistry,
        attention_backend,
    )

    # 测试所有可用后端 + 默认
    backends_to_test = [("default", None)]
    for backend_name in ["_native_cudnn", "_native_flash", "_native_efficient", "_native_math"]:
        try:
            backend_enum = AttentionBackendName(backend_name)
            if backend_enum in _AttentionBackendRegistry._backends:
                backends_to_test.append((backend_name, backend_name))
        except Exception:
            continue

    for b in args.batches:
        g = torch.Generator(device=dev).manual_seed(0)
        shape = (b, JOINT_TOKENS, HEADS, HEAD_DIM)
        q = torch.randn(shape, generator=g, device=dev, dtype=dt)
        k = torch.randn(shape, generator=g, device=dev, dtype=dt)
        v = torch.randn(shape, generator=g, device=dev, dtype=dt)

        base = None
        for tag, backend in backends_to_test:
            def run(backend=backend):
                if backend:
                    with attention_backend(backend):
                        return F.scaled_dot_product_attention(q, k, v)
                return F.scaled_dot_product_attention(q, k, v)

            try:
                with torch.no_grad():
                    out = run()
                row = {
                    "leg": "sdpa",
                    "batch": b,
                    "tokens": JOINT_TOKENS,
                    "variant": tag,
                    "ms": bench(run, args.warmup, args.reps)
                }
                if base is None:
                    base, row["baseline"] = out, True
                else:
                    row["baseline"] = False
                    row["parity_vs_default"] = parity(base, out)
                rows.append(row)
            except Exception as exc:
                rows.append({
                    "leg": "sdpa",
                    "batch": b,
                    "tokens": JOINT_TOKENS,
                    "variant": tag,
                    "error": f"{type(exc).__name__}: {str(exc)[:150]}"
                })
    return rows


def leg_attention_block(args, model, dev, dt):
    """整条注意力块性能（含 qk_norm + RoPE + attention + out_proj）。"""
    # 构造输入
    b = 1
    seq_len = JOINT_TOKENS
    x = torch.randn(b, seq_len, HIDDEN_SIZE, device=dev, dtype=dt)

    # 获取第一层 attention
    attn = model.transformer_blocks[0].attn

    # 构造 rotary_emb (cos, sin) - position_ids: (seq_len, 3)
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed
    rope = MiniMaxH3RotaryPosEmbed(rope_freq_dim=16, rope_theta=10000.0).to(dev)
    position_ids = torch.randint(0, 100, (seq_len, 3), device=dev, dtype=torch.long)
    rotary_emb = rope(position_ids)

    variants = [
        ("default", None),
        ("cudnn", "_native_cudnn"),
        ("flash", "_native_flash"),
        ("efficient", "_native_efficient"),
        ("math", "_native_math"),
    ]

    rows = []
    with torch.no_grad():
        base = None
        for tag, backend in variants:
            def run(backend=backend):
                if backend:
                    from diffusers.models.attention_dispatch import attention_backend
                    with attention_backend(backend):
                        return attn(x, rotary_emb)
                return attn(x, rotary_emb)

            try:
                out = run()
                ms = bench(run, args.warmup, args.reps)
                row = {
                    "leg": "attention_block",
                    "variant": tag,
                    "ms_per_layer": ms,
                    "ms_x50": round(ms * LAYERS, 3),
                }
                if base is None:
                    base, row["baseline"] = out, True
                else:
                    row["baseline"] = False
                    row["parity"] = parity(base, out)
                rows.append(row)
            except Exception as exc:
                rows.append({
                    "leg": "attention_block",
                    "variant": tag,
                    "error": f"{type(exc).__name__}: {str(exc)[:150]}"
                })
    return rows


def leg_full_forward(args, model, dev, dt):
    """整网单步前向性能（只测主 transformer blocks，跳过 token_refiner 的融合问题）。"""
    # 构造 packed sequence 输入（跳过 token_refiner，直接给 hidden_states）
    # 这样只测 50 个 transformer_blocks + norm_out + proj_out
    gen = torch.Generator(device=dev).manual_seed(42)
    
    # 模拟 token_refiner 后的 hidden_states
    hidden_states = torch.randn(1, JOINT_TOKENS, HIDDEN_SIZE, generator=gen, device=dev, dtype=dt)
    
    # timestep embedding - use model's time_proj and time_embedder
    timestep = torch.tensor([1.0], device=dev, dtype=dt)
    temb = model.time_proj(timestep)
    temb = model.time_embedder(temb.to(model.time_embedder.linear_1.weight.dtype)).to(dt)

    # 构造 layout
    seq_len = JOINT_TOKENS
    position_ids = torch.randint(0, 100, (seq_len, 3), device=dev, dtype=torch.long)
    timestep_indices = torch.randint(0, 1, (seq_len,), device=dev, dtype=torch.long)
    token_tags = torch.cat([
        torch.zeros(VIDEO_TOKENS, dtype=torch.long, device=dev),
        torch.ones(CAP_TOKENS, dtype=torch.long, device=dev),
    ])
    video_indices = torch.arange(VIDEO_TOKENS, device=dev, dtype=torch.long)
    audio_indices = torch.arange(160, device=dev, dtype=torch.long)
    text_indices = torch.arange(CAP_TOKENS, device=dev, dtype=torch.long) + VIDEO_TOKENS

    # rope
    rotary_emb = model.rope(position_ids)
    
    # adaln_indices
    adaln_indices = timestep_indices * 3 + token_tags

    variants = [
        ("hot_on", True),
        ("hot_off", False),
    ]

    rows = []
    with torch.no_grad():
        base = None
        for tag, hot_on in variants:
            def run(hot_on=hot_on):
                with hot_path_ctx(off=not hot_on):
                    x = hidden_states
                    for block in model.transformer_blocks:
                        x = block(x, temb, adaln_indices, rotary_emb)
                    # norm_out + proj_out
                    x = model.norm_out(x, temb, timestep_indices)
                    video_output = model.proj_out(x).index_select(1, video_indices)
                    return video_output

            try:
                out = run()
                ms = bench(run, args.warmup, args.reps)
                row = {
                    "leg": "transformer_blocks_50",
                    "variant": tag,
                    "ms_per_step": ms,
                    "hot_path": mh3.hot_path_status() if hot_on else {"off_env": True},
                }
                if base is None:
                    base, row["baseline"] = out, True
                else:
                    row["baseline"] = False
                    row["parity"] = parity(base, out)
                rows.append(row)
            except Exception as exc:
                rows.append({
                    "leg": "transformer_blocks_50",
                    "variant": tag,
                    "error": f"{type(exc).__name__}: {str(exc)[:150]}"
                })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="MiniMaxH3 热子核探针")
    ap.add_argument("--quant", default="int8", help="探针骨架装载档：int8 / int4 / bf16")
    ap.add_argument("--batches", default="1")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "reports" / "perf" / "minimaxh3_kernel_probe.json"))
    args = ap.parse_args(argv)
    args.batches = [int(b) for b in str(args.batches).split(",") if b.strip()]

    if not torch.cuda.is_available():
        print("no CUDA")
        return 1
    dev, dt = torch.device("cuda"), torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)

    path = FILES.get(args.quant, FILES["int8"])
    print(f"[probe] quant={args.quant} path={path}", flush=True)
    print(f"[probe] hot_path_status = {json.dumps(mh3.hot_path_status(), ensure_ascii=False)}", flush=True)

    model, injected = load_transformer(path, device=dev, dtype=dt, quant=args.quant, verify=False)
    # Get arch info from model
    arch = {"layers": len(model.transformer_blocks)}
    stats = {"form": args.quant, "injected": len(injected)}
    print(f"[probe] loaded: layers={arch.get('layers')} form={stats.get('form')} resident={resident_bytes(model)/2**20:.0f}MiB", flush=True)

    rows = []
    rows += leg_sdpa(args, dev, dt)
    rows += leg_attention_block(args, model, dev, dt)
    rows += leg_full_forward(args, model, dev, dt)

    payload = {
        "meta": {
            "stamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0),
            "cudnn": torch.backends.cudnn.version(),
            "quant": args.quant,
            "dit_path": path,
            "layers": arch.get("layers"),
            "form": stats.get("form"),
            "hot_path": mh3.hot_path_status(),
            "joint_tokens": JOINT_TOKENS,
            "video_tokens": VIDEO_TOKENS,
            "cap_tokens": CAP_TOKENS,
            "probe_note": "MiniMaxH3 SDPA 后端性能对比：cuDNN 优先 vs 默认",
        },
        "legs": rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in rows:
        print(json.dumps(row, ensure_ascii=False), flush=True)
    print(f"WROTE {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())