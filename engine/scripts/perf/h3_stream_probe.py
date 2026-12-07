"""MiniMaxH3 DiT 流式搬运探针：把每步墙钟拆成「PCIe 权重搬运」与「GPU 计算」两段。

动机（`reports/engine/timings.jsonl` 实测）：320x320x22 / 4 步 / int8 的稳态步时 2.88 s，
而 31.67 GiB 的 int8 DiT 按本机 pageable H2D 12.41 GiB/s 算，光搬运就要 2.55 s —— 怀疑步时
几乎全是块级流式的上卡拷贝，计算近乎免费。本探针把这件事测实，并量三条改造路线的收益：

  pageable        现状：QT 权重留在 pageable 宿主内存，每块每步上卡、算完丢回
  pinned          同现状，但 QT 的 qdata/scale 预先页锁定（非阻塞上传吃带宽的前提）
  residentK       前 K 块常驻卡上（不搬回），其余照旧流式 —— ComfyUI 的「装得下就留」口径

只测搬运与计算的分配，不改数值路径：三条腿跑同一输入、同一前向式，产物逐位比对见 parity。

用法：
  python scripts/harness/gpu_window.py --perf --hold-down -- python scripts/perf/h3_stream_probe.py
  python scripts/perf/h3_stream_probe.py --video-tokens=4940 --resident=20 --reps=5
"""
import argparse
import contextlib
import json
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.parts.h3.dit import load_transformer, move_qt_weights
from neolab.quant.mount import resident_bytes

DIT_PATH = r"F:/models/diffusion_models/MiniMaxH3/minimax_h3_fl2va_int8_convrot.safetensors"
HIDDEN_SIZE = 5376
LAYERS = 50


def _pin_qt(qt):
    """把 QuantizedTensor 的底层 qdata 与 scale 页锁定（in-place 换掉引用，不改布局语义）。"""
    import dataclasses

    qd = qt._qdata
    if not qd.is_pinned():
        try:
            qt._qdata = qd.pin_memory()
        except (RuntimeError, NotImplementedError):
            return False
    sc = qt._params.scale
    if torch.is_tensor(sc) and sc.device.type == "cpu" and not sc.is_pinned():
        try:
            qt._params = dataclasses.replace(qt._params, scale=sc.pin_memory())
        except (RuntimeError, NotImplementedError, TypeError):
            pass
    return True


def attach_instrumented(model, device="cuda", buffer_device="cpu", resident_blocks=0):
    """与 `parts/h3/dit.py:attach_qt_streaming` 同构，但把搬运时间记进账。

    `resident_blocks` > 0 时，前 K 个块不注册回搬 hook（常驻卡上），其余照现状。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor

    blocks = list(model.transformer_blocks) + [model.token_refiner, model.norm_out]
    per_block = {}
    for block in blocks:
        per_block[id(block)] = [(m, m.__dict__["weight"]) for m in block.modules()
                                if isinstance(m.__dict__.get("weight"), QuantizedTensor)]
    ledger = {"transfer_s": 0.0, "transfer_calls": 0, "transfer_bytes": 0}

    def pre(mod, inputs):
        t0 = time.perf_counter()
        mod.to(device)
        for m, qt in per_block[id(mod)]:
            moved = qt.to(device)
            if moved is not qt:  # 同设备 = no-op，不计搬运量
                ledger["transfer_bytes"] += qt._qdata.numel() * qt._qdata.element_size()
            m.weight = moved
        torch.cuda.synchronize()
        ledger["transfer_s"] += time.perf_counter() - t0
        ledger["transfer_calls"] += 1

    def post(mod, inputs, output):
        mod.to(buffer_device)
        for m, qt in per_block[id(mod)]:
            m.weight = qt

    handles = []
    for i, block in enumerate(blocks):
        handles.append(block.register_forward_pre_hook(pre))
        if i < resident_blocks:
            continue  # 常驻腿：不回搬，下一步的 pre 是 no-op（权重已在卡上）
        handles.append(block.register_forward_hook(post))
    return handles, ledger


def build_inputs(video_tokens, cap_tokens, dev, dt):
    gen = torch.Generator(device=dev).manual_seed(42)
    hidden = torch.randn(1, video_tokens + cap_tokens, HIDDEN_SIZE,
                         generator=gen, device=dev, dtype=dt)
    seq = video_tokens + cap_tokens
    position_ids = torch.randint(0, 100, (seq, 3), device=dev, dtype=torch.long)
    timestep_indices = torch.zeros(seq, device=dev, dtype=torch.long)
    video_indices = torch.arange(video_tokens, device=dev, dtype=torch.long)
    return hidden, position_ids, timestep_indices, video_indices


def run_forward(model, hidden, position_ids, timestep_indices, video_indices, dt):
    timestep = torch.tensor([1.0], device=hidden.device, dtype=dt)
    temb = model.time_proj(timestep)
    temb = model.time_embedder(temb.to(model.time_embedder.linear_1.weight.dtype)).to(dt)
    rotary_emb = model.rope(position_ids)
    adaln = timestep_indices * 3
    x = hidden
    for block in model.transformer_blocks:
        x = block(x, temb, adaln, rotary_emb)
    x = model.norm_out(x, temb, timestep_indices)
    # proj_out / proj_in 在参照里 pinned 成 fp32（FP32_PINNED），激活要对齐参数 dtype
    head = model.proj_out
    x = x.to(next(head.parameters()).dtype)
    return head(x).index_select(1, video_indices)


def bench(model, inputs, warmup, reps):
    hidden, position_ids, timestep_indices, video_indices = inputs
    dt = torch.bfloat16
    with torch.no_grad():
        for _ in range(warmup):
            run_forward(model, hidden, position_ids, timestep_indices, video_indices, dt)
        torch.cuda.synchronize()
        walls, transfers = [], []
        for _ in range(reps):
            before = model._probe_ledger["transfer_s"]
            t0 = time.perf_counter()
            out = run_forward(model, hidden, position_ids, timestep_indices, video_indices, dt)
            torch.cuda.synchronize()
            walls.append(time.perf_counter() - t0)
            transfers.append(model._probe_ledger["transfer_s"] - before)
    return (statistics.median(walls), statistics.median(transfers), out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="MiniMaxH3 DiT 流式搬运探针")
    ap.add_argument("--video-tokens", type=int, default=4940)
    ap.add_argument("--cap-tokens", type=int, default=5)
    ap.add_argument("--resident", type=int, default=0,
                    help="常驻卡上的块数（0 = 全流式，现状）")
    ap.add_argument("--pin", action="store_true", help="QT 权重页锁定")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "reports" / "perf" / "h3_stream_probe.json"))
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("no CUDA")
        return 1
    dev, dt = torch.device("cuda"), torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)

    print(f"[probe] loading {Path(DIT_PATH).name} ...", flush=True)
    t0 = time.perf_counter()
    model, injected = load_transformer(DIT_PATH, device="cpu", dtype=dt, quant="int8",
                                       verify=False)
    load_s = time.perf_counter() - t0
    for name, child in list(model.named_children()):
        if name not in ("transformer_blocks", "token_refiner", "norm_out"):
            child.to(dev)
            move_qt_weights(child, dev)

    if args.pin:
        n_pinned = 0
        for m in model.modules():
            w = m.__dict__.get("weight")
            if w is not None and type(w).__name__ == "QuantizedTensor":
                n_pinned += int(_pin_qt(w))
        print(f"[probe] pinned {n_pinned} QT weights", flush=True)

    handles, ledger = attach_instrumented(model, device=dev, buffer_device="cpu",
                                          resident_blocks=args.resident)
    model._probe_ledger = ledger
    inputs = build_inputs(args.video_tokens, args.cap_tokens, dev, dt)

    wall, transfer, out = bench(model, inputs, args.warmup, args.reps)
    free, total = torch.cuda.mem_get_info()
    payload = {
        "meta": {
            "stamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "python": platform.python_version(), "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0),
            "dit_path": DIT_PATH, "layers": LAYERS, "injected": len(injected),
            "resident_bytes": resident_bytes(model),
            "video_tokens": args.video_tokens, "cap_tokens": args.cap_tokens,
            "pinned": bool(args.pin), "resident_blocks": args.resident,
            "load_seconds": round(load_s, 3),
            "gpu_free_mib": round(free / 2**20), "gpu_total_mib": round(total / 2**20),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
        },
        "leg": "dit_step_streaming",
        "wall_s": round(wall, 4),
        "transfer_s": round(transfer, 4),
        "compute_s": round(max(wall - transfer, 0.0), 4),
        "transfer_share": round(transfer / wall, 4) if wall else None,
        "transfer_gib_total": round(ledger["transfer_bytes"] / 2**30, 3),
        "forwards": args.warmup + args.reps,
        "transfer_gib_per_step": round(ledger["transfer_bytes"] / 2**30 / (args.warmup + args.reps), 3),
        "transfer_calls": ledger["transfer_calls"],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    for h in handles:
        h.remove()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())