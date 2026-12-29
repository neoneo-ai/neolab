"""MiniMaxH3 条件器装载档对拍：int8 码直挂 vs bf16 反量化。

动机（`reports/engine/timings.jsonl` + 本次探针）：bf16 档把 25.3 GiB 的 int8_convrot 检查点
在 CPU 上反量化成 ~48 GiB bf16 常驻，装载实测 172 s；int8 档保码直挂 + meta 骨架不实体化，
常驻应落到 ~24 GiB、装载应回到磁盘读主导。本探针把这两件事测实，并给出 embeds 的偏离账
（int8 GEMM vs bf16 GEMM 不是逐位同，要能量出差多少）。

用法：
  python scripts/harness/gpu_window.py --perf --hold-down -- python scripts/perf/h3_te_quant_probe.py
  python scripts/perf/h3_te_quant_probe.py --prompt="古装美女比心"
"""
import argparse
import gc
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

from neolab.core import registry
from neolab.parts.h3.te import load_tokenizer, te_meta
from neolab.parts.h3.visual import (attach_te_streaming, build_presentation,
                                    encode_presentation, load_te_full)
from neolab.quant.mount import resident_bytes

# Derived from the model root (portable default, no machine-local drive letter):
TE_PATH = str(registry.MODEL_ROOT / "text_encoders"
              / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
TEXT_TAG, VIDEO_TAG = 1, 0


def ram_gib():
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round(m.ullAvailPhys / 2**30, 2)


def run_leg(quant, prompt, device, dtype, reps=3):
    """装一档 TE、编码同一 prompt，返回（装载秒、常驻字节、embeds、峰值显存）。"""
    gc.collect()
    torch.cuda.empty_cache()
    ram_before = ram_gib()
    t0 = time.perf_counter()
    model, stats = load_te_full(TE_PATH, device="cpu", dtype=dtype, quant=quant)
    load_s = time.perf_counter() - t0
    resident = resident_bytes(model)
    attach_te_streaming(model, device=device, buffer_device="cpu")

    tokenizer = load_tokenizer()
    ids, _tags = build_presentation(tokenizer, prompt, [], 2, TEXT_TAG, VIDEO_TAG)
    layer = int(te_meta(TE_PATH)["num_hidden_layers"])
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(reps):
        hidden = encode_presentation(model, tokenizer, ids, None, None, layer, device, dtype)
    encode_s = (time.perf_counter() - t0) / reps
    emb = hidden.detach().float().cpu()
    peak_mib = round(torch.cuda.max_memory_allocated(device) / 2**20)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"quant": quant, "load_seconds": round(load_s, 3), "encode_seconds": round(encode_s, 4),
            "resident_gib": round(resident / 2**30, 2), "peak_allocated_mib": peak_mib,
            "ram_avail_before_gib": ram_before, "ram_avail_after_gib": ram_gib(),
            "int8_weights": stats["int8_weights"], "params": stats["params"],
            "embeds": emb, "tokens": len(ids)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="MiniMaxH3 TE 装载档对拍")
    ap.add_argument("--prompt", default="古装美女在烛光下比心，浅景深，电影感")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "reports" / "perf" / "h3_te_quant_probe.json"))
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("no CUDA")
        return 1
    device, dtype = torch.device("cuda"), torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)

    legs = []
    for quant in ("int8", "bf16"):
        print(f"[probe] loading TE quant={quant} ...", flush=True)
        legs.append(run_leg(quant, args.prompt, device, dtype, args.reps))
        leg = {k: v for k, v in legs[-1].items() if k != "embeds"}
        print(f"[probe] {json.dumps(leg, ensure_ascii=False)}", flush=True)

    a, b = legs[0]["embeds"], legs[1]["embeds"]
    d = (a - b).abs()
    cos = float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))
    parity = {"shape": list(a.shape), "cos": round(cos, 8),
              "maxabs": round(float(d.max()), 6), "meanabs": round(float(d.mean()), 8),
              "maxrel": round(float((d / b.abs().clamp_min(1e-6)).max()), 6),
              "rel_l2": round(float(d.norm() / b.norm()), 8)}
    print(f"[probe] parity(int8 vs bf16) = {json.dumps(parity, ensure_ascii=False)}", flush=True)

    payload = {"meta": {"stamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                        "python": platform.python_version(), "torch": torch.__version__,
                        "device": torch.cuda.get_device_name(0), "te_path": TE_PATH,
                        "prompt": args.prompt, "dtype": str(dtype)},
               "legs": [{k: v for k, v in leg.items() if k != "embeds"} for leg in legs],
               "parity": parity}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[probe] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())