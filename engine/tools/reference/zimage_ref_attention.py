"""参照侧腿（在整合包 ComfyUI 环境里跑，**不在引擎侧**）：注意力的参照出厂封装计时 + 逐位表。

引擎侧 `scripts/perf/zimage_kernel_probe.py` 的 `ref_priority` 腿复刻的是参照的**后端优先级口径**
（`comfy/ops.py:66-105`）。参照真正的出厂封装是 `comfy.ops.scaled_dot_product_attention`
（import 期被覆盖成优先级版 + 小输入旁路），它要 comfy 全家（`comfy.model_management` → `comfy_aimdo`），
引擎解释器没有，且 M2 红线（`tests/test_no_comfy_import.py`）禁止 `src/` 与 `scripts/` 引入 comfy
—— 正面对表因此落在这里，用整合包 python 跑，产物 JSON 由引擎探针读回（探针不碰 comfy）。

同种子同形状：seed = 20261204，构造与引擎探针一致（randn → bf16 → ×0.2），
两侧数字可直接对表：本文件的 `comfy_ops_attention` 毫秒 vs 引擎探针的 `ref_priority` 毫秒。

用法（整合包 python，干净卡 = `nvidia-smi` 基本空闲）：
  F:\\comfy\\Comfyui-WF-2026.8.8\\python\\python.exe tools\\reference\\zimage_ref_attention.py ^
      --tokens=4864 --heads=30 --head-dim=128 --out=reports\\perf\\zimage_ref_attention.json
"""
import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

COMFY = r"F:\comfy\Comfyui-WF-2026.8.8\ComfyUI"
sys.path.insert(0, COMFY)

import torch  # noqa: E402

SEED = 20261204


def bench(fn, *, warmup=2, reps=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(ts), 4)


def parity(a, b):
    af, bf = a.float(), b.float()
    ad = (af - bf).abs()
    return {
        "maxabs": round(ad.max().item(), 6),
        "meanabs": round(ad.mean().item(), 8),
        "maxrel": round((ad / bf.abs().clamp_min(1e-6)).max().item(), 6),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=4864)
    ap.add_argument("--heads", type=int, default=30)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="reports/perf/zimage_ref_attention.json")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("参照腿必须 CUDA + 干净卡")
    # 参照出厂封装 = comfy/ops.py:83-105 在 import 期覆盖的同名函数（优先级队列 + 小输入旁路）
    from comfy.ops import scaled_dot_product_attention as ref_sdpa
    import comfy.ops as ref_mod

    dev, dt = torch.device("cuda"), torch.bfloat16
    torch.manual_seed(SEED)
    b, s, h, d = args.batch, args.tokens, args.heads, args.head_dim
    q = (torch.randn(b, h, s, d, device=dev) * 0.2).to(dt)
    k = (torch.randn(b, h, s, d, device=dev) * 0.2).to(dt)
    v = (torch.randn(b, h, s, d, device=dev) * 0.2).to(dt)

    ref = ref_sdpa(q, k, v)
    legs = []

    def add(name, fn, base=None, note=""):
        try:
            out = fn()
            row = {"variant": name, "ms": bench(fn, reps=args.reps)}
            if base is not None:
                row["parity_vs_ref"] = parity(out, base)
                row["bitwise_same_ref"] = bool(torch.equal(out, base))
            if note:
                row["note"] = note
            legs.append(row)
        except Exception as exc:  # 腿级隔离
            legs.append({"variant": name, "error": f"{type(exc).__name__}: {str(exc)[:160]}"})

    add("comfy_ops_sdpa", lambda: ref_sdpa(q, k, v), None,
        "参照出厂封装本体（本文件的基准）")
    add("torch_plain_sdpa", lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v), ref,
        "引擎改前口径（torch 出厂优先级，不含 cuDNN）")
    from torch.nn.attention import SDPBackend, sdpa_kernel

    priority = [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

    def prio_call():
        # 与参照调用点同形（ops.py:92）：位置参数 + set_priority=True
        with sdpa_kernel(priority, set_priority=True):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    add("engine_ref_priority_leg", prio_call, ref,
        "引擎探针 ref_priority 腿/引擎 _sdpa 的口径（同一只队列，逐位应同）")

    ref_priority_names = [b.name for b in getattr(ref_mod, "SDPA_BACKEND_PRIORITY", [])]

    doc = {
        "meta": {
            "stamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0),
            "cudnn": torch.backends.cudnn.version(),
            "comfy_root": COMFY,
            "ref_entry": "comfy.ops.scaled_dot_product_attention（ops.py:83-105 覆盖体）",
            "ref_priority": ref_priority_names,
            "ref_small_bypass_elements": 1024 * 128,
            "shape": [b, h, s, d],
            "dtype": str(dt),
            "seed": SEED,
            "note": "参照侧腿：在整合包 ComfyUI 环境里跑；与引擎探针同种子同形状，可直接对表",
        },
        "legs": legs,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    for row in legs:
        print(json.dumps(row, ensure_ascii=False))
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
