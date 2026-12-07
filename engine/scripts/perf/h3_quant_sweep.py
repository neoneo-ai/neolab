"""全量 int8 直挂等价扫描：引擎真实挂载形态（qkv 三分 / fc1 行交换）逐张量 native vs eager。

quant_group_probe 只测了整条 fused qkv 与 adaLN 两条；引擎实际挂的是 index_select
三分/行交换之后的 QT（N 维不同 -> comfy_kitchen 核选择可能不同）。本扫描对文件里
全部 int8 条目复刻 _inject_quant 的挂载形态，逐条比 native GEMM vs eager 反量化
matmul，排除「特定形状/特定分割的核 bug」。rel_l2 阈值 0.05 记 flagged。

用法：python scripts/perf/h3_quant_sweep.py [--dit=<path>] [--batch=2] [--limit=0]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.quant.dequant import dequant_int8_weight, iter_entries
from neolab.quant.mount import attach_qt, qt_from

DT = torch.bfloat16
FLAG = 0.05


def _qt(entry, idx):
    _, _, qdata, scale, convrot, group = entry
    return qt_from(qdata.index_select(0, idx), scale.index_select(0, idx), DT, convrot, group)


def _lin(cols, rows):
    lin = torch.nn.Linear(cols, rows, bias=False, device="cuda", dtype=DT)
    return lin


def probe_entry(entry, batch):
    _, key, qdata, scale, convrot, group = entry
    rows, cols = qdata.shape
    torch.manual_seed(0)
    x = (torch.randn(batch, cols) * 0.5).to(DT).cuda()
    w_ref = dequant_int8_weight(qdata, scale, convrot, group, DT, key).cuda()
    y_ref = x.float() @ w_ref.float().t()

    parts = []  # (name, qt_idx, ref_col_slice)
    if key.endswith(".attn.qkv_proj.weight"):
        third = rows // 3
        for i in range(3):
            parts.append((f"qkv{i}", torch.arange(i * third, (i + 1) * third),
                          slice(i * third, (i + 1) * third)))
    elif key.endswith(".mlp.fc1.weight"):
        half = rows // 2
        parts.append(("fc1sw", torch.cat([torch.arange(half, rows), torch.arange(0, half)]),
                      slice(None)))
    else:
        parts.append(("full", torch.arange(rows), slice(None)))

    worst = 0.0
    detail = []
    for name, idx, col in parts:
        lin = _lin(cols, idx.numel() if name != "fc1sw" else rows)
        attach_qt(lin, "weight", _qt(entry, idx).to("cuda"))
        y = lin(x).float()
        if name == "fc1sw":
            # eager 参照也要做同一行交换
            w_sw = w_ref[idx].float()
            y_ref_p = x.float() @ w_sw.t()
        else:
            y_ref_p = y_ref[:, col]
        rel = float((y - y_ref_p).norm() / y_ref_p.norm())
        detail.append({"part": name, "rel_l2": round(rel, 6)})
        worst = max(worst, rel)
        del lin
    del w_ref, y_ref, x
    return {"key": key, "shape": [rows, cols], "group": group,
            "worst_rel_l2": round(worst, 6), "parts": detail}


def main(argv=None):
    ap = argparse.ArgumentParser(description="int8 直挂全量等价扫描")
    ap.add_argument("--dit", default=r"F:\models\diffusion_models\MiniMaxH3\minimax_h3_fl2va_int8_convrot.safetensors")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    results, flagged, n = [], [], 0
    for entry in iter_entries(args.dit, DT):
        if entry[0] != "int8":
            continue
        r = probe_entry(entry, args.batch)
        n += 1
        results.append(r)
        if r["worst_rel_l2"] > FLAG:
            flagged.append(r)
        if n % 20 == 0:
            print(f"[sweep] {n} tensors, worst so far "
                  f"{max(x['worst_rel_l2'] for x in results):.4f}", flush=True)
        if args.limit and n >= args.limit:
            break
        torch.cuda.empty_cache()

    results.sort(key=lambda r: -r["worst_rel_l2"])
    summary = {"n": n, "flag_threshold": FLAG, "n_flagged": len(flagged),
               "worst10": results[:10], "flagged": flagged[:20]}
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    out = ROOT / "reports" / "perf" / "quant_sweep.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())