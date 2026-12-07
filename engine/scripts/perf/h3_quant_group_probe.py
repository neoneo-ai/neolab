"""int8 直挂 GEMM vs eager 反量化：按 convrot 组宽对比探针（H3 group=64 adaLN 疑案）。

背景：H3 int8 文件带 50 条 convrot_groupsize=64 的 blocks.*.adaln_proj.linear
（krea2 全文件 256）；提示词 A/B 显示 int8 直挂档换 prompt 出片几乎不动
（video_rows cos 0.962），bf16 反量化档正常（cos 0.128）。反量化桥本身无辜
（bf16 档就是同一发文件反量化后前向）。本探针对同一条 int8 码直接对比：
  native = QuantizedTensor 直挂 nn.Linear 前向（引擎 int8 档走的路）
  eager  = dequantize_int8_convrot_weight 反量化成 bf16 后 matmul（bf16 档走的路）
判 group=64 的核路径是否算对。rel_l2 应为个位数百分比（int8 激活量化固有噪声）；
若 64 组显著大于 256 组，即核路径 bug 实锤。

用法：python scripts/perf/h3_quant_group_probe.py [--dit=<path>] [--batch=8]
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

SUFFIXES = ("adaln_proj.linear.weight", "attn.qkv_proj.weight")


def collect(path):
    found = {}
    for entry in iter_entries(path, torch.bfloat16):
        kind, key = entry[0], entry[1]
        if kind != "int8" or not key.startswith("blocks.0."):
            continue
        for suf in SUFFIXES:
            if key.endswith(suf) and suf not in found:
                found[suf] = entry
        if len(found) == len(SUFFIXES):
            break
    return found


def probe(entry, batch):
    _, key, qdata, scale, convrot, group = entry
    cols = qdata.shape[1]
    torch.manual_seed(0)
    x = (torch.randn(batch, cols) * 0.5).to(torch.bfloat16).cuda()

    w_ref = dequant_int8_weight(qdata, scale, convrot, group, torch.bfloat16, key).cuda()
    y_ref = x.float() @ w_ref.float().t()

    lin = torch.nn.Linear(cols, qdata.shape[0], bias=False, device="cuda", dtype=torch.bfloat16)
    attach_qt(lin, "weight", qt_from(qdata, scale, torch.bfloat16, convrot, group).to("cuda"))
    y_nat = lin(x).float()

    d = y_nat - y_ref
    return {"key": key, "shape": list(qdata.shape), "scale_shape": list(scale.shape),
            "group": group,
            "rel_l2": round(float(d.norm() / y_ref.norm()), 6),
            "max_abs": round(float(d.abs().max()), 4),
            "ref_absmax": round(float(y_ref.abs().max()), 4)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="int8 直挂 GEMM vs eager 反量化 组宽对比")
    ap.add_argument("--dit", default=r"F:\models\diffusion_models\MiniMaxH3\minimax_h3_fl2va_int8_convrot.safetensors")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args(argv)
    found = collect(args.dit)
    if len(found) != len(SUFFIXES):
        print(json.dumps({"error": f"missing tensors, found {list(found)}"}))
        return 2
    report = {suf: probe(entry, args.batch) for suf, entry in sorted(found.items())}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    out = ROOT / "reports" / "perf" / "quant_group_probe.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())