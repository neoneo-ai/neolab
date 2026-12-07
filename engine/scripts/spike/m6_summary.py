"""M6 验证收口：把 `M6_smoke_*` sidecar 汇成一张 G5 判定表（JSON + Markdown）。

用法：`python scripts/m6_summary.py [--dir=reports]`
判定口径 = 冒烟脚本的 `ok` 字典（逐位复现 / 逐位首步 / 非黑图 / 提示词差异 / 参考生效）。
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"


def main():
    d = REPORTS
    for a in sys.argv[1:]:
        if a.startswith("--dir="):
            d = Path(a.split("=", 1)[1])
    rows = []
    for p in sorted(d.glob("M6_smoke_*.json")):
        rep = json.loads(p.read_text(encoding="utf-8"))
        legs = rep.get("legs", [])
        if not legs:
            continue
        l0 = legs[0]
        rows.append({"report": p.name, "family": rep["family"], "size": "x".join(map(str, rep["size"])),
                     "steps": rep["steps"], "seed": rep["seed"], "cfg": rep["cfg"],
                     "refs": len(rep.get("refs", [])), "png": Path(l0["png"]).name,
                     "mean_step_s": l0["mean_step_seconds"], "condition_s": l0["condition_seconds"],
                     "peak_mib": l0["peak_bytes"] // 2**20,
                     "criteria": rep.get("ok", {}),
                     "prompt_delta": rep.get("prompt_pixel_delta"),
                     "ref_delta": rep.get("ref_vs_noref_pixel_delta"),
                     "stages": l0.get("stages", [])})
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": rows,
           "all_pass": all(all(r["criteria"].values()) for r in rows)}
    (d / "engine-core" / "validation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")
    lines = ["# M6 引擎验证判定表", "",
             "| 报告 | 家族 | 尺寸 | 步 | 参考 | s/步 | 条件 s | 峰值 MiB | 判定 | 出图 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ok = r["criteria"]
        mark = "PASS" if all(ok.values()) else "FAIL"
        bad = ",".join(k for k, v in ok.items() if not v)
        lines.append(f"| {r['report']} | {r['family']} | {r['size']} | {r['steps']} | {r['refs']} "
                     f"| {r['mean_step_s']} | {r['condition_s']} | {r['peak_mib']} "
                     f"| {mark}{'（' + bad + '）' if bad else ''} | {r['png']} |")
    lines += ["", f"**总判定：{'PASS' if out['all_pass'] else 'FAIL'}**（"
              f"{len(rows)} 条冒烟，逐位复现/逐位首步/非黑图/提示词差异/参考生效）", ""]
    (d / "engine-core" / "validation.md").write_text("\n".join(lines), encoding="utf-8")
    for r in rows:
        mark = "PASS" if all(r["criteria"].values()) else "FAIL"
        print(f"{r['report']:36s} {r['family']:7s} {r['size']:9s} steps={r['steps']:2d} "
              f"refs={r['refs']} {r['mean_step_s']:>6}s/step peak={r['peak_mib']}MiB {mark}")
    print(f"\n[OVERALL] {'PASS' if out['all_pass'] else 'FAIL'} "
          f"-> reports/engine-core/validation.json / .md")
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
