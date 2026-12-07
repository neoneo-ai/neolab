"""M7 验证收口：把 `M7_g5_*` 冒烟报告汇成一张 G5 判定表（JSON + Markdown）。

用法：`python scripts/m7_summary.py [--dir=reports]`
判定口径 = 冒烟脚本的 `ok` 字典（非平坦/非静止/非静音、换 prompt 画面变、逐位复现、
首步逐位、锚点增益、尾帧锚点增益）。正式验收只认 `M7_g5_*` 前缀：`M7_te*` / `M7_anchor*`
是调试腿，不能进总判定。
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
    for p in sorted(d.glob("M7_g5_*.json")):
        rep = json.loads(p.read_text(encoding="utf-8"))
        legs = rep.get("legs", [])
        if not legs:
            continue
        l0 = legs[0]
        size = rep.get("size") or [0, 0]
        h, w = size
        anchor = "first" if rep.get("anchor") else ""
        if rep.get("anchor_last"):
            anchor = "fl2v" if anchor else "last"
        rows.append({"report": p.name, "family": rep.get("family"), "size": f"{w}x{h}",
                     "frames": rep.get("frames"), "steps": rep.get("steps"),
                     "quant": rep.get("quant"), "tae": rep.get("tae"),
                     "upscale": rep.get("upscale"), "anchor": anchor or "-",
                     "mp4": Path(l0["mp4"]).name if l0.get("mp4") else "",
                     "mp4_kib": round(l0.get("mp4_bytes", 0) / 1024, 1),
                     "out_size": (f"{l0['video']['shape'][3]}x{l0['video']['shape'][2]}"
                                  if l0.get("video") else ""),
                     "mean_step_s": l0.get("mean_step_seconds"),
                     "condition_s": l0.get("condition_seconds"),
                     "peak_mib": l0.get("peak_bytes", 0) // 2 ** 20,
                     "criteria": rep.get("ok", {}),
                     "prompt_delta": rep.get("prompt_video_delta"),
                     "anchor_delta": rep.get("anchor_vs_noanchor_delta"),
                     "anchor_gain": rep.get("anchor_gain"),
                     "last_anchor_gain": rep.get("last_anchor_gain"),
                     "stages": l0.get("stages", [])})
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": rows,
           "all_pass": bool(rows) and all(all(r["criteria"].values()) for r in rows)}
    (d / "h3" / "validation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    lines = ["# M7 视频引擎验证判定表", "",
             "| 报告 | 家族 | 输入 | 输出 | 帧 | 步 | 装载 | 锚点 | s/步 | 条件 s | 峰值 MiB | 判定 | 出片 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ok = r["criteria"]
        mark = "PASS" if all(ok.values()) else "FAIL"
        bad = ",".join(k for k, v in ok.items() if not v)
        quant = r["quant"] + ("+tae" if r["tae"] else "") + (f"+up{r['upscale']:g}" if r["upscale"] else "")
        lines.append(f"| {r['report']} | {r['family']} | {r['size']} | {r['out_size']} | {r['frames']} "
                     f"| {r['steps']} | {quant} | {r['anchor']} | {r['mean_step_s']} | {r['condition_s']} "
                     f"| {r['peak_mib']} | {mark}{'（' + bad + '）' if bad else ''} | {r['mp4']} |")
    lines += ["", f"**总判定：{'PASS' if out['all_pass'] else 'FAIL'}**（{len(rows)} 条冒烟；"
              "非平坦/非静止/非静音、换 prompt 画面变、逐位复现、首步双前向逐位同、锚点增益）", ""]
    (d / "h3" / "validation.md").write_text("\n".join(lines), encoding="utf-8")
    for r in rows:
        mark = "PASS" if all(r["criteria"].values()) else "FAIL"
        bad = ",".join(k for k, v in r["criteria"].items() if not v)
        print(f"{r['report']:34s} {r['family']:11s} {r['size']:9s} f={r['frames']:3d} "
              f"steps={r['steps']:2d} {r['anchor']:6s} {r['mean_step_s']:>6}s/step "
              f"peak={r['peak_mib']}MiB {mark}{'（' + bad + '）' if bad else ''}")
    print(f"\n[OVERALL] {'PASS' if out['all_pass'] else 'FAIL'} "
          f"-> reports/h3/validation.json / .md")
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
