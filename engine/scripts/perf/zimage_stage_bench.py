"""Z-Image 出图逐阶段墙钟基准（M21）：把 13 s 落到阶段名上，把常驻兑现落到账上。

口径：
  · 走引擎真路（进程内 `EngineAPI`，与 Studio 同一条路），不在脚本里造第二份计时器；
  · 逐段秒数只吃 `metrics.stage_seconds`（会话阶段快照的时间戳差分，M21 起有；sidecar 已退役，
    metrics 走响应账）；
  · 常驻是否兑现看 `load_counts`（这一发重读了几次磁盘）/ `promote_counts`（CPU 常驻升回卡上
    几次）/ `te_residency`（落档）——"常驻生效"是账，不是声明；
  · 每发记 PNG 的 sha256：同 seed 逐位复现的产物级证据（首步自检出厂关之后
    `first_step_bitwise` 为 None，产物哈希就是唯一自证）；
  · 显存账吃 `peak_bytes` + 每发开头的 `mem_get_info` 读数。

性能数字必须在干净卡上测（`--perf` 强制卸载 LLM）：
  python scripts/harness/gpu_window.py --perf -- python scripts/perf/zimage_stage_bench.py
  python scripts/perf/zimage_stage_bench.py --quant=int8,bf16 --residency=off,cpu --rounds=3

同进程对照腿的坑（本机实测方向都是反的，见 `scripts/harness/gpu_window.py` 头部）：
默认每腿之间 `api.unload()` 归零会话，跨腿只比"阶段墙钟"，不比绝对步时。
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

PROMPT = ("a small red cube on a white table, studio light, sharp focus, product photo")
DEFAULT_SIZES = "832x1216"
DEFAULT_OUT = ROOT / "reports" / "perf"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sizes(text):
    out = []
    for item in str(text).split(","):
        w, _, h = item.strip().partition("x")
        out.append((int(w), int(h)))
    return out


def run_leg(api, quant, residency, dit_residency, determinism, size, seed, steps, prefix, models=None):
    """一发出图：返回阶段墙钟 / 装载账 / 驻留落档 / 显存读数 / 产物哈希。"""
    width, height = size
    free_before, total = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
    t0 = time.perf_counter()
    res = api.run({"prompt": PROMPT, "family": "z_image", "width": width, "height": height,
                   "steps": steps, "seed": seed, "quant": quant, "residency": residency,
                   "dit_residency": dit_residency,
                   "check_determinism": bool(determinism), "out_prefix": prefix,
                   "models": dict(models or {})})

    wall = time.perf_counter() - t0
    m = res["metrics"]
    png = m.get("png")
    return {
        "quant": quant, "residency_wanted": residency,
        "dit_residency_wanted": dit_residency,
        "check_determinism": bool(determinism),
        "size": f"{width}x{height}", "steps": steps, "seed": seed,
        "wall_seconds": round(wall, 3),
        "settle_seconds": m.get("settle_seconds"), "png_seconds": m.get("png_seconds"),
        "post_seconds": m.get("post_seconds"),
        "stage_seconds": m.get("stage_seconds", {}),
        "condition_seconds": m.get("condition_seconds"),
        "mean_step_seconds": m.get("mean_step_seconds"),
        "step_seconds": m.get("step_seconds", []),
        "load_counts": m.get("load_counts", {}),
        "promote_counts": m.get("promote_counts", {}),
        "residency_applied": m.get("residency", {}),
        "te_residency": m.get("te_residency"), "te_pinned": m.get("te_pinned"),
        "te_freed_bytes": m.get("te_freed_bytes"),
        "dit_residency": m.get("dit_residency"),
        "dit_pinned": m.get("dit_pinned"),
        "dit_freed_bytes": m.get("dit_freed_bytes"),
        "host_shadow_bytes": dict((api.session.info or {}).get("host_shadow_bytes", {})),
        "peak_bytes": m.get("peak_bytes"),
        "first_step_bitwise": m.get("first_step_bitwise"),
        "png": png, "png_bytes": m.get("png_bytes"),
        "png_sha256": sha256_file(png) if png else None,
        "vram_free_mib_before": int(free_before // 2**20),
        "vram_total_mib": int(total // 2**20),
        "session_resident_bytes": dict((api.session.info or {}).get("resident_bytes", {})),
    }


def main(argv=None):

    ap = argparse.ArgumentParser(description="Z-Image 逐阶段墙钟基准（M21）")
    ap.add_argument("--quant", default="int8", help="逗号分隔：int8 / bf16 / fp8")
    ap.add_argument("--residency", default="", help="逗号分隔：空(家族默认) / off / cpu / vram")
    ap.add_argument("--dit-residency", default="",
                    help="解码前 DiT 落档（逗号分隔）：空(家族默认) / off / cpu / vram")
    ap.add_argument("--determinism", default="off", help="on / off / both（首步双前向自检）")
    ap.add_argument("--sizes", default=DEFAULT_SIZES)
    ap.add_argument("--steps", type=int, default=9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rounds", type=int, default=2, help="每组合连发轮数（第 2 轮起看常驻兑现）")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--label", default="zimage")
    ap.add_argument("--no-unload-between", action="store_true",
                    help="腿之间不整卸会话（测跨腿连续复用时用，默认整卸归零）")
    # 权重件：int8 件在 diffusion_models/zimage/ 子目录里，裸名会被码制执法挡下（quant_file_mismatch）
    ap.add_argument("--dit", default="", help="空 = 家族默认；可带子目录名（registry 同一发口径）")
    ap.add_argument("--clip", default="")
    ap.add_argument("--vae", default="")
    args = ap.parse_args(argv)

    models = {k: v for k, v in (("dit", args.dit), ("clip", args.clip),
                                ("vae", args.vae)) if v}

    from neolab.core.api import EngineAPI

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    prefix = f"m21_{args.label}_{stamp}"


    quants = [q.strip() for q in args.quant.split(",") if q.strip()]
    residencies = [r.strip() for r in args.residency.split(",")] or [""]
    dit_residencies = [r.strip() for r in args.dit_residency.split(",")] or [""]
    dets = {"on": [True], "off": [False], "both": [False, True]}[args.determinism]
    sizes = parse_sizes(args.sizes)

    legs = []
    blocked = 0
    from neolab.errors import EngineError
    for quant in quants:
        for residency in residencies:
            for dit_res in dit_residencies:
                for det in dets:
                    for size in sizes:
                        api = EngineAPI(device="cuda", out_root=out_dir)
                        for round_i in range(1, args.rounds + 1):
                            print(f"[leg] quant={quant} residency={residency!r} "
                                  f"dit_residency={dit_res!r} det={det} "
                                  f"size={size[0]}x{size[1]} round={round_i}/{args.rounds}",
                                  flush=True)
                            seed = args.seed + round_i - 1
                            try:
                                leg = run_leg(api, quant, residency, dit_res, det, size, seed,
                                              args.steps,
                                              f"{prefix}_{quant}_{residency or 'family'}"
                                              f"_dit{dit_res or 'family'}"
                                              f"{'_det' if det else ''}_{round_i}", models)
                            except EngineError as exc:   # 一腿被政策挡下不拖垮整张矩阵：挡下的事实进报告
                                blocked += 1
                                legs.append({"quant": quant, "residency_wanted": residency,
                                             "dit_residency_wanted": dit_res,
                                             "check_determinism": bool(det),
                                             "size": f"{size[0]}x{size[1]}", "steps": args.steps,
                                             "seed": seed, "round": round_i,
                                             "error": exc.code, "error_message": exc.message,
                                             "error_details": exc.details})
                                print("   BLOCKED:", exc.code, exc.message[:150], flush=True)
                                break
                            leg["round"] = round_i
                            legs.append(leg)
                            print("   stage_seconds:", json.dumps(leg["stage_seconds"]),
                                  "| loads:", json.dumps(leg["load_counts"]),
                                  "| promotes:", json.dumps(leg["promote_counts"]),
                                  "| te:", leg["te_residency"],
                                  "| den:", leg["dit_residency"],
                                  "| peak MiB", leg["peak_bytes"] // 2**20,
                                  "| sha", (leg["png_sha256"] or "")[:12], flush=True)
                            if not args.no_unload_between:
                                api.unload()


    payload = {
        "meta": {
            "stamp": stamp, "label": args.label, "argv": list(argv or []),
            "python": platform.python_version(), "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "family": "z_image", "prompt": PROMPT,
            "models_requested": models,
            "blocked_legs": blocked,
            "sizes": [f"{w}x{h}" for w, h in sizes], "steps": args.steps, "rounds": args.rounds,

            "engine_policy_note": (
                "出厂政策（M21）：check_determinism=False（首步双前向自检出厂关）；"
                "te_residency=cpu（条件塔 CPU 常驻，复用前 pinned 升回卡上）；"
                "dit_residency=cpu（批次 3：解码前落 CPU 常驻 + pinned 宿主缓冲复用，"
                "每发不重读 DiT）；一发收尾 session.settle() 交还缓存池（一发内不清池）"),
        },
        "legs": legs,
    }
    out_path = out_dir / f"zimage_stage_bench_{stamp}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWROTE {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

