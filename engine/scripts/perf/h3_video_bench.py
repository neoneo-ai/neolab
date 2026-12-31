"""MiniMaxH3 端到端出片基准（多轮同会话）：与 scripts/perf/comfyui_h3_baseline.py 同口径配对。

口径：
  · 走引擎真路（进程内 `EngineAPI.run_video`），不在脚本里造第二份计时器；
  · 逐段秒数只吃 metrics 的 `stage_seconds` / `step_seconds`（引擎自己的账）；
  · 冷轮 = 第 1 轮（新 prompt，TE 装载 + 编码全计入）；第 2 轮起看 embeds 缓存 + 会话复用兑现
    （`load_counts` / `te_residency` / `dit_residency` 是账，不是声明）；
  · 每轮记 mp4 的 sha256：同 seed 同 prompt 的产物级证据；
  · 显存账吃 `peak_bytes` + 每轮开头的 `mem_get_info` 读数（干净卡判据只认这条）。

性能数字必须在干净卡上测（本机 Strata 未跑 = 卡已干净，开跑前仍验 `mem_get_info`）：
  python scripts/perf/h3_video_bench.py --rounds=3
  python scripts/perf/h3_video_bench.py --sizes=864x480 --frames=73 --steps=20 --rounds=3
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_OUT = ROOT / "reports" / "perf"
DEFAULT_PROMPT = ("A red paper boat drifting down a rain-soaked city street at night, "
                  "neon reflections, cinematic slow motion (rerun 1212c)")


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


def resolve_lora_path(path):
    """LoRA 路径落绝对：绝对原样 → 原样/CWD/模型根 → 模型根下按 basename 递归找。

    引擎视频路径的 LoRA 不做相对解析（`schema.validate_video` 不调 `lora_entries`，
    `api._check_lora_files` 直接 `is_file`），裸名与模型根相对名在这里先落绝对，
    透传位才与 CLI 的「模型根相对」口径一致。找不到原样回（引擎显式拒不吞）。
    """
    from neolab.core import registry
    p = Path(path)
    if p.is_absolute():
        return str(p)
    for cand in (p, Path.cwd() / p, registry.MODEL_ROOT / p):
        if cand.is_file():
            return str(cand)
    hits = sorted(q for q in registry.MODEL_ROOT.rglob(p.name) if q.is_file())
    return str(hits[0]) if hits else str(p)


def parse_loras(text):
    """`--lora` 透传位：name[:strength] 逗号分隔（空 = 不挂，落家族默认语义）。

    强度用 `rsplit`（与 `cli.lora_entries` 同口径）：Windows 路径自带盘符冒号，
    按第一个冒号切会把盘符切成空 path。尾段不是数字 = 没有强度段。
    """
    out = []
    for item in str(text or "").split(","):
        item = item.strip()
        if not item:
            continue
        head, sep, tail = item.rpartition(":")
        if sep and tail.strip().lstrip("-").replace(".", "", 1).isdigit():
            path, strength = head, float(tail)
        else:
            path, strength = item, 1.0
        out.append({"path": resolve_lora_path(path), "strength": strength})
    return out


def run_leg(api, args, size, seed, prefix):
    """一发出片：返回整发墙钟 / 阶段账 / 装载驻留账 / 显存读数 / 产物哈希 / 出片判据。"""
    width, height = size
    free_before, total = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
    models = {k: v for k, v in (("dit", args.dit), ("te", args.te),
                                ("video_vae", args.video_vae),
                                ("audio_vae", args.audio_vae),
                                ("adapter", args.adapter),
                                 ("vdn_stage", args.vdn)) if v}
    # 通用角色点名位（`--model 角色=名`，可重复）：具名位之外的角色（upscaler / tae
    # 一类）走这里 —— 落名与家族出厂名不同时引擎按名找，必须显式点名。
    for item in args.model or ():
        role, _, name = str(item).partition("=")
        if name.strip():
            models[role.strip()] = name.strip()
    payload = {"prompt": args.prompt, "family": "minimax_h3", "models": models,
               "width": width, "height": height, "frames": args.frames,
               "steps": args.steps, "seed": seed, "quant": args.quant,
               "cfg": 1.0, "fps": 24, "audio": not args.no_audio,
               "sampler": args.sampler, "scheduler": args.scheduler,
               "attn": args.attn, "step_cache": args.step_cache,
               "step_cache_threshold": args.step_cache_threshold,
               "lora": parse_loras(args.lora),
               "ref_images": [], "ref_videos": [], "ref_audios": [],
               "first_frame": "", "last_frame": "", "tae": False, "upscale": 0,
               "plato_key": args.plato_key, "two_pass": bool(args.two_pass),
               "residency": args.residency,
               "out_prefix": prefix}
    t0 = time.perf_counter()
    res = api.run_video(payload)
    wall = time.perf_counter() - t0
    m = res["metrics"]
    v = m.get("video") or {}
    mp4 = m.get("mp4")
    return {
        "label": args.label,
        "size": f"{width}x{height}", "frames": args.frames, "steps": args.steps,
        "seed": seed, "quant": args.quant, "sampler": args.sampler,
        "scheduler": args.scheduler, "attn": args.attn,
        "models": models, "lora": payload["lora"],
        "plato_key": args.plato_key, "two_pass": bool(args.two_pass),
        "audio": not args.no_audio, "residency": args.residency,
        "te_residency_actual": m.get("te_residency"),
        "step_cache": args.step_cache, "cache_skipped": m.get("cache_skipped"),
        "plato_key_metric": m.get("plato_key"),
        "vdn_stage_metric": m.get("vdn_stage"),
        "adapter_metric": m.get("adapter"),
        "wall_seconds": round(wall, 3),
        "condition_seconds": m.get("condition_seconds"),
        "mean_step_seconds": m.get("mean_step_seconds"),
        "step_seconds": m.get("step_seconds", []),
        "stage_seconds": m.get("stage_seconds", {}),
        "tokens": m.get("tokens"), "grid": m.get("grid"),
        "load_counts": m.get("load_counts", {}),
        "promote_counts": m.get("promote_counts", {}),
        "te_residency": m.get("te_residency"), "dit_residency": m.get("dit_residency"),
        "embeds_source": m.get("embeds_source"),
        "peak_bytes": m.get("peak_bytes"),
        "mp4": mp4, "mp4_bytes": m.get("mp4_bytes"),
        "mp4_sha256": sha256_file(mp4) if mp4 and Path(mp4).is_file() else None,
        "video": {k: v.get(k) for k in ("shape", "nan", "inf", "rms", "flat", "static",
                                         "motion", "audio_rms", "audio_silent")},
        "vram_free_mib_before": int(free_before // 2**20),
        "vram_total_mib": int(total // 2**20),
        "session_resident_bytes": dict((api.session.info or {}).get("resident_bytes", {})),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="MiniMaxH3 端到端出片基准（多轮同会话）")
    ap.add_argument("--sizes", default="864x480")
    ap.add_argument("--frames", type=int, default=73)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quant", default="int8")
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--scheduler", default="simple")
    ap.add_argument("--attn", default="flex", help="flex / sage / sol（家族 attn_modes）")
    ap.add_argument("--step-cache", default="off", help="off / tea（TeaCache 步间缓存）")
    ap.add_argument("--step-cache-threshold", type=float, default=0.0,
                    help="0 = 落家族默认阈值（H3 = 0.1，需开窗标定）")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--unload-between", action="store_true",
                    help="轮之间整卸会话（默认同会话，看 embeds 缓存 + 复用兑现）")
    ap.add_argument("--dit", default="", help="空 = 家族默认（fl2va pruned int8）")
    ap.add_argument("--te", default="")
    ap.add_argument("--video-vae", default="")
    ap.add_argument("--audio-vae", default="")
    ap.add_argument("--model", action="append", default=None, metavar="ROLE=NAME",
                    help="通用角色点名位（可重复）：具名位之外的角色走这里，"
                         "例 --model upscaler=minimax_h3_latent_upscaler_3d_fp16.safetensors")
    ap.add_argument("--adapter", default="",
                    help="pi-H3 蒸馏 adapter 文件名（role=adapter；配 scheduler=pi_flow）")
    ap.add_argument("--vdn", default="",
                    help="VDN stage 目录名（role=vdn_stage；配 er_sde/beta/8 步契约）")
    ap.add_argument("--plato-key", default="",
                    help="Plato Keys donor 投影 key（裸名按模型根 plato_keys/ 解析）")
    ap.add_argument("--lora", default="",
                    help="LoRA 透传位：name[:strength] 逗号分隔（空 = 家族默认语义）")
    ap.add_argument("--two-pass", action="store_true",
                    help="两遍精修（首遍半画布 → 2x latent upscale → 重噪 → 目标步数）")
    ap.add_argument("--no-audio", action="store_true",
                    help="静音出流（默认带音轨）")
    ap.add_argument("--residency", default="",
                    help="条件塔驻留档 off/cpu/vram（空 = 家族默认 cpu）；"
                         "off = 编码完即卸，宿主不常驻（DiT 占大头时用）")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--label", default="h3vid")
    args = ap.parse_args(argv)

    models = {k: v for k, v in (("dit", args.dit), ("te", args.te),
                                ("video_vae", args.video_vae),
                                ("audio_vae", args.audio_vae),
                                ("adapter", args.adapter),
                                ("vdn_stage", args.vdn)) if v}
    for item in args.model or ():
        role, _, name = str(item).partition("=")
        if name.strip():
            models[role.strip()] = name.strip()

    from neolab.core.api import EngineAPI
    from neolab.errors import EngineError

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    prefix = f"{args.label}_{stamp}"
    sizes = parse_sizes(args.sizes)

    legs = []
    blocked = 0
    for size in sizes:
        api = EngineAPI(device="cuda", out_root=out_dir)
        for round_i in range(1, args.rounds + 1):
            print(f"[leg] size={size[0]}x{size[1]} frames={args.frames} "
                  f"steps={args.steps} quant={args.quant} round={round_i}/{args.rounds}",
                  flush=True)
            try:
                leg = run_leg(api, args, size, args.seed + round_i - 1,
                              f"{prefix}_{size[0]}x{size[1]}_r{round_i}")
            except EngineError as exc:
                blocked += 1
                legs.append({"label": args.label, "round": round_i,
                             "size": f"{size[0]}x{size[1]}", "frames": args.frames,
                             "steps": args.steps, "quant": args.quant,
                             "sampler": args.sampler, "scheduler": args.scheduler,
                             "attn": args.attn,
                             "error": exc.code, "error_message": exc.message,
                             "error_details": exc.details})
                print("   BLOCKED:", exc.code, exc.message[:150], flush=True)
                break
            leg["round"] = round_i
            legs.append(leg)
            print("   wall:", leg["wall_seconds"], "| cond:", leg["condition_seconds"],
                  "| mean_step:", leg["mean_step_seconds"],
                  "| stages:", json.dumps(leg["stage_seconds"]),
                  "| loads:", json.dumps(leg["load_counts"]),
                  "| te:", leg["te_residency"], "| den:", leg["dit_residency"],
                  "| peak MiB", (leg["peak_bytes"] or 0) // 2**20,
                  "| sha", (leg["mp4_sha256"] or "")[:12], flush=True)
            if args.unload_between:
                api.unload()

    payload = {
        "meta": {
            "stamp": stamp, "label": args.label, "argv": list(argv or []),
            "python": platform.python_version(), "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "family": "minimax_h3", "prompt": args.prompt,
            "models_requested": models,
            "sizes": [f"{w}x{h}" for w, h in sizes],
            "frames": args.frames, "steps": args.steps, "rounds": args.rounds,
            "seed": args.seed, "quant": args.quant, "attn": args.attn,
            "step_cache": args.step_cache,
            "step_cache_threshold": args.step_cache_threshold,
            "sampler": args.sampler, "scheduler": args.scheduler,
            "lora": parse_loras(args.lora), "plato_key": args.plato_key,
            "two_pass": bool(args.two_pass), "audio": not args.no_audio,
            # 验证旋钮来源记录（模拟/强制档的可复现证据）：NEO_* 与分配器配置
            "env_neo": {k: v for k, v in sorted(os.environ.items())
                        if k.startswith("NEO_") or k == "PYTORCH_CUDA_ALLOC_CONF"},
            "seed_note": "第 i 轮 seed = seed + i - 1：热轮两侧都真采样（ComfyUI 节点缓存只跳 TE 编码）",
            "blocked_legs": blocked,
            "pair_note": ("同口径对照腿 = scripts/perf/comfyui_h3_baseline.py"
                          "（同 DiT 件 / 几何 / 帧数 / 步数 / seed / prompt；"
                          "冷轮各计一次，热轮两侧都是 TE 缓存态）"),
        },
        "legs": legs,
    }
    out_path = out_dir / f"h3_video_bench_{stamp}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWROTE {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())