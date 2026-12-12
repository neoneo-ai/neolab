"""ComfyUI 侧 MiniMaxH3 出片基线：与 scripts/perf/h3_video_bench.py 同口径配对的对照腿。

与 `comfyui_baseline.py`（Z-Image 出图腿）同一把尺子：
  · 时间取 /history 的 `execution_start` / `execution_success`（服务端账，不含前端渲染），
    脚本侧另记"提交→出队"的排队时长；
  · 显存取 `/system_stats` 前后两读 + 跑前 `/free`（cold 口径）；
  · 产物从 `/view` 拉回来算 sha256；
  · 图先过 `/object_info` 逐节点校验：给定输入不在 spec = 显式失败（版本漂移不猜），
    缺的必填 widget 落 object_info 默认值并逐条声明。

工作流 = ComfyUI 原生 H3 t2va 出厂链（UNETLoader + CLIPLoader(minimax) + 双 VAELoader +
MiniMaxH3ImageToVideo + BasicGuider/KSamplerSelect/RandomNoise/BasicScheduler/
SamplerCustomAdvanced + VAEDecode/VAEDecodeAudio + CreateVideo + SaveVideo），
不加 LoRA / EasyCache / prompt-agent（那些是用户配方，不是基线）。

用法（ComfyUI 必须在跑，默认 127.0.0.1:8188）：
  python scripts/perf/comfyui_h3_baseline.py --rounds=3
  python scripts/perf/comfyui_h3_baseline.py --steps=20 --sizes=864x480 --length=73
"""

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "reports" / "perf"
DEFAULT_PROMPT = ("A red paper boat drifting down a rain-soaked city street at night, "
                  "neon reflections, cinematic slow motion (rerun 1212c)")
DEFAULT_UNET = r"MiniMaxH3\minimax_h3_fl2va_pruned_int8_convrot.safetensors"
DEFAULT_CLIP = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
DEFAULT_VAE = "minimax_h3_video_vae_fp16.safetensors"
DEFAULT_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"


def http_json(url, payload=None, timeout=60):
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:1500]
        except Exception:  # noqa: BLE001, S110 - 明细读不到也要把状态码交出去，不为取证把腿跑断
            pass
        raise RuntimeError(f"HTTP {exc.code} {url}: {detail}") from exc


def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def build_workflow(args, size, length, seed, prefix):
    width, height = size
    return {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": args.unet, "weight_dtype": args.dtype}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": args.clip, "type": "minimax"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": args.vae}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": args.audio_vae}},
        "5": {"class_type": "MiniMaxH3ImageToVideo",
              "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": args.prompt,
                         "width": width, "height": height, "length": length}},
        "6": {"class_type": "BasicGuider",
              "inputs": {"model": ["1", 0], "conditioning": ["5", 0]}},
        "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": args.sampler}},
        "8": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "9": {"class_type": "BasicScheduler",
              "inputs": {"model": ["1", 0], "scheduler": args.scheduler,
                         "steps": args.steps, "denoise": 1.0}},
        "10": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["8", 0], "guider": ["6", 0], "sampler": ["7", 0],
                          "sigmas": ["9", 0], "latent_image": ["5", 1]}},
        "11": {"class_type": "VAEDecode",
               "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
        "12": {"class_type": "VAEDecodeAudio",
               "inputs": {"samples": ["10", 0], "vae": ["4", 0]}},
        "13": {"class_type": "CreateVideo",
               "inputs": {"images": ["11", 0], "audio": ["12", 0],
                          "fps": args.fps}},
        "14": {"class_type": "SaveVideo",
               "inputs": {"video": ["13", 0], "format": "mp4",
                          "filename_prefix": f"h3cmp/{prefix}"}},
    }


def widget_default(ispec):
    if not isinstance(ispec, (list, tuple)):
        return None
    for part in ispec:
        if isinstance(part, dict) and "default" in part:
            return part["default"]
    return None


def validate_graph(base, graph):
    """逐节点对 /object_info：漂移显式失败，缺位必填 widget 落默认并声明。"""
    notes = []
    for nid, node in sorted(graph.items(), key=lambda kv: int(kv[0])):
        ctype = node["class_type"]
        try:
            spec = http_json(f"{base}/object_info/{ctype}").get(ctype)
        except RuntimeError as exc:
            raise RuntimeError(f"node {nid} {ctype}: object_info 读取失败: {exc}") from exc
        if spec is None:
            raise RuntimeError(f"node {nid} {ctype}: 未注册（object_info 无此类）")
        required = (spec.get("input") or {}).get("required") or {}
        optional = (spec.get("input") or {}).get("optional") or {}
        known = set(required) | set(optional)
        inputs = node["inputs"]
        for name in list(inputs):
            if name not in known:
                raise RuntimeError(f"node {nid} {ctype}: 输入 {name!r} 不在 spec（版本漂移，不猜）")
        for name, ispec in required.items():
            if name in inputs:
                continue
            default = widget_default(ispec)
            if default is None:
                raise RuntimeError(f"node {nid} {ctype}: 缺必填 {name!r} 且 object_info 无默认值")
            inputs[name] = default
            notes.append(f"node {nid} {ctype}.{name}: missing, use default {default!r}")
    return notes


def run_once(base, args, size, length, seed, prefix, flags):
    from urllib.parse import quote

    stats_before = http_json(f"{base}/system_stats")
    t_submit = time.time()
    resp = http_json(f"{base}/prompt", {
        "prompt": build_workflow(args, size, length, seed, prefix),
        "client_id": f"h3cmp-{int(t_submit)}"})
    pid = resp["prompt_id"]
    entry, deadline = None, time.time() + args.timeout
    # 采样期显存轨迹（best-effort）：每 poll 读一次 /system_stats 的物理空闲，
    # 与引擎腿 stage resources 的 mem_get_info 读数同口径——"全驻留到底留没留头寸"靠这条对账。
    vram_trace = []
    while time.time() < deadline:
        hist = http_json(f"{base}/history/{pid}")
        if pid in hist:
            entry = hist[pid]
            break
        try:
            stats = http_json(f"{base}/system_stats")
            dev = (stats.get("devices") or [{}])[0]
            if dev.get("vram_free") is not None:
                vram_trace.append((round(time.time() - t_submit, 2),
                                   int(dev["vram_free"] // 2**20)))
        except (OSError, ValueError):
            pass
        time.sleep(args.poll)
    if entry is None:
        raise RuntimeError(f"作业 {pid} 在 {args.timeout}s 内没进 /history")
    stats_after = http_json(f"{base}/system_stats")
    status = entry.get("status", {})
    msgs = status.get("messages") or []

    def stamp(name):
        for item in msgs:
            if isinstance(item, list) and len(item) == 2 and item[0] == name:
                return (item[1] or {}).get("timestamp")
        return None

    start_ms, success_ms = stamp("execution_start"), stamp("execution_success")
    out = {
        "prompt_id": pid, "size": f"{size[0]}x{size[1]}", "length": length, "seed": seed,
        "steps": args.steps, "sampler": args.sampler, "scheduler": args.scheduler,
        "unet": args.unet, "clip": args.clip, "vae": args.vae,
        "audio_vae": args.audio_vae, "weight_dtype": args.dtype,
        "wall_seconds": round(time.time() - t_submit, 3),
        "status": status.get("status_str"), "completed": bool(status.get("completed")),
        "execution_seconds": (round((success_ms - start_ms) / 1000.0, 3)
                              if start_ms and success_ms else None),
        "queue_latency_seconds": (round(start_ms / 1000.0 - t_submit, 3) if start_ms else None),
        "submit_to_success_seconds": (round(success_ms / 1000.0 - t_submit, 3)
                                      if success_ms else None),
        "status_messages": [m[0] for m in msgs if isinstance(m, list) and m],
        "system_stats": entry.get("system_stats"),
        "comfy_devices": stats_before.get("devices"),
        "comfy_devices_after": stats_after.get("devices"),
        "vram_trace_mib": vram_trace,
        "vram_min_free_mib": min((f for _, f in vram_trace), default=None),
        "flags_declared": flags,
        "media": [],
    }
    for node_out in (entry.get("outputs") or {}).values():
        for key in ("images", "gifs", "video", "audio"):
            for item in (node_out or {}).get(key) or []:
                if not (isinstance(item, dict) and item.get("filename")):
                    continue
                url = (f"{base}/view?filename={quote(item['filename'])}"
                       f"&subfolder={quote(item.get('subfolder', ''))}"
                       f"&type={item.get('type', 'output')}")
                raw = urllib.request.urlopen(url, timeout=300).read()
                out["media"].append({"kind": key, "file": item["filename"],
                                     "bytes": len(raw), "sha256": sha256_bytes(raw)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="ComfyUI 侧 MiniMaxH3 出片基线（对照腿）")
    ap.add_argument("--base", default="http://127.0.0.1:8188")
    ap.add_argument("--unet", default=DEFAULT_UNET)
    ap.add_argument("--clip", default=DEFAULT_CLIP)
    ap.add_argument("--vae", default=DEFAULT_VAE)
    ap.add_argument("--audio-vae", default=DEFAULT_AUDIO_VAE)
    ap.add_argument("--dtype", default="default")
    ap.add_argument("--sizes", default="864x480")
    ap.add_argument("--length", type=int, default=73, help="像素帧数（17n+5 网格）")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--scheduler", default="simple")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--flags", default="")
    ap.add_argument("--timeout", type=float, default=5400.0)
    ap.add_argument("--poll", type=float, default=2.0)
    ap.add_argument("--free", default="first", choices=("none", "first", "each"),
                    help="跑前发 POST /free 卸模型（cold 口径）：first=只在首轮前 / each=每轮前 / none")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--label", default="comfyui_h3")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    sizes = []
    for item in str(args.sizes).split(","):
        w, _, h = item.strip().partition("x")
        sizes.append((int(w), int(h)))
    flags = [f.strip() for f in args.flags.split(",") if f.strip()]

    graph = build_workflow(args, sizes[0], args.length, args.seed, "validate")
    notes = validate_graph(args.base, graph)
    for note in notes:
        print("[validate]", note, flush=True)

    legs = []
    blocked = 0
    for round_i in range(1, args.rounds + 1):
        for size in sizes:
            if args.free == "each" or (args.free == "first" and round_i == 1):
                free_body = http_json(f"{args.base}/free",
                                      {"unload_models": True, "free_memory": True})
                print(f"[leg] POST /free -> {free_body}", flush=True)
            print(f"[leg] comfy round={round_i}/{args.rounds} size={size[0]}x{size[1]} "
                  f"length={args.length} steps={args.steps} unet={args.unet}", flush=True)
            try:
                leg = run_once(args.base, args, size, args.length, args.seed + round_i - 1,
                               f"{args.label}_{stamp}_{round_i}", flags)
            except Exception as exc:    # noqa: BLE001 - 一腿断在任何 HTTP/JSON/超时上，事实进报告
                blocked += 1
                legs.append({"round": round_i, "size": f"{size[0]}x{size[1]}",
                             "seed": args.seed + round_i - 1, "steps": args.steps,
                             "unet": args.unet, "clip": args.clip,
                             "error": type(exc).__name__,
                             "error_message": str(exc)[:800]})
                print("   BLOCKED:", type(exc).__name__, str(exc)[:1200], flush=True)
                continue
            leg["round"] = round_i
            legs.append(leg)
            print("   execution_seconds:", leg["execution_seconds"],
                  "| queue:", leg["queue_latency_seconds"],
                  "| gpu:", (leg.get("system_stats") or {}).get("devices"),
                  "| sha", [i["sha256"][:12] for i in leg["media"]], flush=True)

    payload = {
        "meta": {
            "stamp": stamp, "label": args.label, "base": args.base,
            "argv": list(argv or []), "blocked_legs": blocked,
            "prompt": args.prompt, "fps": args.fps,
            "validate_notes": notes,
            "seed_note": "第 i 轮 seed = seed + i - 1：热轮真采样（节点缓存只命中 TE 编码腿）",
            "workflow_note": ("ComfyUI 原生 H3 t2va 出厂链：UNETLoader + CLIPLoader(minimax) + "
                              "双 VAELoader + MiniMaxH3ImageToVideo + BasicGuider 系采样 + "
                              "VAEDecode/VAEDecodeAudio + CreateVideo + SaveVideo；"
                              "无 LoRA / EasyCache / prompt-agent（用户配方不算基线）"),
            "baseline_state_note": ("基线态以 comfy_devices + flags_declared + /system_stats argv 为准；"
                                    "热轮同 prompt 命中 execution_cached（TE 编码不计），"
                                    "与引擎侧 embeds 缓存热轮同口径"),
            "pair_note": "同口径引擎腿 = scripts/perf/h3_video_bench.py",
        },
        "legs": legs,
    }
    out_path = out_dir / f"comfyui_h3_baseline_{stamp}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWROTE {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())