"""ComfyUI 侧 Z-Image 基线（M21 对照腿）：走 HTTP /prompt + /history，量服务端自己的账。

为什么单独一条腿：报告必须把基线的**出厂优化态**写清（mmap / fast-disk / 编译 / VAE tile /
attention 后端），不然"政策差"会被读成"算子差"——这是计划的红线。

口径：
  · 时间取 /history 的 `execution_start` / `execution_success`（服务端账，不含前端渲染），
    脚本侧另记"提交→出队"的排队时长；
  · 显存取 `system_stats` 的峰值（gpu peak/commit）+ 跑前 `/free` 读数；
  · 产物从 `/view` 拉回来算 sha256 —— 与引擎腿同一把尺子量产物；
  · `--flags` 只记录"这次跑时显式开了什么"，其余以 `/system_stats` 的运行时事实为准，不猜。

用法（ComfyUI 必须在跑，默认 127.0.0.1:8189）：
  python scripts/perf/comfyui_baseline.py --rounds=3 --sizes=832x1216
  python scripts/perf/comfyui_baseline.py --dtype=fp8_e4m3fn --flags=comfy-compiler,fast-disk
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
PROMPT = ("a small red cube on a white table, studio light, sharp focus, product photo")
# 本机 Z-Image 真件（`docs/z_image.md` §4 取证）：与引擎侧默认件同一批文件
DEFAULT_UNET = "zimage/z_image_turbo_bf16.safetensors"
DEFAULT_CLIP = "qwen_3_4b.safetensors"
DEFAULT_VAE = "ae.safetensors"


def http_json(url, payload=None, timeout=30):
    """GET/POST JSON（payload 给了就 POST）。

    失败必须带响应体：ComfyUI 的 `/prompt` 校验拒绝是 **400 + JSON 明细**（哪个节点哪一格不合法），
    只记 `HTTP Error 400` 等于没取证。
    """
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            # `/free` 是 200 + 空体（变更口，不回 JSON）——空体当 {}，别当成解析失败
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


def build_workflow(unet, clip, vae, dtype, size, seed, steps, cfg, prefix):
    """Z-Image 出厂形态的工作流（`docs/z_image.md` §5c：shift=3.0 / CFG=1.0 / euler / simple）。

    本机 ComfyUI 侧的节点事实（`nodes.py:992/1017` 逐字核对）：加载器类名是 `UNETLoader`，
    `CLIPLoader.type` 走 `lumina2`（ZImage 继承 Lumina2 -> `ClipType.LUMINA_TEXT`），
    `UNETLoader.weight_dtype` 本机只有 `default / fp8_e4m3fn / fp8_e4m3fn_fast / fp8_e5m2`。

    潜空间必须是 **16 通道**那支：`supported_models.py` 里 `class ZImage(Lumina2)` 继承 Lumina2 的
    `latent_format`（SD3 口径，/8 下采样、16 通道），所以用 `EmptySD3LatentImage`；
    `EmptyLatentImage` 出的是 4 通道，形状就不对（引擎侧 `LATENT_CHANNELS=16` 同一条）。
    `ModelSamplingSD3` 与 `ModelSamplingAuraFlow` 同类（后者是前者的子类，只差默认 shift），
    这里显式给 shift=3.0，正是 `ZImage.sampling_settings["shift"]=3.0` 的出厂值。
    """
    width, height = size
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": dtype}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip, "type": "lumina2"}},

        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": PROMPT}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
        "4": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 3.0}},
        "5": {"class_type": "EmptySD3LatentImage",
              "inputs": {"width": width, "height": height, "batch_size": 1}},
        "6": {"class_type": "KSampler",
              "inputs": {"model": ["4", 0], "positive": ["3", 0], "negative": ["10", 0],
                          "latent_image": ["5", 0],
                          "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler",
                          "scheduler": "simple", "denoise": 1.0}},
        "7": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["7", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0],
                                                    "filename_prefix": f"m21/{prefix}"}},
    }


def run_once(base, args, size, seed, prefix, flags):

    """一发 ComfyUI 出图：排队 -> 服务端执行 -> 拉产物算哈希。

    取证口径：`/free` 是**POST 的变更口**（卸载/清池指令），GET 它 = 404 —— 显存快照改吃
    `/system_stats` 的前后两读（前后 `devices` 对照就是 ComfyUI 侧的显存账，不靠猜）。
    """
    from urllib.parse import quote

    stats_before = http_json(f"{base}/system_stats")
    t_submit = time.time()
    resp = http_json(f"{base}/prompt", {
        "prompt": build_workflow(args.unet, args.clip, args.vae, args.dtype, size, seed,
                                 args.steps, args.cfg, prefix),
        "client_id": f"m21-{int(t_submit)}"})
    pid = resp["prompt_id"]
    entry, deadline = None, time.time() + args.timeout
    while time.time() < deadline:
        hist = http_json(f"{base}/history/{pid}")
        if pid in hist:
            entry = hist[pid]
            break
        time.sleep(args.poll)
    if entry is None:
        raise RuntimeError(f"作业 {pid} 在 {args.timeout}s 内没进 /history（ComfyUI 侧没跑完）")
    stats_after = http_json(f"{base}/system_stats")
    status = entry.get("status", {})
    # ComfyUI 的时间戳在 `status.messages` 里：`["execution_start", {"timestamp": ms_epoch}]` /
    # `["execution_success", {...}]`。顶层的 `execution_start` 键不存在（早先读它是 None）。
    msgs = status.get("messages") or []

    def stamp(name):
        for item in msgs:
            if isinstance(item, list) and len(item) == 2 and item[0] == name:
                return (item[1] or {}).get("timestamp")
        return None

    start_ms, success_ms = stamp("execution_start"), stamp("execution_success")
    out = {
        "prompt_id": pid, "size": f"{size[0]}x{size[1]}", "seed": seed, "steps": args.steps,
        "cfg": args.cfg, "unet": args.unet, "clip": args.clip, "vae": args.vae,
        "weight_dtype": args.dtype,
        "wall_seconds": round(time.time() - t_submit, 3),
        "status": status.get("status_str"), "completed": bool(status.get("completed")),
        "execution_seconds": (round((success_ms - start_ms) / 1000.0, 3)
                              if start_ms and success_ms else None),
        "queue_latency_seconds": (round(start_ms / 1000.0 - t_submit, 3) if start_ms else None),
        "submit_to_success_seconds": round(success_ms / 1000.0 - t_submit, 3) if success_ms else None,
        "status_messages": [m[0] for m in msgs if isinstance(m, list) and m],
        "system_stats": entry.get("system_stats"),
        "comfy_system": stats_before.get("system"),
        "comfy_devices": stats_before.get("devices"),
        "comfy_devices_after": stats_after.get("devices"),
        "flags_declared": flags,
        "images": [],
    }
    for node_out in (entry.get("outputs") or {}).values():
        for item in (node_out or {}).get("images", []):
            url = (f"{base}/view?filename={quote(item['filename'])}"
                   f"&subfolder={quote(item.get('subfolder', ''))}"
                   f"&type={item.get('type', 'output')}")
            raw = urllib.request.urlopen(url, timeout=120).read()
            out["images"].append({"file": item["filename"], "bytes": len(raw),
                                  "sha256": sha256_bytes(raw)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="ComfyUI 侧 Z-Image 基线（M21 对照腿）")
    ap.add_argument("--base", default="http://127.0.0.1:8189")
    ap.add_argument("--unet", default=DEFAULT_UNET)
    ap.add_argument("--clip", default=DEFAULT_CLIP)
    ap.add_argument("--vae", default=DEFAULT_VAE)
    ap.add_argument("--dtype", default="default",
                    help="UNETLoader.weight_dtype（本机档：default / fp8_e4m3fn / "
                         "fp8_e4m3fn_fast / fp8_e5m2）")

    ap.add_argument("--sizes", default="832x1216")
    ap.add_argument("--steps", type=int, default=9)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--flags", default="",
                    help="这一腿显式开了什么（逗号分隔，只进报告的「基线态」清单，不猜）")

    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--poll", type=float, default=1.0)
    ap.add_argument("--free", default="first", choices=("none", "first", "each"),
                    help="跑前发 POST /free 卸模型（cold 口径）：first=只在首轮前 / each=每轮前 / none")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--label", default="comfyui")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    sizes = []

    for item in str(args.sizes).split(","):
        w, _, h = item.strip().partition("x")
        sizes.append((int(w), int(h)))
    flags = [f.strip() for f in args.flags.split(",") if f.strip()]

    legs = []
    blocked = 0
    for round_i in range(1, args.rounds + 1):
        for size in sizes:
            if args.free == "each" or (args.free == "first" and round_i == 1):
                # `/free` 是 POST 变更口：unload_models 把缓存模型卸掉，下一发就是真冷启（显存/时间都归零）
                free_body = http_json(f"{args.base}/free", {"unload_models": True, "free_memory": True})
                print(f"[leg] POST /free -> {free_body}", flush=True)
            print(f"[leg] comfy round={round_i}/{args.rounds} size={size[0]}x{size[1]} "
                  f"unet={args.unet} dtype={args.dtype}", flush=True)
            try:
                leg = run_once(args.base, args, size, args.seed + round_i - 1,
                               f"m21_{args.label}_{stamp}_{round_i}", flags)
            except Exception as exc:    # noqa: BLE001 - 一腿断在任何 HTTP/JSON/超时上，事实进报告，不拖垮整张表
                blocked += 1
                legs.append({"round": round_i, "size": f"{size[0]}x{size[1]}",
                             "seed": args.seed + round_i - 1, "weight_dtype": args.dtype,
                             "unet": args.unet, "clip": args.clip, "vae": args.vae,
                             "error": type(exc).__name__, "error_message": str(exc)[:400]})
                print("   BLOCKED:", type(exc).__name__, str(exc)[:1200], flush=True)
                continue
            leg["round"] = round_i
            legs.append(leg)
            print("   execution_seconds:", leg["execution_seconds"],
                  "| queue:", leg["queue_latency_seconds"],
                  "| gpu peak:", (leg.get("system_stats") or {}).get("gpu"),
                  "| sha", [i["sha256"][:12] for i in leg["images"]], flush=True)


    payload = {
        "meta": {
            "stamp": stamp, "label": args.label, "base": args.base, "argv": list(argv or []),
            "blocked_legs": blocked,

            "workflow_note": ("Z-Image 出厂形态：UNETLoader + CLIPLoader(lumina2) + "
                              "ModelSamplingSD3(shift=3.0) + KSampler(euler/simple, CFG=1.0, "
                              "9 步) + VAEDecode + SaveImage（`docs/z_image.md` §5c）"),

            "baseline_state_note": ("基线的出厂优化态（mmap / fast-disk / 编译 / VAE tile / "
                                    "attention 后端）以 comfy_system + flags_declared 为准；"
                                    "报告必须先写清它开了什么，再谈差距归属"),
        },
        "legs": legs,
    }
    out_path = out_dir / f"comfyui_baseline_{stamp}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWROTE {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

