"""ComfyUI 参考出片驱动（只走 HTTP API，不 import comfy；GPL 边界隔离）。

用法：
  python tools/reference/comfy_ref.py --prompt "..." --out reports/ref_a.mp4 \
      --steps 8 --sampler euler --scheduler simple --length 22
"""

import argparse
import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

BASE = "http://127.0.0.1:8188"


def _post(path, payload):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def _get(path, timeout=30):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.load(r)


def build_graph(a):
    return {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": a.unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": a.clip, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader",
              "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
        "4": {"class_type": "VAELoader",
              "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "5": {"class_type": "MiniMaxH3ImageToVideo",
              "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": a.prompt,
                         "width": a.width, "height": a.height, "length": a.length}},
        "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": a.seed}},
        "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": a.sampler}},
        "8": {"class_type": "BasicScheduler",
              "inputs": {"model": ["1", 0], "scheduler": a.scheduler,
                         "steps": a.steps, "denoise": 1.0}},
        "9": {"class_type": "BasicGuider",
              "inputs": {"model": ["1", 0], "conditioning": ["5", 0]}},
        "10": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["6", 0], "guider": ["9", 0], "sampler": ["7", 0],
                          "sigmas": ["8", 0], "latent_image": ["5", 1]}},
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
        "12": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["10", 0], "vae": ["4", 0]}},
        "13": {"class_type": "CreateVideo",
               "inputs": {"images": ["11", 0], "fps": 24.0, "audio": ["12", 0]}},
        "14": {"class_type": "SaveVideo",
               "inputs": {"video": ["13", 0], "filename_prefix": a.prefix,
                          "format": "mp4", "codec": "h264"}},
        **({"15": {"class_type": "NeoSaveLatentPT",
                   "inputs": {"samples": ["10", 0],
                              "name": a.prefix + "_lat"}}} if a.save_latent else {}),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--length", type=int, default=22)
    p.add_argument("--sampler", default="euler")
    p.add_argument("--scheduler", default="simple")
    p.add_argument("--unet", default="minimax_h3_fl2va_int8_convrot.safetensors")
    p.add_argument("--clip", default="qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    p.add_argument("--prefix", default="h3ref")
    p.add_argument("--save-latent", action="store_true")
    a = p.parse_args()

    client_id = uuid.uuid4().hex
    resp = _post("/prompt", {"prompt": build_graph(a), "client_id": client_id})
    pid = resp["prompt_id"]
    print("queued", pid)
    t0 = time.time()
    while True:
        hist = _get(f"/history/{pid}")
        entry = hist.get(pid)
        if entry:
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                print(json.dumps(status, ensure_ascii=False)[:2000])
                sys.exit(1)
            if status.get("completed"):
                break
        time.sleep(3)
    files = []
    for node_out in entry.get("outputs", {}).values():
        for key in ("images", "gifs", "video", "videos", "latent"):
            for item in node_out.get(key, []):
                files.append(item)
    if not files:
        print("no outputs", json.dumps(entry.get("outputs", {}))[:800])
        sys.exit(1)
    base = Path(a.out).parent / "comfy_out"
    dst = Path(a.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    media = [f for f in files if f["filename"].endswith((".mp4", ".webm"))]
    if media:
        item = media[0]
        src = base / item.get("subfolder", "") / item["filename"]
        dst.write_bytes(src.read_bytes())
        print(f"done in {time.time()-t0:.0f}s -> {dst} ({dst.stat().st_size} bytes, source {src.name})")
    if a.save_latent:
        lat = [f for f in files if f["filename"].endswith(".latent")]
        if lat:
            src = base / lat[0].get("subfolder", "") / lat[0]["filename"]
            out_lat = dst.with_suffix(".latent")
            out_lat.write_bytes(src.read_bytes())
            print(f"latent -> {out_lat} ({out_lat.stat().st_size} bytes)")


if __name__ == "__main__":
    main()