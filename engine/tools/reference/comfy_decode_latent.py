"""用 ComfyUI 的 VAE 解码一个 .latent 文件（隔离解码器差异）。"""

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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--latent", required=True, help="ComfyUI input 目录里的文件名")
    p.add_argument("--out", required=True)
    p.add_argument("--prefix", default="h3declat")
    a = p.parse_args()

    graph = {
        "1": {"class_type": "VAELoader",
              "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
        "2": {"class_type": "LoadLatent", "inputs": {"latent": a.latent}},
        "3": {"class_type": "VAEDecode", "inputs": {"samples": ["2", 0], "vae": ["1", 0]}},
        "4": {"class_type": "CreateVideo", "inputs": {"images": ["3", 0], "fps": 24.0}},
        "5": {"class_type": "SaveVideo",
              "inputs": {"video": ["4", 0], "filename_prefix": a.prefix,
                         "format": "mp4", "codec": "h264"}},
    }
    resp = _post("/prompt", {"prompt": graph, "client_id": uuid.uuid4().hex})
    pid = resp["prompt_id"]
    print("queued", pid)
    t0 = time.time()
    while True:
        entry = _get(f"/history/{pid}").get(pid)
        if entry:
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                print(json.dumps(status, ensure_ascii=False)[:1500])
                sys.exit(1)
            if status.get("completed"):
                break
        time.sleep(2)
    files = [i for o in entry.get("outputs", {}).values()
             for k in ("images", "video", "videos", "gifs") for i in o.get(k, [])]
    media = [f for f in files if f["filename"].endswith((".mp4", ".webm"))]
    if not media:
        print("no video output", json.dumps(entry.get("outputs", {}))[:600])
        sys.exit(1)
    src = Path(a.out).parent / "comfy_out" / media[0].get("subfolder", "") / media[0]["filename"]
    dst = Path(a.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())
    print(f"done in {time.time()-t0:.0f}s -> {dst} ({dst.stat().st_size} bytes)")


if __name__ == "__main__":
    main()