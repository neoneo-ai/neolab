"""问 ComfyUI 要模型清单（就绪判定 + 名字核对）。"""
import json
import sys
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8188").rstrip("/")


def j(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.load(r)


oi = j("/object_info")
print("nodes", len(oi))
for node in ("UNETLoader", "CLIPLoader", "VAELoader", "CheckpointLoaderSimple", "KSampler",
             "ModelSamplingAuraFlow", "EmptySD3LatentImage", "SaveImage"):
    spec = oi.get(node)
    if not spec:
        print(f"{node}: MISSING")
        continue
    for key, val in spec["input"].get("required", {}).items():
        if isinstance(val, list) and val and isinstance(val[0], list):
            items = val[0]
            zsub = [i for i in items if "zimage" in str(i).lower()]
            print(f"{node}.{key}: n={len(items)} zimage={zsub[:6]}")
        elif isinstance(val, list) and val and isinstance(val[0], str):
            print(f"{node}.{key}: choices={val[:8]}")
