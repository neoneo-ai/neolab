"""解码段成本的直接测量（M21 批次 3 归因用）。

问题：bf16 档 `image_stats` 里量到 ~4.8 s 的同步等待，而 ComfyUI 同档 VAE 解码只要 ~0.3 s。
候选解释：我们自己的缓存池在高峰值（19.7 GiB）下碎片化，解码时的分配要落回 cudaMalloc。
本探针把 `spec.decode` 换成一个带计时/可选清池/强制同步的包装，三种口径各跑一发：
  raw    —— 原样（异步落点不明）
  sync   —— 解码后 synchronize（量真解码时间）
  free   —— 解码前 empty_cache（把池交还再解码）
"""
import sys
import time

sys.path.insert(0, "src")

import torch  # noqa: E402

from neolab.engine.api import EngineAPI  # noqa: E402
from neolab.engine.families.base import get_family  # noqa: E402

PROMPT = "a small red cube on a white table, studio light, sharp focus, product photo"
MODELS = {"int8": "zimage/z_image_turbo_int8_convrot.safetensors",
          "bf16": "zimage/z_image_turbo_bf16.safetensors"}


def run(quant, mode, rounds=2):
    spec = get_family("z_image")
    spec.decode = _wrap(spec.decode, mode)
    api = EngineAPI(device="cuda", out_root="reports/perf")
    out = []
    for i in range(rounds):
        r = api.run({"prompt": PROMPT, "family": "z_image", "width": 832, "height": 1216,
                     "steps": 9, "seed": 42 + i, "quant": quant, "residency": "cpu",
                     "check_determinism": False, "out_prefix": f"m21_dec_{quant}_{mode}",
                     "models": {"denoiser": MODELS[quant]}})
        m = r["metrics"]
        out.append({"round": i + 1, "wall": round(time.perf_counter() - 0, 3),
                    "settle": m.get("settle_seconds"), "post": m.get("post_seconds"),
                    "decode_stage": m["stage_seconds"].get("decode"),
                    "peak_mib": m["peak_bytes"] // 2**20})
    api.unload()
    return out


def _wrap(orig, mode):
    def decode(assets, x, req, device, dtype):
        if mode == "free":
            torch.cuda.empty_cache()
        t0 = time.perf_counter()
        out = orig(assets, x, req, device, dtype)
        t1 = time.perf_counter()
        if mode in ("sync", "free"):
            torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        print(f"   decode[{mode}] launch={t1 - t0:.3f}s sync={t2 - t1:.3f}s "
              f"total={t2 - t0:.3f}s free={torch.cuda.mem_get_info()[0] // 2**20}MiB",
              flush=True)
        return out
    return decode


for q in ("int8", "bf16"):
    for mode in ("raw", "sync", "free"):
        print(f"== {q} / {mode}", flush=True)
        for rec in run(q, mode):
            print("  ", rec, flush=True)
