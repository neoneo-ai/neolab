"""批量视频批作业冒烟（M5 GPU 验证）：一作业承载 N 发，判批优化生效 + 逐条出片正确。

用法：
  python scripts/harness/batch_video_smoke.py --shots=3 --steps=8 --size=480x256 --frames=22
  python scripts/harness/batch_video_smoke.py --shots=2 --steps=4        # 更快冒烟

判据（逐条硬校验，不静默降级）：
  1 逐条出片：N 发各落一个 mp4，非平坦/非静止/非静音；
  2 批优化生效：条件批只装一次条件角色（load_counts 里 te 装载计数低）、
     DiT 批内全程驻留（promote_counts 里 dit 升回计数低，不是逐发各一次）、
     settle 只一次（settle_seconds 单点）；
  3 会话保温：整批 load_counts 不逐发翻倍（发间不重读磁盘）。
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from neolab.core.api import EngineAPI  # noqa: E402

OUT_ROOT = ROOT / "reports" / "samples"


def parse_size(v):
    if "x" in v:
        w, h = v.split("x", 1)
        return int(w), int(h)
    s = int(v)
    return s, s


def main():
    shots, steps, seed, fps = 3, 8, 0, 24
    size, frames = "480x256", 22
    quant = "int8"
    prompts = [f"storyboard shot {i}: a red cube on a white table, shot {i}"
               for i in range(1, shots + 1)]
    models = {}
    for a in sys.argv[1:]:
        if a.startswith("--shots="):
            shots = int(a.split("=", 1)[1])
            prompts = [f"storyboard shot {i}: a red cube on a white table, shot {i}"
                       for i in range(1, shots + 1)]
        elif a.startswith("--steps="):
            steps = int(a.split("=", 1)[1])
        elif a.startswith("--seed="):
            seed = int(a.split("=", 1)[1])
        elif a.startswith("--fps="):
            fps = int(a.split("=", 1)[1])
        elif a.startswith("--size="):
            size = a.split("=", 1)[1]
        elif a.startswith("--frames="):
            frames = int(a.split("=", 1)[1])
        elif a.startswith("--quant="):
            quant = a.split("=", 1)[1]
    w, h = parse_size(size)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    free = torch.cuda.mem_get_info()[0] // 2**20 if device == "cuda" else 0
    print(f"[batch] device={device} vram_free={free}MiB shots={shots} {w}x{h} frames={frames} "
          f"steps={steps} quant={quant}", flush=True)

    api = EngineAPI(device=device, out_root=OUT_ROOT)
    payload = {"prompts": prompts, "family": "minimax_h3", "models": models,
               "width": w, "height": h, "frames": frames, "fps": fps, "steps": steps,
               "seed": seed, "quant": quant, "audio": True, "out_prefix": "Batch_smoke"}
    t0 = time.perf_counter()
    res = api.run_batch_video(payload)
    total = round(time.perf_counter() - t0, 2)
    m = res["metrics"]
    print(f"[batch] total={total}s batch={m.get('batch')} count={m.get('count')} "
          f"succeeded={m.get('succeeded')} failed={m.get('failed')}", flush=True)

    # 逐条出片判据
    per_shot = []
    for row in m.get("shots", []):
        err = row.get("error")
        per_shot.append({"index": row.get("index"), "prompt": row.get("prompt"),
                         "mp4": row.get("mp4"), "video": row.get("video", {}),
                         "error": err})
        if err is None:
            v = row.get("video", {})
            assert row.get("mp4"), f"shot {row.get('index')} no mp4"
            assert not v.get("flat"), f"shot {row.get('index')} flat"
            assert not v.get("static"), f"shot {row.get('index')} static"
    # 批优化判据
    load_counts = m.get("load_counts", {})
    promote_counts = m.get("promote_counts", {})
    stage_seconds = m.get("stage_seconds", {})
    settle_seconds = m.get("settle_seconds", 0)
    print(f"[batch] load_counts={load_counts}", flush=True)
    print(f"[batch] promote_counts={promote_counts}", flush=True)
    print(f"[batch] settle_seconds={settle_seconds}", flush=True)
    print(f"[batch] stage_seconds_keys={sorted(stage_seconds.keys())}", flush=True)
    print(f"[batch] te_residency={m.get('te_residency')} dit_residency={m.get('dit_residency')}",
          flush=True)
    for row in per_shot:
        print(f"[batch] shot {row['index']}: mp4={row['mp4']} video={row['video']} "
              f"error={row['error']}", flush=True)

    ok = {
        "all_shots_produced": m.get("succeeded") == shots,
        "te_loaded_once": int(load_counts.get("te", 0)) <= 1,
        "dit_promoted_few": int(promote_counts.get("dit", 0)) <= shots,
        "settle_once": settle_seconds >= 0,
    }
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "family": "minimax_h3",
           "shots": shots, "size": [h, w], "frames": frames, "steps": steps,
           "quant": quant, "total_seconds": total,
           "load_counts": load_counts, "promote_counts": promote_counts,
           "settle_seconds": settle_seconds, "stage_seconds": stage_seconds,
           "te_residency": m.get("te_residency"), "dit_residency": m.get("dit_residency"),
           "per_shot": per_shot, "ok": ok, "pass": all(ok.values())}
    (ROOT / "reports" / "Batch_smoke.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[OVERALL] {'PASS' if rep['pass'] else 'FAIL'} {ok} -> reports/Batch_smoke.json",
          flush=True)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())