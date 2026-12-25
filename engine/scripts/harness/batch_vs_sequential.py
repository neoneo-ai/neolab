"""批量 vs 逐发对比（M5 效果实测）：同规模 N 发，量两条路径的装载 / 升回 / settle 账与墙钟。

- 逐发基线（旧 runBatchGen 行为）：N 发各投一条 video 作业、同一常驻会话串行——
  每发条件阶段各升回一次 TE、解码前各散一次 DiT、下一发再升回、每发各 settle 一次。
- 批路径（BatchRunner）：一条 batch_video 作业——TE 装一次编全部、DiT 装一次全程驻留、
  解码前只散一次、settle 一次。

两侧各起独立引擎（冷会话），用不同提示词避免 embeds 磁盘缓存串味（基线写缓存、批不命中）。
判据：批路径 promote_counts 的 te / dit 升回应显著少于逐发（逐发 N-1 次、批 0 次），
settle 次数逐发 N、批 1。墙钟差 = 省下的升回 + 散/升 DiT 往返 + 多余 settle。

用法：
  python scripts/harness/batch_vs_sequential.py --shots=3 --steps=8
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from neolab.core.api import EngineAPI  # noqa: E402

OUT = ROOT / "reports" / "samples"


def payload(prompt, steps):
    return {"prompt": prompt, "family": "minimax_h3", "models": {},
            "width": 480, "height": 256, "frames": 22, "fps": 24,
            "steps": steps, "seed": 0, "quant": "int8", "audio": True,
            "out_prefix": "Cmp"}


def count_settles(api):
    """包一层 settle 计数（会话方法替换：generate_video / BatchRunner 都走它）。"""
    box = {"n": 0}
    orig = api.session.settle

    def counted():
        box["n"] += 1
        return orig()

    api.session.settle = counted
    return box


def run_sequential(prompts, steps):
    """逐发基线：N 发各一条 video 作业、同一常驻会话串行。"""
    api = EngineAPI(device="cuda", out_root=OUT)
    settles = count_settles(api)
    t0 = time.perf_counter()
    per = []
    for p in prompts:
        res = api.run_video(payload(p, steps))
        per.append({"prompt": p, "mp4": (res.get("artifacts") or [None])[0],
                    "steps": steps})
    total = round(time.perf_counter() - t0, 2)
    info = api.session.info
    return {"path": "sequential", "shots": len(prompts), "total_seconds": total,
            "settle_calls": settles["n"],
            "load_counts": dict(info.get("load_counts", {})),
            "promote_counts": dict(info.get("promote_counts", {})),
            "residency": dict(info.get("residency", {})),
            "peak_bytes": int(info.get("peak_bytes", 0) or 0),
            "per_shot": per}


def run_batch(prompts, steps):
    """批路径：一条 batch_video 作业（BatchRunner）。"""
    api = EngineAPI(device="cuda", out_root=OUT)
    settles = count_settles(api)
    body = payload(prompts[0], steps)
    body["prompts"] = list(prompts)
    body.pop("prompt", None)
    t0 = time.perf_counter()
    res = api.run_batch_video(body)
    total = round(time.perf_counter() - t0, 2)
    info = api.session.info
    m = res.get("metrics", {})
    return {"path": "batch", "shots": len(prompts), "total_seconds": total,
            "settle_calls": settles["n"],
            "load_counts": dict(info.get("load_counts", {})),
            "promote_counts": dict(info.get("promote_counts", {})),
            "residency": dict(info.get("residency", {})),
            "peak_bytes": int(info.get("peak_bytes", 0) or 0),
            "batch_succeeded": m.get("succeeded"), "batch_failed": m.get("failed"),
            "per_shot": [{"prompt": s.get("prompt"), "mp4": s.get("mp4"),
                          "error": s.get("error")} for s in m.get("shots", [])]}


def main():
    shots, steps = 3, 8
    for a in sys.argv[1:]:
        if a.startswith("--shots="):
            shots = int(a.split("=", 1)[1])
        elif a.startswith("--steps="):
            steps = int(a.split("=", 1)[1])
    free = torch.cuda.mem_get_info()[0] // 2**20 if torch.cuda.is_available() else 0
    print(f"[cmp] device=cuda vram_free={free}MiB shots={shots} steps={steps} 480x256x22", flush=True)

    # 时间戳标签：每轮提示词都是新的 → embeds 磁盘缓存必 miss，条件段真走 TE 编码，
    # 看得到 TE 真实装载/升回行为（不被上一轮缓存顶替）。
    tag = time.strftime("%m%d-%H%M%S")
    seq_prompts = [f"cmp {tag} alpha frame {i}: a red cube on a white table" for i in range(shots)]
    bat_prompts = [f"cmp {tag} delta frame {i}: a red cube on a white table" for i in range(shots)]

    print(f"[cmp] === sequential baseline ({shots} jobs) ===", flush=True)
    seq = run_sequential(seq_prompts, steps)
    print(f"[cmp] seq total={seq['total_seconds']}s settle_calls={seq['settle_calls']} "
          f"load={seq['load_counts']} promote={seq['promote_counts']}", flush=True)

    print(f"[cmp] === batch ({shots} shots, 1 job) ===", flush=True)
    bat = run_batch(bat_prompts, steps)
    print(f"[cmp] bat total={bat['total_seconds']}s settle_calls={bat['settle_calls']} "
          f"load={bat['load_counts']} promote={bat['promote_counts']} "
          f"succeeded={bat['batch_succeeded']} failed={bat['batch_failed']}", flush=True)

    seq_promo = sum(int(v) for v in seq["promote_counts"].values())
    bat_promo = sum(int(v) for v in bat["promote_counts"].values())
    saved_s = round(seq["total_seconds"] - bat["total_seconds"], 2)
    verdict = {
        "batch_produced_all": bat["batch_succeeded"] == shots and bat["batch_failed"] == 0,
        "seq_produced_all": all(s.get("mp4") for s in seq["per_shot"]),
        "batch_promotes_fewer": bat_promo < seq_promo,
        "batch_settles_fewer": bat["settle_calls"] < seq["settle_calls"],
        "seq_promote_total": seq_promo, "batch_promote_total": bat_promo,
        "seq_settles": seq["settle_calls"], "batch_settles": bat["settle_calls"],
        "wall_time_saved_s": saved_s,
    }
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "shots": shots, "steps": steps,
           "size": [256, 480], "frames": 22, "quant": "int8",
           "sequential": seq, "batch": bat, "verdict": verdict}
    (ROOT / "reports" / "Batch_vs_sequential.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    ok = verdict["batch_produced_all"] and verdict["seq_produced_all"] \
        and verdict["batch_promotes_fewer"] and verdict["batch_settles_fewer"]
    print(f"\n[VERDICT] {'PASS' if ok else 'FAIL'} {json.dumps(verdict, ensure_ascii=False)}", flush=True)
    print(f"[cmp] -> reports/Batch_vs_sequential.json", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())