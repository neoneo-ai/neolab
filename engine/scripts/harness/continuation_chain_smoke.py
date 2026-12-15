"""continuation 链冒烟（plan §10.4 Tier C）：记录钉扎路 + tail 兜底路 + 确定性 + 接缝指标。

用法（必须在 GPU 窗口里跑）：
  python scripts/harness/gpu_window.py --dirty-above-mib=24400 -- python scripts/harness/continuation_chain_smoke.py --steps=20
  python scripts/harness/continuation_chain_smoke.py --size=480x256 --frames=39 --steps=8 --segments=6

腿序（同一 EngineAPI 会话，链上共享装载）：
  Phase A  纯记录链 seg0 -> seg1 -> ... -> seg{N-1}（默认 N=6，plan 验收口径 ≥6 段）：
           seg0 常规作业（check_determinism）-> 存记录；seg_i continue_from=seg{i-1}.mp4
           （记录路钉扎）-> 链时钟逐段接力、trim 出纯新帧；中段重放一条验 latents 逐位确定。
  Phase B  tail 兜底：删 seg0 记录 -> continue_from=seg0.mp4 -> source=tail、链从
           segment 1 重启、缓存落盘；再从 tail 产物走一条记录路（重启后的接力）。

判据（逐条硬校验）：
  1 seg0 first_step_bitwise=True（非 continuation 路逐位不回退的冒烟代理；hook 失活=纯放行）；
  2 记录链每段：source=record、链时钟接力正确（segment=i+1、origin=i·(frames-22)、
    audio_origin=round(origin·40/fps)）、记录 id = 本段 mp4 媒体包哈希、输出 = frames-22 纯新帧；
  3 确定性重放：latents 逐位同（不比 mp4 字节——uuid 出处盒内嵌请求 JSON 含 out_prefix，
    前缀不同字节必不同；mdat 载荷才是内容判据，Tier C 实测过）；
  4 tail 路：source=tail、链 segment 1 重启、tail 缓存文件出现、trim 生效；
  5 接缝指标：逐接点「前段末帧 vs 本段首帧」平均绝对差 < 对照差（seg0 首帧 vs 本段首帧）——
    钉扎有效时限内连续；数字进报告供人工目检；
  6 G5 复核：各腿非平坦/非静止（核心已执法，这里读 stats 复核）。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

# 记录 store / tail 缓存固定落 engine/reports/continuations（.gitignore 已排除；与 cwd 无关）
import os
os.environ.setdefault("NEO_CONTINUATION_ROOT", str(ROOT / "reports" / "continuations"))

from neolab.core import continuation  # noqa: E402
from neolab.core.api import EngineAPI  # noqa: E402
from neolab.media.refs import media_package_id  # noqa: E402

OUT_ROOT = ROOT / "reports" / "samples"
PROMPT = ("a lone kayaker paddling across calm water at sunset, "
          "warm light reflecting on the surface, gentle ripples")


def read_mp4_frames(path):
    import av
    with av.open(str(path)) as container:
        return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])


def mean_abs_diff(a, b):
    return float(abs(a.astype("int32") - b.astype("int32")).mean())


def main():
    size, frames, steps, seed, fps = "480x256", 39, 20, 7, 24
    segments, out, prompt = 6, "continuation_chain_smoke", PROMPT
    for a in sys.argv[1:]:
        if a.startswith("--size="):
            size = a.split("=", 1)[1]
        elif a.startswith("--frames="):
            frames = int(a.split("=", 1)[1])
        elif a.startswith("--steps="):
            steps = int(a.split("=", 1)[1])
        elif a.startswith("--seed="):
            seed = int(a.split("=", 1)[1])
        elif a.startswith("--fps="):
            fps = int(a.split("=", 1)[1])
        elif a.startswith("--segments="):
            segments = max(2, int(a.split("=", 1)[1]))
        elif a.startswith("--out="):
            out = a.split("=", 1)[1]
        elif a.startswith("--prompt="):
            prompt = a.split("=", 1)[1]
    w, h = (int(x) for x in size.split("x", 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    free = torch.cuda.mem_get_info()[0] if device == "cuda" else 0
    print(f"device={device} vram_free={free / 2**20:.0f}MiB size={w}x{h} frames={frames} "
          f"steps={steps} seed={seed} fps={fps} segments={segments}", flush=True)

    api = EngineAPI(device=device, out_root=OUT_ROOT)
    # 干净证据：清掉上一轮的 tail 缓存（缓存命中是性能路径，冒烟要验编码路径；
    # 记录文件同 id 会被同内容覆盖，无需清）
    import shutil
    shutil.rmtree(continuation.continuation_root() / "tail_cache", ignore_errors=True)
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "family": "minimax_h3",
           "size": [h, w], "frames": frames, "steps": steps, "seed": seed, "fps": fps,
           "segments": segments, "torch": torch.__version__, "legs": []}
    ok = {}

    def payload(prefix, continue_from=""):
        return {"prompt": prompt, "family": "minimax_h3", "width": w, "height": h,
                "frames": frames, "fps": fps, "steps": steps, "seed": seed, "quant": "int8",
                "out_prefix": prefix, "continue_from": continue_from,
                "check_determinism": prefix.endswith("_seg0")}

    def run(tag, prefix, continue_from=""):
        t0 = time.perf_counter()
        res = api.run_video(payload(prefix, continue_from))
        m = res["metrics"]
        mp4 = Path(m["mp4"])
        leg = {"tag": tag, "mp4": m["mp4"], "mp4_bytes": m["mp4_bytes"],
               "latents_pt": m.get("latents_pt"),
               "continuation_record": m.get("continuation_record"),
               "continuation_record_error": m.get("continuation_record_error"),
               "decode_continuation": (m.get("decode_meta") or {}).get("continuation"),
               "video": m["video"], "first_step_bitwise": m["first_step_bitwise"],
               "mean_step_seconds": m["mean_step_seconds"],
               "seconds": round(time.perf_counter() - t0, 2)}
        rep["legs"].append(leg)
        frames_np = read_mp4_frames(mp4)
        leg["out_frames"] = int(frames_np.shape[0])
        dc = leg["decode_continuation"] or {}
        print(f"[{tag}] out_frames={leg['out_frames']} mp4={m['mp4_bytes'] / 1024:.0f}KiB "
              f"motion={m['video']['motion']} bitwise={m['first_step_bitwise']} "
              f"source={dc.get('source')} chain={dc.get('chain')} "
              f"record={(m.get('continuation_record') or {}).get('id', '-')[:12]} "
              f"{m['mean_step_seconds']}s/step {leg['seconds']}s", flush=True)
        return leg, mp4, frames_np

    # ---- Phase A：纯记录链 seg0 -> seg1 -> ... -> seg{N-1} ----
    chain = []
    for i in range(segments):
        cf = "" if i == 0 else str(chain[-1][1])
        leg, mp4, fr = run(f"seg{i}", f"{out}_seg{i}", cf)
        chain.append((leg, mp4, fr))
    seg0, mp4_0, fr0 = chain[0]
    ok["seg0_bitwise"] = seg0["first_step_bitwise"] is True
    rec0 = seg0["continuation_record"]
    ok["seg0_record_saved"] = bool(rec0 and not seg0["continuation_record_error"])
    id0 = media_package_id(mp4_0)
    ok["seg0_record_id_matches_mp4"] = bool(rec0 and rec0["id"] == id0)
    ok["seg0_out_frames"] = seg0["out_frames"] == frames
    ok["chain_record_path"] = all(
        (leg["decode_continuation"] or {}).get("source") == "record" for leg, _, _ in chain[1:])
    clock_ok = True
    for i, (leg, mp4, _) in enumerate(chain[1:], start=1):
        origin = i * (frames - 22)
        want = {"segment": i + 1, "frame_origin": origin,
                "audio_origin": int(round(origin * 40 / fps))}
        if (leg["decode_continuation"] or {}).get("chain") != want:
            clock_ok = False
        if leg["out_frames"] != frames - 22:
            clock_ok = False
        if not (leg["continuation_record"]
                and leg["continuation_record"]["id"] == media_package_id(mp4)):
            clock_ok = False
    ok["chain_clock_and_trim"] = clock_ok

    # ---- 确定性重放（latents 逐位；mp4 字节不比——出处盒内嵌请求 JSON 含 out_prefix）----
    rep_idx = min(2, segments - 1)
    cf_rep = str(chain[rep_idx - 1][1]) if rep_idx >= 1 else ""
    leg_r, _, _ = run(f"seg{rep_idx}b", f"{out}_seg{rep_idx}b", cf_rep)
    la = torch.load(chain[rep_idx][0]["latents_pt"], map_location="cpu")
    lb = torch.load(leg_r["latents_pt"], map_location="cpu")
    ok["deterministic_repeat"] = bool(
        torch.equal(la["video_rows"], lb["video_rows"])
        and torch.equal(la["audio_rows"], lb["audio_rows"])
        and la["sigmas_video"] == lb["sigmas_video"]
        and la["sigmas_audio"] == lb["sigmas_audio"])

    # ---- 逐接点接缝指标：前段末帧 -> 本段首帧 vs 对照（seg0 首帧 -> 本段首帧）----
    seams, controls = [], []
    for i in range(1, segments):
        seams.append(round(mean_abs_diff(chain[i - 1][2][-1], chain[i][2][0]), 3))
        controls.append(round(mean_abs_diff(fr0[0], chain[i][2][0]), 3))
    rep["seam_deltas"] = seams
    rep["control_deltas"] = controls
    ok["seam_lt_control"] = all(s < c for s, c in zip(seams, controls))

    # ---- Phase B：tail 兜底（删 seg0 记录）+ tail 产物的记录路 ----
    rec_path = continuation.continuation_root() / f"{id0}.safetensors"
    if rec_path.is_file():
        rec_path.unlink()
    cache_dir = continuation.continuation_root() / "tail_cache"
    before = {p.name for p in cache_dir.glob("*.pt")} if cache_dir.is_dir() else set()
    segT, mp4_T, _ = run("tail", f"{out}_tail", str(mp4_0))
    dcT = segT["decode_continuation"] or {}
    ok["tail_source"] = dcT.get("source") == "tail"
    ok["tail_chain_restart"] = dcT.get("chain") == {"segment": 1, "frame_origin": 0,
                                                     "audio_origin": 0}
    ok["tail_trim"] = segT["out_frames"] == frames - 22
    after = {p.name for p in cache_dir.glob("*.pt")} if cache_dir.is_dir() else set()
    ok["tail_cache"] = bool(after - before)
    rep["tail_cache_files"] = sorted(after)
    segT2, mp4_T2, _ = run("tail2", f"{out}_tail2", str(mp4_T))
    dcT2 = segT2["decode_continuation"] or {}
    ok["tail2_record_path"] = dcT2.get("source") == "record"
    ok["tail2_chain"] = dcT2.get("chain") == {"segment": 2,
                                              "frame_origin": frames - 22,
                                              "audio_origin": int(round((frames - 22) * 40 / fps))}
    ok["tail2_trim"] = segT2["out_frames"] == frames - 22
    # G5 复核（核心已执法；读 stats 再核一遍）
    ok["g5_not_flat_static"] = all(
        not leg["video"]["flat"] and not leg["video"]["static"] for leg in rep["legs"])

    rep["ok"] = ok
    rep["pass"] = all(ok.values())
    (ROOT / "reports" / f"{out}.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[OVERALL] {'PASS' if rep['pass'] else 'FAIL'} {ok} -> reports/{out}.json")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())