"""M7 视频引擎冒烟（G5 出片判据）：用引擎核心出片，判非静止 / 换 prompt 画面变 / 锚点生效 / 逐位可复现。

用法：
  python scripts/m7_video_smoke.py --size=480x256 --frames=22 --steps=8 --seed=0
  python scripts/m7_video_smoke.py --tae=1 --upscale=2.0            # 预览解码 + latent 上采样
  python scripts/m7_video_smoke.py --anchor=data/ref_style_a.png   # 首帧锚点腿（fl2va 口径）
  python scripts/m7_video_smoke.py --anchor=data/a.png --anchor-last=data/b.png  # 首尾帧（fl2v）
  python scripts/m7_video_smoke.py --quant=bf16                    # 换非量化档自洽对比

锚点腿必须用 fl2va 权重：条件行是 fl2va 的训练目标，ref2va 的条件槽（condition_proj）属 M8。
脚本在 `--anchor*` 且未显式给 models.dit 时自动选 fl2va 默认权重；显式给 ref2va 会被
引擎按 `capability_unsupported` 挡掉（不静默丢锚点）。

判据（计划 G5，逐条硬校验）：
  1 非平坦/非静止/非静音：核心已把平坦图、逐帧全等、逐样本全零当显式失败，这里复核通道 std /
     运动量 / 音频 rms；
  2 同 seed 换 prompt：逐帧逐像素平均绝对差 > 12；
  3 逐位可复现：同参数跑两遍，latent 与 mp4 字节逐位同；
  4 首步双前向逐位同（`first_step_bitwise`）；
  5 锚点生效：带首帧锚点 vs 不带，画面显著不同（> 12），且解码首帧与锚点图显著接近；
  6 显存账：峰值显存 + 各角色常驻字节写进 metrics（响应 JSON / 作业快照）。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from neolab.core.api import EngineAPI  # noqa: E402
from neolab.families.minimaxh3 import PIXEL_MEAN, PIXEL_STD, anchor_pixels, anchor_raw_pixels  # noqa: E402

OUT_ROOT = ROOT / "reports" / "samples"
# 锚点条件行（首尾帧）只在 fl2va 权重里训练过；冒烟脚本的锚点腿默认走它。
FL2VA_DEFAULT = "minimax_h3_fl2va_int8_convrot.safetensors"


def parse_size(v):
    if "x" in v:
        w, h = v.split("x", 1)
        return int(w), int(h)
    s = int(v)
    return s, s


def latents_equal(path_a, path_b):
    """逐位可复现判据比 .pt 里的张量，不比容器字节：torch.save 把 out_prefix 写进 zip 条目名
    （`<prefix>_latents/data.pkl`），两条腿的 prefix 天然不同，容器字节永远不相等。"""
    a, b = torch.load(path_a, map_location="cpu"), torch.load(path_b, map_location="cpu")
    return bool(torch.equal(a["video_rows"], b["video_rows"])
               and torch.equal(a["audio_rows"], b["audio_rows"])
               and a["meta"] == b["meta"] and a["sigmas_video"] == b["sigmas_video"]
               and a["sigmas_audio"] == b["sigmas_audio"])


def read_mp4_frames(path):
    """解码落盘 MP4 -> [T,H,W,3] uint8。判据读产物而不是内存张量（与 M6 读 PNG 同口径），
    顺带把 pyav 写出路径一起验了。"""
    import av

    with av.open(str(path)) as container:
        return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])


def mean_abs_video_diff(a, b):
    """两段 [T,H,W,3] uint8 视频的逐像素平均绝对差（0-255 尺度）。"""
    return float(abs(a.astype("int32") - b.astype("int32")).mean())


def main():
    size, frames, steps, seed, fps = "480x256", 22, 8, 0, 24
    out, prompts_file, limit = "M7_smoke", "data/prompts.txt", 2
    anchor, anchor_last, quant, tae, upscale = "", "", "int8", False, 0.0
    check_det, audio = True, True
    models = {}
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
        elif a.startswith("--out="):
            out = a.split("=", 1)[1]
        elif a.startswith("--limit="):
            limit = int(a.split("=", 1)[1])
        elif a.startswith("--prompts-file="):
            prompts_file = a.split("=", 1)[1]
        elif a.startswith("--anchor="):
            anchor = str(ROOT / a.split("=", 1)[1].strip())
        elif a.startswith("--anchor-last="):
            anchor_last = str(ROOT / a.split("=", 1)[1].strip())
        elif a.startswith("--quant="):
            quant = a.split("=", 1)[1]
        elif a.startswith("--tae="):
            tae = a.split("=", 1)[1].lower() in ("1", "true", "yes")
        elif a.startswith("--upscale="):
            upscale = float(a.split("=", 1)[1])
        elif a.startswith("--audio="):
            audio = a.split("=", 1)[1].lower() in ("1", "true", "yes")
        elif a.startswith("--check-det="):
            check_det = a.split("=", 1)[1].lower() in ("1", "true", "yes")
        elif a.startswith("--models="):
            for kv in a.split("=", 1)[1].split(","):
                if "=" in kv:
                    r, n = kv.split("=", 1)
                    models[r.strip()] = n.strip()
    w, h = parse_size(size)
    if (anchor or anchor_last) and "dit" not in models:
        models["dit"] = FL2VA_DEFAULT
        print(f"[anchor] 未指定 dit，自动用 fl2va 权重 {FL2VA_DEFAULT}", flush=True)
    prompts = [l.strip() for l in (ROOT / prompts_file).read_text(encoding="utf-8-sig").splitlines()
               if l.strip() and not l.strip().startswith("#")][:limit]
    if anchor and not Path(anchor).is_file():
        raise SystemExit(f"锚点图不存在: {anchor}")
    if anchor_last and not Path(anchor_last).is_file():
        raise SystemExit(f"尾帧锚点图不存在: {anchor_last}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    free = torch.cuda.mem_get_info()[0] if device == "cuda" else 0
    print(f"device={device} vram_free={free / 2**20:.0f}MiB size={w}x{h} frames={frames} "
          f"steps={steps} seed={seed} fps={fps} quant={quant} tae={tae} upscale={upscale} "
          f"audio={audio} anchor={anchor or '-'} anchor_last={anchor_last or '-'} "
          f"prompts={len(prompts)}", flush=True)


    api = EngineAPI(device=device, out_root=OUT_ROOT)
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "family": "minimax_h3",
           "size": [h, w], "frames": frames, "steps": steps, "seed": seed, "fps": fps,
           "quant": quant, "tae": tae, "upscale": upscale, "audio": audio, "anchor": anchor,
           "anchor_last": anchor_last, "models": models, "prompts": prompts,
           "torch": torch.__version__, "legs": []}
    ok = {}

    def payload(p, prefix, use_anchor=True):
        return {"prompt": p, "family": "minimax_h3", "models": models, "width": w, "height": h,
                "frames": frames, "fps": fps, "steps": steps, "seed": seed, "quant": quant,
                "tae": tae, "upscale": upscale, "audio": audio,
                "first_frame": anchor if use_anchor else "",
                "last_frame": anchor_last if use_anchor else "",
                "out_prefix": prefix, "check_determinism": check_det}

    legs = []
    for i, p in enumerate(prompts):
        t0 = time.perf_counter()
        try:
            res = api.run_video(payload(p, f"{out}_{i}"))
        except Exception:
            for s in api.session.info.get("stages", []):
                print(f"  [stage {s['stage']}] allocated={s['allocated'] // 2**20}MiB "
                      f"reserved={s['reserved'] // 2**20}MiB", flush=True)
            raise
        m = res["metrics"]
        legs.append((p, m, read_mp4_frames(m["mp4"]), Path(m["mp4"])))
        rep["legs"].append({"prompt": p, "mp4": m["mp4"], "mp4_bytes": m["mp4_bytes"],
                            "grid": m["grid"], "tokens": m["tokens"],
                            "sigmas_video": m["sigmas_video"], "sigmas_audio": m["sigmas_audio"],
                            "shift": m["shift"], "shift_audio": m["shift_audio"],
                            "streams_shape": m["streams_shape"],
                            "mean_step_seconds": m["mean_step_seconds"],
                            "condition_seconds": m["condition_seconds"],
                            "first_step_bitwise": m["first_step_bitwise"],
                            "peak_bytes": m["peak_bytes"], "video": m["video"],
                            "decode_meta": m["decode_meta"], "embeds_source": m["embeds_source"],
                            "stages": m["session"].get("stages", []), "session": m["session"],
                            "seconds": round(time.perf_counter() - t0, 2)})
        v = m["video"]
        stages = " ".join(f"{s['stage']}={s['reserved'] // 2**20}MiB"
                          for s in m["session"].get("stages", []))
        print(f"[leg {i}] {p[:32]}... mp4={m['mp4_bytes'] / 1024:.0f}KiB motion={v['motion']} "
              f"rms={v['rms']} audio_rms={v['audio_rms']} {m['mean_step_seconds']}s/step "
              f"cond={m['condition_seconds']}s bitwise={m['first_step_bitwise']} "
              f"peak={m['peak_bytes'] / 2**20:.0f}MiB {stages}", flush=True)
    ok["bitwise_first_step"] = all(l[1]["first_step_bitwise"] is True for l in legs)
    ok["not_flat_static_silent"] = all(
        not l[1]["video"]["flat"] and not l[1]["video"]["static"]
        and (not l[1]["video"]["audio_silent"] or not audio) for l in legs)
    if len(legs) >= 2:
        d = mean_abs_video_diff(legs[0][2], legs[1][2])
        rep["prompt_video_delta"] = round(d, 3)
        ok["prompt_delta_gt12"] = d > 12.0
    res2 = api.run_video(payload(prompts[0], f"{out}_rep"))
    m2 = res2["metrics"]
    repro_mp4 = Path(m2["mp4"]).read_bytes() == legs[0][3].read_bytes()
    repro_lat = latents_equal(m2["latents_pt"], legs[0][1]["latents_pt"])
    ok["bitwise_reproducible"] = bool(repro_mp4 and repro_lat)
    rep["reproducible_mp4"], rep["reproducible_latents"] = m2["mp4"], m2["latents_pt"]
    rep["reproducible_mp4_bytes"], rep["reproducible_latents_bytes"] = repro_mp4, repro_lat
    if anchor or anchor_last:
        res3 = api.run_video(payload(prompts[0], f"{out}_noanchor", use_anchor=False))
        frames_no = read_mp4_frames(res3["metrics"]["mp4"])
        d2 = mean_abs_video_diff(legs[0][2], frames_no)
        rep["anchor_vs_noanchor_delta"] = round(d2, 3)
        ok["anchor_changed_video_gt12"] = d2 > 12.0
        # 判据比的是**产物**，锚点目标图也要落到产物画布：upscale 腿的输出是 h*u x w*u。
        out_h = int(round(h * upscale)) if upscale > 0 else h
        out_w = int(round(w * upscale)) if upscale > 0 else w

        # 参照口径：keyframe 是**条件行**，解码器把条件行切掉 => 解码首帧是锚点的"续写"，
        # 不要求逐像素等于锚点。所以锚点生效的忠实判据是**增益**：锚点腿的开头/结尾比
        # 无锚点腿显著更接近锚点图。`anchor_raw_pixels` 出口就是 [0,1]，直接比。
        # 取 [批, 通道, 时间=0] -> [3,H,W] 再转 HWC——只取 [0, 0] 会退化成单通道，
        # 与 RGB 帧广播后比的是"帧三通道 vs 锚点 R 通道"，增益判据会失真。
        if anchor:
            tgt = (anchor_raw_pixels(anchor, out_h, out_w, "first")[0, :, 0]
                   .permute(1, 2, 0).numpy() * 255).astype("int32")
            d3 = float(abs(legs[0][2][0].astype("int32") - tgt).mean())
            d4 = float(abs(frames_no[0].astype("int32") - tgt).mean())
            rep["anchor_first_frame_delta"] = round(d3, 3)
            rep["noanchor_first_frame_delta"] = round(d4, 3)
            rep["anchor_gain"] = round(d4 - d3, 3)
            ok["anchor_gain_gt10"] = (d4 - d3) > 10.0
        if anchor_last:
            # 尾帧锚点的几何是 cover-crop，取 "last" 口径还原到画布再比。
            tgt_l = (anchor_raw_pixels(anchor_last, out_h, out_w, "last")[0, :, 0]
                     .permute(1, 2, 0).numpy() * 255).astype("int32")
            d5 = float(abs(legs[0][2][-1].astype("int32") - tgt_l).mean())
            d6 = float(abs(frames_no[-1].astype("int32") - tgt_l).mean())
            rep["anchor_last_frame_delta"] = round(d5, 3)
            rep["noanchor_last_frame_delta"] = round(d6, 3)
            rep["last_anchor_gain"] = round(d6 - d5, 3)
            ok["last_anchor_gain_gt10"] = (d6 - d5) > 10.0
    rep["ok"] = ok
    rep["pass"] = all(ok.values())
    (ROOT / "reports" / f"{out}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2,
                                                            default=str), encoding="utf-8")
    print(f"\n[OVERALL] {'PASS' if rep['pass'] else 'FAIL'} {ok} -> reports/{out}.json")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
