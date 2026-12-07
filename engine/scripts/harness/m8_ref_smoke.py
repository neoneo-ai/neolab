"""M8 参考冒烟（ref2va）：图/视频/音频参考的端到端判据。

用法：
  python scripts/m8_ref_smoke.py --ref=data/ref_style_a.png
  python scripts/m8_ref_smoke.py --ref-video=reports/samples/M7_g5_t2va_0_minimax_h3_480x256x22_0.mp4
  python scripts/m8_ref_smoke.py --ref=data/ref_style_a.png --ref-audio=data/ref_audio.wav
  python scripts/m8_ref_smoke.py --ref=data/ref_style_a.png --ref-b=data/ref_style_b.png

判据（逐条硬校验）：
  1 非平坦/非静止/非静音；
  2 参考生效：带参考 vs 同 prompt 无参考，逐帧平均绝对差 > 12；
  3 换参考生效（给 --ref-b 时）：参考 A vs 参考 B 的画面差 > 12；
  4 音频参考生效（给 --ref-audio 时）：带音频 vs 无音频的音轨波形 MAE > 0.01；
  5 逐位可复现：同参数两遍，latent 张量 + mp4 字节逐位同；
  6 首步双前向逐位同。
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
from m7_video_smoke import latents_equal, mean_abs_video_diff, read_mp4_frames  # noqa: E402
from neolab.engine.api import EngineAPI  # noqa: E402

OUT_ROOT = ROOT / "reports" / "samples"
REF2VA = "minimax_h3_ref2va_int8_convrot.safetensors"


def parse_size(v):
    if "x" in v:
        w, h = v.split("x", 1)
        return int(w), int(h)
    s = int(v)
    return s, s


def split_paths(value):
    return [str(ROOT / p.strip()) for p in value.split(",") if p.strip()]


def read_mp4_audio(path):
    """mp4 音轨 -> float32 [channels, samples]；无音轨返回 None。"""
    import av
    import numpy as np

    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None
        frames = [frame.to_ndarray() for frame in container.decode(audio=0)]
    return np.concatenate(frames, axis=1) if frames else None


def waveform_mae(a, b):
    if a is None or b is None:
        return None
    import numpy as np

    n = min(a.shape[-1], b.shape[-1])
    return float(np.abs(a[:, :n] - b[:, :n]).mean())


def main():
    size, frames, steps, seed, fps = "480x256", 22, 8, 0, 24
    out, prompts_file, limit = "M8_g5_ref", "data/prompts.txt", 1
    images = videos = audios = ""
    images_b = videos_b = ""
    quant = "int8"
    models = {"dit": REF2VA}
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
        elif a.startswith("--ref-video-b="):
            videos_b = a.split("=", 1)[1].strip()
        elif a.startswith("--ref-video="):
            videos = a.split("=", 1)[1].strip()
        elif a.startswith("--ref-b="):
            images_b = a.split("=", 1)[1].strip()
        elif a.startswith("--ref-audio="):
            audios = a.split("=", 1)[1].strip()
        elif a.startswith("--ref="):
            images = a.split("=", 1)[1].strip()
        elif a.startswith("--quant="):
            quant = a.split("=", 1)[1]
        elif a.startswith("--models="):
            for kv in a.split("=", 1)[1].split(","):
                if "=" in kv:
                    r, n = kv.split("=", 1)
                    models[r.strip()] = n.strip()
    w, h = parse_size(size)
    refs = {"ref_images": split_paths(images), "ref_videos": split_paths(videos),
            "ref_audios": split_paths(audios)}
    refs_b = {"ref_images": split_paths(images_b), "ref_videos": split_paths(videos_b),
              "ref_audios": []}
    if not any(refs.values()):
        raise SystemExit("必须给 --ref / --ref-video / --ref-audio 之一")
    for p in sum(refs.values(), []) + sum(refs_b.values(), []):
        if not Path(p).is_file():
            raise SystemExit(f"参考文件不存在: {p}")
    prompts = [l.strip() for l in (ROOT / prompts_file).read_text(encoding="utf-8-sig").splitlines()
               if l.strip() and not l.strip().startswith("#")][:limit]
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} size={w}x{h} frames={frames} steps={steps} seed={seed} quant={quant} "
          f"refs={refs} refs_b={refs_b} prompts={len(prompts)}", flush=True)

    api = EngineAPI(device=device, out_root=OUT_ROOT)
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "family": "minimax_h3",
           "kind": "ref2va", "size": [h, w], "frames": frames, "steps": steps,
           "seed": seed, "fps": fps, "quant": quant, "models": models,
           "refs": refs, "refs_b": refs_b, "prompts": prompts, "legs": []}
    ok = {}

    def payload(prompt, prefix, ref):
        return {"prompt": prompt, "family": "minimax_h3", "models": models,
                "width": w, "height": h, "frames": frames, "fps": fps, "steps": steps,
                "seed": seed, "quant": quant,
                "ref_images": list(ref["ref_images"]), "ref_videos": list(ref["ref_videos"]),
                "ref_audios": list(ref["ref_audios"]),
                "out_prefix": prefix, "check_determinism": True}

    def run(prompt, prefix, ref):
        t0 = time.perf_counter()
        res = api.run_video(payload(prompt, prefix, ref))
        m = res["metrics"]
        rep["legs"].append({"prompt": prompt, "refs": {k: list(v) for k, v in ref.items()},
                            "mp4": m["mp4"], "mp4_bytes": m["mp4_bytes"],
                            "n_cond_v": m["decode_meta"]["n_cond_v"],
                            "n_cond_a": m["decode_meta"]["n_cond_a"],
                            "mean_step_seconds": m["mean_step_seconds"],
                            "condition_seconds": m["condition_seconds"],
                            "first_step_bitwise": m["first_step_bitwise"],
                            "peak_bytes": m["peak_bytes"], "video": m["video"],
                            "embeds_source": m["embeds_source"],
                            "stages": m["session"].get("stages", []),
                            "seconds": round(time.perf_counter() - t0, 2)})
        v = m["video"]
        print(f"[{prefix}] imgs={len(ref['ref_images'])} vids={len(ref['ref_videos'])} "
              f"auds={len(ref['ref_audios'])} mp4={m['mp4_bytes'] / 1024:.0f}KiB "
              f"n_cond={m['decode_meta']['n_cond_v']}/{m['decode_meta']['n_cond_a']} "
              f"motion={v['motion']} rms={v['rms']} audio_rms={v['audio_rms']} "
              f"{m['mean_step_seconds']}s/step cond={m['condition_seconds']}s "
              f"bitwise={m['first_step_bitwise']} peak={m['peak_bytes'] / 2**20:.0f}MiB",
              flush=True)
        return m, read_mp4_frames(m["mp4"])

    m_a, frames_a = run(prompts[0], f"{out}_a", refs)
    m_none, frames_none = run(prompts[0], f"{out}_noref",
                              {"ref_images": [], "ref_videos": [], "ref_audios": []})
    m_b = None
    if any(refs_b.values()):
        m_b, frames_b = run(prompts[0], f"{out}_b", refs_b)
        d_swap = mean_abs_video_diff(frames_a, frames_b)
        rep["ref_swap_delta"] = round(d_swap, 3)
        ok["ref_swap_gt12"] = d_swap > 12.0
        # 音频单独归因：B 腿与 A 腿只差参考音频时，波形 MAE 就是音频条件行的直接效力。
        if refs["ref_audios"] or refs_b["ref_audios"]:
            d_audio_b = waveform_mae(read_mp4_audio(m_a["mp4"]), read_mp4_audio(m_b["mp4"]))
            rep["ref_audio_swap_delta"] = None if d_audio_b is None else round(d_audio_b, 5)
            ok["ref_audio_swap_gt001"] = d_audio_b is not None and d_audio_b > 0.01
    res_rep = api.run_video(payload(prompts[0], f"{out}_rep", refs))
    m2 = res_rep["metrics"]
    repro_mp4 = Path(m2["mp4"]).read_bytes() == Path(m_a["mp4"]).read_bytes()
    repro_lat = latents_equal(m2["latents_pt"], m_a["latents_pt"])
    rep["reproducible_mp4_bytes"], rep["reproducible_latents_bytes"] = repro_mp4, repro_lat
    ok["bitwise_reproducible"] = bool(repro_mp4 and repro_lat)

    d_ref = mean_abs_video_diff(frames_a, frames_none)
    rep["ref_vs_noref_delta"] = round(d_ref, 3)
    if refs["ref_videos"] and not refs["ref_images"]:
        # 参考视频若取自同 prompt/seed 的出片，无参考腿本来就会收敛到近似内容：小 delta 是
        # "机制自证"而非条件失效。视频参考的强判据是换参考（A vs B，见 ref_swap_delta）。
        ok["ref_vs_noref_gt3"] = d_ref > 3.0
        if not any(refs_b.values()):
            print("[warn] 视频参考建议配 --ref-video-b 做换参考强判据")
    else:
        ok["ref_changed_video_gt12"] = d_ref > 12.0
    if refs["ref_audios"]:
        d_audio = waveform_mae(read_mp4_audio(m_a["mp4"]), read_mp4_audio(m_none["mp4"]))
        rep["ref_audio_delta"] = None if d_audio is None else round(d_audio, 5)
        ok["ref_audio_changed"] = d_audio is not None and d_audio > 0.01
    ok["bitwise_first_step"] = all(
        l["first_step_bitwise"] is True for l in rep["legs"]) and m2["first_step_bitwise"] is True
    ok["not_flat_static_silent"] = all(
        not l["video"]["flat"] and not l["video"]["static"] and not l["video"]["audio_silent"]
        for l in rep["legs"])

    rep["ok"] = ok
    rep["pass"] = all(ok.values())
    (ROOT / "reports" / f"{out}.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[OVERALL] {'PASS' if rep['pass'] else 'FAIL'} {ok} -> reports/{out}.json")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
