"""出片核心（M7）：条件 -> 多流 -> 采样 -> 解码 -> mp4。家族中立，只调 spec 的多流钩子。

与 `image.py` 同构（同一套显存账/阶段快照/取消/进度），差别只有三处：
  1 采样走 `sample_streams`（N 条流 + N 张 sigma 表，条件行对核心透明）；
  2 解码钩子返回 {frames, waveform, fps, sample_rate}，核心负责容器封装（pyav x264+aac）；
  3 出片判据（G5）在核心做三条硬校验：帧必须有限（`video_nonfinite`）、必须非平坦
    （`video_flat`）、必须非静止（`video_static`，逐帧全等 = 模型没动）。
      语义判据（换 prompt 画面变 / 锚点生效 / 逐位可复现）由 `scripts/m7_video_smoke.py` 判定，
      核心只把 `first_step_bitwise`、轨迹与逐流统计记录下来。
"""
import logging
import time
from pathlib import Path

import numpy as np
import torch

from neolab.core import provenance
from neolab.core.outnames import artifact_path, artifact_stamp
from neolab.core.pipeline import StageRunner, require_media_hooks, step_trace
from neolab.core.sampler import sample_streams, time_shift_sigma
from neolab.core.schema import validate_video
from neolab.core.spill_watch import spill_hook
from neolab.families.base import EngineError

logger = logging.getLogger(__name__)


def video_stats(frames, waveform):
    """frames (3,T,H,W) 值域 [0,1] + waveform (2,n) -> 逐通道统计 + 平坦/静止/静音判定。"""
    f = frames.detach().float()
    ch = f.shape[0]
    ch_stats = [{"mean": round(float(f[c].mean()), 6), "std": round(float(f[c].std()), 6),
                 "min": round(float(f[c].min()), 6), "max": round(float(f[c].max()), 6)}
                for c in range(ch)]
    # 逐帧最大差 = 运动量（同尺寸帧两两比较代价高，取相邻帧差的最大值）
    motion = 0.0
    if f.shape[1] > 1:
        motion = float((f[:, 1:] - f[:, :-1]).abs().max())
    w = waveform.detach().float() if waveform is not None else torch.zeros(1)
    return {"shape": list(f.shape), "nan": int(torch.isnan(f).sum()),
            "inf": int(torch.isinf(f).sum()),
            "rms": round(float(f.square().mean().sqrt()), 6),
            "channel_stats": ch_stats,
            "flat": bool(max(s["std"] for s in ch_stats) < 1e-3),
            "static": bool(f.shape[1] > 1 and motion == 0.0),
            "motion": round(motion, 6),
            "audio_shape": list(w.shape),
            "audio_rms": round(float(w.square().mean().sqrt()), 6),
            "audio_peak": round(float(w.abs().max()), 6) if w.numel() else 0.0,
            "audio_silent": bool(float(w.square().mean().sqrt()) < 1e-6)}


def write_mp4(path, frames_chw, waveform, fps, sample_rate, provenance_json=None):
    """frames_chw: (3,T,H,W) 值域 [0,1]；waveform: (2,n)。pyav 内置 x264+aac（与已验口径同源）。

    provenance_json：请求出处 JSON（`provenance.request_json(req)`）—— 封装完成后注入
    moov/udta 的 uuid box（PyAV 容器元数据只读，见 `core/provenance.py`）；注入失败只
    warning，不砸作业。
    """
    import av

    frames = (frames_chw.permute(1, 2, 3, 0).cpu().numpy() * 255).astype("uint8")
    h, w = frames.shape[1], frames.shape[2]
    n_samples = waveform.shape[-1]
    stereo = waveform.permute(1, 0).cpu().numpy()          # (samples, 2)
    samples = np.zeros((n_samples, 2), dtype=np.int16)
    samples[:, 0] = np.clip(stereo[:, 0], -1, 1) * 32767
    samples[:, 1] = np.clip(stereo[:, 1], -1, 1) * 32767

    with av.open(str(path), "w") as container:
        vstream = container.add_stream("libx264", rate=int(fps))
        vstream.width, vstream.height, vstream.pix_fmt = w, h, "yuv420p"
        astream = container.add_stream("aac", rate=int(sample_rate))
        astream.layout = "stereo"
        for frame_arr in frames:
            frame = av.VideoFrame.from_ndarray(frame_arr, format="rgb24")
            for packet in vstream.encode(frame):
                container.mux(packet)
        for packet in vstream.encode():
            container.mux(packet)
        # aac 固定 1024 样本/帧，尾部补零
        for start in range(0, n_samples, 1024):
            chunk = samples[start:start + 1024]
            if len(chunk) < 1024:
                chunk = np.pad(chunk, ((0, 1024 - len(chunk)), (0, 0)))
            frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="stereo")
            frame.sample_rate = int(sample_rate)
            for packet in astream.encode(frame):
                container.mux(packet)
        for packet in astream.encode():
            container.mux(packet)
    if provenance_json:
        provenance.inject_mp4_metadata(path, provenance_json)


def mean_abs_frame_diff(a, b):
    """同 seed 换 prompt / 换锚点的画面差（0-255 尺度的逐像素平均绝对差）。"""
    x = a.permute(1, 2, 3, 0).cpu().numpy() * 255
    y = b.permute(1, 2, 3, 0).cpu().numpy() * 255
    return float(abs(x.astype("int32") - y.astype("int32")).mean())



def generate_video(req, spec, session, paths, out_dir="reports/engine", write_video=True,
                   progress=None, cancel=None, options=None, perf=None):
    """一次出片的入口：只管**池政策**（与出图同一条），数值路径全在 `_generate_video`。

    阶段墙钟按发归零（`start_job`），收尾 `settle()` 交还缓存池 —— 与出图同一口径。
    收尾计时与出图同一条（`settle_seconds`）：清池不是免费的。
    """
    session.start_job()
    result = None
    try:
        result = _generate_video(req, spec, session, paths, out_dir=out_dir,
                                 write_video=write_video, progress=progress, cancel=cancel,
                                 options=options, perf=perf)
        return result
    finally:
        t0 = time.perf_counter()
        session.settle()
        settle_seconds = round(time.perf_counter() - t0, 3)
        session.info["settle_seconds"] = settle_seconds
        if isinstance(result, dict) and isinstance(result.get("metrics"), dict):
            result["metrics"]["settle_seconds"] = settle_seconds
        if perf is not None:
            perf.stage("settle", settle_seconds)


def _generate_video(req, spec, session, paths, out_dir, write_video, progress, cancel, options,
                    perf=None):
    """一次出片。返回 {frames, waveform, streams, metrics, paths}；
    `progress(stage, step, total[, seconds])`（第四位 = 本步墙钟，denoise 逐拍给出）。

    阶段机在 `engine/pipeline.py`（出片与出图共用同一份：装载顺序、快照名、LoRA 生命周期、
    TE/DiT 卸载政策）；这里只留出片侧的角色选择、多流算子与出片判据。
    """

    v = validate_video(req, spec)
    require_media_hooks(spec, "prepare_streams", "predict_streams", "decode_video")
    options = dict(options or {})
    options.setdefault("quant", req.quant)
    options.setdefault("attn", req.attn)
    options.setdefault("lora", req.lora)
    # 请求形状进装载 options（足迹感知流式余量钩子的输入；cache_key 白名单不吃它们）
    options.setdefault("width", req.width)
    options.setdefault("height", req.height)
    options.setdefault("frames", req.frames)
    # Plato Keys：条件段 donor 投影的请求级旋钮（家族按 capabilities.plato_keys 验收；
    # 会话资产缓存键吃它 —— plato 请求与目标塔请求不得互用装载资产，见 session.cache_key）
    options.setdefault("plato_key", getattr(req, "plato_key", ""))
    runner = StageRunner(req, spec, session, paths, options=options, progress=progress,
                         perf=perf)
    # 装载顺序按家族声明切（同 image 核心）：meta 骨架家族走"条件先装 TE→编码→卸→再装 DiT"，
    # 默认保留"DiT 先装"（吸收整块骨架 2x 装载瞬态，见 pipeline 模块 docstring）。
    if getattr(spec, "condition_before_dit", False):
        cond = runner.condition(runner.condition_roles())
        runner.load_dit()
    else:
        runner.load_dit()
        cond = runner.condition(runner.condition_roles())

    def run(assets):
        prep = spec.prepare_streams(assets, req, cond, runner.device, runner.dtype)
        session.snapshot("streams")
        # sigma 表按 req.scheduler 分派（家族 `sigmas_by_scheduler` 声明，取不到落回出厂表）：
        # 少步蒸馏格与出厂格共存于一族时，kernel 不变（euler），变的只是表形。
        sigmas_fn = ((spec.sampling.sigmas_by_scheduler or {}).get(req.scheduler)
                     or spec.sampling.sigmas)
        sigmas_v = sigmas_fn(req.steps, v["tokens"], v["shift"])
        sigmas_a = [time_shift_sigma(s, v["shift"], v["shift_audio"]) for s in sigmas_v]
        res = sample_streams(
            lambda i, sig, xs: spec.predict_streams(assets, xs, i, sig, cond, req,
                                                    runner.device, runner.dtype),
            prep["streams"], [sigmas_v, sigmas_a], req.sampler, progress=progress,
            check_determinism=req.check_determinism, device=runner.device, cancel=cancel,
            trace=step_trace(session), step_cache_threshold=v["step_cache_threshold"],
            step_hook=spill_hook(device=runner.device))
        res["sigmas_video"], res["sigmas_audio"], res["meta"] = sigmas_v, sigmas_a, prep["meta"]
        # two-pass（capabilities.two_pass）：首遍采样完就地精修（LoRA 仍在手——与首遍同一副
        # 权重）；钩子换流 + 换 res["meta"]（目标画布 meta，解码侧读它）。
        if bool(getattr(req, "two_pass", False)):
            hook = getattr(spec, "refine_streams", None)
            if hook is None:
                raise EngineError("capability_unsupported",
                                  f"{spec.id} two_pass requested without refine_streams hook")
            t_refine = time.perf_counter()
            refined = hook(assets, res, req, v, runner.device, runner.dtype, runner=runner)
            if refined is not None:
                res["x"] = refined
            if perf is not None:
                perf.stage("two_pass.refine", round(time.perf_counter() - t_refine, 3))
        return res

    res = runner.sampling(run)

    def dec(assets):
        try:
            return spec.decode_video(assets, res["x"], req, runner.device, runner.dtype,
                                     meta=res["meta"])
        except EngineError:
            raise
        except Exception as exc:
            raise EngineError("decode_failed",
                              f"视频/音频解码失败：{type(exc).__name__}: {exc}") from exc

    dec = runner.decode(runner.decode_roles(), dec)
    t_stats = time.perf_counter()
    st = video_stats(dec["frames"], dec["waveform"])
    if perf is not None:
        perf.stage("post.video_stats", time.perf_counter() - t_stats)
    if st["nan"] or st["inf"]:
        raise EngineError("video_nonfinite", f"出片帧含 nan/inf：nan={st['nan']} inf={st['inf']}")
    if st["flat"]:
        worst = max(s["std"] for s in st["channel_stats"])
        raise EngineError("video_flat", f"出片平坦（最大通道 std={worst} < 1e-3）")
    if st["static"]:
        raise EngineError("video_static", "出片逐帧全等（运动量 = 0，模型没有推进画面）")
    if req.audio and st["audio_silent"]:
        raise EngineError("audio_silent", "音轨逐样本全零（流式解码没有出声）")
    frames, waveform = dec["frames"], (dec["waveform"] if req.audio
                                       else torch.zeros_like(dec["waveform"]))
    fps, sample_rate = int(dec["fps"]), int(dec["sample_rate"])


    out_root = Path(out_dir)
    mp4 = None
    mp4_seconds = 0.0
    if write_video:
        out_root.mkdir(parents=True, exist_ok=True)
        # 名字带时间戳 + 撞名递增（outnames，2026-12-23）：同 seed 同几何不再互相覆盖；
        # 显式 out_name 优先（空 = 默认名）。
        mp4 = artifact_path(out_root, req.out_name,
                            f"{req.out_prefix}_{spec.id}_{req.width}x{req.height}x{req.frames}"
                            f"_{req.seed}_{artifact_stamp()}.mp4")
        t_mp4 = time.perf_counter()
        write_mp4(mp4, frames, waveform, fps, sample_rate,
                  provenance_json=provenance.request_json(req))
        mp4_seconds = round(time.perf_counter() - t_mp4, 3)
        if perf is not None:
            perf.stage("post.write_mp4", mp4_seconds)
    latents_pt = None
    if options.get("save_latents"):
        out_root.mkdir(parents=True, exist_ok=True)
        latents_pt = out_root / f"{req.out_prefix}_{spec.id}_latents.pt"
        t_save = time.perf_counter()
        torch.save({"video_rows": res["x"][0].detach().cpu(),
                    "audio_rows": res["x"][1].detach().cpu(),
                    "sigmas_video": res["sigmas_video"], "sigmas_audio": res["sigmas_audio"],
                    "meta": res["meta"]}, latents_pt)
        if perf is not None:
            perf.stage("post.save_latents", time.perf_counter() - t_save)
    # continuation 记录写侧（plan §10.4 Phase 1）：家族可选钩子，mp4 写成功后把尾部潜变量
    # 存进内容寻址记录 store（id = 媒体包哈希）。记录是缓存副产物：失败只 warning 并落
    # metrics，不砸作业（与出处注入同口径；缺记录时下一段 continuation 走 tail 兜底）；
    # 钩子缺席（家族不支持链）= 零行为变化。
    continuation_record, continuation_error = None, None
    save_hook = getattr(spec, "save_continuation", None)
    if save_hook is not None and mp4 is not None:
        t_rec = time.perf_counter()
        try:
            continuation_record = save_hook(runner.assets, req, res, mp4, session.info)
        except Exception as exc:
            continuation_error = f"{type(exc).__name__}: {exc}"
            logger.warning("continuation 记录未存（%s）：%s", mp4.name, exc)
        if continuation_record and continuation_record.get("chain_error"):
            logger.warning("chain-full 拼接失败（%s）：%s", mp4.name,
                           continuation_record["chain_error"])
        if perf is not None:
            perf.stage("post.continuation_record", time.perf_counter() - t_rec)
    # 训练变体 = 家族自报的契约键 assets["variant"]（家族认自己的权重名）。
    # 核心不嗅探文件名：训练变体名是家族知识，核心里出现变体名就是家族知识漏进核心。
    variant = str((runner.assets or {}).get("variant") or "unknown")
    metrics = {
        "family": spec.id, "media": spec.media, "grid": list(v["grid"]), "tokens": v["tokens"],
        "shift": v["shift"], "shift_audio": v["shift_audio"],
        "sigmas_video": [round(float(s), 6) for s in res["sigmas_video"]],
        "sigmas_audio": [round(float(s), 6) for s in res["sigmas_audio"]],
        "steps": req.steps, "cfg": req.cfg, "sampler": req.sampler, "scheduler": req.scheduler,
        "seed": req.seed, "frames": req.frames, "fps": v["fps"],
        "decoded_frames": v["decoded_frames"],
        "frames_rule": spec.video_sampling.get("frames_rule"),
        "anchors": list(v["anchors"]), "keyframe_noise": v["keyframe_noise"],
        "quant": req.quant, "tae": bool(req.tae), "upscale": float(req.upscale),
        "audio": bool(req.audio), "variant": variant,
        "lora": runner.lora_stats,
        **runner.plugin_stats,
        "streams_shape": [list(x.shape) for x in res["x"]],
        "trajectory": res["trajectory"], "step_seconds": res["step_seconds"],
        "mean_step_seconds": res["mean_step_seconds"],
        "first_step_bitwise": res["first_step_bitwise"],
        # TeaCache 步间缓存落账（与出图侧同口径）：跳了几步是省时的证据
        "cache_skipped": res.get("cache_skipped", 0),
        "cache_threshold": res.get("cache_threshold"),
        "peak_bytes": session.info["peak_bytes"], "condition_seconds": round(runner.cond_sec, 3),
        "stage_seconds": session.stage_seconds(),
        # 逐段计时账：出片与出图同一份 span 名（阶段机在 pipeline.py 里打）
        "spans": [dict(item) for item in runner.timing.spans],
        "load_counts": dict(session.info.get("load_counts", {})),
        "promote_counts": dict(session.info.get("promote_counts", {})),
        "residency": dict(session.info.get("residency", {})),
        # 驻留流水账（会话级累积、跨发跨 unload）：装载/升回/落档/卸除/流式/让卡时间线
        "residency_log": list(getattr(session, "residency_log", []) or []),
        "te_freed_bytes": runner.te_freed, "te_residency": runner.te_residency,
        "dit_freed_bytes": runner.dit_freed, "dit_residency": runner.dit_residency,
        "dit_pinned": runner.dit_pinned,
        # partial residency 落账：本发 DiT 常驻块数 K/总组数（None = 本族不走 partial）。
        # `dit_load_mode` 在全常驻/整流两档之外多出 `partial_stream(K/N)`。
        "dit_resident_blocks": session.info.get("dit_resident_blocks"),
        "dit_total_blocks": session.info.get("dit_total_blocks"),
        # pin 预算记账（plan §9 Phase 1）：pinned_bytes/degraded_blocks/bound_limit
        "dit_pin_accounting": session.info.get("dit_pin_accounting"),
        # Plato Keys 落账（metrics 证据）：本发条件走的是哪把 donor 投影 key（None = 目标塔）
        "plato_key": str(getattr(req, "plato_key", "") or "") or None,
        # 装载档落账（与出图侧同一条口径）：核心自动降档的显式证据；None = 本发没走
        # 核心决策（角色没装，或家族流式自管——`stream_roles=()` 排除在决策外）。
        "dit_load_mode": session.info.get("dit_load_mode"),
        "te_load_mode": session.info.get("te_load_mode"),
        "embeds_source": cond.get("embeds_source"),

        "video": st, "decode_meta": dec.get("meta", {}),
        "mp4": str(mp4) if mp4 else None, "mp4_bytes": mp4.stat().st_size if mp4 else 0,
        "mp4_seconds": mp4_seconds,
        "latents_pt": str(latents_pt) if latents_pt else None,
        # continuation 记录落账（plan §10.4 Phase 1）：存成的记录 id/路径，或失败原因
        "continuation_record": continuation_record,
        "continuation_record_error": continuation_error,
        "session": session.info,
    }
    return {"frames": frames, "waveform": waveform, "streams": res["x"], "metrics": metrics,
            "paths": {r: str(p) for r, p in paths.items()}}
