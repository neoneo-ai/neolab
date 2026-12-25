"""出图核心（M6-P1）：条件 -> 潜变量 -> 采样 -> 解码 -> PNG。家族中立，只调 spec 钩子。

出图判据（G5）在核心里做两条硬校验：出图必须有限（nan/inf = `image_nonfinite`）、
必须非平坦（平坦 = `image_flat`）。语义判据（同 seed 换 prompt 画面变、逐位可复现）
由 `scripts/m6_engine_smoke.py` 与测试侧判定，核心只把 `first_step_bitwise` 与轨迹记录下来。
"""
import logging
import time
from pathlib import Path

import torch

from neolab.core import provenance
from neolab.core.outnames import artifact_path, artifact_stamp
from neolab.core.pipeline import StageRunner, step_trace
from neolab.core.sampler import sample
from neolab.core.schema import validate
from neolab.core.spill_watch import spill_hook
from neolab.families.base import EngineError

logger = logging.getLogger(__name__)


def image_stats(img):
    """像素张量 [1,C,H,W]（值域 [-1,1]）-> 逐通道统计 + 平坦判定（与已验脚本同口径）。"""
    f = img.detach().float()
    ch = f.shape[1]
    ch_stats = [{"mean": round(float(f[0, c].mean()), 6), "std": round(float(f[0, c].std()), 6),
                 "min": round(float(f[0, c].min()), 6), "max": round(float(f[0, c].max()), 6)}
                for c in range(ch)]
    return {"shape": list(f.shape), "nan": int(torch.isnan(f).sum()),
            "inf": int(torch.isinf(f).sum()),
            "rms": round(float(f.square().mean().sqrt()), 6),
            "channel_stats": ch_stats,
            "flat": bool(max(s["std"] for s in ch_stats) < 1e-3)}


def to_uint8(img):
    ch = img.shape[1]
    arr = img[0, :ch].permute(1, 2, 0).clamp(-1, 1).float()
    return ((arr + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()


def mean_abs_pixel_diff(a, b):
    """同 seed 换 prompt 的画面差（0-255 尺度的逐像素平均绝对差）。"""
    return float(abs(a.astype("int32") - b.astype("int32")).mean())


def generate(req, spec, session, paths, out_dir="reports/engine", write_png=True,
             progress=None, cancel=None, options=None, perf=None):
    """一次出图的入口：只管**池政策**，数值路径全在 `_generate_image`。

    池政策（M21）：一发内卸角色不 `empty_cache()`（CUDA 段留给下一阶段与下一发复用），
    收尾统一 `session.settle()` 把空池交还操作系统 —— 出图失败/取消也要走到这里，
    所以是 `finally`（共享卡上把几 GiB 空池留在引擎进程里，Studio 的显存门禁就会看漏）。
    阶段墙钟按发归零（`start_job`）：常驻会话连发时 `stage_seconds` 只吃这一发的快照。

    收尾也计时（`metrics.settle_seconds`）：清池不是免费的 —— 峰值越高、段越多，
    `empty_cache()` 越贵（bf16 档 19.7 GiB 峰值实测能吃掉整发的 2 s 量级）。
    这笔账以前落在"墙钟 - 阶段和"的残差里，现在有名有姓。
    """
    session.start_job()
    result = None
    try:
        result = _generate_image(req, spec, session, paths, out_dir=out_dir,
                                 write_png=write_png, progress=progress, cancel=cancel,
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


def _generate_image(req, spec, session, paths, out_dir, write_png, progress, cancel, options,
                    perf=None):
    """出图主体：条件 -> 潜变量 -> 采样 -> 解码 -> PNG。家族中立，只调 spec 钩子。

    返回 {image(uint8), latent, metrics, paths}；`progress(stage, step, total[, seconds])`
    （第四位 = 本步墙钟，denoise 逐拍给出）。
    阶段机在 `engine/pipeline.py`（出图与出片共用）；这里只留出图侧的角色选择、算子与判据。
    出图判据（G5）在核心里做两条硬校验：出图必须有限（nan/inf = `image_nonfinite`）、

    必须非平坦（平坦 = `image_flat`）。语义判据（同 seed 换 prompt 画面变、逐位可复现）
    由 `scripts/m6_engine_smoke.py` 与测试侧判定，核心只把 `first_step_bitwise` 与轨迹记录下来。
    """

    v = validate(req, spec)
    options = dict(options or {})
    # 请求形状进装载 options（足迹感知钩子的输入：流式余量 / 预算 advisory 瞬态项；
    # cache_key 白名单不吃它们——与出片侧同口径，core/video.py）
    options.setdefault("width", req.width)
    options.setdefault("height", req.height)
    runner = StageRunner(req, spec, session, paths, options=options, progress=progress,
                         loras=v["lora"], perf=perf)
    # 角色集（含"无参考不装 VAE"的显存账）由家族声明，阶段机裁剪。装载顺序按家族声明切：
    # meta 骨架家族（condition_before_dit=True）走"条件先装 TE→编码→卸→再装 DiT"，
    # 避免 DiT+TE 同驻顶高峰值；默认保留"DiT 先装"（吸收整块骨架 2x 装载瞬态，见 pipeline）。
    if getattr(spec, "condition_before_dit", False):
        cond = runner.condition(runner.condition_roles())
        runner.load_dit()
    else:
        runner.load_dit()
        cond = runner.condition(runner.condition_roles())

    def run(assets):
        x = spec.prepare_latent(assets, req, cond, runner.device, runner.dtype)
        sigmas = spec.sampling.sigmas(req.steps, spec.latent.tokens(req.height, req.width),
                                      v["shift"])
        res = sample(lambda xx, s: spec.predict(assets, xx, s, cond, req, runner.device,
                                                runner.dtype),
                     x, sigmas, req.sampler, progress=progress,
                     check_determinism=req.check_determinism, device=runner.device,
                     cancel=cancel, trace=step_trace(session), seed=req.seed,
                     step_cache_threshold=v["step_cache_threshold"],
                     step_hook=spill_hook(device=runner.device))
        res["sigmas"] = sigmas
        return res

    res = runner.sampling(run)
    t_decode = time.perf_counter()
    dec = runner.decode(runner.decode_roles(),
                        lambda assets: spec.decode(assets, res["x"], req, runner.device,
                                                   runner.dtype))
    t_stats = time.perf_counter()
    st = image_stats(dec)
    if st["nan"] or st["inf"]:
        raise EngineError("image_nonfinite", f"出图含 nan/inf：nan={st['nan']} inf={st['inf']}")
    if st["flat"]:
        worst = max(s["std"] for s in st["channel_stats"])
        raise EngineError("image_flat", f"出图平坦（最大通道 std={worst} < 1e-3）")
    t_conv = time.perf_counter()
    arr = to_uint8(dec)
    t_done = time.perf_counter()
    # 快照只打在阶段边界上、且不强制同步：解码是真 GPU 活，可能拖到后面的同步点才落地。
    # 这里把"解码调用 / 统计判据 / 转 uint8（含一次 GPU→CPU 同步）"三段各自计时，
    # 免得整发的残差里混着几秒不知名的 GPU 尾巴（bf16 档量出来过 5 s 级的残差）。
    post_seconds = {"decode_call": round(t_stats - t_decode, 3),
                    "image_stats": round(t_conv - t_stats, 3),
                    "to_uint8": round(t_done - t_conv, 3)}
    if perf is not None:
        for seg, seconds in post_seconds.items():
            perf.stage(f"post.{seg}", seconds)
    png = None
    png_seconds = 0.0
    if write_png:
        from PIL import Image
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        # 名字带时间戳 + 撞名递增（outnames，2026-12-23）：同 seed 同几何不再互相覆盖；
        # 显式 out_name 优先（空 = 默认名）。
        png = artifact_path(out, req.out_name,
                            f"{req.out_prefix}_{spec.id}_{req.width}x{req.height}_{req.seed}_{artifact_stamp()}.png")
        t_png = time.perf_counter()
        img = Image.fromarray(arr, mode="RGBA" if arr.shape[2] == 4 else "RGB")
        try:
            # 出处内嵌（provenance）：request JSON 进 PNG 文本 chunk，产物旁不再有 sidecar
            img.save(png, pnginfo=provenance.png_info(req))
        except Exception as exc:
            logger.warning("PNG 出处内嵌失败（产物照常落盘）：%s", exc)
            img.save(png)
        # 产物落盘也计时：一行 PNG 编码 + 写盘在小图上几十毫秒，大图上是秒级（口径不混进 decode）
        png_seconds = round(time.perf_counter() - t_png, 3)
        if perf is not None:
            perf.stage("post.png", png_seconds)
    metrics = {
        "family": spec.id, "grid": list(v["grid"]), "tokens": v["tokens"],
        "shift": v["shift"], "sigmas": [round(float(s), 6) for s in res["sigmas"]],
        "steps": req.steps, "cfg": req.cfg, "sampler": req.sampler,
        "scheduler": req.scheduler, "seed": req.seed,
        "quant": req.quant, "attn": req.attn,
        "trajectory": res["trajectory"], "step_seconds": res["step_seconds"],
        "mean_step_seconds": res["mean_step_seconds"],
        "first_step_bitwise": res["first_step_bitwise"],
        # TeaCache 步间缓存落账：跳了几步是省时的证据（off 时 skipped=0、threshold=None）
        "cache_skipped": res.get("cache_skipped", 0),
        "cache_threshold": res.get("cache_threshold"),
        "peak_bytes": session.info["peak_bytes"], "condition_seconds": round(runner.cond_sec, 3),
        # 条件缓存命中账（家族声明 `condition_cache_key` 才有）：True = 本发跳过 TE 升回/
        # 编码/落档整段，condition_seconds 只剩缓存升回（~ms）
        "cond_cache_hit": runner.cond_cache_hit,
        # 逐阶段墙钟（秒，M21）：由阶段快照时间戳差分出 —— "装载到底吃多少秒"从此有据
        "stage_seconds": session.stage_seconds(),
        # 逐段计时账（阶段机打的 span）：比 stage_seconds 多出「释放 / 清池」这两段
        # 以前藏在"墙钟 − 阶段和"残差里的时间；顺序就是流水线顺序。
        "spans": [dict(item) for item in runner.timing.spans],
        "load_counts": dict(session.info.get("load_counts", {})),
        "promote_counts": dict(session.info.get("promote_counts", {})),
        "residency": dict(session.info.get("residency", {})),
        # 驻留流水账（会话级累积、跨发跨 unload）：装载/升回/落档/卸除/流式/让卡时间线
        "residency_log": list(getattr(session, "residency_log", []) or []),
        "te_freed_bytes": runner.te_freed,
        "te_residency": runner.te_residency, "te_pinned": runner.te_pinned,
        "dit_freed_bytes": runner.dit_freed,
        "dit_residency": runner.dit_residency, "dit_pinned": runner.dit_pinned,
        # 装载档落账（自动降档的显式证据）："resident" = 整副驻卡 / "block_stream" =
        # 块级流式 / None = 本发没走核心决策（角色没装或家族流式自管）。与 residency 的
        # "政策/落档分离"同构：降档不静默，metrics 账里看得见（响应 JSON / 作业快照）。
        "dit_load_mode": session.info.get("dit_load_mode"),
        "te_load_mode": session.info.get("te_load_mode"),
        "lora": runner.lora_stats,
        # 请求面插件账（通用 splat；图像家族当前不声明插件 = 零键）
        **runner.plugin_stats,

        "image": st, "png": str(png) if png else None,

        "png_bytes": png.stat().st_size if png else 0,
        "png_seconds": png_seconds, "post_seconds": post_seconds,
        "latent_shape": list(res["x"].shape),
        "session": session.info,
    }
    return {"image": arr, "latent": res["x"], "metrics": metrics,
            "paths": {r: str(p) for r, p in paths.items()}}
