"""two-pass 精修（plan .kilo/plans/1797589013243 §4）：首遍半画布 -> 2x latent 上采样 ->
重噪（强 SDEdit）-> N 步精修 @目标画布。机制住 parts 层，家族只接线（R1）。

口径源 = spike 已验实现（scripts/spike/two_pass_ab.py run_two_pass，报告
reports/h3/two-pass-ab.md §0/§9）：
  · 自实现精修循环（不调 sample_streams）：音频行每步按音频时钟重噪（scale_noise），
    只视频行 Euler 推进；输出音频 = 首遍音频行不变。
  · 重噪 = restart seed（seed+offset）单 CPU generator，先视频后音频两发（确定性自证）。
  · ref 腿钉扎条件行 = 首遍 streams[0] 前 n_cond_v 行原样复用（参考图 VAE 条件行画布无关），
    不重抽噪声；行时间步钉扎与条件行速度置零由 predict_streams 既有机制承接。
  · 目标画布条件 = spec.condition(req.two_pass=False) 重建（layout/indices 按目标画布）。
  · 几何闭环：上采样出口形状 != 规划画布 = 显式拒（不静默降级）。
"""
import dataclasses

import torch

from neolab.errors import EngineError

UPSCALE_FACTOR = 2
REFINE_STEPS = 3
REFINE_SIGMAS = [0.9035, 0.7, 0.4, 0.0]
RESTART_SEED_OFFSET = 1


def _euler_step(x, v, sigma, sigma_next):
    """Euler 步（flow-match 口径），逐位同源 core/sampler.euler_step（fp32 升算再回 dtype）。"""
    dt = (torch.tensor(float(sigma_next), dtype=torch.float32)
          - torch.tensor(float(sigma), dtype=torch.float32))
    return (x.to(torch.float32) + dt * v.to(torch.float32)).to(v.dtype)


def _time_shift_sigma(sigma, from_shift, to_shift):
    """ComfyUI 同款 sigma 平移，同源 core/sampler.time_shift_sigma。"""
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def _unpatchify_rows(video_rows, lt, lh, lw):
    """行表 -> latent [1,24,lt,lh,lw]（decode_video 的逆，minimaxh3 同形）。"""
    from neolab.families.minimaxh3 import VIDEO_CHANNELS
    rows = video_rows.reshape(1, lt, lh // 2, lw // 2, VIDEO_CHANNELS, 1, 2, 2)
    return rows.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, VIDEO_CHANNELS, lt, lh, lw)


def refine_streams(assets, res, req, spec, v, device, dtype, runner=None):
    """核心采样段内调用（LoRA 仍在手）：返回精修后的流，并就地换 res["meta"]。"""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents
    from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
    from neolab.families.minimaxh3 import PATCH

    tp = dict((spec.video_sampling or {}).get("two_pass") or {})
    factor = int(tp.get("upscale_factor", UPSCALE_FACTOR))
    n_refine = int(tp.get("refine_steps", REFINE_STEPS))
    sigmas = [float(s) for s in tp.get("refine_sigmas", REFINE_SIGMAS)]
    offset = int(tp.get("restart_seed_offset", RESTART_SEED_OFFSET))
    if factor != UPSCALE_FACTOR:
        raise EngineError("request_invalid",
                          f"two_pass v1 only supports 2x latent upscale (factor={factor})")
    meta1 = res["meta"]
    streams1 = res["x"]
    lt1, lh1, lw1 = meta1["grid"]
    n_cond_v1 = int(meta1["n_cond_v"])

    # ---- 目标画布条件（layout/indices 重建；embeds 同 prompt 重算即同值）----
    cond2 = spec.condition(assets, dataclasses.replace(req, two_pass=False), device, dtype)
    n_cond_v2 = int(cond2["n_cond_v"])
    if int(cond2["n_cond_a"]) or (n_cond_v1 and n_cond_v2 != n_cond_v1):
        raise EngineError("request_invalid",
                          f"two_pass pinned-row contract broken: n_cond_a={cond2['n_cond_a']} "
                          f"n_cond_v first/target={n_cond_v1}/{n_cond_v2}")

    # ---- 2x latent 上采样（钉扎条件行不进上采样）----
    # 进精修前按当前空闲显存重算 dit 钉扎预算（spike --partial 同口径：同 cache_key
    # 不重载、只重夹 K / 降级块）——首遍留下的流/条件行占着显存，不重夹的话精修激活
    # 一上来就超预算显式 OOM（24G 卡实测：进精修 over_mib≈14.8G 即炸）。
    if runner is not None:
        runner.session.get_assets(spec, runner.paths, options=runner.options,
                                  roles=("dit",))
    target_rows1 = streams1[0][n_cond_v1:]
    latent1 = _unpatchify_rows(target_rows1, lt1, lh1, lw1)
    if runner is None:
        raise EngineError("request_invalid",
                          "two_pass refine needs runner context (session/paths for upscaler)")
    up_assets = runner.session.get_assets(spec, runner.paths, options=runner.options,
                                          roles=("upscaler",))
    if "upscaler" not in up_assets:
        # 可选角色缺件在 resolve_models 里是「跳过不挡」（请求没点名它），但 two-pass
        # 精修离了上采样器走不了 —— 不在这里显式拒，就会以裸 KeyError 炸在采样段后面。
        default = next((r.default for r in spec.roles if r.role == "upscaler"), "")
        raise EngineError(
            "model_not_found",
            f"two_pass refine needs the latent upscaler role (family default {default!r}); "
            "the role is optional at request level, so a missing file skips silently "
            "upstream — fetch it, or run single-pass",
            details={"role": "upscaler"})
    up, (mean, std) = up_assets["upscaler"], up_assets["upscaler_stats"]
    with torch.no_grad():
        latent2 = up(latent1.to(device, torch.float16), (lt1, lh1 * factor, lw1 * factor),
                     mean, std)
    if tuple(latent2.shape) != (1, 24, lt1, lh1 * factor, lw1 * factor):
        raise EngineError("request_invalid",
                          f"two_pass upscaled latents {tuple(latent2.shape)} != planned "
                          f"{(1, 24, lt1, lh1 * factor, lw1 * factor)}")

    # ---- 重噪（强 SDEdit）：restart seed 单 CPU generator，先视频后音频 ----
    restart_seed = (int(req.seed) + offset) % (2 ** 64)
    gen = torch.Generator(device).manual_seed(restart_seed)
    latent2f = latent2.to(device, torch.float32)
    video_noise = torch.randn(latent2f.shape, generator=gen, device=device,
                              dtype=torch.float32)
    sigma0 = sigmas[0]
    x0 = (1.0 - sigma0) * latent2f + sigma0 * video_noise
    video_rows = patchify_video_latents(x0, PATCH)
    audio_clean = streams1[1]                       # 首遍音频行原样携带
    audio_noise = torch.randn(audio_clean.shape, generator=gen, device=device,
                              dtype=torch.float32)
    prefix_v = streams1[0][:n_cond_v1] if n_cond_v1 else None

    # ---- N 步精修（音频每步重噪、只视频 Euler 推进）----
    audio_sigmas = [_time_shift_sigma(s, float(v["shift"]), float(v["shift_audio"]))
                    for s in sigmas]
    audio_sched = MiniMaxH3Scheduler(shift=float(v["shift_audio"]))
    audio_sched.set_timesteps(device=device, sigmas=[1.0] + audio_sigmas)
    audio_ts = audio_sched.timesteps                # 执行从 index 1 起
    with torch.no_grad():
        for i in range(n_refine):
            audio_rows = audio_sched.scale_noise(audio_clean, float(audio_ts[i + 1]),
                                                 audio_noise)
            v_in = torch.cat([prefix_v, video_rows], 0) if prefix_v is not None else video_rows
            pred_v, _ = spec.predict_streams(assets, [v_in, audio_rows], i,
                                             [sigmas[i], audio_sigmas[i]], cond2, req,
                                             device, dtype)
            v_pred = pred_v[prefix_v.shape[0]:] if prefix_v is not None else pred_v
            video_rows = _euler_step(video_rows, v_pred, sigmas[i], sigmas[i + 1])
    final_v = torch.cat([prefix_v, video_rows], 0) if prefix_v is not None else video_rows

    res["meta"] = {"grid": cond2["grid"], "num_audio": cond2["num_audio"],
                   "n_cond_v": n_cond_v2, "n_cond_a": int(cond2["n_cond_a"]),
                   "anchors": (), "refs": [], "keyframe_noise": cond2["keyframe_noise"],
                   "video_rows": int(video_rows.shape[0]),
                   "audio_rows": int(audio_clean.shape[0]),
                   # 首遍行表落账（harness two_pass_smoke 首遍 parity 硬门读它；
                   # latents 存档序列化 meta，CPU 张量不入卡）
                   "two_pass_first": {"video_rows": streams1[0].detach().cpu(),
                                      "audio_rows": streams1[1].detach().cpu()}}
    return [final_v, audio_clean]