"""M2/M4 心跳渲染驱动（spike，不进门禁）：进程内 MiniMax-H3 t2va 生成，零 ComfyUI import。

组件全部来自公开库：diffusers MiniMaxH3* + comfy_kitchen eager dequant。
文本条件 v1 用随机 embedding（TE 权重加载是后续里程碑），
目的是打通 DiT + 双流 scheduler + 视频/音频 VAE + mp4 封装。

S3 拆分（docs/architecture.md §5 债 6「驱动混进库」）：口径常量与 sigma 数学在
`neolab.parts.h3.sigmas`，本文件只留驱动。旧路径 `neolab.render_h3` 的 shim 保留到 S4。

用法：
  python scripts/spike/m2_m4_heartbeat.py --out reports/h3/heartbeat.mp4
"""
import argparse
import inspect
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from neolab.parts.h3.sigmas import (AUDIO_TAG, AUDIO_VAE, CKPT, FPS, PATCH,  # noqa: E402
                                    PIXEL_MEAN, PIXEL_STD, SAMPLE_RATE, TEXT_LEN,
                                    VIDEO_TAG, VIDEO_VAE)
from neolab.parts.h3.dit import (attach_block_streaming, attach_qt_streaming,  # noqa: E402
                                 load_transformer, move_qt_weights)
from neolab.parts.h3.vae import load_audio_vae, load_video_vae  # noqa: E402

from diffusers.modular_pipelines.minimax_h3.before_denoise import (  # noqa: E402
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
    patchify_video_latents,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import audio_latent_num_frames  # noqa: E402
from diffusers.schedulers import MiniMaxH3Scheduler  # noqa: E402


def comfy_simple_sigmas(steps, shift=12.0, table=1000):
    """复刻 ComfyUI BasicScheduler('simple')：从 shift 后的 1000 步表均匀取值。"""
    u = torch.arange(1, table + 1, dtype=torch.float64) / table
    tab = shift * u / (1.0 + (shift - 1.0) * u)
    ss = table / steps
    out = [float(tab[-(1 + int(x * ss))]) for x in range(steps)]
    out.append(0.0)
    return out


def time_shift_sigma(sigma, from_shift, to_shift):
    """ComfyUI 同款 sigma 平移：σ' = s2·b/(1+(s2-1)b)，b 为 s1 域的反演底。"""
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


@torch.no_grad()
def denoise(steps, height, width, frames, seed, out, device="cuda", prompt=None, int8=False,
            ckpt=None, latent_frames=None, parity=False, ts_mode="t", loras=(), lora_scale=1.0,
            bake_loras=(), upscale=0.0, tae=False):
    t0 = time.time()
    torch.manual_seed(seed)
    ckpt = ckpt or CKPT

    latent_h, latent_w = height // 16, width // 16  # VAE 空间 16x 下采样，再按 patch 2 打包
    latent_t = latent_frames or ((frames - 1) // 4 + 1)
    num_audio = audio_latent_num_frames(frames)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    if prompt:
        import hashlib

        from neolab.parts.h3.te import (attach_layer_streaming, encode_prompt,
                                    free_text_encoder, load_text_encoder, load_tokenizer)

        key = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]
        cache = os.path.join("reports", "embeds", key + ".pt")
        if os.path.exists(cache):
            text_embeds = torch.load(cache, map_location="cpu")["embeds"]
            print(f"[{time.time()-t0:.0f}s] prompt embeds from cache ({text_embeds.shape[1]} tokens)")
        else:
            tokenizer = load_tokenizer()
            print(f"[{time.time()-t0:.0f}s] tokenizer loaded; encoding prompt")
            te, _ = load_text_encoder()
            print(f"[{time.time()-t0:.0f}s] text encoder loaded")
            attach_layer_streaming(te, device=device, buffer_device="cpu")
            text_embeds, _ = encode_prompt(te, tokenizer, prompt, device=device)
            print(f"[{time.time()-t0:.0f}s] prompt encoded: {text_embeds.shape[1]} tokens")
            free_text_encoder(te)
            del tokenizer
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            torch.save({"embeds": text_embeds.cpu()}, cache)
    else:
        text_embeds = torch.randn(1, TEXT_LEN, 5120, generator=gen) * 0.02
    num_text = text_embeds.shape[1]

    model, _ = load_transformer(ckpt, device="cpu", dtype=torch.bfloat16, int8=int8)
    print(f"[{time.time()-t0:.0f}s] transformer loaded ({'int8' if int8 else 'bf16'})")

    if bake_loras:
        from neolab.parts.h3.lora import bake_lora

        for lp in bake_loras:
            merged, replaced, unmapped = bake_lora(model, lp, scale=lora_scale)
            name = lp.replace("\\", "/").rsplit("/", 1)[-1]
            print(f"[{time.time()-t0:.0f}s] baked lora {name}: {merged} weights, "
                  f"{replaced} overrides, {len(unmapped)} unmapped")
            if unmapped:
                print("   unmapped sample:", unmapped[:3])

    if loras:
        from neolab.parts.h3.lora import apply_lora

        for lp in loras:
            patched, replaced, unmapped = apply_lora(model, lp, scale=lora_scale, device=device)
            name = lp.replace("\\", "/").rsplit("/", 1)[-1]
            print(f"[{time.time()-t0:.0f}s] lora {name}: {patched} branches, "
                  f"{replaced} overrides, {len(unmapped)} unmapped")
            if unmapped:
                print("   unmapped sample:", unmapped[:3])

    # root 模块常驻 GPU（~100MB），50+2 个 block 逐块流式（单块 bf16 ~1.2GB / int8 ~0.6GB）
    for name, child in list(model.named_children()):
        if name not in ("transformer_blocks", "token_refiner", "norm_out"):
            child.to(device)
            if int8:
                move_qt_weights(child, device)
    if int8:
        attach_qt_streaming(model, device=device, buffer_device="cpu")
    else:
        attach_block_streaming(model, buffer_device="cpu")

    vae = None if tae else load_video_vae(VIDEO_VAE, device=device)
    audio_vae = load_audio_vae(AUDIO_VAE, device=device)
    print(f"[{time.time()-t0:.0f}s] vaes loaded; baseline VRAM "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    if not parity:
        sched = MiniMaxH3Scheduler(shift=12.0)
        audio_sched = MiniMaxH3Scheduler(shift=3.0)
        sched.set_timesteps(steps, device=device)
        audio_sched.set_timesteps(steps, device=device)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    text_tags = torch.ones(num_text, dtype=torch.long)
    position_ids, token_tags, video_idx, audio_idx, text_idx, n_cond_v, n_cond_a = (
        MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            text_tags, latent_t, latent_h, latent_w, num_audio, PATCH, 2,
            AUDIO_TAG, VIDEO_TAG))

    # 与 ComfyUI 同源噪声：同一 CPU generator，先视频 [1,24,T,H,W]，再音频 [1,32,2,T]
    video_rows = patchify_video_latents(
        torch.randn(1, 24, latent_t, latent_h, latent_w, generator=gen), PATCH).to(device)
    if parity:
        audio_rows = torch.randn(1, 32, 2, num_audio, generator=gen)
        audio_rows = audio_rows.permute(0, 2, 3, 1).reshape(-1, 32).to(device)
    else:
        audio_rows = torch.randn(num_audio * 2, 32, generator=gen).to(device)

    layout = {
        "position_ids": position_ids.float().to(device),
        "token_tags": token_tags.to(device),
        "video_indices": video_idx.to(device),
        "audio_indices": audio_idx.to(device),
        "text_indices": text_idx.to(device),
    }
    fwd_params = set(inspect.signature(model.forward).parameters)
    layout_kwargs = {k: v for k, v in layout.items() if k in fwd_params}

    if parity:
        sigmas_v = comfy_simple_sigmas(steps, shift=12.0)
        sigmas_a = [time_shift_sigma(s, 12.0, 3.0) for s in sigmas_v]
        print("parity sigmas_v:", [round(s, 4) for s in sigmas_v])
        step_plan = list(range(len(sigmas_v) - 1))
    else:
        plans = [
            MiniMaxH3SetTimestepsStep.build_row_timesteps(
                video_idx, audio_idx, n_cond_v, n_cond_a, num_text,
                float(t), float(ta), 0.0, 1.0)
            for t, ta in zip(sched.timesteps, audio_sched.timesteps)
        ]
        step_plan = list(enumerate(zip(sched.timesteps, audio_sched.timesteps)))

    if parity:
        for i in step_plan:
            sv, svn = sigmas_v[i], sigmas_v[i + 1]
            sa, san = sigmas_a[i], sigmas_a[i + 1]
            unique_ts, ts_indices = MiniMaxH3SetTimestepsStep.build_row_timesteps(
                video_idx, audio_idx, n_cond_v, n_cond_a, num_text,
                float(sv if ts_mode == "sigma" else 1.0 - sv),
                float(sa if ts_mode == "sigma" else 1.0 - sa), 0.0, 1.0)
            vp, ap = model(
                hidden_states=video_rows[None].to(torch.bfloat16),
                audio_hidden_states=audio_rows[None].to(torch.bfloat16),
                encoder_hidden_states=text_embeds.to(device, torch.bfloat16),
                timestep=unique_ts.to(device),
                timestep_indices=ts_indices.to(device),
                return_dict=False,
                **layout_kwargs,
            )
            # 官方约定：x0 = x + (1-t)·v 且 t = 1-σ ⇒ 更新为 x + (σ-σ_next)·v
            video_rows = video_rows + (sv - svn) * vp[0].float()
            audio_rows = audio_rows + (sa - san) * ap[0].float()
            print(f"[{time.time()-t0:.0f}s] step {i + 1}/{len(step_plan)} peak_vram "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    else:
        for i, (t, ta) in step_plan:
            unique_ts, ts_indices = plans[i]
            vp, ap = model(
                hidden_states=video_rows[None].to(torch.bfloat16),
                audio_hidden_states=audio_rows[None].to(torch.bfloat16),
                encoder_hidden_states=text_embeds.to(device, torch.bfloat16),
                timestep=unique_ts.to(device),
                timestep_indices=ts_indices.to(device),
                return_dict=False,
                **layout_kwargs,
            )
            video_rows = sched.step(vp[0].float(), t, video_rows, return_dict=False)[0]
            audio_rows = audio_sched.step(ap[0].float(), ta, audio_rows, return_dict=False)[0]
            print(f"[{time.time()-t0:.0f}s] step {i + 1}/{len(plans)} peak_vram "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

    # unpatchify（官方 permute 逻辑）+ decode
    print(f"final latent std: video {video_rows.std().item():.4f}, "
          f"audio {audio_rows.std().item():.4f}")
    torch.save({"video_rows": video_rows.cpu(), "audio_rows": audio_rows.cpu()},
               out.replace(".mp4", "_latents.pt"))
    rows = video_rows.reshape(1, latent_t, latent_h // 2, latent_w // 2, 24, 1, 2, 2)
    latents = rows.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(
        1, 24, latent_t, latent_h, latent_w)

    if upscale:
        from neolab.parts.h3.upscaler import latent_stats, load_upscaler

        mean, std = latent_stats(device=device)
        size = (latent_t, int(round(latent_h * upscale)), int(round(latent_w * upscale)))
        latents = load_upscaler(device=device)(latents.to(device, torch.float16),
                                               size, mean, std)
        print(f"[{time.time()-t0:.0f}s] latent upscaled -> {tuple(latents.shape)}")
    if tae:
        from neolab.parts.h3.tae import decode_video, load_tae

        # taeh3 吃归一化 latent，输出已在 [0,1]，不套像素层的 mean/std 变换
        video = decode_video(load_tae(device=device), latents.to(device, torch.float16))
        print(f"[{time.time()-t0:.0f}s] taeh3 preview -> {tuple(video.shape)}")
    else:
        mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
        with torch.autocast("cuda", dtype=torch.float16):
            frames_px = vae.decode(latents.to(device, torch.float16) * std + mean,
                                   return_dict=False)[0]
        video = (frames_px.float()
                 * torch.tensor(PIXEL_STD, device=device).view(1, -1, 1, 1, 1)
                 + torch.tensor(PIXEL_MEAN, device=device).view(1, -1, 1, 1, 1)).clamp(0, 1)

    a_mean = torch.tensor(audio_vae.config.latents_mean, device=device).view(1, -1, 1)
    a_std = torch.tensor(audio_vae.config.latents_std, device=device).view(1, -1, 1)
    waveform = audio_vae.decode(
        audio_rows.reshape(2, num_audio, 32).permute(0, 2, 1) * a_std + a_mean,
        return_dict=False)[0].float().permute(1, 0, 2)[0]

    write_mp4(out, video[0], waveform, FPS, SAMPLE_RATE)
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"[{time.time()-t0:.0f}s] done -> {out}; peak VRAM {peak:.1f} GiB")
    return peak


def write_mp4(path, video_chw, waveform, fps, sample_rate):
    """video_chw: (3, T, H, W) in [0,1]；waveform: (2, samples)。pyav 内置 x264+aac。"""
    import av

    frames = (video_chw.permute(1, 2, 3, 0).cpu().numpy() * 255).astype("uint8")
    h, w = frames.shape[1], frames.shape[2]
    n_samples = waveform.shape[-1]
    stereo = waveform.permute(1, 0).cpu().numpy()  # (samples, 2)
    samples = np.zeros((n_samples, 2), dtype=np.int16)
    samples[:, 0] = np.clip(stereo[:, 0], -1, 1) * 32767
    samples[:, 1] = np.clip(stereo[:, 1], -1, 1) * 32767

    with av.open(path, "w") as container:
        vstream = container.add_stream("libx264", rate=fps)
        vstream.width, vstream.height, vstream.pix_fmt = w, h, "yuv420p"
        astream = container.add_stream("aac", rate=sample_rate)
        astream.layout = "stereo"
        for f in frames:
            frame = av.VideoFrame.from_ndarray(f, format="rgb24")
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
            frame.sample_rate = sample_rate
            for packet in astream.encode(frame):
                container.mux(packet)
        for packet in astream.encode():
            container.mux(packet)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="reports/h3/heartbeat.mp4")
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--frames", type=int, default=17)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompt", default=None, help="文本提示；缺省用随机 embedding 心跳")
    p.add_argument("--int8", action="store_true", help="权重留在 int8 域走 GPU int8 GEMM")
    p.add_argument("--ckpt", default=None, help="覆盖 DiT 检查点路径")
    p.add_argument("--latent-frames", type=int, default=None,
                   help="覆盖视频 latent 帧数（对标 ComfyUI 17k+5 帧网格时用）")
    p.add_argument("--parity", action="store_true",
                   help="ComfyUI 同源噪声 + simple sigma 表 + audio 派生网格（SSIM 对标用）")
    p.add_argument("--ts-mode", choices=("t", "sigma"), default="t",
                   help="transformer 时间步约定：t=1-sigma 或直接 sigma")
    p.add_argument("--lora", action="append", default=[], help="LoRA safetensors（可多次）")
    p.add_argument("--lora-scale", type=float, default=1.0, help="LoRA 强度")
    p.add_argument("--bake-lora", action="append", default=[],
                   help="合并进基权重的 LoRA（合并后基权重离开 int8 量化域）")
    p.add_argument("--upscale", type=float, default=0.0,
                   help="latent 空间上采样倍数（2=2x，latent upscaler 后再整体解码）")
    p.add_argument("--tae", action="store_true",
                   help="taeh3 预览解码：跳过视频 VAE（省显存与解码时间）")
    a = p.parse_args()
    denoise(a.steps, a.height, a.width, a.frames, a.seed, a.out,
            prompt=a.prompt, int8=a.int8, ckpt=a.ckpt, latent_frames=a.latent_frames,
            parity=a.parity, ts_mode=a.ts_mode, loras=a.lora, lora_scale=a.lora_scale,
            bake_loras=a.bake_lora, upscale=a.upscale, tae=a.tae)


if __name__ == "__main__":
    main()

