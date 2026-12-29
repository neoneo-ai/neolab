"""在 ComfyUI 环境跑参考 B 的 KSampler，导出最终潜变量与 sigmas，供逐位对账。

参考工作流（取自 2026-11-23_00001_.png 元数据）：
  UNETLoader qwen_image_2.1_int8_convrot / CLIPLoader qwen3vl_8b_int8 (type=qwen_image)
  VAELoader qwen_image_2.1_vae_bf16 / EmptyLatentImage 1024x576
  KSampler euler/simple 25 步 cfg 1.0 seed 226815474809770250 prompt 古装美女

用法（在 ComfyUI 的 python 下跑；NEO_COMFY_ROOT 指到 ComfyUI 根）：
  <comfy-python>.exe reports/images/_comfy_e2e_refB.py [refA|<权重路径>]
产物：engine/reports/_comfy_latents_refB.pt（refA 为 _comfy_latents_refA.pt；传权重路径为 bf16 变体）
"""
import os
import sys
from pathlib import Path

import torch

COMFY = os.environ.get("NEO_COMFY_ROOT", "").strip()
if not COMFY:
    raise SystemExit("NEO_COMFY_ROOT not set: point it at the ComfyUI root (comfy package lives there)")
sys.path.insert(0, COMFY)

import comfy.model_management as mm  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.sd  # noqa: E402

# 模型根派生（可移植，不写死盘符）；产物落 engine/reports/（gitignore 在册）。
_REPO_ROOT = Path(__file__).resolve().parents[3]
_MODEL_ROOT = Path(os.environ.get("NEO_MODEL_ROOT", "").strip() or (_REPO_ROOT / "models"))
_REPORTS = Path(__file__).resolve().parents[1]
DIT = str(_MODEL_ROOT / "diffusion_models" / "QwenImage2.1" / "qwen_image_2.1_int8_convrot.safetensors")
TE = str(_MODEL_ROOT / "text_encoders" / "qwen3vl_8b_int8_convrot.safetensors")
SEED = 226815474809770250
PROMPT = "古装美女"
LATENT_SHAPE = (1, 64, 36, 64)  # Q21 空间下采样 16：576/16 x 1024/16
OUT = str(_REPORTS / "_comfy_latents_refB.pt")
ARG = sys.argv[1] if len(sys.argv) > 1 else ""
if ARG == "refA":  # 参考 A：864x1280 竖图（1280/16 x 864/16），同模型同采样口径
    SEED, PROMPT, LATENT_SHAPE = 3661503154834421156, "中国美女", (1, 64, 80, 54)
    OUT = str(_REPORTS / "_comfy_latents_refA.pt")
    if len(sys.argv) > 2:  # refA + 权重路径 = 参考侧 bf16 对照
        DIT = sys.argv[2]
        OUT = str(_REPORTS / "_comfy_latents_refA_bf16.pt")
elif ARG:  # 传权重路径即换参考侧变体（bf16 对照用）
    DIT = ARG
    OUT = str(_REPORTS / "_comfy_latents_refB_bf16.pt")


def main():
    patcher = comfy.sd.load_diffusion_model(DIT)
    clip = comfy.sd.load_clip(ckpt_paths=[TE], embedding_directory=None,
                              clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
    mm.load_models_gpu([patcher])
    cond = clip.encode_from_tokens(clip.tokenize(PROMPT), return_dict=True)
    print(f"cond={tuple(cond['cond'].shape)} rms={float(cond['cond'].float().pow(2).mean().sqrt()):.5f}")
    cond_pair = [(cond["cond"], {})]  # KSampler 的 cond 列表格式 (cross_attn, extra)

    latent = torch.zeros(*LATENT_SHAPE, device="cuda")
    ks = comfy.samplers.KSampler(patcher, steps=25, device="cuda",
                                 sampler="euler", scheduler="simple", denoise=1.0)
    sigmas = [round(float(s), 6) for s in ks.sigmas.cpu()]
    print("sigmas:", sigmas)
    noise = comfy.sample.prepare_noise(latent, SEED)
    print(f"noise rms={float(noise.pow(2).mean().sqrt()):.6f}")
    traj = []
    steps = []
    layers = {}

    def save_layer(key, inp=False):
        def hook(_m, i, o):
            val = (o[0] if isinstance(o, tuple) else o)
            layers[key] = val.float().cpu()
            if inp and len(i) > 0:
                layers[key + "_in"] = i[0].float().cpu()
        return hook

    dit = patcher.model.diffusion_model
    hooks = [dit.time_text_embed.register_forward_hook(save_layer("temb")),
             dit.modulation.register_forward_hook(save_layer("modulation")),
             dit.transformer_blocks[0].register_forward_hook(save_layer("block0")),
             dit.transformer_blocks[0].attn.to_v.register_forward_hook(save_layer("v"))]

    def cb(step, denoised, x, total):
        traj.append([round(float(x.pow(2).mean().sqrt()), 6),
                     round(float(denoised.pow(2).mean().sqrt()), 6)])
        steps.append({"x": x.float().cpu(), "x0": denoised.float().cpu()})

    out = ks.sample(noise, cond_pair, cond_pair, 1.0, latent_image=latent,
                    disable_pbar=True, callback=cb)
    print("traj [x_rms, x0_rms]:", traj)
    torch.save({"latents": out.float().cpu(), "sigmas": sigmas, "traj": traj, "steps": steps,
                "layers": layers, "noise": noise.float().cpu(),
                "cond": cond["cond"].float().cpu()}, OUT)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
