"""M4 预览/放大质量检查：同一收敛 latent 的 taeh3 预览 vs 整体 VAE 解码（逐帧 SSIM）。

2 步的 latent 不收敛（解码出来是网格），所以这条检查必须用 8 步的 latent。
用法：python scripts/m4_preview_check.py reports/m4_up2x_8_latents.pt
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import av
import numpy as np
import torch
import torchvision.io

from compare_video import ssim
from neolab.parts.h3.tae import decode_video, load_tae
from neolab.parts.h3.upscaler import latent_stats
from neolab.parts.h3.vae import load_video_vae
from neolab.parts.h3.sigmas import PIXEL_MEAN, PIXEL_STD, VIDEO_VAE

rows = torch.load(sys.argv[1] if len(sys.argv) > 1 else "reports/m4_up2x_8_latents.pt",
                  map_location="cpu")["video_rows"].float()
t, h, w = 5, 16, 30
z = rows.reshape(1, t, h // 2, w // 2, 24, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(
    1, 24, t, h, w)
device = "cuda"
mean, std = latent_stats(device=device)

tae = load_tae(device=device)
tae_frames = decode_video(tae, z.to(device, torch.float16)).cpu()

vae = load_video_vae(VIDEO_VAE, device=device)
with torch.autocast("cuda", dtype=torch.float16):
    px = vae.decode(z.to(device, torch.float16) * std + mean, return_dict=False)[0]
vae_frames = (px.float() * torch.tensor(PIXEL_STD, device=device).view(1, -1, 1, 1, 1)
              + torch.tensor(PIXEL_MEAN, device=device).view(1, -1, 1, 1, 1)).clamp(0, 1).cpu()

vals = [ssim(tae_frames[0, :, i].movedim(0, -1).float(),
             vae_frames[0, :, i].movedim(0, -1).float(), device=device) for i in range(t)]
print(f"taeh3 vs 整体解码 逐帧 SSIM: {[round(v, 4) for v in vals]}  均值 {sum(vals) / len(vals):.4f}")

for name, frames in (("probe_tae_conv", tae_frames), ("probe_vae_conv", vae_frames)):
    f = np.ascontiguousarray(frames[0, :, 3].movedim(0, -1).mul(255).to(torch.uint8).numpy())
    torchvision.io.write_jpeg(torch.from_numpy(f).permute(2, 0, 1), f"reports/h3/{name}.jpg")

# 同时把 8 步出片的第一帧落盘，肉眼核对放大链路
for p, name in (("reports/h3/m4_up2x_8.mp4", "probe_up2x_8"), ("reports/h3/m4_tae_8.mp4", "probe_tae_8")):
    f = np.ascontiguousarray([fr.to_ndarray(format="rgb24") for fr in av.open(p).decode(video=0)][3])
    torchvision.io.write_jpeg(torch.from_numpy(f).permute(2, 0, 1), f"reports/{name}.jpg")
