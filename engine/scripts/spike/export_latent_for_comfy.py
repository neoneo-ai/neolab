"""把 neo-engine 的 video_rows 导出为 ComfyUI LoadLatent 兼容的 .latent（safetensors）。

--denorm 时按 VAE 的 latents_mean/std 还原为 ComfyUI 侧期望的 raw latent。
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch
from safetensors.torch import save_file

from neolab.quant.header import read_header

VIDEO_VAE = r"F:\models\vae\minimax_h3_video_vae_fp16.safetensors"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--latents", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--latent-t", type=int, default=7)
    p.add_argument("--latent-h", type=int, default=16)
    p.add_argument("--latent-w", type=int, default=30)
    p.add_argument("--denorm", action="store_true")
    a = p.parse_args()

    rows = torch.load(a.latents, map_location="cpu")["video_rows"].float()
    T, H, W = a.latent_t, a.latent_h, a.latent_w
    z = rows.reshape(1, T, H // 2, W // 2, 24, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7)
    z = z.reshape(1, 24, T, H, W).contiguous()
    if a.denorm:
        stats = json.loads(read_header(VIDEO_VAE)["__metadata__"]["minimax_h3_video_vae"])
        mean = torch.tensor(stats["latents_mean"]).view(1, -1, 1, 1, 1)
        std = torch.tensor(stats["latents_std"]).view(1, -1, 1, 1, 1)
        z = z * std + mean
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file({"latent_tensor": z, "latent_format_version_0": torch.tensor([])}, str(out))
    print("saved", out, tuple(z.shape), "denorm" if a.denorm else "normalized")


if __name__ == "__main__":
    main()