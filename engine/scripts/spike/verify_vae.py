"""VAE 装配验证：视频 fp16 + 音频 fp32 权重注入完整性。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch

from neolab.parts.h3.vae import load_audio_vae, load_video_vae

vae = load_video_vae(r"F:\models\vae\minimax_h3_video_vae_fp16.safetensors")
n = sum(p.numel() for p in vae.parameters())
print(f"video vae ok: {n/1e6:.1f}M params, dtype {next(iter(vae.parameters())).dtype}")

av = load_audio_vae(r"F:\models\vae\minimax_h3_audio_vae_fp32.safetensors")
n2 = sum(p.numel() for p in av.parameters())
print(f"audio vae ok: {n2/1e6:.1f}M params")