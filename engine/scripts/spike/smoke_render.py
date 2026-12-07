"""M2 静态 smoke：导入链、布局形状、零 comfy 依赖断言。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch

from neolab.parts.h3.sigmas import AUDIO_TAG, PATCH, TEXT_LEN, VIDEO_TAG  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.before_denoise import (  # noqa: E402
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
    patchify_video_latents,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import audio_latent_num_frames  # noqa: E402

assert not [m for m in sys.modules if m == "comfy" or m.startswith("comfy.")], "comfy imported!"

text_tags = torch.ones(TEXT_LEN, dtype=torch.long)
pos, tags, v_idx, a_idx, t_idx, nc_v, nc_a = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
    text_tags, 5, 16, 30, audio_latent_num_frames(17), PATCH, 2, AUDIO_TAG, VIDEO_TAG)
print("seq rows:", pos.shape, "video", v_idx.numel(), "audio", a_idx.numel(), "text", t_idx.numel())
assert pos.shape[0] == TEXT_LEN + a_idx.numel() + v_idx.numel()
assert int(tags.max()) <= 2

rows = patchify_video_latents(torch.randn(1, 24, 5, 16, 30), PATCH)
assert rows.shape == (5 * 8 * 15, 24 * 1 * 2 * 2), rows.shape
print("video rows:", tuple(rows.shape))

from diffusers.schedulers import MiniMaxH3Scheduler

s, a = MiniMaxH3Scheduler(shift=12.0), MiniMaxH3Scheduler(shift=3.0)
s.set_timesteps(8, device="cpu")
a.set_timesteps(8, device="cpu")
assert s.timesteps.numel() == 7 and a.timesteps.numel() == 7  # 8 步 → 7 次 Euler step
print("video timesteps:", [round(float(x), 4) for x in s.timesteps])

plan = MiniMaxH3SetTimestepsStep.build_row_timesteps(
    v_idx, a_idx, nc_v, nc_a, TEXT_LEN, float(s.timesteps[0]), float(a.timesteps[0]), 0.0, 1.0)
print("row timesteps:", plan[0].shape, "indices:", plan[1].shape)
assert plan[1].numel() == pos.shape[0]
print("smoke ok")