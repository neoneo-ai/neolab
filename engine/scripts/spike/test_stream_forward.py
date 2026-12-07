"""块流式 forward 设备检查：tiny H3 复现 render 的 root 上卡 + block hook 逻辑。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch

from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from neolab.parts.h3.dit import attach_block_streaming

kw = dict(num_layers=2, num_refiner_layers=1, hidden_size=128, ffn_dim=256,
          num_attention_heads=2, attention_head_dim=24, rope_freq_dim=4,
          text_dim=64, freq_dim=32, time_embed_hidden_dim=128, time_embed_dim=64)
model = MiniMaxH3Transformer3DModel(**kw).to(torch.bfloat16)

for name, child in list(model.named_children()):
    if name not in ("transformer_blocks", "token_refiner", "norm_out"):
        child.to("cuda")
attach_block_streaming(model, buffer_device="cpu")

from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep, MiniMaxH3SetTimestepsStep)

pos, tags, v_idx, a_idx, t_idx, nc_v, nc_a = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
    torch.ones(8, dtype=torch.long), 2, 4, 4, 4, (1, 2, 2), 2, 2, 0)
uniq, tidx = MiniMaxH3SetTimestepsStep.build_row_timesteps(v_idx, a_idx, nc_v, nc_a, 8, 0.5, 0.4, 0.0, 1.0)
vp, ap = model(
    hidden_states=torch.randn(1, v_idx.numel(), 96).to("cuda", torch.bfloat16),
    audio_hidden_states=torch.randn(1, a_idx.numel(), 32).to("cuda", torch.bfloat16),
    encoder_hidden_states=torch.randn(1, 8, 64).to("cuda", torch.bfloat16),
    timestep=uniq.to("cuda"), timestep_indices=tidx.to("cuda"),
    token_tags=tags.to("cuda"), position_ids=pos.float().to("cuda"),
    video_indices=v_idx.to("cuda"), audio_indices=a_idx.to("cuda"),
    text_indices=t_idx.to("cuda"), return_dict=False)
print("video vel:", tuple(vp.shape), "audio vel:", tuple(ap.shape))
after = {n: p.device.type for n, p in model.named_parameters() if n.startswith("transformer_blocks.0.")}
print("block0 devices after forward:", set(after.values()))
live = sum(p.numel() * p.element_size() for p in model.parameters() if p.device.type == "cuda")
total = sum(p.numel() * p.element_size() for p in model.parameters())
print(f"live weights on cuda after forward: {live/2**20:.1f} MiB / model {total/2**20:.1f} MiB")
print("peak allocated:", f"{torch.cuda.max_memory_allocated()/2**20:.1f} MiB")
print("streaming forward ok")