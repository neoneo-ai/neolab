"""bf16 直存档为什么比量化档慢两个量级：逐算子计时（同一发骨架，只换权重落参方式）。

跑法：`python scripts/spike/zimage_dit_profile.py [bf16|int8]`
"""
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.parts.z_image.dit import load_z_image_dit  # noqa: E402

QUANT = sys.argv[1] if len(sys.argv) > 1 else "bf16"
FILES = {
    "bf16": r"F:/models/diffusion_models/zimage/z_image_turbo_bf16.safetensors",
    "int8": r"F:/models/diffusion_models/zimage/z_image_turbo_int8_convrot.safetensors",
}
device = "cuda"
model, arch, _ = load_z_image_dit(FILES[QUANT], device=device, dtype=torch.bfloat16, quant=QUANT)
H, W, S = 832, 1216, 896
x = torch.randn(1, 16, H // 8, W // 8, device=device, dtype=torch.bfloat16)
ctx = torch.randn(1, S, arch["cap_feat_dim"], device=device, dtype=torch.bfloat16)
sigma = torch.tensor([1.0], device=device, dtype=torch.bfloat16)


def timed(fn, n=3):
    with torch.no_grad():
        fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


out = [f"== {QUANT}: {Path(FILES[QUANT]).name} weight={type(model.layers[0].attention.qkv.weight).__name__}"]
with torch.no_grad():
    from neolab.parts.z_image.dit import pad_tokens, pad_to_patch_size, patchify

    # 逐算子计时必须走与 ZImageDiT.forward 完全同一份几何（token 格 = 潜变量/patch，
    # cap 与 x 各自 pad 到 pad_multiple，pe 是 (B,T,head_dim) 复数张量，块调用不 unsqueeze）。
    patch = model.patch
    h_lat, w_lat = int(x.shape[2]), int(x.shape[3])
    xp = model.x_embedder(patchify(pad_to_patch_size(x, (patch, patch)), patch))
    t = 1.0 - sigma
    ada = model.t_embedder(t * model.time_scale, dtype=torch.bfloat16)
    cap = model.cap_embedder(ctx)
    cap_len = int(cap.shape[1])
    pad_extra = 0
    if model.pad_multiple:
        cap, _ = pad_tokens(cap, model.cap_pad_token, model.pad_multiple)
        xp, pad_extra = pad_tokens(xp, model.x_pad_token, model.pad_multiple)
    from neolab.parts.z_image.dit import pos_ids_x

    h_t, w_t = h_lat // patch, w_lat // patch
    x_ids = pos_ids_x(cap_len + 1, h_t, w_t, 1, x.device)
    if pad_extra:
        x_ids = torch.nn.functional.pad(x_ids, (0, 0, 0, pad_extra))
    x_pe = model.rope_embedder(x_ids).movedim(1, 2)
    cap_ids = torch.zeros(1, cap.shape[1], 3, dtype=torch.float32, device=x.device)
    cap_ids[:, :, 0] = torch.arange(cap.shape[1], dtype=torch.float32, device=x.device) + 1.0
    cap_pe = model.rope_embedder(cap_ids).movedim(1, 2)
    joint = torch.cat([cap, xp], dim=1)
    pe = torch.cat([cap_pe, x_pe], dim=1)
    out.append(f"tokens x={xp.shape[1]}(pad+{pad_extra}) cap={cap.shape[1]} joint={joint.shape[1]} "
               f"pe={tuple(pe.shape)} dtype={pe.dtype}")
    blocks = [b.attention for b in model.layers]
    out.append(f"rope_table={timed(lambda: model.rope_embedder(x_ids)) * 1e3:.1f} ms "
               f"per_call(x_ids {tuple(x_ids.shape)})")
    out.append(f"t_embedder={timed(lambda: model.t_embedder(t * 1000.0, dtype=torch.bfloat16)) * 1e3:.2f} ms")
    out.append(f"cap_embedder={timed(lambda: model.cap_embedder(ctx)) * 1e3:.2f} ms")
    out.append(f"x_embedder={timed(lambda: model.x_embedder(patchify(pad_to_patch_size(x, (patch, patch)), patch))) * 1e3:.2f} ms")
    out.append(f"layer0={timed(lambda: model.layers[0](xp, x_pe, ada)) * 1e3:.2f} ms")
    out.append(f"joint0={timed(lambda: model.layers[0](joint, pe, ada)) * 1e3:.2f} ms")
    out.append(f"ctx_refiner0={timed(lambda: model.context_refiner[0](cap, cap_pe)) * 1e3:.2f} ms")
    out.append(f"noise_refiner0={timed(lambda: model.noise_refiner[0](xp, x_pe, ada)) * 1e3:.2f} ms")
    att = model.layers[0].attention
    out.append(f"qkv={timed(lambda: att.qkv(joint)) * 1e3:.2f} ms")
    qkv = att.qkv(joint)
    qd, kd = att.n_heads * att.head_dim, att.n_kv_heads * att.head_dim
    xq, xk, xv = qkv.split([qd, kd, kd], dim=-1)
    bsz, seqlen = joint.shape[0], joint.shape[1]
    xq = xq.view(bsz, seqlen, att.n_heads, att.head_dim)
    xk, xv = xk.view(bsz, seqlen, att.n_kv_heads, att.head_dim), xv.view(bsz, seqlen, att.n_kv_heads, att.head_dim)
    out.append(f"qkv_out={tuple(qkv.shape)} dtype={qkv.dtype}")
    out.append(f"sdpa={timed(lambda: torch.nn.functional.scaled_dot_product_attention(xq.transpose(1, 2).contiguous(), xk.transpose(1, 2).contiguous(), xv.transpose(1, 2).contiguous())) * 1e3:.2f} ms")
    out.append(f"sdpa_raw={timed(lambda: torch.nn.functional.scaled_dot_product_attention(xq.transpose(1, 2), xk.transpose(1, 2), xv.transpose(1, 2))) * 1e3:.2f} ms")
    out.append(f"attention={timed(lambda: att(joint, pe)) * 1e3:.2f} ms")
    out.append(f"ffn={timed(lambda: model.layers[0].feed_forward(joint)) * 1e3:.2f} ms")
    out.append(f"rmsnorm={timed(lambda: model.layers[0].attention_norm1(joint)) * 1e3:.2f} ms")
    out.append(f"adaln={timed(lambda: model.layers[0].adaLN_modulation(ada)) * 1e3:.2f} ms")
    out.append(f"full_forward={timed(lambda: model(x, sigma, ctx), 2) * 1e3:.1f} ms")

print("\n".join(out))
Path(ROOT / f"reports/spike/zimage_dit_profile_{QUANT}.txt").write_text("\n".join(out), encoding="utf-8")
