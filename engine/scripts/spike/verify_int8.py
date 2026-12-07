"""int8-GEMM 装配验证：QT 规模 + 逐层数值对比（qkv 三分 / SwiGLU 行交换）。"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch
from comfy_kitchen.tensor.base import QuantizedTensor

from neolab.parts.h3.keymap import swiglu_fused
from neolab.parts.h3.dit import load_transformer
from neolab.quant.dequant import iter_weights
from neolab.parts.h3.sigmas import CKPT

t0 = time.time()
model, injected = load_transformer(CKPT, device="cpu", dtype=torch.bfloat16, int8=True)
qts = [(n, m.__dict__["weight"]) for n, m in model.named_modules()
       if isinstance(m.__dict__.get("weight"), QuantizedTensor)]
qbytes = sum(q._qdata.numel() for _, q in qts) + sum(q._params.scale.numel() * 4 for _, q in qts)
print(f"[{time.time()-t0:.0f}s] int8 model: {len(qts)} QuantizedTensors, "
      f"{qbytes/2**30:.1f} GiB int8+scale")

refs = {}
for key, tensor in iter_weights(CKPT, out_dtype=torch.bfloat16):
    if key in ("blocks.0.attn.qkv_proj.weight", "blocks.0.mlp.fc1.weight"):
        refs[key] = tensor
    if len(refs) == 2:
        break


def check(name, module_name, ref_tensor):
    module = model.get_submodule(module_name)
    qt = module.__dict__["weight"]
    x = torch.randn(4, ref_tensor.shape[1], device="cuda", dtype=torch.bfloat16)
    bias = module.bias
    y_qt = torch.nn.functional.linear(x, qt.to("cuda"),
                                      bias.to("cuda") if bias is not None else None)
    y_ref = torch.nn.functional.linear(x, ref_tensor.to("cuda"),
                                       bias.to("cuda") if bias is not None else None)
    cos = torch.nn.functional.cosine_similarity(
        y_qt.flatten().float(), y_ref.flatten().float(), dim=0).item()
    rel = (y_qt - y_ref).abs().max().item() / max(y_ref.abs().max().item(), 1e-6)
    print(f"{name:24s} cos {cos:.5f}  max_rel {rel:.4f}")
    assert cos > 0.999, name


qkv = refs["blocks.0.attn.qkv_proj.weight"]
third = qkv.shape[0] // 3
check("to_q (qkv 三分)", "transformer_blocks.0.attn.to_q", qkv[:third])
check("to_k (qkv 三分)", "transformer_blocks.0.attn.to_k", qkv[third:2 * third])
fc1 = refs["blocks.0.mlp.fc1.weight"]
check("fc1 (SwiGLU 行交换)", "transformer_blocks.0.ff.net.0.proj", swiglu_fused(fc1))
print(f"peak VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")