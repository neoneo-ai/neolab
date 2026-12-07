"""TE 权重读取核对：safetensors 官方读值 vs quant_bridge 反量化结果。"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch
from safetensors import safe_open

from neolab.parts.h3.te import TE_PATH
from neolab.quant.header import header_len, read_header
from neolab.quant.dequant import DTYPES, dequant_group
import mmap

K_LN = "model.layers.0.input_layernorm.weight"
K_Q = "model.layers.0.self_attn.q_proj.weight"

with safe_open(TE_PATH, framework="pt", device="cpu") as f:
    keys = list(f.keys())
    ln = f.get_tensor(K_LN)
    q = f.get_tensor(K_Q)
    base = K_Q[:-len(".weight")]
    sc = f.get_tensor(base + ".weight_scale")
    qj = f.get_tensor(base + ".comfy_quant")
print("safetensors ln:", ln.dtype, tuple(ln.shape), "std", f"{ln.float().std().item():.5f}")
print("safetensors q:", q.dtype, tuple(q.shape), "min/max", int(q.min()), int(q.max()))
print("safetensors scale:", sc.dtype, tuple(sc.shape), "min/max", float(sc.min()), float(sc.max()))
print("comfy_quant:", bytes(qj.tolist()).decode())

header = read_header(TE_PATH)
with open(TE_PATH, "rb") as fh:
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    off0 = 8 + header_len(TE_PATH)

    def read(k):
        info = header[k]
        s, e = info["data_offsets"]
        t = torch.frombuffer(bytearray(mm[off0 + s: off0 + e]), dtype=DTYPES[info["dtype"]])
        return t.reshape(list(info["shape"]))

    ln2 = read(K_LN)
    q2 = dequant_group(read, header, K_Q, torch.float32)
    mm.close()
print("bridge ln std:", f"{ln2.float().std().item():.5f}", "equal:", torch.equal(ln, ln2))
print("bridge q std:", f"{q2.std().item():.5f}")
with safe_open(TE_PATH, framework="pt", device="cpu") as f:
    pass