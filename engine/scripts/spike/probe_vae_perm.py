"""穷举 decoder.proj_out 行序候选，找出与 ComfyUI 解码一致的那一种。"""

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import numpy as np
import torch
from PIL import Image

from compare_video import ssim
from neolab.parts.h3.vae import load_video_vae

SIZES = {"C": 3, "pt": 4, "ph": 16, "pw": 16}
MODEL = ["C", "pt", "ph", "pw"]


def parse_order(perm):
    order, i = [], 0
    while i < len(perm):
        if perm[i] == "C":
            order.append("C")
            i += 1
        else:
            order.append(perm[i:i + 2])
            i += 2
    return order


def permute_rows(t, order):
    shape = [SIZES[d] for d in order] + list(t.shape[1:])
    axes = [order.index(d) for d in MODEL] + list(range(4, 4 + t.dim() - 1))
    return t.reshape(shape).permute(axes).reshape(t.shape)


def main():
    ref = torch.from_numpy(np.asarray(
        Image.open(r"reports\_cmp_ref_0.png").convert("RGB"), dtype="float32") / 255.0)
    v = load_video_vae(r"F:\models\vae\minimax_h3_video_vae_fp16.safetensors", device="cuda")
    o = torch.load(r"reports\comfy_out\h3dump_lat.pt", map_location="cpu")
    z = o["part0"].float()
    mean = torch.tensor(v.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(v.config.latents_std).view(1, -1, 1, 1, 1)
    pm = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1, 1)
    ps = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1, 1)
    lin = v.decoder.proj_out
    w0, b0 = lin.weight.data.clone(), lin.bias.data.clone()

    cands = (["C" + "".join(p) for p in itertools.permutations(["pt", "ph", "pw"])]
             + ["".join(p) + "C" for p in itertools.permutations(["pt", "ph", "pw"])])
    best = (0.0, None)
    for perm in cands:
        order = parse_order(perm)
        lin.weight.data = permute_rows(w0, order)
        lin.bias.data = permute_rows(b0, order)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            y = v.decode((z * std + mean).to("cuda", torch.float16), return_dict=False)[0]
        img = ((y.float() * ps + pm).clamp(0, 1)[0, :, 0].permute(1, 2, 0).cpu())
        s = ssim(ref, img)
        print(f"{perm:8s} SSIM {s:.4f}")
        if s > best[0]:
            best = (s, perm)
    lin.weight.data, lin.bias.data = w0, b0
    print("best:", best)


if __name__ == "__main__":
    main()