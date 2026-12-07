"""参考 A（864x1280 / seed 3661503154834421156 / euler+simple 25 步 / cfg 1.0）逐位对账。

三条口径（§5.10，缺一条读数就是假的）：
1. 我方 packed (1,4320,64) 行序是 (h,w,c)，参考 cb 的 x/x0 是 unpacked (1,64,80,54) = (c,h,w)，
   必须 reshape(1,h,w,64).permute(0,3,1,2) 之后再比。
2. KSampler 的返回是 VAE raw 空间（process_out = latent*std + mean），最终潜变量比在 VAE raw
   空间做（我方 DiT 轨迹做 denormalize）。
3. v = (x - x0)/sigma（ComfyUI euler/CONST 口径，cb 给的是 x 与 denoised=x0）。

用法：python reports/images/_cmp_refA.py [我方traj.pt] [参考pt] [--grid=WxH]
第二个参数是给参考 pt（ComfyUI 导出）时按 v=(x-x0)/sigma 比；是另一个 traj.pt 时按同布局 packed
逐位比（参照 A 的 pipeline 腿与 e2e 腿对账，`scripts/m5_a3_refA.py` 产物）。`--grid=WxH` 换 latent 格
（参考 B 1024x576 -> 36x64，默认 864x1280 -> 80x54）。
读数打到 stdout；产物 `reports/M5_a3_e2e_int8_864x1280_traj.pt`（由 --dump-traj 生成）。

参考编辑（a4）加三个读数：`--embeds=ours.pt,ref.pt`（两条腿的 TE 条件编码逐位）、
`--png=ours.png,ref.png`（出图 SSIM/PSNR）、`--bitwise`（traj 对 traj 时统计逐位步数）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch
from PIL import Image

from neolab.image_metrics import psnr, ssim
from neolab.load_dit_image import unpack_latents
from neolab.load_vae_image import VAE_FILES, denormalize_latent, load_qwen_vae

ROOT = Path(__file__).resolve().parent.parent
LH, LW = 80, 54  # 1280/16 x 864/16
BITWISE = False  # --bitwise：traj 对 traj 时统计逐位步数（a4 的循环对账口径）


def cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(a @ b / (a.norm() * b.norm()))


def pair(arg):
    a, b = arg.split("=", 1)[1].split(",")
    return torch.load(a), torch.load(b)


def png_pair(arg):
    a, b = arg.split("=", 1)[1].split(",")
    out = []
    for p in (a, b):
        t = torch.from_numpy(np.asarray(Image.open(p), dtype=np.float32) / 255.0)
        out.append(t.permute(2, 0, 1).unsqueeze(0))  # [1,C,H,W]，通道数照文件（RGBA 就是 4）
    return out


def unpatch(tokens):
    """packed (1,h*w,64) -> (1,64,h,w)，与 ComfyUI 的 latent 张量同布局。"""
    return tokens.float().reshape(1, LH, LW, 64).permute(0, 3, 1, 2)


def latents_of(traj_path):
    p = Path(traj_path)
    return torch.load(p.with_name(p.stem.replace("_traj", "_latents") + ".pt"))


def main():
    global LH, LW, BITWISE
    for a in sys.argv[1:]:
        if a.startswith("--grid="):  # 像素 WxH -> latent 格 H/16 x W/16（B 是 1024x576 -> 36x64）
            w, h = a.split("=", 1)[1].split("x", 1)
            LH, LW = int(h) // 16, int(w) // 16
        if a.startswith("--embeds="):
            ea, eb = pair(a)
            print(f"embeds hidden bitwise={bool(torch.equal(ea['hidden'], eb['hidden']))} "
                  f"cos={cos(ea['hidden'], eb['hidden']):.8f} "
                  f"img_mask bitwise={bool(torch.equal(ea['img_mask'], eb['img_mask']))} "
                  f"shape {tuple(ea['hidden'].shape)} vs {tuple(eb['hidden'].shape)}")
        if a.startswith("--png="):
            pa, pb = png_pair(a)
            print(f"png {tuple(pa.shape)} vs {tuple(pb.shape)} ssim={float(ssim(pa, pb)[0]):.6f} "
                  f"psnr={float(psnr(pa, pb)[0]):.4f}dB")
        if a == "--bitwise":
            BITWISE = True
    ours = torch.load(sys.argv[1] if len(sys.argv) > 1 else ROOT / "reports/M5_a3_e2e_int8_864x1280_traj.pt")
    ref = torch.load(sys.argv[2] if len(sys.argv) > 2 else ROOT / "reports/_comfy_latents_refA.pt")
    if isinstance(ref, list):  # 同布局 packed traj 对 traj（pipeline 腿 vs e2e 腿）
        if BITWISE:
            n = len(ours)
            sx = sum(bool(torch.equal(a["x"], b["x"])) for a, b in zip(ours, ref))
            sv = sum(bool(torch.equal(a["pred"], b["pred"])) for a, b in zip(ours, ref))
            print(f"bitwise steps x={sx}/{n} pred={sv}/{n}")
        for i, (a, b) in enumerate(zip(ours, ref)):
            print(f"step {i + 1:2d} x cos={cos(a['x'], b['x']):.6f} v cos={cos(a['pred'], b['pred']):.6f} "
                  f"v rms ours={float(a['pred'].pow(2).mean().sqrt()):.4f} "
                  f"ref={float(b['pred'].pow(2).mean().sqrt()):.4f}")
        la, lb = latents_of(sys.argv[1]), latents_of(sys.argv[2])
        print(f"final latents cos={cos(la, lb):.6f} rms ours={float(la.pow(2).mean().sqrt()):.4f} "
              f"ref={float(lb.pow(2).mean().sqrt()):.4f}")
        return
    sigmas = ref["sigmas"]
    noise = unpatch(ours[0]["x"])
    print(f"step  0 noise cos={cos(noise, ref['noise']):.6f} "
          f"rms ours={float(noise.pow(2).mean().sqrt()):.4f} ref={float(ref['noise'].pow(2).mean().sqrt()):.4f}")
    for i, st in enumerate(ref["steps"]):
        x, pred = unpatch(ours[i]["x"]), unpatch(ours[i]["pred"])
        v_ref = (st["x"] - st["x0"]) / sigmas[i]
        print(f"step {i + 1:2d} x cos={cos(x, st['x']):.6f} v cos={cos(pred, v_ref):.6f} "
              f"v rms ours={float(pred.pow(2).mean().sqrt()):.4f} ref={float(v_ref.pow(2).mean().sqrt()):.4f}")
    latents = torch.load(Path(sys.argv[1]).with_name(Path(sys.argv[1]).stem.replace("_traj", "_latents") + ".pt"))
    vae, _ = load_qwen_vae(VAE_FILES["q21"], device="cpu")
    ours_raw = denormalize_latent(unpack_latents(latents.float(), LH, LW), vae)[:, :, 0]
    ref_raw = ref["latents"].float()
    print(f"final VAE raw cos={cos(ours_raw, ref_raw):.6f} "
          f"rms ours={float(ours_raw.pow(2).mean().sqrt()):.4f} ref={float(ref_raw.pow(2).mean().sqrt()):.4f}")


if __name__ == "__main__":
    main()
