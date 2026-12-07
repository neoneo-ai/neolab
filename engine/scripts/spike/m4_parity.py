"""M4 生态件对照：引擎侧 upscaler / taeh3 与参照侧（生产节点、插件口径）逐元素比对。

参照侧脚本在整合包 ComfyUI 环境里跑（`tools/reference/ref_upscale.py`、`ref_tae.py`），
本脚本只走引擎侧实现：先落 latent 与引擎产物，再读参照产物给出余弦 / 平均差 / 最大差 / SSIM。

用法：
  python scripts/m4_parity.py --latents reports/pika8_latents.pt \
      --latent-t 6 --latent-h 16 --latent-w 30 --scale 2.0
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from neolab.parts.h3.tae import decode_video, load_tae
from neolab.parts.h3.upscaler import latent_stats, load_upscaler


def unpatchify(rows, t, h, w):
    r = rows.reshape(1, t, h // 2, w // 2, 24, 1, 2, 2)
    return r.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, t, h, w)


def cosine(a, b):
    a, b = a.flatten().float(), b.flatten().float()
    return (a @ b / (a.norm() * b.norm())).item()


def ssim_frames(a, b, device="cuda"):
    """a/b 为 [1,3,T,H,W] 的 [0,1] 帧 → 逐帧 SSIM 均值（复用 scripts/compare_video 的核）。"""
    from compare_video import ssim
    vals = [ssim(a[0, :, i].detach().movedim(0, -1).float(),
                 b[0, :, i].detach().movedim(0, -1).float(), device=device)
            for i in range(a.shape[2])]
    return sum(vals) / len(vals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--latents", default="reports/pika8_latents.pt")
    p.add_argument("--latent-t", type=int, default=6)
    p.add_argument("--latent-h", type=int, default=16)
    p.add_argument("--latent-w", type=int, default=30)
    p.add_argument("--scale", type=float, default=2.0)
    p.add_argument("--ref-up", default="reports/ref_up2x.pt")
    p.add_argument("--ref-tae", default="reports/ref_tae.pt")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    z = unpatchify(torch.load(a.latents, map_location="cpu")["video_rows"].float(),
                   a.latent_t, a.latent_h, a.latent_w)
    torch.save({"latents": z}, "reports/m4_latent.pt")  # 参照侧脚本读这一份

    size = (a.latent_t, int(round(a.latent_h * a.scale)), int(round(a.latent_w * a.scale)))
    z_gpu = z.to(a.device, torch.float16)
    mean, std = latent_stats(device=a.device)

    up = load_upscaler(device=a.device)
    up(z_gpu, size, mean, std)  # 先跑一次让 cuDNN 算法选定，再计时
    t0 = time.perf_counter()
    engine_up = up(z_gpu, size, mean, std).float().cpu()
    up_time = time.perf_counter() - t0
    torch.save({"latents": engine_up, "size": size}, "reports/engine_up2x.pt")
    print(f"engine upscaler {tuple(z.shape)} -> {tuple(engine_up.shape)} in {up_time:.3f}s")

    tae = load_tae(device=a.device)
    decode_video(tae, z_gpu)
    t0 = time.perf_counter()
    engine_tae = decode_video(tae, z_gpu).cpu()
    tae_time = time.perf_counter() - t0
    print(f"engine taeh3 {tuple(z.shape)} -> {tuple(engine_tae.shape)} in {tae_time:.3f}s"
          f" ({tae_time / z.shape[2]:.3f}s/frame)")

    for name, engine, ref, key in (("upscaler", engine_up, a.ref_up, "latents"),
                                   ("taeh3", engine_tae, a.ref_tae, "frames")):
        path = Path(ref)
        if not path.exists():
            print(f"{name}: 参照产物缺失，先跑 tools/reference 里的脚本")
            continue
        ref_out = torch.load(path, map_location="cpu")[key]
        if ref_out.shape != engine.shape:
            print(f"{name}: 形状不一致 engine {tuple(engine.shape)} vs ref {tuple(ref_out.shape)}")
            continue
        d = (engine - ref_out).abs()
        line = f"{name}: cosine {cosine(engine, ref_out):.6f}  mean|diff| {d.mean().item():.4f}" \
               f"  max|diff| {d.max().item():.4f}"
        if name == "taeh3":
            line += f"  SSIM {ssim_frames(engine, ref_out):.4f}"
        print(line)

    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
