"""Flux.1 AE（M-Z2 刀1）验真：签名正负例 / 逐键映射 / 真件 strict 装载 / 合成图往返。

判据四条（全 CPU，显存无关）：
  1. `vae_signature` 真件判是（`ae.safetensors` + `Z-image-UltraFlux-v1_vae.safetensors` 两种
     `norm_out` 拼写都过），异族判非（flux2 / q1 / wan2.2 / SD15 系），且 `map_ae_key` 全解释；
  2. 真件 strict 装载 = 双向零差（missing=0 / unexpected=0），`ae_arch` 反解出 16ch / 8x / ch_mult；
  3. 合成平滑图 encode -> decode 往返：潜变量落在单位量级、重建 MSE 小、同输入逐位复现；
  4. randn 潜变量 decode -> 图像形状/值域/有限性（出图侧的入口形状事实）。
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.parts.z_image import vae as zvae
from neolab.quant.header import read_header

VAE_DIR = Path(r"F:\models\vae")
POS = ["ae.safetensors", "Z-image-UltraFlux-v1_vae.safetensors"]
NEG = ["flux2-vae_small.safetensors", "flux2-vae.safetensors", "qwen_image_vae.safetensors",
       "wan2.2_vae.safetensors", "wan_2.1_vae.safetensors", "Krea2-HD-vae.safetensors"]


def shapes_of(name):
    header = read_header(VAE_DIR / name)
    return {k: tuple(v["shape"]) for k, v in header.items() if k != "__metadata__"}


def smooth_image(size=64):
    y, x = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size),
                          indexing="ij")
    img = torch.stack([torch.exp(-(y ** 2 + x ** 2) * 4),
                       0.5 + 0.5 * torch.sin(x * 3),
                       0.5 + 0.5 * y])
    return (img * 2 - 1).unsqueeze(0)


def main():
    ok = True
    print("=== 1) 签名 ===")
    for name in POS:
        shapes = shapes_of(name)
        sig = zvae.vae_signature(shapes)
        unmapped = [k for k in shapes if zvae.map_ae_key(k) is None]
        kind = zvae.vae_kind(shapes)
        print(f"  {name:<45} sig={sig} kind={kind!r} keys={len(shapes)} unmapped={len(unmapped)}"
              f" sample={unmapped[:3]}")
        ok &= bool(sig) and not unmapped and kind == "image"
    for name in NEG:
        p = VAE_DIR / name
        if not p.is_file():
            print(f"  {name:<45} (缺文件，跳过)")
            continue
        shapes = shapes_of(name)
        sig = zvae.vae_signature(shapes)
        print(f"  {name:<45} sig={sig} keys={len(shapes)}  (期望 False)")
        ok &= (sig is False)
    # norm_out 两种拼写都要能映射
    print("  map(norm_out.weight) ->", zvae.map_ae_key("decoder.norm_out.weight"))
    print("  map(conv_norm_out.weight) ->", zvae.map_ae_key("decoder.conv_norm_out.weight"))

    print("=== 2) 真件 strict 装载（两份正例都装） ===")
    models = {}
    for name in POS:
        model, stats = zvae.load_flux1_ae(VAE_DIR / name, device="cpu", dtype=torch.float32)
        models[name] = model
        print(f"  {name}")
        for k in ("keys_in_file", "mapped", "model_keys", "missing", "unexpected",
                  "reshaped_linear", "latent_channels", "spatial_down", "resident_gib",
                  "file_bytes"):
            print(f"    {k}={stats[k]}")
        ok &= stats["missing"] == 0 and stats["unexpected"] == 0
        ok &= stats["latent_channels"] == 16 and stats["spatial_down"] == 8
        ok &= stats["mapped"] == stats["model_keys"] == stats["keys_in_file"]
    print(f"  arch={models[POS[0]].encoder.conv_out.weight.shape} / "
          f"{models[POS[0]].decoder.conv_in.weight.shape}")
    arch = zvae.ae_arch(zvae.header_shapes(VAE_DIR / POS[0]))
    print(f"  arch={arch}")
    ok &= arch["ch_mult"] == (1, 2, 4, 4) and arch["layers_per_block"] == 2
    model = models[POS[0]]

    print("=== 3) 合成图往返 ===")
    img = smooth_image(64)
    lat = model.encode_image(img)
    rec = model.decode_latent(lat)
    lat2 = model.encode_image(img)
    rec2 = model.decode_latent(lat)
    mse = float(((rec - img) ** 2).mean())
    print(f"  latent={tuple(lat.shape)} absmean={float(lat.abs().mean()):.4f} "
          f"absmax={float(lat.abs().max()):.4f}")
    print(f"  recon={tuple(rec.shape)} mse={mse:.5f} min={float(rec.min()):.3f} "
          f"max={float(rec.max()):.3f}")
    print(f"  确定性: encode bitwise={torch.equal(lat, lat2)} decode bitwise={torch.equal(rec, rec2)}")
    ok &= lat.shape == (1, 16, 8, 8) and rec.shape == (1, 3, 64, 64)
    ok &= mse < 0.02 and torch.equal(lat, lat2) and torch.equal(rec, rec2)

    print("=== 4) randn 潜变量 decode ===")
    g = torch.Generator(device="cpu").manual_seed(7)
    z = torch.randn(1, 16, 16, 12, generator=g)
    out = model.decode_latent(z)
    print(f"  out={tuple(out.shape)} finite={bool(torch.isfinite(out).all())} "
          f"min={float(out.min()):.3f} max={float(out.max()):.3f}")
    ok &= out.shape == (1, 3, 128, 96) and bool(torch.isfinite(out).all())

    print("=== 5) 家族 latent 格与 AE 格互锁 ===")
    from neolab.engine.families.z_image import ZIMAGE
    lh, lw = ZIMAGE.latent.grid(832, 1216)
    print(f"  family grid(832,1216)={(lh, lw)} tokens={ZIMAGE.latent.tokens(832, 1216)}")
    print(f"  ae latent_shape(832,1216)={zvae.latent_shape(832, 1216)}")
    ok &= zvae.latent_shape(832, 1216) == (1, 16, lh, lw)

    print(f"\nALL_OK={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
