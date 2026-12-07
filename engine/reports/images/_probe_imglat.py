"""探针：参考图潜变量的两条腿逐位对账（我们的 image_tensor+encode vs 范本 preprocess+_encode_vae_image）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from diffusers.image_processor import VaeImageProcessor

from neolab.load_dit_image import pack_latents
from neolab.load_te_image import ref_size
from neolab.load_vae_image import VAE_FILES, image_tensor, load_qwen_vae, normalize_latent

SRC = sys.argv[1] if len(sys.argv) > 1 else "reports/samples/ours_int8_512x512_enprompt.png"
dev = "cuda"
vae, stats = load_qwen_vae(VAE_FILES["q21"], variant="q21", device=dev)
ip = VaeImageProcessor(vae_scale_factor=16, vae_latent_channels=64)

from PIL import Image

pil = Image.open(SRC)
w, h = ref_size(pil, 1024)
print("ref size", (w, h), "mode", pil.mode)

# 我们的腿
x1 = image_tensor(pil.resize((w, h), Image.LANCZOS), w, h, dtype=torch.bfloat16, device=dev)
# 范本的腿（PIL 原图交给 preprocess，resize 由它做）
x2 = ip.preprocess(pil, width=w, height=h).unsqueeze(2).to(dev, torch.bfloat16)
print("tensor bitwise", bool(torch.equal(x1, x2)), "max diff",
      float((x1.float() - x2.float()).abs().max()))

with torch.no_grad():
    a = normalize_latent(vae.encode(x1).latent_dist.mode(), vae)
    # 范本 _encode_vae_image：retrieve_latents(argmax) == latent_dist.mode()
    b = normalize_latent(vae.encode(x2).latent_dist.mode(), vae)
    c = normalize_latent(vae.encode(x1).latent_dist.mode(), vae)
a2, b2, c2 = a.float(), b.float(), c.float()


def cos(u, v):
    u, v = u.flatten(), v.flatten()
    return float(u @ v / (u.norm() * v.norm()))


print("encode bitwise", bool(torch.equal(a, b)), "same-input twice bitwise",
      bool(torch.equal(a, c)))
print("cos(a,b)", round(cos(a2, b2), 8), "max|a-b|", round(float((a2 - b2).abs().max()), 6),
      "cos(a,c)", round(cos(a2, c2), 8), "max|a-c|", round(float((a2 - c2).abs().max()), 6))

pa = pack_latents(a)
pb = b.view(1, a.shape[1], a.shape[3] * a.shape[4]).transpose(1, 2)
print("pack bitwise", bool(torch.equal(pa, pb)), "shapes", tuple(pa.shape), tuple(pb.shape))
