"""参照侧脚本（在整合包 ComfyUI 环境里跑，不在引擎侧）：用生产节点 LatentResizer3D 的口径放大同一个 latent。

引擎侧的 `neolab.load_upscaler` 是独立实现，这里用真实工作流节点
（`MinimaxH3LatentUpscaler3D` 的推理主体）跑同一个 latent，产物给 `scripts/m4_parity.py` 逐元素比对。

用法（整合包 python，读引擎侧的 latent）：
  F:\\comfy\\Comfyui-WF-2026.8.8\\python\\python.exe tools/reference/ref_upscale.py \
      reports/pika8_latents.pt reports/ref_up2x.pt 2.0
"""
import sys

import torch
from safetensors.torch import load_file

COMFY = r"F:\comfy\Comfyui-WF-2026.8.8\ComfyUI"
NODES = COMFY + r"\custom_nodes\Comfyui_Minimax_h3_latent_Upscaler\nodes"
MODEL = r"F:\models\latent_upscale_models\minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"

sys.path.insert(0, NODES)
sys.path.insert(0, COMFY)

import minimax_h3_latent_upscaler_3d as N  # noqa: E402


def main(argv):
    lat_path, out_path, scale = argv[0], argv[1], float(argv[2])
    sd = load_file(MODEL)
    cfg = N._detect_arch(sd)
    model = N.LatentResizer3D(in_channels=cfg["in_channels"], in_blocks=cfg["in_blocks"],
                              out_blocks=cfg["out_blocks"], channels=cfg["channels"],
                              dropout=cfg["dropout"], attn=cfg["attn"],
                              temporal_every=cfg["temporal_every"],
                              temporal_kernel=cfg["temporal_kernel"])
    model.load_state_dict(sd, strict=True)
    model = model.to("cuda").eval()

    z = torch.load(lat_path, map_location="cpu")["latents"].cuda()
    mean, std = N._make_norm_tensors(z.device, torch.float16)
    t, h, w = z.shape[2:]
    size = (t, int(round(h * scale)), int(round(w * scale)))
    with torch.inference_mode():
        # 节点的完整链路：二次归一化 → 网络 → 反归一化；T 维不变
        out = model((z - mean) / std, scale=scale, target_size=size, enable_chunking=False)
        out = out * std + mean
    torch.save({"latents": out.float().cpu(), "size": size}, out_path)
    print(f"ref upscaler {tuple(z.shape)} -> {tuple(out.shape)} (scale {scale}) -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
