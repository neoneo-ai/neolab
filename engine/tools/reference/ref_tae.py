"""参照侧脚本（在整合包 ComfyUI 环境里跑，不在引擎侧）：按插件 h3_preview 的重建口径逐帧解码同一个 latent。

插件 `h3_preview.py` 的 `_build_decoder` 是生产预览的真身（裸索引 + 缺号补 Clamp/ReLU/Upsample）。
这里用 comfy 的 TAE 组件复刻同一条重建规则，解码引擎侧给出的同一个 latent，
产物给 `scripts/m4_parity.py` 逐元素比对。

用法（整合包 python）：
  F:\\comfy\\Comfyui-WF-2026.8.8\\python\\python.exe tools/reference/ref_tae.py \
      reports/m4_latent.pt reports/ref_tae.pt
"""
import sys

import torch
from safetensors.torch import load_file

COMFY = r"F:\comfy\Comfyui-WF-2026.8.8\ComfyUI"
TAE = r"F:\models\vae_approx\taeh3.safetensors"

sys.path.insert(0, COMFY)

from comfy.taesd.taesd import Block, Clamp, conv  # noqa: E402


def build_decoder(sd):
    by_index = {}
    for k, v in sd.items():
        head, _, rest = k.partition(".")
        if not head.isdigit():
            raise ValueError(f"不是扁平的 TAE 解码器权重（键 '{k}' 意外）")
        by_index.setdefault(int(head), {})[rest] = v
    modules = []
    for i in range(max(by_index) + 1):
        entry = by_index.get(i)
        if entry is None:
            modules.append(Clamp() if i == 0 else torch.nn.ReLU() if i == 2
                           else torch.nn.Upsample(scale_factor=2))
        elif "conv.0.weight" in entry:
            w = entry["conv.0.weight"]
            modules.append(Block(w.shape[1], w.shape[0]))
        else:
            w = entry["weight"]
            modules.append(conv(w.shape[1], w.shape[0], bias="bias" in entry))
    model = torch.nn.Sequential(*modules)
    model.load_state_dict(sd)
    return model


def main(argv):
    lat_path, out_path = argv[0], argv[1]
    model = build_decoder(load_file(TAE)).to("cuda", torch.float16).eval()
    # 插件 decode_frame 把 latent 直接喂进模型：taeh3 吃的是归一化 latent，不做去归一化
    z = torch.load(lat_path, map_location="cpu")["latents"].cuda().half()
    frames = []
    with torch.inference_mode():
        for i in range(z.shape[2]):  # 插件就是逐帧解的：这里保持同一口径
            frames.append(model(z[:, :, i]).float().clamp(0, 1).cpu())
    out = torch.stack(frames, dim=2)  # 每帧是 [1,3,H,W]，按时间轴堆成 [1,3,T,H,W]
    torch.save({"frames": out}, out_path)
    print(f"ref taeh3 {tuple(z.shape)} -> {tuple(out.shape)} -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
