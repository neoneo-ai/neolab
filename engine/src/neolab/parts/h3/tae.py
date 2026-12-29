"""taeh3 预览解码器：按扁平索引重建 2D TAE（无 ComfyUI）。

taeh3 是「96 宽 / 4 次空间 2x 上采样」的扁平解码器：24 通道 latent → 3 通道 [0,1] 像素，
逐帧 2D 解，时间维不变。权重键是裸索引（`1.weight`、`13.conv.0.weight`），缺号的索引
是无形参的模块：0=Clamp、2=ReLU、其余=Upsample(scale 2)。构建口径与插件
`h3_preview.py` 的 `_build_decoder` 一致（那里是同一条重建规则）。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from neolab.quant.mount import set_param
from neolab.quant.dequant import iter_weights

# 资产路径不在零件层落地（R6：唯一真源 = core/registry.py）：taeh3 的盘符缺省已删，
# 装载要调用方给路径（生产链家族经 registry 解析后显式传）。


def _conv(n_in, n_out, bias=True):
    return nn.Conv2d(n_in, n_out, 3, padding=1, bias=bias)


class Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3


class Block(nn.Module):
    """conv→ReLU→conv→ReLU→conv，加 1x1 skip，再 ReLU（TAE 家族的标准块）。"""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.conv = nn.Sequential(_conv(n_in, n_out), nn.ReLU(),
                                  _conv(n_out, n_out), nn.ReLU(),
                                  _conv(n_out, n_out))
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()

    def forward(self, x):
        return F.relu(self.conv(x) + self.skip(x))


def build_decoder(indexed):
    """indexed: {索引: {参数后缀: 张量}} → 补 Clamp/ReLU/Upsample，其余按权重形状建模块。"""
    modules = []
    for i in range(max(indexed) + 1):
        entry = indexed.get(i)
        if entry is None:
            modules.append(Clamp() if i == 0 else nn.ReLU() if i == 2
                           else nn.Upsample(scale_factor=2))
        elif "conv.0.weight" in entry:
            w = entry["conv.0.weight"]
            modules.append(Block(w.shape[1], w.shape[0]))
        else:
            w = entry["weight"]
            modules.append(_conv(w.shape[1], w.shape[0], "bias" in entry))
    return nn.Sequential(*modules)


def load_tae(path=None, device="cpu", dtype=torch.float16):
    """读权重、按索引重建解码器、逐参数注入（键名与文件 1:1）。缺路径显式拒。"""
    if not path:
        raise FileNotFoundError("TAE path not given: pass it explicitly (family resolves it via registry)")
    indexed = {}
    for key, tensor in iter_weights(path, out_dtype=dtype):
        head, _, rest = key.partition(".")
        if not head.isdigit():
            raise ValueError(f"不是扁平的 TAE 解码器权重（键 '{key}' 意外）")
        indexed.setdefault(int(head), {})[rest] = tensor
    model = build_decoder(indexed).to(device=device, dtype=dtype).eval()
    seen = set()
    for i, entry in indexed.items():
        for suffix, tensor in entry.items():
            target = f"{i}.{suffix}"
            set_param(model, target, tensor)
            seen.add(target)
    missing = sorted(set(model.state_dict()) - seen)
    if missing:
        raise KeyError(f"{path.rsplit(chr(92), 1)[-1]}: {len(missing)} params not filled, "
                       f"e.g. {missing[:4]}")
    return model


def decode_video(tae, z):
    """VAE 归一化 latent [B,24,T,H,W] → [B,3,T,16H,16W] 的 [0,1] 帧。

    taeh3 吃的是**归一化 latent**（插件 `h3_preview.py` 的 `decode_frame` 把 ComfyUI latent
    直接喂进模型），不是 VAE 原始 latent：去归一化后的尺度/偏移会顶满首层 Clamp(±3)，
    预览出来是泛黄的条纹。2D 网逐帧与整批等价，所以先按帧拼 batch（T 换到通道前再压平，
    直接 reshape 会把通道和时间交错成一团）。
    """
    b, c, t, h, w = z.shape
    x = z.to(device=tae[1].weight.device, dtype=tae[1].weight.dtype)
    with torch.no_grad():
        out = tae(x.movedim(2, 1).reshape(b * t, c, h, w))
    frames = out.view(b, t, out.shape[1], out.shape[-2], out.shape[-1]).movedim(1, 2)
    return frames.float().clamp(0, 1)
