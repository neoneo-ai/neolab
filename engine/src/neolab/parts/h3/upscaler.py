"""H3 latent upscaler 进程内装配（无 ComfyUI）。

`minimax_h3_latent_upscaler_3d_conv_v1_fp16` 的键与模块名 1:1（conv_in / embed /
in_blocks / out_blocks / norm_out / conv_out），注入不需要 keymap。
语义按生产口径（MinimaxH3LatentUpscaler3D 的推理路径）：latent 先按 VAE 统计二次归一化
(z-mean)/std，标量 emb 是 scale-1，in 段跑完后 trilinear 到目标 latent 尺寸（时间维不变），
out 段之后 mean + out*std 回到 VAE 归一化空间。
"""

import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from neolab.quant.mount import set_param
from neolab.quant.header import read_header
from neolab.quant.dequant import iter_weights

# 资产路径不在零件层落地（R6：唯一真源 = core/registry.py）：upscaler / 视频 VAE 的盘符
# 缺省已删，装载与统计要调用方给路径（生产链家族经 registry 解析后显式传）。


def latent_stats(device="cuda", dtype=torch.float16, path=None):
    """[1,24,1,1,1] 的 (mean, std)：与 VAE 归一化同一份统计，upscaler 的二次归一化用它。
    缺路径显式拒。"""
    if not path:
        raise FileNotFoundError("video VAE path not given for latent_stats: pass it explicitly")
    stats = json.loads(read_header(path)["__metadata__"]["minimax_h3_video_vae"])
    mean = torch.tensor(stats["latents_mean"], device=device, dtype=dtype).view(1, -1, 1, 1, 1)
    std = torch.tensor(stats["latents_std"], device=device, dtype=dtype).view(1, -1, 1, 1, 1)
    return mean, std


class ResBlockEmb3D(nn.Module):
    """SiLU(GroupNorm)→conv3d，out_norm 用 emb 调制出 scale/shift，再 conv3d 后残差相加。

    emb 是 [1,64]（一批只有一份 scale 嵌入），所以调制项要摆成 [1,C,1,1,1] 再乘，
    直接乘会把通道维广播到 W 上。
    """

    def __init__(self, channels, emb_channels=64):
        super().__init__()
        self.in_layers = nn.Sequential(nn.GroupNorm(32, channels), nn.SiLU(),
                                       nn.Conv3d(channels, channels, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(),
                                        nn.Linear(emb_channels, 2 * channels))
        self.out_norm = nn.GroupNorm(32, channels)
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Identity(),
                                        nn.Conv3d(channels, channels, 3, padding=1))

    def forward(self, x, emb):
        h = self.in_layers(x)
        scale, shift = self.emb_layers(emb)[0].chunk(2)
        h = self.out_norm(h) * (1 + scale).view(1, -1, 1, 1, 1) + shift.view(1, -1, 1, 1, 1)
        return x + self.out_layers(h)


class TemporalConv(nn.Module):
    """depthwise(5,1,1) + 1x1x1 的残差块：只在时间轴混合，空间与通道由 pwconv 重混。"""

    def __init__(self, channels, kernel=5):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.dwconv = nn.Conv3d(channels, channels, (kernel, 1, 1),
                                padding=(kernel // 2, 0, 0), groups=channels)
        self.pwconv = nn.Conv3d(channels, channels, 1)

    def forward(self, x):
        return x + self.pwconv(self.dwconv(F.silu(self.norm(x))))


class MiniMaxH3Upscaler(nn.Module):
    """输入尺寸的 in 段 + trilinear resize + 输出尺寸的 out 段；每个残差块受 scale 调制，
    每两个残差块后插一个时间块。"""

    def __init__(self, in_channels=24, channels=512, in_blocks=12, out_blocks=12,
                 temporal_kernel=5):
        super().__init__()
        self.conv_in = nn.Conv3d(in_channels, channels, 3, padding=1)
        self.embed = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.in_blocks, self.out_blocks = nn.ModuleList(), nn.ModuleList()
        for blocks, count in ((self.in_blocks, in_blocks), (self.out_blocks, out_blocks)):
            for i in range(count):
                blocks.append(ResBlockEmb3D(channels))
                if i % 2 == 0:
                    blocks.append(TemporalConv(channels, temporal_kernel))
        self.norm_out = nn.GroupNorm(32, channels)
        self.conv_out = nn.Conv3d(channels, in_channels, 3, padding=1)

    def _run(self, blocks, x, emb):
        for b in blocks:
            x = b(x, emb) if isinstance(b, ResBlockEmb3D) else b(x)
        return x

    def forward(self, z, size, mean, std):
        """z: VAE 归一化 latent [B,24,T,H,W] → 同一空间在 size=(T,H',W')。"""
        scale = (size[-1] / z.shape[-1] + size[-2] / z.shape[-2]) / 2
        x = (z - mean) / std
        emb = self.embed(torch.full((1, 1), scale - 1, device=x.device, dtype=x.dtype))
        x = self._run(self.in_blocks, self.conv_in(x), emb)
        x = F.interpolate(x, size=size, mode="trilinear", align_corners=False)
        out = self.conv_out(F.silu(self.norm_out(self._run(self.out_blocks, x, emb))))
        return mean + out * std


def load_upscaler(path=None, device="cpu", dtype=torch.float16):
    """构造 + 权重注入；文件键与模块参数必须双向全覆盖（缺一个就报出来，不留半装配模型）。
    缺路径显式拒。"""
    if not path:
        raise FileNotFoundError("upscaler path not given: pass it explicitly (family resolves it via registry)")
    model = MiniMaxH3Upscaler().to(device=device, dtype=dtype).eval()
    seen = set()
    for key, tensor in iter_weights(path, out_dtype=dtype):
        set_param(model, key, tensor)
        seen.add(key)
    missing = sorted(set(model.state_dict()) - seen)
    if missing:
        name = path.rsplit(chr(92), 1)[-1]
        raise KeyError(f"{name}: {len(missing)} params not filled, e.g. {missing[:4]}")
    extra = sorted(seen - set(model.state_dict()))
    if extra:
        raise KeyError(f"{path.rsplit(chr(92), 1)[-1]}: {len(extra)} file keys have no module slot, "
                       f"e.g. {extra[:4]}")
    return model
