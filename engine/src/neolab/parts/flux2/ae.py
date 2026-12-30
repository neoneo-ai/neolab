"""Flux2 AE（MOSS 的 VAE）装载与潜空间打包（M10）：**diffusers 原生格式 + 潜空间 BatchNorm**。

真件 = `F:/models/vae/flux2-vae_small.safetensors`（249 521 340 B）：
**251 键 = diffusers `AutoencoderKL` 的 248 键 + `bn.{running_mean,running_var,num_batches_tracked}`**。
键名形态就是 diffusers 那一套（`down_blocks.N.downsamplers.0.conv` / `mid_block.attentions.0.to_q` /
`to_out.0` / `conv_shortcut`），所以形状与模块一一对上，`load_state_dict(strict=True)` 可以直接过。

潜空间那条路（上游口径 `comfy/ldm/models/autoencoder.py:AutoencodingEngineLegacy`，本机 comfy 装）：
  · **encode**：`z = encoder(x)`(32ch, 8x) -> `quant_conv`(64) -> 高斯取 **mode（均值）** -> 打包
    `... c (i pi) (j pj) -> ... (c pi pj) i j`（pi=pj=2）-> **BatchNorm（只用 running stats，
    `eps=1e-4`、`affine=False`）**；
  · **decode**：`z * sqrt(var+eps) + mean` -> 解包 -> `post_quant_conv`(32) -> `decoder`。
  打包后的通道序 `c*4 + i*2 + j` 与 MOSS DiT 侧的 `patchify` **同一格**（`tests/test_flux2_ae.py` 互比），
  48 通道事实链：AE 潜 32 -> 打包 128 = DiT `img_in` 入口 128 ✓。

装载位（M10）：本模块交付 **builder + 潜空间 BN 运行时**。家族侧 `VAE_LOADABLE` 与 `decode` 钩子的
接线是下一刀（本模块先保证"装得下、跑得动、可复现"）。
"""
import torch
from safetensors.torch import load_file

from neolab.errors import EngineError

FLUX2_AE_BLOCK_OUT = (128, 256, 512, 512)   # 编码端（`encoder.conv_in` = 128）
FLUX2_AE_DEC_BLOCK_OUT = (96, 192, 384, 384)  # 解码端（`decoder.conv_out` 入口 96：comfy `decoder_ddconfig` 那条分支）
FLUX2_AE_PATCH = 2
FLUX2_AE_LATENT = 32
FLUX2_AE_BN_EPS = 1e-4


class Flux2Autoencoder(torch.nn.Module):
    """Encoder/Decoder 分开建（两端通道数不同）+ `quant_conv`/`post_quant_conv`。

    整只 diffusers `AutoencoderKL` 用同一份 `block_out_channels`，而这套 AE 的编码端是
    128/256/512/512、解码端是 96/192/384/384 —— 上游 comfy 也是分开建的
    （`sd.py` 里 `decoder_ddconfig['ch'] = decoder.conv_in.shape[0] // ch_mult[-1]`）。
    """

    def __init__(self):
        from diffusers.models.autoencoders.vae import Decoder, Encoder

        super().__init__()
        self.encoder = Encoder(in_channels=3, out_channels=FLUX2_AE_LATENT,
                               down_block_types=("DownEncoderBlock2D",) * 4,
                               block_out_channels=FLUX2_AE_BLOCK_OUT,
                               layers_per_block=2, norm_num_groups=32, act_fn="silu",
                               double_z=True, mid_block_add_attention=True)
        self.decoder = Decoder(in_channels=FLUX2_AE_LATENT, out_channels=3,
                               up_block_types=("UpDecoderBlock2D",) * 4,
                               block_out_channels=FLUX2_AE_DEC_BLOCK_OUT,
                               layers_per_block=2, norm_num_groups=32, act_fn="silu",
                               mid_block_add_attention=True)
        self.quant_conv = torch.nn.Conv2d(2 * FLUX2_AE_LATENT, 2 * FLUX2_AE_LATENT, 1)
        self.post_quant_conv = torch.nn.Conv2d(FLUX2_AE_LATENT, FLUX2_AE_LATENT, 1)

    def encode_moments(self, image):
        """`(B,3,H,W)` -> `(B,64,H/8,W/8)`（mean/logvar 各 32 通道）。"""
        return self.quant_conv(self.encoder(image))

    def decode(self, z):
        """`(B,32,h,w)` -> 图像 `(B,3,8h,8w)`。"""
        return self.decoder(self.post_quant_conv(z))


def patchify(x, patch=FLUX2_AE_PATCH):
    """`(B, C, h*patch, w*patch)` -> `(B, C*patch², h, w)`，通道序 `c*patch² + i*patch + j`。

    与上游 rearrange `... c (i pi) (j pj) -> ... (c pi pj) i j` 同格，也与 MOSS DiT 的
    `parts/moss/dit.py:patchify` 同格（测试互比）。
    """
    b, c, h, w = x.shape
    return x.reshape(b, c, h // patch, patch, w // patch, patch).permute(0, 1, 3, 5, 2, 4) \
             .reshape(b, c * patch * patch, h // patch, w // patch)


def unpatchify(x, patch=FLUX2_AE_PATCH):
    """`patchify` 的逆格：`(B, C*patch², h, w)` -> `(B, C, h*patch, w*patch)`。"""
    b, cc, h, w = x.shape
    c = cc // (patch * patch)
    return x.reshape(b, c, patch, patch, h, w).permute(0, 1, 4, 2, 5, 3) \
             .reshape(b, c, h * patch, w * patch)


def build_flux2_autoencoder():
    """按真件宽度建 `Flux2Autoencoder`（编码端 128 系、解码端 96 系，见类注释）。"""
    return Flux2Autoencoder()


class Flux2AE(torch.nn.Module):
    """Flux2 AE 的潜空间包装：打包/BN 归一化在 `encode`/`decode` 里，公式与上游逐行同。

    继承 `torch.nn.Module`：会话驻留政策（`keep_role` / `module_on_device` / `module_to_cpu` /
    `module_to_device` / `release_role`）把角色资产一律当模块用（遍历 `.parameters()` /
    `.buffers()`、整体搬移、宿主影子记账）。包装把内层 VAE 挂成子模块、潜空间 BN
    （running_mean / running_var）挂成 buffer，驻留记账与设备搬移即整体成立；
    `encode` / `decode` 公式不变。
    """

    def __init__(self, vae, bn_mean, bn_var, path=None):
        super().__init__()
        self.vae = vae
        self.register_buffer("bn_mean", bn_mean)
        self.register_buffer("bn_var", bn_var)
        self.path = path
        self.patch = FLUX2_AE_PATCH
        self.latent_channels = FLUX2_AE_LATENT

    @property
    def bn_std(self):
        return torch.sqrt(self.bn_var + FLUX2_AE_BN_EPS)

    def encode(self, image):
        """`(B,3,H,W) in [-1,1]` -> 打包潜变量 `(B,128,H/16,W/16)`（BN 已归一化）。

        高斯取 **mode（均值）**：上游 `DiagonalGaussianRegularizer` 在推理/训练取的都是 mode，
        采样（`sample=`）只用在训练侧的 KL 项里。
        """
        moments = self.vae.encode_moments(image)
        z = moments[:, : self.latent_channels]
        z = patchify(z, self.patch)
        s = self.bn_std.view(1, -1, 1, 1).to(dtype=z.dtype, device=z.device)
        m = self.bn_mean.view(1, -1, 1, 1).to(dtype=z.dtype, device=z.device)
        return (z - m) / s

    def decode(self, latent):
        """打包潜变量 `(B,128,h,w)` -> 图像 `(B,3,h*16,w*16)`（BN 反归一化 + 解包 + decoder）。"""
        s = self.bn_std.view(1, -1, 1, 1).to(dtype=latent.dtype, device=latent.device)
        m = self.bn_mean.view(1, -1, 1, 1).to(dtype=latent.dtype, device=latent.device)
        z = latent * s + m
        z = unpatchify(z, self.patch)
        return self.vae.decode(z)


def load_flux2_ae(path, device="cpu", dtype=torch.float32):
    """按真件装载（strict：251 键必须一键不差），返回 `(Flux2AE, stats)`。"""
    from pathlib import Path

    p = Path(path)
    if not p.is_file():
        raise EngineError("vae_not_found", f"Flux2 AE 文件不存在：{p}")
    sd = load_file(str(p))
    bn_keys = ("bn.running_mean", "bn.running_var", "bn.num_batches_tracked")
    missing_bn = [k for k in bn_keys if k not in sd]
    if missing_bn:
        raise EngineError("vae_shape_bad",
                          f"这套 AE 没有潜空间 BN（缺 {missing_bn}）：不是 Flux2 那条路",
                          details={"missing": missing_bn})
    bn_mean, bn_var = sd.pop("bn.running_mean"), sd.pop("bn.running_var")
    sd.pop("bn.num_batches_tracked", None)
    vae = Flux2Autoencoder()
    missing, unexpected = vae.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise EngineError("vae_shape_bad", "Flux2 AE 键不对：装不下就不是这套 AE",
                          details={"missing": list(missing), "unexpected": list(unexpected)})
    vae = vae.to(device=device, dtype=dtype).eval()
    for t in vae.parameters():
        t.requires_grad_(False)
    stats = {"path": str(p), "bytes": int(p.stat().st_size), "keys": len(sd) + len(bn_keys),
             "model_keys": len(sd), "bn_keys": list(bn_keys), "bn_channels": int(bn_mean.numel()),
             "latent_channels": FLUX2_AE_LATENT, "patch": FLUX2_AE_PATCH,
             "device": str(device), "dtype": str(dtype)}
    return Flux2AE(vae, bn_mean.to(device=device, dtype=dtype),
                   bn_var.to(device=device, dtype=dtype), path=str(p)), stats
