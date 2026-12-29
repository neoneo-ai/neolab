"""Flux.1 AE（Z-Image 的 vae 角色，M-Z2 刀1）的判据：签名 / 键轴 / 真件 strict / 往返。

判据层：
  · **键轴**：`map_ae_key` 只认一条名字轴（ldm 正字形），diffusers 拼写折叠进来（解码端
    `up_blocks.N -> up.{3-N}` 是构建序 vs 通道档位序的差，本机两份真件逐键对上）；语法外键给 None。
  · **签名**：正例 = 本机两份真件 header（`ae.safetensors` 的 conv1x1 attn 档 +
    `Z-image-UltraFlux-v1_vae` 的 Linear attn 档）；负例 = flux2（quant_conv+bn）/ q1 谱系
    （quant_conv 1x1）/ wan（5D）/ SD15（4 潜通道）/ SD3（quant_conv），全零假阳性。
  · **装载**：真件双向零差（missing=0 / unexpected=0）；Linear 档记 `reshaped_linear`。
  · **数值**：合成平滑图 encode->decode 往返（后验均值确定性、逐位复现、MSE 小）+
    `process_in/process_out` 互逆 + randn 潜变量 decode 形状/值域。
真件不在本机时磁盘组 skip。
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import registry
from neolab.errors import EngineError
from neolab.parts.z_image import vae as zv

VAE_DIR = registry.MODEL_ROOT / "vae"                   # 模型根派生（不钉死机器盘符位）
AE_FILE = VAE_DIR / "ae.safetensors"
AE_FILE_ALT = VAE_DIR / "Z-image-UltraFlux-v1_vae.safetensors"


def _need(path, label):
    if not Path(path).is_file():
        pytest.skip(f"{label} 不在本机：{path}")
    return path


def _smooth_image(size=64):
    """确定性平滑图（圆斑 + 正弦条纹 + 线性渐变），`[-1,1]`，三通道。"""
    y, x = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size),
                          indexing="ij")
    img = torch.stack([torch.exp(-(y ** 2 + x ** 2) * 4),
                       0.5 + 0.5 * torch.sin(x * 3),
                       0.5 + 0.5 * y])
    return (img * 2 - 1).unsqueeze(0)


# ---------------------------------------------------------------- 口径常数


def test_flux1_ae_constants():
    """出厂口径：16 潜通道 / 8x / scale 0.3611 / shift 0.1159（上游 latent_formats.Flux）。"""
    assert zv.FLUX1_AE_LATENT == 16
    assert zv.FLUX1_AE_SPATIAL_DOWN == 8
    assert zv.FLUX1_AE_IMAGE_CHANNELS == 3
    assert zv.FLUX1_AE_SCALE_FACTOR == pytest.approx(0.3611)
    assert zv.FLUX1_AE_SHIFT_FACTOR == pytest.approx(0.1159)
    assert zv.FLUX1_AE_BLOCK_OUT == (128, 256, 512, 512)


def test_process_in_out_is_inverse():
    """骨架出口的归一化对：`process_out(process_in(z)) ≈ z`（fp 往返容差）+ 常数落到模块上。

    用 32 通道小档建骨架（判据是公式与常数，不是真件宽度），避免为纯数学吃 0.3 GiB。
    """
    model = zv.build_flux1_ae(device="cpu", dtype=torch.float32,
                              latent_channels=2, block_out=(32, 32, 64, 64))
    assert model.scale_factor == zv.FLUX1_AE_SCALE_FACTOR
    assert model.shift_factor == zv.FLUX1_AE_SHIFT_FACTOR
    assert model.latent_channels == 2 and model.spatial_down == 8
    z = torch.linspace(-3.0, 3.0, 96).reshape(1, 2, 4, 12)
    assert torch.allclose(model.process_out(model.process_in(z)), z, atol=1e-6)


def test_latent_shape_grid():
    """像素 -> 潜变量格：/8 且必须整除（不整除显式 `size_not_aligned`）。"""
    assert zv.latent_shape(64, 128) == (1, 16, 8, 16)
    assert zv.latent_shape(832, 1216) == (1, 16, 104, 152)
    with pytest.raises(EngineError) as e:
        zv.latent_shape(63, 128)
    assert e.value.code == "size_not_aligned"


# ---------------------------------------------------------------- 键轴


def test_map_ae_key_ldm_identity():
    """ldm/flux 拼写：原样即参数名。"""
    assert zv.map_ae_key("encoder.conv_in.weight") == "encoder.conv_in.weight"
    assert zv.map_ae_key("encoder.down.2.block.1.conv2.weight") == \
        "encoder.down.2.block.1.conv2.weight"
    assert zv.map_ae_key("decoder.mid.attn_1.proj_out.bias") == "decoder.mid.attn_1.proj_out.bias"
    assert zv.map_ae_key("decoder.norm_out.weight") == "decoder.norm_out.weight"


def test_map_ae_key_diffusers_folds():
    """diffusers 拼写折叠：尾巴名 + 解码端段序反转（`up_blocks.0` = 512 段 = `up.3`）。"""
    assert zv.map_ae_key("decoder.up_blocks.0.resnets.0.conv1.weight") == \
        "decoder.up.3.block.0.conv1.weight"
    assert zv.map_ae_key("decoder.up_blocks.2.resnets.0.conv_shortcut.weight") == \
        "decoder.up.1.block.0.nin_shortcut.weight"
    assert zv.map_ae_key("decoder.up_blocks.0.upsamplers.0.conv.weight") == \
        "decoder.up.3.upsample.conv.weight"
    assert zv.map_ae_key("encoder.down_blocks.1.downsamplers.0.conv.weight") == \
        "encoder.down.1.downsample.conv.weight"
    assert zv.map_ae_key("encoder.mid_block.attentions.0.to_q.weight") == \
        "encoder.mid.attn_1.q.weight"
    assert zv.map_ae_key("decoder.mid_block.attentions.0.to_out.0.bias") == \
        "decoder.mid.attn_1.proj_out.bias"
    assert zv.map_ae_key("decoder.mid_block.resnets.1.norm2.weight") == \
        "decoder.mid.block_2.norm2.weight"
    assert zv.map_ae_key("encoder.conv_norm_out.weight") == "encoder.norm_out.weight"


def test_map_ae_key_rejects_foreign_keys():
    """语法外键一律 None（异族解剖 / 量化卷积 / BN / 语言模型前缀）—— 装载侧记明账。"""
    for k in ["encoder.quant_conv.weight", "bn.running_mean", "model.layers.0.self_attn.q_proj.weight",
              "decoder.conv_out.weightx", "encoder.down.0.block.0.conv3.weight", "conv_in.weight"]:
        assert zv.map_ae_key(k) is None, k



# ---------------------------------------------------------------- 签名 / 解剖


def _header_shapes(path):
    return zv.header_shapes(path)


def test_vae_signature_positive_real_headers():
    """两份真件 header 都是 Flux.1 AE 解剖（`norm_out` 与 `conv_norm_out`、conv1x1 与 Linear 档）。"""
    for name in (AE_FILE, AE_FILE_ALT):
        shapes = _header_shapes(_need(name, "Flux.1 AE"))
        assert zv.vae_signature(shapes) is True, name
        assert zv.vae_kind(shapes) == "image", name
        assert all(zv.map_ae_key(k) is not None for k in shapes), name


@pytest.mark.parametrize("name", ["flux2-vae_small.safetensors", "flux2-vae.safetensors",
                                  "qwen_image_vae.safetensors", "wan2.2_vae.safetensors",
                                  "wan_2.1_vae.safetensors", "Krea2-HD-vae.safetensors"])
@pytest.mark.disk
def test_vae_signature_negative_real_headers(name):
    """异族 VAE 零假阳性：Flux2（quant_conv+bn）/ q1 谱系 / wan（5D）都不命中。"""
    shapes = _header_shapes(_need(VAE_DIR / name, "异族 VAE"))
    assert zv.vae_signature(shapes) is False, name
    assert zv.vae_kind(shapes) == "", name


def test_vae_signature_negative_synthetic():
    """合成负例（不靠磁盘）：SD15 的 4 潜通道、5D 视频档、缺 norm_out、带 quant_conv。"""
    base = {
        "encoder.conv_in.weight": (128, 3, 3, 3),
        "encoder.conv_out.weight": (32, 512, 3, 3),
        "decoder.conv_in.weight": (512, 16, 3, 3),
        "decoder.conv_out.weight": (3, 128, 3, 3),
        "encoder.down.2.downsample.conv.weight": (512, 512, 3, 3),
        "decoder.up.3.upsample.conv.weight": (512, 512, 3, 3),
        "encoder.mid.attn_1.q.weight": (512, 512, 1, 1),
        "decoder.norm_out.weight": (128,),
    }
    assert zv.vae_signature(dict(base)) is True
    sd15 = dict(base, **{"decoder.conv_in.weight": (256, 4, 3, 3),
                         "encoder.conv_out.weight": (8, 256, 3, 3)})
    assert zv.vae_signature(sd15) is False
    video = dict(base, **{"encoder.down.2.downsample.conv.weight": (512, 512, 1, 1, 1)})
    assert zv.vae_signature(video) is False
    assert zv.vae_signature({k: v for k, v in base.items()
                             if k != "decoder.norm_out.weight"}) is False
    assert zv.vae_signature(dict(base, **{"encoder.quant_conv.weight": (32, 32, 1, 1)})) is False


def test_ae_arch_facts():
    """解剖反解：4 段 / ch 128 / ch_mult (1,2,4,4) / 潜 16 / 空间 8x / double_z / mid attn。"""
    arch = zv.ae_arch(_header_shapes(_need(AE_FILE, "Flux.1 AE")))
    assert arch["ch"] == 128 and arch["ch_mult"] == (1, 2, 4, 4)
    assert arch["latent_channels"] == 16 and arch["spatial_down"] == 8
    assert arch["layers_per_block"] == 2 and arch["double_z"] is True
    assert arch["mid_attention"] is True
    assert arch["in_channels"] == 3 and arch["out_channels"] == 3


def test_ae_arch_double_z_guard():
    """`encoder.conv_out` 不是 2z 就是别家解剖（double_z 是这条路的硬事实）。"""
    shapes = {"encoder.conv_in.weight": (128, 3, 3, 3), "decoder.conv_in.weight": (512, 16, 3, 3),
              "decoder.conv_out.weight": (3, 128, 3, 3), "encoder.conv_out.weight": (16, 512, 3, 3),
              "encoder.down.0.block.0.conv1.weight": (128, 128, 3, 3)}
    with pytest.raises(EngineError) as e:
        zv.ae_arch(shapes)
    assert e.value.code == "vae_shape_bad"



# ---------------------------------------------------------------- 真件装载


@pytest.mark.heavy
@pytest.mark.disk
def test_real_ae_loads_strict_both_spellings():
    """两份真件都双向零差装进骨架（diffusers 拼写走 8 个 Linear 档的 reshape）。"""
    _, stats = zv.load_flux1_ae(_need(AE_FILE, "Flux.1 AE"), device="cpu", dtype=torch.float32)
    assert stats["missing"] == 0 and stats["unexpected"] == 0
    assert stats["mapped"] == stats["model_keys"] == stats["keys_in_file"] == 244
    assert stats["reshaped_linear"] == 0
    assert stats["latent_channels"] == 16 and stats["spatial_down"] == 8
    _, stats2 = zv.load_flux1_ae(AE_FILE_ALT, device="cpu", dtype=torch.float32)
    assert stats2["missing"] == 0 and stats2["unexpected"] == 0
    assert stats2["reshaped_linear"] == 8


@pytest.mark.heavy
@pytest.mark.disk
def test_foreign_vae_rejected_at_load():
    """签名不通过的文件在装载位就 `component_family_mismatch`（装不下就不是这族的件）。"""
    with pytest.raises(EngineError) as e:
        zv.load_flux1_ae(_need(VAE_DIR / "flux2-vae_small.safetensors", "Flux2 AE"))
    assert e.value.code == "component_family_mismatch"


@pytest.mark.heavy
def test_missing_file_is_explicit():
    with pytest.raises(EngineError) as e:
        zv.load_flux1_ae(r"F:\models\vae\__no_such_ae__.safetensors")
    assert e.value.code == "vae_not_found"


# ---------------------------------------------------------------- 数值 / 出口守卫


@pytest.mark.heavy
@pytest.mark.disk
def test_roundtrip_is_deterministic_and_tight():
    """合成图往返：后验均值确定性（逐位复现）、MSE 小、潜变量 16 通道 /8 格。"""
    model, _ = zv.load_flux1_ae(_need(AE_FILE, "Flux.1 AE"), device="cpu", dtype=torch.float32)
    img = _smooth_image(64)
    lat = model.encode_image(img)
    rec = model.decode_latent(lat)
    assert lat.shape == (1, 16, 8, 8)
    assert rec.shape == (1, 3, 64, 64)
    assert torch.equal(lat, model.encode_image(img))
    assert torch.equal(rec, model.decode_latent(lat))
    assert float(((rec - img) ** 2).mean()) < 0.02
    assert bool(torch.isfinite(rec).all())


@pytest.mark.heavy
@pytest.mark.disk
def test_sample_encode_is_seeded_and_mean_based():
    """`sample=True` 才走采样支；默认档是后验均值（出图判据要确定性）。"""
    model, _ = zv.load_flux1_ae(_need(AE_FILE, "Flux.1 AE"), device="cpu", dtype=torch.float32)
    img = _smooth_image(48)
    mode = model.encode_image(img)
    smp = model.encode_image(img, sample=True,
                             generator=torch.Generator(device="cpu").manual_seed(3))
    assert mode.shape == smp.shape == (1, 16, 6, 6)
    assert not torch.equal(mode, smp)


@pytest.mark.heavy
@pytest.mark.disk
def test_guards_on_shape_and_channels():
    """出口守卫：5 维潜变量 / 通道不符 / 非 3 通道图像都显式拒绝。"""
    model, _ = zv.load_flux1_ae(_need(AE_FILE, "Flux.1 AE"), device="cpu", dtype=torch.float32)
    with pytest.raises(EngineError) as e:
        zv.decode_latent(model, torch.zeros(1, 16, 1, 4, 4))
    assert e.value.code == "latent_shape_mismatch"
    with pytest.raises(EngineError) as e:
        zv.decode_latent(model, torch.zeros(1, 4, 4, 4))
    assert e.value.code == "latent_shape_mismatch"
    with pytest.raises(EngineError) as e:
        zv.encode_image(model, torch.zeros(1, 4, 8, 8))
    assert e.value.code == "vae_shape_bad"


def test_image_tensor_channel_guard():
    """`image_tensor` 的通道位不放过：Flux.1 AE 只吃 3 通道。"""
    from PIL import Image

    with pytest.raises(EngineError) as e:
        zv.image_tensor(Image.new("RGB", (8, 8)), 8, 8, channels=4)
    assert e.value.code == "vae_shape_bad"


@pytest.mark.heavy
@pytest.mark.disk
def test_bf16_decode_is_finite():
    """bf16 解码档：形状与有限性（出图侧按家族 dtype 解码，不靠 fp32 兜底）。"""
    model, _ = zv.load_flux1_ae(_need(AE_FILE, "Flux.1 AE"), device="cpu", dtype=torch.bfloat16)
    out = model.decode_latent(torch.zeros(1, 16, 4, 4, dtype=torch.bfloat16))
    assert out.shape == (1, 3, 32, 32) and out.dtype == torch.bfloat16
    assert bool(torch.isfinite(out).all())
