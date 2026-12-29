"""Flux2 AE（MOSS 的 VAE）装载与潜空间打包的对账（M10）：真件 251 键 + 打包/BN 往返。

判据分两层：
  · **结构**：真件 251 键 = diffusers `Encoder`/`Decoder` 248 键 + `bn.*` 3 键，一鍵不差（strict）；
  · **数值**：平滑合成图 `encode -> decode` 的 MSE 与潜变量尺度（BN 归一化后应落在单位量级）。
真件不在本机时磁盘组 skip。
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import registry  # noqa: E402
from neolab.errors import EngineError  # noqa: E402
from neolab.parts.flux2 import ae  # noqa: E402
from neolab.parts.moss import dit as moss_dit  # noqa: E402

# 重件：AE 真件 strict 装载 + 1024² 编解码往返全在 CPU 权重上跑，是这台机器常驻大模型时的
# 卡死源 —— 显存/内存余量不足时由 `tests/conftest.py` 的 RAM window 闸摘出默认队列。
pytestmark = [pytest.mark.heavy]

AE_PATH = registry.MODEL_ROOT / "vae" / "flux2-vae_small.safetensors"   # 模型根派生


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


def test_patchify_grid_matches_moss():
    """同样的 2x2 打包格：`flux2.ae.patchify` 与 MOSS DiT 的 `patchify` 逐元素同，且互逆。"""
    x = torch.randn(2, 3, 8, 10)
    assert torch.equal(ae.patchify(x, 2), moss_dit.patchify(x, 2))
    assert torch.equal(ae.unpatchify(ae.patchify(x, 2), 2), x)


def test_config_channel_math():
    """通道事实链：AE 潜 32 -> 打包 128 = MOSS DiT 入口；编码端 128 系 / 解码端 96 系。"""
    assert ae.FLUX2_AE_LATENT * ae.FLUX2_AE_PATCH ** 2 == 128
    assert ae.FLUX2_AE_BLOCK_OUT[0] == 128 and ae.FLUX2_AE_DEC_BLOCK_OUT[-1] == 384
    assert ae.FLUX2_AE_DEC_BLOCK_OUT[-1] // 4 == 96      # decoder.conv_out 入口宽
    assert ae.FLUX2_AE_BN_EPS == 1e-4


@pytest.mark.disk
def test_real_ae_loads_strict():
    """真件 251 键一鍵不差地装进 builder（248 模型键 + 3 个 BN 键）。"""
    model, stats = ae.load_flux2_ae(_need(AE_PATH, "Flux2 AE"))
    assert stats["keys"] == 251 and stats["model_keys"] == 248
    assert stats["bn_channels"] == 128 and stats["latent_channels"] == 32
    assert stats["patch"] == 2
    assert len(model.vae.state_dict()) == 248


@pytest.mark.disk
def test_roundtrip_on_smooth_image():
    """平滑图往返：潜变量单位量级、重建 MSE < 0.01、解码确定（同输入逐位同）。"""
    model, _ = ae.load_flux2_ae(_need(AE_PATH, "Flux2 AE"))
    img = _smooth_image()
    latent = model.encode(img)
    out = model.decode(latent)
    assert latent.shape == (1, 128, 4, 4) and out.shape == (1, 3, 64, 64)
    assert torch.isfinite(latent).all() and torch.isfinite(out).all()
    assert 0.5 < float(latent.std()) < 1.5 and float(latent.abs().max()) < 8.0
    assert float((out - img).square().mean()) < 1e-2
    assert torch.equal(out, model.decode(latent))


@pytest.mark.disk
def test_decode_zero_latent_is_finite():
    """零潜变量解码也要出有限图（总上采样 = patch 2 × 解码 8 = 16x）。"""
    model, _ = ae.load_flux2_ae(_need(AE_PATH, "Flux2 AE"))
    out = model.decode(torch.zeros(1, 128, 2, 2))
    assert out.shape == (1, 3, 32, 32)
    assert torch.isfinite(out).all()


def test_missing_latent_bn_is_rejected(tmp_path):
    """没有 `bn.running_*` 的 AE 不是 Flux2 那条路 -> 显式 `vae_shape_bad`，不静默降级。"""
    from safetensors.torch import save_file

    p = tmp_path / "no_bn.safetensors"
    save_file({"quant_conv.weight": torch.zeros(64, 64, 1, 1)}, str(p))
    with pytest.raises(EngineError) as exc:
        ae.load_flux2_ae(p)
    assert exc.value.code == "vae_shape_bad"
    assert "bn.running_mean" in exc.value.details["missing"]
