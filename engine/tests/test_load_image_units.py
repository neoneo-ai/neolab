"""生图装载器纯函数单测（不碰权重大文件）：VAE 口径 / DiT token 口径 / TE 结构推导。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.parts.q21.keymap import fit_shape  # noqa: E402
from neolab.parts.q21.dit import (  # noqa: E402
    IMG_TOKENS_PER_SLOT, append_target_slots, build_q21_dit, pack_latents,
    text_only_mask, unpack_latents,
)
from neolab.parts.qwen3vl.te import (  # noqa: E402
    PROMPT_TEMPLATE_T2I, PROMPT_TEMPLATE_TI2I, SYS_PROMPT, ref_size, te_cfg,
)
from neolab.parts.q21.vae import (  # noqa: E402
    denormalize_latent, image_tensor, latent_shape, normalize_latent, to_image_tensor,
    vae_variant,
)


def _fake_vae(channels):
    mean = [0.05 * i for i in range(channels)]
    std = [1.0 + 0.1 * i for i in range(channels)]
    return SimpleNamespace(config=SimpleNamespace(latents_mean=mean, latents_std=std))


def test_latent_shape():
    assert latent_shape("q1", 1024, 1024) == (1, 16, 1, 128, 128)
    assert latent_shape("q21", 1024, 1024) == (1, 64, 1, 64, 64)
    assert latent_shape("q21", 64, 128) == (1, 64, 1, 4, 8)
    with pytest.raises(ValueError):
        latent_shape("q21", 100, 100)


def test_normalize_denormalize_roundtrip():
    vae = _fake_vae(8)
    latent = torch.randn(2, 8, 1, 4, 4)
    back = denormalize_latent(normalize_latent(latent, vae), vae)
    assert torch.allclose(back, latent, atol=1e-5)
    norm = normalize_latent(latent, vae)
    assert abs(float(norm.mean())) < 1.5  # 逐通道中心化后不应爆量
    with pytest.raises(ValueError):
        normalize_latent(torch.randn(1, 3, 1, 2, 2), vae)


def test_vae_variant_detection():
    # header 侧根卷积键是上游命名 conv1/conv2（= diffusers 的 quant_conv/post_quant_conv）
    q21 = {"conv1.weight": (128, 128, 1, 3, 3),
           "encoder.downsamples.0.downsamples.0.residual.2.weight": (64, 64, 1, 3, 3)}
    q1 = {"conv1.weight": (32, 32, 1, 3, 3),
          "encoder.downsamples.0.residual.2.weight": (16, 16, 1, 3, 3)}
    assert vae_variant(q21) == "q21"
    assert vae_variant(q1) == "q1"
    with pytest.raises(ValueError):  # 嵌套层级 = 2.1，但 quant_conv 通道对不上
        vae_variant({"conv1.weight": (32, 32, 1, 3, 3),
                     "encoder.downsamples.0.downsamples.0.residual.2.weight": (1, 1, 1, 3, 3)})


def test_pack_unpack_identity_and_mask_len():
    g = torch.Generator(device="cpu").manual_seed(0)
    lat5 = torch.randn(1, 64, 1, 8, 8, generator=g)
    packed = pack_latents(lat5)
    assert packed.shape == (1, 64, 64)
    assert torch.equal(unpack_latents(packed, 8, 8), lat5)
    with pytest.raises(ValueError):
        pack_latents(torch.randn(1, 64, 2, 4, 4))
    with pytest.raises(ValueError):
        unpack_latents(packed, 9, 8)

    mask = append_target_slots(text_only_mask(16), packed.shape[1])
    assert mask.shape == (1, 16 + packed.shape[1] // IMG_TOKENS_PER_SLOT)
    assert mask[0, 16:].all() and not mask[0, :16].any()
    with pytest.raises(ValueError):
        append_target_slots(text_only_mask(4), 6)


def test_fit_shape_5d_to_4d():
    w5 = torch.zeros(64, 64, 1, 3, 3)
    w4 = fit_shape(w5, (64, 64, 3, 3))
    assert w4.dim() == 4 and tuple(w4.shape) == (64, 64, 3, 3)
    assert fit_shape(w4, (64, 64, 3, 3)).dim() == 4
    with pytest.raises(ValueError):
        fit_shape(torch.zeros(8, 8, 3, 3), (16, 8, 3, 3))


def test_to_image_tensor_channels_and_range(tmp_path):
    from PIL import Image

    src = tmp_path / "x.png"
    Image.fromarray((torch.arange(3 * 32 * 32, dtype=torch.float32)
                     .remainder(256).to(torch.uint8).reshape(32, 32, 3).numpy())).save(src)
    x3 = to_image_tensor(src, size=64, channels=3)
    assert x3.shape == (1, 3, 1, 64, 64)
    assert -1.0 <= float(x3.min()) and float(x3.max()) <= 1.0
    x4 = to_image_tensor(src, size=64, channels=4)
    assert x4.shape == (1, 4, 1, 64, 64)
    assert torch.allclose(x4[0, 3], torch.ones(1, 64, 64, dtype=x4.dtype))


def _te_shapes():
    return {
        "model.embed_tokens.weight": (151936, 4096),
        "model.norm.weight": (4096,),
        "model.layers.0.self_attn.q_norm.weight": (128,),
        "model.layers.0.self_attn.q_proj.weight": (4096, 4096),
        "model.layers.0.self_attn.k_proj.weight": (1024, 4096),
        "model.layers.0.mlp.gate_proj.weight": (12288, 4096),
        "model.layers.11.self_attn.q_proj.weight": (4096, 4096),
        "model.visual.blocks.0.norm1.weight": (1024,),
        "model.visual.blocks.5.norm1.weight": (1024,),
        "model.visual.blocks.0.mlp.linear_fc1.weight": (6144, 1024),
        "model.visual.blocks.0.attn.qkv.weight": (3072, 1024),
        "model.visual.merger.linear_fc2.weight": (4096, 4096),
        "model.visual.pos_embed.weight": (2304, 1024),
        "model.visual.patch_embed.proj.weight": (1024, 3, 2, 16, 16),
        "model.visual.deepstack_merger_list.0.norm.weight": (4096,),
        "model.visual.deepstack_merger_list.2.norm.weight": (4096,),
        "lm_head.weight": (151936, 4096),
    }


def test_te_cfg_derivation():
    c = te_cfg(_te_shapes())
    assert c["num_hidden_layers"] == 12
    assert c["hidden_size"] == 4096
    assert c["num_attention_heads"] == 32 and c["num_key_value_heads"] == 8
    assert c["head_dim"] == 128 and c["intermediate_size"] == 12288
    assert c["vision_depth"] == 6 and c["vision_hidden"] == 1024
    assert c["vision_patch_size"] == 16 and c["vision_temporal_patch_size"] == 2
    assert c["vision_in_channels"] == 3 and c["deepstack_count"] == 2
    assert c["has_lm_head"] is True
    assert c["has_lm_head"] is True and not c.get("vocab_size") == 4096


def test_prompt_template_shape():
    text = PROMPT_TEMPLATE_T2I.format("a red cube")
    assert text.startswith("<|im_start|>system\n")
    assert SYS_PROMPT in text and "<|im_start|>user\na red cube<|im_end|>" in text
    assert text.endswith("<|im_start|>assistant\n")


def test_ref_size_area_and_align():
    from PIL import Image

    assert ref_size(Image.new("RGB", (512, 512)), 1024) == (1024, 1024)
    w, h = ref_size(Image.new("RGB", (864, 1280)), 1024)
    assert (w, h) == (832, 1248)  # 32 对齐（round 到最近 32），面积保持比例
    assert w % 32 == 0 and h % 32 == 0
    assert abs(w * h - 1024 ** 2) <= 32 * 1024
    # 视觉格与 VAE 潜变量格同源：32 对齐保证 h/16、w/16 都是整数，2x2 merge 后
    # 每格 1 个 image token，和 pack 后的潜变量 token 数相等（范本 build_token_metadata 的硬要求）
    lat = latent_shape("q21", h, w)
    assert lat[3] == h // 16 and lat[4] == w // 16


def test_ti2i_template_block_and_multi_slot():
    block = "<image1><|vision_start|><|image_pad|><|vision_end|>"
    text = PROMPT_TEMPLATE_TI2I.format("a red cube")
    assert block in text and "a red cube<|im_end|>" in text
    # 多图槽：把 <image1> 段复制成 N 段，prompt 位置不动
    refs = " ".join(f"<image{i + 1}><|vision_start|><|image_pad|><|vision_end|>"
                    for i in range(2))
    multi = PROMPT_TEMPLATE_TI2I.replace(block, refs).format("a red cube")
    assert multi.count("<|image_pad|>") == 2
    assert "<|im_start|>user\n<image1>" in multi


def test_image_tensor_four_channel_range():
    from PIL import Image

    src = Image.fromarray(
        torch.arange(3 * 32 * 32).remainder(256).to(torch.uint8)
        .reshape(32, 32, 3).numpy()).convert("L")
    x = image_tensor(src, 64, 64, dtype=torch.bfloat16)
    assert x.shape == (1, 4, 1, 64, 64)  # 2.1 VAE 读 4 通道，灰度先转 RGBA
    assert x.dtype == torch.bfloat16
    assert -1.0 <= float(x.min()) and float(x.max()) <= 1.0
    assert torch.allclose(x[0, 3].float(), torch.ones(1, 64, 64))


def test_image_tensor_channel_modes():
    """参考图通道数按 VAE 口径收敛：2.1 = 4 通道（RGBA），q1 = 3 通道（RGB）。

    普通参考图是 RGB：原样透传会撞 2.1 VAE 的 4 通道 `conv_in`（引擎自己的输出是 RGBA，
    所以只在外部参考图上暴露；`data/ref_style_*.png` 就是 RGB）。
    """
    from PIL import Image

    rgb = Image.fromarray(
        torch.arange(3 * 16 * 16).remainder(256).to(torch.uint8).reshape(16, 16, 3).numpy(),
        mode="RGB")
    x4 = image_tensor(rgb, 16, 16, dtype=torch.float32)
    x3 = image_tensor(rgb, 16, 16, dtype=torch.float32, channels=3)
    assert x4.shape == (1, 4, 1, 16, 16) and x3.shape == (1, 3, 1, 16, 16)
    assert torch.allclose(x4[:, 3], torch.ones_like(x4[:, 3]))  # alpha 补全 1
    assert torch.allclose(x4[:, :3], x3)                        # RGB 三通道逐位一致
    # 反向也收敛：RGBA 源在 channels=3 时丢 alpha，不报错
    assert image_tensor(rgb.convert("RGBA"), 16, 16, dtype=torch.float32,
                        channels=3).shape == (1, 3, 1, 16, 16)


# --- 骨架实体化口径（装载瞬态的根，见 reports/engine-core/families-api.md §4） ---
# 骨架整块实体化 = 整副 bf16 参数体积的装载瞬态（≈ 2x 常驻）；走 meta 逐张量落地后
# 瞬态只剩单张量。以下三条守住这条口径不被悄悄改回去（骨架构造不分配存储，测试很廉价）。

Q21_PROBE_PARAM = "transformer_blocks.0.attn.to_q.weight"


def _q21_skeleton(param_device):
    return build_q21_dit(device="cpu", dtype=torch.bfloat16, param_device=param_device)


def test_skeleton_meta_params_keep_buffers_real():
    model = _q21_skeleton("meta")
    params = list(model.parameters())
    assert params and all(p.is_meta for p in params)
    # 骨架不实体化也要把 dtype 钉在参数声明上：meta 参数默认 float32，落参沿声明的
    # dtype，不钉住就会把 bf16 请求跑成 float32 权重（常驻翻倍、前向 dtype 也变）
    assert all(p.dtype == torch.bfloat16 for p in params)
    # 非持久 buffer 不能跟着骨架进 meta：`__init__` 算出的 rope 表进了 meta 就是垃圾，
    # 而装载器只填 Parameter、永远填不到它（reports/h3/heartbeat.md 第 1 条同一个坑）
    freqs = model.time_text_embed.time_proj.freqs
    assert not freqs.is_meta and freqs.device.type == "cpu"
    assert torch.isfinite(freqs.float()).all()


def test_skeleton_materializes_params_by_default():
    params = list(_q21_skeleton(None).parameters())
    assert params and not any(p.is_meta for p in params)


def test_put_param_lands_and_set_param_refuses_meta():
    from neolab.quant.mount import put_param, resident_bytes, set_param

    model = _q21_skeleton("meta")
    target = dict(model.named_parameters())[Q21_PROBE_PARAM]
    shape = tuple(target.shape)
    assert resident_bytes(model) == 0            # meta 参数无存储：骨架零常驻
    # meta 上 copy_ 静默成功（实测不写任何存储）：set_param 必须显式拒，
    # 否则参数留在 meta 而装载统计已记账，strict 抓不到、要到 .to(device) 才炸
    with pytest.raises(TypeError):
        set_param(model, Q21_PROBE_PARAM, torch.ones(shape, dtype=torch.bfloat16))
    assert dict(model.named_parameters())[Q21_PROBE_PARAM].is_meta
    put_param(model, Q21_PROBE_PARAM, torch.full(shape, 0.5, dtype=torch.float32))
    landed = dict(model.named_parameters())[Q21_PROBE_PARAM]
    assert not landed.is_meta and tuple(landed.shape) == shape
    assert landed.dtype == target.dtype          # dtype 由骨架声明说了算
    assert landed.device.type == "cpu"
    assert resident_bytes(model) == landed.numel() * landed.element_size()
    with pytest.raises(ValueError):              # 形状不匹配 = 显式失败，不静默 reshape
        put_param(model, Q21_PROBE_PARAM, torch.ones((shape[0] + 1, shape[1]),
                                                     dtype=torch.bfloat16))


def test_attach_qt_lands_on_meta_skeleton():
    """int8 码直挂走的是 meta 骨架（装载器主路）：删 Parameter 槽 + 直挂 QuantizedTensor。"""
    from comfy_kitchen.tensor.base import QuantizedTensor

    from neolab.quant.mount import attach_qt, qt_from, resident_bytes

    model = _q21_skeleton("meta")
    target = dict(model.named_parameters())[Q21_PROBE_PARAM]
    shape = tuple(target.shape)
    attach_qt(model, Q21_PROBE_PARAM,
              qt_from(torch.zeros(shape, dtype=torch.int8),
                      torch.ones(shape[0], dtype=torch.float32), torch.bfloat16))
    weight = model.transformer_blocks[0].attn.to_q.weight
    assert isinstance(weight, QuantizedTensor)
    assert Q21_PROBE_PARAM not in dict(model.named_parameters())
    # 常驻只数量化码本体（scale 在 Params 里，`tensor_blob_bytes` 不计——既有口径）
    assert resident_bytes(model) == shape[0] * shape[1]