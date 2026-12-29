r"""pi-H3 adapter 装载单测（`parts/h3/adapter.py`）。

覆盖：签名判定（与 ComfyUI/kohya/别族互斥）、期望键集、小骨架上的
attach→生效→release 全生命周期（LoRA 旁路数值 + 覆盖 dtype/值 + 还原逐位）、
失败零残留（键集/形状/格式三类显式拒）、标准骨架拒 pruned adapter，
以及真件（F:\models\loras\pi_h3\）的键集/形状/码型对账（disk 门，不载权重）。
"""
import json
import struct
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.core import registry                                     # noqa: E402
from neolab.errors import EngineError                                # noqa: E402
from neolab.parts.h3.adapter import (LORA_MODULES,                    # noqa: E402
                                     adapter_signature, expected_adapter_keys,
                                     load_adapter, release_adapter)
from neolab.parts.h3.pruned import make_pruned                       # noqa: E402

ADAPTER_DIR = registry.MODEL_ROOT / "loras" / "pi_h3"                # 模型根派生

# 小骨架：与 test_h3_pruned 同配置（hidden 64 / heads 2 × 128 / ffn 128 / 2 块）
SMALL_CONFIG = dict(num_attention_heads=2, attention_head_dim=128, hidden_size=64,
                    num_layers=2, num_refiner_layers=1, ffn_dim=128, text_dim=32,
                    freq_dim=16, time_embed_hidden_dim=64, time_embed_dim=32)
# 小骨架上三个 LoRA 目标模块的 (A 形, B 形)：weight [out, in]
SMALL_SHAPES = {"attn.to_out.0": (256, 64), "ff.net.0.proj": (64, 256),
                "ff.net.2": (128, 64)}


def write_f32_safetensors(path, tensors):
    """最小 safetensors 写者（F32 only，与 units/pruned 测试同一条读侧口径）。"""
    offset, header = 0, {}
    for key, tensor in tensors.items():
        tensor = tensor.contiguous()
        nbytes = tensor.numel() * tensor.element_size()
        header[key] = {"dtype": "F32", "shape": list(tensor.shape),
                       "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        for tensor in tensors.values():
            fh.write(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return path


def synthetic_adapter_tensors(num_blocks=2, rank=4):
    """期望键集全量的合成 adapter（形状按 SMALL_CONFIG 的骨架算）。"""
    tensors = {}
    for n in range(num_blocks):
        for mod, (in_features, out_features) in SMALL_SHAPES.items():
            tensors[f"transformer_blocks.{n}.{mod}.lora_A.weight"] = \
                torch.randn(rank, in_features) * 0.02
            tensors[f"transformer_blocks.{n}.{mod}.lora_B.weight"] = \
                torch.randn(out_features, rank) * 0.02
        # pruned adaln：Linear(rank 8, 6*hidden*3)
        tensors[f"transformer_blocks.{n}.adaln_proj.linear.weight"] = \
            torch.randn(6 * 64 * 3, 8) * 0.02
    tensors["proj_out.weight"] = torch.randn(96, 64) * 0.02
    tensors["proj_out.bias"] = torch.randn(96) * 0.02
    tensors["norm_out.linear.weight"] = torch.randn(128, 8) * 0.02
    tensors["norm_out.linear.bias"] = torch.randn(128) * 0.02
    tensors["norm_out.norm.weight"] = torch.randn(64) * 0.1 + 1.0
    tensors["audio_proj_out.weight"] = torch.randn(32, 64) * 0.02
    tensors["audio_proj_out.bias"] = torch.randn(32) * 0.02
    return tensors


def small_model(pruned=True, seed=7):
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
    torch.manual_seed(seed)
    model = MiniMaxH3Transformer3DModel(**SMALL_CONFIG)
    if pruned:
        make_pruned(model, torch.randn(1025, 8))
    return model


# ---------------- 签名与期望键集 ----------------

def test_adapter_signature():
    keys = sorted(synthetic_adapter_tensors())
    assert adapter_signature(keys) is True
    # ComfyUI H3 形态（qkv_proj/fc1 + diffusion_model 前缀）= 负
    assert adapter_signature(["diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight"]) is False
    assert adapter_signature(["blocks.0.attn.out_proj.lora_A.weight"]) is False
    # kohya 平铺 = 负
    assert adapter_signature(["lora_unet_blocks_0_attn_to_qkv_proj.lora_down.weight"]) is False
    # 别族原生名（z_image 风格）= 负
    assert adapter_signature(["attention.qkv.lora_A.weight",
                              "adaln_proj.linear.weight"]) is False
    # 只有 LoRA 没有 adaln 覆盖 = 负（不是 pi-H3 形态）
    partial = [k for k in keys if "adaln" not in k]
    assert adapter_signature(partial) is False
    # 只有 adaln 覆盖没有 LoRA = 负
    partial2 = [k for k in keys if "lora" not in k]
    assert adapter_signature(partial2) is False


def test_expected_adapter_keys():
    keys = expected_adapter_keys(50)
    assert len(keys) == 50 * 7 + 7 == 357
    assert "transformer_blocks.0.attn.to_out.0.lora_A.weight" in keys
    assert "transformer_blocks.49.adaln_proj.linear.weight" in keys
    assert "transformer_blocks.50.adaln_proj.linear.weight" not in keys
    assert all(k in keys for k in ("proj_out.weight", "norm_out.norm.weight",
                                   "audio_proj_out.bias"))
    # 签名对期望键集恒真（自洽）
    assert adapter_signature(sorted(keys)) is True


# ---------------- 生命周期 ----------------

def test_load_release_lifecycle(tmp_path):
    model = small_model(pruned=True)
    model.eval()
    tensors = synthetic_adapter_tensors()
    path = write_f32_safetensors(tmp_path / "adapter.safetensors", tensors)

    lin = model.transformer_blocks[0].attn.to_out[0]
    x = torch.randn(1, 4, 256)
    with torch.no_grad():
        base_out = lin(x).clone()
        proj_w = model.proj_out.weight.detach().clone()
        proj_b = model.proj_out.bias.detach().clone()
        adaln_w = model.transformer_blocks[1].adaln_proj.linear.weight.detach().clone()
        norm_w = model.norm_out.norm.weight.detach().clone()

    state = []
    stats = load_adapter(str(path), model, device="cpu", state=state, scale=2.0)
    assert stats == {"file": "adapter.safetensors", "lora": 6, "overrides": 9,
                     "scale": 2.0}
    assert len(state) == 15          # 6 个前向旁路 + 9 条覆盖

    # LoRA 旁路生效：out = base + scale·(x@Aᵀ@Bᵀ)（bf16 支路，attach_branch 口径）
    with torch.no_grad():
        out = lin(x)
        a = tensors["transformer_blocks.0.attn.to_out.0.lora_A.weight"].to(torch.bfloat16)
        b = tensors["transformer_blocks.0.attn.to_out.0.lora_B.weight"].to(torch.bfloat16)
        delta = (2.0 * ((x.to(torch.bfloat16) @ a.t()) @ b.t())).to(base_out.dtype)
        assert torch.allclose(out, base_out + delta, atol=1e-5, rtol=1e-4)
        assert not torch.equal(out, base_out)

    # 覆盖生效（小骨架全 fp32：F32 张量逐位落位）
    assert torch.equal(model.proj_out.weight, tensors["proj_out.weight"])
    assert torch.equal(model.proj_out.bias, tensors["proj_out.bias"])
    assert torch.equal(model.transformer_blocks[1].adaln_proj.linear.weight,
                       tensors["transformer_blocks.1.adaln_proj.linear.weight"])
    assert torch.equal(model.norm_out.norm.weight, tensors["norm_out.norm.weight"])

    # release：前向旁路卸净 + 覆盖逐位还原
    restored = release_adapter(model, state)
    assert restored == 15
    with torch.no_grad():
        assert torch.equal(lin(x), base_out)
    assert torch.equal(model.proj_out.weight, proj_w)
    assert torch.equal(model.proj_out.bias, proj_b)
    assert torch.equal(model.transformer_blocks[1].adaln_proj.linear.weight, adaln_w)
    assert torch.equal(model.norm_out.norm.weight, norm_w)


def test_override_dtype_follows_target(tmp_path):
    """覆盖 dtype 跟随目标参数：bf16 骨架上 F32 张量落 bf16（不升精度、不炸 dtype）。"""
    model = small_model(pruned=True).to(torch.bfloat16)
    tensors = synthetic_adapter_tensors()
    path = write_f32_safetensors(tmp_path / "adapter.safetensors", tensors)
    state = []
    load_adapter(str(path), model, device="cpu", state=state)
    assert model.proj_out.weight.dtype == torch.bfloat16
    assert torch.equal(model.proj_out.weight, tensors["proj_out.weight"].to(torch.bfloat16))
    release_adapter(model, state)
    assert model.proj_out.weight.dtype == torch.bfloat16


# ---------------- 显式拒 + 失败零残留 ----------------

def _snapshot(model):
    lin = model.transformer_blocks[0].attn.to_out[0]
    return lin.forward, model.proj_out.weight.detach().clone()


def _assert_untouched(model, before):
    after = _snapshot(model)
    assert after[0] == before[0]              # 绑定方法按 (实例, 函数) 比较
    assert torch.equal(after[1], before[1])


def test_rejects_foreign_format(tmp_path):
    model = small_model()
    before = _snapshot(model)
    comfy = {"diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": torch.randn(4, 8),
             "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": torch.randn(8, 4)}
    path = write_f32_safetensors(tmp_path / "comfy.safetensors", comfy)
    state = []
    with pytest.raises(EngineError) as ei:
        load_adapter(str(path), model, device="cpu", state=state)
    assert ei.value.code == "adapter_unsupported"
    assert state == []
    _assert_untouched(model, before)


def test_missing_and_extra_keys_rejected(tmp_path):
    model = small_model()
    tensors = synthetic_adapter_tensors()
    # 缺一键（半截 adapter）
    broken = dict(tensors)
    broken.pop("transformer_blocks.1.ff.net.2.lora_B.weight")
    path = write_f32_safetensors(tmp_path / "missing.safetensors", broken)
    state = []
    with pytest.raises(EngineError) as ei:
        load_adapter(str(path), model, device="cpu", state=state)
    assert ei.value.code == "adapter_keys_mismatch"
    assert ei.value.details["missing_total"] == 1
    assert state == []
    # 多一键（DWD 一类没验收的形态）
    extra = dict(tensors)
    extra["dwd_linear_head.weight"] = torch.randn(8, 8)
    path2 = write_f32_safetensors(tmp_path / "extra.safetensors", extra)
    state2 = []
    with pytest.raises(EngineError) as ei2:
        load_adapter(str(path2), model, device="cpu", state=state2)
    assert ei2.value.code == "adapter_keys_mismatch"
    assert ei2.value.details["extra_total"] == 1
    assert state2 == []


def test_shape_mismatch_zero_mutation(tmp_path):
    model = small_model()
    tensors = synthetic_adapter_tensors()
    tensors["transformer_blocks.0.attn.to_out.0.lora_A.weight"] = torch.randn(4, 999)
    path = write_f32_safetensors(tmp_path / "bad.safetensors", tensors)
    before = _snapshot(model)
    state = []
    with pytest.raises(EngineError) as ei:
        load_adapter(str(path), model, device="cpu", state=state)
    assert ei.value.code == "adapter_shape_mismatch"
    assert state == []
    _assert_untouched(model, before)


def test_standard_skeleton_rejects_pruned_adapter(tmp_path):
    """标准骨架配 pruned adapter = 显式拒（覆盖形状仲裁在装载前全量校验）。

    小标准骨架 time_embed_dim=32：`norm_out.linear` 是 [128, 32]，adapter 给
    [128, 8]（pruned rank-8）——形状校验先炸在这里（块级 adaln [1152, 32] vs
    [1152, 8] 同理），零改动。
    """
    model = small_model(pruned=False)
    tensors = synthetic_adapter_tensors()
    path = write_f32_safetensors(tmp_path / "adapter.safetensors", tensors)
    before = _snapshot(model)
    state = []
    with pytest.raises(EngineError) as ei:
        load_adapter(str(path), model, device="cpu", state=state)
    assert ei.value.code == "adapter_shape_mismatch"
    assert ei.value.details["target"].startswith(("norm_out.", "transformer_blocks."))
    assert ei.value.details["tensor"] == [128, 8]
    assert state == []
    _assert_untouched(model, before)


# ---------------- 真件结构对账（disk 门，只读键/形状/码型） ----------------

@pytest.mark.disk
def test_real_adapter_file_structure():
    from safetensors import safe_open

    for name, expect_blocks in (("pi_h3_1_5_4step_adapter.safetensors", 50),
                                ("pi_h3_1_5_2step_adapter.safetensors", 50)):
        path = ADAPTER_DIR / name
        if not path.is_file():
            pytest.skip(f"真件不在本机：{path}")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            assert len(keys) == 357, (name, len(keys))
            assert adapter_signature(keys) is True
            assert set(keys) == expected_adapter_keys(expect_blocks), name
            spot = {"transformer_blocks.0.attn.to_out.0.lora_A.weight": ((64, 7168), "F16"),
                    "transformer_blocks.0.attn.to_out.0.lora_B.weight": ((5376, 64), "F16"),
                    "transformer_blocks.49.ff.net.0.proj.lora_B.weight": ((28672, 64), "F16"),
                    "transformer_blocks.0.adaln_proj.linear.weight": ((96768, 8), "F16"),
                    "proj_out.weight": ((96, 5376), "F16"),
                    "norm_out.linear.weight": ((10752, 8), "F16"),
                    "audio_proj_out.bias": ((32,), "F16")}
            for key, (shape, dtype) in spot.items():
                sl = f.get_slice(key)
                assert tuple(sl.get_shape()) == shape, (name, key, sl.get_shape())
                assert sl.get_dtype() == dtype, (name, key, sl.get_dtype())