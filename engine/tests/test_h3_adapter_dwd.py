r"""pi-H3 DWD adapter 装载单测（`parts/h3/adapter.py` dwd 形态 + `dit.py` 流式守卫）。

覆盖：三态变体判定、块分类键集派生与显式拒、期望键集计数、全量校验零改动
（缺固定键 / 多键 / 新建模块形状不符）、DWD 新建模块 + norm_out 捕获钩子 +
release 零残留往返、QT 目标覆盖 = 显式 bf16 Parameter（D5）与
`attach_qt_streaming` 类型守卫（覆盖不被流式 hook 打回基座量化权重），
以及真件（F:\models\loras\pi_h3\）的键集/形状/码型对账（disk 门，不载权重）。

小骨架（4 块）与 test_h3_adapter 同配置、num_layers 提到 4：blocks 0–2 = LoRA
形态、block 3 = 覆盖形态（真件 46/4 分界等比缩小）。DWD 新建模块走 tiny 表
monkeypatch（`dwd_mod.expected_dwd_module_shapes` / `dwd_mod.build_dwd_modules`——
adapter.py 惰性取 dwd，patch 落 dwd 模块侧）——真几何 3.55GiB 档单测不碰；真几何
只对 disk 门真件对账（键形表本身另有 test_h3_dwd 专测）。
"""
import json
import struct
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.core import registry                                    # noqa: E402
from neolab.errors import EngineError                               # noqa: E402
from neolab.parts.h3 import adapter as adapter_mod                 # noqa: E402
from neolab.parts.h3 import dwd as dwd_mod                         # noqa: E402
from neolab.parts.h3.adapter import (DWD_CAPTURE_ATTR,              # noqa: E402
                                     adapter_signature, adapter_variant,
                                     classify_dwd_blocks, expected_adapter_keys,
                                     load_adapter, release_adapter)
from neolab.parts.h3.dit import attach_qt_streaming                 # noqa: E402
from neolab.parts.h3.pruned import make_pruned                      # noqa: E402
from neolab.quant.mount import attach_qt, qt_from                   # noqa: E402

DWD_ADAPTER_PATH = registry.MODEL_ROOT / "loras" / "pi_h3" / \
    "pi_h3_1_5_4step_dwd_adapter.safetensors"                       # 模型根派生

# 小骨架：与 test_h3_adapter 同配置，num_layers 2 → 4（3 LoRA 块 + 1 覆盖块）
SMALL_CONFIG = dict(num_attention_heads=2, attention_head_dim=128, hidden_size=64,
                    num_layers=4, num_refiner_layers=1, ffn_dim=128, text_dim=32,
                    freq_dim=16, time_embed_hidden_dim=64, time_embed_dim=32)
# LoRA 目标模块 (in_features, out_features)：weight = [out, in]（与 test_h3_adapter 同口径）
SMALL_SHAPES = {"attn.to_out.0": (256, 64), "ff.net.0.proj": (64, 256),
                "ff.net.2": (128, 64)}
# 覆盖形态块的整权重（weight = [out, in]，= SMALL_SHAPES 反转）
OVERRIDE_SHAPES = {"attn.to_out.0": (64, 256), "ff.net.0.proj": (256, 64),
                   "ff.net.2": (64, 128)}
ADALN_SHAPE = (1152, 8)          # pruned adaln：Linear(rank 8, 6*hidden*3)

# ---- tiny DWD 表（monkeypatch 真几何；键名与真 state_dict 逐词同构） ----
TINY_DIM, TINY_HIDDEN, TINY_R = 8, 4, 2      # refiner dim / norm_out hidden / adaln rank
TINY_EXP, TINY_REG, TINY_FFN = 2, 2, 16     # Sol expansion / register token 数 / FFN 隐层
TINY_PX, TINY_FF_PX = 24, 16                # proj_out / first_frame_proj_out 输出维


def tiny_dwd_shapes():
    """23 键 = dwd_norm_out ×2 + refiner 固定 ×9 + blocks.0 ×12（与真表同构、维缩小）。"""
    p = "dwd_pixel_refiner."
    shapes = {
        "dwd_norm_out.linear.weight": (2 * TINY_HIDDEN, TINY_R),
        "dwd_norm_out.linear.bias": (2 * TINY_HIDDEN,),
        p + "feature_expand.weight": (TINY_DIM * TINY_EXP * TINY_EXP, TINY_HIDDEN),
        p + "feature_expand.bias": (TINY_DIM * TINY_EXP * TINY_EXP,),
        p + "register_tokens": (1, TINY_REG, TINY_DIM),
        p + "norm_out.weight": (TINY_DIM,),
        p + "norm_out.bias": (TINY_DIM,),
        p + "proj_out.weight": (TINY_PX, TINY_DIM),
        p + "proj_out.bias": (TINY_PX,),
        p + "first_frame_proj_out.weight": (TINY_FF_PX, TINY_DIM),
        p + "first_frame_proj_out.bias": (TINY_FF_PX,),
    }
    b = p + "blocks.0."
    shapes.update({
        b + "attn.to_qkv.weight": (3 * TINY_DIM, TINY_DIM),
        b + "attn.to_qkv.bias": (3 * TINY_DIM,),
        b + "attn.to_out.weight": (TINY_DIM, TINY_DIM),
        b + "attn.to_out.bias": (TINY_DIM,),
        b + "ff.w1.weight": (2 * TINY_FFN, TINY_DIM),
        b + "ff.w1.bias": (2 * TINY_FFN,),
        b + "ff.w2.weight": (TINY_DIM, TINY_FFN),
        b + "ff.w2.bias": (TINY_DIM,),
        b + "norm1.weight": (TINY_DIM,),
        b + "norm2.weight": (TINY_DIM,),
        b + "scale1": (TINY_DIM,),
        b + "scale2": (TINY_DIM,),
    })
    return shapes


class _TinyAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_qkv = nn.Linear(TINY_DIM, 3 * TINY_DIM)
        self.to_out = nn.Linear(TINY_DIM, TINY_DIM)


class _TinyFF(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(TINY_DIM, 2 * TINY_FFN)
        self.w2 = nn.Linear(TINY_FFN, TINY_DIM)


class _TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.RMSNorm(TINY_DIM)
        self.norm2 = nn.RMSNorm(TINY_DIM)
        self.scale1 = nn.Parameter(torch.ones(TINY_DIM))
        self.scale2 = nn.Parameter(torch.ones(TINY_DIM))
        self.attn = _TinyAttn()
        self.ff = _TinyFF()


class _TinyRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_expand = nn.Linear(TINY_HIDDEN, TINY_DIM * TINY_EXP * TINY_EXP)
        self.register_tokens = nn.Parameter(torch.zeros(1, TINY_REG, TINY_DIM))
        self.blocks = nn.ModuleList([_TinyBlock()])
        self.norm_out = nn.LayerNorm(TINY_DIM)
        self.proj_out = nn.Linear(TINY_DIM, TINY_PX)
        self.first_frame_proj_out = nn.Linear(TINY_DIM, TINY_FF_PX)


class _TinyNormOut(nn.Module):
    """与 `DwdNormOut` 同构（silu、scale-先 chunk、LayerNorm 无 affine）。"""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(TINY_R, 2 * TINY_HIDDEN)
        self.norm = nn.LayerNorm(TINY_HIDDEN, elementwise_affine=False, bias=False)

    def forward(self, hidden_states, temb, timestep_indices):
        scale, shift = self.linear(
            F.silu(temb.to(self.linear.weight.dtype))).chunk(2, dim=-1)
        return self.norm(hidden_states) * (1 + scale.index_select(0, timestep_indices)) \
            + shift.index_select(0, timestep_indices)


def tiny_build_dwd_modules(hidden_size=None, adaln_rank=None, dtype=torch.float32,
                           device="cpu", ffn_chunk_tokens=None):
    """`build_dwd_modules` 的 tiny 替身：几何钉死，调用方传真几何参数 = 显式拒。"""
    assert hidden_size in (None, TINY_HIDDEN) and adaln_rank in (None, TINY_R)
    norm_out, refiner = _TinyNormOut(), _TinyRefiner()
    if str(device) != "meta":
        norm_out, refiner = norm_out.to(dtype).to(device), refiner.to(dtype).to(device)
    return norm_out, refiner


def write_f32_safetensors(path, tensors):
    """最小 safetensors 写者（F32 only，与 test_h3_adapter 同一条读侧口径）。"""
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


def synthetic_dwd_tensors(num_blocks=4, n_override=1, rank=4, device="meta"):
    """DWD 形态期望键集全量的合成 adapter（形状按 SMALL_CONFIG 骨架 + tiny 表算）。"""
    def r(*shape):
        return torch.randn(*shape, device=device) * 0.02

    tensors = {}
    for n in range(num_blocks):
        if n < num_blocks - n_override:
            for mod, (in_features, out_features) in SMALL_SHAPES.items():
                tensors[f"transformer_blocks.{n}.{mod}.lora_A.weight"] = r(rank, in_features)
                tensors[f"transformer_blocks.{n}.{mod}.lora_B.weight"] = r(out_features, rank)
            tensors[f"transformer_blocks.{n}.adaln_proj.linear.weight"] = r(*ADALN_SHAPE)
        else:
            tensors[f"transformer_blocks.{n}.adaln_proj.linear.weight"] = r(*ADALN_SHAPE)
            tensors[f"transformer_blocks.{n}.adaln_proj.linear.bias"] = r(ADALN_SHAPE[0])
            for mod, shape in OVERRIDE_SHAPES.items():
                tensors[f"transformer_blocks.{n}.{mod}.weight"] = r(*shape)
    tensors["proj_out.weight"] = r(96, 64)
    tensors["proj_out.bias"] = r(96)
    tensors["norm_out.linear.weight"] = r(128, 8)
    tensors["norm_out.linear.bias"] = r(128)
    tensors["norm_out.norm.weight"] = r(64) * 0.1 + 1.0
    tensors["audio_proj_out.weight"] = r(32, 64)
    tensors["audio_proj_out.bias"] = r(32)
    for key, shape in tiny_dwd_shapes().items():
        tensors[key] = r(*shape)
    return tensors


def small_model(pruned=True, seed=7):
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
    torch.manual_seed(seed)
    model = MiniMaxH3Transformer3DModel(**SMALL_CONFIG)
    if pruned:
        make_pruned(model, torch.randn(1025, 8))
    return model


class _StubSlice:
    def __init__(self, shape):
        self._shape = tuple(shape)

    def get_shape(self):
        return self._shape


class _StubFile:
    """`safe_open` 替身（meta 张量）：只给键集 + 形状，零载（真件 get_slice 同口径）。"""

    def __init__(self, tensors):
        self._tensors = tensors

    def keys(self):
        return list(self._tensors)

    def get_tensor(self, key):
        return self._tensors[key]

    def get_slice(self, key):
        return _StubSlice(self._tensors[key].shape)


def _snapshot(model):
    lin = model.transformer_blocks[0].attn.to_out[0]
    return lin.forward, model.proj_out.weight.detach().clone()


def _assert_untouched(model, before):
    after = _snapshot(model)
    assert after[0] == before[0]              # 绑定方法按 (实例, 函数) 比较
    assert torch.equal(after[1], before[1])


# ---------------- 三态变体判定与键集 ----------------

def test_adapter_variant_tri_state():
    dwd_keys = sorted(synthetic_dwd_tensors(num_blocks=4, n_override=0))
    assert adapter_variant(dwd_keys) == "dwd"
    assert adapter_signature(dwd_keys) is True
    # 去掉 dwd 标记 → 纯 phase1 形态
    phase1_keys = [k for k in dwd_keys if not k.startswith("dwd_")]
    assert adapter_variant(phase1_keys) == "phase1"
    # 半截 dwd（有 dwd 标记、键集不全）→ 仍归 dwd（键集校验显式拒，比误判 phase1 准）
    assert adapter_variant(phase1_keys + ["dwd_norm_out.linear.weight"]) == "dwd"
    # ComfyUI / kohya / 别族标记 = 负
    assert adapter_variant(["diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight"]) is None
    assert adapter_variant(["lora_unet_blocks_0_attn_to_qkv_proj.lora_down.weight"]) is None
    assert adapter_variant(["attention.qkv.lora_A.weight",
                            "adaln_proj.linear.weight"]) is None
    # 原生标记不齐（只有 LoRA 没有 adaln 覆盖）= 负
    lora_only = [k for k in dwd_keys if "adaln" not in k and not k.startswith("dwd_")]
    assert adapter_variant(lora_only) is None


def test_expected_adapter_keys_dwd_count():
    forms = {n: ("override" if n >= 46 else "lora") for n in range(50)}
    keys = expected_adapter_keys(50, dwd=True, block_forms=forms)
    assert len(keys) == 7 + 107 + 46 * 7 + 4 * 5 == 456
    assert "dwd_pixel_refiner.feature_expand.weight" in keys
    assert "transformer_blocks.46.attn.to_out.0.weight" in keys
    assert "transformer_blocks.46.attn.to_out.0.lora_A.weight" not in keys
    assert "transformer_blocks.0.attn.to_out.0.lora_A.weight" in keys
    assert adapter_variant(sorted(keys)) == "dwd"


def test_classify_dwd_blocks():
    forms = classify_dwd_blocks(synthetic_dwd_tensors(num_blocks=4, n_override=1), 4)
    assert forms == {0: "lora", 1: "lora", 2: "lora", 3: "override"}
    # 46/4 分界不写死：50 块全 LoRA 也能由键集派生
    forms50 = classify_dwd_blocks(
        sorted(expected_adapter_keys(50, dwd=True, block_forms={n: "lora" for n in range(50)})),
        50)
    assert len(forms50) == 50 and set(forms50.values()) == {"lora"}


def test_classify_rejects_mixed_missing_out_of_range():
    base = synthetic_dwd_tensors(num_blocks=4, n_override=1)
    # 混形：覆盖块里多一条 LoRA 键
    mixed = dict(base)
    mixed["transformer_blocks.3.attn.to_out.0.lora_A.weight"] = torch.randn(4, 256)
    with pytest.raises(EngineError) as ei:
        classify_dwd_blocks(mixed, 4)
    assert ei.value.code == "adapter_keys_mismatch" and ei.value.details["block"] == 3
    # 缺块：块 1 的键全删
    missing = {k: v for k, v in base.items() if not k.startswith("transformer_blocks.1.")}
    with pytest.raises(EngineError) as ei2:
        classify_dwd_blocks(missing, 4)
    assert ei2.value.details["block"] == 1
    # 块号越界
    oob = dict(base)
    oob["transformer_blocks.9.adaln_proj.linear.weight"] = torch.randn(*ADALN_SHAPE)
    with pytest.raises(EngineError) as ei3:
        classify_dwd_blocks(oob, 4)
    assert ei3.value.details["block"] == 9


# ---------------- 全量校验（零改动） ----------------

def _validation_model(monkeypatch):
    monkeypatch.setattr(dwd_mod, "expected_dwd_module_shapes", tiny_dwd_shapes)
    return small_model()


def test_dwd_validation_passes_zero_mutation(monkeypatch):
    model = _validation_model(monkeypatch)
    before = _snapshot(model)
    lora_plan, override_plan, dwd_plan = adapter_mod._validate_and_plan(
        Path("dwd.safetensors"), model,
        _StubFile(synthetic_dwd_tensors(num_blocks=4, n_override=1)))
    assert len(lora_plan) == 9 and len(override_plan) == 15 and len(dwd_plan) == 23
    _assert_untouched(model, before)


def test_dwd_validation_missing_fixed_key(monkeypatch):
    model = _validation_model(monkeypatch)
    before = _snapshot(model)
    tensors = synthetic_dwd_tensors(num_blocks=4, n_override=1)
    tensors.pop("dwd_norm_out.linear.bias")
    with pytest.raises(EngineError) as ei:
        adapter_mod._validate_and_plan(Path("dwd.safetensors"), model, _StubFile(tensors))
    assert ei.value.code == "adapter_keys_mismatch"
    assert ei.value.details["missing_total"] == 1
    _assert_untouched(model, before)


def test_dwd_validation_extra_key(monkeypatch):
    model = _validation_model(monkeypatch)
    before = _snapshot(model)
    tensors = synthetic_dwd_tensors(num_blocks=4, n_override=1)
    tensors["dwd_pixel_refiner.extraneous.weight"] = torch.randn(3, 3)
    with pytest.raises(EngineError) as ei:
        adapter_mod._validate_and_plan(Path("dwd.safetensors"), model, _StubFile(tensors))
    assert ei.value.code == "adapter_keys_mismatch"
    assert ei.value.details["extra_total"] == 1
    _assert_untouched(model, before)


def test_dwd_validation_wrong_module_shape(monkeypatch):
    model = _validation_model(monkeypatch)
    before = _snapshot(model)
    tensors = synthetic_dwd_tensors(num_blocks=4, n_override=1)
    tensors["dwd_pixel_refiner.feature_expand.weight"] = torch.randn(7, 7)
    with pytest.raises(EngineError) as ei:
        adapter_mod._validate_and_plan(Path("dwd.safetensors"), model, _StubFile(tensors))
    assert ei.value.code == "adapter_shape_mismatch"
    assert ei.value.details["target"] == "dwd_pixel_refiner.feature_expand.weight"
    _assert_untouched(model, before)


# ---------------- 装载 → 捕获 → release 往返 ----------------

def test_dwd_load_release_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(dwd_mod, "expected_dwd_module_shapes", tiny_dwd_shapes)
    monkeypatch.setattr(dwd_mod, "build_dwd_modules", tiny_build_dwd_modules)
    model = small_model()
    model.eval()
    tensors = synthetic_dwd_tensors(num_blocks=4, n_override=1, device="cpu")
    path = write_f32_safetensors(tmp_path / "dwd.safetensors", tensors)

    lin = model.transformer_blocks[0].attn.to_out[0]
    x = torch.randn(1, 4, 256)
    with torch.no_grad():
        base_out = lin(x).clone()
        proj_w = model.proj_out.weight.detach().clone()

    state = []
    stats = load_adapter(str(path), model, device="cpu", state=state, dtype=torch.float32)
    assert stats == {"file": "dwd.safetensors", "lora": 9, "overrides": 15, "scale": 1.0,
                     "dwd": {"module_keys": 23, "capture_hooks": 1}}
    assert len(state) == 28      # 9 旁路 + 15 覆盖 + 2 新建模块 + 1 钩子 + 1 捕获位

    # 新建模块挂上（D6：refiner 留 CPU，解码分支才上卡）
    assert isinstance(model.dwd_norm_out, _TinyNormOut)
    assert isinstance(model.dwd_pixel_refiner, _TinyRefiner)
    assert model.dwd_pixel_refiner.feature_expand.weight.device.type == "cpu"
    # 23 键权重逐位落位（fp32 文件 → fp32 模块，copy_ 无损）
    assert torch.equal(model.dwd_norm_out.linear.weight, tensors["dwd_norm_out.linear.weight"])
    assert torch.equal(model.dwd_pixel_refiner.register_tokens,
                       tensors["dwd_pixel_refiner.register_tokens"])
    assert torch.equal(model.dwd_pixel_refiner.blocks[0].attn.to_qkv.bias,
                       tensors["dwd_pixel_refiner.blocks.0.attn.to_qkv.bias"])

    # LoRA 旁路生效（attach_branch 口径：bf16 支路、scale=1）
    with torch.no_grad():
        out = lin(x)
        a = tensors["transformer_blocks.0.attn.to_out.0.lora_A.weight"].to(torch.bfloat16)
        b = tensors["transformer_blocks.0.attn.to_out.0.lora_B.weight"].to(torch.bfloat16)
        delta = ((x.to(torch.bfloat16) @ a.t()) @ b.t()).to(base_out.dtype)
        assert torch.allclose(out, base_out + delta, atol=1e-5, rtol=1e-4)
        assert not torch.equal(out, base_out)

    # 整权重覆盖生效（fp32 骨架：逐位落位）
    assert torch.equal(model.proj_out.weight, tensors["proj_out.weight"])

    # 捕获钩子（D3）：norm_out pre-hook 存入参元组（diffusers :660 位置调用口径）
    hs, temb, ti = torch.randn(2, 64), torch.randn(3, 8), torch.tensor([0, 2])
    with torch.no_grad():
        model.norm_out(hs, temb, ti)
    capture = model.__dict__[DWD_CAPTURE_ATTR]
    assert capture["inputs"][0] is hs
    assert capture["inputs"][1] is temb
    assert capture["inputs"][2] is ti

    # release：零残留 + 逐位还原
    restored = release_adapter(model, state)
    assert restored == 28
    assert "dwd_norm_out" not in model._modules
    assert "dwd_pixel_refiner" not in model._modules
    assert DWD_CAPTURE_ATTR not in model.__dict__
    with torch.no_grad():
        assert torch.equal(lin(x), base_out)
    assert torch.equal(model.proj_out.weight, proj_w)
    # 钩子卸净后 norm_out 前向不再写捕获位
    with torch.no_grad():
        model.norm_out(hs, temb, ti)
    assert DWD_CAPTURE_ATTR not in model.__dict__


# ---------------- QT 目标覆盖（D5）+ 流式类型守卫 ----------------

def test_qt_override_bf16_parameter():
    from comfy_kitchen.tensor.base import QuantizedTensor

    model = small_model()
    target = "transformer_blocks.0.attn.to_out.0.weight"
    lin = model.transformer_blocks[0].attn.to_out[0]
    rows, cols = tuple(lin.weight.shape)          # (64, 256)
    qt = qt_from(torch.randint(-8, 8, (rows, cols), dtype=torch.int8),
                 torch.ones(rows), torch.bfloat16, convrot=True, group=cols)
    attach_qt(model, target, qt)
    assert isinstance(lin.__dict__["weight"], QuantizedTensor)
    assert "weight" not in lin._parameters

    tensor = torch.randn(rows, cols)
    state = []
    adapter_mod._apply_override(model, target, lin, "weight", tensor, state,
                                dtype=torch.bfloat16)
    # QT → 显式 bf16 Parameter（QuantizedTensor 没有参数 dtype 可跟，D5）；
    # Parameter 经 register_parameter 进 _parameters，QT 出 __dict__
    w = lin._parameters.get("weight")
    assert isinstance(w, torch.nn.Parameter)
    assert w.dtype == torch.bfloat16
    assert torch.equal(w.data, tensor.to(torch.bfloat16))
    assert lin.__dict__.get("weight") is None
    assert len(state) == 1 and state[0]["kind"] == "override_weight"

    # 还原：QT 回 __dict__、两边清干净；再覆盖不炸（stale Parameter 会 TypeError）
    release_adapter(model, state)
    assert isinstance(lin.__dict__.get("weight"), QuantizedTensor)
    assert "weight" not in lin._parameters
    state2 = []
    adapter_mod._apply_override(model, target, lin, "weight", tensor, state2,
                                dtype=torch.bfloat16)
    assert isinstance(lin._parameters.get("weight"), torch.nn.Parameter)


class _FakeQTBlock(nn.Module):
    """流式守卫骨架：恒等前向 + 单 Linear（weight 可为 QT 或覆盖 Parameter）。"""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(TINY_DIM, TINY_DIM)

    def forward(self, x):
        return self.lin(x)


def test_streaming_guard_keeps_adapter_override():
    from comfy_kitchen.tensor.base import QuantizedTensor

    model = small_model()
    fake = _FakeQTBlock()
    rows = cols = TINY_DIM
    qt = qt_from(torch.randint(-8, 8, (rows, cols), dtype=torch.int8),
                 torch.ones(rows), torch.bfloat16, convrot=True, group=cols)
    attach_qt(fake, "lin.weight", qt)
    model.transformer_blocks[0] = fake
    handles = attach_qt_streaming(model, device="cpu", buffer_device="cpu")

    # adapter 覆盖（D5）：QT → Parameter；流式 hook 不得把覆盖打回基座量化权重
    state = []
    tensor = torch.randn(rows, cols)
    adapter_mod._apply_override(fake, "lin.weight", fake.lin, "weight", tensor, state,
                                dtype=torch.float32)
    x = torch.randn(2, TINY_DIM)
    with torch.no_grad():
        out = fake(x)        # pre/post hook 走一遍；类型守卫见 Parameter、跳过 QT 恢复
    expected = x @ tensor.t() + fake.lin.bias
    assert torch.allclose(out, expected, atol=1e-6)

    for h in handles:
        h.remove()
    release_adapter(fake, state)
    assert isinstance(fake.lin.__dict__.get("weight"), QuantizedTensor)
    assert "weight" not in fake.lin._parameters
    # 再覆盖（守卫认 __dict__ 当前值，不认快照表——快照表里仍是 QT）
    state2 = []
    adapter_mod._apply_override(fake, "lin.weight", fake.lin, "weight", tensor, state2,
                                dtype=torch.float32)
    assert isinstance(fake.lin._parameters.get("weight"), torch.nn.Parameter)


# ---------------- 真件结构对账（disk 门，只读键/形状/码型） ----------------

@pytest.mark.disk
def test_real_dwd_adapter_file_structure():
    from safetensors import safe_open

    path = DWD_ADAPTER_PATH
    if not path.is_file():
        pytest.skip(f"真件不在本机：{path}")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        assert len(keys) == 456, len(keys)
        assert adapter_variant(keys) == "dwd"
        forms = classify_dwd_blocks(keys, 50)
        assert sum(v == "lora" for v in forms.values()) == 46
        assert sum(v == "override" for v in forms.values()) == 4
        assert set(keys) == expected_adapter_keys(50, dwd=True, block_forms=forms)
        spot = {
            "transformer_blocks.0.attn.to_out.0.lora_A.weight": ((64, 7168), "F16"),
            "transformer_blocks.0.adaln_proj.linear.weight": ((96768, 8), "F16"),
            "transformer_blocks.46.attn.to_out.0.weight": ((5376, 7168), "F16"),
            "transformer_blocks.46.adaln_proj.linear.bias": ((96768,), "F16"),
            "transformer_blocks.46.ff.net.0.proj.weight": ((28672, 5376), "F16"),
            "transformer_blocks.49.ff.net.2.weight": ((5376, 14336), "F16"),
            "dwd_norm_out.linear.weight": ((10752, 8), "F16"),
            "dwd_pixel_refiner.feature_expand.weight": ((8192, 5376), "F16"),
            "dwd_pixel_refiner.register_tokens": ((1, 4, 2048), "F16"),
            "dwd_pixel_refiner.blocks.0.attn.to_qkv.weight": ((6144, 2048), "F16"),
        }
        for key, (shape, dtype) in spot.items():
            sl = f.get_slice(key)
            assert tuple(sl.get_shape()) == shape, (key, sl.get_shape())
            assert sl.get_dtype() == dtype, (key, sl.get_dtype())