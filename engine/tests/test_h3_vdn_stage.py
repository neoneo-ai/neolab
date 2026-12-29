"""VDN stage 校验面对账（R1.3）：盘上真件 header 级 + 假 stage 拒收矩阵。

真件腿（disk 门，零载权重——只读 header/形状）：F:\\models\\vdn\\stage-dmd-step-250
（官方发布目录原样）对全骨架（meta 档）跑 load_vdn_stage：50 块 × 16 分支键、
default 208 / turbo 363 模块、全模块 scale=1.0、键形表逐条对账（r0-survey §2.1/§2.2）。

假 stage 腿（tmp_path，KB 级）：小骨架（meta）+ tamper 矩阵——每种不符形态都必须
显式拒（vdn_checkpoint_invalid），不静默降级。
"""
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from neolab.core import registry
from neolab.errors import EngineError
from neolab.parts.h3.vdn import load_vdn_stage

from h3_vdn_helpers import (branch_key, expected_branch_shapes, build_fake_stage,
                            build_full_skeleton_meta, build_small_skeleton)

STAGE_DIR = registry.MODEL_ROOT / "vdn" / "stage-dmd-step-250"      # 模型根派生


@pytest.mark.disk
@pytest.mark.skipif(not (STAGE_DIR / "model_spec.json").is_file(),
                    reason="盘上无 stage-dmd-step-250（模型根缺失）")
def test_real_stage_validates():
    model = build_full_skeleton_meta()
    stage = load_vdn_stage(STAGE_DIR, model)
    assert stage["num_blocks"] == 50
    assert stage["n_refiner"] == 2
    assert stage["heads"] == 56 and stage["head_dim"] == 128
    assert stage["hidden"] == 5376 and stage["lin_dim"] == 128
    assert len(stage["branches"]) == 50
    assert len(stage["branches"][0]) == 16          # 13 内部 + 2 gate + 1 to_out_linear
    # 分支形状抽验（r0-survey §2.2 表）
    w0 = stage["branches"][0]
    assert tuple(w0["to_out_linear.weight"].shape) == (5376, 7168)
    assert tuple(w0["beta_proj.weight"].shape) == (56, 5376)
    assert tuple(w0["alpha.A_log"].shape) == (56,)
    assert tuple(w0["softmax_gate.up.weight"].shape) == (56, 5376)
    assert tuple(w0["short_conv.k_sp.weight"].shape) == (7168, 1, 5, 5)
    # adapter 计划：default 208 / turbo 363（census 实提数），全 scale=1.0
    assert len(stage["adapters"]["default"]["plan"]) == 208
    assert len(stage["adapters"]["turbo"]["plan"]) == 363
    for name in ("default", "turbo"):
        assert all(e["scale"] == 1.0 for e in stage["adapters"][name]["plan"]), name
    # 键形抽验：骨架路径无 .orig 中缀；turbo ⊇ default；turbo 独有 adaln/ff/norm_out
    default_mods = {e["module"] for e in stage["adapters"]["default"]["plan"]}
    turbo_mods = {e["module"] for e in stage["adapters"]["turbo"]["plan"]}
    assert "transformer_blocks.0.attn.to_q" in default_mods
    assert not any(".orig" in m for m in default_mods | turbo_mods)
    assert default_mods < turbo_mods
    assert "norm_out.linear" in turbo_mods and "norm_out.linear" not in default_mods
    assert "transformer_blocks.0.adaln_proj.linear" in turbo_mods
    assert "transformer_blocks.49.ff.net.0.proj" in turbo_mods
    assert "token_refiner.refiner_blocks.1.attn.to_v" in default_mods


# ---------------------------------------------------------------- 假 stage --

def test_fake_stage_happy(tmp_path):
    model = build_small_skeleton()
    root = build_fake_stage(tmp_path, model)
    stage = load_vdn_stage(root, model)
    assert stage["num_blocks"] == 2 and stage["n_refiner"] == 2
    assert stage["lin_dim"] == 32
    assert len(stage["branches"]) == 2 and len(stage["branches"][0]) == 16
    assert len(stage["adapters"]["default"]["plan"]) == 2 * 4 + 2 * 4      # 16
    assert len(stage["adapters"]["turbo"]["plan"]) == 2 * 7 + 2 * 6 + 1    # 27
    assert all(e["scale"] == 1.0 for a in stage["adapters"].values()
               for e in a["plan"])
    turbo_mods = {e["module"] for e in stage["adapters"]["turbo"]["plan"]}
    assert "transformer_blocks.1.attn.to_out.0" in turbo_mods   # .orig 已剥
    assert "norm_out.linear" in turbo_mods


@pytest.mark.parametrize("corrupt", [
    "spec", "version", "base", "branch_missing_key", "branch_bad_shape",
    "branch_extra_key", "branch_quant", "no_turbo", "adapter_missing_key",
    "adapter_bad_shape", "adapter_infix"])
def test_fake_stage_rejects(tmp_path, corrupt):
    model = build_small_skeleton()
    root = build_fake_stage(tmp_path, model, corrupt=corrupt)
    with pytest.raises(EngineError) as ei:
        load_vdn_stage(root, model)
    assert ei.value.code == "vdn_checkpoint_invalid", \
        f"corrupt={corrupt}: code={ei.value.code} msg={ei.value.message}"


def test_fake_stage_block_mismatch(tmp_path):
    """分支文件块数 ≠ 骨架块数（checkpoint 与基座不配对）显式拒。"""
    model = build_small_skeleton()          # 2 块
    root = build_fake_stage(tmp_path, model)
    attn0 = model.transformer_blocks[0].attn
    shapes = expected_branch_shapes(int(attn0.to_q.in_features), int(attn0.heads),
                                     int(attn0.head_dim), 32, ("k", "v"))
    gen = torch.Generator().manual_seed(7)
    sd = {}
    for i in range(3):                      # 3 块越界
        for name, shape in shapes.items():
            sd[branch_key(i, name)] = torch.randn(shape, generator=gen) * 0.05
    save_file(sd, str(root / "linear_branch" / "model.safetensors"))
    with pytest.raises(EngineError) as ei:
        load_vdn_stage(root, model)
    assert ei.value.code == "vdn_checkpoint_invalid"
    assert "不配对" in ei.value.message


def test_real_stage_missing_dir():
    with pytest.raises(EngineError) as ei:
        load_vdn_stage(Path(r"F:\models\vdn\__不存在__"), build_small_skeleton())
    assert ei.value.code == "vdn_checkpoint_invalid"
