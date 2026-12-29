"""VDN-H3 pruned 配对件单测（R1.5，用户机器主流路——32GB 级内存档）。

三组断言：
  1. 真件逆向对账（disk 门，mmap 局部读）——curve 件 direct 部分逆向**逐位**还原标准
     turbo（qkv 块对角三分 / fc1 半交换逆 / out_proj / fc2 / refiner 改根），块对角
     重建校验兜「静默丢失」；投影空间锚定（查表 sha256 == manifest）与基座同源
     （manifest pruned_model sha256 == 出厂 metadata sidecar）。
  2. 假 pruned stage（tmp + 小骨架）——配对集选择（pruned → default+curve；标准 →
     default+turbo、curve 目录忽略）、tamper 矩阵（manifest 缺/schema/表锚/键集/
     形状/非块对角全拒）、attach/release 生命周期（bias_delta 统计、零权重改动）。
  3. bias 影子机制——diff_b 折叠（bias_delta）的 pre 物化 / post 还原 / 中断扫描、
     无 bias 目标显式拒。
"""
import hashlib
import json
from pathlib import Path

import pytest
import torch

from neolab.core import registry
from neolab.errors import EngineError
from neolab.parts.h3.vdn import (VDNProcessor, attach_vdn, load_vdn_stage,
                                 merge_post_hook, merge_pre_hook, release_vdn,
                                 reverse_qkv_fold, undo_swiglu_swap)

from h3_vdn_helpers import (build_fake_stage, build_small_pruned_skeleton,
                            build_small_skeleton, fake_curve)

STAGE = registry.MODEL_ROOT / "vdn" / "stage-dmd-step-250"          # 模型根派生
CURVE_DIR = STAGE / "adapters" / "turbo_pruned_curve_fl2va"
PRUNED_BASE = registry.MODEL_ROOT / "diffusion_models" / "MiniMaxH3" / \
    "minimax_h3_fl2va_pruned_int8_convrot.safetensors"


# ---------------------------------------------------------------- 真件逆向对账 --

@pytest.mark.disk
@pytest.mark.skipif(not (CURVE_DIR / "adapter_model.safetensors").is_file(),
                    reason="盘上无 stage-dmd-step-250（模型根缺失）")
def test_real_curve_reverse_bitexact():
    """curve 件 direct 部分逆向 == 标准 turbo 逐位（五点证据链第 3 点的常驻对账）。"""
    from safetensors import safe_open
    curve_p = CURVE_DIR / "adapter_model.safetensors"
    turbo_p = STAGE / "adapters" / "turbo" / "adapter_model.safetensors"
    with safe_open(str(curve_p), framework="pt", device="cpu") as fc, \
            safe_open(str(turbo_p), framework="pt", device="cpu") as ft:
        for blk in (0, 49):
            a = fc.get_tensor(f"diffusion_model.blocks.{blk}.attn.qkv_proj.lora_A.weight")
            b = fc.get_tensor(f"diffusion_model.blocks.{blk}.attn.qkv_proj.lora_B.weight")
            r, inner = a.shape[0] // 3, b.shape[0] // 3
            pairs = reverse_qkv_fold(a, b)
            recon = torch.zeros_like(b)
            for i, (_, bi) in enumerate(pairs):
                recon[i * inner:(i + 1) * inner, i * r:(i + 1) * r] = bi
            assert torch.equal(recon, b), f"blk{blk}：qkv B 非块对角——逆向会丢内容"
            for proj, (pa, pb) in zip(("to_q", "to_k", "to_v"), pairs):
                ta = ft.get_tensor(f"transformer_blocks.{blk}.attn.orig.{proj}.lora_A.turbo.weight")
                tb = ft.get_tensor(f"transformer_blocks.{blk}.attn.orig.{proj}.lora_B.turbo.weight")
                assert torch.equal(pa, ta), f"blk{blk} {proj} A 逆向不一致"
                assert torch.equal(pb, tb), f"blk{blk} {proj} B 逆向不一致"
            for side in ("A", "B"):
                assert torch.equal(
                    fc.get_tensor(f"diffusion_model.blocks.{blk}.attn.out_proj.lora_{side}.weight"),
                    ft.get_tensor(f"transformer_blocks.{blk}.attn.orig.to_out.0.lora_{side}.turbo.weight"))
            a1 = fc.get_tensor(f"diffusion_model.blocks.{blk}.mlp.fc1.lora_A.weight")
            b1 = fc.get_tensor(f"diffusion_model.blocks.{blk}.mlp.fc1.lora_B.weight")
            t1a = ft.get_tensor(f"transformer_blocks.{blk}.ff.net.0.proj.lora_A.turbo.weight")
            t1b = ft.get_tensor(f"transformer_blocks.{blk}.ff.net.0.proj.lora_B.turbo.weight")
            assert torch.equal(a1, t1a)
            assert torch.equal(undo_swiglu_swap(b1), t1b), f"blk{blk} fc1 交换逆不一致"
            assert not torch.equal(b1, t1b), "fc1 不交换就该不一致（证明逆向必要）"
            for side in ("A", "B"):
                assert torch.equal(
                    fc.get_tensor(f"diffusion_model.blocks.{blk}.mlp.fc2.lora_{side}.weight"),
                    ft.get_tensor(f"transformer_blocks.{blk}.ff.net.2.lora_{side}.turbo.weight"))
        # refiner 改根 + qkv 三分
        a = fc.get_tensor("diffusion_model.token_refiner.blocks.1.attn.qkv_proj.lora_A.weight")
        pairs = reverse_qkv_fold(a, fc.get_tensor(
            "diffusion_model.token_refiner.blocks.1.attn.qkv_proj.lora_B.weight"))
        for proj, (pa, _) in zip(("to_q", "to_k", "to_v"), pairs):
            assert torch.equal(pa, ft.get_tensor(
                f"token_refiner.refiner_blocks.1.attn.{proj}.lora_A.turbo.weight"))


@pytest.mark.disk
@pytest.mark.skipif(not (CURVE_DIR / "adapter_model.safetensors.manifest.json").is_file()
                    or not PRUNED_BASE.is_file(),
                    reason="盘上无 curve manifest 或 pruned 基座")
def test_real_pruned_anchors():
    """投影空间锚定（查表 sha256）+ 基座同源（manifest vs 出厂 sidecar）。"""
    from neolab.parts.h3.pruned import read_pruned_table
    manifest = json.loads((CURVE_DIR / "adapter_model.safetensors.manifest.json")
                          .read_text(encoding="utf-8"))
    table = read_pruned_table(str(PRUNED_BASE))
    sha = hashlib.sha256(table.detach().float().contiguous().numpy().tobytes()).hexdigest()
    assert sha == manifest["adaln_t_table"]["raw_sha256"], "查表锚定失败——投影坐标错表"
    sidecar = json.loads(PRUNED_BASE.with_name(PRUNED_BASE.stem + ".metadata.json")
                         .read_text(encoding="utf-8"))
    assert manifest["inputs"]["pruned_model"]["sha256"] == sidecar["sha256"], \
        "manifest 钉的 pruned 基座 != 出厂件"


# ---------------------------------------------------------------- 假 pruned stage --

@pytest.mark.parametrize("corrupt", [
    "curve_no_manifest", "curve_schema", "curve_sha", "curve_missing_key",
    "curve_bad_shape", "curve_nondiag"])
def test_fake_pruned_curve_rejects(tmp_path, corrupt):
    model, _ = build_small_pruned_skeleton()
    root = build_fake_stage(tmp_path, model, corrupt=corrupt, pruned=True)
    with pytest.raises(EngineError) as ei:
        load_vdn_stage(root, model)
    assert ei.value.code == "vdn_checkpoint_invalid", \
        f"corrupt={corrupt}: code={ei.value.code} msg={ei.value.message}"


def test_pruned_skeleton_requires_curve(tmp_path):
    """pruned 骨架 + 只有标准 turbo 的 stage → 显式拒（消息点名 curve 件）。"""
    model, _ = build_small_pruned_skeleton()
    root = build_fake_stage(tmp_path, model)          # 标准档：default+turbo
    with pytest.raises(EngineError) as ei:
        load_vdn_stage(root, model)
    assert ei.value.code == "vdn_checkpoint_invalid"
    assert "turbo_pruned_curve_fl2va" in ei.value.message


def test_standard_skeleton_ignores_curve_dir(tmp_path):
    """标准骨架 + curve 目录在场 → 忽略（配对集按骨架事实选，不消费）。"""
    model = build_small_skeleton()
    root = build_fake_stage(tmp_path, model)
    fake_curve(model, root, table_sha="0" * 64)        # 内容与标准骨架自洽，但应被忽略
    stage = load_vdn_stage(root, model)
    assert stage["pruned"] is False
    assert set(stage["adapters"]) == {"default", "turbo"}


def test_fake_pruned_stage_happy_and_lifecycle(tmp_path, monkeypatch):
    import neolab.parts.h3.vdn as vdn_mod
    monkeypatch.setattr(vdn_mod, "_ram_headroom_mb", lambda: None)   # 机器无关
    model, _ = build_small_pruned_skeleton()
    root = build_fake_stage(tmp_path, model, pruned=True)
    stage = load_vdn_stage(root, model)
    assert stage["pruned"] is True
    assert set(stage["adapters"]) == {"default", "turbo_pruned_curve_fl2va"}
    assert len(stage["adapters"]["default"]["plan"]) == 16
    curve_plan = stage["adapters"]["turbo_pruned_curve_fl2va"]["plan"]
    assert len(curve_plan) == 27                       # 2×7 + 2×6 + 1
    assert sum(1 for e in curve_plan if e.get("bias_delta") is not None) == 3
    assert stage["adapters"]["turbo_pruned_curve_fl2va"]["resident"] is True

    originals = [b.attn.processor for b in model.transformer_blocks]
    state, stats = attach_vdn(model, stage, device="cpu")
    try:
        assert stats["pruned"] is True
        assert stats["bias_deltas"] == 3
        assert stats["merge_targets"] == 27            # default ⊆ curve → 唯一模块数
        assert len(state.plan_targets) == 4 and len(state.hook_handles) == 8
        assert all(isinstance(b.attn.processor, VDNProcessor)
                   for b in model.transformer_blocks)
        # default+turbo 同模块双 delta（插件 wanted={default,turbo} 同 merge 口径）
        ent = next(e for entries in state.merge_plan_by_target.values()
                   for e in entries if e["module_path"] == "transformer_blocks.0.attn.to_q")
        assert len(ent["deltas"]) == 2
        # 零权重改动：attach 期无 weight/bias 影子
        assert all(m.__dict__.get("weight") is None for m in model.modules())
        assert all(m.__dict__.get("bias") is None for m in model.modules())
    finally:
        n = release_vdn(model, state)
    assert n == 27
    assert all(b.attn.processor is orig
               for b, orig in zip(model.transformer_blocks, originals))
    assert all(m.__dict__.get("bias") is None for m in model.modules())


# ---------------------------------------------------------------- bias 影子机制 --

def _merge_state(entry):
    from neolab.parts.h3.vdn import VDNState
    st = VDNState(name="t", cfg={}, branches=[], num_heads=1, head_dim=1,
                  device="cpu", refs={})
    st.merge_plan_by_target = {id(entry["module"]): [entry]}
    return st


def test_bias_shadow_mechanics():
    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(torch.randn(8, 6))
    mod.bias = torch.nn.Parameter(torch.randn(8))
    a = torch.randn(3, 6) * 0.1
    b = torch.randn(8, 3) * 0.1
    db = torch.randn(8) * 0.1
    entry = {"module": mod, "module_path": "fake.mod", "mode": "shadow",
             "original": None, "bias_delta": db, "deltas": [(a, b, 1.0)]}
    st = _merge_state(entry)
    pre, post = merge_pre_hook(st), merge_post_hook(st)
    w0 = mod._parameters["weight"].detach().clone()
    b0 = mod._parameters["bias"].detach().clone()
    pre(mod, ())
    sw, sb = mod.__dict__["weight"], mod.__dict__["bias"]
    assert torch.allclose(sw, w0 + b @ a, atol=1e-6)
    assert torch.allclose(sb, (b0.float() + db).to(b0.dtype), atol=1e-6)
    post(mod, (), None)
    assert "weight" not in mod.__dict__ and "bias" not in mod.__dict__
    assert torch.equal(mod._parameters["weight"].detach(), w0)
    assert torch.equal(mod._parameters["bias"].detach(), b0)   # 原件从未动


def test_bias_delta_without_bias_rejects():
    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(torch.randn(4, 4))         # 无 bias
    entry = {"module": mod, "module_path": "fake.mod", "mode": "shadow",
             "original": None, "bias_delta": torch.randn(4),
             "deltas": [(torch.randn(2, 4), torch.randn(4, 2), 1.0)]}
    st = _merge_state(entry)
    pre = merge_pre_hook(st)
    with pytest.raises(EngineError) as ei:
        pre(mod, ())
    assert ei.value.code == "vdn_checkpoint_invalid"
    # 中断残留由 release 扫描扫平（weight 影子已装、visit 未记账）
    assert release_vdn(None, st) == 1
    assert "weight" not in mod.__dict__


def test_release_sweeps_bias_shadow():
    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(torch.randn(4, 4))
    mod.bias = torch.nn.Parameter(torch.randn(4))
    entry = {"module": mod, "module_path": "fake.mod", "mode": "shadow",
             "original": None, "bias_delta": torch.randn(4),
             "deltas": [(torch.randn(2, 4), torch.randn(4, 2), 1.0)]}
    st = _merge_state(entry)
    merge_pre_hook(st)(mod, ())                      # 中断现场：双影子在位
    assert "weight" in mod.__dict__ and "bias" in mod.__dict__
    assert release_vdn(None, st) == 1
    assert "weight" not in mod.__dict__ and "bias" not in mod.__dict__
