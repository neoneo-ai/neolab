"""VDN 前向/机制件 CPU 单测（R1.3）：小几何端到端 + merge 钩子 + attach/release 生命周期。

三组断言：
  1. 前向语义——full-cover dense 回退与骨架 base processor 逐位同值（gate 关时）；
     窗口路径形状/有限性；门与线性支的作用面（支只动视频行）；生命周期违例显式拒。
  2. merge 钩子——影子（Parameter 目标）与 QT（int8 目标）两形态的物化/还原数值、
     双 pre 防御、中断扫描（release 幂等还原）。
  3. attach/release——假 stage（KB 级）+ 小骨架（meta）：处理器换挂/还原、钩子数、
     计划目标数、**零权重改动**（attach 期无 __dict__ 影子）。

窗口/delta/gather 的数学对账在 test_h3_vdn_math.py；stage 校验面在 test_h3_vdn_stage.py。
"""
import pytest
import torch

from neolab.errors import EngineError
from neolab.parts.h3.vdn import (VDNState, VDNProcessor, merge_post_hook,
                                 merge_pre_hook, attach_vdn, layout_from_cond,
                                 load_vdn_stage, publish_layout, release_vdn)
from neolab.parts.h3.vdn_vendor import import_vdn_modules

from h3_vdn_helpers import build_fake_stage, build_small_skeleton, fake_cond, \
    small_branch_weights

branch_mod, window_mod = import_vdn_modules()

CFG = dict(enable_softmax_gate=True, anchor_frames="both", radius=1, chunk=5,
           delta_rule="vdn_solve", bridge="alpha", a_fp32=True, linear_head_dim=32,
           short_conv=("k", "v"), enable_text_state=True)


def _refs():
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
    return {"apply_rotary": _apply_rotary_emb, "dispatch": dispatch_attention_fn,
            "window_softmax_grouped": window_mod.window_softmax_grouped,
            "F": torch.nn.functional}


def _make_attn():
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention
    return MiniMaxH3Attention(hidden_size=64, heads=2, dim_head=32)


def _rope(seq, seed=0):
    g = torch.Generator().manual_seed(seed)
    angles = torch.rand(seq, 32, generator=g) * 6.28318
    return angles.cos(), angles.sin()


def _state(num_frames=13, *, gate=True, linear=True):
    model = build_small_skeleton()
    w = small_branch_weights(model, dtype=torch.float32)
    branches = [branch_mod.LinearBranch(
        dict(w), 2, 32, delta_rule="vdn_solve", bridge="alpha", a_fp32=True,
        short_conv=("k", "v"), enable_text_state=True, retain_buffers=True)]
    st = VDNState(name="t", cfg=dict(CFG, enable_softmax_gate=gate), branches=branches,
                  num_heads=2, head_dim=32, device="cpu", refs=_refs())
    st.linear_enabled = linear
    publish_layout(st, fake_cond(num_frames=num_frames))
    return st


# ---------------------------------------------------------------- 前向语义 --

def test_full_cover_dense_matches_base():
    """full-cover（短 clip 窗口全覆盖）+ 门关 = 骨架 base 注意力逐位同值
    （dense 回退 = dispatch_attention_fn + ambient backend，与 processor 同参）。"""
    st = _state(num_frames=8)               # bounds(8,1,5) → full cover
    assert st.layout.full_cover
    st.cfg["enable_softmax_gate"] = False
    attn = _make_attn()
    torch.manual_seed(3)
    x = torch.randn(1, 40, 64)
    rope = _rope(40)
    with torch.no_grad():
        base_out = attn.processor(attn, x, rope, None)
        vdn_out = VDNProcessor(st, 0)(attn, x, rope, None)
    assert torch.allclose(vdn_out, base_out, atol=1e-6, rtol=1e-6)


def test_window_path_effects():
    st = _state(num_frames=13)              # 窗口活跃
    assert not st.layout.full_cover
    attn = _make_attn()
    torch.manual_seed(3)
    x = torch.randn(1, 60, 64)
    rope = _rope(60)
    proc = VDNProcessor(st, 0)
    with torch.no_grad():
        out = proc(attn, x, rope, None)
        assert out.shape == (1, 60, 64)
        assert torch.isfinite(out).all()
        # 门开/关 → 不同
        st.cfg["enable_softmax_gate"] = False
        out_nogate = proc(attn, x, rope, None)
        st.cfg["enable_softmax_gate"] = True
        # 线性支开/关：视频行不同、非视频行逐位同（readout 只加视频行）
        st.linear_enabled = False
        out_nolinear = proc(attn, x, rope, None)
        st.linear_enabled = True
    assert not torch.allclose(out, out_nogate, atol=1e-6)
    vs, ve = st.layout.video_start, st.layout.video_end
    assert (vs, ve) == (8, 60)
    assert torch.allclose(out_nolinear[0, :vs], out[0, :vs], atol=1e-6)
    assert not torch.allclose(out_nolinear[0, vs:ve], out[0, vs:ve], atol=1e-6)


def test_processor_lifecycle_rejects():
    st = _state(num_frames=13)
    attn = _make_attn()
    proc = VDNProcessor(st, 0)
    rope = _rope(60)
    # 布局未发布 = attach/publish 失配 → 显式拒（不静默回退基座）
    st.layout = None
    with pytest.raises(EngineError) as ei:
        proc(attn, torch.randn(1, 60, 64), rope, None)
    assert ei.value.code == "vdn_pairing_violation"
    publish_layout(st, fake_cond(13))
    # batch ≠ 1 → 拒
    with pytest.raises(EngineError) as ei:
        proc(attn, torch.randn(2, 60, 64), rope, None)
    assert ei.value.code == "vdn_pairing_violation"
    # 序列长与布局不符 = 布局陈旧 → 拒
    with pytest.raises(EngineError) as ei:
        proc(attn, torch.randn(1, 59, 64), _rope(59), None)
    assert ei.value.code == "vdn_pairing_violation"


def test_layout_from_cond_rejects():
    with pytest.raises(EngineError) as ei:      # 视频行不连续
        layout_from_cond(fake_cond(13, noncontiguous_video=True), CFG)
    assert ei.value.code == "vdn_pairing_violation"
    with pytest.raises(EngineError) as ei:      # 行数 ≠ lt·tpf（锚点几何兜底）
        layout_from_cond(fake_cond(13, extra_video_rows=4), CFG)
    assert ei.value.code == "vdn_pairing_violation"
    lay = layout_from_cond(fake_cond(13), CFG)  # happy：跨度/帧数/边界
    assert (lay.video_start, lay.video_end, lay.num_frames, lay.tokens_per_frame) == (8, 60, 13, 4)
    assert lay.full_cover is False and lay.seq_len == 60
    assert lay.text_start == 0 and lay.text_len == 5


# ---------------------------------------------------------------- merge 钩子 --

def _merge_state(entry):
    st = VDNState(name="t", cfg={}, branches=[], num_heads=1, head_dim=1,
                  device="cpu", refs={})
    st.merge_plan_by_target = {id(entry["module"]): [entry]}
    return st


def test_merge_shadow():
    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(torch.randn(8, 6))
    a = torch.randn(3, 6) * 0.1   # A=(r,in)
    b = torch.randn(8, 3) * 0.1   # B=(out,r)
    entry = {"module": mod, "module_path": "fake.mod", "mode": "shadow",
             "original": None, "deltas": [(a, b, 1.0)]}
    st = _merge_state(entry)
    pre, post = merge_pre_hook(st), merge_post_hook(st)
    before = mod._parameters["weight"].detach().clone()
    pre(mod, ())
    merged = mod.__dict__["weight"]
    assert torch.allclose(merged, before + b @ a, atol=1e-6)
    assert merged.dtype == before.dtype
    post(mod, (), None)
    assert "weight" not in mod.__dict__
    assert torch.equal(mod._parameters["weight"].detach(), before)


def test_merge_qt():
    from comfy_kitchen.tensor.base import QuantizedTensor
    w = torch.randn(8, 6, dtype=torch.bfloat16)
    qt = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")
    mod = torch.nn.Module()
    mod.__dict__["weight"] = qt               # QT 挂 __dict__（流式同机制）
    a = torch.randn(3, 6) * 0.1   # A=(r,in)
    b = torch.randn(8, 3) * 0.1   # B=(out,r)
    entry = {"module": mod, "module_path": "fake.mod", "mode": "qt",
             "original": qt, "deltas": [(a, b, 1.0)]}
    st = _merge_state(entry)
    pre, post = merge_pre_hook(st), merge_post_hook(st)
    pre(mod, ())
    merged = mod.__dict__["weight"]
    base = qt.dequantize()
    want = (base.float() + b @ a).to(base.dtype)
    assert torch.equal(merged, want)          # 同运算序 → 逐位
    post(mod, (), None)
    assert mod.__dict__["weight"] is qt       # 还原 CPU 原件（身份）


def test_merge_double_pre_rejects():
    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(torch.randn(4, 4))
    entry = {"module": mod, "module_path": "fake.mod", "mode": "shadow",
             "original": None, "deltas": [(torch.randn(2, 4), torch.randn(4, 2), 1.0)]}
    st = _merge_state(entry)
    pre, post = merge_pre_hook(st), merge_post_hook(st)
    pre(mod, ())
    with pytest.raises(EngineError) as ei:    # pre 两次 post 没跑 = 中断残留 → 显式拒
        pre(mod, ())
    assert ei.value.code == "vdn_checkpoint_invalid"
    post(mod, (), None)


def test_release_sweeps_interrupted():
    """forward 中途抛异常 → post 没跑 → release 扫描幂等还原（影子 pop / QT 回原件）。"""
    from comfy_kitchen.tensor.base import QuantizedTensor
    mod_p = torch.nn.Module()
    mod_p.weight = torch.nn.Parameter(torch.randn(4, 4))
    qt = QuantizedTensor.from_float(torch.randn(4, 4, dtype=torch.bfloat16),
                                     "TensorWiseINT8Layout")
    mod_q = torch.nn.Module()
    mod_q.__dict__["weight"] = qt
    a, b = torch.randn(2, 4) * 0.1, torch.randn(4, 2) * 0.1   # A=(r,in)、B=(out,r)
    e_p = {"module": mod_p, "module_path": "fake.p", "mode": "shadow",
           "original": None, "deltas": [(a, b, 1.0)]}
    e_q = {"module": mod_q, "module_path": "fake.q", "mode": "qt",
           "original": qt, "deltas": [(a, b, 1.0)]}
    st = VDNState(name="t", cfg={}, branches=[], num_heads=1, head_dim=1,
                  device="cpu", refs={})
    st.merge_plan_by_target = {id(mod_p): [e_p], id(mod_q): [e_q]}
    pre = merge_pre_hook(st)
    pre(mod_p, ())                            # 中断现场：影子在位
    pre(mod_q, ())
    before_p = mod_p._parameters["weight"].detach().clone()
    n = release_vdn(None, st)
    assert n == 2
    assert "weight" not in mod_p.__dict__
    assert mod_q.__dict__["weight"] is qt
    assert st.merge_plan_by_target == {} and st.layout is None


# ---------------------------------------------------------------- attach/release --

def test_attach_release_lifecycle(tmp_path, monkeypatch):
    import neolab.parts.h3.vdn as vdn_mod
    monkeypatch.setattr(vdn_mod, "_ram_headroom_mb", lambda: None)   # 门不拦（机器无关）
    model = build_small_skeleton()
    root = build_fake_stage(tmp_path, model)
    stage = load_vdn_stage(root, model)
    originals = [b.attn.processor for b in model.transformer_blocks]
    state, stats = attach_vdn(model, stage, device="cpu")
    try:
        assert stats["processors"] == 2
        assert all(isinstance(b.attn.processor, VDNProcessor)
                   for b in model.transformer_blocks)
        # 目标 = 2 块 + token_refiner + norm_out
        assert len(state.plan_targets) == 4
        assert len(state.hook_handles) == 8
        # 计划目标数 = 唯一模块数（default ⊂ turbo → 27）
        uniq = {e["module"] for entries in state.merge_plan_by_target.values()
                for e in entries}
        assert len(uniq) == stats["merge_targets"] == 27
        # **零权重改动**：attach 期无任何 __dict__ 影子（merge 是逐访问的）
        assert all(m.__dict__.get("weight") is None for m in model.modules())
    finally:
        n = release_vdn(model, state)
    assert n == 27
    assert all(b.attn.processor is orig
               for b, orig in zip(model.transformer_blocks, originals))
    assert not state.hook_handles and not state.merge_plan_by_target
    assert state.layout is None


def test_attach_ram_guard(tmp_path, monkeypatch):
    """RAM 余量门（一般用户机器口径）：余量不足 = 显式 `ram_insufficient`（不让系统
    OOM-kill）；探测失败（None）= 不拦。"""
    import neolab.parts.h3.vdn as vdn_mod
    model = build_small_skeleton()
    root = build_fake_stage(tmp_path, model)
    stage = load_vdn_stage(root, model)
    monkeypatch.setattr(vdn_mod, "_ram_headroom_mb", lambda: 512)    # 512MB << 余量门
    with pytest.raises(EngineError) as ei:
        attach_vdn(model, stage, device="cpu")
    assert ei.value.code == "ram_insufficient"
    assert ei.value.details["headroom_mb"] == 512
    # 处理器/钩子零残留（门在挂任何件之前拦下）
    assert all(not isinstance(b.attn.processor, VDNProcessor)
               for b in model.transformer_blocks)
    # 探测失败 = 不拦（conftest 同纪律：探不到就不拿探测当拒绝理由）
    monkeypatch.setattr(vdn_mod, "_ram_headroom_mb", lambda: None)
    state, stats = attach_vdn(model, stage, device="cpu")
    assert stats["adapter_resident_bytes"] > 0
    release_vdn(model, state)
