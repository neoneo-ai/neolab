"""MOSS-Image LoRA 注入单测（M10 第三刀）：段序落点、bake / 旁路两条路径、alpha 口径、还原。

无 GPU、无大权重：合成小解剖（dim 64 / ffn 128 / 2 层，真骨架真键名）+ 合成 LoRA 判数学；
本机 7 发真 LoRA 只走 header 与装载侧展开（A/B 都是小张量，不载 3.6GB 的 DiT）。
口径基准 = 源端两条：`comfy/lora.py:359-369`（MOSSImage 的融合段切片 = 行切三段 q|k|v）
与 `comfy/weight_adapter/lora.py`（bake 式 `calculate_weight` + 旁路式 `LoRAAdapter.h`）。
段序的**证明式**判据 = `test_split_form_lands_in_the_same_segment_as_split_parameterization`：
同一份权重下「拆开形参数化（`proj.q/k/v` 三条 Linear）」与「融合形（`proj.qkv` 行切三段）」
前向逐位同，再把 q 的 ΔW 分别落到两边 —— 输出必须继续逐位同，落错段就是静默错权重。
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "spike"))

try:
    import m10_probe_families as probe  # 靶子清单的单一来源（与探针同一条口径）
except ModuleNotFoundError:
    # spike 目录不入库（.gitignore `engine/scripts/spike/`）—— 探针件不在本机 = 判不了。
    pytest.skip("scripts/spike 探针件不在本机", allow_module_level=True)

import neolab.families  # noqa: F401  import 即注册
from neolab.families import moss as moss_family
from neolab.errors import EngineError
from neolab.parts.moss import dit as moss_dit
from neolab.parts.moss import keymap
from neolab.parts.moss import lora as mlora

# 重件：注入面全程在真件表上展开（真 LoRA 段表 + 融合 qkv 行切三段 + 旁路前向），是这台机器
# 常驻大模型时的卡死源 —— 显存/内存余量不足时由 `tests/conftest.py` 的 RAM window 闸摘出队列。
pytestmark = [pytest.mark.heavy]

from neolab.quant.header import read_header

LORA_DIR = probe.ROOT / "loras" / "MOSS"
DIM, FFN, LAYERS, HEADS, HEAD_DIM = 64, 128, 2, 2, 32
ARCH = {"dim": DIM, "ffn_dim": FFN, "heads": HEADS, "head_dim": HEAD_DIM, "layers": LAYERS,
        "layer_ids": list(range(LAYERS)), "fused_qkv": True, "qkv_width": 3 * DIM,
        "up_gate_width": 2 * FFN, "text_dim": 32, "text_blocks": 1, "time_in": 256,
        "latent_in": 128, "unpatch_out": 128, "latent_channels": 32, "patch": 2,
        "mod_tokens": 6, "head_mod_tokens": 2, "eps": 1e-6}


def _model(fused=True, dtype=torch.bfloat16, seed=7):
    """合成小解剖的 MOSS 骨架（真骨架、真键名，只把宽度缩到 64/128）。"""
    torch.manual_seed(seed)
    model = moss_dit.MossDiT(dict(ARCH, fused_qkv=fused), dtype=dtype).eval()
    with torch.no_grad():
        for p_ in model.parameters():
            p_.normal_(0, 0.02)
    return model


def _forward(model, dtype=torch.bfloat16, seed=11):
    """确定性前向（固定 seed 的 x/context + cfg 1.0 单批）：bake / 旁路 / 还原都拿它逐位比。"""
    torch.manual_seed(seed)
    x = torch.randn(1, 32, 4, 6, dtype=dtype)
    ctx = torch.randn(1, 5, 32, dtype=dtype)
    return moss_family.predict({"dit": model}, x, 0.5, {"context": ctx},
                               SimpleNamespace(cfg=1.0), "cpu", dtype)


def _write_lora(path, pairs, alpha=None, prefix="diffusion_model.", dtype=torch.bfloat16):
    """{基模尾巴: (A, B)} -> `<prefix><target>.lora_{A,B}.weight`（本机 ComfyUI 档的键形）。

    目标段**不带** `.weight`（源端 `load_lora` 的 `to_load` 键形就是 `<target>`），
    alpha 键才是 `<target>.weight.alpha`（本机 5 发 ComfyUI 档与 kohya 档两条写法都认）。
    """
    tensors = {}
    for tail, (a, b) in pairs.items():
        base = f"{prefix}{tail.removesuffix('.weight')}"
        tensors[f"{base}.lora_A.weight"] = a.to(dtype)
        tensors[f"{base}.lora_B.weight"] = b.to(dtype)
        if alpha is not None:
            tensors[f"{base}.weight.alpha"] = torch.tensor(float(alpha))
    save_file(tensors, str(path))
    return path


def _qkv_entries(rank=4, layer=0, width=DIM):
    """拆开形 q/k/v 三条对（A (r,width) / B (width,r)）—— 本机 5 发的形状档。"""
    return {f"layers.{layer}.proj.{t}.weight":
            (torch.randn(rank, width), torch.randn(width, rank))
            for t in ("q", "k", "v")}


def _merge_into_fused(split, fused):
    """拆开形骨架的权重 -> 融合骨架（`proj.qkv = cat([q,k,v], dim=0)`，repack 的同一条行拼）。"""
    sd = split.state_dict()
    merged = {}
    for key, val in sd.items():
        parts = key.split(".")
        if parts[0] == "layers" and parts[2] == "proj" and parts[3] in ("q", "k", "v"):
            continue
        merged[key] = val
    for layer in range(LAYERS):
        merged[f"layers.{layer}.proj.qkv.weight"] = torch.cat(
            [sd[f"layers.{layer}.proj.q.weight"], sd[f"layers.{layer}.proj.k.weight"],
             sd[f"layers.{layer}.proj.v.weight"]], dim=0)
    fused.load_state_dict(merged, strict=True)
    return fused


# ---- 段序与键表（源端取证口径）----

def test_segment_map_is_the_source_row_slice():
    """拆开形 -> 融合行切三段的第 0/1/2 段；融合形整块直落；源端无映射的两条显式拒绝。"""
    assert mlora.LORA_INJECT_READY is True
    assert mlora.FUSED_SEGMENT_ORDER.startswith("verified")
    assert "comfy/lora.py:359-369" in mlora.MOSS_LORA_SLICE_EVIDENCE
    assert mlora.moss_lora_segment("proj.q") == ("proj.qkv", 0, 3)
    assert mlora.moss_lora_segment("proj.k") == ("proj.qkv", 1, 3)
    assert mlora.moss_lora_segment("proj.v") == ("proj.qkv", 2, 3)
    for target in ("proj.qkv", "proj.o", "proj.ffn_up_gate", "proj.ffn_down"):
        assert mlora.moss_lora_segment(target) == (target, 0, 1)
    for target in mlora.MOSS_LORA_REJECT_TARGETS:
        with pytest.raises(EngineError) as exc:
            mlora.moss_lora_segment(target)
        assert exc.value.code == "lora_target_unsupported"
    with pytest.raises(EngineError) as exc:
        mlora.moss_lora_segment("attention.qkv")
    assert exc.value.code == "lora_target_unsupported"


def test_five_key_forms_pair_to_moss_targets():
    """五条键形都配对：diffusers / qwen 默认档 / ComfyUI 原生档 / kohya 平铺档（含裸前缀）。"""
    sd = {"diffusion_model.layers.0.proj.q.lora_A.weight": torch.zeros(4, DIM),
          "diffusion_model.layers.0.proj.q.lora_B.weight": torch.zeros(DIM, 4),
          "layers.1.proj.ffn_down.lora_A.default.weight": torch.zeros(4, FFN),
          "layers.1.proj.ffn_down.lora_B.default.weight": torch.zeros(DIM, 4),
          "diffusion_model.layers.2.proj.o.lora_down.weight": torch.zeros(4, DIM),
          "diffusion_model.layers.2.proj.o.lora_up.weight": torch.zeros(DIM, 4),
          "lora_unet_layers_3_proj_k.A": torch.zeros(4, DIM),
          "lora_unet_layers_3_proj_k.B": torch.zeros(DIM, 4),
          "lora_unet_layers_3_proj_k.alpha": torch.tensor(16.0),
          "__metadata__": {}}
    pairs = mlora.moss_lora_pairs(list(sd))
    assert len(pairs) == 4, pairs
    # `lora_up/lora_down` 与 `lora_A/B(.default)` 都落在 diffusers 档（`moss_lora_pairs` 的
    # 分档按 `.lora_` 标记，原生档只在 kohya/LoKr 之外出现），本机 7 发实测就是这三档
    assert {info["form"] for info in pairs.values()} == {"diffusers", "kohya"}
    q = pairs["diffusion_model.layers.0.proj.q"]
    assert q["param"] == "layers.0.proj.q.weight" and q["target"] == "proj.q"
    assert q["layer"] == 0 and q["merge"] == ("proj.qkv", mlora.FUSED_SEGMENT_ORDER, 0)
    kohya = pairs["lora_unet_layers_3_proj_k"]
    assert kohya["target"] == "proj.k" and kohya["layer"] == 3 and kohya["alpha"]
    assert kohya["merge"] == ("proj.qkv", mlora.FUSED_SEGMENT_ORDER, 1)


def test_scale_is_alpha_over_rank_times_strength(tmp_path):
    """scale = (alpha/rank 或 1.0) × strength；strength 0 不注入；窗口 [-2,2] 执法。"""
    p_no = _write_lora(tmp_path / "no_alpha.safetensors", _qkv_entries())
    p_alpha = _write_lora(tmp_path / "alpha.safetensors", _qkv_entries(), alpha=8)
    e0 = mlora.load_moss_loras([{"path": str(p_no), "strength": 0.5}])
    e1 = mlora.load_moss_loras([{"path": str(p_alpha), "strength": 0.5}])
    assert len(e0) == 3 and all(e["scale"] == pytest.approx(0.5) for e in e0)
    assert all(e["scale"] == pytest.approx(1.0) for e in e1)          # 8 / 4 × 0.5
    assert {e["param"] for e in e0} == {"layers.0.proj.qkv.weight"}
    assert sorted(e["segment_index"] for e in e0) == [0, 1, 2]
    assert all(e["fused"] == "proj.qkv" for e in e0)
    assert mlora.load_moss_loras([{"path": str(p_no), "strength": 0.0}]) == []
    with pytest.raises(EngineError) as exc:
        mlora.load_moss_loras([{"path": str(p_no), "strength": 2.5}])
    assert exc.value.code == "lora_strength_invalid"


# ---- 落参数学：bake 行切片 / 拆开形与融合形的等价 ----

def test_bake_writes_only_the_target_row_slice(tmp_path):
    """bake 把 ΔW 只写进目标段的行切片，段外逐位不动（源端 calculate_weight 的 bake 式）。"""
    p = _write_lora(tmp_path / "q_only.safetensors",
                    {"layers.0.proj.q.weight": _qkv_entries()["layers.0.proj.q.weight"]})
    entries = mlora.load_moss_loras([{"path": str(p), "strength": 1.0}], dtype=torch.float32)
    model = _model(dtype=torch.float32)
    before = model.layers[0].proj["qkv"].weight.detach().clone()
    other = model.layers[1].proj["qkv"].weight.detach().clone()
    state = mlora.apply_moss_loras(model, entries)
    after = model.layers[0].proj["qkv"].weight.detach()
    assert state["stats"]["baked"] == 1 and state["stats"]["bypass"] == 0
    assert state["stats"]["entries"][0]["row"] == [0, DIM]
    expect = before.clone()
    expect[:DIM] = (before[:DIM].float()
                    + entries[0]["scale"] * (entries[0]["B"].float() @ entries[0]["A"].float())
                    ).to(before.dtype)
    assert torch.equal(after, expect)
    assert torch.equal(after[DIM:], before[DIM:])                  # k/v 段逐位不动
    assert torch.equal(model.layers[1].proj["qkv"].weight, other)   # 别的层逐位不动
    mlora.release_moss_loras(model, state)
    assert torch.equal(model.layers[0].proj["qkv"].weight, before)


def test_split_form_lands_in_the_same_segment_as_split_parameterization(tmp_path):
    """段序证明：同权重下拆开形与融合形前向逐位同；q 的 ΔW 落两边后仍逐位同。"""
    split = _model(fused=False, dtype=torch.float32)
    fused = _merge_into_fused(split, _model(fused=True, dtype=torch.float32))
    assert torch.equal(_forward(fused, torch.float32), _forward(split, torch.float32))
    a, b = torch.randn(4, DIM), torch.randn(DIM, 4)
    p = _write_lora(tmp_path / "q.safetensors",
                    {f"layers.{LAYERS - 1}.proj.q.weight": (a, b)}, dtype=torch.float32,
                    prefix="")
    entries = mlora.load_moss_loras([{"path": str(p), "strength": 0.75}], dtype=torch.float32)
    mlora.apply_moss_loras(fused, entries)
    with torch.no_grad():                                   # 参照侧：拆开形直接 bake 进 proj.q
        w = split.layers[LAYERS - 1].proj["q"].weight
        w.data = w.detach() + (0.75 * (b.float() @ a.float())).to(w.dtype)
    assert entries[0]["param"] == f"layers.{LAYERS - 1}.proj.qkv.weight"
    assert torch.equal(_forward(fused, torch.float32), _forward(split, torch.float32))


# ---- 旁路路径：钩子逐式 / 与 bake 等价 / 量化基座挂钩与卸钩 ----

def test_bypass_hook_is_base_plus_low_rank_on_the_segment():
    """旁路钩子逐式 = `F.linear(x,W)` + 低秩项加在**目标段的输出列**上（源端 LoRAAdapter.h）。"""
    lin = torch.nn.Linear(DIM, 3 * DIM, bias=False).to(torch.float32)
    a, b = torch.randn(4, DIM, dtype=torch.float32), torch.randn(DIM, 4, dtype=torch.float32)
    x = torch.randn(2, 6, DIM, dtype=torch.float32)
    base = F.linear(x, lin.weight)
    entry = {"A": a, "B": b, "scale": 0.75, "segment_index": 1, "segments": 3}
    mod, handle = mlora.attach_bypass(lin, entry)
    out = mod(x)
    expect = base.clone()
    expect[..., DIM:2 * DIM] = expect[..., DIM:2 * DIM] + (F.linear(F.linear(x, a), b) * 0.75)
    assert torch.equal(out, expect)
    assert torch.equal(out[..., :DIM], base[..., :DIM])
    assert torch.equal(out[..., 2 * DIM:], base[..., 2 * DIM:])
    handle.remove()
    assert torch.equal(mod(x), base)
    zero = dict(entry, scale=0.0)                            # scale 0 = 逐位不动（加零是精确的）
    mod2, handle2 = mlora.attach_bypass(lin, zero)
    assert torch.equal(mod2(x), base)
    handle2.remove()


def test_bypass_path_matches_bake_path_and_releases_clean(tmp_path):
    """同一批 LoRA：bake 进权重 vs 前向旁路，输出在核噪声内一致；卸钩后逐位回基座。"""
    p = _write_lora(tmp_path / "bypass.safetensors", _qkv_entries())
    entries = mlora.load_moss_loras([{"path": str(p), "strength": 0.6}], dtype=torch.float32)
    baked, hooked = _model(dtype=torch.float32), _model(dtype=torch.float32)
    untouched = _forward(_model(dtype=torch.float32), torch.float32)      # 基座参照（同 seed 重建）
    state = mlora.apply_moss_loras(baked, entries)
    assert state["stats"]["baked"] == 3 and state["stats"]["segmented"] == 3
    handles = [mlora.attach_bypass(hooked.layers[0].proj["qkv"], e) for e in entries]
    out_baked, out_hooked = _forward(baked, torch.float32), _forward(hooked, torch.float32)
    for _, handle in handles:
        handle.remove()
    assert torch.equal(_forward(hooked, torch.float32), untouched)
    assert not torch.equal(out_baked, untouched)
    assert torch.allclose(out_baked, out_hooked, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("quantize", [True])
def test_quantized_base_goes_bypass_not_bake(quantize, tmp_path):
    """量化权重（QuantizedTensor）不能 bake：走旁路挂钩，卸钩干净、基座权重全程未被改写。"""
    from comfy_kitchen import quantize_int8_rowwise
    from comfy_kitchen.tensor.base import QuantizedTensor

    from neolab.quant.mount import qt_from

    model = _model(dtype=torch.bfloat16)
    for layer in model.layers:
        w = layer.proj["qkv"].weight.detach()
        qdata, scale = quantize_int8_rowwise(w.float())
        del layer.proj["qkv"]._parameters["weight"]
        layer.proj["qkv"].weight = qt_from(qdata, scale, torch.bfloat16, convrot=False)
    assert quantize and isinstance(model.layers[0].proj["qkv"].weight, QuantizedTensor)
    p = _write_lora(tmp_path / "q.safetensors", _qkv_entries())
    entries = mlora.load_moss_loras([{"path": str(p), "strength": 1.0}], dtype=torch.bfloat16)
    baseline = _forward(model)
    state = mlora.apply_moss_loras(model, entries)
    assert state["stats"]["bypass"] == 3 and state["stats"]["baked"] == 0
    assert all(e["mode"] == "bypass" for e in state["stats"]["entries"])
    assert len(model.layers[0].proj["qkv"]._forward_hooks) == 3
    assert len(model.layers[1].proj["qkv"]._forward_hooks) == 0
    out = _forward(model)
    assert torch.isfinite(out).all() and not torch.equal(out, baseline)
    mlora.release_moss_loras(model, state)
    assert all(len(layer.proj["qkv"]._forward_hooks) == 0 for layer in model.layers)
    assert isinstance(model.layers[0].proj["qkv"].weight, QuantizedTensor)
    assert torch.equal(_forward(model), baseline)


# ---- 家族生命周期 + 状态面 ----

def test_family_apply_release_round_trip(tmp_path):
    """`apply_loras` 注入 -> 前向变、有限；`release_loras` 卸钩 + 还原 -> 前向逐位回基座。"""
    model = _model()
    path = _write_lora(tmp_path / "f.safetensors", _qkv_entries(rank=8))
    req = SimpleNamespace(lora=[{"path": str(path), "strength": 0.8}])
    baseline = _forward(model)
    state = moss_family.apply_loras({"dit": model}, req, "cpu", torch.bfloat16)
    assert state["stats"]["targets"] == 3 and state["stats"]["baked"] == 3
    assert state["stats"]["sources"] == [Path(path).name]
    assert state["stats"]["forms"] == {"diffusers": 3}          # metrics.lora.forms 契约（写者档）
    assert state["stats"]["segmented"] == 3                      # 三条都走行切片进 proj.qkv
    assert {e["form"] for e in state["stats"]["entries"]} == {"diffusers"}
    out = _forward(model)
    assert torch.isfinite(out).all() and not torch.equal(out, baseline)
    moss_family.release_loras({"dit": model}, state, "cpu", torch.bfloat16)
    assert torch.equal(_forward(model), baseline)
    empty = moss_family.apply_loras({"dit": model}, SimpleNamespace(lora=[]),
                                    "cpu", torch.bfloat16)
    assert empty["stats"]["targets"] == 0 and not empty["hooks"] and not empty["restores"]


def test_injection_opens_the_lora_board_and_caps():
    """三块板子与能力位：LoRA 板子抬起、`lora_injection` 进 ready、blocked 清空、lora 位开。"""
    ready = moss_family.describe_ready()
    assert ready["lora_inject_ready"] is True
    assert "lora_injection" in ready["ready"]
    assert ready["blocked"] == []
    assert "moss_lora_injection_missing" not in ready["blockers"]
    assert "visual_tower_no_consumer" in ready["blockers"]
    assert "moss_forward_sampling_chain_parity" in ready["blockers"]
    assert moss_family.NOT_READY_STAGE == "ref_conditioning"
    assert moss_family.MOSS.capabilities.lora is True
    assert moss_family.cfg_from_header({})["not_ready_stage"] == "ref_conditioning"


# ---- 失败面（全部显式，不静默）----

def test_failure_faces_are_explicit(tmp_path):
    """别族 LoRA / 源端无映射的目标 / 无键 / rank 不符 / 条目非法 —— 全显式失败。"""
    zimg = _write_lora(tmp_path / "zimg.safetensors",
                       {"layers.0.attention.qkv.weight": (torch.randn(4, DIM), torch.randn(DIM, 4)),
                        "layers.0.feed_forward.w1.weight": (torch.randn(4, DIM), torch.randn(FFN, 4))})
    with pytest.raises(EngineError) as exc:
        mlora.load_moss_loras([{"path": str(zimg), "strength": 1.0}])
    assert exc.value.code == "lora_target_unsupported"      # 越表尾巴逐条执法（q21 同一条口径）
    assert mlora.lora_signature(list(read_header(zimg))) is False

    ffn_split = _write_lora(tmp_path / "ffn_split.safetensors",
                            {"layers.0.proj.ffn_up.weight": (torch.randn(4, DIM), torch.randn(FFN, 4)),
                             "layers.0.proj.ffn_gate.weight": (torch.randn(4, DIM), torch.randn(FFN, 4))})
    with pytest.raises(EngineError) as exc:
        mlora.load_moss_loras([{"path": str(ffn_split), "strength": 1.0}])
    assert exc.value.code == "lora_target_unsupported"

    plain = tmp_path / "plain.safetensors"
    save_file({"layers.0.proj.qkv.weight": torch.zeros(3 * DIM, DIM)}, str(plain))
    with pytest.raises(EngineError) as exc:
        mlora.load_moss_loras([{"path": str(plain), "strength": 1.0}])
    assert exc.value.code == "lora_key_unmapped"

    bad_rank = _write_lora(tmp_path / "bad_rank.safetensors",
                           {"layers.0.proj.q.weight": (torch.randn(4, DIM), torch.randn(DIM, 8))})
    with pytest.raises(EngineError) as exc:
        mlora.load_moss_loras([{"path": str(bad_rank), "strength": 1.0}])
    assert exc.value.code == "lora_rank_mismatch"

    for item, code in (({"path": "", "strength": 1.0}, "lora_not_found"),
                       ({"path": str(tmp_path / "__nope__.safetensors"), "strength": 1.0},
                        "lora_not_found"),
                       ("x.safetensors", "lora_entry_invalid")):
        with pytest.raises(EngineError) as exc:
            mlora.load_moss_loras([item])
        assert exc.value.code == code


def test_out_of_range_layer_is_accounted_and_shape_mismatch_fails(tmp_path):
    """骨架里没有的落点 = `unmapped` 明账（不抛、不静默注入到别的层）；宽度不符 = 显式失败。"""
    p = _write_lora(tmp_path / "oob.safetensors",
                    {f"layers.{LAYERS + 5}.proj.q.weight": (torch.randn(4, DIM), torch.randn(DIM, 4))})
    state = mlora.apply_moss_loras(_model(),
                                   mlora.load_moss_loras([{"path": str(p), "strength": 1.0}]))
    assert state["stats"]["targets"] == 0 and len(state["stats"]["unmapped"]) == 1
    assert state["stats"]["entries"][0]["mode"] == "unmapped"

    bad = mlora.moss_lora_expand("proj.q", 0, torch.randn(4, DIM + 8), torch.randn(DIM, 4),
                                 1.0, "synthetic")
    with pytest.raises(EngineError) as exc:
        mlora.apply_moss_loras(_model(), [bad])
    assert exc.value.code == "lora_shape_mismatch"




# ---- 本机 7 发真 LoRA：header 判据 + 装载侧展开（不载 DiT）----

REAL_LORAS = {
    "Moss-RealismEnhancer-V1.safetensors":
        {"pairs": 246, "rank": 16, "alpha": 0, "forms": {"diffusers": 246}, "segmented": 123,
         "layers": 41},
    "moss_pussy_lora_v3.0_8steps.safetensors":
        {"pairs": 168, "rank": 288, "alpha": 168, "forms": {"diffusers": 168}, "segmented": 0,
         "layers": 42},
    "moss_pussy_lora_v3.0_face.safetensors":
        {"pairs": 168, "rank": 32, "alpha": 0, "forms": {"diffusers": 168}, "segmented": 0,
         "layers": 42},
    "MysticXXX-Moss-V1.safetensors":
        {"pairs": 246, "rank": 32, "alpha": 0, "forms": {"diffusers": 246}, "segmented": 123,
         "layers": 41},
    "PenisLoraMossNoTriggerwords.safetensors":
        {"pairs": 252, "rank": 18, "alpha": 252, "forms": {"kohya": 252}, "segmented": 126,
         "layers": 42},
    "PornMaster_Moss_Detail_Slider_V1.safetensors":
        {"pairs": 210, "rank": 1, "alpha": 0, "forms": {"diffusers": 210}, "segmented": 105,
         "layers": 35},
    "PornMaster_Moss_Realism_slider_V1.safetensors":
        {"pairs": 114, "rank": 1, "alpha": 0, "forms": {"diffusers": 114}, "segmented": 57,
         "layers": 19},
}


@pytest.mark.disk
@pytest.mark.parametrize("name,expect", list(REAL_LORAS.items()))
def test_real_loras_expand_onto_the_fused_table(name, expect):
    """7 发全签名命中、全键可映射、宽度对账零失配；展开后落点 = 融合键 + 段号，宽度逐条对表。"""
    path = LORA_DIR / name
    if not path.is_file():
        pytest.skip(f"LoRA 不在本机：{path}")
    rep = mlora.read_moss_lora_header(path)
    assert rep["signature"] is True
    assert rep["pairs"] == rep["mapped"] == expect["pairs"], rep["unmapped"][:3]
    assert rep["width_mismatch"] == [] and rep["forms"] == expect["forms"]
    assert rep["ranks"] == {str(expect["rank"]): expect["pairs"]}
    assert rep["alpha_keys"] == expect["alpha"] and rep["layers"] == expect["layers"]
    assert rep["fused_segment_order"] == mlora.FUSED_SEGMENT_ORDER
    entries = mlora.load_moss_loras([{"path": str(path), "strength": 1.0}])
    assert len(entries) == expect["pairs"]
    assert sum(1 for e in entries if e["fused"] == "proj.qkv") == expect["segmented"]
    assert {e["form"] for e in entries} == set(expect["forms"])     # 写者档进注入条目
    for e in entries:
        exp_out, exp_in = keymap.MOSS_WIDTHS[e["target"]]
        assert int(e["B"].shape[0]) == exp_out and int(e["A"].shape[1]) == exp_in
        assert e["param"] == f"layers.{e['layer']}.{e['fused'] or e['target']}.weight"
    scales = {round(e["scale"], 6) for e in entries}
    if expect["alpha"]:
        header = read_header(path)
        with safe_open(str(path), framework="pt") as f:
            values = {round(f.get_tensor(k).item() / expect["rank"], 6)
                      for k in header if k.endswith(".alpha")}
        assert scales == values
    else:
        assert scales == {1.0}


@pytest.mark.disk
@pytest.mark.gpu
def test_real_lora_on_real_int8_dit_bypass_and_restore():
    """真件 GPU 验真：int8 DiT（量化基座）+ 真发拆开形 LoRA -> 旁路注入，卸钩逐位回基座。"""
    dit_file = probe.ROOT / probe.MOSS_DIT_SFT
    lora_file = LORA_DIR / "Moss-RealismEnhancer-V1.safetensors"
    if not dit_file.is_file() or not lora_file.is_file():
        pytest.skip("MOSS DiT / LoRA 不在本机")
    model, arch, stats = moss_dit.load_moss_dit(str(dit_file), device="cuda",
                                                dtype=torch.bfloat16, quant="int8")
    assert arch["fused_qkv"] is True and stats["quantized"] > 0

    def fwd(m):
        torch.manual_seed(5)
        x = torch.randn(1, 32, 8, 8, dtype=torch.bfloat16, device="cuda")
        ctx = torch.randn(1, 16, int(arch["text_dim"]), dtype=torch.bfloat16, device="cuda")
        return moss_family.predict({"dit": m}, x, 0.5, {"context": ctx},
                                   SimpleNamespace(cfg=1.0), "cuda", torch.bfloat16)

    entries = mlora.load_moss_loras([{"path": str(lora_file), "strength": 0.8}],
                                    device="cuda", dtype=torch.bfloat16)
    baseline, state = fwd(model), None
    try:
        state = mlora.apply_moss_loras(model, entries)
        assert state["stats"]["bypass"] == len(entries) and state["stats"]["baked"] == 0
        out = fwd(model)
        assert torch.isfinite(out).all() and not torch.equal(out, baseline)
    finally:
        if state is not None:
            mlora.release_moss_loras(model, state)
        assert torch.equal(fwd(model), baseline)
        del model
        torch.cuda.empty_cache()
