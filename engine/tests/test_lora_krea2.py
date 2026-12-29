"""Krea2 LoRA 注入单测：三套写者的键映射、alpha 口径、bake/bypass 两条路、还原、语料覆盖。

无 GPU、无大权重：小骨架 + 合成 LoRA 判数学；真实 LoRA 只读 header 判键表覆盖。
口径基准 = 源端 `comfy/weight_adapter/lora.py`（`calculate_weight` 的 bake 式与 `h` 的旁路式），
与 `tests/test_lora_q21.py` 同一套判据（Krea2 没有融合权重，少一条 `gate_up` 拆二）。
"""
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import neolab.families  # noqa: E402  import 即注册
from neolab.families.base import EngineError
from neolab.families.krea2 import KREA2
from neolab.core import registry
from neolab.core.registry import lora_family
from neolab.core.schema import GenerateRequest, validate
from neolab.parts.krea2.lora import (  # noqa: E402
    KREA2_BLOCK_TAILS, KREA2_WHOLE_TARGETS, apply_krea2_loras, attach_bypass, attach_lokr_bypass,
    krea2_lokr_pairs, krea2_lora_stats, krea2_lora_targets, load_krea2_loras, lokr_rejected,
    lora_signature, lora_tail_ok, read_krea2_lora_header, release_krea2_loras)
from neolab.quant.header import read_header
from comfy_kitchen import quantize_int8_rowwise
from comfy_kitchen.tensor.base import QuantizedTensor

# 重件：整件都在真件权重上做（五发真 LoRA 展开 + bake/旁路逐键比对），是这台机器常驻大模型
# 时的卡死源 —— 显存/内存余量不足时由 `tests/conftest.py` 的 RAM window 闸摘出默认队列。
pytestmark = [pytest.mark.heavy]

LORA_DIR = registry.MODEL_ROOT / "loras"                        # 模型根派生
# 本机五发真档：三套写者各一发 + 无 alpha 一发 + 裸 `.A/.B` 写者一发（数字 = 本机 header 实测）
REAL_LORAS = {
    "native": (str(registry.MODEL_ROOT / "loras" / "krea2" / "Character" / "krea2_bella.safetensors"),
               {"pairs": 256, "rank": "32", "alpha": 256, "blocks": 28}),
    "native_no_alpha": (str(registry.MODEL_ROOT / "loras" / "krea2" / "Character" / "krea2_JPwoman01_v01.safetensors"),
                        {"pairs": 256, "rank": "16", "alpha": 0, "blocks": 28}),
    "repack": (str(registry.MODEL_ROOT / "loras" / "krea2" / "Character" /
                   "allin-guimisheying-krea2-turbo_c1-st6000.safetensors"),
               {"pairs": 264, "rank": "32", "alpha": 0, "blocks": 28}),
    "flat": (str(registry.MODEL_ROOT / "loras" / "krea2" / "Concept" / "hina_krea2Turbo_lora_tqd_v3.0.safetensors"),
             {"pairs": 264, "rank": "32", "alpha": 264, "blocks": 28}),
    "bare_ab": (str(registry.MODEL_ROOT / "loras" / "krea2" / "Control" / "krea2DepthControlnet_v10.safetensors"),
                {"pairs": 224, "rank": "64", "alpha": 0, "blocks": 28}),
}
LOKR_DIR = registry.MODEL_ROOT / "loras" / "krea2" / "girlslike"
HIDDEN, FFN, TDIM, TXTDIM, LAYERS, TXTLAYERS = 16, 32, 8, 12, 2, 2


class _Block(torch.nn.Module):
    """Krea2 一块的键表形状（attn 五件 + mlp 三件，与骨架同名）。"""

    def __init__(self):
        super().__init__()
        self.attn = torch.nn.Module()
        for k in ("wq", "wk", "wv", "gate", "wo"):
            setattr(self.attn, k, torch.nn.Linear(HIDDEN, HIDDEN, bias=False))
        self.mlp = torch.nn.Module()
        self.mlp.gate = torch.nn.Linear(HIDDEN, FFN, bias=False)
        self.mlp.up = torch.nn.Linear(HIDDEN, FFN, bias=False)
        self.mlp.down = torch.nn.Linear(FFN, HIDDEN, bias=False)


def _model(layers=LAYERS, quantize=False):
    """Krea2DiT 的键表形状（块 + txtfusion 块 + 非块 Linear），不是真骨架。"""
    torch.manual_seed(7)
    m = torch.nn.Module()
    m.add_module("blocks", torch.nn.ModuleDict({str(i): _Block() for i in range(layers)}))
    tf = torch.nn.Module()
    for kind in ("layerwise_blocks", "refiner_blocks"):
        tf.add_module(kind, torch.nn.ModuleDict({str(i): _Block() for i in range(TXTLAYERS)}))
    tf.projector = torch.nn.Linear(12, 1, bias=False)
    m.add_module("txtfusion", tf)
    m.first = torch.nn.Linear(4, HIDDEN, bias=True)
    m.tmlp = torch.nn.Sequential(torch.nn.Linear(TDIM, HIDDEN, bias=True),
                                 torch.nn.GELU(approximate="tanh"),
                                 torch.nn.Linear(HIDDEN, HIDDEN, bias=True))
    m.tproj = torch.nn.Sequential(torch.nn.GELU(approximate="tanh"),
                                  torch.nn.Linear(HIDDEN, 6 * HIDDEN, bias=True))
    m.txtmlp = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Linear(TXTDIM, HIDDEN, bias=True),
                                   torch.nn.GELU(approximate="tanh"),
                                   torch.nn.Linear(HIDDEN, HIDDEN, bias=True))
    m.last = torch.nn.Module()
    m.last.linear = torch.nn.Linear(4, HIDDEN, bias=True)
    if quantize:   # 基座是 int8 convrot 的 QuantizedTensor（与 load_krea2_dit 直挂同型）
        from neolab.quant.mount import qt_from

        for mod in (m.blocks["0"].attn.wq, m.blocks["0"].mlp.gate,
                    m.txtfusion.layerwise_blocks["0"].attn.wq):
            w = mod.weight.detach()
            qdata, scale = quantize_int8_rowwise(w.float())
            del mod._parameters["weight"]
            mod.weight = qt_from(qdata, scale, torch.bfloat16, convrot=False)
    return m


def _write_lora(path, entries, alpha=None, dtype=torch.bfloat16):
    """{基模键（带写者前缀）: (A, B)} -> safetensors（`.lora_A/.lora_B` 后缀）。"""
    tensors = {}
    for base, (a, b) in entries.items():
        tensors[f"{base}.lora_A.weight"] = a.to(dtype)
        tensors[f"{base}.lora_B.weight"] = b.to(dtype)
        if alpha is not None:
            tensors[f"{base}.weight.alpha"] = torch.tensor(float(alpha))
    save_file(tensors, str(path))
    return path


def _write_lokr(path, entries, alpha=None, dtype=torch.bfloat16):
    """{基模键（带写者前缀）: (w1, w2)} -> safetensors（LoKr 直接档 `.lokr_w1/.lokr_w2`）。"""
    tensors = {}
    for base, (w1, w2) in entries.items():
        tensors[f"{base}.lokr_w1"] = w1.to(dtype)
        tensors[f"{base}.lokr_w2"] = w2.to(dtype)
        if alpha is not None:
            tensors[f"{base}.alpha"] = torch.tensor(float(alpha))
    save_file(tensors, str(path))
    return path


def _entries():
    """三套写者混在一发文件里：原生 / diffusers repack / kohya 平铺。"""
    return {
        "diffusion_model.blocks.0.attn.wq": (torch.randn(4, HIDDEN), torch.randn(HIDDEN, 4)),
        "diffusion_model.blocks.0.mlp.gate": (torch.randn(4, HIDDEN), torch.randn(FFN, 4)),
        "diffusion_model.txtfusion.layerwise_blocks.1.mlp.down":
            (torch.randn(4, FFN), torch.randn(HIDDEN, 4)),
        "transformer.transformer_blocks.1.attn.to_q": (torch.randn(4, HIDDEN),
                                                       torch.randn(HIDDEN, 4)),
        "transformer.transformer_blocks.1.ff.gate": (torch.randn(4, HIDDEN),
                                                     torch.randn(FFN, 4)),
        "transformer.text_fusion.refiner_blocks.0.attn.to_out.0":
            (torch.randn(4, HIDDEN), torch.randn(HIDDEN, 4)),
        "transformer.text_fusion.projector": (torch.randn(4, 12), torch.randn(1, 4)),
        "transformer.img_in": (torch.randn(4, 4), torch.randn(HIDDEN, 4)),
        "transformer.final_layer.linear": (torch.randn(4, HIDDEN), torch.randn(4, 4)),
        "transformer.time_embed.linear_1": (torch.randn(4, TDIM), torch.randn(HIDDEN, 4)),
        "transformer.time_mod_proj": (torch.randn(4, HIDDEN), torch.randn(6 * HIDDEN, 4)),
        "transformer.txt_in.linear_1": (torch.randn(4, TXTDIM), torch.randn(HIDDEN, 4)),
        "lora_unet_blocks_1_mlp_down": (torch.randn(4, FFN), torch.randn(HIDDEN, 4)),
        "lora_unet_txtmlp_3": (torch.randn(4, HIDDEN), torch.randn(HIDDEN, 4)),
    }


def test_three_writers_map_to_skeleton_keys(tmp_path):
    """三套写者的尾巴全部映射到骨架键名（repack 的 `to_q/ff.gate/img_in/linear_1` 全靠键表）。"""
    p = _write_lora(tmp_path / "w.safetensors", _entries())
    entries = load_krea2_loras([{"path": str(p), "strength": 1.0}])
    params = sorted(e["param"] for e in entries)
    assert params == sorted([
        "blocks.0.attn.wq.weight", "blocks.0.mlp.gate.weight",
        "blocks.1.attn.wq.weight", "blocks.1.mlp.gate.weight", "blocks.1.mlp.down.weight",
        "first.weight", "last.linear.weight", "tmlp.0.weight", "tproj.1.weight",
        "txtfusion.layerwise_blocks.1.mlp.down.weight", "txtfusion.projector.weight",
        "txtfusion.refiner_blocks.0.attn.wo.weight", "txtmlp.1.weight", "txtmlp.3.weight"]), params
    assert len(entries) == len(_entries())
    assert all(e["rank"] == 4 for e in entries)


def test_bare_ab_suffix_and_flat_alpha(tmp_path):
    """裸 `.A/.B` 写者（本机 krea2DepthControlnet 的档）与 kohya 平铺的 `<base>.alpha` 都吃。"""
    tensors = {"blocks.0.attn.wk.A": torch.randn(4, HIDDEN),
               "blocks.0.attn.wk.B": torch.randn(HIDDEN, 4),
               "lora_unet_blocks_0_mlp_up.lora_down.weight": torch.randn(4, HIDDEN),
               "lora_unet_blocks_0_mlp_up.lora_up.weight": torch.randn(FFN, 4),
               "lora_unet_blocks_0_mlp_up.alpha": torch.tensor(8.0)}
    p = tmp_path / "ab.safetensors"
    save_file(tensors, str(p))
    entries = load_krea2_loras([{"path": str(p), "strength": 1.0}])
    by = {e["param"]: e for e in entries}
    assert set(by) == {"blocks.0.attn.wk.weight", "blocks.0.mlp.up.weight"}
    assert by["blocks.0.attn.wk.weight"]["scale"] == pytest.approx(1.0)      # 无 alpha
    assert by["blocks.0.mlp.up.weight"]["scale"] == pytest.approx(2.0)       # 8/4 × 1.0
    rep = read_krea2_lora_header(p)
    assert rep["pairs"] == 2 and rep["mapped"] == 2      # 平铺写者带前缀，裸 `.A/.B` 那发在真档里判


def test_alpha_and_strength_scale(tmp_path):
    """scale = (alpha/rank 或 1.0) × strength —— 无 alpha 键恒 1.0（源端 calculate_weight:248）。"""
    e = {"diffusion_model.blocks.0.attn.wq": (torch.randn(4, HIDDEN), torch.randn(HIDDEN, 4))}
    no_alpha = _write_lora(tmp_path / "no_alpha.safetensors", e)
    with_alpha = _write_lora(tmp_path / "alpha.safetensors", e, alpha=8)   # 8/4 = 2.0
    s0 = load_krea2_loras([{"path": str(no_alpha), "strength": 0.5}])
    s1 = load_krea2_loras([{"path": str(with_alpha), "strength": 0.5}])
    assert s0[0]["scale"] == pytest.approx(0.5)
    assert s1[0]["scale"] == pytest.approx(1.0)
    assert s0[0]["rank"] == 4
    assert load_krea2_loras([{"path": str(no_alpha), "strength": 0.0}]) == []   # strength 0 跳过


def test_bake_matches_source_formula_and_restores(tmp_path):
    """普通权重走 bake：`W += (scale · B@A).to(W.dtype)`；release 逐位还原（会话复用不残留）。"""
    p = _write_lora(tmp_path / "bake.safetensors", {
        "diffusion_model.blocks.0.attn.wq": (torch.randn(4, HIDDEN), torch.randn(HIDDEN, 4)),
        "diffusion_model.blocks.0.mlp.gate": (torch.randn(4, HIDDEN), torch.randn(FFN, 4))})
    entries = load_krea2_loras([{"path": str(p), "strength": 0.5}], dtype=torch.bfloat16)
    m = _model()
    before = {n: p_.detach().clone() for n, p_ in m.named_parameters()}
    state = apply_krea2_loras(m, entries)
    assert state["stats"]["baked"] == len(entries) and state["stats"]["bypass"] == 0
    for e in entries:
        w = m.get_submodule(e["param"][: -len(".weight")]).weight
        expect = (before[e["param"]].float()
                  + e["scale"] * (e["B"].float() @ e["A"].float())).to(w.dtype)
        assert torch.equal(w, expect), e["param"]
    release_krea2_loras(m, state)
    after = {n: p_.detach() for n, p_ in m.named_parameters()}
    assert all(torch.equal(after[n], before[n]) for n in before)
    assert krea2_lora_stats(entries)["entries"] == len(entries)


def test_quantized_weight_goes_bypass_not_bake(tmp_path):
    """量化权重（QuantizedTensor）不能 bake：走前向旁路挂钩，release 卸干净。

    同一批注入里量化件走 bypass、普通件走 bake —— 两条路径按权重实际形态分流。
    """
    p = _write_lora(tmp_path / "q.safetensors", {
        "diffusion_model.blocks.0.attn.wq": (torch.randn(4, HIDDEN), torch.randn(HIDDEN, 4)),
        "diffusion_model.txtfusion.layerwise_blocks.0.attn.wq":
            (torch.randn(4, HIDDEN), torch.randn(HIDDEN, 4)),
        "diffusion_model.blocks.0.mlp.down": (torch.randn(4, FFN), torch.randn(HIDDEN, 4))})
    entries = load_krea2_loras([{"path": str(p), "strength": 1.0}], dtype=torch.bfloat16)
    m = _model(quantize=True)
    qmod = m.blocks["0"].attn.wq
    assert isinstance(qmod.weight, QuantizedTensor)
    state = apply_krea2_loras(m, entries)
    modes = {e["param"]: e["mode"] for e in state["stats"]["entries"]}
    assert modes["blocks.0.attn.wq.weight"] == "bypass"
    assert modes["txtfusion.layerwise_blocks.0.attn.wq.weight"] == "bypass"
    assert modes["blocks.0.mlp.down.weight"] == "bake"
    assert state["stats"]["bypass"] == 2 and state["stats"]["baked"] == 1
    assert len(qmod._forward_hooks) == 1
    release_krea2_loras(m, state)
    assert len(qmod._forward_hooks) == 0
    assert all(len(mod._forward_hooks) == 0 for mod, _ in state["hooks"])
    assert isinstance(qmod.weight, QuantizedTensor)      # 基座量化权重全程未被改写


def test_bypass_hook_math_is_base_plus_low_rank():
    """旁路钩子逐式 = `F.linear(x,W) + (F.linear(F.linear(x,A),B)·scale)`（源端 LoRAAdapter.h）。"""
    lin = torch.nn.Linear(HIDDEN, HIDDEN, bias=False).to(torch.bfloat16)
    a = torch.randn(4, HIDDEN, dtype=torch.bfloat16)
    b = torch.randn(HIDDEN, 4, dtype=torch.bfloat16)
    x = torch.randn(5, 3, HIDDEN, dtype=torch.bfloat16)
    base = F.linear(x, lin.weight)
    handle = attach_bypass(lin, {"A": a, "B": b, "scale": 0.75})
    out = lin(x)
    expect = base + (F.linear(F.linear(x, a), b) * 0.75).to(base.dtype)
    assert torch.equal(out, expect)
    handle[1].remove()
    assert torch.equal(lin(x), base)


def test_unmappable_and_shape_failures(tmp_path):
    """没有可映射键 / 目标越表 / rank 不符 / 与基座形状不符 —— 全部显式失败，不静默丢。"""
    plain = tmp_path / "plain.safetensors"          # 没有 lora_A/B 对 = 无键可映射
    save_file({"diffusion_model.blocks.0.attn.wq.weight": torch.zeros(HIDDEN, HIDDEN)}, str(plain))
    with pytest.raises(EngineError) as exc:
        load_krea2_loras([{"path": str(plain), "strength": 1.0}])
    assert exc.value.code == "lora_key_unmapped"

    junk = tmp_path / "junk.safetensors"            # 成对但目标不在 Krea2 DiT 键表
    save_file({"model.layers.0.self_attn.lora_A.weight": torch.zeros(4, 8),
               "model.layers.0.self_attn.lora_B.weight": torch.zeros(8, 4)}, str(junk))
    with pytest.raises(EngineError) as exc:
        load_krea2_loras([{"path": str(junk), "strength": 1.0}])
    assert exc.value.code == "lora_target_unsupported"
    rep = read_krea2_lora_header(junk)
    assert rep["pairs"] == 1 and rep["mapped"] == 0 and not rep["prefix_ok"]

    q21 = tmp_path / "q21.safetensors"              # 2.1 的尾巴（img_mlp.gate_up）不是 Krea2 的
    save_file({"diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_A.weight":
               torch.zeros(4, 8),
               "diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_B.weight":
               torch.zeros(8, 4)}, str(q21))
    with pytest.raises(EngineError) as exc:
        load_krea2_loras([{"path": str(q21), "strength": 1.0}])
    assert exc.value.code == "lora_target_unsupported"

    norm = tmp_path / "norm.safetensors"            # `mod.lin` 是调制参数，不在注入键表
    save_file({"diffusion_model.blocks.0.mod.lin.lora_A.weight": torch.zeros(4, 8),
               "diffusion_model.blocks.0.mod.lin.lora_B.weight": torch.zeros(8, 4)}, str(norm))
    with pytest.raises(EngineError) as exc:
        load_krea2_loras([{"path": str(norm), "strength": 1.0}])
    assert exc.value.code == "lora_target_unsupported"

    bad_rank = tmp_path / "bad_rank.safetensors"
    _write_lora(bad_rank, {"diffusion_model.blocks.0.attn.wq":
                           (torch.randn(4, HIDDEN), torch.randn(HIDDEN, 8))})
    with pytest.raises(EngineError) as exc:
        load_krea2_loras([{"path": str(bad_rank), "strength": 1.0}])
    assert exc.value.code == "lora_rank_mismatch"

    # 块号越界（基模只有 LAYERS 块）：对不到 module = unmapped 记录，不抛异常
    p = _write_lora(tmp_path / "oob.safetensors",
                    {f"diffusion_model.blocks.{LAYERS + 5}.attn.wq":
                     (torch.randn(4, HIDDEN), torch.randn(HIDDEN, 4))})
    state = apply_krea2_loras(_model(), load_krea2_loras([{"path": str(p), "strength": 1.0}]))
    assert state["stats"]["targets"] == 0 and len(state["stats"]["unmapped"]) == 1

    # 形状不符：B 行数与基座权重行数不等
    p = _write_lora(tmp_path / "shape.safetensors",
                    {"diffusion_model.blocks.0.attn.wq":
                     (torch.randn(4, HIDDEN), torch.randn(HIDDEN + 8, 4))})
    with pytest.raises(EngineError) as exc:
        apply_krea2_loras(_model(), load_krea2_loras([{"path": str(p), "strength": 1.0}]))
    assert exc.value.code == "lora_shape_mismatch"


@pytest.mark.parametrize("kind,expect", {k: v[1] for k, v in REAL_LORAS.items()}.items())
def test_real_lora_headers_map_every_key(kind, expect):
    """本机五发真档（三套写者 + 无 alpha + 裸 `.A/.B`）：全键可映射、rank 单一、块覆盖满 28。"""
    path = Path(REAL_LORAS[kind][0])
    if not path.is_file():
        pytest.skip(f"LoRA 不在本机：{path}")
    rep = read_krea2_lora_header(path)
    assert rep["pairs"] == expect["pairs"] and rep["mapped"] == rep["pairs"], rep["unmapped"][:3]
    assert rep["alpha_keys"] == expect["alpha"]
    assert rep["ranks"] == {expect["rank"]: expect["pairs"]}
    assert rep["blocks"] == expect["blocks"] and rep["block_range"] == [0, 27]
    # 裸 `.A/.B` 写者（krea2DepthControlnet）没有任何已知前缀 —— prefix_ok 必须如实给 False
    assert rep["prefix_ok"] is (kind != "bare_ab")
    entries = load_krea2_loras([{"path": str(path), "strength": 1.0}])
    assert len(entries) == rep["pairs"]                       # Krea2 无融合权重：一对 = 一条注入
    assert all(e["rank"] == int(expect["rank"]) for e in entries)
    assert krea2_lora_stats(entries)["entries"] == len(entries)


# ---- LoKr（LyCORIS 的 Kronecker 分解，ΔW = kron(w1,w2)）----
# 形状对着小骨架挑：wq 16×16 = (4×4)⊗(4×4)、mlp.gate 32×16 = (4×4)⊗(8×4)、
# mlp.down 16×32 = (4×4)⊗(4×8)、txtfusion.projector 1×12 = (1×4)⊗(1×3)
LOKR_TARGETS = {
    "diffusion_model.blocks.0.attn.wq": (torch.randn(4, 4), torch.randn(4, 4)),
    "diffusion_model.blocks.0.mlp.gate": (torch.randn(4, 4), torch.randn(8, 4)),
    "diffusion_model.blocks.0.mlp.down": (torch.randn(4, 4), torch.randn(4, 8)),
    "transformer.transformer_blocks.1.attn.to_q": (torch.randn(4, 4), torch.randn(4, 4)),
    "transformer.text_fusion.projector": (torch.randn(1, 4), torch.randn(1, 3)),
    "lora_unet_blocks_1_mlp_down": (torch.randn(4, 4), torch.randn(4, 8)),
}


def _write_lokr_parts(path, base, w1=None, w2=None, w1_a=None, w1_b=None, w2_a=None, w2_b=None,
                      alpha=None):
    """LoKr 部件键写入（直接档 w1/w2 与 `_a/_b` 分解档混写；None = 不写这条键）。"""
    tensors = {f"{base}.lokr_{name}": t for name, t in
               (("w1", w1), ("w2", w2), ("w1_a", w1_a), ("w1_b", w1_b),
                ("w2_a", w2_a), ("w2_b", w2_b)) if t is not None}
    if alpha is not None:
        tensors[f"{base}.alpha"] = torch.tensor(float(alpha))
    save_file(tensors, str(path))
    return path


def _lokr_files():
    return [p for p in sorted(LOKR_DIR.glob("*.safetensors"))
            if any(k.endswith(".lokr_w1") for k in read_header(p))]


def test_lokr_pairs_map_to_skeleton_keys(tmp_path):
    """LoKr 的基键走与 LoRA 同一条归一：原生 / repack / kohya 平铺全部映射到骨架权重键。"""
    p = _write_lokr(tmp_path / "lokr.safetensors", LOKR_TARGETS)
    entries = load_krea2_loras([{"path": str(p), "strength": 1.0}])
    assert sorted(e["param"] for e in entries) == sorted([
        "blocks.0.attn.wq.weight", "blocks.0.mlp.gate.weight", "blocks.0.mlp.down.weight",
        "blocks.1.attn.wq.weight", "blocks.1.mlp.down.weight",
        "txtfusion.projector.weight"]), [e["param"] for e in entries]
    assert all(e["kind"] == "lokr" and e["rank"] == 0 for e in entries)   # 直接档 = 全秩分解
    rep = read_krea2_lora_header(p)
    assert rep["pairs"] == 0 and rep["lokr_pairs"] == len(LOKR_TARGETS)
    assert rep["lokr_mapped"] == rep["lokr_pairs"], rep["unmapped"][:3]
    assert rep["lokr_forms"] == {"direct": len(LOKR_TARGETS)}
    assert rep["lokr_reject"] == [] and rep["prefix_ok"] is True
    pairs = krea2_lokr_pairs(list(read_header(p).keys()))
    assert pairs["blocks.0.attn.wq.weight"]["w1"] == "diffusion_model.blocks.0.attn.wq.lokr_w1"
    # pairs 的键是**归一尾巴**（repack 路径映射在 `_target_tail`，与 LoRA 的 pairs 同一分工）
    assert pairs["text_fusion.projector.weight"]["w2"] == "transformer.text_fusion.projector.lokr_w2"
    assert load_krea2_loras([{"path": str(p), "strength": 1.0}])[0]["param"].endswith("wq.weight")


def test_lokr_scale_ignores_alpha_for_direct_parts(tmp_path):
    """直接 w1/w2：源端 `calculate_weight` 的 dim 是 None → `.alpha` 不参与，scale = 1.0 × strength。"""
    p = _write_lokr(tmp_path / "dir.safetensors",
                    {"diffusion_model.blocks.0.attn.wq": (torch.randn(4, 4), torch.randn(4, 4))},
                    alpha=8)
    e = load_krea2_loras([{"path": str(p), "strength": 0.5}])[0]
    assert e["scale"] == pytest.approx(0.5) and e["scale_bypass"] == pytest.approx(0.5)
    assert read_krea2_lora_header(p)["lokr_alpha_keys"] == 1     # alpha 键如实报，不参与 scale

    # w1 分解档：dim = rank_a = 2 → 8/2 = 4（两条路同值）
    base = "diffusion_model.blocks.0.attn.wq"
    d1 = _write_lokr_parts(tmp_path / "d1.safetensors", base,
                           w1_a=torch.randn(4, 2), w1_b=torch.randn(2, 4),
                           w2=torch.randn(4, 4), alpha=8)
    e = load_krea2_loras([{"path": str(d1), "strength": 1.0}])[0]
    assert e["rank"] == 2 and e["scale"] == pytest.approx(4.0)
    assert e["scale_bypass"] == pytest.approx(4.0)

    # 双分解：源端两条路自己不一致 —— bake 的 dim 被 w2 分支覆盖 = rank_b，旁路优先 w1_b = rank_a
    d2 = _write_lokr_parts(tmp_path / "d2.safetensors", base,
                           w1_a=torch.randn(4, 2), w1_b=torch.randn(2, 4),      # rank_a = 2
                           w2_a=torch.randn(4, 3), w2_b=torch.randn(3, 4),      # rank_b = 3
                           alpha=12)
    e = load_krea2_loras([{"path": str(d2), "strength": 1.0}])[0]
    assert e["scale"] == pytest.approx(12 / 3)                            # bake 用 rank_b
    assert e["scale_bypass"] == pytest.approx(12 / 2)                     # 旁路用 rank_a
    assert read_krea2_lora_header(d2)["lokr_forms"] == {"decomposed": 1}
    assert load_krea2_loras([{"path": str(p), "strength": 0.0}]) == []    # strength 0 跳过


def test_lokr_bake_matches_kron_and_restores(tmp_path):
    """bake 侧逐式 = `W += scale · kron(w1,w2)`（源端 `lokr.py:325`）；release 逐位还原。"""
    p = _write_lokr(tmp_path / "lokr_bake.safetensors", LOKR_TARGETS)
    entries = load_krea2_loras([{"path": str(p), "strength": 0.5}], dtype=torch.bfloat16)
    m = _model()
    before = {n: p_.detach().clone() for n, p_ in m.named_parameters()}
    state = apply_krea2_loras(m, entries)
    assert state["stats"]["baked"] == len(entries) and state["stats"]["bypass"] == 0
    assert state["stats"]["forms"] == {"lokr": len(entries)}
    for e in entries:
        w = m.get_submodule(e["param"][: -len(".weight")]).weight
        expect = (before[e["param"]].float()
                  + e["scale"] * torch.kron(e["w1"].float(), e["w2"].float())
                  .reshape(w.shape)).to(w.dtype)
        assert torch.equal(w, expect), e["param"]
    release_krea2_loras(m, state)
    after = {n: p_.detach() for n, p_ in m.named_parameters()}
    assert all(torch.equal(after[n], before[n]) for n in before)



def test_lokr_bypass_math_matches_dense_kron(tmp_path):
    """旁路侧（分组 linear + 转置）逐位 = 稠密 `kron(w1,w2)`：直接档、w2 分解档、w1 分解档三档。"""
    lin = torch.nn.Linear(16, 16, bias=False).to(torch.float32)
    x = torch.randn(3, 5, 16, dtype=torch.float32)
    base = F.linear(x, lin.weight)
    w1, w2 = torch.randn(4, 4), torch.randn(4, 4)
    dense = F.linear(x, torch.kron(w1, w2)) * 0.75
    handle = attach_lokr_bypass(lin, {"w1": w1, "w2": w2, "scale_bypass": 0.75})
    assert torch.allclose(lin(x), base + dense, rtol=1e-5, atol=1e-6)
    handle[1].remove()

    # w2 分解档：先 `_b` 后 `_a`（源端 `h` 的 ha/hb 同序）
    w2_a, w2_b = torch.randn(4, 3), torch.randn(3, 4)
    dense = F.linear(x, torch.kron(w1, w2_a @ w2_b))
    handle = attach_lokr_bypass(lin, {"w1": w1, "w2_a": w2_a, "w2_b": w2_b, "scale_bypass": 1.0})
    assert torch.allclose(lin(x), base + dense, rtol=1e-5, atol=1e-6)
    handle[1].remove()

    # w1 分解档：小矩阵重建后走同一条分组
    w1_a, w1_b = torch.randn(4, 2), torch.randn(2, 4)
    dense = F.linear(x, torch.kron(w1_a @ w1_b, w2)) * 2.0
    handle = attach_lokr_bypass(lin, {"w1_a": w1_a, "w1_b": w1_b, "w2": w2, "scale_bypass": 2.0})
    assert torch.allclose(lin(x), base + dense, rtol=1e-5, atol=1e-6)
    handle[1].remove()
    assert torch.equal(lin(x), base)


def test_lokr_and_lora_coexist_on_one_weight(tmp_path):
    """同一条基座权重上 LoRA + LoKr 共存：bake 侧 ΔW 求和，旁路侧逐条挂钩（相加天然满足）。"""
    lora = _write_lora(tmp_path / "mix_l.safetensors",
                       {"diffusion_model.blocks.0.attn.wq": (torch.randn(4, HIDDEN),
                                                              torch.randn(HIDDEN, 4))})
    lokr = _write_lokr(tmp_path / "mix_k.safetensors",
                       {"diffusion_model.blocks.0.attn.wq": (torch.randn(4, 4), torch.randn(4, 4))})
    entries = load_krea2_loras([{"path": str(lora), "strength": 1.0},
                                {"path": str(lokr), "strength": 0.5}], dtype=torch.bfloat16)
    assert len(entries) == 2
    m = _model()
    before = m.blocks["0"].attn.wq.weight.detach().clone()
    state = apply_krea2_loras(m, entries)
    expect = (m.blocks["0"].attn.wq.weight.new_zeros(1).float()
              + entries[0]["scale"] * (entries[0]["B"].float() @ entries[0]["A"].float())
              + entries[1]["scale"] * torch.kron(entries[1]["w1"].float(),
                                                 entries[1]["w2"].float()).reshape(16, 16)
              ).to(m.blocks["0"].attn.wq.weight.dtype)
    expect = before + expect                                   # 与实现同序：ΔW 先落 W 域再相加
    assert torch.equal(m.blocks["0"].attn.wq.weight, expect)
    assert state["stats"]["forms"] == {"lora": 1, "lokr": 1}
    release_krea2_loras(m, state)
    assert torch.equal(m.blocks["0"].attn.wq.weight, before)
    assert krea2_lora_stats(entries)["forms"] == {"lora": 1, "lokr": 1}


def test_lokr_quantized_weight_goes_bypass(tmp_path):
    """基座 int8 convrot（QuantizedTensor，不能 bake）上的 LoKr 走前向旁路，release 卸干净。"""
    p = _write_lokr(tmp_path / "lokr_q.safetensors",
                    {"diffusion_model.blocks.0.attn.wq": (torch.randn(4, 4), torch.randn(4, 4)),
                     "diffusion_model.blocks.0.mlp.gate": (torch.randn(4, 4), torch.randn(8, 4))})
    entries = load_krea2_loras([{"path": str(p), "strength": 1.0}], dtype=torch.bfloat16)
    m = _model(quantize=True)
    qmod = m.blocks["0"].attn.wq
    state = apply_krea2_loras(m, entries)
    modes = {e["param"]: e["mode"] for e in state["stats"]["entries"]}
    assert modes["blocks.0.attn.wq.weight"] == "bypass"
    assert modes["blocks.0.mlp.gate.weight"] == "bypass"
    assert state["stats"]["bypass"] == 2 and state["stats"]["baked"] == 0
    assert len(qmod._forward_hooks) == 1
    release_krea2_loras(m, state)
    assert len(qmod._forward_hooks) == 0
    assert isinstance(qmod.weight, QuantizedTensor)


def test_lokr_form_and_shape_failures(tmp_path):
    """半发部件 / Tucker / factor / kron 形状越界 / 分解 rank 不符 —— 全部显式失败，不静默吞。"""
    half = tmp_path / "half.safetensors"          # 只有 w1 侧：kron 拼不出 ΔW
    save_file({"diffusion_model.blocks.0.attn.wq.lokr_w1": torch.randn(4, 4)}, str(half))
    with pytest.raises(EngineError) as exc:
        load_krea2_loras([{"path": str(half), "strength": 1.0}])
    assert exc.value.code == "lora_form_unsupported"
    rep = read_krea2_lora_header(half)
    assert rep["lokr_pairs"] == 0
    assert {u["reason"] for u in rep["unmapped"]} == {"lora_form_unsupported"}

    tucker = tmp_path / "tucker.safetensors"      # Tucker 是 conv 专用，Krea2 骨架全 Linear
    save_file({"diffusion_model.blocks.0.attn.wq.lokr_w1": torch.randn(4, 4),
               "diffusion_model.blocks.0.attn.wq.lokr_w2": torch.randn(4, 4),
               "diffusion_model.blocks.0.attn.wq.lokr_t2": torch.randn(2, 2)}, str(tucker))
    with pytest.raises(EngineError) as exc:
        load_krea2_loras([{"path": str(tucker), "strength": 1.0}])
    assert exc.value.code == "lora_form_unsupported"
    key = "diffusion_model.blocks.0.attn.wq.lokr_t2"
    assert lokr_rejected(list(read_header(tucker).keys())) == [key]
    assert read_krea2_lora_header(tucker)["lokr_reject"] == [key]

    factor = tmp_path / "factor.safetensors"      # 源端 `LoKrAdapter.load` 不读这个键
    save_file({"diffusion_model.blocks.0.attn.wq.lokr_w1": torch.randn(4, 4),
               "diffusion_model.blocks.0.attn.wq.lokr_w2": torch.randn(4, 4),
               "diffusion_model.blocks.0.attn.wq.lokr_factor": torch.tensor(1.0)}, str(factor))
    with pytest.raises(EngineError) as exc:
        load_krea2_loras([{"path": str(factor), "strength": 1.0}])
    assert exc.value.code == "lora_form_unsupported"

    bad_rank = _write_lokr_parts(tmp_path / "lokr_rank.safetensors",
                                 "diffusion_model.blocks.0.attn.wq",
                                 w1_a=torch.randn(4, 2), w1_b=torch.randn(3, 4),   # 2 != 3
                                 w2=torch.randn(4, 4))
    with pytest.raises(EngineError) as exc:
        load_krea2_loras([{"path": str(bad_rank), "strength": 1.0}])
    assert exc.value.code == "lora_rank_mismatch"

    bad_shape = _write_lokr(tmp_path / "lokr_shape.safetensors",
                            {"diffusion_model.blocks.0.attn.wq": (torch.randn(4, 4),
                                                                  torch.randn(4, 5))})
    with pytest.raises(EngineError) as exc:                 # kron = 16×20 != 16×16
        apply_krea2_loras(_model(), load_krea2_loras([{"path": str(bad_shape), "strength": 1.0}]))
    assert exc.value.code == "lora_shape_mismatch"

    off_table = _write_lokr(tmp_path / "lokr_off.safetensors",
                            {"diffusion_model.blocks.0.mod.lin": (torch.randn(4, 4),
                                                                  torch.randn(4, 4))})
    with pytest.raises(EngineError) as exc:                 # `mod.lin` 不在注入键表
        load_krea2_loras([{"path": str(off_table), "strength": 1.0}])
    assert exc.value.code == "lora_target_unsupported"


def test_real_lokr_lora_loads_and_maps_every_pair():
    """本机 girlslike 那 43 发真 LoKr：全键可映射、直接档、scale = strength（alpha 键不参与）。"""
    files = _lokr_files()
    if not files:
        pytest.skip(f"LoKr LoRA 不在本机：{LOKR_DIR}")
    p = files[0]
    rep = read_krea2_lora_header(p)
    assert rep["lokr_pairs"] > 0 and rep["lokr_mapped"] == rep["lokr_pairs"], rep["unmapped"][:3]
    assert rep["lokr_forms"] == {"direct": rep["lokr_pairs"]}, rep["lokr_forms"]
    assert rep["lokr_alpha_keys"] == rep["lokr_pairs"] and rep["lokr_reject"] == []
    assert rep["blocks"] == 28 and rep["block_range"] == [0, 27]
    entries = load_krea2_loras([{"path": str(p), "strength": 1.0}], dtype=torch.bfloat16)
    assert len(entries) == rep["lokr_pairs"]
    assert all(e["kind"] == "lokr" and e["rank"] == 0 for e in entries)
    assert all(e["scale"] == pytest.approx(1.0) and e["scale_bypass"] == pytest.approx(1.0)
               for e in entries)                              # 直接档：alpha 被源端口径忽略
    assert krea2_lora_stats(entries)["forms"] == {"lokr": len(entries)}


def test_real_lokr_pair_reconstructs_real_base_shape():
    """真档数值门（CPU、无 GPU）：真 LoKr 的 wq 对 (6144,6144) 基座，旁路 ≡ 稠密、bake ≡ kron。"""
    files = _lokr_files()
    if not files:
        pytest.skip(f"LoKr LoRA 不在本机：{LOKR_DIR}")
    sd = load_file(str(files[0]))
    base = "diffusion_model.blocks.0.attn.wq"
    w1, w2 = sd[f"{base}.lokr_w1"].float(), sd[f"{base}.lokr_w2"].float()
    del sd
    delta = torch.kron(w1, w2)
    assert tuple(delta.shape) == (6144, 6144), tuple(delta.shape)
    torch.manual_seed(3)
    lin = torch.nn.Linear(6144, 6144, bias=False).float()
    x = torch.randn(1, 6, 6144)
    before = lin.weight.detach().clone()
    entry = {"param": "blocks.0.attn.wq.weight", "kind": "lokr", "w1": w1, "w2": w2,
             "scale": 0.5, "scale_bypass": 0.5, "source": files[0].name, "rank": 0}
    handle = attach_lokr_bypass(lin, entry)
    assert torch.allclose(lin(x), F.linear(x, before) + 0.5 * F.linear(x, delta),
                          rtol=1e-4, atol=1e-5)
    handle[1].remove()
    m = torch.nn.Module()
    m.add_module("blocks", torch.nn.ModuleDict({"0": torch.nn.Module()}))
    m.blocks["0"].attn = torch.nn.Module()
    m.blocks["0"].attn.wq = lin
    state = apply_krea2_loras(m, [entry])
    assert state["stats"]["baked"] == 1 and state["stats"]["forms"] == {"lokr": 1}
    assert torch.allclose(lin.weight.detach(), before + 0.5 * delta, rtol=1e-4, atol=1e-5)
    release_krea2_loras(m, state)
    assert torch.equal(lin.weight.detach(), before)


def test_corpus_key_table_covers_every_signature_lora():
    """语料执法：本机每一发 krea2 签名 LoRA 的键表覆盖 = 全映射（LoRA 对与 LoKr 对都算）。

    这条是键表的回归门：写者命名越表 = 注入期才炸，header 侧必须先看住。
    """
    if not LORA_DIR.is_dir():
        pytest.skip(f"LoRA 目录不在本机：{LORA_DIR}")
    cache, checked, lokr_files, lokr_pairs = {}, 0, 0, 0
    for p in sorted(LORA_DIR.rglob("*.safetensors")):
        try:
            if lora_family(str(p), cache=cache) != "krea2":
                continue
            rep = read_krea2_lora_header(p)
        except EngineError:
            continue
        assert rep["mapped"] == rep["pairs"], (str(p), rep["unmapped"][:3])
        assert rep["lokr_mapped"] == rep["lokr_pairs"], (str(p), rep["unmapped"][:3])
        assert rep["lokr_reject"] == [], (str(p), rep["lokr_reject"][:3])
        if rep["pairs"] or rep["lokr_pairs"]:
            checked += 1
        if rep["lokr_pairs"]:
            lokr_files += 1
            lokr_pairs += rep["lokr_pairs"]
    assert checked >= 100, f"本机 krea2 签名 LoRA 覆盖数异常：{checked}"
    assert lokr_files >= 40 and lokr_pairs > 1000, (lokr_files, lokr_pairs)


def test_targets_table_matches_skeleton():
    """键表 = 骨架的权重键（块内 8 件 × 块数 + txtfusion 两块 × 8 + 非块 Linear）。"""
    t = krea2_lora_targets(2, 2)
    assert "blocks.1.attn.gate.weight" in t and "blocks.1.mlp.down.weight" in t
    assert "txtfusion.refiner_blocks.0.attn.wo.weight" in t
    assert len([k for k in t if k.startswith("blocks.")]) == 2 * len(KREA2_BLOCK_TAILS)
    assert set(KREA2_WHOLE_TARGETS) <= {k[: -len(".weight")] for k in t}
    assert lora_tail_ok("blocks.0.attn.wq.weight") is True
    assert lora_tail_ok("transformer_blocks.0.attn.to_gate.weight") is True
    assert lora_tail_ok("blocks.0.mod.lin.weight") is False


def test_lora_signature_stays_family_exclusive():
    """签名只管判族：2.1 / H3 的键形不判 Krea2（族间互斥由负标记执法，识别 ≠ 注入）。"""
    assert lora_signature(["diffusion_model.blocks.0.attn.wq.lora_A.weight",
                           "diffusion_model.blocks.0.attn.wq.lora_B.weight"]) is True
    assert lora_signature(["diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_A.weight",
                           "diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_B.weight"]) \
        is False
    assert lora_signature(["diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight",
                           "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight"]) is False


def test_krea2_declares_lora_hook():
    """能力位：krea2 的 lora 打开，家族给出 apply/release 钩子（弹窗的 LoRA 块由这条决定）。"""
    assert KREA2.capabilities.lora
    assert callable(KREA2.apply_loras) and callable(KREA2.release_loras)
    v = validate(GenerateRequest(prompt="p", family="krea2", width=1024, height=576,
                                 lora=[{"path": "x.safetensors", "strength": 0.5}]), KREA2)
    assert v["lora"] == [{"path": "x.safetensors", "strength": 0.5}]
    # 关掉能力位的副本 = 显式失败（能力位关着就不摆控件、摆了引擎也拒）
    no_lora = replace(KREA2, capabilities=replace(KREA2.capabilities, lora=False))
    with pytest.raises(EngineError) as exc:
        validate(GenerateRequest(prompt="p", family="krea2", width=1024, height=576,
                                 lora=[{"path": "x.safetensors", "strength": 1.0}]), no_lora)
    assert exc.value.code == "capability_unsupported"


def test_apply_loras_hook_empty_request_is_noop():
    """`lora=[]` 走家族钩子 = 空注入（不载文件、不挂钩），metrics 给空表。"""
    class _Req:
        lora = []

    state = KREA2.apply_loras({"dit": _model()}, _Req(), "cpu", torch.bfloat16)
    assert state["stats"]["targets"] == 0 and state["hooks"] == [] and state["restores"] == []
    assert KREA2.release_loras({"dit": _model()}, state, "cpu", torch.bfloat16) == {
        "hooks": 0, "restores": 0}




