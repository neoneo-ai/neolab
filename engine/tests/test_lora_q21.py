"""Qwen21 LoRA 注入单测（M9）：键映射、alpha 口径、gate_up 融合拆分、bake/bypass 两条路径、还原。

无 GPU、无大权重：小模型 + 合成 LoRA 判数学；真实 LoRA 只读 header 判键表覆盖。
口径基准 = 源端 `comfy/weight_adapter/lora.py`（`calculate_weight` 的 bake 式与 `h` 的旁路式）。
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import neolab.families  # noqa: E402  import 即注册
from neolab.families.base import EngineError
from neolab.families.qwen21 import QWEN21
from neolab.core import registry  # noqa: E402
from neolab.core.image_prep import outpaint_canvas, pad_for_outpaint, scale_to_total_pixels
from neolab.core.schema import GenerateRequest, validate
from neolab.parts.q21.lora import (  # noqa: E402
    GATE_UP_TARGETS, Q21_LORA_TARGETS, apply_q21_loras, load_q21_loras, lora_signature,
    lora_tail_ok, q21_lora_stats, q21_lora_targets, read_q21_lora_header, release_q21_loras,
    attach_bypass, lora_pairs)
from neolab.quant.header import read_header
from comfy_kitchen import quantize_int8_rowwise
from comfy_kitchen.tensor.base import QuantizedTensor

# 重件：整件在真件权重上做（真 LoRA 展开 + gate_up 融合拆分 + bake/旁路还原），是常驻大模型
# 时的卡死源 —— 显存/内存余量不足时由 `tests/conftest.py` 的 RAM window 闸摘出默认队列。
pytestmark = [pytest.mark.heavy]

LORA_DIR = registry.MODEL_ROOT / "loras" / "QwenImage2.1"          # 模型根派生
REAL_LORAS = ("qwen-image-2.1-outpaint-v2.safetensors",
              "Qwen21-换头bfs_head_v1.1_qwen_2.1.safetensors",
              "Qwen21-换身bfs_body_swap_v1.0_qwen_2.1.safetensors")
# 双流（1.x 系）LoRA：键形同为 `transformer_blocks`，只靠前缀判家族会假阳性
DUAL_LORA_DIR = registry.MODEL_ROOT / "loras" / "QwenImage2511"
DUAL_LORA = "2511-AnyPose-base-000006250.safetensors"
HIDDEN, FFN, LAYERS = 16, 32, 2


class _Block(torch.nn.Module):
    """2.1 DiT 一块的键表形状（attn 四件 + gate_layer/proj + 融合 gate_up 对照件）。"""

    def __init__(self):
        super().__init__()
        self.attn = torch.nn.ModuleDict({
            "to_q": torch.nn.Linear(HIDDEN, HIDDEN, bias=False),
            "to_k": torch.nn.Linear(HIDDEN, HIDDEN, bias=False),
            "to_v": torch.nn.Linear(HIDDEN, HIDDEN, bias=False),
            "to_out": torch.nn.ModuleDict({"0": torch.nn.Linear(HIDDEN, HIDDEN, bias=False)})})
        self.img_mlp = torch.nn.ModuleDict({
            "gate_layer": torch.nn.Linear(HIDDEN, FFN, bias=False),
            "proj": torch.nn.Linear(HIDDEN, FFN, bias=False)})


def _model(layers=LAYERS, quantize=False):
    torch.manual_seed(7)
    m = torch.nn.Module()
    blocks = torch.nn.ModuleDict({str(i): _Block() for i in range(layers)})
    m.add_module("transformer_blocks", blocks)
    if quantize:   # 基座是 int8 的 QuantizedTensor（与 load_q21_dit 直挂同型）
        from neolab.quant.mount import qt_from

        for blk in blocks.values():
            for lin in (blk.attn["to_q"], blk.attn["to_out"]["0"], blk.img_mlp["gate_layer"]):
                w = lin.weight.detach()
                qdata, scale = quantize_int8_rowwise(w.float())
                del lin._parameters["weight"]
                lin.weight = qt_from(qdata, scale, torch.bfloat16, convrot=False)
    return m


def _write_lora(path, entries, alpha=None, dtype=torch.bfloat16):
    """{基模权重键: (A, B)} -> `diffusion_model.<tail>.lora_{A,B}.weight`（本机 LoRA 的档）。"""
    tensors = {}
    for param, (a, b) in entries.items():
        base = f"diffusion_model.{param[: -len('.weight')]}"
        tensors[f"{base}.lora_A.weight"] = a.to(dtype)
        tensors[f"{base}.lora_B.weight"] = b.to(dtype)
        if alpha is not None:
            tensors[f"{base}.weight.alpha"] = torch.tensor(float(alpha))
    save_file(tensors, str(path))
    return path


def _entries(rank=4, fused=True):
    """合成注入表源：attn.to_q + 融合 gate_up（B 行数 = 2*FFN）。"""
    e = {"transformer_blocks.0.attn.to_q.weight":
         (torch.randn(rank, HIDDEN), torch.randn(HIDDEN, rank))}
    if fused:
        e["transformer_blocks.0.img_mlp.gate_up.weight"] = (
            torch.randn(rank, HIDDEN), torch.randn(2 * FFN, rank))
    return e



def test_key_mapping_prefix_alpha_and_variants(tmp_path):
    """前缀剥离、alpha 键（`<base>.weight.alpha`）、qwen 默认档与原生 up/down 档都认。"""
    p = _write_lora(tmp_path / "a.safetensors", _entries(fused=False), alpha=8)
    keys = list(load_file(str(p)).keys())
    pairs = lora_pairs(keys)
    assert list(pairs) == ["transformer_blocks.0.attn.to_q.weight"]
    a_key, b_key, alpha_key = pairs["transformer_blocks.0.attn.to_q.weight"]
    assert a_key == "diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight"
    assert alpha_key == "diffusion_model.transformer_blocks.0.attn.to_q.weight.alpha"

    sd = {"transformer_blocks.0.attn.to_k.lora_B.default.weight": torch.zeros(4, 8),
          "transformer_blocks.0.attn.to_k.lora_A.default.weight": torch.zeros(4, 8),
          "transformer_blocks.1.img_mlp.out.lora_up.weight": torch.zeros(4, 8),
          "transformer_blocks.1.img_mlp.out.lora_down.weight": torch.zeros(8, 4)}
    got = lora_pairs(list(sd))
    assert set(got) == {"transformer_blocks.0.attn.to_k.weight",
                        "transformer_blocks.1.img_mlp.out.weight"}, got


def test_alpha_and_strength_scale(tmp_path):
    """scale = (alpha/rank 或 1.0) × strength —— 无 alpha 键恒 1.0（源端 calculate_weight:248）。"""
    e = _entries(rank=4, fused=False)
    no_alpha = _write_lora(tmp_path / "no_alpha.safetensors", e)
    with_alpha = _write_lora(tmp_path / "alpha.safetensors", e, alpha=8)   # 8/4 = 2.0
    s0 = load_q21_loras([{"path": str(no_alpha), "strength": 0.5}])
    s1 = load_q21_loras([{"path": str(with_alpha), "strength": 0.5}])
    assert s0[0]["scale"] == pytest.approx(0.5)
    assert s1[0]["scale"] == pytest.approx(1.0)
    assert s0[0]["rank"] == 4 and s0[0]["fused"] == ""
    # strength 0 = 不注入（源端 strength 0 跳过）
    assert load_q21_loras([{"path": str(no_alpha), "strength": 0.0}]) == []


def test_gate_up_fused_split_matches_fused_delta(tmp_path):
    """融合 gate_up 的 B 按行对半拆给 gate_layer/proj：两半 ΔW 拼起来 = 融合 ΔW。"""
    p = _write_lora(tmp_path / "fused.safetensors", _entries(fused=True))
    entries = load_q21_loras([{"path": str(p), "strength": 1.0}])
    params = sorted(x["param"] for x in entries)
    assert params == ["transformer_blocks.0.attn.to_q.weight",
                      "transformer_blocks.0.img_mlp.gate_layer.weight",
                      "transformer_blocks.0.img_mlp.proj.weight"]
    fused = [x for x in entries if x["fused"]]
    assert len(fused) == 2 and all(x["fused"] == "img_mlp.gate_up" for x in fused)
    gate = next(x for x in entries if x["param"].endswith("gate_layer.weight"))
    proj = next(x for x in entries if x["param"].endswith("proj.weight"))
    assert torch.equal(gate["A"], proj["A"])                      # A 共用
    delta_full = torch.cat([gate["B"], proj["B"]], dim=0).float() @ gate["A"].float()
    assert torch.equal(gate["B"].float() @ gate["A"].float(), delta_full[:FFN])
    assert torch.equal(proj["B"].float() @ gate["A"].float(), delta_full[FFN:])


def test_lora_entry_field_validation():
    """核心侧只校验条目形状（未知字段/空 path/强度窗口），注入数学在家族件里。"""
    from neolab.core.schema import lora_entries

    assert lora_entries([{"path": "a.safetensors"}]) == [{"path": "a.safetensors", "strength": 1.0}]
    for item, code in (({"path": "a.safetensors", "mode": 1}, "lora_field_unknown"),
                       ({"path": "", "strength": 1}, "lora_not_found"),
                       ({"path": "a", "strength": 9.0}, "lora_strength_invalid"),
                       ("a", "lora_entry_invalid")):
        with pytest.raises(EngineError) as exc:
            lora_entries([item])
        assert exc.value.code == code



@pytest.mark.parametrize("item,code", [
    ({"path": "", "strength": 1.0}, "lora_not_found"),
    ({"path": "F:/models/loras/QwenImage2.1/__nope__.safetensors", "strength": 1.0},
     "lora_not_found"),
    ({"path": "x.safetensors", "strength": 3.0}, "lora_strength_invalid"),
    ("x.safetensors", "lora_entry_invalid"),
])
def test_lora_load_failures(item, code):
    with pytest.raises(EngineError) as exc:
        load_q21_loras([item])
    assert exc.value.code == code


def test_unmappable_and_shape_failures(tmp_path):
    """没有可映射键 / 目标越表 / rank 不符 / 与基座形状不符 —— 全部显式失败。"""
    plain = tmp_path / "plain.safetensors"          # 没有 lora_A/B 对 = 无键可映射
    save_file({"transformer_blocks.0.attn.to_q.weight": torch.zeros(HIDDEN, HIDDEN)}, str(plain))
    with pytest.raises(EngineError) as exc:
        load_q21_loras([{"path": str(plain), "strength": 1.0}])
    assert exc.value.code == "lora_key_unmapped"

    junk = tmp_path / "junk.safetensors"            # 成对但目标不在 2.1 DiT 键表
    save_file({"model.layers.0.self_attn.lora_A.weight": torch.zeros(4, 8),
               "model.layers.0.self_attn.lora_B.weight": torch.zeros(8, 4)}, str(junk))
    with pytest.raises(EngineError) as exc:
        load_q21_loras([{"path": str(junk), "strength": 1.0}])
    assert exc.value.code == "lora_target_unsupported"
    rep = read_q21_lora_header(junk)
    assert rep["pairs"] == 1 and rep["mapped"] == 0 and not rep["prefix_ok"]

    bad_rank = tmp_path / "bad_rank.safetensors"
    _write_lora(bad_rank, {"transformer_blocks.0.attn.to_q.weight":
                           (torch.randn(4, HIDDEN), torch.randn(HIDDEN, 8))})
    with pytest.raises(EngineError) as exc:
        load_q21_loras([{"path": str(bad_rank), "strength": 1.0}])
    assert exc.value.code == "lora_rank_mismatch"

    bad_target = tmp_path / "bad_target.safetensors"
    _write_lora(bad_target, {"transformer_blocks.0.attn.norm_q.weight":
                             (torch.randn(4, HIDDEN), torch.randn(HIDDEN, 4))})
    with pytest.raises(EngineError) as exc:
        load_q21_loras([{"path": str(bad_target), "strength": 1.0}])
    assert exc.value.code == "lora_target_unsupported"

    # 块号越界（基模只有 LAYERS 块）：对不到 module = unmapped 记录，不抛异常
    p = _write_lora(tmp_path / "oob.safetensors",
                    {f"transformer_blocks.{LAYERS + 5}.attn.to_q.weight":
                     (torch.randn(4, HIDDEN), torch.randn(HIDDEN, 4))})
    state = apply_q21_loras(_model(), load_q21_loras([{"path": str(p), "strength": 1.0}]))
    assert state["stats"]["targets"] == 0 and len(state["stats"]["unmapped"]) == 1

    # 形状不符：B 行数与基座权重行数不等
    p = _write_lora(tmp_path / "shape.safetensors",
                    {"transformer_blocks.0.attn.to_q.weight":
                     (torch.randn(4, HIDDEN), torch.randn(HIDDEN + 8, 4))})
    with pytest.raises(EngineError) as exc:
        apply_q21_loras(_model(), load_q21_loras([{"path": str(p), "strength": 1.0}]))
    assert exc.value.code == "lora_shape_mismatch"


def test_bake_matches_source_formula_and_restores(tmp_path):
    """普通权重走 bake：`W += (scale · B@A).to(W.dtype)`（源端 calculate_weight:268-283）；
    release 逐位还原（会话复用不残留）。"""
    p = _write_lora(tmp_path / "bake.safetensors", _entries())
    entries = load_q21_loras([{"path": str(p), "strength": 0.5}], dtype=torch.bfloat16)
    m = _model()
    before = {n: p_.detach().clone() for n, p_ in m.named_parameters()}
    state = apply_q21_loras(m, entries)
    assert state["stats"]["baked"] == len(entries) and state["stats"]["bypass"] == 0
    for e in entries:
        w = m.get_submodule(e["param"][: -len(".weight")]).weight
        expect = (before[e["param"]].float()
                  + e["scale"] * (e["B"].float() @ e["A"].float())).to(w.dtype)
        assert torch.equal(w, expect), e["param"]
    release_q21_loras(m, state)
    after = {n: p_.detach() for n, p_ in m.named_parameters()}
    assert all(torch.equal(after[n], before[n]) for n in before)
    assert q21_lora_stats(entries)["entries"] == len(entries)


def test_quantized_weight_goes_bypass_not_bake(tmp_path):
    """量化权重（QuantizedTensor）不能 bake：走前向旁路挂钩，release 卸干净。

    同一批注入里量化件走 bypass、普通件走 bake —— 两条路径按权重实际形态分流。
    """
    p = _write_lora(tmp_path / "q.safetensors", _entries())
    entries = load_q21_loras([{"path": str(p), "strength": 1.0}], dtype=torch.bfloat16)
    m = _model(quantize=True)
    qmod = m.transformer_blocks["0"].attn["to_q"]
    pmod = m.transformer_blocks["0"].img_mlp["proj"]
    assert isinstance(qmod.weight, QuantizedTensor)
    state = apply_q21_loras(m, entries)
    modes = {e["param"]: e["mode"] for e in state["stats"]["entries"]}
    assert modes["transformer_blocks.0.attn.to_q.weight"] == "bypass"
    assert modes["transformer_blocks.0.img_mlp.gate_layer.weight"] == "bypass"
    assert modes["transformer_blocks.0.img_mlp.proj.weight"] == "bake"
    assert state["stats"]["bypass"] == 2 and state["stats"]["baked"] == 1
    assert len(qmod._forward_hooks) == 1
    release_q21_loras(m, state)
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


@pytest.mark.parametrize("name,expect", [
    ("qwen-image-2.1-outpaint-v2.safetensors", {"pairs": 192, "rank": 32, "fused": 32, "blocks": 32}),
    ("Qwen21-换头bfs_head_v1.1_qwen_2.1.safetensors", {"pairs": 176, "rank": 64, "fused": 16, "blocks": 32}),
    ("Qwen21-换身bfs_body_swap_v1.0_qwen_2.1.safetensors", {"pairs": 136, "rank": 64, "fused": 16, "blocks": 24}),
])
def test_real_lora_headers_map_every_key(name, expect):
    """本机三条 Q21 LoRA 的 header 判据：全键可映射、rank 单一、无 alpha 键（scale 恒 1.0）。

    覆盖不是满 32 块（换身只 24 块、gate_up 只 16 块）—— 注入按文件实际覆盖走，不假设满覆盖。
    """
    path = LORA_DIR / name
    if not path.is_file():
        pytest.skip(f"LoRA 不在本机：{path}")
    rep = read_q21_lora_header(path)
    assert rep["prefix_ok"]
    assert rep["pairs"] == expect["pairs"] and rep["mapped"] == rep["pairs"], rep["unmapped"][:3]
    assert rep["alpha_keys"] == 0                       # 无 alpha 键 -> scale 恒 1.0
    assert rep["ranks"] == {str(expect["rank"]): expect["pairs"]}
    assert rep["fused_gate_up"] == expect["fused"]
    assert rep["blocks"] == expect["blocks"] and rep["block_range"][1] == 31
    # gate_up 融合 = 一条对拆成 gate_layer/proj 两条注入条目
    entries = load_q21_loras([{"path": str(path), "strength": 1.0}])
    assert len(entries) == rep["pairs"] + rep["fused_gate_up"]
    assert q21_lora_stats(entries)["entries"] == len(entries)
    assert all(e["rank"] == expect["rank"] for e in entries)


def test_real_dual_stream_lora_header_is_not_fully_mapped():
    """双流（1.x 系）LoRA 的 header 判据：`mapped < pairs`，越表尾巴记进 unmapped。

    回归的假阳性：旧口径只看前缀与块号，本机这发报 mapped == pairs（840/840），
    于是"header 全键可映射"被当成 2.1 兼容 —— 注入期才在 `_expand` 炸。
    """
    path = DUAL_LORA_DIR / DUAL_LORA
    if not path.is_file():
        pytest.skip(f"LoRA 不在本机：{path}")
    rep = read_q21_lora_header(path)
    assert rep["pairs"] > 0
    assert rep["mapped"] < rep["pairs"], rep
    assert {u["reason"] for u in rep["unmapped"]} == {"lora_target_unsupported"}
    assert lora_signature(list(read_header(path).keys())) is False


def test_lora_signature_rejects_dual_stream_keys(tmp_path):
    """合成双流键：`attn.add_*` / `to_add_out` / `img_mlp.net.0.proj` 都是负标记，签名 False。"""
    p = _write_lora(tmp_path / "dual.safetensors", {
        "transformer_blocks.0.attn.to_q.weight": (torch.randn(4, HIDDEN),
                                                  torch.randn(HIDDEN, 4)),
        "transformer_blocks.0.attn.add_k_proj.weight": (torch.randn(4, HIDDEN),
                                                        torch.randn(HIDDEN, 4)),
        "transformer_blocks.0.attn.to_add_out.weight": (torch.randn(4, HIDDEN),
                                                        torch.randn(HIDDEN, 4)),
        "transformer_blocks.0.img_mlp.net.0.proj.weight": (torch.randn(4, HIDDEN),
                                                           torch.randn(FFN, 4))})
    keys = list(load_file(str(p)).keys())
    assert lora_signature(keys) is False
    assert lora_tail_ok("transformer_blocks.0.attn.add_k_proj.weight") is False
    assert lora_tail_ok("transformer_blocks.0.img_mlp.net.0.proj.weight") is False


def test_lora_signature_accepts_q21_mlp_forms(tmp_path):
    """2.1 的正标记 = MLP 命名：融合 `img_mlp.gate_up` 与拆开 `gate_layer`/`proj` 都算 2.1。

    只看 attn 尾巴不够：Krea2 的 repack 也有 `transformer_blocks.N.attn.to_q`（本机实测）。
    拆开形的注入是另一件事（`Q21_LORA_TARGETS` 只认融合形，拆开形在注入期显式失败），
    签名只回答"这发是哪族的"。
    """
    fused = list(load_file(str(_write_lora(tmp_path / "fused.safetensors",
                                           _entries(fused=True)))).keys())
    assert lora_signature(fused) is True
    p = _write_lora(tmp_path / "split.safetensors", {
        "transformer_blocks.0.attn.to_q.weight": (torch.randn(4, HIDDEN), torch.randn(HIDDEN, 4)),
        "transformer_blocks.0.img_mlp.gate_layer.weight": (torch.randn(4, HIDDEN),
                                                           torch.randn(FFN, 4)),
        "transformer_blocks.0.img_mlp.proj.weight": (torch.randn(4, HIDDEN),
                                                      torch.randn(FFN, 4))})
    split = list(load_file(str(p)).keys())
    assert lora_signature(split) is True
    # 前缀三种写者同判（`model.diffusion_model.` 与裸键）
    assert lora_signature([k.replace("diffusion_model.", "model.diffusion_model.")
                           for k in fused]) is True
    assert lora_signature([k.replace("diffusion_model.", "") for k in fused]) is True
    # 没有 MLP 命名 = 不判 2.1（Krea2 的 repack 也长这样，交给各自的签名互斥）
    attn_only = list(load_file(str(_write_lora(tmp_path / "attn.safetensors", {
        "transformer_blocks.0.attn.to_q.weight": (torch.randn(4, HIDDEN),
                                                  torch.randn(HIDDEN, 4))}))).keys())
    assert lora_signature(attn_only) is False
    assert lora_tail_ok("transformer_blocks.0.attn.to_q.weight") is True
    assert lora_tail_ok("img_in.weight") is False


def test_qwen21_declares_lora_hook():
    """能力位：qwen21 的 lora 打开，家族给出 apply/release 钩子。

    引擎不感知出图模式：请求契约里没有 mode 字段，扩图/换头/换身是调用方用
    `lora` + `refs` + `prompt` + 画布尺寸组合出来的，不是引擎枚举的标签。
    """
    assert QWEN21.capabilities.lora
    assert callable(QWEN21.apply_loras) and callable(QWEN21.release_loras)
    assert QWEN21.capabilities.to_dict()["lora"] is True
    assert "mode" not in GenerateRequest(prompt="p", family="qwen21").to_dict()
    from dataclasses import replace

    from neolab.families.krea2 import KREA2

    # 未验收 LoRA 的家族 = 显式失败，绝不静默丢 LoRA（krea2 已验收注入，用关掉能力位的副本执法）
    no_lora = replace(KREA2, capabilities=replace(KREA2.capabilities, lora=False))
    with pytest.raises(EngineError) as exc:
        validate(GenerateRequest(prompt="p", family="krea2",
                                 lora=[{"path": "x.safetensors", "strength": 1.0}],
                                 width=1024, height=576), no_lora)
    assert exc.value.code == "capability_unsupported"
    # LoRA 不绑参考图：风格 LoRA + 纯 T2I 是合法组合（模式闸门会误杀它）
    v = validate(GenerateRequest(prompt="p", family="qwen21", width=1024, height=576,
                                 lora=[{"path": "x.safetensors", "strength": 0.5}]), QWEN21)
    assert v["lora"] == [{"path": "x.safetensors", "strength": 0.5}] and not v["req"].refs


def test_outpaint_pad_and_scale_match_source_nodes(tmp_path):
    """补白填 0.5 中灰（源端 nodes.py:2036）；缩放按 megapixels*1024²、边长落 32 倍数。"""
    from PIL import Image

    src = tmp_path / "src.png"
    Image.new("RGB", (800, 600), (10, 20, 30)).save(src)

    padded = pad_for_outpaint(Image.open(src).convert("RGB"), 64, 32, 128, 0)
    assert padded.size == (800 + 64 + 128, 600 + 32)
    assert padded.getpixel((0, 0)) == (128, 128, 128)          # 补白区 = 中灰
    assert padded.getpixel((64 + 10, 32 + 10)) == (10, 20, 30)  # 原图区不动

    s = scale_to_total_pixels(Image.open(src).convert("RGB"), 1.0)
    assert s.size == (1184, 896)                               # round(x*sqrt(1024²/480000)/32)*32
    assert s.size[0] % 32 == 0 and s.size[1] % 32 == 0

    out = outpaint_canvas(src, pads=(64, 32, 128, 0), target_mp=1.0, ref_mp=0.5)
    assert out["width"] % 32 == 0 and out["height"] % 32 == 0
    assert out["pads"] == [64, 32, 128, 0] and out["src_size"] == [800, 600]
    assert out["image"].size == (out["width"], out["height"])
