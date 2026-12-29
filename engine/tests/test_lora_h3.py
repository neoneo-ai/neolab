"""LoRA 注入单测：低秩分支数学、qkv 块对角拆分、alpha/scale 生效、bake 合并。"""

import copy
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.parts.h3.keymap import swiglu_fused  # noqa: E402
from neolab.parts.h3.lora import (  # noqa: E402
    attach_branch,
    collect_entries,
    is_block_diag,
    split_qkv_lora,
    bake_lora,
    map_keys,
)

INNER, IN, MLP = 6, 16, 12  # 合成维度：q/k/v 各 INNER，hidden IN，SwiGLU 中间 MLP


def _fake_model():
    """按 diffusers MiniMaxH3 命名搭一个单层小模型（to_q/k/v、to_out.0、ff.net.0.proj、ff.net.2）。"""
    attn = torch.nn.Module()
    for name in ("to_q", "to_k", "to_v"):
        setattr(attn, name, torch.nn.Linear(IN, INNER).to(torch.bfloat16))
    attn.to_out = torch.nn.ModuleList([torch.nn.Linear(INNER, IN).to(torch.bfloat16)])
    swiglu = torch.nn.Module()
    swiglu.proj = torch.nn.Linear(IN, 2 * MLP, bias=False).to(torch.bfloat16)
    ff = torch.nn.Module()
    ff.net = torch.nn.ModuleList([swiglu, torch.nn.Identity(),
                                  torch.nn.Linear(MLP, IN).to(torch.bfloat16)])
    block = torch.nn.Module()
    block.attn, block.ff = attn, ff
    model = torch.nn.Module()
    model.transformer_blocks = torch.nn.ModuleList([block])
    return model


def _write_lora(path, entries):
    """entries: {base_key: (A, B)} → safetensors（带 diffusion_model. 前缀，alpha=A 行数）。"""
    tensors = {}
    for base_key, (a, b) in entries.items():
        tensors[f"diffusion_model.{base_key}.lora_A.weight"] = a.to(torch.bfloat16)
        tensors[f"diffusion_model.{base_key}.lora_B.weight"] = b.to(torch.bfloat16)
        tensors[f"diffusion_model.{base_key}.alpha"] = torch.tensor(float(a.shape[0]))
    save_file(tensors, str(path))


def _merged_weight(base, a, b, eff):
    return (base.float() + eff * (b.to(torch.float32) @ a.to(torch.float32))).to(torch.bfloat16)


def test_bake_matches_branch(tmp_path):
    torch.manual_seed(0)
    a_out, b_out = torch.randn(4, INNER), torch.randn(IN, 4)
    a_fc1, b_fc1 = torch.randn(4, IN), torch.randn(2 * MLP, 4)
    entries = {"blocks.0.attn.out_proj": (a_out, b_out), "blocks.0.mlp.fc1": (a_fc1, b_fc1)}
    path = tmp_path / "lora.safetensors"
    _write_lora(path, entries)

    model = _fake_model()
    branch_model = copy.deepcopy(model)
    out0 = model.transformer_blocks[0].attn.to_out[0]
    fc1 = model.transformer_blocks[0].ff.net[0].proj
    base_out, base_fc1 = out0.weight.clone(), fc1.weight.clone()
    x_out = torch.randn(3, INNER, dtype=torch.bfloat16)

    attach_branch(branch_model.transformer_blocks[0].attn.to_out[0], a_out, b_out, None, 1.0, device="cpu")
    branch_out = branch_model.transformer_blocks[0].attn.to_out[0](x_out)

    baked, replaced, unmapped = bake_lora(model, path, scale=1.0)
    assert baked == 2 and replaced == 0 and unmapped == []
    # 合并后的前向等于挂分支时的前向（bf16 matmul 舍入为容差）
    assert torch.allclose(out0(x_out), branch_out, atol=2e-2, rtol=1e-2)
    # 合并权重就是 W + eff·B@A（B/A 按文件里的 bf16 值算），fc1 的 B 随基座一起半区交换
    a16, b16 = a_out.to(torch.bfloat16), b_out.to(torch.bfloat16)
    af16, bf16 = a_fc1.to(torch.bfloat16), b_fc1.to(torch.bfloat16)
    assert torch.equal(out0.weight, _merged_weight(base_out, a16, b16, 1.0))
    assert torch.equal(fc1.weight, _merged_weight(base_fc1, af16, swiglu_fused(bf16), 1.0))
    assert isinstance(fc1.weight, torch.nn.Parameter)


def test_bake_qkv_split_and_scale(tmp_path):
    torch.manual_seed(0)
    r = 3
    a = torch.randn(3 * r, IN)
    b = torch.zeros(3 * INNER, 3 * r)
    for i in range(3):
        b[i * INNER:(i + 1) * INNER, i * r:(i + 1) * r] = torch.randn(INNER, r)
    path = tmp_path / "qkv.safetensors"
    _write_lora(path, {"blocks.0.attn.qkv_proj": (a, b)})

    model = _fake_model()
    bases = [getattr(model.transformer_blocks[0].attn, n).weight.clone()
             for n in ("to_q", "to_k", "to_v")]
    baked, _, unmapped = bake_lora(model, path, scale=2.0)
    assert baked == 3 and unmapped == []
    for i, name in enumerate(("to_q", "to_k", "to_v")):
        module = getattr(model.transformer_blocks[0].attn, name)
        a16, b16 = a.to(torch.bfloat16), b.to(torch.bfloat16)
        expect = _merged_weight(bases[i], a16[i * r:(i + 1) * r],
                                b16[i * INNER:(i + 1) * INNER, i * r:(i + 1) * r], 2.0)
        assert torch.equal(module.weight, expect), name


def test_bake_missing_block_unmapped(tmp_path):
    """LoRA 来自块数更少的剪枝基模：越界的块号要报未映射，不能抛异常。"""
    path = tmp_path / "bad.safetensors"
    _write_lora(path, {"blocks.1.attn.out_proj": (torch.randn(4, INNER), torch.randn(IN, 4))})
    model = _fake_model()
    baked, replaced, unmapped = bake_lora(model, path)
    assert baked == 0 and replaced == 0
    assert any("missing" in u for u in unmapped), unmapped


def test_real_vbvr_key_coverage():
    """运镜 LoRA（attn-only, r=8）：104 个 qkv/out 条目，没有整权重覆盖。"""
    from neolab.core import registry
    vbvr = registry.MODEL_ROOT / "loras" / "MMH3" / "VBVR_H3_attn_only.safetensors"
    if not vbvr.exists():
        return
    entries, overrides = collect_entries(vbvr)
    assert len(entries) == 104 and overrides == []
    qkv = [k for k in entries if k.endswith("qkv_proj")]
    out = [k for k in entries if k.endswith("out_proj")]
    assert len(qkv) == 52 and len(out) == 52
    assert all(tuple(v["a"].shape) == (8, 5376) for v in (entries[k] for k in qkv))
    assert all(tuple(v["b"].shape) == (21504, 8) for v in (entries[k] for k in qkv))
    assert all(tuple(v["a"].shape) == (8, 7168) for v in (entries[k] for k in out))
    targets = [t for _, t in map_keys([k + ".weight" for k in qkv])]
    assert len(targets) == 156 and all(t is not None for t in targets)


def test_branch_math():
    torch.manual_seed(0)
    lin = torch.nn.Linear(16, 8).to(torch.bfloat16)
    a = torch.randn(4, 16)
    b = torch.randn(8, 4)
    alpha, scale = 4.0, 0.5
    attach_branch(lin, a, b, alpha, scale, device="cpu")
    x = torch.randn(3, 16, dtype=torch.bfloat16)
    got = lin(x)
    base = torch.nn.functional.linear(x, lin.weight.to(torch.bfloat16), lin.bias.to(torch.bfloat16))
    ref = base + (scale * alpha / 4) * ((x @ a.t().to(torch.bfloat16)) @ b.t().to(torch.bfloat16))
    assert torch.allclose(got, ref, atol=2e-3, rtol=1e-2), (got - ref).abs().max()


def test_qkv_block_diag_split():
    inner, r = 6, 2
    a = torch.randn(3 * r, 16)
    b = torch.zeros(3 * inner, 3 * r)
    for i in range(3):
        b[i * inner:(i + 1) * inner, i * r:(i + 1) * r] = torch.randn(inner, r)
    assert is_block_diag(a, b)
    parts = split_qkv_lora(a, b)
    assert len(parts) == 3
    for i, (ai, bi) in enumerate(parts):
        assert ai.shape == (r, 16) and bi.shape == (inner, r)
        assert torch.equal(ai, a[i * r:(i + 1) * r])
        assert torch.equal(bi, b[i * inner:(i + 1) * inner, i * r:(i + 1) * r])


def test_shared_a_not_split():
    a = torch.randn(7, 16)  # r=7 不整除 3
    b = torch.randn(9, 7)
    assert not is_block_diag(a, b)
    parts = split_qkv_lora(a, b)
    assert all(torch.equal(ai, a) for ai, _ in parts)


if __name__ == "__main__":
    import tempfile

    tmp = Path(tempfile.mkdtemp())
    test_branch_math()
    test_qkv_block_diag_split()
    test_shared_a_not_split()
    test_bake_matches_branch(tmp)
    test_bake_qkv_split_and_scale(tmp)
    test_bake_missing_block_unmapped(tmp)
    test_real_vbvr_key_coverage()
    print("lora tests passed")
