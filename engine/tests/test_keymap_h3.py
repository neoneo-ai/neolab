"""keymap_h3 覆盖测试：fasth3 真实键 → diffusers 模板键，100% 显式判定。

变体键（社区剪枝独有）必须显式列成 unsupported，不允许静默丢权重。
"""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.parts.h3.keymap import map_keys, pruned_keys  # noqa: E402


def collapse(key):
    return re.sub(r"(\.\d+\.)", ".N.", key)


def test_full_coverage(tmp_path=None):
    base = Path(__file__).resolve().parent.parent / "reports"
    _check(base / "keys.json", unsupported=[
        "adaln_t_table",
        "transformer_blocks.N.attn.to_gate_compress.weight",
    ], pruned=True)
    # 官方未剪枝 ref2va 全图：零剪枝键、零未映射目标
    _check(base / "keys_ref2va.json", unsupported=[], pruned=False)


def _check(report: Path, unsupported, pruned):
    # 证据件缺件 = 判不了，跳过（spike 目录已不入库，再生器 scripts/spike/list_keys.py 随之离线）。
    if not report.is_file():
        pytest.skip(f"keymap fixture 不在本机：{report}")
    data = json.loads(report.read_text(encoding="utf-8"))
    comfy, diffusers = data["comfy"], set(data["diffusers"])
    mapped = map_keys(comfy)
    targets = {collapse(t) for _, t in mapped if t is not None}
    got = sorted({k for k, t in mapped if t is None})
    assert got == sorted(unsupported), (report.name, got)
    # rope.inv_freq 由 config 运行时生成，不在 state_dict 模板里
    covered = targets - {"rope.inv_freq"}
    missing = covered - diffusers
    assert not missing, f"{report.name} unmapped targets: {missing}"
    assert bool(pruned_keys(comfy)) == pruned

    # 官方键集合的透传项要能原样命中模板
    passthrough = ["transformer_blocks.N.norm1.weight", "token_refiner.final_norm.weight"]
    for key in passthrough:
        assert map_keys([key]) == [(key, key)]
    # fc1/fc2 双矩阵分别落 net.0.proj 与 net.2（map_keys 已做 blocks→transformer_blocks 前缀）
    pairs = dict(map_keys(["blocks.0.mlp.fc1.weight", "blocks.0.mlp.fc2.weight"]))
    assert pairs["transformer_blocks.0.mlp.fc1.weight"] == "transformer_blocks.0.ff.net.0.proj.weight"
    assert pairs["transformer_blocks.0.mlp.fc2.weight"] == "transformer_blocks.0.ff.net.2.weight"


def test_split_and_fuse():
    import torch
    from neolab.parts.h3.keymap import qkv_split, swiglu_fused

    q, k, v = qkv_split(torch.zeros(6, 3))
    assert q.shape == k.shape == v.shape == (2, 3)
    fc1 = torch.arange(6, dtype=torch.float32).reshape(6, 1)
    fused = swiglu_fused(fc1)
    assert fused.flatten().tolist() == [3.0, 4.0, 5.0, 0.0, 1.0, 2.0]  # [gate;up]→[main;gate]


if __name__ == "__main__":
    test_full_coverage()
    test_split_and_fuse()
    print("keymap_h3 tests passed")