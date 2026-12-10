"""VDN-H3 单测共用件：小骨架 / 假 stage / 合成 cond（CPU、零盘依赖、KB 级张量）。

小骨架走 meta（init_empty_weights）：形状可仲裁、零内存——stage 校验与 attach/release
生命周期测试都用它；假 stage 的张量形状全部从小骨架实读派生（换 config 不裂）。
"""
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from neolab.parts.h3.vdn import expand_adapter_targets, expected_branch_shapes, skeleton_module_path

# 小骨架 config：heads=2 × head_dim=32 = inner 64 = hidden；lin_dim=32（heads·lin=64 ✓）
SMALL_CONFIG = dict(num_attention_heads=2, attention_head_dim=32, hidden_size=64,
                    num_layers=2, num_refiner_layers=2, ffn_dim=64,
                    time_embed_dim=32, time_embed_hidden_dim=64)
SMALL_LIN_DIM = 32


def build_small_skeleton():
    from accelerate import init_empty_weights
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
    with init_empty_weights():
        return MiniMaxH3Transformer3DModel(**SMALL_CONFIG)


def build_full_skeleton_meta():
    """默认 config 全骨架（50 块 / hidden 5376 / heads 56）——meta 档，真件 stage 校验用。"""
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
    from neolab.quant.mount import build_empty
    return build_empty(MiniMaxH3Transformer3DModel, device="cpu", dtype=torch.bfloat16,
                       param_device="meta")


def fake_spec_dict(lin_dim=SMALL_LIN_DIM):
    return {
        "format_version": 2,
        "base": {"class_name": "MiniMaxH3Transformer3DModel", "library": "diffusers"},
        "transforms": [{"type": "hybrid_attention", "version": 2, "config": {
            "anchor_frames": "both", "enable_softmax_gate": True,
            "linear_attention": {"a_fp32": True, "bridge": "alpha", "delta_rule": "vdn_solve",
                                 "enable_text_state": True, "linear_head_dim": lin_dim,
                                 "short_conv": {"targets": ["k", "v"]}},
            "softmax_attention": {"chunk": 5, "radius": 1}}}],
    }


def branch_key(block, name):
    """分支文件键形：13 条内部张量在 attn.linear_attention.* 下，gate/to_out_linear 直挂 attn.*。"""
    if name.startswith(("softmax_gate.", "to_out_linear.")):
        return f"transformer_blocks.{block}.attn.{name}"
    return f"transformer_blocks.{block}.attn.linear_attention.{name}"


def _fake_adapters(model, stage_dir, names=("default", "turbo"), rank=8):
    """假 adapter 对：键形/形状照官方发布口径（peft 名内嵌、transformer_blocks 注意力
    带 .orig 中缀），in/out 维从小骨架实读。"""
    num_blocks = len(model.transformer_blocks)
    n_refiner = len(model.token_refiner.refiner_blocks)
    base_targets = ["attn.orig.to_k", "attn.orig.to_out.0", "attn.orig.to_q", "attn.orig.to_v"]
    ref_targets = [f"token_refiner.refiner_blocks.*.attn.{p}"
                   for p in ("to_k", "to_out.0", "to_q", "to_v")]
    turbo_extra = []
    for n in range(num_blocks):
        turbo_extra += [f"transformer_blocks.{n}.adaln_proj.linear",
                        f"transformer_blocks.{n}.ff.net.0.proj",
                        f"transformer_blocks.{n}.ff.net.2"]
    for n in range(n_refiner):
        turbo_extra += [f"token_refiner.refiner_blocks.{n}.ff.net.0.proj",
                        f"token_refiner.refiner_blocks.{n}.ff.net.2"]
    turbo_extra.append("norm_out.linear")
    specs = {"default": base_targets + ref_targets,
             "turbo": base_targets + ref_targets + turbo_extra}
    gen = torch.Generator().manual_seed(11)
    for name in names:
        targets = specs[name]
        adir = Path(stage_dir) / "adapters" / name
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "adapter_config.json").write_text(json.dumps(
            {"type": "lora", "version": 1,
             "config": {"rank": rank, "alpha": rank, "targets": targets}}), encoding="utf-8")
        modules = sorted(expand_adapter_targets(targets, num_blocks, n_refiner))
        sd = {}
        for mod in modules:
            weight = _skeleton_weight(model.get_submodule(skeleton_module_path(mod)))
            out_f, in_f = tuple(weight.shape)
            sd[f"{mod}.lora_A.{name}.weight"] = torch.randn(rank, in_f, generator=gen) * 0.05
            sd[f"{mod}.lora_B.{name}.weight"] = torch.randn(out_f, rank, generator=gen) * 0.05
        save_file(sd, str(adir / "adapter_model.safetensors"))


def build_small_pruned_skeleton(table_rows=9, rank=8):
    """小 pruned 骨架（meta 主体 + 真件 adaln/norm_out 子模块）+ 查表。"""
    from neolab.parts.h3.pruned import make_pruned
    model = build_small_skeleton()
    table = torch.linspace(0.0, 1.0, table_rows * rank,
                           dtype=torch.float32).reshape(table_rows, rank)
    make_pruned(model, table)
    return model, table


def fake_curve(model, root, table_sha, corrupt=None, rank_d=4, rank_a=2):
    """假 curve 件（KB 级）：键集 = expected_curve_keys 小骨架档，形状对小骨架实读；
    qkv B 按块对角造（逆向重建校验要过）。corrupt：no_manifest / schema / sha /
    missing_key / bad_shape / nondiag。"""
    from neolab.parts.h3.vdn import CURVE_SCHEMA, expected_curve_keys
    num_blocks = len(model.transformer_blocks)
    n_refiner = len(model.token_refiner.refiner_blocks)
    adir = Path(root) / "adapters" / "turbo_pruned_curve_fl2va"
    adir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(13)
    sd = {}

    def dims(spath, with_adaln):
        to_q = model.get_submodule(f"{spath}.attn.to_q")
        hidden = int(_skeleton_weight(to_q).shape[1])
        inner = int(_skeleton_weight(to_q).shape[0])
        proj = model.get_submodule(f"{spath}.ff.net.0.proj")
        pf = int(_skeleton_weight(proj).shape[0])
        ffn = pf // 2
        out = {"hidden": hidden, "inner": inner, "ffn": ffn}
        if with_adaln:
            lin = model.get_submodule(f"{spath}.adaln_proj.linear")
            out["adaln_out"] = int(_skeleton_weight(lin).shape[0])
            out["adaln_in"] = int(_skeleton_weight(lin).shape[1])
        return out

    def block_keys(cpre, spath, d, with_adaln):
        sd[f"{cpre}.attn.qkv_proj.lora_A.weight"] = torch.randn(3 * rank_d, d["hidden"],
                                                                generator=gen) * 0.05
        b = torch.zeros(3 * d["inner"], 3 * rank_d, dtype=torch.bfloat16)
        for i in range(3):
            b[i * d["inner"]:(i + 1) * d["inner"], i * rank_d:(i + 1) * rank_d] = \
                torch.randn(d["inner"], rank_d, generator=gen) * 0.05
        if corrupt == "nondiag":
            b[0, rank_d] = 1.0                      # 非块对角 → 逆向重建校验拒
        sd[f"{cpre}.attn.qkv_proj.lora_B.weight"] = b
        sd[f"{cpre}.attn.out_proj.lora_A.weight"] = torch.randn(rank_d, d["inner"],
                                                                generator=gen) * 0.05
        sd[f"{cpre}.attn.out_proj.lora_B.weight"] = torch.randn(d["hidden"], rank_d,
                                                                generator=gen) * 0.05
        sd[f"{cpre}.mlp.fc1.lora_A.weight"] = torch.randn(rank_d, d["hidden"],
                                                          generator=gen) * 0.05
        sd[f"{cpre}.mlp.fc1.lora_B.weight"] = torch.randn(2 * d["ffn"], rank_d,
                                                          generator=gen) * 0.05
        sd[f"{cpre}.mlp.fc2.lora_A.weight"] = torch.randn(rank_d, d["ffn"],
                                                          generator=gen) * 0.05
        sd[f"{cpre}.mlp.fc2.lora_B.weight"] = torch.randn(d["hidden"], rank_d,
                                                          generator=gen) * 0.05
        if with_adaln:
            sd[f"{cpre}.adaln_proj.linear.lora_A.weight"] = torch.randn(rank_a,
                                                                        d["adaln_in"],
                                                                        generator=gen) * 0.05
            sd[f"{cpre}.adaln_proj.linear.lora_B.weight"] = torch.randn(d["adaln_out"],
                                                                        rank_a,
                                                                        generator=gen) * 0.05
            shape = (d["adaln_out"],)
            if corrupt == "bad_shape" and cpre.endswith("blocks.0"):
                shape = (d["adaln_out"] + 1,)
            sd[f"{cpre}.adaln_proj.linear.diff_b"] = torch.randn(*shape, generator=gen) * 0.05

    for n in range(num_blocks):
        block_keys(f"diffusion_model.blocks.{n}", f"transformer_blocks.{n}",
                   dims(f"transformer_blocks.{n}", True), True)
    for n in range(n_refiner):
        block_keys(f"diffusion_model.token_refiner.blocks.{n}",
                   f"token_refiner.refiner_blocks.{n}",
                   dims(f"token_refiner.refiner_blocks.{n}", False), False)
    no = model.get_submodule("norm_out.linear")
    no_out, no_in = tuple(_skeleton_weight(no).shape)
    sd["diffusion_model.final_layer.adaln_proj.linear.lora_A.weight"] = \
        torch.randn(rank_a, no_in, generator=gen) * 0.05
    sd["diffusion_model.final_layer.adaln_proj.linear.lora_B.weight"] = \
        torch.randn(no_out, rank_a, generator=gen) * 0.05
    sd["diffusion_model.final_layer.adaln_proj.linear.diff_b"] = \
        torch.randn(no_out, generator=gen) * 0.05

    expected = expected_curve_keys(num_blocks, n_refiner)
    assert set(sd) == expected, f"假 curve 键集与期望不符：{sorted(set(sd) ^ expected)[:6]}"
    if corrupt == "missing_key":
        sd.pop("diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight")
    elif corrupt == "bad_shape":
        sd["diffusion_model.blocks.0.attn.out_proj.lora_B.weight"] = \
            torch.randn(3, 3, generator=gen)
    save_file(sd, str(adir / "adapter_model.safetensors"))
    if corrupt == "no_manifest":
        return adir
    manifest = {"schema": CURVE_SCHEMA,
                "adaln_t_table": {"raw_sha256": table_sha, "shape": [9, 8]},
                "inputs": {"pruned_model": {"sha256": "fake"}},
                "algorithm": {"name": "adaln_curve_affine_lstsq_pinv1025_with_diff_b"}}
    if corrupt == "schema":
        manifest["schema"] = "some.other.schema.v9"
    elif corrupt == "sha":
        manifest["adaln_t_table"]["raw_sha256"] = "0" * 64
    (adir / "adapter_model.safetensors.manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8")
    return adir


def _skeleton_weight(module):
    w = module.__dict__.get("weight")
    return w if w is not None else module._parameters.get("weight")


def build_fake_stage(tmp_path, model, corrupt=None, pruned=False):
    """KB 级假 stage（目录结构照官方发布）。corrupt = 拒收矩阵的 tamper 开关：
    spec / version / base / branch_missing_key / branch_bad_shape / branch_extra_key /
    branch_quant / no_turbo / adapter_missing_key / adapter_bad_shape / adapter_infix；
    pruned=True → 配对集 = default + turbo_pruned_curve_fl2va（假 curve 件，表 sha 从
    骨架实读），corrupt 加 curve_* 系：curve_no_manifest / curve_schema / curve_sha /
    curve_missing_key / curve_bad_shape / curve_nondiag。
    返回 stage 目录路径。"""
    root = Path(tmp_path) / "stage-fake"
    (root / "linear_branch").mkdir(parents=True, exist_ok=True)
    spec = fake_spec_dict()
    if corrupt == "spec":
        pass                                   # 不写 model_spec.json
    elif corrupt == "version":
        spec["format_version"] = 3
    elif corrupt == "base":
        spec["base"]["class_name"] = "SomeOtherModel"
    if corrupt != "spec":
        (root / "model_spec.json").write_text(json.dumps(spec), encoding="utf-8")

    if corrupt != "no_branch":
        num_blocks = len(model.transformer_blocks)
        attn0 = model.transformer_blocks[0].attn
        shapes = expected_branch_shapes(int(attn0.to_q.in_features), int(attn0.heads),
                                         int(attn0.head_dim), SMALL_LIN_DIM, ("k", "v"))
        gen = torch.Generator().manual_seed(7)
        sd = {}
        for i in range(num_blocks):
            for name, shape in shapes.items():
                sd[branch_key(i, name)] = torch.randn(shape, generator=gen) * 0.05
        if corrupt == "branch_missing_key":
            sd.pop(branch_key(0, "beta_proj.weight"))
        elif corrupt == "branch_bad_shape":
            sd[branch_key(0, "beta_proj.weight")] = torch.randn(3, 3, generator=gen)
        elif corrupt == "branch_extra_key":
            sd[branch_key(0, "attn.junk.weight")] = torch.randn(2, 2, generator=gen)
        elif corrupt == "branch_quant":
            sd[branch_key(0, "norm.weight") + ".comfy_quant"] = torch.zeros(1, dtype=torch.uint8)
        save_file(sd, str(root / "linear_branch" / "model.safetensors"))

    if corrupt != "no_turbo":
        if pruned:
            import hashlib

            from neolab.parts.h3.vdn import skeleton_is_pruned
            is_pruned, table = skeleton_is_pruned(model)
            assert is_pruned and table is not None, "pruned 假 stage 需要 pruned 骨架"
            # 表 sha 口径与 vdn._table_sha256 一致（fp32 C 序字节）
            table_sha = hashlib.sha256(
                table.detach().float().contiguous().numpy().tobytes()).hexdigest()
            curve_corrupt = (corrupt[len("curve_"):]
                             if corrupt and corrupt.startswith("curve_") else None)
            _fake_adapters(model, root, names=("default",))
            fake_curve(model, root, table_sha, corrupt=curve_corrupt)
            return root
        _fake_adapters(model, root)
        if corrupt == "adapter_missing_key":
            p = root / "adapters" / "default" / "adapter_model.safetensors"
            from safetensors.torch import load_file
            sd = load_file(str(p))
            sd.pop("transformer_blocks.0.attn.orig.to_q.lora_A.default.weight")
            save_file(sd, str(p))
        elif corrupt == "adapter_bad_shape":
            p = root / "adapters" / "turbo" / "adapter_model.safetensors"
            from safetensors.torch import load_file
            sd = load_file(str(p))
            k = "norm_out.linear.lora_A.turbo.weight"
            sd[k] = torch.randn(7, sd[k].shape[1], generator=torch.Generator().manual_seed(3))
            save_file(sd, str(p))
        elif corrupt == "adapter_infix":
            p = root / "adapters" / "default" / "adapter_model.safetensors"
            from safetensors.torch import load_file
            sd = load_file(str(p))
            old = "transformer_blocks.0.attn.orig.to_q.lora_A.default.weight"
            sd[old.replace(".default.", ".othername.")] = sd.pop(old)
            save_file(sd, str(p))
    return root


def fake_cond(num_frames=13, lh=4, lw=4, text_rows=5, audio_rows=3, *,
              noncontiguous_video=False, extra_video_rows=0):
    """合成家族 cond（layout_from_cond 消费）：[text | audio | video] 打包几何。
    grid=(lt, lh, lw) → tokens_per_frame=(lh//2)·(lw//2)；lh=lw=4 → tpf=4。"""
    tpf = (lh // 2) * (lw // 2)
    n_video = num_frames * tpf + extra_video_rows
    video = torch.arange(text_rows + audio_rows, text_rows + audio_rows + n_video)
    seq = text_rows + audio_rows + n_video
    if noncontiguous_video:
        video = torch.cat([video[:tpf], video[tpf:] + 1])
        seq = int(video.max()) + 1
    text = torch.arange(text_rows)
    # 真实 cond 结构（家族 condition() 返回）：video_indices 顶层（CPU）、
    # text_indices/position_ids 在 layout 下（device）——layout_from_cond 按此消费；
    # prepare_streams 消费键（num_audio/anchors/refs/keyframe_noise）一并补齐
    return {"grid": (num_frames, lh, lw), "video_indices": video,
            "layout": {"position_ids": torch.zeros(seq, 3), "text_indices": text},
            "n_cond_v": 0, "n_cond_a": 0, "num_audio": audio_rows,
            "anchors": (), "ref_media": [], "refs": [], "keyframe_noise": 0.999}


def small_branch_weights(model, lin_dim=SMALL_LIN_DIM, seed=5, dtype=torch.float32):
    """小几何分支权重（16 键裸名，形状 = expected_branch_shapes 小骨架档）。"""
    attn0 = model.transformer_blocks[0].attn
    hidden, heads, head_dim = int(attn0.to_q.in_features), int(attn0.heads), int(attn0.head_dim)
    shapes = expected_branch_shapes(hidden, heads, head_dim, lin_dim, ("k", "v"))
    gen = torch.Generator().manual_seed(seed)
    return {name: torch.randn(shape, generator=gen, dtype=dtype) * 0.05
            for name, shape in shapes.items()}
