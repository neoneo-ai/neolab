"""Z-Image LoRA 注入刀单测（M-Z2）：段序落点 / bake / 前向旁路 / alpha 口径 / 卸钩还原 / 失败面。

口径基准 = 源端三条（与 MOSS 第三刀同源，`parts/z_image/lora.py` 模块头逐式引用）：
  · bake：`comfy/weight_adapter/lora.py:calculate_weight` 的 `ΔW = scale·(B@A)`，
    `scale = alpha/rank × strength`（零 alpha 键 -> `alpha = rank` -> `scale = strength`）；
  · 旁路：`LoRAAdapter.h` + `BypassForwardHook` 的 Linear 分支 —— 量化基座（int8/fp8 码直挂）
    不动码，低秩支路在激活侧相加；
  · 段序：`comfy/utils.py:z_image_to_diffusers` 把 `to_q/to_k/to_v` 写成 `(qkv, (0, i*hidden,
    hidden))` = 行切三段 q|k|v，DiT 侧 `JointAttention.forward` 用 `split([qd, kd, kd], dim=-1)`
    读回 —— 段序的证明式判据见 `test_split_form_lands_in_the_same_segment_...`。
无 GPU、无大权重：合成小解剖（dim 256 / head_dim 128 / 2 层 + 双 refiner，真骨架真键名）+
合成 LoRA 判数学；本机真件 LoRA 只走 header 与装载侧展开（A/B 都是小张量，不载 12GB 的 DiT）。
识别面（签名 / 配对 / 验宽）的执法在 `tests/test_z_image_lora.py`，本件只管注入面。
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import neolab.families  # noqa: F401  import 即注册
from neolab.core import registry
from neolab.families import z_image as zf
from neolab.errors import EngineError
from neolab.parts.z_image import dit as zdit
from neolab.parts.z_image import keymap as zk
from neolab.parts.z_image import lora as zl
from neolab.quant.header import read_header

# 重件：注入面的判据全程在真件表上展开（`load_zimage_loras` 逐条验表 + 真 LoRA 的融合表），
# 显存/内存余量不足时由 `tests/conftest.py` 的 RAM window 闸摘出默认队列。
pytestmark = [pytest.mark.heavy]

MODELS = registry.MODEL_ROOT          # 模型根派生（不钉死机器盘符位）
LORA_DIR = MODELS / "loras" / "zimage"
DIT_BF16 = MODELS / "diffusion_models" / "zimage" / "z_image_turbo_bf16.safetensors"

DIM, HEAD_DIM, LAYERS, HEADS, REFINERS = 256, 128, 2, 2, 1
FFN = zdit.zimage_ffn_width(DIM)              # 与真件同一条 multiple_of / multiplier 口径
ARCH = {"dim": DIM, "heads": HEADS, "kv_heads": HEADS, "head_dim": HEAD_DIM,
        "ffn_dim": FFN, "layers": LAYERS, "layer_ids": list(range(LAYERS)),
        "noise_refiners": REFINERS, "context_refiners": REFINERS,
        "qk_norm": True, "cap_feat_dim": zk.ZIMAGE_CAP_FEAT_DIM,
        "in_channels": zk.ZIMAGE_LATENT_CHANNELS, "out_channels": zk.ZIMAGE_LATENT_CHANNELS,
        "embed_in": zk.ZIMAGE_EMBED_IN, "patch": zk.ZIMAGE_PATCH,
        "mod_in": zk.ZIMAGE_MOD_IN, "mod_tokens": zk.ZIMAGE_MOD_TOKENS,
        "time_freq_dim": zk.ZIMAGE_T_EMBED_DIM, "time_hidden": min(DIM, zk.ZIMAGE_T_HIDDEN),
        "time_out": min(DIM, zk.ZIMAGE_MOD_IN), "axes_dims": list(zk.ZIMAGE_AXES_DIMS),
        "axes_lens": list(zk.ZIMAGE_AXES_LENS), "rope_theta": zk.ZIMAGE_ROPE_THETA,
        "norm_eps": zk.ZIMAGE_NORM_EPS, "time_scale": zk.ZIMAGE_TIME_SCALE,
        "pad_tokens_multiple": zk.ZIMAGE_PAD_MULTIPLE,
        "latent_channels": zk.ZIMAGE_LATENT_CHANNELS, "spatial_down": zk.ZIMAGE_SPATIAL_DOWN}



def _model(dtype=torch.bfloat16, seed=7):
    """合成小解剖的 Z-Image 骨架（真骨架、真键名，只把宽度缩到 dim 256 / FFN 768）。"""
    torch.manual_seed(seed)
    model = zdit.ZImageDiT(dict(ARCH), dtype=dtype).eval()
    with torch.no_grad():                        # pad token 是 torch.empty 建的，必须填实
        for p_ in model.parameters():
            p_.normal_(0, 0.02)
    return model


def _blocks(model):
    """主干 + 两支 refiner 的层块（落点全在这三组：`layers.N` / `noise_refiner.N` / `context_refiner.N`）。"""
    return list(model.layers) + list(model.noise_refiner) + list(model.context_refiner)


def _forward(model, dtype=torch.bfloat16, seed=11):
    """确定性前向（固定 seed 的 x/context，批 1、CFG 1.0 单支）：bake / 旁路 / 还原都拿它逐位比。"""
    torch.manual_seed(seed)
    x = torch.randn(1, zk.ZIMAGE_LATENT_CHANNELS, 4, 6, dtype=dtype)
    ctx = torch.randn(1, 5, zk.ZIMAGE_CAP_FEAT_DIM, dtype=dtype)
    return zf.predict({"dit": model}, x, 0.5, {"context": ctx},
                      SimpleNamespace(cfg=1.0), "cpu", dtype)


def _write_lora(path, pairs, alpha=None, prefix="diffusion_model.", dtype=torch.bfloat16):
    """{基模尾巴: (A, B)} -> `<prefix><tail>.lora_{A,B}.weight`（本机 124/139 发的键形）。"""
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
    """拆开形 q/k/v 三条对（A (rank,width) / B (width,rank)）—— 本机真件的形状档。"""
    return {f"layers.{layer}.attention.{t}.weight":
            (torch.randn(rank, width), torch.randn(width, rank))
            for t in ("to_q", "to_k", "to_v")}


def _entry(param, a, b, scale=1.0, segments=1, segment_index=0, target="attention.qkv",
           fused="", layer=0, source="synthetic"):
    """手搓注入条目（旁路钩子与宽度执法的直接单元靶子，不经装载侧）。"""
    return {"param": param, "A": a, "B": b, "scale": float(scale), "source": source,
            "rank": int(a.shape[0]), "target": target, "form": "diffusers", "layer": layer,
            "fused": fused, "segment_index": segment_index, "segments": segments}


# ---- 段序与键表（源端取证口径）----

def test_segment_map_is_the_source_row_slice():
    """拆开形 -> 融合行切三段的 0/1/2 段；整块目标直落；越表目标显式拒绝（不猜落点）。"""
    assert zl.LORA_INJECT_READY is True
    assert "comfy/utils.py:z_image_to_diffusers" in zl.ZIMAGE_LORA_SLICE_EVIDENCE
    assert "lumina/model.py" in zl.ZIMAGE_LORA_SLICE_EVIDENCE
    assert zl.zimage_lora_segment("attention.to_q") == ("attention.qkv", 0, 3)
    assert zl.zimage_lora_segment("attention.to_k") == ("attention.qkv", 1, 3)
    assert zl.zimage_lora_segment("attention.to_v") == ("attention.qkv", 2, 3)
    whole = ("attention.qkv", "attention.out", "feed_forward.w1", "feed_forward.w2",
             "feed_forward.w3", "adaLN_modulation.0", "x_embedder", "cap_embedder.1",
             "t_embedder.mlp.0", "t_embedder.mlp.2", "final_layer.linear",
             "final_layer.adaLN_modulation.1")
    for target in whole:
        assert zl.zimage_lora_segment(target) == (target, 0, 1), target
    # 段序表与宽度表互锁：融合 = 3 段等宽（n_heads == n_kv_heads -> qd == kd == dim）
    assert zk.ZIMAGE_FUSED_SEGMENTS["attention.qkv"] == ("attention.to_q", "attention.to_k",
                                                         "attention.to_v")
    assert zl.ZIMAGE_LORA_WIDTH["attention.qkv"][1] == 3 * zk.ZIMAGE_DIM
    segs = zk.ZIMAGE_FUSED_SEGMENTS["attention.qkv"]
    assert all(zl.ZIMAGE_LORA_WIDTH[t][1] == zk.ZIMAGE_DIM for t in segs)
    assert all(zl.zimage_lora_segment(t)[1] == i for i, t in enumerate(segs))
    for foreign in ("attention.q_norm", "attention.k_norm", "proj.q", "proj.qkv",
                    "img_attn.qkv", "attn.to_q", "attn.qkv_proj", "model.layers.0.qkv"):
        with pytest.raises(EngineError) as exc:
            zl.zimage_lora_segment(foreign)
        assert exc.value.code == "lora_target_unsupported", foreign


def test_five_key_forms_pair_to_zimage_targets():
    """五条键形都配对并带落点：diffusers / qwen 默认档 / ComfyUI 原生档 / kohya 平铺档 / LoKr。"""
    w, ffn = zk.ZIMAGE_DIM, zk.ZIMAGE_FFN_WIDTH
    sd = {"diffusion_model.layers.0.attention.to_q.lora_A.weight": torch.zeros(4, w),
          "diffusion_model.layers.0.attention.to_q.lora_B.weight": torch.zeros(w, 4),
          "diffusion_model.layers.1.attention.to_out.0.lora_A.default.weight": torch.zeros(4, w),
          "diffusion_model.layers.1.attention.to_out.0.lora_B.default.weight": torch.zeros(w, 4),
          "diffusion_model.noise_refiner.0.feed_forward.w1.lora_down.weight": torch.zeros(4, w),
          "diffusion_model.noise_refiner.0.feed_forward.w1.lora_up.weight": torch.zeros(ffn, 4),
          "lora_unet_layers_2_attention_to_k.A": torch.zeros(4, w),
          "lora_unet_layers_2_attention_to_k.B": torch.zeros(w, 4),
          "lora_unet_layers_2_attention_to_k.alpha": torch.tensor(16.0),
          "diffusion_model.layers.3.attention.qkv.lokr_w1": torch.zeros(4, w),
          "diffusion_model.layers.3.attention.qkv.lokr_w2": torch.zeros(w, 4),
          "__metadata__": {}}
    pairs = zl.zimage_lora_pairs(list(sd))
    assert len(pairs) == 5, sorted(pairs)
    assert {info["form"] for info in pairs.values()} == {"diffusers", "comfy", "kohya", "lokr"}
    q = pairs["diffusion_model.layers.0.attention.to_q"]
    assert q["param"] == "layers.0.attention.to_q.weight" and q["target"] == "attention.to_q"
    assert q["layer"] == 0 and q["merge"] == ("attention.qkv", 0) and q["form"] == "diffusers"
    o = pairs["diffusion_model.layers.1.attention.to_out.0"]
    assert o["target"] == "attention.out" and o["param"] == "layers.1.attention.out.weight"
    assert o["merge"] is None                                      # 改名档（to_out.0 -> out）：无段
    ff = pairs["diffusion_model.noise_refiner.0.feed_forward.w1"]
    assert ff["param"] == "noise_refiner.0.feed_forward.w1.weight" and ff["layer"] == 0
    assert ff["merge"] is None and ff["form"] == "comfy"
    k = pairs["lora_unet_layers_2_attention_to_k"]
    assert k["target"] == "attention.to_k" and k["layer"] == 2 and k["alpha"]
    assert k["merge"] == ("attention.qkv", 1) and k["form"] == "kohya"
    lk = pairs["diffusion_model.layers.3.attention.qkv"]
    assert lk["form"] == "lokr" and lk["param"] == "layers.3.attention.qkv.weight"


def test_scale_is_alpha_over_rank_times_strength(tmp_path):
    """scale = (alpha/rank 或 1.0) × strength；strength 0 不注入；窗口 [-2,2] 执法。"""
    p_no = _write_lora(tmp_path / "zi_no_alpha.safetensors", _qkv_entries())
    p_alpha = _write_lora(tmp_path / "zi_alpha.safetensors", _qkv_entries(), alpha=8)
    e0 = zl.load_zimage_loras([{"path": str(p_no), "strength": 0.5}])
    e1 = zl.load_zimage_loras([{"path": str(p_alpha), "strength": 0.5}])
    assert len(e0) == 3 and all(e["scale"] == pytest.approx(0.5) for e in e0)
    assert all(e["scale"] == pytest.approx(1.0) for e in e1)       # 8 / 4 × 0.5
    assert {e["param"] for e in e0} == {"layers.0.attention.qkv.weight"}
    assert sorted(e["segment_index"] for e in e0) == [0, 1, 2]
    assert all(e["segments"] == 3 and e["fused"] == "attention.qkv" for e in e0)
    assert {e["target"] for e in e0} == {"attention.to_q", "attention.to_k", "attention.to_v"}
    assert all(e["rank"] == 4 and e["layer"] == 0 for e in e0)
    assert zl.load_zimage_loras([{"path": str(p_no), "strength": 0.0}]) == []
    with pytest.raises(EngineError) as exc:
        zl.load_zimage_loras([{"path": str(p_no), "strength": 2.5}])
    assert exc.value.code == "lora_strength_invalid"


def test_global_targets_resolve_by_measured_width(tmp_path):
    """块外 6 件按实测 (A 列宽, B 行数) 定档：落点 = 具体层索引键，段账恒为整块（segments 1）。"""
    w, cap, embed, mod_in, t_hidden = (zk.ZIMAGE_DIM, zk.ZIMAGE_CAP_FEAT_DIM,
                                       zk.ZIMAGE_EMBED_IN, zk.ZIMAGE_MOD_IN, zk.ZIMAGE_T_HIDDEN)
    pairs = {"x_embedder": (torch.zeros(2, embed), torch.zeros(w, 2)),
             "cap_embedder.1": (torch.zeros(2, cap), torch.zeros(w, 2)),
             "final_layer.linear": (torch.zeros(2, w), torch.zeros(embed, 2)),
             "final_layer.adaLN_modulation.1": (torch.zeros(2, mod_in), torch.zeros(w, 2)),
             "t_embedder.mlp.0": (torch.zeros(2, mod_in), torch.zeros(t_hidden, 2)),
             "t_embedder.mlp.2": (torch.zeros(2, t_hidden), torch.zeros(mod_in, 2))}
    p = _write_lora(tmp_path / "zi_global.safetensors", pairs)
    entries = zl.load_zimage_loras([{"path": str(p), "strength": 1.0}])
    assert {e["param"] for e in entries} == {k + ".weight" for k in pairs}
    assert all(e["segments"] == 1 and e["fused"] == "" for e in entries)
    assert {e["target"] for e in entries} == {k.removesuffix(".weight") for k in pairs}
    # 宽度对不上任何一条块外落点 = 显式拒绝（不在 `cap_embedder.1/.0` 之间猜）
    bad = _write_lora(tmp_path / "zi_global_bad.safetensors",
                      {"cap_embedder.1": (torch.zeros(2, cap), torch.zeros(128, 2))})
    with pytest.raises(EngineError) as exc:
        zl.load_zimage_loras([{"path": str(bad), "strength": 1.0}])
    assert exc.value.code == "lora_target_unsupported"


# ---- 落参数学：bake 行切片 / 拆开形与融合形的段序互锁 ----

def test_bake_writes_only_the_target_row_slice(tmp_path):
    """bake 把 ΔW 只写进目标段的行切片：段外逐位不动、别层逐位不动、还原回基座。"""
    q = _qkv_entries()["layers.0.attention.to_q.weight"]
    p = _write_lora(tmp_path / "zi_q_only.safetensors", {"layers.0.attention.to_q.weight": q})
    entries = zl.load_zimage_loras([{"path": str(p), "strength": 1.0}], dtype=torch.float32)
    model = _model(dtype=torch.float32)
    before = model.layers[0].attention.qkv.weight.detach().clone()
    other = model.layers[1].attention.qkv.weight.detach().clone()
    state = zl.apply_zimage_loras(model, entries)
    after = model.layers[0].attention.qkv.weight.detach()
    assert state["stats"]["baked"] == 1 and state["stats"]["bypass"] == 0
    assert state["stats"]["segmented"] == 1 and state["stats"]["unmapped"] == []
    assert state["stats"]["entries"][0]["row"] == [0, DIM]
    assert state["stats"]["entries"][0]["mode"] == "bake"
    expect = before.clone()
    expect[:DIM] = before[:DIM] + entries[0]["scale"] * (entries[0]["B"] @ entries[0]["A"])
    assert torch.equal(after, expect)
    assert torch.equal(after[DIM:], before[DIM:])                        # k/v 段逐位不动
    assert torch.equal(model.layers[1].attention.qkv.weight, other)      # 别层逐位不动
    zl.release_zimage_loras(model, state)
    assert torch.equal(model.layers[0].attention.qkv.weight, before)


def test_three_segments_bake_into_one_weight_once(tmp_path):
    """同一条融合权重上的 q|k|v 三发：一次落参、三行切片各得其所，卸钩一次回基座。"""
    p = _write_lora(tmp_path / "zi_qkv.safetensors", _qkv_entries())
    entries = zl.load_zimage_loras([{"path": str(p), "strength": 0.5}], dtype=torch.float32)
    model = _model(dtype=torch.float32)
    before = model.layers[0].attention.qkv.weight.detach().clone()
    state = zl.apply_zimage_loras(model, entries)
    assert len(state["restores"]) == 1 and len(state["hooks"]) == 0
    assert state["stats"]["baked"] == 3 and state["stats"]["segmented"] == 3
    expect = before.clone()
    for e in entries:
        off = e["segment_index"] * DIM
        expect[off:off + DIM] += e["scale"] * (e["B"] @ e["A"])
    assert torch.equal(model.layers[0].attention.qkv.weight.detach(), expect)
    rows = sorted(e["row"] for e in state["stats"]["entries"])     # row = [行偏移, 段宽]
    assert rows == [[0, DIM], [DIM, DIM], [2 * DIM, DIM]]
    zl.release_zimage_loras(model, state)
    assert torch.equal(model.layers[0].attention.qkv.weight, before)


def test_split_form_lands_in_the_same_segment_as_split_parameterization(tmp_path):
    """段序证明：融合权重的行切三段 == 拆开形三条 Linear（逐位同）；ΔW 落 0/1 段各自独立。

    源端两条互锁（`z_image_to_diffusers` 写 `(qkv, (0, i*hidden, hidden))`，DiT 侧
    `split([qd, kd, kd], dim=-1)` 读回）在这里被数值化：落错段 = 前向立刻逐位不同。
    """
    model = _model(dtype=torch.float32)
    lin = model.layers[0].attention.qkv
    w = lin.weight.detach()
    x = torch.randn(2, 7, DIM, dtype=torch.float32)
    q, k, v = lin(x).split([DIM, DIM, DIM], dim=-1)
    assert torch.equal(q, F.linear(x, w[:DIM]))
    assert torch.equal(k, F.linear(x, w[DIM:2 * DIM]))
    assert torch.equal(v, F.linear(x, w[2 * DIM:]))
    a, b = torch.randn(4, DIM, dtype=torch.float32), torch.randn(DIM, 4, dtype=torch.float32)
    p = _write_lora(tmp_path / "zi_seg_proof.safetensors",
                    {"layers.0.attention.to_q.weight": (a, b)}, dtype=torch.float32)
    entry = zl.load_zimage_loras([{"path": str(p), "strength": 0.75}], dtype=torch.float32)[0]
    assert entry["param"] == "layers.0.attention.qkv.weight"
    assert (entry["segment_index"], entry["segments"]) == (0, 3)
    zl.apply_zimage_loras(model, [entry])
    delta = 0.75 * (b @ a)
    w_new = lin.weight.detach()
    # 融合侧段 0 == 把同一条 ΔW bake 进拆开形的 `to_q` 参数（行切片 <-> 输出列切片同一条顺序）
    assert torch.equal(F.linear(x, w_new[:DIM]), F.linear(x, w[:DIM] + delta))
    assert torch.equal(F.linear(x, w_new[DIM:]), F.linear(x, w[DIM:]))      # k/v 段一字未动
    # 同一条对落到 `to_k` 时只动中段（段号 1 的落点独立可证）
    model2 = _model(dtype=torch.float32)
    zl.apply_zimage_loras(model2, [dict(entry, segment_index=1)])
    w2 = model2.layers[0].attention.qkv.weight.detach()
    assert torch.equal(w2[:DIM], w[:DIM]) and torch.equal(w2[2 * DIM:], w[2 * DIM:])
    assert torch.equal(w2[DIM:2 * DIM], w[DIM:2 * DIM] + delta)


def test_bake_lands_on_the_refiner_paths_too(tmp_path):
    """落点走三条层路径（主干 / noise_refiner / context_refiner）：refiner 的注入位同表同法。"""
    qkv = _qkv_entries()
    pairs = {"noise_refiner.0.attention.to_v.weight": qkv["layers.0.attention.to_v.weight"],
             "context_refiner.0.feed_forward.w3.weight": (torch.randn(4, DIM), torch.randn(FFN, 4))}
    p = _write_lora(tmp_path / "zi_refiners.safetensors", pairs)
    entries = zl.load_zimage_loras([{"path": str(p), "strength": 1.0}], dtype=torch.float32)
    assert {e["param"] for e in entries} == {"noise_refiner.0.attention.qkv.weight",
                                             "context_refiner.0.feed_forward.w3.weight"}
    model, twin = _model(dtype=torch.float32), _model(dtype=torch.float32)
    nv = model.noise_refiner[0].attention.qkv.weight.detach().clone()
    w3 = model.context_refiner[0].feed_forward.w3.weight.detach().clone()
    main = model.layers[0].attention.qkv.weight.detach().clone()
    state = zl.apply_zimage_loras(model, entries)
    assert state["stats"]["baked"] == 2 and state["stats"]["unmapped"] == []
    assert not torch.equal(model.noise_refiner[0].attention.qkv.weight, nv)
    assert torch.equal(model.noise_refiner[0].attention.qkv.weight[:2 * DIM], nv[:2 * DIM:])
    assert not torch.equal(model.noise_refiner[0].attention.qkv.weight[2 * DIM:], nv[2 * DIM:])
    assert not torch.equal(model.context_refiner[0].feed_forward.w3.weight, w3)
    assert torch.equal(model.layers[0].attention.qkv.weight, main)   # 主干一字未动
    zl.release_zimage_loras(model, state)
    assert torch.equal(model.noise_refiner[0].attention.qkv.weight, nv)
    assert torch.equal(model.context_refiner[0].feed_forward.w3.weight, w3)
    assert torch.equal(model.layers[0].attention.qkv.weight, twin.layers[0].attention.qkv.weight)


# ---- 旁路路径：钩子逐式 / 与 bake 等价 / 量化基座挂钩与卸钩 ----

def test_bypass_hook_is_base_plus_low_rank_on_the_segment():
    """旁路钩子逐式 = `F.linear(x,W)` + 低秩项加在目标段的输出列上（源端 LoRAAdapter.h）。"""
    lin = torch.nn.Linear(DIM, 3 * DIM, bias=False).to(torch.float32)
    a, b = torch.randn(4, DIM, dtype=torch.float32), torch.randn(DIM, 4, dtype=torch.float32)
    x = torch.randn(2, 6, DIM, dtype=torch.float32)
    base = F.linear(x, lin.weight)
    entry = _entry("layers.0.attention.qkv.weight", a, b, scale=0.75, segments=3, segment_index=1)
    mod, handle = zl.attach_bypass(lin, entry)
    out = mod(x)
    expect = base.clone()
    expect[..., DIM:2 * DIM] += F.linear(F.linear(x, a), b) * 0.75
    assert torch.equal(out, expect)
    assert torch.equal(out[..., :DIM], base[..., :DIM])
    assert torch.equal(out[..., 2 * DIM:], base[..., 2 * DIM:])
    handle.remove()
    assert torch.equal(mod(x), base)
    zero = _entry("layers.0.attention.qkv.weight", a, b, scale=0.0, segments=3, segment_index=2)
    mod2, handle2 = zl.attach_bypass(lin, zero)                     # scale 0 = 逐位不动（加零精确）
    assert torch.equal(mod2(x), base)
    handle2.remove()
    whole = torch.nn.Linear(DIM, FFN, bias=False).to(torch.float32)  # 整块目标：直接相加
    w1 = _entry("layers.0.feed_forward.w1.weight", a, torch.randn(FFN, 4, dtype=torch.float32),
                scale=1.25, target="feed_forward.w1")
    wout = F.linear(x, whole.weight)
    mod3, handle3 = zl.attach_bypass(whole, w1)
    assert torch.equal(mod3(x), wout + F.linear(F.linear(x, w1["A"]), w1["B"]) * 1.25)
    handle3.remove()
    assert torch.equal(mod3(x), wout)


def test_bypass_path_matches_bake_path_and_releases_clean(tmp_path):
    """同一批 LoRA：bake 进权重 vs 前向旁路，输出在核噪声内一致；卸钩后逐位回基座。"""
    p = _write_lora(tmp_path / "zi_bypass.safetensors", _qkv_entries(), dtype=torch.float32)
    entries = zl.load_zimage_loras([{"path": str(p), "strength": 0.6}], dtype=torch.float32)
    baked, hooked = _model(dtype=torch.float32), _model(dtype=torch.float32)
    untouched = _forward(_model(dtype=torch.float32), torch.float32)    # 基座参照（同 seed 重建）
    state = zl.apply_zimage_loras(baked, entries)
    assert state["stats"]["baked"] == 3 and state["stats"]["segmented"] == 3
    handles = [zl.attach_bypass(hooked.layers[0].attention.qkv, e) for e in entries]
    out_baked, out_hooked = _forward(baked, torch.float32), _forward(hooked, torch.float32)
    for _, handle in handles:
        handle.remove()
    assert torch.equal(_forward(hooked, torch.float32), untouched)
    assert not torch.equal(out_baked, untouched)
    assert torch.allclose(out_baked, out_hooked, atol=1e-5, rtol=1e-4)   # bake 与旁路同一条数学


def test_quantized_base_goes_bypass_not_bake(tmp_path):
    """量化权重（QuantizedTensor）不能 bake：走旁路挂钩，卸钩干净、int8 码全程未被改写。"""
    from comfy_kitchen import quantize_int8_rowwise
    from comfy_kitchen.tensor.base import QuantizedTensor

    from neolab.quant.mount import qt_from

    model = _model(dtype=torch.bfloat16)
    for blk in _blocks(model):
        w = blk.attention.qkv.weight.detach()
        qdata, scale = quantize_int8_rowwise(w.float())
        del blk.attention.qkv._parameters["weight"]
        blk.attention.qkv.weight = qt_from(qdata, scale, torch.bfloat16, convrot=False)
    assert isinstance(model.layers[0].attention.qkv.weight, QuantizedTensor)
    codes = {id(blk.attention.qkv.weight): blk.attention.qkv.weight.dequantize().float().clone()
             for blk in _blocks(model)}
    p = _write_lora(tmp_path / "zi_qbase.safetensors", _qkv_entries(rank=8))
    entries = zl.load_zimage_loras([{"path": str(p), "strength": 1.0}], dtype=torch.bfloat16)
    baseline = _forward(model)
    state = zl.apply_zimage_loras(model, entries)
    assert state["stats"]["bypass"] == 3 and state["stats"]["baked"] == 0
    assert all(e["mode"] == "bypass" for e in state["stats"]["entries"])
    assert len(model.layers[0].attention.qkv._forward_hooks) == 3
    assert len(model.layers[1].attention.qkv._forward_hooks) == 0
    assert len(model.noise_refiner[0].attention.qkv._forward_hooks) == 0
    out = _forward(model)
    assert torch.isfinite(out).all() and not torch.equal(out, baseline)
    zl.release_zimage_loras(model, state)
    assert all(len(blk.attention.qkv._forward_hooks) == 0 for blk in _blocks(model))
    for blk in _blocks(model):
        assert isinstance(blk.attention.qkv.weight, QuantizedTensor)
        assert torch.equal(blk.attention.qkv.weight.dequantize().float(),
                           codes[id(blk.attention.qkv.weight)])
    assert torch.equal(_forward(model), baseline)


# ---- 家族生命周期 + 状态面 ----

def test_family_apply_release_round_trip(tmp_path):
    """`apply_loras` 注入 -> 前向变、有限；`release_loras` 卸钩 + 还原 -> 前向逐位回基座。"""
    model = _model()
    path = _write_lora(tmp_path / "zi_family.safetensors", _qkv_entries(rank=8))
    req = SimpleNamespace(lora=[{"path": str(path), "strength": 0.8}])
    baseline = _forward(model)
    state = zf.apply_loras({"dit": model}, req, "cpu", torch.bfloat16)
    assert state["stats"]["targets"] == 3 and state["stats"]["baked"] == 3
    assert state["stats"]["sources"] == [Path(path).name]
    assert state["stats"]["forms"] == {"diffusers": 3}             # metrics.lora.forms 契约（写者档）
    assert state["stats"]["segmented"] == 3                         # 三条都走行切片进 attention.qkv
    assert {e["form"] for e in state["stats"]["entries"]} == {"diffusers"}
    out = _forward(model)
    assert torch.isfinite(out).all() and not torch.equal(out, baseline)
    zf.release_loras({"dit": model}, state, "cpu", torch.bfloat16)
    assert torch.equal(_forward(model), baseline)
    empty = zf.apply_loras({"dit": model}, SimpleNamespace(lora=[]), "cpu", torch.bfloat16)
    assert empty["stats"]["targets"] == 0 and not empty["hooks"] and not empty["restores"]


def test_release_is_idempotent_on_empty_state():
    """卸钩面吃掉空 state（采样侧 `finally` 的第二次 release 不许炸）：计数 0、无副作用。"""
    model = _model()
    out = _forward(model)
    assert zf.release_loras({"dit": model}, None, "cpu", torch.bfloat16) == {"hooks": 0, "restores": 0}
    assert zf.release_loras({"dit": model}, {}, "cpu", torch.bfloat16) == {"hooks": 0, "restores": 0}
    assert torch.equal(_forward(model), out)


def test_injection_opens_the_lora_board_and_caps():
    """三块板子与能力位：注入位进 ready、blocked 里不再提 LoRA、`capabilities.lora` 开。"""
    ready = zf.describe_ready()
    assert ready["lora_inject_ready"] is True
    assert ready["lora_detect"] is True and ready["lora_apply"] is True and ready["lora_release"] is True
    assert "lora_pairing" in ready["ready"] and "lora_width_enforce" in ready["ready"]
    assert "lora_injection" in ready["ready"]
    assert "apply_loras" not in ready["blocked"] and "release_loras" not in ready["blocked"]
    assert not [b for b in ready["blocked"] if "lora" in b]
    assert zf.NOT_READY_STAGE == "refiner_faces"
    assert "lora_injection_not_wired" not in ready["blockers"]
    assert "img2img_refiner_hires_inpaint" in ready["blockers"]
    assert zf.ZIMAGE.capabilities.lora is True and zf.ZIMAGE.capabilities.t2i is True
    assert callable(zf.ZIMAGE.apply_loras) and callable(zf.ZIMAGE.release_loras)


# ---- 宽度执法与失败面（全部显式，不静默）----

def test_slice_rows_rejects_widths_that_do_not_split():
    """段宽由基座行宽除出来（不写死 3840/11520）：切不进 3 段 = 显式 `lora_shape_mismatch`。"""
    entry = _entry("layers.0.attention.qkv.weight", torch.zeros(4, 8), torch.zeros(8, 4),
                   segments=3, segment_index=2)
    assert zl._slice_rows(entry, 24) == (16, 8)
    with pytest.raises(EngineError) as exc:
        zl._slice_rows(entry, 25)
    assert exc.value.code == "lora_shape_mismatch"


def test_failure_faces_are_explicit(tmp_path):
    """别族 LoRA / 无键 / rank 不符 / `.N` 折叠无档 / 条目非法 —— 全显式失败。"""
    moss = _write_lora(tmp_path / "zi_from_moss.safetensors",
                       {"layers.0.proj.q.weight": (torch.randn(4, DIM), torch.randn(DIM, 4))})
    with pytest.raises(EngineError) as exc:
        zl.load_zimage_loras([{"path": str(moss), "strength": 1.0}])
    assert exc.value.code == "lora_target_unsupported"          # `proj.*` 是 MOSS 的尾巴，不猜映射
    assert zl.lora_signature([k for k in read_header(moss) if k != "__metadata__"]) is False

    flux = _write_lora(tmp_path / "zi_from_flux.safetensors",
                       {"layers.0.img_attn.qkv.weight": (torch.randn(4, DIM), torch.randn(DIM, 4))})
    with pytest.raises(EngineError) as exc:
        zl.load_zimage_loras([{"path": str(flux), "strength": 1.0}])
    assert exc.value.code == "lora_target_unsupported"

    plain = tmp_path / "zi_plain.safetensors"
    save_file({"layers.0.attention.qkv.weight": torch.zeros(3 * DIM, DIM)}, str(plain))
    with pytest.raises(EngineError) as exc:
        zl.load_zimage_loras([{"path": str(plain), "strength": 1.0}])
    assert exc.value.code == "lora_key_unmapped"

    bad_rank = _write_lora(tmp_path / "zi_bad_rank.safetensors",
                           {"layers.0.attention.to_q.weight": (torch.randn(4, DIM), torch.randn(DIM, 8))})
    with pytest.raises(EngineError) as exc:
        zl.load_zimage_loras([{"path": str(bad_rank), "strength": 1.0}])
    assert exc.value.code == "lora_rank_mismatch"

    folded = _write_lora(tmp_path / "zi_folded.safetensors",
                         {"layers.0.attention.to_out.N.weight": (torch.randn(4, DIM), torch.randn(DIM, 4))})
    with pytest.raises(EngineError) as exc:
        zl.load_zimage_loras([{"path": str(folded), "strength": 1.0}])
    assert exc.value.code == "lora_target_unresolved"           # `.N` 只在签名层合法，装载要层号

    norm = _write_lora(tmp_path / "zi_qnorm.safetensors",
                       {"layers.0.attention.q_norm.weight": (torch.randn(4, 128), torch.randn(128, 4))})
    with pytest.raises(EngineError) as exc:
        zl.load_zimage_loras([{"path": str(norm), "strength": 1.0}])
    # q_norm 是 RMSNorm 权重（源端表里有、我们没有实测宽度档）：落 `unresolved`，不是硬编 128
    assert exc.value.code == "lora_target_unresolved"

    for item, code in (({"path": "", "strength": 1.0}, "lora_not_found"),
                       ({"path": str(tmp_path / "__nope__.safetensors"), "strength": 1.0},
                        "lora_not_found"),
                       ("x.safetensors", "lora_entry_invalid")):
        with pytest.raises(EngineError) as exc:
            zl.load_zimage_loras([item])
        assert exc.value.code == code


def test_out_of_range_layer_is_accounted_and_shape_mismatch_fails(tmp_path):
    """骨架里没有的落点 = `unmapped` 明账（不抛、不静默注入到别的层）；宽度不符 = 显式失败。"""
    p = _write_lora(tmp_path / "zi_oob.safetensors",
                    {f"layers.{LAYERS + 5}.attention.to_q.weight":
                     (torch.randn(4, DIM), torch.randn(DIM, 4))})
    state = zl.apply_zimage_loras(_model(),
                                  zl.load_zimage_loras([{"path": str(p), "strength": 1.0}]))
    assert state["stats"]["targets"] == 0 and len(state["stats"]["unmapped"]) == 1
    assert state["stats"]["entries"][0]["mode"] == "unmapped"
    assert state["stats"]["unmapped"][0]["param"] == "layers.7.attention.qkv.weight"

    bad = _write_lora(tmp_path / "zi_bad_width.safetensors",
                      {"layers.0.attention.to_q.weight": (torch.randn(4, DIM), torch.randn(DIM + 8, 4))})
    with pytest.raises(EngineError) as exc:
        zl.apply_zimage_loras(_model(),
                              zl.load_zimage_loras([{"path": str(bad), "strength": 1.0}],
                                                    dtype=torch.float32))
    assert exc.value.code == "lora_shape_mismatch"

    # 块外目标在合成小骨架上同理按基座宽度执法（真件宽度档与 dim 256 对不上 = 不猜）
    glob = _write_lora(tmp_path / "zi_global_apply.safetensors",
                       {"cap_embedder.1": (torch.zeros(2, zk.ZIMAGE_CAP_FEAT_DIM),
                                           torch.zeros(zk.ZIMAGE_DIM, 2))})
    with pytest.raises(EngineError) as exc:
        zl.apply_zimage_loras(_model(),
                              zl.load_zimage_loras([{"path": str(glob), "strength": 1.0}],
                                                    dtype=torch.float32))
    assert exc.value.code == "lora_shape_mismatch"


# ---- 真件侧验收（disk，无 gpu）：注入键表对真骨架 / 真 LoRA 装载展开 ----

@pytest.mark.disk
def test_targets_table_resolves_on_the_real_dit_skeleton():
    """注入键表逐条能在真件反解的骨架上解析（meta 构图，不实体化 12GB 权重）。"""
    if not DIT_BF16.is_file():
        pytest.skip(f"基模不在本机：{DIT_BF16}")
    model, arch = zdit.build_z_image_dit(zdit.zimage_dit_shapes(DIT_BF16))
    params = zl.zimage_lora_targets(arch["layers"], arch["noise_refiners"])
    assert params and all(p.endswith(".weight") for p in params)
    assert len(params) == len(set(params))
    # 表里带拆开形 / 改名形（`to_q/to_k/to_v` 与 `to_out.0`）：真骨架是融合形，那批键由注入刀
    # 折进融合键（`ZIMAGE_LORA_MERGE` / `ZIMAGE_LORA_RENAME`），骨架上不单独存在
    blocks = arch["layers"] + 2 * arch["noise_refiners"]
    alt = set(zk.ZIMAGE_LORA_MERGE) | set(zk.ZIMAGE_LORA_RENAME)
    core = [p for p in params if not any(f".{t}." in p for t in alt)]
    split = [p for p in params if ".attention.to_" in p]
    # 6 条主干位 x（主干 + noise_refiner）+ 5 条 x context_refiner（骨架 modulation=False
    # -> 它的 adaLN 位不进表）+ 块外 6 条
    modless = arch["context_refiners"]
    assert len(core) == 6 * (blocks - modless) + 5 * modless + len(zk.ZIMAGE_LORA_GLOBAL_TARGETS)
    assert len(split) == 4 * blocks
    missing = [p for p in core if zl._resolve(model, p) is None]
    assert missing == [], missing[:3]
    assert all(zl._resolve(model, p) is None for p in split[:8])
    # `context_refiner` 的骨架 modulation=False -> 没有 adaLN 注入位（表里不许出现）
    assert not [p for p in params if p.startswith("context_refiner.") and "adaLN" in p]
    assert any(p.startswith("noise_refiner.") and "adaLN" in p for p in params)
    # 段序落点在真骨架上就是融合键（拆开形没有独立模块，行切三段是唯一的落法）
    assert zl._resolve(model, "layers.0.attention.qkv.weight") is model.layers[0].attention.qkv
    assert tuple(model.layers[0].attention.qkv.weight.shape) == (3 * zk.ZIMAGE_DIM, zk.ZIMAGE_DIM)
    assert zl._resolve(model, "layers.0.attention.to_q.weight") is None


@pytest.mark.disk
def test_real_loras_expand_onto_the_fused_table(limit=3):
    """真件 LoRA 全量装载展开：落点 = 融合键 + 段号，宽度逐条对表，scale 在窗口内。"""
    if not LORA_DIR.is_dir():
        pytest.skip(f"LoRA 目录不在本机：{LORA_DIR}")
    picked = []
    for path in sorted(LORA_DIR.rglob("*.safetensors")):
        rep = zl.read_zimage_lora_header(path)
        if (rep["signature"] and rep["pairs"] and rep["mapped"] == rep["pairs"]
                and rep["pairs"] <= 400 and not rep["width_mismatch"]):
            picked.append((path, rep))
        if len(picked) >= limit:
            break
    assert picked, f"{LORA_DIR} 没有可整发映射的真件 LoRA"
    seen_forms = set()
    for path, rep in picked:
        entries = zl.load_zimage_loras([{"path": str(path), "strength": 1.0}])
        assert len(entries) == rep["pairs"], path.name
        assert all(e["param"].endswith(".weight") and e["rank"] > 0 for e in entries)
        assert all(-2.0 <= e["scale"] <= 2.0 for e in entries), path.name
        assert all(e["layer"] is None or e["layer"] >= 0 for e in entries)
        seg = sum(1 for e in entries if e["fused"] == "attention.qkv")
        assert seg == rep["fused_targets"].get("attention.qkv", 0), path.name
        assert all(e["segments"] == 3 for e in entries if e["fused"] == "attention.qkv")
        assert all(e["segments"] == 1 and e["segment_index"] == 0
                   for e in entries if not e["fused"])
        assert {e["target"] for e in entries} <= set(zl.ZIMAGE_LORA_WIDTH)
        seen_forms.update(e["form"] for e in entries)
    assert seen_forms <= {"diffusers", "comfy", "kohya", "lokr"}
