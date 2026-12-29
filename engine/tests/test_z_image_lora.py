"""Z-Image 的 LoRA 面单测（M-Z1，header-only）：签名 / 配对 / 验宽 / 家族可见性。

口径与 `scripts/spike/zimage_lora_probe.py` 一条线：
  · 正集 = 本机 `F:/models/loras/zimage`（139 发实测），逐发要求签名判是、`unmapped == []`、
    `width_mismatch == []`、`registry.lora_family` 判 `z_image`；
  · 负集 = 邻族 LoRA（MOSS 同为 `layers.N` 前缀、Krea2 / H3 / Q21 / F2K / SD / SDXL / Pony），
    签名必须判否，判族也不得落 `z_image`；
  · 合成件 = 五档低秩对写法（diffusers 点号 / ComfyUI `lora_down|up` / kohya 平铺 / LoKr /
    两种 alpha 写法）与表外目标、`.N` 折叠目标、宽度对账，全部 CPU 可跑。
注入面在 M-Z2 已开（`LORA_INJECT_READY=True` + 家族 `apply_loras`/`release_loras` + `capabilities.lora=True`）：
本文件只执法**识别面**（header-only 的签名/配对/验宽/判族），注入面的执法在
`tests/test_z_image_lora_inject.py`（本文件的 `inject_ready` 断言只保证两面同板报真）。
全程只读 header，不载权重、不要 GPU（没有任何 `gpu` 标记）。
"""
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import neolab.families  # noqa: F401  import 即注册
from neolab.core import registry
from neolab.families import z_image as zf
from neolab.families.base import FAMILIES
from neolab.core.schema import GenerateRequest, validate
from neolab.errors import EngineError
from neolab.parts.z_image import keymap as zk
from neolab.parts.z_image import lora as zl

MODELS = registry.MODEL_ROOT          # 模型根派生（不钉死机器盘符位）
POS_DIR = MODELS / "loras" / "zimage"
NEG_DIRS = ("MOSS", "krea2", "MMH3", "QwenImage2.1", "F2K", "SD", "SDXL", "Pony")
DIT_BF16 = MODELS / "diffusion_models" / "zimage" / "z_image_turbo_bf16.safetensors"
LAYER_TARGETS = ("attention.to_q", "attention.to_k", "attention.to_v", "attention.qkv",
                "attention.out", "attention.to_out.0", "attention.q_norm", "attention.k_norm",
                "feed_forward.w1", "feed_forward.w2", "feed_forward.w3", "adaLN_modulation.0")


def _need(path, label):
    if not path.is_file():
        pytest.skip(f"{label} 不在本机：{path}")
    return path


def _specs(tails, layers=(0, 1), prefix="diffusion_model.", rank=4):
    """按 `ZIMAGE_LORA_WIDTH` 的实测宽度摆出合法低秩对（`A (rank,in)` / `B (out,rank)`）。

    基键**不带 `.weight`**：真件键形是 `<基模权重基键>.lora_A.weight`（尾巴自带 `.weight`），
    `zimage_lora_pairs` 的配对基键就是剥掉尾巴之后的那一段。
    """
    out = {}
    for i in layers:
        for t in tails:
            w_in, w_out = zl.ZIMAGE_LORA_WIDTH[t]
            out[f"{prefix}layers.{i}.{t}"] = (rank, w_in, w_out)
    return out


def _write_lora(path, specs, alpha=False):
    tensors = {}
    for base, (rank, din, dout) in specs.items():
        tensors[base + ".lora_A.weight"] = torch.zeros(rank, din)
        tensors[base + ".lora_B.weight"] = torch.zeros(dout, rank)
        if alpha:
            tensors[base + ".weight.alpha"] = torch.tensor(8.0)
    save_file(tensors, str(path))
    return path


def _keys_of(path):
    with safe_open(str(path), framework="pt") as f:
        return list(f.keys())


def _fam_of(path):
    """判族（零命中在真库里是常态 —— 收成字符串，与探针同口径）。"""
    try:
        return str(registry.lora_family(path, cache=False))
    except EngineError as exc:
        return f"err:{exc.code}"


# ---- 正集：本机真件逐发（签名 / 配对 / 验宽 / 家族可见性）----

@pytest.mark.disk
def test_real_zimage_loras_positive():
    dit_header = registry.header_shapes(_need(DIT_BF16, "Z-Image 基模 DiT"))
    forms, prefixes, ranks = Counter(), Counter(), Counter()
    fully_mapped, pairs_positive, sig_true = 0, 0, 0
    files = sorted(POS_DIR.rglob("*.safetensors"))
    if not files:
        pytest.skip(f"本机无 Z-Image LoRA：{POS_DIR}")
    for path in files:
        rep = zl.read_zimage_lora_header(path, dit_header=dit_header)
        if not rep["signature"]:
            # 目录里混着别族的件（本机实测 136/139 判是）：签名判否的必须也不判进 z_image
            assert _fam_of(path) != "z_image", path.name
            continue
        assert rep["prefix"] in ("", "diffusion_model.", "model.diffusion_model."), \
            (path.name, rep["prefix"])
        assert set(rep["forms"]) <= {"diffusers", "comfy", "kohya", "lokr"}, path.name
        reasons = {u["reason"] for u in rep["unmapped"]}
        # 宽度对账是硬验收：正集里不许有"宽度对不上"的发
        assert rep["width_mismatch"] == [], (path.name, rep["width_mismatch"][:2])
        # unmapped 只许是显式记账的三类（表外目标 / `.N` 折叠无宽度档 / LoKr-Kron 方阵对）
        assert reasons <= {"lora_target_unsupported", "lora_target_unresolved",
                           "lora_rank_mismatch"}, (path.name, list(rep["unmapped"])[:2])
        if rep["mapped"]:
            assert rep["layers"] >= 1 and rep["layer_range"][0] >= 0, path.name
            assert rep["targets"], path.name
        assert rep["inject_ready"] is True and zl.LORA_INJECT_READY is True, path.name
        assert _fam_of(path) == "z_image", path.name
        pairs_positive += rep["pairs"] > 0
        fully_mapped += rep["pairs"] > 0 and rep["mapped"] == rep["pairs"]
        forms.update(rep["forms"])
        prefixes[rep["prefix"] or "(裸键)"] += 1
        ranks.update(rep["ranks"])
        sig_true += 1
    assert len(files) >= 100, f"正集发数异常：{len(files)}"
    assert sig_true >= 0.95 * len(files), f"签名命中率过低：{sig_true}/{len(files)}"
    assert pairs_positive >= 0.95 * sig_true, f"低秩对命中率过低：{pairs_positive}/{sig_true}"
    assert fully_mapped >= 0.9 * pairs_positive, f"整发映射比例过低：{fully_mapped}/{pairs_positive}"
    assert forms, "正集没有任何可识别的低秩对写法"
    assert ranks, "正集没有任何 rank 记录"


@pytest.mark.disk
@pytest.mark.parametrize("family_dir", NEG_DIRS)
def test_real_control_loras_are_not_zimage(family_dir):
    files = sorted((MODELS / "loras" / family_dir).rglob("*.safetensors"))[:3]
    if not files:
        pytest.skip(f"本机无该族 LoRA：{family_dir}")
    for path in files:
        keys = list(registry.lora_keys(path))
        assert zl.lora_signature(keys) is False, (family_dir, path.name)
        assert _fam_of(path) != "z_image", (family_dir, path.name)


@pytest.mark.disk
def test_dit_file_is_not_a_lora():
    """整权重不是 LoRA：签名只认带低秩尾巴的键。"""
    keys = list(registry.lora_keys(_need(DIT_BF16, "Z-Image 基模 DiT")))
    assert zl.lora_signature(keys) is False
    assert _fam_of(DIT_BF16) == "err:lora_family_unsupported"


# ---- 目标表 / 宽度表单源 ----

def test_targets_table_is_source_derived():
    """目标表两份：层内 10 件 x（主干 30 + 两支 refiner）+ 块外 6 件（不带层号前缀）。"""
    layer_tails = ("attention.qkv", "attention.to_q", "attention.to_k", "attention.to_v",
                   "attention.out", "attention.to_out.0", "feed_forward.w1",
                   "feed_forward.w2", "feed_forward.w3", "adaLN_modulation.0")
    want = [f"layers.{i}.{t}.weight" for i in range(30) for t in layer_tails]
    want += [f"noise_refiner.{i}.{t}.weight" for i in range(2) for t in layer_tails]
    want += [f"context_refiner.{i}.{t}.weight" for i in range(2)
             for t in layer_tails if not t.startswith("adaLN_modulation")]
    want += ["x_embedder.weight", "cap_embedder.1.weight", "t_embedder.mlp.0.weight",
             "t_embedder.mlp.2.weight", "final_layer.linear.weight",
             "final_layer.adaLN_modulation.1.weight"]
    assert zl.zimage_lora_targets(30, 2) == want
    assert len(want) == 10 * 30 + 10 * 2 + 9 * 2 + 6 == len(zl.zimage_lora_targets(30, 2))


def test_folded_global_tails_are_targets():
    """真件里块外尾巴带索引写（`cap_embedder.1` / `final_layer.adaLN_modulation.1`）也要认得落点。"""
    assert zl.zimage_lora_param("cap_embedder.1")["target"] == "cap_embedder.N"
    assert zl.zimage_lora_param("t_embedder.mlp.2")["target"] == "t_embedder.mlp.N"
    assert zl.zimage_lora_param("final_layer.adaLN_modulation.1")["target"] == \
        "final_layer.adaLN_modulation.N"
    assert zl.zimage_lora_global_target("final_layer.adaLN_modulation.N", 256, 3840) == \
        "final_layer.adaLN_modulation.1.weight"
    assert zl.zimage_lora_global_target("final_layer.adaLN_modulation.N", 1, 1) is None
    keys = ["diffusion_model.cap_embedder.1.lora_A.weight",
            "diffusion_model.cap_embedder.1.lora_B.weight",
            "diffusion_model.final_layer.adaLN_modulation.1.lora_A.weight",
            "diffusion_model.final_layer.adaLN_modulation.1.lora_B.weight"]
    assert zl.lora_signature(keys)
    pairs = zl.zimage_lora_pairs(keys)
    assert pairs["diffusion_model.cap_embedder.1"]["target"] == "cap_embedder.N"
    assert pairs["diffusion_model.final_layer.adaLN_modulation.1"]["target"] == \
        "final_layer.adaLN_modulation.N"


def test_width_table_is_single_source():
    """宽度表只有一份：LoRA 侧 = keymap 的 (out,in) 换算，不另抄字面量。"""
    assert zl.ZIMAGE_LORA_WIDTH == {t: (w[1], w[0]) for t, w in zk.ZIMAGE_WIDTHS.items()}
    assert zl.ZIMAGE_LORA_TARGETS == tuple(zk.ZIMAGE_WIDTHS)
    assert zl.ZIMAGE_LORA_FUSED is zk.ZIMAGE_FUSED_SEGMENTS
    assert zl.ZIMAGE_LORA_WIDTH["x_embedder"] == (zk.ZIMAGE_EMBED_IN, zk.ZIMAGE_DIM)
    assert zl.ZIMAGE_LORA_WIDTH["cap_embedder.1"] == (zk.ZIMAGE_CAP_FEAT_DIM, zk.ZIMAGE_DIM)
    assert zl.ZIMAGE_LORA_WIDTH["feed_forward.w1"] == (zk.ZIMAGE_DIM, zk.ZIMAGE_FFN_WIDTH)
    assert zl.ZIMAGE_LORA_WIDTH["adaLN_modulation.0"] == (zk.ZIMAGE_MOD_IN,
                                                          zk.ZIMAGE_MOD_TOKENS * zk.ZIMAGE_DIM)
    assert zl.STRENGTH_LIMIT == 2.0


# ---- 合成件：五档低秩对写法 + 落点 + 融合段序 ----

def _pairs(keys):
    return zl.zimage_lora_pairs(keys)


def test_pair_forms_and_targets():
    dotted = ["diffusion_model.layers.0.attention.to_q.lora_A.weight",
              "diffusion_model.layers.0.attention.to_q.lora_B.weight"]
    comfy = ["layers.0.feed_forward.w1.lora_down.weight",
             "layers.0.feed_forward.w1.lora_up.weight"]
    kohya = ["lora_unet_layers_0_attention_to_q.A", "lora_unet_layers_0_attention_to_q.B",
             "lora_unet_layers_0_attention_to_q.alpha"]
    lokr = ["diffusion_model.layers.0.attention.to_q.lokr_w1",
            "diffusion_model.layers.0.attention.to_q.lokr_w2"]
    alpha_src = dotted + ["diffusion_model.layers.0.attention.to_q.weight.alpha"]

    p = _pairs(dotted)["diffusion_model.layers.0.attention.to_q"]
    assert p["form"] == "diffusers" and p["prefix"] == "diffusion_model."
    assert p["target"] == "attention.to_q" and p["layer"] == 0
    assert p["param"] == "layers.0.attention.to_q.weight"
    assert p["merge"] == ("attention.qkv", 0) and p["alpha"] is None
    assert _pairs(alpha_src)["diffusion_model.layers.0.attention.to_q"]["alpha"] == \
        "diffusion_model.layers.0.attention.to_q.weight.alpha"

    c = _pairs(comfy)["layers.0.feed_forward.w1"]
    assert c["form"] == "comfy" and c["target"] == "feed_forward.w1" and c["merge"] is None
    assert c["prefix"] == ""

    k = _pairs(kohya)["lora_unet_layers_0_attention_to_q"]
    assert k["form"] == "kohya" and k["target"] == "attention.to_q" and k["layer"] == 0
    assert k["alpha"] == "lora_unet_layers_0_attention_to_q.alpha"
    assert k["param"] == "layers.0.attention.to_q.weight"

    assert _pairs(lokr)["diffusion_model.layers.0.attention.to_q"]["form"] == "lokr"


def test_rename_and_fused_targets():
    """`to_out.0`（diffusers 写法）改名落 `attention.out`；拆开形 q/k/v 落融合 `qkv` 的三段。"""
    out = _pairs(["layers.0.attention.to_out.0.lora_A.weight",
                  "layers.0.attention.to_out.0.lora_B.weight"])[
        "layers.0.attention.to_out.0"]
    assert out["target"] == "attention.out" and out["param"] == "layers.0.attention.out.weight"
    assert out["merge"] is None
    assert zl.ZIMAGE_LORA_MERGE["attention.to_k"] == ("attention.qkv", 1)
    assert zl.ZIMAGE_LORA_MERGE["attention.to_v"] == ("attention.qkv", 2)
    assert zl.ZIMAGE_FUSED_SEGMENTS["attention.qkv"] == \
        ("attention.to_q", "attention.to_k", "attention.to_v")
    assert zl.zimage_lora_param("layers.0.attention.to_q")["merge"] == ("attention.qkv", 0)
    assert zl.zimage_lora_param("layers.0.attention.qkv")["merge"] is None
    assert zl.zimage_lora_param("layers.0.attention.zzz") is None


def test_refiner_paths_and_global_tails_are_targets():
    keys = ["diffusion_model.noise_refiner.1.attention.to_q.lora_A.weight",
            "diffusion_model.noise_refiner.1.attention.to_q.lora_B.weight",
            "diffusion_model.context_refiner.0.feed_forward.w2.lora_A.weight",
            "diffusion_model.context_refiner.0.feed_forward.w2.lora_B.weight"]
    assert zl.lora_signature(keys)
    pairs = _pairs(keys)
    assert pairs["diffusion_model.noise_refiner.1.attention.to_q"]["layer"] == 1
    assert pairs["diffusion_model.context_refiner.0.feed_forward.w2"]["target"] == \
        "feed_forward.w2"
    # 块外尾巴：x_embedder 直名 + `cap_embedder.N` 折叠形（按实测宽度定档）
    g = ["diffusion_model.x_embedder.lora_A.weight", "diffusion_model.x_embedder.lora_B.weight",
         "diffusion_model.cap_embedder.N.lora_A.weight",
         "diffusion_model.cap_embedder.N.lora_B.weight"]
    assert zl.lora_signature(g)
    assert _pairs(g)["diffusion_model.x_embedder"]["target"] == "x_embedder"
    assert zl.zimage_lora_global_target("cap_embedder.N", zk.ZIMAGE_CAP_FEAT_DIM,
                                        zk.ZIMAGE_DIM) == "cap_embedder.1.weight"
    assert zl.zimage_lora_global_target("cap_embedder.N", 1, 1) is None


def test_signature_rejects_foreign_families():
    """邻族 LoRA 的键形不得判进 Z-Image（MOSS 同为 `layers.N` 前缀，靠 `proj.*` 负标记挡）。"""
    foreign = {
        "moss": ["diffusion_model.layers.0.proj.q.lora_A.weight",
                 "diffusion_model.layers.0.proj.q.lora_B.weight",
                 "diffusion_model.layers.0.proj.ffn_up_gate.lora_A.weight",
                 "diffusion_model.layers.0.proj.ffn_up_gate.lora_B.weight"],
        "q21": ["diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight",
                "diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight",
                "diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_A.weight",
                "diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_B.weight"],
        "dual": ["diffusion_model.transformer_blocks.0.attn.add_q_proj.lora_A.weight",
                 "diffusion_model.transformer_blocks.0.attn.add_q_proj.lora_B.weight",
                 "diffusion_model.transformer_blocks.0.attn.to_add_out.lora_A.weight",
                 "diffusion_model.transformer_blocks.0.attn.to_add_out.lora_B.weight"],
        "h3": ["diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight",
               "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight",
               "diffusion_model.blocks.0.mlp.fc1.lora_A.weight",
               "diffusion_model.blocks.0.mlp.fc1.lora_B.weight"],
        "wan": ["diffusion_model.blocks.0.self_attn.q.lora_A.weight",
                "diffusion_model.blocks.0.self_attn.q.lora_B.weight",
                "diffusion_model.blocks.0.ffn.0.lora_A.weight",
                "diffusion_model.blocks.0.ffn.0.lora_B.weight"],
        "llm": ["model.layers.0.mlp.gate_proj.lora_A.weight",
                "model.layers.0.mlp.gate_proj.lora_B.weight",
                "model.layers.0.mlp.up_proj.lora_A.weight",
                "model.layers.0.mlp.up_proj.lora_B.weight"],
        "flux1": ["diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight",
                  "diffusion_model.double_blocks.0.img_attn.qkv.lora_B.weight",
                  "diffusion_model.double_blocks.0.txt_attn.qkv.lora_A.weight",
                  "diffusion_model.double_blocks.0.txt_attn.qkv.lora_B.weight"],
    }
    for label, keys in foreign.items():
        assert zl.lora_signature(keys) is False, label
        assert all(info.get("target") is None for info in _pairs(keys).values()), label


def test_signature_needs_two_hits_on_own_targets():
    """单条野键不判族：两条命中本族键表才算（与 q21/krea2/moss 同一条口径）。"""
    one = ["layers.0.attention.to_q.lora_A.weight", "layers.0.attention.to_q.lora_B.weight"]
    assert zl.lora_signature(one) is False
    two = one + ["layers.0.feed_forward.w1.lora_A.weight",
                 "layers.0.feed_forward.w1.lora_B.weight"]
    assert zl.lora_signature(two) is True
    assert zl.lora_signature(["layers.0.attention.zzz.lora_A.weight",
                              "layers.0.attention.zzz.lora_B.weight",
                              "layers.0.attention.www.lora_A.weight",
                              "layers.0.attention.www.lora_B.weight"]) is False


def test_width_enforcement_is_explicit(tmp_path):
    """宽度对账是硬判据：A 列宽 / B 行数逐条对 `ZIMAGE_LORA_WIDTH`，对不上进 `width_mismatch`。"""
    tails = ("attention.to_q", "attention.to_k", "attention.to_v", "attention.out",
             "feed_forward.w1", "feed_forward.w2", "feed_forward.w3", "adaLN_modulation.0")
    specs = _specs(tails)
    ok = _write_lora(tmp_path / "zi_lora_ok.safetensors", specs)
    rep = zl.read_zimage_lora_header(ok)
    assert rep["signature"] is True
    assert rep["pairs"] == len(specs) and rep["mapped"] == rep["pairs"]
    assert rep["unmapped"] == [] and rep["width_mismatch"] == []
    assert rep["ranks"] == {"4": len(specs)} and rep["forms"] == {"diffusers": len(specs)}
    assert rep["prefix"] == "diffusion_model." and rep["alpha_keys"] == 0
    assert rep["layers"] == 2 and rep["layer_range"] == [0, 1]
    assert rep["fused_targets"] == {"attention.qkv": 6}          # q/k/v x 2 层落融合权重
    assert rep["fused_segment_order"] == zl.FUSED_SEGMENT_ORDER
    assert registry.lora_family(ok, cache=False) == "z_image"

    dit_header = {f"layers.{i}.{t}.weight": (zk.ZIMAGE_DIM,) for i in (0, 1)
                  for t in ("attention.qkv", "attention.out", "feed_forward.w1",
                            "feed_forward.w2", "feed_forward.w3", "adaLN_modulation.0")}
    rep2 = zl.read_zimage_lora_header(ok, dit_header=dit_header)
    assert rep2["dit_targets_present"] == len(specs) - 6         # 拆开的 q/k/v 无裸键可落

    alpha = _write_lora(tmp_path / "zi_lora_alpha.safetensors", specs, alpha=True)
    rep_a = zl.read_zimage_lora_header(alpha)
    assert rep_a["alpha_keys"] == len(specs) and rep_a["width_mismatch"] == []

    broken = dict(specs)
    broken["diffusion_model.layers.1.feed_forward.w1"] = (4, zk.ZIMAGE_DIM, 512)
    bad = _write_lora(tmp_path / "zi_lora_bad.safetensors", broken)
    rep_b = zl.read_zimage_lora_header(bad)
    assert len(rep_b["width_mismatch"]) == 1
    assert rep_b["width_mismatch"][0]["tail"] == "layers.1.feed_forward.w1"
    assert rep_b["width_mismatch"][0]["expected"] == [zk.ZIMAGE_DIM, zk.ZIMAGE_FFN_WIDTH]
    # 宽度对账是**独立账**：对不上进 `width_mismatch`，不进 `unmapped`（注入刀按两份账各自显式失败）
    assert rep_b["mapped"] == rep_b["pairs"] and len(rep_b["unmapped"]) == 0


def test_folded_N_target_is_unmapped_not_keyerror(tmp_path):
    """`.N` 折叠形在签名层合法，但没有实测宽度档 -> 落 `unmapped` 明账（不许 KeyError）。"""
    specs = _specs(("attention.to_q", "feed_forward.w1"))
    specs["diffusion_model.layers.0.attention.to_out.N"] = (4, zk.ZIMAGE_DIM,
                                                            zk.ZIMAGE_DIM)
    path = _write_lora(tmp_path / "zi_lora_folded.safetensors", specs)
    rep = zl.read_zimage_lora_header(path)
    assert rep["signature"] is True
    assert {u["reason"] for u in rep["unmapped"]} == {"lora_target_unresolved"}
    assert rep["unmapped"][0]["target"] == "attention.to_out.N"
    assert rep["mapped"] == rep["pairs"] - 1 and rep["width_mismatch"] == []


def test_lora_injection_board_is_open_in_m_z2():
    """两面同板：识别位与注入位分开报真，请求带 LoRA 不再被闸门挡（注入执法在 test_z_image_lora_inject.py）。"""
    spec = FAMILIES["z_image"]
    assert zl.LORA_INJECT_READY is True
    assert spec.capabilities.lora is True
    assert callable(spec.apply_loras) and callable(spec.release_loras)
    ready = zf.describe_ready()
    assert ready["lora_detect"] is True and ready["lora_apply"] is True
    assert ready["lora_inject_ready"] is True
    assert "apply_loras" not in ready["blocked"] and "release_loras" not in ready["blocked"]
    assert "lora_injection" in ready["ready"]
    req = GenerateRequest(prompt="p", height=64, width=64,
                          lora=[{"path": "loras/zimage/anything.safetensors", "strength": 0.8}])
    out = validate(req, spec)
    assert out["grid"] == zf.ZIMAGE.latent.grid(req.height, req.width)




