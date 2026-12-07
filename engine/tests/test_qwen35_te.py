"""Qwen3.5 条件塔的无盘单测（M10c）：参图合同 + profile 逐位对账 + 模板/截断 + 抽头负例。

真件装载与真前向在 `tests/test_moss_te.py`（`disk` 标记）。这一份钉的是**不需要权重**的六件事：
  · `te_param_keys` 与 transformers 原生 `Qwen3_5TextModel` 的参图**逐位同**（小骨架实测）
    —— 参图名错一个，装载就是"缺键"或"多余键"，条件就装不出来；
  · 文件键形是 `model.language_model.layers.<n>.*`（`layers.` 是实读的），映射剥前缀后落裸参名；
  · 全/线性层交替由 header 实测（`full_attention_interval=4` → 3,7,...）；
  · 两条 profile（官方值头 16 / 本机值头 32）各自逐位干净，`auto` 只放行"恰好命中一个"，
    命中 0 个与命中 2 个都显式拒（歧义不猜、谁都不像也不猜）；
  · tokenizer 合同：模板逐字、空 prompt 回落 `" "`、硬截断 4096；
  · 负例：条件宽只有 4096 一位，35 条层 taps 拼接（143360）在逐位对账里直接现形。
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import neolab.engine.families  # noqa: E402 F401  import 即注册
from neolab.engine.families import moss as moss_family  # noqa: E402
from neolab.errors import EngineError  # noqa: E402
from neolab.parts.moss import qwen35 as q35  # noqa: E402
from neolab.parts.moss import te as moss_te  # noqa: E402

C = moss_te.MOSS_TE_CONSTANTS
OFFICIAL = moss_te.MOSS_TE_PROFILE_OFFICIAL
LOCAL = moss_te.MOSS_TE_PROFILE_LOCAL_QWEN35_9B


def _hdr(n=8, value_heads=None, hidden=None, extra=None, drop=None):
    """合成 v5 布局 header（默认官方档宽度；形状只用于对账，不建张量）。

    `value_heads` 是两条 profile 之间唯一变化的那一位（官方 16 / 本机 32）；
    `extra` / `drop` 用来钉执法分支（视觉塔键、sidecar、缺层）。
    """
    vh = C["linear_num_value_heads"] if value_heads is None else value_heads
    hd = C["hidden_size"] if hidden is None else hidden
    h = {"model.language_model.embed_tokens.weight": [C["vocab_size"], hd],
         "model.language_model.norm.weight": [hd]}
    qkv = (2 * C["linear_num_key_heads"] * C["linear_key_head_dim"]
           + vh * C["linear_value_head_dim"])
    ffn = C["intermediate_size"]
    for i in range(n):
        p = f"model.language_model.layers.{i}."
        h[p + "input_layernorm.weight"] = [hd]
        h[p + "post_attention_layernorm.weight"] = [hd]
        h[p + "mlp.gate_proj.weight"] = [ffn, hd]
        h[p + "mlp.up_proj.weight"] = [ffn, hd]
        h[p + "mlp.down_proj.weight"] = [hd, ffn]
        if (i + 1) % C["full_attention_interval"] == 0:
            h[p + "self_attn.q_proj.weight"] = [C["num_attention_heads"] * C["head_dim"] * 2, hd]
            h[p + "self_attn.k_proj.weight"] = [C["num_key_value_heads"] * C["head_dim"], hd]
            h[p + "self_attn.v_proj.weight"] = [C["num_key_value_heads"] * C["head_dim"], hd]
            h[p + "self_attn.o_proj.weight"] = [hd, hd]
            h[p + "self_attn.q_norm.weight"] = [C["head_dim"]]
            h[p + "self_attn.k_norm.weight"] = [C["head_dim"]]
        else:
            h[p + "linear_attn.in_proj_qkv.weight"] = [qkv, hd]
            h[p + "linear_attn.in_proj_z.weight"] = [vh * C["linear_value_head_dim"], hd]
            h[p + "linear_attn.in_proj_b.weight"] = [vh, hd]
            h[p + "linear_attn.in_proj_a.weight"] = [vh, hd]
            h[p + "linear_attn.conv1d.weight"] = [qkv, 1, C["linear_conv_kernel_dim"]]
            h[p + "linear_attn.out_proj.weight"] = [hd, vh * C["linear_value_head_dim"]]
            h[p + "linear_attn.norm.weight"] = [C["linear_value_head_dim"]]
            h[p + "linear_attn.A_log"] = [vh]
            h[p + "linear_attn.dt_bias"] = [vh]
    for k, v in (extra or {}).items():
        h[k] = list(v)
    for k in (drop or ()):
        h.pop(k, None)
    return h


def _tiny_cfg():
    """4 层小骨架（3 线性 + 1 全注意力）：参图合同与真前向用的最小塔。

    `vocab_size` 用真词表 248320：pad id 248044 必须落在词表内（否则 pad 位在嵌入表越界），
    小骨架才能跑真 forward。hidden 32 / 4 层的嵌入表 = 31.8 MB，CPU 上无成本。
    """
    return {"vocab_size": 248320, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 16, "full_attention_interval": 4, "attn_output_gate": True,
            "attention_bias": False, "attention_dropout": 0.0, "hidden_act": "silu",
            "rms_norm_eps": 1e-6, "tie_word_embeddings": False, "pad_token_id": 0,
            "eos_token_id": 0, "mask_token_id": 1, "image_token_id": 2,
            "vision_start_token_id": 3, "vision_end_token_id": 4,
            "linear_conv_kernel_dim": 4, "linear_num_key_heads": 2, "linear_key_head_dim": 16,
            "linear_num_value_heads": 2, "linear_value_head_dim": 16,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000.0,
                                "partial_rotary_factor": 1.0, "mrope_interleaved": True,
                                "mrope_section": [5, 5, 6]},
            "use_cache": False, "profile": "unit_test"}


class _FakeTok:
    """按字符出 id 的假 tokenizer（只测模板/截断/回落，不碰词表文件）；记下最后一次输入的文本。"""

    def __init__(self):
        self.last = None

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False, "qwen2 系钉死 add_special_tokens=False"
        self.last = text
        return {"input_ids": [ord(c) for c in text]}


def _materialize(model, dtype=torch.float32):
    """把 meta 骨架的参数换成 CPU 真参数（小骨架专用：装载器真件走的是流式落参，不是这一条）。"""
    for mod in model.modules():
        for name, p in list(mod._parameters.items()):
            if p is not None and p.is_meta:
                mod._parameters[name] = torch.nn.Parameter(torch.zeros(tuple(p.shape), dtype=dtype),
                                                           requires_grad=p.requires_grad)
    return model


# ---- 参图合同：te_param_keys 与原生骨架逐位同 --------------------------------------- #

def test_param_keys_match_native_skeleton():
    cfg = _tiny_cfg()
    model = q35.build_qwen35_template(cfg, device="cpu", dtype=torch.float32)
    assert sorted(n for n, _ in model.named_parameters()) == sorted(moss_te.te_param_keys(cfg))


def test_tiny_skeleton_forward_shape():
    cfg = _tiny_cfg()
    model = _materialize(q35.build_qwen35_template(cfg, device="cpu", dtype=torch.float32)).eval()
    tok = _FakeTok()
    ctx, mask, ids, pad = q35.encode_moss_cond(model, tok, ["ab", "abcd"],
                                               device="cpu", dtype=torch.float32)
    # 假 tokenizer 一字一 id：批宽 = 模板串长（模板本身占大头，prompt 只占 2/4 位）
    l0, l1 = len(moss_te.moss_te_prompt("ab")), len(moss_te.moss_te_prompt("abcd"))
    assert ctx.shape == (2, l1, cfg["hidden_size"]) and l1 > l0
    assert mask[0, :l0].all() and not mask[0, l0:].any() and mask[1].all()
    assert ids[0, l0:].tolist() == [pad] * (l1 - l0)
    assert pad == moss_te.MOSS_TE_TOKENIZER["pad_id"]
    assert torch.isfinite(ctx).all()
    out = model(input_ids=ids, attention_mask=mask,
                position_ids=torch.arange(l1).unsqueeze(0).expand(2, -1), use_cache=False)
    assert out.last_hidden_state.shape == (2, l1, cfg["hidden_size"])
    assert torch.isfinite(out.last_hidden_state).all()


def test_release_frees_every_parameter():
    cfg = _tiny_cfg()
    # 骨架本身是 meta（装载期零内存）：先按装载器的语义把参数落成 CPU 真值，再验卸塔
    model = _materialize(q35.build_qwen35_template(cfg, device="cpu", dtype=torch.float32))
    assert q35.te_release(model) > 0
    assert all(p is None for mod in model.modules() for p in mod._parameters.values())


# ---- profile 逐位对账 ------------------------------------------------------------- #

def test_profile_scan_official_header_hits_official_only():
    # 层数是对账的一位（官方 32 层）：档要真命中就得给 32 层
    shapes = _hdr(32)
    scan = moss_te.te_profile_scan(shapes)
    assert scan[OFFICIAL] == []
    assert scan[LOCAL] and any("8192" in m for m in scan[LOCAL])
    assert moss_te.te_pick_profile(shapes)[0] == OFFICIAL


def test_profile_scan_local_header_hits_local_only():
    shapes = _hdr(32, value_heads=32)
    scan = moss_te.te_profile_scan(shapes)
    assert scan[LOCAL] == []
    assert scan[OFFICIAL] and any("8192" in m and "6144" in m for m in scan[OFFICIAL])
    assert moss_te.te_pick_profile(shapes)[0] == LOCAL
    cfg = moss_te.te_cfg(shapes, profile="auto")
    assert cfg["profile"] == LOCAL and cfg["linear_num_value_heads"] == 32


def test_layer_alternation_is_measured_from_header():
    d = moss_te.te_derive(_hdr(8))
    assert d["full_layers"] == [3, 7] and d["linear_layers"] == [0, 1, 2, 4, 5, 6]
    assert d["layer_types"][3] == "full_attention" and d["layer_types"][0] == "linear_attention"
    assert moss_te.te_derive(_hdr(24))["full_layers"] == list(range(3, 24, 4))


def test_profile_auto_rejects_header_matching_no_profile():
    with pytest.raises(EngineError) as exc:
        moss_te.te_pick_profile(_hdr(32, value_heads=24))
    assert exc.value.code == "te_profile_unmatched"


def test_profile_auto_rejects_ambiguous_header():
    dup = {OFFICIAL: dict(C), "clone_of_official": dict(C)}
    with pytest.raises(EngineError) as exc:
        moss_te.te_pick_profile(_hdr(32), profiles=dup)
    assert exc.value.code == "te_profile_unmatched"


def test_strict_cfg_rejects_local_widths_under_official_profile():
    shapes = _hdr(32, value_heads=32)
    with pytest.raises(EngineError) as exc:
        moss_te.te_cfg(shapes, profile=OFFICIAL)
    assert exc.value.code == "te_cfg_mismatch"
    assert any("in_proj_qkv" in m for m in exc.value.details["mismatches"])
    loose = moss_te.te_cfg(shapes, profile=OFFICIAL, strict=False)
    assert loose["profile"] == OFFICIAL and loose["strict_against_official"] is False


def test_rope_theta_default_is_official_and_override_is_explicit():
    shapes = _hdr(32)
    assert moss_te.te_cfg(shapes, profile=OFFICIAL)["rope_parameters"]["rope_theta"] == 1e7
    assert moss_te.te_cfg(shapes, profile=OFFICIAL, rope_theta=1e6)["rope_parameters"]["rope_theta"] == 1e6
    assert moss_te.MOSS_TE_ROPE_CONFLICT["chosen"] == "official_rope_theta"
    assert moss_te.MOSS_TE_ROPE_CONFLICT["local_comfy_rope_theta"] == 1e6


def test_unknown_profile_name_is_rejected():
    with pytest.raises(EngineError) as exc:
        moss_te.te_cfg(_hdr(8), profile="qwen35_9b")
    assert exc.value.code == "te_profile_unknown"


# ---- 键映射 / 丢弃组 / sidecar ---------------------------------------------------- #

_SIDE_EXTRA = {
    "model.visual.blocks.0.attn.qkv.weight": (6144, 4096),
    "model.visual.blocks.0.attn.qkv.comfy_quant": (16,),
    "mtp.fc1.weight": (4096, 8192),
    "lm_head.weight": (248320, 4096),
    "model.language_model.layers.0.linear_attn.in_proj_qkv.comfy_quant": (16,),
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale": (8192,),
    "model.language_model.embed_tokens.weight_scale": (248320,)}


def test_key_map_strips_prefix_and_buckets_drops():
    shapes = _hdr(32, extra=_SIDE_EXTRA)
    targets, dropped = moss_te.te_key_map(shapes)
    assert targets["model.language_model.layers.3.self_attn.q_proj.weight"] == \
        "layers.3.self_attn.q_proj.weight"
    assert targets["model.language_model.embed_tokens.weight"] == "embed_tokens.weight"
    assert not any(k.endswith((".comfy_quant", ".weight_scale")) for k in targets)
    assert dropped["model.visual"] == 1 and dropped["mtp"] == 1 and dropped["lm_head"] == 1
    assert "other" not in dropped
    rec = moss_te.te_reconcile(shapes, moss_te.te_cfg(shapes, profile=OFFICIAL))
    assert rec["missing"] == [] and rec["unexpected"] == []
    assert rec["dropped"]["model.visual"] == 1


def test_is_dropped_separates_planned_drop_from_stray_key():
    assert moss_te.te_is_dropped("model.visual.blocks.0.mlp.linear_fc1.weight")
    assert moss_te.te_is_dropped("mtp.layers.0.eNorm.weight")
    assert moss_te.te_is_dropped("lm_head.weight")
    assert not moss_te.te_is_dropped("model.language_model.norm.weight")
    assert not moss_te.te_is_dropped("model.language_model.layers.0.mlp.gate_proj.weight")


def test_missing_layer_group_is_a_reconcile_miss():
    shapes = _hdr(32, drop=["model.language_model.layers.5.linear_attn.in_proj_qkv.weight"])
    rec = moss_te.te_reconcile(shapes, moss_te.te_cfg(shapes, profile=OFFICIAL))
    assert "layers.5.linear_attn.in_proj_qkv.weight" in rec["missing"]


def test_classic_layout_header_is_not_a_moss_te():
    classic = {"model.layers.0.self_attn.q_proj.weight": [8192, 4096],
               "model.embed_tokens.weight": [151936, 4096]}
    assert moss_te.te_layout(list(classic)) == "classic"
    facts = moss_te.te_facts(classic)
    assert facts["layout"] == "classic" and facts["hidden"] == 4096
    assert moss_te.te_signature(classic) is False      # 缺 mlp / norm / 层数 → 签名拒


# ---- tokenizer 合同：模板 / 回落 / 截断 ------------------------------------------- #

def test_prompt_template_is_verbatim_official_shape():
    assert moss_te.moss_te_template() == (
        moss_te.MOSS_IM_START + "user\n{prompt}" + moss_te.MOSS_IM_END + "\n"
        + moss_te.MOSS_IM_START + "assistant\n" + moss_te.MOSS_THINK_OPEN + "\n")
    assert moss_te.moss_te_template(thinking=False).endswith("assistant\n")
    assert moss_te.moss_te_prompt("a red apple").endswith("<think>\n")
    assert "a red apple" in moss_te.moss_te_prompt("a red apple")
    assert moss_te.MOSS_TE_TOKENIZER["eos_token"] == moss_te.MOSS_IM_END


def test_encode_ids_falls_back_on_empty_prompt():
    tok = _FakeTok()
    ids = q35.moss_encode_ids(tok, "")
    assert tok.last == moss_te.moss_te_prompt(moss_te.MOSS_TE_EMPTY_PROMPT_FALLBACK)
    assert ids == q35.moss_encode_ids(_FakeTok(), "   ")
    assert ids == q35.moss_encode_ids(_FakeTok(), moss_te.MOSS_TE_EMPTY_PROMPT_FALLBACK)


def test_encode_ids_hard_truncates_at_4096():
    assert len(q35.moss_encode_ids(_FakeTok(), "x" * 9000)) == \
        moss_te.MOSS_TE_TOKENIZER["hard_max_length"] == 4096
    assert len(q35.moss_encode_ids(_FakeTok(), "x" * 20, max_length=8)) == 8


def test_encode_moss_cond_rejects_empty_prompt_list():
    model = q35.build_qwen35_template(_tiny_cfg(), device="cpu", dtype=torch.float32)
    with pytest.raises(EngineError) as exc:
        q35.encode_moss_cond(model, _FakeTok(), [], device="cpu", dtype=torch.float32)
    assert exc.value.code == "te_no_prompt"


# ---- 负例：条件宽只有 4096 一位，35 条 taps 拼接数不出来 -------------------------- #

def test_concatenated_layer_taps_width_is_rejected_by_profile_check():
    """`35*4096 = 143360` 是"把 35 条层 taps 拼进条件"那一派的宽度，官方件里没有这一位。

    header 只要长这样（embed 宽 143360），逐位对账就在 `hidden_size` 上现形，装载侧显式拒。
    """
    wide = _hdr(8, hidden=moss_te.TE_TEXT_HIDDEN * 35)
    assert not moss_te.te_facts(wide)["hidden_ok"]
    with pytest.raises(EngineError) as exc:
        moss_te.te_cfg(wide, profile=OFFICIAL)
    assert exc.value.code == "te_cfg_mismatch"
    assert any("hidden_size" in m for m in exc.value.details["mismatches"])
    assert all(moss_te.TE_TEXT_HIDDEN * 35 not in s for s in _hdr(8).values())


def test_te_text_hidden_matches_dit_text_embed_width():
    assert moss_te.TE_TEXT_HIDDEN == C["hidden_size"] == 4096
    assert moss_te.MOSS_TE_FROM_OFFICIAL_FILES["dit_text_embed_width"] == moss_te.TE_TEXT_HIDDEN
    assert moss_te.MOSS_TE_FROM_OFFICIAL_FILES["dit_text_stream_width"] == 3072


# ---- 家族接线：负向腿由 req.negative + req.cfg 决定（采样器契约，小塔实测） ---------- #

def _tiny_assets():
    """小塔 + 假 tokenizer 的条件资产（`condition` 就地卸塔，每个用例要一份新的）。"""
    model = _materialize(q35.build_qwen35_template(_tiny_cfg(), device="cpu", dtype=torch.float32))
    return {"te": model, "tokenizer": _FakeTok()}


def _req(prompt, negative="", cfg=2.5):
    return SimpleNamespace(prompt=prompt, negative=negative, cfg=cfg)


def test_condition_negative_leg_follows_request_fields():
    """采样器契约：`condition` 只读请求字段 `negative`/`cfg`，两条腿同批编码所以 S 逐位相等。

    三条都是 CFG 双批前向的前提：空 negative 不出腿（不猜官方默认负向）、`cfg<=1` 不出腿
    （单批就是纯正向）、出腿时正负向同批（`cat([pos,neg])` 要求序列几何对齐）。
    """
    a = moss_family.condition(_tiny_assets(), _req("a red apple", "", 2.5), "cpu", torch.float32)
    assert a["neg_context"] is None and len(a["seq_lens"]) == 1
    assert a["context"].shape[0] == 1 and a["text_mask"].shape[0] == 1
    assert a["context"].shape[-1] == _tiny_cfg()["hidden_size"] == 32   # 条件宽 = 塔的 hidden（真件 4096 在 disk 组）

    b = moss_family.condition(_tiny_assets(), _req("a red apple", "blurry", 2.5),
                             "cpu", torch.float32)
    assert b["neg_context"] is not None
    assert tuple(b["neg_context"].shape) == tuple(b["context"].shape)
    assert len(b["seq_lens"]) == 2 and b["seq_lens"][0] != b["seq_lens"][1]
    assert b["seq_lens"][0] == int(b["text_mask"][0].sum())      # 正向腿真实长 = mask 之和
    assert 0 < b["seq_lens"][1] <= b["context"].shape[1]         # 负向腿真实长落在同一 S 内
    assert b["pad_id"] == moss_te.MOSS_TE_TOKENIZER["pad_id"]

    c = moss_family.condition(_tiny_assets(), _req("a red apple", "blurry", 1.0),
                             "cpu", torch.float32)
    assert c["neg_context"] is None and len(c["seq_lens"]) == 1


def test_condition_releases_the_tower_and_detaches_the_condition():
    """显存政策（`te_unload_after_condition=True`）：摘引用 + 释放 + 条件张量离开计算图。

    `grad_fn is None` 是"9 GB 的塔不跟着采样"的硬判据 —— 条件挂着图 = 塔被引用钉住，
    卸塔就是空话（采样期常驻 = 24G 卡上直接爆）。
    """
    assets = _tiny_assets()
    cond = moss_family.condition(assets, _req("a red apple", "blurry", 2.5), "cpu", torch.float32)
    assert assets["te"] is None and assets["tokenizer"] is None
    assert cond["te_release"] > 0
    for key in ("context", "neg_context", "text_mask"):
        assert cond[key] is not None and torch.isfinite(cond[key].float()).all()
    assert cond["context"].grad_fn is None and not cond["context"].requires_grad
    assert cond["neg_context"].grad_fn is None


def test_condition_without_te_is_model_required():
    """缺条件塔 = `model_required`（不是 not_ready：装载面已通，缺的是路径）。"""
    with pytest.raises(EngineError) as exc:
        moss_family.condition({"te": None, "tokenizer": None}, _req("a red apple"),
                              "cpu", torch.float32)
    assert exc.value.code == "model_required"
    assert "te" in exc.value.message

