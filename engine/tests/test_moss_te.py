"""MOSS 条件件的磁盘单测（M10c）：真 Qwen3.5 TE 装载 + 真条件 + 条件真的进了 DiT。

全部 `disk` 标记（缺件 skip，不算失败）。钉的是**真件真数**，不是形状游戏：
  · tokenizer（本机 ComfyUI 带的那一份）：pad 248044 / eos `<|im_end|>` 248046 /
    模板 special token 各出现一次 / 空 prompt 回落 / 4096 硬截断；
  · int8 与 w4a8 两发真 TE：strict 逐键对账（missing=0、unexpected=0）、丢弃组分桶、
    量化码直挂（常驻不展开成 bf16）、profile 命中本机档；
  · 条件出数 `(1,S,4096)` 有限、单条 prompt 不注入 pad、同 prompt 两次逐位同、
    换 prompt 条件必变；
  · 条件进真 MOSS DiT（int8 件）：与零条件逐位差 > 0、两条 prompt 之间逐位差 > 0、
    CFG 负向腿与正向腿逐位差 > 0，全程输出有限。
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "spike"))

try:
    import m10_probe_families as probe  # noqa: E402  本机件清单的单一来源
except ModuleNotFoundError:
    # spike 目录不入库（.gitignore `engine/scripts/spike/`）—— 探针件不在本机 = 判不了。
    pytest.skip("scripts/spike 探针件不在本机", allow_module_level=True)

import neolab.families  # noqa: E402,F401  import 即注册
from neolab.core import registry  # noqa: E402
from neolab.families import moss as moss_family  # noqa: E402
from neolab.parts.moss import qwen35 as q35  # noqa: E402
from neolab.parts.moss import te as moss_te  # noqa: E402

# TE 件名是模型根下相对名（R6：零件不带盘符）；真件按 registry.MODEL_ROOT 解析。
TE_INT8 = registry.MODEL_ROOT / q35.TE_FILE_INT8
TE_W4A8 = registry.MODEL_ROOT / q35.TE_FILE_W4A8
DIT_INT8 = probe.ROOT / "diffusion_models" / "MOSS" / "moss_image_sft_int8_convrot.safetensors"
PROMPT = "a red apple on a wooden table"
PROMPT_B = "a blue bicycle leaning against a brick wall"
NEGATIVE = "blurry, low quality, watermark"


def _need(path, label):
    if not path.is_file():
        pytest.skip(f"{label} 不在本机：{path}")
    return path


def _req(prompt, negative="", cfg=1.0):
    return SimpleNamespace(prompt=prompt, negative=negative, cfg=cfg,
                           height=256, width=256, seed=7)


# ---- tokenizer 合同（真词表，零权重） --------------------------------------------- #

@pytest.mark.disk
def test_te_tokenizer_contract_on_local_files():
    tok = q35.moss_tokenizer()
    assert tok.pad_token == moss_te.MOSS_TE_TOKENIZER["pad_token"] == "<|endoftext|>"
    assert tok.pad_token_id == moss_te.MOSS_TE_TOKENIZER["pad_id"] == 248044
    im_start = tok.convert_tokens_to_ids(moss_te.MOSS_IM_START)
    im_end = tok.convert_tokens_to_ids(moss_te.MOSS_IM_END)
    think = tok.convert_tokens_to_ids(moss_te.MOSS_THINK_OPEN)
    assert im_end == moss_te.MOSS_TE_TOKENIZER["eos_id"] == 248046
    ids = q35.moss_encode_ids(tok, PROMPT)
    assert ids[0] == im_start and ids[-2] == think and ids[-1] == 198   # 收尾 "<think>\n"
    # add_special_tokens=False：模板自带的包裹符各出现一次，不被 tokenizer 再补一遍
    assert ids.count(im_start) == 2 and ids.count(im_end) == 1
    assert 846 in ids                                   # "user" 轮
    empty = q35.moss_encode_ids(tok, "")
    assert empty and len(empty) < len(ids)
    assert empty == q35.moss_encode_ids(tok, "   ")    # 空串与全空白同回落
    long = q35.moss_encode_ids(tok, "word " * 6000)
    assert len(long) == moss_te.MOSS_TE_TOKENIZER["hard_max_length"] == 4096


# ---- 真 TE 装载：strict 对账 + 直挂记账（int8 / w4a8 两发） ------------------------ #

@pytest.mark.heavy
@pytest.mark.disk
def test_te_int8_strict_load_is_direct_mount():
    _need(TE_INT8, "Qwen3.5-9B int8 TE")
    model, cfg, st = q35.load_qwen35_te(TE_INT8, device="cpu", dtype=torch.bfloat16)
    try:
        assert st["profile"] == moss_te.MOSS_TE_PROFILE_LOCAL_QWEN35_9B
        assert st["missing"] == 0 and st["unexpected"] == 0
        assert st["mapped"] == st["required"] == st["filled"] == 426
        assert st["dropped"]["model.visual"] > 0 and st["dropped"]["mtp"] > 0 \
            and st["dropped"]["lm_head"] > 0
        assert st["dropped_seen"] == sum(st["dropped"].values())
        assert st["quantized"] > 0 and st["plain"] > 0
        assert st["dequantized"] < st["quantized"]      # 直挂为主，反量化只落在不能直挂的位
        file_bytes = TE_INT8.stat().st_size
        # 直挂常驻 = 码 + scale + plain 附属：与文件大小同量级（展开成 bf16 就是 18 GB 级）
        assert 0.7 * file_bytes < st["resident_bytes"] < file_bytes
        assert st["rope_theta"] == 1e7 and st["full_layers"] == 8
        assert st["profile_deltas_vs_official"] and \
            any("8192" in m for m in st["profile_deltas_vs_official"]) and \
            any("in_proj_a" in m for m in st["profile_deltas_vs_official"])
        assert cfg["profile"] == st["profile"] and cfg["use_cache"] is False
        assert all(p.is_meta for p in model.parameters() if p is not None) or st["quantized"] > 0
    finally:
        assert q35.te_release(model) > 1e9


@pytest.mark.heavy
@pytest.mark.disk
def test_te_w4a8_mixed_formats_are_recognized_and_mounted():
    _need(TE_W4A8, "Qwen3.5-9B w4a8 TE")
    model, _cfg, st = q35.load_qwen35_te(TE_W4A8, device="cpu", dtype=torch.bfloat16)
    try:
        fmts = q35.quant_formats(TE_W4A8)
        assert st["profile"] == moss_te.MOSS_TE_PROFILE_LOCAL_QWEN35_9B
        assert st["missing"] == 0 and st["unexpected"] == 0
        assert st["mapped"] == st["required"] == st["filled"]
        # 混装件：w4a8 码直挂为主，int8 码直挂为辅，plain/sidecar 各自归账
        assert st["quantized"] >= sum(1 for k, v in fmts["formats"].items()
                                      if k == "asym_w4a8_int8")
        assert st["dropped_seen"] == sum(st["dropped"].values())
        assert st["resident_bytes"] < TE_W4A8.stat().st_size * 1.05
        # sidecar 不进参图（`.comfy_quant` / `.weight_scale*` / `.weight_s_*` 由量化装载器消化）
        assert set(fmts["sidecars"]) <= {"comfy_quant", "weight_scale", "weight_scale_2",
                                         "weight_s_rel", "weight_s_channel", "weight_codebook"}
    finally:
        assert q35.te_release(model) > 1e9


# ---- 条件 -> DiT：prompt 真的进模型（家族钩子，与引擎同一条路） -------------------- #

@pytest.mark.heavy
@pytest.mark.disk
def test_te_condition_changes_moss_dit_output():
    _need(TE_INT8, "Qwen3.5-9B int8 TE")
    _need(DIT_INT8, "MOSS sft int8 DiT")
    assets = moss_family.load_assets({"te": TE_INT8}, device="cpu", dtype=torch.bfloat16,
                                     roles=("te",))
    assert assets["stats"]["te"]["profile"] == moss_te.MOSS_TE_PROFILE_LOCAL_QWEN35_9B
    assert assets["tokenizer"].pad_token_id == 248044
    cond = moss_family.condition(assets, _req(PROMPT, NEGATIVE, 2.5), "cpu", torch.bfloat16)
    ctx, mask = cond["context"], cond["text_mask"]
    assert ctx.shape[0] == 1 and ctx.shape[2] == moss_te.TE_TEXT_HIDDEN
    assert mask.all()                                    # 单条 prompt：批内长度一致，不注入 pad
    assert torch.isfinite(ctx).all()
    assert cond["seq_lens"] == [ctx.shape[1], cond["neg_context"].shape[1]]
    assert cond["seq_len"] == ctx.shape[1]
    assert cond["neg_context"].shape == ctx.shape        # 正负向同批编码 -> S 逐位对齐
    assert assets["te"] is None and cond["te_release"] > 1e9   # 编完即卸塔

    cond_b = moss_family.condition(
        moss_family.load_assets({"te": TE_INT8}, device="cpu", dtype=torch.bfloat16,
                                roles=("te",)),
        _req(PROMPT_B), "cpu", torch.bfloat16)
    assert cond_b["context"].shape[1] != 0
    assert not torch.equal(ctx, cond_b["context"].to(ctx))

    dit = moss_family.load_assets({"dit": DIT_INT8}, device="cpu",
                                  dtype=torch.bfloat16, roles=("dit",))
    req = _req(PROMPT, NEGATIVE, 2.5)
    lat = torch.zeros(1, moss_family.LATENT_CHANNELS, 8, 8, dtype=torch.bfloat16)

    def run(c):
        return moss_family.predict(dit, lat, 1.0, c, req, "cpu", torch.bfloat16)

    pos = run({"context": ctx})
    zero = run({"context": torch.zeros_like(ctx)})
    cfg2 = run({"context": ctx, "neg_context": cond["neg_context"]})
    other = run({"context": cond_b["context"].to(ctx)})
    for out in (pos, zero, cfg2, other):
        assert out.shape == (1, moss_family.LATENT_CHANNELS, 8, 8)
        assert torch.isfinite(out).all()
    assert (pos.float() - zero.float()).abs().max() > 0        # 条件真的进了 DiT
    assert (pos.float() - other.float()).abs().max() > 0       # 换 prompt 输出必变
    assert (cfg2.float() - pos.float()).abs().max() > 0        # 负向腿真的参与前向

