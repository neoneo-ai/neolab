r"""Qwen3.5 条件塔的装载器与条件编码（M10b）。

骨架 = `transformers` 原生 `Qwen3_5TextModel`（本机 5.24.0 有），量化域直挂复用 `quant/mount.py`
与 `quant/dequant.py:iter_entries` —— 与 DiT 的 int8 路同一套基建，不新写反量化器。

TE 件（模型根 `text_encoders/` 下，真件核对按 registry 解析）：
  · `qwen3.5_9b_int8_convrot.safetensors` 1409 键：317 组 int8_convrot（含 `embed_tokens`，逐行 scale），
    丢弃组 `visual` 549 + `mtp` 29 + `lm_head` 3，侧车是 bf16 的 `weight_scale`；
  · `qwen3.5_9b_w4a8_gptq .safetensors`（**文件名里真有空格**）：**不是 GPTQ 容器**，是 ComfyUI repack
    的混装件 = int8_convrot + asym_w4a8_int8 + fp8_scaled(E4M3) + plain bf16 + `visual` + `mtp`；
    三条码制在 `quant/mount.py` 都已有直挂路（int8 / w4a8 / fp8），不新增解码器。

两条硬口径（写死在代码里）：
  1. 条件出数 = **final norm 之后的 last hidden state**（`(B, S, 4096)`）。官方 pipeline 取
     `last_hidden_state`；ComfyUI `layer="last"` 走 `self.model.norm(x)`（`comfy/sd1_clip.py:281` +
     `final_layer_norm_intermediate=True`）—— 两条参考实现同口径。层 taps 拼接（35 条那一派）
     在本机 header 里数不出形状，负例钉在 `tests/test_moss_te.py`。
  2. pad 不进注意力：批量侧 pad 位 `mask=False`（ComfyUI `process_tokens` 同口径：pad 位
     `attention_mask=0`，DiT 只吃 mask 为真的位）。
"""
from __future__ import annotations

import functools
import json
from collections import Counter
from pathlib import Path

import torch

from neolab.errors import EngineError
from neolab.parts.moss import te as moss_te
from neolab.quant.dequant import dequant_int8_weight, iter_entries
from neolab.quant.header import data_base, read_header
from neolab.quant.mount import (attach_qt, build_empty, move_qt_weights, put_param, qt_from,
                                qt_w4a4_from, qt_w4a8_from, resident_bytes)
from neolab.quant.sidecar import is_sidecar

# TE 件名 = 模型根下相对名（R6：零件不自带盘符路径；绝对路径由调用方经 registry 解析）。
# 真件核对测试按 `registry.MODEL_ROOT / TE_FILE_*` 拼绝对路径。
TE_FILE_INT8 = "text_encoders/qwen3.5_9b_int8_convrot.safetensors"
TE_FILE_W4A8 = "text_encoders/qwen3.5_9b_w4a8_gptq .safetensors"
# tokenizer 目录（qwen35_tokenizer，词表 248320）= 调用方传路径；机器本地供应位不是代码知识。
TE_DROP_PREFIXES = ("model.visual.", "mtp.", "lm_head.")

# 量化码**不能**直挂的参数位（逐条记理由，不是"保守起见"）：
#   · `embed_tokens.weight`（248320×4096，逐行 scale）：int8 核只吃矩阵乘，查表路要 fp 域权重；
#   · `*.conv1d.weight`（形状 (C,1,K)）：深度可分离卷积核，不是 Linear 的 (out,in)，
#     `QuantizedTensor` 挂上去 `F.conv1d` 直接拒。
_NO_QT_TARGETS = ("embed_tokens.weight",)
_NO_QT_SUFFIXES = (".conv1d.weight",)


def te_config(path, rope_theta=None, strict=True, profile="auto"):
    """header -> (骨架 kwargs, shapes)。`strict=True` 时对不上 profile 就抛（见 `te.te_cfg`）。

    `profile="auto"` 是装载侧默认：逐档扫，**恰好命中一档**才放行，命中的档写进 cfg["profile"]。
    """
    shapes = header_shapes(path)
    return moss_te.te_cfg(shapes, profile=profile, rope_theta=rope_theta,
                          strict=strict), shapes


def _sidecar_json(path, key, header):
    """读一条 `.comfy_quant` 侧车的 JSON（header-only，几十字节，不整读文件）。"""
    info = header[key]
    s, e = info["data_offsets"]
    off0 = data_base(path)
    with open(path, "rb") as f:
        f.seek(off0 + s)
        return json.loads(f.read(e - s).decode("utf-8"))


def header_shapes(path):
    """header -> `{键: 形状}`（不含 `__metadata__`；各 part 模块自带同款小函数）。"""
    header = read_header(path)
    return {k: list(v["shape"]) for k, v in header.items() if k != "__metadata__"}


def quant_formats(path):
    """量化组计数（报告与测试取数用）：码制分布 + 侧车种类 + plain dtype + 丢弃组分桶。"""
    header = read_header(path)
    fmts, sidecars, dtypes, dropped = Counter(), Counter(), Counter(), Counter()
    for key, info in header.items():
        if key == "__metadata__":
            continue
        if is_sidecar(key):
            tail = key.rsplit(".", 1)[-1]
            sidecars[tail] += 1
            if tail == "comfy_quant":
                fmts[_sidecar_json(path, key, header).get("format", "?")] += 1
            continue
        for pre in TE_DROP_PREFIXES:
            if key.startswith(pre):
                dropped[pre.rstrip(".")] += 1
                break
        else:
            dtypes[info["dtype"]] += 1
    return {"formats": dict(fmts), "sidecars": dict(sidecars), "plain_dtypes": dict(dtypes),
            "dropped": dict(dropped), "keys": len(header)}


def build_qwen35_template(cfg, device="cpu", dtype=torch.bfloat16):
    """空骨架：`Qwen3_5TextConfig` -> `Qwen3_5TextModel`（meta 参数，构造期零显存）。

    只建文本主干 —— 视觉塔 / mtp / lm_head 不在 `Qwen3_5TextModel` 的参图里（键映射侧丢弃），
    构造期就不会长出那十几 GB 用不到的参数。`build_empty(param_device="meta")` 的关键是
    `include_buffers=False`：rope 的 inv_freq 这类 `__init__` 算好的 buffer 必须保留真值
    （`reports/h3/heartbeat.md` 第 1 条同一个坑）。
    """
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    kwargs = {k: v for k, v in cfg.items() if k != "strict_against_official"}
    return build_empty(lambda: Qwen3_5TextModel(Qwen3_5TextConfig(**kwargs)),
                       device=device, dtype=dtype, param_device="meta")


def _no_qt_target(target):
    return target in _NO_QT_TARGETS or target.endswith(_NO_QT_SUFFIXES)

def load_qwen35_te(path, device="cpu", dtype=torch.bfloat16, strict=True, rope_theta=None,
                   profile="auto", dequant_int8=False):
    """TE 装载：header 反解 -> 原生骨架 -> 流式落参（量化域直挂优先，bf16 只落在真 bf16 位）。

    产出 `(model, cfg, stats)`，stats 是记账面：`filled`（落参 + 直挂条目数）/ `quantized`
    （直挂的量化组）/ `dequantized`（反量化成 fp 的组）/ `plain`（plain bf16）/ `missing`
    （骨架要而文件没有的键）/ `unexpected`（文件有而骨架不认的键）/ `dropped`
    （按 visual / mtp / lm_head 分桶的丢弃数）/ `resident_bytes`。

    `strict=True`：missing 或 unexpected 非空就抛 —— 静默少一层权重就是静默的垃圾条件。
    常驻口径：int8 件约 9.2 GB（int8 码 + 逐行 scale）；整塔反量化成 bf16 是 18 GB 级，
    所以默认**不反量化**（`iter_entries` 的量化域档，`dequant_int8=False`）。
    `dequant_int8=True` = 请求档 bf16：连 int8 码一起展开成 bf16 前向（家族按 quant 档传）。
    `rope_theta` 是官方 1e7 与本机 ComfyUI 记录的 1e6 之间的显式对照档（默认官方值）。
    """
    p = Path(path)
    if not p.is_file():
        raise EngineError("te_not_found", f"TE 文件不存在：{p}")
    cfg, shapes = te_config(p, rope_theta=rope_theta, strict=strict, profile=profile)
    targets, dropped = moss_te.te_key_map(shapes)
    model = build_qwen35_template(cfg, device=device, dtype=dtype)
    quant_bases = {k.removesuffix(sfx) for k in shapes
                   for sfx in (".comfy_quant", ".weight_scale", ".weight_s_rel", ".weight_scale_2")
                   if k.endswith(sfx)}
    filled = quantized = dequantized = plain = 0
    seen, unexpected, dropped_seen = set(), [], 0
    for kind, key, *payload in iter_entries(p, dtype=dtype, keep_fp8=True, keep_int4=True,
                                            keep_nvfp4=False):
        target = targets.get(key)
        if target is None:
            # 视觉塔 / mtp / lm_head = 计划内丢弃（T2I 主路不消费）；其余未映射键才是计划外
            if moss_te.te_is_dropped(key):
                dropped_seen += 1
                continue
            unexpected.append(key)
            continue
        if kind == "int8":
            qdata, scale, convrot, group = payload
            if dequant_int8 or _no_qt_target(target):
                put_param(model, target, dequant_int8_weight(qdata, scale, convrot, group, dtype,
                                                             key).to(device))
                dequantized += 1
            else:
                attach_qt(model, target, qt_from(qdata, scale, dtype, convrot=bool(convrot),
                                                 group=int(group or 0)))
                quantized += 1
        elif kind == "fp8":
            w, scale = payload
            put_param(model, target, (w.float() * scale.reshape(-1)[0]).to(dtype).to(device))
            dequantized += 1
        elif kind == "w4a4":
            qdata, scale, group = payload
            attach_qt(model, target, qt_w4a4_from(qdata, scale, dtype, convrot_groupsize=group))
            quantized += 1
        elif kind == "w4a8":
            qdata, s_rel, s_ch, codebook, correction, gs, cg = payload
            attach_qt(model, target, qt_w4a8_from(qdata, s_rel, s_ch, codebook, correction,
                                                  dtype=dtype, group_size=gs, convrot_groupsize=cg))
            quantized += 1
        else:                                    # "fp"：plain 张量，或已反量化成 fp 的码
            put_param(model, target, payload[0].to(device))
            if key in quant_bases:
                dequantized += 1
            else:
                plain += 1
        filled += 1
        seen.add(key)
    move_qt_weights(model, device)
    model.eval()
    model.requires_grad_(False)
    got = {targets[k] for k in seen}
    required = set(moss_te.te_param_keys(cfg))
    missing = sorted(required - got)
    if strict and (missing or unexpected):
        raise EngineError(
            "te_load_mismatch",
            (f"TE 参图对账失败：缺 {len(missing)} 键（例 {missing[:3]}）、"
             f"多余 {len(unexpected)} 键（例 {unexpected[:3]}）"),
            details={"missing": missing[:20], "unexpected": unexpected[:20],
                     "required": len(required), "file": str(p)})
    stats = {"path": str(p), "keys_in_file": len(shapes), "mapped": len(targets),
             "required": len(required), "filled": filled, "quantized": quantized,
             "dequantized": dequantized, "plain": plain, "missing": len(missing),
             "missing_sample": missing[:10], "unexpected": len(unexpected),
             "unexpected_sample": unexpected[:10], "dropped": dropped,
             "dropped_seen": dropped_seen,
             "resident_bytes": resident_bytes(model),
             "resident_gib": round(resident_bytes(model) / 2 ** 30, 3),
             "dtype": str(dtype), "device": str(device),
             "rope_theta": cfg["rope_parameters"]["rope_theta"],
             "profile": cfg["profile"],
             "profile_deltas_vs_official": moss_te.te_profile_scan(shapes).get(
                 moss_te.MOSS_TE_PROFILE_OFFICIAL, []),
             "full_layers": sum(1 for t in cfg["layer_types"] if t == "full_attention")}
    return model, cfg, stats


@functools.lru_cache(maxsize=4)
def _tokenizer_cached(directory):
    from transformers import Qwen2Tokenizer

    return Qwen2Tokenizer.from_pretrained(str(directory))


def moss_tokenizer(directory=None):
    """MOSS 的条件 tokenizer = 官方 `Qwen2Tokenizer`（词表 248320，chat 特殊 token 齐全）。

    目录 = `qwen35_tokenizer/`（vocab.json + merges.txt + tokenizer_config.json，
    `pad_token = <|endoftext|>` = 248044），调用方显式传路径（机器本地供应位不是代码知识，
    R6）；缺路径 / 缺词表文件显式拒。pad 位在这里钉死并与官方常数对账：pad 读错就是把
    pad 的嵌入算进条件。`add_special_tokens=False`（模板自带 im_start，qwen2 系不注入 BOS）。
    """
    if not directory:
        raise EngineError("te_tokenizer_missing",
                          "MOSS tokenizer directory not given: pass the qwen35_tokenizer "
                          "directory explicitly (vocab 248320, pad <|endoftext|>)")
    d = Path(directory)
    if not (d / "tokenizer_config.json").is_file() or not (d / "vocab.json").is_file():
        raise EngineError("te_tokenizer_missing",
                          f"tokenizer 目录缺词表文件（要 vocab.json + tokenizer_config.json）：{d}")
    tok = _tokenizer_cached(str(d))
    tok.pad_token = moss_te.MOSS_TE_TOKENIZER["pad_token"]
    if tok.pad_token_id != moss_te.MOSS_TE_TOKENIZER["pad_id"]:
        raise EngineError("te_tokenizer_mismatch",
                          f"pad id {tok.pad_token_id} != 官方 {moss_te.MOSS_TE_TOKENIZER['pad_id']}")
    return tok


def moss_encode_ids(tok, prompt, max_length=None):
    """模板 -> token id 序列（硬截断 4096；空 prompt 回落 `" "`，零长条件就是空条件）。"""
    cap = moss_te.MOSS_TE_TOKENIZER["hard_max_length"] if max_length is None else int(max_length)
    text = str(prompt)
    if not text.strip():
        text = moss_te.MOSS_TE_EMPTY_PROMPT_FALLBACK
    ids = tok(moss_te.moss_te_prompt(text), add_special_tokens=False)["input_ids"]
    if not ids:
        ids = tok(moss_te.MOSS_TE_EMPTY_PROMPT_FALLBACK, add_special_tokens=False)["input_ids"]
    return ids[:cap]


def encode_moss_cond(model, tok, prompts, max_length=None, device=None, dtype=torch.bfloat16):
    """prompt 列表 -> DiT 入口的条件对：`(context (B,S,4096), mask (B,S) bool, ids, pad_id)`。

    口径三条：
      · 出数 = `last_hidden_state`（final norm 之后）—— 官方与 ComfyUI 同口径，见模块 docstring；
      · 批量侧 pad 位 `mask=False`，pad 不进注意力（条件段的 pad 进 DiT 就是往文本流灌零向量）；
      · `position_ids = arange(S)`（纯文本；MRoPE 三段在文本位上退化成同一维）。
    非有限值显式拒（NaN 进 DiT 就是整张图变灰）。
    """
    rows = [moss_encode_ids(tok, p, max_length) for p in prompts]
    if not rows:
        raise EngineError("te_no_prompt", "条件编码要至少一条 prompt")
    width = max(len(r) for r in rows)
    pad_id = moss_te.MOSS_TE_TOKENIZER["pad_id"]
    dev = torch.device(device) if device is not None else model.embed_tokens.weight.device
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros((len(rows), width), dtype=torch.bool, device=dev)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = torch.tensor(row, dtype=torch.long, device=dev)
        mask[i, :len(row)] = True
    pos = torch.arange(width, dtype=torch.long, device=dev).unsqueeze(0).expand(len(rows), -1)
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
    ctx = out.last_hidden_state
    if not torch.isfinite(ctx).all():
        raise EngineError("te_cond_not_finite", f"条件出数含 NaN/Inf（prompt={prompts[0][:40]!r}）")
    return ctx.to(dtype), mask, ids, pad_id


def attach_moss_te_streaming(model, device="cuda", buffer_device="cpu"):
    """流式档一站式安置（Qwen3.5-9B 文本塔）：decoder 层 + final norm 逐组上卡/归还，
    `embed_tokens` 常驻上卡（248320 词表查表热路径；`_NO_QT_TARGETS` 白名单保证它在
    fp 域，`module.to()` 搬得动——`move_qt_weights` 只是保险）。

    出数 = `last_hidden_state`（norm 之后）：norm 在流式组里，算前上卡，不会设备错位。
    `rotary_emb` 不用搬：forward 内自适应输入设备。线性注意力层的 conv1d 权重在层模块
    子树里，随块一起搬。基座 = `quant/streaming.py`。
    """
    from neolab.quant.mount import move_qt_weights
    from neolab.quant.streaming import attach_streamed_groups

    model.embed_tokens.to(device)
    move_qt_weights(model.embed_tokens, device)
    return attach_streamed_groups([*model.layers, model.norm],
                                  device=device, buffer_device=buffer_device)


def te_release(model):
    """条件编完交还显存（`release_role_after_condition` 政策的落地动作：常驻字节先算后清）。"""
    freed = resident_bytes(model)
    for mod in model.modules():
        for name in list(mod._parameters):
            mod._parameters[name] = None
        w = mod.__dict__.get("weight")
        if w is not None and not isinstance(w, torch.nn.Parameter):
            mod.weight = None
    model.to("meta")
    return freed


