"""Z-Image 的条件塔（Qwen3-4B 文本塔）装载与编码（M-Z2 刀2）。

骨架 = `transformers` 原生 `Qwen3Model`（本机 5.24.0 有），参图键名 = header 键去掉 `model.` 前缀
（本机 `qwen_3_4b*.safetensors` 就是 HF 的 `model.*` 布局）；量化域直挂复用 `quant/mount.py` +
`quant/dequant.py:iter_entries` —— 与 DiT 的 int8 路同一套基建，不新写反量化器。

本机 TE 件（`F:/models/text_encoders/`，逐件事实见 `reports/spike/zimage_facts.txt`）：
  · `qwen_3_4b.safetensors` 398 键全 BF16（plain 档）；
  · `qwen_3_4b_int8_convrot.safetensors` 1134 键 = 643 权重（245 组 int8_convrot 逐行 scale +
    153 plain BF16 + 245 条 `.input_scale`，SmoothQuant 入口标量，骨架里没有对应位 ->
    计划内丢弃并记明账）+ `weight_scale`/`comfy_quant` 侧车；
  · `qwen_3_4b_fp8_mixed.safetensors` 是 fp8 与 **nvfp4 混装**（12 张 `{"format":"nvfp4"}` 侧车）
    —— Z-Image 侧没有 nvfp4 取证件，整发显式拒绝，不挑能装的一半。

三条硬口径（参照实现逐条取证，写死在代码里）：
  1. 出数 = **第 34 层（0 基）的输出** = `hidden_states[-2]`：ComfyUI 的
     `text_encoders/z_image.py:Qwen3_4BModel(layer="hidden", layer_idx=-2,
     layer_norm_hidden_state=False)`；`llama.py:884-922` 里 `intermediate_output = 36-2 = 34` 且在
     `self.norm` 之前 `clone`，`sd1_clip.py:279` 传 `final_layer_norm_intermediate=False`
     —— **末层丢掉、final norm 不吃**（与 MOSS 取 final norm 之后是同一条判据的两个方向）。
  2. 模板 = `z_image.py:15` 逐字：`<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n`；
     tokenizer = `qwen25_tokenizer` 目录的 `Qwen2Tokenizer`，`pad=151643`、无 start/end token、
     `pad_to_max_length=False`（单条 prompt 就是模板 token，不掺 pad：DiT 侧 `cap_mask` 在参照里是
     `None`（`lumina/model.py:721`），条件里多出来的 pad 谁也挡不住）。
  3. 批量侧 pad 位 `attention_mask=0`（pad 不进注意力），`position_ids = arange(S)`。
"""
from __future__ import annotations

import functools
import json
import os
import re
from pathlib import Path

import torch

from neolab.errors import EngineError
from neolab.quant.dequant import dequant_int8_weight, iter_entries
from neolab.quant.header import data_base, read_header
from neolab.quant.mount import (
    attach_qt,
    build_empty,
    move_qt_weights,
    put_param,
    qt_fp8_from,
    qt_from,
    resident_bytes,
)
from neolab.quant.sidecar import is_sidecar

# 资产路径不在零件层落地（体系闸 R6：唯一真源 = `core/registry.py`）：装载一律要调用方给路径。
# tokenizer 目录（qwen25_tokenizer，与 H3 条件塔同一份，非模型资产）= 调用方传路径或 env
# `NEO_TE_TOKENIZER`；机器本地供应位（ComfyUI 安装目录一类）不是代码知识，不写死盘符。

TE_TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"      # z_image.py:15
TE_PAD_TOKEN = 151643                                                        # z_image.py:9
TE_EMPTY_PROMPT_FALLBACK = " "
TE_MAX_LENGTH = 4096

# 骨架常数（comfy/text_encoders/llama.py:225-246 的 Qwen3_4BConfig 与 HF Qwen3-4B 同档）
TE_HIDDEN = 2560
TE_FFN = 9728
TE_LAYERS = 36
TE_HEADS = 32
TE_KV_HEADS = 8
TE_HEAD_DIM = 128
TE_VOCAB = 151936
TE_RMS_EPS = 1e-6
TE_ROPE_THETA = 1000000.0

TE_CAPTURE = -2                     # 出数位 = hidden_states[-2]（口径 1）
TE_DROP_SUFFIXES = (".input_scale",)
TE_DROP_PREFIXES = ("lm_head.", "model.visual.")
_NO_QT_TARGETS = ("embed_tokens.weight",)   # 查表路要 fp 域权重（int8 核只吃矩阵乘）


def header_shapes(path):
    """header -> `{键: 形状}`（不含 `__metadata__`；各 part 模块自带同款小函数）。"""
    header = read_header(path)
    return {k: list(v["shape"]) for k, v in header.items() if k != "__metadata__"}


def te_cfg(shapes, strict=True):
    """header -> 骨架 kwargs（层数/hidden/GQA/ffn 全从形状反解，不硬编码层数）。

    `strict=True` 时对不上出厂档（4B = 2560/9728 + 36 层）就显式 `te_shape_bad`：Z-Image 的
    `cap_feat_dim` 写死在 DiT 权重里（2560），条件塔换宽度 = 条件宽对不上骨架。
    """
    lay = sorted({int(m.group(1)) for k in shapes
                  if (m := re.search(r"^model\.layers\.(\d+)\.", k))})
    if not lay:
        raise EngineError("te_shape_bad", "TE header 里没有 model.layers.N.* —— 不是文本塔解剖")
    for key in ("model.embed_tokens.weight", "model.layers.0.self_attn.q_norm.weight",
                "model.layers.0.self_attn.q_proj.weight",
                "model.layers.0.self_attn.k_proj.weight",
                "model.layers.0.mlp.gate_proj.weight"):
        if key not in shapes:
            raise EngineError("te_shape_bad", f"TE header 缺 {key} —— 反解不出骨架参数")
    shapes = {k: list(v) for k, v in shapes.items()}
    head = int(shapes["model.layers.0.self_attn.q_norm.weight"][0])
    cfg = {
        "vocab_size": int(shapes["model.embed_tokens.weight"][0]),
        "hidden_size": int(shapes["model.embed_tokens.weight"][1]),
        "intermediate_size": int(shapes["model.layers.0.mlp.gate_proj.weight"][0]),
        "num_hidden_layers": max(lay) + 1,
        "head_dim": head,
        "num_attention_heads": int(shapes["model.layers.0.self_attn.q_proj.weight"][0]) // head,
        "num_key_value_heads": int(shapes["model.layers.0.self_attn.k_proj.weight"][0]) // head,
        "rms_norm_eps": TE_RMS_EPS,
        "rope_theta": TE_ROPE_THETA,
        "tie_word_embeddings": False,
    }
    if strict:
        want = {"vocab_size": TE_VOCAB, "hidden_size": TE_HIDDEN, "intermediate_size": TE_FFN,
                "num_hidden_layers": TE_LAYERS, "head_dim": TE_HEAD_DIM,
                "num_attention_heads": TE_HEADS, "num_key_value_heads": TE_KV_HEADS}
        bad = {k: (cfg[k], v) for k, v in want.items() if cfg[k] != v}
        if bad:
            raise EngineError("te_shape_bad",
                              f"TE 解剖与 Z-Image 的 4B 出厂档不符：{bad}"
                              "（DiT 的 cap_feat_dim=2560 写死在权重里，宽度对不上不装）",
                              details={"got": cfg, "want": want})
        if f"model.layers.{TE_LAYERS}.self_attn.q_proj.weight" in shapes:
            raise EngineError("te_shape_bad", f"层数超出 4B 出厂档（{TE_LAYERS} 层）")
    return cfg



def te_signature(shapes):
    """Z-Image TE 签名（解析期执法用）：**纯文本** Qwen3-4B 的 4B 形状档位。

    正标记（全按形状）：`model.embed_tokens (151936,2560)` + `q_proj (4096,2560)` +
    `k_proj (1024,2560)` + `gate_proj (9728,2560)` + `q_norm (128,)` + `model.norm (2560,)` +
    第 35 层在、第 36 层不在（层数恰 36）。
    负标记（本机实测，逐条进测试）：
      · Qwen3-VL 4B 文本塔**同形状**但带 `model.visual.*` 视觉塔 —— Z-Image 的条件塔没有视觉塔；
      · Qwen3-8B（hidden 4096 / ffn 12288）宽度档互斥；
      · MOSS 的 Qwen3.5（`model.language_model.*` 前缀）键轴不同；
      · Qwen2-VL 系（`qwen_image` 的 TE）没有 `self_attn.q_norm` —— 也不命中。
    口径 = **装载兼容**：同解剖的量化/微调发共用签名（`te_cfg` 逐档核过才装）。

    形状位两头都吃：`registry.header_shapes` 给 tuple、本件 `header_shapes` 给 list，
    入口统一成 list 再比对（比对写成 list 是为了与骨架装载侧同一份事实）。
    """
    shapes = {k: list(v) for k, v in dict(shapes).items()}
    if shapes.get("model.embed_tokens.weight") != [TE_VOCAB, TE_HIDDEN]:
        return False
    if shapes.get("model.layers.0.self_attn.q_proj.weight") != [TE_HEADS * TE_HEAD_DIM, TE_HIDDEN]:
        return False
    if shapes.get("model.layers.0.self_attn.k_proj.weight") != [TE_KV_HEADS * TE_HEAD_DIM,
                                                                TE_HIDDEN]:
        return False
    if shapes.get("model.layers.0.mlp.gate_proj.weight") != [TE_FFN, TE_HIDDEN]:
        return False
    if shapes.get("model.layers.0.self_attn.q_norm.weight") != [TE_HEAD_DIM]:
        return False
    if shapes.get("model.norm.weight") != [TE_HIDDEN]:
        return False
    if "model.visual.patch_embed.proj.weight" in shapes:
        return False
    if f"model.layers.{TE_LAYERS - 1}.self_attn.q_proj.weight" not in shapes:
        return False
    return f"model.layers.{TE_LAYERS}.self_attn.q_proj.weight" not in shapes


def te_key_map(shapes):
    """header 键 -> `Qwen3Model` 参数名（HF 的 `model.*` 前缀就是模型本体，去掉即对上位）。

    计划内丢弃逐条记数：`.input_scale`（SmoothQuant 入口标量，骨架无对应位）、`lm_head.*`、
    `model.visual.*`；其余解释不了的键由装载侧记进 `unexpected`（不静默）。
    """
    targets, dropped = {}, {}
    for key in shapes:
        if is_sidecar(key):
            continue
        if key.endswith(TE_DROP_SUFFIXES):
            tail = key.rsplit(".", 1)[-1]
            dropped[tail] = dropped.get(tail, 0) + 1
            continue
        if key.startswith(TE_DROP_PREFIXES):
            head = key.split(".")[0]
            dropped[head] = dropped.get(head, 0) + 1
            continue
        if not key.startswith("model."):
            continue
        targets[key] = key[len("model."):]
    return targets, dropped


def te_is_dropped(key):
    """计划内丢弃的键（骨架里没有对应位）：`.input_scale` / `lm_head.*` / `model.visual.*`。

    与 `unexpected` 的分别就在这条：计划内丢弃记账，计划外才是对账失败。
    """
    return key.endswith(TE_DROP_SUFFIXES) or key.startswith(TE_DROP_PREFIXES)


def te_param_keys(cfg):
    """骨架应有的参数键集（装载对账用：缺键 = 静默的垃圾条件）。"""
    keys = {"embed_tokens.weight", "norm.weight"}
    for i in range(cfg["num_hidden_layers"]):
        p = f"layers.{i}."
        keys.update({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
                     p + "self_attn.v_proj.weight", p + "self_attn.o_proj.weight",
                     p + "self_attn.q_norm.weight", p + "self_attn.k_norm.weight",
                     p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight",
                     p + "mlp.down_proj.weight", p + "input_layernorm.weight",
                     p + "post_attention_layernorm.weight"})
    return keys



def build_qwen3_template(cfg, device="cpu", dtype=torch.bfloat16):
    """空骨架：`Qwen3Config` -> `Qwen3Model`（meta 参数，构造期零显存）。

    `build_empty(param_device="meta")` 的关键是 `include_buffers=False`：rope 的 `inv_freq`
    这类 `__init__` 算好的 buffer 必须保留真值（`reports/h3/heartbeat.md` 第 1 条同一个坑）。
    """
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Model

    keys = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "head_dim",
            "num_attention_heads", "num_key_value_heads", "rms_norm_eps", "rope_theta",
            "tie_word_embeddings")
    kwargs = {k: v for k, v in cfg.items() if k in keys}
    return build_empty(lambda: Qwen3Model(Qwen3Config(**kwargs)),
                       device=device, dtype=dtype, param_device="meta")


def _sidecar_json(path, key, header):
    """读一条 `.comfy_quant` 侧车的 JSON（header-only，几十字节，不整读文件）。"""
    info = header[key]
    s, e = info["data_offsets"]
    off0 = data_base(path)
    with open(path, "rb") as f:
        f.seek(off0 + s)
        return json.loads(f.read(e - s).decode("utf-8"))


def quant_formats(path):
    """TE 件的码制分布（报告与拒绝位取数用）：`comfy_quant.format` 计数 + plain dtype。"""
    header = read_header(path)
    fmts, dtypes = {}, {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        if key.endswith(".comfy_quant"):
            fmt = _sidecar_json(path, key, header).get("format", "?")
            fmts[fmt] = fmts.get(fmt, 0) + 1
        elif is_sidecar(key):
            continue
        else:
            dtypes[info["dtype"]] = dtypes.get(info["dtype"], 0) + 1
    return {"formats": fmts, "plain_dtypes": dtypes, "keys": len(header)}


def load_qwen3_te(path, device="cpu", dtype=torch.bfloat16, quant="bf16", strict=True):
    """TE 装载：header 反解 -> 原生骨架 -> 流式落参（量化域直挂优先）。

    路径由调用方给（家族/registry 解析角色路径）；不给 = `te_path_required`，不猜默认件。

    档口径（家族 `quant_formats = ("int8","fp8","bf16")`，与 DiT 同一套请求词表）：
      · `int8` = int8 码直挂 `QuantizedTensor`；
      · `fp8`  = fp8 码直挂 `QuantizedTensor`（`TensorCoreFP8Layout`，与 DiT 同一份挂载件）；
      · `bf16` = **同一条直挂路** —— 有码就直挂，不因请求档把码展开成 bf16。
        `quant` 只进记账面（`stats["quant"]`），不改装载路径。
    反量化只落在**直挂不了**的位：`_NO_QT_TARGETS`（查表路要 fp 域权重，量化核只吃矩阵乘）。
    量化的目的是省尺寸，能直挂就不展开。
    码制执法：header 的 `comfy_quant.format` 里出现取证集合之外的档位就整发
    `quant_unsupported`（Z-Image 侧零取证，不挑能装的一半）。
    `strict=True`：missing 或 unexpected 非空即 `te_load_mismatch`。
    """
    if path is None:
        raise EngineError("te_path_required",
                          "Z-Image TE 装载要显式路径（资产路径唯一真源 = core/registry.py，"
                          "零件层不带默认件）")
    p = Path(path)
    if not p.is_file():
        raise EngineError("te_not_found", f"TE 文件不存在：{p}")
    fmts = quant_formats(p)
    foreign = {f: c for f, c in fmts["formats"].items()
               if f not in ("int8_tensorwise", "float8_e4m3fn", "fp8_scaled")}
    if foreign:
        raise EngineError("quant_unsupported",
                          f"{p.name} 的码制里有 Z-Image 未取证的档位：{foreign}"
                          "（nvfp4/mxfp4/int4 在 Z-Image 侧零取证 -> 整发拒绝，不挑能装的一半）",
                          details={"formats": fmts["formats"], "file": str(p)})
    shapes = header_shapes(p)
    cfg = te_cfg(shapes, strict=strict)
    targets, dropped = te_key_map(shapes)
    model = build_qwen3_template(cfg, device=device, dtype=dtype)
    filled = quantized = dequantized = plain = dropped_seen = 0
    seen, unexpected = set(), []
    for kind, key, *payload in iter_entries(p, dtype=dtype, keep_fp8=True,
                                            keep_int4=False, keep_nvfp4=False):
        target = targets.get(key)
        if target is None:
            if te_is_dropped(key):
                dropped_seen += 1
                continue
            unexpected.append(key)
            continue
        if kind == "int8":
            qdata, scale, convrot, group = payload
            if target in _NO_QT_TARGETS:
                put_param(model, target, dequant_int8_weight(qdata, scale, convrot, group, dtype,
                                                             key).to(device))
                dequantized += 1
            else:
                attach_qt(model, target, qt_from(qdata, scale, dtype, convrot=bool(convrot),
                                                 group=int(group or 0)))
                quantized += 1
        elif kind == "fp8":
            w, scale = payload
            if target in _NO_QT_TARGETS:
                put_param(model, target, (w.float() * scale.reshape(-1)[0]).to(dtype).to(device))
                dequantized += 1
            else:
                attach_qt(model, target, qt_fp8_from(w, scale, dtype))
                quantized += 1
        else:                                       # "fp"：plain 张量，或已反量化成 fp 的码
            put_param(model, target, payload[0].to(device))
            plain += 1
        filled += 1
        seen.add(key)
    move_qt_weights(model, device)
    model.eval()
    model.requires_grad_(False)
    got = {targets[k] for k in seen}
    required = te_param_keys(cfg)
    missing = sorted(required - got)
    if strict and (missing or unexpected):
        raise EngineError("te_load_mismatch",
                          f"TE 参图对账失败：缺 {len(missing)} 键（例 {missing[:3]}）、"
                          f"多余 {len(unexpected)} 键（例 {unexpected[:3]}）",
                          details={"missing": missing[:20], "unexpected": unexpected[:20],
                                   "required": len(required), "file": str(p)})
    stats = {"path": str(p), "keys_in_file": len(shapes), "mapped": len(targets),
             "required": len(required), "filled": filled, "quantized": quantized,
             "dequantized": dequantized, "plain": plain, "missing": len(missing),
             "missing_sample": missing[:10], "unexpected": len(unexpected),
             "unexpected_sample": unexpected[:10], "dropped": dropped,
             "dropped_seen": dropped_seen,
             "formats": fmts["formats"], "quant": quant,
             "resident_bytes": resident_bytes(model),
             "resident_gib": round(resident_bytes(model) / 2 ** 30, 3),
             "dtype": str(dtype), "device": str(device),
             "layers": cfg["num_hidden_layers"], "hidden": cfg["hidden_size"]}
    return model, cfg, stats



@functools.lru_cache(maxsize=4)
def _tokenizer_cached(directory):
    from transformers import Qwen2Tokenizer

    return Qwen2Tokenizer.from_pretrained(str(directory))


def zimage_tokenizer(directory=None):
    """Z-Image 的 tokenizer = `qwen25_tokenizer`（`Qwen2Tokenizer`，词表 151936）。

    目录 = 显式参数或 env `NEO_TE_TOKENIZER`（与 H3 条件塔同一份口径）；缺路径 / 缺词表文件
    显式拒。口径来自 `z_image.py:Qwen3Tokenizer`：同一目录 + `embedding_size=2560` +
    `pad_token=151643` + `has_start_token=has_end_token=False`。pad 位在这里钉死并与参照常数
    对账 —— pad 读错就是把 pad 的嵌入算进条件。
    """
    resolved = directory or os.environ.get("NEO_TE_TOKENIZER") or ""
    if not resolved:
        raise EngineError("te_tokenizer_missing",
                          "Z-Image tokenizer directory not given: pass it explicitly or set "
                          "env NEO_TE_TOKENIZER (qwen25_tokenizer dir with tokenizer_config.json)")
    d = Path(resolved)
    if not (d / "tokenizer_config.json").is_file():
        raise EngineError("te_tokenizer_missing",
                          f"tokenizer 目录缺 tokenizer_config.json：{d}")
    tok = _tokenizer_cached(str(d))
    if tok.pad_token_id != TE_PAD_TOKEN:
        raise EngineError("te_tokenizer_mismatch",
                          f"pad id {tok.pad_token_id} != 参照常数 {TE_PAD_TOKEN}")
    return tok


def zimage_encode_ids(tok, prompt, max_length=None):
    """模板 -> token id 序列（硬截断 4096；空 prompt 回落 `" "`，零长条件就是空条件）。"""
    cap = TE_MAX_LENGTH if max_length is None else int(max_length)
    text = str(prompt)
    if not text.strip():
        text = TE_EMPTY_PROMPT_FALLBACK
    ids = tok(TE_TEMPLATE.format(text), add_special_tokens=False)["input_ids"]
    if not ids:
        ids = tok(TE_TEMPLATE.format(TE_EMPTY_PROMPT_FALLBACK),
                  add_special_tokens=False)["input_ids"]
    return ids[:cap]


def zimage_cond_from_ids(model, rows, device=None, dtype=torch.bfloat16):
    """token id 行 -> 条件三件套 `(context, mask, pad_id)`（口径见 docstring 三条）。

    批量侧 pad：行宽取最长，pad 位 `mask=False`（pad 不进注意力）；`position_ids = arange(S)`。
    出数 = `hidden_states[TE_CAPTURE]` = 第 34 层输出（末层丢掉、final norm 不吃）。
    非有限值显式拒（NaN 进 DiT 就是整张图变灰）。
    """
    if not rows:
        raise EngineError("te_no_prompt", "条件编码要至少一条 prompt")
    width = max(len(r) for r in rows)
    dev = torch.device(device) if device is not None else model.embed_tokens.weight.device
    ids = torch.full((len(rows), width), TE_PAD_TOKEN, dtype=torch.long, device=dev)
    mask = torch.zeros((len(rows), width), dtype=torch.bool, device=dev)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = torch.tensor(row, dtype=torch.long, device=dev)
        mask[i, :len(row)] = True
    pos = torch.arange(width, dtype=torch.long, device=dev).unsqueeze(0).expand(len(rows), -1)
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask.to(ids.dtype), position_ids=pos,
                    use_cache=False, output_hidden_states=True)
    hidden = out.hidden_states[TE_CAPTURE]
    if not torch.isfinite(hidden).all():
        raise EngineError("te_cond_not_finite", f"条件出数含 NaN/Inf（prompt 行 0：{rows[0][:8]}）")
    return hidden.to(dtype), mask, TE_PAD_TOKEN


def encode_zimage_cond(model, tok, prompts, device=None, dtype=torch.bfloat16):
    """prompt 列表 -> DiT 入口的条件：`(context (B,S,2560), mask (B,S) bool, pad_id)`。"""
    rows = [zimage_encode_ids(tok, p) for p in prompts]
    return zimage_cond_from_ids(model, rows, device=device, dtype=dtype)


def attach_zimage_te_streaming(model, device="cuda", buffer_device="cpu"):
    """流式档一站式安置（Qwen3-4B 文本塔）：decoder 层 + final norm 逐组上卡/归还，
    `embed_tokens` 常驻上卡（查表热路径；`_NO_QT_TARGETS` 白名单保证它在 fp 域，
    `module.to()` 搬得动——`move_qt_weights` 只是保险）。

    `rotary_emb` 不用搬：forward 内 `inv_freq.to(x.device)` 自适应输入设备。
    出数取 `hidden_states[34]`（final norm 之前），但 forward 仍会走 norm——
    norm 在流式组里，算前上卡，不会设备错位。基座 = `quant/streaming.py`。
    """
    from neolab.quant.mount import move_qt_weights
    from neolab.quant.streaming import attach_streamed_groups

    model.embed_tokens.to(device)
    move_qt_weights(model.embed_tokens, device)
    return attach_streamed_groups([*model.layers, model.norm],
                                  device=device, buffer_device=buffer_device)


def te_release(model):
    """条件编完交还显存（`te_unload_after_condition` 政策的落地动作：常驻字节先算后清）。"""
    freed = resident_bytes(model)
    for mod in model.modules():
        for name in list(mod._parameters):
            mod._parameters[name] = None
        w = mod.__dict__.get("weight")
        if w is not None and not isinstance(w, torch.nn.Parameter):
            mod.weight = None
    model.to("meta")
    return freed


__all__ = ["TE_CAPTURE", "TE_EMPTY_PROMPT_FALLBACK",
           "TE_HEADS", "TE_HIDDEN", "TE_LAYERS", "TE_MAX_LENGTH", "TE_PAD_TOKEN",
           "TE_ROPE_THETA", "TE_TEMPLATE", "TE_VOCAB",
           "build_qwen3_template", "encode_zimage_cond", "header_shapes", "load_qwen3_te",
           "quant_formats", "te_cfg", "te_is_dropped", "te_key_map", "te_param_keys",
           "te_release", "te_signature", "zimage_cond_from_ids", "zimage_encode_ids",
           "zimage_tokenizer"]
