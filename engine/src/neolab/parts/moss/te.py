r"""MOSS-Image 文本编码器（Qwen3.5）的 header 侧解剖（M10 第一刀）：只读 header，不载权重。

**官方模板用哪一发**（`<comfy>/user/default/workflows/image_moss_image_t2i.json`）：`CLIPLoader =
qwen3.5_9b_w4a8_gptq.safetensors`（type = `moss_image`；本机无这一档）。
本机有**同解剖**的 `text_encoders/qwen3.5_9b_int8_convrot.safetensors`（9 748 121 532 B）：
1409 键 / v5 布局 / 32 层（0..31）/ hidden 4096 / vocab 248320 / 线性注意力 + visual + MTP 全可见 /
`missing=[]` → 签名与解剖面**已由真件验真**（`tests/test_moss_header.py::test_moss_te_real_file_matches_anatomy`）；
发布档 `MOSS-Image-Dev-2606-Base_te`（48 层 / 8.85 GB）本机仍无，48 层这条只是上游事实。
本机 header 事实（`scripts/spike/m10_probe_families.py` 第二节复现）：
  · 布局 = **v5**（`model.language_model.layers.N.*`，48 层）+ `lm_head.weight`。
    本引擎的 Qwen TE builder 认的是 Qwen3-VL 的**经典布局**（`parts/qwen3vl/te.py:te_manifest_facts`
    的正则是 `^model\.layers\.(\d+)\.`）—— v5 布局在这条路上直接落空；
  · 混合注意力：`self_attn.{q,k,v,o}_proj`（带 `q_norm`/`k_norm`）之外还有**线性注意力块**
    `linear_attn.{conv1d,A_log,dt_bias,in_proj_a,in_proj_b,in_proj_qkv,in_proj_z,norm}`
    （Gated DeltaNet 那一路）—— 本引擎 `attn/` 只有 flex/segmented/float16 三条 SDPA 路，没有线性注意力核；
  · 多模态塔在 TE 侧：`model.visual.*`；另有 MTP 侧车 `mtp.{fc1,fc2,norm,pre_norm,head}.weight` +
    `mtp.layers.N.eNorm.weight`（本引擎的条件构造只吃文本 token 序列，视觉塔与 MTP 没有消费方）；
  · 量化：张量 dtype = F8_E4M3（fp8 码直存），`__metadata__` 带 `packed_state_dict.*` 与
    `modules_to_not_convert`（transformers 导出链的量化元数据，不是逐键 `.comfy_quant`）。

耦合事实（从 DiT 侧读，不猜）：`text_embedder.proj.weight` = **(3072, 4096)**
→ TE 交出的条件序列隐藏宽度必须是 4096（`TE_TEXT_HIDDEN`）。

装载位口径（M10 硬口径：能写几行，取决于本机验到了什么）：`TE_LOADABLE = True`（M10c 闭环）。
验到的事实（`tests/test_moss_te.py` 真件真数）：本机 int8 与 w4a8 两发 TE 走
`parts/moss/qwen35.py:load_qwen35_te` strict 逐键对账（426/426，missing=0、unexpected=0，
视觉塔/mtp/lm_head 分桶丢弃，量化码直挂）→ 官方模板条件编码 `(1,S,4096)` → 真 MOSS DiT
前向与零条件逐位差 > 0。留着的一条 blocker 是**新发现**（不是 M10 的旧口径）：视觉塔权重
没有消费者 = 参图条件路未实现，纯文本 T2I 不需要它；参图（`ref_kv` 联合序列）落地时才有意义。
"""
import re
from collections import Counter
from pathlib import Path

from neolab.errors import EngineError
from neolab.quant.header import read_header_ex
from neolab.quant.sidecar import is_sidecar

TE_TEXT_HIDDEN = 4096     # 条件宽：官方件 `txt.embedding_bias` 宽 4096（header 实测，M10b 闭环）
# DiT 文本流的**内部**宽是 3072（`txt_attn.*` / `txt_norm` 的解剖宽度，官方件 header 实测）：
# 那是投影之后的流内宽度，不是条件入口宽，两者别混（`MOSS_TE_FROM_OFFICIAL_FILES` 记两位）。
TE_LAYOUTS = ("v5", "classic")
TE_LOADABLE = True     # M10c：装载 + 条件 + 条件进 DiT，三条都过真件验真（tests/test_moss_te.py）
# M10b 解掉的两位（逐条记录，不抹历史）：
#   · `no_qwen35_te_builder` / `v5_layout_not_supported`：`parts/moss/qwen35.py` 用 transformers 5.24
#     原生 `Qwen3_5TextModel` 建骨架，v5 布局（`model.language_model.*`）就是它自己的布局；
#   · `linear_attn_op_missing`：本机不需要自写算子 —— `Qwen3_5GatedDeltaNet` 自带
#     参考 torch 实现（缺 `flash-linear-attention`/`causal_conv1d` 时官方自己回落，探针实测可用）。
# 留着的这一位是**新发现**（不是 M10 的旧口径）：视觉塔权重没有消费者 = 参图条件路未实现，
# 纯文本 T2I 不需要它；参图（`ref_kv` 联合序列）落地时这一位才有意义。
TE_LOAD_BLOCKERS = ("visual_tower_no_consumer",)   # 参图（ref_kv 联合序列）条件路未实现：纯文本 T2I 不消费视觉塔

_EMBED_KEYS = ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight")
_NORM_KEYS = ("model.language_model.norm.weight", "model.norm.weight")
_LM_HEAD_KEYS = ("lm_head.weight",)
_ATTN_TAILS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
_MLP_TAILS = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
_LINEAR_TAILS = ("linear_attn.conv1d", "linear_attn.A_log", "linear_attn.dt_bias",
                 "linear_attn.in_proj_a", "linear_attn.in_proj_b", "linear_attn.in_proj_qkv",
                 "linear_attn.in_proj_z", "linear_attn.norm")
_V5_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
_CLASSIC_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")


def te_layout(keys):
    """布局档位：`v5`（Qwen3.5 的 `model.language_model.*`）/ `classic`（Qwen3-VL 的
    `model.layers.*`）/ 空串（不是 LLM 解剖）。只看键前缀，不看文件名。"""
    keys = [k for k in keys if k != "__metadata__"]
    if any(_V5_LAYER_RE.match(k) for k in keys):
        return "v5"
    if any(_CLASSIC_LAYER_RE.match(k) for k in keys):
        return "classic"
    return ""


_TAIL_SUFFIX_STRIP = re.compile(r"\.(weight|bias)$")


def _tail_of(key, prefix):
    """层键 -> 尾段（去层前缀、去 `.weight`/`.bias`）：`0.self_attn.q_proj.weight` -> `self_attn.q_proj`。

    尾段是签名判据的最小单位 —— 不剥 `.weight` 就永远对不上 `_ATTN_TAILS`，
    真机跑过一次就现形（v5 布局的 4096 档照样签不出）。
    """
    rest = key[len(prefix):]
    return _TAIL_SUFFIX_STRIP.sub("", rest.split(".", 1)[1] if "." in rest else rest)


def te_facts(shapes):
    """(key -> header entry 或 shape) -> MOSS TE 的解剖事实 + 缺失清单 + 装载位标记。

    形状是唯一真值：`hidden`/`vocab` 从 embed 与 q_proj 的形状读，读不到给 None（不猜默认值）。
    `loadable` 是装载位（M10c 起为 True：`qwen35.py:load_qwen35_te` 已用真件验真），
    与"这份 header 像不像 MOSS 的 TE"（`te_signature`）是两件事，别混。
    """
    entries = {k: v for k, v in shapes.items() if k != "__metadata__"}
    shape_of = {k: (v["shape"] if isinstance(v, dict) else list(v)) for k, v in entries.items()}
    keys = set(shape_of)
    layout = te_layout(keys)
    layer_re = _V5_LAYER_RE if layout == "v5" else _CLASSIC_LAYER_RE
    prefix = "model.language_model.layers." if layout == "v5" else "model.layers."
    layers = sorted({int(m.group(1)) for k in keys if (m := layer_re.match(k))})
    tails = {_tail_of(k, prefix) for k in keys
             if k.startswith(prefix) and len(k) > len(prefix) and "." in k[len(prefix):]
             and not is_sidecar(k)}
    embed = next((k for k in _EMBED_KEYS if k in keys), "")
    norm = next((k for k in _NORM_KEYS if k in keys), "")
    lm_head = next((k for k in _LM_HEAD_KEYS if k in keys), "")
    vocab, hidden = (int(shape_of[embed][0]), int(shape_of[embed][1])) if embed else (None, None)
    if hidden is None:
        k0 = next((k for k in keys if k.endswith("self_attn.q_proj.weight")), None)
        hidden = int(shape_of[k0][0]) if k0 else None
    missing = [n for n, ok in (("embed_tokens", bool(embed)), ("final_norm", bool(norm)),
                               ("lm_head", bool(lm_head))) if not ok]
    missing += [f"layers.*.{t}" for t in _ATTN_TAILS + _MLP_TAILS if t not in tails]
    sidecars = Counter(k.rsplit(".", 1)[-1] for k in entries if is_sidecar(k))
    dtypes = Counter(v.get("dtype", "") for k, v in entries.items() if isinstance(v, dict))
    return {"layout": layout, "layers": [layers[0], layers[-1]] if layers else [],
            "n_layers": len(layers), "hidden": hidden, "vocab": vocab,
            "text_hidden": TE_TEXT_HIDDEN, "hidden_ok": hidden == TE_TEXT_HIDDEN,
            "embed_key": embed, "final_norm_key": norm, "lm_head_key": lm_head,
            "has_attn_tails": all(t in tails for t in _ATTN_TAILS),
            "has_mlp_tails": all(t in tails for t in _MLP_TAILS),
            "has_linear_attn": any(t in tails for t in _LINEAR_TAILS),
            "linear_attn_tails": sorted(t for t in tails if t.startswith("linear_attn.")),
            "has_visual_tower": any(k.startswith("model.visual.") for k in keys),
            "has_mtp": any(k.startswith("mtp.") for k in keys),
            "quant_sidecars": dict(sidecars), "dtypes": dict(dtypes), "keys": len(entries),
            "missing": missing, "loadable": TE_LOADABLE, "blockers": list(TE_LOAD_BLOCKERS)}

# --- Qwen3.5 条件塔：官方常数（装载器的对账基准，M10b） -----------------------------
#
# 权威源逐字取，本机文件不作口径来源：
#   TE_OFFICIAL_CONFIG      = MOSS 总配置（`text_hidden` / tokenizer 的 pad-eos-mask 三件 / DiT 常数）
#   TE_OFFICIAL_TE_CONFIG   = Qwen3.5-9B 塔的 HF 配置（本引擎 TE 骨架的全部字段）
#   TE_OFFICIAL_CHAT_TEMPLATE = 官方模板本体（`thinking` 开 / 关两形态，本引擎钉 thinking=True）
TE_OFFICIAL_ROOT = "https://huggingface.co/moss-hub/MOSS-Image-Preview/raw/main"
TE_OFFICIAL_CONFIG = f"{TE_OFFICIAL_ROOT}/config.json"
TE_OFFICIAL_TE_CONFIG = f"{TE_OFFICIAL_ROOT}/text_encoder/config.json"
TE_OFFICIAL_CHAT_TEMPLATE = f"{TE_OFFICIAL_ROOT}/processor/chat_template.jinja"

MOSS_TE_CONSTANTS = {
    # ---- 塔解剖（TE_OFFICIAL_TE_CONFIG，逐字） ----
    "vocab_size": 248320,
    "hidden_size": 4096,            # == 总配置 `text_hidden` == DiT `txt.embedding_bias` 的宽
    "intermediate_size": 12288,
    "num_hidden_layers": 32,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "full_attention_interval": 4,   # 8 全 + 24 线性，full 在 3,7,...,31（本机 header 实测同位）
    "attn_output_gate": True,       # q_proj 出两份（Q + 门）：宽 = 2*16*256 = 8192
    "attention_bias": False,
    "attention_dropout": 0.0,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "pad_token_id": 248044,
    "eos_token_id": 248044,         # 总配置 tokenizer.eos_token_id
    "mask_token_id": 248056,        # 总配置 tokenizer.mask_token_id
    "image_token_id": 248052,
    "vision_start_token_id": 248053,
    "vision_end_token_id": 248054,
    # ---- 线性注意力（Gated DeltaNet，TE_OFFICIAL_TE_CONFIG，逐字） ----
    "linear_conv_kernel_dim": 4,
    "linear_num_key_heads": 16,
    "linear_key_head_dim": 128,
    "linear_num_value_heads": 16,
    "linear_value_head_dim": 128,
}

# rope 口径冲突 —— 本引擎目前唯一"两份权威值打架"的常数，钉默认值 + 把冲突写进代码，不静默：
#   默认（官方）= TE_OFFICIAL_TE_CONFIG `rope_parameters`：rope_theta 1e7 + partial_rotary_factor 0.25
#                + mrope_interleaved true + mrope_section [11,11,10]（三段之和 = rotary 维/2 = 32）；
#   冲突（本机）= 本机 ComfyUI 侧 Qwen3.5 的 rope 默认记的是 1e6
#                （`F:\comfy\Comfyui-WF-2026.8.8\ComfyUI\comfy\text_encoders\qwen35.py` 的 rope_theta=1000000）
#                —— 那是 ComfyUI 给通用 Qwen3.5 权重用的档位，与 MOSS 官方发布件的 1e7 不是同一个数。
# 取官方的理由：本引擎装载的就是 MOSS 官方发布件，塔权重是随 1e7 发布的。
MOSS_TE_ROPE = {"rope_type": "default", "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25, "mrope_interleaved": True,
                "mrope_section": [11, 11, 10]}
MOSS_TE_ROPE_CONFLICT = {
    "official_rope_theta": 10000000.0,
    "official_source": TE_OFFICIAL_TE_CONFIG,
    "local_comfy_rope_theta": 1000000.0,
    "local_comfy_source": ("F:/comfy/Comfyui-WF-2026.8.8/ComfyUI/comfy/text_encoders/"
                           "qwen35.py（Qwen3.5 默认 rope_theta）"),
    "chosen": "official_rope_theta",
    "note": ("官方 1e7 与本机 ComfyUI 记录的 1e6 不是同一个数：装载官方件取 1e7，"
             "`load_qwen35_te(rope_theta=1e6)` 是显式的对照档（A/B 可跑，切换不静默）"),
}
# 结构 profile（装载侧的对账基准表，M10b）：官方档是钉死的参考，本机档是**实测**出来的变体。
# 两档只差一位：`linear_num_value_heads`（值头数）。本机两批发 TE（`qwen3.5_9b_int8_convrot` /
# `qwen3.5_9b_w4a8_gptq`）的 header 实测：`in_proj_qkv` 与 `conv1d` 宽 8192、`in_proj_z` 4096、
# `in_proj_a`/`A_log` 行宽 32 = 值头数 → 值头 32（官方 16）；全注意力侧（q 8192 / kv 1024 /
# head_dim 256 / intermediate 12288 / 层型交替 3,7,...,31 / kernel 4）与官方逐位相同。
MOSS_TE_PROFILE_OFFICIAL = "official_moss"
MOSS_TE_PROFILE_LOCAL_QWEN35_9B = "local_qwen35_9b"
MOSS_TE_PROFILES = {
    MOSS_TE_PROFILE_OFFICIAL: dict(MOSS_TE_CONSTANTS),
    MOSS_TE_PROFILE_LOCAL_QWEN35_9B: {**MOSS_TE_CONSTANTS, "linear_num_value_heads": 32},
}
MOSS_TE_PROFILE_EVIDENCE = {
    MOSS_TE_PROFILE_OFFICIAL: (
        "官方 `text_encoder/config.json`：linear_num_value_heads 16 -> in_proj_qkv 宽 "
        "16*128 + 16*128 + 16*128 = 6144"),
    MOSS_TE_PROFILE_LOCAL_QWEN35_9B: (
        "本机 `F:/models/text_encoders/qwen3.5_9b_int8_convrot.safetensors` header 实测："
        "layers.0.linear_attn.in_proj_qkv (8192, 4096) / conv1d (8192, 1, 4) / in_proj_z "
        "(4096, 4096) / in_proj_a (32, 4096) / A_log (32) / norm (128)"),
}


def _profile_constants(profile):
    """profile 名 -> 常数表；给 dict 就是显式常数表（对照实验用），未钉的名字直接拒。"""
    if isinstance(profile, dict):
        return profile
    if profile not in MOSS_TE_PROFILES:
        raise EngineError("te_profile_unknown",
                          f"profile {profile!r} 未钉（可选 {sorted(MOSS_TE_PROFILES)} 或 dict）")
    return MOSS_TE_PROFILES[profile]



# tokenizer 合同（tokenizer 侧事实 + 官方模板，M10b 钉死）：
#   pad = `<|endoftext|>` = 248044（官方 TE tokenizer_config 的 pad_token；与总配置 tokenizer 同源）；
#   `add_special_tokens=False` + 无 BOS（qwen2 系不注入 BOS，官方模板自带 im_start）；
#   硬截断 4096（官方 max_sequence_length 上限）；空 prompt 回落 " "（空串会出零长条件）。
MOSS_TE_TOKENIZER = {
    "class": "Qwen2Tokenizer",
    "pad_token": "<|endoftext|>",
    "pad_id": 248044,
    "eos_token": "<|im_end|>",
    "eos_id": 248046,
    "add_special_tokens": False,
    "bos": None,
    "hard_max_length": 4096,
    "source": TE_OFFICIAL_CHAT_TEMPLATE,
}
# 模板用到的特殊 token（逐字对齐官方 `processor/chat_template.jinja` 的包裹符；
# `MOSS_TE_TOKENIZER` 的 eos 就是 `MOSS_IM_END`，`<think>` 是官方 thinking 分支的前导）：
MOSS_IM_START = "<|im_start|>"
MOSS_IM_END = "<|im_end|>"
MOSS_THINK_OPEN = "<think>"

# 条件 prompt 模板（thinking=True 是官方模板本体）；模板串在调用期组装（见 `moss_te_template`）。
MOSS_TE_EMPTY_PROMPT_FALLBACK = " "

# 官方件 header 实测的对账值（`moss_image_bf16.safetensors` 2204 键，
# reports/spike/m10_dit_header.json —— 历史件，已不在库；现存清单 = `reports/spike/m10_facts_dump.txt`）：
# 条件宽与 DiT 文本流宽是**两个数**，别混。
MOSS_TE_FROM_OFFICIAL_FILES = {
    "dit_text_embed_width": 4096,     # DiT `txt.embedding_bias` 宽 = 条件塔出数宽（本引擎实测）
    "dit_text_stream_width": 3072,    # DiT 文本流解剖宽（`txt_attn.*` / `txt_norm`）：不是条件宽
}


def moss_te_template(thinking=True):
    """条件 prompt 模板串（带 `{prompt}` 占位）：thinking=False 时去掉 `<think>` 前导。"""
    head = (MOSS_IM_START + "user\n{prompt}" + MOSS_IM_END + "\n"
            + MOSS_IM_START + "assistant\n")
    return head + (MOSS_THINK_OPEN + "\n" if thinking else "")


def moss_te_prompt(text, thinking=True):
    """逐字对齐官方 `chat_template.jinja` 的 user 轮 + assistant 收尾（thinking=True 钉死）。"""
    return moss_te_template(thinking).format(prompt=str(text))



def te_signature(shapes):
    """MOSS TE 签名（解析期执法用）：v5 布局 + 三件套齐全 + 层数 >= 8 + 隐藏宽度 = 4096。

    判据是**布局 + 形状档位**，不是"出处"。本机两条负例各挡住一头（`scripts/spike/m10_probe_families.py` 第二节）：
      · Qwen3-VL 8B TE（`qwen3vl_8b_int8_convrot.safetensors`）= **classic 布局**、vocab 151936、
        36 层 —— 它的 hidden 也是 4096，所以分开它的是**布局**，不是宽度；
      · Qwen3.5 4B（`qwen3.5_4b_fp8_scaled.safetensors`）= v5 布局、hidden **2560**、无 `lm_head`
        —— 这一头挡住的正是 4096 宽度那一位。
    两条合起来才是这条签名的作用域：同布局不同宽度、同宽度不同布局，都进不来。

    4096 这一位在 M10b 闭环（不再是"未验"）：官方件的 DiT `txt.embedding_bias` 宽实测 4096 =
    `MOSS_TE_CONSTANTS["hidden_size"]`（`MOSS_TE_FROM_OFFICIAL_FILES["dit_text_embed_width"]`），
    装载侧由 `te_cfg(shapes)` 逐位对账执法（对不上显式 `EngineError`）。
    """
    facts = te_facts(shapes)
    if facts["layout"] != "v5" or facts["n_layers"] < 8:
        return False
    if facts["missing"]:
        return False
    return bool(facts["hidden_ok"])


def read_moss_te_header(path):
    """只读 header 出事实报告（不载权重、不要 GPU）。`EngineError` 只在文件不存在时抛。"""
    p = Path(path)
    if not p.is_file():
        raise EngineError("te_not_found", f"TE 文件不存在：{p}")
    header, metadata, _ = read_header_ex(p)
    facts = te_facts(header)
    facts["file"] = str(p)
    facts["bytes"] = int(p.stat().st_size)
    facts["metadata_keys"] = sorted(metadata.keys())
    return facts

# --- 装载器侧：header 反解 -> 原生 `Qwen3_5TextConfig` / 参图（M10b 第一刀） ----------
#
# 本机件是 transformers v5 的布局（`model.language_model.*` + `model.visual.*` + `mtp.*` + `lm_head.*`），
# 骨架就是 `transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5TextModel` —— 它的参图是**裸的
# `layers.N.*`**（`scripts/spike/m10_qwen35_probe.py` 实测：embed_tokens / norm /
# layers.N.{input_layernorm, post_attention_layernorm, self_attn.*, linear_attn.*, mlp.*}），
# 所以"文件键 -> 目标参名"就是剥掉 `model.` 前缀（与 ComfyUI `clip_state_dict_prefix` 同一条口径）。

_TE_MODEL_PREFIX = "model.language_model."
_TE_DROP_PREFIXES = ("model.visual.", "mtp.", "lm_head.")


def te_is_dropped(key):
    """文件侧键是否属于**按设计丢弃的组**（视觉塔 / mtp / lm_head）。

    装载侧用它区分两种"骨架里没有"：丢弃组 = 计划内（进 stats 的 dropped 账）；
    其余未映射键 = 计划外（strict 下显式 `te_load_mismatch`）。混成一条就是"多余键"假阳性。
    """
    return str(key).startswith(_TE_DROP_PREFIXES)


def _layer_key(n, suffix):
    """文件侧的层内参数键：v5 布局是 `model.language_model.layers.<n>.<suffix>`（`layers.` 是实读的）。"""
    return f"{_TE_MODEL_PREFIX}layers.{n}.{suffix}"

_TE_LINEAR_MODULES = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "conv1d",
                      "out_proj", "norm", "A_log", "dt_bias")


def te_layers(shapes):
    """逐层实测类型：块里有 `self_attn` = full_attention，有 `linear_attn` = linear_attention。

    `full_attention_interval=4` 的官方口径是"每 4 层的最后一层是全注意力"（层号 3,7,...,31）。
    这一条必须**实测**：整条 `layer_types` 决定骨架每层建哪种注意力，猜错就是把 24 层建成全注意力。
    """
    mods = {}
    for key in shapes:
        if key == "__metadata__" or not key.startswith(_TE_MODEL_PREFIX):
            continue
        rest = key[len(_TE_MODEL_PREFIX):]
        if rest.startswith("layers."):
            rest = rest[len("layers."):]
        idx, _, tail = rest.partition(".")
        if not idx.isdigit():
            continue
        mods.setdefault(int(idx), set()).add(tail.split(".")[0])
    out = []
    for idx in sorted(mods):
        m = mods[idx]
        kind = ("full_attention" if "self_attn" in m
                else "linear_attention" if "linear_attn" in m else "unknown")
        out.append({"layer": idx, "kind": kind, "modules": sorted(m)})
    return out


def te_derive(shapes):
    """header -> 塔的全部结构事实（读不到的位给 None：装载侧显式拒，不猜默认值）。

    只读**行宽**（out_features）：int4 打包件（`convrot_w4a4` / `asym_w4a8_int8`）把逻辑列宽砍半，
    行宽不受影响 —— 行宽口径天然免疫打包，不需要 sidecar 反推。
    """
    layers = te_layers(shapes)

    def shape_of(key):
        s = shapes.get(key)
        return None if s is None else tuple(s)

    def rows_of(key):
        s = shape_of(key)
        return None if s is None else int(s[0])

    embed = shape_of(_TE_MODEL_PREFIX + "embed_tokens.weight")
    full = [l["layer"] for l in layers if l["kind"] == "full_attention"]
    lin = [l["layer"] for l in layers if l["kind"] == "linear_attention"]
    f0, l0 = (full[0] if full else None), (lin[0] if lin else None)
    d = {"n_layers": len(layers), "num_hidden_layers": len(layers),
         "layers": layers, "full_layers": full, "linear_layers": lin,
         "embed_shape": embed, "vocab_size": None if embed is None else int(embed[0]),
         "hidden_size": None if embed is None else int(embed[1]),
         "final_norm_shape": shape_of(_TE_MODEL_PREFIX + "norm.weight"),
         "layer_types": [l["kind"] for l in layers]}
    if f0 is not None:
        p = lambda m: shape_of(_layer_key(f0, f"self_attn.{m}.weight"))  # noqa: E731
        q, k = p("q_proj"), p("k_proj")
        d.update({"q_proj_shape": q, "k_proj_shape": k, "v_proj_shape": p("v_proj"),
                  "o_proj_shape": p("o_proj"),
                  "q_proj_width": None if q is None else int(q[0]),
                  "kv_proj_width": None if k is None else int(k[0]),
                  "q_norm_shape": p("q_norm"), "k_norm_shape": p("k_norm")})
    if l0 is not None:
        lp = lambda m: shape_of(_layer_key(l0, f"linear_attn.{m}.weight"))  # noqa: E731
        qkv, conv = lp("in_proj_qkv"), lp("conv1d")
        d.update({"linear_qkv_shape": qkv,
                  "linear_qkv_width": None if qkv is None else int(qkv[0]),
                  "linear_z_width": rows_of(_layer_key(l0, "linear_attn.in_proj_z.weight")),
                  "linear_a_width": rows_of(_layer_key(l0, "linear_attn.in_proj_a.weight")),
                  "conv1d_shape": conv,
                  "conv_channels": None if conv is None else int(conv[0]),
                  "linear_conv_kernel_dim": None if conv is None else int(conv[-1]),
                  "A_log_shape": shape_of(_layer_key(l0, "linear_attn.A_log")),
                  "dt_bias_shape": shape_of(_layer_key(l0, "linear_attn.dt_bias")),
                  "linear_norm_shape": lp("norm"),
                  "linear_norm_width": rows_of(_layer_key(l0, "linear_attn.norm.weight")),
                  "linear_out_proj_shape": lp("out_proj"),
                  "intermediate_size": rows_of(_layer_key(l0, "mlp.gate_proj.weight"))})
    return d


def te_mismatches(d, c):
    """实测事实 `d` 对常数表 `c` 的逐位差账（空表 = 全对）。四条宽度是派生量：

      · `q_proj` 宽 = `num_attention_heads * head_dim * (2 | attn_output_gate)`（Q + 门两份）
      · `k_proj` / `v_proj` 宽 = `num_key_value_heads * head_dim`
      · `in_proj_qkv` 宽 = q(`key头数*dk`) + k(`key头数*dk`) + v(`值头数*dv`)；
        `conv1d` 通道 = 同一个数
      · `in_proj_a` / `A_log` 行宽 = 值头数；`linear_attn.norm` 宽 = `dv`
    """
    mism = []

    def check(name):
        got, want = d.get(name), c[name]
        if got is None:
            mism.append(f"{name}: header 读不到（要求 {want}）")
        elif got != want:
            mism.append(f"{name}: header {got} != 要求 {want}")

    for name in ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                 "linear_conv_kernel_dim"):
        check(name)
    want_q = c["num_attention_heads"] * c["head_dim"] * (2 if c["attn_output_gate"] else 1)
    want_kv = c["num_key_value_heads"] * c["head_dim"]
    want_qkv = (2 * c["linear_num_key_heads"] * c["linear_key_head_dim"]
                + c["linear_num_value_heads"] * c["linear_value_head_dim"])
    for name, want, label in (("q_proj_width", want_q, "self_attn.q_proj 宽"),
                              ("kv_proj_width", want_kv, "self_attn.k_proj 宽"),
                              ("linear_qkv_width", want_qkv, "linear_attn.in_proj_qkv 宽"),
                              ("conv_channels", want_qkv, "linear_attn.conv1d 通道")):
        got = d.get(name)
        if got is None:
            mism.append(f"{label}: header 读不到（要求 {want}）")
        elif got != want:
            mism.append(f"{label} {got} != 要求 {want}")
    if d.get("linear_a_width") not in (None, c["linear_num_value_heads"]):
        mism.append(f"linear_attn.in_proj_a 宽 {d['linear_a_width']} != 值头数 "
                    f"{c['linear_num_value_heads']}")
    if d.get("linear_norm_width") not in (None, c["linear_value_head_dim"]):
        mism.append(f"linear_attn.norm 宽 {d['linear_norm_width']} != 值头宽 "
                    f"{c['linear_value_head_dim']}")
    interval = c["full_attention_interval"]
    want_full = list(range(interval - 1, d["num_hidden_layers"], interval))
    if d["full_layers"] != want_full:
        mism.append(f"full 注意力层 {d['full_layers'][:5]}... != 交替 {want_full[:5]}..."
                    f"（full_attention_interval={interval}）")
    if "unknown" in d["layer_types"]:
        mism.append("有层读不出注意力类型（self_attn / linear_attn 都不在）")
    return mism


def te_profile_scan(shapes, profiles=None):
    """每个 profile 各跑一遍逐位对账 -> `{profile: [差账]}`（空表 = 该件就是这个 profile）。"""
    d = te_derive(shapes)
    return {name: te_mismatches(d, c) for name, c in (profiles or MOSS_TE_PROFILES).items()}


def te_pick_profile(shapes, profiles=None):
    """`profile="auto"` 的落点：本机 header 只能**恰好命中一个** profile 才放行。

    命中 0 个 = 显式拒（这条塔的宽度谁都不像，硬骨架就是静默垃圾条件）；命中 >1 个 = 显式拒
    （歧义不猜）。返回 `(profile, scan)`，装载侧把 profile 记进 stats。
    """
    scan = te_profile_scan(shapes, profiles)
    clean = [n for n, m in scan.items() if not m]
    if len(clean) == 1:
        return clean[0], scan
    raise EngineError(
        "te_profile_unmatched",
        f"header 反解出的宽度对已钉 profile 不完全吻合（命中 {clean}）："
        + "；".join(f"{n}: {'、'.join(m[:4])}" for n, m in scan.items()),
        details={"scan": {n: m[:8] for n, m in scan.items()},
                 "derived": {k: v for k, v in te_derive(shapes).items() if k != "layers"}})


def te_cfg(shapes, profile="official_moss", rope_theta=None, strict=True):
    """header -> `Qwen3_5TextConfig` 的 kwargs，逐位与 profile 常数对账（M10b 的执法点）。

    `profile`：`"official_moss"`（官方 `text_encoder/config.json`，钉死的参考）/
    `"local_qwen35_9b"`（本机 ComfyUI 那批发 TE 的行宽实测档，见 `MOSS_TE_PROFILES`）/
    `"auto"`（逐 profile 扫，恰好命中一个才放行）。`strict=True` 时对不上就显式 `EngineError`
    —— "文件与配置不一致"这条信息比"跑出一堆垃圾条件向量"值钱；`strict=False` 只给对照实验用。
    `rope_theta` 是给 rope 冲突（官方 1e7 / 本机 ComfyUI 记 1e6）留的显式对照档，
    默认走 `MOSS_TE_ROPE` 的官方值，切换不静默（`MOSS_TE_ROPE_CONFLICT` 记着两位）。
    """
    if profile == "auto":
        profile, _ = te_pick_profile(shapes)
    c = _profile_constants(profile)
    d = te_derive(shapes)
    mism = te_mismatches(d, c)

    if mism and strict:
        raise EngineError(
            "te_cfg_mismatch",
            f"header 与 profile {profile} 的条件塔配置对不上（装载侧显式拒，不跑垃圾条件）："
            + "；".join(mism)
            + f"｜官方源 {TE_OFFICIAL_TE_CONFIG}",
            details={"profile": profile, "mismatches": mism,
                     "derived": {k: v for k, v in d.items() if k != "layers"}})

    rope = dict(MOSS_TE_ROPE)
    if rope_theta is not None:
        rope["rope_theta"] = float(rope_theta)
    cfg = {k: c[k] for k in ("vocab_size", "hidden_size", "intermediate_size",
                             "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                             "head_dim", "full_attention_interval", "attn_output_gate",
                             "attention_bias", "attention_dropout", "hidden_act", "rms_norm_eps",
                             "tie_word_embeddings", "pad_token_id", "eos_token_id",
                             "mask_token_id", "image_token_id", "vision_start_token_id",
                             "vision_end_token_id", "linear_conv_kernel_dim",
                             "linear_num_key_heads", "linear_key_head_dim",
                             "linear_num_value_heads", "linear_value_head_dim")}
    cfg["layer_types"] = list(d["layer_types"])
    cfg["rope_parameters"] = rope
    cfg["use_cache"] = False      # 条件塔只跑一次 prefill，解码缓存是纯负担
    cfg["profile"] = profile
    cfg["strict_against_official"] = bool(strict)
    return cfg


def te_param_keys(cfg):
    """骨架应有的参数名（`Qwen3_5TextModel` 的参图，裸键）：装载前对账用。

    这张表与 transformers 真实参图的逐位一致性由 `tests/test_qwen35_te.py` 守（小骨架实测 55 键）。
    """
    keys = ["embed_tokens.weight", "norm.weight"]
    for i, kind in enumerate(cfg["layer_types"]):
        keys += [f"layers.{i}.input_layernorm.weight",
                 f"layers.{i}.post_attention_layernorm.weight"]
        if kind == "full_attention":
            keys += [f"layers.{i}.self_attn.{m}.weight"
                     for m in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")]
        else:
            keys += [f"layers.{i}.linear_attn.{m}.weight"
                     for m in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
                               "conv1d", "out_proj", "norm")]
            keys += [f"layers.{i}.linear_attn.{m}" for m in ("A_log", "dt_bias")]
        keys += [f"layers.{i}.mlp.{m}.weight" for m in ("gate_proj", "up_proj", "down_proj")]
    return keys


def te_key_map(shapes):
    """文件键 -> `Qwen3_5TextModel` 参数名（剥 `model.language_model.` 前缀）+ 分桶丢弃的组。

    `model.visual.*`（视觉塔）/ `mtp.*`（多 token 预测头）/ `lm_head.*`（词表头）三组**必须丢**：
    条件塔只要文本主干，这三组的权重在 DiT 条件路里一个数都不参与
    （ComfyUI 侧同一口径：`clip_state_dict_prefix(..., ["model.visual.", "mtp.", "lm_head."])`）。
    sidecar（`.comfy_quant` / `.weight_scale*` / `.weight_s_*`）不进参图，由量化装载器消化。
    """
    targets, dropped = {}, {}
    for key in shapes:
        if key == "__metadata__" or is_sidecar(key):
            continue
        if key.startswith(_TE_MODEL_PREFIX):
            targets[key] = key[len(_TE_MODEL_PREFIX):]
            continue
        for pre in _TE_DROP_PREFIXES:
            if key.startswith(pre):
                name = pre.rstrip(".")
                dropped[name] = dropped.get(name, 0) + 1
                break
        else:
            dropped["other"] = dropped.get("other", 0) + 1
    return targets, dropped


def te_reconcile(shapes, cfg=None):
    """装载前的参图对账：应有键 / 缺键 / 多余键 / 丢弃组，四本账一次摊开。

    条件宽度只有**一位**（`MOSS_TE_CONSTANTS["hidden_size"] = 4096`，对账值 = DiT
    `txt.embedding_bias` 宽 4096）：35 条层 taps 拼接（`35*4096` 那一派）在官方件里
    **不存在**，本机 header 也数不出这种形状 —— `tests/test_moss_te.py` 有负例守着这一条。
    """
    cfg = te_cfg(shapes) if cfg is None else cfg
    targets, dropped = te_key_map(shapes)
    required = set(te_param_keys(cfg))
    got = set(targets.values())
    return {"required": len(required), "mapped": len(targets),
            "missing": sorted(required - got), "unexpected": sorted(got - required),
            "dropped": dropped}


