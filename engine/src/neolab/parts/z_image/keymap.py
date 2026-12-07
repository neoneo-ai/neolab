"""Z-Image 的键位与形状事实（header-only：不载权重、不要 GPU）。

本机事实来源 = `reports/spike/zimage_facts.txt`（探针 `scripts/spike/probe_zimage.py`，
原始清单 `reports/spike/zimage_header.json`）；架构常数来源 = 本机 ComfyUI 的
`comfy/model_detection.py:555-595`（Lumina2/Z-Image 的 unet_config 反解）与
`comfy/ldm/lumina/model.py`（NextDiT 前向数学）。只读公式，不 import ComfyUI。

DiT（`z_image_turbo_bf16.safetensors` 453 键，逐键实测）：

    x_embedder.{weight,bias}              (3840, 64)   64 = patch^2 x 16 潜通道
    cap_embedder.0.weight                 (2560,)      RMSNorm(cap_feat_dim)
    cap_embedder.1.{weight,bias}          (3840, 2560)  文本条件入口
    t_embedder.mlp.0 / .2                 (1024,256)/(256,1024)  时间 MLP
    layers.N.attention.qkv                (11520, 3840) = 3 x 3840（q|k|v 等宽三段）
    layers.N.attention.out                (3840, 3840)
    layers.N.attention.{q,k}_norm         (128,)       头内 RMS
    layers.N.feed_forward.w1/w2/w3        (10240,3840)/(3840,10240)/(10240,3840)
    layers.N.{attention,ffn}_norm{1,2}    (3840,)
    layers.N.adaLN_modulation.0.{w,b}     (15360, 256) = Linear(256, 4*dim)，**无 SiLU**
    noise_refiner.N.*                     与主干层同形（带 adaLN）
    context_refiner.N.*                   同形但**无 adaLN**（modulation=False）
    final_layer.linear.{w,b}              (64, 3840)
    final_layer.adaLN_modulation.1.{w,b}  (3840, 256)（SiLU 在 .0，无参数）
    x_pad_token / cap_pad_token           (1, 3840)    pad_tokens_multiple=32 的标记

与 Lumina2 的**键名级**区分（`detect` 只吃键集，不碰形状）：Z-Image 的 adaLN 是
`adaLN_modulation.0`（无 SiLU 前件），Lumina2 是 `adaLN_modulation.1`（SiLU 在 0）；
Z-Image 必带 `x_pad_token` + `cap_pad_token`（pad_tokens_multiple 只在 Z-Image 分支开）。

与 MOSS 的区分：MOSS 同为 `layers.N` 前缀，但层内是 `proj.{qkv,o,ffn_up_gate,ffn_down}`
+ `norm1/norm2` + `shared_block_modulation`；Z-Image 是 `attention.{qkv,out}` +
`feed_forward.{w1,w2,w3}` + `adaLN_modulation.N` + `cap_embedder`。两边互为负标记。
"""
from __future__ import annotations

import re

from neolab.quant.header import MODEL_PREFIXES, is_sidecar

# ---- 解剖常数（`model_detection.py:555-595` + 本机 header 逐键实测） ----
ZIMAGE_DIM = 3840                     # 隐藏宽度（cap_embedder.1 的行宽）
ZIMAGE_HEADS = 30                     # q 头数
ZIMAGE_KV_HEADS = 30                  # k/v 头数（Z-Image 无 GQA：qkv = 3*dim）
ZIMAGE_HEAD_DIM = 128
ZIMAGE_FFN_MULTIPLE_OF = 256
ZIMAGE_FFN_MULTIPLIER = 8.0 / 3.0
ZIMAGE_FFN_WIDTH = 10240              # int(8/3*3840) 对齐 256 的倍数
ZIMAGE_LATENT_CHANNELS = 16
ZIMAGE_PATCH = 2
ZIMAGE_EMBED_IN = 64                  # patch^2 x 16 = DiT 入口宽
ZIMAGE_CAP_FEAT_DIM = 2560            # == TE 出数宽（Qwen3-4B hidden）
ZIMAGE_AXES_DIMS = (32, 48, 48)       # 三轴 RoPE 轴宽，和 = head_dim
ZIMAGE_AXES_LENS = (1536, 512, 512)   # 只作记录（EmbedND 不消费 axes_lens）
ZIMAGE_ROPE_THETA = 256.0
ZIMAGE_NORM_EPS = 1e-5
ZIMAGE_T_EMBED_DIM = 256              # sinusoid 维（TimestepEmbedder.frequency_embedding_size）
ZIMAGE_T_HIDDEN = 1024                # min(dim, 1024)
ZIMAGE_MOD_IN = 256                   # min(dim, 256)（z_image_modulation 档）
ZIMAGE_MOD_TOKENS = 4                 # scale_msa | gate_msa | scale_mlp | gate_mlp
ZIMAGE_TIME_SCALE = 1000.0
ZIMAGE_PAD_MULTIPLE = 32
ZIMAGE_LAYERS = (12, 64)              # 层数合理窗（本机 8 发实测全是 30）
ZIMAGE_LAYERS_MEASURED = 30
ZIMAGE_REFINER_LAYERS = (1, 4)        # noise/context refiner 的合理层数窗
ZIMAGE_REFINERS_MEASURED = 2
ZIMAGE_SPATIAL_DOWN = 8               # Flux.1 AE 的空间下采样
ZIMAGE_LATENT_ALIGN = 16              # AE /8 x patch 2
ZIMAGE_SHIFT = 3.0                    # supported_models.py:1246-1249 ZImage.sampling_settings
ZIMAGE_SIGMA_MAX = 1.0
ZIMAGE_STEPS_DEFAULT = 9              # Turbo 出厂档（少步蒸馏）
ZIMAGE_CFG_DEFAULT = 1.0
ZIMAGE_RES_EXAMPLE = (832, 1216)

# ---- LoRA 目标 -> (out_features, in_features)（本机 139 发实测 + DiT header 事实） ----
ZIMAGE_WIDTHS = {
    "attention.qkv": (ZIMAGE_DIM * 3, ZIMAGE_DIM),
    "attention.to_q": (ZIMAGE_DIM, ZIMAGE_DIM),
    "attention.to_k": (ZIMAGE_DIM, ZIMAGE_DIM),
    "attention.to_v": (ZIMAGE_DIM, ZIMAGE_DIM),
    "attention.out": (ZIMAGE_DIM, ZIMAGE_DIM),
    "attention.to_out.0": (ZIMAGE_DIM, ZIMAGE_DIM),
    "feed_forward.w1": (ZIMAGE_FFN_WIDTH, ZIMAGE_DIM),
    "feed_forward.w2": (ZIMAGE_DIM, ZIMAGE_FFN_WIDTH),
    "feed_forward.w3": (ZIMAGE_FFN_WIDTH, ZIMAGE_DIM),
    "adaLN_modulation.0": (ZIMAGE_MOD_TOKENS * ZIMAGE_DIM, ZIMAGE_MOD_IN),
    "x_embedder": (ZIMAGE_DIM, ZIMAGE_EMBED_IN),
    "cap_embedder.1": (ZIMAGE_DIM, ZIMAGE_CAP_FEAT_DIM),
    "t_embedder.mlp.0": (ZIMAGE_T_HIDDEN, ZIMAGE_T_EMBED_DIM),
    "t_embedder.mlp.2": (ZIMAGE_T_EMBED_DIM, ZIMAGE_T_HIDDEN),
    "final_layer.linear": (ZIMAGE_EMBED_IN, ZIMAGE_DIM),
    # 出口层的 adaLN（`final_layer.adaLN_modulation.1` = Linear(min(dim,256), dim) 带 SiLU）：
    # 真件 LoRA 里是常见目标（`redcraftRedzimage..._redzimage15AIO` 实测带这一对）
    "final_layer.adaLN_modulation.1": (ZIMAGE_DIM, ZIMAGE_MOD_IN),
}
ZIMAGE_LORA_TARGETS = tuple(ZIMAGE_WIDTHS)
# 层内目标 / 块外目标两份表（`zimage_lora_targets` 用：层路径只吃层内 10 件，
# 块外 6 件走 `ZIMAGE_LORA_GLOBAL_BY_WIDTH` 按实测宽度定档）
ZIMAGE_LORA_LAYER_TARGETS = ("attention.qkv", "attention.to_q", "attention.to_k",
                             "attention.to_v", "attention.out", "attention.to_out.0",
                             "feed_forward.w1", "feed_forward.w2", "feed_forward.w3",
                             "adaLN_modulation.0")
ZIMAGE_LORA_GLOBAL_TARGETS = ("x_embedder", "cap_embedder.1", "t_embedder.mlp.0",
                              "t_embedder.mlp.2", "final_layer.linear",
                              "final_layer.adaLN_modulation.1")
# 融合档 qkv 的段顺序（取证 = `comfy/utils.py:z_image_to_diffusers`：to_q/to_k/to_v 写成
# `(qkv, (0, i*hidden, hidden))` = 按行切三段、顺序 q|k|v；DiT 侧读法 =
# `comfy/ldm/lumina/model.py:145-153` 的 `torch.split(qkv, [n_heads*hd, n_kv*hd, n_kv*hd])`，
# Z-Image 的 n_kv == n_heads -> 三段等宽，两条互锁）。
ZIMAGE_FUSED_SEGMENTS = {"attention.qkv": ("attention.to_q", "attention.to_k", "attention.to_v")}
ZIMAGE_LORA_MERGE = {"attention.to_q": ("attention.qkv", 0),
                     "attention.to_k": ("attention.qkv", 1),
                     "attention.to_v": ("attention.qkv", 2)}
# 尾巴改名（低秩对的源名 != 基模权重名：`to_out.0` 是 diffusers 档写法，基模是 `out`）
ZIMAGE_LORA_RENAME = {"attention.to_out.0": "attention.out"}

# ---- 层内键：尾巴 -> 事实说明（逐键归类的正表） ----
ZIMAGE_LAYER_FACTS = {
    "attention.qkv": "q|k|v 三段等宽融合（3*dim，n_kv == n_heads）",
    "attention.to_q": "拆开档 q（整权重无此形，LoRA 目标全是这一形）",
    "attention.to_k": "拆开档 k",
    "attention.to_v": "拆开档 v",
    "attention.out": "注意力输出投影",
    "attention.to_out.0": "拆开档输出投影（diffusers 写法）",
    "attention.q_norm": "Q 头内 RMS（头宽 128）",
    "attention.k_norm": "K 头内 RMS",
    "feed_forward.w1": "SwiGLU 上行 1",
    "feed_forward.w2": "SwiGLU 下行（列侧 = ffn 10240）",
    "feed_forward.w3": "SwiGLU 门控上行",
    "attention_norm1": "注意力前 RMS",
    "attention_norm2": "注意力残差前 RMS",
    "ffn_norm1": "FFN 前 RMS",
    "ffn_norm2": "FFN 残差前 RMS",
    "adaLN_modulation.0": "Linear(min(dim,256), 4*dim) 带 bias（z_image_modulation：无 SiLU）",
}
ZIMAGE_LAYER_REQUIRED = ("attention.qkv", "attention.out", "attention.q_norm", "attention.k_norm",
                         "feed_forward.w1", "feed_forward.w2", "feed_forward.w3",
                         "attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2")
ZIMAGE_MAIN_REQUIRED = ZIMAGE_LAYER_REQUIRED + ("adaLN_modulation.0",)
ZIMAGE_GLOBAL_REQUIRED = ("x_embedder.weight", "cap_embedder.1.weight", "t_embedder.mlp.0.weight",
                          "t_embedder.mlp.2.weight", "final_layer.linear.weight",
                          "final_layer.adaLN_modulation.1.weight",
                          "noise_refiner.0.attention.qkv.weight",
                          "context_refiner.0.attention.qkv.weight",
                          "layers.0.adaLN_modulation.0.weight")
ZIMAGE_PAD_KEYS = ("x_pad_token", "cap_pad_token")
ZIMAGE_EXTRA_SIDECARS = ()

_LAYER_RE = re.compile(r"^(layers|noise_refiner|context_refiner)\.(\d+)\.")
_TAIL_STRIP = re.compile(r"\.(weight|bias)$")


def _bare(key):
    """单键剥已知 repack 前缀（权重键与 scale 附属键的前缀要逐键对账，不能整副一刀）。"""
    return next((key[len(p):] for p in MODEL_PREFIXES if key.startswith(p)), key)


def zimage_is_sidecar(key):
    """附属键判定（量化 sidecar + 家族额外档 `ZIMAGE_EXTRA_SIDECARS`，当前为空）。"""
    return is_sidecar(key) or key.endswith(ZIMAGE_EXTRA_SIDECARS)


def zimage_bare_key(key):
    return _bare(key)


def zimage_bare_keys(keys):
    return [_bare(k) for k in keys if k != "__metadata__" and not zimage_is_sidecar(k)]


def zimage_prefixes(keys):
    """这副键里实际出现的前缀集合（裸键记 ""，混合前缀必须可见、不静默归一）。"""
    return sorted({next((p for p in MODEL_PREFIXES if k.startswith(p)), "")
                   for k in keys if k != "__metadata__"})


def zimage_dit_prefix(keys):
    keys = [k for k in keys if k != "__metadata__"]
    return next((p for p in MODEL_PREFIXES if keys and all(k.startswith(p) for k in keys)), "")


def _indices(bare_keys, group):
    return sorted({int(m.group(2)) for k in bare_keys
                   if (m := _LAYER_RE.match(k)) and m.group(1) == group})


def zimage_layers(bare_keys):
    return _indices(bare_keys, "layers")


def zimage_refiners(bare_keys):
    return {g: _indices(bare_keys, g) for g in ("noise_refiner", "context_refiner")}


def _tails_of(bare_keys, group, idx):
    pref = f"{group}.{idx}."
    return {k[len(pref):] for k in bare_keys if k.startswith(pref)}


def _has(tails, required):
    return all(any(t == s or t.startswith(s + ".") for t in tails) for s in required)

def classify_zimage_dit(keys):
    """逐键分类：`{prefix, prefixes, layers, refiners, layer_keys, global_keys, unmapped, sidecars}`。

    `unmapped` = 看得见但不属于任何已知类别的键。M-Z1 的验收点就是本机真发 `unmapped == []`：
    出现新键形必须在这里显式冒出来（装载期骨架对账同一条口径），不静默丢、不"看起来像"。
    """
    heads = {s.split(".")[0] for s in ZIMAGE_GLOBAL_REQUIRED} | {s.split(".")[0]
                                                                 for s in ZIMAGE_PAD_KEYS}
    out = {"prefix": zimage_dit_prefix(keys), "prefixes": zimage_prefixes(keys),
           "layers": [], "refiners": {"noise_refiner": [], "context_refiner": []},
           "layer_keys": {}, "global_keys": {}, "unmapped": [], "sidecars": {}}
    for key in keys:
        if key == "__metadata__" or zimage_is_sidecar(key):
            tail = _bare(key).rsplit(".", 1)[-1]
            out["sidecars"][tail] = out["sidecars"].get(tail, 0) + 1
            continue
        k = _bare(key)
        if (m := _LAYER_RE.match(k)) is not None:
            group, idx = m.group(1), int(m.group(2))
            tail = k[m.end():]
            bucket = out["layers"] if group == "layers" else out["refiners"][group]
            bucket.append(idx)
            out["layer_keys"].setdefault((group, idx), []).append(tail)
            base = _TAIL_STRIP.sub("", tail)
            known = any(base == s or base.startswith(s + ".") or tail.startswith(s + ".")
                        for s in ZIMAGE_LAYER_FACTS)
            if not known:
                out["unmapped"].append(key)
            continue
        if k.split(".")[0] in heads:
            out["global_keys"].setdefault(k.split(".")[0], []).append(k)
        else:
            out["unmapped"].append(key)
    out["layers"] = sorted(set(out["layers"]))
    out["refiners"] = {g: sorted(set(v)) for g, v in out["refiners"].items()}
    out["n_layers"] = len(out["layers"])
    return out


def zimage_is_dit_keys(keys):
    """键集合是不是 Z-Image DiT：层数窗 + 块外必需键 + pad 键 + 半数以上层键形齐全。

    两条键名级互锁（`detect` 只吃键集，不碰形状）：
      · `layers.0.adaLN_modulation.0.weight` 在必需表里 = z_image_modulation 档
        （Lumina2 的 adaLN 是 `adaLN_modulation.1`，SiLU 占 0 位）；
      · `x_pad_token` + `cap_pad_token` 在 = `pad_tokens_multiple` 只在 Z-Image 分支开。
    `context_refiner.*` 带 adaLN 直接判否（`modulation=False` 是本族前向硬口径）。
    """
    info = classify_zimage_dit(keys)
    if not ZIMAGE_LAYERS[0] <= info["n_layers"] <= ZIMAGE_LAYERS[1]:
        return False
    bare = zimage_bare_keys(keys)
    bare_set = set(bare)
    if any(k not in bare_set for k in ZIMAGE_GLOBAL_REQUIRED):
        return False
    if any(k not in bare_set for k in ZIMAGE_PAD_KEYS):
        return False
    main_ok = sum(1 for i in info["layers"]
                  if _has(_tails_of(bare, "layers", i), ZIMAGE_MAIN_REQUIRED))
    if main_ok < max(2, len(info["layers"]) // 2):
        return False
    ref_ok = 0
    for group, want in (("noise_refiner", ZIMAGE_MAIN_REQUIRED),
                        ("context_refiner", ZIMAGE_LAYER_REQUIRED)):
        idxs = info["refiners"].get(group, [])
        if not ZIMAGE_REFINER_LAYERS[0] <= len(idxs) <= ZIMAGE_REFINER_LAYERS[1]:
            return False
        ref_ok += sum(1 for i in idxs if _has(_tails_of(bare, group, i), want))
        if group == "context_refiner" and any(
                any(t.startswith("adaLN_modulation") for t in _tails_of(bare, group, i))
                for i in idxs):
            return False
    return ref_ok >= 2


def zimage_shape_facts(shapes):
    """(key -> shape 或 header entry) -> 裸键形状表（逐键剥前缀、去附属键）。"""
    out = {}
    for key, shape in shapes.items():
        if key == "__metadata__" or zimage_is_sidecar(key):
            continue
        out[_bare(key)] = tuple(shape["shape"] if isinstance(shape, dict) else shape)
    return out


def zimage_dit_shape_ok(shapes):
    """解剖形状对账：`(ok, mismatches)`。锚点全部是本机 8 发真件的 header 事实。

    形状对不上 = 这不是 Z-Image 解剖（或这发被改过宽度），装载期要显式失败，不"看起来像"。
    """
    sh = zimage_shape_facts(shapes)
    checks = {
        "x_embedder.weight": (ZIMAGE_DIM, ZIMAGE_EMBED_IN),
        "cap_embedder.0.weight": (ZIMAGE_CAP_FEAT_DIM,),
        "cap_embedder.1.weight": (ZIMAGE_DIM, ZIMAGE_CAP_FEAT_DIM),
        "t_embedder.mlp.0.weight": (ZIMAGE_T_HIDDEN, ZIMAGE_T_EMBED_DIM),
        "t_embedder.mlp.2.weight": (ZIMAGE_T_EMBED_DIM, ZIMAGE_T_HIDDEN),
        "layers.0.attention.qkv.weight": (ZIMAGE_DIM * 3, ZIMAGE_DIM),
        "layers.0.attention.out.weight": (ZIMAGE_DIM, ZIMAGE_DIM),
        "layers.0.attention.q_norm.weight": (ZIMAGE_HEAD_DIM,),
        "layers.0.feed_forward.w1.weight": (ZIMAGE_FFN_WIDTH, ZIMAGE_DIM),
        "layers.0.feed_forward.w2.weight": (ZIMAGE_DIM, ZIMAGE_FFN_WIDTH),
        "layers.0.adaLN_modulation.0.weight": (ZIMAGE_MOD_TOKENS * ZIMAGE_DIM, ZIMAGE_MOD_IN),
        "final_layer.linear.weight": (ZIMAGE_EMBED_IN, ZIMAGE_DIM),
        "final_layer.adaLN_modulation.1.weight": (ZIMAGE_DIM, ZIMAGE_MOD_IN),
        "x_pad_token": (1, ZIMAGE_DIM),
        "cap_pad_token": (1, ZIMAGE_DIM),
    }
    bad = []
    for key, want in checks.items():
        got = sh.get(key)
        if got is not None and got != tuple(want):
            bad.append((key, got, tuple(want)))
    return not bad, bad

def zimage_cfg_from_header(shapes):
    """header -> 骨架事实快照。形状是唯一真值，读不到的位给 None（不猜默认值）。"""
    sh = zimage_shape_facts(shapes)
    bare = list(sh)

    def w(name):
        return sh.get(name if name.endswith((".weight", ".bias")) else name + ".weight")

    cap = w("cap_embedder.1")
    qkv = w("layers.0.attention.qkv")
    ffn_w2 = w("layers.0.feed_forward.w2")
    ada = w("layers.0.adaLN_modulation.0")
    final = w("final_layer.linear")
    t0 = w("t_embedder.mlp.0")
    t2 = w("t_embedder.mlp.2")
    info = classify_zimage_dit(bare)
    dim = cap[0] if cap else (qkv[1] if qkv else None)
    heads = dim // ZIMAGE_HEAD_DIM if dim else None
    kv = (int(qkv[0]) // ZIMAGE_HEAD_DIM - heads) // 2 if qkv and heads else None
    return {
        "hidden_size": dim,
        "head_dim": ZIMAGE_HEAD_DIM,
        "num_heads": heads,
        "num_kv_heads": kv,
        "qkv_fused_width": qkv[0] if qkv else None,
        "ffn_dim": ffn_w2[1] if ffn_w2 else None,
        "ffn_multiple_of": ZIMAGE_FFN_MULTIPLE_OF,
        "ffn_dim_multiplier": ZIMAGE_FFN_MULTIPLIER,
        "modulation_tokens": ada[0] // dim if ada and dim else None,
        "modulation_in": ada[1] if ada else None,
        "ada_ln_silu": False,
        "layers": list(ZIMAGE_LAYERS),
        "num_layers": info["n_layers"],
        "noise_refiner_layers": len(info["refiners"]["noise_refiner"]),
        "context_refiner_layers": len(info["refiners"]["context_refiner"]),
        "in_channels": ZIMAGE_LATENT_CHANNELS,
        "patch_size": ZIMAGE_PATCH,
        "embedder_in_channels": w("x_embedder")[1] if w("x_embedder") else None,
        "unpatch_out_channels": final[0] if final else None,
        "cap_feat_dim": cap[1] if cap else None,
        "time_embed_freq_dim": t0[1] if t0 else None,
        "time_embed_hidden": t0[0] if t0 else None,
        "time_embed_out": t2[0] if t2 else None,
        "axes_dims": list(ZIMAGE_AXES_DIMS),
        "axes_lens": list(ZIMAGE_AXES_LENS),
        "rope_theta": ZIMAGE_ROPE_THETA,
        "norm_eps": ZIMAGE_NORM_EPS,
        "time_scale": ZIMAGE_TIME_SCALE,
        "pad_tokens_multiple": ZIMAGE_PAD_MULTIPLE
        if all(k in sh for k in ZIMAGE_PAD_KEYS) else None,
        "qk_norm": True,
        "latent_channels": ZIMAGE_LATENT_CHANNELS,
        "spatial_down": ZIMAGE_SPATIAL_DOWN,
        "prefixes": zimage_prefixes(bare),
    }

