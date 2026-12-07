"""MOSS-Image DiT 的键位与形状事实（M10 spike，header-only：不载权重、不要 GPU）。

本机事实来源（只读 header 的逐键形状，不读张量）：`reports/spike/m10_moss_facts.md`
（历史件，已不在库；现存清单 = `reports/spike/m10_facts_dump.txt` + `reports/spike/m10_moss_dit_keys.txt`，
探针 = `scripts/spike/m10_probe_families.py`）。权重档 = 42 层、hidden 3072。

层内键（去 repack 前缀后的尾巴，层 0 全套）：

    layers.0.norm1.{weight,bias}          逐层两组 norm
    layers.0.norm2.{weight,bias}
    layers.0.{q_norm,k_norm}.weight       头内归一（QK norm）
    layers.0.proj.qkv.weight              (9216, 3072) = q|k|v 三段等宽融合
    layers.0.proj.o.weight                (3072, 3072)
    layers.0.proj.ffn_up_gate.weight      (16384, 3072) = up|gate 两段融合
    layers.0.proj.ffn_down.weight         (3072, 8192)   = (out, in)，内宽 8192 在列侧

块外键（整模型一份）：

    shared_block_modulation.weight        (18432, 3072) = 6×3072 六 token 共享调制
    video_head_modulation.weight          (6144, 3072)  = 2×3072 输出头调制
    video_embedder.weight                 (3072, 128)   = 2×2×32 潜变量 patch 入
    final_linear_video.weight             (128, 3072)
    final_norm_video.{weight,eps}         本机 int8 发只有 `final_norm_video.weight`（gamma/eps 未现）
    time_embedding.{0,2}.{weight,bias}    (3072,256) + (3072,3072) 两层 MLP
    text_embedder.proj.{weight,bias}      (3072, 4096) ← 文本塔 hidden 必须是 4096
    text_embedder.blocks.{0,1}.*          两层 in-DiT 文本前处理塔（qkv/proj/ffn_*/norm*）
    rope.theta | rope.bands               16 元（真机 int8 发 = rope.bands, F32）

三档 repack 前缀：裸键（moss_image_*）、`model.diffusion_model.`、`diffusion_model.`。
**前缀可以混在一副文件里** —— 真机 `pornmasterMoss_v1.safetensors` 的权重是裸键、
`.weight_scale` 附属键带 `model.diffusion_model.` 前缀（546 个前缀键 + 裸 `layers.*`）。
所以剥前缀必须**逐键**做（`moss_bare_shapes`），不能"整副一个前缀"。量化附属键
（int8_convrot 逐键档）：`.comfy_quant` + `.weight_scale`（真机 168 + 168 份 = 42 层 × 4 个矩阵）。
`layers.N.comfy_attention.config` 是 ComfyUI 注意力侧的附属键，**不在**
`quant.header.QUANT_SIDECAR` 里（`is_sidecar` 认不出）→ 本文件自己过滤。

未本机验收的口径（装载期要对着参考实现读，不当事实写死）：融合切片的**段顺序**
（q|k|v 与 up|gate 的先后）、六 token 调制的**语义顺序**、sigma/shift 采样口径。
"""
from __future__ import annotations

import re

from neolab.quant.header import MODEL_PREFIXES, is_sidecar

# ---- 解剖事实（由 header 形状反解，见 `moss_cfg_from_header`）----
MOSS_HIDDEN = 3072             # 隐藏宽度（layers.0.proj.qkv.weight 的行宽侧）
MOSS_HEAD_DIM = 128            # 头宽
MOSS_HEADS = 24                # 3072 / 128；qkv 融合 = 3×hidden 三段等宽 = 全 MHA（非 GQA）
MOSS_FFN_WIDTH = 8192          # FFN 内宽（ffn_down 的列宽）
MOSS_QKV_WIDTH = 9216          # 3×3072（q|k|v 融合）
MOSS_UP_GATE_WIDTH = 16384     # 2×8192（up|gate 融合）
MOSS_EMBED_IN = 128            # video_embedder 输入 = patch² × latent 通道 = 4 × 32
MOSS_QKV_FUSED_SEGMENTS = 3    # q|k|v
MOSS_UP_GATE_FUSED_SEGMENTS = 2    # up|gate
MOSS_MOD_TOKENS = 6            # shared_block_modulation: 18432 / 3072
MOSS_HEAD_MOD_TOKENS = 2       # video_head_modulation: 6144 / 3072
MOSS_LATENT_CHANNELS = 32      # video_embedder 输入 128 = patch² × 32
MOSS_PATCH = 2
MOSS_TIME_IN = 256             # time_embedding.0 的输入宽度（正弦时间步维）
MOSS_TEXT_EMBEDDER_BLOCKS = 2  # in-DiT 文本前处理塔的层数
MOSS_TE_HIDDEN = 4096          # text_embedder.proj 的输入通道 = 文本塔 hidden
MOSS_LAYERS = (16, 64)         # 层数合理窗（本机 42 发全是 42 层）
MOSS_LAYERS_MEASURED = 42      # 本机五发 DiT 的实测层数（0..41）

# LoRA 目标 -> (out_features, in_features)：DiT 整权重 header 的逐键形状（本机事实）。
MOSS_WIDTHS = {
    "proj.q": (MOSS_HIDDEN, MOSS_HIDDEN),
    "proj.k": (MOSS_HIDDEN, MOSS_HIDDEN),
    "proj.v": (MOSS_HIDDEN, MOSS_HIDDEN),
    "proj.o": (MOSS_HIDDEN, MOSS_HIDDEN),
    "proj.qkv": (MOSS_QKV_WIDTH, MOSS_HIDDEN),
    "proj.ffn_up": (MOSS_FFN_WIDTH, MOSS_HIDDEN),
    "proj.ffn_gate": (MOSS_FFN_WIDTH, MOSS_HIDDEN),
    "proj.ffn_up_gate": (MOSS_UP_GATE_WIDTH, MOSS_HIDDEN),
    "proj.ffn_down": (MOSS_HIDDEN, MOSS_FFN_WIDTH),
}
MOSS_LORA_TARGETS = tuple(MOSS_WIDTHS)
# 融合目标 -> 段顺序（**写死未验**：本机无融合形 LoRA 样本可验，见模块尾注）。
MOSS_FUSED_SEGMENTS = {"proj.qkv": ("proj.q", "proj.k", "proj.v"),
                       "proj.ffn_up_gate": ("proj.ffn_up", "proj.ffn_gate")}

_LAYER_RE = re.compile(r"^layers\.(\d+)\.")
_TEXT_BLOCK_RE = re.compile(r"^text_embedder\.blocks\.(\d+)\.")


# ---- 层内键：尾巴 -> 事实说明 ----
MOSS_LAYER_FACTS = {
    "proj.qkv": "q|k|v 三段等宽融合（3×hidden）",
    "proj.q": "拆开档 q（本机整权重无此形，LoRA 目标里全是这一形）",
    "proj.k": "拆开档 k",
    "proj.v": "拆开档 v",
    "proj.o": "注意力输出投影",
    "proj.ffn_up_gate": "up|gate 两段融合（2×ffn）",
    "proj.ffn_down": "FFN 下行",
    "norm1": "第一组 norm",
    "norm2": "第二组 norm",
    "q_norm": "Q 头内归一",
    "k_norm": "K 头内归一",
}
# 融合档必需键（缺一层 = 这层不算 MOSS 层）
MOSS_LAYER_REQUIRED = ("proj.qkv", "proj.o", "proj.ffn_up_gate", "proj.ffn_down",
                       "norm1", "norm2", "q_norm", "k_norm")
# 拆开档必需键（同层 q/k/v 三件齐全时按拆开档认 —— LoRA 目标全是这形，骨架要认得）
MOSS_LAYER_REQUIRED_SPLIT = ("proj.q", "proj.k", "proj.v", "proj.o", "proj.ffn_down",
                             "norm1", "norm2", "q_norm", "k_norm")
# 块外必需键：缺任何一件 = 不认这族
MOSS_GLOBAL_REQUIRED = ("video_embedder.weight", "text_embedder.proj.weight",
                        "shared_block_modulation.weight", "video_head_modulation.weight",
                        "final_linear_video.weight", "time_embedding.0.weight")
# 块外可见但非必需：真机 pornmasterMoss（裁剪档）无 final_norm_video / rope
MOSS_GLOBAL_OPTIONAL = ("final_norm_video.weight", "final_norm_video.gamma",
                        "final_norm_video.eps", "rope.theta", "rope.bands",
                        "time_embedding.2.weight", "text_embedder.proj.bias")
# `.comfy_quant` / `.weight_scale` 由 `is_sidecar` 认；`.comfy_attention.config` 认不出
MOSS_EXTRA_SIDECARS = (".comfy_attention.config",)
MOSS_QUANT_SIDECARS = (".comfy_quant", ".weight_scale", ".comfy_attention.config")



def _bare(key):
    """单键剥已知 repack 前缀（逐键剥：真机 pornmasterMoss 就是权重裸键 + scale 带前缀）。"""
    return next((key[len(p):] for p in MODEL_PREFIXES if key.startswith(p)), key)


def _is_sidecar(key):
    """附属键：quant 侧（`.comfy_quant` / `.weight_scale` …）+ MOSS 的注意力侧配置键。"""
    return is_sidecar(key) or key.endswith(MOSS_EXTRA_SIDECARS)


def moss_bare_key(key):
    """公开的逐键剥前缀（装载侧要用：MOSS 的真发是裸权重键 + 带前缀的 scale 键混在一副里）。"""
    return _bare(key)


def moss_is_sidecar(key):
    """公开的附属键判定（装载侧要过滤 `.comfy_attention.config`，全局 `is_sidecar` 认不出它）。"""
    return _is_sidecar(key)


def moss_dit_prefix(keys):
    """整副键共用一个前缀时返回它（`""` / `model.diffusion_model.` / `diffusion_model.`）。

    混合前缀（真机 pornmasterMoss）返回 `""` —— 这种档要靠 `moss_prefixes` 看全，
    剥键一律走 `_bare` 逐键剥，不拿"第一个带 layers 的前缀"糊过去。
    """
    keys = [k for k in keys if k != "__metadata__"]
    return next((p for p in MODEL_PREFIXES
                 if keys and all(k.startswith(p) for k in keys)), "")


def moss_prefixes(keys):
    """这副键里实际出现的前缀集合（升序，裸键记 `""`）。混合前缀必须可见，不静默归一。"""
    return sorted({next((p for p in MODEL_PREFIXES if k.startswith(p)), "")
                   for k in keys if k != "__metadata__"})


def moss_bare_keys(keys):
    """去 repack 前缀（逐键）+ 去附属键（含 `MOSS_EXTRA_SIDECARS`）后的裸键。"""
    return [_bare(k) for k in keys if k != "__metadata__" and not _is_sidecar(k)]


def moss_layers(bare_keys):
    """层索引（升序）。输入 = `moss_bare_keys` 的输出。"""
    return sorted({int(m.group(1)) for k in bare_keys if (m := _LAYER_RE.match(k))})


def classify_moss_dit(keys):
    """MOSS DiT 的逐键分类：`{prefix, prefixes, layers, n_layers, layer_keys, global_keys,
    text_block_keys, unmapped, sidecars}`。

    `unmapped` = 看得见但不属于任何已知类别的键。M10 的验收点就是它为空：本机真机
    DiT 逐键归类，出现新键形必须在这里显式冒出来（装载期骨架对账同一条口径），
    不静默丢、不"看起来像"。`prefixes` 把混合前缀（真机 pornmasterMoss）摊开写清楚。
    """
    heads = {s.split(".")[0] for s in MOSS_GLOBAL_REQUIRED + MOSS_GLOBAL_OPTIONAL}
    out = {"prefix": moss_dit_prefix(keys), "prefixes": moss_prefixes(keys),
           "layers": [], "layer_keys": {}, "global_keys": {},
           "text_block_keys": {}, "unmapped": [], "sidecars": {}}
    for key in keys:
        if key == "__metadata__" or _is_sidecar(key):
            suffix = next((s for s in MOSS_QUANT_SIDECARS
                           if key.endswith(s) or _bare(key).endswith(s)), _bare(key))
            out["sidecars"][suffix] = out["sidecars"].get(suffix, 0) + 1
            continue
        k = _bare(key)
        if (m := _LAYER_RE.match(k)) is not None:
            tail = k[m.end():]
            idx = int(m.group(1))
            out["layers"].append(idx)
            out["layer_keys"].setdefault(idx, []).append(tail)
            if not any(tail == s or tail.startswith(s + ".") for s in MOSS_LAYER_FACTS):
                out["unmapped"].append(key)
            continue
        if _TEXT_BLOCK_RE.match(k):
            out["text_block_keys"].setdefault(k, key)
            continue
        if k.split(".")[0] in heads:
            out["global_keys"].setdefault(k.split(".")[0], []).append(k)
        else:
            out["unmapped"].append(key)
    out["layers"] = sorted(set(out["layers"]))
    out["n_layers"] = len(out["layers"])
    return out


def _layer_has(tails, required):
    """层的尾巴集合是否覆盖必需键（`norm1` 与 `norm1.weight` 同形认）。"""
    return all(any(t == s or t.startswith(s + ".") for t in tails) for s in required)


def moss_is_dit_keys(keys):
    """键集合是不是 MOSS DiT：层数在窗内 + 块外必需键齐全 + 半数以上层键形齐全。"""
    info = classify_moss_dit(keys)
    if not MOSS_LAYERS[0] <= info["n_layers"] <= MOSS_LAYERS[1]:
        return False
    if any(h not in info["global_keys"] for h in
           (s.split(".")[0] for s in MOSS_GLOBAL_REQUIRED)):
        return False
    ok = sum(1 for i in info["layers"]
             if _layer_has(set(info["layer_keys"].get(i, [])), MOSS_LAYER_REQUIRED)
             or _layer_has(set(info["layer_keys"].get(i, [])), MOSS_LAYER_REQUIRED_SPLIT))
    return ok >= max(2, len(info["layers"]) // 2)


def moss_shape_facts(shapes):
    """(key -> shape) -> 裸键形状表（逐键剥前缀、去附属键）。cfg/对账共用的底座。"""
    out = {}
    for key, shape in shapes.items():
        if key == "__metadata__" or _is_sidecar(key):
            continue
        out[_bare(key)] = tuple(shape)
    return out


def moss_dit_shape_ok(shapes):
    """解剖形状对账：`(ok, mismatches)`。MOSS_WIDTHS 是本机真机 header 的事实。

    只对各发都有的锚点说话：`ffn_up` / `ffn_gate` 拆开形只在 LoRA 里见，DiT 整权重
    里是融合形，所以不进对账表。形状对不上 = 这不是 MOSS 解剖（或这发被改过宽度），
    装载期要显式失败，不"看起来像"。
    """
    sh = moss_shape_facts(shapes)
    checks = {"layers.0.proj.qkv": MOSS_WIDTHS["proj.qkv"],
              "layers.0.proj.o": MOSS_WIDTHS["proj.o"],
              "layers.0.proj.ffn_up_gate": MOSS_WIDTHS["proj.ffn_up_gate"],
              "layers.0.proj.ffn_down": MOSS_WIDTHS["proj.ffn_down"],
              "video_embedder.weight": (MOSS_HIDDEN, MOSS_EMBED_IN),
              "final_linear_video.weight": (MOSS_EMBED_IN, MOSS_HIDDEN),
              "shared_block_modulation.weight": (MOSS_MOD_TOKENS * MOSS_HIDDEN, MOSS_HIDDEN),
              "video_head_modulation.weight": (MOSS_HEAD_MOD_TOKENS * MOSS_HIDDEN, MOSS_HIDDEN),
              "text_embedder.proj.weight": (MOSS_HIDDEN, MOSS_TE_HIDDEN),
              "time_embedding.0.weight": (MOSS_HIDDEN, MOSS_TIME_IN)}
    bad = []
    for key, want in checks.items():
        got = sh.get(key)
        if got is not None and got != tuple(want):
            bad.append((key, got, tuple(want)))
    return not bad, bad


def moss_cfg_from_header(shapes):
    """(key -> shape) -> 架构事实快照。形状是唯一真值，读不到的键给 None（不猜默认值）。

    键带任意 repack 前缀都行（含混合前缀：真机 pornmasterMoss 权重裸键 + scale 带
    `model.diffusion_model.`）：先 `moss_shape_facts` 逐键剥成裸键再查。层内宽度从层 0
    取（层 0 缺键给 None，装载期对账就会显式失败，不用层 7 的形状兜底）。
    """
    sh = moss_shape_facts(shapes)

    def w(name):
        return sh.get(name if name.endswith(".weight") else name + ".weight")

    qkv = w("layers.0.proj.qkv")
    o = w("layers.0.proj.o")
    up_gate = w("layers.0.proj.ffn_up_gate")
    ffn_down = w("layers.0.proj.ffn_down")
    mod = w("shared_block_modulation.weight")
    head_mod = w("video_head_modulation.weight")
    embed = w("video_embedder.weight")
    final = w("final_linear_video.weight")
    txt = w("text_embedder.proj.weight")
    t0 = w("time_embedding.0.weight")
    rope = sh.get("rope.theta") or sh.get("rope.bands")
    hidden = qkv[1] if qkv else (ffn_down[1] if ffn_down else None)
    heads = hidden // MOSS_HEAD_DIM if hidden else None
    return {
        "hidden_size": hidden,
        "head_dim": MOSS_HEAD_DIM,
        "num_heads": heads,
        "num_kv_heads": heads,      # 3×hidden 融合且三段等宽 = 全 MHA（GQA 会给出小于 hidden 的 k/v 宽）
        "ffn_dim": ffn_down[1] if ffn_down else None,    # ffn_down = (hidden, ffn) → 内宽在列侧
        "qkv_fused_width": qkv[0] if qkv else None,
        "out_proj_width": o[0] if o else None,
        "up_gate_fused_width": up_gate[0] if up_gate else None,
        "modulation_tokens": mod[0] // hidden if mod and hidden else None,
        "head_modulation_tokens": head_mod[0] // hidden if head_mod and hidden else None,
        "latent_channels": MOSS_LATENT_CHANNELS,
        "patch_size": MOSS_PATCH,
        "embedder_in_channels": embed[1] if embed else None,
        "unpatch_out_channels": final[0] if final else None,
        "text_embedder_in_channels": txt[1] if txt else None,
        "text_embedder_blocks": MOSS_TEXT_EMBEDDER_BLOCKS,
        "time_embedding_in": t0[1] if t0 else None,
        "time_embedding_layers": sum(1 for k in sh if _TIME_RE.match(k)),
        "rope_elements": rope[0] if rope else None,
        "layers": MOSS_LAYERS,
        "num_layers": len({int(m.group(1)) for k in sh if (m := _LAYER_RE.match(k))}),
    }


_TIME_RE = re.compile(r"^time_embedding\.(\d+)\.weight$")

