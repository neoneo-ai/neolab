"""Krea2 LoRA 件：键签名识别 + 注入（bake / 前向旁路两条路）。

识别（`lora_signature` → `FamilySpec.lora_detect` → `registry.lora_family`）：给
`registry.lora_family` 与调用方的 LoRA 选择器一个"这发 LoRA 是哪族"的真判据，避免把
Krea2 的 LoRA 塞进别的家族请求后在装载期才炸。识别与注入是两件事 —— 能力位
`capabilities.lora` 管"这族能不能注入"，签名管"这发文件是哪族的"。

注入（`load_krea2_loras` / `apply_krea2_loras` / `release_krea2_loras`，与
`parts/q21/lora.py` 同一条 M9 口径）：
  scale = alpha/rank（文件带 `.alpha` 键时），**无 alpha 键 = 1.0**（源端
  `calculate_weight:248`），再乘请求 strength；strength=0 = 不注入。
  基座是 int8 convrot / fp8 / nvfp4 的 QuantizedTensor（`load_krea2_dit` 直挂）→ **前向旁路**
  `out += (F.linear(F.linear(x, A), B) · scale).to(out.dtype)`，基座 GEMM 逐位不变；
  bf16 反量化档的普通权重 → **bake**（`W += (scale · B@A).to(W.dtype)`，ΔW 在 fp32 里算）。
  LoKr（LyCORIS 的 Kronecker 分解，`lokr_w1/lokr_w2`，ΔW = `kron(w1, w2)`）同两条路：
  bake 侧 `torch.kron` 物化，旁路侧按 `uq = w1.size(1)` 分组做两次 linear 加转置
  （源端 `LoKrAdapter.h`，不物化全尺寸 ΔW —— 基座 int8 档就靠这条）。
  **LoKr 的 scale 口径与 LoRA 不同**：直接 w1/w2 时源端 `calculate_weight` 的 `dim` 是 None →
  `.alpha` 键被忽略，`scale = 1.0 × strength`；只有 `_a/_b` 分解档才有 `alpha/rank`。
  w1 与 w2 同时分解时源端两条路自己就不一致（bake 用 rank_b、旁路用 rank_a）——
  我们逐路径镜像源端，把两条 scale 都落进条目里，不自创第三条规则。
  `lokr_t2`（Tucker，conv 专用；Krea2 骨架全 Linear 无 conv 目标）与 `lokr_factor`
  （源端 `LoKrAdapter.load` 根本不读这个键）显式 `lora_form_unsupported`，不静默吞。
  生命周期硬口径：注入只发生在 `apply_loras`，卸钩只发生在 `release_loras`
  （会话复用下 bake 必须可还原，下一发 `lora=[]` 不许继承上一发）。

键表 = Krea2DiT 的权重键（骨架按权重命名 1:1 建模，无拆分 —— 与 2.1 的 `gate_up` 拆二不同）：
  块内 8 件 `blocks.N.attn.{wq,wk,wv,gate,wo}` + `blocks.N.mlp.{gate,up,down}`；
  文本融合块同表 `txtfusion.{layerwise,refiner}_blocks.N.*`；
  非块 Linear `first` / `last.linear` / `tmlp.{0,2}` / `tproj.1` / `txtmlp.{1,3}` /
  `txtfusion.projector`。
写者三套（本机 177 发 krea2 签名 LoRA 实测）：原生骨架（`diffusion_model.`，尾巴与骨架同名）、
diffusers repack（`transformer.` 前缀 + `transformer_blocks.N.attn.to_q` / `.ff.gate` /
`text_fusion.*` / `img_in` / `time_mod_proj` 这套命名，由 `KREA2_REPACK_*` 映射回骨架名）、
kohya 平铺（`lora_unet_blocks_0_attn_wq` 的下划线形）。越表的尾巴显式
`lora_target_unsupported`、没有任何可映射对（LoRA 的 A/B 对或 LoKr 的 w1/w2 部件）的文件显式
`lora_key_unmapped` —— 不静默丢。LoKr 的基键走同一条归一（`_base_target`），同一张键表。

键形事实（本机 krea2 LoRA 目录实测，两套写者）：
  原生骨架档（前缀 `diffusion_model.`）：
    `blocks.N.attn.{wq,wk,wv,gate,wo}`、`blocks.N.mlp.{gate,up,down}`、
    `txtfusion.{layerwise,refiner}_blocks.N.attn.{wq,wk,wv,gate,wo}` + `.mlp.{gate,up,down}`、
    `txtfusion.projector`、`tmlp.N`、`tproj.N`、`first`、`last.linear`
  diffusers 形 repack 档（前缀 `transformer.`，registry 侧归一剥前缀）：
    `transformer_blocks.N.attn.{to_q,to_k,to_v,to_out.0,to_gate}`、
    `text_fusion.{layerwise,refiner}_blocks.N.attn.to_*` + `.ff.{gate,up,down}`、
    `text_fusion.projector`、`img_in`、`txt_in`、`time_embed.linear_N`、`time_mod_proj`、
    `final_layer.linear`
判据 = `attn.wq`/`attn.gate`/`mlp.gate`/`attn.to_gate`/`ff.gate` 与 `txtfusion`/`text_fusion`
路径 —— 2.1 是 `attn.to_q..to_out.0` + `img_mlp.gate_up`，H3 是 `attn.qkv_proj` + `mlp.fc1`，
Z-Image 是 `attention.qkv` + `feed_forward.w*`，WAN 是 `self_attn`/`cross_attn` + `ffn`，
都不含上面这些命名（`final_layer.linear` 这类通用名**不进正标记**：Flux/Z-Image 的 LoRA
也带它，子串式宽标记会把别族判成 Krea2，本机实测撞过）。
"""
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from neolab.errors import EngineError
from neolab.quant.header import lora_dit_tails, lora_tail_marks, read_header

from comfy_kitchen.tensor.base import QuantizedTensor   # 与 load_krea2_dit 同一判据（量化域直挂）


KREA2_LORA_MARKS = ("attn.wq", "attn.wk", "attn.wv", "attn.wo", "attn.gate",
                    "mlp.gate", "mlp.up", "mlp.down",
                    "attn.to_gate", "ff.gate", "ff.up", "ff.down",
                    "tmlp.N", "tproj.N")
KREA2_LORA_PATHS = ("txtfusion", "text_fusion", "time_mod_proj")
KREA2_LORA_FOREIGN_MARKS = ("img_mlp.gate_up", "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out",
                            "attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2",
                            "attention.qkv", "attention.to_q", "feed_forward.w1",
                            "adaLN_modulation.N", "self_attn.q", "cross_attn.q", "ffn.N",
                            "img_attn.qkv", "txt_attn.qkv", "img_attn.proj",
                            "add_q_proj", "to_add_out", "net.N.proj")
KREA2_LORA_FOREIGN_PATHS = ("lora_unet", "double_blocks", "context_refiner", "layers.N")


def lora_signature(keys):
    """LoRA 键签名：这发 LoRA 是不是 Krea2 的（只读键名，不载权重、不要 GPU）。

    正 = 至少一条尾巴命中 Krea2 的权重命名或 `txtfusion`/`text_fusion` 路径；
    负 = 非本族路径的尾巴里没有任何别族键（2.1 的 `img_mlp.*`、H3 的 `attn.qkv_proj`、
    Z-Image 的 `attention.qkv`、WAN 的 `self_attn`、Flux 的 `img_attn.qkv`…）。
    `text_fusion` 路径下的尾巴豁免负标记：Krea2 的文本融合块用的正是 `attn.to_q` 这套通用名，
    豁免前负标记会把 Krea2 自己的 repack LoRA 判成非 Krea2。
    """
    tails = lora_dit_tails(keys)
    if not tails:
        return False
    hits = foreign = 0
    for tail in tails:
        marks = lora_tail_marks(tail)
        own = any(p in tail for p in KREA2_LORA_PATHS)
        if own or any(m in KREA2_LORA_MARKS for m in marks):
            hits += 1
        if not own and any(m in KREA2_LORA_FOREIGN_MARKS for m in marks):
            foreign += 1
    return hits > 0 and foreign == 0


# ---- 注入：键表与三套写者的归一（骨架键名 = 唯一权威，repack/平铺映射进来）----
KREA2_LORA_PREFIXES = ("model.diffusion_model.", "diffusion_model.",
                       "model.transformer.", "transformer.")
# B 侧后缀按长度排（`.lora_B.weight` 先于裸 `.B`）：本机 krea2 语料实测四种写者
KREA2_LORA_B_SUFFIXES = (".lora_B.weight", ".lora_B.default.weight", ".lora_up.weight", ".B")
KREA2_LORA_A_SUFFIXES = (".lora_A.weight", ".lora_A.default.weight",
                         ".lora_down.weight", ".lora_down.default.weight", ".A")
# LoKr（LyCORIS 的 Kronecker 分解）的部件后缀：`.lokr_w1/_w2` 是直接档（本机 43 发 krea2
# LoKr 实测 100% 这一档，11008 对 w1/w2 的 kron 形状逐条 == 基座权重形状）；`_a/_b` 是各自
# 再低秩的分解档（重建 = 一次 matmul，源端 `lokr.py:298/313`）
KREA2_LOKR_PARTS = (".lokr_w1", ".lokr_w2", ".lokr_w1_a", ".lokr_w1_b",
                    ".lokr_w2_a", ".lokr_w2_b")
KREA2_LOKR_PREFIX = ".lokr_"          # 部件键名 = 后缀剥掉这层前缀（`.lokr_w1` -> `w1`）
# 拒的形态：`lokr_t2` 是 Tucker 分解（源端只给 conv 用，Krea2 骨架全 Linear 无 conv 目标）；
# `lokr_factor` 源端 `LoKrAdapter.load` 根本不读这个键（我们严于源端，显式拒，不静默吞）
KREA2_LOKR_REJECT = (".lokr_t2", ".lokr_factor")
# 块内 8 件（骨架同名）与非块 Linear —— 越表尾巴显式失败，不静默丢
KREA2_BLOCK_TAILS = ("attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo",
                     "mlp.gate", "mlp.up", "mlp.down")
KREA2_WHOLE_TARGETS = ("first", "last.linear", "tmlp.0", "tmlp.2", "tproj.1",
                       "txtmlp.1", "txtmlp.3", "txtfusion.projector")
# diffusers repack 尾巴 -> 骨架尾巴（`to_out.0` 是 diffusers 的 ModuleDict("0") 写法）
KREA2_REPACK_TAILS = {"attn.to_q": "attn.wq", "attn.to_k": "attn.wk", "attn.to_v": "attn.wv",
                      "attn.to_out.0": "attn.wo", "attn.to_gate": "attn.gate",
                      "ff.gate": "mlp.gate", "ff.up": "mlp.up", "ff.down": "mlp.down"}
# repack 的非块目标：`time_embed`/`txt_in` 是 **1-based** 的 `linear_N`（本机 20 发 repack 实测
# `time_embed.linear_1` 的 A/B 形状 = 基座 `tmlp.0`，`linear_2` = `tmlp.2`；`txt_in.linear_1`
# = `txtmlp.1`、`linear_2` = `txtmlp.3`）—— 按 0-based 猜会把 LoRA 注到错的层上
KREA2_REPACK_WHOLE = {"img_in": "first", "final_layer.linear": "last.linear",
                      "time_embed.linear_1": "tmlp.0", "time_embed.linear_2": "tmlp.2",
                      "time_mod_proj": "tproj.1", "txt_in.linear_1": "txtmlp.1",
                      "txt_in.linear_2": "txtmlp.3", "text_fusion.projector": "txtfusion.projector"}
KREA2_REPACK_PATHS = (("transformer_blocks.", "blocks."), ("text_fusion.", "txtfusion."))
# kohya 平铺（下划线形）的非块目标：`txtmlp_1` / `tmlp_0` / `tproj_1` 是骨架键名的下划线写者
KREA2_FLAT_WHOLE = {"img_in": "first", "first": "first", "last_linear": "last.linear",
                    "final_layer_linear": "last.linear",
                    "tmlp_0": "tmlp.0", "tmlp_2": "tmlp.2", "tproj_1": "tproj.1",
                    "txtmlp_1": "txtmlp.1", "txtmlp_3": "txtmlp.3",
                    "time_embed_linear_1": "tmlp.0", "time_embed_linear_2": "tmlp.2",
                    "time_mod_proj": "tproj.1",
                    "txt_in_linear_1": "txtmlp.1", "txt_in_linear_2": "txtmlp.3",
                    "txtfusion_projector": "txtfusion.projector"}
KREA2_FLAT_BLOCK = re.compile(r"^(?P<pre>txtfusion_)?(?P<kind>layerwise_blocks|refiner_blocks"
                              r"|blocks)_(?P<idx>\d+)_(?P<grp>attn|mlp)"
                              r"_(?P<name>wq|wk|wv|wo|gate|up|down)$")
# 块路径（点号形，归一后）：`blocks.0.` / `txtfusion.layerwise_blocks.0.`
KREA2_LORA_BLOCK_PATH = re.compile(r"^(?:txtfusion\.(?:layerwise|refiner)_blocks|blocks)"
                                   r"\.(\d+)\.")
STRENGTH_LIMIT = 2.0        # 源端 LoraLoader 的 strength 窗口 [-2, 2]


def krea2_lora_targets(layers, txtlayers=2):
    """骨架可注入的权重键全集（header 校验与 manifest 用）。"""
    out = [f"blocks.{i}.{t}.weight" for i in range(int(layers)) for t in KREA2_BLOCK_TAILS]
    for kind in ("layerwise_blocks", "refiner_blocks"):
        out += [f"txtfusion.{kind}.{i}.{t}.weight" for i in range(int(txtlayers))
                for t in KREA2_BLOCK_TAILS]
    return out + [f"{t}.weight" for t in KREA2_WHOLE_TARGETS]


def _strip_prefix(key):
    """剥写者前缀：`diffusion_model.` / `model.diffusion_model.` / `transformer.` / kohya 平铺。"""
    for p in KREA2_LORA_PREFIXES:
        if key.startswith(p):
            return key[len(p):]
    if key.startswith("lora_unet_"):
        return key[len("lora_unet_"):]
    return key


def _flat_to_dots(tail):
    """kohya 平铺尾巴 -> 点号形（`blocks_0_attn_wq` -> `blocks.0.attn.wq`）。"""
    m = KREA2_FLAT_BLOCK.match(tail)
    if m:
        pre = "txtfusion." if m["pre"] else ""
        return f"{pre}{m['kind']}.{m['idx']}.{m['grp']}.{m['name']}"
    return KREA2_FLAT_WHOLE.get(tail, tail)


def _norm_tail(key):
    """LoRA 键 -> 归一尾巴（剥写者前缀 + 平铺转点号）；不是 B 侧键给 None。"""
    for s in KREA2_LORA_B_SUFFIXES:
        if key.endswith(s):
            return _flat_to_dots(_strip_prefix(key[: -len(s)]))
    return None


def _target_tail(tail):
    """归一尾巴 -> 骨架权重键；越表显式失败（尾巴命名不在骨架键表 = 这发不是 Krea2 的 LoRA）。"""
    t = tail[: -len(".weight")] if tail.endswith(".weight") else tail
    for src, dst in KREA2_REPACK_PATHS:
        if t.startswith(src):
            t = dst + t[len(src):]
            break
    m = KREA2_LORA_BLOCK_PATH.match(t)
    if m:
        sub = KREA2_REPACK_TAILS.get(t[m.end():], t[m.end():])
        if sub not in KREA2_BLOCK_TAILS:
            raise EngineError("lora_target_unsupported",
                              f"LoRA 目标 {tail!r} 的尾巴 {t[m.end():]!r} 不在 Krea2 DiT 的键表"
                              f"（块内尾巴 {list(KREA2_BLOCK_TAILS)}）")
        return f"{t[:m.end()]}{sub}.weight"
    whole = KREA2_REPACK_WHOLE.get(t, t)
    if whole not in KREA2_WHOLE_TARGETS:
        raise EngineError("lora_target_unsupported",
                          f"LoRA 目标 {tail!r} 不在 Krea2 DiT 的键表（前缀 "
                          f"{list(KREA2_LORA_PREFIXES)}、非块目标 {list(KREA2_WHOLE_TARGETS)}）")
    return f"{whole}.weight"


def lora_tail_ok(tail):
    """尾巴在不在 Krea2 的注入键表里（`_target_tail` 的无异常版：header 探针共用判据）。"""
    try:
        _target_tail(tail)
        return True
    except EngineError:
        return False


def krea2_lora_pairs(keys):
    """键集合 -> {归一权重键: (A 键, B 键, alpha 键|None)}；rank 与形状在取张量时校验。

    认三种 B 侧后缀（源端 `LoRAAdapter.load` 的同一集合）：`.lora_B.weight`（diffusers/kohya
    默认）、`.lora_B.default.weight`（diffusers 默认档）、`.lora_up.weight`（ComfyUI 原生/LoCon）。
    alpha 键两条写法都吃：`<base>.weight.alpha`（源端 `lora.py:45`）与 kohya 平铺的 `<base>.alpha`；
    **没有 alpha 键时 scale = 1.0**（`calculate_weight:248`）。
    """
    keyset = set(keys)
    pairs = {}
    for b_key in keys:
        tail = _norm_tail(b_key)
        if tail is None:
            continue
        # A 侧与 alpha 键必须沿用 B 侧的原始前缀（写者前缀是键的一部分，不是可剥的装饰）
        base = b_key[: -len(next(s for s in KREA2_LORA_B_SUFFIXES if b_key.endswith(s)))]
        a_key = next((f"{base}{s}" for s in KREA2_LORA_A_SUFFIXES if f"{base}{s}" in keyset), None)
        if a_key is None:
            continue
        alpha_key = next((k for k in (f"{base}.weight.alpha", f"{base}.alpha") if k in keyset),
                         None)
        pairs[f"{tail}.weight"] = (a_key, b_key, alpha_key)
    return pairs


def _lokr_tail(base):
    """LoKr 基键 -> 归一尾巴（剥写者前缀 + 平铺转点号）：与 `_norm_tail` 同一条归一，不校验键表。"""
    return _flat_to_dots(_strip_prefix(base))


def _base_target(base):
    """LoKr 基键 -> 骨架权重键（校验版：越表显式 `lora_target_unsupported`）。"""
    return _target_tail(_lokr_tail(base))


def lokr_rejected(keys):
    """这发里我们不支持的 LoKr 形态键（`lokr_t2` Tucker / `lokr_factor`）—— 显式失败用。"""
    return sorted(k for k in keys if k.endswith(KREA2_LOKR_REJECT))


def krea2_lokr_pairs(keys):
    """键集合 -> {归一权重键: {部件键}}（LoKr 的 ΔW = `kron(w1, w2)`，形状 = 基座权重形状）。

    锚点 = 六个部件后缀任一个（源端 `LoKrAdapter.load` 的判据是 w1/w2/w1_a/w2_a 任一存在），
    基键 = 部件后缀之前那一段，与 LoRA 走同一条归一（`_lokr_tail`）；键表校验留给调用方
    （`_target_tail`），与 `krea2_lora_pairs` 同一分工 —— header 探针要能记下越表的对。
    半发（只有 w1 侧或只有 w2 侧）= `lora_form_unsupported`：kron 少一侧拼不出 ΔW。
    alpha 键两条写法同 LoRA（`<base>.alpha` / `<base>.weight.alpha`）；**直接 w1/w2 时源端
    不用它**（`calculate_weight` 的 `dim` 是 None → alpha_eff = 1.0），只有 `_a/_b` 分解档才有
    `alpha/rank` —— 口径逐式见 `load_krea2_loras` 的 LoKr 分支。
    """
    keyset = set(keys)
    bases = set()
    for key in keys:
        for suffix in KREA2_LOKR_PARTS:
            if key.endswith(suffix):
                bases.add(key[: -len(suffix)])
                break
    out = {}
    for base in sorted(bases):
        part = {suffix[len(KREA2_LOKR_PREFIX):]: f"{base}{suffix}"
                for suffix in KREA2_LOKR_PARTS if f"{base}{suffix}" in keyset}
        if ("w1" not in part and "w1_a" not in part) or ("w2" not in part and "w2_a" not in part) \
                or ("w1_a" in part) != ("w1_b" in part) or ("w2_a" in part) != ("w2_b" in part):
            raise EngineError("lora_form_unsupported",
                              f"LoKr 部件不全：{base!r} 只有 {sorted(part)}，需要 w1 侧"
                              f"（w1 或 w1_a/w1_b 成对）与 w2 侧（w2 或 w2_a/w2_b 成对）各一套")
        alpha_key = next((k for k in (f"{base}.alpha", f"{base}.weight.alpha") if k in keyset),
                         None)
        out[f"{_lokr_tail(base)}.weight"] = {**part, "alpha": alpha_key}
    return out


def lora_writer(key):
    """写者标签（native / repack / flat）：体检报告用，不参与注入数学。"""
    if key.startswith("lora_unet_"):
        return "flat"
    if key.startswith(("transformer.", "transformer_blocks.")):
        return "repack"
    return "native"


def read_krea2_lora_header(path):
    """只读 header（不载权重、不要 GPU）：键表覆盖、rank 分布、alpha 键、写者分布、LoKr 形态。

    选 LoRA 时就能判的静态判据；与基座权重的形状对账在 `apply_krea2_loras`（那里才有模型）。
    `mapped` 是**真 Krea2 兼容数**：尾巴不在骨架键表里的对（2.1 的 `img_mlp.*`、H3 的
    `attn.qkv_proj`、乱命名）记进 `unmapped`，不算 mapped。LoKr 侧同一条键表、同一份
    `unmapped`，形态分布（direct / decomposed）与拒的键（`lokr_t2`/`lokr_factor`）单独计数。
    """
    p = Path(path)
    if not p.is_file():
        raise EngineError("lora_not_found", f"LoRA 文件不存在：{p}")
    header = read_header(p)
    keys = list(header.keys())
    pairs = krea2_lora_pairs(keys)
    ranks, alpha_keys, unmapped, blocks = {}, [], [], set()
    writers: Counter = Counter()
    lora_unmapped = 0
    for tail, (a_key, b_key, alpha_key) in pairs.items():
        writers[lora_writer(b_key)] += 1
        try:
            target = _target_tail(tail)
        except EngineError as exc:
            unmapped.append({"tail": tail, "reason": exc.code})
            lora_unmapped += 1
            continue
        m = KREA2_LORA_BLOCK_PATH.match(target)
        if m:
            blocks.add(int(m.group(1)))
        a_shape, b_shape = header[a_key]["shape"], header[b_key]["shape"]
        if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[0] != b_shape[1]:
            unmapped.append({"tail": tail, "reason": "lora_rank_mismatch"})
            lora_unmapped += 1
            continue
        ranks[str(a_shape[0])] = ranks.get(str(a_shape[0]), 0) + 1
        if alpha_key:
            alpha_keys.append(tail)
    # ---- LoKr 侧（ΔW = kron(w1,w2)）：部件不全的半发记一条 unmapped，不在探针里抛 ----
    lokr_forms: Counter = Counter()
    lokr_alpha = lokr_unmapped = 0
    try:
        lokr = krea2_lokr_pairs(keys)
    except EngineError as exc:
        lokr = {}
        unmapped.append({"tail": "*", "reason": exc.code})
        lokr_unmapped += 1
    for tail, part in lokr.items():
        writers[lora_writer(next(iter(part.values())))] += 1
        try:
            target = _target_tail(tail)
        except EngineError as exc:
            unmapped.append({"tail": tail, "reason": exc.code})
            lokr_unmapped += 1
            continue
        m = KREA2_LORA_BLOCK_PATH.match(target)
        if m:
            blocks.add(int(m.group(1)))
        shapes = [header[part[name]]["shape"] for name in part if name != "alpha"]
        if any(len(s) != 2 for s in shapes):
            unmapped.append({"tail": tail, "reason": "lora_shape_mismatch"})
            lokr_unmapped += 1
            continue
        if any(header[part[f"{side}_a"]]["shape"][1] != header[part[f"{side}_b"]]["shape"][0]
               for side in ("w1", "w2") if f"{side}_a" in part and f"{side}_b" in part):
            unmapped.append({"tail": tail, "reason": "lora_rank_mismatch"})
            lokr_unmapped += 1
            continue
        lokr_forms["decomposed" if any(f"{s}_a" in part for s in ("w1", "w2")) else "direct"] += 1
        if part["alpha"]:
            lokr_alpha += 1
    return {"file": str(p), "bytes": int(p.stat().st_size), "keys": len(header),
            "pairs": len(pairs), "mapped": len(pairs) - lora_unmapped, "unmapped": unmapped,
            "ranks": ranks, "alpha_keys": len(alpha_keys), "writers": dict(writers),
            "blocks": len(blocks), "block_range": [min(blocks), max(blocks)] if blocks else [],
            "lokr_pairs": len(lokr), "lokr_mapped": len(lokr) - lokr_unmapped,
            "lokr_forms": dict(lokr_forms), "lokr_alpha_keys": lokr_alpha,
            "lokr_reject": lokr_rejected(keys),
            "prefix_ok": any(k.startswith(KREA2_LORA_PREFIXES) or k.startswith("lora_unet_")
                             for k in header)}


def load_krea2_loras(loras, device="cpu", dtype=torch.bfloat16):
    """`[{"path","strength"}]` -> 注入表 `[{param, kind, A/B 或 w1/w2…, scale, scale_bypass, source, rank}]`。

    LoRA：scale = (alpha/rank 或 1.0) × strength；strength=0 的条目跳过（源端 strength 0 = 不注入）。
    LoKr（ΔW = kron(w1,w2)）：**直接 w1/w2 时 scale = 1.0 × strength** —— 源端
    `calculate_weight` 只在 w1/w2 由 `_a/_b` 重建时才有 `dim`，直接档的 `.alpha` 键不参与。
    `_a/_b` 分解档才有 alpha/rank，而源端两条路取法自己就不一致（bake 的 `dim` 被 w2 分支覆盖
    = rank_b；旁路 `h` 优先 w1_b = rank_a）—— 这里把 `scale`（bake 用）与 `scale_bypass`
    （旁路用）两条都算出来放进条目，逐路径镜像源端，不自创第三条规则。
    部件张量落到 device/dtype —— 旁路支路要和 bf16 激活同 dtype 相乘。
    Krea2 没有融合权重（`mlp.gate/up/down` 三条独立），所以没有 2.1 的 `gate_up` 拆二。
    """
    entries = []
    for item in loras:
        if not isinstance(item, dict):
            raise EngineError("lora_entry_invalid",
                              f"lora 条目必须是 {{path, strength}} 字典，收到 {type(item).__name__}")
        path = str(item.get("path", "")).strip()
        if not path:
            raise EngineError("lora_not_found", "lora 条目缺 path")
        strength = float(item.get("strength", 1.0))
        if abs(strength) > STRENGTH_LIMIT:
            raise EngineError("lora_strength_invalid",
                              f"strength={strength} 不在 [{-STRENGTH_LIMIT}, {STRENGTH_LIMIT}]")
        p = Path(path)
        if not p.is_file():
            raise EngineError("lora_not_found", f"LoRA 文件不存在：{p}")
        if strength == 0.0:
            continue
        sd = load_file(str(p))
        keys = list(sd.keys())
        rejected = lokr_rejected(keys)
        if rejected:
            raise EngineError("lora_form_unsupported",
                              f"{p.name} 带 Krea2 不注入的 LoKr 形态键 {rejected[:3]}"
                              f"（共 {len(rejected)} 条）：lokr_t2 是 Tucker 分解（源端只给 conv 用，"
                              f"Krea2 骨架全 Linear 无 conv 目标）；lokr_factor 源端不读这个键")
        pairs = krea2_lora_pairs(keys)
        lokr = krea2_lokr_pairs(keys)
        if not pairs and not lokr:
            forms = sorted({k.split(".")[-1] for k in sd if "." in k})[:6]
            raise EngineError("lora_key_unmapped",
                              f"{p.name} 没有可映射到 Krea2 DiT 的 LoRA 键（需要 "
                              f"{KREA2_LORA_PREFIXES[1]}*.lora_A/lora_B、.lora_down/.lora_up "
                              f"或 .A/.B 成对键，或 LoKr 的 .lokr_w1/.lokr_w2 部件键；"
                              f"收到 {len(sd)} 键，末段形如 {forms}；整权重 diff 与 "
                              f"{list(KREA2_LOKR_REJECT)} 不在注入键表）")
        for tail, (a_key, b_key, alpha_key) in sorted(pairs.items()):
            a, b = sd[a_key], sd[b_key]
            rank = int(a.shape[0])
            if int(b.shape[1]) != rank:
                raise EngineError("lora_rank_mismatch",
                                  f"{p.name} 的 {tail} rank 不符：A={tuple(a.shape)} "
                                  f"B={tuple(b.shape)}")
            alpha = float(sd[alpha_key].item()) if alpha_key else None
            scale = (alpha / rank * strength) if alpha is not None else 1.0 * strength
            entries.append({"param": _target_tail(tail), "kind": "lora", "A": a, "B": b,
                            "scale": scale, "scale_bypass": scale, "source": p.name, "rank": rank})
        for tail, part in sorted(lokr.items()):
            param = _target_tail(tail)
            w1, w2 = (sd[part["w1"]] if "w1" in part else None,
                      sd[part["w2"]] if "w2" in part else None)
            w1_a, w1_b = (sd[part["w1_a"]] if "w1_a" in part else None,
                          sd[part["w1_b"]] if "w1_b" in part else None)
            w2_a, w2_b = (sd[part["w2_a"]] if "w2_a" in part else None,
                          sd[part["w2_b"]] if "w2_b" in part else None)
            rank_a = rank_b = None
            for side, (ma, mb) in (("w1", (w1_a, w1_b)), ("w2", (w2_a, w2_b))):
                if ma is None:
                    continue
                if len(ma.shape) != 2 or len(mb.shape) != 2:
                    raise EngineError("lora_shape_mismatch",
                                      f"{p.name} 的 {tail} {side} 分解部件不是二维矩阵："
                                      f"{side}_a={tuple(ma.shape)} {side}_b={tuple(mb.shape)}")
                if int(ma.shape[1]) != int(mb.shape[0]):
                    raise EngineError("lora_rank_mismatch",
                                      f"{p.name} 的 {tail} {side} 分解 rank 不符："
                                      f"{side}_a={tuple(ma.shape)} {side}_b={tuple(mb.shape)}")
                if side == "w1":
                    rank_a = int(ma.shape[1])
                else:
                    rank_b = int(ma.shape[1])
            alpha = float(sd[part["alpha"]].item()) if part["alpha"] else None
            # bake 侧 dim（源端 `calculate_weight`：w1 分支先写、w2 分支覆盖 → 双分解取 rank_b）
            dim = rank_b if w2 is None else rank_a
            scale = (alpha / dim * strength) if (alpha is not None and dim) else 1.0 * strength
            # 旁路侧 rank（源端 `h`：w1 分解优先 w1_b，其次 w2_b，两侧都直接时 rank = alpha）
            rank_h = rank_a if w1 is None else (rank_b if w2 is None else alpha)
            scale_bypass = ((alpha / rank_h * strength) if (alpha is not None and rank_h)
                            else 1.0 * strength)
            entries.append({"param": param, "kind": "lokr", "w1": w1, "w2": w2,
                            "w1_a": w1_a, "w1_b": w1_b, "w2_a": w2_a, "w2_b": w2_b,
                            "scale": scale, "scale_bypass": scale_bypass, "source": p.name,
                            "rank": int(rank_a or rank_b or 0)})
        del sd
    out = []
    for e in entries:
        e = dict(e)
        for key in ("A", "B", "w1", "w2", "w1_a", "w1_b", "w2_a", "w2_b"):
            if e.get(key) is not None:
                e[key] = e[key].to(device=device, dtype=dtype)
        e["kind"] = e.get("kind", "lora")
        e["scale"] = float(e["scale"])
        e["scale_bypass"] = float(e.get("scale_bypass", e["scale"]))
        e["rank"] = int(e["rank"])
        out.append(e)
    return out


def _resolve(model, param):
    """权重键 -> module（Krea2 骨架按权重命名 1:1 建模，键名即模块路径）。"""
    try:
        return model.get_submodule(param[: -len(".weight")])
    except AttributeError:
        return None


def attach_bypass(mod, entry):
    """前向旁路钩子：`out += (F.linear(F.linear(x, A), B) · scale).to(out.dtype)`。

    基座权重（QuantizedTensor）不动 —— int8/fp8/fp4 GEMM 逐位不变，低秩支路在激活侧以 bf16
    相加（源端 `LoRAAdapter.h` 的 Linear 分支逐式同：down -> up -> *scale）。
    """
    a, b, scale = entry["A"], entry["B"], float(entry["scale"])

    def hook(module, inputs, output):
        x = inputs[0]
        term = F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))
        return output + (term * scale).to(output.dtype)

    return (mod, mod.register_forward_hook(hook))


def _lokr_parts(entry):
    """LoKr 条目的两侧有效矩阵（分解档先重建 = 一次 matmul，源端 `calculate_weight:298/313`）。"""
    w1 = entry["w1"] if entry.get("w1") is not None else entry["w1_a"] @ entry["w1_b"]
    w2 = entry["w2"] if entry.get("w2") is not None else entry["w2_a"] @ entry["w2_b"]
    return w1, w2


def _lokr_shapes(entry):
    """LoKr 两侧的形状（分解档 = `_a` 的行 × `_b` 的列）—— 与基座权重形状对账用。"""
    s1 = (tuple(entry["w1"].shape) if entry.get("w1") is not None
          else (int(entry["w1_a"].shape[0]), int(entry["w1_b"].shape[1])))
    s2 = (tuple(entry["w2"].shape) if entry.get("w2") is not None
          else (int(entry["w2_a"].shape[0]), int(entry["w2_b"].shape[1])))
    return s1, s2


def _entry_delta(entry, shape):
    """注入条目 -> 全尺寸 ΔW（fp32）：LoRA 是 `B@A`，LoKr 是 `kron(w1, w2)`（源端 `lokr.py:325`）。"""
    if entry.get("kind", "lora") != "lokr":
        return entry["B"].to(torch.float32) @ entry["A"].to(torch.float32)
    w1, w2 = _lokr_parts(entry)
    return torch.kron(w1.to(torch.float32), w2.to(torch.float32)).reshape(shape)


def attach_lokr_bypass(mod, entry):
    """LoKr 前向旁路：按 `uq = w1.size(1)` 分组做两次 linear 加转置（源端 `LoKrAdapter.h` 逐式）。

    与 bake 侧的 `kron(w1,w2)` 逐位同，但**不物化全尺寸 ΔW** —— 基座 int8 convrot 档
    （13.5 GB 的 QuantizedTensor 不能 bake）就靠这条。分解档的 w2 侧是两次 linear（先 `_b`
    后 `_a`，与源端 `h` 的 `ha`/`hb` 同序），w1 侧先重建（小矩阵 out_l × in_m）。
    scale 用 `scale_bypass`（源端 `h` 的 rank 取法，与 bake 侧的 `dim` 可以不同）。
    """
    w2, w2_a, w2_b = entry.get("w2"), entry.get("w2_a"), entry.get("w2_b")
    c = entry["w1"] if entry.get("w1") is not None else entry["w1_a"] @ entry["w1_b"]
    uq = int(c.shape[1])
    scale = float(entry["scale_bypass"])

    def hook(module, inputs, output):
        x = inputs[0]
        grouped = x.reshape(*x.shape[:-1], uq, -1)
        hb = (F.linear(grouped, w2.to(x.dtype)) if w2 is not None
              else F.linear(F.linear(grouped, w2_b.to(x.dtype)), w2_a.to(x.dtype)))
        hc = F.linear(hb.transpose(-1, -2), c.to(x.dtype)).transpose(-1, -2)
        term = hc.reshape(*hc.shape[:-2], -1)
        return output + (term * scale).to(output.dtype)

    return (mod, mod.register_forward_hook(hook))


def apply_krea2_loras(model, entries):
    """注入表挂到 DiT：量化权重走前向旁路，普通权重 bake（LoRA 与 LoKr 同两条路）。

    返回 `{"stats":{可进 metrics},"hooks":[...],"restores":[...]}`，`release_krea2_loras` 还原。
    同一条权重上的多个 LoRA/LoKr：bake 侧把 ΔW 求和后一次加，旁路侧逐条挂钩（相加天然满足）。
    形状闸：LoRA 看 `B` 行/`A` 列，LoKr 看 `kron(w1,w2)` 的行列 —— 越界显式 `lora_shape_mismatch`。
    块号越界（LoRA 来自块数更多的基模）= 对不到 module，记进 `unmapped`，不抛异常。
    """
    baked, bypass, unmapped, modes = [], [], [], {}
    hooks, restores = [], []
    by_param = {}
    for e in entries:
        by_param.setdefault(e["param"], []).append(e)
    for param, group in sorted(by_param.items()):
        mod = _resolve(model, param)
        if mod is None or getattr(mod, "weight", None) is None:
            unmapped.extend({"param": param, "source": e["source"]} for e in group)
            continue
        w = mod.weight
        for e in group:
            if e.get("kind", "lora") == "lokr":
                s1, s2 = _lokr_shapes(e)
                if s1[0] * s2[0] != int(w.shape[0]) or s1[1] * s2[1] != int(w.shape[1]):
                    raise EngineError("lora_shape_mismatch",
                                      f"{e['source']} 注入 {param}：kron(w1,w2) = "
                                      f"{s1[0] * s2[0]}×{s1[1] * s2[1]}（w1={s1} w2={s2}）"
                                      f"与基座权重 {tuple(w.shape)} 不符")
            elif int(e["B"].shape[0]) != int(w.shape[0]) or int(e["A"].shape[1]) != int(w.shape[1]):
                raise EngineError("lora_shape_mismatch",
                                  f"{e['source']} 注入 {param}：B={tuple(e['B'].shape)} "
                                  f"A={tuple(e['A'].shape)} 与基座权重 {tuple(w.shape)} 不符")
        if isinstance(w, QuantizedTensor):
            for e in group:
                hooks.append(attach_lokr_bypass(mod, e) if e.get("kind", "lora") == "lokr"
                             else attach_bypass(mod, e))
                modes[id(e)] = "bypass"
                bypass.append({"param": param, "source": e["source"], "rank": e["rank"],
                               "scale": e["scale_bypass"], "mode": "bypass",
                               "form": e.get("kind", "lora")})
            continue
        delta = torch.zeros(w.shape, dtype=torch.float32, device=w.device)
        for e in group:
            delta += e["scale"] * _entry_delta(e, tuple(w.shape))
        restores.append((mod, w.detach().clone()))
        with torch.no_grad():
            w.data = w.detach() + delta.to(w.dtype)
        for e in group:
            modes[id(e)] = "bake"
        baked.extend({"param": param, "source": e["source"], "rank": e["rank"],
                      "scale": e["scale"], "mode": "bake", "form": e.get("kind", "lora")}
                     for e in group)
    stats = {"targets": len(baked) + len(bypass), "baked": len(baked), "bypass": len(bypass),
             "unmapped": unmapped,
             "forms": dict(Counter(e.get("kind", "lora") for e in entries)),
             "entries": [{"param": e["param"], "source": e["source"], "rank": e["rank"],
                          "scale": round(e["scale"], 6), "form": e.get("kind", "lora"),
                          "mode": modes.get(id(e), "unmapped")}
                         for e in entries]}
    return {"stats": stats, "hooks": hooks, "restores": restores}


def release_krea2_loras(model, state):
    """卸旁路钩子 + 还原 baked 权重：下一发请求回到基座权重（会话复用不残留）。"""
    for mod, handle in state.get("hooks", []):
        handle.remove()
    for mod, orig in state.get("restores", []):
        mod.weight.data = orig
    return {"hooks": len(state.get("hooks", [])), "restores": len(state.get("restores", []))}


def krea2_lora_stats(entries):
    """注入表 -> 可进 metrics 的摘要（按来源文件聚合，带形态分布）。"""
    by_source = {}
    for e in entries:
        s = by_source.setdefault(e["source"], {"file": e["source"], "targets": 0,
                                               "rank": e["rank"], "scale_max": 0.0,
                                               "forms": {}})
        s["targets"] += 1
        s["scale_max"] = max(s["scale_max"], abs(float(e["scale"])))
        form = e.get("kind", "lora")
        s["forms"][form] = s["forms"].get(form, 0) + 1
    return {"sources": sorted(by_source.values(), key=lambda x: x["file"]),
            "entries": len(entries),
            "forms": dict(Counter(e.get("kind", "lora") for e in entries))}


__all__ = ["KREA2_BLOCK_TAILS", "KREA2_LOKR_PARTS", "KREA2_LOKR_REJECT",
           "KREA2_LORA_BLOCK_PATH", "KREA2_LORA_MARKS", "KREA2_LORA_PATHS",
           "KREA2_LORA_PREFIXES", "KREA2_WHOLE_TARGETS", "STRENGTH_LIMIT",
           "apply_krea2_loras", "attach_bypass", "attach_lokr_bypass", "krea2_lokr_pairs",
           "krea2_lora_pairs", "krea2_lora_stats", "krea2_lora_targets", "load_krea2_loras",
           "lokr_rejected", "lora_signature", "lora_tail_ok", "lora_writer",
           "read_krea2_lora_header", "release_krea2_loras"]




