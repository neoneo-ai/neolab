"""MOSS / zimage 真机 header 取证（M10）：只读 header，不载权重、不要 GPU。

目的 = 把家族骨架参数、量化形态、LoRA 写者、TE/VAE 解剖钉在事实上，
供 `parts/moss/*`、`parts/zimage/*`、`families/{moss,zimage}.py` 实现与测试取数。

子命令：`verify`（全节取证，header 层，含「前向数学口径」「采样口径（官方模板）」两节）/
`forward [子串]`（**载权重**的真件 CPU 前向烟雾：int8 直挂 -> 42 层跑通 -> 形状/有限/耗时）/
`sampling`（官方模板 + 官方配置 + sigma 表）/ `refparity`（真跑上游 `MOSSImage` 类逐位比）/
`sample [子串]`（真权重潜空间采样冒烟：int8 DiT + shift 5.0 + er_sde/euler 对照）/
`all|dit|lora|te|vae` / `tails` / `keys`。
"""
import importlib
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from neolab.engine import registry
from neolab.engine.families import moss as moss_family
from neolab.engine.families.base import FAMILIES
from neolab.errors import EngineError
from neolab.parts.moss import dit as moss_dit
from neolab.parts.moss import keymap
from neolab.parts.moss import lora as mlora
from neolab.parts.moss import te as mte
from neolab.parts.moss import vae as mvae
from neolab.quant.header import (
    detect_quant_form,
    lora_dit_tails,
    lora_tail_marks,
    read_header,
    strip_model_prefix,
)
from neolab.quant.sidecar import is_sidecar

# 探针要打印本机工作流文件名（含 `▶` 这类 cp936 打不出的字符）：stdout 先钉成 utf-8，
# 免得 `verify > reports/...` 这种重定向跑一半就 UnicodeEncodeError（打印面，不是判定面）。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


ROOT = Path(r"F:\models")
IDX = re.compile(r"(?:^|\.)(\d+)(?:\.|$)")
LORA_SUFFIXES = (".lora_A.weight", ".lora_B.weight", ".lora_down.weight", ".lora_up.weight",
                 ".lora_A.default.weight", ".lora_B.default.weight",
                 ".lora_down.default.weight", ".lora_up.default.weight")

# ---- verify 模式的靶子（本机真实文件；缺件显式打印"本机无此件"，不静默跳过）----
TE_FILES = {"MOSS_te": "text_encoders/MOSS-Image-Dev-2606-Base_te.safetensors",
            "qwen3.5_9b_i8": "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
            "qwen3.5_4b_fp8": "text_encoders/Qwen3.5-4B-Uncensored-FP8_E4M3FN.safetensors",
            "qwen3vl_8b_i8": "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
            "qwen_3_4b": "text_encoders/qwen_3_4b.safetensors"}
VAE_FILES = {"MOSS_ae": "vae/MOSS/MOSS-Image-Dev-2606-Base_ae.safetensors",
             "flux2_vae": "vae/flux2-vae.safetensors",
             "flux2_vae_small": "vae/flux2-vae_small.safetensors",
             "ae_plain": "vae/ae.safetensors",
             "qwen_vae": "vae/qwen_image_vae.safetensors",
             "q21_vae": "vae/qwen_image_2.1_vae_bf16.safetensors",
             "krea2_vae": "vae/Krea2-HD-vae.safetensors",
             "h3_video_vae": "vae/minimax_h3_video_vae_fp16.safetensors",
             "h3_audio_vae": "vae/minimax_h3_audio_vae_fp32.safetensors",
             "zimage_vae": "vae/Z-image-UltraFlux-v1_vae.safetensors"}
# `vae/ae.safetensors` 真身 = **Flux.1-AE**（header `modelspec.architecture = Flux.1-AE`，244 键 F32，
# 无 `quant_conv`/`post_quant_conv`）：Z-Image 那一路的 Autoencoder。留在控制组里是负例 ——
# 与 MOSS 的 AE 同一条大骨架、不同一代（MOSS 的 AE = Flux2 小号 AE，见官方模板 VAELoader）。
DIT_CONTROLS = {"z_image_bf16": "diffusion_models/zimage/z_image_bf16.safetensors",
                "z_image_turbo_i8": "diffusion_models/zimage/z_image_turbo_int8_convrot.safetensors",
                "krea2_turbo_fp8": "diffusion_models/Krea2/krea2_turbo_fp8.safetensors",
                "q21_int8": "diffusion_models/QwenImage2.1/qwen_image_2.1_int8_convrot.safetensors",
                "h3_fl2va_i8": "diffusion_models/MiniMaxH3/minimax_h3_fl2va_int8_convrot.safetensors",
                "flux2_klein_fp8": "diffusion_models/Flux2-Klein/flux-2-klein-9b-fp8.safetensors",
                "q2511_fp8": "diffusion_models/QwenImage2511/qwen_image_edit_2511_fp8_e4m3fn.safetensors"}
LORA_CONTROLS = {"zimage_lora": "loras/zimage/Slider/Z-Breast-Slider.safetensors",
                 "krea2_lora": "loras/krea2/Character/krea2_bella.safetensors",
                 "q21_lora": "loras/QwenImage2.1/pussyV2.safetensors",
                 "h3_lora": "loras/MMH3/VBVR_H3_attn_only.safetensors",
                 "f2k_lora": "loras/F2K/flux2klein_body_version_a.safetensors",
                 "q2511_lora": "loras/QwenImage2511/qwen-image-edit-2511-multiple-angles-lora.safetensors"}


def header_of(rel):
    """`F:/models` 相对路径 -> header（缺件返回 None，调用侧打印"本机无此件"）。"""
    path = ROOT / rel
    return None if not path.is_file() else read_header(path)


def fam_of(path, fn=registry.family_of):
    """注册表查表位（**cache=False**：磁盘缓存 `reports/engine_model_families.json`
    会把"加族之前"的判族结果钉死；零命中显式打印 `unsupported(<code>)`，不吞）。"""
    try:
        return fn(path, cache=False)
    except EngineError as exc:
        return f"unsupported({exc.code})"


def shapes_of(header):
    """header -> (key -> shape)，**含附属键**（`keymap`/`te`/`vae` 自己过滤，让侧车计数可见）。"""
    return {k: tuple(v["shape"]) for k, v in header.items() if k != "__metadata__"}


def shape_of(info):
    return tuple(info["shape"])


def layer_idx(key):
    m = IDX.search(key)
    return int(m.group(1)) if m else None


def roots(shapes):
    c = Counter(k.split(".")[0] for k in shapes)
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))


def dump_dit(path, detail=True):
    header = read_header(path)
    shapes = {k: shape_of(v) for k, v in header.items()
              if k != "__metadata__" and not is_sidecar(k)}
    form = detect_quant_form(path)
    print(f"\n=== {path.relative_to(ROOT)}  {path.stat().st_size / 1e9:.2f}GB form={form} "
          f"keys={len(shapes)}")
    print("roots:", roots(shapes))
    groups = {}
    for k in shapes:
        groups.setdefault(k.split(".")[0], []).append(k)
    for g, ks in sorted(groups.items()):
        li = [layer_idx(k) for k in ks if layer_idx(k) is not None]
        if li:
            print(f"  group {g}: n={len(set(li))} range=[{min(li)},{max(li)}]")
    if detail:
        for pref in ("layers.0.", "noise_refiner.0.", "context_refiner.0.", "blocks.0."):
            ks = sorted(k for k in shapes if k.startswith(pref))
            if ks:
                print(f"  {pref}* ({len(ks)}):")
                for k in ks:
                    print(f"    {k} {shapes[k]}")
        nonlayer = sorted(k for k in shapes if layer_idx(k) is None)
        print(f"  non-layer ({len(nonlayer)}):")
        for k in nonlayer:
            print(f"    {k} {shapes[k]}")
    counts = Counter()
    for k in header:
        if k == "__metadata__":
            continue
        for suf in (".comfy_quant", ".weight_scale", ".weight_scale_2", ".weight_s_rel",
                    ".comfy_attention.config", ".config"):
            if k.endswith(suf):
                counts[suf] += 1
    print("  sidecars:", dict(counts))
    meta = header.get("__metadata__", {})
    print("  meta keys:", sorted(meta)[:12])
    qm = meta.get("_quantization_metadata")
    if qm:
        import json
        d = json.loads(qm)
        layers = d.get("layers", {})
        spec = next(iter(layers.values()), {})
        print(f"  meta quant: top={[k for k in d if k != 'layers'][:6]} n_layers={len(layers)} "
              f"spec={ {k: v for k, v in list(spec.items())[:6]} }")
    for k in ("format", "quantization", "abgs", "sha256"):
        if k in meta:
            print(f"  meta.{k} =", str(meta[k])[:80])
    return shapes



def dump_lora(path):
    header = read_header(path)
    keys = set(header) - {"__metadata__"}
    tails = lora_dit_tails(keys)
    _, prefix = strip_model_prefix(list(keys))
    pairs = sum(1 for k in keys if k.endswith(LORA_SUFFIXES))
    alphas = sum(1 for k in keys if k.endswith(".alpha"))
    marks = Counter()
    for t in tails:
        for m in lora_tail_marks(t):
            if "." in m:
                marks[m] += 1
    common = sorted({m for m, c in marks.most_common(60) if c >= max(2, len(tails) // 2)})
    print(f"\n=== LORA {path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.1f}MB "
          f"keys={len(keys)} prefix={prefix!r} pairs={pairs} alphas={alphas} tails={len(tails)}")
    print("  sample tails:", sorted(tails)[:3])
    print("  common marks:", common[:16])
    ranks = Counter()
    for k in keys:
        if k.endswith((".lora_A.weight", ".lora_down.weight", ".lora_A.default.weight",
                       ".lora_down.default.weight")):
            ranks[tuple(header[k]["shape"])] += 1
    print("  A shapes:", dict(list(ranks.most_common(6))))
    nonlo = sorted(k for k in keys if not any(k.endswith(s) for s in LORA_SUFFIXES)
                   and not k.endswith(".alpha"))
    print("  non-lora keys:", len(nonlo), nonlo[:6])


def dump_te(path):
    header = read_header(path)
    shapes = {k: shape_of(v) for k, v in header.items()
              if k != "__metadata__" and not is_sidecar(k)}
    print(f"\n=== TE {path.relative_to(ROOT)}  {path.stat().st_size / 1e9:.2f}GB "
          f"form={detect_quant_form(path)} keys={len(shapes)}")
    print("roots:", dict(sorted(roots(shapes).items())))
    for pref in ("model.language_model.layers.0.", "model.layers.0."):
        ks = sorted(k for k in shapes if k.startswith(pref))
        if ks:
            print(f"  {pref}* ({len(ks)}):")
            for k in ks:
                print(f"    {k} {shapes[k]}")
    for probe in ("embed_tokens.weight", "model.embed_tokens.weight",
                  "model.language_model.embed_tokens.weight",
                  "model.language_model.norm.weight", "model.norm.weight",
                  "lm_head.weight"):
        if probe in shapes:
            print(f"  {probe} {shapes[probe]}")
    idxs = sorted({layer_idx(k) for k in shapes if layer_idx(k) is not None})
    print("  max layer idx:", max(idxs) if idxs else None)
    vis = [k for k in shapes if k.startswith("model.visual.")]
    print("  visual keys:", len(vis), sorted({k.split('.')[2] for k in vis})[:8])


def dump_vae(path):
    header = read_header(path)
    shapes = {k: shape_of(v) for k, v in header.items()
              if k != "__metadata__" and not is_sidecar(k)}
    print(f"\n=== VAE {path.relative_to(ROOT)}  {path.stat().st_size / 1e9:.3f}GB "
          f"keys={len(shapes)}")
    print("roots:", roots(shapes))
    for probe in ("encoder.conv_in.weight", "encoder.conv_out.weight", "quant_conv.weight",
                  "post_quant_conv.weight", "decoder.conv_in.weight", "decoder.conv_out.weight",
                  "bn_q.weight", "bn_z.weight", "encoder.bn_q.weight"):
        if probe in shapes:
            print(f"  {probe} {shapes[probe]}")
    print("  rank set:", sorted({len(v) for v in shapes.values()}))


def dump_keys(path):
    """整键表 + 形状 + dtype（单发取证：家族建模的取数面）。"""
    header = read_header(path)
    print(f"\n=== KEYS {path.name} keys={len(header)} form={detect_quant_form(path)}")
    for k in sorted(k for k in header if k != "__metadata__"):
        if is_sidecar(k):
            continue
        print(f"  {k} {tuple(header[k]['shape'])} {header[k]['dtype']}")


def dump_tails(sub=""):
    """LoRA 尾巴聚合（写者口径取证：融合 qkv 形 vs 拆分 q/k/v 形、前缀档、alpha 档）。"""
    agg, files = Counter(), 0
    for d in ("loras/MOSS", "loras/zimage"):
        for p in sorted((ROOT / d).rglob("*.safetensors")):
            if sub and sub not in p.name:
                continue
            keys = set(read_header(p)) - {"__metadata__"}
            _, prefix = strip_model_prefix(list(keys))
            tails = lora_dit_tails(keys)
            files += 1
            agg[f"prefix:{prefix or 'bare'}"] += 1
            agg["alpha" if any(k.endswith(".alpha") for k in keys) else "no-alpha"] += 1
            for t in tails:
                agg[f"tail:{t}"] += 1
    print(f"files={files}")
    for k, v in agg.most_common(40):
        print(f"  {v:5d}  {k}")


def verify_dit():
    """MOSS DiT 正例（本机全部 MOSS 权重）：检测 + 逐键形状对账 + cfg 派生 + 注册表查表。"""
    print("\n### DiT · MOSS 正例")
    subset = ("hidden_size", "num_heads", "head_dim", "ffn_dim", "qkv_fused_width",
              "up_gate_fused_width", "out_proj_width", "latent_channels", "patch_size",
              "embedder_in_channels", "unpatch_out_channels", "text_embedder_in_channels",
              "modulation_tokens", "head_modulation_tokens", "time_embedding_in",
              "time_embedding_layers", "rope_elements", "layers")
    for p in sorted((ROOT / "diffusion_models/MOSS").rglob("*.safetensors")):
        header = read_header(p)
        shapes = shapes_of(header)
        keys = list(shapes)
        facts = keymap.classify_moss_dit(keys)
        cfg = keymap.moss_cfg_from_header(shapes)
        shape_ok, bad = keymap.moss_dit_shape_ok(shapes)
        missing = [g for g in keymap.MOSS_GLOBAL_REQUIRED
                   if g.split(".")[0] not in facts["global_keys"]]
        print(f"{p.name}: prefixes={facts['prefixes']} n={facts['n_layers']} "
              f"measured={keymap.MOSS_LAYERS_MEASURED} is_dit={keymap.moss_is_dit_keys(keys)} "
              f"shape_ok={shape_ok} bad={bad} missing_required={missing} "
              f"unmapped={facts['unmapped'][:3]} sidecars={facts['sidecars']} "
              f"quant={registry.quant_form_of(p, cache=False)} family={fam_of(p)}")
        print(f"    cfg={ {k: cfg.get(k) for k in subset} }")


def verify_dit_negatives():
    """控制族负例（M10 验收点：MOSS 检测不得命中同前缀的 Z-Image 等）。"""
    print("\n### DiT · 控制族负例")
    for name, rel in DIT_CONTROLS.items():
        header = header_of(rel)
        if header is None:
            print(f"{name}: 本机无此件（{rel}）")
            continue
        keys = list(header)
        print(f"{name}: moss_is_dit={keymap.moss_is_dit_keys(keys)} "
              f"family={fam_of(ROOT / rel)} quant={registry.quant_form_of(ROOT / rel)}")


# ---- 合成键自检（MOSS 的 TE/AE 本机无此件 → 用声明解剖造纯键集验签名，不载权重）----
MOSS_TE_FIXTURE = {
    "model.language_model.embed_tokens.weight": (248320, 4096),
    "model.language_model.norm.weight": (4096,),
    "lm_head.weight": (248320, 4096),
    "model.visual.pos_embed.weight": (4096,),
    "mtp.fc1.weight": (4096, 4096),
}
for _i in range(8):
    MOSS_TE_FIXTURE.update({
        f"model.language_model.layers.{_i}.self_attn.q_proj.weight": (4096, 4096),
        f"model.language_model.layers.{_i}.self_attn.k_proj.weight": (1024, 4096),
        f"model.language_model.layers.{_i}.self_attn.v_proj.weight": (1024, 4096),
        f"model.language_model.layers.{_i}.self_attn.o_proj.weight": (4096, 4096),
        f"model.language_model.layers.{_i}.mlp.gate_proj.weight": (16384, 4096),
        f"model.language_model.layers.{_i}.mlp.up_proj.weight": (16384, 4096),
        f"model.language_model.layers.{_i}.mlp.down_proj.weight": (4096, 16384),
    })
for _i in (0, 1):
    MOSS_TE_FIXTURE.update({
        f"model.language_model.layers.{_i}.linear_attn.in_proj_qkv.weight": (16384, 4096),
        f"model.language_model.layers.{_i}.linear_attn.conv1d.weight": (16384, 1, 4),
    })

MOSS_AE_FIXTURE = {
    "quant_conv.weight": (64, 64, 1, 1),
    "post_quant_conv.weight": (32, 32, 1, 1),
    "bn.q.weight": (32,), "bn.q.bias": (32,),
    "bn.z.weight": (32,), "bn.z.bias": (32,),
    "encoder.conv_in.weight": (128, 3, 3, 3),
    "decoder.conv_out.weight": (3, 96, 3, 3),
}
for _b in (0, 1):
    MOSS_AE_FIXTURE.update({
        f"encoder.down_blocks.{_b}.resnets.0.conv1.weight": (32, 32, 3, 3),
        f"encoder.down_blocks.{_b}.resnets.0.conv2.weight": (32, 32, 3, 3),
        f"decoder.up_blocks.{_b}.resnets.0.conv1.weight": (96, 96, 3, 3),
        f"decoder.up_blocks.{_b}.resnets.0.conv2.weight": (96, 96, 3, 3),
    })


def verify_dit_plan():
    """骨架/装载对账计划（header-only、零显存、零 GPU）：M10 第二刀第一层的取证面。

    口径 = `parts/moss/dit.py` 的逐键计划：42 层 x 3072 的 378 键骨架必须全落位，
    量化域/直落域分开记账，附属键进明账，骨架没有的键不得静默丢（`unmapped` 必须空）。
    控制族负例走同一条判据：不是 MOSS 解剖就 `family_unsupported`，不"看起来像"。
    """
    print("\n### DiT · 骨架/装载对账计划（header-only）")
    for p in sorted((ROOT / "diffusion_models/MOSS").rglob("*.safetensors")):
        plan = moss_dit.moss_dit_plan(p)
        a = plan["arch"]
        print(f"{p.name}: form={plan['form']} prefixes={plan['prefixes']} "
              f"layers={a['layers']} dim={a['dim']} ffn={a['ffn_dim']} "
              f"heads={a['heads']}x{a['head_dim']} fused_qkv={a['fused_qkv']} "
              f"latent_in={a['latent_in']} text_dim={a['text_dim']} "
              f"weight_keys={plan['weight_keys']} template_keys={plan['template_keys']} "
              f"quantized={plan['quantized']} plain={plan['plain']} "
              f"zero_fill={len(plan['zero_fill'])} dropped={len(plan['dropped'])} "
              f"unmapped={plan['unmapped']} shape_bad={plan['shape_bad']}")
        print(f"    dropped 样本={plan['dropped'][:3]} prefixes_seen={plan['prefixes']}")
    for name, rel in DIT_CONTROLS.items():
        path = ROOT / rel
        if not path.is_file():
            print(f"{name}: 本机无此件（{rel}）")
            continue
        try:
            plan = moss_dit.moss_dit_plan(path)
            out = (f"unrejected! template_keys={plan['template_keys']} "
                   f"unmapped={len(plan['unmapped'])} shape_bad={len(plan['shape_bad'])}")
        except EngineError as exc:
            out = f"rejected={exc.code}"
        print(f"{name}: {out}")


def verify_te():
    """TE 解剖 + 签名正/负例（MOSS 的 TE 本机缺件 → 显式打印，不静默跳过）。"""
    print("\n### TE · 签名正/负例")
    tf = mte.te_facts(MOSS_TE_FIXTURE)
    print(f"MOSS_TE 合成键自检: sig={mte.te_signature(MOSS_TE_FIXTURE)} layout={tf['layout']} "
          f"n={tf['n_layers']} hidden={tf['hidden']} hidden_ok={tf['hidden_ok']} "
          f"vocab={tf['vocab']} missing={tf['missing']} linear_attn={tf['has_linear_attn']} "
          f"tails={tf['linear_attn_tails']} visual={tf['has_visual_tower']} mtp={tf['has_mtp']} "
          f"loadable={tf['loadable']} blockers={tf['blockers']}")
    for name, rel in TE_FILES.items():
        path = ROOT / rel
        if not path.is_file():
            print(f"{name}: 本机无此件（{rel}）")
            continue
        facts = mte.read_moss_te_header(path)
        sig = mte.te_signature(shapes_of(read_header(path)))
        print(f"{name}: sig={sig} family={fam_of(path, registry.te_family)} "
              f"layout={facts['layout']} n={facts['n_layers']} range={facts['layers']} "
              f"hidden={facts['hidden']} hidden_ok={facts['hidden_ok']} "
              f"vocab={facts['vocab']} missing={facts['missing']} loadable={facts['loadable']}")
        print(f"    linear_attn={facts['has_linear_attn']} tails={facts['linear_attn_tails']} "
              f"visual={facts['has_visual_tower']} mtp={facts['has_mtp']} "
              f"dtypes={facts['dtypes']} sidecars={facts['quant_sidecars']} "
              f"embed={facts['embed_key']} norm={facts['final_norm_key']} "
              f"lm_head={facts['lm_head_key']} attn_tails={facts['has_attn_tails']} "
              f"mlp_tails={facts['has_mlp_tails']} meta={facts['metadata_keys'][:5]} "
              f"blockers={facts['blockers']}")


def verify_vae():
    """VAE/AE 解剖 + 签名正/负例（MOSS 的 AE 本机缺件 → 显式打印，不静默跳过）。"""
    print("\n### VAE · 签名正/负例")
    vf = mvae.vae_facts(MOSS_AE_FIXTURE)
    print(f"MOSS_AE 合成键自检: sig={mvae.vae_signature(MOSS_AE_FIXTURE)} kind={mvae.vae_kind(MOSS_AE_FIXTURE)} "
          f"latent_ch={vf['latent_channels']} packed_ch={vf['packed_channels']} ok={vf['latent_channels_ok']} "
          f"bn={vf['bn_latent_present']} quant_conv={vf['quant_conv']} "
          f"post_quant_conv={vf['post_quant_conv']} conv_dims={vf['conv_dims']} "
          f"5d={vf['has_5d']} enc={vf['encoder_conv_in']} dec={vf['decoder_conv_out']} "
          f"keys={vf['keys']} missing={vf['missing']} mismatch={vf['shape_mismatch']} "
          f"loadable={vf['loadable']} blockers={vf['blockers']}")
    for name, rel in VAE_FILES.items():
        path = ROOT / rel
        if not path.is_file():
            print(f"{name}: 本机无此件（{rel}）")
            continue
        facts = mvae.read_moss_vae_header(path)
        print(f"{name}: sig={mvae.vae_signature(header_of(rel))} kind={facts['kind']} "
              f"family={fam_of(path, registry.vae_family)} "
              f"registry_kind={fam_of(path, registry.vae_kind_of)} "
              f"keys={facts['keys']} latent_ch={facts['latent_channels']} "
              f"ok={facts['latent_channels_ok']} quant_conv={facts['quant_conv']} "
              f"post_quant_conv={facts['post_quant_conv']} bn={facts['bn_latent_present']} "
              f"bn_mode={facts['bn_mode']} "
              f"conv_dims={facts['conv_dims']} 5d={facts['has_5d']} "
              f"dec_in_proj={facts['has_dec_in_proj']} missing={facts['missing']} "
              f"mismatch={facts['shape_mismatch']} dtypes={facts['dtypes']} "
              f"loadable={facts['loadable']} blockers={facts['blockers']}")


MOSS_DIT_BASE = "diffusion_models/MOSS/moss_image_base_int8_convrot.safetensors"
MOSS_DIT_SFT = "diffusion_models/MOSS/moss_image_sft_int8_convrot.safetensors"


def verify_lora():
    """MOSS LoRA 正例（本机 `loras/MOSS` 全量）：签名 + 配对 + rank + 宽度对账 + 目标落位。

    `dit_header` = 与 LoRA 同侧的 MOSS DiT header（base 发对 base 基模、sft 发对 sft 基模），
    用于"目标在不在基模里"那一层对账；宽度对账走 `keymap.MOSS_WIDTHS`（DiT header 真值）。
    """
    print("\n### LoRA · MOSS 正例")
    base_dir = ROOT / "loras/MOSS"
    if not base_dir.is_dir():
        print(f"本机无此件（{base_dir}）")
        return
    for p in sorted(base_dir.rglob("*.safetensors")):
        rel = MOSS_DIT_BASE if "base" in p.name.lower() else MOSS_DIT_SFT
        report = mlora.read_moss_lora_header(p, dit_header=header_of(rel))
        print(f"{p.name}: signature={report['signature']} family={fam_of(p, registry.lora_family)} "
              f"keys={report['keys']} pairs={report['pairs']} mapped={report['mapped']} "
              f"ranks={dict(report['ranks'])} targets={report['targets']} "
              f"layers={report['layers']} layer_range={report['layer_range']} "
              f"prefix={report['prefix']!r} forms={report['forms']} alpha={report['alpha_keys']} "
              f"fused={report['fused_targets']} seg_order={report['fused_segment_order']} "
              f"width_mismatch={report['width_mismatch']} sidecars={report['quant_sidecars']} "
              f"dit_targets_present={report.get('dit_targets_present')} unmapped={report['unmapped'][:2]}")


def verify_lora_negatives():
    """控制族 LoRA 负例（M10 验收点：Z-Image 与 MOSS 同前缀、Flux.1 的 FFN 命名与 MOSS 撞）。"""
    print("\n### LoRA · 控制族负例")
    for name, rel in LORA_CONTROLS.items():
        header = header_of(rel)
        if header is None:
            print(f"{name}: 本机无此件（{rel}）")
            continue
        keys = list(header)
        print(f"{name}: moss_lora_sig={mlora.lora_signature(keys)} "
              f"family={fam_of(ROOT / rel, registry.lora_family)}")


def verify_registry():
    """注册表查表：header → 族 id / cfg 切片 + 家族插件的 ready/blocked 面。"""
    print("\n### 注册表查表")
    cfg_keys = ("family", "status", "hidden_size", "num_layers", "ffn_dim", "latent_channels",
                "patch_size", "shift_source", "not_ready_stage")
    for label, rel in (("MOSS DiT", MOSS_DIT_SFT), ("Z-Image DiT", DIT_CONTROLS["z_image_bf16"])):
        path = ROOT / rel
        if not path.is_file():
            print(f"{label}: 本机无此件（{path}）")
            continue
        fam_id = fam_of(path)
        spec = FAMILIES.get(fam_id)
        # `fam_of` 对未注册族返回 "unsupported(原因)" 这种标记串，不是族 id —— 只在真族 id 上取模块
        fam_mod = importlib.import_module(f"neolab.engine.families.{fam_id}") \
            if fam_id in FAMILIES else None
        cfg = spec.cfg_from_header(registry.header_shapes(path)) if spec else {}
        print(f"{label}: family={fam_id} quant={registry.quant_form_of(path)} "
              f"status={getattr(fam_mod, 'status', 'stable')} cfg={ {k: cfg.get(k) for k in cfg_keys} }")
    # 条件件查表：官方 HF 导出（本机无件，留作记录）+ 官方模板实际加载的那两件
    # （CLIPLoader `qwen3.5_9b_int8_convrot` / VAELoader `flux2-vae_small`）——
    # 家族签名查表必须落在**本机真有**的件上，不然 catalog 面就是空的。
    for label in ("MOSS_te", "qwen3.5_9b_i8", "MOSS_ae", "flux2_vae_small"):
        rel = TE_FILES.get(label) or VAE_FILES.get(label)
        kind = registry.te_family if label in TE_FILES else registry.vae_family
        path = ROOT / rel
        print(f"{label}: 本机{'有' if path.is_file() else '无'}此件 "
              f"family={fam_of(path, kind) if path.is_file() else None}")
    ready = moss_family.describe_ready()
    print(f"moss family: id={ready['id']} status={ready['status']} "
          f"ready={ready['ready']} blocked={ready['blocked']} "
          f"TE_LOADABLE={ready['te_loadable']} VAE_LOADABLE={ready['vae_loadable']} "
          f"LORA_INJECT_READY={ready['lora_inject_ready']} blockers={ready['blockers']}")
    print(f"    note={ready['note']}")


def verify_forward():
    """前向数学口径取证（常量层，不载权重）：段序/槽位/轴宽/公式与参照一致。"""
    print("\n### DiT 前向 · 数学口径（参照公式逐段）")
    base = ROOT / MOSS_DIT_BASE
    shapes = registry.header_shapes(base) if base.is_file() else {}
    arch = moss_dit.moss_dit_arch(shapes) if shapes else {}
    head_dim = int(arch.get("head_dim", keymap.MOSS_HEAD_DIM))
    import torch

    from neolab.parts.krea2 import dit as krea2_dit

    h = torch.linspace(-30, 60, 61, dtype=torch.float64).reshape(-1, 1)
    g = torch.linspace(-60, 30, 61, dtype=torch.float64).reshape(-1, 1)
    situ_ok = torch.equal(moss_dit.situ(h, g), (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g))
                          * (25.0 * torch.tanh(h / 25.0)))
    t = torch.tensor([0.0, 0.35, 1.0])
    ts_ok = torch.equal(moss_dit.timestep_embedding(t, 256), krea2_dit.timestep_embedding(t, 256))
    ids = moss_dit.rope_ids(2, 3, 4, ref_shapes=((1, 2),))
    pe = moss_dit.rope_pe(ids, [head_dim // 4] * 4)
    facts = {
        "mod_order": list(moss_dit.MOSS_MOD_ORDER),
        "head_mod_order": list(moss_dit.MOSS_HEAD_MOD_ORDER),
        "rope_axes": f"{list(moss_dit.MOSS_ROPE_AXES_NAMES)} x {head_dim // 4}",
        "pe_pairs": int(pe.shape[-3]),
        "pe_pairs_eq_head_dim_half": int(pe.shape[-3]) == head_dim // 2,
        "fused_segment_order_ref": mlora.MOSS_FUSED_SEGMENT_ORDER_REF,
        "fused_segment_order_evidence": mlora.MOSS_FUSED_SEGMENT_ORDER_EVIDENCE,
        "lora_fused_segment_order_local": mlora.FUSED_SEGMENT_ORDER,
        "situ_formula_matches_reference": bool(situ_ok),
        "timestep_embedding_matches_krea2": bool(ts_ok),
        "ids_image_f_eq_text_len": bool(torch.equal(ids[0, :6, 1], torch.full((6,), 4.0))),
        "ids_ref_r_axis": bool(torch.equal(ids[0, 10:, 0], torch.ones(2))),
        "not_ready_stage": getattr(moss_family, "NOT_READY_STAGE", None),
        "blockers": list(getattr(moss_family, "NOT_READY_BLOCKERS", ())),
    }
    for k, v in facts.items():
        print(f"    {k}={v}")


def forward_smoke(sub=""):
    """真件 CPU 前向烟雾（载权重）：int8 直挂 -> 42 层跑通 -> 形状/有限/耗时。"""
    print("\n### DiT 前向 · 真件 CPU 烟雾（int8 直挂）")
    import time

    import torch
    files = [p for p in sorted((ROOT / "diffusion_models/MOSS").rglob("*.safetensors"))
             if sub in p.name]
    if not files:
        print(f"    本机无匹配件（sub={sub!r}）")
        return
    for path in files:
        model, arch, stats = moss_dit.load_moss_dit(str(path), device="cpu",
                                                    dtype=torch.bfloat16, quant="int8")
        t0 = time.perf_counter()
        out = model(torch.zeros(1, arch["latent_in"], 4, 4, dtype=torch.bfloat16),
                    torch.zeros(1, dtype=torch.bfloat16),
                    torch.zeros(1, 16, arch["text_dim"], dtype=torch.bfloat16))
        dt = time.perf_counter() - t0
        print(f"{path.name}: form={stats['form']} quantized={stats['quantized']} "
              f"plain={stats['plain']} out={tuple(out.shape)} finite={bool(torch.isfinite(out).all())} "
              f"absmax={float(out.abs().max()):.4f} forward_s={dt:.2f}")


def sample_smoke(sub="", steps=10):
    """真权重潜空间采样冒烟：int8 直挂 DiT + `simple_sigmas(steps, 5.0)` + er_sde/euler 对照。

    TE 侧已通（`qwen35.py:load_qwen35_te` + `condition`），这一节的采样链**只用零条件**：
    为的是隔离变量 —— 采样链与 DiT 的联调（逐位可复现、有限、步进开销、两条 kernel 的轨迹差）
    不该和条件编码的方差混在一起。带 prompt 的端到端在 `scripts/spike/m10_te_cond_probe.py`
    与 `tests/test_moss_te.py::test_te_condition_changes_moss_dit_output`。
    """
    print("\n### 采样链 · 真权重潜空间冒烟（int8 DiT + zero cond + shift 5.0）")
    import time

    import torch

    from neolab.engine.sampler import sample, simple_sigmas

    files = [p for p in sorted((ROOT / "diffusion_models/MOSS").rglob("*.safetensors"))
             if sub in p.name]
    if not files:
        print(f"    本机无匹配件（sub={sub!r}）")
        return
    path = files[0]
    model, arch, stats = moss_dit.load_moss_dit(str(path), device="cpu",
                                                dtype=torch.bfloat16, quant="int8")
    sigmas = simple_sigmas(steps, 5.0)
    torch.manual_seed(0)
    x0 = torch.randn(1, arch["latent_in"], 4, 4, dtype=torch.bfloat16)
    ctx = torch.zeros(1, 16, arch["text_dim"], dtype=torch.bfloat16)

    def step_fn(x, s):
        return model(x, torch.tensor([s], dtype=torch.bfloat16), ctx)

    outs = {}
    for kernel in ("er_sde", "euler"):
        t0 = time.perf_counter()
        res = sample(step_fn, x0.clone(), sigmas, kernel, seed=1234 if kernel == "er_sde" else None)
        dt = time.perf_counter() - t0
        outs[kernel] = res["x"]
        cos = torch.nn.functional.cosine_similarity(outs[kernel].flatten().double(),
                                                    outs["er_sde"].flatten().double(), dim=0).item()
        print(f"    {path.name} kernel={kernel} steps={steps} shift=5.0 "
              f"form={stats['form']} quantized={stats['quantized']} "
              f"out={tuple(res['x'].shape)} finite={bool(torch.isfinite(res['x']).all())} "
              f"absmax={float(res['x'].abs().max()):.4f} step_s={res['mean_step_seconds']} "
              f"total_s={dt:.2f} cos_vs_er_sde={cos:.6f}")
    if "er_sde" in outs:
        rep = sample(step_fn, x0.clone(), sigmas, "er_sde", seed=1234)["x"]
        print(f"    er_sde 同 seed 复现（第二次跑）：bitwise={bool(torch.equal(rep, outs['er_sde']))}")


def verify_ae():
    """Flux2 AE builder 取证（**载权重**）：真件 251 键 strict 装载 + 打包/BN 往返。"""
    print("\n### Flux2 AE · builder 真件往返（diffusers 骨架 + 潜空间 BN）")
    import time

    import torch

    from neolab.parts.flux2 import ae as flux2_ae

    path = ROOT / "vae" / "flux2-vae_small.safetensors"
    if not path.is_file():
        print(f"    本机无此件（{path}）")
        return
    t0 = time.perf_counter()
    model, stats = flux2_ae.load_flux2_ae(path)
    load_s = time.perf_counter() - t0
    print(f"    {path.name}: keys={stats['keys']} (model={stats['model_keys']} + bn=3) "
          f"bn_channels={stats['bn_channels']} latent={stats['latent_channels']} "
          f"patch={stats['patch']} load_s={load_s:.2f}")
    y, x = torch.meshgrid(torch.linspace(-1, 1, 64), torch.linspace(-1, 1, 64), indexing="ij")
    img = ((torch.stack([torch.exp(-(y ** 2 + x ** 2) * 4), 0.5 + 0.5 * torch.sin(x * 3),
                         0.5 + 0.5 * y]) * 2 - 1).unsqueeze(0))
    t0 = time.perf_counter()
    z = model.encode(img)
    t1 = time.perf_counter()
    out = model.decode(z)
    t2 = time.perf_counter()
    print(f"    roundtrip: img={tuple(img.shape)} -> z={tuple(z.shape)} -> out={tuple(out.shape)} "
          f"latent_mean={float(z.mean()):.4f} latent_std={float(z.std()):.4f} "
          f"latent_absmax={float(z.abs().max()):.4f} mse={float((out - img).square().mean()):.5f} "
          f"enc_s={t1 - t0:.2f} dec_s={t2 - t1:.2f} det={bool(torch.equal(out, model.decode(z)))}")


def image_smoke(sub="", steps=10, size=64):
    """端到端：`prepare_latent` -> er_sde 采样 -> Flux2 AE 解码 -> PNG（零条件，隔离 TE 方差）。

    这条冒烟证明的是**链路**（16x 潜空间 <-> 像素、采样循环、AE 解码），不是内容：
    条件用零向量，所以画面是"有结构的噪声纹理"，不是 prompt 对应的图。
    TE 侧已通（`condition` + 编完卸塔），带 prompt 的端到端在 `m10_te_cond_probe.py`。
    """
    print("\n### 端到端 · 潜空间采样 -> Flux2 AE 解码（零条件）")
    import time

    import torch

    from neolab.engine.image import image_stats, to_uint8
    from neolab.engine.sampler import sample
    from neolab.engine.schema import GenerateRequest

    files = [p for p in sorted((ROOT / "diffusion_models/MOSS").rglob("*.safetensors"))
             if sub in p.name]
    vae_path = ROOT / "vae" / "flux2-vae_small.safetensors"
    if not files or not vae_path.is_file():
        print(f"    缺件（dit={bool(files)} ae={vae_path.is_file()}）")
        return
    path = files[0]
    t0 = time.perf_counter()
    assets = moss_family.load_assets({"dit": path, "vae": vae_path}, device="cpu",
                                     dtype=torch.bfloat16, roles=("dit", "vae"))
    load_s = time.perf_counter() - t0
    req = GenerateRequest(prompt="", family="moss", width=size, height=size, seed=7,
                          steps=steps, sampler="er_sde", cfg=1.0)
    x = moss_family.prepare_latent(assets, req, {}, "cpu", torch.bfloat16)
    cond = {"context": torch.zeros(1, 16, assets["stats"]["dit"]["text_dim"],
                                   dtype=torch.bfloat16)}
    sigmas = moss_family.SAMPLING.sigmas(steps, moss_family.MOSS.latent.tokens(size, size),
                                         moss_family.SAMPLING.shift)
    t0 = time.perf_counter()
    res = sample(lambda xx, s: moss_family.predict(assets, xx, s, cond, req, "cpu",
                                                   torch.bfloat16),
                 x, sigmas, "er_sde", seed=req.seed)
    sample_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    img = moss_family.decode(assets, res["x"], req, "cpu", torch.bfloat16)
    dec_s = time.perf_counter() - t0
    st = image_stats(img)
    png = Path(__file__).resolve().parents[2] / "reports" / "spike" / "m10_latent_only.png"
    if png.parent.is_dir():
        from PIL import Image

        arr = to_uint8(img)
        Image.fromarray(arr, mode="RGB").save(png)
    print(f"    {path.name} + {vae_path.name}: load_s={load_s:.2f} steps={steps} "
          f"shift={moss_family.SAMPLING.shift} latent={tuple(x.shape)} "
          f"cond={'zero' if not cond['context'].any() else 'nonzero'}")
    print(f"    image={tuple(img.shape)} rms={st['rms']:.4f} flat={st['flat']} "
          f"nan={st['nan']} inf={st['inf']} ch0={st['channel_stats'][0]} "
          f"sample_s={sample_s:.1f} dec_s={dec_s:.2f} png={png if png.is_file() else None}")


def verify_selfcheck():
    """自检的自检：合成件必须签得出 MOSS、关键事实对得上声明解剖，两块板子必须 False。

    跑歪了 exit 3 —— 这一节是 M10 "只到 header" 口径的下限守卫：
    真件（MOSS 的 TE/AE）本机缺，签名面只能靠合成键钉住，钉子松了要立刻响。
    """
    print("\n### 合成件自检守卫")
    tf, vf = mte.te_facts(MOSS_TE_FIXTURE), mvae.vae_facts(MOSS_AE_FIXTURE)
    checks = {"te_signature": mte.te_signature(MOSS_TE_FIXTURE),
              "te_layout_v5": tf["layout"] == "v5",
              "te_layers_0_7": tf["layers"] == [0, 7],
              "te_hidden_4096": tf["hidden"] == 4096,
              "te_vocab_248320": tf["vocab"] == 248320,
              "te_linear_attn_visible": bool(tf["linear_attn_tails"]),
              "te_visual_mtp_visible": tf["has_visual_tower"] and tf["has_mtp"],
              "te_loadable_true": tf["loadable"] is True,
              "ae_signature": mvae.vae_signature(MOSS_AE_FIXTURE),
              "ae_kind_image": mvae.vae_kind(MOSS_AE_FIXTURE) == "image",
              "ae_latent_32": vf["latent_channels"] == 32,
              "ae_bn_latent": vf["bn_latent_present"],
              "ae_missing_empty": vf["missing"] == [],
              "ae_mismatch_empty": vf["shape_mismatch"] == [],
              "ae_loadable_true": vf["loadable"] is True,
              "te_board_up": mte.TE_LOADABLE is True,
              "vae_board_up": mvae.VAE_LOADABLE is True,
              "lora_board_up": mlora.LORA_INJECT_READY is True}
    bad = sorted(k for k, v in checks.items() if not v)
    print(f"checks={len(checks)} " + ("ALL_OK" if not bad else f"FAILED={bad}"))
    if bad:
        sys.exit(3)


_WF_ROOT = Path(r"F:\comfy\Comfyui-WF-2026.8.8\ComfyUI\user\default\workflows")
MOSS_WORKFLOWS = tuple(p for p in (
    _WF_ROOT / "image_moss_image_t2i.json",
    *sorted((_WF_ROOT / "MOSS").glob("*.json")),
) if p.is_file())


def _find_local(rel_dir, name):
    """模板里的文件名 -> 本机模型库路径（先直挂、再按目录递归找同名件）。"""
    direct = ROOT / rel_dir / name
    if direct.is_file():
        return direct
    hits = sorted((ROOT / rel_dir).rglob(name))
    return hits[0] if hits else None


def verify_sampling():
    """采样口径取证：**官方模板**（`image_moss_image_t2i.json`）+ 官方模型配置 + sigma 表 + 三件落位。"""
    print("\n### 采样口径 · 官方模板 / 官方配置 / sigma 表")
    import json

    from neolab.engine.sampler import STEP_KERNELS

    src = Path(__file__).resolve().parents[2] / "reports/spike/upstream/supported_models.py"
    text = src.read_text(encoding="utf-8") if src.is_file() else ""
    hit = re.search(r"class MOSSImage\(supported_models_base\.BASE\):(.*?)\nclass ", text, re.S)
    block = hit.group(1) if hit else ""
    shift = re.search(r'"shift":\s*([0-9.]+)', block)
    mult = re.search(r'"multiplier":\s*([0-9.]+)', block)
    print(f"    supported_models.py: class_hit={bool(hit)} "
          f"multiplier={mult.group(1) if mult else None} shift={shift.group(1) if shift else None}")
    models = []
    if not MOSS_WORKFLOWS:
        print("    workflow: 本机 comfy 安装里没有 MOSS 工作流（跳过）")
    for wf in MOSS_WORKFLOWS:
        data = json.loads(wf.read_text(encoding="utf-8"))
        print(f"    workflow_file={wf.name}")
        for node in data.get("nodes", []):
            kind = node.get("type") or ""
            vals = node.get("widgets_values")
            if kind in ("KSampler", "KSamplerAdvanced", "UNETLoader", "CLIPLoader", "VAELoader",
                        "EmptyFlux2LatentImage", "LatentUpscaleBy", "SkipLayerGuidanceDiTSimple",
                        "ComfySwitchNode", "SpectrumMOSSImageAdaptive"):
                print(f"      {kind}#{node.get('id')}: {vals}")
            if kind in ("UNETLoader", "CLIPLoader", "VAELoader") and isinstance(vals, list) and vals:
                models.append((kind, str(vals[0]).replace("\\", "/").split("/")[-1]))
    role_dir = {"UNETLoader": "diffusion_models", "CLIPLoader": "text_encoders",
                "VAELoader": "vae"}
    for kind, name in models:
        local = _find_local(role_dir[kind], name)
        if local is None:
            print(f"    template {kind} {name}: 本机无此件")
            continue
        shapes = shapes_of(read_header(local))
        if kind == "UNETLoader":
            try:
                layers = moss_dit.moss_dit_arch(shapes)["layers"]
            except EngineError as exc:
                print(f"    template {kind} {name}: 本机有件 非 MOSS DiT（{exc.code}）")
                continue
            print(f"    template {kind} {name}: 本机有件 layers={layers} "
                  f"family={fam_of(local, registry.family_of)}")
        elif kind == "CLIPLoader":
            facts = mte.te_facts(shapes)
            print(f"    template {kind} {name}: 本机有件 layout={facts['layout']} "
                  f"n={facts['n_layers']} hidden={facts['hidden']} "
                  f"sig={mte.te_signature(shapes)} loadable={facts['loadable']}")
        else:
            facts = mvae.vae_facts(shapes)
            print(f"    template {kind} {name}: 本机有件 bn_mode={facts['bn_mode']} "
                  f"latent_ch={facts['latent_channels']} sig={mvae.vae_signature(shapes)} "
                  f"kind={mvae.vae_kind(shapes)} loadable={facts['loadable']}")
    spec = moss_family.SAMPLING
    sig = spec.sigmas(spec.default_steps, 1024, spec.shift)
    print(f"    family SAMPLING: shift={spec.shift} kernels={list(spec.kernels)} "
          f"schedulers={list(spec.schedulers)} default_steps={spec.default_steps}")
    print(f"    kernels_subset_of_STEP_KERNELS={set(spec.kernels) <= set(STEP_KERNELS)} "
          f"er_sde_implemented={'er_sde' in STEP_KERNELS}")
    import torch as _torch

    from neolab.engine.sampler import sample as _sample

    _torch.manual_seed(0)
    toy = _torch.randn(1, 8, 2, 2)
    vel = lambda xx, s: _torch.tanh(xx) * 0.5
    tsig = spec.sigmas(5, 64, spec.shift)
    a = _sample(vel, toy.clone(), tsig, "er_sde", seed=1)["x"]
    a2 = _sample(vel, toy.clone(), tsig, "er_sde", seed=1)["x"]
    b = _sample(vel, toy.clone(), tsig, "er_sde", seed=2)["x"]
    print(f"    er_sde smoke: seed_repeat={_torch.equal(a, a2)} "
          f"seed_matters={not _torch.equal(a, b)} finite={bool(_torch.isfinite(a).all())}")
    print(f"    sigmas[{spec.default_steps}]: head={[round(v, 6) for v in sig[:3]]} "
          f"tail={[round(v, 6) for v in sig[-3:]]} "
          f"monotone={all(a > b for a, b in zip(sig, sig[1:]))}")
    print("    模板默认开关：SLG off（ComfySwitchNode False -> on_false 直连模型）、"
          "prompt upsampler on（switch True，走同一发 TE）；负 prompt 在 -> cfg 2.5 是双路 CFG")


def verify_ref_parity():
    """参照**运行器** parity：真跑上游 `MOSSImage` 类（只读源件 + 脚手架垫片）与引擎逐位比。

    与 `verify_forward()` 的区别：那一节只钉常量/公式层，这一节跑上游类的 `forward` 本体
    （rope 坐标、文本塔、六槽调制、头调制、出口只取图段全是上游代码）。
    """
    print("\n### DiT 前向 · 上游模型类 parity（`moss_ref_runner` 垫片）")
    import moss_ref_runner as ref
    import torch

    if not ref.UPSTREAM.is_file():
        print(f"    skipped：上游源件不在本机（{ref.UPSTREAM}）")
        return
    upstream = ref.load_upstream()
    print(f"    upstream={ref.UPSTREAM.name} in_training=True")
    t = torch.tensor([0.0, 1.0, 250.0, 999.0, 1000.0])
    ts_ok = torch.equal(moss_dit.timestep_embedding(t, 256), ref.comfy_timestep_embedding(t * 1000.0, 256))
    pos = torch.tensor([0.0, 1.0, -1.5, 3.25, 7.0], dtype=torch.float32)
    rope_ok = torch.equal(moss_dit.rope_axis(pos, 16, 10000.0), ref.comfy_rope(pos, 16, 10000.0))
    x = torch.randn(2, 3, 8)
    situ_ok = torch.equal(moss_dit.situ(x[..., :4], x[..., 4:]), ref.situ_eager(x))
    print(f"    math: timestep_bitwise={ts_ok} rope_bitwise={rope_ok} situ_bitwise={situ_ok}")
    arch = {"dim": 64, "ffn_dim": 128, "heads": 4, "head_dim": 16, "layers": 2,
            "fused_qkv": True, "qkv_width": 192, "up_gate_width": 256, "text_dim": 32,
            "text_blocks": 2, "time_in": 256, "latent_in": 128, "unpatch_out": 128,
            "latent_channels": 32, "patch": 2, "mod_tokens": 6, "head_mod_tokens": 2,
            "eps": 1e-6}
    worst = 0.0
    ok = bool(ts_ok and rope_ok and situ_ok)
    for fused in (True, False):
        torch.manual_seed(0)
        ours = moss_dit.MossDiT(dict(arch, fused_qkv=fused), dtype=torch.float32).eval()
        theirs = ref.build_reference(upstream, dict(arch, fused_qkv=fused), dtype=torch.float32)
        theirs.load_state_dict(ours.state_dict(), strict=True)
        xi = torch.randn(1, arch["latent_in"], 4, 6)
        ctx = torch.randn(1, 7, arch["text_dim"])
        sigma = torch.tensor([0.37])
        with torch.no_grad():
            mine = ours(xi, sigma, ctx)
            want = theirs(xi, sigma * 1000.0, ctx)
        max_abs = float((mine - want).abs().max())
        cos = torch.nn.functional.cosine_similarity(mine.flatten().double(),
                                                    want.flatten().double(), dim=0).item()
        worst = max(worst, max_abs)
        ok = ok and torch.equal(mine, want)
        print(f"    forward fused={fused} seed=0 hw=4x6 text=7: max_abs={max_abs:.3e} cos={cos:.9f}")
    print(f"    bitwise_all={ok} worst_max_abs={worst:.3e}")


def verify_all():
    verify_selfcheck()
    verify_dit()
    verify_dit_negatives()
    verify_dit_plan()
    verify_forward()
    verify_sampling()
    verify_ref_parity()
    verify_te()
    verify_vae()
    verify_ae()
    verify_lora()
    verify_lora_negatives()
    verify_registry()


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    sub = sys.argv[2] if len(sys.argv) > 2 else ""

    if which == "verify":
        verify_all()
        return
    if which == "forward":
        forward_smoke(sub)
        return
    if which == "refparity":
        verify_ref_parity()
        return
    if which == "sampling":
        verify_sampling()
        return
    if which == "sample":
        sample_smoke(sub)
        return
    if which == "image":
        image_smoke(sub)
        return
    if which == "ae":
        verify_ae()
        return
    exact = sub.endswith(".safetensors")

    def match(p):
        return (p.name == sub) if exact else (sub in p.name)

    if which == "tails":
        dump_tails(sub)
        return
    if which == "keys":
        for d in ("diffusion_models", "vae", "text_encoders", "loras"):
            for p in sorted((ROOT / d).rglob("*.safetensors")):
                if not match(p):
                    continue
                dump_keys(p)
                return
        print("no match:", sub)
        return
    if which in ("all", "dit"):
        for d in ("diffusion_models/MOSS", "diffusion_models/zimage"):
            for p in sorted((ROOT / d).rglob("*.safetensors")):
                if sub and sub not in p.name:
                    continue
                dump_dit(p, detail=True)
    if which in ("all", "lora"):
        for d in ("loras/MOSS", "loras/zimage"):
            base = ROOT / d
            if not base.is_dir():
                print("missing", base)
                continue
            for p in sorted(base.rglob("*.safetensors")):
                if sub and sub not in p.name:
                    continue
                dump_lora(p)
    if which in ("all", "te"):
        for p in sorted((ROOT / "text_encoders").glob("*.safetensors")):
            if sub and sub not in p.name:
                continue
            n = p.name.lower()
            if "qwen" in n or "moss" in n:
                dump_te(p)
    if which in ("all", "vae"):
        for p in sorted((ROOT / "vae").glob("*.safetensors")):
            if sub and sub not in p.name:
                continue
            n = p.name.lower()
            if "flux" in n or n == "ae.safetensors":
                dump_vae(p)


if __name__ == "__main__":
    main()
