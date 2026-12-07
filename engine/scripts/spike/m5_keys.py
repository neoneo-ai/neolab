"""M5a-a1 生图权重解剖：ComfyUI 生图键 vs diffusers/transformers 模板键覆盖率。

只读 safetensors header（stdlib）+ 小尺寸模板实例（num_layers=2，CPU 秒级）取模板键，
写 reports/keys_m5.json 并打印覆盖表 → 数字写进 reports/images/keymap.md。计划见 reports/images/plan.md。
零 comfy import。形状级校验留给 a2（要全尺寸实例，几 GB 内存）。

用法：python scripts/m5_keys.py [输出json]
"""
import gc
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neolab.quant.anatomy import read_header, suffix_groups  # noqa: E402

MODELS = Path(r"F:\models")
TARGETS = {
    "krea2_dit": MODELS / "diffusion_models/Krea2/krea2_turbo_int8_convrot.safetensors",
    "q21_dit": MODELS / "diffusion_models/QwenImage2.1/qwen_image_2.1_int8_convrot.safetensors",
    "q21_dit_bf16": MODELS / "diffusion_models/QwenImage2.1/qwen_image_2.1_bf16.safetensors",
    "te_8b": MODELS / "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
    "te_4b": MODELS / "text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
    "vae_qwen": MODELS / "vae/qwen_image_vae.safetensors",
    "vae_q21": MODELS / "vae/qwen_image_2.1_vae_bf16.safetensors",
    "cn_union": MODELS / "model_patches/qwen_image_2.1_fun_controlnet_union_int8_convrot.safetensors",
    "lora_outpaint": MODELS / "loras/QwenImage2.1/qwen-image-2.1-outpaint-v2.safetensors",
}
PAIRS = {
    "krea2_dit": ["qwenimage", "qwenimage21"],
    "q21_dit": ["qwenimage", "qwenimage21"],
    "q21_dit_bf16": ["qwenimage", "qwenimage21"],
    "cn_union": ["controlnet"],
    "vae_qwen": ["vae", "vae21"],
    "vae_q21": ["vae", "vae21"],
    "te_8b": ["te"],
    "te_4b": ["te"],
    "lora_outpaint": [],
}
QUANT_SUFFIXES = (".comfy_quant", ".weight_scale")


def collapse(key):
    return re.sub(r"(\.\d+\.)", ".N.", key)


def layer_count(names, prefix):
    """按原始键数层数（collapse 后索引会并成 .N.）。"""
    pat = re.compile(re.escape(prefix) + r"(\d+)\.")
    return len({int(m.group(1)) for k in names for m in [pat.match(k)] if m})


def shapes_of(header, wanted):
    """wanted: safetensors 键 -> 报告里的名字；缺键跳过。"""
    return {name: header[key]["shape"] for key, name in wanted.items() if key in header}


def anatomy(label, path):
    header, meta, _ = read_header(path)
    names = [k for k in header if not k.endswith(QUANT_SUFFIXES)]
    dtypes = Counter(v["dtype"] for k, v in header.items() if k != "__metadata__")
    prefixes = Counter(k.split(".")[0] for k in names)
    return {
        "path": str(path),
        "gb": round(path.stat().st_size / 2**30, 2),
        "tensors": len(names),
        "quant_companions": len(header) - len(names),
        "suffix_groups": suffix_groups(names),
        "dtypes": dict(dtypes),
        "prefixes": dict(prefixes.most_common(12)),
        "geometry": shapes_of(header, GEOMETRY_KEYS.get(label, {})),
        "counts": {name: layer_count(names, prefix) for name, prefix in COUNTS.get(label, [])},
        "keys": sorted({collapse(k) for k in names}),
    }


GEOMETRY_KEYS = {
    "krea2_dit": {"first.weight": "hidden_from_latent", "last.linear.weight": "out_to_latent",
                  "last.modulation.lin": "last_modulation", "txtfusion.projector.weight": "tap_weights",
                  "tmlp.0.weight": "tmlp", "tproj.0.weight": "tproj", "txtmlp.0.weight": "txtmlp"},
    "q21_dit": {"img_in.weight": "img_in", "txt_in.weight": "txt_in",
                "norm_out.linear.weight": "norm_out_linear", "modulation": "modulation"},
    "q21_dit_bf16": {"img_in.weight": "img_in", "txt_in.weight": "txt_in",
                     "norm_out.linear.weight": "norm_out_linear", "modulation": "modulation"},
    "vae_qwen": {"conv1.weight": "conv1", "conv2.weight": "conv2",
                 "encoder.conv_in.weight": "encoder_conv_in",
                 "decoder.conv_out.weight": "decoder_conv_out"},
    "vae_q21": {"conv1.weight": "conv1", "conv2.weight": "conv2",
                "encoder.conv_in.weight": "encoder_conv_in",
                "decoder.conv_out.weight": "decoder_conv_out"},
    "cn_union": {"control_img_in.weight": "control_img_in"},
    "te_8b": {"model.norm.weight": "model_norm", "model.embed_tokens.weight": "embed_tokens",
              "model.layers.0.self_attn.q_proj.weight": "q_proj",
              "model.visual.pos_embed.weight": "visual_pos_embed"},
    "te_4b": {"model.norm.weight": "model_norm", "model.embed_tokens.weight": "embed_tokens",
              "model.layers.0.self_attn.q_proj.weight": "q_proj",
              "model.visual.pos_embed.weight": "visual_pos_embed"},
    "lora_outpaint": {},
}
COUNTS = {
    "krea2_dit": [("blocks", "blocks."), ("txtfusion_layerwise", "txtfusion.layerwise_blocks."),
                  ("txtfusion_refiner", "txtfusion.refiner_blocks."), ("tmlp", "tmlp."),
                  ("tproj", "tproj."), ("txtmlp", "txtmlp.")],
    "q21_dit": [("transformer_blocks", "transformer_blocks.")],
    "q21_dit_bf16": [("transformer_blocks", "transformer_blocks.")],
    "cn_union": [("control_blocks", "control_blocks.")],
    "te_8b": [("text_layers", "model.layers."), ("language_model_layers", "model.language_model.layers.")],
    "te_4b": [("text_layers", "model.layers."), ("language_model_layers", "model.language_model.layers.")],
}


# ---------------------------------------------------------------- 小尺寸模板
def tiny_q21():
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel as M
    return M(num_layers=2)


def tiny_q():
    from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel as M
    return M(num_layers=2)


def tiny_cn():
    from diffusers.models.controlnets.controlnet_qwenimage import QwenImageControlNetModel as M
    return M(num_layers=2)


def tiny_ae():
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage as M
    return M(base_dim=8, z_dim=4, dim_mult=[1, 2, 4], num_res_blocks=1, attn_scales=[],
            temperal_downsample=[False, True], latents_mean=[0.0] * 4, latents_std=[1.0] * 4)


def tiny_ae21():
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21 as M
    # 21 版 VAE 的通道整除约束（base_dim*dim_mult 链）不接受缩小的玩具尺寸，用默认全量结构（~0.3B 参数，CPU）
    return M()


def tiny_te():
    from transformers.models.qwen3_vl.configuration_qwen3_vl import (
        Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig)
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration as M
    cfg = Qwen3VLConfig(
        text_config=Qwen3VLTextConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                                      num_hidden_layers=2, num_attention_heads=4,
                                      num_key_value_heads=4, head_dim=8),
        vision_config=Qwen3VLVisionConfig(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                                          out_hidden_size=32, num_position_embeddings=4,
                                          deepstack_visual_indexes=(0,)))  # 保留 deepstack merger 键；depth=1 时只留 1 个

    return M(cfg)


BUILDERS = {"qwenimage": tiny_q, "qwenimage21": tiny_q21, "controlnet": tiny_cn,
            "vae": tiny_ae, "vae21": tiny_ae21, "te": tiny_te}
TEMPLATE_CACHE = {}


def template_keys(kind):
    if kind in TEMPLATE_CACHE:
        return TEMPLATE_CACHE[kind]
    try:
        model = BUILDERS[kind]()
        keys = sorted({collapse(k) for k in model.state_dict()})
        result = {"keys": keys, "error": None}
        del model
    except Exception as exc:  # 模板建不起来要显式报出来，不许静默
        result = {"keys": [], "error": f"{type(exc).__name__}: {exc}"}
    gc.collect()
    TEMPLATE_CACHE[kind] = result
    return result


def coverage(comfy_keys, tpl_keys):
    a, b = set(comfy_keys), set(tpl_keys)
    hit = a & b
    return {
        "comfy": len(a), "template": len(b), "matched": len(hit),
        "coverage_of_comfy": round(len(hit) / max(len(a), 1), 4),
        "comfy_only": sorted(a - b)[:40], "template_only": sorted(b - a)[:40],
    }

def main(argv):
    default = Path(__file__).resolve().parents[2] / "reports" / "keys_m5.json"
    out = Path(argv[0]) if argv else default
    report = {"files": {}, "coverage": {}}
    for label, path in TARGETS.items():
        if not path.exists():
            report["files"][label] = {"path": str(path), "missing": True}
            print(f"{label:<14} MISSING {path}")
            continue
        rep = anatomy(label, path)
        report["files"][label] = rep
        print(f"{label:<14} gb={rep['gb']:<7} tensors={rep['tensors']:<5} "
              f"quant={rep['quant_companions']:<5} prefixes={list(rep['prefixes'])[:4]} "
              f"counts={rep['counts']}")
    for label, kinds in PAIRS.items():
        rep = report["files"].get(label, {})
        if not kinds or rep.get("missing") or "keys" not in rep:
            continue
        for kind in kinds:
            tpl = template_keys(kind)
            key = f"{label}x{kind}"
            if tpl["error"]:
                report["coverage"][key] = {"error": tpl["error"]}
                print(f"{key}: TEMPLATE ERROR {tpl['error']}")
                continue
            cov = coverage(rep["keys"], tpl["keys"])
            report["coverage"][key] = cov
            print(f"{key:<28} comfy={cov['comfy']:<4} template={cov['template']:<4} "
                  f"matched={cov['matched']:<4} coverage={cov['coverage_of_comfy']:.4f} "
                  f"comfy_only={len(cov['comfy_only'])} template_only={len(cov['template_only'])}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])

