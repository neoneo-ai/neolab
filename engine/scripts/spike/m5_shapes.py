"""M5a-a2 形状校验：全尺寸骨架（meta）逐键比对权重 header 形状。

不搬权重、不占显存：形状来自 safetensors header，骨架在 meta device 上只登记形状
（2.1 DiT 14.2B、Qwen3-VL 8B 都不真分配内存）。判定口径 = 键映射后
missing（模板参数无权重）/ unexpected（权重无模板位）/ shape（形状不符）三类全零。
产物：reports/M5_shapes.json + 控制台判定表。
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neolab.quant.anatomy import read_header  # noqa: E402
from neolab.parts.q21.keymap import GATE_UP, map_dit_keys, map_te_keys, map_vae_key  # noqa: E402
from neolab.parts.qwen3vl.te import build_te_template, te_cfg  # noqa: E402  # TE 推导与装载同源

REPORT = Path(__file__).resolve().parents[2] / "reports"
FILES = {
    "q21_dit": "diffusion_models/QwenImage2.1/qwen_image_2.1_int8_convrot.safetensors",
    "q21_dit_bf16": "diffusion_models/QwenImage2.1/qwen_image_2.1_bf16.safetensors",
    "vae_qwen": "vae/qwen_image_vae.safetensors",
    "vae_q21": "vae/qwen_image_2.1_vae_bf16.safetensors",
    "te_8b": "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
    "te_4b": "text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
    "cn_union": "model_patches/qwen_image_2.1_fun_controlnet_union_int8_convrot.safetensors",
    "krea2_dit": "diffusion_models/Krea2/krea2_turbo_int8_convrot.safetensors",
}
MODELS = Path(r"F:/models")


def header_shapes(label):
    path = MODELS / FILES[label]
    if not path.exists():
        raise SystemExit(f"missing weight file: {path}")
    h, _, _ = read_header(path)
    keys = [k for k in h if k != "__metadata__" and not k.endswith((".comfy_quant", ".weight_scale"))]
    return path, {k: tuple(h[k]["shape"]) for k in keys}


def meta_shapes(ctor, **cfg):
    """meta 构图取参数形状（include_buffers=False：buffer 是运行时算的，不参与比对）。"""
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers=False):
        model = ctor(**cfg)
    return {k: tuple(v.shape) for k, v in model.state_dict().items()}


def squeezeable(src, tgt):
    """5D（时序 1 因果 conv3d）→ 4D 的形状归一判定。"""
    return len(src) == len(tgt) + 1 and src[2] == 1 and src[:2] + src[3:] == tgt


def compare(pairs, src, tmpl, gates=(), allow_missing=()):
    """pairs: [(权重键, 模板键)]；gates: 融合键后缀（源行数是模板两半之和）。"""
    filled, unexpected, shape_bad, unmapped = set(), [], [], []
    for key, tgt in pairs:
        if tgt is None:
            unmapped.append(key)
            continue
        s = src[key]
        if tgt not in tmpl:
            unexpected.append([key, tgt, list(s)])
            continue
        t = tmpl[tgt]
        if key.endswith(gates) and s[0] == 2 * t[0] and s[1:] == t[1:]:
            filled.add(tgt)
        elif s == t or squeezeable(s, t):
            filled.add(tgt)
        else:
            shape_bad.append([key, tgt, list(s), list(t)])
    missing = sorted(set(tmpl) - filled - set(allow_missing))
    return {
        "src_keys": len(src),
        "mapped_targets": len(filled),
        "missing": missing,
        "unexpected": unexpected,
        "shape_bad": shape_bad,
        "unmapped": unmapped,
        "pass": not (missing or unexpected or shape_bad or unmapped),
    }


def dit_cfg(shapes):
    """从 header 推 2.1 DiT 结构参数（用于核对类默认值）。"""
    idx = [int(m.group(1)) for k in shapes if (m := re.match(r"transformer_blocks\.(\d+)\.", k))]
    hidden = shapes["img_in.weight"][0]
    head = shapes["transformer_blocks.0.attn.norm_q.weight"][0]
    return {
        "num_layers": max(idx) + 1,
        "inner_dim": hidden,
        "num_attention_heads": shapes["transformer_blocks.0.attn.to_q.weight"][0] // head,
        "head_dim": head,
        "in_channels": shapes["img_in.weight"][1] // 1,
        "ffn_dim": shapes["transformer_blocks.0.img_mlp.gate_up.weight"][0] // 2,
        "context_in_dim": shapes["txt_in.in_layer.weight"][1],
        "out_channels": shapes["proj_out.weight"][0],
        "mod_rows": shapes["modulation.1.weight"][0],
    }


def meta_build(ctor, **cfg):
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers=False):
        model = ctor(**cfg)
    return model


def show(label, res, derived=None):
    flag = "PASS" if res["pass"] else "FAIL"
    print(f"[{flag}] {label}: src={res['src_keys']} filled={res['mapped_targets']} "
          f"missing={len(res['missing'])} unexpected={len(res['unexpected'])} "
          f"shape_bad={len(res['shape_bad'])} unmapped={len(res['unmapped'])}")
    for name in ("missing", "unexpected", "shape_bad", "unmapped"):
        for item in res[name][:8]:
            print(f"    {name}: {item}")
    if derived:
        print(f"    derived: {derived}")
    return res


def main():
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel

    out = {}

    dit_model = meta_build(QwenImage21Transformer2DModel)
    dit_tmpl = {k: tuple(v.shape) for k, v in dit_model.state_dict().items()}
    print(f"Q21 class defaults: num_layers={dit_model.config.num_layers} "
          f"patch={dit_model.config.patch_size} in_ch={dit_model.config.in_channels} "
          f"heads={dit_model.config.num_attention_heads}x{dit_model.config.attention_head_dim} "
          f"context_in_dim={dit_model.config.context_in_dim}")
    for label in ("q21_dit", "q21_dit_bf16"):
        _, shapes = header_shapes(label)
        derived = dit_cfg(shapes)
        res = compare(map_dit_keys(shapes), shapes, dit_tmpl, gates=(GATE_UP,))
        out[label] = {"derived": derived, "template_keys": len(dit_tmpl), "result": res}
        show(label, res, derived)

    for label, ctor in (("vae_qwen", AutoencoderKLQwenImage), ("vae_q21", AutoencoderKLQwenImage21)):
        _, shapes = header_shapes(label)
        tmpl = {k: tuple(v.shape) for k, v in meta_build(ctor).state_dict().items()}
        pairs = [(k, map_vae_key(k)) for k in shapes]
        res = compare(pairs, shapes, tmpl)
        out[label] = {"template": ctor.__name__, "template_keys": len(tmpl), "result": res}
        show(f"{label} x {ctor.__name__}", res)

    for label in ("te_8b", "te_4b"):
        _, shapes = header_shapes(label)
        model, derived = build_te_template(shapes)
        tmpl = {k: tuple(v.shape) for k, v in model.state_dict().items()}
        pairs = map_te_keys(shapes)
        res = compare(pairs, shapes, tmpl, allow_missing={"lm_head.weight"})
        out[label] = {"derived": derived, "template_keys": len(tmpl), "result": res}
        show(label, res, derived)

    # 控制网 / Krea2：diffusers 无对应类，只出结构表（a4 / b2 建模输入）
    for label, probe in (("cn_union", ["control_blocks.0.", "control_img_in"]),
                         ("krea2_dit", ["blocks.0.", "first.", "last.", "tmlp.", "tproj.", "txtmlp.", "txtfusion."])):
        _, shapes = header_shapes(label)
        table = {k: list(s) for k, s in shapes.items() if any(k.startswith(p) for p in probe)}
        out[label] = {"note": "no diffusers template (custom class)", "probe_keys": len(table)}
        print(f"[INFO] {label}: {len(shapes)} keys, probe subset {len(table)}")
        for k in sorted(table)[:12]:
            print(f"    {k} {table[k]}")

    (REPORT / "M5_shapes.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = all(v["result"]["pass"] for v in out.values() if "result" in v)
    print(f"\n=> reports/M5_shapes.json 写入；总判定 {'ALL PASS' if ok else 'HAS FAILURES'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
