"""Z-Image 立项探针（只读 header，不载权重、不要 GPU）。

口径：safetensors header 是唯一事实来源（文件名是 hint）。输出 `reports/spike/zimage_header.json`：
  DiT  —— 骨架键/维度反解素材（x_embedder/qkv/adaLN/final_layer）、dtype 与 sidecar 分布、`.comfy_quant` 格式串；
  TE   —— 层数/hidden/vocab、dtype 与 sidecar；
  AE   —— conv 通道解剖（16 潜通道 / 空间 /8 判据）；
  LoRA —— 前缀、尾巴、rank 分布、alpha 计数（签名与注入键表的事实来源）。
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.quant.header import data_base, read_header, strip_model_prefix
from neolab.quant.sidecar import is_sidecar

DIT_FILES = [
    r"F:\models\diffusion_models\zimage\z_image_bf16.safetensors",
    r"F:\models\diffusion_models\zimage\z_image_turbo_bf16.safetensors",
    r"F:\models\diffusion_models\zimage\z_image_turbo_int8_convrot.safetensors",
    r"F:\models\diffusion_models\zimage\ZIT-完美perfeczion_20_fp8.safetensors",
    r"F:\models\diffusion_models\zimage\ZIT-影级写实fasciumzImageTurbo_lastMERGE_fp16.safetensors",
    r"F:\models\diffusion_models\zimage\ZIT-多元亚洲版intorealismZITAsian_v10_bf16.safetensors",
    r"F:\models\diffusion_models\zimage\z_image_turbo_Remix_realityV2.safetensors",
    r"F:\models\diffusion_models\zimage\BEYOND REALITY SUPER Z IMAGE 3.0 淡妆浓抹 FP8.safetensors",
]
TE_FILES = [
    r"F:\models\text_encoders\qwen_3_4b.safetensors",
    r"F:\models\text_encoders\qwen_3_4b_fp8_mixed.safetensors",
    r"F:\models\text_encoders\qwen_3_4b_int8_convrot.safetensors",
]
AE_FILES = [
    r"F:\models\vae\ae.safetensors",
    r"F:\models\vae\Z-image-UltraFlux-v1_vae.safetensors",
]
LORA_DIRS = [r"F:\models\loras\zimage"]
LORA_NEG_DIRS = [d for d in Path(r"F:\models\loras").iterdir()
                 if d.is_dir() and d.name.lower() != "zimage"]
LORA_NEG_LIMIT = 60


def keys_of(path):
    header = read_header(path)
    keys = [k for k in header if k != "__metadata__"]
    weights = [k for k in keys if not is_sidecar(k)]
    prefix = strip_model_prefix(weights)[1]
    return header, weights, prefix


def shapes_of(header, weights, prefix):
    out = {}
    for k in weights:
        name = k[len(prefix):] if prefix and k.startswith(prefix) else k
        out[name] = list(header[k]["shape"])
    return out


def sidecar_report(header):
    return dict(Counter(k.rsplit(".", 1)[-1] for k in header
                        if k != "__metadata__" and is_sidecar(k)))


def dtype_report(header, weights):
    return dict(Counter(header[k]["dtype"] for k in weights))


def quant_format_report(path, header=None):
    """逐键 .comfy_quant 的 format/convrot/group 分布（header-only，几十字节一条）。"""
    header = header if header is not None else read_header(path)
    off0 = data_base(path)
    out = Counter()
    with open(path, "rb") as f:
        for k, info in header.items():
            if not k.endswith(".comfy_quant"):
                continue
            s, e = info["data_offsets"]
            f.seek(off0 + s)
            q = json.loads(f.read(e - s).decode("utf-8"))
            cr = q.get("convrot")
            group = cr.get("group") if isinstance(cr, dict) else q.get("group")
            out[json.dumps({"format": q.get("format"), "convrot": bool(cr),
                            "group": group})] += 1
    return dict(out)



def meta_report(header):
    return {k: str(v)[:180] for k, v in header.get("__metadata__", {}).items()}


DIT_PROBE_KEYS = (
    "x_embedder.weight", "x_embedder.bias", "cap_embedder.0.weight", "cap_embedder.1.weight",
    "t_embedder.mlp.0.weight", "t_embedder.mlp.2.weight", "final_layer.linear.weight",
    "final_layer.adaLN_modulation.1.weight", "x_pad_token", "cap_pad_token",
    "layers.0.attention.qkv.weight", "layers.0.attention.out.weight",
    "layers.0.attention.q_norm.weight", "layers.0.feed_forward.w1.weight",
    "layers.0.feed_forward.w2.weight", "layers.0.attention_norm1.weight",
    "layers.0.adaLN_modulation.0.weight", "layers.0.adaLN_modulation.0.bias",
    "noise_refiner.0.attention.qkv.weight", "context_refiner.0.attention.qkv.weight",
    "context_refiner.0.adaLN_modulation.0.weight")

TE_PROBE_KEYS = (
    "model.embed_tokens.weight", "model.norm.weight",
    "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.o_proj.weight",
    "model.layers.0.self_attn.q_norm.weight", "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.down_proj.weight", "model.layers.0.input_layernorm.weight")


def idx(keys, pat):
    return sorted({int(m.group(1)) for k in keys if (m := re.match(pat, k))})


def probe_dit(path):
    header, weights, prefix = keys_of(path)
    shapes = shapes_of(header, weights, prefix)
    return {"file": Path(path).name, "bytes": Path(path).stat().st_size,
            "keys": len(header), "weights": len(weights), "prefix": prefix,
            "layers": len(idx(shapes, r"^layers\.(\d+)\.")),
            "noise_refiner": len(idx(shapes, r"^noise_refiner\.(\d+)\.")),
            "context_refiner": len(idx(shapes, r"^context_refiner\.(\d+)\.")),
            "roots": sorted({k.split(".")[0] for k in shapes}),
            "probe_shapes": {k: shapes.get(k) for k in DIT_PROBE_KEYS},
            "dtypes": dtype_report(header, weights), "sidecars": sidecar_report(header),
            "formats": quant_format_report(path), "metadata": meta_report(header)}


def probe_te(path):
    header, weights, prefix = keys_of(path)
    shapes = shapes_of(header, weights, prefix)
    return {"file": Path(path).name, "bytes": Path(path).stat().st_size,
            "keys": len(header), "weights": len(weights), "prefix": prefix,
            "layers": len(idx(shapes, r"^model\.layers\.(\d+)\.")),
            "roots": sorted({k.split(".")[0] for k in shapes}),
            "probe_shapes": {k: shapes.get(k) for k in TE_PROBE_KEYS},
            "dtypes": dtype_report(header, weights), "sidecars": sidecar_report(header),
            "formats": quant_format_report(path), "metadata": meta_report(header)}


def probe_ae(path):
    header, weights, prefix = keys_of(path)
    shapes = shapes_of(header, weights, prefix)
    keys = sorted(shapes)
    marked = {k: shapes[k] for k in shapes
              if re.search(r"conv_in|conv_out|quant_conv|norm_out|first_bf|last_bf|"
                           r"scale_factor|shift_factor|temporal", k, re.I)}
    return {"file": Path(path).name, "bytes": Path(path).stat().st_size,
            "keys": len(header), "weights": len(weights), "prefix": prefix,
            "roots": sorted({k.split(".")[0] for k in shapes}),
            "key_head": keys[:12], "marked_shapes": marked,
            "dtypes": dtype_report(header, weights), "sidecars": sidecar_report(header),
            "formats": quant_format_report(path), "metadata": meta_report(header)}


def probe_lora(path):
    header, weights, prefix = keys_of(path)
    tails, ranks, alpha = Counter(), Counter(), 0
    for k in weights:
        for suf in (".lora_B.weight", ".lora_B.default.weight", ".lora_down.weight", ".B"):
            if not k.endswith(suf):
                continue
            base = k[: -len(suf)]
            tail = base[len(prefix):] if prefix and base.startswith(prefix) else base
            tails[re.sub(r"\.\d+\.", ".N.", tail)] += 1
            alpha += 1 if (base + ".alpha") in header or (k + ".alpha") in header else 0
            a = next((base + s for s in (".lora_A.weight", ".lora_A.default.weight")
                      if base + s in header), None)
            if a:
                ranks[header[a]["shape"][0]] += 1
    return {"file": Path(path).name, "bytes": Path(path).stat().st_size,
            "keys": len(header), "pairs": len(tails), "prefix": prefix, "alpha": alpha,
            "ranks": {str(k): v for k, v in sorted(ranks.items())},
            "roots": sorted({t.split(".")[0] for t in tails}), "tails": dict(tails)}


def main():
    negatives = sorted(p for d in LORA_NEG_DIRS
                       for p in d.rglob("*.safetensors"))[:LORA_NEG_LIMIT]
    out = {"dit": [probe_dit(p) for p in DIT_FILES],
           "te": [probe_te(p) for p in TE_FILES],
           "ae": [probe_ae(p) for p in AE_FILES],
           "lora": [probe_lora(str(p)) for d in LORA_DIRS
                    for p in sorted(Path(d).rglob("*.safetensors"))],
           "lora_negatives": [probe_lora(str(p)) for p in negatives]}
    dest = ROOT / "reports" / "spike" / "zimage_header.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for group in ("dit", "te", "ae"):
        for e in out[group]:
            print(f"[{group}] {e['file']}: keys={e['keys']} weights={e['weights']} "
                  f"prefix={e['prefix']!r} dtypes={e['dtypes']} sidecars={e['sidecars']}")
    print(f"[lora] files={len(out['lora'])} -> {dest}")


if __name__ == "__main__":
    main()

