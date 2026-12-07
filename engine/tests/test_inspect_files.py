"""inspect_files 单测：合成小 safetensors，验证家族与量化格式判定。"""
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.quant.anatomy import family, inspect, quant_format, suffix_groups  # noqa: E402


def write_fake_safetensors(path: Path, entries, metadata=None):
    header = {}
    offset = 0
    payload = b""
    for name, (dtype, data) in entries.items():
        body = data if isinstance(data, bytes) else bytes(data)
        header[name] = {"dtype": dtype, "shape": [len(body)], "data_offsets": [offset, offset + len(body)]}
        payload += body
        offset += len(body)
    if metadata:
        header["__metadata__"] = metadata
    blob = json.dumps(header).encode()
    pad = (-len(blob)) % 8
    blob += b" " * pad
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + payload)


def cases(tmp: Path):
    dit = tmp / "fake_dit.safetensors"
    write_fake_safetensors(dit, {
        "pos_embed.weight": ("F8_E4M3", 4),
        "pos_embed.scale_weight": ("F32", 4),
        "blocks.0.attn.qkv.weight": ("F8_E4M3", 4),
        "blocks.0.attn.qkv.scale_weight": ("F32", 4),
        "audio_pos_embed.weight": ("F8_E4M3", 4),
    })
    report = inspect(dit)
    assert report["family"] == "h3_dit", report
    assert report["format"] == "fp8_scaled", report

    te = tmp / "fake_te.safetensors"
    write_fake_safetensors(te, {
        "model.layers.0.mlp.down_proj.weight": ("F8_E4M3", 4),
        "model.layers.0.mlp.down_proj.weight_scale": ("F32", 4),
        "model.layers.0.mlp.down_proj.comfy_quant": ("U8", 4),
        "lm_head.weight": ("BF16", 4),
    }, metadata={"format": "qwen3vl-fp8-scaled"})
    report = inspect(te)
    assert report["family"] == "text_encoder", report
    assert report["format"] == "qwen3vl-fp8-scaled", report  # metadata 优先于后缀签名

    te2 = tmp / "fake_te2.safetensors"
    write_fake_safetensors(te2, {
        "model.layers.0.mlp.down_proj.weight": ("I8", 8),
        "model.layers.0.mlp.down_proj.weight_scale": ("F32", 4),
        "model.layers.0.mlp.down_proj.comfy_quant": ("U8", b'{"format": "int8_convrot"}'),
    })
    te2_report = inspect(te2)
    assert te2_report["family"] == "text_encoder", te2_report
    assert te2_report["format"].startswith("comfy_quant"), te2_report
    assert te2_report["quant_details"][0]["quant"] == {"format": "int8_convrot"}, te2_report

    nvfp4 = tmp / "fake_nvfp4.safetensors"
    write_fake_safetensors(nvfp4, {
        "blocks.0.attn.qkv.w Codes": ("U8", 4),
        "blocks.0.attn.qkv.w Arrangement": ("U8", 4),
        "blocks.0.attn.qkv.w GlobalScale": ("F32", 4),
        "pos_embed.weight": ("BF16", 4),
    })
    report = inspect(nvfp4)
    assert report["format"] == "nvfp4_codes", report

    vae = tmp / "fake_vae.safetensors"
    write_fake_safetensors(vae, {
        "encoder.conv_in.weight": ("BF16", 4),
        "decoder.conv_out.weight": ("BF16", 4),
    })
    report = inspect(vae)
    assert report["family"] == "vae", report
    assert report["format"] == "plain-BF16", report

    lora = tmp / "fake_lora.safetensors"
    write_fake_safetensors(lora, {
        "transformer.blocks.0.attn.qkv.lora_up.weight": ("BF16", 4),
        "transformer.blocks.0.attn.qkv.lora_down.weight": ("BF16", 4),
    })
    report = inspect(lora)
    assert report["family"] == "lora", report

    assert quant_format({}, {"fp8_scaled": 3}, {"F8_E4M3": 5}) == "fp8_scaled"
    tops = family(["model.layers.a", "lm_head.b"])[0]
    assert tops == "text_encoder"
    assert suffix_groups(["x.scale_weight", "y.w_scale"]) == {"fp8_scaled": 1, "w4a16": 1}


def test_fake_safetensors(tmp_path=None):
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        cases(Path(d))


if __name__ == "__main__":
    test_fake_safetensors()
    print("inspect_files tests passed")
