"""M10b 探针：本机两发 Qwen3.5 TE 件的 header 反解 / 官方常数对账 / 参图对账 / tokenizer 合同。

跑法：`python scripts/spike/m10_te_probe.py`（纯 header 侧，不载权重、不要 GPU）。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from neolab.parts.moss import qwen35
from neolab.parts.moss import te as moss_te


def facts(cfg):
    return {"n_layers": cfg["num_hidden_layers"],
            "hidden": cfg["hidden_size"], "ffn": cfg["intermediate_size"],
            "vocab": cfg["vocab_size"], "heads": (cfg["num_attention_heads"],
                                                  cfg["num_key_value_heads"]),
            "head_dim": cfg["head_dim"], "attn_output_gate": cfg["attn_output_gate"],
            "full_layers": [i for i, t in enumerate(cfg["layer_types"]) if t == "full_attention"],
            "n_linear": sum(1 for t in cfg["layer_types"] if t == "linear_attention"),
            "linear": (cfg["linear_num_key_heads"], cfg["linear_key_head_dim"],
                       cfg["linear_num_value_heads"], cfg["linear_value_head_dim"]),
            "conv_kernel": cfg["linear_conv_kernel_dim"],
            "rms_eps": cfg["rms_norm_eps"],
            "rope_theta": cfg["rope_parameters"]["rope_theta"],
            "partial_rotary": cfg["rope_parameters"]["partial_rotary_factor"],
            "mrope_section": cfg["rope_parameters"]["mrope_section"],
            "mrope_interleaved": cfg["rope_parameters"]["mrope_interleaved"]}


def main():
    for path in (qwen35.TE_FILE_INT8, qwen35.TE_FILE_W4A8):
        print("=" * 72)
        print("file:", Path(path).name)
        cfg, shapes = qwen35.te_config(path)
        print("profile:", cfg["profile"], "| deltas vs official:",
              moss_te.te_profile_scan(shapes).get(moss_te.MOSS_TE_PROFILE_OFFICIAL, []))
        print("cfg:", json.dumps(facts(cfg), ensure_ascii=False))
        rec = moss_te.te_reconcile(shapes, cfg)
        print("reconcile:", json.dumps({"required": rec["required"], "mapped": rec["mapped"],
                                        "missing": rec["missing"][:6],
                                        "unexpected": rec["unexpected"][:6],
                                        "dropped": rec["dropped"]}, ensure_ascii=False))
        print("quant:", json.dumps(qwen35.quant_formats(path), ensure_ascii=False))

    print("=" * 72)
    tok = qwen35.moss_tokenizer()
    prompt = "a red apple on a wooden table"
    ids = qwen35.moss_encode_ids(tok, prompt)
    print("prompt ids n:", len(ids), "head:", ids[:10], "tail:", ids[-4:])
    print("pad:", tok.pad_token, tok.pad_token_id, "eos:", tok.eos_token, tok.eos_token_id)
    print("empty prompt ids:", qwen35.moss_encode_ids(tok, ""))
    print("template:", repr(moss_te.moss_te_prompt(prompt)))
    print("truncation 4096:", len(qwen35.moss_encode_ids(tok, prompt * 400)))


if __name__ == "__main__":
    main()
