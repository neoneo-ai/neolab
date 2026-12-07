"""Z-Image 条件塔（M-Z2 刀2）验真：签名正负例 / 反解 / 键轴 / 真件 strict 装载 / 真件编码。

判据八条（全 CPU，显存无关）：
  1. `te_signature` 真件判是（bf16 / int8 两发同解剖），异族判非（Qwen3-VL 带视觉塔、
     MOSS Qwen3.5 的 `model.language_model.*` 键轴）；
  2. `te_cfg` 反解 = 4B 出厂档（36 层 / 2560 / 9728 / 32×128 / 8 kv），宽度篡改显式 `te_shape_bad`；
  3. `te_key_map` 键轴：权重键全映射、`.input_scale` 计划内丢弃并记数、侧车不进 targets；
  4. 真件 strict 装载双向零差（bf16 plain 档 + int8 直挂档，`quantized`/`plain` 分桶见数）；
  5. 码制执法：`qwen_3_4b_fp8_mixed` 的 nvfp4 混装整发显式 `quant_unsupported`；
  6. tokenizer/模板事实：`<|im_start|>user` 在条件里、pad=151643、空 prompt 回落 `" "`；
  7. 真件编码：条件宽 2560、同 prompt 逐位复现、换 prompt 必变、批侧 pad 位 mask=False；
  8. 卸塔交还显存（`te_release` 的常驻字节账）。
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.errors import EngineError
from neolab.parts.z_image import te as zte

TE_DIR = Path(r"F:\models\text_encoders")
TE_BF16 = TE_DIR / "qwen_3_4b.safetensors"
TE_INT8 = TE_DIR / "qwen_3_4b_int8_convrot.safetensors"
NEG_TE = [r"F:\models\text_encoders\qwen3vl_4b_fp8_scaled.safetensors",
          r"F:\models\text_encoders\qwen3vl_8b_int8_convrot.safetensors",
          r"F:\models\text_encoders\qwen3.5_9b_int8_convrot.safetensors"]


def main():
    ok = True
    print("=== 1) 签名 ===")
    for name in ("qwen_3_4b.safetensors", "qwen_3_4b_int8_convrot.safetensors"):
        shapes = zte.header_shapes(TE_DIR / name)
        sig = zte.te_signature(shapes)
        print(f"  {name:<40} sig={sig} keys={len(shapes)}  (期望 True)")
        ok &= bool(sig)
    for path in NEG_TE:
        p = Path(path)
        if not p.is_file():
            print(f"  {p.name:<40} (缺文件，跳过)")
            continue
        shapes = zte.header_shapes(p)
        sig = zte.te_signature(shapes)
        print(f"  {p.name:<40} sig={sig} keys={len(shapes)}  (期望 False)")
        ok &= (sig is False)

    print("=== 2) 反解 ===")
    shapes = zte.header_shapes(TE_DIR / "qwen_3_4b.safetensors")
    cfg = zte.te_cfg(shapes)
    print(f"  cfg={cfg}")
    ok &= cfg["num_hidden_layers"] == 36 and cfg["hidden_size"] == 2560
    ok &= cfg["num_attention_heads"] == 32 and cfg["num_key_value_heads"] == 8
    ok &= cfg["head_dim"] == 128 and cfg["intermediate_size"] == 9728
    wide = dict(shapes, **{"model.layers.0.self_attn.q_proj.weight": [5120, 4096],
                           "model.embed_tokens.weight": [151936, 4096]})
    try:
        zte.te_cfg(wide)
        print("  宽度篡改未被挡 -> FAIL")
        ok = False
    except EngineError as e:
        print(f"  宽度篡改显式拒绝：{e.code}")
        ok &= e.code == "te_shape_bad"

    print("=== 3) 键轴 ===")
    for name in ("qwen_3_4b.safetensors", "qwen_3_4b_int8_convrot.safetensors"):
        sh = zte.header_shapes(TE_DIR / name)
        targets, dropped = zte.te_key_map(sh)
        required = zte.te_param_keys(zte.te_cfg(sh))
        print(f"  {name:<40} keys={len(sh)} mapped={len(targets)} dropped={dropped} "
              f"required={len(required)}")
        ok &= len(targets) == len(required)

    print("=== 4) 真件装载 ===")
    _m, _cfg, st = zte.load_qwen3_te(TE_INT8, device="cpu", dtype=torch.bfloat16,
                                     quant="int8")
    for k in ("keys_in_file", "mapped", "required", "filled", "quantized", "dequantized",
              "plain", "missing", "unexpected", "resident_gib"):
        print(f"  int8  {k}={st[k]}")
    print(f"  dropped={st['dropped']} formats={st['formats']}")
    ok &= st["missing"] == 0 and st["unexpected"] == 0
    ok &= st["quantized"] > 0 and st["dropped"].get("input_scale", 0) == 245
    model, _cfg2, st2 = zte.load_qwen3_te(TE_BF16, device="cpu", dtype=torch.bfloat16,
                                          quant="bf16")
    print(f"  bf16  filled={st2['filled']} plain={st2['plain']} missing={st2['missing']} "
          f"unexpected={st2['unexpected']} resident_gib={st2['resident_gib']}")
    ok &= st2["missing"] == 0 and st2["unexpected"] == 0 and st2["plain"] == st2["filled"]



    print("=== 5) 码制执法（nvfp4 混装） ===")
    try:
        zte.load_qwen3_te(TE_DIR / "qwen_3_4b_fp8_mixed.safetensors", device="cpu",
                          dtype=torch.bfloat16, quant="fp8")
        print("  nvfp4 混装被收下 -> FAIL")
        ok = False
    except EngineError as e:
        print(f"  nvfp4 混装显式拒绝：{e.code} formats={e.details.get('formats')}")
        ok &= e.code == "quant_unsupported"

    print("=== 6) tokenizer / 模板 ===")
    tok = zte.zimage_tokenizer()
    ids = zte.zimage_encode_ids(tok, "a red fox")
    print(f"  template={zte.TE_TEMPLATE.format('a red fox')!r}")
    print(f"  ids[:6]={ids[:6]} n={len(ids)} pad={tok.pad_token_id}")
    dec = tok.decode(ids)
    print(f"  decoded_start={dec.startswith('<|im_start|>user')} decoded_end={dec!r}"[-40:])
    ok &= len(ids) >= 8 and tok.pad_token_id == 151643
    ok &= dec.startswith("<|im_start|>user") and dec.endswith("<|im_start|>assistant\n")
    ok &= zte.zimage_encode_ids(tok, "") == zte.zimage_encode_ids(tok, " ")

    print("=== 7) 真件编码 ===")
    prompt_a = "a red fox sitting on a bench"
    prompt_b = "a blue whale swimming deep"
    ctx, mask, pad_id = zte.encode_zimage_cond(model, tok, [prompt_a],
                                              device="cpu", dtype=torch.bfloat16)
    ctx2, _m, _p = zte.encode_zimage_cond(model, tok, [prompt_a],
                                          device="cpu", dtype=torch.bfloat16)
    ctxb, _maskb, _ = zte.encode_zimage_cond(model, tok, [prompt_b],
                                             device="cpu", dtype=torch.bfloat16)
    ctxpair, maskpair, _ = zte.encode_zimage_cond(model, tok, [prompt_a, prompt_b],
                                                  device="cpu", dtype=torch.bfloat16)
    d_prompt = float((ctx[0, :min(ctx.shape[1], ctxb.shape[1])]
                      - ctxb[0, :min(ctx.shape[1], ctxb.shape[1])]).abs().max())
    print(f"  ctx={tuple(ctx.shape)} mask_true={int(mask.sum())} pad_id={pad_id} "
          f"finite={bool(torch.isfinite(ctx).all())}")
    print(f"  同 prompt 逐位={torch.equal(ctx, ctx2)}")
    print(f"  换 prompt max_abs={d_prompt:.6f} (期望 >0)")
    print(f"  双条批={tuple(ctxpair.shape)} pad 位={int((~maskpair).sum())} "
          f"mask_true={int(maskpair.sum())}")
    ok &= ctx.shape[0] == 1 and ctx.shape[-1] == 2560
    ok &= torch.equal(ctx, ctx2) and bool(torch.isfinite(ctx).all())
    ok &= d_prompt > 0.0
    ok &= ctxpair.shape[0] == 2 and int(maskpair.sum()) > 0
    ok &= int(mask.sum()) == ctx.shape[1]          # 单条无 pad

    print("=== 8) 卸塔 ===")
    freed = zte.te_release(model)
    print(f"  freed_bytes={freed} resident_after={zte.resident_bytes(model)}")
    ok &= freed > 0 and zte.resident_bytes(model) == 0

    print(f"\nALL_OK={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
