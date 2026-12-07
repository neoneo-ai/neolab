"""M10c 探针（第四刀）：真 Qwen3.5 TE 装载 -> 条件 -> 真 MOSS DiT 前向（prompt 敏感）。

链路（家族钩子，不造轮子）：
  · `moss_family.load_assets(roles=("te",))` -> `parts/moss/qwen35.py:load_qwen35_te`
    （header 反解逐位对账 + 逐张量流式 + 量化码直挂 + 视觉塔/mtp/lm_head 丢弃）；
  · `moss_family.condition` -> 官方模板 + 末层 hidden 单抽头 `(1,S,4096)` + 编完卸塔；
  · `moss_family.load_assets(roles=("dit",))` + `predict` -> 条件与非条件前向的逐位差。

看的不是"跑通"，是**条件真的进了 DiT**：零条件 vs prompt 条件的输出必须明显不同，
两条不同 prompt 之间也要明显不同（同种子同潜变量，变量只有条件）。
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import neolab.engine.families  # noqa: E402 F401  import 即注册
from neolab.engine.families import moss as moss_family  # noqa: E402

TE = Path(r"F:\models\text_encoders\qwen3.5_9b_int8_convrot.safetensors")
DIT = Path(r"F:\models\diffusion_models\MOSS\moss_image_sft_int8_convrot.safetensors")
PROMPT = "a red apple on a wooden table"
PROMPT2 = "a blue bicycle leaning against a brick wall"
NEGATIVE = "blurry, low quality, watermark"


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    dtype = torch.bfloat16
    print(f"== device={device} te={TE.name} dit={DIT.name}")
    t0 = time.time()
    assets = moss_family.load_assets({"te": TE}, device=device, dtype=dtype,
                                     roles=("te",))
    print("te_load_s:", round(time.time() - t0, 1))
    print("te stats:", json.dumps(assets["stats"]["te"], ensure_ascii=False, default=str))

    req = SimpleNamespace(prompt=PROMPT, negative=NEGATIVE, cfg=2.5)
    t0 = time.time()
    cond = moss_family.condition(assets, req, device, dtype)
    ctx, mask = cond["context"], cond["text_mask"]
    print(f"cond_s: {round(time.time() - t0, 1)}")
    print("cond:", {"context_shape": tuple(ctx.shape), "mask_sum": int(mask.sum()),
                    "seq_lens": cond["seq_lens"], "pad_id": cond["pad_id"],
                    "finite": bool(torch.isfinite(ctx).all()),
                    "neg_shape": tuple(cond["neg_context"].shape),
                    "seq_delta": int(cond["neg_context"].shape[1] - ctx.shape[1]),
                    "te_release": cond["te_release"],
                    "te_after_condition_assets_te": assets["te"]})
    zero = torch.zeros_like(ctx)

    assets2 = moss_family.load_assets({"dit": DIT}, device=device, dtype=dtype,
                                      roles=("dit",))
    # 引擎格潜变量 = AE 格 (1,32,h,w)（predict 内部 patchify 成 (1,128,h/2,w/2) 喂 DiT）
    latent = torch.zeros(1, 32, 8, 8, dtype=dtype, device=device)
    sigma = 1.0

    def run(c):
        return moss_family.predict(assets2, latent, sigma, c, req, device, dtype)

    o_pos = run({"context": ctx})
    o_zero = run({"context": zero})
    o_cfg = run({"context": ctx, "neg_context": cond["neg_context"]})
    cond2 = moss_family.condition(moss_family.load_assets({"te": TE}, device=device,
                                                          dtype=dtype, roles=("te",)),
                                 SimpleNamespace(prompt=PROMPT2, negative="", cfg=1.0),
                                 device, dtype)
    o_pos2 = run({"context": cond2["context"]})
    print("dit_out:", {"shape": tuple(o_pos.shape),
                       "finite": bool(torch.isfinite(o_pos).all()),
                       "absmean_pos": round(float(o_pos.float().abs().mean()), 6),
                       "maxdiff_vs_zero": round(float((o_pos.float() - o_zero.float()).abs().max()), 6),
                       "maxdiff_vs_other_prompt": round(float((o_pos.float() - o_pos2.float()).abs().max()), 6),
                       "maxdiff_cfg_vs_pos": round(float((o_cfg.float() - o_pos.float()).abs().max()), 6)})
    print(f"total_s: {round(time.time() - t0, 1)}")


if __name__ == "__main__":
    main()
