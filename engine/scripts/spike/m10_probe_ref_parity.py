"""M10 参照运行器 parity 探针：真跑上游 `MOSSImage`（本机只读源件 + comfy 脚手架垫片）
与引擎 `neolab.parts.moss.dit.MossDiT` 逐位比。

与 `tests/test_moss_dit_forward.py` 的"独立转写"是两条不同的证据：
  · 转写 = 公式级对账（我自己抄一遍参照）；
  · 本探针 = **真跑上游类代码**（`forward` / `Block.forward` / `rope` / `TextEmbedder` 全是上游的），
    垫片只补 ComfyUI 管道件 + 三个数学件（rope / timestep_embedding / linear_input_act-situ），
    三个数学件同时和引擎逐条比 —— 于是"上游类接线"与"上游数学"两面都钉住。

用法：`python -X utf8 scripts/spike/m10_probe_ref_parity.py`
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "spike"))

import moss_ref_runner as ref  # noqa: E402

from neolab.parts.moss import dit  # noqa: E402

ARCH = {"dim": 64, "ffn_dim": 128, "heads": 4, "head_dim": 16, "layers": 2,
        "fused_qkv": True, "qkv_width": 192, "up_gate_width": 256,
        "text_dim": 32, "text_blocks": 2, "time_in": 256, "latent_in": 128,
        "unpatch_out": 128, "latent_channels": 32, "patch": 2,
        "mod_tokens": 6, "head_mod_tokens": 2, "eps": 1e-6}


def _diffs(a, b):
    absd = (a - b).abs()
    denom = b.abs().max().clamp_min(1e-12)
    cos = torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0)
    return absd.max().item(), (absd / denom).max().item(), cos.item()


def check_math(upstream):
    """三个数学件：引擎 vs ComfyUI 口径。"""
    t = torch.tensor([0.0, 1.0, 250.0, 999.0, 1000.0])
    ours = dit.timestep_embedding(t, 256).double()
    theirs = ref.comfy_timestep_embedding(t * 1000.0, 256).double()   # 引擎内乘 time_factor
    ok_ts = torch.equal(ours, theirs)
    print(f"timestep_embedding: bitwise={ok_ts} max_diff={(ours - theirs).abs().max().item():.3e}")

    pos = torch.tensor([0.0, 1.0, -1.5, 3.25, 7.0], dtype=torch.float32)
    ok_rope = torch.equal(dit.rope_axis(pos, 16, 10000.0), ref.comfy_rope(pos, 16, 10000.0))
    print(f"rope(axis,d=16): bitwise={ok_rope}")

    x = torch.randn(2, 3, 8, dtype=torch.float32)
    got = dit.situ(x[..., :4], x[..., 4:])
    want = ref.situ_eager(x)
    print(f"situ(chunk order): bitwise={torch.equal(got, want)}")
    return ok_ts and ok_rope and torch.equal(got, want)


def check_model(upstream, fused, seed, hw=(4, 6), text_len=7):
    arch = dict(ARCH, fused_qkv=fused)
    torch.manual_seed(seed)
    ours = dit.MossDiT(arch, dtype=torch.float32).eval()
    theirs = ref.build_reference(upstream, arch, dtype=torch.float32)
    missing, unexpected = theirs.load_state_dict(ours.state_dict(), strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    h, w = hw
    x = torch.randn(1, arch["latent_in"], h, w)
    ctx = torch.randn(1, text_len, arch["text_dim"])
    t_sigma = torch.tensor([0.37])                      # 引擎侧口径：sigma 本体
    with torch.no_grad():
        out_ours = ours(x, t_sigma, ctx)
        out_theirs = theirs(x, t_sigma * 1000.0, ctx)   # 上游调用方口径：t = sigma * 1000
    assert out_ours.shape == out_theirs.shape == (1, arch["latent_in"], h, w)
    max_abs, max_rel, cos = _diffs(out_ours, out_theirs)
    print(f"forward fused={fused} seed={seed} hw={h}x{w} text={text_len}: "
          f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} cos={cos:.9f}")
    return max_abs, max_rel, cos


def main():
    upstream = ref.load_upstream()
    print(f"upstream={ref.UPSTREAM.name} in_training={sys.modules['comfy.model_management'].in_training}")
    math_ok = check_math(upstream)
    worst = 0.0
    for fused in (True, False):
        for seed in (0, 1):
            _, max_rel, _ = check_model(upstream, fused, seed)
            worst = max(worst, max_rel)
    print(f"math_ok={math_ok} worst_max_rel={worst:.3e} pass={math_ok and worst < 1e-4}")
    return 0 if (math_ok and worst < 1e-4) else 1


if __name__ == "__main__":
    raise SystemExit(main())
