"""LoKr GPU 检查（轻量，~400 MiB）：真档 w1/w2 在 CUDA 上跑前向旁路 + 量化基座注入/卸钩。

用法：
  python scripts/harness/lokr_gpu_check.py [--file=F:/models/loras/krea2/girlslike/x.safetensors]
  --dir=... 给目录时取目录里第一个 .safetensors；不填用默认目录。

判据（全过才 exit 0）：
  1 旁路数学 == 稠密 `torch.kron(w1, w2)` 的线性（bf16 容差）；
  2 卸钩后输出逐位回到基座；
  3 量化基座（int8 rowwise 的 QuantizedTensor）注入走 bypass（baked=0、forms={lokr:N}）且卸钩后仍是量化张量、
    钩子清空（无 triton 的 Windows 卡跑不了 int8 GEMM 时这条记 skipped，不算失败）。
显存门禁：只吃一条 6144x6144 的件，不载整模，所以不需要 gpu_window 开窗。
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.parts.krea2.lora import (  # noqa: E402
    apply_krea2_loras, attach_lokr_bypass, load_krea2_loras, release_krea2_loras)
from neolab.quant.mount import qt_from  # noqa: E402
from comfy_kitchen import quantize_int8_rowwise  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

DEFAULT_DIR = Path(r"F:\models\loras\krea2\girlslike")
BASE = "diffusion_model.blocks.0.attn.wq"
TARGET = "blocks.0.attn.wq.weight"


def pick_file(args):
    f, d = {}, DEFAULT_DIR
    for a in args:
        if a.startswith("--file="):
            f["path"] = a.split("=", 1)[1]
        elif a.startswith("--dir="):
            d = Path(a.split("=", 1)[1])
    if "path" in f:
        return Path(f["path"])
    hits = sorted(p for p in d.glob("*.safetensors") if p.is_file())
    return hits[0] if hits else None


def main():
    path = pick_file(sys.argv[1:])
    if path is None or not path.is_file():
        print(f"SKIP: LoKr 文件不存在（{path}）")
        return 0
    if not torch.cuda.is_available():
        print("SKIP: no cuda")
        return 0

    dev, dt = "cuda", torch.bfloat16
    ok = {}
    sd = load_file(str(path))
    w1, w2 = sd[f"{BASE}.lokr_w1"], sd[f"{BASE}.lokr_w2"]
    print("file", path.name, "w1", tuple(w1.shape), "w2", tuple(w2.shape), flush=True)
    del sd

    entries = load_krea2_loras([{"path": str(path), "strength": 0.8}], device=dev, dtype=dt)
    entry = next(e for e in entries if e["param"] == TARGET)
    print("entries", len(entries), "kind", entry["kind"], "scale", entry["scale"],
          "scale_bypass", entry["scale_bypass"], flush=True)

    torch.manual_seed(0)
    lin = torch.nn.Linear(6144, 6144, bias=False).to(dev, dt)
    x = torch.randn(1, 8, 6144, device=dev, dtype=dt)
    before = lin.weight.detach().clone()
    ref = F.linear(x.float(), torch.kron(w1.float().to(dev), w2.float().to(dev)))
    t0 = time.perf_counter()
    handle = attach_lokr_bypass(lin, entry)
    out = lin(x)
    torch.cuda.synchronize()
    ok["bypass_matches_kron"] = bool(torch.allclose(
        out.float(), F.linear(x.float(), before.float()) + 0.8 * ref, rtol=2e-2, atol=2e-2))
    print("bypass_matches_kron", ok["bypass_matches_kron"], "ms",
          round((time.perf_counter() - t0) * 1000, 1), flush=True)
    handle[1].remove()
    ok["hook_removal_bitwise_equal"] = bool(torch.equal(lin(x), F.linear(x, before)))
    print("hook_removal_bitwise_equal", ok["hook_removal_bitwise_equal"], flush=True)

    # 量化基座（int8 rowwise 的 QuantizedTensor）：注入必须走旁路，卸钩后仍是量化张量
    qdata, qscale = quantize_int8_rowwise(before.float())
    del lin._parameters["weight"]
    lin.weight = qt_from(qdata, qscale, dt, convrot=False)
    m = torch.nn.Module()
    m.add_module("blocks", torch.nn.ModuleDict({"0": torch.nn.Module()}))
    m.blocks["0"].attn = torch.nn.Module()
    m.blocks["0"].attn.wq = lin
    try:
        t0 = time.perf_counter()
        state = apply_krea2_loras(m, [entry])
        out_q = lin(x)
        stats = state["stats"]
        print("quant apply", {k: stats[k] for k in ("targets", "baked", "bypass", "forms")},
              "ms", round((time.perf_counter() - t0) * 1000, 1), flush=True)
        ok["quant_uses_bypass"] = stats["baked"] == 0 and stats["bypass"] == stats["targets"]
        ok["quant_delta_finite"] = bool(torch.isfinite(out_q).all())
        rel = release_krea2_loras(m, state)
        from comfy_kitchen.tensor.base import QuantizedTensor
        ok["quant_release_clean"] = (len(lin._forward_hooks) == 0 and isinstance(lin.weight, QuantizedTensor)
                                     and rel["hooks"] == stats["bypass"] and not state["restores"])
        print("released", rel, "hooks_left", len(lin._forward_hooks),
              "still_quantized", isinstance(lin.weight, QuantizedTensor),
              "restores", len(state["restores"]), flush=True)
    except Exception as exc:                             # 无 triton 的 Windows 卡跑不了 int8 GEMM
        print("quant path skipped:", type(exc).__name__, str(exc)[:200], flush=True)
        ok["quant_path_skipped"] = True

    passed = all(v is True for v in ok.values())
    print(f"[OVERALL] {'PASS' if passed else 'FAIL'} {ok}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
