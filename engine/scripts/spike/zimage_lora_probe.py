"""M-Z1 LoRA 面真件验真（header-only，不载权重、不要 GPU）。

三件事：
  1. Z-Image LoRA 正集：`parts/z_image/lora` 的签名 / 配对 / header 报告逐发统计；
  2. 跨家族负集：MOSS / Krea2 / MiniMaxH3 / QwenImage2.1 / F2K / SD 的 LoRA 必须签名 False；
  3. 家族可见性：`registry.lora_family`（走 `spec.lora_detect`）在正集上判 `z_image`，
     在负集上不判 `z_image`。

跑法：`python scripts/spike/zimage_lora_probe.py`
"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from neolab.engine import registry  # noqa: E402
from neolab.parts.z_image import lora as zimage_lora  # noqa: E402
from neolab.quant.header import read_header  # noqa: E402

POS_DIR = Path(r"F:/models/loras/zimage")
NEG_DIRS = [r"F:/models/loras/MOSS", r"F:/models/loras/krea2", r"F:/models/loras/MMH3",
            r"F:/models/loras/QwenImage2.1", r"F:/models/loras/F2K", r"F:/models/loras/SD",
            r"F:/models/loras/SDXL", r"F:/models/loras/Pony"]
NEG_PER_DIR = 3
DIT = Path(r"F:/models/diffusion_models/zimage/z_image_turbo_bf16.safetensors")


def _lora_family(path):
    """判族（零命中/多命中在真库里是常态 —— 收成字符串，逐发打印）。"""
    try:
        return str(registry.lora_family(path))
    except Exception as exc:  # EngineError 族
        return f"err:{exc.code}"

out = []
pos = sorted(POS_DIR.rglob("*.safetensors"))
sig_hits, forms, prefixes, ranks, alphas = Counter(), Counter(), Counter(), Counter(), 0
unmapped_total, width_bad_total, full_coverage = 0, 0, 0
fam_counter, bad_lines = Counter(), []
dit_header = read_header(DIT)
for p in pos:
    keys = list(read_header(p).keys())
    sig = zimage_lora.lora_signature(keys)
    pairs = zimage_lora.zimage_lora_pairs(keys)
    rep = zimage_lora.read_zimage_lora_header(p, dit_header=dit_header)
    sig_hits[str(bool(sig))] += 1
    forms.update(rep["forms"])
    prefixes[rep["prefix"] or "(裸键)"] += 1
    ranks.update(rep["ranks"])
    alphas += rep["alpha_keys"]
    unmapped_total += len(rep["unmapped"])
    width_bad_total += len(rep["width_mismatch"])
    if rep["targets"] and len(rep["targets"]) >= len(zimage_lora.ZIMAGE_LORA_TARGETS):
        full_coverage += 1
    fam = _lora_family(p)
    fam_counter[str(fam)] += 1
    if not sig or fam != "z_image" or rep["width_mismatch"]:
        bad_lines.append(f"  {p.name[:52]:54s} sig={sig} fam={fam} pairs={rep['pairs']} "
                         f"mapped={rep['mapped']} unmapped={len(rep['unmapped'])} "
                         f"width_bad={len(rep['width_mismatch'])} alpha={rep['alpha_keys']}")

out.append(f"== 正集 {POS_DIR}：{len(pos)} 发")
out.append(f"signature: {dict(sig_hits)}  lora_family: {dict(fam_counter)}")
out.append(f"forms={dict(forms)}  prefixes={dict(prefixes)}  ranks={dict(sorted(ranks.items()))}")
out.append(f"alpha_keys 有 alpha 的发数={alphas}  unmapped 总条数={unmapped_total} "
           f"width_mismatch 总条数={width_bad_total}  全 31 目标覆盖发数={full_coverage}")
out.append(f"基模对账基准={DIT.name}")
if bad_lines:
    out.append("异常发：")
    out.extend(bad_lines)

out.append("")
out.append("== 负集（非 Z-Image 家族的 LoRA，签名必须 False）")
for d in NEG_DIRS:
    files = sorted(Path(d).rglob("*.safetensors"))[:NEG_PER_DIR]
    for p in files:
        keys = list(read_header(p).keys())
        sig = zimage_lora.lora_signature(keys)
        fam = _lora_family(p)
        out.append(f"  {Path(d).name:14s} {p.name[:40]:42s} sig={sig} fam={fam}")

out.append("")
out.append(f"== 注入面状态：LORA_INJECT_READY={zimage_lora.LORA_INJECT_READY} "
           f"fused_segment_order={zimage_lora.FUSED_SEGMENT_ORDER}")
text = "\n".join(out)
Path(ROOT / "reports/spike/zimage_lora_probe.txt").write_text(text, encoding="utf-8")
print(text)
