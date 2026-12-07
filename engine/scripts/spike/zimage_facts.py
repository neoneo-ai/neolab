"""Z-Image header 事实的紧凑版摘要（写 reports/spike/zimage_facts.txt，只读 header）。

`zimage_header.json` 是原始清单（593 KB），这份是决策要用的字段：骨架宽度、码制分布、
LoRA 尾巴/rank/宽度、负例根键。测试与家族的常数以这份为准。
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from neolab.quant.header import read_header          # noqa: E402
from neolab.quant.sidecar import is_sidecar          # noqa: E402

D = json.loads((ROOT / "reports" / "spike" / "zimage_header.json").read_text(encoding="utf-8"))
OUT = []


def p(line=""):
    OUT.append(str(line))


p("=== DiT 骨架形状（z_image_turbo_bf16） ===")
for k, v in D["dit"][1]["probe_shapes"].items():
    p(f"  {k:52s} {v}")
p(f"  roots={D['dit'][1]['roots']} layers={D['dit'][1]['layers']} "
  f"nr={D['dit'][1]['noise_refiner']} cr={D['dit'][1]['context_refiner']}")
p(f"  metadata={dict(list(D['dit'][1]['metadata'].items())[:5])}")

p("=== DiT 逐文件 ===")
for e in D["dit"]:
    p(f"  {e['file'][:46]:48s} keys={e['keys']} w={e['weights']} L={e['layers']} "
      f"nr={e['noise_refiner']} cr={e['context_refiner']} prefix={e['prefix']!r} "
      f"dtypes={e['dtypes']} sidecars={e['sidecars']} fmt={list(e['formats'].keys())[:2]}")

p("=== DiT 层内键全集（层 0 / refiner 0） ===")
header = read_header(r"F:\models\diffusion_models\zimage\z_image_turbo_bf16.safetensors")
for pre in ("layers.0.", "noise_refiner.0.", "context_refiner.0.", "final_layer.", "t_embedder."):
    p(f"  {pre}: " + ", ".join(sorted(k[len(pre):] for k in header if k.startswith(pre))))
p("  roots=" + str(sorted({k.split('.')[0] for k in header if k != '__metadata__'})))

p("=== TE 骨架形状（qwen_3_4b bf16） ===")
for k, v in D["te"][0]["probe_shapes"].items():
    p(f"  {k:52s} {v}")
p("=== TE 逐文件 ===")
for e in D["te"]:
    p(f"  {e['file']:36s} keys={e['keys']} w={e['weights']} L={e['layers']} "
      f"dtypes={e['dtypes']} sidecars={e['sidecars']} fmt={list(e['formats'].keys())[:3]}")
    p(f"    meta={dict(list(e['metadata'].items())[:3])}")

p("=== TE int8_convrot 的 .input_scale 键 ===")
th = read_header(r"F:\models\text_encoders\qwen_3_4b_int8_convrot.safetensors")
ins = [k for k in th if k.endswith(".input_scale")]
p(f"  input_scale={len(ins)} is_sidecar(input_scale)={is_sidecar(ins[0]) if ins else None}")
p(f"  sample={ins[:3]} shapes={[th[k]['shape'] for k in ins[:3]]}")
p(f"  non_sidecar={len([k for k in th if k != '__metadata__' and not is_sidecar(k)])}")
q = json.loads(b"".join([]).decode() or "{}") if False else None
p(f"  layers_with_q_norm={len([k for k in th if k.endswith('q_norm.weight')])}")

p("=== AE 解剖 ===")
for e in D["ae"]:
    p(f"  {e['file']}: keys={e['keys']} w={e['weights']} roots={e['roots']} dtypes={e['dtypes']}")
    p(f"    meta={e['metadata']}")
    p(f"    marked={json.dumps(e['marked_shapes'])[:900]}")

p("=== LoRA 汇总（zimage 目录） ===")
pref, roots, ranks, tails, widths = Counter(), Counter(), Counter(), Counter(), Counter()
alpha_files = 0
alpha_vals = Counter()
for e in D["lora"]:
    pref[e["prefix"]] += 1
    roots.update(e["roots"])
    tails.update(e["tails"])
    ranks.update({k: v for k, v in e["ranks"].items()})
    alpha_files += 1 if e["alpha"] else 0
p(f"  files={len(D['lora'])} prefixes={dict(pref)} alpha_files={alpha_files}")
p(f"  ranks={dict(ranks)}")
p(f"  roots={dict(roots)}")
p("  tails:")
for t, n in tails.most_common(30):
    p(f"    {n:6d}  {t}")

p("=== LoRA 宽度实测（前 3 发逐对形状） ===")
LORA_ROOT = Path(r"F:\models\loras\zimage")
for e in D["lora"][:3]:
    hits = sorted(LORA_ROOT.rglob(e["file"]))
    if not hits:
        p(f"  {e['file'][:40]}: 本机路径解析失败")
        continue
    path = hits[0]
    h = read_header(path)
    ws = Counter()
    for k in h:
        if k == "__metadata__" or is_sidecar(k):
            continue
        m = re.search(r"layers\.\d+\.(attention\.\w+|feed_forward\.\w+|adaLN_modulation\.0)", k)
        if m:
            ws[(m.group(1), "B" if ".lora_B" in k else "A")] = tuple(h[k]["shape"])
    p(f"  {e['file'][:40]} pairs={e['pairs']} alpha={e['alpha']}")
    p(f"    widths={dict(sorted(ws.items(), key=lambda x: str(x[0])))}")

p("=== 负例根键（非 zimage 目录 LoRA，采样 60 发） ===")
neg = Counter()
for e in D["lora_negatives"]:
    neg.update(e["roots"])
p(f"  {dict(sorted(neg.items(), key=lambda x: -x[1]))}")

(ROOT / "reports" / "spike" / "zimage_facts.txt").write_text("\n".join(OUT), encoding="utf-8")
print(f"wrote reports/spike/zimage_facts.txt lines={len(OUT)}")
