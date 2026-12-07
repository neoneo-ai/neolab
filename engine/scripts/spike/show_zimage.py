"""探针结果摘要：只打印决策需要的字段（骨架形状 / 码制分布 / LoRA 尾巴与 rank）。"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
d = json.loads((ROOT / "reports" / "spike" / "zimage_header.json").read_text(encoding="utf-8"))

print("=== DiT 骨架形状（z_image_turbo_bf16）===")
print(json.dumps(d["dit"][1]["probe_shapes"], ensure_ascii=False, indent=1))
print("roots:", d["dit"][1]["roots"])
print("metadata keys:", list(d["dit"][1]["metadata"].items())[:6])

print("\n=== DiT 码制分布 ===")
for e in d["dit"]:
    print(f"{e['file'][:52]:54s} layers={e['layers']} nr={e['noise_refiner']} "
          f"cr={e['context_refiner']} dtypes={e['dtypes']} formats={list(e['formats'])[:3]}")

print("\n=== DiT 非 BF16 键（fp8/fp16 档逐文件）===")
sys.path.insert(0, str(ROOT / "src"))
from neolab.quant.header import read_header
from neolab.quant.sidecar import is_sidecar
for e in d["dit"][3:]:
    header = read_header(r"F:\models\diffusion_models\zimage" + "\\" + e["file"])
    odd = {k: header[k]["dtype"] for k in header
           if k != "__metadata__" and not is_sidecar(k) and header[k]["dtype"] not in ("BF16", "F8_E4M3")}
    print(f"{e['file'][:52]:54s} prefix={e['prefix']!r} non-bf16/fp8={list(odd.items())[:4]} "
          f"meta={list(e['metadata'])[:4]}")

print("\n=== TE 骨架形状（qwen_3_4b bf16）===")
print(json.dumps(d["te"][0]["probe_shapes"], ensure_ascii=False, indent=1))
print("roots:", d["te"][0]["roots"], "layers:", d["te"][0]["layers"])
print("\n=== TE 码制分布 ===")
for e in d["te"]:
    print(f"{e['file']:34s} keys={e['keys']} weights={e['weights']} layers={e['layers']} "
          f"dtypes={e['dtypes']} formats={e['formats']}")

print("\n=== AE 解剖（ae.safetensors）===")
print("roots:", d["ae"][0]["roots"])
print("key_head:", d["ae"][0]["key_head"])
print(json.dumps(d["ae"][0]["marked_shapes"], ensure_ascii=False, indent=1)[:2200])
print("meta:", d["ae"][0]["metadata"])

print("\n=== LoRA（zimage 目录 139 发）===")
roots, tails, ranks, prefixes = Counter(), Counter(), Counter(), Counter()
alpha_files = 0
for e in d["lora"]:
    prefixes[e["prefix"]] += 1
    roots.update(e["roots"])
    tails.update(e["tails"])
    ranks.update(e["ranks"])
    alpha_files += 1 if e["alpha"] else 0
print("prefixes:", dict(prefixes))
print("roots:", dict(roots))
print("ranks:", dict(ranks))
print(f"files_with_alpha={alpha_files}/{len(d['lora'])}")
print("tails:")
for t, n in tails.most_common(40):
    print(f"  {n:6d}  {t}")

print("\n=== 负例（非 zimage 目录 LoRA 的根键）===")
for e in d["lora_negatives"][:14]:
    print(f"{e['file'][:44]:46s} pairs={e['pairs']:5d} prefix={e['prefix']!r:26s} roots={e['roots'][:5]}")
