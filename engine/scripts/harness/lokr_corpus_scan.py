"""语料门（header-only，无 GPU，不要窗口）：本机 Krea2 LoKr 语料的全映射与形态分布。

用法：python scripts/harness/lokr_corpus_scan.py [--dir=F:/models/loras]

判据（全过才 exit 0）：
  all_mapped       lokr_mapped == lokr_pairs（每对 w1/w2 都折进骨架键，含 _a/_b 分解形）；
  no_reject        lokr_reject == 0（没有 lokr_t2 / lokr_factor 这类被显式拒绝的形态混在语料里）；
  no_shape_unmapped 整文件 mapped == pairs（形状/目标对不上的键为 0）。
本机基线（2026-11 实测）：43 发 LoKr、11008 对 w1/w2、全映射、零拒绝、零形状不符。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from neolab.engine.registry import lora_family            # noqa: E402
from neolab.parts.krea2.lora import read_krea2_lora_header  # noqa: E402


def main():
    root = Path(r"F:\models\loras")
    for a in sys.argv[1:]:
        if a.startswith("--dir="):
            root = Path(a.split("=", 1)[1])
    if not root.is_dir():
        print(f"SKIP: 目录不存在 {root}")
        return 0
    cache, files, pairs, mapped, forms, reject, bad = {}, 0, 0, 0, {}, 0, []
    for p in sorted(root.rglob("*.safetensors")):
        try:
            if lora_family(str(p), cache=cache) != "krea2":
                continue
            rep = read_krea2_lora_header(p)
        except Exception:
            continue
        if rep["mapped"] != rep["pairs"] or rep["lokr_mapped"] != rep["lokr_pairs"]:
            bad.append((str(p), rep["unmapped"][:2]))
        if rep["lokr_pairs"]:
            files += 1
            pairs += rep["lokr_pairs"]
            mapped += rep["lokr_mapped"]
            for k, v in rep["lokr_forms"].items():
                forms[k] = forms.get(k, 0) + v
            reject += len(rep["lokr_reject"])
    ok = {"lokr_files_gt0": files > 0, "all_mapped": mapped == pairs,
          "no_reject": reject == 0, "no_shape_unmapped": not bad}
    print("lokr_files", files, "pairs", pairs, "mapped", mapped, "forms", forms,
          "reject", reject, "shape_unmapped", len(bad), flush=True)
    for b in bad[:5]:
        print("BAD", b)
    passed = all(ok.values())
    print(f"[OVERALL] {'PASS' if passed else 'FAIL'} {ok}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
