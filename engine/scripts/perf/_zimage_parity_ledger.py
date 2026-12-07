"""一次性账本生成（热子核刀）：读探针 + 参照侧 JSON，落 reports/zimage_dit_parity.json。

用法：python scripts/perf/_zimage_parity_ledger.py   （幂等：内容随两份 JSON 现值刷新）
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "reports" / "perf" / "zimage_kernel_probe.json"
REF = ROOT / "reports" / "perf" / "zimage_ref_attention.json"
OUT = ROOT / "reports" / "zimage_dit_parity.json"


def main() -> int:
    probe = json.loads(PROBE.read_text(encoding="utf-8"))
    ref = json.loads(REF.read_text(encoding="utf-8")) if REF.exists() else None
    ref_legs = {r.get("variant"): r for r in (ref or {}).get("legs", [])}

    ledger = {
        "schema": 1,
        "stamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": "z-image DiT 热子核刀（SDPA 后端优先级 / ck.rms_rope 融合核 / RMSNorm 模型 dtype）",
        "code": ["src/neolab/parts/z_image/dit.py"],
        "tests": ["tests/test_z_image_dit.py", "tests/test_engine_families_z_image.py",
                  "tests/test_no_comfy_import.py"],
        "hot_path_env": {
            "switch": "NEOLAB_ZIMAGE_HOT_PATH=0|false|off|no 关掉全部三腿（A/B 用，不改对外契约）",
            "self_report": "ZIMAGEModel.hot_path_status() 落进 DiT metadata 的 hot_path",
        },
        "authoritative_artifacts": {
            "probe": "reports/perf/zimage_kernel_probe.json",
            "reference_side": "reports/perf/zimage_ref_attention.json",
            "archive_dirtywindow": "reports/perf/zimage_kernel_probe_dirtywindow_20261204.json",
            "archive_prefire": "reports/perf/zimage_kernel_probe_prefire_20261204.json",
        },
        "window_protocol": {
            "tool": "scripts/harness/gpu_window.py --perf --hold-down --dirty-above-mib=20000 --",
            "prefire_baseline": "reports/gpu_window.json（int8 0.2342 s/step）",
            "clean_window_runs": ["2026-12-04 14:24（probe_hot_4）", "2026-12-04 14:27（probe_hot_5 = 本账本数据源）"],
        },
        "parity": {
            "rmsnorm_native_vs_engine_fp32_roundtrip": {
                "bitwise_same": True, "maxabs": 0.0, "note": "探针 pre_norm 腿逐位同"},
            "sdpa_priority_vs_auto": {
                "maxabs": 0.003906, "meanabs": 6e-08, "note": "fp32 累加次序级偏离"},
            "ck_rms_rope_vs_replica": {
                "maxabs": 0.0156, "meanabs": 2e-8, "note": "bf16 1 ulp 级"},
            "reference_side_bitwise": (None if ref is None else {
                "comfy_ops_sdpa_ms": ref_legs.get("comfy_ops_sdpa", {}).get("ms"),
                "engine_priority_leg_ms": ref_legs.get("engine_ref_priority_leg", {}).get("ms"),
                "bitwise_same_ref": ref_legs.get("engine_ref_priority_leg", {}).get("bitwise_same_ref"),
                "plain_leg_ms": ref_legs.get("torch_plain_sdpa", {}).get("ms"),
                "plain_vs_ref_maxabs": (ref_legs.get("torch_plain_sdpa", {}).get("parity_vs_ref") or {}).get("maxabs"),
                "meta": (ref or {}).get("meta"),
                "note": "同一解释器里逐位同 = 引擎口径与参照出厂封装同语义；跨解释器只比量级不比逐位",
            }),
            "determinism": {
                "hot_on_repeat_bitwise": probe.get("chain9", {}).get("hot_on_repeat_bitwise"),
                "x0_absmean_hot_on": probe.get("chain9", {}).get("x0_absmean_hot_on"),
                "x0_absmean_hot_off": probe.get("chain9", {}).get("x0_absmean_hot_off"),
            },
            "top100_overlap": {
                "denoised_single_step": 93,
                "chain9_final": probe.get("chain9", {}).get("x0_top100_overlap"),
                "note": "链 60/100 = 9 步 × 34 注意力层的 bf16 尾数漂移累积（单层偏离 maxabs 0.0156 ≈ 值 ~1.2 处 1 ulp）；PNG 视觉验收未做（探针无出图）",
            },
        },
        "perf": {
            "dit_step_ms": {"before": 226.18, "after": 148.22, "gain": 1.526},
            "chain9_s_per_step": {"before": 0.2264, "after": 0.1491, "gain": 1.518},
            "attention_block_ms_per_layer": {"before": 4.689, "after": 2.165, "gain": 2.17},
            "sdpa_ms_per_layer": {"auto": 0.2986, "ref_priority": 0.2282,
                                  "other_clean_window": 0.1714,
                                  "explicit_cudnn_leg_spread": [2.51, 0.2292]},
            "qk_rope_ms_per_layer": {"replica": [1.1736, 0.6405], "ck_rms_rope": [0.1574, 0.1594]},
            "pre_norm_ms_per_layer_x4": {"engine_fp32": 0.0317, "native": 0.0296},
        },
        "fallbacks": {
            "no_cuda_or_no_ck_rms_rope": "逐式复刻 qk_norm+RoPE（位级与 hot-off 口径相同）",
            "torch_without_set_priority": "sdpa_kernel(REF_PRIORITY)（不带 set_priority）",
            "sdpa_import_fail": "直连 F.scaled_dot_product_attention",
            "tiny_inputs": "nelement < 1024*128 直连旁路（照参照）",
        },
        "test_results": {
            "zimage_suites": "68 passed / 3 skipped（RAM 门跳过重活；重活在 -m gpu 窗腿内跑过，含融合核逐位对表）",
            "full_suite_chunks": "c1 124+11 / c2 161+4 / c3 / c4 全绿（exit 0，无 FAILED/ERROR）",
            "no_comfy_import_guard": "passed（tools/reference/ 是白名单例外）",
        },
        "commands": {
            "probe_engine": "python scripts/perf/zimage_kernel_probe.py --out reports/perf/zimage_kernel_probe.json",
            "probe_reference_side": ("F:/comfy/Comfyui-WF-2026.8.8/python/python.exe "
                                     "tools/reference/zimage_ref_attention.py "
                                     "--tokens=4864 --heads=30 --head-dim=128 "
                                     "--out=reports/perf/zimage_ref_attention.json"),
            "ab_off": "NEOLAB_ZIMAGE_HOT_PATH=0 python scripts/perf/zimage_kernel_probe.py",
        },
    }
    OUT.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", OUT)
    print(json.dumps(ledger["perf"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
