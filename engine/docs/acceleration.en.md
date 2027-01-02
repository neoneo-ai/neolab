> **English** (this document) · **中文**: [acceleration.md](acceleration.md)

> **Mirror convention**: this file is the English mirror of [`acceleration.md`](acceleration.md)
> (Chinese, the source of truth). When the Chinese document changes, update this mirror in the
> same commit.

# Acceleration surface: test cases and measured results

> Secondary document: this file is organized by **acceleration method** — for each method it gives
> three things: **what it is**, **how to run it on this machine** (copy-pasteable test cases), and
> **measured numbers on this machine with the trade-off conclusion**.
> The contract is in [`engine_api.md`](engine_api.en.md); attention mechanism details in
> [`attn-backends.md`](attn-backends.en.md); distillation and VDN in [`distill.md`](distill.en.md);
> the VRAM window in [`vram-window.md`](vram-window.en.md).

## Ground rules

- **Machine**: RTX 4070 Ti **12 GB** / 64 GB RAM / Windows.
- **Reference geometry**: `864×480×56f`, **8 steps**, seed 0, with audio track, int8 + flex + simple.
  This geometry was chosen because the existing measured results
  ([`reports/perf/video-perf-report.md`](../reports/perf/video-perf-report.md)) are all on it —
  a newly run leg is **directly comparable** to the published numbers.
- **Baseline**: `vp_p4_flex` = **79.445 s** wall clock / **4.915 s** per-step average / **9661 MiB**
  peak. Every row in the table below is compared against this baseline; the multipliers are relative
  to it.
- VRAM readings come only from `torch.cuda.mem_get_info`; `nvidia-smi` reads high on Windows and is
  an annotation only.

## Running on this machine

```powershell
# 看全部测试用例（不烧显存，只打印命令）
.venv\Scripts\python engine\scripts\perf\accel_cases.py --dry

# 只跑关心的几种（逗号分隔用例 id）
.venv\Scripts\python engine\scripts\perf\accel_cases.py --only base,attn-sol,tea,quant-w4a8

# 全跑（GPU；每腿约 1 分钟，整表约 25 分钟）
.venv\Scripts\python engine\scripts\perf\accel_cases.py

# 把新腿折进一张表
.venv\Scripts\python engine\scripts\perf\vp_summarize.py
```

Case ids and the acceleration method each maps to:

| id | Acceleration method |
| --- | --- |
| `base` | Baseline (int8 + flex + simple, 8 steps) |
| `attn-flexfused` / `attn-sage` / `attn-sol` | Attention backends flex_fused / sage / sol |
| `tea` | TeaCache inter-step cache |
| `quant-w6a8` / `quant-w4a8` / `quant-bf16` | Quantization tiers w6a8 / w4a8 / bf16 |
| `piflow-4` / `piflow-2` | pi-H3 distillation, pi_flow 4 / 2 steps |
| `dwd-4` / `dwd-2` | DWD pixel-refinement tiers, pi_flow 4 / 2 steps |
| `turbo4` / `turbo8` | Comfy-Org fl2v turbo LoRA, 4 / 8 steps |
| `twopass` | Two-pass upsampling |
| `res-off` / `res-cpu` | Residency tiers off / cpu |
| `batch2` | Batch n=2 (shared-session loading) |

## Measured results

**One full matrix run** (2027-01-02, `accel_cases.py`, all cases, 864×480×56f · 8 steps · seed 0).
**Cold and hot must be kept apart**: the matrix runs in case order, so the first leg (`base`) is the
**cold leg** — it includes TE and DiT loading; every subsequent leg runs in the same session and is
therefore a **hot leg**. So `base`'s wall clock is **not directly comparable to the hot legs**.
For relative multipliers among the hot legs, use the same-geometry hot baseline from the existing
results, `vp_p4_flex` = **79.445 s**, as the denominator
([`reports/perf/video-perf-report.md`](../reports/perf/video-perf-report.md)).

| Case | Wall clock | Per step | Peak | Relative to hot baseline 79.445 s | Notes |
| --- | --- | --- | --- | --- | --- |
| `base` (cold) | 157.541 s | 5.364 s | 9661 MiB | — | Cold leg: includes TE+DiT loading, not used as the denominator |
| `attn-flexfused` | 68.060 s | 4.790 s | 9661 MiB | **1.17×** | Fused kernel |
| `attn-sage` | 64.383 s | 4.599 s | 9661 MiB | **1.23×** | Quantized attention |
| `attn-sol` | 63.115 s | 4.240 s | 9661 MiB | **1.26×** | Fastest tier in this round |
| `tea` | 53.822 s | 3.152 s | 9666 MiB | **1.48×** | **Best cost-performance**: per-step cut to 3.15 s, peak unchanged |
| `quant-w6a8` | 60.099 s | 4.265 s | 9738 MiB | **1.32×** | Requires naming the w6a8 DiT part |
| `quant-w4a8` | 56.091 s | 4.283 s | 10266 MiB | **1.42×** | Requires naming the w4a8 DiT part; peak slightly up |
| `quant-bf16` | — | — | — | — | `quant_file_mismatch`: no bf16 fl2va DiT part on this machine |
| `turbo4` | 53.472 s | 5.852 s | 9661 MiB | **1.49×** | Cutting steps **does not raise the peak**, cleaner than distillation |
| `turbo8` | 77.333 s | 6.172 s | 9661 MiB | **1.03×** | Turbo LoRA at 8 steps gains very little |
| `res-off` | 73.875 s | 5.839 s | 9661 MiB | **1.08×** | Weights released between legs |
| `res-cpu` | 72.468 s | 5.751 s | 9661 MiB | **1.10×** | Weights kept on CPU |
| `piflow-4` | 83.380 s | 12.200 s | 10997 MiB | 0.95× | Scheduler swap forces a reload; wall clock eaten by loading |
| `piflow-2` | 175.470 s | 70.355 s | 10997 MiB | 0.45× | Same as above, plus an artifact of this round's ordering; needs a controlled same-session rerun |
| `dwd-4` | 211.702 s | 45.123 s | 11038 MiB | 0.38× | DWD pixel refinement adds work; highest peak |
| `dwd-2` | 165.520 s | 64.967 s | 11038 MiB | 0.48× | Same as above |
| `twopass` | — | — | — | — | 864×480 fails `%64==0`; after switching to 896×512 it hits `te_required` (no upscaler part named) |

**How to read this and the conclusions**:

- **The attention backend is a zero-cost speedup**: sol / sage / flex_fused all peak at 9661 MiB, the
  same as the baseline, while wall clock drops 17–26%. **Take sol**. The mechanism is in
  [`attn-backends.md`](attn-backends.en.md).
- **TeaCache is the best cost-performance tier**: per-step drops from 5.36 s (cold) / 4.9 s (hot
  baseline) to **3.15 s**, with the peak essentially unchanged (9666 MiB). The cost is a slight loss
  of inter-step consistency.
- **Cutting steps is worse than TeaCache**: turbo4 and tea have similar wall clocks (53.5 vs
  53.8 s), but turbo4 requires swapping the LoRA while tea leaves the weights alone; the distillation
  adapters (piflow / dwd) push the peak to 11.0 GiB, **right at the 12 GB ceiling**, and swapping the
  scheduler triggers a reload so wall clock is eaten by loading instead. **For wall clock take
  tea / turbo4; do not chase wall clock with distillation.**
- **Quantization requires naming parts**: `--quant w6a8` / `w4a8` is not enough by itself — a
  mismatched static tier in the DiT head yields `quant_file_mismatch`. The cases already point
  `--dit` at the corresponding parts (fl2va w6a8 for w6a8, ref2va v1.3 w4a8 for w4a8). **There is no
  fl2va part for bf16 on this machine**, so it cannot run; it is an accuracy reference tier, not a
  speedup tier.
- **Residency tiers show no difference in a single leg** (off 73.9 vs cpu 72.5 s): the value of
  residency is **cross-leg** session reuse, which a single-leg comparison cannot show. The ground
  rules are in [`vram-window.md`](vram-window.en.md) and [`session-reuse.md`](session-reuse.en.md).

### Explicitly unavailable (not slow — rejected)

| Case / leg | Rejection reason | Meaning |
| --- | --- | --- |
| `quant-bf16` | `quant_file_mismatch` | No bf16 fl2va DiT part on this machine |
| `twopass` @864×480 | `request_invalid` | two_pass v1 requires both width and height `%64==0`; 864/64=13.5 fails |
| `twopass` @896×512 | `te_required` | No upscaler / TE part named |
| `--no-audio` | `capability_unsupported` | Dual-stream families always emit an audio track; it cannot be turned off |
| VDN 8 steps (unpaired) | `vdn_pairing_violation` | VDN requires a paired part; missing one is an explicit rejection |
| Plato key missing | `plato_key_missing` | Without a donor key it does not run |
| 768×1344 portrait | `vram_oom` | Portrait composition exceeds the limit on a 12 GB card |

### Batching (existing results)

| Method | Wall clock | Peak | Conclusion |
| --- | --- | --- | --- |
| batch n=2 (cold) | 896.325 s | 9661 MiB | First leg includes loading |
| batch n=2 (hot) | 126.453 s | 9661 MiB | After keeping the session warm, two shots together take 126 s |

Batching saves **loading**, not sampling. The ground rules are in [`engine_api.md`](engine_api.en.md)
under "batch output".

## Selection guide (12 GB card)

1. **Fastest without moving the peak** → `sol` attention + `tea` inter-step cache (stacking both, the
   peak stays unchanged either way).
2. **To cut steps** → turbo LoRA 4 steps (peak unchanged); **do not** chase wall clock with a
   distillation adapter (peak 11.0 GiB at the ceiling).
3. **For an accuracy reference** → bf16 (no fl2va part on this machine, so it cannot run; it is the
   counter-example tier that trades no VRAM savings for accuracy).
4. **For back-to-back runs** → batching + residency tier `off`; batching only pays off once the
   session is kept warm.
5. **12 GB is a hard constraint**: legs at 864×480×56f peak at 9.6–11.0 GiB and already fill it;
   raising the geometry or batch concurrency further will OOM.

## Reproduction and outstanding accounts

- Case matrix: [`scripts/perf/accel_cases.py`](../scripts/perf/accel_cases.py) (`--dry` to see the
  commands, `--only` to run a subset).
- Single-leg benchmark: [`scripts/perf/h3_video_bench.py`](../scripts/perf/h3_video_bench.py).
- Batch leg: [`scripts/perf/vp_batch_leg.py`](../scripts/perf/vp_batch_leg.py).
- Summary: [`scripts/perf/vp_summarize.py`](../scripts/perf/vp_summarize.py).
- Existing complete results (including residency / Plato / extreme legs):
  [`reports/perf/video-perf-report.md`](../reports/perf/video-perf-report.md).

**Outstanding**:

- **Controlled same-session rerun** of distillation (piflow / dwd) — in this round they swapped the
  scheduler, which triggered a reload and ate the wall clock with loading, so they are not directly
  comparable to the hot baseline; only running the baseline first in the same session and then the
  distillation run will yield a readable net gain.
- The **stacked** `sol` + `tea` leg (neither moves the peak, and stacking is the preferred
  combination, but it has never been measured).
- Rerun `twopass` once the upscaler / TE parts are named (`te_required` in this round).
- bf16 needs a bf16 fl2va DiT part (none on this machine).
- An equivalent case matrix for the image families (krea2 / qwen21 / z_image).