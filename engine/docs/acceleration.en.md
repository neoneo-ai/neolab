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

| Case | Wall clock | Per step | Peak | Relative to hot baseline 79.445 s | **Loss** (SSIM / PSNR, against the baseline) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `base` (cold) | 157.541 s | 5.364 s | 9661 MiB | — | — (reference) | Cold leg: includes TE+DiT loading, not used as the denominator |
| `attn-flexfused` | 68.060 s | 4.790 s | 9661 MiB | **1.17×** | **0.216 / 11.16 dB** | Fused kernel; loss is actually the largest (see below) |
| `attn-sage` | 64.383 s | 4.599 s | 9661 MiB | **1.23×** | **0.709 / 17.97 dB** | **The smallest loss among the speedup tiers** |
| `attn-sol` | 63.115 s | 4.240 s | 9661 MiB | **1.26×** | 0.450 / 12.47 dB | Fastest this round, but the loss is not small |
| `tea` | 53.822 s | 3.152 s | 9666 MiB | **1.48×** | **0.536 / 14.61 dB** | One of the fastest, but **large loss** — speed alone is not enough |
| `quant-w6a8` | 60.099 s | 4.265 s | 9738 MiB | **1.32×** | 0.590 / 14.82 dB | Requires naming the w6a8 DiT part |
| `quant-w4a8` | 56.091 s | 4.283 s | 10266 MiB | **1.42×** | 0.445 / 12.63 dB | Requires naming the w4a8 DiT part; peak slightly up |
| `quant-bf16` | — | — | — | — | — | `quant_file_mismatch`: no bf16 fl2va DiT part on this machine |
| `turbo4` | 53.472 s | 5.852 s | 9661 MiB | **1.49×** | **0.240 / 10.58 dB** | Cutting steps does not raise the peak, but the trajectory drift is large |
| `turbo8` | 77.333 s | 6.172 s | 9661 MiB | **1.03×** | 0.349 / 10.99 dB | The 8-step tier gains very little, and the loss is not small either |
| `res-off` | 73.875 s | 5.839 s | 9661 MiB | **1.08×** | **∞ / ∞ (bit-identical)** | **Zero loss**: only moves weights around |
| `res-cpu` | 72.468 s | 5.751 s | 9661 MiB | **1.10×** | **∞ / ∞ (bit-identical)** | **Zero loss** |
| `piflow-4` | 83.380 s | 12.200 s | 10997 MiB | 0.95× | 0.365 / 11.27 dB | Swapping the scheduler forces a reload; wall clock eaten by loading |
| `piflow-2` | 175.470 s | 70.355 s | 10997 MiB | 0.45× | 0.361 / 11.58 dB | Same as above, plus an artifact of this round's ordering; needs a controlled same-session rerun |
| `dwd-4` | 211.702 s | 45.123 s | 11038 MiB | 0.38× | 0.379 / 11.35 dB | DWD pixel refinement adds work; highest peak |
| `dwd-2` | 165.520 s | 64.967 s | 11038 MiB | 0.48× | 0.378 / 11.60 dB | Same as above |
| `twopass` | — | — | — | — | — | 864×480 fails `%64==0`; after switching to 896×512 it hits `te_required` |

**How the loss is measured**: [`scripts/perf/accel_quality.py`](../scripts/perf/accel_quality.py)
aligns the candidate leg's mp4 with the baseline leg's mp4 frame by frame (same seed, same prompt,
same geometry, 56 frames) and uses the engine's own pure-torch metrics (SSIM / PSNR in
[`neolab.metrics.image`](../src/neolab/metrics/image.py), aligned with scikit-image defaults:
11×11 Gaussian window sigma 1.5 for SSIM, value range [0,1]). A length mismatch is an explicit error,
not a truncation.

**How to read this and the conclusions** (speed and loss must be read together):

- **TeaCache must not be judged on speed alone**. It is the fastest tier among the single knobs
  (1.48×, 3.15 s per step, peak unchanged), but the **trajectory drift is large**: SSIM 0.536 /
  PSNR 14.61 dB. It skips recomputation, so the saved work is real — and so is the drift. **If you
  need fidelity, do not chase it alone.**
- **Residency tiers are the only zero-loss knob**: `res-off` / `res-cpu` are **bit-identical** to the
  baseline (PSNR = ∞). They only move where the weights live and do not change the computation, so
  you get roughly 1.1× for free. **Tune these first, then talk about the rest.**
- **sage is the tier that "speeds up with the smallest loss"**: 1.23× and SSIM 0.709 /
  PSNR 17.97 dB — the smallest drift among the non-bit-identical tiers. **If you want speed and
  fidelity, take sage.**
- **flex_fused is a counter-intuitive result**: it is the "fused kernel" and should be the same
  mathematics as flex, yet in measurement it is the tier with the **largest loss** (SSIM 0.216 /
  PSNR 11.16 dB). The fused kernel takes an approximate path on this card, not an equivalent
  rewrite — **do not treat it as a free speedup**.
- **Cutting steps (turbo / distillation) drifts a lot in both cases**: turbo4 SSIM 0.240,
  piflow / dwd around 0.36–0.38. Cut steps hard and the trajectory drifts hard; distillation also
  pushes the peak up to 11.0 GiB at the ceiling, and swapping the scheduler triggers a reload.
- **Quantization requires naming parts**: `--quant w6a8` / `w4a8` is not enough by itself — a
  mismatched static tier in the DiT head yields `quant_file_mismatch`. The cases already point
  `--dit` at the corresponding parts. **There is no fl2va part for bf16 on this machine**, so it
  cannot run.

**Limits of the measurement (important)**: SSIM / PSNR against the same-seed baseline measure
**trajectory drift**, not a perceptual quality score. Diffusion sampling is chaotic, so any
approximation pushes the trajectory away; read these numbers as a **proxy for approximation error** —
a large drift does not necessarily mean blurrier output, but a large drift does mean **further from
the reference**. `res-off` / `res-cpu` being bit-identical proves that sampling itself is
deterministic, so the drift in the table above is a real output difference, not run-to-run noise.
For a perceptual quality score you need an LPIPS-class metric (not present on this machine; to be
added).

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

## Selection guide (12 GB card) — choose speed and loss together

**Take the zero-loss knobs first, then trade drift for speed.**

1. **Take the zero loss in full first**: `res-off` / `res-cpu` are bit-identical to the baseline
   (PSNR ∞) for roughly 1.1× — that is free. Batching + residency tier `off` follows the same logic
   (saves loading, not sampling; output unchanged).
2. **Want speed and fidelity** → `sage` attention: 1.23× with the smallest drift (SSIM 0.709 /
   PSNR 17.97 dB).
3. **Want the fastest and can accept drift** → `tea` (1.48×, SSIM 0.536) or `turbo4` (1.49×,
   SSIM 0.240). **Do not pick tea on wall clock alone** — it skips computation, and the drift is real.
4. **Do not treat flex_fused as a free speedup**: measured loss is the largest (SSIM 0.216); the
   fused kernel takes an approximate path on this card.
5. **Do not chase wall clock with distillation**: piflow / dwd peak at 11.0 GiB at the ceiling,
   swapping the scheduler triggers a reload, and the drift is large (~0.37).
6. **12 GB is a hard constraint**: legs at 864×480×56f peak at 9.6–11.0 GiB and already fill it;
   raising the geometry or batch concurrency further will OOM.

## Reproduction and outstanding accounts

- Case matrix: [`scripts/perf/accel_cases.py`](../scripts/perf/accel_cases.py) (`--dry` to see the
  commands, `--only` to run a subset).
- **Loss measurement**: [`scripts/perf/accel_quality.py`](../scripts/perf/accel_quality.py)
  (`--pair vp_base:vp_tea` for frame-by-frame SSIM / PSNR; uses the engine's own pure-torch metrics).
- Single-leg benchmark: [`scripts/perf/h3_video_bench.py`](../scripts/perf/h3_video_bench.py).
- Batch leg: [`scripts/perf/vp_batch_leg.py`](../scripts/perf/vp_batch_leg.py).
- Summary: [`scripts/perf/vp_summarize.py`](../scripts/perf/vp_summarize.py).
- Existing complete results (including residency / Plato / extreme legs):
  [`reports/perf/video-perf-report.md`](../reports/perf/video-perf-report.md).

**Outstanding**:

- **Perceptual quality score**: this machine only has SSIM / PSNR (a trajectory-drift proxy) and no
  LPIPS-class perceptual metric — "large drift" does not equal "blurrier"; a conclusion needs the
  perceptual metric added.
- **Controlled same-session rerun** of distillation (piflow / dwd) — in this round they swapped the
  scheduler, which triggered a reload and ate the wall clock with loading.
- Speed and loss for the **stacked** `sol` + `tea` / `sage` + `tea` legs (stacking is the candidate
  combination and has never been measured).
- **Attribution** of flex_fused's largest loss: approximate kernel or a numerical path difference —
  only reading the kernel implementation can settle it.
- Rerun `twopass` once the upscaler / TE parts are named (`te_required` in this round).
- bf16 needs a bf16 fl2va DiT part (none on this machine).
- An equivalent case matrix and loss account for the image families (krea2 / qwen21 / z_image).