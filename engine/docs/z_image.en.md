# Z-Image (Lumina-NextDiT) acceptance sheet: DiT-only → image output path

> **English** (this document) · **中文**: [z_image.md](z_image.md)

> **Mirror convention**: this file is the English mirror of [`z_image.md`](z_image.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

Landed in two cuts: the first cut **wires only the DiT** (detection / header reverse-resolution / loading / forward / sampling chain pinned digit-for-digit);
the second cut wires up the **TE (Qwen3-4B template tower) + AE (Flux.1 16 channels)** → the whole path from text in to PNG out actually runs
(`scripts/spike/zimage_t2i.py`, accepted in an opened window); the LoRA injection cut landed in the same batch (§5). Unwired surfaces (img2img/hi_res/inpaint/refiner,
video/audio/TAE) all return explicit `component_not_ready` / `capability_unsupported`, never a silent downgrade.

## 1. Family surface (`src/neolab/families/z_image.py`)

- Registration: `z_image` (`status="preview"`), `media="image"`, visible in manifest / capability_matrix.
- Roles (since M-Z2): `dit` / `te` / `vae` **three required**, `lora` optional (detection visible + injection wired, §5).
  Default pieces = the three verified on this machine: `zimage/z_image_turbo_bf16.safetensors`, `qwen_3_4b.safetensors`,
  `ae.safetensors`; role directories are exclusive to `registry.ROLE_DIRS` (the parts layer does not land asset paths, system gate R6).
- Staged loading: conditioning loads only the TE, sampling loads only the DiT, decoding loads only the AE (`condition_roles` / `sampling_roles` /
  `decode_roles`); `te_unload_after_condition=True` + `release_role_after_condition="te"`
  (unload the tower after encoding, measured `freed_bytes=8,044,936,192` = 7.49 GiB), `unload_dit_before_decode=True` +
  `release_role_before_decode="dit"` (drop the DiT before decoding, then load the AE); `ref_condition_roles=()` (no reference encoding surface).
- Quantization tiers (request vocabulary): `int8 / fp8 / bf16`. `nvfp4 / int4 / mxfp4 / fp16` are explicitly not in the table
  (no evidence on the Z-Image side → `quant_unsupported`; the loader's `keep_nvfp4=False` follows the same convention).
  Request tier not matching the weight code system = `quant_file_mismatch` (naming `int8` but giving a plain bf16 file → explicit reject, no silent tier switch).
- Turbo convention: steps 9, shift 3.0 (`supported_models.py` ZImage.sampling_settings),
  `cfg_min == cfg_max == 1.0` (CFG>1 → `cfg_out_of_range`; negative → `capability_unsupported`),
  sampler `euler`, scheduler `simple`, attn `flex` only.
- `budget_peak_mib=21000`: taken from an opened-window measurement of the output path (bf16 tier 19769 MiB + 1024x1408 upscale margin, §3.5).
  M-Z1's 16000 was the DiT-only convention and is void. This value is now an **advisory reminder baseline** (`budget_advisory`, not a threshold),
  but the "must measure" discipline is unchanged: declaring below the measured peak = distorted reminder + real runtime OOM (`vram_oom`).
- Latent grid: AE grid 16 channels / 8× downsampling / `align=16` (AE/8 × patch 2), patchify is done inside the model.

## 2. DiT geometry (`src/neolab/parts/z_image/dit.py`, transcribed formula-by-formula from this machine's ComfyUI `comfy/ldm/lumina/model.py`)

- Skeleton parameter names key-for-key = weight key names (`layers.7.attention.qkv` / `cap_embedder.1` / `x_pad_token`), zero renaming at load.
- Time: `t = 1 - timesteps` then through `t_embedder(t * 1000)` (`model.py:830/841` + `model_detection.py:585`).
- Joint sequence: `cat([cap, x])`, the exit takes only the image segment and negates it (`return -img`) = velocity field v = x1 - x0.
- adaLN four segments `scale_msa | gate_msa | scale_mlp | gate_mlp`, gates through `tanh`, modulation `x*(1+scale)`;
  in-block adaLN has no SiLU (`z_image_modulation`), `FinalLayer`'s adaLN has SiLU.
- pad token: cap segment and x segment each padded to a multiple of 32, pad positions participate in attention (`cap_mask` pinned to None in the reference).
- RoPE: `pos_ids_x` three axes **not centered**, axis0 = `cap_len+1`; the rotation matrix is the **adjacent-pair** convention (`flux/math.py:33`),
  different from MOSS's cross-half split-half convention — wiring it wrong misaligns the whole layer.
- patchify channel order = `(ph*patch + pw)*C + c` (Lumina puts (ph,pw) in the high part of the channel order),
  not the same grid as Flux2/MOSS's `c*patch² + …`.
- Batch convention (fixed this round): the conditioning segment is repeated per batch up to the latent batch (the reference's CFG dual-batch semantics);
  a batch that is not an integer multiple = explicit `cond_batch_mismatch`, no implicit broadcast between `cap_pe` (batch b) and `cap` (batch 1).

## 3. Real-piece verification (opened window `scripts/harness/gpu_window.py --perf`, 5090D 24G)

How to run (GPU/performance tiers must open a window; gate conventions in `docs/engine_api.md` "GPU VRAM window"):

```bash
python scripts/harness/gpu_window.py --perf --report=reports/gpu_window_zimage.json -- python reports/scratch/zgpu.py
```

832x1216 / 9 steps / shift 3.0 / CFG=1.0 / ctx 896 (measured, `reports/gpu_window_zimage.json`):

| Tier | Load | Resident | Quantized/plain pieces | Sampling mean_step | peak | Digit-for-digit pinned |
|---|---|---|---|---|---|---|
| `int8` (convrot mounted directly) | 6.8–7.5 s | 5.86 GiB | 170 / 283 | 0.347–0.367 s | 6.40 GiB | ✓ |
| `fp8` (mounted directly) | 6.9–7.2 s | 5.73 GiB | 413 / 40 | 0.418 s | 6.27 GiB | ✓ |
| `bf16` (dequantized) | 16–18 s | 11.46 GiB | 0 / 453 | 0.304–0.307 s | 12.07 GiB | ✓ |

Per-operator (same window, token grid = 52x76 → 3952 + pad 16 = 3968, cap 896, joint 4864):

| Tier | layer0 | joint0 | ctx_refiner0 | noise_refiner0 | ffn | attention | full_forward | peak |
|---|---|---|---|---|---|---|---|---|
| `int8` (`QuantizedTensor`) | 9.8–10.3 ms | 14.2–14.4 ms | 1.6–1.8 ms | 7.5–9.5 ms | 2.9–3.6 ms | 7.0–8.3 ms | 326–327 ms | 6.48 GiB |
| `bf16` (`Parameter`) | 11.8–34.0 ms | 14.9–19.7 ms | 2.0 ms | 10.9–11.2 ms | 5.3–10.7 ms | 8.2–8.3 ms | 472–636 ms | 12.14 GiB |

Convention reminder (the source of the discrepancy between two runs): **running without an opened window = untrustworthy numbers**. When the card is
shared with this machine's LLM service (Strata), the bf16 leg measures 52 s/step under contention; only an opened window (`--perf` = full unload)
yields the sub-second step times in the table above.

## 4. Detection and loading ledger (`scripts/spike/zimage_dit_check.py`, `scripts/spike/zimage_dit_load.py`)

- Per piece, the headers of this machine's 8 real files: `unmapped == []`, `shape_bad == []`, layer count 30 + 2/2 refiner,
  `zero_fill` only fills skeleton bias (zero rows in real files), `dropped` ledger records `norm_final.weight` (the piece the reference itself commented out).
- Three loading tiers: `int8` code mounted directly in the quantized domain (forward exit is still `QuantizedTensor`, not dequantized),
  `fp8` mounted directly (including E4M3 stored without scale companion keys), `bf16` dequantized along with the code.
- Request tier not matching the file code system = explicit `quant_file_mismatch` (the family default is a bf16 file,
  requesting `quant=int8` without naming a file will inevitably blow up here).

## 5. LoRA surface (detection = header-only probing; injection = M-Z2 cut 6 landed)

`scripts/spike/zimage_lora_probe.py` measured on this machine (`F:/models/loras/zimage`, 139 files):

- Signature judging yes: **136/139**; the 3 judged no also do not fall into `z_image` by family (`lora_family_unsupported`);
  among those judged yes, `width_mismatch` totals **0**.
- Writing-style distribution: `diffusers` 28454 pairs / `comfy` 1588 / `kohya` 1570 / `lokr` 960;
  prefix `diffusion_model.` 124 files + bare keys 15 files.
- Two target tables (`ZIMAGE_LORA_LAYER_TARGETS` 10 pieces inside layers + `ZIMAGE_LORA_GLOBAL_TARGETS` 6 pieces outside blocks):
  real files often carry an index on the out-of-block tail (`cap_embedder.1` / `final_layer.adaLN_modulation.1`) —
  the numeric segment is folded into `N` and lands in the same table; landing sites are pinned by measured (in, out).
- `.N` folded forms are legal at the signature layer but have no width tier → explicitly into `unmapped` (`lora_target_unresolved`),
  never letting the width reconciliation raise KeyError. LoKr-Kron square pairs (`w1 (a,a)` × `w2 (b,b)`) are recorded as `lora_rank_mismatch`.
- Injection (M-Z2 cut 6, `parts/z_image/lora.py`, same source as MOSS's third cut): `LORA_INJECT_READY=True` →
  `capabilities.lora=True` + both hooks present (family surface `apply_loras` / `release_loras` wired to
  `apply_zimage_loras` / `release_zimage_loras`); a request carrying LoRA is no longer blocked by the gate (the convention detection ≠ injection is unchanged,
  it is just that injection is now really present). Enforcement pieces = `tests/test_z_image_lora_inject.py` (the detection surface is still separately
  enforced by `tests/test_z_image_lora.py`).
  - Segment-order mapping (strict, no guessing): the fused form `attention.qkv` (`3*DIM × DIM`) and the split form
    `attention.to_q/to_k/to_v` (`DIM × DIM`) share a table; the split form is folded by the row order of `ZIMAGE_FUSED_SEGMENTS`
    into the fused key's rows in three segments — `to_q`→segment 0 (`row=[0, DIM]`), `to_k`→segment 1 (`[DIM, DIM]`), `to_v`→segment 2
    (`[2*DIM, DIM]`); `segment_index` comes from the source-side segment table, never guessed from the LoRA's own width.
    The renamed form `attention.to_out.0` → skeleton key `attention.out` (`ZIMAGE_LORA_RENAME`); out-of-block global targets are
    pinned by measured `(in, out)` (`keymap.ZIMAGE_WIDTHS` → `lora.ZIMAGE_LORA_WIDTH`).
  - scale: `scale = (alpha / rank) * strength`; when there is no alpha key, `alpha = rank` → `scale = strength`;
    `strength == 0` skips the whole file (no hook built, no weight changed).
  - bake (writable weights): `ΔW = scale * (B @ A)` written only into the target row slice — bits outside the segment untouched digit-for-digit, other layers untouched digit-for-digit;
    `release_zimage_loras` restores the base digit-for-digit (the three layer paths `layers` / `noise_refiner` / `context_refiner`
    use the same table and the same method; the trunk is unaffected by refiner injection).
  - bypass (quantized base): `QuantizedTensor` is always bypassed, **never baked** — the pre-hook adds
    `x + scale * ((x @ Aᵀ) @ Bᵀ)` onto the output columns of the target segment (same landing site as bake), removing the hook restores it;
    measured: the row's quantized code is untouched digit-for-digit, forward with/without hooks matches the baseline digit-for-digit,
    and the bypass output equals the bake output within fp32 tolerance (`allclose`).
  - Explicit failure codes (no silence, no downgrade): `lora_entry_invalid` (entry not a dict / missing `path` = `lora_not_found`),
    `lora_strength_invalid`, `lora_target_unsupported` (MOSS/Flux foreign keys), `lora_key_unmapped`
    (pure weight files), `lora_rank_mismatch`, `lora_target_unresolved` (`.N` folded form with no width tier),
    `lora_shape_mismatch` (width verification on both the load side and the apply side); skeleton-outer layers only go into `stats["unmapped"]` ledger, not injected.

## 5b. TE surface (Qwen3-4B, `src/neolab/parts/z_image/te.py`, M-Z2 cut 2)

Conditioning conventions (all measured on real files on this machine, not copied from the reference):

- Template = `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`, pad id = `151643`;
  measured `"a red fox"` → `ids[:6]=[151644, 872, 198, 64, 2518, 38835]`, `n=11`.
- Tap = `hidden_states[-2]` (**not** the final norm exit) → context width **2560** = DiT `cap_feat_dim`;
  measured `ctx=(1, 15, 2560)`, `mask_true=15` (pad positions not activated).
- Factory anatomy: 36 layers / hidden 2560 / FFN 9728 / 32 heads / 8 KV heads / head_dim 128 / vocab 151936;
  the signature criteria are all shape tiers — `qwen3vl_4b` (same shape with a vision tower) and the whole Qwen3.5 family are rejected.
- Loading: plain bf16 = 398 keys, strict zero difference (resident **7.492 GiB**); `int8_convrot` = 1133 keys →
  398 mapped, **245 quantized + 153 plain** code mounted directly (resident **4.203 GiB**), 245 `input_scale` entries ledgered as dropped.
- `qwen_3_4b_fp8_mixed` = nvfp4 mix (`float8_e4m3fn` 177 + `nvfp4` 12) → the whole load position `quant_unsupported`
  (no nvfp4 evidence on the Z-Image side, no promise).
- tokenizer directory = in-package tokenizer (`TE_TOKENIZER_DIR`, not counted as a model asset, R6 convention).
- Reproducibility: same prompt matches digit-for-digit; changing prompt `max_abs=164.0` (non-zero); two prompts `(2, 15, 2560)`;
  tower unload measured `freed_bytes=8,044,936,192`, `resident_after=0`.
- **Unproven**: digit-for-digit parity with Comfy's custom TE tower (the `te()` tower in `z_image.py`) — this implementation goes through transformers
  `Qwen3Model`, recorded on the blocker list, not claiming digit-for-digit equivalence.

## 5c. AE surface (Flux.1 AE, `src/neolab/parts/z_image/vae.py`, M-Z2 cut 1)

- Anatomy: `ch=128`, `ch_mult=(1,2,4,4)`, `block_out=(128,256,512,512)`, `layers_per_block=2`,
  `mid.attn_1`, `double_z=True`, `latent_channels=16`, `spatial_down=8`; 244 keys strict bidirectional zero difference,
  resident **0.312 GiB** (`file_bytes=335,306,212`).
- latent normalization constants (`latent_formats.Flux`): `process_in = (z - 0.1159) * 0.3611`,
  `process_out = z / 0.3611 + 0.1159`; encoding takes the **posterior mean** (no sampling).
- Decode skeleton built by hand (the piece is ldm spelling, not diffusers `Decoder` compatible form); `map_ae_key` recognizes only one name axis,
  the `encoder.*` / `decoder.*` two spellings share the same criteria.
- Measured: 64x64 synthetic image roundtrip `mse=0.00206` (`absmax=4.92` latent), encode/decode each reproduce digit-for-digit;
  `randn` latent → `(1,3,128,96)` finite (min −1.466 / max 1.397);
  the family grid `832x1216 → (104,152)` aligns exactly with the AE's `latent_shape=(1,16,104,152)` (3952 tokens).

## 5d. Image output path measured (M-Z2 cut 4, `scripts/spike/zimage_t2i.py`, **must open a window**)

How to run:

```bash
python scripts/harness/gpu_window.py --perf --report=reports/gpu_window_zimage_t2i_int8.json -- \
  python scripts/spike/zimage_t2i.py --quant int8 --size 832x1216 --steps 9
```

Four-file criteria (same prompt+seed / rerun / change seed / change prompt), 832x1216 / 9 steps / CFG=1.0 (5090D 24G):

| Tier | Steady-state step time | First dispatch (incl. loading) | peak (TE+DiT+AE all resident) | PNG pixel mean/std | Digit-for-digit reproduction | Δseed / Δprompt |
|---|---|---|---|---|---|---|
| `int8` (`z_image_turbo_int8_convrot`) | 13.1–13.7 s | 20.1–20.7 s | **13969 MiB** | 0.321 / 0.133 | ✓ | 28.26 / 65.22 |
| `bf16` (`z_image_turbo_bf16`) | 17.6–18.9 s | 29.9–33.4 s | **19769 MiB** | 0.323 / 0.132 | ✓ | 28.25 / 63.31 |

> Step time fluctuates with the window interval (bf16 measured twice at 17.6–17.8 s and 18.7–18.9 s), **peak is stable digit-for-digit** (19769 / 13969 MiB
> reproduced consistently twice) — timing is not the criterion; peak and digit-for-digit reproduction are.

- All four dispatches `succeeded`, PNG sizes correct (832x1216), pixels non-degenerate (std ≫ 0.05, no NaN);
  same seed same prompt → **PNG bytes identical digit-for-digit** (`png_bytes_bitwise_same_seed_prompt=true`);
  changing seed / changing prompt gives a mean absolute image difference of 28+/63+ (evidence the conditioning really enters the DiT, not a pure noise image).
- **Semantic landing gate** (`whale_blue_dominant`, enforced by the script): after changing the prompt to "a blue whale swimming in deep
  water", the dominant color must follow the semantics — int8 tier RGB mean `71.8 / 118.9 / 159.5` (blue channel 87.7 above red),
  while "a red fox sitting on a bench at dusk" gives `83.9 / 75.9 / 85.9` (warm dark, no blue dominance), vertical gradient
  0.0098 vs 0.0406, std 0.133 vs 0.252: the text really determines the image content, not merely swaps a noise seed.
- Window convention: `mode=unload --perf`, restore `ok=True` (`free=22839 MiB` after 61–74 s, gate=ok),
  reports `reports/gpu_window_zimage_t2i_{int8,bf16,quick}.json`.
- `peak` being one tier above the DiT-only numbers in §3 (6.40 / 12.07 GiB) is **expected**: this path also needs
  TE (7.49 GiB bf16 / 4.20 GiB int8) and AE (0.31 GiB) in the same session; the family budget is declared by this measured path.

## 5e. Performance benchmarking policy and measurement toolchain

Benchmarking conventions (plan red line): **measure first, then change, measure again after the change**; the report must first state clearly
what the ComfyUI baseline itself has enabled (mmap / fast-disk / comfy-compiler / VAE tile / attention backend), otherwise a "policy gap"
will be read as an "operator gap". Digit-for-digit parity of the DiT math / sampling chain was long pinned (§5b/§5c + `reports/zimage_dit_profile_*.json`);
the gap's attribution lies in the **loading and residency policy**, not in the operators.

Factory policy changes (none of the three enter the numeric path; red line: with them off/downgraded, trajectories and artifacts are unchanged digit-for-digit):

1. **First-step double-forward self-check off by default**: `ImageRequest.check_determinism` / `VideoRequest.check_determinism`
   default changed from `True` to `False`. The previous default-on = every image dispatch runs an extra first-step DiT forward for the self-check.
   Scripts/tests that want self-proof pass `True` explicitly (enforcement: `tests/test_engine_api_schema.py::test_determinism_check_is_off_by_default`,
   `tests/test_sampler_stats.py::test_determinism_off_keeps_trajectory_identical`).
2. **Conditioning tower residency (Z-Image factory `te_residency="cpu"`)**: previously `condition()` did its own `te_release` + set None
   = every dispatch re-read 4.2 GiB (int8) / 7.5 GiB (bf16) of TE. Now the family does not unload the tower; the stage machine places it
   per `FamilySpec.te_residency`, and sessions auto-downgrade by margin (`vram`→`cpu`→`off`).
   CPU residency = pinned landing on CPU (`quant/mount.py:module_to_cpu`, quantized pieces landing on CPU verified by probe),
   promoted back onto the card before reuse via `promote_roles` (pinned + non_blocking). Landing tier, load counts, promote counts all go into
   metrics (`te_residency` / `load_counts` / `promote_counts`).
3. **Pool policy**: `release_role` no longer calls `empty_cache()` (CUDA segments reused within one dispatch); the end of a dispatch
   returns everything uniformly via `session.settle()` (in the image/video entry `finally`, reached on failure and cancellation too).

Measurement toolchain (all through the engine's real path; scripts do not build a second timer):

```bash
# Per-stage wall clock + load/residency ledger (must open a window; performance numbers need a clean card)
# Residency A/B must use `--no-unload-between`: once the session unloads, every round is a cold session and residency has nothing to pay off
python scripts/harness/gpu_window.py --perf -- python scripts/perf/zimage_stage_bench.py \
  --quant=int8 --dit=zimage/z_image_turbo_int8_convrot.safetensors \
  --residency=off,cpu --determinism=off --sizes=832x1216 --steps=9 --rounds=4 --no-unload-between
python scripts/harness/gpu_window.py --perf -- python scripts/perf/zimage_stage_bench.py \
  --quant=bf16,fp8 --sizes=832x1216,1024x1408 --rounds=2

# ComfyUI side baseline (comparison leg, HTTP /prompt + /history + /view to pull artifacts and compute sha256)
python scripts/perf/comfyui_baseline.py --rounds=3 --sizes=832x1216 --dtype=default
```

The stage wall clock comes from timestamp deltas of the session snapshot (`metrics.stage_seconds`: `dit_load / condition_load /
condition / sampling / decode_load / decode`, plus `stepN` ticks every 5 steps during sampling in the same table).
**In a warm session this axis zeroes per dispatch** (`session.start_job()`; measured that cross-dispatch accumulation would record `dit_load`
as a fake 300 s); the load / promote / residency ledgers are **not** zeroed — cross-dispatch reuse is the evidence that the policy pays off.
The baseline and attribution table are written in `reports/perf/zimage_vs_comfyui.md`.

### 5f. First round of measurements (2026-12-03, opened window `--perf`, 5090D 24G)

Source: `reports/perf/zimage_stage_bench_20261203-162332.json` (residency A/B) and
`-162530.json` (self-check toggle A/B); convention int8 / 832x1216 / 9 steps / `--no-unload-between`.

| residency | Warm-round wall clock (mean of rounds 2-4) | `load_counts.te` | `promote_counts.te` | `te_residency` / `te_pinned` | peak |
| --- | --- | --- | --- | --- | --- |
| off (old policy) | 14.61 s | 2→3→4 (re-read each dispatch) | – | off / False | 13969 MiB |
| cpu (new factory policy) | **9.77 s (-33%)** | **1→1→1** | **1→2→3** | cpu / True | **13969 MiB (same)** |

Red line (artifacts digit-for-digit): PNG sha256 for seeds 42/43/44 across `residency=off/cpu` × `check_determinism=False/True`
are all identical digit-for-digit (`c8aead6e…5401` / `90ce937c…5d32` / `075b3782…1140`), and the `check_determinism=True`
legs have `first_step_bitwise=True`. **The policy change did not move the numbers; this is now measured, not derived.**

Two measured byproducts (targets for the next cut, see report §5.4 / §6):

- **DiT re-read every dispatch**: Z-Image declares `release_role_before_decode="dit"`; in a warm session
  `load_counts.dit` = 1→2→3→4 — the largest single block inside the 9.77 s/dispatch is this (batch 3's top target).
- **host RAM once contaminated the measurements (old criterion overturned)**: an older version wrote "`strata` still occupies 54 GB of host
  after `/unload`", which was a **misreading** — the probe `reports/perf/_unload_ram_probe.py` measured that `/unload` returns available
  physical memory 5.85 → **78.01 GB** within 7.2 s (the child process PID even changed); the old reading was taken after "it reloaded itself"
  (reload starting around 10 s, 72.79 GB WS + 19 GB VRAM consumed by 50 s). So the 829 s bf16 `dit_load` was an
  **automatic reload colliding into the window**, not "unload not returning memory". In the clean state (Strata off), bf16 `dit_load`
  returns to **8.8-12.4 s**, so the bf16 numbers are readable again (§5g).

### 5g. Clean-state re-measurement + ComfyUI comparison leg (2026-12-03 evening, Strata closed, ComfyUI 8188 idle)

Source: `reports/perf/zimage_stage_bench_20261203-185341.json` (int8 main table),
`zimage_stage_bench_20261203-190550.json` (bf16), `comfyui_baseline_20261203-190028.json` (int8 piece),
`comfyui_baseline_20261203-190404.json` (bf16 piece, `/free` cold leg + 2 warm legs).
Convention: 832x1216 / 9 steps / CFG=1.0 / shift=3.0 / euler+simple / same piece same seed / `--no-unload-between`.

| Side | Code system | Cold/warm | Whole-dispatch wall clock | Operator segment | Load segment | peak |
| --- | --- | --- | --- | --- | --- | --- |
| Engine | int8 | cold | 19.33 s | – | – | 13806 MiB |
| Engine | int8 | warm | **10.96 / 11.01 s** | 2.68 s | **6.05 s (DiT re-read)** | 13969 MiB |
| Engine | bf16 | warm | **20.41 / 22.75 s** | 4.20 s | **8.81-11.20 s** | 19771 MiB |
| ComfyUI | int8 piece | warm | 2.03-2.07 s | 1.63-1.73 s (exec, excludes TE encoding) | 0 | ≈13.7 GiB |
| ComfyUI | bf16 piece | cold (after `/free`) | 7.06 s (exec 6.93 s) | – | – | ≈15.5 GiB |
| ComfyUI | bf16 piece | warm | 3.03-3.05 s | 2.73-2.77 s | 0 | same as above |

**Attribution conclusion**: end-to-end gap 5.4× (int8) / 6.7× (bf16), but stripping the load segment leaves the operator segment differing by only
**1.6× / 1.2-1.3×** — the bulk of the gap is the "DiT re-read every dispatch" policy (55% / 43-49% of the whole dispatch); batch 3 takes this block first.
The wall-clock price of the self-check toggle is now readable too: `step0 +0.27 s`, `mean_step +0.02 s/step`, **whole dispatch ≈+0.3 s (3%)**.

Three ComfyUI-side conventions (written down, so we do not step on them again): readiness criterion uses `/object_info`'s
`UNETLoader.unet_name` (129 entries, including `zimage\…`) rather than `/view`; `KSampler` requires
`positive`/`negative`; the latent space must be `EmptySD3LatentImage` (16 channels/8). Timestamps read
from `status.messages`' `execution_start/execution_success` (milliseconds); artifacts are in `outputs.<node>.images`.
Also, ComfyUI's warm numbers **exclude TE encoding** (the same prompt hits `execution_cached`), while the engine re-encodes every dispatch
(int8 0.31 s / bf16 0.70 s) — this cell must not be read as "ComfyUI getting it free".

Enforcement and gates: `tests/test_engine_residency.py` (including the new
`test_start_job_zeroes_the_stage_clock_and_keeps_the_ledgers`) + the engine fast-lane subset `pytest_exit=0`,
`ruff` all green on files changed/added this round. The ComfyUI side was run through this round (see §5g): the service is started daily by the user,
argv from `/system_stats` enters the table verbatim (**no comfy-compiler / fast-disk / mmap**),
and the blockers on the image-output leg were three **workflow convention** items (KSampler key names / 16-channel latent space / timestamp location), each fixed.

### 5h. Batch 3: DiT residency + pinned host buffer reuse (2026-12-03 evening, clean-state measurement)

The previous section (§5g) attributed the gap to the "DiT re-read from disk every dispatch" policy (int8 6.05 s / bf16 8.86-9.44 s, 55% / 43-49%
of the whole dispatch). Batch 3 changes that policy:

- **Policy-ization**: `FamilySpec.dit_residency` (+ request bit `dit_residency`, vocabulary the same set as `te_residency`).
  When `unload_dit_before_decode` is on, that role no longer has only the "unload on the spot" path, but can be kept on the card per landing tier /
  landed resident on CPU / unloaded; the landing tier goes into `metrics.dit_residency`, symmetric with the conditioning tower's ledger.
- **Pinned host buffer resident reuse** (`quant/mount.py: HOST_SHADOW_ATTR`): landing on CPU no longer
  `to("cpu").pin_memory()` with reallocation + re-page-locking each time, but overwrites a resident pinned buffer in place;
  `release_role` returns it (`host_shadow_dropped_bytes`) only when the role is truly unloaded.
- **Fixed a real bug along the way**: `keep_role`'s downgrade criterion compared MiB and bytes directly (`room < resident`),
  so the `vram` tier **never downgraded** — which means it never took effect. After the fix, the margin ledger
  (`residency_room_mib` / `residency_need_mib`) also lands in `session.info`.
  Regression: `tests/test_engine_residency.py::test_vram_residency_keeps_the_role_when_there_is_room`.

Factory tier: `dit_residency="vram"` **by default + auto-downgrade chain** (both int8/bf16 really stay on the card; the gate only applies
to "needing to promote back from CPU"; staying on the card itself allocates nothing).

| Code system | Leg | Warm-round wall clock | `dit_load` | `decode_load` | `loads.dit` | `promotes.dit` | peak | sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| int8 | baseline (`dit_residency=off`, same session) | 8.75 / 8.79 s | 5.12 / 5.14 s | 0.14 s | 1→2→3 (re-read each dispatch) | – | 13969 MiB | unchanged |
| int8 | **factory (vram)** | **3.42 / 3.49 s** | **0.000 s** | **0.000 s** | **1→1→1** | – | **13981 MiB (+12)** | unchanged |
| bf16 | baseline (off) | 15.35 / 15.20 s | 8.97 / 8.86 s | 0.13 s | 1→2→3 | – | 19771 MiB | unchanged |
| bf16 | **factory (vram, really stays on card)** | **4.65 / 4.67 s** | **0.000 s** | 0.17-0.19 s (pool clear) | **1→1→1** | – (no longer moved) | 19779 MiB (+8) | unchanged |

Reading:

- **int8 −61%** (8.75 → 3.42 s, paired within the same session; −69% against §5g's 10.96 s): this 6.3 GB is still affordable during decoding,
  so the DiT simply does not leave the card; both `dit_load` and `decode_load` are **0.000 s**.
- **bf16 −69%** (15.2 → 4.65 s): the 11.5 GB also **really stays on the card** (`den=vram`, `dit_load` 0.000) —
  the cost is only the 0.17 s pool clear before decoding, still 40× cheaper than an 8.9 s disk re-read.
  The two intermediate cuts (pool clear + stay-on-card criterion) are at the end of this section.
- **Pinned reuse shows up in the numbers**: bf16's first landing on CPU (12.3 GB needing page-locking) has `decode_load` = **4.64-7.53 s**,
  from the second round on the same buffer is overwritten in place = **0.58 s** (8-13× apart).
- Peak did not change in either tier (+12 MiB int8 / flat bf16), and all four int8 sha256 and the three bf16 sha256 are digit-for-digit
  identical to §5g — **the policy change did not move the numbers** red line still holds.

**Two "phantom debts" dug up during attribution (both fixed)**:

1. **bf16's "5-second cliff" was fragmentation of our own cache pool**: `image_stats` measured 4.8-5.7 s of synchronous waiting;
   `reports/perf/_decode_probe.py` with three conventions (raw / sync / free) proved — within the same dispatch, calling `empty_cache()`
   before decoding makes `decode` take only **0.139 s** (Windows has no `expandable_segments`;
   the pool at a 19.8/24 GB peak cannot satisfy decoding's new shapes → slow path of `cudaFree`+`cudaMalloc`).
   Fixed: `session.trim_pool()` gates the pool clear before decoding at **pool occupancy ≥75%** (not triggered for int8, triggered for bf16).
2. **"Staying on the card" was judged as "needing to promote back from CPU"**: `keep_role(vram)`'s margin gate was applied to roles
   **already on the card**, so bf16 wasted 1.22 s per dispatch moving it (promote 0.43 + land on CPU / clear pool 0.79). Fixed:
   `mount.module_on_device()` first checks whether the whole module is on the card (also fixing the `cuda` vs `cuda:0` criterion trap);
   on the card = zero allocation actions, no gating; margin is only discussed when tensors really have to move.
   Regression: `test_vram_residency_does_not_gate_an_already_resident_role`.

Both cuts combined: bf16 **7.16 → 5.69 (pool clear) → 4.65 s (stay-on-card criterion)**; int8 stayed at **3.49 s**
(pool clear does not trigger for it; staying on the card already took effect). The same attribution also measured a **fixed +0.44 s on the first step of every dispatch** (present in both int8/bf16,
not only in a cold session) → batch 4's first cut.


### 5i. DiT hot sub-kernel cut (2026-12-04, `scripts/perf/zimage_kernel_probe.py` → `src/neolab/parts/z_image/dit.py`)

Convention: all three hot sub-kernels are ported in the **factory state of this machine's reference** (reference = `F:\comfy\Comfyui-WF-2026.8.8\ComfyUI`),
swapping the implementation only, not the numeric semantics; A/B toggle = environment variable `NEOLAB_ZIMAGE_HOT_PATH=0` (one key back to the formula-by-formula replica);
which path the current machine takes is self-proved by `model.info()["hot_path"]`. Clean-window rerun:

```powershell
python scripts/harness/gpu_window.py --perf --hold-down --dirty-above-mib=20000 -- python scripts/perf/zimage_kernel_probe.py
```

(The dirty-window threshold must be set against this leg's budget: int8 really loads 6.5 GB + activations already occupy the 17 GB class, so the default threshold would misjudge our own footprint as a dirty window.)

| Leg (real geometry 832×1216 → 3952→3968 tokens, joint 4864, 30+2+2 layers) | Before | After (factory convention) | Factor | Digit-for-digit / deviation |
| --- | --- | --- | --- | --- |
| SDPA single layer (1,4864,30,128) bf16 | direct call 0.299 ms (torch factory lands on mem-efficient) | reference priority 0.228 ms (another clean window 0.171 ms) | 1.3–1.75× | maxabs 0.0039 / meanabs 6e-8 |
| qk_norm + RoPE per layer | formula replica 1.174 ms (another window 0.641 ms) | `ck.rms_rope` fused kernel 0.157 ms | 4.0–7.5× | maxabs 0.0156 / meanabs 2e-8 (bf16 1 ulp) |
| Preprocessing RMSNorm (per layer ×4) | fp32 roundtrip 0.0317 ms | model dtype `F.rms_norm` 0.0296 ms | 1.07× | **digit-for-digit same (maxabs 0.0)** |
| Full attention block shape (×34 layers) | 4.689 ms/layer | 2.165 ms/layer (priority + fusion + dropping contiguous) | 2.17× | maxabs 4.0 / meanabs 0.0037 |
| DiT single step (int8 real load) | 226.2 ms | **148.2 ms** | **1.53×** | denoise top-100 overlap 93 |
| 9-step full chain (euler, simple_sigmas(9,3.0)) | 0.2264 s/step | **0.1491 s/step** | **1.52×** | chain-end top-100 overlap 60; x0_absmean identical at 1.304688 in both conventions |

Two clean windows (14:24 and 14:27, two JSONs from the same script) show **stable ratios**: single step 1.53–1.54×, full chain 1.51–1.52×,
attention block 2.16–2.17×; individual legs' milliseconds drift within the window by ~1.3× (Windows scheduling + cuDNN graph-build warmup order).

Reading:

- **Convention = the reference's priority queue, not "pinning cuDNN"**: the reference uses
  `sdpa_kernel([FLASH, CUDNN, EFFICIENT, MATH], set_priority=True)` in `comfy/ops.py:83-105` + a direct-call bypass for small inputs (`nelement < 1024*128`);
  torch's factory priority does not include cuDNN and this machine's torch has no FLASH → the direct call only lands on mem-efficient.
  Single-leg numbers need caution: an explicit `sdpa_kernel([CUDNN])` leg gave **2.51 ms** and **0.23 ms** across two windows —
  the cuDNN first-call graph build lands on whichever leg uses it first, so single-leg milliseconds carry warmup-order noise,
  and factors are trustworthy only from the full-network leg and the full-chain leg.
- **The fused kernel's gain and its deviation are of the same order**: `ck.rms_rope` is the very kernel the reference uses; deviation = bf16 1-ulp class.
  Gate = CUDA + bf16/fp16 + `head_dim % 4 == 0` + q/k same head count + fp32 freqs; anything else falls back to the formula replica
  (GQA / fp32 / CPU / no `comfy_kitchen` never change the numbers).
- **The overlap pattern is expected**: single-step denoise top-100 = 93, 9-step chain end = 60 — the natural amplification of a 1-ulp deviation
  over a 9-step × 34-layer noise chain; absolute magnitude (`x0_absmean`) is exactly the same as before; the same-image criterion still defers to the PNG/SSIM
  surface of §5d (ledgered for re-measurement, see below).
- **Determinism self-proof**: same seed and noise, running the factory convention twice matches digit-for-digit (probe `chain9.hot_on_repeat_bitwise=true`).
- **Head-to-head against the reference's factory wrapper = a reference-side script**: calling `comfy.ops.attention` directly needs the whole comfy family
  (`comfy.model_management` → `comfy_aimdo`, absent from the engine interpreter), and the zero-comfy red line
  (`tests/test_no_comfy_import.py`) forbids `src/`+`scripts/` from importing comfy — so the reference leg was moved to
  `tools/reference/zimage_ref_attention.py`, run with the bundled package's python (same seed, same shapes),
  and the engine probe's `reference_sdpa` leg only reads its JSON output; if the output is missing it records "reference leg not run" + the rerun command.
  Cross-interpreter comparisons compare magnitudes only, not digit-for-digit (torch/cudnn versions differ on the two sides).
- **Reference-side measurement (bundled python 2026-12-04, `(1,30,4864,128)` bf16, clean window)**:
  the reference's factory wrapper `comfy.ops.scaled_dot_product_attention` = **1.635 ms/layer**;
  the priority queue the engine adopts in the same interpreter = **1.644 ms/layer, digit-for-digit same (`bitwise_same_ref=true`, maxabs 0.0)**;
  the engine's pre-change direct-call convention = 4.071 ms/layer (against the reference maxabs 6.1e-05 / meanabs 6.2e-07).
  Reference environment torch 2.10.0+cu130 / cuDNN 91200, engine environment torch 2.13.0+cu132 / cuDNN 92000
  — absolute milliseconds are only comparable within each environment; the direction agrees (reference side 2.5×, engine side 1.75×).
  Output = `reports/perf/zimage_ref_attention.json`.
- First-round numbers came from a window misjudged by our own footprint (`reports/perf/zimage_kernel_probe_dirtywindow_20261204.json`,
  1.53×); the official numbers come from a `--hold-down` clean window (`reports/perf/zimage_kernel_probe.json`, 1.53–1.54×);
  the pre-change baseline probe is archived at `reports/perf/zimage_kernel_probe_prefire_20261204.json`.
- Ledger = `reports/zimage_dit_parity.json` (digit-for-digit / deviation / factor / window convention / rerun command, including the reference-side JSON summary),
  generated by `python scripts/perf/_zimage_parity_ledger.py` (refreshed from the current values of the two JSONs above, idempotent).
- Regression net: `tests/test_z_image_dit.py` default legs (state self-proof / toggle takes effect / RMSNorm digit-for-digit / small-input bypass digit-for-digit /
  fused gate never taken on CPU) + `-m gpu` legs (fused verification against the card digit-for-digit, real geometry 200 tokens, gate maxabs ≤ 0.06);
  `tests/test_engine_families_z_image.py` all green (default legs + `-m gpu` legs 4 passed).

Ledger entries:

- Re-measure the §5d image output path under the hot path: step time drops with it, PNG sha256 will change → re-record the same-image-rate SSIM surface.
- **Multi-seed stability of the chain-end top-100 = 60/100 not re-measured**: with Strata resident, host steady-state footprint is 80.6 GB,
  the probe RAM gate (free ≥20 GB) is necessarily NO-GO (two rc=2 runs kept as evidence). Run it in a free window before/after Strata loads;
  command = `python scripts/harness/gpu_window.py --perf --hold-down --dirty-above-mib=20000 --
  python scripts/perf/zimage_kernel_probe.py --seed=12 --out reports/perf/zimage_kernel_probe_seed12.json`.
- The reference-interpreter side's `tools/reference/zimage_ref_attention.py` output (`reports/perf/zimage_ref_attention.json`)
  has entered the probe's head-to-head leg; every hot-path change must rerun it once with the bundled package's python before talking about "head-to-head".


## 6. Sampling chain conventions (prove what can be proven, ledger what cannot)


- Family sigma table = `engine/sampler.simple_sigmas(steps, shift)`:
  `simple_sigmas(9, 3.0) = [1.000, 0.960, 0.913, 0.857, 0.790, 0.706, 0.601, 0.463, 0.275, 0.000]`.
- **Digit-for-digit parity of the sigma table is proven** (M-Z2 cut 5): reference = `ModelSamplingDiscreteFlow.set_parameters(shift=3.0, multiplier=1.0, timesteps=1000)`
  at `comfy/model_sampling.py:298-302`, table = `time_snr_shift(shift, arange(1,1001)/1000 * multiplier)`
  (`time_snr_shift(alpha,t) = alpha*t/(1+(alpha-1)*t)`, same file :280-282), and `BasicScheduler("simple")` then indexes by `int(x*ss)` and appends 0 at the end.
  The family side does the comparison with an **independent transcription**; `steps ∈ {1,4,9,20,50}` are all equal digit-for-digit across every tier
  (`tests/test_z_image_dit.py::test_sigma_table_bitwise_parity_with_comfy_flow_shift`),
  and pins the boundaries (first entry = `sigma_max`=1.0 after shift, last entry=0, strictly decreasing, shift=1 degenerates to identity sampling).
- `LuminaFlowRMSResSamplingLayer` (token-distance weighting) **does not exist in this machine's reference source** —
  neither `comfy/text_encoders/lumina2.py` (74 lines) nor `comfy_extras/nodes_lumina2.py` (129 lines) has that class;
  with no source to consult ⇒ **no parity claimed**, `sampling_chain_reference_parity` stays on the blocker list (even "net zero" is not written into the conclusion).
- Verified **self-consistency pinning**: same-seed first step matches digit-for-digit (`check_determinism=True`), the 9-step chain is finite,
  batching does not disturb a single item (`tests/test_z_image_dit.py::test_euler_chain_is_bitwise_and_finite`);
  image-level reproduction see §5d (PNG bytes identical digit-for-digit + non-zero Δseed/Δprompt).
- CFG only has the Turbo single branch (`cfg_min == cfg_max == 1.0`): negative prompt / CFG>1 not implemented, explicit failure.

## 7. Acceptance pieces

- Unit tests (Tier A, CPU + read-only headers; real-piece tiers marked `disk`/`gpu`):
  `tests/test_z_image_keymap.py`, `tests/test_z_image_dit.py` (including the §6 sigma parity piece),
  `tests/test_z_image_te.py`, `tests/test_z_image_vae.py`, `tests/test_z_image_lora.py` (detection surface),
  `tests/test_z_image_lora_inject.py` (injection surface: segment order / bake landing site / bypass / quantized base / failure surface +
  disk pieces with the real skeleton and a real-file LoRA),
  `tests/test_engine_families_z_image.py`; family sets and family-judging snapshots are synchronized in
  `tests/test_engine_families.py` / `tests/test_engine_api_schema.py` /
  `tests/test_registry_lora_family.py` / `tests/test_registry_component_family.py`
  (`qwen_3_4b` → `z_image`, Flux.1 AE → `z_image`/kind=`image`).
- Smoke/probes: `reports/scratch/zsmoke2.py` (registration surface + gates), `reports/scratch/zsmoke3.py`
  and `reports/scratch/zgpu.py` (family-level loading / forward / 9-step sampling, **run in an opened window**),
  `scripts/spike/zimage_dit_check.py`, `scripts/spike/zimage_dit_load.py <int8|fp8|bf16>`,
  `scripts/spike/zimage_dit_profile.py <int8|bf16>` (**run in an opened window**), `scripts/spike/zimage_lora_probe.py`.
- M-Z2 additions (real-piece criterion scripts, `ALL_OK=True` required to pass):
  `scripts/spike/zimage_ae_check.py` (AE signature / key mapping / roundtrip / grid alignment),
  `scripts/spike/zimage_te_check.py` (TE signature / template / three loading tiers / nvfp4 reject / conditioning reproduction / tower unload),
  `scripts/spike/zimage_t2i.py` (four-dispatch image criteria, **run in an opened window**, see §5d).

## 8. Blocker list (current state after M-Z2, code side = `NOT_READY_BLOCKERS`)

Wired: TE/AE wiring (`te_qwen3_not_wired` / `ae_flux1_not_wired` cleared) — the image output path is usable (§5d);
the LoRA injection cut (`lora_injection_not_wired` cleared: both hooks present, `capabilities.lora=True`, see §5).

Still ledgered:

- `sampling_chain_reference_parity`: digit-for-digit parity of the sigma table **is proven** (§6); what is unproven is the reference-side
  token-distance-weighted sampling layer (this machine's reference source has no such class, no source to consult).
- `te_reference_parity_unproven`: this implementation goes through transformers `Qwen3Model` + `hidden_states[-2]`;
  **digit-for-digit** equivalence with Comfy's custom TE tower is unproven (shape/width/template are pinned digit-for-digit, see §5b).
- `img2img_refiner_hires_inpaint`: `preprocess_refs` / img2img / hi_res / inpaint / refiner not implemented.
- `video_audio_tae`: video / audio / TAE are out of scope for this family.

Capability bit status: `t2i=True` (the only truly working surface), `negative_cfg=False`, `img2img=False`, `lora=True` (the injection cut landed).
The gate codes for unwired surfaces are explicitly rejected per surface in `validate_request` (`refiner_faces` series = `capability_unsupported`).