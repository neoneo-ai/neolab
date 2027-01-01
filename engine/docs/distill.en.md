# Distillation adapter and VDN-H3

> **English** (this document) · **中文**: [distill.md](distill.md)

> **Mirror convention**: this file is the English mirror of [`distill.md`](distill.md)
> (Chinese, the source of truth). When the Chinese document changes, update this mirror in the
> same commit.

> Secondary document split out of [`engine_api.en.md`](engine_api.en.md): `engine_api.md` keeps only the HTTP / CLI contract itself.
> This document is the Chinese source of truth; the English mirror lives in the same directory as `<name>.en.md`.

## Distillation adapter (pi-H3, `pi_flow` scheduling)

The MiniMaxH3 family's few-step distillation adapter (pi-Flow v2, `Lakonik/pi-H3` 1.5, two tiers: non-DWD and DWD pixel
refinement) — an injection surface separate from LoRA: adapter = rank-64 LoRA (forward bypass) + whole-weight overrides
(AdaLN/output head). The request surface is the **role** `adapter` (`models.adapter` / `--model adapter=<name>`),
not a `lora` entry table.

- **Pairing discipline (enforced before loading; all explicit rejects, no silent downgrade)**:
  - The `pi_flow` scheduler holds only when an adapter is present (the few-step sigma table has no basis for the base model);
    with an adapter: `scheduler=pi_flow`, `steps ∈ {2, 4}`, `shift` must be the factory tier (12) —
    the adapter was distilled on this grid; changing the grid = out of convention;
  - The base must be the **pruned tier** (header fact: `adaln_t_table` lookup table + AdaLN input dim == table rank;
    one tier on this machine, `minimax_h3_fl2va_pruned_int8_convrot.safetensors`) — a standard skeleton =
    `adapter_base_not_pruned`;
  - The ref2va variant and full-reference inputs (refs) are both rejected — the adapter was trained only on the text/first-frame/last-frame conditioning surface.
- **Sigma table** (`core/sampler.py:pi_flow_sigmas`, bitwise convention = LakonLab `FlowEulerODEScheduler`,
  Apache-2.0): raw `linspace(1.0, 0.5/(n-0.5), n)` → shift(12) → append 0 at the end; the audio table goes through the core's
  existing `time_shift_sigma(12→3)` chain (mathematically identical to shifting the same raw grid separately by 3; golden-value tests enforce it).
- **Loading** (`parts/h3/adapter.py`): two phases (full key-set/shape/format validation first, then mutation; zero residue on failure);
  LoRA goes through the forward bypass (the base GEMM is bitwise unchanged; no alpha key → strength = 1.0, same semantics as peft's `alpha=rank`);
  override dtype follows the target parameter + a restorable state table; the lifecycle follows the same discipline as LoRA
  (`apply_adapters` → sampling → `finally release_adapters`; session reuse: the next shot without an adapter returns to the base).
  Expected key set = 357 keys (300 LoRA + 57 overrides); extra/missing keys = `adapter_keys_mismatch`.
- **Pruned skeleton** (`parts/h3/pruned.py`): the pruned piece swaps submodules in place on the standard skeleton (lookup-table embedder +
  rank-8 AdaLN, no silu), without forking forward; `adaln_t_table` lands as a separate fp32 buffer.
  The pruned tier runs without an adapter too (the skeleton stands alone; the `reuse` acceptance leg enforces this).
- **`metrics.adapter`** = `{file, lora, overrides, scale}`; an empty table when there is no adapter
  (family plugin module `minimaxh3_adapter.py:adapter_stats_empty()`).
- **Fetching**: `neolab download minimax_h3 --role adapter` (dual source ModelScope/HuggingFace
  `Lakonik/pi-H3`, lands at `loras/pi_h3/pi_h3_1_5_{2,4}step_adapter.safetensors`, sha256 pin,
  the source entry's `dest_name` resolves the generic-basename collision in HF subdirectories); license = MiniMax H3 Community
  License (same convention as the H3 weights; local running OK).
- **Capability bit**: `capabilities.distill_adapter` (exposed via manifest); the `adapter` role lives in the family roles table.
- **Inventory identification and relabeling** (`registry.adapter_family`, 2026-12-08): adapter files live in the same directory as LoRA files
  (`loras/`); when `list_models` gets zero hits against the LoRA signatures (ComfyUI / kohya key shapes), it then runs the family-declared
  `adapter_detect` signature (pi-H3 native block-path keys, mutually exclusive with LoRA key shapes); on a hit, the row's `role` is relabeled to
  `adapter` and `engine_family` lands the family id — otherwise the adapter would forever land as "an unrecognized LoRA" and the front end's adapter
  role slot would stay empty. The three exits are the same shape as `lora_family`: zero hits -> `adapter_family_unsupported`,
  multiple hits -> `adapter_family_ambiguous`; the cache key carries the `adapter:` namespace. Relabeled rows additionally carry the
  `adapter_variant` field (`phase1` / `dwd`, judged by the family's `adapter_variant` hook, only positive judgments stick) —
  the Studio D7 pre-acceptance visibility (dwd incompatible with TAE / upscale) consumes this; the enforcement authority remains `validate_request`.
- **Manifest exposes the pairing tiers**: `families[].sampling.steps_by_scheduler` (family `SamplingSpec` declaration,
  H3 = `{"pi_flow": [2, 4], "beta": [8]}`) — the schedulers in the table are the pairing tiers: `pi_flow` = the distillation
  adapter tier, `beta` = the stage-dmd patch tier (see the next section): the front end shows them only when the corresponding role is
  selected, and the step counts collapse into a whitelist; not selected, not shown (the engine explicitly rejects few-step/contract
  scheduling without the role). The enforcement authority remains `validate_request`; this entry is only the manifest projection of the
  same rule (the family constants share one source in both places).
- Not wired: the pi-H3 1.0 variant (same mechanism; in the future it is only a catalog entry) — acceptance evidence in
  `reports/h3/pi_h3.md` (phase 1) and `reports/dwd_accept.json` (phase 2 DWD).

### DWD pixel-refinement tier (pi-H3 1.5 DWD, Phase 2 wired)

- **Artifact shape**: `pi_h3_1_5_{4,2}step_dwd_adapter.safetensors` (456 keys / 3.55 GiB, all F16):
  blocks 0–45 = phase1 shape (LoRA ×6 + adaln weight); blocks 46–49 = 5 keys of whole-weight overrides
  (adaln w/b + whole weights for `attn.to_out.0` / `ff.net.0.proj` / `ff.net.2`, replacing those four blocks' LoRA;
  on the int8 base these three places are QuantizedTensor → explicit bf16 Parameter replacement; the streaming hook's type guard
  recognizes it, otherwise the override would be silently reverted to the base's quantized weights);
  plus `dwd_norm_out.linear.{weight,bias}` ×2 + `dwd_pixel_refiner.*` ×105 = newly created modules. Block classification is
  **derived from the key set** (`classify_dwd_blocks`); the 46/4 boundary is not hardcoded; the key-shape table is built in
  (`expected_dwd_module_shapes`, no dependency on config.json); a mismatch = explicit `adapter_shape_mismatch` reject.
- **Decode branch**: the last step's `norm_out` pre-hook captures the input tuple (the diffusers 0.42.1 :660 positional call verified,
  zero forward changes) → the family-side `dwd_norm_out` converts to features → refiner (the Sol refinement decoder,
  `parts/h3/dwd.py`, formula-by-formula replica of LakonLab Apache-2.0) **moves onto the card only at decode** (stays on CPU during
  sampling) → affine RGB codec → [0,1] frames; skips video VAE / upscale / tae; the audio path is untouched.
  `metrics.decode_meta.dwd` = `{seconds, token_grid, features_shape, pixels_shape, rgb_mean, rgb_std}`.
- **Geometry constraints**: pixels = 16 × Sol grid; frame count ≡ 5 (mod 17) ⇔ latent frames ≡ 2 (mod 5)
  (124 frames → 37 latent frames → 124, `FRAMES_TO_TRIM=3`); decoded pixel geometry ≠ request =
  `dwd_geometry_mismatch`; features/refiner half-missing = `dwd_incomplete` (no silent fallback to VAE decoding).
- **Rejection surface**: D7 — DWD is incompatible with `upscale>0` / `tae`: `validate_request` reads the file header to judge the variant,
  explicit `request_invalid` reject **before loading** (no pointlessly loading tens of GB of weights); ref2va / full-reference rejection same as phase1.
- **The int8_convrot DWD variant is not collected**: ComfyUI key names + refiner quantization, fidelity unverified — out of scope,
  no catalog entry (encountering one = `adapter_unsupported`).
- **Ledger**: `metrics.adapter` = `{file, lora: 138, overrides: 73, scale, dwd: {module_keys: 107,
  capture_hooks: 1}}` (all 456 keys booked = 276 LoRA A/B + 73 overrides + 107 newly created module keys).
- **Fetching**: catalog `minimax_h3/adapter_dwd_{4,2}step` (dual source `Lakonik/pi-H3`; lands
  at `loras/pi_h3/`, sha256 pin — the ModelScope mirror's sha256/size is reconciled per shot against HF).
  License = MiniMax H3 Community License (weights) + LakonLab Apache-2.0 (formula-by-formula code replica).

### DWD pixel-refinement tier (pi-H3 1.5 DWD, Phase 2 wired)

- **Artifact shape**: `pi_h3_1_5_{4,2}step_dwd_adapter.safetensors` (456 keys / 3.55 GiB, all F16):
  blocks 0–45 = phase1 shape (LoRA ×6 + adaln weight); blocks 46–49 = 5 keys of whole-weight overrides
  (adaln w/b + whole weights for `attn.to_out.0` / `ff.net.0.proj` / `ff.net.2`, replacing those four blocks' LoRA;
  on the int8 base these three places are QuantizedTensor → explicit bf16 Parameter replacement; the streaming hook's type guard
  recognizes it, otherwise the override would be silently reverted to the base's quantized weights);
  plus `dwd_norm_out.linear.{weight,bias}` ×2 + `dwd_pixel_refiner.*` ×105 = newly created modules. Block classification is
  **derived from the key set** (`classify_dwd_blocks`); the 46/4 boundary is not hardcoded; the key-shape table is built in
  (`expected_dwd_module_shapes`, no dependency on config.json); a mismatch = explicit `adapter_shape_mismatch` reject.
- **Decode branch**: the last step's `norm_out` pre-hook captures the input tuple (the diffusers 0.42.1 :660 positional call verified,
  zero forward changes) → the family-side `dwd_norm_out` converts to features → refiner (the Sol refinement decoder,
  `parts/h3/dwd.py`, formula-by-formula replica of LakonLab Apache-2.0) **moves onto the card only at decode** (stays on CPU during
  sampling) → affine RGB codec → [0,1] frames; skips video VAE / upscale / tae; the audio path is untouched.
  `metrics.decode_meta.dwd` = `{seconds, token_grid, features_shape, pixels_shape, rgb_mean, rgb_std}`.
- **Geometry constraints**: pixels = 16 × Sol grid; frame count ≡ 5 (mod 17) ⇔ latent frames ≡ 2 (mod 5)
  (124 frames → 37 latent frames → 124, `FRAMES_TO_TRIM=3`); decoded pixel geometry ≠ request =
  `dwd_geometry_mismatch`; features/refiner half-missing = `dwd_incomplete` (no silent fallback to VAE decoding).
- **Rejection surface**: D7 — DWD is incompatible with `upscale>0` / `tae`: `validate_request` reads the file header to judge the variant,
  explicit `request_invalid` reject **before loading** (no pointlessly loading tens of GB of weights); ref2va / full-reference rejection same as phase1.
- **The int8_convrot DWD variant is not collected**: ComfyUI key names + refiner quantization, fidelity unverified — out of scope,
  no catalog entry (encountering one = `adapter_unsupported`).
- **Ledger**: `metrics.adapter` = `{file, lora: 138, overrides: 73, scale, dwd: {module_keys: 107,
  capture_hooks: 1}}` (all 456 keys booked = 276 LoRA A/B + 73 overrides + 107 newly created module keys).
- **Fetching**: catalog `minimax_h3/adapter_dwd_{4,2}step` (dual source `Lakonik/pi-H3`; lands
  at `loras/pi_h3/`, sha256 pin — the ModelScope mirror's sha256/size is reconciled per shot against HF).
  License = MiniMax H3 Community License (weights) + LakonLab Apache-2.0 (formula-by-formula code replica).

## VDN-H3 runtime patch (stage-dmd hybrid attention, `beta` scheduling)

The MiniMaxH3 family's 8-step contract runtime patch (VDN-H3 stage-dmd; ported from the ComfyUI-VDN-H3 plugin,
Apache-2.0 v1.5.2) — windowed attention + linear-branch hybrid blocks, **merge-only** (bypass/activation-space addition
not ported: the stage-dmd tier diverges in measurement). The request surface is the **role** `vdn_stage` (directory role:
`models.vdn_stage` / `--model vdn_stage=<directory name or absolute path>`, under `vdn/` in the model root),
with the same lifecycle discipline as the adapter (`apply_vdn` → sampling → `finally release_vdn`, unloaded in reverse order).

- **Pairing discipline (enforced before loading; all explicit rejects, no silent downgrade; `validate_request` +
  `vdn_pairing_violation`)**:
  - Sampling contract: `sampler=er_sde` + `scheduler=beta` + `steps=8` + factory shift (12) —
    the distillation trajectory is calibrated only on this grid; **bare er_sde/beta (no vdn_stage) = explicit reject outside the acceptance surface**
    (same discipline as pi_flow's "the few-step grid has no basis for the base");
  - Mutually exclusive with the pi-H3 adapter (both touch the adaln/weight path; stacking is not accepted); mutually exclusive with LoRA
    (the turbo adapter replaces rather than stacks community turbo LoRA, plugin README verbatim, v1 strict);
  - The v1 acceptance surface = t2va style: full-reference (refs) / first-last-frame anchors / ref2va variant all rejected (VDN training
    only covers t2va-style layouts; anchor+VDN quality = R4 user visual inspection);
  - Base × artifact pairing is chosen by **skeleton fact** (pruned judgment = lookup-table buffer + adaln input dim == table rank):
    pruned dit → `adapters/turbo_pruned_curve_fl2va` required (the standard turbo's adaln input dim
    2688 does not match pruned rank-8); standard dit → `adapters/turbo` required. Missing artifact = directory-level
    pre-check explicit reject (no pointlessly loading weights); deep pairing (branch 800 keys / adapter key set / shape arbitration) is
    in `load_vdn_stage` (phase one).
- **Sigma table** (`core/sampler.py:beta_sigmas`, bitwise convention = ComfyUI `beta_scheduler`,
  arXiv 2407.12173): `1-linspace(0,1,n,False)` → `rint(beta.ppf(·,0.6,0.6)·999)` →
  deduplicated indices into the same post-shift 1000-step table → append 0 at the end; ppf is a pure implementation (regularized incomplete beta
  continued fraction + bisection, zero scipy); golden tests pin ComfyUI's measured values (8/50-step dual-tier indices bitwise identical,
  table values vs float32 reference difference < 1e-6). The audio table reuses the core `time_shift_sigma(12→3)` chain.
- **Loading** (`parts/h3/vdn.py`, two phases): phase one `load_vdn_stage` (mtime-stamped cache) full validation with zero mutation —
  spec/transform fields, branch key set + shapes vs skeleton arbitration, adapter key set vs
  targets expansion, A(r,in)/B(out,r) shape arbitration; the pruned pairing's `turbo_pruned_curve_fl2va`
  (ComfyUI fused format, no adapter_config, manifest-driven) gets a **bitwise-lossless** reverse conversion
  (qkv block-diagonal three-way split + reconstruction check to catch "silent loss" / fc1 half-swap inverse / refiner re-rooting) + lookup-table
  sha256 anchoring + `diff_b` ≡ bias addition (pruned linear bias=True and forward passthrough → weight-domain
  folding, bias shadow reuses the weight shadow mechanism). Phase two `attach_vdn`: VDN processor × 50 blocks +
  lazy merge hooks — **weights are never persistently mutated** (materialized per block per access: QT dequantize +
  Σ scale·B@A → bf16 shadow; post restores the original references → constructive zero residue, stronger than snapshot restore).
- **Memory ledger (user-machine convention)**: CPU net increase = adapter resident ~1.1GB (BF16 = on-disk dtype,
  GPU promotes to fp32 losslessly during access); the big head (32GB int8 base) is the existing cost of the full fl2va path, unrelated
  to the patch; branch 4GB = mmap page cache (OS-reclaimable). 48–64GB comfortable; **mainstream-machine path =
  pruned pairing (~22GB owned, runnable at the 32GB level)**. The attach-phase RAM margin gate (`ram_insufficient`:
  adapter + 2GB margin; probe failure does not block) turns OOM-kill into an explicit failure.
- **Windowed softmax goes through exact SDPA only** (plugin discipline: quantized/optimized overrides soften the output — released
  models are accepted on exact local attention); full-cover (short clip, window fully covered) = dense fallback (skeleton
  base semantics) + gate still in effect + linear branch not activated (avoids double counting). fast_kernels / flex backends
  not ported (DMD 8-step tier diverges in measurement; plugin default off, ablation only) — vendor dead code never enabled,
  documented at `engine/vendor/comfyui_vdn_h3/VENDOR.md`.
- **Fetching**: catalog `minimax_h3/vdn_stage` (HF `OpenVDN/vdn-minimax-h3` single source, official 8 pieces
  sha256-pinned — large files against the LFS oid, small files reconciled per fetch; gap criterion = branch main file 3.99GB).
  `adapters/turbo_pruned_curve_fl2va` = the pruned-pairing converted piece (**not in the official repo**; provenance in its
  manifest; reverse bitwise-lossless + table anchoring already demonstrated). Fetch = `huggingface-cli download
  OpenVDN/vdn-minimax-h3 --include stage-dmd-step-250/*`. License = Apache-2.0 (vendor subset of plugin code);
  weights per the official repo's convention.
- **Capability bit and ledger**: `capabilities.vdn` (exposed via manifest); the `vdn_stage` role lives in the family roles table;
  `metrics.vdn_stage` = `{stage, branch_blocks, adapters, merge_targets,
  adapter_resident_bytes, pruned, bias_deltas, processors}`, empty table when there is no vdn_stage
  (family plugin module `minimaxh3_vdn.py:vdn_stats_empty()`).
- Not wired: the 50-step default-only (stage-b) route, ref2va/anchor quality acceptance, int8 branch variant
  (plugin A/B output identical) = R4. Survey and evidence chain = `reports/vdn-plugin/r0-survey.md`;
  R3 GPU acceptance (smoke / parity / full geometry) **has run**: overall=true, 4 legs
  baseline/parity/full/standard+turbo, peak 7.2–14.5 GiB (archived in `reports/index.md`;
  evidence `gpu_accept_vdn.json` not committed to the repo; the acceptance scripts are in the packaging machine's temp; re-running to
  backfill the archive is a post-release todo).