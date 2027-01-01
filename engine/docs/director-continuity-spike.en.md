# Director continuity spike (E1 anchor primitives)

> **English** (this document) · **中文**: [director-continuity-spike.md](director-continuity-spike.md)

> **Mirror convention**: this file is the English mirror of [`director-continuity-spike.md`](director-continuity-spike.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

> The Studio migration plan references this in two places: §20 "Director page (not started) — prerequisite = engine-side anchor primitives (E1)"
> and risk list #8. This document = E1's spec, criteria, exit conditions, and current status.
>
> E1 = engine-side anchor primitives / continuation chain: the official layout step only accepts `first` / `last`, with a fixed 1 frame
> per anchor (`before_denoise.py:270-340`); multi-frame single-pass on the source side and cross-segment continuity both need a custom layout step.
> The upstream ComfyUI kernel already has this machinery (`ldm/minimax/model.py:379` + `context_windows.py`,
> parity baseline pinned to source-side kernel **v0.44.0**); on the engine side it is a **port to diffusers**.

## 1. What it is

When a single idea is split into multiple segments of finished video (storyboard row order / director-page segment order),
the segments must be **truly continuous**: the start of the next segment joins the end of the previous one, rather than
gluing a tail-frame image on as an anchor. The source side (Neo-Studio desktop, ComfyUI kernel) achieves this via
**prefix pinning**: several latent rows at the tail of the previous segment (the overlap) are written in as a clean
prefix into the next segment's conditioning rows, and after the clock is rebuilt sampling proceeds normally.

The engine-side counterpart (plan §10.4, Phase 1-4 landed on mainline):

| Piece | Where it lives | What it does |
| --- | --- | --- |
| Record store | `core/continuation.py` | Persists the **tail** latents produced by a segment plus geometry/clock/identity metadata (content-addressed) |
| Request surface | `core/schema.py` | `continue_from` (record id or finished-video path) + `chain_id` (chain identifier passthrough) + `hide_tail` (generate 17 frames, drop the tail) |
| Capability bit | `families/base.py` | `capabilities.continuation` (family can store/fetch tail records) + the `save_continuation` hook (write side) |
| Pinning hook | `parts/h3/continuation.py` | Model-level `register_forward_pre_hook`: overwrite overlap rows with the stored tail prefix, pin the clock to CLEAN_T |
| Chain concatenation | `core/concat.py` | Re-encode the chain's per-segment mp4s in chain order into a full video (`<stem>.chain.mp4`, a first-class artifact) |
| Record lookup | `core/api.py` / `core/server.py` | `GET /engine/continuation/record?name=` → finished-video name → record id (unaffected by engine restart) |

## 2. Spec (landed on the board)

**Record = a content-addressed tail-latent package**: record id = media package hash (`media/refs.py:media_package_id`) —
renaming / moving / remuxing the finished video preserves the id; re-encoding invalidates it. Store discipline
(same convention as FreeVideo's `continuation_store.py`):

- fp16 packing + per-key max absolute error written to `metadata.storage_max_abs_error` (packing cost is explicitly ledgered);
- non-finite values = refuse to store (`continuation_invalid`, no silent drop); atomic write (temp + `os.replace`);
- per-record cap 64 MiB; LRU eviction keep 64 (by mtime); successful load touches mtime;
- read-side failures always return None (fail-closed: the caller explicitly falls back to tail, no throw).

**Read side**: `continue_from` = record id (64-hex) or finished mp4 path (the engine computes the media package hash to get the id).
`chain_mp4s` walks back along the record's `prev` pointer to the chain head (defensive: missing record / prev not on disk /
cycle — take whatever you reach, concatenate however many segments work). Geometry / clock / identity validation:
same canvas and same frame rate are required to proceed.
Chain limits (≤8 segments, segments <10s ≤4 segments) live in the **caller** (D8); the engine only handles single-segment continuation.

**Pinning** (H3 family side, isomorphic to FreeVideo :604-693): model-level pre-hook (runs before block-level hooks,
sampler and its RNG untouched); per step before():

1. clone the hidden/audio row table, overwrite the overlap video rows with the stored tail prefix rows (the clone is never written back into the store);
2. overlap audio rows are written back to clean rows per channel (the two channels' overlap ticks are not contiguous, so write per channel);
3. overlap rows' timestep pinned to `CLEAN_T=1.0` (H3 clean-at-1 convention); (timestep, timestep_indices)
   are rebuilt via unique+inverse (same convention as the official `build_row_timesteps`, AdaLN modulation clock correctness).

**Write side**: after the mp4 write succeeds, the family hook `save_continuation` → `metrics.continuation_record`;
failure is only a warning + `metrics.continuation_record_error`, and does not crash the job (the record is a cache byproduct;
when the record is missing, the next segment falls back to tail, explicitly ledgered).

**Chain full video**: the continuation dispatch's write side concatenates `<stem>.chain.mp4` in chain order; it is a first-class
artifact (its own result card, segment cards do not switch playback).

**Error codes**: `continuation_invalid` (store refuses / record lacks the latent grid), `continuation_missing`
(read side: record does not exist / source file not on disk), `continuation_unsupported` (family-side capability gate),
`capability_unsupported` (core capability bit gate, schema validation).

## 3. Criteria (parity)

E1 starts by running a parity spike: **A/B finished video against the source-side desktop with the same recipe and same seed** —

1. **Chain shape**: segment count / frame count / fps / canvas geometry agree segment by segment;
2. **Seams**: seam_delta (frame difference at the joint) ≤ the seam difference of the no-context control (seams no worse than the control);
3. **Determinism**: same seed + same record → same segment latents (or within tolerance).

**Exit condition**: if parity fails (seams significantly worse than the control / geometry does not match) → downgrade to
"per-segment video + first-frame chain anchor + ffmpeg seams"; the page does not claim source-side continuity
(§20 same convention); workload and criteria are re-set for the downgraded path.

## 4. Existing evidence

- `reports/E1_layout.json`: layout step, 6 cases (smoke / align_up / align_down / min_window /
  long_window / portrait) × 10 checks (grid / lattice / row_counts / seq_len / indices_order /
  tags / timeline_copy / copy_is_effective / clock_advance / target_time_grid) **all true**;
- `reports/E1_cont.json` / `E1_cont_swap.json`: real continuation runs (context 22 frames → produces 17 frames;
  seam_delta 93.083 vs control 52.884 — M7-era numbers, a spike record from before the final layout step);
- `reports/samples/E1_seam_compare.png` + `E1_seam_cont.mp4` / `E1_seam_noctx.mp4`: three seam comparison artifacts;
- `reports/samples/continuation_chain_smoke_seg0..5` + `tail` / `tail2`: chain smoke (5 segments + tail);
- Unit tests: `tests/test_chain_concat.py` / `test_continuation_lookup.py` /
  `test_continuation_pinning.py` / `test_continuation_store.py`;
- **parity A/B (source-side desktop v0.44.0): not run** — needs GPU + source-side kernel, procedure in §3.

## 5. Current status

- **Engine mainline**: landed (plan §10.4 Phase 1-4: store → request surface → pinning → concatenation + hide-tail);
- **Studio**: the video page chain has landed ("continue this segment" / chain full-video card / `GET continuation/record`
  recovery card pre-resolution); the storyboard cont leg has landed (P1: row N's `contRecord` → row N+1's
  `continue_from`) + tail-frame chain anchor (P3: when the record is missing / evicted, row N's tail frame feeds row N+1's
  `first_frame`, host ffmpeg extracts the frame);
- **parity A/B**: awaiting a GPU run (§3 procedure); if it fails, take the downgraded path (first-frame chain anchor + ffmpeg seams already in place).