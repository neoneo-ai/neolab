# Video-leg conventions: anchors / references / frame grid / artifacts

> **English** (this document) · **中文**: [video-modes.md](video-modes.md)

> **Mirror convention**: this file is the English mirror of [`video-modes.md`](video-modes.md)
> (Chinese, the source of truth). When the Chinese document changes, update this mirror in the
> same commit.

> Secondary document split out of [`engine_api.en.md`](engine_api.en.md): `engine_api.md` keeps only the HTTP / CLI contract itself.
> This document is the Chinese source of truth; the English mirror lives in the same directory as `<name>.en.md`.

### Weight convention for the anchor leg

First/last-frame anchors go through the **fl2va** conditioning rows (video VAE encoding -> 0.999 noise -> packed sequence
prepended rows); the `ref2va` weights' `condition_proj` is the full-reference exit and was never trained on anchor rows — running
anchors through it does not error but the anchors do not take effect. Variant judgment lives in the family: `families/minimaxh3.py`
reads its own weight file names to derive `assets["variant"]` (fl2va / ref2va / hybrid) and rejects "anchors + ref2va weights" itself
inside `condition`; the core only records the family's self-reported variant into metrics' `variant`, and **does not sniff by file name**
(variant names are family knowledge; zero variant names on the core side, enforced by the R1 guard in `tests/test_architecture.py`).
The smoke script's anchor leg, when `models.dit` is not given explicitly, automatically picks
`minimax_h3_fl2va_int8_convrot.safetensors`.

### Weight convention for the reference leg (image / video / audio)

Reference requests uniformly go through **ref2va** weights: conditioning rows (video / audio VAE) + Qwen3-VL presentation, layout uses
the official `build_ref2va_packed_sequence` directly. Image/video/audio can be mixed; the order is the request order (`ref_images` ->
`ref_videos` -> `ref_audios`), and the presentation gives `<Picture i>` / `<Video k>` / `<Audio j>` tags in sequence.

- **Image references (≤9)**: short edge **512** (the official checkpoint is 2048; deviation on 24G VRAM, registered in the report), both
  axes aligned to 32, LANCZOS; the same pixels feed the video VAE (official `encode_vae_condition` chain: seed42 sampling → fp16
  rounding first then normalization → 0.999 noise) and the vision tower's vision block.
- **Video references (≤3)**: 24 fps resampling (whole frames dropped/repeated) → truncation to the target frame count → floor to
  `17n+5` → canvas → LANCZOS; the canvas uses the **target canvas** (the official one lands on a 768 short edge by the reference's own
  aspect ratio, area cap `768*1344`, which does not fit on 24G — registered in the report as an explicit deviation). The vision tower
  samples at the official **2 fps** + temporal patch 2; block tags carry timestamps (`<0.2 seconds>`); block count =
  `ceil(sampled frames/2)`. When the reference video carries its own audio track, an audio conditioning row is produced as well
  (`n_cond_a = ceil(samples/800) * 2`, mono upmixed to stereo).
- **Audio references (≤3)**: truncation to the target duration → upmix to stereo → 32 kHz → audio VAE `posterior.mode()`
  (no sampling, no randomness) → channel-major `[latents*2, 32]` rows, timestep t=1.0 (clean rows). A pure-audio reference must be
  accompanied by at least one image/video reference (official validation); audio only = `capability_unsupported`.
- **Row-count consistency**: if the encoded audio conditioning rows do not match the layout's `ceil(samples/800)*2` = `ref_audio_invalid`
  (a mismatch between the prepended row count and the layout's audio token count makes the model's `index_copy` fail outright; the engine
  reports early at the conditioning stage).
- **Decode failure**: reference video/audio missing, no corresponding stream = `ref_invalid` (`ref_video_not_found` /
  `ref_video_invalid` / `ref_audio_not_found` / `ref_audio_invalid`; the body travels with the error code).
- If the reference video is taken from an output with the same prompt/seed, the "with reference vs without reference" delta will be small
  (the model already converges to the same content); this is self-proof of the mechanism, not a conditioning failure; G5 uses **swapped
  references** (A vs B) as the strong criterion for video references.

### Plato Keys donor projection (`plato_key`)

`plato_key` = the calibrated key file path (**an artifact under `plato_keys/` in the model root**, calibrated by
`tools/calibrate_plato_key.py`; principle and quality ledger in `docs/plato_keys.md`). Given a key, the conditioning stage does not load
the 32B target tower; it loads the 8B donor tower recorded in the key's metadata, and the hidden states are projected back into the
5120-d conditioning space through a learned affine map — saving load time and host residency, at the cost of an approximation (current
dual-key measured holdout: text 0.876 / visual 0.949). The metadata's donor/target record the **distributable convention** (root-relative
paths under the model root, resolved against the current model root when switching machines), so the key and calibration snapshot are
portable across machines.

- **Path resolution** (enforced by the family): absolute path > CWD-relative > model-root-relative > bare name lands in the model-root
  `plato_keys/` subdirectory; not found = `plato_key_missing` (the message lists all candidates).
- **Enforcement gates** (run immediately before/after loading, no silent downgrade): the family has no accepted `plato_keys` =
  `plato_unsupported`; key schema not ridge / the key's d_source does not match the donor / a pure-text key meets a vision block
  (anchors, references) = `plato_key_invalid`; key metadata has no donor path, or the recorded location (relative = current
  model-root-relative, absolute = as-is) has no piece on this machine = `plato_donor_missing`; the donor tower's patchify geometry does
  not match the target tower = explicit reject (`check_vision_geometry`).
- **Cache identity**: the embeds disk-cache key mixes in the key identity (name:size:mtime — in-place recalibration automatically
  invalidates the old cache); the session asset cache key mixes in `plato_key` (plato requests and target-tower requests must not reuse
  each other's loaded assets; see "Session reuse").
- **Ledger**: `metrics.plato_key` = the key path used by this shot (null = the target-tower path); the donor branch's load ledger
  (resident/file bytes) still goes into `stats.te` as before.
- **Capability bit**: manifest `capabilities.plato_keys` (minimax_h3 = true, other families false).

### Frame-grid convention (hardcoded; the UI side generates candidates accordingly)

`frame count = 17n + 5`, `latent temporal grid count = 5n + 2` (n ≥ 1), i.e. `22, 39, 56, 73, ...`.
This grid is the factory video VAE's encode/decode geometry (`clip_length=17`, `tokens_chunk_size=5`,
`token_drop=3`): the 5 frames at `n=0` get 0 chunks in `_decode` and `torch.cat` an empty list directly, so they do not enter the window.
The H3 duration window is `[22, 362]` (22 frames = 0.92 seconds, 362 frames = 15.08 seconds at 24fps). Out of grid / out of window =
`frames_invalid`; the UI side lists only legal values.

### Artifacts

`{out}_{WxH}_{seed}_{YYYYMMDD-HHMMSS}.mp4` (with an AAC stream when there is an audio track; the timestamp segment starts 2026-12-23,
same-second name collisions increment `_2`/`_3` — same names do not overwrite, see `core/outnames.py`; when the request's `out_name`
names the file explicitly it takes priority, and a missing extension is completed) + `{out}_latents.pt`
(the sidecar name stays stable; perf scripts glob by it). The request is embedded in the mp4's
metadata (see "Provenance embedding"); metrics records the two-stream sigma tables (`sigmas_video` / `sigmas_audio`),
`streams_shape`, `trajectory`, `decode_meta` (latent shape / decoded frame count / conditioning row count / upscale and TAE
flags / audio VAE sample rate), per-stage VRAM ledger and per-second timings (response JSON / job snapshot / `timings.jsonl`).

Key `metrics` fields: `family, grid, tokens, shift, shift_audio, quant, variant, sigmas_video, sigmas_audio,
streams_shape, trajectory, mean_step_seconds, condition_seconds, first_step_bitwise, peak_bytes,
mp4, mp4_bytes, latents_pt, decode_meta, video, session`. Continuation shots additionally carry `continuation_record`
(record id / path / `chain_full`) and `continuation_record_error` (why the record did not save).
`variant` = the family's self-reported training variant (`assets["variant"]`; the core does not sniff file names).
`video` is the output criterion: `shape, nan, inf, rms, channel_stats, flat, static, motion, audio_shape,
audio_rms, audio_peak, audio_silent`. The audio track sample rate comes from the audio VAE's `config.sampling_rate` (32000),
and the output container writes the AAC stream accordingly.