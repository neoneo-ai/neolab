> **English** (this document) · **中文**: [engine_api.md](engine_api.md)

> **Mirror convention**: this file is the English mirror of [`engine_api.md`](engine_api.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

# Engine HTTP API

Service entry: `python -m neolab.core.server --host=127.0.0.1 --port=8765 --device=cuda --out=reports/engine`.
`neolab.core.api.EngineAPI` is the in-process entry to the same facade (smoke scripts and tests call
`api.run(payload)` directly).

Three conventions:

1. Validation completes before enqueueing (family, capability bits, model paths, parameter ranges). Failure = an
   explicit `EngineError`, straight 400, it does not enter the queue.
2. Jobs run serially on the GPU; cancellation takes effect between steps.
3. No silent downgrade: insufficient capability bits, an unrecognized family, or nan/inf/flat output all fail
   explicitly.

This document carries **only the contract itself**: routes, CLI entry and exit codes, request bodies, job
snapshots, error codes. Mechanisms and operational conventions are split out into second-level documents —
read them on demand:

| Second-level document | What it covers |
| --- | --- |
| [cli.md](cli.md) | Full CLI parameter surface (flags and request bodies share one set of contract fields), how to pick between the two legs |
| [attn-backends.md](attn-backends.md) | Attention backends flex / flex_fused / sage / sol: trade-offs and acceptance |
| [lora.md](lora.md) | LoRA injection (generic capability) and LoRA family identification |
| [families.md](families.md) | Family identification (TE / VAE), request-surface plugins, stage machine and role contract, load transients |
| [model-index.md](model-index.md) | `list_models` in-process memo, model fetching and the gap list |
| [vram-window.md](vram-window.md) | VRAM windows, provider generalization, idle-yielding in resident services |
| [session-reuse.md](session-reuse.md) | Session reuse (cache keys and dynamic VRAM scheduling), preloading and readiness probing |
| [observability.md](observability.md) | Per-stage timing ledger, VRAM telemetry, live timing logs, provenance embedding |
| [distill.md](distill.md) | Distillation adapter (pi-H3), DWD pixel refinement stage, VDN-H3 runtime patch |
| [video-modes.md](video-modes.md) | Anchor leg / reference leg weight conventions, frame grid, artifacts |
| [continuation.md](continuation.md) | Continuation chain (`continue_from`, E1 anchor primitive) |
| [samples.md](samples.md) | Real-machine samples and measured performance ledger (filled in progressively) |
| [acceleration.md](acceleration.md) | Acceleration test cases and measured summary: a copy-paste command per acceleration method, this machine's measured ledger, and the trade-off verdict |

## Routes

| Method | Path                           | Success response                            |
| ---- | ------------------------------ | ------------------------------------------ |
| GET  | `/engine/health`               | `{ok, device, cuda, vram_free_mib, session, families, out_root, yield_watch}` (`out_root` = artifact root: the client side uses it to locate which path on which machine `metrics.png` / `artifacts` land on; `yield_watch` = the resident idle-yielding convention, `null` = no watcher started, see "Idle yielding in resident services") |
| GET  | `/engine/manifest`             | Family capability matrix (the UI's source of truth for capabilities) |
| GET  | `/engine/models`               | `{models: [...]}` model index (LoRA / TE / VAE entries carry `engine_family`, see "LoRA family identification" and "TE / VAE family identification") |
| POST | `/engine/image/generate`       | 202 + job snapshot                          |
| POST | `/engine/image/batch`          | 202 + job snapshot (`kind="batch_image"`): one job carries N shots (`prompts[]` 1..8), shared parameters identical across the whole batch, per-shot only via `prompts[]` / `seeds[]` / `refs` groups; conditions/sampling/decoding load once each, settle once (see "Image batch") |
| POST | `/engine/video/generate`       | 202 + job snapshot (`kind="video"`)         |
| POST | `/engine/video/batch`          | 202 + job snapshot (`kind="batch_video"`): one job carries N shots (`prompts[]` 1..8), shared parameters identical across the whole batch (they enter the session cache key), `prompts[]` is the only per-shot variation point; on the batch path TE encodes everything once, the DiT stays resident throughout, decoding scatters only once, settle once (see "Batch video") |
| GET  | `/engine/jobs`                 | `{jobs: [...]}` ordered by creation time    |
| GET  | `/engine/jobs/{job_id}`        | Job snapshot                                |
| POST | `/engine/jobs/{job_id}/cancel` | Job snapshot after cancellation             |
| POST | `/engine/session/load`         | 202 + job snapshot (`kind="preload"`): preload a resident session (same serial queue as generation, see "Preloading and readiness probing") |
| POST | `/engine/session/unload`       | `{unloaded: true}` release the resident weights |
| POST | `/engine/dry-run?kind=image\|video\|batch_video` | Pre-enqueue resolution ledger (**no enqueue, no VRAM taken, no card read**): shares the same resolution chain as generate (`from_dict → resolve_* → validate*`), rejection codes and verbatim messages identical; decides whether family / capability bits / quant form / sampler pairing / reference surface / frame grid pass before burning VRAM |
| GET  | `/engine/continuation/record` | `{record_id}` finished-video name → continuation record id (`null` = no record / already evicted; records live on disk, not in memory, so an engine restart does not affect them; see "Continuation chain") |

## Command-line entry (`neolab`, the agent tool convention)

A second face on the same contract: the CLI **adds no capabilities**, it only assembles parameters, picks the
transport, polls the job, and returns an exit code. Generation logic still goes through the `EngineAPI` facade /
the `/engine/*` routes — a shot produced from the CLI is the same as one produced in-process or from the desktop
app. Implementation: `src/neolab/core/cli.py` (family-neutral: no family names, no role vocabulary; the R1 guard
scans it).

Three invocations (the same `cli.main`):

| Form | Command | Prerequisite |
| --- | --- | --- |
| console script | `neolab image --prompt ...` | Package installed (`pip install -e .[gpu,test]`; after `pyproject.toml` adds `[project.scripts]` you must **reinstall once** for the exe to appear) |
| module entry | `python -m neolab.core image --prompt ...` | Package on `sys.path` (editable install, or `$env:PYTHONPATH='src'`) |
| direct file run | `python src\neolab\core\cli.py image ...` | Same as above (equivalent to `python -m neolab.core.cli`) |

### Subcommands

| Subcommand | Action | Local (no `--base-url`) | Client (with `--base-url`) |
| --- | --- | --- | --- |
| `image` / `video` | Enqueue + poll to terminal state | ✅ | ✅ (`--detach` = enqueue and return immediately) |
| `plan [image\|video]` | Capacity decision preview: the dry_run resolution ledger + per-item stage decisions (same decision functions as at load time; predicts only, does not block the request; no load, no enqueue) | ✅ (the decision side reads the real card) | ❌ `plan_local_only` |
| `models` / `manifest` / `health` | Queries | ✅ | ✅ |
| `models --gaps` | Manifest gap scan (summarizes per family how many items / how many GB are missing) | ✅ | ❌ `gaps_local_only` |
| `jobs` / `job` / `cancel` / `unload` | Jobs and sessions in the resident service | ❌ `client_mode_required` | ✅ |
| `download` | Model fetching (manifest-driven local download: resume + checksum + placement) | ✅ (local only, does not build EngineAPI) | ❌ (no `--base-url`) |
| `provenance` | Read the request embedded in the artifact (provenance): `--save` writes out a request body file that can be fed straight back to `--request` | ✅ (local only, does not build EngineAPI) | ❌ (no `--base-url`) |
| `knobs` | Full knob table: environment variables + CLI parameters + defaults + actual values on this machine (one place to see it all; `--scope` takes one tier, `--set-only` shows only the ones set) | ✅ (local only, does not build EngineAPI, does not touch the GPU) | ❌ (no `--base-url`) |
| `preload` | Preload family weights into the resident session (polls to terminal state; `--detach` only enqueues) | ✅ (cold-load baseline on this machine) | ✅ (warm the resident service) |
| `serve` | Start the engine HTTP service (delegates to `server.main`, same conventions) | ✅ | — |

The job table and resident sessions live in the **resident service process**: a one-shot process cannot see them,
which is why these four explicitly require `--base-url`.

### Output and exit codes

stdout is **always exactly one JSON document** (one line; `--pretty` indents by 2); `--progress` progress lines
and diagnostics go to stderr; `--traceback` is what puts the stack into `details.traceback`. The envelope header's
three items = `command` / `transport` / (`local`) `device` and `out_root`, or (`client`) `base_url`.

Success:

```json
{"command":"image","transport":"local","device":"cuda","out_root":"E:/studio/data/output",
 "ok":true,"job":{…job snapshot…},"metrics":{…metrics, verbatim with /engine/jobs/{id}…},
  "artifacts":["E:/…png"],"wall_seconds":12.3}
```

Rejected / job failed / unreachable (`code` passed through verbatim from the engine side, not translated):

```json
{"command":"image","transport":"http","base_url":"http://127.0.0.1:8765",
 "ok":false,"code":"quant_file_mismatch","message":"…","details":{"form":"plain"}}
```

| Exit code | Meaning |
| --- | --- |
| 0 | Success (including a successful `--detach` enqueue) |
| 2 | Rejected before enqueueing: family / capability bits / quant form / path / parameter out of range / self-contradictory CLI parameters (argparse itself also returns 2) |
| 3 | Job terminal state `failed` / `cancelled`: `code` takes the snapshot's `code`, or `job_failed` / `job_cancelled` if absent |
| 4 | `--timeout` reached: **a cancellation has been sent to the job** (`details.last_status` gives the last glance) |
| 5 | Transport-layer failure: unreachable `engine_unreachable` / malformed response body `engine_response_invalid` |
| 130 | Ctrl-C: **a cancellation has been sent** |
| 1 | Unexpected exception (`code=internal`, `details.exception` gives the exception name) |

## Request body (`POST /engine/image/generate`)

| Field              | Type    | Default  | Description                                       |
| ------------------ | ------- | -------- | ------------------------------------------------- |
| `prompt`           | string  | required | Empty = `request_invalid`                         |
| `family`           | string  | `"auto"` | `auto` = reverse-resolve the family from the weight header |
| `negative`         | string  | `""`     | Requires family `negative_cfg=True`               |
| `width` / `height` | int     | 1024/576 | Must satisfy the family's latent alignment (otherwise `size_not_aligned`) |
| `seed`             | int     | 0        |                                                   |
| `steps`            | int     | 25       | 1..150; the UI factory value comes from the family's `sampling.default_steps` (krea2 8 / qwen21 25 / minimax_h3 8) |
| `cfg`              | float   | 1.0      | Within the family's `cfg_min..cfg_max`            |
| `sampler`          | string  | `"euler"`| Must be within the family's `sampling.kernels`    |
| `scheduler`        | string  | `"simple"`| Must be within the family's `sampling.schedulers` |
| `shift`            | float   | null     | null = the family's factory shift                 |
| `models`           | dict    | `{}`     | role -> relative model file name                  |
| `refs`             | list    | `[]`     | Reference image paths; requires `edit_multi_ref=True` |
| `ref_method`       | string  | `"index_timestep_zero"` |                             |
| `ref_resolution`   | int     | 1024     |                                                   |
| `lora`             | list    | `[]`     | `[{path, strength}]`, strength ∈ [-2,2]; requires `lora=True` |
| `out_prefix`       | string  | `"engine"`| Artifact file name prefix                        |
| `out_name`         | string  | `""` (empty = default name) | Explicit artifact file name (2026-12-23): accepts only a bare file name (path separators / traversal = `request_invalid`); a missing extension is appended from the default name; a collision increments to `_2`/`_3` — never overwrites |
| `check_determinism`| bool    | false    | Bitwise self-check via a double forward pass on the first step (factory **off**: the previous default was on = one extra first-step forward per shot for the self-check). Turning it off changes no numerical trajectory; self-checking requires explicitly passing `true` |
| `attn`             | string  | `""` (empty = the family's first available tier) | Legal values are within the family's `attn_modes` (qwen21 = `flex`/`segmented`; krea2 consumes none = `flex` only; minimax_h3 = `flex`/`flex_fused`/`sage`/`sol`, default takes the first available tier = **flex** (native SDPA; flex_fused is unaccepted on long sequences, sage falls back numerically on long sequences — both must be picked explicitly), see "Attention backends (flex / flex_fused / sage / sol)") |
| `step_cache`       | string  | `"off"` | TeaCache inter-step caching tier: legal values within the family's `step_cache_modes` (off-table = `step_cache_unsupported`); `"tea"` requires a threshold > 0 (neither the request nor the family can supply one = `step_cache_threshold_invalid`) |
| `step_cache_threshold` | float | 0.0 | Inter-step caching threshold (0 = fall back to the family's `step_cache_default_threshold`; the higher it is, the more aggressive the step skipping — cheaper but rougher) |
| `quant`            | string  | `"int8"` | DiT load tier: legal values within the family's `quant_formats` (krea2 = `int8`/`fp8`/`nvfp4`, qwen21 = `int8`/`bf16`, minimax_h3 = `int8`/`int4`/`w4a8`/`w6a8`/`nvfp4`/`bf16`) |
| `residency`        | string  | `""`     | Conditioning-tower residency tier (a policy bit: pure load/residency, does not change numerics): `""` = the tier declared by the family, `"off"`/`"cpu"`/`"vram"` = an explicit request; off-table = `residency_unsupported`. Sessions downgrade automatically based on remaining VRAM (vram→cpu→off), the **settled tier** is in `metrics.te_residency` |
| `dit_residency` | string | `""`   | Pre-decode DiT settled tier (same vocabulary and same downgrade chain): `""` = `FamilySpec.dit_residency`; the **settled tier** is in `metrics.dit_residency`, freed/resident bytes in `dit_freed_bytes`, pinned buffer bytes for the CPU tier in `session.host_shadow_bytes` |

The vocabulary lives in the family declaration; the core does not write vocabularies: `attn`/`quant` outside the
family declaration = `attn_unsupported` / `quant_unsupported`.
`quant` must also match the quant form of the weight file, and the form's source is the **header**
(`registry.quant_form_of`: int8 codes + layer table / `.weight_scale` / `.weight_scale_2` / `.weight_s_rel`);
the marker string in the file name is only a fallback for when the header cannot determine the form and does not
participate in family determination; a mismatch = `quant_file_mismatch` (details carry `header_form`).
`int8`/`fp8`/`nvfp4` are quant codes mounted straight onto GEMM; `bf16` is the tier exclusive to **plain parts
with no quant form fact** — requesting it for a coded part also gives `quant_file_mismatch`: the code could be
mounted straight anyway, and dequantizing would only double the size in exchange for one bf16 forward pass. The
point of quantization is to save size; if it can be mounted straight, do not expand it.
`minimax_h3` additionally supports explicit `w4a8` / `w6a8` request tiers; `int4` is retained as the old grouped
quantization umbrella tier, and all three grouped header forms map to it; the explicit tier is validated against
the header form set, native int8 companion layers are allowed, and it does not silently switch tiers.
W4A8/W6A8 share `AsymW4A8Int8Layout`; the logical width is recovered from the `s_rel` group count and
`group_size`; the `int4` umbrella tier can carry grouped/int8 mixed files, other mismatched quant mixes are
rejected explicitly.
`nvfp4` mounted straight requires a Blackwell (sm_100+) fp4 core; requesting it on a non-Blackwell card =
`quant_unsupported` (no silent dequantization: dequantizing 12.1B to bf16 is on the order of 24 GiB). `nvfp4`
installs the **activation-side on-the-fly quantization (W4A4)** fast path at load time
(`quant/mount.py:enable_nvfp4_activation_quant`, pinned to `aten.mm`/`addmm`/`linear`): same convention as
ComfyUI's nvfp4 forward, 0.913 s/step on a real machine at the same size (8.93 s/step without the fast path).
ComfyUI's repack `model.diffusion_model.` prefix is normalized by the same rule across the signature, cfg
reverse-resolution, and load paths (strip only when all keys share the prefix).
Load transients are independent of the `quant` tier (quant codes stay mounted throughout, no dequantization); see
the load transient conventions in the "Stage machine and role contract" section.

Unknown fields = `request_field_unknown` (not ignored, not silently dropped).

## Job snapshot

`id, request, status, stage, step, steps, family, created, started, finished, artifacts, metrics, code, error`

- `status`: `queued / running / succeeded / failed / cancelled`
- `stage`: `queued / load / condition / denoise / decode / done`
- Image failures (`image_nonfinite`, `image_flat`, `internal`) land in the snapshot's `code`/`error`, not in the
  HTTP status code — generation is asynchronous.

Key `metrics` fields: `family, grid, tokens, shift, quant, attn, sigmas, trajectory, step_seconds, mean_step_seconds,
first_step_bitwise, peak_bytes, condition_seconds, cond_cache_hit, stage_seconds, spans, timing_log, load_counts, promote_counts, residency,
te_freed_bytes, te_residency, te_pinned, dit_freed_bytes, dit_residency, dit_pinned,
dit_load_mode, te_load_mode, dit_resident_blocks, dit_total_blocks, image, png, png_bytes, latent_shape, lora, session`.
`session.stages` is the per-stage VRAM ledger; image and video share the same stage names (see the
"Stage machine and role contract" section below):
`dit_load / condition_load / condition / [lora_apply] / sampling / decode_load / decode`,
with the video side additionally carrying `streams` inside `sampling`. The old stage names `sampling_load` /
`stepN` are deprecated.
Each snapshot carries `t` (seconds relative to **the start of this shot**): `metrics.stage_seconds` is exactly the
per-stage wall clock from differences of adjacent `t` (same-named stages accumulate), and the `stepN` ticks every 5
steps during sampling also enter this table. **"How many seconds the load took" no longer relies on inference.**
Each shot's start point is zeroed by `session.start_job()` (called at the image/video entry) — when a resident
session fires consecutively the stage names repeat, and without zeroing the previous shot's time would be folded
into the next one (a measured false ledger where `dit_load` accumulated to 300 s).
`load_counts` = per-role load count for this session (**accumulated across shots, not zeroed**: on consecutive
reuse the 2nd shot should show 0 increments; a DiT that goes +1 per shot is empirical proof of "re-reading disk
every shot"),
`promote_counts` = number of times CPU-resident weights were promoted back onto the card, `residency` = the role's
settled tier (`vram`/`cpu`).

A snapshot during the run already carries partial ledgers (the monitoring page reads live, without waiting for the
previous shot to finish): every tick, `progress(stage, step, total[, seconds])` (the fourth item = this step's wall
clock, given as soon as a step completes) copies
`stage_seconds` / `spans` / `load_counts` / `promote_counts` / `residency` / `resident_bytes` /
`peak_bytes` into `job.metrics` (`api._publish_live`), and appends
`step_seconds` / `mean_step_seconds` per tick (`api._progress_cb`). The terminal-state metrics overwrite the whole
thing at the end via the runner — the shape does not change, only when it is delivered.

## Request body (`POST /engine/video/generate`)

Video and images are **two independent contracts**: `/engine/image/generate` does not accept video families
(`capability_unsupported`), and vice versa. The field set is **not shared** with images — video has no `cfg`
degree of freedom and no standalone `refs`; `attn` is shared by both
(legal values come from the family's `attn_modes`; minimax_h3 = `flex`/`sage`/`sol`, see "Attention backends
(sage / sol)").

| Field              | Type   | Default   | Description                                                  |
| ------------------ | ------ | --------- | ------------------------------------------------------------ |
| `prompt`           | string | required  | Empty = `request_invalid`                                    |
| `family`           | string | `"auto"`  | `auto` = reverse-resolve the family from the weight header   |
| `negative`         | string | `""`      | H3 has no official negative branch → non-empty = `capability_unsupported` |
| `width` / `height` | int    | 480 / 256 | Must satisfy the family's latent alignment (`size_not_aligned`) |
| `frames`           | int    | 22        | Decoded frame count, `17n+5` grid; outside the family's duration window = `frames_invalid` |
| `fps`              | int    | 24        | Only written into the container, does not change sampling (1..240) |
| `seed`             | int    | 0         |                                                              |
| `steps`            | int    | 20        | 1..150; 8 steps only holds for turbo weights or with a LoRA added; with a distillation adapter only 2/4 are accepted (see "Distillation adapter") |
| `cfg`              | float  | 1.0       | H3 window `[1.0, 1.0]`, out of range = `cfg_out_of_range`    |
| `sampler`          | string | `"euler"` | Must be within the family's `sampling.kernels`               |
| `scheduler`        | string | `"simple"`| Must be within the family's `sampling.schedulers` (H3 also has `pi_flow`: a low-step grid exclusive to the distillation adapter) |
| `shift`            | float  | null      | null = the family's `video_sampling.shift_video` (12.0 for H3) |
| `models`           | dict   | `{}`      | role -> relative model file name (`dit/te/video_vae/audio_vae/tae/upscaler/lora/adapter`) |
| `lora`             | list   | `[]`      | Requires `lora=True`                                         |
| `quant`            | string | `"int8"`  | DiT load tier: legal values within the family's `quant_formats` (H3 = `int8`/`int4`/`w4a8`/`w6a8`/`nvfp4`/`bf16`; a code tier = the code mounted straight onto GEMM, `bf16` = the tier for plain parts with no quant form fact — requesting it for a coded part = `quant_file_mismatch`, no dequantization) |
| `attn`             | string | `""` (empty = the family's first available tier) | Attention implementation: legal values within the family's `attn_modes` (minimax_h3 = `flex`/`flex_fused`/`sage`/`sol`, default = **flex**; flex_fused unaccepted on long sequences, sage falls back numerically on long sequences — both must be picked explicitly), see "Attention backends (flex / flex_fused / sage / sol)"; off-table = `attn_unsupported`) |
| `tae`              | bool   | false     | taeh3 preview decoding (skips the video VAE); requires `tae_preview=True`; when `false`, the TAE role is not loaded at the decode stage |
| `upscale`          | float  | 0.0       | Latent-space upsampling factor; requires `latent_upscale=True`; `0` = no upscale and the upsampler role is not loaded, negative = `request_invalid` |
| `two_pass`         | bool   | false     | Two-pass refinement (first pass on a target/2 canvas -> 2x latent upscale -> re-noise -> N refinement steps at target); requires `capabilities.two_pass=True` (H3 only); the v1 route = `scheduler=simple` + first-pass steps=8 + target canvas %64==0 + no video/audio references + no continuation attached (enforced by the family's `check_two_pass_route`; rejection = `request_invalid` / `capability_unsupported`) |
| `audio`            | bool   | true      | Dual-stream families must emit an audio track (`audio=False` is meaningless) |
| `first_frame`      | string | `""`      | First-frame anchor (i2v / fl2v); requires `keyframe_anchors=True` |
| `last_frame`       | string | `""`      | Last-frame anchor (l2v / fl2v), same as above                |
| `keyframe_noise`   | float  | 0.999     | Anchor noise tier (officially pinned to t=0.999, written to disk with the snapshot) |
| `ref_images`       | list   | `[]`      | ≤9; requires `references=True` + `ref_images=True`           |
| `ref_videos`       | list   | `[]`      | ≤3, the first one is the source video; requires `references=True` + `ref_videos=True` |
| `ref_audios`       | list   | `[]`      | ≤3; requires `references=True` + `ref_audios=True`, must accompany images/video |
| `out_prefix`       | string | `"engine"`| Artifact file name prefix                                    |
| `out_name`         | string | `""` (empty = default name) | Explicit artifact file name (same convention as the image request's `out_name`: bare file name, extension appended if missing, incremented on collision — never overwrites) |
| `check_determinism`| bool   | false     | Bitwise self-check via a double forward pass on the first step (factory off, same convention as the image request) |
| `step_cache`       | string | `"off"`   | TeaCache inter-step caching tier: legal values within the family's `step_cache_modes` (off-table = `step_cache_unsupported`; the same vocabulary convention as the image request) |
| `step_cache_threshold` | float | 0.0   | Inter-step caching threshold (0 = fall back to the family's `step_cache_default_threshold`; the higher it is, the more aggressive the step skipping — cheaper but rougher) |
| `plato_key`        | string | `""`      | Plato Keys donor TE projection calibration key (see "Plato Keys donor projection" below; requires `plato_keys=True`, exceeding the capability bit = `plato_unsupported`) |
| `continue_from`    | string | `""`      | Continuation source: record id (64-hex) or finished mp4 path (the engine hashes the media package to get the id); requires `capabilities.continuation` (see "Continuation chain" below) |
| `chain_id`         | string | `""`      | Chain identifier (Studio's one-click chain orchestration): shared by all segments of the same chain, enters provenance and the task ledger's `request_json`; the engine only passes it through and records it without interpreting the semantics |
| `hide_tail`        | bool   | false     | Generate 17 extra frames (one frame-grid unit) and drop the tail — stops the model from "running away" at the end of a segment; only meaningful for continuation shots (the segment head is pinned, the tail is the free-form region); sampling runs with `frames+17`, and the output and the record tail take only the retained region |

Unknown fields = `request_field_unknown`. The reference surface is split into two capability bits: anchors go
through `keyframe_anchors` (accepted), full references go through `references` (requires the TE vision tower) —
a request carrying references that the family has not accepted = explicit failure, **references are not silently
dropped**.

### Image batch (`POST /engine/image/batch`)

One job carries N shots (`prompts[]` 1..8): the request body is **the same shape as the single-shot image
request**, only replacing `prompt` with
`prompts` (an array of strings), plus an optional `seeds` (per-shot seeds, length = number of `prompts`; by
default the whole batch uses `seed`).
`prompt` and `prompts` are mutually exclusive — when `prompts` is given, `prompt` must be empty
(`request_invalid`);
an empty `prompts` = `request_invalid`; more than 8 shots = `batch_prompts_overflow`.

**Per-shot reference surface**: `refs` accepts `list[str]` (shared across the whole batch) or `list[list[str]]`
(per-shot groups, length = number of `prompts`);
per-shot groups are consumed per shot by `image_shot_request`. References do not enter the session cache key.

**Shared parameters identical across the whole batch**: family / models / quant / attn / lora / geometry enter the
session cache key; one difference evicts and re-reads the whole session;
`prompts[]` / `seeds[]` / `refs` are the per-shot variation points. Frame size being consistent within the batch
is the caller's discipline.

**Batch path orchestration** (`BatchRunner` in `core/batch.py`, dispatched by media): condition batch → sampling
batch (per item `prepare_latent + sample`, latents hosted on the host, LoRA / plugin apply/release applied once at
batch level) →
decode batch (per item `spec.decode` → finite / non-flat criteria → PNG written to disk) → settle once.
Per-item criteria are independent (one failure records an error without sinking the whole batch); sampling hard
errors (OOM / cancellation) overturn the whole batch.
The response metrics top level gives `family / media / count / succeeded / failed` and `shots[]`
(each shot's `png / image / error / steps`), and `artifacts` is a flat list of PNGs.
`dry_run` / `plan` support `kind=batch_image`.

### Batch video (`POST /engine/video/batch`)

One job carries N shots (`prompts[]` 1..8): the request body is **the same shape as the single-shot video
request**, only replacing `prompt` with
`prompts` (an array of strings), plus an optional `seeds` (per-shot seeds, length = number of `prompts`; by
default the whole batch uses `seed`).
`prompt` and `prompts` are mutually exclusive — when `prompts` is given, `prompt` must be empty
(`request_invalid`);
an empty `prompts` = `request_invalid`; more than 8 shots = `batch_prompts_overflow` (split the batch, do not pile
up the queue).

**Per-segment first/last frames** (storyboards: the previous segment's last frame ≈ the next segment's first
frame, or each segment has its own keyframes): optional `first_frames[]` /
`last_frames[]` (length = number of `prompts`), consumed per shot when given (an empty string = that shot has no
such anchor); by default the whole batch uses the shared
`first_frame` / `last_frame`. Anchors are media paths and **do not enter the session cache key** (no eviction);
per-segment anchors each enter that shot's
condition encoding and the family condition cache key (disk embeds / session condition cache).

**Per-segment reference surface**: `ref_images` / `ref_videos` / `ref_audios` accept `list[str]` (shared across the
whole batch, same shape as the single-shot request)
or `list[list[str]]` (per-shot groups, length = number of `prompts`). Per-shot groups are consumed per shot;
the limit / empty checks are done per group in `validate_video`
(nesting-aware — the per-shot limit is not substituted by the shot count). References likewise do not enter the
session cache key.

**Shared parameters identical across the whole batch**: family / models / quant / attn / lora / geometry / frames
enter the session cache key (`session.cache_key`); one difference evicts and re-reads the whole session;
`prompts[]` (along with optional `seeds[]` /
`first_frames[]` / `last_frames[]` / nested reference surfaces) are the per-shot variation points. Frame size /
frame count being consistent within the batch is the caller's discipline
(storyboards are naturally like that; geometry enters the condition cache key and the streaming headroom criteria).

**Continuation records**: after each shot writes its mp4, the batch calls the family's `save_continuation`, storing
a content-addressed record per shot and relaying prev;
only the last shot concatenates `chain_full` (appended to artifacts), intermediate shots skip concatenation to
avoid O(N²). `batch_video` does not currently support `continue_from` Continuation generation (an explicit
`capability_unsupported`; use a single-shot job instead).

**Grouped batches (heterogeneous extension)**: the request body may also be written as
`{"groups": [<full batch video request>, ...]}` (the top level accepts only the single `groups` key, extra fields =
`request_field_unknown`; nested `groups` is likewise rejected). Each group independently
runs `from_dict → resolve_video_request → validate_video` (all groups validated before enqueueing; missing parts /
insufficient capability = 400, not queued),
and at execution time each group runs a BatchRunner once in group order: within a group it is still one load + one
settle, and groups naturally separate by session cache key.
The job's `family="mixed"` and `steps` = the sum of "shots × steps" across all groups; the response metrics top
level gives
the aggregates `count / succeeded / failed / peak_bytes / settle_seconds` and `groups[]` (each group's family +
full metrics), with `artifacts` a flat list of all groups' artifacts. Any group's sampling hard error /
cancellation = the whole job fails;
per-item decoding criteria still remain independent within the group. `dry_run` / `plan` on a grouped payload
return a resolution view per group
(the plan's `decisions` likewise becomes a list in the same order).

**Batch path orchestration** (`BatchRunner` in `core/batch.py`; shares the session and family hooks with the
single-shot path, only the orchestration differs):
- **Condition batch**: the condition roles load once (TE promotion/load paid once) → the family's `condition` hook
  is called per item →
  the family condition cache (disk embeds / session condition cache) is filled per item → the conditioning tower
  settles its tier once according to `te_residency`;
- **Sampling batch**: the DiT loads once and stays resident throughout (not scattered within the batch) → per item
  `prepare_streams + sample_streams`,
  latents land on the host → LoRA / plugin apply / release once at batch level;
- **Decode batch**: before decoding the DiT is scattered only once (`dit_residency`) → the VAE loads once → decode
  and write to disk per item;
- **Settle once**: at the end of the batch the cache pool is returned in one go; no per-shot clearing within the
  batch.

Per-item criteria are independent: a failure in the decode segment records an `error` without sinking the whole
batch; a hard error in the sampling segment (OOM / cancellation) overturns the whole batch.
Cancellation takes effect on the whole batch (between steps, same convention as the single-shot path). The
artifact's metrics carry `batch=true` / `count` /
`succeeded` / `failed` / `shots[]` (per-shot mp4 + video criteria + error) along with `te_residency` /
`dit_residency` / `load_counts` / `promote_counts` / `settle_seconds` (evidence of the batch optimizations).

## Error codes -> HTTP

`job_not_found` -> 404, everything else -> 400, response body `{"error": {"code", "message", "details"}}`
(`details` is a structured supplement that appears only when the error carries one, for example `vram_oom` gives
`context` / `probe`
(the live VRAM ledger) / `memory_summary_tail`, and `quant_file_mismatch` gives `markers` / `file`;
the job snapshot writes the same-named fields to disk).

| code                      | Trigger                                   |
| ------------------------- | ---------------------------------------- |
| `request_invalid`         | Empty prompt, steps out of range, empty reference path, adapter pairing violation (any of steps/scheduler/shift/refs), DWD × upscale/tae (D7) |
| `request_field_unknown`   | A field outside the contract appears in the request body |
| `family_unsupported`      | The requested family and the weight family disagree, or the family is not registered |
| `family_ambiguous`        | `auto` reverse-resolution matches multiple families |
| `sampler_unsupported`     | The sampler is not within the family's kernels |
| `scheduler_unsupported`   | The scheduler is not within the family's schedulers |
| `kernel_unsupported`      | The sampling core does not implement that kernel |
| `attn_unsupported`        | `attn` falls outside the family's `attn_modes` declaration, or an optional core (sage/sol) is requested but unavailable in the environment (details carry the reason) |
| `step_cache_unsupported`  | `step_cache` falls outside the family's `step_cache_modes` declaration |
| `step_cache_threshold_invalid` | The `tea` tier is requested but neither the request nor the family can supply a threshold > 0 (no silent full-step run) |
| `plato_unsupported`       | The request carries `plato_key` but the family has not accepted the `plato_keys` capability bit |
| `plato_key_missing`       | The plato_key file cannot be found (the message lists all resolution candidates) |
| `plato_key_invalid`       | The key schema is not ridge / the key's d_source does not match the donor's / a plain-text key meets a vision block (anchors, references) |
| `plato_donor_missing`     | The plato key metadata does not record the donor path, or the recorded location (relative = relative to the model root, absolute = as-is) has no file on this machine |
| `cfg_out_of_range`        | cfg falls outside the family's range |
| `capability_unsupported`  | Insufficient capability bits for negative prompt / CFG / multi-reference / LoRA |
| `size_not_aligned`        | The size does not satisfy latent alignment |
| `latent_grid_indivisible` | The latent grid is not evenly divisible by the family's patch |
| `frames_invalid`          | The video frame count falls outside the family's duration window (`17n+5` grid) |
| `refs_limit`              | The number of references exceeds the limit (images ≤9 / videos ≤3 / audio ≤3) |
| `quant_unsupported`       | `quant` falls outside the family's `quant_formats` declaration |
| `quant_file_mismatch`     | The `quant` tier does not match the quant form in the weight file's header (`registry.quant_form_of`) |
| `vram_oom`                | Runtime CUDA OOM (any of load/sampling/decoding; `details` gives `probe` + `memory_summary_tail`, full unload does not leave a half-session) |
| `anchor_not_found`        | The first/last-frame anchor image file does not exist |
| `anchor_invalid`          | The anchor image's size is illegal, or the position is not first/last |
| `continuation_invalid`    | The continuation record is rejected on save (id not 64-hex / no tensors / not floating point / contains non-finite values / metadata not serializable / over 64 MiB), or the record lacks a latent grid |
| `continuation_missing`    | The continuation source record does not exist / the source finished video is not on disk (the `continue_from` read side) |
| `continuation_unsupported`| The family-side continuation capability gate (rejected again within `capabilities.continuation` in the family) |
| `ref_image_invalid`       | Reference image missing / illegal size / aspect ratio outside 1:4..4:1 |
| `te_required`             | The embeds cache is missing and the TE is not loaded (cannot encode) |
| `decode_failed`           | Video/audio VAE (or TAE) decoding raises |
| `video_nonfinite`         | The video contains nan/inf |
| `video_flat`              | The video is flat (max channel std < 1e-3) |
| `video_static`            | Every frame of the video is identical (motion < 1e-5) |
| `audio_silent`            | The audio track is all zeros sample-wise (when an audio track is required) |
| `model_role_unknown`      | `models` contains a role the family does not have |
| `model_not_found`         | The file for the role does not exist (`details.catalog` carries fetching guidance) |
| `model_required`          | A required role for the family is not provided (`details.catalog` carries fetching guidance) |
| `steps_invalid`           | The sigma table has fewer than 1 step |
| `streams_empty`           | Multi-stream sampling has no streams |
| `streams_mismatch`        | The stream count disagrees with the sigma table / velocity field count |
| `streams_steps_mismatch`  | The per-stream sigma tables have inconsistent step counts |
| `sigmas_empty`            | The sigma table has fewer than 2 entries (missing the trailing 0) |
| `job_not_found`           | Querying/cancelling a nonexistent job_id (404) |
| `job_cancelled`           | Cancellation between steps (lands in the job snapshot) |
| `image_nonfinite`         | The image contains nan/inf |
| `image_flat`              | The image is flat (max channel std < 1e-3) |
| `lora_entry_invalid`      | A `lora` entry is not a dict |
| `lora_field_unknown`      | A `lora` entry has fields other than `path`/`strength` |
| `lora_not_found`          | The LoRA file does not exist or is missing `path` |
| `lora_strength_invalid`   | `strength` outside [-2, 2] or not numeric |
| `lora_key_unmapped`       | A LoRA key does not map onto the base weights |
| `lora_target_unsupported` | The target layer is not in the injection whitelist (including gate_up split overflow) |
| `lora_rank_mismatch`      | The A/B ranks disagree for the same base weight |
| `lora_shape_mismatch`     | A/B does not match the base weight shape (LoKr = `kron(w1,w2)` rows/columns do not match) |
| `lora_form_unsupported`   | The LoKr form is not in the injection contract (`lokr_t2` Tucker / `lokr_factor` / unpaired components) |
| `lora_family_unsupported` | No family matches the LoRA key signature (the identification exit; see "LoRA family identification") |
| `lora_family_ambiguous`   | The LoRA keys match multiple families at once; the target family must be specified explicitly |
| `adapter_family_unsupported` | No family matches the adapter key signature (the identification exit; see "Distillation adapter") |
| `adapter_family_ambiguous`   | The adapter keys match multiple families at once; the target family must be specified explicitly |
| `adapter_unsupported`     | The adapter file is not in pi-H3 native name form (key set / format validation; see "Distillation adapter") |
| `adapter_keys_mismatch`   | The adapter key set does not match expectations (missing keys = half-done, extra keys = an unaccepted form; the DWD variant uses the fixed 456-key set + a block-key regex) |
| `adapter_shape_mismatch`  | The adapter does not match the skeleton / built-in key shape table (typically = a standard skeleton paired with a pruned adapter; a DWD new-module key shape mismatch) |
| `adapter_base_not_pruned` | The base of a request with an adapter is not the pruned tier (requires `adaln_t_table` + rank-8 AdaLN) |
| `dwd_incomplete`          | DWD decoding is half-missing (either the last-step captured features or the refiner is absent — the hook was not attached / was already cleared) |
| `dwd_geometry_mismatch`   | DWD decoded pixel geometry ≠ the request (the token grid / frame count / resolution closure is broken) |
| `te_family_unsupported`   | No family matches the TE shape signature (the identification exit; see "TE / VAE family identification") |
| `te_family_ambiguous`     | The TE shape matches multiple families at once; the target family must be specified explicitly |
| `vae_family_unsupported`  | No family matches the VAE shape signature (the identification exit) |
| `vae_family_ambiguous`    | The VAE shape matches multiple families at once; the target family must be specified explicitly |
| `component_family_mismatch` | The resolved TE/VAE is not the anatomy of this family (enforced at resolution time; details carry `role`/`family`/`detected`) |
| `catalog_unavailable`     | The manifest is missing/corrupt (fetching and `models --gaps` refuse to guess) |
| `not_in_catalog`          | The family/role for `download` is not in the manifest |
| `catalog_invalid_dest`    | The manifest's landing point falls outside the model root or is not in that role's resolution directory |
| `source_invalid`          | `--source` outside modelscope/huggingface |
| `http_error`              | The source returns 4xx (except 408/429), no retry; 401/403 carry a token hint |
| `download_source_unreachable` | Network-class failures with retries exhausted (CLI exit code 5), with proxy/mirror hints |
| `checksum_mismatch`       | The sha256 does not match the manifest's pin (`.part` is renamed `.bad` to preserve the scene) |
| `disk_full`               | Insufficient free disk space (only reconciled when the total size is known, keeping 512MB of headroom) |
| `acquire_disabled`        | The `NEO_NO_ACQUIRE=1` master switch for fetching is off |
| `gaps_local_only`         | `models --gaps` was given a `--base-url` (the remote path cannot be reconciled with the local model root) |

## Studio unsupported-node list

`nodes_unsupported` in `manifest()` is the set of ComfyUI nodes the engine v1 explicitly does not take (merged
checkpoints, LoRA loading, ControlNet, TAESD, tiled encode/decode, upscale/refine, etc.). The Studio-side
translation table reports `node_unsupported` on a hit; the engine does not take the node and does not quietly
drop it either.