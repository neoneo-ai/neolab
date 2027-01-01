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

## Routes

| Method | Path                           | Success return                                   |
| ---- | ------------------------------ | ------------------------------------------ |
| GET  | `/engine/health`               | `{ok, device, cuda, vram_free_mib, session, families, out_root, yield_watch}` (`out_root` = the artifact root: the client side uses it to locate on which machine and at which path `metrics.png` / `artifacts` land; `yield_watch` = the resident yield-to-the-card convention, `null` = no watcher started; see "Idle yield-to-the-card for the resident service") |
| GET  | `/engine/manifest`             | Family capability matrix (the UI's source of capability truth)              |
| GET  | `/engine/models`               | `{models: [...]}` model index (LoRA / TE / VAE entries carry `engine_family`; see "LoRA family identification" and "TE / VAE family identification") |
| POST | `/engine/image/generate`       | 202 + job snapshot                             |
| POST | `/engine/image/batch`          | 202 + job snapshot (`kind="batch_image"`): one job carries N shots (`prompts[]` 1..8), shared parameters identical across the batch, only `prompts[]` / `seeds[]` / the `refs` group vary per shot; condition/sampling/decode each load once, settle once (see "Image batch") |
| POST | `/engine/video/generate`       | 202 + job snapshot (`kind="video"`)           |
| POST | `/engine/video/batch`          | 202 + job snapshot (`kind="batch_video"`): one job carries N shots (`prompts[]` 1..8), shared parameters identical across the batch (they go into the session cache key), `prompts[]` is the only per-shot variable; on the batch path the TE encodes everything once, the DiT stays resident throughout, decoding drops it once, settle once (see "Batch video output") |
| GET  | `/engine/jobs`                 | `{jobs: [...]}` sorted by creation time             |
| GET  | `/engine/jobs/{job_id}`        | Job snapshot                                   |
| POST | `/engine/jobs/{job_id}/cancel` | Job snapshot after cancellation                           |
| POST | `/engine/session/load`         | 202 + job snapshot (`kind="preload"`): pre-load a resident session (same serial queue as generation; see "Preloading and readiness probing") |
| POST | `/engine/session/unload`       | `{unloaded: true}` release the resident weights            |
| POST | `/engine/dry-run?kind=image\|video\|batch_video` | The resolve-time ledger before enqueueing (**does not enqueue, does not occupy VRAM, does not read the card**): shares the same resolve chain as generate (`from_dict → resolve_* → validate*`), with identical rejection codes and verbatim messages; before burning VRAM it decides whether family / capability bits / quantization form / sampling pairing / the reference surface / the frame grid pass |
| GET  | `/engine/continuation/record` | `{record_id}` finished-video name → continuation record id (`null` = no record / evicted; records live on disk, not in memory, so an engine restart does not affect them; see "Continuation chain") |

## Command-line entry (`neolab`, the agent tool surface)

A second face of the same contract: the command line **adds no capability**, it only does argument assembly,
transport selection, job polling and exit codes.
Generation logic still goes through the `EngineAPI` facade / the `/engine/*` routes → a shot produced by the command
line is the same as one produced in-process or by the desktop client.
Implementation: `src/neolab/core/cli.py` (family-neutral: no family names, no role vocabularies; the R1 guard scans it).

Three ways to invoke it (the same `cli.main`):

| Form | Command | Prerequisite |
| --- | --- | --- |
| console script | `neolab image --prompt ...` | The package is installed (`pip install -e .[gpu,test]`; after adding `[project.scripts]` to `pyproject.toml` you must **reinstall once** for the exe to appear) |
| module entry | `python -m neolab.core image --prompt ...` | The package is on `sys.path` (editable install, or `$env:PYTHONPATH='src'`) |
| run the file directly | `python src\neolab\core\cli.py image ...` | Same as above (a substitute for `python -m neolab.core.cli`) |

### Subcommands

| Subcommand | Action | Local (no `--base-url`) | Client (with `--base-url`) |
| --- | --- | --- | --- |
| `image` / `video` | Enqueue + poll to a terminal state | ✅ | ✅ (`--detach` = enqueue and return immediately) |
| `plan [image\|video]` | Capacity-decision preview: the dry_run resolve ledger + per-entry tier decisions (the same decision functions as at load time; it predicts but does not block requests; no loading, no enqueueing) | ✅ (the decision side reads the real card) | → `plan_local_only` |
| `models` / `manifest` / `health` | Queries | ✅ | ✅ |
| `models --gaps` | Catalog gap scan (per family: how many items are missing / how many GB) | ✅ | ❌ `gaps_local_only` |
| `jobs` / `job` / `cancel` / `unload` | Jobs and sessions of the resident service | ❌ `client_mode_required` | ✅ |
| `download` | Model acquisition (catalog-driven local download: resumable transfer + verification + placement) | ✅ (local only, no EngineAPI built) | — (no `--base-url`) |
| `provenance` | Read the request embedded in the artifact (provenance): `--save` writes a request-body file that can be fed straight back to `--request` | ✅ (local only, no EngineAPI built) | — (no `--base-url`) |
| `knobs` | The full knobs table: environment variables + CLI parameters + defaults + this machine's actual values (see everything in one place; `--scope` takes one tier, `--set-only` shows only what is set) | ✅ (local only, no EngineAPI built, does not touch the GPU) | — (no `--base-url`) |
| `preload` | Pre-load family weights into a resident session (poll to a terminal state; `--detach` only enqueues) | ✅ (local cold-load baseline) | ✅ (warm up the resident service) |
| `serve` | Start the engine HTTP service (delegates to `server.main`, conventions unchanged) | ✅ | — |

The job table and resident sessions live in the **resident service process**: a one-shot process cannot see them, so
these four explicitly require `--base-url`.

### Output and exit codes

stdout is **always exactly one JSON document** (one line; `--pretty` indents by 2); `--progress` progress lines and
diagnostics go to stderr; `--traceback` is what puts the stack into `details.traceback`. The first three envelope
fields = `command` / `transport` / (local) `device` and `out_root`, or (client) `base_url`.

Success:

```json
{"command":"image","transport":"local","device":"cuda","out_root":"E:/studio/data/output",
 "ok":true,"job":{…作业快照…},"metrics":{…指标，…/engine/jobs/{id} 逐字…},
  "artifacts":["E:/…png"],"wall_seconds":12.3}
```

Rejected / job failed / unreachable (`code` is passed through verbatim from the engine side, untranslated):

```json
{"command":"image","transport":"http","base_url":"http://127.0.0.1:8765",
 "ok":false,"code":"quant_file_mismatch","message":"…,"details":{"form":"plain"}}
```

| Exit code | Meaning |
| --- | --- |
| 0 | Success (including a successful `--detach` enqueue) |
| 2 | Rejected before enqueueing: family / capability bits / quantization form / paths / parameter out of range / self-contradictory CLI arguments (argparse itself is also 2) |
| 3 | Job terminal state `failed` / `cancelled`: `code` takes the snapshot's `code`, or `job_failed` / `job_cancelled` if absent |
| 4 | `--timeout` reached: **cancellation has been sent to the job** (`details.last_status` gives one last look) |
| 5 | Transport-layer failure: unreachable `engine_unreachable` / malformed response body `engine_response_invalid` |
| 130 | Ctrl-C: **cancellation has been sent** |
| 1 | Unexpected exception (`code=internal`, `details.exception` gives the exception name) |

### Parameter surface (flags and request-body fields are the same contract fields)

- Request-body base legs (pick one of three, **mutually exclusive**): `--from artifact` (the provenance embedded in
  the artifact; see "Provenance embedding"), `--request body.json` (`-` = stdin), `--request-json '{…}'`; per-field
  flags override any base leg (**a flag is explicit intent**). The CLI runs `schema.from_dict` once before
  enqueueing; the local and client transport legs share the same enforcement (client mode does not send garbage).
- Generation, shared: `--prompt` `--negative` `--family` `--size 1024x576` `--seed` `--steps` `--cfg` `--sampler`
  `--scheduler` `--shift` `--model role=name` (repeatable) `--lora path[:strength]` (repeatable,
  strength split at the **last** colon so Windows drive letters do not break it) `--out-prefix` `--out-name`
  `--quant` `--check-determinism`.
- `--dit` `--te` `--vae` are **shorthand slots for the public roles**, equivalent to `--model role=path`; when both
  are written for the same role, **the shorthand slot wins**. Family-specific roles (`video_vae` `audio_vae` `tae`
  `upscaler` `first_frame_vae` `adapter` `vdn_stage`) have no shorthand slot and always go through `--model`; the
  legal roles are in that family's `manifest` `roles`, and going outside the role table = an explicit engine-side
  rejection (`model_role_unknown`). `vdn_stage` is a **directory role** (the resolve target = an official release
  directory; `resolve_model` accepts is_dir; relative names are only looked for among the direct candidates in the
  role directory).
- Shared by image and video: `--attn` (the attention implementation; legal values are in that family's
  `attn_modes`), `--step-cache` / `--step-cache-threshold` (TeaCache inter-step caching; legal values are in that
  family's `step_cache_modes`; threshold 0 = fall back to the family default tier).
   Image only, additionally: `--ref` (repeatable) `--ref-method` `--ref-resolution` `--residency` `--dit-residency`.
   Video only, additionally: `--frames` `--fps` `--tae` `--upscale` `--two-pass` (two-pass refinement; requires
   `capabilities.two_pass`; the v1 route `simple` / first pass 8 steps / target canvas %64, route enforcement lives
   in the family's `check_two_pass_route`) `--no-audio`
   `--first-frame` `--last-frame` `--keyframe-noise` `--ref-image/--ref-video/--ref-audio` (each repeatable),
   `--plato-key` (the Plato Keys donor TE projection calibration key; requires the family's `plato_keys` capability
   bit, conventions in `docs/plato_keys.md`).
   A subcommand only declares the fields that exist in its own contract (the video side has no
   `--residency`/`--dit-residency`: `VideoRequest` has no such fields; the image side has no `--plato-key`:
   `GenerateRequest` has no such field).
- Run control: `--timeout` (seconds, 0 = unlimited; **covers the whole shot's wall clock**, including queueing and
  loading) `--poll` `--progress` `--detach` (requires `--base-url`) `--dry-run` (local resolve + validation, does
  not enqueue and does not occupy VRAM) `--brief` `--pretty` `--traceback`; local additionally has
  `--device auto|cuda|cpu` (auto = look at `torch.cuda.is_available()`), `--out <artifact root>`; the client
  additionally has `--base-url` `--header K=V` (repeatable) `--http-timeout`.
- `--sim-vram-mib N` (`image` / `video` / `plan` only, local only): the CLI explicit parameter for the simulated VRAM
  capacity verification knob `NEO_VRAM_SIM_MIB` → precedence = **explicit parameter > env > unset**; it does not
  enter the request contract (client mode rejects it explicitly with `sim_vram_local_only`; the serve scenario keeps
  using the env). Semantics and conventions are in the "Session reuse" section (used-preserving clamping, simulates
  decisions only and not physics, illegal values fail explicitly with `residency_unsupported`).
- The `plan` subcommand: its request surface is the same as `image` / `video` (the union of the image/video flags,
  kind comes from the positional argument defaulting to `image`, cross-kind mixing is explicitly rejected by schema);
  the output = `resolved` (byte-for-byte the same source as `--dry-run`) + `decisions` (per-entry tier decisions and
  reasons under simulated-knob clamping: budget advisory / streaming tier / partial budget / residency tier
  prediction). The decision side reads the real card (same level as `health`); it neither loads nor generates nor
  enqueues.
- `--quant` omitted = ask the family side for the factory tier (`registry.family_of_request` locates the family +
  `families.base.default_quant_for` reads the factory piece's quantization facts, same source as resolve-time
  enforcement). A family-location failure **does not silently switch tiers**: it rejects explicitly and asks for
  `--quant` (client-mode location reads the **local** model root, and the message says so).
- `--brief` only strips debug evidence of the "per-token trajectory / sigma tables / per-segment timing ledger /
  session load details / per-entry LoRA injection table" kind (the `lora` `targets/baked/bypass/unmapped` counts are
  kept), and explicitly prints `metrics_brief: true` + `metrics_dropped: [...]`; **by default nothing is trimmed**
  (criteria and the debug surface are given in full).
- In client mode the artifact paths you get are **those of the server machine**: `out_root` in `health` is the
  artifact root.

### How to choose between the two legs

- A one-shot image, done when it finishes = give no `--base-url` (in-process engine, VRAM is released automatically
  when the process exits). The **cost** is re-loading weights every time: do not insert an `unload` mid-way through
  the desktop client's image generation, and do not use a one-shot process as a service.
- Attaching to an already-running engine (`neolab serve` or Studio's resident desktop engine) = give `--base-url`:
  reuse the resident session and cache, and you can `--detach` and then check back with `job`.

```powershell
neolab health
neolab manifest --family=<族id> --pretty
neolab models --role=dit --limit=5
neolab image --prompt "… --size 1024x1024 --steps 8 --brief
neolab video --prompt "… --frames 39 --first-frame E:\refs\a.png
neolab image --from reports/engine/engine_x.png                   # 复跑：产物内嵌 request 打底
neolab image --from reports/engine/engine_x.png --seed 999        # 改一位再来（flag 覆盖打底腿）
neolab provenance reports/engine/engine_x.png --save r.json       # 导出 request（可改后 --request 回放）neolab serve --host 127.0.0.1 --port 8765          # 另开终端
neolab image --base-url http://127.0.0.1:8765 --prompt "… --detach
neolab job <job_id>
```





## Request body (`POST /engine/image/generate`)

| Field               | Type    | Default     | Description                                              |
| ------------------ | ------- | -------- | ------------------------------------------------- |
| `prompt`           | string  | required     | Empty = `request_invalid`                            |
| `family`           | string  | `"auto"` | `auto` = reverse-resolve the family from the weights header                   |
| `negative`         | string  | `""`     | Requires the family's `negative_cfg=True`                      |
| `width` / `height` | int     | 1024/576 | Must satisfy the family's latent alignment (otherwise `size_not_aligned`) |
| `seed`             | int     | 0        |                                                   |
| `steps`            | int     | 25       | 1..150; the UI's factory tier comes from the family's `sampling.default_steps` (krea2 8 / qwen21 25 / minimax_h3 8) |
| `cfg`              | float   | 1.0      | Within the family's `cfg_min..cfg_max`                        |
| `sampler`          | string  | `"euler"`| Must be within the family's `sampling.kernels`                  |
| `scheduler`        | string  | `"simple"`| Must be within the family's `sampling.schedulers`               |
| `shift`            | float   | null     | null = the family's factory shift                             |
| `models`           | dict    | `{}`     | role -> relative model file name                            |
| `refs`             | list    | `[]`     | Reference image paths; requires `edit_multi_ref=True`            |
| `ref_method`       | string  | `"index_timestep_zero"` |                             |
| `ref_resolution`   | int     | 1024     |                                                   |
| `lora`             | list    | `[]`     | `[{path, strength}]`, strength ∈[-2,2]; requires `lora=True` |
| `out_prefix`       | string  | `"engine"`| Artifact file name prefix                                   |
| `out_name`         | string  | `""` (empty = default name) | An explicit artifact file name (2026-12-23): accepts only a bare file name (path separators / traversal = `request_invalid`); a missing extension is filled in with the default name's; a collision increments `_2`/`_3` → it never overwrites |
| `check_determinism`| bool    | false    | Bitwise self-check via a double forward pass on the first step (factory **off**: the previous default was on = an extra first-step forward pass per shot for the self-check). Turning it off changes no numerical trajectory; self-verification requires passing `true` explicitly |
| `attn`             | string  | `""` (empty = the family's first available tier) | Legal values are within the family's `attn_modes` (qwen21 = `flex`/`segmented`; krea2 consumes none = only `flex`; minimax_h3 = `flex`/`flex_fused`/`sage`/`sol`, default takes the first available tier = **flex** (native SDPA; flex_fused long sequences are not accepted, sage long sequences have a numerical fallback, both must be chosen explicitly); see "Attention backends (flex / flex_fused / sage / sol)") |
| `step_cache`       | string  | `"off"` | TeaCache inter-step caching tier: legal values are within the family's `step_cache_modes` (outside the table = `step_cache_unsupported`); `"tea"` requires a threshold > 0 (neither the request nor the family can supply one = `step_cache_threshold_invalid`) |
| `step_cache_threshold` | float | 0.0 | Inter-step cache threshold (0 = fall back to the family's `step_cache_default_threshold`; the higher it is, the more aggressive the step skipping → cheaper but rougher) |
| `quant`            | string  | `"int8"` | DiT load tier: legal values are within the family's `quant_formats` (krea2 = `int8`/`fp8`/`nvfp4`, qwen21 = `int8`/`bf16`, minimax_h3 = `int8`/`int4`/`w4a8`/`w6a8`/`nvfp4`/`bf16`) |
| `residency`        | string  | `""`     | Conditioner tower residency tier (a policy bit, purely load/residency, no numerical change): `""` = the tier declared by the family, `"off"`/`"cpu"`/`"vram"` = an explicit request; outside the table = `residency_unsupported`. The session downgrades automatically according to free VRAM (vram→cpu→off); the **landed tier** is in `metrics.te_residency` |
| `dit_residency` | string | `""`   | Pre-decode DiT landing tier (the same vocabulary and the same downgrade chain): `""` = `FamilySpec.dit_residency`; the **landed tier** is in `metrics.dit_residency`, freed/resident bytes in `dit_freed_bytes`, and the pinned buffer bytes for the CPU tier in `session.host_shadow_bytes` |


The vocabulary lives in the family declarations; the core does not write out the vocabulary: `attn`/`quant` outside
the family declaration = `attn_unsupported` / `quant_unsupported`.
`quant` must also match the quantization form of the weight file, and the source of the form is the **header**
(`registry.quant_form_of`: int8 code + layer table / `.weight_scale` / `.weight_scale_2` / `.weight_s_rel`); the
markers in the file name are only a fallback when the header cannot determine the form, and they take no part in
family determination;
a mismatch = `quant_file_mismatch` (details carries `header_form`). `int8`/`fp8`/`nvfp4` hang the quantization codes
straight onto the GEMM; `bf16` is the tier **exclusive to plain pieces with no quantization facts** → requesting it
for a coded piece also yields `quant_file_mismatch`: the code can already hang straight on, and dequantizing would
only double the size for one bf16 forward pass. The whole point of quantization is saving size; if it can hang
straight on, do not expand it.
`minimax_h3` additionally supports explicit `w4a8` / `w6a8` request tiers; `int4` is retained as the old grouped
quantization umbrella tier, and all three grouped header forms map to it; explicit tiers are validated against the
set of header forms, native int8 companion layers are allowed, and there is no silent tier switching.
W4A8/W6A8 share `AsymW4A8Int8Layout`, with the logical width restored from the `s_rel` group count and `group_size`;
the `int4` umbrella tier can mount grouped/int8 mixed files, and other mismatched mixed quantization forms are
rejected explicitly.
`nvfp4` straight-mounting requires a Blackwell (sm_100+) fp4 core; requesting it on a non-Blackwell card
= `quant_unsupported` (no silent dequantization: dequantizing 12.1B to bf16 is on the order of 24 GiB). `nvfp4`
installs the **activation-side on-the-fly quantization (W4A4)** fast path when loading
(`quant/mount.py:enable_nvfp4_activation_quant`, pinned onto `aten.mm`/`addmm`/`linear`): the same convention as
ComfyUI's nvfp4 forward pass, 0.913 s/step on a real machine at the same size (8.93 s/step without the fast path).
The ComfyUI repack `model.diffusion_model.` prefix is normalized by the same rule across the three paths → signature, cfg reverse-resolution and loading (the prefix is stripped only when every key carries it).
The load-time transient is independent of the `quant` tier (the quantization codes hang straight on throughout, no
dequantization); see the load-transient conventions in the "Stage machine and role contract" section.

An unknown field = `request_field_unknown` (not ignored, not silently dropped).

## Attention backends (flex / flex_fused / sage / sol, optional kernels for minimax_h3)

The `attn` tier vocabulary lives in the family's `attn_modes` (in priority order); the core only accepts against the
declaration. When the request leaves `attn` empty, the family's **first available tier** is used (`default_attn_for`;
minimax_h3 = `flex`; flex_fused/sage/sol are explicitly selectable tiers). Beyond the native SDPA tier, minimax_h3
(the pi-H3 family) has two optional attention kernels —**both depend only on `comfy-kitchen` (a pinned hard
dependency, listed in `constraints/gpu-deps.txt`), no new package install needed**; the pip `sageattention` is an
optional enhancement, not a requirement.

| Tier | Kernel | Dependency | Load/forward actions |
| --- | --- | --- | --- |
| `flex` | Native best backend (cuDNN preferred, hot sub-kernel `NEOLAB_MINIMAX_HOT_PATH`) | None (PyTorch native) | **Default tier** (native SDPA; 2026-12-12 long-sequence 768x1024/1344 accepted cleanly on a real machine) |
| `flex_fused` | Native SDPA + comfy_kitchen `rms_rope_split_half_` (per-head RMSNorm + split-half RoPE fusion; block-gated residual `rms_adaln`/`addcmul`) | comfy-kitchen (pinned) + CUDA | At load time, swap the fused processor into `transformer_blocks` + `token_refiner.refiner_blocks`; **an explicitly requested tier** (long sequences not yet accepted, not the default) |
| `sage` | INT8 dense SDPA, dual kernel path: pip `sageattention>=2.1.1` present -> diffusers native sage backend (`attention_dispatch`); absent -> `comfy_kitchen.int8_attention` (SageAttention2 style: signed INT8 Q/K/V + block-Hadamard rotation) | comfy-kitchen (pinned); pip `sageattention` optional | pip path: zero changes on the model side, `attention_backend("sage")` context switches the backend; ck path: at load time swap the engine's own int8 processor into `transformer_blocks` + `token_refiner`; **an explicitly optional tier** (long sequences currently have a numerical fallback, not the default) |
| `sol`  | `comfy_kitchen.sol_attn` block-sparse attention (arXiv 2607.24027, CUDA sm_80+) | comfy-kitchen (pinned) | At load time, swap the engine's own sol processor into `transformer_blocks[2:]` (the pi-H3 model card recipe: the first 2 blocks stay dense); the condition prefix rows take the exact sink path |

- **The fused version is a separate parameter tier**: only `attn="flex_fused"` takes the `rms_rope_split_half_` fused
  forward; the default flex is unaffected. Long sequences are not yet accepted (2026-12-12 real machine produced a
  white frame); enable it only through an explicit front-end choice.
- **Kernel path selection** (sage): the pip path is preferred (zero changes on the model side, already-verified
  existing behavior); when the pip package is absent, fall back to
- **Kernel path selection** (sage): the pip path is preferred (zero changes on the model side, already-verified
  existing behavior); when the pip package is absent, fall back to
  the comfy_kitchen INT8 kernel. The currently effective path self-verifies in `hot_path_status()["sage_kernel"]` and
  `stats.dit.attn_kernel` (`native` / `pip-sage` / `comfy_kitchen-int8` / `comfy_kitchen-sol`).
  Both families' kernels use an INT8 quantized carrier internally (quantization loss relative to dense bf16); tier
  selection is a quality/speed trade-off, with no silent switching.
- **Install conventions for the pip `sageattention` optional enhancement**: 2.x is not on PyPI (`pip install
  sageattention` can only resolve to the old 1.x at ≥.0.6) → on Windows install the prebuilt wheels from the
  `woct0rdho/SageAttention` releases (pick by torch/CUDA, and triton-windows is also needed); on Linux build
  `thu-ml/SageAttention` from source.
  Not installing costs you nothing: the sage tier uses the comfy_kitchen kernel, and the sol tier is unrelated to
  installation.
- **sol no longer depends on lakonlab**: the old LakonLab processor path is retired → its `lakonlab.models`
  initialization chain hard-depends on mmcv 1.x (`mmcv.utils.Registry`), which cannot be installed on Windows +
  Python 3.13; the comfy_kitchen kernel only needs sm_80+ (an RTX 5090/sm_120 is measured in place). sol parameters:
  tau=1.0 (the model card recipe); the condition prefix rows = the contiguous head of the packed sequence
  (`num_text + n_cond_v + n_cond_a`, text + anchor/reference rows), which the family supplies per shot during
  sampling via `sol_sink`; a processor missing the sink context = an explicit rejection `sol_sink_missing`, no silent
  run without a sink (the condition rows would get sparsified).
- **Probing two tiers**: the manifest passthrough uses **cheap probing** (`find_spec` / package metadata / kernel
  availability, without triggering a heavy import; the `FamilySpec.attn_probe` hook filters `attn_modes` → only the
  tiers that actually run in the current environment are passed through, and the front end lays out options
  accordingly;
  sage = pip package present OR ck int8 kernel available, sol = ck sol_attn kernel available); the request-side
  enforcement uses **authoritative probing** (the sage pip path goes through diffusers
  `_check_attention_backend_requirements`, which also catches installed-but-import-failing / too-old versions).
- **No silent downgrade**: explicitly requesting sage/sol while the environment cannot supply it = `attn_unsupported`
  (details carries the reason / the missing package name), enforced twice → `validate_request` (before enqueueing) +
  `load_assets` (the preload path) → no wasted weight loading, no sneaky fallback to dense.
- **Session reuse**: the cache key includes `attn` → sol / sage(ck) models (processors swapped) and flex /
  sage(pip) models do not reuse each other (changing tier = unloading and reloading the whole session).
- **Test hooks**: `NEOLAB_MINIMAX_ATTN` can force a specific tier (not in the request contract); forcing also cannot
  run an unavailable tier (the same enforcement as validate). `NEOLAB_MINIMAX_HOT_PATH=0` only turns off flex's
  native hot sub-kernel and does not affect explicit sage/sol requests.
- Encapsulation lives in `parts/h3/attn.py` (probing + `apply_sol_attn` / `apply_int8_attn` + `sol_sink`); sol's DWD
  pixel refiner (`parts/h3/dwd.py`) does not take sparse attention this cycle (it keeps padded SDPA, consistent with
  the dwd.py porting notes), and sage/sol only affect DiT attention during sampling.

## LoRA injection (a general capability, not an image mode)

The engine only knows the table `lora: [{"path": ..., "strength": 1.0}]`, and **there is no mode field in the request
contract**: outpaint / head swap / body swap = a LoRA set + reference order + a prompt template + (optionally) a
prepared image, all composed by the caller out of general primitives. The source-side evidence: the workflow of
`face_swap` and `body_swap` is byte-for-byte identical to the base multi-reference edit (2232B, identical node set),
differing only in `config.json`'s `loras` and `default_prompt`; `identity_swap` has no `loras` at all (it uses PE
expansion, not LoRA).

- **Entries**: `path` is required (absolute path), `strength` ∈[-2, 2] (the source side's `LoraLoader` window);
  `strength = 0` = skip injection. LoRAs are not bound to reference images → a style LoRA + pure T2I is a legal
  combination.
- **Key forms**: all three of `.lora_A/.lora_B`, `.lora_A.default/.lora_B.default` and ComfyUI-native
  `.lora_down/.lora_up` under the `diffusion_model.*` prefix are accepted; the Krea2 side additionally accepts bare
  `.A/.B` (the local `krea2DepthControlnet_v10` tier) and kohya's flattened `lora_unet_blocks_0_attn_wq` form.
- **Alpha rule**: when `<base>.weight.alpha` exists (flattened writers use `<base>.alpha`), `scale = alpha / rank`;
  **when there is no alpha key, `scale = 1.0`** (all three of the local outpaint / head swap / body swap LoRAs lack
  an alpha key).
- **The LoKr form (Krea2, LyCORIS's Kronecker decomposition)**: `<base>.lokr_w1` + `<base>.lokr_w2` is the direct
  form, ΔW = `kron(w1, w2)`, and w1's rows/cols × w2's rows/cols must match the base weight shape entry by entry
  (43 shots, 11008 pairs locally, all hit).
  **The `.alpha` key on the direct form does not participate in scale** → on the source side `calculate_weight` only
  has a `dim` when w1/w2 are reconstructed from `_a/_b`; on the direct form `alpha_eff = 1.0` — `scale = 1.0 × strength` (local alphas are often large numbers like 1024.0; folding them alpha/rank by the LoRA
  convention would amplify the injection strength by an order of magnitude). Only the `_a/_b` decomposition form has
  `alpha / rank`, and the source side's two paths disagree with themselves (bake's `dim` is overridden by the w2
  branch = rank_b; the forward bypass prefers w1_b = rank_a): the engine mirrors the source per path, computing both
  `scale` (bake) and `scale_bypass` (bypass) and putting them into `metrics.lora.entries`, without inventing a third
  rule.
  `lokr_t2` (Tucker decomposition; the source only uses it for conv, and Krea2's backbone is all Linear with no conv
  target) and `lokr_factor` (the source's `LoKrAdapter.load` does not read this key at all) =
  `lora_form_unsupported`, not silently swallowed.
- **Two injection paths (dispatched per entry by base weight type)**: quantized weights (int8 convrot / fp8 / nvfp4
  `QuantizedTensor`) take the **forward bypass** → the base GEMM is bitwise unchanged, and the low-rank branch is
  added in bf16 on the activation side (the source side's `sd.py:145 load_bypass_lora_for_models` is exactly the path
  used for quantized weights); plain weights (bf16 dequantized tiers) take **bake** (`W += (scale · B@A)`, with ΔW
  computed in fp32). Bake is not permanent: each modified old weight goes into the restore table of `release_loras`,
  and is restored bitwise after sampling (under session cache reuse the next shot with `lora=[]` must not inherit the
  previous one; the cache key includes the LoRA fingerprint, see the lifecycle below). Permanent bake exists only in
  `parts/h3/lora.py:bake_lora`, reserved for offline scripts (`scripts/spike/m2_m4_heartbeat.py`), not in the engine
  path.
- **Fused layers**: the LoRA B for `img_mlp.gate_up` is split into two injection entries, `gate_layer` / `proj`,
  sharing the same A (unique to 2.1; Krea2's `mlp.gate/up/down` are three independent ones, with no split in two).
- **The Krea2 key table** (`parts/krea2/lora.py`, measured against the full local LoRA directory's headers: 177
  shots with a signature hit = 133 fully mapped + 43 LoKr + 1 non-LoRA, zero shape mismatches): all three writers are
  normalized to backbone keys — native `diffusion_model.*`, diffusers repack `transformer.*`, kohya flattened `lora_unet_blocks_0_attn_wq`, plus
  bare `.A/.B`. The repack's `time_embed.linear_N` / `txt_in.linear_N` are **1-based** (`linear_1`→`tmlp.0`,
  `linear_2`→`tmlp.2`; `txt_in.linear_1`→`txtmlp.1`, `linear_2`→`txtmlp.3`); folding them as 0-based would misalign
  whole regions.
  `txtfusion.0/.1/.2` are dual-key weights (`txt_norm`+`txt` / `img_norm`+`context` / `out`+`out_bias`), and a LoRA
  that trains only half injects only its own half. The LoKr base key (the `<base>` in `<base>.lokr_w1`) goes through
  the same normalization, the same key table (an off-table tail likewise yields `lora_target_unsupported`).
- **Lifecycle (P2/P3 hard conventions)**: injection may only happen in the family's `apply_loras` (before sampling),
  and hook release may only happen in `release_loras` (after sampling, in a `finally`) —**no injection at load
  time**: injection at load time would persist across requests via the session cache, so the next shot with
  `lora=[]` would silently inherit the previous shot's LoRA. The paired hooks are enforced by the stage machine
  `StageRunner.sampling` (image and video share one path; the media side does not call hooks directly; a family
  missing a hook = `capability_unsupported`, the core does not guess "no hook means run without LoRA"). The session
  cache key includes the LoRA fingerprint, so a session with LoRA is not shared with one without; hook release is a
  bitwise restore (both the forward bypass and whole-weight overrides go into the restore table).
- **`metrics.lora`** = `{targets, baked, bypass, unmapped, forms, entries}`: `targets` = the number of base weights
  injected into, `baked` / `bypass` = the number of entries on each of the two injection paths (quantized weights go
  through the forward bypass, bf16 bases through bake), `unmapped` = LoRA keys that map to no base weight, `forms` =
  the distribution of forms (`lora` / `lokr`), `entries` = per-entry injection detail (param/source/rank/scale/fused/
  form/mode).
  With no LoRA it is an all-zero empty table (produced by the stage machine's `lora_stats_empty()`; the media side
  does not build the empty table itself).
  On the MOSS side `forms` is the **writer tier name** (`diffusers` / `kohya` → the MOSS backbone has no LoKr
  target), and it additionally supplies two detail lines: `segmented` (the number of entries whose row slices landed
  in a fused weight) and `sources` (the list of this shot's LoRA file names).
- **The prepared image is not in the engine contract**: outpaint pad/scale is a caller-side tool (`pad_for_outpaint` /
  `scale_to_total_pixels` / `outpaint_canvas` in `core/image_prep.py`), and the result is passed into `refs` as the 1st
  reference image.

## Request-surface plugins (general slots, `FamilySpec.plugins`)

Distillation adapters and VDN stage-dmd patches are both **role-surface plugins** → the request surface is
`models.<role>` / `--model role=<name>`, not the `lora` entry table. A family declares a `PluginSpec` table
(`families/base.py`): a role + `check`/`apply`/`release` hooks + an empty-ledger shape (`stats_empty`).
The stage machine iterates over the declaration table → before loading, `validate_plugins` calls `check` in declared
order (pairing validation, the family injects its own knowledge: dit default names / variant determination), then
`apply` in declared order → sampling → `release` in reverse order in a `finally`;
the ledger lands in `metrics.<role name>` (no request = a `stats_empty` empty ledger page, no hidden state). The
plugin table does not enter the manifest (outside the `FamilySpec.to_dict` whitelist). Adding a new plugin surface =
a family declares one PluginSpec + a plugin module carries the request-surface rules, with zero changes to the core
mechanism (the core has zero plugin vocabulary). The two sections below are each one instance.

## Distillation adapter (pi-H3, `pi_flow` scheduler)

The MiniMaxH3 family's few-step distillation adapter (pi-Flow v2, `Lakonik/pi-H3` 1.5, in two tiers: non-DWD and the
DWD pixel refiner) → an injection surface separate from LoRA: adapter = rank-64 LoRA (forward bypass) + whole-weight
overrides (AdaLN/output head), and the request surface is the **role** `adapter` (`models.adapter` /
`--model adapter=<name>`), not the `lora` entry table.

- **Pairing discipline (enforced before loading, all explicit rejections, no silent downgrade)**:
  - The `pi_flow` scheduler only holds when an adapter is present (the few-step sigma table has no basis for the base
    model); with an adapter: `scheduler=pi_flow`, `steps ∈{2, 4}`, and `shift` must be the factory tier (12) — the adapter was distilled on this cell, and changing the cell is outside the convention;
  - The base must be a **pruned tier** (a header fact: `adaln_t_table` lookup + the AdaLN input dim == the table
    rank; the local `minimax_h3_fl2va_pruned_int8_convrot.safetensors` is the one tier) → a standard backbone =
    `adapter_base_not_pruned`;
  - The ref2va variant and full reference inputs (refs) are both rejected → the adapter only trained the
    text/first-frame/last-frame condition surface.
- **Sigma table** (`core/sampler.py:pi_flow_sigmas`, bitwise convention = LakonLab `FlowEulerODEScheduler`,
  Apache-2.0): raw `linspace(1.0, 0.5/(n-0.5), n)` → shift(12) → append 0 at the end; the audio table uses the core's
  existing `time_shift_sigma(12…)` chain (mathematically identical to shift3 applied separately to the same raw
  grid, enforced by a golden-value test).
- **Loading** (`parts/h3/adapter.py`): two phases (validate the full key set / shapes / format first, then mutate; on
  failure zero residue);
  LoRA goes through the forward bypass (the base GEMM bitwise unchanged, no alpha key → strength = 1.0, the same
  semantics as peft's `alpha=rank`), override dtype follows the target parameter + a restorable state table; the
  lifecycle follows the same discipline as LoRA
  (`apply_adapters` → sampling → `finally release_adapters`, session reuse: the next shot without an adapter returns
  to the base). The expected key set = 357 keys (300 LoRA + 57 overrides); extra or missing keys =
  `adapter_keys_mismatch`.
- **Pruned backbone** (`parts/h3/pruned.py`): pruned pieces swap submodules in place on the standard backbone (a lookup
  embedder + rank-8 AdaLN, no silu), with no forward fork; `adaln_t_table` lands as a separate fp32 buffer.
  The pruned tier also runs without an adapter (the backbone stands alone; the `reuse` acceptance leg enforces this).
- **`metrics.adapter`** = `{file, lora, overrides, scale}`; an empty table with no adapter
  (the family plugin module `minimaxh3_adapter.py:adapter_stats_empty()`).
- **Acquisition**: `neolab download minimax_h3 --role adapter` (dual source ModelScope/HuggingFace
  `Lakonik/pi-H3`, landing in `loras/pi_h3/pi_h3_1_5_{2,4}step_adapter.safetensors`, sha256 pinned,
  the source entry's `dest_name` resolves the HF subdirectory generic basename collision); license = MiniMax H3
  Community License (same convention as the H3 weights; local runs are OK).
- **Capability bit**: `capabilities.distill_adapter` (passed through in the manifest); the `adapter` role lives in the
  family's roles table.
- **Catalog identification and relabeling** (`registry.adapter_family`, 2026-12-08): adapter files live in the same
  directory as LoRA files (`loras/`); `list_models` takes shots that miss every LoRA signature (ComfyUI / kohya key
  forms) and additionally runs the family's declared `adapter_detect` signature (pi-H3 native block-path keys,
  mutually exclusive with LoRA key forms); on a hit it relabels that row's `role` to `adapter` and puts the family id
  in `engine_family` → otherwise the adapter would forever fall into "unrecognized LoRA" and the front end's adapter
  role cell would be empty. Three exits, in the same shape as `lora_family`: zero hits -> `adapter_family_unsupported`,
  multiple hits -> `adapter_family_ambiguous`; the cache key carries an `adapter:` namespace. Relabeled rows
  additionally carry an `adapter_variant` field (`phase1` / `dwd`, judged by the family's `adapter_variant` hook,
  positive determinations only) → Studio's D7 pre-receipt show/hide (dwd is incompatible with TAE / upscale) consumes
  this, with `validate_request` remaining the authoritative enforcement.
- **The manifest passes through the pairing tier**: `families[].sampling.steps_by_scheduler` (declared by the family's
  `SamplingSpec`, H3 = `{"pi_flow": [2, 4], "beta": [8]}`) → a scheduler present in the table is the pairing tier:
  `pi_flow` = the distillation adapter tier, `beta` = the stage-dmd patch tier (see the next section): the front end
  lays them out only when the corresponding role is selected, and folds the step counts into the whitelist;
  unselected = not laid out (the engine explicitly rejects few-step / contract schedulers without the role). The
  authoritative enforcement remains `validate_request`; this is only the manifest projection of the same rule (both
  draw on family constants from the same source).
- Not wired up: the pi-H3 1.0 variant (same mechanism; in the future it is only a catalog entry) → acceptance evidence
  in `reports/h3/pi_h3.md` (phase 1) and `reports/dwd_accept.json` (phase 2 DWD).

### DWD pixel refinement tier (pi-H3 1.5 DWD, wired up in Phase 2)

- **Artifact form**: `pi_h3_1_5_{4,2}step_dwd_adapter.safetensors` (456 keys / 3.55 GiB, all F16):
  blocks 0≥5 = the phase1 form (LoRA ×6 + adaln weight); blocks 46≥9 = 5 whole-weight override keys
  (adaln w/b + whole weights for `attn.to_out.0` / `ff.net.0.proj` / `ff.net.2`, replacing the LoRA for those four
  blocks; under an int8 base these three sites are QuantizedTensor → an explicit bf16 Parameter replacement, which the
  streaming hook type guard accepts, otherwise the override would be silently reverted to the base quantized weight);
  additionally `dwd_norm_out.linear.{weight,bias}` ×2 +
  `dwd_pixel_refiner.*` ×105 = newly built modules. The block classification is **derived from the key set**
  (`classify_dwd_blocks`), with the 46/4 boundary not hard-coded; the key-form table is built in
  (`expected_dwd_module_shapes`, not depending on config.json),
  and a mismatch = an explicit `adapter_shape_mismatch` rejection.
- **Decode branch**: the last step's `norm_out` pre-hook captures the input tuple (verified against the diffusers
  0.42.1 :660 positional call, forward unchanged) → the family-side `dwd_norm_out` converts features → refiner (the
  Sol refinement decoder, `parts/h3/dwd.py`, an expression-by-expression replica of LakonLab Apache-2.0), which **only
  goes on the card at decode time** (it stays on CPU during sampling) → affine RGB codec ∈[0,1] frames; the video VAE
  / upscale / tae are skipped; the audio path is untouched.
  `metrics.decode_meta.dwd` = `{seconds, token_grid, features_shape, pixels_shape, rgb_mean, rgb_std}`.
- **Geometry constraints**: pixels = 16 × the Sol grid; frame count ≥5 (mod 17) → latent frames ≥2 (mod 5)
  (124 frames ≥37 latent frames ≥124, `FRAMES_TO_TRIM=3`); decode pixel geometry → the request =
  `dwd_geometry_mismatch`; a half-missing features/refiner = `dwd_incomplete` (no silent fallback to VAE decoding).
- **Rejection surface**: D7 → DWD is incompatible with `upscale>0` / `tae`: `validate_request` reads the file header to
  determine the variant and **rejects explicitly with `request_invalid` before loading** (rather than wasting tens of
  GB of weight loading); the ref2va / full-reference rejection is the same as phase1.
- **The int8_convrot DWD variant is not collected**: ComfyUI key names + a quantized refiner, fidelity unverified — out of scope, the catalog lists no entry (encountering one = `adapter_unsupported`).
- **Ledger**: `metrics.adapter` = `{file, lora: 138, overrides: 73, scale, dwd: {module_keys: 107, capture_hooks: 1}}`
  (all 456 keys accounted for = 276 LoRA A/B + 73 overrides + 107 newly built module keys).
- **Acquisition**: catalog `minimax_h3/adapter_dwd_{4,2}step` (dual source `Lakonik/pi-H3`; landing in
  `loras/pi_h3/`, sha256 pinned → the ModelScope mirror's sha256/size reconcile with HF per shot).
  License = MiniMax H3 Community License (weights) + LakonLab Apache-2.0 (expression-by-expression code replica).

## VDN-H3 runtime patch (stage-dmd hybrid attention, `beta` scheduler)

The MiniMaxH3 family's 8-step contract runtime patch (VDN-H3 stage-dmd; ported from the ComfyUI-VDN-H3 plugin,
Apache-2.0 v1.5.2) → windowed attention + a linear branch in a hybrid block, **merge-only** (bypass / activation-space
addition is not ported: the stage-dmd tier is measured to diverge). The request surface is the **role** `vdn_stage`
(a directory role: `models.vdn_stage` / `--model vdn_stage=<directory name or absolute path>`, under `vdn/` in the
model root), with the same lifecycle discipline as the adapter (`apply_vdn` → sampling → `finally release_vdn`,
unhooking in reverse order).

- **Pairing discipline (enforced before loading, all explicit rejections, no silent downgrade; `validate_request` +
  `vdn_pairing_violation`)**:
  - Sampling contract: `sampler=er_sde` + `scheduler=beta` + `steps=8` + the factory shift (12) — the distillation trajectory is calibrated only on this cell; **bare er_sde/beta (with no vdn_stage) = an explicit
    rejection outside the acceptance surface** (the same discipline as pi_flow's "a few-step cell has no basis for the
    base");
  - Mutually exclusive with the pi-H3 adapter (both touch the adaln/weight path, and stacking them is unaccepted);
    mutually exclusive with LoRA (the turbo adapter replaces rather than stacks a community turbo LoRA → the plugin
    README's own words; v1 takes the strict reading);
  - The v1 acceptance surface is t2va style: full references (refs) / first-and-last-frame anchors / the ref2va
    variant are all rejected (VDN training only covers the t2va style layout; anchor+VDN quality = an R4 user visual
    check);
  - Base × artifact pairing is chosen by **backbone facts** (the pruned determination = a lookup buffer + the adaln
    input dim == the table rank): a pruned dit → `adapters/turbo_pruned_curve_fl2va` is required (the standard turbo's
    adaln input dim 2688 does not match the pruned rank-8); a standard dit → `adapters/turbo` is required. A missing
    artifact = an explicit rejection at the directory-level pre-check (rather than wasting a weight load); deep pairing
    (the branch's 800 keys / the adapter key set / shape arbitration) is in `load_vdn_stage` (phase one).
- **Sigma table** (`core/sampler.py:beta_sigmas`, bitwise convention = ComfyUI `beta_scheduler`, arXiv 2407.12173):
  `1-linspace(0,1,n,False)` → `rint(beta.ppf(·,0.6,0.6)·999)` → de-duplicated indices into the same shifted 1000-step
  table → append 0 at the end; ppf is a pure implementation (a regularized incomplete beta continued fraction +
  bisection, zero scipy), and a golden test pins ComfyUI's measured values (the 8/50-step tier indices agree bitwise,
  and the table values differ from the float32 reference by < 1e-6). The audio table reuses the core's
  `time_shift_sigma(12…)` chain.
- **Loading** (`parts/h3/vdn.py`, two phases): phase one `load_vdn_stage` (an mtime-stamped cache) does full
  validation with zero mutation → spec/transform fields, the branch key set + shapes versus backbone arbitration, the
  adapter key set versus targets expansion, and A(r,in)/B(out,r) shape arbitration; the pruned pairing's
  `turbo_pruned_curve_fl2va` (ComfyUI's fused format, no adapter_config, manifest-driven) undergoes a **bitwise lossless**
  inverse conversion (qkv block-diagonal three-way split + a reconstruction check as a backstop against "silent loss" /
  the fc1 half-swap inverse / the refiner root change) + a lookup sha256 anchor + `diff_b` → bias addition (pruned
  linear has bias=True and the forward passes it straight through → fold into the weight domain, with the bias shadow
  reusing the weight shadow mechanism). Phase two `attach_vdn`: the VDN processor × 50 blocks +
  lazy merge hooks —**weights are never persistently mutated** (materialized per block per access: QT dequantize +
  Σ scale·B@A → a bf16 shadow; the post-hook restores the original reference → constructive zero residue, stronger than
  snapshot restoration).
- **Memory ledger (the user's machine conventions)**: the net CPU increment = the adapter resident at ~1.1GB (BF16 =
  the on-disk dtype, promoted losslessly to fp32 on the GPU during access); the big item (the 32GB int8 base) is the
  existing cost of the full fl2va path and is unrelated to the patch; the 4GB branch = mmap page cache (reclaimable by
  the OS). 48≥4GB is comfortable; **the mainstream machine path = pruned pairing (~22GB owned, runnable on a 32GB
  class)**. The attach-time RAM headroom gate (`ram_insufficient`: adapter + a 2GB margin; a failed probe does not
  block) turns an OOM-kill into an explicit failure.
- **The window softmax only takes exact SDPA** (plugin discipline: quantized/optimized overrides soften the output — the released model is accepted on exact local attention); full-cover (a window fully covering a short clip) = a dense
  fallback (the backbone base semantics) + the gate still in effect + the linear branch not activated (to avoid double
  counting). fast_kernels / flex backends
  are not ported (the DMD 8-step tier is measured to diverge; the plugin defaults it off for ablation only) → vendor
  dead code is never enabled, documented in `engine/vendor/comfyui_vdn_h3/VENDOR.md`.
- **Acquisition**: catalog `minimax_h3/vdn_stage` (single source HF `OpenVDN/vdn-minimax-h3`, the official 8 pieces
  sha256 pinned → large files against the LFS oid, small files reconciled per fetch; the gap criterion = the branch
  main file at 3.99GB).
  `adapters/turbo_pruned_curve_fl2va` = the pruned-pairing conversion piece (**not in the official repo**; its
  provenance is in its manifest; the bitwise lossless inverse + the table anchor are verified). Acquisition =
  `huggingface-cli download OpenVDN/vdn-minimax-h3 --include stage-dmd-step-250/*`. License = Apache-2.0 (a vendor
  subset of the plugin code); the weights follow the official repo's terms.
- **Capability bit and ledger**: `capabilities.vdn` (passed through in the manifest); the `vdn_stage` role lives in
  the family's roles table; `metrics.vdn_stage` = `{stage, branch_blocks, adapters, merge_targets,
  adapter_resident_bytes, pruned, bias_deltas, processors}`, with an empty table when there is no vdn_stage
  (the family plugin module `minimaxh3_vdn.py:vdn_stats_empty()`).
- Not wired up: the 50-step default-only (stage-b) route, ref2va/anchor quality acceptance, the int8 branch variant
  (the plugin's A/B outputs agree) = R4. Survey and evidence chain = `reports/vdn-plugin/r0-survey.md`;
  the R3 GPU acceptance (smoke / parity / all geometries) **has been run**: overall=true, 4 legs
  baseline/parity/full/standard+turbo, peak 7.2≥4.5 GiB (archived in `reports/index.md`;
  the evidence `gpu_accept_vdn.json` is not in the repo, the acceptance script is in the packaging machine's temp, and
  re-running to fill in the archive is a post-release to-do).
## LoRA family identification (`registry.lora_family`)

LoRA files have no base-model keys (keys = `<base-model weight key> + LoRA tail`), so they cannot use `family_of`'s
root-key signature. The engine adds a contract bit to families, `FamilySpec.lora_detect(keys) -> bool`
(`src/neolab/families/base.py`), implemented in each family's parts (`parts/q21/lora.py`, `parts/h3/lora.py`,
`parts/krea2/lora.py`, `parts/moss/lora.py`, `parts/z_image/lora.py`):

- **Criterion = the header's keys**: only the safetensors header is read, no weights loaded and no GPU needed. The tail
  is normalized first (stripping the `model.diffusion_model.` / `diffusion_model.` / `transformer.` prefixes, stripping
  the LoRA tail, folding numeric segments into N, removing kohya's text-tower-side keys that were trained into the same
  file), and then the family is decided by **exact match on the last segment** (substring matching collides:
  `img_mlp.gate_up` contains the substring `mlp.gate`).
- **Positive and negative dual determination**: positive = a hit on a weight name unique to this family (2.1's
  `img_mlp.gate_up`/`gate_layer`+`proj`, H3's `attn.qkv_proj`+`mlp.fc1/fc2`, Krea2's `attn.wq`/`attn.gate`/
  `mlp.gate`/`attn.to_gate`/`txtfusion`/`text_fusion`, MOSS's `layers.N.proj.{q,k,v,o,qkv,ffn_up_gate,ffn_down}` — both the dotted form and kohya's flattened form `lora_unet_layers_N_proj_q` are accepted); negative = no tail hits
  another family's keys (dual-stream `attn.add_*`/`to_add_out`, Z-Image's `attention.qkv`/`feed_forward.*`, WAN's
  `self_attn`/`cross_attn`/`ffn`, Flux's `img_attn.qkv`. Both branches must agree for families to be mutually
  exclusive → Z-Image and MOSS both use the `layers.N` prefix and their FFN naming also collides; deciding a family by
  `layers.` alone would judge Z-Image as MOSS.
- **Three exits**: `lora_family(path)` -> a family id; zero hits -> `lora_family_unsupported`;
  multiple hits -> `lora_family_ambiguous`. The core side only iterates over families that declare `lora_detect`, and
  both zero hits and multiple hits fail explicitly → no guessing, no taking the first. Results are cached in
  `reports/engine_model_families.json` (the same table as base models).
- **Identification → injection (the sole criterion for the bit being on = both hooks present)**: the signature lands
  first and the injection blade lands later is the established order → a family with `capabilities.lora` off may still
  declare a signature (identification is used to filter it out of the LoRA selector, while injection is still
  explicitly rejected by the capability bit with `capability_unsupported`). Krea2 followed this order, and MOSS's LoRA
  injection blade has also been completed (`lora_detect` first → staged evidence → `apply_moss_loras`/
  `release_moss_loras` landed → the bit turned on with the blade).
  The most recent sample to complete this order = **Z-Image (M-Z2)**: `lora_detect` has landed (139 shots measured in
  the local `F:/models/loras/zimage`: 136 judged yes, 3 judged no with the family determination not landing on
  `z_image`; across the shots judged yes, `width_mismatch` totals 0), and the injection blade has also landed
  (`apply_zimage_loras` / `release_zimage_loras`, with the split form `attention.to_q/to_k/to_v` folded per stage into
  row slices of the fused key `attention.qkv`, and both the bake and bypass paths on the same convention as MOSS's
  third blade) → `capabilities.lora=True` + both hooks present.
  The regression pinning this order = `tests/test_registry_lora_family.py::test_lora_capability_bit_tracks_injection_hooks`.
- **File names and directory names are hints, not facts**: locally measured, there are shots whose file names contain
  `...2.1...` while the key form is dual-stream, and shots sitting in a `QwenImage2511` directory while the key form is
  2.1 → family determination recognizes only the header's keys.
- **The LoRA entries in `/engine/models`**: `engine_family` for `role="lora"` entries is now a family id
  (`qwen21` / `minimax_h3` / `krea2` / `moss` / `z_image`) or `unsupported(lora_family_unsupported)`,
  no longer `n/a`; the convention for other roles is unchanged (`engine_family` = a family id or
  `unsupported(code)`).
  One exception: a shot where the LoRA signature has zero hits but the `adapter_detect` signature hits (a pi-H3
  natively-named distillation adapter) is relabeled to `role="adapter"` (see the "Distillation adapter" section) and no
  longer carries `unsupported(...)`.
  **The family cache is CWD-relative** (`reports/engine_model_families.json` relative to the current working
  directory): once a new family signature lands, the stale caches at each entry root (the engine root / the `studio`
  root / `studio/app`) must be explicitly refreshed, otherwise the panel keeps reporting "unrecognized".
- **This one shot is the sole authority for "which family this LoRA belongs to"**: Studio's edit page pins outpaint /
  head swap / body swap to this LoRA's shot (`/studio/caps`' LoRA row carries `family`). Picking the first family by
  capability bit would pin the wrong one — locally krea2's `capabilities.lora` is true (`edit_multi_ref` turned off 2026-12-25: Turbo few-step tiers do not eat
  reference tokens, and with references the frame fills with noise; the reference surface goes through qwen21), while
  those three files sign out as `qwen21`, so pinning to krea2 would produce an explicit `lora_family_*` from the core.
- **Cost**: the signature only reads the header; 750 local LoRA shots are fully judged in 2.4 s (`list_models` does it
  as a side effect while scanning the disk).

## TE / VAE family identification (`registry.te_family` / `vae_family`)

TE (the text encoder) and VAE also have no base-model keys, but they **have complete shapes**: family determination
uses the family declarations' `te_detect(shapes) -> bool` / `vae_detect(shapes) -> bool` (contract bits in
`src/neolab/families/base.py`), implemented in the parts (`parts/qwen3vl/te.py`, `parts/h3/te.py`,
`parts/q21/vae.py`, `parts/h3/vae.py`, as `te_signature` / `vae_signature`):

- **Criterion = the header's shape, not the key-name tail**: quantization variants of the same family (fp8/int8/nvfp4)
  change key names but not shapes — TE is tiered by hidden/ffn/layer count and whether a visual tower is present (4B 2560/9728 + 36 layers, 8B
  4096/12288 + 36 layers, 32B truncated to 50 layers 5120/25600); the VAE goes by conv channels (`conv1 = 2z`),
  latent channels z, whether `downsamples/upsamples` are one-level or two-level nested, and the
  `quant_conv`/`post_quant_conv`/`dec_in_proj` shape dissection.
- **The criterion = load compatibility, not "provenance"**: a passing signature means this family's `load_*` can hold
  it. The 16-latent-channel q1 anatomy is shared by three lines → Wan2.1 / Qwen-Image 1.0 / Krea2 (the same VAE
  lineage; `Krea2-HD-vae` and `qwen_image_vae` are key-for-key isomorphic) → so they are all judged `krea2`; only the
  64-latent-channel, two-level-nested 2.1 anatomy is unique.
- **Negative markers** (all measured locally and put into tests): text-only Qwen3-4B/8B and the VL text tower are
  **isomorphic but have no visual tower**; the `model.language_model.*` prefix (the transformers v5 layout) is not a
  key `map_te_key` recognizes; a full 64-layer 32B (not the truncated 50 layers); the wan2.2 VAE (conv1=96); the flux2
  VAE (quant_conv 64); the music3 vocoder (`dec_in_proj` 64 channels) → none of them hit anything.
- **Three exits** (the same shape as LoRA): `te_family(path)` / `vae_family(path)` -> a family id;
  zero hits -> `te_family_unsupported` / `vae_family_unsupported`; multiple hits ->
  `te_family_ambiguous` / `vae_family_ambiguous`. The cache is the same table as for base models/LoRA
  (`reports/engine_model_families.json`), but the keys carry a `te:` / `vae:` namespace → the same path can give
  different answers along the "base model family" and "conditioner family" dimensions, and a bare path key would cross-
  contaminate them.
- **The cache only recomputes when there is no record**: `family_of` / `te_family` / `vae_family` / `lora_family`
  return directly on a cache hit, and old entries are **not automatically recomputed** after a new family lands — weights judged `unsupported(...)` before it landed keep carrying the old answer.
  A real-machine failure (2026-12-01): after MOSS's three blades landed, 7 local MOSS DiT + 5 MOSS LoRA shots were
  still `unsupported(...)` in the Studio-side `reports/engine_model_families.json`, so the UI said "this family has no
  DiT it can eat / no default model found". The re-scan convention =
  `host/src/core/model_families.ts:clearFamilyCache` (the old reference:
  `studio/app/neostudio/model_families.py:clear_family_cache`; by default it clears only the `unsupported(...)` batch
  and does not touch recognized signatures) + the next `list_models` re-landing the true values per shot.
- **Three traps in the refresh convention** (measured 2026-12-01; the MOSS TE/VAE rows got stuck exactly on these):
   1. **Which file is being cleared**: `model_families.clear_family_cache` writes to Studio's own root
       (`studio/app/reports/…`), while the server side consumes the one **relative to the process CWD**
       (`studio/reports/…`) → running it from the root directory will not clear the one the service reads.
       (The Node host has already closed this trap: `applyEngineEnv()` pins `NEO_ENGINE_CACHE` to the data root before
       spawning the engine subprocess, and the first entry of `clearFamilyCache`'s candidate list (`cacheCandidates`)
       is the one the engine actually reads.)
   2. **Re-scanning in the same process is the same as not scanning**: `registry` reads the cache into memory at
      import time, so after clearing the file, `list_models` in the same process writes the **old in-memory values**
      back into the file. Clearing and scanning must be split across two processes.
   3. **An empty string is also a sticky value**: the default cleanup only touches `unsupported(...)`, and empty
      values like `vae_kind: -> ""` will not be recomputed
      (the real-machine `flux2-vae_small` kind has stayed empty, so the UI's image/video/audio candidate cells cannot
      filter it out).
      To re-land everything, delete the whole file and re-scan (`list_models` rebuilds it); after deleting and
      re-scanning at the three local roots (the engine root / the `studio` root / `studio/app`) = 911 rows, 17 rows
      signing as `moss` (7 dit + 5 lora + 3 te + 2 vae), and 9 rows with `vae_kind=image`.

## The in-process memo for `list_models` (2026-12-03, the root cure for the desktop client's "initialization is slow")

Negative determinations not sticking to the read side (`_cached_positive`) are **necessary**, but the cost measured on
the desktop client is exposed: among the 911 weights under `F:\models` there are 343 negative signatures, of which
**51 are DiT** → each of them re-reads the header on every catalog request (one `header_shapes` call with a
`.comfy_quant` layer table takes 0.6~0.7 seconds), so one `/engine/models` = thirty-odd seconds. Studio's model panel
and the home-page card popups pay this every time, and they run inside the aiohttp event loop = the whole screen
stalls along with it.

- **The memo convention = do not re-judge the same fingerprint** (not "negative determinations become sticky"):
  `list_models` first does a `scan` + per-file stat to compute the fingerprint, and on a hit returns the previous
  catalog rows directly (a shallow copy, so caller-side field mutation does not pollute the cache).
- **Four fingerprint elements**: the model root + the whole library's weight files `(path, mtime_ns, size)` + the
  signature cache file `(mtime_ns, size)` + the registered family set (plus the `detect` bit). A new weight landing,
  a cleared signature cache, a newly registered family, or a changed model root → the fingerprint changes immediately
  and per-shot re-judgment happens as before → none of the three traps above is broken, and "throwing a shot into the
  model directory must be visible" is not allowed to wait for a restart.
- **Cost**: the fingerprint = one disk scan + per-file stat (measured: 2742 files, 0.15 s); a memo hit no longer reads
  a single header.
  On a miss (first scan / fingerprint change) the per-shot header cost is paid as before → the Studio side has a
  catalog-level cache and non-blocking reads to cover the first scan (`listingCached` in
  `host/src/core/model_families.ts`, so the scan does not hang on the event loop; the old reference is `listing_cached`
  and `run_in_executor` in `studio/app/neostudio/model_families.py`).
- **The quantization form is persisted** (the `qform:` namespace): `quant_form_of`'s determination (including `plain`)
  is written into the same signature cache and reused across processes, so a first scan after a process switch no
  longer re-reads that batch. An unreadable result = an empty string that is **not persisted** (an empty string means
  "could not read"; persisting it would stick it into a fact, the same convention as trap 3 above). Signatures are
  accounted per path = a file rewritten in place only updates after a re-scan (the same as the `shapes` signature).
- Criteria = `tests/test_registry_list_models_memo.py` (no re-read on the same fingerprint / a copy handed over / new
  weights and mtime changes re-judge immediately / clearing the cache and registering a new family re-judge
  immediately / `qform:` persisted and an empty string not persisted / the `detect` bit not shared).

- **Real enforcement at resolve time (the difference from LoRA)**: LoRA only identifies (the injection capability bit
  is enforced separately), while conditioners are enforced per role in `registry.resolve_models` → a resolved
  TE/VAE anatomy that is not this family's = `component_family_mismatch` (details carries `role` / `family` /
  `detected` / `file`). A wrongly installed conditioner would otherwise only blow up at load time (shape/key mismatch);
  failing early gives you the family name rather than a stack trace. `tae` / `upscaler` are not in the enforcement
  table (`COMPONENT_ROLE_KIND`) and are resolved as usual.
- **The TE/VAE entries in `/engine/models`**: `engine_family` for `role="te"` / `"vae"` / `"audio_vae"` is now a
  family id or `unsupported(te_family_unsupported | vae_family_unsupported)`, no longer uniformly
  `unsupported(family_unsupported)`; `tae` / `upscaler` remain `n/a`.
  The selector can filter conditioners by this column (quantization/fine-tune variants of the same anatomy are all
  under the same family).
- **The VAE shape kind** (the `vae_kind` contract bit): the image VAE (the q1/q21 lineage) returns `"image"`; H3's dual
  VAE returns `"video"` (`quant_conv 48 -> post_quant_conv 24` + a transformer decoder) / `"audio"`
  (`dec_in_proj 2048 -> 32` + a vocoder head). The VAE entries in `/engine/models` carry a `vae_kind` field
  (unrecognized = empty string, non-VAE roles = empty string) → the selector relies on it for the video/audio candidate
  cells; distinguishing by file name = a hint, not a fact.
  `registry.vae_kind_of(path)` is the exit for this field (the cache key carries a `vae_kind:` namespace).
- **Cost**: only the header is read (no weights loaded, no GPU needed); `list_models` does it as a side effect while
  scanning the disk and lands the cache.

## Model acquisition (`neolab download`) and the gap catalog

The single source of truth for the model gap catalog = `src/neolab/core/catalog/models.json` (v2, read by
`core/catalog.py`; Studio reads the same copy after resolving through `engine_link`, with no separate copy kept).
Catalog entries declare: the family id (bit-for-bit consistent with `families.base.FAMILIES`), the role, the
model-root-relative directory `category`, the primary/alternate file names `files`/`alt_files`, `sources` (dual source
ModelScope `resolve/master` + HuggingFace `resolve/main`, with the HF endpoint swappable for a mirror; an entry's
`source` as a string = single source and as a list = mirrored sources merged → repo/path/sha256/size_bytes shared
across sources and expanded into per-source entries at load time, and a mirror divergence = write two entries each
pinning its own); an empty `path` = only the repo is recognized (an engine-exclusive repack piece), acquisition lands
a `repo_only` status with repo guidance and does not invent a direct file link. v2 optional fields:
source entries may carry `sha256` / `size_bytes` (backfilled by measurement, `tools/backfill_catalog_hashes.py`).

```
neolab download <family> [--role ROLE] [--all] [--source modelscope|huggingface]
              [--hf-endpoint URL] [--token T] [--force] [--dry-run] [--quiet]
```

- **Triggered only by an explicit command**: image/video generation never acquires automatically → a missing model
  errors explicitly (`model_not_found` / `model_required`, with `details.catalog` carrying acquisition guidance: which
  of the public dual sources can stand in + the suggested command).
- **Default acquisition surface**: all required entries for that family; `--all` also covers optional entries; `--role`
  a single role.
- **Placement**: `MODEL_ROOT / category / source file name` (the repo name is kept verbatim and not renamed → renaming
  would lose the reconciliation of "which piece this file actually is in the repo"; when it differs from the kernel's
  factory name, pass `--model role=<name>` explicitly for image generation). The placement must be inside the model
  root and its first-level directory must be among that role's `ROLE_DIRS` resolve directories, otherwise
  `catalog_invalid_dest` (a catalog typo is rejected explicitly, rather than landing somewhere unresolvable).
- **Resumable transfer**: `<name>.part` + `<name>.part.meta.json` (url/total/etag/done), with URL and ETag checked
  before resuming; a mismatch = the remote file changed, so clear it and re-download; on completion, atomically replace
  the official name, leaving no `.done` marker file (done = the official name exists and its size/hash matches).
  Network-class failures retry 3 rounds (backoff 5s × round number).
- **Verification**: a source with `sha256` -> verified on completion (a mismatch = the `.part` is renamed `.bad` to
  preserve the scene, `checksum_mismatch`, not silently deleted); with no hash -> reconcile against `size_bytes` /
  Content-Length.
- **Disk**: reconcile remaining space with `shutil.disk_usage` before download (only reconciled when the total size is
  known), and if insufficient = `disk_full` (leaving a 512MB margin, so as not to fill the disk and affect other
  writes).
- **Switching sources is an explicit decision**: a direct-connection failure = `download_source_unreachable` (exit code
  5) + a proxy/mirror hint, with no automatic source switching. `NEO_NO_ACQUIRE=1` = the acquisition master switch is
  off (`acquire_disabled`).
- **Environment variables**: `NEO_MODEL_ROOT` (the model root, same source as the registry; the CLI `--model-root`
  explicit parameter takes precedence over it, and the default = the derived `<repo root>/models`, created
  automatically), `NEO_HF_ENDPOINT` (the HF endpoint/mirror), `HF_TOKEN` / `MODELSCOPE_TOKEN` (per-source token
  fallbacks; `--token` is not echoed into the output).

The gap scan (CLI side) = `neolab models --gaps` (local mode only → the absolute paths in the rows have to be
reconciled against a local model root): per family, how many items are missing / how many GB / whether the required
ones are missing (`engine_family_ready` = whether the kernel recognizes this family; the data determination does not
read the header). The hit criterion = file name (primary or alternate) + directory, the same convention as the
desktop gap panel and `model_catalog.gaps`.

## GPU VRAM window (free VRAM before a GPU task, always restore afterwards)

On a 24 GiB card the engine and the local LLM service (Strata, `127.0.0.1:8080`) fight for VRAM, so a GPU task must
open a window first. The wrapper script = `scripts/harness/gpu_window.py`:

```
python scripts/harness/gpu_window.py --reserve-mib=20000 -- python scripts/harness/m6_engine_smoke.py --family=krea2 --lora=...
python scripts/harness/gpu_window.py --perf -- python scripts/harness/m6_engine_smoke.py --family=krea2 --size=1024x1024 --steps=20 --lora=... --baseline
python scripts/harness/gpu_window.py --dry-run -- python scripts/harness/lokr_gpu_check.py
```

- **Two unload ports, do not confuse them**: `POST :8765/engine/session/unload` only releases the engine's resident
  weights (no auth); the Strata-side `POST :8080/unload` is the one that returns the LLM's whole VRAM block to the
  card.
- **The Strata control-port contract** (`Authorization: Bearer <key>` + `Content-Type: application/json` + a body,
  and the request must not carry an `Origin` header → its `_own_page` treats "no Origin" as a non-browser before
  letting it through):
  `GET /metrics` (the new schema no longer carries `engine.vram_free_mib` / `expert_cache_mib` / `vram_elastic`; only
  `live.state` can be read as window state, and restoration verification always goes through the `/v1/vram` response
  body, not depending on `/metrics` fields),
  `POST /v1/vram {"reserve_mib": N|null}` (elastic return; `null` = back to the startup reservation),
  `POST /unload[?wait=s]` (200 `unloaded|not loaded` / 409 `busy`),
  `POST /load` (200 `loaded` / 503 + `Retry-After`). The key is taken from `--api-key=` > env >
  `%LOCALAPPDATA%\Strata\launch\*.json`.
- **The gate accepts only `torch.cuda.mem_get_info`** (the same source as the `probe_vram` real-time VRAM ledger).
  `nvidia-smi` is inflated on Windows (measured locally: nvidia-smi reports 1369 MiB free while the engine reports
  21767 MiB free), so it only goes into the report as an aside and is not a run-start criterion.
- **Mode conventions**: the default `auto` = **full unload** (`/unload` -> the task -> `/load`). Elastic
  (`--mode=elastic`) compresses the expert cache from 13 GiB down to the 1 GiB level (measured 13068 -> 1024 MiB), and
  Strata's prefill becomes noticeably slower during the window, so ask for it explicitly only when you want "a small
  window + sub-second recovery"; **performance measurement must use `--perf`** (forcing full unload: elastic residual
  allocations pollute the VRAM ledger and the step time).
  The restoration cost of a full unload: `/load` returning `loaded` in 0.01 s is **falsely fast**, and refilling the
  expert cache is measured at **145 s** (cache 6548≥2960 MiB, `vram_free_mib_after=2116`). The restoration gate =
  `/load` 200; only elastic paths with a baseline to verify against judge the expert cache as refilled to ≥0% of the
  pre-window value (`cache_refilled`); under the new schema the full-unload path lacks a baseline and is annotated
  `cache_gate=unavailable` (no fake PASS, and no hard failure for it). `--keep-down` skips restoration when running
  multiple rounds.
- Restoration happens in a `finally` (the LLM must be re-loaded even if the task fails); a failed restoration = a
  non-zero exit + printing the monitoring page link;
  the whole process is recorded in `reports/gpu_window.json` (free MiB before/after, MiB returned, the mode actually
  used and whether it downgraded, the task's exit code).

### Provider generalization (`--provider=strata|lmstudio|ollama|auto|none`, default `auto`)

The LLM side no longer hard-codes Strata: the window logic coordinates any local LLM through the adapter contract in
`scripts/harness/llm_providers.py` (`probe/unload/load/reserve/reserve_release/capabilities/watch`). Provider names
live only in the harness layer (R8 exempts `scripts/`); the engine core never sees provider names.

- `auto`: probe the known ports (strata:8080 / lmstudio:1234 / ollama:11434) and take whichever responds; several
  responding at once = an explicit rejection (`provider_ambiguous`, requiring `--provider` to name one, with no silent
  choice); none responding = `provider_unavailable`.
  LM Studio is probed only on :1234 (an app running without the server started does not count as an auto candidate, to
  avoid ambiguity with Strata); when named explicitly with `--provider=lmstudio` it is coordinated through the `lms`
  CLI (app-only also works).
- `none`: coordinate no LLM, force the mode to `off` (recorded in `mode_note`); the window gate and monitoring still
  run.
- **Capability probing is a load-bearing design**: `reserve()` probes per provider and never assumes. Strata's
  elasticity is an **opt-in startup parameter** (`--vram-elastic` / config `vram_elastic: true`), not an engine limit:
  when the engine was not started with elasticity, `POST /v1/vram` returns 400 ("VRAM needs an engine started with
  --vram-elastic") → `reserve=unsupported`; the same engine started with elasticity returns 200 ok (measured
  2026-12-16: shrink 2.08 s / recover 2.57 s, whole-card used ≥0.7 GiB by NVML, see section D of
  `reports/llm_providers/evaluation.md`) → probing automatically marks it `supported`, and the same code path walks the
  whole elastic flow, with **zero code changes** in both directions (pinned by `tests/test_llm_providers.py`). LM
  Studio / Ollama have no runtime VRAM scaling → always `unsupported`.
- **Explicit fallback, no die and no silence** (P1.4): `--mode=elastic` on an engine that does not support elasticity
  falls back to full unload, with the code `reserve_unsupported_fell_back`; when the engine's floor is below the
  requested reserve it lands `reserve_insufficient_fell_back` and falls back. Both go into the report
  (`reserve_fell_back` / `mode_used`) and to stderr.
- Control plane (measured 2026-12-15): Strata REST :8080 (Bearer key, `/metrics /unload /load /v1/vram`);
  LM Studio REST :1234 for inference only, with the control plane = the `lms` CLI (`load/unload/ps`); Ollama REST
  :11434 (`/api/tags /api/ps`) + the `ollama stop` CLI (no REST unload port; a request auto-reloads).
- The startup-time VRAM cap is another lever (`strata launch --set vram_reserve_mib=N`, deducted by the engine before
  sizing): measured to pay off at 256K context (a 12 GiB reservation → the engine keeps 12407 MiB, 146 tok/s; 16 GiB — a cache floor of 344 MiB, 68 tok/s; 16 GiB + `--mtp off` ≥8.4 GiB used and the engine keeps 16513 MiB, 67 tok/s),
  but at 1M context it is punched through by runtime allocations (evidence in `reports/llm_providers/`). The runtime
  `/v1/vram` and this startup-time cap are not the same source.
## Job snapshot

`id, request, status, stage, step, steps, family, created, started, finished, artifacts, metrics, code, error`

- `status`: `queued / running / succeeded / failed / cancelled`
- `stage`: `queued / load / condition / denoise / decode / done`
- Image failures (`image_nonfinite`, `image_flat`, `internal`) land in the snapshot's `code`/`error`, not in the HTTP
  status code → generation is asynchronous.

Key `metrics` fields: `family, grid, tokens, shift, quant, attn, sigmas, trajectory, step_seconds, mean_step_seconds,
first_step_bitwise, peak_bytes, condition_seconds, cond_cache_hit, stage_seconds, spans, timing_log, load_counts, promote_counts, residency,
te_freed_bytes, te_residency, te_pinned, dit_freed_bytes, dit_residency, dit_pinned,
dit_load_mode, te_load_mode, dit_resident_blocks, dit_total_blocks, image, png, png_bytes, latent_shape, lora, session`.
`session.stages` is the per-stage VRAM ledger, with the same stage names for image and video (see the "Stage machine
and role contract" section below):
`dit_load / condition_load / condition / [lora_apply] / sampling / decode_load / decode`,
with an extra `streams` inside `sampling` on the video side. The old stage names `sampling_load` / `stepN` are
deprecated.
Each snapshot carries `t` (seconds relative to **this shot's start point**): `metrics.stage_seconds` is exactly the
difference between adjacent `t` values, giving per-segment wall clock (same-name stages accumulate), and the `stepN`
ticks every 5 steps during sampling also go into this table. **"How many seconds the load took" no longer relies on
inference.**
Each start point is zeroed by `session.start_job()` (called by the image/video entry points) → with consecutive shots
in a resident session the stage names repeat, and without zeroing the previous shot's duration would be folded into
the next one (measured as `dit_load` accumulating to a false 300 s).
`load_counts` = the per-role load count in this session (**accumulated across shots, not zeroed**: on consecutive
reuse the 2nd shot should show 0 increments; if the DiT goes +1 per shot that is empirical proof of "re-reading from
disk every shot"),
`promote_counts` = the number of times CPU-resident roles were promoted back to the card, `residency` = each role's
landed tier (`vram`/`cpu`).

A running snapshot already carries partial ledgers (live readings on the monitoring page, without waiting for the
previous shot to finish): every tick's progress
`progress(stage, step, total[, seconds])` (the fourth field = this step's wall clock, given as soon as a step
completes) copies `stage_seconds` / `spans` / `load_counts` / `promote_counts` / `residency` / `resident_bytes` /
`peak_bytes` into `job.metrics` (`api._publish_live`), and `step_seconds` / `mean_step_seconds`
are appended per tick (`api._progress_cb`). The terminal-state metrics are overwritten wholesale by the runner → the
shape is unchanged, only the timing at which it is provided.

### Per-segment timing ledger (`spans` and `timings.jsonl`)

`metrics.stage_seconds` is the difference "between snapshot and snapshot", and the two segments **releasing a role /
clearing the cache pool** used to fall into the "wall clock → sum of stages" residual. As of this version the stage
machine stamps spans directly at the boundaries, with the same names for image and video:

| span | Meaning |
| --- | --- |
| `load.dit_load` / `load.condition_load` / `load.decode_load` | The load wall clock for that group of roles |
| `condition` | The family's `condition` (TE encoding + reference image preprocessing) |
| `release.te` | Placing the conditioner tower according to `te_residency` (unload / drop to CPU / keep on the card) |
| `lora.apply` / `lora.release` | LoRA attach / detach (only appears when the request carries LoRA) |
| `sampling` | The sampling segment (the same convention as `stage_seconds.sampling`) |
| `release.dit` | Placing the DiT according to `dit_residency` before decode |
| `trim.pool` | Clearing the cache pool before decode (`session.trim_pool`) |
| `decode` | The decode segment |

- Shape: `metrics.spans = [{"name": "...", "seconds": 0.0}, ...]`, **appended in order of occurrence**;
  abnormal segments are recorded too (so the failing shot shows "which segment it got stuck in"), and same-name
  segments are not de-duplicated (per-step / per-occurrence entries are all kept).
- On-disk: each job appends one line to `<out_root>/timings.jsonl` → an explicit `NEO_TIMING_LOG` makes it land in
  that file, and the path is written back into `metrics.timing_log` (the monitoring page displays it verbatim).
  One line = `at / job / kind / family / wall_seconds / condition_seconds / mean_step_seconds /
  step_seconds / settle_seconds / stage_seconds / spans / peak_bytes / load_counts /
  promote_counts / resident_bytes / request(shape)`.
- **No prompt text, reference image paths, or LoRA file names are recorded**: the ledger must stay small and be
  pasteable whole; the complete request is embedded in the artifact metadata (see "Provenance embedding").
- A write failure only lands one warning and the job still succeeds (the ledger is a ledger, not the artifact);
  `timing.py` imports only the standard library and does not drag GPU libraries into the startup chain.

### Per-window VRAM telemetry (`NEO_VRAM_TELEMETRY=1`, off by default, `core/vram_telemetry.py`)

One job = one telemetry window (the `api` execution body is wrapped whole: execution → settle), and a 0.5 s background
thread **only samples, zero policy** (it does not block, downgrade, or touch allocation). The report goes into
`metrics.vram_telemetry` (`--brief` strips it) + appends one line to the `<out_root>/telemetry.jsonl` ledger
(`NEO_TELEMETRY_LOG` can override the destination; a write failure only warns).

- Ledger: driver free min/max and the total, allocator sampled peaks plus `peak_*`/retry/OOM counts, WDDM
  local/nonlocal budget and usage (peak / number of budget changes / number of over-budget samples; Windows only, and
  an unreadable value = `status="unavailable"` with the rest of the ledger as usual), host commit/physical available
  min, process working-set peak and page-fault delta.
- Reading convention = the **raw** `torch.cuda.mem_get_info` physical truth (it does not go through the
  `NEO_VRAM_SIM_MIB` clamp → the simulation knob belongs to the decision side, while telemetry records real physics);
  any read failure goes into `errors` (capped at 8 entries, de-duplicated),
  and the window closes as usual → telemetry never crashes the job.
- Uses: measuring and calibrating the `STREAM_MARGIN_MIB` / partial K budget initial values, Tier C baselines, and
  prerequisite data for doctor (borrowing the pattern from FreeVideo's `sampling_memory.py`, Apache-2.0, implemented
  in this repo's own style).

### Real-time timing log (stderr, `core/perflog.py`)

`spans` / `timings.jsonl` are **after-the-fact** ledgers; locating "which segment this shot was slow in" should not
require finishing the run and then opening JSON. `perflog.PerfLog` prints the same ledger **in real time** to stderr
(the convention that stdout is always exactly one JSON is unchanged), with one line stamped as each stage closes; key
policy decisions and resource occupancy go through the same channel:

```
[neolab] job=<id> stage=<segment name> seconds=<this segment's wall clock> peak_mib=<VRAM peak at stamping> t=<seconds relative to the start>
[neolab] job=<id> stage=<segment name> resources alloc_mib=... reserved_mib=... free_mib=... peak_mib=... t=...s
[neolab] job=<id> strategy=<decision name> <k>=<v> ... t=<seconds relative to the start>
```

- The line protocol shares the same channel and the same `[neolab]` prefix as the CLI's `--progress`; each line is one
  write+flush, so multi-threading (the service process's queue thread / the aiohttp event loop) does not interleave.
  Keys whose value is None are skipped (an absent criterion → a criterion of 0).
- The `stage=` names are the same ledger as `spans`: stage-machine boundary segments (`load.dit_load` / `condition` /
  `sampling` / `decode` / `settle` ...), the media core's post-processing segments (`post.write_mp4` /
  `post.save_latents` / `post.video_stats` ...), and family-internal segments (`family.load.te` /
  `family.condition.text_embeds` / `family.decode.video_vae` / ..., stamped by the family via
  `timing.span(options|assets, "<name>")`).
  `Timing(perf=...)` mirrors one line whenever it records a span → the ledger and the log are two exits of the same
  ledger.
- Job-level lines: `job.start` (with `queue=` queueing seconds and kind/family/quant/attn, with t0 aligned to the
  enqueue moment), `job.done` (whole-shot wall clock + family/steps/frames), `job.failed` (error code + one sentence).
- **Strategy lines** (`strategy=<decision name>`, without seconds): key decisions land one line on the spot, so
  "why this path was taken" does not require digging through the ledger afterwards ）
  | Decision | Keys on the line |
  | --- | --- |
  | `load_mode` streaming-tier determination | `role` / `mode=resident\|block_stream` / `source=env\|auto\|no-cuda\|est-failed` / the criterion's numbers `est_mib` / `margin_mib` / `usable_mib` |
  | `partial_rebalance` partial residency re-clamping | `role` / `budget_mib` (usable → margin) / `resident_blocks` / `total_blocks` |
  | `residency` residency landing | `role` / `want` / `mode` (a mismatch = a real downgrade for this shot, additionally carrying `room_mib` / `need_mib`) / `freed_gib` / `pinned` |
  | `budget` VRAM budget estimate | `tier` / `predicted_mib` / `usable_mib` / `over_mib` |
  | `session_reuse` session reuse | `roles` (only landed when no role in the whole group was re-read from disk) |
  | `promote` CPU-resident promotion back | `role` / `pinned` |
  | `fragment_guard` / `pool_trim` | Only landed when actually triggered: `note` + the criterion's numbers (cached blocks / peak / pool share) |
  | `cond_cache` condition cache hit | `hit=True` |

- **Resource lines** (`stage=<segment name> resources`): the occupancy ledger at a stage boundary → `alloc_mib` /
  `reserved_mib` / `free_mib` / `peak_mib`; when there is host residency it additionally carries `cpu_resident_mib` /
  `host_shadow_mib`.
  An all-zero ledger (a session with no card) does not land a line.
- Switch: `NEO_PERF_LOG=0|false|off|no` turns it off (on by default); when off there is zero stderr output.
  A write failure (a broken stream) lands one warning and then goes quiet, without crashing the job.
- The HTTP service (`neolab serve`) additionally has a **per-request access line** (an aiohttp middleware):
  `[neolab] http <METHOD> <path> status=<n> [<ms>]`; high-frequency `/engine/health` probes do not enter the log.


### Provenance embedding (`core/provenance.py`: the request goes into the artifact metadata)

There is **no longer a sidecar `.json`** next to the artifact (retired): the complete request is embedded into the
artifact itself, so sharing / re-running / managing all revolve around a single file; metrics go through the volatile
ledgers (the response JSON / the job snapshot / `timings.jsonl` / the stderr perflog) and do not enter the artifact.

- The key name is `neolab`, and the value = a compact JSON envelope `{"v": 1, "request": {...}}` (the request is
  `req.to_dict()` verbatim);
- Carriers: PNG = a zTXt/iTXt text chunk (written with PIL's `PngInfo`, read back with `Image.open().text`);
  MP4 = a `uuid` user-data box under moov/udta (PyAV's container metadata is read-only, so injection is done as box-
  level post-processing; injection requires moov to be the last box = pyav's default layout, otherwise it gives up and
  warns and the artifact proceeds as usual);
- Reading back: `provenance.read_request(path)` → the envelope dict (unreadable / never embedded = None, never throws);
- CLI entry: `neolab image/video --from <artifact>` re-runs (a base leg, with per-field flags overriding; mutually
  exclusive with `--request`/`--request-json`, and unreadable = an explicit `request_invalid` rejection);
  `neolab provenance <artifact> [--save r.json]` for inspection/export → the file it writes follows the same contract
  as `--request`, closing the loop between export and replay;
- An embedding failure only lands a warning and does not crash the job (provenance is an addition, not the artifact — the same discipline as the timing ledger); embedding does not change pixels/frames: the PNG decodes bitwise the same
  as the non-embedded version, and artifacts from the same request remain bitwise deterministic (the determinism
  criterion is unaffected).


## Session reuse (the cache key and dynamic VRAM scheduling)

Sessions are keyed by `(family, device, dtype, weight path set, quant, attn, LoRA fingerprint, plato_key)` → the load
artifact is jointly determined by these, and missing one item would reuse the wrong weights across requests (a second
shot with a different `quant`/`attn` would simply reuse the previously loaded model; `plato_key` changes which tower
the condition role loads → the donor projection tower vs the target tower, with the empty string and absence sharing
one key).
A key change unloads and reloads the whole session; there is no partial invalidation.

The VRAM budget is an **advisory estimate, not a gate** (the dynamic-awareness version; for the comparison with
ComfyUI's loading/eviction policy see `reports/engine-core/comfyui-loading-comparison.md`): before a session's first
load, `budget_advisory` probes the real-time VRAM ledger (`info["budget_probe"]`: driver free + in-process cached
blocks + allocated/reserved), estimates by tier from the family's `budget_by_quant[quant]` (a missing tier falls back
to the `budget_peak_mib` scalar), and then adds the family hook `budget_transient_mib(options)`'s
**shape-aware transient term** (activations vary with resolution/frame count → the same concept as ComfyUI's
`estimate_memory`; the shape inputs come from options' width/height/frames and are injected on both the image and
video sides of the core;
an absent hook/None = 0, so the tier baseline is self-sufficient), and when the estimate exceeds what is available it
puts `info["budget_advisory"]` into the session (**once per session**; Studio reads metrics to render an advisory;
the key shape carries `base_peak_mib` / `transient_mib` / `shape` as separate accounts) —**it never rejects**. The
reason for not making it a gate: a static threshold cannot see other processes' occupancy, resolution-driven activation
demand, or fragmentation state; the real exit when VRAM is not enough is the runtime `vram_oom`
(structured diagnostics + a full unload, no retry).

Two pieces of runtime enforcement (the same convention as ComfyUI):
- **Fragmentation guard** (`fragmentation_guard`, two boundaries): when the in-process cached blocks
  (reserved → allocated) exceed 25% × total available, `empty_cache()` returns the segments. → For TE-first families,
  the DiT-loading boundary (`pre_dit_load`) → after the TE is unloaded the pool holds large segments cut to the old
  weight shapes, while the DiT wants segments of another set of shapes, and without returning them reserved would top
  allocated (measured without the guard: 16692 vs 13146 MiB, a 16G card would surely OOM); → the condition boundary
  (`post_condition`, after the TE is placed, before sampling) → `release_role` no longer calls `empty_cache` (a pool
  policy), and without trimming, reserved during sampling would top physical VRAM and spill via WDDM into system memory
  (q21 512² measured at 31.5GB > 24.4GB, with step time 0.08≥.6 s/step; after trimming, per leg 150.9≥7.6s /
  103.6≥6.9s, with the PNG bitwise identical, reports §7.4).
  Sub-VRAM families have self-clamping thresholds that do not trigger (krea2/z_image, so the consecutive-shot speedup
  surface is unaffected).
- **OOM backstop** (`run_guarded`, wrapping the load/sampling/decode triple): CUDA OOM = probe + the tail of the VRAM
  ledger (`memory_summary_tail`) into `details` → a full unload → an explicit `vram_oom` failure.

The estimate must be taken from **window measurements**, not guessed (the discipline is unchanged: false numbers make
the advisory lose credibility). Z-Image's tiers: the image path M-Z2
`reports/gpu_window_zimage_t2i_{int8,bf16}.json`, 832x1216 / 9 steps / CFG=1.0, with TE+DiT+AE all resident → int8 codes straight-mounted peak 13969 MiB, bf16 tier peak 19769 MiB; the family's `budget_peak_mib=21000` takes the
bf16 tier plus a 1024x1408 upscale margin. M-Z1's 16000 is a DiT-only convention (`reports/gpu_window_zimage.json`,
int8 6.48 GiB / bf16 12.14 GiB), and any change to the role surface requires re-measuring).

The VRAM policy for staged loading is declared by the family (the core does not write role literals):
`condition_roles` / `sampling_roles` / `decode_roles` decide who to load in each stage,
`te_unload_after_condition` + `release_role_after_condition` = place the conditioner tower after the condition
encoding is done (Z-Image measured to release 7.49 GiB), and `unload_dit_before_decode` +
`release_role_before_decode` = drop the DiT before decoding and then load the AE.

The conditioner tower residency tier (`FamilySpec.te_residency` + the request bit `residency`) has three tiers:
`off` = unload on the spot (the factory default, matching each entry previously); `cpu` = drop to CPU residency
(pinned preferred, promoted back to the card by `promote_roles` before the next shot reuses it → an order of magnitude
faster than re-reading the same weights from disk); `vram` = keep it on the card (the sampling-period peak has to pay
for this residency). The session **downgrades automatically** according to the margin (`vram` unaffordable → `cpu`;
a quantized piece that cannot land on CPU → `off`),
and the landed tier is written into `metrics.te_residency` → declaration and fulfillment are recorded separately.
Z-Image declares `cpu` at the factory: int8 tier TE 4.2 GiB / bf16 tier 7.5 GiB, and dropping to CPU residency keeps
the sampling-period peak from growing by a single digit (`vram` would blow through a 24G card on the bf16 tier).

The DiT before decode uses the **same set** of landing tiers (`FamilySpec.dit_residency` + the request bit
`dit_residency`): when `unload_dit_before_decode` is on, that role no longer has only the "unload on the spot"
option, and instead stays on the card / drops to CPU residency / is unloaded according to the landing tier. The
downgrade criterion uses the real free VRAM, and both the margin ledger (`residency_room_mib`) and the demand ledger
(`residency_need_mib`) go into `session.info`, with the landed tier in `metrics.dit_residency`. Z-Image declares `vram`
at the factory (kept on the card from the start):
the int8 tier at 6.3 GB is affordable during decode —**zero transfers per shot**; the bf16 tier at 11.5 GB is also
**genuinely kept on the card**
("keeping on the card" is a zero-allocation action and should not be gated by "free < resident" → that criterion only
holds for "promoting back from CPU";
measurement showed this made bf16 needlessly transfer 1.22 s per shot), and it downgrades by margin only when
**tensors actually have to be moved**.
(The decode peak is unchanged, and the next shot's pinned promotion is 0.43 s, still 20x faster than a disk re-read of
8.9≥.4 s.)
The pinned buffers for the CPU tier are kept resident and reused via the **host shadow table** in
`quant/mount.py` (`host_shadow_bytes` is accounted for), and are returned by `release_role` when the role is truly
unloaded (`host_shadow_dropped_bytes`).

Block-level streaming auto-downgrade (when VRAM is insufficient): before loading, the core sets the tier for the
family's declared streamable roles (`FamilySpec.stream_roles`, default dit/te) according to "role resident size
(header estimate) + margin vs available VRAM" → if it fits = `resident` (the whole set resident on the card, the old
behavior), and if it does not fit = `block_stream` (block groups stay in host memory and go up to / return from the
card block by block during the forward pass, with peak → one block + activations; the base is `quant/streaming.py`,
isomorphic to MiniMaxH3's always-on streaming). **The downgrade is explicitly accounted for**:
the actual tier is written to `metrics.dit_load_mode` / `metrics.te_load_mode` (`null` = this shot did not go through
the core's decision; the streaming tier may be `block_stream` or `partial_stream(K/N)`, see the paragraph below).
The interaction between the streaming tier and the residency policy: `vram` cannot be fulfilled (whether the whole set
fits is precisely the precondition for streaming) → it lands a `cpu` account with `freed` recorded as 0 (no tensors
moved, so no "saved VRAM" is claimed); the layout (resident small blocks on the card + block groups in the host + the
hook) is itself reusable state, and `promote_roles` skips the streaming tier (promoting the whole set back = all block
groups on the card, defeating the point of streaming).

partial residency (2026-12-11, starting with MiniMax-H3 int8): the streaming tier is no longer a binary choice. The
core passes `<role>_resident_budget_mib = usable_mib → margin` (the same margin convention as the gate) to the
family; the family computes real bytes per group (`resident_bytes`, not a mean over the whole set) and chooses a
resident prefix K/N, with the remaining blocks still going through the streaming hook. The ledger:
`metrics.dit_load_mode=partial_stream(K/N)`, `dit_resident_blocks` / `dit_total_blocks`;
at each job start point the core **recomputes the budget for the current shape** and `rebalance`s (downgrade first
then upgrade, with K not sticking across footprints),
and before decode `keep_role` only drops the resident subset to CPU and promotes the same subset back for the next
shot (the streaming blocks were already in the host).
A missing budget (the family does not consume the key) = conservative full streaming (the old behavior). The
controller only moves weights around and does not change the computation order/dtype
(the resident/streaming/partial three tiers are bitwise identical).
 Verification uses forced switches (not in the request contract): `NEO_DIT_STREAM` / `NEO_TE_STREAM` = `1` forces
streaming, `0` forces resident-on-card, unset = automatic. Families whose streaming is always on and self-managed (the
video families) declare `stream_roles=()` to exclude themselves from the decision.
 `NEO_<ROLE>_RESIDENT_BUDGET_MIB` (e.g. `NEO_DIT_RESIDENT_BUDGET_MIB`, integer MiB) = a forced partial
budget, overriding the "usable → margin" automatic value (the same convention at load time and at each job start
point's rebalance), used for the control experiment of "what would happen if the gate let K through"; illegal values
are rejected explicitly (`residency_unsupported`). Measured 2026-12-12 (reports/perf/
h3_video_bench_20261212-150458.json, 864x480x73 / 20 steps int8): forcing K=52 fully resident was actually slower
than the gate's automatic partial 47/52 (mean_step 2.69-2.76 vs 2.08-2.26 s, free_mib=0 during sampling, WDDM
spilling), and the three tiers' artifacts are bitwise identical by sha → the margin model's conservative position is
the performance optimum, not merely safe; do not loosen it.
 `NEO_VRAM_SIM_MIB` (integer MiB) = simulate the total VRAM (control validation on a small card, not in the request
contract): the decision side's readings for the gate / advisory / residency downgrade / pool return are clamped
preserving used (free = cap → real used, floored at 0), so a 24G card thereby walks the downgrade decision path of a
16G/12G small card; **it simulates decisions only, not physics** (allocations still land on the real card, so no real
small-card OOM / spilling occurs). Illegal values are rejected explicitly. The CLI explicit parameter
`--sim-vram-mib` (`image` / `video` / `plan`, local process level) is synonymous with that env and takes precedence
(explicit parameter > env > unset; validated at construction time) → the print surface for "which tier a 12G card would
take + the per-entry decision reasons" is exactly `neolab plan`. The cudaMallocAsync backend measured in the same
round (`PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`) does not shrink the pool (reserved 22176 vs native 22000),
free is still 0, and step time is slower and less stable (reports/perf/h3_video_bench_20261212-164817.json) → the
allocator backend is not the bottleneck of residency spilling.
The margin initial value `STREAM_MARGIN_MIB=3072` (awaiting calibration from streaming acceptance measurements; the
krea2 pilot: under an image footprint the resident-on-card DiT transient is
≥50 MiB, so the default margin is already ~12x conservative, and calibrating slopes across four families lacks a
purpose-built probe convention → stage snapshots cannot see the true mid-step peak,
`reports/perf/p2_prefetch_krea2_20261210.json` §p3_methodology_finding).

The streaming prefetch tier (`prefetch=True` or `NEO_STREAM_PREFETCH=1`, off by default, not in the request
contract): while group i is computing, group i+1's weights are DMA'd asynchronously up to the card from pinned host
staging on a dedicated copy stream (dual streams + events, borrowing the "single-block lookahead" concept from
ComfyUI WF's `model_prefetch`). **Peak → two groups of weights + activations** (one extra block group versus the
synchronous tier; krea2 measured +842 MiB → be careful on a small card before the margin includes the prefetch
term). A pure transfer optimization: the numerical path is unchanged, and the acceptance criterion = the PNG being
bitwise identical (krea2 256² measured: prefetch == synchronous == resident-on-card bitwise, with warm step time
0.98≥.59 s ≥1.66x; the first shot pays a one-off ~2 s pinned staging cold start, amortized over consecutive shots;
evidence in `reports/perf/p2_prefetch_krea2_20261210.json`).
The reason it is off by default: the gain is measured, but the peak position is not yet in the gate's margin and the
cold-start cost is not calibrated → the default value awaits a calibration batch.

Pool policy: unloading a role within a shot does **not** call `empty_cache()` (the CUDA segments are left for the next
stage and the next shot to reuse; Windows has no `expandable_segments`, and rebuilding segments per shot = `reserved`
during sampling growing to 2x and `free` going to 0),
and at the end of a shot `session.settle()` returns everything to the OS in one go (the `finally` of the image/video
entry points, reached on failure and cancellation too).
A cache-key change (different family / weights / quant) = a whole-session unload, and the pool is cleared then.

The condition cache (the family hook `condition_cache_key`, 2026-12-10 performance benchmark): the stage machine
checks the session-level cache (an LRU capped at 4, entry tensors living in host memory and promoted back to the card
on a hit at MB level in ~ms) **before** loading the condition roles → a hit skips the entire promote/encode/place
segment for the condition roles (z_image int8 measured saving ~1.05 s per shot: the warm round for consecutive shots
2.91≥.86 s, the same semantics as ComfyUI's node cache), and a miss takes the original path and writes into the
cache. The key is declared by the family and **cache correctness is the family's responsibility**: every input that
affects the condition tensors must go into the key (z_image = the TE piece + the TE quantization tier + the prompt;
carrying refs gives `None` = do not cache), and when unsure give `None`. A session changing its model set or fully
unloading (`get_assets` key change → `unload`) clears the cache, with nothing persisting across requests.
A hit is accounted as `metrics.cond_cache_hit=true` and `promote_counts` does not increment (the evidence is in the
ledger, not in a declaration); the numerical path is untouched → bitwise reproduction of same-seed artifacts
self-verifies via the PNG sha256 (probes and ledgers: `reports/perf/cond_cache_probe_*.json`,
`reports/perf/zimage_vs_comfyui_20261210.md` §3.2).


LoRA is injected only during sampling (`apply_loras` / `release_loras` as a pair, with the unhook guaranteed by the
`finally` of the stage machine's `StageRunner.sampling`); there is no injection at load time. For the convention of
`metrics.lora` in the snapshot, see the LoRA injection section above.

## Idle yield-to-the-card for the resident service (serve elasticity, `neolab serve`)

The resident service **keeps holding the card** after loading the weights into the session: when other programs (LLM
engines, other services) need VRAM there is nowhere for them to go. The yield watcher thread (`EngineAPI.start_yield_watch`,
started by `server.main`, collected by `on_shutdown`) hands the residency back when **idle**, and the caller reloads
on demand afterwards → the criteria and thresholds are all on the parameter surface, **with no environment variables**.

Parameters (the same set for `neolab serve` and `python -m neolab.core.server`; defaults are the right column):

| Parameter | Default | Meaning |
| --- | --- | --- |
| `--yield on\|off` | `on` | The yield master switch: `on` = hand it back when idle / when another program wants the card; `off` = weights stay resident and the card is never yielded |
| `--yield-idle-s N` | `60` | Yield the card after being idle for this many seconds; `0` = ignore idleness and yield only by pressure |
| `--yield-other-mib N` | `512` | Yield the card when another program's **VRAM** occupancy reaches the threshold (the baseline is taken at the moment holding starts) |
| `--yield-poll-s N` | `1.0` | Watcher poll interval in seconds (floor `0.01`) |

A non-numeric or out-of-range value = **the service does not start** (`yield_knob_invalid`, exit code 2, one stderr
line), rather than silently running with the defaults.
A non-cuda device does not start the watcher (there is nothing on the card to yield).

Criterion order = severity: `gpu_unreadable` > `idle` > `other_program_gpu` > `ram_low`.
Three disciplines (the same shape as FreeVideo §4 / plan §4.7):

- **Do not hold without a reading**: if the card cannot be read = yield immediately, rather than stubbornly holding on
  an invisible convention;
- **The baseline is taken at the moment holding starts** (the moment the queue has drained and the session has
  residency) → a drop on the card = taken by another program;
- **Always measure after yielding**: `EngineSession.yield_release` walks the gradient (`keep_role(role, off)` — `unload`), then records the ledger under the **platform (3 s with no further rise) / capped (20 s)** convention;
  unreadable = `false` for that axis, never fabricated.

**Both axes are measured, and the axis names are always `vram` / `ram`** (2026-12-16): measurement showed that
same-machine contention is on **memory** rather than VRAM (VRAM sitting empty at 21 GiB while the LLM still dropped to
3.97 tok/s, recovering to 61.56 after yielding), so the yield ledger records both axes,
and the axis names are simply `vram` / `ram` → no longer mixing host / "memory" / "VRAM" across several vocabularies:

| Axis | Fields |
| --- | --- |
| VRAM | `vram_freed_mib` / `vram_free_mib_after` / `vram_recovered` |
| Memory | `ram_freed_mib` / `ram_free_mib_after` / `ram_recovered` |

**Both axes must plateau before both are counted as returned** (either axis capping = that axis honestly recorded as
`false`); returning only one axis does not pretend both are fine.

A job in flight (`queued` / `running`) = neither yielding nor evaluating; the baseline is taken again once the next
shot drains.
Every yield lands in `session.yield_ledger` (capped at 20 entries, including failure reasons), exposed through
`session.yield` in `health`; the currently effective convention is in `health.yield_watch`.

```
neolab serve --port 8765                                  # 缺省：闲置 60 s 就让卡neolab serve --yield off                                  # 只持有，不让（独占机器时）neolab serve --yield-idle-s 30 --yield-other-mib 1024     # 紧一点：与 LLM 引擎同机常驻
```

An example `health` (the yield convention + the yield ledger, with both axes present):

```json
{"yield_watch": {"idle_limit_s": 60.0, "other_growth_mib": 512.0, "poll_s": 1.0},
 "session": {"yield": {"count": 1, "last": {"reason": "ram_low",
   "vram_freed_mib": 8, "vram_free_mib_after": 22641, "vram_recovered": true,
   "ram_freed_mib": 27171, "ram_free_mib_after": 28853, "ram_recovered": true,
   "seconds": 6.3}}}}
```

## Preloading and readiness probing (`POST /engine/session/load`)

The last link of the wizard-style "download → verify → start" flow: load the family's weights into the resident
session so the first image generation does not have to wait for a cold load. The contract is the same shape as a
generation job → enqueue 202 + a job snapshot, `kind="preload"`, on **the same serial queue** as image/video
(no VRAM contention, cancellable, visible on the monitoring page):

```json
{"family": "z_image", "models": {}, "quant": "", "attn": ""}
```

- `family` is required (`auto` would have to reverse-resolve from the DiT weight path given via `models`, the same
  path as a generation request); `models` / `quant` / `attn` follow the same vocabulary and conventions as a
  generation request, with defaults landing on the family's factory tier / the first legal attention tier (the
  quantization-facts convention of `default_quant_for`), and the landed values are written back into the job request
  and echoed in the success snapshot's `metrics`.
- The role set = the family's declared condition/sampling/decode triple → resolved paths (`ref_condition_roles` and
  `decode_role_flags` switch roles are not preloaded → preloading serves probing/first-shot generation without
  references).
  The VRAM ledger for all roles resident at once is only an advisory estimate (`budget_advisory` lands in
  `metrics.session`, not a gate; insufficient VRAM shows up as a runtime `vram_oom`).
- **Never acquires**: a missing piece = 400 `model_required` / `model_not_found` (`details.catalog` gives acquisition
  guidance). Acquisition (`download` / the Studio model page) and startup (this route) are explicitly separated → the
  same discipline as the generation path.
- The success snapshot's `metrics`: `{family, roles, quant, attn, loaded_seconds, session}` (`--brief` strips the
  `session` detail). `loaded_seconds` is this shot's load wall clock (the cold/hot difference is obvious at a glance).
- **Session-reuse alignment**: the cache key includes `quant`/`attn` (see above) → the preload tier must match the
  generation request's tier to hit reuse (reuse verified by the generation job's load count not rising). Studio's
  wizard readiness probe aligns to this convention:
  the preload echoes the resolved tier, and the probe shot submits a minimal generation with the same tier
  (`steps=1`, a minimal legal size, a fixed seed, `out_prefix="probe/…`), so job success means readiness is
  **verified**, not assumed.
- Command line: `neolab preload <family> [--model role=path] [--quant] [--attn] [--base-url]` — client mode warms up the resident service (polling to a terminal state; `--detach` only enqueues);
  local mode = a local cold-load baseline (VRAM is released when the process exits).

## Stage machine and role contract (the same one for image / video)

Image and video share the same lifecycle stage machine in `core/pipeline.py:StageRunner`. The snapshot's `stages` is
a fixed sequence of stage names (without `lora_apply` when there is no LoRA):

```
dit_load → condition_load → condition ∈[lora_apply] → sampling → decode_load → decode
```

The video side additionally stamps one `streams` snapshot inside `sampling` (the VRAM ledger of multi-stream
allocation, specific to video). Per-stage snapshots +
`resident_bytes` / `peak_bytes` make it possible to locate "which step ate up the VRAM" → a video OOM no longer needs
human timing.

**A role is a contract key declared by the family**, and the core side does not write family role names (enforced by
`test_core_has_zero_role_literals` in `tests/test_engine_pipeline.py`). Families declare in `FamilySpec`:

| Field | Meaning |
|---|---|
| `condition_roles` / `sampling_roles` / `decode_roles` | Which roles the image side loads in each of the three stages |
| `video_condition_roles` / `video_sampling_roles` / `video_decode_roles` | The same, for the video side |
| `ref_condition_roles` | The reference image encoding roles: not loaded when the request has no `refs` (no references means no VAE) |
| `decode_role_flags` | Decode role → request field name switch, e.g. `{"tae": "tae", "upscaler": "upscale"}`; off means not loaded |
| `release_role_after_condition` / `release_role_before_decode` | The role names the unload policy points at (paired with `te_unload_after_condition` / `unload_dit_before_decode`) |

The role set is finally intersected with `paths`: if the family directory has no path for that role, it is not loaded
(no guessing). A negative `upscale` = `request_invalid` (0 = no upscale; there is no negative tier).

A new family only writes the declaration in `families/<family>.py` + the family module; core-side changes are only
allowed in the policy slots of `pipeline.py`. The video side no longer has a second decode-role function (the old
`video.decode_roles_for` has been deleted).
**`RoleSpec.default` is the family declaration's factory weight** (exposed via `families[].roles[].default` in the
manifest): when a request's `models` omits a role, `registry.resolve_models` falls back to this entry; if the family
does not give one and the request does not either = an explicit `model_required` (the front-end symptom is "no default
model found" → there is no default shot to click). The default must be
**the shot this family's shape signature can recognize**: the two resolve-time enforcement checks `check_role_quant`
(DiT quantization form) and `check_role_family` (the conditioner anatomy) pin it down on the spot, and
`tests/test_moss_header.py::test_moss_family_defaults_are_named_and_self_family` enforces this for MOSS. MOSS (a
preview family) has three tiers from the official template `image_moss_image_t2i.json`: the DiT
`moss_image_sft_int8_convrot` (the header quantization form `int8_convrot` = the straight-mount tier of the factory
`quant="int8"`),
TE `qwen3.5_9b_int8_convrot` (the template names `qwen3.5_9b_w4a8_gptq`, absent locally → take the shot with the same
anatomy; family determination eats the header shape, not the file name), and VAE `flux2-vae_small` (the template's
Flux2 small AE).


**`sampling.default_steps` is the family declaration's factory step count** (`SamplingSpec.default_steps`, exposed via
`families[].sampling` in the manifest): a few-step distillation tier and a regular family's factory tier are not the
same thing → Krea2 Turbo is measured at 8 steps for video (`scripts/m5_b12.py` and
`m6_engine_smoke --family=krea2 --steps=8` on the same convention), while Qwen21 runs 25 steps.
The front end takes this entry for the "steps" factory value; hard-coding it in the front end would mean one card per
family. The request contract's `steps=25` is the default **when no steps are given**, and is a separate convention
from this entry: the former governs the request, the latter governs what the UI opens with.
0 = the family has not declared one (the front end falls back to the request contract's default, with no guessing).

**`sampling.default_lora` is the factory default/recommended LoRA** (a model-root-relative path, exposed via
`families[].sampling` in the manifest; an empty string = the family has not declared one). The UI pre-fills the default
recipe from it; **the engine side also auto-attaches it** → a request with no `lora` has the engine attach the factory
pairing automatically according to `default_lora` (resolved to an absolute path against the model root), with API/CLI
and the UI on the same convention. All three conditions must hold for it to attach, and one missing means no attach
(no silently deciding for the user): → `req.lora` is empty → if given explicitly it is respected verbatim and the
engine does not stack; → the family declares `default_lora`; → the request is not already on an accelerated step
tier → `req.scheduler` landing in the family's `steps_by_scheduler` table means that scheduler carries its own step
contract (the few-step distillation tier: H3's pi_flow adapter {2,4} / beta VDN {8}); a distillation tier carries its
own steps and pairing, so stacking the factory LoRA on top of it is outside the convention.
MiniMaxH3's factory 8 steps = a few-step tier, and the factory pairing =
`loras/MMH3/pika_h3_flex_fl2va_comfy_bf16.safetensors` (fl2va, paired with this family's default dit fl2va pruned;
spike evidence: 8 steps + pika ≥20 steps in quality, see `reports/h3/two-pass-ab.md`). The landing name = the
upstream release name (the acquisition chain's landing point = the source path basename, and the engine looks for the
same name);
older machines' v1 local name `pika_h3_flex_fl2va_v1_bf16.safetensors` goes through the catalog's alt_files (the same
release).
A regular weight run without a LoRA at 8 steps is under-stepped (the image does not match the prompt) —**there is no hard enforcement**; under-stepping is a quality matter (the user's choice), and the UI pre-fills pika
from `default_lora`. krea2/z_image are turbo tiers (8 steps without a LoRA), with `default_lora` an empty string.

### Load transients (how to read the numbers in `stages`)

- **The source of the transient is backbone materialization, not dequantization**: `quant="int8"` never dequantizes
  (the quantization codes hang straight onto the GEMM), and only `quant="bf16"` dequantizes, with dequantization
  streamed per tensor so the transient adds only one tensor and cannot produce a transient on the order of the whole
  model.
  The DiT load transient = the size of parameters landing on the card during backbone construction: when the backbone
  lands tensor by tensor on meta (`param_device="meta"` + `put_param` in `quant/mount.py:build_empty`) the transient =
  a single tensor; when the backbone is materialized as a whole block the transient = the whole set of bf16 parameter
  bytes (≥2x the residency). The load order puts the DiT first on an entirely empty card precisely to absorb this
  segment (the budget gate likewise only enforces on the first load on an empty card).
- **`reserved` exceeding `allocated` is not data**: `allocated` is the real tensor bytes, and `reserved` is the segment
  rounding of the CUDA caching allocator (Windows has no `expandable_segments`, measured to reach 2~3.7x the
  residency).
  When reading the VRAM ledger, look at `allocated` and `resident_bytes` first; `reserved` only answers "whether there
  are still contiguous segments on the card".
- `resident_bytes.<role>` is the resident bytes after loading completes (meta parameters have no storage and are not
  counted, and quantized weights count only the blob itself), and `peak_bytes` is the peak for the whole job.
## Request body (`POST /engine/video/generate`)

Video and image are **two independent contracts**: `/engine/image/generate` does not accept video families
(`capability_unsupported`), and vice versa. The field sets are **not shared** with the image side → video has no `cfg`
degree of freedom and no separate `refs` column; `attn` is shared by both (legal values are in the family's
`attn_modes`; minimax_h3 = `flex`/`sage`/`sol`, see "Attention backends (sage / sol)").

| Field               | Type   | Default      | Description                                                       |
| ------------------ | ------ | --------- | ---------------------------------------------------------- |
| `prompt`           | string | required      | Empty = `request_invalid`                                     |
| `family`           | string | `"auto"`  | `auto` = reverse-resolve the family from the weights header                            |
| `negative`         | string | `""`      | H3 officially has no negative branch → non-empty = `capability_unsupported`        |
| `width` / `height` | int    | 480 / 256 | Must satisfy the family's latent alignment (`size_not_aligned`)               |
| `frames`           | int    | 22        | The number of decoded frames, on the `17n+5` grid; outside the family's duration window = `frames_invalid`  |
| `fps`              | int    | 24        | Written into the container only, does not change sampling (1..240)                             |
| `seed`             | int    | 0         |                                                            |
| `steps`            | int    | 20        | 1..150; 8 steps only holds for turbo weights or with a LoRA added; with a distillation adapter only 2/4 is accepted (see "Distillation adapter") |
| `cfg`              | float  | 1.0       | H3's window is `[1.0, 1.0]`; out of range = `cfg_out_of_range`            |
| `sampler`          | string | `"euler"` | Must be within the family's `sampling.kernels`                           |
| `scheduler`        | string | `"simple"`| Must be within the family's `sampling.schedulers` (H3 additionally has `pi_flow`: the few-step cell exclusive to the distillation adapter) |
| `shift`            | float  | null      | null = the family's `video_sampling.shift_video` (H3 is 12.0)     |
| `models`           | dict   | `{}`      | role -> relative model file name (`dit/te/video_vae/audio_vae/tae/upscaler/lora/adapter`) |
| `lora`             | list   | `[]`      | Requires `lora=True`                                           |
| `quant`            | string | `"int8"`  | DiT load tier: legal values are within the family's `quant_formats` (H3 = `int8`/`int4`/`w4a8`/`w6a8`/`nvfp4`/`bf16`; a code tier = codes hung straight onto the GEMM, and `bf16` = the tier for plain pieces with no quantization facts → requesting it for a coded piece = `quant_file_mismatch`, with no dequantization) |
| `attn`             | string | `""` (empty = the family's first available tier) | The attention implementation: legal values are within the family's `attn_modes` (minimax_h3 = `flex`/`flex_fused`/`sage`/`sol`, default = **flex**; flex_fused long sequences unaccepted, sage long sequences numerically fall back → both must be chosen explicitly), see "Attention backends (flex / flex_fused / sage / sol)"; outside the table = `attn_unsupported`) |
| `tae`              | bool   | false     | taeh3 preview decode (skipping the video VAE); requires `tae_preview=True`; when `false` the TAE role is not loaded during the decode stage |
| `upscale`          | float  | 0.0       | The latent-space upsampling factor; requires `latent_upscale=True`; `0` = no upscale and the upscale role is not loaded, a negative = `request_invalid` |
| `two_pass`         | bool   | false     | Two-pass refinement (first pass on a target/2 canvas -> 2x latent upsample -> re-noise -> N refinement steps @ target); requires `capabilities.two_pass=True` (unique to H3); the v1 route = `scheduler=simple` + first-pass steps=8 + target canvas %64==0 + no video/audio references + no continuation attached (the family's `check_two_pass_route` enforces it; rejection = `request_invalid` / `capability_unsupported`) |
| `audio`            | bool   | true      | Dual-stream families must produce an audio track (`audio=False` is meaningless)                 |
| `first_frame`      | string | `""`      | The first-frame anchor (i2v / fl2v); requires `keyframe_anchors=True`       |
| `last_frame`       | string | `""`      | The last-frame anchor (l2v / fl2v); same as above                               |
| `keyframe_noise`   | float  | 0.999     | The anchor noise tier (officially pinned at t=0.999, recorded in the snapshot)                   |
| `ref_images`       | list   | `[]`      | ≤9; requires `references=True` + `ref_images=True`                  |
| `ref_videos`       | list   | `[]`      | ≤3, the first one is the source video; requires `references=True` + `ref_videos=True`  |
| `ref_audios`       | list   | `[]`      | ≤3; requires `references=True` + `ref_audios=True`, and must be accompanied by images/video |
| `out_prefix`       | string | `"engine"`| The artifact file name prefix                                             |
| `out_name`         | string | `""` (empty = default name) | An explicit artifact file name (the convention is the same as the image request's `out_name`: a bare file name, a missing extension filled in, a collision incrementing → it never overwrites) |
| `check_determinism`| bool   | false     | Bitwise self-check via a double forward pass on the first step (factory off; the same convention as the image request)              |
| `step_cache`       | string | `"off"`   | TeaCache inter-step caching tier: legal values are within the family's `step_cache_modes` (outside the table = `step_cache_unsupported`; the same vocabulary convention as the image request) |
| `step_cache_threshold` | float | 0.0   | The inter-step cache threshold (0 = fall back to the family's `step_cache_default_threshold`; the higher it is, the more aggressive the step skipping → cheaper but rougher) |
| `plato_key`        | string | `""`      | The Plato Keys donor TE projection calibration key (see "Plato Keys donor projection" below; requires `plato_keys=True`, exceeding the capability bit = `plato_unsupported`) |
| `continue_from`    | string | `""`      | The continuation source: a record id (64-hex) or a finished mp4 path (the engine hashes the media package to get the id); requires `capabilities.continuation` (see "Continuation chain" below) |
| `chain_id`         | string | `""`      | The chain identifier (Studio's one-click chain orchestration): shared by each segment of the same chain, entering the provenance and task ledger's `request_json`; the engine only passes it through into the ledger and does not interpret its semantics |
| `hide_tail`        | bool   | false     | Generate 17 extra frames (one frame-grid unit) and then drop the tail → so the model does not "run away" at the end of a segment; only meaningful for continuation shots (the head of a chain segment is pinned, the tail is the free-association region); sampling proceeds with `frames+17` and the output plus the recorded tail take only the kept region |


An unknown field = `request_field_unknown`. The reference surface is split into two capability bits: anchors go
through `keyframe_anchors` (accepted), full references go through `references` (requiring the TE visual tower) → a
request carrying references that the family has not accepted = an explicit failure, **references are not silently
dropped**.

### Image batch (`POST /engine/image/batch`)

One job carries N shots (`prompts[]` 1..8): the request body is **the same shape** as a single image shot, with only
`prompt` replaced by `prompts` (a string array), plus an optional `seeds` (per-shot seeds, length = the number of
`prompts`; by default the whole batch uses `seed`).
`prompt` and `prompts` are mutually exclusive → when `prompts` is given, `prompt` must be empty (`request_invalid`);
an empty `prompts` = `request_invalid`; more than 8 shots = `batch_prompts_overflow`.

**Per-shot reference surface**: `refs` accepts `list[str]` (shared across the batch) or `list[list[str]]` (per-shot
groups, length = the number of `prompts`); per-shot groups are taken per shot by `image_shot_request`. References do
not enter the session cache key.

**Shared parameters identical across the batch**: family / models / quant / attn / lora / geometry go into the session
cache key, and a single difference evicts and reloads the whole session;
`prompts[]` / `seeds[]` / `refs` are the per-shot variable positions. Aspect-ratio consistency within the batch is a
caller-side discipline.

**Batch-path orchestration** (`BatchRunner` in `core/batch.py`, dispatched by media type): the condition batch → the
sampling batch (per entry `prepare_latent + sample`, latents living in the host, LoRA / plugin apply/release once at
batch level) → the decode batch (per entry `spec.decode` → the finite / non-flat criteria → PNG to disk) → settle
once.
Per-entry criteria are independent (one failure records an error without crashing the whole batch); a sampling hard
error (OOM / cancellation) takes down the whole batch.
The response metrics give `family / media / count / succeeded / failed` at the top level, plus `shots[]`
(each shot's `png / image / error / steps`), with `artifacts` a flat list of PNGs.
`dry_run` / `plan` support `kind=batch_image`.

### Batch video output (`POST /engine/video/batch`)

One job carries N shots (`prompts[]` 1..8): the request body is **the same shape** as a single video shot, with only
`prompt` replaced by `prompts` (a string array), plus an optional `seeds` (per-shot seeds, length = the number of
`prompts`; by default the whole batch uses `seed`).
`prompt` and `prompts` are mutually exclusive → when `prompts` is given, `prompt` must be empty (`request_invalid`);
an empty `prompts` = `request_invalid`; more than 8 shots = `batch_prompts_overflow` (split the batch rather than
stockpiling the queue).

**Per-segment first/last frames** (storyboards: the previous segment's last frame → the next segment's first frame, or
per-segment keyframes): optional `first_frames[]` / `last_frames[]` (length = the number of `prompts`), taken per
shot when given (an empty string = that shot has no such anchor); by default the whole batch uses the shared
`first_frame` / `last_frame`. Anchors are media paths and **do not enter the session cache key** (no eviction); per-
segment anchors go individually into that shot's condition encoding and the family's condition cache key (on-disk
embeds / session condition cache).

**Per-segment reference surface**: `ref_images` / `ref_videos` / `ref_audios` accept `list[str]` (shared across the
batch, the same shape as a single shot) or `list[list[str]]` (per-shot groups, length = the number of `prompts`).
Per-shot groups are taken per shot; the limits / emptiness checks are done per group in `validate_video`
(nesting-aware → the per-shot limit is not substituted by the shot count). References likewise do not enter the
session cache key.

**Shared parameters identical across the batch**: family / models / quant / attn / lora / geometry / frames
go into the session cache key (`session.cache_key`), and a single difference evicts and reloads the whole session;
`prompts[]` (with optional `seeds[]` / `first_frames[]` / `last_frames[]` / the nested reference surface) are the
per-shot variable positions. Aspect ratio / frame count consistency within the batch is a caller-side discipline
(storyboards are naturally so; geometry goes into the condition cache key and the streaming margin criterion).

**Continuation records**: each shot in the batch, after writing its mp4, calls the family's `save_continuation`,
storing content-addressed records per shot and relaying prev; only the last shot assembles `chain_full` (added to
artifacts), and intermediate shots skip assembly to avoid O(N²). `batch_video` does not yet support
`continue_from` Continuation generation (an explicit `capability_unsupported`; use single-shot jobs instead).

**Grouped batches (heterogeneous extension)**: the request body may also be written as
`{"groups": [<a complete batch video request>, ...]}` (the top level recognizes only the single key `groups`, with any
extra field = `request_field_unknown`; nested `groups` is likewise rejected). Each group independently runs
`from_dict → resolve_video_request → validate_video` (the whole group is validated before enqueueing, and a missing
piece / insufficient capability = 400 without queueing),
and at execution time each group runs one BatchRunner in group order: within a group it is still one load + one
settle, and groups naturally separate by session cache key.
The job has `family="mixed"` and `steps` = the sum of "shot count × step count" across all groups; the response
metrics give `count / succeeded / failed / peak_bytes / settle_seconds` aggregates at the top level plus `groups[]`
(each group's family + full metrics), with `artifacts` a flat list of each group's artifacts. Any group's sampling
hard error / cancellation = the whole job fails;
per-entry decode criteria remain independent within the group. `dry_run` / `plan` return a resolved view per group for
a grouped Payload (plan's `decisions` becomes a list in the same order).

**Batch-path orchestration** (`BatchRunner` in `core/batch.py`, sharing the session and family hooks with the single-
shot path, differing only in orchestration):
- **The condition batch**: condition roles are loaded once (TE promotion/loading paid once) → the family's `condition`
  hook is called per entry → the family condition cache (on-disk embeds / session condition cache) is filled per entry
  → the conditioner tower lands its tier once according to `te_residency`;
- **The sampling batch**: the DiT is loaded once and stays resident throughout (not dropped within the batch) — per entry `prepare_streams + sample_streams`, with latents landing in the host → LoRA / plugin apply / release once
  at batch level;
- **The decode batch**: the DiT is dropped only once before decode (`dit_residency`) → the VAE is loaded once — per-entry decode to disk;
- **Settle once**: at the end of the batch the cache pool is returned in one go, with no per-shot clearing within the
  batch.

Per-entry criteria are independent: a failure in the decode segment records an `error` without crashing the whole
batch; a hard error in the sampling segment (OOM / cancellation) takes down the whole batch.
Cancellation takes effect for the whole batch (between steps, the same convention as a single shot). The artifact
metrics carry `batch=true` / `count` / `succeeded` / `failed` / `shots[]` (per-shot mp4 + video criteria + error) plus
`te_residency` / `dit_residency` / `load_counts` / `promote_counts` / `settle_seconds` (the evidence of the batch
optimizations).

### Weight conventions for the anchor leg

First/last-frame anchors go through the **fl2va** condition rows (video VAE encode -> 0.999 noise -> rows prepended to
the packed sequence);
the `ref2va` weights' `condition_proj` is the exit for full references and was never trained on anchor rows → running
anchors with it does not error, but the anchors do not take effect. Variant determination lives in the family:
`families/minimaxh3.py` reads its own weight file names to derive `assets["variant"]` (fl2va / ref2va / hybrid) and
rejects "anchor + ref2va weights" itself inside `condition`;
the core only records the family's self-reported variant into metrics' `variant`, and **does not sniff file names**
(the variant names are family knowledge; the core side has zero variant names, enforced by the R1 guard in
`tests/test_architecture.py`). The smoke script's anchor leg automatically selects
`minimax_h3_fl2va_int8_convrot.safetensors` when `models.dit` is not given explicitly.

### Weight conventions for the reference leg (image / video / audio)

Reference requests uniformly go through **ref2va** weights: the condition rows (video / audio VAE) + the Qwen3-VL
presentation, with the layout taken directly from the official `build_ref2va_packed_sequence`. Image/video/audio may be
mixed, in request order (`ref_images` -> `ref_videos` -> `ref_audios`), with the presentation supplying the
`<Picture i>` / `<Video k>` / `<Audio j>` tags in turn.

- **Image references (≤9)**: short side **512** (the official checkpoint is 2048; a deviation on 24G VRAM, registered
  in the report), 32 alignment on both axes, LANCZOS; the same pixels go into the video VAE (the official
  `encode_vae_condition` chain: seed42 sampling → fp16 rounding first then normalization ≥0.999 noise) and into the
  visual tower's vision block.
- **Video references (≤3)**: resampled to 24 fps (whole frames dropped/duplicated) → truncated to the target frame
  count → floored onto `17n+5` → canvas → LANCZOS; the canvas uses the **target canvas** (the official one falls to a
  768 short side by the reference's own aspect ratio, with an area cap of `768*1344`, which does not fit on 24G, and
  the deviation is registered in the report). The visual tower samples at the official **2 fps** + temporal patch 2,
  with block tags carrying timestamps (`<0.2 seconds>`), and the block count = `ceil(sampled frames/2)`. When the
  reference video carries its own audio track, an audio condition row is produced as well
  (`n_cond_a = ceil(samples/800) * 2`, stereo downmixed to mono).
- **Audio references (≤3)**: truncated to the target duration → upmixed to stereo ≥32 kHz → audio VAE
  `posterior.mode()` (no sampling, no randomness) → a channel-major `[latents*2, 32]` row, with timestep t=1.0 (a clean
  row). A pure audio reference must be accompanied by at least one image/video reference (the official validation);
  audio only = `capability_unsupported`.
- **Row-count consistency**: if the encoded audio condition rows do not match the layout's `ceil(samples/800)*2` =
  `ref_audio_invalid` (a mismatch between the number of prepended rows and the layout's audio token count would make
  the model's `index_copy` fail outright, so the engine errors earlier at the condition stage).
- **Decode failure**: a missing reference video/audio, or no corresponding stream = `ref_invalid` (the body of
  `ref_video_not_found` / `ref_video_invalid` / `ref_audio_not_found` / `ref_audio_invalid` is returned with the error
  code).
- If the reference video is taken from an output shot with the same prompt/seed, the "with references vs without
  references" delta will be small (the model was already converging on the same content), which is a self-verification
  of the mechanism rather than a failure of the conditioning; G5 uses **swapped references** (A vs B) as a strong
  criterion for video references.

### Plato Keys donor projection (`plato_key`)

`plato_key` = the calibration key file path (**an artifact under `plato_keys/` in the model root**, calibrated by
`tools/calibrate_plato_key.py`; the principle and the quality ledger are in `docs/plato_keys.md`). Given a key, the
condition stage does not load the 32B target tower but instead loads the 8B donor tower recorded in the key's metadata,
with the hidden states projected back into the 5120-d condition space by a learned affine map → saving load time and
host residency, at the cost of an approximation (the current dual-key measured holdout: text 0.876 / visual 0.949).
The metadata's donor/target record a **distributable convention** (a root-relative path under the model root, resolved
against the current model root on another machine), so the key and the calibration snapshot are portable across
machines.

- **Path resolution** (family-enforced): absolute path > CWD-relative > model-root-relative > a bare name landing in
  the model root's `plato_keys/` subdirectory; not found = `plato_key_missing` (the message lists all candidates).
- **Enforcement gates** (immediately before/after loading, no silent downgrade): the family has not accepted
  `plato_keys` = `plato_unsupported`;
  a non-ridge key schema / the key's d_source not matching the donor / a text-only key meeting a visual block (anchors,
  references) = `plato_key_invalid`; the key metadata has no donor path, or the recorded location (relative =
  model-root-relative, absolute = verbatim) has no piece locally = `plato_donor_missing`; the donor tower's patchify
  geometry not matching the target tower = an explicit rejection (`check_vision_geometry`).
- **Cache identity**: the embeds disk cache key mixes in the key identity (name:size:mtime → an in-place recalibration
  automatically invalidates the old cache);
  the session asset cache key mixes in `plato_key` (a plato request and a target-tower request must not share loaded
  assets; see "Session reuse").
- **Ledger**: `metrics.plato_key` = the key path used for this shot (null = the target-tower path); the donor branch's
  load ledger (resident/file bytes) goes into `stats.te` as usual.
- **Capability bit**: `capabilities.plato_keys` in the manifest (minimax_h3 = true, false for the other families).

### Frame grid convention (hard-coded; the UI generates candidates accordingly)

`frame count = 17n + 5`, `latent temporal cell count = 5n + 2` (n ≥1), i.e. `22, 39, 56, 73, ...`.
This grid is the encode/decode geometry of the factory video VAE (`clip_length=17`, `tokens_chunk_size=5`,
`token_drop=3`): the 5 frames of `n=0` get 0 chunks in `_decode` and hit `torch.cat` on an empty list directly, so
they do not enter the window.
H3's duration window is `[22, 362]` (22 frames = 0.92 s, 362 frames = 15.08 s at 24fps). Off-grid / out-of-window =
`frames_invalid`, and the UI only lists the legal values.

### Continuation chain (`continue_from`, the E1 anchor primitive)

Real continuity between segments: the previous segment's **tail latent rows** are pinned into the next segment's
condition rows as a clean prefix (prefix pinning, a port of the source-side ComfyUI kernel v0.44.0's isomorphism),
rather than hard-pasting the last frame as an anchor. The spec, criteria and disqualification conditions are in
[director-continuity-spike.md](director-continuity-spike.md); only the request surface and the ledger are listed
here.

- **The record**: the tail latents produced by a segment + geometry/clock/identity metadata, content-addressed (record
  id = the media package hash) → renaming / moving / remuxing the finished video keeps the id, and re-encoding
  invalidates it. Store discipline: fp16 packing + per-key max absolute error recorded, non-finite values rejected
  (`continuation_invalid`), atomic writes, a 64 MiB cap,
  LRU keep 64, fail-closed on the read side (None = the tail backstop). The root directory
  `NEO_CONTINUATION_ROOT` (default: `continuations/` alongside the registry cache).
- **The read side**: `continue_from` = a record id or a finished-video path; `chain_mp4s` walks the record's `prev`
  pointer back to the chain head (a missing record / a missing segment / a cycle: whatever it reaches counts). The
  geometry / clock / identity check passes only when the canvas and frame rate match.
  The chain limits (≤8 segments, ≤4 segments of <10s) live on the caller side; the engine only manages single-segment
  continuation.
- **Capability bit**: `capabilities.continuation` (unique to H3); exceeding it = `capability_unsupported`.
  The family side has three more gates: `continuation_unsupported` (the family capability gate) /
  `continuation_missing` (the record does not exist / the source file is not on disk) / `continuation_invalid` (the
  record lacks the latent grid).
- **The write side**: after a successful mp4 write, the family hook `save_continuation` → `metrics.continuation_record`
  (record id / path / `chain_full`); a failure only warns + `metrics.continuation_record_error`,
  and does not crash the job (the record is a cache by-product, and a missing record makes the next segment fall back
  to the tail).
- **The full chain video**: the write side of a continuation shot assembles `<stem>.chain.mp4` in chain order (one
  re-encode pass), a first-class artifact entering artifacts.
- **Query**: `GET /engine/continuation/record?name=` → `{record_id}` (finished-video name → record id;
  `null` = no record / evicted → the Web uses this to not show a dead button; an engine restart does not affect it,
  the records are on disk).

### Artifacts

`{out}_{WxH}_{seed}_{YYYYMMDD-HHMMSS}.mp4` (with an AAC stream when there is an audio track; the timestamp segment
dates from 2026-12-23, and a same-second collision increments `_2`/`_3` → the same name is never overwritten, see
`core/outnames.py`; when the request's `out_name` names a file explicitly it takes precedence, with a missing extension
filled in) + `{out}_latents.pt`
(the sidecar name stays stable, so perf scripts glob by it). The request is embedded in the mp4's
metadata (see "Provenance embedding"); metrics record the dual-stream sigma tables (`sigmas_video` /
`sigmas_audio`), `streams_shape`, `trajectory`, `decode_meta` (latent shapes / decoded frame count / condition row
count / the upscale and TAE flags / the audio VAE sampling rate), the per-stage VRAM ledger and the per-second timings
(the response JSON / the job snapshot / `timings.jsonl`).

Key `metrics` fields: `family, grid, tokens, shift, shift_audio, quant, variant, sigmas_video, sigmas_audio,
streams_shape, trajectory, mean_step_seconds, condition_seconds, first_step_bitwise, peak_bytes,
mp4, mp4_bytes, latents_pt, decode_meta, video, session`. Continuation shots additionally carry
`continuation_record` (record id / path / `chain_full`) and `continuation_record_error` (why the record was not
stored).
`variant` = the training variant self-reported by the family (`assets["variant"]`; the core does not sniff file
names).
`video` is the video acceptance criteria: `shape, nan, inf, rms, channel_stats, flat, static, motion, audio_shape,
audio_rms, audio_peak, audio_silent`. The audio track's sample rate is taken from the audio VAE's
`config.sampling_rate` (32000), and the video container writes the AAC stream accordingly.

## Error code -> HTTP


`job_not_found` -> 404, everything else -> 400, with the response body `{"error": {"code", "message", "details"}}`
(`details` is structured supplementation and only appears when the error carries it → for example `vram_oom` gives
`context` / `probe` (the real-time VRAM ledger) / `memory_summary_tail`, and `quant_file_mismatch` gives `markers` /
`file`; the job snapshot persists the same-named fields).

| code                      | Trigger                                   |
| ------------------------- | ---------------------------------------- |
| `request_invalid`         | Empty prompt, out-of-range steps, an empty reference path, an adapter pairing violation (any of steps/scheduler/shift/refs), DWD × upscale/tae (D7) |
| `request_field_unknown`   | The request body contains a field outside the contract                     |
| `family_unsupported`      | The requested family and the weights family disagree, or the family is not registered     |
| `family_ambiguous`        | `auto` reverse-resolution hits multiple families                  |
| `sampler_unsupported`     | The sampler is not within the family's kernels              |
| `scheduler_unsupported`   | The scheduler is not within the family's schedulers         |
| `kernel_unsupported`      | The sampling kernel does not implement that kernel                  |
| `attn_unsupported`        | `attn` is outside the family's `attn_modes` declaration, or an optional kernel (sage/sol) is requested while the environment cannot supply it (details carries the reason) |
| `step_cache_unsupported`  | `step_cache` is outside the family's `step_cache_modes` declaration      |
| `step_cache_threshold_invalid` | A `tea` tier is required but neither the request nor the family can supply a >0 threshold (rather than silently running every step) |
| `plato_unsupported`       | The request carries `plato_key` but the family has not accepted the `plato_keys` capability bit |
| `plato_key_missing`       | The plato_key file cannot be found (the message lists all resolve candidates)        |
| `plato_key_invalid`       | A non-ridge key schema / the key's d_source not matching the donor / a text-only key meeting a visual block (anchors, references) |
| `plato_donor_missing`     | The plato key metadata records no donor path, or the recorded location (relative = model-root-relative, absolute = verbatim) has no piece locally |
| `cfg_out_of_range`        | cfg outside the family's range                         |
| `capability_unsupported`  | The negative prompt / CFG / multi-reference / LoRA capability bit is insufficient|
| `size_not_aligned`        | The size does not satisfy latent alignment                   |
| `latent_grid_indivisible` | The latent grid is not divisible by the family's patch         |
| `frames_invalid`          | The video frame count is outside the family's duration window (the `17n+5` grid)    |
| `refs_limit`              | The reference count exceeds the limit (images ≤9 / video ≤3 / audio ≤3) |
| `quant_unsupported`       | `quant` is outside the family's `quant_formats` declaration      |
| `quant_file_mismatch`     | The `quant` tier does not match the weight file's header quantization form (`registry.quant_form_of`)|
| `vram_oom`                | Runtime CUDA OOM (in any of load/sampling/decode; `details` gives `probe` + `memory_summary_tail`, with a full unload so no half-session is left behind)|
| `anchor_not_found`        | The first/last-frame anchor image file does not exist                |
| `anchor_invalid`          | The anchor image size is illegal or the position is not first/last    |
| `continuation_invalid`    | The continuation record was rejected (an id that is not 64-hex / no tensors / non-float / containing non-finite values / unserializable metadata / over 64 MiB) or the record lacks the latent grid |
| `continuation_missing`    | The continuation source record does not exist / the source finished video is not on disk (the `continue_from` read side) |
| `continuation_unsupported`| The family-side continuation capability gate (a further rejection within the family's `capabilities.continuation`) |
| `ref_image_invalid`       | A missing/invalidly-sized reference image, or an aspect ratio outside 1:4..4:1  |
| `te_required`             | The embeds cache is missing and the TE is not loaded (cannot encode)  |
| `decode_failed`           | The video/audio VAE (or TAE) decode raised          |
| `video_nonfinite`         | The output video contains nan/inf                           |
| `video_flat`              | The output video is flat (the max channel std < 1e-3)          |
| `video_static`            | The output video is identical across all frames (motion < 1e-5)            |
| `audio_silent`            | The audio track is all-zero per sample (when an audio track is required)           |
| `model_role_unknown`      | `models` contains a role the family does not have           |
| `model_not_found`         | The file for the role does not exist (`details.catalog` carries acquisition guidance) |
| `model_required`          | A required family role was not provided (`details.catalog` carries acquisition guidance) |
| `steps_invalid`           | The sigma table has fewer than 1 step                         |
| `streams_empty`           | Multi-stream sampling has no streams                           |
| `streams_mismatch`        | The stream count does not match the sigma table / velocity field count       |
| `streams_steps_mismatch`  | The per-stream sigma tables have inconsistent step counts                  |
| `sigmas_empty`            | The sigma table has fewer than 2 entries (a missing trailing 0)            |
| `job_not_found`           | Querying/cancelling a non-existent job_id (404)          |
| `job_cancelled`           | Cancellation between steps (lands in the job snapshot)                 |
| `image_nonfinite`         | The output image contains nan/inf                           |
| `image_flat`              | The output image is flat (the max channel std < 1e-3)          |
| `lora_entry_invalid`      | A `lora` entry is not a dict                   |
| `lora_field_unknown`      | A `lora` entry has a field other than `path`/`strength` |
| `lora_not_found`          | The LoRA file does not exist or `path` is missing             |
| `lora_strength_invalid`   | `strength` outside [-2, 2] or non-numeric       |
| `lora_key_unmapped`       | A LoRA key maps to no base weight                |
| `lora_target_unsupported` | The target layer is not in the injection whitelist (including a gate_up split out of bounds) |
| `lora_rank_mismatch`      | The A/B ranks disagree for the same base weight         |
| `lora_shape_mismatch`     | A/B do not match the base weight shape (LoKr = `kron(w1,w2)` rows/cols mismatching) |
| `lora_form_unsupported`   | The LoKr form is not in the injection contract (`lokr_t2` Tucker / `lokr_factor` / unpaired components) |
| `lora_family_unsupported` | No family matches the LoRA key signature (the identification exit; see "LoRA family identification") |
| `lora_family_ambiguous`   | The LoRA keys hit multiple families at once; the target family must be specified explicitly |
| `adapter_family_unsupported` | No family matches the adapter key signature (the identification exit; see "Distillation adapter") |
| `adapter_family_ambiguous`   | The adapter keys hit multiple families at once; the target family must be specified explicitly |
| `adapter_unsupported`     | The adapter file is not in the pi-H3 natively-named form (key set/format check; see "Distillation adapter") |
| `adapter_keys_mismatch`   | The adapter key set does not match expectations (missing keys = half a set, extra keys = an unaccepted form; the DWD variant uses a fixed 456-key set + a block-key regex) |
| `adapter_shape_mismatch`  | The adapter does not match the backbone/built-in key-form table (typically = a standard backbone paired with a pruned adapter; a DWD newly built module with a mismatched key form) |
| `adapter_base_not_pruned` | The base of a request with an adapter is not a pruned tier (it needs `adaln_t_table` + a rank-8 AdaLN) |
| `dwd_incomplete`          | The DWD decode is half missing (the last-step captured features or the refiner is absent → the hook was never attached / was cleared) |
| `dwd_geometry_mismatch`   | The DWD decode pixel geometry → the request (the token grid/frame count/resolution loop is broken) |
| `te_family_unsupported`   | No family matches the TE shape signature (the identification exit; see "TE / VAE family identification") |
| `te_family_ambiguous`     | The TE shape hits multiple families at once; the target family must be specified explicitly |
| `vae_family_unsupported`  | No family matches the VAE shape signature (the identification exit) |
| `vae_family_ambiguous`    | The VAE shape hits multiple families at once; the target family must be specified explicitly |
| `component_family_mismatch` | The resolved TE/VAE is not this family's anatomy (resolve-time enforcement; details carries `role`/`family`/`detected`) |
| `catalog_unavailable`     | The catalog is missing/corrupted (acquisition and `models --gaps` refuse to guess) |
| `not_in_catalog`          | The `download` family/role is not in the catalog          |
| `catalog_invalid_dest`    | The catalog placement is outside the model root or not in that role's resolve directory |
| `source_invalid`          | `--source` outside modelscope/huggingface    |
| `http_error`              | The source returns 4xx (except 408/429), no retry; 401/403 carry a token hint |
| `download_source_unreachable` | Network-class failures exhausted the retries (CLI exit code 5), with a proxy/mirror hint |
| `checksum_mismatch`       | The sha256 does not match the catalog pin (the `.part` is renamed `.bad` to preserve the scene) |
| `disk_full`               | Insufficient free disk space (reconciled only when the total size is known, leaving a 512MB margin) |
| `acquire_disabled`        | `NEO_NO_ACQUIRE=1` turns off the acquisition master switch           |
| `gaps_local_only`         | `models --gaps` was given `--base-url` (remote paths cannot be reconciled against a local model root) |

## Studio unsupported-node list

`nodes_unsupported` in `manifest()` is the set of ComfyUI nodes the engine v1 explicitly does not take (checkpoint
merge, LoRA loading, ControlNet, TAESD, tiled encode/decode, upscale/high-res fix and the like). The Studio-side
translation table reports `node_unsupported` on a hit; the engine does not take them, nor does it quietly drop those
nodes.