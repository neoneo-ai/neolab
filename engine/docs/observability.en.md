# Timing, telemetry, and provenance

> **English** (this document) · **中文**: [observability.md](observability.md)

> **Mirror convention**: this file is the English mirror of [`observability.md`](observability.md)
> (Chinese, the source of truth). When the Chinese document changes, update this mirror in the
> same commit.

> Secondary document split out of [`engine_api.en.md`](engine_api.en.md): `engine_api.md` keeps only the HTTP / CLI contract itself.
> This document is the Chinese source of truth; the English mirror lives in the same directory as `<name>.en.md`.

### Per-segment timing ledger (`spans` and `timings.jsonl`)

`metrics.stage_seconds` is the difference "between snapshots"; the **release-role / trim-cache-pool** segments previously fell into the
"wall clock − sum of stages" residual. From this version on, the stage machine emits spans directly at the boundaries, with the same
names for image and video:

| span | Meaning |
| --- | --- |
| `load.dit_load` / `load.condition_load` / `load.decode_load` | The load wall clock of that role group |
| `condition` | Family `condition` (TE encoding + reference image preprocessing) |
| `release.te` | Place the conditioning tower per `te_residency` (unload / land on CPU / keep on card) |
| `lora.apply` / `lora.release` | LoRA attach / detach (appears only when the request carries LoRA) |
| `sampling` | Sampling segment (same convention as `stage_seconds.sampling`) |
| `release.dit` | Place the DiT per `dit_residency` before decoding |
| `trim.pool` | Trim the cache pool before decoding (`session.trim_pool`) |
| `decode` | Decode segment |

- Shape: `metrics.spans = [{"name": "...", "seconds": 0.0}, ...]`, **appended in occurrence order**;
  abnormal segments are recorded too (the failed shot shows "which segment it got stuck in"); same-name segments are not deduplicated
  (per-step / per-occurrence entries all kept).
- On disk: every job appends one line to `<out_root>/timings.jsonl` — if `NEO_TIMING_LOG` is given explicitly, that file is written;
  the path is written back into `metrics.timing_log` (the monitor page displays it verbatim).
  One line = `at / job / kind / family / wall_seconds / condition_seconds / mean_step_seconds /
  step_seconds / settle_seconds / stage_seconds / spans / peak_bytes / load_counts /
  promote_counts / resident_bytes / request(shape)`.
- **The prompt body, reference image paths, and LoRA file names are not recorded**: the ledger must stay small and pasteable in full;
  the complete request is embedded in the artifact's metadata (see "Provenance embedding").
- A write failure logs only one warning; the job still succeeds (the ledger is bookkeeping, not the artifact); `timing.py` imports only
  the standard library and does not drag GPU libraries into the startup chain.

### Per-window VRAM telemetry (`NEO_VRAM_TELEMETRY=1`, default off, `core/vram_telemetry.py`)

One job = one telemetry window (the `api` execution body wrapped end to end: execute → settle); a 0.5 s background thread
**only samples data, zero policy** (no interception, no downgrade, no touching allocations). The report goes into
`metrics.vram_telemetry` (`--brief` strips it) + one appended line in the `<out_root>/telemetry.jsonl` ledger (`NEO_TELEMETRY_LOG` can
override the location; write failure only warns).

- Ledger: driver free min/max and total, allocator sampled peak and `peak_*`/retry/OOM counts, WDDM local/nonlocal
  budget and usage (peak / budget-change count / over-budget sample count; Windows only; unreadable = `status="unavailable"`
  and the rest of the ledger proceeds as usual), host commit/physical-available min, process working-set peak and page-fault delta.
- Reading convention = **raw** `torch.cuda.mem_get_info` physical truth (not clamped by `NEO_VRAM_SIM_MIB` —
  the simulation knob is decision-side; telemetry records real physics); any read failure goes into `errors` (capped at 8 entries,
  deduplicated), and the window closes normally — telemetry never breaks the job.
- Uses: measured calibration of the `STREAM_MARGIN_MIB` / partial K budget initial values, Tier C baseline, and prerequisite data for
  doctor (borrowing FreeVideo `sampling_memory.py`'s pattern, Apache-2.0, re-implemented in this repo's style).

### Real-time timing log (stderr, `core/perflog.py`)

`spans` / `timings.jsonl` are **post-hoc** ledgers; locating "which segment made this shot slow" should not require finishing the run
first and then opening JSON. `perflog.PerfLog` writes the same ledger to stderr in **real time** (the convention that stdout is always
one JSON is unchanged); one line lands as soon as a stage closes; key strategy decisions and resource occupancy go through the same channel:

```
[neolab] job=<id> stage=<分段名> seconds=<本段墙钟> peak_mib=<打点时显存峰值> t=<相对起点秒>s
[neolab] job=<id> stage=<分段名> resources alloc_mib=... reserved_mib=... free_mib=... peak_mib=... t=...s
[neolab] job=<id> strategy=<决策名> <k>=<v> ... t=<相对起点秒>s
```

- The line protocol shares the same channel and the same `[neolab]` prefix as the CLI's `--progress`; each line is a single
  write+flush so multithreaded output (the service process's queue thread / the aiohttp event loop) does not interleave. Keys whose
  value is None are skipped (criterion absent ≠ criterion 0).
- The `stage=` names are the same ledger as `spans`: stage-machine boundary segments (`load.dit_load` / `condition` / `sampling` /
  `decode` / `settle` ...), media-core post-processing segments (`post.write_mp4` / `post.save_latents` /
  `post.video_stats` ...), family-internal segments (`family.load.te` / `family.condition.text_embeds` /
  `family.decode.video_vae` / ..., emitted by families via `timing.span(options|assets, "<name>")`).
  `Timing(perf=...)` mirrors one line synchronously for every span it records — the ledger and the log are two exits of the same book.
- Job-level lines: `job.start` (carries `queue=` queue seconds and kind/family/quant/attn; t0 aligned to the enqueue moment),
  `job.done` (whole-shot wall clock + family/steps/frames), `job.failed` (error code + one sentence).
- **Strategy lines** (`strategy=<decision name>`, no seconds): key decisions land one line on the spot; "why this path"
  does not require flipping through the ledger afterwards —

  | Decision | Keys on the line |
  | --- | --- |
  | `load_mode` streaming-tier decision | `role` / `mode=resident\|block_stream` / `source=env\|auto\|no-cuda\|est-failed` / criterion numbers `est_mib` / `margin_mib` / `usable_mib` |
  | `partial_rebalance` partial resident re-clamp | `role` / `budget_mib` (available − margin) / `resident_blocks` / `total_blocks` |
  | `residency` residency landing | `role` / `want` / `mode` (mismatch = this shot truly downgraded, plus `room_mib` / `need_mib`) / `freed_gib` / `pinned` |
  | `budget` VRAM budget estimate | `tier` / `predicted_mib` / `usable_mib` / `over_mib` |
  | `session_reuse` session reuse | `roles` (only booked when no role in the whole group re-read disk) |
  | `promote` CPU-resident promote-back | `role` / `pinned` |
  | `fragment_guard` / `pool_trim` | booked only when truly triggered: `note` + criterion numbers (cached blocks / peak / pool share) |
  | `cond_cache` condition-cache hit | `hit=True` |

- **Resource lines** (`stage=<segment name> resources`): occupancy book at stage boundaries — `alloc_mib` / `reserved_mib` /
  `free_mib` / `peak_mib`; when host residency exists, `cpu_resident_mib` / `host_shadow_mib` come along.
  All-zero books (cardless sessions) do not emit a line.
- Switch: `NEO_PERF_LOG=0|false|off|no` turns it off (default on); when off, zero stderr output.
  A write failure (broken stream) logs one warning then goes silent; it does not break the job.
- The HTTP service (`neolab serve`) additionally has a **per-request access line** (aiohttp middleware):
  `[neolab] http <METHOD> <path> status=<n> [<ms>]`; high-frequency `/engine/health` probes do not enter the log.

### Provenance embedding (`core/provenance.py`: request into artifact metadata)

**No more sidecar `.json` next to artifacts** (retired): the complete request is embedded in the artifact itself; sharing / rerunning /
managing all revolve around one file; metrics go through volatile ledgers (response JSON / job snapshot / `timings.jsonl` / stderr
perflog) and do not enter the artifact.

- Key name `neolab`, value = compact JSON envelope `{"v": 1, "request": {...}}` (the request is `req.to_dict()` verbatim);
- Carrier: PNG = zTXt/iTXt text chunks (written via PIL `PngInfo`, read back via `Image.open().text`);
  MP4 = `uuid` user-data box under moov/udta (PyAV container metadata is read-only, so injection goes through box-level post-processing;
  injection requires moov to be the last box = pyav's default layout, otherwise give up with a warning and the artifact proceeds normally);
- Read back: `provenance.read_request(path)` → envelope dict (unreadable / never embedded = None, never throws);
- CLI entry: `neolab image/video --from <artifact>` reruns (base leg, per-field flag overrides; mutually exclusive with
  `--request`/`--request-json`; unreadable = explicit `request_invalid` reject);
  `neolab provenance <artifact> [--save r.json]` inspects/exports — the file it lands shares the same contract as `--request`,
  closing the loop between export and replay;
- Embedding failure logs only a warning and does not break the job (provenance is an add-on, not the artifact — the same discipline as
  the timing ledger); embedding does not change pixels/frames: the PNG decodes bitwise identically to the non-embedded version, and
  same-request artifacts remain bitwise deterministic (the determinism criterion is unaffected).