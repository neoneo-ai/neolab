# Web client

> **English** (this document) · **中文**: [web.md](web.md)

> **Mirror convention**: this file is the English mirror of [`web.md`](web.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

**One frontend build, two ways to open**: the desktop shell's WebView2 and the browser both hit the same Node host service
(`host/`, since phase 2; the old aiohttp service stack is retired). No second web codebase.

## Direct

One-click start (build + start service + print URL): `pwsh -File scripts\dev-web.ps1`, item by item see [README](../README.md)
"one-click start (Web client)". The manual equivalent is this one command:

```
node host\dist\host.js --port 8765
→ open http://127.0.0.1:8765/ in the browser
```

Frontend assets are served by the host static plugin (`host/src/plugins/static.ts`) from `web/dist`; `/engine/*` and `/studio/*` are same-origin, no CORS, no proxy.

## LAN listening

- Settings key `listen`: `local only` (default, binds 127.0.0.1 only) / `all NICs 0.0.0.0` / a specified NIC IP.
- When binding a single NIC, **loopback is included as well**: the desktop shell jumps to `127.0.0.1`; without loopback the local window cannot open.
- Opening the listener = this machine is open to the LAN. Auth goes through the handoff token (see [engine_gaps.md](engine_gaps.md) item 5):
  non-loopback peers must carry the token; loopback passes.
- Static asset responses carry `no-store` (same as desktop), so stale JS cannot be cached out and combined with new modules into an ES module graph
  producing link errors and a page with only the top bar (the original stepped on this pit).

## Phone pairing

- The settings page shows a QR code and a pairing link: `http://<LAN IP>:<port>/pair?token=<one-time token>`.
- Scanning the code on the phone verifies the token in the browser; on success it hands out the `http://<LAN IP>:<port>/` entry. Nothing is installed on the phone.
- The token expires in 5 minutes; the panel countdown auto-regenerates the code at zero. The code URL is ordered by private-network tier (192.168 → 10 → 172.16/12);
  virtual NICs named with `vEthernet` / `Hyper-WSL` / `Loopback` are pushed to the end, and 169.254 link-local and public addresses produce no code.
- The QR code is generated on the fly in the frontend (QR Model 2 byte mode + error correction L + mask selection); no third-party library is pulled in.

## Narrow-screen tier

Two media queries, effective only on narrow/touch tiers; the desktop window consumes none of them:

- `max-width: 720px`: all six pages single-column, no horizontal scroll within pages.
- `(hover: none) and (pointer: coarse)`: 44px touch targets, 16px inputs, controls normally revealed by hover stay permanently on touch devices.
- Notch and rounded corners go through `viewport-fit=cover` + `env(safe-area-inset-*)`; the "Generate" button pinned to the page bottom is not covered by the gesture bar.

## Shared cache for data reads (2026-12-03)

- **One cache for the model library listing**: `web/src/lib/model-cache.ts` (TTL 30s, in the same spirit as the backend `listing_cached`,
  in-flight de-dup, lite and full each take a slot, an in-flight result after write-side invalidation is not persisted). `composer.ts` (image page / video page /
  canvas generate node) and the home card popup all consume it; `views/models.ts` keeps only its own rendering snapshot, and write-side actions
  (clear signature + rescan / refresh / fill-in placement) all go through `invalidateModelLibrary()`.
  **Writing a second listing cache inside a page = red acceptance** (`m18-model-cache.test.mjs` scans the source).
- Interface rules: `engine.modelsLibrary(lite)` → `/studio/models` or `/studio/models?lite=1`;
  lite only emits the fields needed to pick candidates (the backend skips family summaries and counts).
- Warm-up: `main.ts` runs `warmModelLibrary()` when the engine is online; `views/home.ts` when entering edit mode, and `lib/home-editor.ts`
  when opening a card popup also warm up. First-screen model candidates therefore do not wait for that scan.
- **The "Scanning…" line on page entry is just a placeholder**: `views/models.ts` removes it via `scanning.remove()` once the listing arrives —
  `draw()` only clears `groups`; the placeholder does not clear itself, so leaving it means "the model library keeps showing scanning" (while the nine hundred rows underneath are already laid out).
- **Family = engine signature** (2026-12-03 consolidation): the manual "directory settings" window was deleted entirely (directory / name / single-file rules,
  the "auto-detect family" switch, `data/configs/model_families.json` stops reading and writing); the button on the models page top bar is now the
  "family recognition" window — it reports how many the engine recognized, counts unrecognized codes item by item, and hosts the only two actions (rescan unrecognized signatures /
  clear all signatures and rescan, pressed twice). Rules and real-machine numbers in [models-library.md](models-library.md).

- Acceptance: `web/tests/js/m18-model-cache.test.mjs` (cache semantics) + `m8-home.test.mjs` / `m16-models.test.mjs`
  page contracts. Rules and measured numbers in [architecture.md](architecture.md) and [dev.md](dev.md).

## Result area on the generation page (2026-12-04)

The result area on the image / video pages = the stack of finished cards in the stage (`.ns-gen-stage` of `composer.genPage`, cards inserted before the result bar).
Three rules, acceptance in `web/src/lib/job-stream.ts`:

- **Settlement consumes the event that carries artifacts**: the shell's SSE sends **`progress` first, then `final`** at the terminal beat
  (`host/src/plugins/engine_proxy.ts` job event stream; the reference implementation was the old `app/neostudio/stream.py`). The pages (`views/image.ts` / `views/video.ts`) branch on event name:
  `progress` reporting success without artifacts = do not settle, wait for `final`; artifacts present, settle immediately; `final` / `timeout` always settle,
  and if the settling event has no artifacts, fire one `engine.job(id)` to fetch the full snapshot as a fallback.
  Shell-side counterpart: `_snapshot_fields` carries `artifacts` when emitting `progress` (only at the terminal state; the payload does not grow because of it) —
  without this, the page only gets "Done · 0 images" + an empty stage while the images lie in the library and queue panels.
- **The result area keeps the most recent 7 batches** (`RESULT_BATCH_LIMIT`): a new batch arrives and the oldest batch is removed wholesale (cards removed together);
  "place on canvas" takes **the topmost batch** (the newest one); deleting one image empties that batch and the whole batch is removed from the archive.
- **On opening the page, restore the recent batches first**: read `/studio/tasks` up front (landing points `page=image` / `video`),
  lay out only successful ones whose finished files are still on disk (`missing` rows do not place broken images); the fine print reads family / width-height / seed from history rows;
  if a batch has already run this session, do not restore (the restored cards would sit under the running batch). If the service is unreachable, stay quietly empty.

Acceptance: `host/tests/engine_link.test.ts` (payload rules; the old reference was `app/tests/test_stream_events.py`) + `web/tests/js/m16-models.test.mjs`
(event settlement / artifact provenance / scroll tier / history restore / two-page wiring) + `m10-canvas.test.mjs` (result bar and "place on canvas").

## Generation page remembers the recently used family and parameters (2026-12-05)

The image / video pages no longer fall back to factory settings on start: **the most recently used batch** on this page (family + per-role weights + LoRA + size / steps /
CFG / seed / shift / sampler / scheduler / attention / DiT tier / negative prompt; video additionally has fps / duration / TAE / upscale /
audio track / anchor noise) is stored locally, and the panel is pinned back when the page reopens.

- **Shape = whitelist subset of `GenParamSeed`** (`web/src/lib/gen-memory.ts`): same shape in three places — canvas node `metadata.params`,
  home parameter presets; unknown keys are dropped whole, an unrecognizable numeric value drops that slot (seed 0 = "not fixed" must be kept).
  The storage slot is injectable (pages use `localStorage`, acceptance uses an in-memory table): the keys are `neo_studio_gen.image` / `.video`, two slots,
  and the two pages do not clobber each other.
- **Family goes through this page's gate**: if the stored family is not among the set this page can consume (the engine swapped its family table, this family has no accepted t2i),
  the whole batch is not laid out — feeding A-family settings to B-family is explicitly rejected by the kernel (`family_not_for_page`); better to fall back to factory settings.
- **Preset deep link takes priority**: `?preset=<id>` from a home parameter card click is an explicit intent and overrides the most recent batch; when neither applies, lay out factory settings.
- **Pin-back must run after the family factory settings** (`composer.applyStoredValues`): `genParamChips({seed})` re-lays out shift / sampler / scheduler / DiT tier / fps / anchor noise at the end of construction
  according to the family declaration; the stored slots must be pinned after it to stick;
  the selector slot only accepts the one listed by this family right now (`sampler_not_allowed` / `quant_file_mismatch` are explicit kernel rejections).
  The home preset's `applyGenPreset` also consumes this (the old version only pinned the DiT tier).
- **Write rules**: per-slot edits in the panel debounce to 400 ms before persisting (typing in the negative prompt does not write localStorage per keystroke);
  submitting a batch persists immediately and cancels the pending timer; an empty batch does not overwrite the old record. Unreadable (never stored / corrupt / privacy mode throws)
  yields null uniformly, parameters lay out as factory settings, nothing is invented.
- The canvas generate node does the same: when the node re-lays out, `applyStoredValues` pins back `metadata.params` whole, so "parameters persist with the canvas"
  lands completely.

Acceptance: `web/tests/js/m19-gen-memory.test.mjs` (whitelist shape / two-page slots / family gate / unreadable → null /
debounced persist and submit persist / two-page and canvas wiring / pin-back after factory settings).


## Result-area lightbox on the image page (2026-12-05)

Clicking the image in the result area **opens the lightbox on the picture itself**, same machinery as the thumbnail click in the queue (`lib/lightbox.ts`): wheel zoom 0.5–5x,
drag to pan when zoomed, `F` fullscreen, `Esc` close, click blank area to close. The lightbox consumes "the current stack in the result area" (`flattenBatches`,
newest first), starting from the clicked image, and `←/→` moves through the recent batches — no need to close and click the next one.

- **`bare` viewing mode**: the whole card frame around the lightbox is stripped — 1px border, card background, card shadow, padding, corner radius, and the gray backdrop
  of the inner media area are all removed; the image lands directly on the dark overlay; the size is opened up one notch (96vw / 94vh). `:not(.fullscreen-mode)` lets the
  `F` fullscreen rule (100vw × 100vh) override this batch's size. The lightbox shape in queue / asset library / prompt library is unaffected.
- **`composer.resultCard` `onOpenDetail`**: only when provided does the picture become clickable (class `ns-gen-artifact-open` = `zoom-in`
  cursor + title saying what the click does). The video page does not consume this: the player brings its own controls and fullscreen, and clicking there means play / drag the seek bar.
- The "open" (browser direct link) and "place on canvas / directory / delete" actions on the card are untouched.

Acceptance: `web/tests/js/m20-result-lightbox.test.mjs` (`bare` tier / card frame fully stripped / size does not override `F` fullscreen /
zoom rules unchanged / singleton / `onOpenDetail` wiring / video page does not consume / the three actions and the direct link unchanged / new sentence has English / gate checklist).

## Monitor page (2026-12-04)

The rightmost group (system) in the top bar gained a page `#/monitor`: **engine / VRAM / residency / per-phase timing / recent jobs**.
Information architecture follows Strata's Monitor (Strata project `app/host/src/screens/Monitor.tsx`) —
status bar + readout cards + two tables; the data face is swapped for this engine's contract, and **no second UI framework is pulled in** (still `views/*.ts` + `el()`).

- **Five data faces**: `/studio/telemetry` (new this round: `nvidia-smi` collection — the Node-side NVML leg is always null; per-card
  util / VRAM / temperature / power / fan / clocks / PCIe current and ceiling), `/engine/health` (device / cuda /
  free VRAM / `session.loaded` residency ledger), `/engine/jobs` (live queue + `metrics`), `/studio/tasks`
  (persistent history: readable even with the engine stopped), `/studio/logs` (added 2026-12-14: the last N entries of the diagnostic log ring + on-disk path).
- **Server-side collection** (`host/src/core/sysinfo.ts`; the old reference was `app/neostudio/sysinfo.py`): `gpuReadings()` = NVML → `nvidia-smi` → `unavailable`,
  **the Node-side NVML leg is always null** (no binding; Python-only; the reference implementation's .venv was also measured to lack pynvml, so both sides actually fall to the `nvidia-smi` subprocess, readings same source and shape);
  **per-field try** (an old card without fan / power only drops that slot); `telemetryPayload()` carries two memory/VRAM summaries in the same response,
  same unit rules as `/studio/memory`. **CPU utilization**: the reference implementation uses a differential rule (Windows `GetSystemTimes`,
  Linux `/proc/stat` cumulative counters sampled twice) — **Node has no built-in system-level CPU time API, this leg is always null**
  (accounting difference: `cpu_util_pct` / `cpu_cores` give null, the frontend collapses that slot as "unreadable").
  `nvidia-smi` goes through async `execFile` (does not block the event loop; the SSE progress stream keeps flowing);
  the `/studio/memory` key set **stays untouched** (the queue panel and its acceptance both consume it).
- **Readout cards**: VRAM / GPU utilization / temperature / power / fan clock / PCIe (current and ceiling) / **CPU** / memory / job step rate —
  nine cards each with a 60-point spark; the CPU slot's secondary readout is the logical core count (`cpu_cores` from `/studio/telemetry`).
- **Residency wording** (don't put engine jargon on screen verbatim): in `residency`, `vram` / `cpu` / `off` are written as
  **GPU VRAM / host memory / unloaded** respectively; a role with no landed record but still in the session is written as **resident with the session** (hover explains it is
  a non-policy role); `usage` = that role's resident bytes (not a quota); `loaded / promoted` are cumulative counts this session
  (promoted = moved back from host memory to GPU). In the footnote, `GPU peak` is this batch's CUDA peak, and `host pinned shadow` is the page-locked buffer of the CPU
  role (no re-read from disk on promotion).
- **Two-axis residency and K info (2026-12-23)**: where it lives is derived from the engine ledger, not guessed — `residency` (vram/cpu/off) takes priority;
  a role with no landed record looks at `<role>_load_mode`: `block_stream` = block group lives in host memory, marked **streaming**;
  `partial_stream(K/N)` = K blocks stream from remaining on-card blocks, the row states **resident K/N** explicitly; neither = resident with the session,
  and the live session is determined by the session device (load lands on the session device). The footnote gains two totals — **on-card residency / host residency** —
  partial roles do not split bytes and do not enter these two axes (their K/N is accounted explicitly on the row). Historical backfill shares the source: the engine's `timings.jsonl`
  appends `residency` / `load_modes` / `blocks` three keys in sync (`timing_log._residency_projection`);
  old ledger rows without these three keys stay empty — nothing is invented.
- **Top resource consumers (2026-12-23)**: full-width panel (VRAM / memory as two side-by-side columns, single column on narrow screens) —
  the top processes by local VRAM and host memory usage (`/studio/processes`, host `sysinfo.processesPayload`): memory axis =
  `tasklist` working set (K → MiB rounded); VRAM axis = `GPU Process Memory(*)\Dedicated Usage`
  performance counter (**WDDM view, graphics processes included**), falling back to `nvidia-smi --query-compute-apps` when unreadable
  (CUDA compute processes only, and some drivers report `[N/A]`); both axes' sources are accounted explicitly (shown in the footnote);
  only the top 3 each (one `PROC_LIMIT` choke point on the `host` side); 3s reuse cache (the subprocess need not be spawned every beat);
  unreadable = empty table, no invented numbers.
- **Sampling rules**: one batch every 3s; `document.visibilityState === "hidden"` does not sample; leaving the page (`neo:page-leave`)
  stops the timer immediately (same lifecycle as the `views/models.ts` fetch polling and the `queue-panel.ts` VRAM polling).
  60 history points (3 minutes) draw only the spark; gaps (unreadable) break the line, no connecting.
- **Wide screens**: full width (`width: 100%`, no longer pinned to a 1240px narrow column); large-window tier ≥1400px lowers the card floor to 200px and
  puts the two tables side by side each taking half; ultra-wide tier ≥1900px fits nine cards in one row, with the main value and spark enlarged one notch. Narrow screens remain
  720px single-column (the ≤720 media query is ordered last, overriding the wide tiers).
- **Per-phase timing (engine side)**: the engine stage machine stamps spans at boundaries (`metrics.spans`: three load phases / condition /
  release.te / lora.apply / sampling / release.dit / trim.pool / decode), surfacing two "release role / clear cache pool" segments previously hidden in the residual
  compared with `metrics.stage_seconds`; the panel prefers spans, falling back to `stage_seconds` when the old sidecar has no `spans`. **The panel only shows segments over 1 second**
  (`STAGE_MIN_SECONDS`; short segments need little attention; totals still account the whole ledger — rows are hidden, not the accounting, and the panel description says so).
  Each job additionally writes one line to `<out_root>/timings.jsonl` (`NEO_TIMING_LOG` can change it);
  the panel shows the `metrics.timing_log` path verbatim — read it with jq/pandas for post-mortems.
- **Recent jobs table = speed + four wall-clock segments**: columns are `sample s/step` (**sampling segment only**: completed ones consume
  `metrics.mean_step_seconds`; running ones first consume the engine's live ledger — the engine copies partial accounting into the job snapshot while running,
  `step_seconds` appended the moment a step completes, `mean_step_seconds` accumulated in sync (`api._publish_live` /
  `_progress_cb`); only when the snapshot has not arrived does the page subscribe to SSE and compute from the first and last `stage="denoise"` beats;
  no passing off wall-clock including load as step time) and the four segments `load / condition / sampling / decode` (`phases`: load = DiT +
  condition parts' two load phases, **the decoder part's load counts as "decode"**; sampling = the whole `sampling` segment, old sidecars fall back to
  `sampling` + the sum of per-`stepN`) — while running, the four segments likewise consume the live ledger's `stage_seconds` / `spans`,
  a segment appearing on screen the moment it completes, not waiting for the previous batch to finish. Historical rows carry no metrics; the server backfills `mean_step_seconds / phases / peak_bytes / wall_seconds` from the engine's `timings.jsonl` by job id (`host/src/core/timing_ledger.ts`, with an
  `(mtime,size)` cache) — a batch missing from the ledger leaves the cell `—` whole, no invented numbers.
- **Log panel (2026-12-14)**: below recent jobs, a full-width "logs" section — `GET /studio/logs?tail=N` reads
  the host diagnostic log ring (`host/src/core/diag_log.ts`: 500 in memory + on-disk `<data root>/logs/studio.log`,
  trimming the head when over 2 MB). Three streams enter the ring: engine subprocess stderr (`engine_link` feeds it line by line, level judged by error signature),
  external provider errors and job failures / cancellations (providers route), engine link lifecycle (ready / exit / failure).
  The panel lays out in time order (newest at the bottom, sticky scrolling: reading old rows is not dragged back by the next beat), level coloring (error red / warn yellow),
  the footnote gives the on-disk path, and the title row carries an "open log directory" button. **Every log's `source` is the engine identity**
  (engine / tela / comfyui / host) — errors can be attributed to which family.
- **Recent jobs table gains a "provider" column (2026-12-14)**: `provider` (neolab / tela / comfyui;
  live engine jobs and old history rows without this field = neolab; `providerOf` same rules). Accordingly, external provider errors
  carry the engine identity end to end: the error envelope gains a `provider` field (extra on `sendErr`), copy missing the family name gets a
  `[tela]`-style prefix (`providerTaggedText`; no duplication when the name is already present), ComfyUI job failures pull details from `status.messages`
  (`comfyFailureText`; no longer just a single "error"), and failed jobs land in the library with `code=provider_job_failed`.
- **Accounted, not invented**: any unreadable reading is `—`; the card face's `data-level` colors only at 60% / 85% (VRAM/memory, the threshold has the single source
  `tasks-view.memLevelClass`) and 80 / 90 °C (temperature); the `collection source` badge writes whether this batch went through
  `nvml` / `nvidia-smi` / `unavailable`. Unloading a model reports the **VRAM difference before and after cleanup** (only reported when the difference is readable).

Acceptance: `web/tests/js/monitor.test.mjs` (aggregation rules / spark geometry / reading normalization / residency and history backfill / overflow page and card accounting /
staged and span (including step merge) / step rate / jobs table (including the provider column) / log panel wiring / restart entry / status and source /
summary / registry and route wiring / lifecycle / threshold single source / dictionary); backend `host/tests/sysinfo.test.ts` (NVML per-field missing reads, smi parsing and failure rules, three-level VRAM fallback, response body shape),
`host/tests/diag_log.test.ts` (ring cap / on-disk format / `/studio/logs` route), `host/tests/providers.test.ts`
(`providerTaggedText` / `comfyFailureText` / error envelope carrying `provider`).