# Architecture

> **English** (this document) · **中文**: [architecture.md](architecture.md)

> **Mirror convention**: this file is the English mirror of [`architecture.md`](architecture.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

## Process topology

```
┌─ Tauri shell (Rust, desktop/src-tauri)
│   ├─ single-instance mutex  Local\Neo.Studio.Desktop.SingleInstance
│   ├─ spawns the host sidecar (attached to a Job Object, KILL_ON_JOB_CLOSE)
│   ├─ reads run/desktop_handoff.json for {port, token}
│   ├─ frameless window / drag / maximize / geometry memory / window-close teardown
│   └─ WebView2 loads the frontend (dev: vite devUrl; prod: statically hosted web/dist)
│
├─ Node application service (host/, Cordis microkernel + Fastify)
│   ├─ engine_link.ts  engine HTTP subprocess (spawns neolab.core.server + health polling + tri-state gate)
│   ├─ /engine/*   engine contract routes (health/manifest/models/jobs/image/video/cancel/unload, proxied to the engine port)
│   ├─ /studio/*   asset library · recipes · skills · settings · task center (persisted to the data root)
│   ├─ engine service face   artifact file service / reference uploads / SSE progress stream / handoff token auth
│   └─ statically hosts web/dist  → browser direct hits the same UI (Web client)
│
├─ engine (engine/, Python, neolab.core.server)  ← HTTP subprocess spawned by the host
│
└─ frontend (web/, Vite + TS)  ← one build, shared by the desktop shell and the browser
```

**The desktop and web clients are not two codebases**: there is only one frontend; the desktop shell is just "a WebView2 container with process lifecycle management".
This is exactly the Unsloth Studio approach (`site-packages/studio/{src-tauri,backend,frontend}`).
Since phase 2 the backend moved from Python/aiohttp (`app/neostudio`, retired) to the Node/TS host (`host/`):
Cordis microkernel + a thin seam layer (`ctx.studio.{paths,config,http}`); the engine changed from "in-process direct" to "HTTP subprocess".

## Directory structure

```
Neo-Studio/
├─ desktop/src-tauri/
│  ├─ Cargo.toml                # tauri = "2"
│  ├─ tauri.conf.json           # identifier ai.neoneo.neostudio, withGlobalTauri
│  ├─ build.rs
│  ├─ src/
│  │  ├─ main.rs                # window creation / startup page / navigate after ready
│  │  ├─ sidecar.rs             # spawn the Node host (node host/dist/host.js), attach to Job Object
│  │  ├─ handoff.rs             # read run/desktop_handoff.json for {port, token}
│  │  ├─ job_object.rs          # KILL_ON_JOB_CLOSE child cleanup
│  │  ├─ single_instance.rs     # named mutex
│  │  └─ win_frameless.rs       # frameless / drag / maximize / geometry
│  ├─ capabilities/default.json
│  └─ icons/
├─ host/
│  ├─ src/
│  │  ├─ host.ts                # entry: args → data root → engine subprocess → bind → handshake/ready line
│  │  ├─ app.ts                 # Cordis assembly (kernel + seam layer + plugins)
│  │  ├─ kernel/                # cordis.ts / seam.ts / http.ts / studio.ts (thin seam layer)
│  │  ├─ core/                  # paths/settings/files/uploads/library/home_layout/engine_link/
│  │  │                          #   model_catalog/model_families/model_hub/media/preview/llm/
│  │  │                          #   task_center/canvas/prompts/skills/recipes/pose/cloud/...
│  │  ├─ plugins/               # route plugins (files/media/models/tasks/... + static/engine_proxy)
│  │  └─ tests/                 # vitest acceptance (paired by module)
│  ├─ scripts/parity.mjs        # dual-stack comparison bench (migration tool; kept only as an archive after the Python reference stack retired)
│  └─ package.json  tsconfig*.json
├─ web/
│  ├─ src/
│  │  ├─ main.ts                # routing and tabs
│  │  ├─ engine.ts              # engine contract client (the only network egress)
│  │  └─ views/{home,image,video,tasks,models,settings}.ts
│  ├─ index.html  vite.config.ts  tsconfig.json  package.json
├─ packaging/build.ps1          # cargo tauri build → NSIS + portable exe (host/ + runtime/node.exe shipped along)
├─ docs/  reports/  scripts/
├─ README.md  PROGRESS.md  package.json
```

## Handshake file (same shape as Unsloth's `run/desktop_backend.json`)

```json
{
  "schema_version": 1,
  "kind": "tauri",
  "token": "<hex32>",
  "token_sha256": "<hex64>",
  "app_pid": 0,
  "backend_pid": 0,
  "generation": 1,
  "requested_port": 8765,
  "port": 8765,
  "started_at_ms": 0,
  "updated_at_ms": 0
}
```

- Written by the service side, read by the shell side; `generation` increments each launch, and the shell accepts the new `generation` and ignores the old file.
- `token` is the private auth on the desktop port: the shell injects it into the frontend → the frontend sends `X-Neo-Token` on every request → middleware verifies.
- The file lands at `run/desktop_handoff.json` (git-ignored); when the port is taken, `port` advances and `requested_port` keeps the original value.

## Local credentials (model source token / LLM api_key)

- **The read side never sees plaintext**: `/studio/models/hub/state`, `/studio/models/hub/settings`, and `/studio/llm/config`
  only return "filled or not" bits (`hf_token_set` / `ms_token_set` / `api_key_masked` + `api_key_set`); the value handed back to
  the frontend is an empty string — the progress panel redraws every second, and plaintext on the page means plaintext in devtools.
- **Only written to the two local files**: `configs/model_hub.json` and `configs/llm_config.json`, with permissions following the containing directory;
  credentials are consumed only by outbound request headers (`Authorization` in `model_hub.source_headers` and the `llm` leg).
- **Not in git**: the data root can be pinned anywhere via `NEO_STUDIO_DATA` / the anchor pointer (including any level inside the repo,
  `paths._resolve_data_dir`); `.gitignore` covers both ends by "directory name + file name" (`configs/`,
  `**/model_hub.json`, `**/llm_config.json`, `**/*.local.json`, `.env*`). The acceptance
  `tests/test_git_hygiene.py` really checks the rules with `git check-ignore`, and pins "these names must not appear in the tracked list".
  The true source of the gap list has moved to the engine side (`engine/src/neolab/core/catalog/models.json`; Studio resolves it via
  `paths.engine_src_root()`, no longer shipping a package copy); the old "directory assets must not be blocked" guard retired with the move.
- **Clearing must be explicit**: the save endpoint has merged semantics (blank = no change); clearing must send an explicit empty string (the frontend "Clear Token" button).
- **Known limitation (currently accepted)**: the on-disk copy is plaintext, following the permissions of the data root directory. At-rest encryption (DPAPI-class)
  was done once and pulled back — it binds machine + user, so switching machines means "the Token is gone", and for a single-user desktop package it buys no equivalent gain; to tighten later,
  three touch points suffice: the write-side wrap, the read-side unwrap, and treating an un-unwrappable value as "not filled".


## Frontend ↔ engine contract mapping (landing table)

| Page | Engine landing |
| --- | --- |
| Home | `GET /engine/health` + `GET /engine/manifest` (capability matrix = the UI's single source of truth) |
| Image | `POST /engine/image/generate` (prompt / cfg / sampler / scheduler / refs / lora / attn) |
| Video | `POST /engine/video/generate` (frame grid `17n+5` listing only legal values 22/39/56/73…; first/last frame anchors; all-reference ≤9 images / ≤3 videos / ≤3 audio; quant / tae / upscale) |
| Task center | `GET /engine/jobs` + `GET /engine/jobs/{id}/events` (SSE) + `POST /engine/jobs/{id}/cancel` + `POST /engine/session/unload` |
| Model library | `GET /studio/models` (engine rows + **signature families** / roles / format counts / failure code stats; clear signature cache and rescan `POST /studio/models/scan` (by default only clears the `unsupported(...)` ones; clearing all requires `all=true`); the manual rules write side `POST /studio/models/rules` was removed with the rules layer (old requests explicitly 404/405); the engine's flat full table remains `GET /engine/models`) |
| Settings | model root / output directory / port / LAN listening / theme and language |

Error codes go **on screen verbatim** (`capability_unsupported` / `frames_invalid` / `refs_limit` / `size_not_aligned` …),
aligned with the engine's "no silent degradation" rule: the UI must not display `capability_unsupported` as "generation failed".

## Model panel family filtering (main model + LoRA dropdowns)

The dropdowns in the first capsule (`composer.modelPanel`) of the generate page filter automatically by family, with two rules kept apart:

| Candidate | Filter basis | When unrecognizable |
| --- | --- | --- |
| Main model (DiT) | `lib/models-view.ts:familyMatch`: **consumes only the engine signature `engine_family`** (manual rules layer removed 2026-12-03; there is no "backend family" second leg) | Falls to "Uncategorized", appears only under "Show all models" |
| TAE / upscaler / LLM (auxiliary slots the engine gives no signature for) | No family recognition: `familyMatch` is uniformly false on family names | The generate panel goes to the family `RoleSpec` factory default, and that slot says plainly "no signature to match"; pick another via "Show all models" |
| LoRA | **Consumes only the engine's LoRA header key signature** (`registry.lora_family` → `engine_family`) | `unsupported(lora_family_unsupported)` / `n/a` is not a family name and enters no family's candidates |
| TE / VAE (image / video / audio) | **Consumes only the engine's shape signature** (`registry.te_family` / `registry.vae_family` → `engine_family`); VAE additionally splits by `vae_kind` (image / video / audio) kind | `unsupported(te_family_unsupported)` / `unsupported(vae_family_unsupported)` / `n/a` is not a family name and enters no family's candidates; video / audio are determined by kind, the filename is only a hint |

- LoRA has no second leg (those 35 in `loras/QwenImage2512/` are the example): zero signature hits =
  `unsupported(lora_family_unsupported)`, entering no family's candidates — when directory rules used to put it into `qwen21`,
  treating it as a candidate was saying "the family the user named" as kernel acceptance. The rules layer is deleted; only the signature remains.
- TE / VAE follow the same rule: sorting `text_encoders/` / `vae/` into a family by directory is "the family the user named"; the kernel gates by shape
  signature — TE / VAE recognized by directory / name are not candidates (`lib/models-view.ts:componentCandidates`).
  Video / audio VAEs are not distinguished by filename (the `/video/i` and `/audio/i` regexes were deleted); they follow the engine's `vae_kind`
  as stated by `registry.vae_kind_of` (header shape: video = quant_conv 48→24 + decoder.mask_token,
  audio = dec_in_proj 2048→32 + pre_block/mean_proj/logs_proj; image = the q1/q21 anatomy) for the split: the `video_vae` slot takes only kind=video,
  the `audio_vae` slot takes only kind=audio, the image slot takes only kind=image;
  "Show all models" drops the family narrowing, not the kind narrowing.
- A selected LoRA **back-restricts the main model**: `inLoraScope` requires every selected LoRA to fit this DiT
  (a LoRA can only inject into the same family). When one belongs only to another family, the panel auto-switches to that family and a toast explains; when LoRAs from both families
  are selected and no single DiT fits both, the main-model candidates clear and the conflict is written into the hint, without silently dropping LoRAs.
- Changing family / toggling "Show all models" / the model listing returning all re-lay out the LoRA dropdown (`fillLoraRows`): if the selected item is not in
  the new candidates, it falls to the first candidate, so "the panel says qwen21 while the request body sends the krea2 batch" cannot remain.
- "Show all models" returns to the full LoRA table, and the label states per item which family it was judged into or that it could not be judged; the model library's LoRA rows
  pin family badges under the same rule (`LoRA · qwen21` / `LoRA · engine could not judge`).
- Acceptance: `web/tests/js/m16-models.test.mjs` section 6 (LoRA: pure logic + composer / model library page contract) and
  section 7 (TE / VAE: pure logic + composer / model library page contract),
  `tests/test_model_families.py::test_lora_engine_family_is_the_filter_source` (the LoRA backend rule string)
  and `tests/test_model_families.py::test_vae_kind_passes_through` (VAE kind backend pass-through).

## Model library listing read path (cache, threads, and lite shape; 2026-12-03)

`/studio/models` is one call consumed jointly by the models page, the generate-page family panel, and the home card popup: one call = disk scan + per-file header
family judgment + family summaries + 911 rows of JSON. Three layers each guard one segment (breaking any one means "refresh shows nothing"
or "the whole screen blocks on the card"; measured numbers in [dev.md](dev.md)):

| Layer | Piece | Rule |
|---|---|---|
| engine | `neolab.core.registry.list_models` | In-process memo: same fingerprint does not re-judge (model root + whole-library file `(path, mtime_ns, size)` + signature cache file `(mtime_ns, size)` + family set + `detect` bit); what is handed out is a shallow copy of the row. Quant form lands in the signature cache (`qform:` namespace, including `plain`; unreadable empty strings are not persisted) |
| backend | `model_families.listing_cached` + three routes | The whole scan does not hang on the event loop (a synchronous disk scan = a concurrent `/engine/manifest` and the rest of the UI requests all queue up; the old reference was `asyncio.to_thread`); cache TTL 30s, the key takes model root / signature cache file fingerprint / engine readiness bit / lite bit (**the rules-file fingerprint retired with the rules layer**); `?lite=1` only emits the fields needed to pick candidates (skipping family summaries and counts); write-side (clear signature + rescan, fetch fill-in placement `_finish`) invalidates by name |
| frontend | `web/src/lib/model-cache.ts` | The **only** listing cache in the whole project: TTL 30s in the same spirit as the backend, in-flight de-dup, lite and full each take a slot, an in-flight result after invalidation is not persisted (`generation` bit); warm-up as soon as the engine is online (`main.ts`), and also on entering home edit mode and opening a card popup. **A second listing cache inside a page is forbidden** |

- The parameter panel in the home card popup **lays out as soon as the manifest arrives** (family / size / parameter slots do not consume the listing), and LoRA and role candidates
  are handed to `composer.modelPanel` as "the in-flight batch" (`modelRows` accepts arrays and Promises alike, re-laying out when rows arrive):
  the old rule was `Promise.all([manifest, library])` before laying out the panel — that scan takes seconds to tens of seconds on a real machine,
  and the user waits staring at "Reading model families and LoRA listing…".
- Refresh rules hold item by item: new weights landed / signature cache cleared / new family registered / model root changed = engine fingerprint changes → per-file re-judgment;
  clear signature + rescan = backend cache invalidated; fill-in placement = backend + frontend both invalidated (`done_count` growth triggers it).
- Acceptance: `engine/tests/test_registry_list_models_memo.py` (memo boundaries and `qform:` persistence),
  `host/tests/model_families.test.ts` (lite shape / hit / invalidation / TTL / key sensitivity / route thread /
  fill-in placement invalidation), `web/tests/js/m18-model-cache.test.mjs` (de-dup / invalidation generation / failures not cached / warm-up /
  page contract), `web/tests/js/m8-home.test.mjs` ("panel opens first, listing fills in later").

## Home card configuration chain (custom cards + parameter presets)

The home card stack has only two sources: registry derivation (`web/src/lib/registry.ts`) and custom cards in the layout
(`custom` in `data/configs/home_layout.json`). A custom card is **a configuration, not an app**:
no `apps/` directory, no manifest, no runtime registry, no generic app page — the backend has only the
`GET/POST /studio/home/layout` read/write endpoint; the reference implementation follows the same rule (`host/src/core/home_layout.ts`).

| Link | File | What it guards |
| --- | --- | --- |
| Card table derivation | `web/src/lib/registry.ts:homeCards` | Direct cards and edit-mode cards derive from that one table; not named in two places |
| Shape gate and placement | `web/src/lib/home-layout.ts` | Read gate accepts everything (an old layout loses nothing); write gate only accepts the three that can land; placement algorithm |
| Preset shape gate | `host/src/core/home_layout.ts:_preset` | Landing page accepts only image/video, seed key-name whitelist, out-of-range explicitly rejected; **the card stays, the preset is dropped**; the `preset` / `edit` landing points pass the same gate, no second gate is raised |
| Editing on the card | `web/src/lib/home-editor.ts` | "Add / edit card" shares one form; the parameter panel is the same shared capsule row as the generate page (no second set of controls); the edit mode gets one extra "Pin a DiT" dropdown |
| The card face's two lines | `web/src/lib/home-layout.ts:presetFamilyName` / `presetCardSub` + `views/home.ts:cardFace` | Main title = the pinned family (calling card, not the kernel signature); subtitle = the pinned batch's parameters (DiT model filename / DiT tier / steps / duration / size / LoRA count, only laying out keys actually present in seed; **whatever is pinned must be stated** — the model name is stripped of path and extension, `.safetensors` never appears on the card face); when it does not fit, the model name is dropped first, compressing into `PRESET_SUB_MAX` (80 characters, same value as the backend `_MAX_SUB`); edit cards with a pinned DiT state that family in the same place |
| Family calling card | `web/src/lib/gen-params.ts:familyShortName` (consolidated where `engine.ts` reads manifest / caps) | The engine writes anatomy into display (`Krea2 Turbo (in-house DiT + 4B 12-tap TE + q1 VAE)`): the UI uniformly strips the parenthesized content, and a parenthesized word loses parentheses keeping the word (`Z-Image (Turbo)` → `Z-Image Turbo`); only the calling card moves; the family id is not changed by one character |
| Open to generate | `web/src/lib/home-preset.ts` → `composer.applyGenPreset` | The deep link carries only the card id; parameters are read live from the layout; when it cannot run on this machine it says so and falls to factory settings; the edit card's `?preset=` is read live by `views/edit.ts` and passes the capability gate (when the three LoRA pins point elsewhere, no forcing) |
| Controls on the card | `views/home.ts:homeCard` → `home-editor.ts:decorateCard` | In edit mode every card grows a delete (custom cards get one more pencil); the controls are handed out at this one place only; not handing them out means "the card cannot be deleted or edited" |
| Persistence named | `web/src/lib/home-layout.ts:saveHomeLayout` | Custom cards handed out that are missing from the reply are named one by one back to the host — "clicked Done and the card is gone" must not be silent |

- Landing: `target: "preset"` + `value: "image" | "video"` → `#/<page>?preset=<card id>`;
  `target: "edit"` + `value: <mode id>` → `#/edit?mode=<id>`, plus `&preset=<card id>` when a DiT is pinned
  (the old layout's `clip` = this machine's multi-image edit; `editModeId` recognizes this well-documented rename);
- The card face's two lines state exactly what is pinned: main title = the pinned family (falling to **Image preset / Video preset** only when no family is pinned),
  subtitle = the pinned batch's parameters (the family is not repeated when it is on the title) — `cardShapeForTarget`; human-typed text is not overridden;
  edit cards with a pinned DiT: the main title keeps the station's name, the subtitle states which family this batch opens with, and when nothing is pinned nothing is invented;
  the machine-written lines and the old-rule parameter label line in old layouts are displayed under the current rule in the UI (recognized by `isAutoCardLabel` / `isAutoCardSub`);
  the text stored in the layout is untouched — cards persisted before the rule change must still state the pinned DiT model name;
  the family table and model listing for the card's parameter panel are both read before laying out the panel, and LoRA candidates do not start from an empty dropdown;
  the prefilled prompt is an optional slot, collapsed by default (the field itself stays mounted; the persistence read takes from it);
- The capability gate is not on this chain: whether a family is on disk is stated at the moment the generate page lands it (`host/src/core/caps.ts` is the only offline gate);
- The old layout's `target: "app"` (the legacy A-tier app list) stays in the read gate: the UI no longer produces it,
  reading it back stores it as-is, and opening one with an unrecognized landing falls back to home with an explanation — "the card vanished" and "clicked, nothing happened" both count as pitfalls.

Full rules and the card field table: `docs/home-cards.md`. Acceptance: `host/tests/home_layout.test.ts`,
`web/tests/js/m8-home.test.mjs`.