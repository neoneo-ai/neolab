<h1 align="center">Neo Studio</h1>

> **English** (this document) · **中文**: [README.md](README.md)

> **Mirror convention**: this file is the English mirror of [`README.md`](README.md) (Chinese, the
> source of truth). When the Chinese user-facing document changes, update this mirror in the same
> commit. 改中文用户面文档同轮改本镜像。

<p align="center">
  <a href="https://github.com/neoneo-ai/neolab/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/neoneo-ai/neolab"></a>
  <a href="https://github.com/neoneo-ai/neolab/releases"><img alt="Release" src="https://img.shields.io/github/v/release/neoneo-ai/neolab"></a>
  <a href="https://github.com/neoneo-ai/neolab/actions/workflows/build.yml"><img alt="Build" src="https://img.shields.io/github/actions/workflow/status/neoneo-ai/neolab/build.yml"></a>
</p>

<p align="center"><strong>Turn prompting into a visible workflow — a node canvas, storyboard shots, controllable image and video output.</strong></p>

<p align="center">
  <a href="../docs/assets/screenshot-canvas.png"><img src="../docs/assets/screenshot-canvas.png" width="760" alt="Neo Studio canvas page: a prompt node and a reference image feeding a generation node, with the result landing on the same canvas"></a>
</p>

<p align="center">
  <a href="https://github.com/neoneo-ai/neolab/releases">Download the Windows installer</a> ·
  <a href="../docs/INSTALL.en.md">Install and first run</a> ·
  <a href="PROGRESS.md">Progress log</a> ·
  <a href="../README.en.md">Repository overview</a>
</p>

Neo Studio is the **desktop and web client** for the in-house `neolab` engine. It does not treat
generation as "type a prompt, wait for an image": prompts, reference assets, generation nodes and
results sit on one canvas, shots are accounted for row by row in the storyboard, and VRAM usage and
per-stage timing sit on the monitor — every step is readable, editable, and kept.

- **Zero ComfyUI**: the backend is a **Node/TS plugin host** (`host/`, Cordis microkernel + service
  seams). The engine is launched as an HTTP subprocess (the window comes up first, the engine starts
  in the background).
- **Engine**: the `engine/` subtree of the same repository (package `neolab`, Python ≥3.10),
  family-neutral, producing both images and video.
- **Frontend**: `web/` (Vite + TypeScript). The desktop shell and the browser share one build.
- Independent of the original [ComfyUI-Neo-Studio](https://github.com/neoneo-ai/comfyui-neo-studio)
  (the ComfyUI plugin form): neither reads nor writes the other's files, neither installs into the
  other, and ports and lock names do not overlap — item by item in
  [docs/isolation.en.md](docs/isolation.en.md).

## A visible workflow

Each capability carries a preview; click to see the full size. This section is about **what a person
can do with it**; the complete module-and-capability ledger is the next section.

| What you can do | Preview |
| --- | --- |
| **Canvas node chains**<br>Prompts and reference assets feed a generation node and the result lands on the same canvas; connections are the data flow, undo steps back. | <a href="../docs/assets/screenshot-canvas.png"><img src="../docs/assets/screenshot-canvas.png" width="220" alt="Canvas node chains"></a> |
| **Images**<br>Full text-to-image chain with a large view in the result area; family and parameters remember the last used set, and "My presets" pins back in one click. | <a href="../docs/assets/screenshot-image.png"><img src="../docs/assets/screenshot-image.png" width="220" alt="Image page"></a> |
| **Video**<br>Multi-segment video with first/last frame anchors and continuation records accounted for per segment; below is a looping preview of a real render. | <a href="../docs/assets/sample-video-minimax-h3.gif"><img src="../docs/assets/sample-video-minimax-h3.gif" width="220" alt="minimax_h3 video looping preview"></a> |
| **Monitor**<br>VRAM / temperature / power / top memory consumers / per-role residency ledger / per-stage timing; when a reading is unavailable it says `unavailable` rather than inventing a number. | <a href="../docs/assets/screenshot-monitor.png"><img src="../docs/assets/screenshot-monitor.png" width="220" alt="Monitor page"></a> |
| **Model library**<br>Families are recognised from the engine signature, each file marked present or missing on this machine, with a "fetch" action on the missing rows; the capability gate goes through `engine_family`. | <a href="../docs/assets/screenshot-models.png"><img src="../docs/assets/screenshot-models.png" width="220" alt="Model library"></a> |
| **Home**<br>Start from intent cards; cards can be added, removed, reordered, edited and re-columned, and the layout is persisted; a corrupt file falls back to the default instead of showing an empty screen. | <a href="../docs/assets/screenshot-home.png"><img src="../docs/assets/screenshot-home.png" width="220" alt="Home page"></a> |

The full video sample (1280×704 · 5.2s · minimax_h3 fl2va + LoRA) is in the repository
[README's generated samples](../README.en.md#generated-samples).

## Three layers

| Layer | Location | Responsibility |
| --- | --- | --- |
| Desktop shell | `desktop/src-tauri/` | Tauri 2 Rust: create the window, launch the host sidecar, Job Object reclaim, handoff discovery, single instance, frameless dragging, `open_url` scheme gate |
| Application service | `host/` | Node/TS plugin host (Cordis microkernel): `/engine/*` (engine contract, HTTP subprocess proxy + three-state gate) + `/studio/*` (home layout / generation preset library / assets / canvas / recipes / prompts / skills / LLM / settings / tasks / model library / telemetry) + result file service + reference upload + SSE progress stream + handoff token auth + 48MB request body cap |
| Frontend | `web/` | Vite + TypeScript; **the desktop shell and the browser share one build** |

## Modules and capabilities

This table is the single source of truth for modules and capabilities: **module → capability** (what
exists today, not migration completeness). Each row keeps a **one-line summary** — the detailed
capability detail lives in the second-level documents under `docs/`, and every row ends with a link
to it. Round-by-round landing records are in [PROGRESS.md](PROGRESS.md). Grouped by purpose into five
groups; the row count does not change by grouping.

### Shell and host

| Module | Capability |
| --- | --- |
| Desktop shell (Tauri 2) | Window / sidecar launch of the Node host + Job Object reclaim / handoff discovery / single instance / frameless dragging / `open_url` scheme gate → [docs/desktop.en.md](docs/desktop.en.md) |
| Application service (Node host) | Cordis microkernel: `/engine/*` engine contract (three-state gate) + `/studio/*` application service + result service / upload / SSE / token auth → [docs/host.en.md](docs/host.en.md) |
| Web client | The same `web/dist` served by the host; direct loopback + LAN listening + phone pairing QR code → [docs/web.en.md](docs/web.en.md) |
| Frontend base | `registry` / `lib-modal` / `media-slot` / `preset-picker` / `lightbox` / `icons` / `cache` + the `engine.ts` full-route wrapper |
| Packaging and release | NSIS + portable, two forms; A1 bundled engine distribution, first-run installs dependencies explicitly and can retry on failure → [docs/packaging.en.md](docs/packaging.en.md) |

### Generation

| Module | Capability |
| --- | --- |
| Home | Intent cards to start + in-place editing (add / remove / reorder / rename / re-column) persisted to `home_layout.json`; a corrupt file falls back instead of showing an empty screen → [docs/home-cards.en.md](docs/home-cards.en.md) |
| Image page | Full text-to-image chain + lightbox large view + remembers the last used family and parameters + preset pin-back → [docs/gen-pages.en.md](docs/gen-pages.en.md) |
| Video page | Dual-stream video + frame grid `17n+5` + first/last frame anchors and continuation records → [docs/gen-pages.en.md](docs/gen-pages.en.md) |
| Edit page | Nine output routes (multi-image / camera angle / blend / local redraw / pose / remove / outpaint / head swap / body swap); LoRA pinned to family → [docs/gen-pages.en.md](docs/gen-pages.en.md) |
| Canvas page | Node / connection / generation / gesture layers + undo; works offline for laying out, saving and reopening (bit-for-bit) → [docs/canvas.en.md](docs/canvas.en.md) |
| Storyboard node | Shot splitting → shot rows → per-row stills / clips → batch dock → recipe bridge → [docs/storyboard.en.md](docs/storyboard.en.md) |
| Asset library | Tree / paging / thumbnails / lightbox / delete / `take` retrieval chain |
| Prompt library | Read side + write side (save / delete / set cover) + hand-off slots to image and video (TTL 120s) |
| Reverse page | Image reverse prompting (per token) + video reverse prompting (frame extraction with timestamps) |
| Skills page | Two pools plus an edit panel (the preset pool is read-only); a skill = markdown body + default parameters |
| External providers | neolab / tela / ComfyUI, explicitly chosen and never auto-routed + health drift ledger → [docs/third-party-providers.en.md](docs/third-party-providers.en.md) |
| Preset guide | A stepped flow whose step count is set by content, one action per step, no popups, keyboard operable → [docs/preset-guide.en.md](docs/preset-guide.en.md) |

### Models and runtime

| Module | Capability |
| --- | --- |
| Model library | Family = a single engine-signature leg; `family` is display grouping only, the capability gate goes through `engine_family` → [docs/models-library.en.md](docs/models-library.en.md) |
| Task centre | Queue panel + VRAM/memory readings + persistent history `<data root>/tasks.db` + result card actions |
| LLM chains | Five chains (enhance / image reverse / video reverse / storyboard / free chat) over OpenAI-compatible endpoints; keys go in but never out → [docs/llm.en.md](docs/llm.en.md) |
| LLM VRAM window | Frees the local LLM's VRAM and host memory before a job and always restores it afterwards; off / auto / elastic / unload → [docs/llm.en.md](docs/llm.en.md) |
| Monitor page | Engine / VRAM / residency / per-stage timing / recent jobs / capability status / status changes / log ring |
| Capability status surface | `GET /studio/features`, a read-only aggregate (tier badge + state + a "fetch" action on missing rows) → [docs/features.en.md](docs/features.en.md) |
| Settings page | Data directory / paths and interface / phone connection / local capabilities / LLM providers / external providers split per provider / about and updates |

### Agent and extensions

| Module | Capability |
| --- | --- |
| Agent surface (MCP) | `/mcp` + 49 tools (read / generate / write, three gates) + audit jsonl → [docs/phase3-agent-design.en.md](docs/phase3-agent-design.en.md) |
| Agent loop | Goal-driven autonomous loop + run-level tool scope + mid-run interjection → [docs/agent-loop.en.md](docs/agent-loop.en.md) |
| Extension mechanism | Drop-in extensions (the same trust model as ComfyUI): install into `plugins/<id>`, hot-reload without restart → [docs/extensions.en.md](docs/extensions.en.md) |
| 3D pose | The neolab-pose-ext extension: iframe canvas + save/load + control-image groups + send to the edit page → [docs/extensions.en.md](docs/extensions.en.md) |
| Director stage | The neolab-director-ext extension: canvas-rendered 3D stage + Blender frame renders + shot archive + timeline animation → [docs/extensions.en.md](docs/extensions.en.md) |

### Boundaries and deliberate omissions

| Module | Capability |
| --- | --- |
| Boundaries and deliberate omissions | The SAM3 segmentation service is **deliberately not included** — removal already goes through the "mask as a second reference image" leg and does not depend on it (this is an omission, not a pending integration); engine-side LoRA injection has landed; the director addon form is deferred (the D4 Blender frame loop has landed); the Agent stdio shim has not been started. |

Round-by-round landing records and criteria go directly into [PROGRESS.md](PROGRESS.md). Adding or
removing a module, or changing a capability, lands one line in [PROGRESS.md](PROGRESS.md) in the same
round.

## Development commands (run from the repository root)

```powershell
npm install                      # install @tauri-apps/cli
npm --prefix web install         # install vite + typescript
npm --prefix host install        # install Node host dependencies (cordis / fastify / sharp / undici)
npm run build:web                # frontend build -> web/dist
npm --prefix host run build      # host build -> host/dist/host.js
npm run tauri:dev                # desktop shell development (vite dev + shell + host sidecar, full chain)
npm run tauri:build              # build the NSIS installer and the portable exe

# One-shot web start (build + serve + print the URL; see "One-shot start (web)" below)
pwsh -File scripts\dev-web.ps1                 # -> http://127.0.0.1:8765/
pwsh -File scripts\dev-web.ps1 -Dev            # add vite hot reload -> :5173
pwsh -File scripts\dev-web.ps1 -Smoke          # run all three smoke tests
python scripts\smoke_agent.py                  # MCP agent surface smoke (against a running service; full 49-tool registry + route isomorphism check + write-gate loop)
pwsh -File scripts\dev-web.ps1 -Stop           # tear down (including orphans left by port rollover)

cd host && npm test               # host unit tests (vitest; criteria files under host/tests)
cd host && npm run typecheck      # host type criteria (tsc --noEmit)
npm --prefix web run test:js      # frontend criteria (criteria files under web/tests/js)
powershell -File packaging\build.ps1
```

> `tauri.conf.json`'s `beforeDevCommand` / `beforeBuildCommand` use the repository root as their
> working directory, so `tauri:dev` / `tauri:build` must be invoked from the repository root.

## One-shot start (web)

To test the web client by hand, run the single `scripts\dev-web.ps1` — it works from the repository
root or from any directory; the script finds the root itself.

| Command | What it does | Result |
| --- | --- | --- |
| `pwsh -File scripts\dev-web.ps1` | Build the frontend → serve (loopback) → print the URL | `http://127.0.0.1:8765/` |
| `… -Dev` | The above plus vite hot reload | Edits to `web/src` apply immediately → `http://127.0.0.1:5173/` |
| `… -Listen lan` | Listen on the LAN and emit a phone pairing link | QR page `/pair?token=…` (one-time token) |
| `… -Smoke` | Run all three smoke tests (`smoke_web` / `smoke_m9` / `smoke_pair`) | GPU-dependent image criteria are skipped automatically; the three pair tests need the LAN |
| `… -Stop` | Stop the service and vite, including orphans left by port rollover | Clears `data/run/dev-web.json` |
| `… -NoBuild` / `… -Open` | Skip the build and use the existing `web/dist` / open the browser once served | Can be combined with any mode above |
| `… -Port 8799` | Change the port (default 8765) | — |

- **The service is `node host/dist/host.js`**: it launches the engine subprocess and serves
  `web/dist` itself. First-start engine load takes about 10–30s. The readiness probe is
  `/studio/info`; the service starts even if the engine does not, and `/engine/*` returns an explicit
  503.
- **A taken port rolls over**: the script reads the "actual port" from the service log and prints it.
  The `-Dev` vite proxy is pinned to 8765 (`web/vite.config.ts`), so after a rollover the hot-reload
  page's `/engine` and `/studio` calls fail — run `-Stop` first to clear everything, then start again.
- Logs and state go to `data/logs/dev-web.*.log` and `data/run/dev-web.json` (both gitignored); no
  temporary files are dropped into the repository root.
- Loopback direct access needs no token; to serve a phone or the LAN add `-Listen lan`, and the script
  prints the `direct_url`.
- `-Dev` / `-Smoke` / `-Stop` are alias switches for `-Mode`, and **the switch wins**; `-Mode` also
  accepts a positional argument (`pwsh -File scripts\dev-web.ps1 dev` behaves the same as `-Dev`).
- `-Stop` works on **ports**: anything still listening on `8765..8770` and `5173` is reaped (clearing
  orphans left by port rollover). **A host you started by hand on those ports is reaped too** — use
  `-Port` to start the script on a different port if you do not want it reaped.
- Manual equivalent (this is what the script runs internally; Node 22+ on PATH or the repository-root
  `runtime/node.exe`):

  ```powershell
  node host\dist\host.js --port 8765
  ```

## Directory layout (one data directory holds everything)

**The data directory defaults to `<install dir>/data`**: in dev the install dir is `studio/` (the
parent of the host package `host/`), in a packaged build it is the directory containing the exe (wherever
the portable exe sits, the data follows it). Resolution order: **the `NEO_STUDIO_DATA` environment
variable > the anchor pointer > the install-dir default > fallback**; the fallback to
`%APPDATA%\Neo-Studio-Desktop\data` happens only when the install directory is not writable (a read-only
location such as Program Files), and the reason is shown verbatim in Settings and `/studio/info`.

| Directory | Holds |
| --- | --- |
| `data/input` | Input assets: the upload target; the asset tile's "directory" entry picks from here |
| `data/output` | Generated results: the result file service allows only this root |
| `data/logs` | `service.log` / `tauri.log` |
| `data/configs` | `studio_config.json` (the Settings page allow-list keys) |
| `data/run` | `desktop_handoff.json` (the handshake file between shell and service) |
| `data/window.json` | Window geometry (preserved across restarts) |

- Migrating = moving the single `data/` directory; Settings has one "data directory" knob, and leaving
  it empty returns to the install-dir default.
- The anchor `%APPDATA%\Neo-Studio-Desktop\configs\studio_config.json` holds only the `data_dir` pointer
  and legacy data; it is never migrated. Legacy settings are inherited on first start, and the old
  `outputs/` and `uploads/` are reported but not moved automatically.
- Item by item in [docs/desktop.en.md](docs/desktop.en.md) and item 4 of
  [docs/engine_gaps.md](docs/engine_gaps.md).

## Updates

Settings → About → the "Version update" section:

- **Check for updates**: compares the latest GitHub release against the local version; when the check
  cannot run it reports an explicit code (`update_repo_unreachable` / `update_check_failed`) rather
  than staying silent.
- **Update inside the desktop shell**: click "Download and update" → download the installer → the app
  installs silently and restarts (the installer shell waits for the app to exit before installing, so
  it never touches a file in use).
- **Direct browser connection**: there is no in-shell orchestration — click "Get the new version" and
  the system browser downloads and runs the installer.
- With a public repository the check needs no token; a private repository needs `NEO_GITHUB_TOKEN`.
  Updates replace program files only; `data/` and the model root are untouched.

Full instructions in [docs/INSTALL.en.md](../docs/INSTALL.en.md).

## Three iron rules (inherited from the engine)

1. **No silent degradation**: insufficient capability bits, an unrecognised family, or an out-of-range
   parameter all surface an explicit error code; the UI does not paper over it.
2. **Zero ComfyUI**: no `comfy.*` / `folder_paths` / `server` imports, no `custom_nodes`.
3. **The plan is the document**: modules and capabilities are recognised only from the README table,
   progress only from PROGRESS.md, and criteria evidence lands in `reports/`.

## Related documents

### Second-level documents (capability detail)

These are what each row of the "Modules and capabilities" table points to. The table keeps only a
one-line summary; the detail lives here.

| Document | Covers |
| --- | --- |
| [docs/host.en.md](docs/host.en.md) | Node host: the two route groups, the three-state gate, handoff auth, the request body cap |
| [docs/desktop.en.md](docs/desktop.en.md) | Desktop shell (Tauri 2): sidecar, Job Object, handoff, single instance |
| [docs/web.en.md](docs/web.en.md) | Web client: two ways to open the same build, LAN and phone pairing |
| [docs/packaging.en.md](docs/packaging.en.md) | Packaging and release: NSIS / portable, A1 bundled engine, the release channel, the unsigned note |
| [docs/gen-pages.en.md](docs/gen-pages.en.md) | The image / video / edit pages: frame grid, first/last frame anchors, the nine output routes |
| [docs/canvas.en.md](docs/canvas.en.md) | Canvas page: the four layers, offline use, data locations, node types |
| [docs/storyboard.en.md](docs/storyboard.en.md) | Storyboard node: shot splitting → shot rows → batch dock → recipe bridge |
| [docs/preset-guide.en.md](docs/preset-guide.en.md) | Preset guide: a stepped flow whose step count is set by content |
| [docs/llm.en.md](docs/llm.en.md) | The five LLM chains + the four VRAM window modes and family size estimation |
| [docs/models-library.en.md](docs/models-library.en.md) | Model library and family recognition (a single engine-signature leg) |
| [docs/features.en.md](docs/features.en.md) | Capability status surface (`GET /studio/features`) |
| [docs/third-party-providers.en.md](docs/third-party-providers.en.md) | External providers (tela / ComfyUI) and the health drift ledger |
| [docs/phase3-agent-design.en.md](docs/phase3-agent-design.en.md) | Agent surface (MCP) design and tool gates |
| [docs/agent-loop.en.md](docs/agent-loop.en.md) | Agent loop (in-process autonomy) |
| [docs/extensions.en.md](docs/extensions.en.md) | Drop-in extension mechanism (including the 3D pose and director stage extensions) |
| [docs/home-cards.en.md](docs/home-cards.en.md) | Home cards: configuration and parameter presets for user-created cards |
| [docs/isolation.en.md](docs/isolation.en.md) | Isolation from the original Neo-Studio |
| [docs/architecture.en.md](docs/architecture.en.md) | Layering and dependency direction |

### Other

- Engine contract: [engine/docs/engine_api.en.md](../engine/docs/engine_api.en.md) (routes, request
  bodies, 30+ error codes, frame grid `17n+5`).
- Model assets: the model root (the engine registry's `MODEL_ROOT`; default derived as
  `<install dir>/../models`, overridable by `NEO_MODEL_ROOT` or the "model root" settings key; no drive
  letter is special-cased).
- Runtime interpreter and measured toolchain: [RUNTIME.md](../RUNTIME.md).
- Desktop framework reference (design reference, not a dependency): Unsloth Studio
  (`%USERPROFILE%\.unsloth\studio\`).

## License

Apache-2.0. No import and no copying of Unsloth Studio's AGPL source — its venv is used only as a
runtime environment for already-installed libraries.