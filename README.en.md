> **English** (this document) · **中文**: [README.md](README.md)

> **Mirror convention**: this file is the English mirror of [`README.md`](README.md) (Chinese, the
> source of truth). When the Chinese user-facing document changes, update this mirror in the same
> commit. 改中文用户面文档同轮改本镜像。

# neolab

[![License](https://img.shields.io/github/license/neoneo-ai/neolab)](LICENSE)
[![Release](https://img.shields.io/github/v/release/neoneo-ai/neolab)](https://github.com/neoneo-ai/neolab/releases)
[![Build](https://github.com/neoneo-ai/neolab/actions/workflows/build.yml/badge.svg)](https://github.com/neoneo-ai/neolab/actions/workflows/build.yml)

![Neo Studio home — intent-card page, "engine online" at a glance](docs/assets/screenshot-home.png)

A self-built image/video generation engine with its desktop app — **one repository, two packages**:

| Subtree | Package | What it is |
| --- | --- | --- |
| [`engine/`](engine/README.en.md) | `neolab` (Python ≥3.10) | The engine: safetensors header anatomy & quantized mounting, family registry (minimax_h3 / krea2 / qwen21 / moss / z_image), image & video generation, CLI and a resident HTTP service. **Family-neutral** (R1), zero ComfyUI (R2) |
| [`studio/`](studio/README.en.md) | Node/TS host (`host/`) + Tauri 2 desktop shell + Vite/TS frontend | Desktop & Web clients: the Node host spawns the engine as an HTTP subprocess (window first, engine in background), with Home / Image / Video / Edit / Canvas / Media library / Model library / Task center / Settings (the Python service stack was retired in Phase 2) |

All model assets live in the model root (`--model-root` > `NEO_MODEL_ROOT` > derived default
`<repo root>/models`, created automatically; no drive-letter special-casing). The repository stores
only path indexes, never copies the large files.
License: Apache-2.0; only Apache/BSD libraries are imported — no import or copy of the AGPL
Unsloth Studio source.

## What it does

- **Images**: text-to-image, multi-reference editing, image-to-image, local repaint (with mask),
  camera position, fusion, head / body swap, outpaint, pose control.
- **Video**: dual-stream video, first/last-frame anchors, frame grids; external tela / ComfyUI
  providers are picked explicitly (never auto-routed).
- **Batch**: `batch_video` (N shots share one session — TE/DiT residency), `batch_image` (a batch of
  prompts/seeds/refs).
- **Canvas / storyboard**: shot splitting, storyboard frames, per-row completion, recipe bridge;
  storyboard continuation records written per shot.
- **Agent**: MCP tool chain (read / generate / write gates + audit) + an in-app autonomous agent loop.
- **Model library**: per-item accounting (present / missing on this machine), with a fetch entry for
  missing items; the model root can live on any drive.
- **LLM chains**: prompt enhancement, image / video reverse inference, storyboard, free chat (OpenAI
  -compatible endpoints).
- **Forms**: Tauri 2 desktop shell (Windows) + direct browser / LAN pairing; UI is Chinese–English
  bilingual (follows the system language).

## Quick start (end users)

1. Download the latest installer `Neo Studio_*_x64-setup.exe` (or the portable
   `NeoStudio-portable.zip`) from the [Releases](https://github.com/neoneo-ai/neolab/releases) page.
2. Run it. This release is unsigned — SmartScreen blocking "unknown publisher" is expected; click
   "More info" then "Run anyway".
3. On first launch the engine environment installs explicitly (the bundled Python creates an isolated
   environment, ~3GB download, progress shown) — you do not configure Python yourself; once installed
   the engine connects automatically, no restart needed.
4. The model root is created automatically (a sibling `models/` next to the install directory); fetch
   models per item on the model library page.
5. Generate images / video.

Full steps, system requirements, updating, and uninstalling: [`docs/INSTALL.en.md`](docs/INSTALL.en.md).

## Screens

| Image page | Video page |
| --- | --- |
| ![Image page](docs/assets/screenshot-image.png)<br>Result area loads the latest krea2 output (a fox); generation bar at the bottom (family / size / steps / prompt). | ![Video page](docs/assets/screenshot-video.png)<br>MiniMaxH3 + VDN acceleration; text-to-video / first-last frame / reference, generation bar at the bottom. |

## Generated samples

Real engine output, unretouched:

| krea2 text-to-image 512×512 | qwen21 reference edit 512×512 |
| --- | --- |
| ![krea2 text-to-image](docs/assets/sample-t2i-krea2.png) | ![qwen21 reference edit](docs/assets/sample-ref-edit-qwen21.png) |

minimax_h3 video (1280×704 · 5.2s) — [download mp4](https://github.com/neoneo-ai/neolab/raw/main/docs/assets/sample-video-minimax-h3.mp4):

![minimax_h3 video looping preview](docs/assets/sample-video-minimax-h3.gif)

### Action and fast motion

Fighting and fast motion are the two scene types diffusion video collapses on most easily. The six
clips below are real outputs from one batch run of the Singularity ref2va model (832×480 · 3 s · with
audio), unretouched; `motion` is the engine's per-shot motion metric.

| Dojo sparring (motion 0.66) | Rainy-night rooftop sword duel (motion 0.96) |
| --- | --- |
| ![Dojo sparring](docs/assets/sample-action-dojo-spar.gif) | ![Rainy-night rooftop sword duel](docs/assets/sample-action-sword-duel.gif) |

| Explosive start (motion 0.98) | Leaning motorcycle |
| --- | --- |
| ![Explosive start](docs/assets/sample-action-sprinter.gif) | [Leaning motorcycle mp4](https://github.com/neoneo-ai/neolab/raw/main/docs/assets/sample-action-motorcycle.mp4) |

Two more clips — rooftop parkour and synchronized street dance — are in the
[engine sample ledger](engine/docs/samples.en.md#action-and-fast-motion-singularity-model).

## Command-line entry points

Interpreter = the repo-root `.venv` (created by `scripts/setup_venv.ps1`, engine-only; the Studio
backend is a Node host, see `studio/README.en.md`); bare `python` below means that interpreter or an
activated one.

Engine (full CLI surface in [`engine/docs/engine_api.en.md`](engine/docs/engine_api.en.md)):

```powershell
python -m neolab.core manifest --pretty          # or console script: neolab
python -m neolab.core image --prompt "…" --size 1024x1024 --steps 8 --brief
python -m neolab.core serve --port 8765          # resident service; add --base-url for client mode
```

stdout is always a single JSON document, progress goes to stderr, success/failure is the exit code
(0 success / 2 rejected before enqueue / 3 job failed / 4 timeout / 5 unreachable / 130 Ctrl-C).

Studio (run under `studio/`, details in [`studio/README.en.md`](studio/README.en.md)):

```powershell
cd studio
pwsh -File scripts\dev-web.ps1                     # build + serve → http://127.0.0.1:8765/
pwsh -File scripts\dev-web.ps1 -Dev                # with vite hot reload → :5173
npm run tauri:dev                                  # desktop shell, full stack
```

## Reading order

1. [`AGENTS.md`](AGENTS.md) — agent working conventions (reading order, hard rules, test lanes)
2. [`RUNTIME.md`](RUNTIME.md) — interpreter mapping (repo-owned `.venv`), install conventions, port
   table, GPU window discipline
3. [`engine/docs/architecture.en.md`](engine/docs/architecture.en.md) — the single authority on layering
   and dependency direction (R1–R8)
4. [`docs/merge-plan.md`](docs/merge-plan.md) — the execution plan for merging this repo from
   neo-engine-lab + Neo-Studio, with acceptance records

## Installation

End-user installation guide: [`docs/INSTALL.en.md`](docs/INSTALL.en.md) (English) /
[`docs/INSTALL.md`](docs/INSTALL.md) (Chinese).
Changelog: [`CHANGELOG.en.md`](CHANGELOG.en.md) (English) / [`CHANGELOG.md`](CHANGELOG.md) (Chinese).