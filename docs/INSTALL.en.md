> **English** (this document) · **中文**: [INSTALL.md](INSTALL.md)

> **Mirror convention**: this file is the English mirror of [`INSTALL.md`](INSTALL.md) (Chinese, the
> source of truth). When the Chinese user-facing document changes, update this mirror in the same
> commit. 改中文用户面文档同轮改本镜像。

# Installation Guide (end users)

The neolab desktop app (Studio) ships the engine sources and a portable Python runtime in the
package: after installing the desktop app, the first launch installs the engine dependencies
explicitly (~3GB download). You do not need to configure Python yourself.

## System requirements

| Item | Requirement | Notes |
| --- | --- | --- |
| OS | Windows 10 / 11 (x64) | — |
| GPU | NVIDIA graphics card | The engine uses the torch CUDA build (current bundled baseline: torch 2.16 + CUDA 13.2) |
| Driver | NVIDIA driver ≥ 580 series (CUDA 13.x compatible) | An outdated driver = an explicit engine failure, never a fake "supported" |
| VRAM | ≥ 8GB free (int8 tier measured peak 7.2–14.5 GiB) | Larger models (32GB-class int8 base) recommend 24GB+ |
| RAM | ≥ 32GB (when host RAM cannot hold the model the engine fails explicitly via the RAM gate) | — |
| Disk | Installer ~0.5GB + engine environment ~5GB installed + model assets (fetched per the catalog manifest) | The model root can live on any drive (see below) |

## Installation forms (pick one)

### A. NSIS installer (recommended)

1. Download the latest installer from the [Releases](https://github.com/neoneo-ai/neolab/releases)
   page (`Neo Studio_*_x64-setup.exe`) and run it.
2. Follow the wizard (default install location is user-writable; the data directory defaults to
   `data/` under the install directory and can be changed in Settings).
3. On first launch, follow "First-run engine environment install" below.

### B. Portable package

1. Download the Release asset `NeoStudio-portable.zip` and extract it to any writable directory
   (the extracted directory contains the exe, `host/`, `web/`, `plugins/`, `skills/`, `runtime/`,
   `engine/`).
2. Double-click the exe. The data directory defaults to the exe's directory (wherever the portable
   exe lives, its data follows).

> With the portable package, also read the bundled `启动说明.txt` (bilingual, generated at build time).

## First-run engine environment install (A1)

The package carries a portable Python runtime (`runtime/python/`) and the engine sources
(`engine/`). On first launch:

1. The host detects that `<data root>/engine-env` is missing or half-built → an explicit engine
   environment install prompt appears (no silent degradation).
2. On confirm: the bundled Python creates a virtual environment at `<data root>/engine-env` and
   installs the engine dependencies from the pinned manifest (`engine/gpu-deps.txt`) — ~3GB
   download, progress visible.
3. Once installed, the engine interpreter is picked up automatically (the host probes
   `<data root>/engine-env`; no settings key is written) and the engine retries once onto the new
   environment — **no app restart needed**.

**Failure and retry**: a network interruption / timeout / install error is always an explicit error
code on screen (following the `engine_import_failed` discipline) — the app never pretends to be
ready. Retry = click setup again; a half-built environment is cleaned and reinstalled.

## Updating

Settings → About → the "Version update" section:

- **Check for updates**: compares the latest GitHub release against the local version; when the check
  cannot complete it surfaces an explicit code (`update_repo_unreachable` / `update_check_failed`),
  never silent.
- **In-shell update (desktop)**: click "Download and update" → the installer downloads → the app
  silently installs and restarts (the install wrapper waits for the app to exit before installing, so
  it never touches files in use; the restart lands on the new version).
- **Direct browser connection**: there is no in-shell orchestration — click "Download the new version"
  to hand off to the system browser, then download and run the installer.
- **Quiet startup check**: when a newer version exists it drops one notice pointing at the About
  section; when offline / unreachable it stays silent and does not interrupt.

Once the repository is public the check needs no token; a private repository needs `NEO_GITHUB_TOKEN`
(a credential-class environment variable, kept off the parameter surface). Updating replaces program
files only — `data/` (settings / engine environment) and the model root are untouched.

## Model root and fetching

- All model assets live in the **model root**: default = a sibling `models/` next to the install
  directory (derived, auto-created, no drive-letter special-casing); change it in Settings →
  "Model root" (takes effect after restart). The `NEO_MODEL_ROOT` environment variable does the same.
- The Model library lists every item with an explicit ledger: each catalog entry is marked "present
  / missing", and missing rows offer a fetch entry (download after selecting).
- The repository stores only path indexes, never copies the large files.

## Engine interpreter override (optional)

Default chain (highest priority first): `NEO_STUDIO_PYTHON` environment variable > the "engine
interpreter" settings key > auto-probe `<data root>/engine-env/Scripts/python.exe` (the first-run
setup product) > the repo `.venv` > PATH. Override:

1. `NEO_STUDIO_PYTHON` environment variable (temporarily point at another environment);
2. the Settings → "engine interpreter" key (persistent override).

## SmartScreen bypass (unsigned in this release)

The installer and exe are **not code-signed** in this release. Windows SmartScreen blocks the first
run:

1. When "Windows protected your PC" appears, click **"More info"**;
2. click **"Run anyway"**;
3. it will not ask again.

The signing certificate purchase is deferred until after release; it only affects the first-run
prompt, not functionality.

## Web client (dev / LAN usage, brief)

From the repo root (or a `studio/`-level environment):

```powershell
pwsh -File scripts\dev-web.ps1               # build + serve → http://127.0.0.1:8765/
pwsh -File scripts\dev-web.ps1 -Dev          # with vite hot reload → :5173
pwsh -File scripts\dev-web.ps1 -Listen lan   # LAN listen → phone pairing QR code
pwsh -File scripts\dev-web.ps1 -Smoke        # run all three smoke tests
pwsh -File scripts\dev-web.ps1 -Stop         # tear down
```

The service is the Node host serving `web/dist`; loopback connections need no token, phone/LAN use
the pairing page `/pair?token=…` (one-time token). If the port is taken it shifts (8766..8770); the
script reads the actual port from the log and prints it. The UI language follows the browser system
language (automatic English outside Chinese environments).

## Uninstall / migration

- **Migration** = move the single `data/` directory (Settings has one "data directory" knob; leaving
  it blank = back to the install-directory default); the model root is independent of `data/`, move
  it by changing the settings key or `NEO_MODEL_ROOT`.
- **Uninstall** = delete the install / extraction directory; the engine environment
  (`<data root>/engine-env`, ~5GB) is not deleted with it — a reinstall's first-run setup rebuilds it.