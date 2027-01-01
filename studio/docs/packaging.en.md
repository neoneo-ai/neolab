# Packaging and release (NSIS + portable + bundled engine)

> **English** (this document) · **中文**: [packaging.md](packaging.md)

> **Mirror convention**: this file is the English mirror of [`packaging.md`](packaging.md) (Chinese,
> the source of truth). When the Chinese document changes, update this mirror in the same commit.

> Secondary document: the "Modules and capabilities" table in `studio/README.md` keeps only a
> one-line summary; the details live here.
> See the repo-root [docs/INSTALL.md](../../docs/INSTALL.md) for the end-user procedure.

## Artifact forms

`cargo tauri build` produces two forms, sharing the same staging assets:

| Form | Artifact | Notes |
| --- | --- | --- |
| NSIS installer | `Neo Studio_<version>_x64-setup.exe` | Installs into `%LOCALAPPDATA%\Programs\Neo Studio`, with data under `data/` in the install directory |
| Portable package | `NeoStudio-portable.zip` | Whichever drive the exe sits on, data follows that drive (`<exe dir>/data`) |

NSIS is **self-contained**: Tauri resources place `host/`, `runtime/`, `engine/`, `web/`, `skills/`,
`plugins/` next to the exe — installation no longer depends on repo paths, and it shares the same
staging as the portable form.

## A1 Bundled engine distribution

Both forms carry:

- `engine/`: source + `pyproject.toml` + `gpu-deps.txt` (pinned dependency list)
- `runtime/python/`: portable CPython, gated on capabilities at packaging time (`--version` ≥3.10 +
  venv + a real pip run)

On first run, setup creates a venv in `<data root>/engine-env` and installs dependencies:

- **Explicit failure, retryable**, no silent downgrade; the failure reason goes on screen verbatim.
- Once installed, the engine **automatically retries** and connects to the new environment
  (`failed → restart`), so the user does not have to restart the app after the install finishes.
- `resolvePython` auto-detects a hit; if the base file is cleaned up or a base upgrade causes a
  version mismatch → it is judged `failed` and setup gets a retry entry point, and setup can swap in a
  usable Python as the base and rebuild (no manual environment deletion needed).

## Build entry point

```powershell
powershell -File studio\packaging\build.ps1          # 五段：前端+宿主 → staging → Tauri → 便携 → 收集
```

Artifacts land in `studio/dist/`: the installer + `NeoStudio-portable.zip` + the `dist/portable/`
directory.

> `beforeDevCommand` / `beforeBuildCommand` in `tauri.conf.json` use the repo root as their working
> directory, so `tauri:dev` / `tauri:build` must be invoked from the repo root.

## Release channel

`.github/workflows/release.yml`: a `v*` tag → package → GitHub Release, with bilingual notes (taking
the main CHANGELOG and its mirror). Idempotent — moving the tag forward re-runs and overwrites the
uploaded attachments.

CI also has `build.yml` with three jobs: `web-build` (ubuntu) / `host-tests`
(**windows-latest**) / `desktop-windows`. `main` branch protection requires all three to be green;
admin direct pushes can bypass it, PRs are gated.

## Signing

This release is **unsigned** (B1). SmartScreen will block the first run — the "More info → Run
anyway" workaround is written into the install docs and the release notes rather than hidden.