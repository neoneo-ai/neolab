# Isolation from the stock Neo-Studio

> **English** (this document) · **中文**: [isolation.md](isolation.md)

> **Mirror convention**: this file is the English mirror of [`isolation.md`](isolation.md) (Chinese,
> the source of truth). When the Chinese document changes, update this mirror in the same commit.

The user required "independent of the stock version, to avoid confusion". Nailed down item by item;
any overlap counts as contamination.

| Dimension | Stock ComfyUI-Neo-Studio | This project's Neo-Studio |
| --- | --- | --- |
| Code location | [neoneo-ai/comfyui-neo-studio](https://github.com/neoneo-ai/comfyui-neo-studio) | This repo [neoneo-ai/neolab](https://github.com/neoneo-ai/neolab) (`studio/` subtree) |
| Positioning | ComfyUI plugin + plugin launcher | **Engine desktop + Web client** (no plugin shape) |
| Kernel | ComfyUI (8188) + desktop offline service (8188+3 = 8191) | **neolab engine (8765)**, zero ComfyUI |
| Desktop framework | pywebview + WebView2 (Python) | **Tauri 2 (Rust) + WebView2** |
| Frontend | `studio/web/` (loaded via the ComfyUI extension mechanism, with a shim layer) | `web/` (written from scratch with Vite + TS, only integrating with the engine contract) |
| Single-instance lock | `Local\Neo.Studio.SingleInstance` | `Local\Neo.Studio.Desktop.SingleInstance` |
| Data root | Plugin data root / `%APPDATA%\Neo Studio` | `%APPDATA%\Neo-Studio-Desktop` |
| Plugin directory | Synced into `ComfyUI/custom_nodes` | **Never touches `custom_nodes` at all** |
| Node registration | `NODE_CLASS_MAPPINGS` (Neo-series nodes) | None (not a ComfyUI plugin) |
| Packaging | PyInstaller (`Neo-Studio.spec` + `build_studio_exe.ps1`) | `cargo tauri build` (NSIS + portable exe) |
| Engine dependency | Needs ComfyUI's python interpreter | Independent venv (the engine's pyproject is authoritative) |
| Package name | `comfyui-neo-studio` (ComfyUI Registry) | `neo-studio` (not in the Registry) |
| Tauri identifier | — | `ai.neoneo.neostudio` |

## Three hard constraints

1. **Do not import the ComfyUI runtime**: `comfy.*` / `comfy_extras.*` / `folder_paths` / `nodes` /
   `server` are all forbidden. Following the engine's `tests/test_no_comfy_import.py` criterion, this
   project adds an isomorphic unit test.
2. **Do not write `custom_nodes`**: this project has no plugin shape, and has zero intersection with
   the F-drive bundle.
3. **Ports do not overlap**: does not occupy 8188 / 8191. The engine defaults to 8765 and shifts when
   occupied.

## Coexistence acceptance

- The stock desktop client and this project's desktop client **can run simultaneously** (different lock
  names, different ports, different data roots).
- Uninstalling this project = deleting `D:\Work\projects\Neo-Studio` +
  `%APPDATA%\Neo-Studio-Desktop`; no impact whatsoever on the stock version (does not touch
  `custom_nodes`, does not touch 8188/8191, does not touch `%APPDATA%\Neo Studio`).