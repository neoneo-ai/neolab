> **English** (this document) · **中文**: [CONTRIBUTING.md](CONTRIBUTING.md)

> **Mirror convention**: this file is the English mirror of [`CONTRIBUTING.md`](CONTRIBUTING.md)
> (Chinese, the source of truth). When the Chinese document changes, update this mirror in the same
> commit. 改中文同轮改本镜像。

# Contributing

Thanks for your interest in neolab. This repository is **one repository, two packages**:

- [`engine/`](engine/README.md) — the self-built image/video generation engine (Python ≥3.10, package `neolab`).
- [`studio/`](studio/README.md) — the desktop and web client (Node/TS host + Tauri 2 shell + Vite/TS frontend).

Read the authoritative sources in order: root `README.md` → `engine/docs/architecture.md` (layering and
dependency direction R1–R8) → `engine/docs/engine_api.md` → root `RUNTIME.md` (interpreter mapping / port
table / GPU window discipline) → `engine/RUNTIME.md` → `studio/README.md` (module capabilities table and
dev commands) → `engine/AGENTS.md`.

## Development environment

| Dependency | Purpose | Notes |
| --- | --- | --- |
| Python ≥3.10 (repo-root `.venv`) | Engine | Created by `scripts/setup_venv.ps1`; serves the engine only |
| Node.js (LTS) | Studio host / frontend | `npm install` in `studio/host` and `studio/web` separately |
| Rust (stable) | Tauri 2 desktop shell | Only needed when packaging the desktop app |

The repo pins no drive letters: model root = `--model-root` > `NEO_MODEL_ROOT` > derived default
`<repo root>/models` (auto-created).

## Common commands

```powershell
# Engine fast lane (editable points at engine/src; do not add -q, pytest.ini already has it)
cd engine; ..\.venv\Scripts\python -m pytest

# Studio host (Node)
cd studio/host; npm install; npm test; npm run typecheck

# Studio frontend
cd studio/web; npm install; npm run typecheck; npm run test:js; npm run build

# Dependency manifest sync check (constraints/gpu-deps.txt <-> engine[gpu], exit 0 = consistent)
python scripts/check_deps_sync.py

# Packaging (NSIS + portable dir; bundles engine/ + runtime/python)
powershell -File studio/packaging/build.ps1
```

For GPU tasks, open the VRAM window first (`engine/scripts/harness/gpu_window.py`) and always restore
afterwards; the gate only trusts `torch.cuda.mem_get_info` (`nvidia-smi` reads high on Windows and is a
report footnote only).

## Conventions (check before opening a PR)

- **CLI conventions**: stdout is always one JSON document, progress goes to stderr, success/failure is the
  exit code (0/2/3/4/5/130); never parse human-readable text.
- **Family-neutral (R1)**: the engine core writes no family names and no role vocabularies; vocabularies
  live in family declarations and surface through `manifest`.
- **Monorepo isolation (R8)**: `engine/src/neolab/**` must not import or reference `neostudio`.
- **Dependency manifests consistent in two places**: `constraints/gpu-deps.txt` ↔ `engine[gpu]` (enforced
  by `scripts/check_deps_sync.py`).
- **Only import Apache/BSD libraries**: do not import or copy Unsloth Studio's AGPL source.
- **No silent degradation**: insufficient capability bits, unrecognized family, out-of-range parameters,
  nan/inf/flat output = explicit failure (surfaced with a code).
- **No machine-local absolute paths in docs/scripts**: use environment variables or project-relative
  descriptions (archived evidence excepted).
- **No Chinese in logs**: console / piped output is always English ASCII (cp936 turns Chinese into mojibake
  when piped); Chinese goes only into UI copy and on-disk data files.
- **New knobs default to parameters, not environment variables**: the parameter surface is the single source
  of truth (`neolab knobs` prints the full table); the only exception is credentials (`*_TOKEN`).
- **Test naming**: new tests carry no milestone number (the `mNN-` prefix is from the initial plan batch);
  name them by topic.
- **Bilingual mirrors updated in the same round**: when a Chinese user-facing document (`*.md`) changes,
  update the English mirror (`*.en.md`) in the same commit; CHANGELOG is bilingual in lockstep.

## Submission process

1. When editing a Chinese user-facing document, update the English mirror and `CHANGELOG.md` /
   `CHANGELOG.en.md` in the same round.
2. Close each milestone with an entry in `studio/PROGRESS.md` (or the corresponding `engine/` log):
   milestone / what was done / criterion results / artifact files / next step. Record FAILs too (with the
   reason), never paper over them.
3. Run the tests and typecheck for the relevant lane (the commands above); all green before submitting.
4. Commit messages follow the repo's existing style (area prefix + Chinese summary).

For security vulnerability reports see [`SECURITY.md`](SECURITY.md).