# Application service (Node host)

> **English** (this document) · **中文**: [host.md](host.md)

> **Mirror convention**: this file is the English mirror of [`host.md`](host.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

> Secondary document: the "Modules and capabilities" table in `studio/README.md` keeps only a
> one-line summary; the details live here.
> See [architecture.md](architecture.md) for the process topology and dependency direction.

## Responsibilities

A Node/TS plugin host, Cordis micro-kernel + service seam layer. It is the layer between the desktop
shell and the engine: the shell starts it (sidecar), it in turn starts the engine (HTTP subprocess),
and both the frontend and the shell talk only to it.

Two route groups:

| Namespace | What it governs |
| --- | --- |
| `/engine/*` | Engine contract: HTTP subprocess proxy + three-state gate (explicit 503 when the engine is down, never silent) |
| `/studio/*` | Application services: home page layout / generation preset library `gen_presets.json` / assets / canvas / recipes / prompts / skills / LLM / settings / tasks / model library (including the `models/fit` runnability criteria) / telemetry |

Also: artifact file service, reference uploads, SSE progress streams, handoff token auth, 48MB request
body cap.

## Why a host rather than a Python service stack

Phase 2 retired the Python service stack (2026-12-13). The backend is now only this Node/TS host:

- The desktop shell was Node from the start (Tauri sidecar); one fewer process means one fewer place
  for conventions to diverge.
- The engine's contract is HTTP (`engine/docs/engine_api.md`); the proxy layer does not need to
  understand models, only to forward and hold the gate.
- The criteria and the shell share a language (TypeScript), with `npm test` / `tsc --noEmit` as one
  toolchain throughout.

## Gates and auth

- **Three-state gate**: when the engine is not ready, `/engine/*` returns an explicit 503, the error
  code goes on screen verbatim, and there is no pretending of success.
- **handoff token**: the handshake token between shell and host lives in
  `data/run/desktop_handoff.json`; browser loopback direct connections need no token, while LAN /
  phone pairing uses a one-time token (`/pair?token=…`).
- **48MB request body cap**: the upper bound for reference image and asset uploads; exceeding it is
  rejected explicitly, not truncated.

## Criteria

- `cd host && npm test` (vitest; test files under `host/tests`)
- `cd host && npm run typecheck` (`tsc --noEmit`)
- `scripts/smoke_web.py` all routes pass
- The CI `host-tests` job runs on **windows-latest** — the host is a Windows sidecar, and the unit
  tests are full of Windows behavior assumptions (drive letters, `PATHEXT`, `Scripts/python.exe`,
  `.exe`-named CLIs). Running on another platform will go red, and that is not a regression.