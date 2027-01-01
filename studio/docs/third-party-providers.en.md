# Third-party engine providers (tela / ComfyUI)

> **English** (this document) · **中文**: [third-party-providers.md](third-party-providers.md)

> **Mirror convention**: this file is the English mirror of
> [`third-party-providers.md`](third-party-providers.md) (Chinese, the source of truth). When the
> Chinese document changes, update this mirror in the same commit.

Studio's engine-provider seam (P2, two families): one generation job **explicitly selects** a provider
— `neolab` (default, the in-house engine) / `tela` / `comfyui`. **Never auto-routed**: automatic
degradation / automatic provider switching violates the "no silent degradation" iron law; provider
unavailable = explicit failure code on screen (`provider_unavailable` / `provider_job_failed` /
`provider_response_invalid` / `provider_asset_missing` / `provider_busy`).

> Renamed 2026-12-16: the old name `inhouse` was unified to `neolab` (same source as the engine
> package name). Old values on disk (the provider column on task rows / request bodies / gen-memory
> archives) are explicitly recognized back via `normalizeProviderId` (`inhouse` → `neolab` is the only
> exit); values it cannot recognize stay as explicit `provider_unknown`.

## Integration shapes

| Family | Shape | Integration | Port |
| --- | --- | --- | --- |
| neolab | default | Existing `/engine/*` proxy (engine HTTP subprocess) | 18866+ onward |
| tela | CLI one-shot (default) / serve resident | Subprocess `tela render` / client connects to `tela serve` | serve 18890+ onward |
| ComfyUI | Client-only connection to a user instance | `/api/prompt` + `/api/history_v2` + `/api/view` + `/api/interrupt` | User instance 8188 (**never bind**) |

## License red lines (one criterion for all three)

1. Third-party provider = separate process / HTTP service; neolab has **zero imports, zero source-code
   copies, zero bundled distribution** (no vendored binaries, no auto-download).
2. Provider = a documented **user-installed prerequisite** (tela: `install.ps1`; ComfyUI: the user's
   existing bundle / launcher).
3. tela BUSL-1.1: personal / non-commercial or revenue < USD 1M allowed for production use; switches
   to Apache-2.0 on 2030-12-07 — local personal use is within the grant; if Studio is later
   distributed commercially, the grant terms must be re-reviewed or the user installs and manages it
   themselves.
4. ComfyUI GPL-3.0: an HTTP client connection does not constitute a derivative; custom-nodes licensing
   = the user's installation-side responsibility, stated in docs; workflows from third parties = an
   arbitrary-node execution surface, must be stated for distribution scenarios.
5. Precedent anchors: `engine/docs/plato_keys.md` (borrowing tela's ideas without copying source),
   `engine/vendor/comfyui_vdn_h3/VENDOR.md` (Apache-2.0 subset + sha256 reconciliation).

## Degradation semantics (no fake numbers)

Provider jobs have no neolab metrics / provenance embedding / determinism self-check / session ledger —
the task card's `provider` column is labeled explicitly (neolab is the default), `request._degraded`
lists the degraded items (`metrics` / `provenance` / `determinism` / `session_ledger`), all visible on
screen.

## Error identification (2026-12-14)

Errors returned by external providers carry the engine's identification across the whole chain, so you
can tell at a glance which family it is when troubleshooting:

- **Error envelope**: `{"error":{"code","message","provider"}}` — the `provider` field says
  `tela` / `comfyui` (the extra on `sendErr`; the code itself is unchanged, the five documented failure
  codes stay as they are).
- **Error text**: if the family name is missing, a `[tela]` / `[comfyui]` prefix is added
  (`providerTaggedText`; no duplicate prefix if the text already contains the family name) — task
  cards, the monitoring page, and toasts all display it verbatim; the identification travels with the
  text.
- **Job failure detail**: ComfyUI's `status_str` only says "error"; `comfyFailureText` does its best to
  fish out `exception_message` / `message` detail from `status.messages`; tela CLI failures still carry
  the OOM / error lines from stderr (`telaFailureError`).
- **Persistence**: external job failures land in task history with `code=provider_job_failed`, and the
  error text contains the family name — the provider column and error-code column on the monitoring
  page's "Recent jobs" reconcile accordingly.
- **Diagnostic logs**: provider probe failures / submission rejections / polling failures / job
  failures / cancellations all go into the host diagnostic log ring (the "Logs" panel on the monitoring
  page, `source` = provider id; written to `<data root>/logs/studio.log`).

## Health-drift ledger (2027-01-01)

Borrowing Agent-Reach's channel health tier model: "was fine last time, broken now" is more worth an
alarm than "always bad". One shared probe per leg (`probeLeg` in `core/providers/health.ts`) — the
providers route row generation, the capability surface (`GET /studio/features`), and the inspection
consume the same instance, no second copy; the mapping table consumes existing probe results (engine
handle three states / adapter probe / management-leg proc state), no new criteria invented.

- **Five states**: `ok` / `missing` / `broken` / `not_started` / `unknown`.
  - neolab: `engineHandle.ready` → ok; unavailable with code → broken; starting → unknown (jitter not
    recorded).
  - tela cli: exe missing → missing; present → ok.
  - tela serve: proc not running → not_started; running but probe fails → broken; ready → ok.
  - comfyui: exe unset and unreachable → missing; management-leg proc not running → not_started; error
    response → broken; 200 → ok.
  - Unreadable / exception → unknown (**not entered in the change ledger, does not overwrite the last
    known state** — prevents jitter from flooding the screen).
- **State source of truth** `<data root>/cache/provider_health.json`: one row per leg,
  `{state, code, message, ts}`.
- **Change ledger** `<data root>/logs/provider-changes.jsonl`: appended only when state **changes**,
  `{ts, leg, from, to, code, message}`; recovery (broken→ok) is also recorded. The read side is
  `GET /studio/providers/changes` (newest first + limit/offset pagination, shape follows
  `/studio/agent/audit`; bad rows are skipped and counted as skipped). `GET /studio/providers` ends
  with `changes` (the most recent few entries).
- **Inspection scope = configured families** ("configured = selected"): neolab is always in (default
  family) ∪ tela (`tela_exe` non-empty or `tela_mode=serve`) ∪ comfyui (`comfyui_base_url` or
  `comfyui_exe` non-empty). **Unconfigured families are never probed, never entered in the ledger,
  never logged** (the root of irrelevant logs). Config takes effect hot: the 30s inspection
  (`HEALTH_PROBE_MS`, a code constant) re-reads settings every round, so a change swaps the set next
  round.
- **A leg leaving the set** (the user clears the config) = silent ledger removal: delete the state
  entry, record no change, emit no log (the user's own action is not drift); a leg newly entering the
  set = build a baseline on cold start (first entry does not report drift).
- **Cold start**: state file missing = build a baseline, report no drift; bad file = fall back and
  rebuild + warn once (not silent).
- Write failures only warn, never crash (the ledger is not the inspection's success criterion).

## GPU discipline (P2.5 policy slot)

No two heavy provider jobs concurrently on the same card: while an external job is in flight, a new
external submission is **explicitly rejected** (409 `provider_busy`); no invisible queueing; neolab
does not participate in this gate (the engine has its own budget and streaming). The gate's read
criterion is unchanged (`torch.cuda.mem_get_info` measured headroom; `nvidia-smi` is only a side
note).

## Port discipline

- 8188 / 8191 are **never bound** (stock ComfyUI and the stock Neo-Studio desktop service); 8188 = the
  user-managed ComfyUI, and the provider only connects as a client.
- tela serve uses the host port range 18890+ (avoiding the engine's 18866+ and Studio's 8765).
- Bench temporary instances (for A/B reconciliation) use the 8195 range and are collected right after
  the run.

## Asset criterion

The model path's single source of truth remains the model root (R6, `NEO_MODEL_ROOT` default
`F:\models`); the adapter resolves roles into **absolute paths** fed to the external engine (tela
requires it — bare-name resolution is a flat layer with no recursion; ComfyUI is natively same-source
via `extra_model_paths`). Missing component = explicit rejection (`provider_asset_missing`); no
silently picking a different component, no auto-fetch (generation never auto-fetches).

## Boundary review record (Phase 1 T2.3)

- No ComfyUI runtime import: the engine core R2 guard (`test_no_comfy_import.py`) is untouched; the
  Studio-side provider adapter only issues HTTP, zero imports.
- No writing to `custom_nodes`: this project has no plugin shape; the ComfyUI leg only connects to the
  user's instance.
- Ports do not overlap: see above; temporary instances collect their process tree after the run
  (`taskkill /T /F`).
- Evidence ledger: `engine/reports/comfyui-provider/evaluation.md`,
  `engine/reports/tela/evaluation.md`.