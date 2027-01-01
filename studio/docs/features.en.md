# Capability Activation Status Surface (`GET /studio/features`)

> **English** (this document) · **中文**: [features.md](features.md)

> **Mirror convention**: this file is the English mirror of [`features.md`](features.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

Studio-ization of the Agent-Reach channel-tier model: a read-only aggregated surface laying out "which
features are on, whether they are good, and if broken, what is broken" as one row per shape. **It is a
separate dimension from the `caps` tier on the settings page (local capability = machine capability
bits)** — this surface governs **feature activation and health**; the caps tier governs machine
capability bits.

## Row shape

```
{id, kind, tier, label, state, detail, action}
```

- **tier**:
  - `default` — the neolab engine (default family);
  - `optional` — tela, comfyui, the LLM chain;
  - `experimental` — extensions (in-process execution; the trust view is in `docs/extensions.md`).
- **state** (each leg consumes an existing criterion, nothing newly invented):
  - provider legs → the health-drift ledger `probeAllLegs` (`core/providers/health.ts`, five states
    `ok` / `missing` / `broken` / `not_started` / `unknown`);
  - LLM leg → `llm.isReady` (keys are write-only; the read side only gets a mask);
  - extensions → the `/studio/ext/list` error ledger **passed through verbatim** (no whitewashing);
  - model library → `model_families.listing` (recognized / unclassified counts, **loaded on demand, no
    polling**) — the counts share the same source as `/studio/models` (the same `listingCached`);
  - model families → the gap scan (`scanGaps`, the same instance as `studio_models_gaps`).
- **action** (activation is actionable, decided 2027-01-01), two shapes:
  - `{kind: 'fetch_family', family}` — when a model-family row has missing components, it shows a
    "Fill gap" button; clicking it goes through the existing hub route
    `POST /studio/models/hub/start_batch` (the same path as the wizard's one-click gap fill and
    `studio_model_fetch`; an explicit user action, not passing the agent write gate, with the same
    discipline as existing UI fetching). The family → missing-component-id resolution is a single
    shared instance (`resolveFamilyGapIds` in `core/model_hub.ts`; three call sites consume the same
    one, no second copy).
  - `{kind: 'jump', href}` — other rows jump to existing deep links: `#/settings?tab=providers` (tela /
    comfyui — activation is essentially a configuration path), `#/settings?tab=llm` (LLM),
    `#/settings?tab=agent` (extensions), `#/settings?tab=caps` (neolab), `#/models` (model library).
    The provider start/stop management leg already sits in settings / monitoring; this surface does not
    build separate controls.

## Locations

- `host/src/core/features.ts` — the read-only aggregation `buildFeatureRows(svc)` (the only
  implementation).
- `host/src/plugins/info.ts` — `GET /studio/features` is mounted in the `/studio/*` auth group.
- `web/src/views/monitor.ts` + `web/src/lib/monitor-view.ts` — the "Capability status" block on the
  monitoring page: tier badge + state + detail (broken rows displayed verbatim); family rows with
  missing components show a "Fill gap" button (enqueue is an explicit ledger, going through the hub's
  existing polling); other rows are jump deep links. Data fetched on a 30s tick (same cadence as the
  host health inspection) + fetched on mount.

## Criteria

- **One leg blowing up only lands on that row** (state is an explicit ledger); it does not blow up the
  whole aggregation (probeLeg is already contained internally; the aggregation's fallback still shows
  missing legs).
- Keys are write-only: the LLM row's detail only has a mask (`maskKey`), no plaintext.
- No silent degradation: LLM not ready = `missing` (not reported as ready); the extension error ledger
  is verbatim (loaded + errors = `broken`, detail is the original text); model library with the engine
  not ready = `unknown` (no invented numbers).
- Read-only: this surface writes no state (fetching goes through the existing hub routes; no separate
  write point is built here).