# VRAM window and resident card yielding

> **English** (this document) · **中文**: [vram-window.md](vram-window.md)

> **Mirror convention**: this file is the English mirror of [`vram-window.md`](vram-window.md)
> (Chinese, the source of truth). When the Chinese document changes, update this mirror in the
> same commit.

> Secondary document split out of [`engine_api.en.md`](engine_api.en.md): `engine_api.md` keeps only the HTTP / CLI contract itself.
> This document is the Chinese source of truth; the English mirror lives in the same directory as `<name>.en.md`.

## GPU VRAM window (free VRAM before GPU tasks, always restore afterwards)

On a 24 GiB card the engine and the local LLM service (Strata, `127.0.0.1:8080`) fight over VRAM; open a window before running GPU tasks.
Wrapper script = `scripts/harness/gpu_window.py`:

```
python scripts/harness/gpu_window.py --reserve-mib=20000 -- python scripts/harness/m6_engine_smoke.py --family=krea2 --lora=...
python scripts/harness/gpu_window.py --perf -- python scripts/harness/m6_engine_smoke.py --family=krea2 --size=1024x1024 --steps=20 --lora=... --baseline
python scripts/harness/gpu_window.py --dry-run -- python scripts/harness/lokr_gpu_check.py
```

- **Two unload ports, do not mix them up**: `POST :8765/engine/session/unload` only releases the engine's resident weights (no auth);
  the Strata-side `POST :8080/unload` is what actually returns the LLM's whole VRAM block to the card.
- **Strata control-port contract** (`Authorization: Bearer <key>` + `Content-Type: application/json` + a body,
  and the request must not carry an `Origin` header — its `_own_page` treats "no Origin" as non-browser and only then lets it through):
  `GET /metrics` (the new schema no longer carries `engine.vram_free_mib` / `expert_cache_mib` / `vram_elastic`; only
  `live.state` can be read as window state; restore verification always goes through the `/v1/vram` response body, not `/metrics` fields),
  `POST /v1/vram {"reserve_mib": N|null}` (elastic return, `null` = back to the startup reserve),
  `POST /unload[?wait=s]` (200 `unloaded|not loaded` / 409 `busy`),
  `POST /load` (200 `loaded` / 503 + `Retry-After`). The key is taken from `--api-key=` > env > `%LOCALAPPDATA%\Strata\launch\*.json`.
- **The gate only trusts `torch.cuda.mem_get_info`** (same source as `probe_vram`'s live VRAM ledger). `nvidia-smi` reads high on Windows
  (measured on this machine: nvidia-smi reports 1369 MiB free, the engine reports 21767 MiB free) — it goes into reports as a footnote only, never as the go/no-go criterion.
- **Mode convention**: default `auto` = **full unload** (`/unload` -> task -> `/load`). Elastic (`--mode=elastic`) squeezes the expert
  cache from 13 GiB down to the 1 GiB level (measured 13068 -> 1024 MiB); Strata's prefill slows noticeably during the window, so request it
  explicitly only for "small window + second-level reclaim"; **performance measurement must use `--perf`** (forces full unload: leftover elastic
  allocations pollute the VRAM ledger and per-step time). The restore cost of full unload: `/load` returning `loaded` in 0.01 s is **deceptively fast**;
  refilling the expert cache measures **145 s** (cache 6548→12960 MiB, `vram_free_mib_after=2116`). Restore gate = `/load` 200; only the elastic path with a
  verifiable baseline judges whether the expert cache refilled to ≥60% of pre-window (`cache_refilled`); the full-unload path lacks a baseline under the
  new schema and is annotated `cache_gate=unavailable` (no fake PASS, no hard fail because of it). `--keep-down` skips restore when running multiple rounds.
- Restore happens in `finally` (the LLM is loaded back even if the task failed); restore failure = non-zero exit + printing the monitor page link;
  the whole process lands in `reports/gpu_window.json` (free MiB before/after, returned MiB, actual mode and whether it downgraded, task exit code).

### Provider generalization (`--provider=strata|lmstudio|ollama|auto|none`, default `auto`)

The LLM side no longer hardcodes Strata: the window logic coordinates any local LLM through the adapter contract
in `scripts/harness/llm_providers.py` (`probe/unload/load/reserve/reserve_release/capabilities/watch`). Provider names
live only in the harness layer (R8 exempts `scripts/`); the engine core never sees provider names.

- `auto`: probe the known ports (strata:8080 / lmstudio:1234 / ollama:11434) and take whichever responds; several responding at once =
  explicit reject (`provider_ambiguous`, requires naming via `--provider`, no silent choice); none responding = `provider_unavailable`.
  LM Studio is probed only at :1234 (app running but server not started does not count as an auto candidate, avoiding ambiguity with Strata);
  when named explicitly with `--provider=lmstudio`, coordination goes through the `lms` CLI (works app-only too).
- `none`: coordinate no LLM at all; mode is forced to `off` (lands as `mode_note`); the window gate/watch still run.
- **Capability probing is load-bearing design**: `reserve()` probes per provider, never assumes. Strata elasticity is an **opt-in startup
  parameter** (`--vram-elastic` / config `vram_elastic: true`), not an engine limit: when the engine was not started with elasticity,
  `POST /v1/vram` returns 400 ("VRAM needs an engine started with --vram-elastic") →
  `reserve=unsupported`; the same engine started with elasticity returns 200 ok (measured 2026-12-16: shrink 2.08 s /
  reclaim 2.57 s, NVML whole-card used −10.7 GiB, see `reports/llm_providers/evaluation.md` §D) →
  probing automatically marks `supported`, the same code path runs the whole elastic flow, **zero code changes** in both directions
  (`tests/test_llm_providers.py` pins this property). LM Studio / Ollama have no runtime VRAM scaling → always
  `unsupported`.
- **Explicit fallback, no die and no silence** (P1.4): `--mode=elastic` on an engine that does not support elasticity falls back to full unload, landing the code
  `reserve_unsupported_fell_back`; when the engine floor is below the requested reserve it lands `reserve_insufficient_fell_back`
  and falls back. Both go into the report (`reserve_fell_back` / `mode_used`) and stderr.
- Control plane (measured 2026-12-15): Strata REST :8080 (Bearer key, `/metrics /unload /load /v1/vram`);
  LM Studio REST :1234 is inference-only, control plane = `lms` CLI (`load/unload/ps`); Ollama REST :11434
  (`/api/tags /api/ps`) + `ollama stop` CLI (no REST unload port; requests auto-reload).
- The startup-time VRAM cap is another lever (`strata launch --set vram_reserve_mib=N`; the engine deducts before sizing):
  measured to pay off at 256K context (12 GiB reserve → engine keeps 12407 MiB, 146 tok/s; 16 GiB → cache floor 344 MiB,
  68 tok/s; 16 GiB + `--mtp off` → 8.4 GiB occupied, engine keeps 16513 MiB, 67 tok/s); at 1M context it is blown through by runtime
  allocations (evidence `reports/llm_providers/`). The runtime `/v1/vram` and this startup-time cap are not the same source.

### Provider generalization (`--provider=strata|lmstudio|ollama|auto|none`, default `auto`)

The LLM side no longer hardcodes Strata: the window logic coordinates any local LLM through the adapter contract
in `scripts/harness/llm_providers.py` (`probe/unload/load/reserve/reserve_release/capabilities/watch`). Provider names
live only in the harness layer (R8 exempts `scripts/`); the engine core never sees provider names.

- `auto`: probe the known ports (strata:8080 / lmstudio:1234 / ollama:11434) and take whichever responds; several responding at once =
  explicit reject (`provider_ambiguous`, requires naming via `--provider`, no silent choice); none responding = `provider_unavailable`.
  LM Studio is probed only at :1234 (app running but server not started does not count as an auto candidate, avoiding ambiguity with Strata);
  when named explicitly with `--provider=lmstudio`, coordination goes through the `lms` CLI (works app-only too).
- `none`: coordinate no LLM at all; mode is forced to `off` (lands as `mode_note`); the window gate/watch still run.
- **Capability probing is load-bearing design**: `reserve()` probes per provider, never assumes. Strata elasticity is an **opt-in startup
  parameter** (`--vram-elastic` / config `vram_elastic: true`), not an engine limit: when the engine was not started with elasticity,
  `POST /v1/vram` returns 400 ("VRAM needs an engine started with --vram-elastic") →
  `reserve=unsupported`; the same engine started with elasticity returns 200 ok (measured 2026-12-16: shrink 2.08 s /
  reclaim 2.57 s, NVML whole-card used −10.7 GiB, see `reports/llm_providers/evaluation.md` §D) →
  probing automatically marks `supported`, the same code path runs the whole elastic flow, **zero code changes** in both directions
  (`tests/test_llm_providers.py` pins this property). LM Studio / Ollama have no runtime VRAM scaling → always
  `unsupported`.
- **Explicit fallback, no die and no silence** (P1.4): `--mode=elastic` on an engine that does not support elasticity falls back to full unload, landing the code
  `reserve_unsupported_fell_back`; when the engine floor is below the requested reserve it lands `reserve_insufficient_fell_back`
  and falls back. Both go into the report (`reserve_fell_back` / `mode_used`) and stderr.
- Control plane (measured 2026-12-15): Strata REST :8080 (Bearer key, `/metrics /unload /load /v1/vram`);
  LM Studio REST :1234 is inference-only, control plane = `lms` CLI (`load/unload/ps`); Ollama REST :11434
  (`/api/tags /api/ps`) + `ollama stop` CLI (no REST unload port; requests auto-reload).
- The startup-time VRAM cap is another lever (`strata launch --set vram_reserve_mib=N`; the engine deducts before sizing):
  measured to pay off at 256K context (12 GiB reserve → engine keeps 12407 MiB, 146 tok/s; 16 GiB → cache floor 344 MiB,
  68 tok/s; 16 GiB + `--mtp off` → 8.4 GiB occupied, engine keeps 16513 MiB, 67 tok/s); at 1M context it is blown through by runtime
  allocations (evidence `reports/llm_providers/`). The runtime `/v1/vram` and this startup-time cap are not the same source.

## Idle card yielding for resident services (serve elasticity, `neolab serve`)

A resident service **holds the card** after loading weights into the session: other programs (LLM engines, other services)
that need VRAM have nowhere to go. The yield-watch thread (`EngineAPI.start_yield_watch`, started by `server.main`, collected by
`on_shutdown`) gives up residency **when idle**, and the caller reloads on demand afterwards — criteria and thresholds all live on the
parameter surface, **no environment variables**.

Parameters (`neolab serve` and `python -m neolab.core.server` share one set; defaults are the right column below):

| Parameter | Default | Meaning |
| --- | --- | --- |
| `--yield on\|off` | `on` | Master yield switch: `on` = yield when idle / when others need the card; `off` = weights resident, never yield |
| `--yield-idle-s N` | `60` | Yield after this many idle seconds; `0` = ignore idle, yield only by pressure |
| `--yield-other-mib N` | `512` | Yield when others have taken this much **VRAM** past the threshold (baseline taken at the moment residency starts) |
| `--yield-poll-s N` | `1.0` | Watch poll interval in seconds (floor `0.01`) |

Non-numeric or out of range = **the service fails to start** (`yield_knob_invalid`, exit code 2, one stderr line); no silent run on defaults.
Non-CUDA devices do not start the watch (there is nothing on the card to yield).

Criterion order = severity: `gpu_unreadable` > `idle` > `other_program_gpu` > `ram_low`.
Three disciplines (FreeVideo §4 / plan §4.7, same shape):

- **No reading, no holding**: unreadable card = yield immediately; no holding on an invisible criterion;
- **Baseline is taken at the moment residency starts** (the instant the queue drains and the session holds residency) — a drop on the card = something else took it;
- **Every yield is measured**: `EngineSession.yield_release` walks the gradient (`keep_role(role, off)` → `unload`),
  then books by the **plateau (no growth for 3 s) / cap (20 s)** convention; unreadable = that axis `false`, never fabricated.

**Both axes measured, axis names always `vram` / `ram`** (2026-12-16): measurements show same-machine contention lands on
**memory**, not VRAM (VRAM sits empty at 21 GiB while the LLM still drops to 3.97 tok/s, returning to 61.56 after yielding), so the yield
ledger books both axes, and the axis names are `vram` / `ram` — no more mixing host / "memory" / "VRAM" vocabularies:

| Axis | Fields |
| --- | --- |
| VRAM | `vram_freed_mib` / `vram_free_mib_after` / `vram_recovered` |
| RAM | `ram_freed_mib` / `ram_free_mib_after` / `ram_recovered` |

**Both axes plateau before both count as returned** (any axis capping = that axis honestly books `false`); returning one axis does not pretend both are fine.

In-flight jobs (`queued` / `running`) = no yield and no evaluation; the baseline is retaken when the next one drains.
Every yield lands in `session.yield_ledger` (cap 20 entries, including failure reasons), exposed via `health`'s
`session.yield`; the currently effective convention is in `health.yield_watch`.

```
neolab serve --port 8765                                  # 缺省：闲置 60 s 就让卡
neolab serve --yield off                                  # 只持有，不让（独占机器时）
neolab serve --yield-idle-s 30 --yield-other-mib 1024     # 紧一点：与 LLM 引擎同机常驻
```

`health` example (yield convention + yield ledger, both axes present):

```json
{"yield_watch": {"idle_limit_s": 60.0, "other_growth_mib": 512.0, "poll_s": 1.0},
 "session": {"yield": {"count": 1, "last": {"reason": "ram_low",
   "vram_freed_mib": 8, "vram_free_mib_after": 22641, "vram_recovered": true,
   "ram_freed_mib": 27171, "ram_free_mib_after": 28853, "ram_recovered": true,
   "seconds": 6.3}}}}
```