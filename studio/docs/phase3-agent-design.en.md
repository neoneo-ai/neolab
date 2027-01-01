# Phase 3 design: dsh/agent integration (starting with an MCP server)

> **English** (this document) · **中文**: [phase3-agent-design.md](phase3-agent-design.md)

> **Mirror convention**: this file is the English mirror of [`phase3-agent-design.md`](phase3-agent-design.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

> Status: **3.1 / 3.2 / 3.3 landed (2026-12-13); generation preset library trio + session warm-up back-mount (2026-12-23)** — 49 tools
> (24 read-only + 7 generation jobs and sessions + 18 write operations under a master gate)
> + Streamable HTTP `/mcp` + audit jsonl + isomorphic contract acceptance; 3.4 settings card (the "Agent" section on the settings page) landed (2026-12-23); the stdio shim is not started.
> Anchor = migration plan decision table item 6 (`dsh is a developer preview, explicitly breaking compatibility; the product architecture does not bet on it`,
> recommending an MCP server to start) and the plan's preface ("later phases integrate dsh, letting the agent drive all of studio's capabilities").
> The reference implementation once had two route groups `/neo_mcp/*` and `/neo_agent/*` (cut during migration; see the migration-plan cut list) —
> this design **does not revive the old routes**; it goes with the new plugin shape.
>
> **Landing decisions (2026-12-13, backfilled)**: SDK `@modelcontextprotocol/sdk` pinned to 1.32.2; transport goes through Fastify
> `reply.hijack()` + `req.raw`/`reply.raw` direct (the separate-port fallback was never triggered); tool attachment goes through the low-level `Server`
> (`setRequestHandler(ListTools/CallTool)`) — the SDK's `McpServer.registerTool` only accepts zod schemas,
> while the registry's inputs are plain JSON Schema; the session id is **pre-generated and immediately put into the Map** (the SDK's `sessionIdGenerator`
> only fires during initialize; taking `transport.sessionId` at construction time yields empty — fixed after measurement).

## 1. Positioning and invariants

- **MCP = the stable contract; dsh is just one of its clients.** dsh-family packages never enter studio's dependency graph
  (dsh is a developer preview, explicitly breaking compatibility); dsh, Kilo, Claude, and in-house clients all come in via MCP.
  That way whatever compatibility dsh breaks, it cannot hurt the product architecture — only its own client code is hurt.
- **Tools = thin shells over the same core services as the HTTP routes.** No second capability implementation: MCP tools and the `/studio/*`,
  `/engine/*` routes call the same core modules (media / prompts / recipes / canvas / task_center / engine seam),
  with outbound error codes and capability-bit rules verbatim same-source (repo discipline: no silent degradation).
- **Inherit phase 2's boundaries**: the engine stays Python (the HTTP seam is untouched); the web frontend has zero changes in phase 3;
  the Cordis kernel + thin seam layer (`ctx.studio.*`) are untouched.
- **The agent does not overstep engine authority**: family / quantization / vocabularies / capability bits still defer to the engine manifest and `caps`;
  tools only forward and validate shape, and do not decide on the engine's behalf.

## 2. Integration shape

### 2.1 In-host MCP server (the 3.1 body)

- **Transport**: MCP **Streamable HTTP**, mounted on the existing Fastify instance, path `/mcp`.
  Rationale: studio is a resident service; the agent shares core services in the same process as the service (zero duplicated implementation);
  the auth gate / audit / 503 policy all reuse existing pieces; no new process lifecycle.
- **SDK**: `@modelcontextprotocol/sdk` (npm latest 1.32.2, active), pinned version + `package-lock`.
  `StreamableHTTPServerTransport` is adapted to Fastify via `req.raw` / `res.raw`;
  **if 3.1 measurement shows the SDK transport does not fit Fastify → fallback = a separate loopback port in the same process**,
  the decision lands in this document and PROGRESS (one or the other, no straddling).
- **Auth**: `kernel/studio.ts`'s `API_PATHS` gains `'/mcp/'` — non-loopback peers must carry the token
  (the same gate as the UI); loopback direct is exempt from the token (same rule as the UI: any local tab / process is already exempt,
  the agent scenario is mostly same machine same user, so the risk surface does not grow).
- **stdio shim (3.4, optional)**: stdio-only clients connect via `scripts/agent-shim.mjs` (stdio↔HTTP bridge);
  not part of 3.1.

### 2.2 What is not done

- No multi-user / remote agent scenarios (loopback + token is the boundary).
- The agent does not drive engine-internal parameters (overstepping the manifest vocabularies = explicit engine rejection, the code returned verbatim to the agent).
- The old `/neo_mcp/*` and `/neo_agent/*` route shapes are not revived.

## 3. Tool surface (batched)

Principle: every tool = name + input schema + handler (calling only `ctx.studio.*` and core modules);
output is **isomorphic** with the corresponding HTTP route (contract tests in §5).

### 3.1 Read-only (first batch)

| Tool | Corresponding route / core | Notes |
| --- | --- | --- |
| `studio_media_list` | `/studio/media/list` + `media.ts` | Root / directory / paging / kind views |
| `studio_media_text` | `/studio/media/asset?mode=text` | Text assets (prompt / recipe originals) |
| `studio_prompts_list` / `studio_prompts_load` | `/studio/prompts/*` | Pool listing / fetch body |
| `studio_recipes_list` | `/studio/recipes/list` | Recipe listing |
| `studio_canvas_list` / `studio_canvas_get` | `/studio/canvas/*` | Project listing / single shape |
| `studio_tasks_list` | `/studio/tasks` | Queue + history |
| `studio_info` / `studio_caps` | `/studio/info`, `/studio/caps` | Engine status + capability bits (the agent's self-check entry) |
| `studio_models_list` | `/studio/models` | Model library listing |
| `studio_settings_get` | `/studio/settings` (**read-only subset**) | No secret slots; secrets in-only same rule |
| `studio_gen_presets_list` | `/studio/gen/presets` (GET) | Generation preset library listing (the "My presets" library on the generate page; not the same thing as the turbo acceleration tier) |

### 3.2 Generation and jobs (second batch)

| Tool | Corresponding | Notes |
| --- | --- | --- |
| `studio_gen_image` / `studio_gen_video` | `/engine/image/generate`, `/engine/video/generate`, same forwarding path | Submit returns the job id (`--detach` semantics); the engine 503 gate same rule |
| `studio_session_load` | `/engine/session/load` (POST) | Preload (warm-up): family weights load into the resident session so the first generation does not wait for a cold load; `kind="preload"` uses the same serial queue; **never fetches** (missing parts explicitly rejected with `model_required` / `model_not_found`); the cache key includes quant / attn — warm-up tier and generation request tier must match for a hit to reuse |
| `studio_job_get` / `studio_job_events` | `/engine/jobs/{id}`, SSE event stream | Polling or SSE is the client's choice |
| `studio_job_cancel` | `/engine/jobs/{id}/cancel` | Effective between steps; the code returned verbatim |

Implementation discipline: if forwarding logic still lives in `plugins/engine_proxy.ts`, 3.2 first extracts it into a core helper before attaching tools —
**routes and tools share one forwarding codebase**; no second copy is written.
**Landed (2026-12-13)**: extracted into `core/engine_forward.ts` (tri-state gate + forwarding + job event polling ring + snapshot field set);
the route's forward / SSE stream and the tools share the same copy; `studio_job_events`' `max_ms` defaults to 0 = one-shot snapshot,
>0 = poll until terminal or deadline (returns the events array + timed_out); a bad family is explicitly rejected by the engine before enqueue (smoke tested for real
with `family_unsupported`, without occupying the GPU).

> Back-mount (2026-12-23): `studio_session_load` (session warm-up) joins the 3.2 batch — isomorphic with `/engine/session/load`
> (the input is the request body `{family, models?, quant?, attn?}`, out-of-table fields explicitly rejected by the engine); the in-process loop
> likewise consumes the generation-leg polling (`GEN_TOOLS` set: detach returns the job id → poll to terminal, then feed back), the planning phase shares the same
> ban as generation / write tools (`agent_plan_phase_forbidden`); it does not enter the LLM VRAM window (same rule as the route: the window only covers the two generation calls).

### 3.3 Write operations (third batch, under the master gate)

| Tool | Corresponding | Extra gate |
| --- | --- | --- |
| `studio_prompts_save` / `studio_prompts_delete` | `/studio/prompts/*` | `agent_writes` |
| `studio_recipes_save` / `studio_recipes_delete` | `/studio/recipes/*` | `agent_writes` |
| `studio_canvas_save` / `studio_canvas_delete` | `/studio/canvas/save`, `/studio/canvas/delete` | `agent_writes` |
| `studio_media_take` | `/studio/media/take` | `agent_writes`; **the cloud take leg is reply-coupled, so the agent face only accepts the local root** (explicit `media_cloud_take_unsupported`, not silent) |
| `studio_media_delete` | `/studio/media/delete` | `agent_writes` + before/after presence audit |
| `studio_media_upload` | `/engine/uploads` | `agent_writes` + size gate same as the route (base64 byte input) |
| `studio_gen_presets_save` / `studio_gen_presets_delete` | `/studio/gen/presets` (POST / DELETE) | `agent_writes`; codes verbatim same-source as the route (shape gate rejects `preset_seed_invalid` etc., cap reached `preset_limit_reached`, not in the library `preset_not_found`) |

> Back-mount (2026-12-23): the generation preset library (`data/configs/gen_presets.json`, the same library written by the onboarding page and read by the
> "My presets" chip on the generate page) adds three tools to the registry (`studio_gen_presets_list` read-only + save / delete under the write gate);
> `studio_gen_image` / `studio_gen_video` each gain a `preset` convenience slot: pin back a library entry by id (exact-name fallback),
> and on a hit expand the preset seed into this request, with **explicit inputs always taking priority**; page mismatch / zero hits / duplicate names / video carrying only
> duration are explicitly rejected (`preset_page_mismatch` / `preset_not_found` / `preset_name_ambiguous` /
> `preset_frames_missing`). **This and the turbo acceleration tier are two concepts** (the `preset` key inside seed is the turbo id) —
> the two tools' descriptions point this out to each other, and a mis-fed turbo id with zero hits is explicitly rejected, not silent.

> Landing adjustment (2026-12-13): the design draft originally listed two tools `canvas_place` / `canvas_add_node` — the implementation converged to
> `canvas_save` (the whole project as input is the shape; the agent takes the `canvas_get` shape, arranges nodes itself, and saves) + `canvas_delete`;
> one fewer tool, one fewer copy of node-assembly code duplicating the route.

- **`agent_writes` settings key** (default `false`): the master gate for all 3.3 tools; enters the `settings.ts` whitelist,
  effective hot (read per request, not in RESTART_KEYS). When closed, write tools explicitly return `agent_writes_disabled`, not silent.
- Explicitly **not exposed**: `settings.update` (restart-family keys = the user's decision), model_hub fetch (large download, done by a human),
  pairing token issuance (security-sensitive), cloud writes beyond the read-only cloud root.

## 4. Security and audit

- **Audit**: every tool call (name / parameter summary / result code / duration) appends to `<data root>/logs/agent-audit.jsonl`;
  write operations record before/after snapshots (tools can attach an `auditDetail` hook to add detail: before/after presence on delete / landing point / name, etc.).
  Audit failure only warns and does not crash the tool (same rule as task_center).
- **Error codes same-source**: tool failures return the `{code, message}` shape verbatim identical to the HTTP routes (the agent side can branch programmatically).
- **Secrets in-only**: no tool output contains LLM / hub secret slots (the existing route rule).
- **Audit viewing**: the "Agent" section on the settings page landed (2026-12-23): write gate / terminal sub-gate toggles (checked = persisted, hot-effective) + audit tail listing
  (`GET /studio/agent/audit` read side, newest first + paging, bad rows skipped and counted as skipped); phase 3's body has no UI.

## 5. Phasing and acceptance criteria

| Phase | Content | Acceptance |
| --- | --- | --- |
| 3.1 | Transport + auth + read-only tools | ✅ Landed (2026-12-13): vitest (SDK client driving directly + `inject` route comparison) + `smoke_agent.py` 9/9 |
| 3.2 | Generation / jobs / cancel | ✅ Landed (2026-12-13): same as above + bad family rejected before enqueue (`family_unsupported`, without occupying the GPU) + unknown job `job_not_found`; GPU-leg acceptance manual `--gpu` (the automated smoke does not occupy the GPU, same rule as m9) |
| 3.3 | Write tools + `agent_writes` gate + audit | ✅ Landed (2026-12-13): explicit code when the gate is closed + open-gate write/read/delete closed loop + before/after presence audit on delete (vitest + smoke dual acceptance) |
| 3.4 (optional) | Settings page Agent card + stdio shim | Agent card ✅ Landed (2026-12-23): the "Agent" section on the settings page (write gate / terminal sub-gate toggles + audit tail entry); stdio shim not started |

**Shared egress acceptance (the "parity" spirit of phase 3)**: under the same input, the tool output matches the corresponding HTTP route output
structure / error codes / capability bits verbatim — contract tests in `host/tests/agent_tools.test.ts`.

## 6. Architecture landing points

- `host/src/core/agent_tools.ts`: the tool registry (name → schema → handler) + audit persistence;
  handlers call only core services and the engine seam.
- `host/src/core/engine_forward.ts` (extracted in 3.2): tri-state gate + engine forwarding + job event polling ring +
  snapshot field set — the route's forward / SSE stream and the tools share the same copy.
- `host/src/plugins/mcp.ts`: `inject: ["studio"]`; adapts the SDK transport to `svc.http`; attaches tools from the registry.
- `kernel/studio.ts`: `API_PATHS` gains `'/mcp/'`.
- `core/settings.ts`: the `agent_writes` key (whitelist + validation + exposed via `current()`).
- `GET /studio/agent/audit` (the 3.4 settings card entry): the `readAudit` read side in `core/agent/tools.ts` (sharing the `auditPath` landing
  with `auditToolCall`) + the agent route group (agent_loop.ts; the prefix is already inside the auth gate).
- `kernel/seam.ts` / `kernel/cordis.ts`: zero changes (`ctx.studio.*` suffices; no second seam is built).
- Dependency: `@modelcontextprotocol/sdk` pinned into `host/package.json` + lock (the constraints file is not involved — a pure TS dependency).

## 7. Risks

| Risk | Handling |
| --- | --- |
| dsh breaking compatibility | It is only a client; studio does not import it (§1) |
| MCP SDK evolution / unstable API | Pinned version + the transport adapter is the only contact surface (the same idea as the Cordis seam layer) |
| SDK transport not fitting Fastify | Fallback = a separate loopback port in the same process (decided and recorded after 3.1 measurement) |
| Agent misoperation | The `agent_writes` master gate + audit + explicit codes (no-silent-degradation discipline) |
| Tool surface and route surface drifting | Contract tests (same-input comparison) + the "forwarding logic shares one codebase" discipline |

## 8. Open questions (1–3 landed per the design draft's leaning; the user's 2026-12-13 order "do both 3.2 / 3.3" is the tacit approval)

1. Write-gate granularity: a single `agent_writes` master gate vs a per-tool whitelist? (**Master gate chosen**, rationale: simple, explicit, auditable)
2. Generation tool default semantics: return on submit (detach) vs wait for terminal? (**detach chosen** + `studio_job_get` / `studio_job_events` for follow-up)
3. Audit file: single-file append vs daily rotation? (**Single-file append chosen**; small volume, simple acceptance)
4. 3.4 (settings card / stdio shim) in phase 3 or deferred? (The design draft leans toward deferral, pending 3.3 egress feedback)