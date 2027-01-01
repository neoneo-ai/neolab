# Agent loop (in-process autonomy) design acceptance

> **English** (this document) · **中文**: [agent-loop.md](agent-loop.md)

> **Mirror convention**: this file is the English mirror of [`agent-loop.md`](agent-loop.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

> Status: landed (2026-12-16). Plan true source: repo root `.kilo/plans/1797411314387-self-agent-loop.md`
> (this document carries its decision items and implementation rules; when the plan and this document disagree, the plan wins and this document is corrected).

## Decisions (confirmed with the user 2026-12-16)

1. Shape = **general autonomous task loop** (open planning + tool calls + iteration), not a fixed pipeline.
2. Host = **the Studio Node host** (TypeScript); the engine (Python) has zero changes.
3. Action protocol = **a unified JSON action protocol** (no OpenAI tools parameter; runs on all endpoints).
4. Action surface = **reuse the 49-tool registry in `core/agent/tools.ts`**; write tools are likewise under the `agent_writes` gate,
   and audit likewise goes into `agent-audit.jsonl`. One gate, one audit, zero new concepts.
5. Interaction = **a dedicated Agent page + SSE step stream**, with a cancel button.
6. Persistence = **persisted history, no resume**; after restart, in-progress runs are marked `interrupted` (accounted explicitly).
7. Concurrency = **a single active run** (one globally across all sessions; a second launch explicitly 409s); each run carries a **step cap**
   (default 40, input 5..200 clamped), hitting the cap explicitly gives `agent_budget_exceeded`.
8. Sessions = **persistent conversation containers; one session can contain multiple runs** (session ⊇ run); a new session = a new context;
   history = the session list + per-run / per-step replay within a session.
9. Context continuation = **automatic carry + capped truncation**: a new run in a session automatically carries the old conversation history (most recent 40 entries /
   60000 characters); over the limit it truncates from the front, noted explicitly in the step stream and the run record; history is used for continuation only, not for resuming.
10. **The decision leg = streaming** (revised 2026-12-16; originally non-streaming): `llm.streamChat()` puts per-segment live frames on the step stream,
     and accumulates the body at the tail before parsing the action — the parse point is not in the middle of the stream; thinking segments only go on screen, not into parsing;
     the persisted ledger holds only the whole tail `llm` record (live frames are viewed and discarded, not persisted).

## Boundaries and reuse (no second implementation)

| Face | Reused piece |
| --- | --- |
| LLM leg | `streamChat()` in `core/llm.ts` (streaming; secrets in-only same rule) |
| Action surface | The `core/agent_tools.ts` registry (lookup / execution / `AgentToolError` codes / audit all reused) |
| Engine jobs | `core/engine_forward.ts` (`forwardEngine` / `fetchJobSnapshot` / `pollJobEvents`) |
| GPU/LLM VRAM | The machine-level sharedManager in `core/llm_window.ts` — the generation leg already goes through the window ledger; the loop does not open another set |
| Task center | `recordSnapshot` in `core/task_center.ts` (provider = `neolab-agent`, accounted explicitly) |
| Auth / route gate | `API_PATHS` in `kernel/studio.ts` (add `/studio/agent/`) + the token gate |

## State machine and action protocol

Run states: `running → succeeded | failed | cancelled | budget_exceeded | interrupted`.

Each step = one streaming LLM decision + at most one action execution:

1. Assemble messages: the system slot (the loop template + the tool list snapshotted from the registry at run start, so the prompt and tool surface do not drift)
   + the session's existing conversation (carried with the cap truncated) + this run's goal.
2. Streaming decision: per-segment live frames (`llm_live`) on screen; the body accumulated at the tail.
3. Parse the action JSON: strip markdown fences, take the first complete `{…}`; on failure → a correction message retries, at most 2 times within the same step;
   on a second failure, explicit `agent_action_parse_failed`; no silent shape change.
4. `tool`: look up the registry and execute; an unknown tool explicitly gives `agent_tool_unknown` (fed back into the conversation, not crashing the run);
   generation-type tools return the job id and the loop internally polls to terminal, feeding the artifact reference back into the conversation.
5. `finish`: the run lands `succeeded`, and the summary goes into the record.
6. Step cap hit: explicit `agent_budget_exceeded`; no silent truncation.

The action JSON has only two shapes:

```json
{"action": "tool", "tool": "<registry tool name>", "args": {…}}
```
```json
{"action": "finish", "summary": "…"}
```

No `response_format: json_object` (some endpoints do not accept it); rely on the prompt contract + tolerant parsing.

## Skills (Kilo-style progressive disclosure, landed 2026-12-17)

Two decisions (confirmed with the user 2026-12-17): **A the agent uses skills autonomously** + **B run-level skill binding**.
Reference = Kilo Code's approach: a compact catalog in the system slot, the body fetched on demand (catalog resident, body lazily loaded).

- **Tool surface** (two read-only tools, `core/agent/tools.ts`): `studio_skills_list`
  (mirrors `GET /studio/skills`: `scanSkills()` rows, without bodies) and `studio_skills_load`
  (mirrors `POST /studio/skills/load`: full rows with body + defaults). Thin shells reuse `core/skills.ts`,
  error codes verbatim same-source as the routes (`skills_not_found` 404); read-only tools are not under the `agent_writes` gate;
  the MCP face auto-exposes with zero changes (the registry is the single source of truth; Kilo / Claude / dsh use it via `/mcp`).
- **System-slot catalog**: `skillSnapshot()` snapshots from `scanSkills()` at run start — compact entries
  `- <id>: <title> [category; tags: …]`; character budget `SKILL_CATALOG_MAX = 6000`; over the limit it truncates from the tail
  and appends an accounted note (not silent). Same discipline as `toolSnapshot()`: startup snapshot, prompt and skill surface do not drift.
  Rule 7: when the goal involves style / aesthetics / prompt writing, pick a skill from the catalog → `studio_skills_load` to fetch the body →
  compose the prompt following the body's composition / vocabulary / validation / output format; `defaults` merge into the generation tool inputs,
  and parameters explicitly given in the goal take priority over defaults.
- **Packaged recipe skills** (2026-12-23): the preset pool includes the `task`-class workflow recipe `gen_preset_craft`
  (guided preset creation for generation: self-check → assemble candidates → user selection → trial runs accounted → persist only the named ones) —
  process knowledge lives in the skill, while the hard contracts (write gate / shape gate / error codes) all live in the tools; discoverability = the catalog snapshot line
  + a pointer in the `studio_gen_presets_save` description + run-level binding, three paths.
- **Run-level binding (B)**: `POST /studio/agent/run` input `skill` (optional, skill id);
  `startAgentRun` validates via `loadSkill`; a named-but-missing skill is explicitly rejected 404 `skills_not_found` (same code as the route),
  and no run is created. When bound, the system slot gains rule 8 + a skill section (title + defaults JSON + body, capped at `BODY_MAX` 20000);
  the `RunRecord.skill` field (empty string = unbound; the read side falls back; old records do not crash). The binding section coexists with the catalog:
  the agent can still list / load other skills.
- **Web face (kilo-style composer)**: the input box is one bordered box — the textarea and the bottom bar live inside the same box; the bottom-bar chip row
  (skills / model / reasoning tier — `chipSelect`, the same chip shape; the model list is fetched from the endpoint, the reasoning tier shares the settings page's list,
  default follows the config tier) + a single launch / stop button at the bottom right (the same slot: idle = launch send shape, running = stop square shape);
  delete-session moves onto the session row, appearing only on hover; **the session sidebar is removed — session history goes into a centered recent list on the initial page**
  (default 3 rows + "Show more / Collapse" opening internal scroll; clicking a row opens that session, hover deletes); the new-session button moves to the bottom bar
  (returns to the initial page); the binding-slot chip is accounted explicitly `Bound skill: <title>` (a label only, no body laid out);
  when bound, the goal box summary carries the skill slot; `engine.ts` `startRun` carries skill / model / reasoning, and `AgentRun.skill`.
  Two input-box enhancements (kilo-style): `@` mentions of **files on local disk** (pure logic split into its own pieces: web `lib/agent-mention`
  handles token recognition / the local gate / filtering / selection replacement; host `core/agent/mentions` handles id resolution and the system-slot accounting —
  later logic such as video reference-image slots and more local sources grows on these two pieces). Source rules: local disk roots
  (gallery / output / input / custom mounts); cloud coordinates do not count as local and do not enter the list; the text tier does not enter the picker
  (a mention is a real file). Rows carry a preview slot (images lay thumbnails, videos lay the first frame — `preload=metadata` lets the browser fetch the
  first frame itself; when neither can be laid, a type-letter placeholder);
  the list interleaves by type (each type's newest rotates first, so the default view does not let one type fill the front rows); the overlay = a kilo-style menu:
  type top row (All / Image / Video / Audio, click one to narrow) → directory rows (click a directory segment to narrow, sub-tiers drill further,
  the back row on narrowing returns to the full library) → file rows (directory segment right-aligned) → two bottom entries: **Browse asset library…** (opens the asset picker overlay;
  on selection it replaces the @ token and records the id — no page jump) and **Browse local files…** (desktop only: the shell's `pick_file` system
  file dialog; browser direct does not lay it out; an absolute path returned is accepted as-is — the engine takes disk paths). Replacement always replaces the @ token;
  a second @ is not stacked on top of it;
  arrows / Enter / Esc select and collapse, and the selection becomes `@<basename>`; mentioned ids are sent with the run as `mentions`, and the host resolves each one
  via `resolveId` (asset coordinates) or accepts an existing absolute local path as-is, into the system slot with explicit accounting (`id · name · type · path`); rule: the video-generation leg puts the mentioned image
  path into the `studio_gen_video` asset slot (reference / first-last-frame anchors follow the goal's intent), and the image leg writes the mentioned asset content into
  the prompt, with the text body read via `studio_media_text(id)`. Manual typing exits recall mode); at the cursor head position ↑↓ recalls the global
  goal history (`GET /studio/agent/history`, newest first, adjacent duplicates folded).
- **Run-level model and reasoning-effort override**: run inputs `model` / `reasoning_effort` (kilo-style composer selector);
  `startAgentRun` folds them into `runCfg` (`config.model` / `config.reasoning_effort`, accounted explicitly); the decision leg
  `streamChat` receives the override tier; a bad effort tier is explicitly rejected with `llm_config_reasoning_invalid` (same source as the config write side).
- **Not done**: skill write tools (save / delete do not enter the `agent_writes` surface) — this phase only reads, never writes;
  no new settings keys (`skill` rides the request input, same rule as `max_steps`); no fuzzy skill matching
  (the agent matches by id / title / tags from the catalog itself).

**Visual evaluation**: after a generation reaches terminal success, probe the vision capability by the **endpoint's declared rule** (no guessing the model name); with the capability, artifacts go through
`llm.imageDataUrl()` (long side 768 JPEG) into the next conversation turn; a tier without the capability is noted **explicitly** as "no visual evaluation this turn",
without pretending to have looked (no silent degradation).

**Cancel**: one cancel slot per run; effective between steps, stopping the loop; an in-flight engine job is cancelled through the same `studio_job_cancel` leg.

## The reliability trio (borrowed from Kilo Code, landed 2026-12-17)

Plan true source: `.kilo/plans/1797514303391-agent-reliability-trio.md`. No changes to the action protocol, the MCP face, the engine, or the settings keys. All three are code constants:

| Constant | Value | Landing |
| --- | --- | --- |
| `LLM_RETRY_MAX` | 2 (retries beyond the first attempt) | `llm.ts` |
| `LLM_RETRY_BASE_MS` | 1000 (backoff 1s / 2s) | `llm.ts` |
| `TOOL_RESULT_MAX` | 4000 characters | `loop.ts` |
| `CONTEXT_SUMMARY_MAX` | 8000 characters | `sessions.ts` |

- **Transient retries land in two seams**:
  - `llm.ts`: `LlmError` gains `httpStatus` (the endpoint's raw status code; today a 429 is squashed into status 400,
    indistinguishable from a permanent 4xx); a new export `isTransientLlmError` (`llm_timeout` / `llm_unreachable` /
    `llm_http_error` with httpStatus 429 or ≥500; missing key, permanent 4xx, and bad JSON do not retry);
    the sole non-streaming egress `request()` wraps a backoff retry loop (every chain benefits), and each retry `console.warn`s
    one line of English ASCII. **`streamChat` is untouched** (a mid-stream retry would give the frontend SSE consumer duplicate frames).
  - `loop.ts`: `executeRun` wraps `chatWithRetry` (catches errors thrown by `deps.chat`; on a transient hit, backs off and retries,
    each retry taking a fresh accumulated body; the parse-correction loop is nested inside it). **The cancel slot is checked before every launch**: a run cancelled
    during backoff no longer burns subsequent full calls, and throwing also lands `cancelled` (the outer catch accounts the cancel slot explicitly).
    Each retry's `appendStep` notes "LLM transient error (<code>), retry n/2" (data files in Chinese rule).
    Retries exhausted and still failing → the current failure path (code verbatim). Live frames are viewed and discarded; duplicates appear on screen only once,
    and the noted accounting is explainable. The backoff formula `transientRetryDelayMs` shares one copy with the `request()` seam (exported from llm.ts).
- **Tool result cap (single seam)**: at the `feedText` (`tool result [name]: …`) construction site, cap once to
  `TOOL_RESULT_MAX` (`fsutil.cpSlice`), with the tail note `…[result truncated, original N characters]`; dialog /
  `sessions.appendLog` / `agentRuns.appendStep` share the same truncated text, and the three places do not diverge.
  The generation leg `compactGenResult` and the visual-evaluation image message are not truncated.
- **Context compaction (marker semantics)**: `takeContext` becomes marker-aware (a synchronous pure function) — find the last
  `context_summary` entry (index m); the carry baseline = m+1, and the marker body is carried as a prefix (the first user message,
  with the fixed header line "Summary of prior conversation (compacted):"); the tail segment caps from the end per the existing 40 entries / 60000 characters;
  dropped entries go into `pending: {prior, segment}` (prior = the old marker body; empty string when there is no marker).
  Orchestration (`loop.ts executeRun`, injection seam `summarize`, default = `llm.chat` non-streaming, run-level cfg):
  with `pending` → compress into a summary (the prompt requires preserving goal evolution / artifact names and paths / chosen parameters / error codes /
  user constraints and decisions, dropping pleasantries and verbose tool output) → cap at `CONTEXT_SUMMARY_MAX` (over the limit accounted explicitly) →
  `appendSummaryMarker` (append-only compatible, monotonic, not recomputed) → this turn's conversation = summary prefix + tail segment verbatim
  (the dropped entries are already covered by the summary; no separate truncation is counted). **Summary failure falls back explicitly**: no marker written, keep today's
  from-the-front truncation path + the noted accounting (no silent degradation). The run record gains a `context_compacted` bit
  (coexisting with `context_truncated`, each accounted separately). UI replay renders `context_summary` entries as
  note rows (prefix "context compaction", same shape as `note`).
  - Implementation note (deviation from the plan): the marker lands at the log tail (append-only), so a mechanical re-take of `takeContext`'s
    tail segment is empty — this turn's conversation instead carries "summary prefix + first-turn tail segment verbatim", not losing the tail; future runs carry the summary via
    the marker prefix path plus the new entries after it. Three supporting pieces: the goal-slot log lands after the marker
    (when later runs carry the baseline m+1, the goal rides the tail segment and is carried, not frozen outside the window); when the dropped-entry payload exceeds
    `CONTEXT_CHARS_MAX`, rows are dropped from the front keeping the most recent (the payload is bounded); the marker-carry message is built solely by
    `summaryMarkerMessage` (shared by takeContext and the loop side, so the format does not drift).

## Routes (`plugins/agent_loop.ts`)

| Route | Semantics |
| --- | --- |
| `POST /studio/agent/sessions` | New session → `{session_id, title}` (201) |
| `GET /studio/agent/sessions` | Session listing (paged) |
| `GET /studio/agent/sessions/{id}` | Session record + conversation history (limit paging); unknown 404 `agent_session_not_found` |
| `DELETE /studio/agent/sessions/{id}` | Cascade-delete run records and step logs; a session with an in-flight run 409 `agent_run_busy` |
| `POST /studio/agent/run` | `{goal, session_id?, max_steps?, skill?, model?, reasoning_effort?, mentions?, plan_mode?, readonly_mode?, tool_scope?}`; empty goal 400 `agent_goal_missing`; LLM not ready 409 `llm_key_missing`; global in-flight 409 `agent_run_busy`; `session_id` defaulted auto-created; a named-but-missing `skill` 404 `skills_not_found`; bad `reasoning_effort` tier 400 `llm_config_reasoning_invalid`; `mentions` resolved one by one via `media.resolveId` (unrecognized 400 `media_id_invalid`, nonexistent 404 `file_not_found`, over 12 400 `agent_mentions_too_many`); bad `tool_scope` tier 400 `agent_scope_invalid` / `agent_scope_unknown` (see "Run-level tool scope" below) |
| `GET /studio/agent/history` | `{limit?}`; global goal history (newest first, adjacent duplicates folded) — the input box's ↑↓ recall reads from here |
| `GET /studio/agent/runs` | Global run listing (paged) |
| `GET /studio/agent/sessions/{id}/runs` | In-session run listing |
| `GET /studio/agent/runs/{id}` | Full run record + persisted steps; unknown 404 `agent_run_not_found` |
| `GET /studio/agent/runs/{id}/events` | SSE: replay persisted steps first, then attach the live tail; the terminal `final` closes the stream |
| `POST /studio/agent/runs/{id}/cancel` | Cancel (effective between steps) |
| `POST /studio/agent/runs/{id}/message` | Mid-run steer (`{text}`): queued, not preempting, injected before each step's LLM decision → `{queued}` (202). Run missing 404 `agent_run_not_found`; empty text 400 `agent_steer_empty`; not in flight 409 `agent_run_not_running` (the copy directs: awaiting_user goes to answer, awaiting_approval goes to approve); queue full (5) 409 `agent_steer_queue_full` |

## Persistence (`<data root>/agent/`)

```
sessions/<sid>.json        Session record: title (first goal truncated), created/updated, run count
sessions/<sid>.log.jsonl   Conversation history append-only (each entry carries run_id ownership; kind includes
                           goal/action/tool_result/note/context_summary/steer —
                           context_summary is the compaction summary marker; steer is the mid-run steer original text)
runs/<rid>.json            Run record: session_id / goal / state / steps / tool_scope (tool family
                           whitelist; empty table = all pass) / config snapshot (no secrets) /
                           artifact references / terminal summary / duration / context_truncated and context_compacted bits
runs/<rid>.steps.jsonl     Step log appended per step (ts / step / kind / content or summary; steer notes carry
                           the data.steer shape-recognition bit)
```

Write failure only warns and does not crash the run (same rule as audit). Startup sweep: `running`-state runs are all relabeled `interrupted`;
the session conversation history is kept as-is.

## Error codes (explicit; the UI can branch on them verbatim)

`agent_run_busy` (409) · `agent_run_not_found` (404) · `agent_session_not_found` (404) ·
`agent_goal_missing` (400) · `agent_action_parse_failed` (run terminal state failed) ·
`agent_tool_unknown` (fed back into the conversation, not crashing the run) · `agent_budget_exceeded` (run terminal state) ·
`agent_scope_invalid` (400: `tool_scope` not a string array or an empty array) ·
`agent_scope_unknown` (400: an unrecognized tool family; the copy carries the valid family list) ·
`agent_tool_out_of_scope` (fed back into the conversation, not crashing the run; the copy carries the allowed family list) ·
`agent_steer_empty` (400) · `agent_run_not_running` (409) · `agent_steer_queue_full` (409) ·
`skills_not_found` (404: the bound / load-named skill does not exist — verbatim same-source as `/studio/skills/load`) ·
`llm_config_reasoning_invalid` (400: a bad run-level reasoning effort tier — same source as the config write side) ·
LLM-leg error codes pass through verbatim (`llm_*` untranslated).

## Landing points

- `host/src/core/agent_sessions.ts` — session records / conversation log / context carry and truncation / cascade delete.
- `host/src/core/agent_runs.ts` — run persistence / read / step log + live frames / startup sweep.
- `host/src/core/agent_loop.ts` — state machine + action parsing + the global single-run gate + budget + cancel;
  LLM / tools / polling / vision probing are all injection seams (tests hit them directly).
- `host/src/plugins/agent_loop.ts` — routes + SSE; `kernel/studio.ts` `API_PATHS` adds `/studio/agent/`;
  `app.ts` mounts the plugin + startup sweep.
- `web/src/views/agent.ts` + `web/src/lib/agent-view.ts` + `web/src/engine.ts` (the `agent` client
  and `openAgentRunEvents`) + registry / main.ts wiring.

## Acceptance

- `host/tests/agent_loop.test.ts` (vitest, 24 cases): finish / parse retry / cap / cancel /
  unknown tool / write-gate pass-through / generation-leg polling / global single-run 409 / session add-delete-query and cascade /
  **the full context-compaction chain (marker persisted + carry with the summary prefix + dropped entries do not enter the summary + the goal slot lands after the marker) /
  summary-failure fallback (no marker + truncation accounted) / the single-seam tool-result cap (dialog / log / step share one copy) /
  transient retry (first throw 429, noted retry then success; permanent 401 does not retry, code verbatim; cancel during backoff no longer burns subsequent calls)** /
  startup sweep /
  **contract acceptance (in-loop tool output verbatim same-source as the registry handler output)** / route gate /
  **bound-skill body + title + defaults into the system slot (the run record carries the `skill` bit) / unknown skill 404 without creating a run /
  skill catalog snapshot into the system slot and over-budget explicit truncation / run-level model and reasoning override into the decision leg, bad effort explicitly rejected /
  @-mentioned assets resolved into real files with system-slot accounting, unrecognized ids explicitly rejected / the global goal history scans all session logs,
  newest first, adjacent duplicates folded**.
- `host/tests/agent_loop_http.test.ts` (vitest, 9 cases, **the full-chain layer**): a local OpenAI-compatible
  mock server (`node:http`, SSE streaming frames + status-code tiers + non-streaming JSON tier) pinned into `llm_config.json` —
  `streamChat` is really wired into the acceptance: request body `stream:true` and the messages shape / the decision accumulated into an action /
  steps persisted / cancel / global single-run 409 / parse retry exhausts with the explicit code / SSE replay (including "live fragments are not persisted") /
  the task-center `neolab-agent` row / audit jsonl /
  **streamChat-leg transient retry (first request 503 → the loop backs off, retries, then succeeds) /
  request() leg transient retry (summary request 503→200 → the marker persists, the mock counts requests) /
  full chain with a skill (with the real `streamChat` wiring, the system slot carries the skill body and defaults; a named-but-missing skill explicitly 404s) /
  full chain with model and reasoning override (the request body carries the override bits)**.
  No key, no GPU, no external network — runs by default in CI.
- `web/tests/js/agent.test.mjs`: the terminal-state set same rule / human-readable state / step rows and history rows /
  **the `context_summary` marker rendered as a note row (prefix "context compaction")** /
  the artifact name takes the last segment / the session title / wiring guardrails / **the bound-skill slot pure logic (empty → empty string, hit → title,
  an unrecognized id shown verbatim) + the bottom-bar chip row (skills / model / reasoning) and binding-slot wiring + the single launch-stop button +
  session-row hover delete + the initial page's centered recent list and the old sidebar removed + engine client skill / model / reasoning pass-through**.
- `web/tests/js/md.test.mjs`: acceptance for the `lib/md.ts` minimal markdown renderer — escape first, then assemble syntax
  (the script cannot swallow it) / fences taken whole with inner syntax not swallowed / an unclosed fence does not crash / inline code, bold, italics, links /
  lists, headings, and rules become blocks / the agent page's decision slots (streaming live and tail-whole, historical decision slots) go through mdToHtml,
  prefix labels are plain text, and tool-result slots stay verbatim (the JSON is not swallowed by syntax).

## Explicitly not done (this phase)

Engine zero changes; the MCP face untouched; no checkpoint resume; no parallel multi-runs; no new settings keys
(`max_steps` rides the request input); no session rename / archive / search; no cross-session context sharing;
the context cap is a code constant and does not enter the settings page.

## Plan mode (2026-12-17, additional borrowing: a toggle + approval pause)

### Phase split and state machine

A plan-mode run enters the **planning phase** (the read-only tool surface) → produces a structured step list (the `plan` action) → the run pauses
`awaiting_approval` (releasing the single-run gate) → user approval enters the execution phase (the plan goes into the system slot) / rejection replans with feedback.

- **Planning phase**: the tool surface only passes read-only registry tools; generation / write tools explicitly feed back `agent_plan_phase_forbidden`
  (not crashing the run, the same discipline as `agent_tool_unknown`); `plan` (→ `awaiting_approval` + releasing the gate) and
  `finish` (succeeded, accounted with no generation) are allowed.
- **Execution phase**: the system slot carries the approved plan section (the step list); each phase's rules are accounted separately into the system slot (prompt and phase do not drift).

### Approval route

`POST /studio/agent/runs/{id}/approve`, body `{decision: 'approve'|'reject', feedback?}`:
- Unknown run 404 `agent_run_not_found`;
- Non-awaiting state 409 `agent_run_not_awaiting`;
- approve → re-grab the single-run gate (occupied 409 `agent_run_busy`) → back to `running` into the execution phase;
- reject → feedback fed into the conversation + back to the planning phase (`plan_replans` +1).

### New run-record bits

- `plan_mode: boolean` (chosen by the user at launch);
- `plan: PlanStep[]` (the approved plan steps);
- `plan_replans: number` (the replan count).

The startup sweep only changes `running` → `interrupted`; `awaiting_approval` is kept (the user's decision hangs, nothing in flight).
Cancel during awaiting is allowed → `cancelled`; session cascade delete is allowed (awaiting does not count as in-flight).

### Constant

| Constant | Value | Landing |
| --- | --- | --- |
| `PLAN_STEPS_MAX` | 12 (title ≤120 / detail ≤400 characters) | `loop.ts` |

### Web face

- The composer bottom bar gains one chip toggle "Plan first" (`chipSelect` same shape, default off); `engine.ts` `startRun`
  passes `plan_mode` through.
- The run view: `awaiting_approval` renders a plan card (the step list + approve / reject-with-feedback buttons); after the decision, the card
  accounts the decision result and feedback explicitly; pure logic is separate and testable (`lib/agent-view.ts`).

## Run-level tool scope (`tool_scope`, landed 2027-01-01)

Tools are split into five **families**: `read` / `gen` / `write` / `shell` / `ext` (each tool has exactly one family;
the family table lives in `core/agent/tools.ts` — gen / shell are claimed wholesale by domain definition blocks, write by a name table, the rest default to read;
extension tools default to `ext`, fixed where the loader accounts).

- `POST /studio/agent/run` input `tool_scope` (family whitelist): default = all pass; not a string array or
  an empty array → 400 `agent_scope_invalid`; containing an unrecognized family name → 400 `agent_scope_unknown` (the copy carries
  the valid family list). The validation code shares a source on the loop side (`validateToolScope`); the route only passes it through.
- The run record's `RunRecord.tool_scope` (empty table = all pass; old records missing the bit fall back to all pass, no crash).
- **Execution-point gate order** (nailed down, adjacent to the planning-phase gate):
  ① planning phase / read-only ban set → `agent_plan_phase_forbidden`;
  ② the scope gate: family not in scope → `agent_tool_out_of_scope` fed back explicitly (not crashing the run; the copy carries the allowed family
  list);
  ③ tool lookup → `agent_tool_unknown`;
  ④ the tool's own gate (writes / shell) as before.
- `readonly_mode` narrows the scope further to `read` (an intersection; it only narrows and never enlarges the master gate).
- The system slot carries the family-whitelist rule (when non-empty, in the same form as the planning-phase rule).
- **Orchestration-leg exemption**: `cancelJob` etc. hit the registry directly via `runToolDefault`, bypassing dispatch (cancel works as usual under the read-only scope).
  The MCP face is unaffected by scope (scope is run-level).
- This phase has no composer UI (the run record and step stream lay `tool_scope` out plainly; replayable).

## Mid-run steering (steerable, landed 2027-01-01)

Borrowing Kilo's steerable: **queued, not preempting** — a steer is injected at the **next step boundary** after the current step finishes,
not preempting the in-flight decision / generation polling (use cancel to interrupt; the semantics do not mix).

- `POST /studio/agent/runs/{id}/message` (`{text}`) → `enqueueSteer`: run missing 404
  `agent_run_not_found`; empty text 400 `agent_steer_empty`; not in flight 409 `agent_run_not_running`
  (the copy directs: awaiting_user goes to answer, awaiting_approval goes to approve); queue full 409
  `agent_steer_queue_full`. Success returns `{queued}` (the queue depth after enqueuing, 202).
- Queue: module-level `Map<runId, string[]>`, cap `STEER_QUEUE_MAX = 5`; FIFO, injected one by one, not merged.
- **Injection point = before each step's LLM decision**: each one goes through `sessions.appendLog(sid, rid, 'user', 'steer', text)`
  (the session log's new kind `steer`; `takeContext`'s generic carry takes effect automatically and `goalHistory` is undyed) +
  the conversation user message (prefixed "[User steer]") + the `appendStep` note (`data.steer` shape-recognition bit, visible on SSE immediately).
- The generation leg in flight is only queued, not preempted; queued messages in awaiting state wait for the run to resume (approve / answer) and are injected at the first step boundary.
- On terminal run state the queue is cleared with `active` (no orphans left); cancel clears it likewise.
- Web face: during a run the input box accepts typing + a separate "Steer" send button on the bottom bar (separate from the stop button, which does not move);
  success clears the input; a queued-pending count sits above the input box (disappearing after injection); a failure code branches with the toast showing the verbatim code;
  `historyLabelOf` gains a `steer` branch (prefixed "User steer", rendered in the same shape as the context_summary marker);
  the pure logic lives in `lib/agent-view.ts` (`steerUiState` / `pendingLabel` / `pendingAfterInjection` /
  `steerErrorText`), and `engine.ts`'s client gains `steerRunMessage`.

### Constant

| Constant | Value | Landing |
| --- | --- | --- |
| `STEER_QUEUE_MAX` | 5 (per-run queue cap) | `loop.ts` |
| `TOOL_FAMILIES` | read / gen / write / shell / ext | `toolkit.ts` |