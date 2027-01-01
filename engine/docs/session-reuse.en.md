# Session reuse and preloading

> **English** (this document) · **中文**: [session-reuse.md](session-reuse.md)

> **Mirror convention**: this file is the English mirror of [`session-reuse.md`](session-reuse.md)
> (Chinese, the source of truth). When the Chinese document changes, update this mirror in the
> same commit.

> Secondary document split out of [`engine_api.en.md`](engine_api.en.md): `engine_api.md` keeps only the HTTP / CLI contract itself.
> This document is the Chinese source of truth; the English mirror lives in the same directory as `<name>.en.md`.

## Session reuse (cache key and dynamic VRAM scheduling)

Sessions are keyed by `(family, device, dtype, weight path set, quant, attn, LoRA fingerprint, plato_key)` — the loaded artifact is
jointly determined by these; missing one item reuses the wrong weights across requests (a second shot that changed `quant`/`attn` would
directly reuse the model loaded by the previous one; `plato_key` changes which tower the conditioning role loads — donor projection tower
vs target tower; empty string and absence share the key). A key change unloads and reloads the whole session; no partial invalidation.

The VRAM budget is an **advisory reminder, not a gate** (dynamic-aware version; comparison against ComfyUI's loading/eviction policy in
`reports/engine-core/comfyui-loading-comparison.md`): before the session's first load, `budget_advisory` probes the live VRAM ledger
(`info["budget_probe"]`: driver free + in-process cached blocks + allocated/reserved); the estimate takes the family's
`budget_by_quant[quant]` by tier (missing tier falls back to the `budget_peak_mib` scalar), then adds the family hook
`budget_transient_mib(options)`'s **shape-aware transient term** (activations vary with resolution/frame count, same concept as ComfyUI's
`estimate_memory`; shape input goes through options' width/height/frames, injected by the core on both the image and video sides;
hook absent/None = 0, the tier baseline is self-sufficient); when the estimate exceeds what is available, `info["budget_advisory"]` is
written into the session (**once per session**; Studio reads metrics for reminder display; the key shape carries `base_peak_mib` /
`transient_mib` / `shape` books) — **never a reject**. Why not a gate: a static threshold cannot see other processes' occupancy,
resolution-driven activation demand, or fragmentation state; the real exit for insufficient VRAM is runtime `vram_oom`
(structured diagnostics + full unload, no retry).

Two runtime enforcement points (same convention as ComfyUI):
- **Fragmentation guard** (`fragmentation_guard`, two boundaries): when in-process cached blocks (reserved − allocated) exceed
  25% × total available, `empty_cache()` returns the segments. ① The DiT-load boundary for TE-first families (`pre_dit_load`) —
  after the TE unloads, the pool holds large segments cut by the old weight shapes, while the DiT wants segments of another set of shapes;
  without returning segments, reserved overtops allocated (unguarded measurement 16692 vs 13146 MiB, a 16G card is certain to OOM);
  ② the conditioning boundary (`post_condition`, after TE placement, before sampling) — `release_role` no longer `empty_cache`s (pool policy);
  without trimming, reserved overtops physical VRAM during sampling and spills into system memory via WDDM paging
  (q21 512² measured 31.5GB > 24.4GB, step time 0.08→4.6 s/step; after trim, per leg 150.9→27.6s / 103.6→16.9s, PNGs bitwise identical,
  reports §7.4). Sub-VRAM families self-gate below the threshold and do not trigger (krea2/z_image; the back-to-back speedup surface is unaffected).
- **OOM fallback** (`run_guarded`, wrapping the load/sampling/decode three segments): CUDA OOM = probe + VRAM ledger tail
  (`memory_summary_tail`) into `details` → full unload → explicit `vram_oom` failure.

Estimates must come from **opened-window measurements**, not guesses (discipline unchanged: fake numbers discredit the reminder).
Z-Image's tiers: the output path M-Z2 `reports/gpu_window_zimage_t2i_{int8,bf16}.json`, 832x1216 / 9 steps / CFG=1.0, with TE+DiT+AE
resident throughout — int8 code hangs directly at peak 13969 MiB, bf16 tier peak 19769 MiB; the family `budget_peak_mib=21000` takes
the bf16 tier + 1024x1408 upscale margin. M-Z1's 16000 is the DiT-only convention (`reports/gpu_window_zimage.json`,
int8 6.48 GiB / bf16 12.14 GiB); any change to the role surface requires re-measuring.

The staged-loading VRAM policy is declared by the family (the core writes no role literals): `condition_roles` / `sampling_roles` /
`decode_roles` decide who loads at each stage; `te_unload_after_condition` + `release_role_after_condition` = place the conditioning
tower after conditioning is encoded (Z-Image measured release 7.49 GiB); `unload_dit_before_decode` + `release_role_before_decode` =
drop the DiT before decoding, then load the AE.

Conditioning-tower residency tiers (`FamilySpec.te_residency` + request bit `residency`), three tiers:
`off` = unload on the spot (factory default, consistent with past entries); `cpu` = land resident on CPU (pinned preferred; `promote_roles`
promotes back onto the card before the next shot reuses it, an order of magnitude faster than re-reading the same weights from disk);
`vram` = stay on the card (the sampling-phase peak pays for this residency). Sessions **auto-downgrade** by margin (`vram` unable to pay
falls back to `cpu`; quantized pieces that cannot land on CPU fall back to `off`); the landed tier is written into `metrics.te_residency` —
declaration and fulfillment are booked separately. Z-Image's factory declaration is `cpu`: int8-tier TE 4.2 GiB / bf16-tier 7.5 GiB;
CPU residency keeps the sampling-phase peak from growing by a single digit (`vram` would blow through a 24G card at the bf16 tier).

The pre-decode DiT goes through the **same** tier machinery (`FamilySpec.dit_residency` + request bit `dit_residency`): when
`unload_dit_before_decode` is on, that role no longer has only the "unload on the spot" path — it stays on the card / lands resident on
CPU / is unloaded, per the landed tier. The downgrade criterion uses true free VRAM; the margin book (`residency_room_mib`) and the need
book (`residency_need_mib`) both go into `session.info`, and the landed tier into `metrics.dit_residency`. Z-Image's factory declaration
is `vram` (keep on the card from the start): the int8 tier's 6.3 GB is payable during decoding → **zero movement per shot**; the bf16
tier's 11.5 GB also **truly stays on the card** ("staying on the card" is a zero-allocation action and should not be gated by "free <
resident" — that criterion only holds for "promoting back from CPU"; measurement showed this made bf16 waste 1.22 s of movement per
shot). Downgrade by margin only when **tensors must move**. (The decode peak is unchanged; the next shot's pinned promote-back is
0.43 s, still 20× faster than the 8.9–9.4 s disk re-read.) The CPU tier's pinned buffers are kept resident and reused by the **host
shadow table** in `quant/mount.py` (`host_shadow_bytes` booked); when the role is truly unloaded, `release_role` returns them
(`host_shadow_dropped_bytes`).

Block-level streaming auto-downgrade (when VRAM is insufficient): before loading, the core tiers the family-declared streamable roles
(`FamilySpec.stream_roles`, default dit/te) by "role resident volume (header estimate) + margin vs available VRAM" — fits = `resident`
(whole set resident on the card, old behavior); does not fit = `block_stream` (block groups stay in host memory, the forward pass moves
blocks up/down card-by-card, peak ≈ one block + activations; base `quant/streaming.py`, isomorphic to MiniMaxH3's always-on streaming).
**Downgrade is explicitly booked**: the actual tier is written to `metrics.dit_load_mode` / `metrics.te_load_mode` (`null` = this shot
did not go through the core decision; the streaming tier can be `block_stream` or `partial_stream(K/N)`, see the next paragraph).
Interaction between streaming-tier roles and the residency policy: `vram` cannot be fulfilled (whether the whole set fits is precisely
the premise of streaming) → books the `cpu` account and records `freed` as 0 (no tensors moved, so no "VRAM saved" claim); the layout
(resident small blocks on the card + block groups in the host + hook) is itself reusable state, and `promote_roles` is skipped for
streaming tiers (promoting the whole set back = all block groups onto the card, defeating the point of streaming).

Partial residency (2026-12-11, starting with MiniMax-H3 int8): streaming tiers are no longer an either/or. The core passes
`<role>_resident_budget_mib = usable_mib − margin` (same margin convention as the gate) to the family; the family computes bytes per
group (`resident_bytes`, not the whole-set mean) and picks the resident prefix K/N; the remaining blocks still go through the streaming
hook. Booking: `metrics.dit_load_mode=partial_stream(K/N)`, `dit_resident_blocks` / `dit_total_blocks`; at every job start the core
recomputes the budget by the **current shape** and `rebalance`s (down first then up; K does not stick across footprints); before
decoding, `keep_role` lands only the resident subset on CPU, and the next shot promotes back the same subset (streaming blocks were
already in the host). Missing budget (family does not consume the key) = conservative full streaming (old behavior). The controller only
moves weight positions, never changes compute order/dtype (the resident/streaming/partial three tiers are bitwise identical).
Verification force-switches (not in the request contract): `NEO_DIT_STREAM` / `NEO_TE_STREAM` = `1` force streaming, `0` force
resident-on-card, unset = auto. Families that always stream and self-manage (video families) declare `stream_roles=()` to stay outside
the decision. `NEO_<ROLE>_RESIDENT_BUDGET_MIB` (e.g. `NEO_DIT_RESIDENT_BUDGET_MIB`, integer MiB) = forced partial budget, overriding
the automatic "available − margin" value (same convention at load time and at every start-point rebalance), used for the "what if the
gate let K through" contrast experiment; illegal values are explicitly rejected (`residency_unsupported`). Measured 2026-12-12
(reports/perf/h3_video_bench_20261212-150458.json, 864x480x73/20 steps int8): forcing K=52 full residency was actually slower than the
gate's automatic partial 47/52 (mean_step 2.69–2.76 vs 2.08–2.26 s, free_mib=0 during sampling, WDDM paging); the three tiers' outputs
are bitwise identical by sha — the margin model's conservative position is performance-optimal, not merely safe; do not loosen it.
`NEO_VRAM_SIM_MIB` (integer MiB) = simulate total VRAM (small-card contrast verification, not in the request contract): the
decision-side readings of gate / advisory / residency downgrade / pool return are clamped by used conservation (free = cap − true used,
floor 0), so a 24G card walks the 16G/12G small-card downgrade decision path; **simulates decisions only, not physics** (allocations
still land on the real card; no real small-card OOM / paging). Illegal values explicitly rejected. The CLI explicit parameter
`--sim-vram-mib` (`image` / `video` / `plan`, local process-level) is synonymous with that env and takes priority (explicit parameter >
env > unset; validated at construction time) — the printing surface for "which tier a 12G card would take + per-item decision reasons"
is `neolab plan`. The same round measured the cudaMallocAsync backend (`PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`): it does not
shrink the pool (reserved 22176 vs native 22000), free still 0, step time slower and unstable
(reports/perf/h3_video_bench_20261212-164817.json) — the allocator backend is not the bottleneck of residency paging.
The initial margin value `STREAM_MARGIN_MIB=3072` (awaiting calibration from streaming-acceptance measurements; krea2 pilot: under the
image footprint the resident-on-card DiT transient is ≤250 MiB, the default margin is already ~12× conservative; the four-family slope
calibration lacks a dedicated-probe convention — stage snapshots cannot see the true mid-step peak,
`reports/perf/p2_prefetch_krea2_20261210.json` §p3_methodology_finding).

Streaming prefetch tier (`prefetch=True` or `NEO_STREAM_PREFETCH=1`, default off, not in the request contract): while group i computes,
group i+1's weights are DMA'd onto the card asynchronously over a dedicated copy stream from pinned host staging (dual streams + event,
borrowing ComfyUI WF `model_prefetch`'s "single-block lookahead" concept). **Peak ≈ two weight groups + activations** (one extra block
group vs the synchronous tier; krea2 measured +842 MiB; be careful enabling on small cards before the margin includes the prefetch
term). Pure movement optimization: zero changes to the numerical path; acceptance criterion = PNGs bitwise identical (krea2 256²
measured: prefetch == synchronous == resident-on-card bitwise; warm step time 0.98→0.59 s ≈ 1.66×; the first shot pays a one-time
pinned staging cold start of ~2 s, amortized over back-to-back shots; evidence
`reports/perf/p2_prefetch_krea2_20261210.json`). Why default off: the gain is measured, but the peak position is not yet in the gate
margin and the cold-start cost is not calibrated — a calibration batch will set the default.

Pool policy: unloading a role within one shot does **not** `empty_cache()` (CUDA segments are left for the next stage and the next shot
to reuse; Windows has no `expandable_segments`; rebuilding segments per shot = `reserved` grows to 2× during sampling and `free` goes
to 0). The end of a shot is returned to the OS in one batch by `session.settle()` (the `finally` at the image/video entry points,
reached on failure and cancellation too). A cache-key change (swap family / swap weights / swap quant) = whole-session unload; the pool
is cleared then.

Condition cache (family hook `condition_cache_key`, performance benchmark 2026-12-10): the stage machine queries the session-level
cache (LRU cap 4; entry tensors live in host memory, promoted back onto the card at MB level ~ms on hit) **before** loading the
conditioning role — a hit skips the entire promote-back/encode/place segment for the conditioning role (z_image int8 measured saving
~1.05 s/shot: back-to-back warm round 2.91→1.86 s, same semantics as ComfyUI's node cache); a miss takes the original path and writes
the cache. The key is declared by the family and **cache correctness is the family's responsibility**: every input that affects the
conditioning tensors must enter the key (z_image = TE piece + TE quant tier + prompt; giving `None` with refs = no caching); when
unsure, give `None`. A session model-set change / full unload (`get_assets` key change → `unload`) clears the cache; nothing persists
across requests. A hit books `metrics.cond_cache_hit=true` and `promote_counts` does not grow (evidence is in the ledger, not the
declaration); the numerical path is untouched — bitwise reproduction of same-seed outputs is self-proven by PNG sha256 (probes and
ledgers: `reports/perf/cond_cache_probe_*.json`, `reports/perf/zimage_vs_comfyui_20261210.md` §3.2).

LoRA is injected only during sampling (`apply_loras` / `release_loras` in pairs; the stage machine's `StageRunner.sampling` `finally`
guarantees the hooks come off); nothing is injected at load time. For the `metrics.lora` convention in snapshots, see the LoRA
injection section above.

## Preloading and readiness probe (`POST /engine/session/load`)

The last leg of the wizard-style "download → verify → start" flow: load the family's weights into the resident session so the first
image shot does not wait for a cold load. The contract is the same shape as generation jobs — enqueue 202 + job snapshot,
`kind="preload"`, on the **same serial queue** as image/video output (no VRAM contention, cancellable, visible on the monitor page):

```json
{"family": "z_image", "models": {}, "quant": "", "attn": ""}
```

- `family` is required (`auto` must reverse-resolve via the DiT weight paths given in `models`, same path as generation requests);
  `models` / `quant` / `attn` use the same vocabulary and convention as generation requests; defaults land on the family factory tier /
  the first legal attention tier (the code-system fact convention of `default_quant_for`); the landed values are written back into the
  job request and echoed in the success snapshot's `metrics`.
- The role set = the family-declared condition/sampling/decode stages ∩ resolved paths (`ref_condition_roles` and `decode_role_flags`
  switch roles are not preloaded — preloading serves reference-free probes / first-shot image output).
  The all-roles-resident VRAM book is only an advisory reminder (`budget_advisory` lands in `metrics.session`, not a gate;
  insufficient VRAM surfaces as runtime `vram_oom`).
- **Never fetches**: missing piece = 400 `model_required` / `model_not_found` (`details.catalog` gives fetch guidance).
  Fetching (`download` / the Studio model page) and starting (this route) are explicitly separated — the same discipline as the generation path.
- The success snapshot's `metrics`: `{family, roles, quant, attn, loaded_seconds, session}` (`--brief` strips the `session` detail).
  `loaded_seconds` is this shot's load wall clock (cold/hot difference is plain to see).
- **Session-reuse alignment**: the cache key contains `quant`/`attn` (see the section above) — reuse is only hit when the preloaded tier
  matches the generation request's tier (reuse evidence = the generation job's load count does not grow). The Studio wizard's readiness
  probe aligns to this convention: the preload echoes the resolved tier, and the probe shot submits a minimal generation with the same
  tier (`steps=1`, smallest legal size, fixed seed, `out_prefix="probe/…"`); job success = readiness is **verified**, not assumed.
- Command line: `neolab preload <family> [--model role=path] [--quant] [--attn] [--base-url]` — client mode warms up the resident
  service (polls to terminal state; `--detach` only enqueues); local mode = this machine's cold-load baseline (VRAM released when the
  process exits).