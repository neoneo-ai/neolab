# LLM Chains and the VRAM Window

> **English** (this document) · **中文**: [llm.md](llm.md)

> **Mirror convention**: this file is the English mirror of [`llm.md`](llm.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

> Secondary document: the "Modules & Capabilities" table in `studio/README.md` keeps only a one-line
> summary; the details live here.
> Capability activation status is in [features.md](features.md); the agent generation leg is in
> [agent-loop.md](agent-loop.md).

## The five chains

| Chain | What it does |
| --- | --- |
| Enhance | Expands a short prompt into a usable prompt |
| Image reverse-engineering | Writes a prompt from an image (tokens displayed one by one) |
| Video reverse-engineering | Writes a prompt from a video (frames extracted with timestamps) |
| Storyboard | Idea / script → structured shot lines (see [storyboard.md](storyboard.md)) |
| Free chat | Ask directly |

All five chains go through **OpenAI-compatible endpoints**, so switching providers requires no code
changes.

- **Keys are write-only**: the read side only ever gets a mask.
- Provider settings on the settings page are **metadata-driven** — adding one does not touch the frontend.
- Enhance / reverse-engineering **are not in the image-generation input box**: they are independent
  entry points and do not crowd the generation bar.
- The strata tier is local but **requires authentication**: `requires_api_key: true` overrides the
  "no key needed locally" heuristic — in practice a missing key returns 401; the heuristic yields
  to metadata.

## LLM VRAM window

When an LLM is running on the same machine, the engine needs host memory (measured: a D4 render needs
≥ ~25 GiB). The VRAM window frees the local LLM's VRAM and host memory **before the engine job**, and
**must restore them after the job reaches a terminal state**.

- Three adapters: Strata / LM Studio / Ollama.
- The three generation legs plus the agent generation leg **all consume the window**: opened before
  submission, settled at terminal state; a machine-level `sharedManager` keeps a single ledger.
- Restoration happens only when the in-flight count drops to zero — not "as soon as the last caller
  finishes".

### The four tiers

| Tier | Behavior |
| --- | --- |
| `off` | Leaves the LLM untouched |
| `auto` (default) | **Full unload**; if the family estimate says it fits, skip and keep it resident |
| `elastic` | opt-in launch flag `--vram-elastic`; shrinks VRAM only, **does not return host memory** |
| `unload` | Explicit full unload |

All four tiers take effect hot.

The `auto` criterion is **pooled**: `(free VRAM + free RAM) ≥ fileSumMib` — weights may be split
between VRAM and RAM; only when the pool is insufficient does it unload fully. When there is no LLM on
the machine, it explicitly falls to `off` and does not block generation.

The `auto` default of "full unload" exists to **guarantee render success rate**: with a resident LLM on
the same machine, engine D4 needs host memory ≥ ~25 GiB, and keeping it resident would crowd out the
render.

### Elastic-tier boundaries

- 400 → `unsupported` → **explicit fallback to unload with a recorded code**, no silent tier switch.
- Elastic only shrinks VRAM, does not return host memory; when free memory drops below the threshold
  it explicitly falls back to full unload.
- **Elastic tier N = DiT fully resident in VRAM**: `N = max(ditMib, W − hostFree)`, capped by the
  card's total memory.
- Restore gate: cache ≥60%.

### Family footprint estimation (`core/family_ram.ts`)

The criterion is computed from three quantities, not guesses:

| Quantity | What it is |
| --- | --- |
| `fileSumMib` | Sum of the factory-coded components per role (total footprint) |
| `ditMib` | Size of the DiT main-generation role's factory-coded component |
| `residentMib` | Engine measured peak budget takes priority + system floor `floorMib` |

The estimate **prefers the requested quant (`quant`) and named DiT files**: a named component beats a
quant match and its `size_gb` is used directly. Named LoRAs count into the three quantities (basis
`+lora(N)` is an explicit ledger).

Criterion evidence lands in `engine/reports/llm_providers/`.