# Documentation index (neolab engine)

> **English** (this document) · **中文**: [index.md](index.md)

> **Mirror convention**: this file is the English mirror of [`index.md`](index.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

Docs are organized by **functional module**, not by milestone number (basis: `.clinerules/env.md`,
"from now on, drop milestone numbering... name things directly by functional module"). This directory
and `README.md` already carry no milestone numbers; the old numbering survives only in the evidence
bodies under `reports/` and in provenance comments in `src/`, `tests/`, `scripts/` (that is a historical
ledger, not something to backfill). The old-to-new cross-reference table is in
[`reports/index.md`](../reports/index.md) §3.

---

## 1. Documentation layers

| Layer | File | What you read it for |
|---|---|---|
| Entry | [`../README.md`](../README.md) | What the project is, module map, CLI entry, license |
| Constitution | [`architecture.md`](architecture.md) | **The single authority on layering and dependency direction**; read before changing code; `tests/test_architecture.py` enforces it (R1–R5 + ratchet baseline) |
| Contract | [`engine_api.md`](engine_api.md) | HTTP routes, CLI parameter surface and exit codes, family identification (base model / LoRA / TE / VAE), VRAM window |
| Family | [`z_image.md`](z_image.md) | Z-Image's identification surface, DiT geometry, sampling chain, LoRA, performance ledger |
| Mechanism | [`plato_keys.md`](plato_keys.md) | Plato Keys (H3 conditioning-tower donor projection): principle, key format, calibration pipeline, current ledger |
| Mechanism | [`director-continuity-spike.md`](director-continuity-spike.md) | E1 anchor primitives / continuation chain: record store, prefix pinning, chain concatenation spec, parity criteria and exit conditions |
| Runtime | [`../RUNTIME.md`](../RUNTIME.md) | Interpreter, three environment variables, test lanes and resource gates, startup import budget |
| Evidence | [`../reports/index.md`](../reports/index.md) | Acceptance reports and decision tables archived by module; old milestone name cross-reference; runtime landing-site inventory |
| Skill | [`../skills/neolab/SKILL.md`](../skills/neolab/SKILL.md) | agent task-oriented cookbook: copyable recipes for image/video generation, queries, resident services, fetching, preloading, VRAM windows (Kilo auto-loads it via `skills.paths` in the root `kilo.json`; the contract authority is still `engine_api.md`) |

Reading order: README → architecture → engine_api → RUNTIME → reports/index.
**Architecture questions go to `architecture.md`, interface questions to `engine_api.md`, numeric/performance ledgers to `reports/`.**

---

## 2. Functional module → code → docs → evidence

| Module | Code | Docs | Evidence |
|---|---|---|---|
| Quantization and mount base | `src/neolab/quant/` (header · mount · sidecar · model_index · dequant · gguf · anatomy) | `architecture.md` §2 `quant/` | `reports/quant/` |
| Engine core runtime | `src/neolab/core/` (api · schema · registry · manifest · sampler · image · video · image_prep · server · jobs · cli · session · pipeline · timing · catalog · acquire · wizard) | `architecture.md` §2 `core/` + `engine_api.md` | `reports/engine-core/` |
| Family plugins | `src/neolab/families/` (base · minimaxh3 · qwen21 · krea2 · moss · z_image) | `architecture.md` §4 "which files to touch when adding a family" + `engine_api.md` "family identification" | Subdirectories per family, see below |
| ├ H3 video | `families/minimaxh3.py` + `parts/h3/` + `parts/qwen3vl/` | `plato_keys.md` + `director-continuity-spike.md` | `reports/h3/` + `reports/plato/` |
| ├ Image (krea2 / q21 / flux2) | `families/{krea2,qwen21}.py` + `parts/{krea2,q21,flux2}/` | — | `reports/images/` |
| ├ MOSS-Image | `families/moss.py` + `parts/moss/` | — | `reports/moss/` |
| └ Z-Image | `families/z_image.py` + `parts/z_image/` | `z_image.md` | `reports/spike/` + `reports/perf/` |
| Model parts (grouped by asset) | `src/neolab/parts/` (qwen3vl · q21 · krea2 · h3 · moss · z_image · flux2) | `architecture.md` §2 `parts/` (**why grouped by asset rather than by family**) | Follows the family |
| Leaf utilities | `src/neolab/{errors.py,media/,metrics/}` | `architecture.md` §2 | `reports/media/` |
| Driver and tooling | `scripts/{harness,spike,perf}/` · `tools/` | `architecture.md` §2 "not a library, not imported" + §7 three-layer gates | `reports/{perf,spike}/` |

**`parts/` is grouped by model asset, not by engine family** (`architecture.md` §2): Qwen3VL's
tokenizer / TE / vision tower / VAE are cross-shared by h3 · q21 · krea2, so grouping by family would
make families import each other.

---

## 3. Family status

| Family | Engine declaration | Parts | Status |
|---|---|---|---|
| `minimax_h3` | `families/minimaxh3.py` | `parts/h3/` · `parts/qwen3vl/` | **Done**: t2va dual stream (`17n+5` frame grid), fl2va first/last-frame anchors, ref2va full reference (images ≤9 / videos ≤3 / audio ≤3), TAE preview, latent upsampling |
| `krea2` | `families/krea2.py` | `parts/krea2/` · `parts/qwen3vl/` | **Done**: T2I, reference editing, LoRA (`capabilities.lora=True`) |
| `qwen21` | `families/qwen21.py` | `parts/q21/` · `parts/qwen3vl/` | **Done**: T2I, reference editing |
| `moss` | `families/moss.py` | `parts/moss/` | **In progress · preview**: identification surface + DiT skeleton/load + T2I main-path forward + `predict` + Qwen3.5 conditioning tower + LoRA injection verified on this machine; blocked on the reference-image conditioning surface |
| `z_image` | `families/z_image.py` | `parts/z_image/` · `parts/flux2/` | **Done**: DiT-only cut verified; TE (Qwen3-4B) and AE (Flux.1 16ch) wired |
| `flux2` | No family declaration | `parts/flux2/ae.py` | **Parts ready, family not wired**: only the AE part, borrowed by `z_image` |

---

## 4. Validation gates (three layers)

| Layer | Command | Uses VRAM |
|---|---|---|
| Tier A | `python -m pytest tests -q --tb=short` | No |
| Tier B | `python scripts/harness/import_smoke.py` | No |
| Tier C | `scripts/harness/gpu_window.py` wrapping `m6_engine_smoke.py` + `m6_bench.py` | Yes (~20 GB, runs only after the gate admits it) |

GPU gate: `python tools/gpu_gate.py`; lane splitting and resource gates are in
[`../RUNTIME.md`](../RUNTIME.md).
Tier C baseline is 13.9 GB / 10.9 s, ledger in `reports/engine-core/validation.md`.