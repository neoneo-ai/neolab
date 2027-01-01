> **English** (this document) · **中文**: [architecture.md](architecture.md)

> **Mirror convention**: this file is the English mirror of [`architecture.md`](architecture.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

# Architecture Constitution (neolab engine)

> This file is the **single source of truth for layering and dependency direction**. Read it before changing code;
> `tests/test_architecture.py` enforces it against this file.
> Chartered: 2026-11-27 (S0). Revised: 2026-12-07 (S5 directory-shape alignment — `engine/`→`core/`, `families/`
> promoted to the root level). Enforcement mechanism in §6.

---

## 1. The architecture in one sentence

**The engine is a general runtime, families are plugins, parts are assets.** The three depend downward in one
direction and never back:

```
        scripts/  tools/          驱动与工具（不是库，不被 import）
                    ↓
        core/                     通用运行时（家族中立）
                                  api · schema · registry · manifest · sampler
                                  image · video · image_prep · provenance · server
                                  规则：不 import Comfy、不写家族名、不 import 上层零件
                    ↓  插件契约：core 只 import families/base，不 import 具体家族
        families/                 家族声明（插件挂载点，import 即注册）
                                  base · minimaxh3 · qwen21 · krea2 · moss · z_image
                                  插件层允许 import core 的工具件（sampler/registry）
                    ↓
        parts/                    模型零件（按**模型资产**分组）
                                  qwen3vl/ · q21/ · krea2/ · h3/
                    ↓
        quant/                    量化与挂载基座（无模型知识）
                                  header · mount · sidecar · model_index
                    ↓
        errors.py · media/ · metrics/                叶子
```

**Dependency-direction rules (enforced by guards)**

| # | Rule | Enforcement |
|---|---|---|
| R1 | `core/` runtime **must not contain family names** (family declarations live in `families/`, outside the scan surface) | Guard 1 |
| R2 | `core/` **must not import Comfy** (`comfy*` / `custom_nodes`) | `test_no_comfy_import.py` |
| R3 | Lower layers (`parts/ quant/ media/ metrics/` and root modules) **must not import `neolab.core`**; `families/` is the plugin layer and may import core utility pieces | Guard 2 |
| R4 | **Underscore-private names must not be imported** across modules | Guard 3 |
| R5 | `src/neolab/` root level **must not be a flat pile of business modules** (only `__init__.py` and packages allowed) | Guard 4 |
| R6 | Part layer / family layer **must not carry drive-letter asset paths** (single source of truth for asset paths = `core/registry.py`) | `test_architecture.py` |
| R7 | Parts **must not import across assets** (`parts/<A>` must not import `parts/<B>`; shared pieces live in the quant/media/metrics bases) | `test_architecture.py` |
| R8 | `src/neolab/**` **must not import / reference `neostudio`** (monorepo isolation: the engine is the lower layer and must not know the desktop client exists; `scripts/`/`tools/` driver scripts exempt) | `test_architecture.py` |

The reason for R1: writing a family name inside the engine = the engine knows the family = adding a family
requires changing the engine. The survey proved this has already caused a real failure (see §5, debt 1).

---

## 2. Responsibilities of each layer

### `core/` — general runtime
Contracts, lifecycle, registry, artifacts, sampling, serving. **It only knows the "family declaration" data
structure; it knows no specific family.**

- `schema.py`: request / validation / defaults. Does **type and range** validation only; "can this family do this
  thing" lives in `registry.py`.
- `registry.py`: probe family by manifest → validate capabilities → resolve roles. **The single landing point for
  capability checks.**
- `image.py` / `video.py`: sampling lifecycle. Family-specific logic is injected entirely via `spec.hooks`;
  **family names must not appear in the lifecycle**.
- `image_prep.py`: general image preprocessing. Reference conventions are **read from the family declaration's
  `latent.align`**, no family names written.
- `api.py` / `server.py` / `jobs.py`: in-process facade, aiohttp service, serial job table (three faces of the
  same facade).
- `cli.py`: command-line entry (the agent tool surface; the conventions are in the "Command-line entry" section of
  `docs/engine_api.md`) — it only does **argument assembly, transport selection, job polling and exit codes**, with
  zero numerical path: image/video output goes through the `EngineAPI` facade or the `/engine/*` routes. Family
  neutrality is enforced by R1 as well (no family names written; factory quantization presets are obtained from the
  family side via `registry.family_of_request` + `families.base.default_quant_for`); the client leg uses stdlib
  `urllib.request` and introduces no HTTP dependency.

### `families/` — family declaration plugins
**The only place family names are allowed** (R1's scan surface is now only `core/`). Import registers: adding a
family = one new plugin file + one import line in `__init__.py`, zero changes in core.

- `base.py`: the data structure for family declarations + registry + `EngineError`.
- `<family>.py`: family declaration + family-specific hooks (`ref_slots` / `ref_layout` / `ref_audio_rows`).
- `__init__.py`: the registration surface (import registers).
- The plugin layer may import `core` utility pieces (`sampler.simple_sigmas` and similar; `base.py`'s import of
  `registry` stays lazily inside a function) — this is the only "upward" edge in the dependency direction, and the
  R3 guard exempts `families/`.

### `parts/` — model parts
Grouped by **model asset**, not by engine family. Reason: the survey found that real shared structures do not line
up with engine families —

| Asset | Used by which engine families |
|---|---|
| Qwen3VL tokenizer | h3 · q21 · krea2 (**all three use it**) |
| Qwen3VL TE | q21 · krea2 |
| Qwen3VL visual tower | q21 · h3 |
| Qwen VAE | q21 · krea2 |

Grouping by engine family would make families import each other, so the grouping axis must be the asset:

```
parts/qwen3vl/   te.py                                          # 跨家族共享条件器（q21 · krea2）
parts/q21/       keymap.py  dit.py  vae.py  lora.py
parts/krea2/     dit.py  lora.py
parts/h3/        keymap.py  keymap_vae.py  dit.py  vae.py  te.py  visual.py
                 tae.py  upscaler.py  lora.py  sigmas.py
parts/moss/      keymap.py  dit.py  te.py  vae.py  lora.py  qwen35.py
parts/z_image/   keymap.py  dit.py  te.py  vae.py  lora.py      # M-Z2：DiT + TE(Qwen3-4B) + AE(Flux.1) 已接
```

S3 measured placement note: the tokenizer does not form a separate module — it lives inside the conditioner
loader (`parts/h3/te.py` and `parts/qwen3vl/te.py`, one each; the two families differ in truncation depth and key
table). `parts/h3/sigmas.py` holds the parity-critical sigma math and convention constants, split out of the
heartbeat driver (the driver lives in `scripts/spike/`).

### `quant/` — quantization and mounting base
**Contains no model knowledge.** It only knows "quantization format + mounting protocol".

- `header.py`: safetensors header reading (the single copy in the whole repo, including mmap offsets) + key-form
  normalization (ComfyUI repack prefixes, LoRA tail normalization `lora_tails`/`lora_dit_tails`/`lora_tail_marks` —
  the shared base for family LoRA signatures; family knowledge does not live here).
- `mount.py`: the 4 mounting primitives + empty-shell construction + resident VRAM calculation (public API, no
  underscores).
- `sidecar.py`: quantization sidecar key determination (`is_sidecar`).
- `model_index.py`: model library scanning and resolution.

### `media/` `metrics/` — leaf utilities
Reference material decoding (`media/refs.py`), image metrics (`metrics/image.py`). Used by core/families and by
parts; they have no upper-layer dependencies themselves.

### `errors.py` — leaf exceptions
The home of `EngineError`. The engine and parts share the same exception type, **producing no dependency edge**.

### `scripts/` `tools/` — drivers and tools
**Not a library, not imported.**
- `scripts/harness/`: smokes and benchmarks with regression value; they go into CI.
- `scripts/spike/`: one-off milestone drivers, archived, not in the gate.
- `tools/`: developer tools (model inspection, GPU gate).

---

## 3. Naming rules

| Rule | Survey basis |
|---|---|
| **Module names follow semantic role, no milestone numbering** | All 21 root module names carried milestone semantics; new code could not tell from the name where it belonged |
| Public API **must not use an underscore prefix** | `_set_param`/`_attach_qt`/`_qt_from` were cross-module core APIs; the underscore caused 27 cross-module private imports |
| Family-specific modules go in `parts/<asset>/`, the file name does not repeat the family name | `parts/q21/lora.py`, not `lora_q21.py` |
| One module, one responsibility | `load_h3.py`, 332 lines, was simultaneously the H3 loader + the mounting base + the sampling convention reference |

---

## 4. Which files to touch when adding a family (acceptance criteria)

| # | Action | File |
|---|---|---|
| 1 | Write the family declaration (roles/latent/sampling/caps/hooks) | `families/<new family>.py` |
| 2 | Register | add one import line to `families/__init__.py` |
| 3 | Part loading | `parts/<new asset>/` (reuse an existing asset without creating a new one) |
| 4 | Tests | add assertions to `tests/test_engine_families.py` |
| 5 | (optional) LoRA signature | `lora_signature(keys)` in `parts/<new asset>/lora.py`, wired to `FamilySpec.lora_detect` |
| 6 | (optional) TE / VAE signature | `te_signature(shapes, …)` / `vae_signature(shapes, …)` in `parts/<new asset>/te.py` / `vae.py`, wired to `FamilySpec.te_detect` / `vae_detect` |
| 7 | (optional) VAE kind | `vae_kind(shapes)` in `parts/<new asset>/vae.py` (`"image"` / `"video"` / `"audio"`), wired to `FamilySpec.vae_kind` |

Step 5 is for **identification** (`registry.lora_family` and the LoRA entries in `/engine/models`), decoupled from
the injection capability bit `capabilities.lora`: a family that does not inject may still declare a signature —
families whose signature lands first and whose injection implementation comes later are exactly this kind (Krea2
followed precisely this order: the signature was used first to route LoRAs to the right family, and only after the
injection landed was the capability bit set true). The signature must carry **negative markers** (other families' key
forms) — a signature with only positive markers will over-extend in family determination; `tests/test_registry_lora_family.py`'s
mutual-exclusion tests and the `lora_family_ambiguous` exit are the enforcement of this rule.

**The injection form likewise lives in the part layer**: which key forms `parts/<asset>/lora.py` accepts (low-rank
`A/B`, bare `.A/.B`, kohya flat, LoKr's `lokr_w1/lokr_w2` direct form and the `_a/_b` decomposition form) is decided
by the part itself; the engine core and the request contract do not know the concept of "form". The convention
baseline = the source side `comfy/weight_adapter/`: the scale formula and the bake/forward-bypass pair of paths are
mirrored from the source expression by expression; where the source side's two paths disagree with themselves (LoKr
double decomposition: bake's `dim` takes rank_b, the bypass takes rank_a), mirror per path and put both scales into
`metrics.lora`, **without inventing a third rule inside the part**; key forms the source does not read (`lokr_t2`
Tucker — the source only uses it for conv, Krea2's backbone is all Linear; `lokr_factor`) are explicitly
`lora_form_unsupported`, not silently swallowed.

Step 6 is **conditioner identification + enforcement at resolve time**: the TE/VAE criterion is **header shape** (not
the key-name tail; see the "TE / VAE family identification" section of `docs/engine_api.md`) — quantization
variants change key names but not shapes, so the signatures are written as boolean predicates
`te_signature(shapes, size)` / `vae_signature(shapes, variant)`. The exits are `registry.te_family` / `vae_family`
(zero hits and multiple hits both fail explicitly), and enforcement is in `registry.resolve_models`
(`component_family_mismatch`) — unlike LoRA signatures, which "only identify", a wrongly installed conditioner is
rejected at resolve time. The signature must carry **shape negative markers** (text-only isomorphic towers without a
visual tower, the v5 `model.language_model.` layout, the 96/48 other-family VAE anatomy); the negative samples in
`tests/test_registry_component_family.py` and the mutual-exclusion tests in `tests/test_engine_families.py` are the
enforcement of this rule. The criterion is **load compatibility**, not "provenance": the 16-latent-channel q1
anatomy is shared by Wan2.1 / Qwen-Image 1.0 / Krea2, and judging it as krea2 means "this family can eat it".

**core (api/schema/registry/manifest/sampler/image/video/image_prep) requires zero changes.** If it cannot be done,
the architecture is broken — this is R1's reason for existing.

---

## 5. Architectural debt known at charter time (survey-proven)

| # | Debt | Evidence | Removal steps | Status |
|---|---|---|---|---|
| 1 | Engine core writes family names | **11 sites / 3 files**: `image_prep.py` ×3, `schema.py` ×7, `sampler.py` ×1 (guard measurement found 5 more than the manual survey — `schema.py`'s default-value comments were full of family factory parameters) | S3 | ✅ |
| 2 | 21 modules flat at the root level | 13 were family-specific pieces | S3+S4 | ✅ |
| 3 | Invisible mounting base + private names across modules | `_set_param`/`_attach_qt`/`_qt_from` etc. were imported across modules in **27 sites** (src 19 + tests 8) | S2+S4 | ✅ |
| 4 | Dependency cycle | `lora_q21.py:29` imports `engine.families.base` (for `EngineError`); `engine/registry.py:12` imports `keymap_image` (for `is_sidecar`) | S1 | ✅ |
| 5 | Two duplicated `read_header` | `quant_bridge.py:41` and `inspect_files.py:41` | S1 | ✅ |
| 6 | Driver mixed into the library | `render_h3.py`, 341 lines, whose bulk was a CLI driver | S3 | ✅ |
| 7 | Repository pollution | 39 milestone scripts + 60+ `tmp/` scripts + 90+ `logs/` | S4 | ✅ (scripts split into harness/spike; the 83 items in `tmp/` and 93 in `logs/` are all gitignored scratch and were not deleted on the user's behalf) |

**Debt 1 caused a real failure**: the engine side once implemented "edit-mode enumeration"
(`GenerateRequest.mode` + `EDIT_MODES` + `EDIT_MODE_CAPS` + a validation gate). A source survey proved the
enumeration carried **zero information** — the workflow of the `face_swap`/`body_swap` presets was **byte-for-byte
identical** to the base multi-reference edit, differing only in `loras` and `default_prompt`; `outpaint` added only
an image preprocessing step, with a latent path equivalent to `EmptyLatentImage`. What the engine's enumerated modes
bought was "adding a mode requires changing the engine" plus "the engine capability table fighting the real model
capabilities". Removed in commit `LoRA: drop engine-side edit-mode awareness`.

**Conclusion: a mode is a caller-side composition (LoRA set + reference order + prompt template + optional image
preprocessing), not an engine concept. The engine only knows the general contract.**

---

## 6. Enforcement mechanism: the ratchet

Each guard in `tests/test_architecture.py` carries a `BASELINE` (registered historical violations). The assertion is
**"current violation count == BASELINE"**:

- a new violation → red immediately;
- fixing one → also red (it requires deleting the `BASELINE` entry in the same commit).

So the guards are **effective from day one of the charter**, and force migration to move only forward. At the close
of S4 all `BASELINE`s were cleared to zero and the rules became hard constraints.

| Guard | Rule enforced | Baseline at charter time (measured) | S4 final state |
|---|---|---|---|
| Guard 1 | R1 family-name isolation | 11 sites / 3 files | **0** ✅ (S3) |
| Guard 2 | R3 dependency direction | 1 site (`lora_q21.py`) | **0** ✅ (S1) |
| Guard 3 | R4 private names across modules | 27 sites (whitelist excluded) | **0** ✅ (S2 + S4) |
| Guard 4 | R5 root-level flatness | 21 modules | **0** ✅ (S4 removed the shim) |
| `test_no_comfy_import.py` | R2 | 0 | 0 ✅ |

The `BASELINE` for all four guards has been fully cleared, and the rules have moved from "ratchet" to **hard
constraints**: any new violation is red directly.

R5 has a **permanent leaf exemption** (`ROOT_FLAT_EXEMPT = {"errors.py"}`): constitution §2 draws `errors.py` at the
root level, and it does not count toward the flatness debt.

After S2, the remaining 6 R4 sites were all LoRA internals (`_collect_entries`/`_is_block_diag`/`_split_qkv_lora`/`_attach_bypass`/`_pairs`/`_qt_fp8_from`), publicized in S3 when they were placed into `parts/*/lora.py`.

Whitelist (Guard 3): `_ref_layout` / `_ref_audio_rows` in `tests/test_engine_video.py` — that test's **purpose is to
test family-internal implementation**, so it is allowed to take private names across modules, registered explicitly
in the test.

After S5 (directory-shape alignment), the guard scan surfaces were updated in sync: R1 scans only `core/` (`families/`
drops out naturally once promoted to the root level); R3's regex pins `neolab.core` and exempts `core/` and
`families/`; R6's scan targets = `parts/` + `families/`, with the exemption key changed to `core/registry.py`. The
BASELINE counts are unchanged.

---

## 7. Verification gates (three tiers, GPU-aware)

This machine has 24GB of VRAM; a full DiT needs ~20GB on the card. **When VRAM is fully occupied, real runs are
forbidden** and only tiers A/B run.

| Tier | Content | When to run | Consumes VRAM |
|---|---|---|---|
| **Tier A** | `python -m pytest tests -q --tb=short` (full) | **Every step, mandatory** | No (measured: all tests go CPU + on-disk header reads, zero `cuda`) |
| **Tier B** | `python scripts/harness/import_smoke.py` (import graph + registry + manifest + contract) | **Every step, mandatory** | No |
| **Tier C** | `scripts/harness/gpu_window.py` wrapping `m6_engine_smoke.py` + `m6_bench.py` (real image output + VRAM/duration baseline) | **Only when the GPU gate passes** | Yes (~20GB) |

GPU gate: `python tools/gpu_gate.py` — free VRAM ≥ 8192 MiB and util < 20% means GO, otherwise NO-GO with the
occupying processes printed (exit 1). On NO-GO, mark the commit message `gpu-smoke: deferred` and list the unverified
items plus the re-run command in the delivery notes. When sharing the card with the local LLM service (Strata), the
gate criterion accepts only `torch.cuda.mem_get_info` (`nvidia-smi` is inflated on Windows); window opening and
restoration use `scripts/harness/gpu_window.py`, and the contract is in the "GPU VRAM window" section of
docs/engine_api.md.

Tier C baseline (`reports/engine-core/validation.md`): **13.9GB / 10.9s**. Reproducing the same order of magnitude
after a move is what shows the numerical path was not changed.

---

## 8. Migration status

| Step | Content | Status |
|---|---|---|
| **S0** | Chartering: this document + 4 guards + `pytest.ini` + `tools/gpu_gate.py` + `import_smoke.py` | ✅ |
| **S1** | Break the cycle: `errors.py`; merge the two `read_header` into `quant/header.py`; decouple `registry.py` via `quant/sidecar.py` | ✅ |
| **S2** | Split out the invisible base: publicize the 6 primitives in `quant/mount.py`, change 12 private imports | ✅ |
| **S3** | Place the parts: `parts/*` + `media/` + `metrics/` + `tools/`; clear family names from the root level | ✅ |
| **S4** | Clean up: scripts/tests moved to the new paths → delete the shim; clean `tmp/`; archive `logs/`; split `scripts/` into harness/spike; baselines to zero | ✅ |
| **S5** | Directory-shape alignment (referencing Strata engine/src): `engine/`→`core/`, `families/` promoted to the root level; CLI entry `python -m neolab.core`; guards and docs synced, no shim | ✅ |

Migration complete: `scripts/` has been split into `scripts/harness/` (smokes that go into CI: `import_smoke` ·
`m6_engine_smoke` · `m7_video_smoke` · `m8_ref_smoke`) and `scripts/spike/` (33 one-off drivers, archived and not in
the gate). All 21 compatibility shims were deleted, and the four guard baselines were cleared to zero.

During the move, old paths kept **explicit re-export shims** (exporting names one by one per the measured import
surface), removed uniformly at the close of S4.

---

## 9. Boundaries (outside this constitution's jurisdiction)

- **The Neo-Studio side** (LoRA selector, outpaint preprocessing entry, mode presets): mode composition belongs to
  the caller, is implemented on the Studio side, and does not enter the engine.
- **GPU end-to-end LoRA smoke**: S0–S3 were limited by the VRAM gate; final confirmation was deferred to Tier C in S4.
- **`minimaxh3.py` (793 lines / 44KB, in use for video production acceptance)**: migration moves only what it imports;
  **the body itself is untouched**.
- **`PYTORCH_CUDA_ALLOC_CONF` in `core/__init__.py`**: sets the environment variable before torch initializes CUDA, so
  it is **import-order sensitive**. Lower-layer packages must not touch CUDA before core; Tier B's import traversal
  covers this.