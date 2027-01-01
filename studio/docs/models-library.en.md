# Model Library and Family Recognition (closed out 2026-12-03)

> **English** (this document) · **中文**: [models-library.md](models-library.md)

> **Mirror convention**: this file is the English mirror of [`models-library.md`](models-library.md)
> (Chinese, the source of truth). When the Chinese document changes, update this mirror in the same commit.

> Related: `docs/home-cards.md` (the "Model Library" card on the home page), `docs/engine_gaps.md`
> (where engine-side families and the signature cache land), `docs/web.md` (deep links on the models
> page), `docs/architecture.md` (the family-criterion row in that table).

## In one sentence

**There is exactly one source for a family = the engine's header signature.** The manual-rules layer
(directory rules / name rules / single-file rules / the "auto-recognize family" switch) is deleted
entirely, and `data/configs/model_families.json` stops being read and written.

## Why it was deleted (not "no longer useful", but "it lies")

The rules layer had four legs settling where weights live: single-file > directory > name > header
metadata. The first three were all **what the user said**; only the fourth was engine fact. Meanwhile
the generation-side gate only recognizes engine fact — the result was the same file being
"belonging to krea2 / verified 3/116" in the model library, then taking an explicit
`family_unsupported` when selected into a request body.

The real-machine signature cache (`<data root>/cache/engine_model_families.json`) says it plainly:

| Code | Count | What it is |
|---|---|---|
| `lora_family_unsupported` | 254 | No family's `lora_detect` hook recognizes the LoRA's header key |
| `family_unsupported` | 45 | Base-model root-key signature: zero hits (family not registered in the engine) |
| `container_unreadable` | 6 | K-quant GGUF format (`quant/gguf.py` explicitly rejects it) |
| recognized | 429 | `krea2` 194 · `z_image` 118 · `minimax_h3` 77 · `qwen21` 28 · `moss` 12 |

The engine registers only 5 families (`<lab>/src/neolab/families/`:
`krea2 / minimaxh3 / moss / qwen21 / z_image`, LoRA hooks in `src/neolab/parts/<asset>/lora.py`).
**Unrecognized = the engine has no signature for this family; the recognition algorithm is not
broken.** No rule you configure can change this, so grouping and availability ended up with two
disparate criteria — hence: delete.

## The current criteria (nailed down item by item)

| Surface | Criterion | Location |
|---|---|---|
| Family | `family = engine_family` (signature); unrecognized (including `n/a`) falls to "Unclassified" | `model_families.listing` |
| `family_source` | Only two values remain: `engine` / `none` | Frontend badge "Engine signature / Unclassified" |
| Main model | `role == "dit"` (engine role); the directory-rule exclusion switch is gone | `MAIN_ROLE` |
| "Verified" | The whole family recognized by signature counts; "Unclassified" is always 0 entries | `_engine_member` / `engineVerified` |
| Unclassified card | Badge "Engine cannot recognize · unusable for generation" + per-item failure codes (`fail_codes`) | `familyCard` |
| Per-row badge | "Engine recognizes" / "Engine cannot recognize · code" | `modelRow` |
| LoRA / TE / VAE candidates | Signature only (unchanged) | `loraCandidates` / `componentCandidates` |
| DiT / TAE / upscaler candidates | `familyMatch` signature only | `roleCandidates` |

**The cost of recognition (user's call)**: the engine does not run signatures for TAE decoders and
latent upsamplers (`registry._scan_models` signs only DiT / TE / VAE / LoRA), so under "Show only this
family" in the generation panel their candidates are empty → they fall back to the family `RoleSpec`
factory default; to pick something else, check "Show all models". That cell in the panel states this
explicitly; it does not silently leave it empty.

## The "Family Recognition" window (the button on the models page top bar)

Opening the window first states three numbers: `Total N items · Engine recognized X · Engine could not
recognize Y`; below it lists the families the engine recognizes (signature counts) and the **codes it
could not recognize** (per-item counts). The two buttons are the only entry points on the whole
platform that can change whether "the engine recognizes" or not:

- **Rescan unrecognized signatures**: clears only cache entries whose value is `unsupported*` (default
  criterion).
- **Clear all signatures and rescan**: clears even the recognized signatures — takes two presses to
  commit. Recognized signatures were established by a full header scan; a rescan may not recognize
  them again (on a real machine, one full clear rescanned 26 krea2 images into 9 + 17, and the grouping
  and badges jittered along with it).

The engine's read side **re-evaluates negative verdicts on every scan** (`registry._cached_positive`:
a value starting with `unsupported` counts as "not cached"), so that batch of negative entries is
fresh, not cache-poisoned; once the engine side adds a family's signature, the next scan
automatically recognizes it again. The cache-clearing target is **a group** (`_cache_candidates`:
`<data root>/cache/` + `reports/` under the process CWD / install root / engine repo root); clearing
only one place = clearing a file the server does not read (the three-roots pitfall in
`docs/engine_api.md`).

## To make the engine recognize new weights, there is exactly one path

Add this family's signature in the engine repo: `<lab>/src/neolab/families/<family>.py` (base-model
root keys + `te_detect` / `vae_detect`) and `<lab>/src/neolab/parts/<asset>/lora.py` (the
`lora_detect` hook). The Neo-Studio side has no "configure one rule and it recognizes" entry point —
if it did, it would be grouping and availability split in two all over again.

## Boundaries

- `data/configs/model_families.json` is no longer read: leaving it on disk is harmless; it can be
  deleted directly.
- The fields returned by `GET /studio/models` changed: `rules` / `dirs` / `tags` are gone;
  `fail_codes` / `identified` / `unrecognized` are added; the old `POST /studio/models/rules` is
  explicitly unknown (404/405).
- The gap-list family gate (loader `host/src/core/model_catalog.ts`; the data source of truth is on
  the engine side `src/neolab/core/catalog/models.json`, resolved via `paths.engine_src_root()`, no
  longer a per-package copy) accepts either `family` or `engine_family` matching — the two share the
  same origin since 2026-12-03, semantics unchanged.
- Recommended marker (established 2026-12-23, list v4): an entry may carry an optional `recommended`
  (boolean, default False) — a "Recommended" badge is shown plainly on gap-list rows, meaning "prefer
  this one for this family's default tier"; it is only a marker, and the loading / validation criteria
  do not change. First recommended tier:
  `minimax_h3/dit_singularity_ref2va_v3_pruned_int8` (Singularity ref2va v3 pruned INT8, 19.53GB;
  dual-source with different names per platform: ModelScope
  `DataifyTeam/Minimax-h3_Singularity_V3` / HuggingFace
  `DataifyResearch/Minimax-h3_Singularity_V3`, same sha256 / byte count).