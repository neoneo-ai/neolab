> **English** (this document) · **中文**: [families.md](families.md)

> **Mirror convention**: this file is the English mirror of [`families.md`](families.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

# Family identification and role contracts

> Secondary document split out of [`engine_api.en.md`](engine_api.en.md): `engine_api.md` keeps only the HTTP / CLI
> contract itself.
> This file is the Chinese master; the English mirror is `<name>.en.md` in the same directory.

## Request-surface plugins (general slots, `FamilySpec.plugins`)

Distilled adapters and VDN stage-dmd patches are both **role-surface plugins** — the request surface is
`models.<role>` / `--model role=<name>`, not a `lora` entry table. The family declares a `PluginSpec` table
(`families/base.py`): role + `check`/`apply`/`release` hooks + the empty-account form (`stats_empty`).
The stage machine iterates over the declared table — before loading, `validate_plugins` calls `check` in declaration order
(paired validation; the family injects its own knowledge: dit default-name / variant decisions), then `apply` in declaration
order → sampling → `release` in reverse order in `finally`; the account lands in `metrics.<role name>` (no request =
`stats_empty` empty account page, no hidden state). The plugin table does not enter the manifest (outside the
`FamilySpec.to_dict` whitelist). Adding a new plugin surface = the family declares one PluginSpec + the plugin module carries
the request-surface rules; the core mechanism changes not at all (the core has zero plugin vocabulary). The two sections
below are each one instance.

## TE / VAE family identification (`registry.te_family` / `vae_family`)

TE (text encoder) and VAE also have no base-model key, but they **have complete shapes**: family judgment goes through the
family-declared `te_detect(shapes) -> bool` / `vae_detect(shapes) -> bool` (contract slots in
`src/neolab/families/base.py`), with implementations living in the parts (`te_signature` / `vae_signature` in
`parts/qwen3vl/te.py`, `parts/h3/te.py`, `parts/q21/vae.py`, `parts/h3/vae.py`):

- **Criterion = the header's shapes, not the key-name tail**: quantized variants of the same family (fp8/int8/nvfp4) change
  key names but not shapes — TE is separated into tiers by hidden/ffn/layer count/whether a visual tower exists (4B
  2560/9728 + 36 layers, 8B 4096/12288 + 36 layers, 32B truncated to 50 layers 5120/25600); VAE is separated by conv
  channels (`conv1 = 2z`), latent channels z, whether `downsamples/upsamples` is one-level or two-level nested, and the
  shape decomposition of `quant_conv`/`post_quant_conv`/`dec_in_proj`.
- **Rule = load compatibility, not "provenance"**: passing the signature = this family's `load_*` can load it. The
  16-latent-channel q1 anatomy is shared by the Wan2.1 / Qwen-Image 1.0 / Krea2 trio (the same VAE lineage; `Krea2-HD-vae`
  and `qwen_image_vae` are identical key-for-key in shape), so all three are judged `krea2`; only the 2.1 anatomy with
  64 latent channels + two-level nesting is unique.
- **Negative markers** (all measured on this machine and covered by tests): plain-text Qwen3-4B/8B and the VL text tower are
  **the same shape but without a visual tower**, the `model.language_model.*` prefix (transformers v5 layout) is not a key
  that `map_te_key` recognizes, the full 64-layer 32B (not truncated to 50 layers), the wan2.2 VAE (conv1=96), the flux2 VAE
  (quant_conv 64), the music3 vocoder (`dec_in_proj` 64 channels) — none of them hit.
- **Three exits** (same form as LoRA): `te_family(path)` / `vae_family(path)` -> family id; zero hits ->
  `te_family_unsupported` / `vae_family_unsupported`; multiple hits -> `te_family_ambiguous` / `vae_family_ambiguous`. The
  cache is the same table as base models/LoRA (`reports/engine_model_families.json`), but the keys carry a `te:` / `vae:`
  namespace — the same path can give different answers along the "base-model family" and "component family" dimensions, and
  a bare path key would cross-contaminate them.
- **The cache is only recomputed when "never recorded"**: `family_of` / `te_family` / `vae_family` / `lora_family` return
  directly on a cache hit; after a new family lands, old entries are **not recomputed automatically** — weights judged
  `unsupported(...)` before it landed keep carrying the old answer.
   Real-machine failure (2026-12-01): after MOSS's three blades landed, the 7 local MOSS DiT files + 5 MOSS LoRA files were
   still `unsupported(...)` in the Studio-side `reports/engine_model_families.json`, so the UI side showed "this family has no
   DiT it can eat / cannot find a default model". The rescan rule = `clearFamilyCache` in
   `host/src/core/model_families.ts` (old reference: `studio/app/neostudio/model_families.py:clear_family_cache`; by default
   it clears only the `unsupported(...)` batch and leaves recognized signatures alone) + the next `list_models` re-lands the
   true value for each file.
- **Three traps in the refresh rule** (measured 2026-12-01; the MOSS TE/VAE rows got stuck on exactly these):
   1. **Which file gets cleared**: `model_families.clear_family_cache` writes to Studio's own root (`studio/app/reports/…`),
      while the server eats the **process-CWD-relative** one (`studio/reports/…`) — running it from the repo root does not
      clear the copy the service reads. (The Node host has closed this trap: `applyEngineEnv()` pins `NEO_ENGINE_CACHE` to the
      data root before spawning the engine subprocess, and the first entry in `clearFamilyCache`'s candidate list
      (`cacheCandidates`) is the one the engine actually reads.)
   2. **A rescan in the same process is the same as no scan**: `registry` reads the cache into memory at import time, so
      after clearing the file, `list_models` in the same process **writes the old in-memory values back into the file**.
      Clearing and rescanning must be two separate processes.
   3. **The empty string is also a sticky value**: the default cleanup only touches `unsupported(...)`, so empty values like
      `vae_kind: -> ""` are not recomputed (the kind of the real-machine `flux2-vae_small` has stayed empty, so the UI's
      image/video/audio candidate cells cannot filter it out).
      For a full re-land, delete the whole file and rescan (`list_models` rebuilds it); after deleting and rescanning the
      three local roots (engine root / `studio` root / `studio/app`): 911 rows, 17 rows signed as `moss` (7 dit + 5 lora +
      3 te + 2 vae), `vae_kind=image` 9 rows.

## The stage machine and role contracts (the same one for image / video)

Image and video share the same lifecycle stage machine in `core/pipeline.py:StageRunner`. The `stages` snapshot is a fixed
sequence of stage names (without `lora_apply` when there is no LoRA):

```
dit_load → condition_load → condition → [lora_apply] → sampling → decode_load → decode
```

The video side additionally emits a `streams` snapshot inside `sampling` (the VRAM account of multi-stream allocation,
video-specific). Per-stage snapshots + `resident_bytes` / `peak_bytes` make "which step ate all the VRAM" locatable — no more
manual timing when a video run OOMs.

**Roles are contract keys declared by the family**; the core side does not write family role names (enforced by
`test_core_has_zero_role_literals` in `tests/test_engine_pipeline.py`). The family declares in `FamilySpec`:

| Field | Meaning |
|---|---|
| `condition_roles` / `sampling_roles` / `decode_roles` | Which roles each of the three image-side stages loads |
| `video_condition_roles` / `video_sampling_roles` / `video_decode_roles` | Same as above, video side |
| `ref_condition_roles` | Reference-image encoding roles: not loaded when the request has no `refs` (no reference, no VAE loaded) |
| `decode_role_flags` | Decode role → request field-name switch, e.g. `{"tae": "tae", "upscaler": "upscale"}`; when off, not loaded |
| `release_role_after_condition` / `release_role_before_decode` | Role names the unload policy points at (paired with `te_unload_after_condition` / `unload_dit_before_decode`) |

The role set must finally be intersected with `paths`: if the family directory has no path for that role, it is not loaded
(no guessing). A negative `upscale` = `request_invalid` (0 = no upscaling; there are no negative tiers).

Adding a family writes only the declaration in `families/<family>.py` + the family module; core-side changes are allowed only
in the policy slot of `pipeline.py`. The video side no longer has a second decode-role function (the old
`video.decode_roles_for` was deleted).
**`RoleSpec.default` is the factory weight declared by the family** (exposed via `families[].roles[].default` in the
manifest): when the request's `models` omits a role, `registry.resolve_models` falls back to this slot; the family gives
nothing and the request gives nothing = an explicit `model_required` (in the front end this shows as "cannot find a default
model" — there is no clickable default file at all). The default must be **the file this family's shape signature can
recognize**: the two enforcement points in the resolution phase, `check_role_quant` (the DiT code system) and
`check_role_family` (the component anatomy), pin it down on the spot; `tests/test_moss_header.py::test_moss_family_defaults_are_named_and_self_family`
enforces this for MOSS. MOSS's (a preview family) three tiers come from the official template `image_moss_image_t2i.json`:
the DiT `moss_image_sft_int8_convrot` (header code system `int8_convrot` = the directly-mounted tier with factory
`quant="int8"`), the TE `qwen3.5_9b_int8_convrot` (the template names `qwen3.5_9b_w4a8_gptq`, no such file locally → take the
file with the same anatomy; family judgment reads the header shape, not the file name), and the VAE `flux2-vae_small` (the
template's Flux2 small AE).



**`sampling.default_steps` is the factory step count declared by the family** (`SamplingSpec.default_steps`, exposed via
`families[].sampling` in the manifest): the few-step distilled tier and a regular family's factory tier are not the same
thing — Krea2 Turbo is measured at 8 steps for video (`scripts/m5_b12.py` and `m6_engine_smoke --family=krea2 --steps=8` on
the same terms), Qwen21 uses 25 steps. The front end lays out the factory value for "steps" from this slot; hardcoding it in
the front end would mean one card per family. The request contract's `steps=25` is the default for **when steps are not
filled in**, a different rule from this slot: the former governs the request, the latter governs what the UI starts with.
0 = the family declares none (the front end falls back to the request contract's default, no guessing).

**`sampling.default_lora` is the factory-tier default/recommended LoRA** (a path relative to the model root, exposed via
`families[].sampling` in the manifest; empty string = the family declares none). The UI pre-fills the default recipe from it;
**the engine side also auto-attaches it** — a request without `lora` gets the factory pairing attached automatically by the
engine according to `default_lora` (resolved into an absolute path against the model root), API/CLI and UI on the same rule.
All three must hold before it attaches, missing any one means no attach (the engine does not silently decide for the user):
① `req.lora` is empty — if given explicitly it is respected as-is, the engine does not stack; ② the family declares
`default_lora`; ③ the request is not on an already-accelerated step tier — `req.scheduler` landing in the family's
`steps_by_scheduler` table = that scheduler carries its own step contract (the few-step distilled tier; H3's pi_flow adapter
{2,4} / beta VDN {8}); a distilled tier carries its own steps and pairing, so stacking the factory LoRA on top is outside
the rule. MiniMaxH3's factory 8 steps = the few-step tier; the factory pairing =
`loras/MMH3/pika_h3_flex_fl2va_comfy_bf16.safetensors` (fl2va, paired with this family's default dit fl2va pruned; spike
evidence: 8 steps + pika ≈ 20-step quality, see `reports/h3/two-pass-ab.md`). The landed name = the upstream release name
(the acquire chain's landing point = the source path's basename; the engine looks for the same name); the v1 local name on
old machines, `pika_h3_flex_fl2va_v1_bf16.safetensors`, goes through the manifest's alt_files (the same release file).
Running regular weights without a LoRA at 8 steps under-steps (image and prompt do not match) — **there is no hard
enforcement**; under-stepping is a quality issue (the user's own choice), and the UI pre-fills pika from `default_lora`.
krea2/z_image are the turbo tier (still 8 steps without a LoRA), with an empty-string `default_lora`.

### Load transients (how to read the numbers in `stages`)

- **The source of transients is skeleton materialization, not dequantization**: `quant="int8"` never dequantizes (the
  quantized codes are mounted straight onto the GEMM), only `quant="bf16"` dequantizes, and dequantization is streamed
  tensor by tensor with the transient only one tensor larger — it cannot produce a transient on the scale of the whole model.
  The DiT load transient = the volume of parameters landing on the card during skeleton construction: when the skeleton is
  landed tensor by tensor via meta (`param_device="meta"` + `put_param` in `quant/mount.py:build_empty`) the transient = a
  single tensor; when the skeleton is materialized in one block the transient = the whole bf16 parameter volume (≈ 2x
  resident). The load order puts the DiT first on a completely empty card precisely to absorb this stretch (the budget gate
  is likewise enforced only on the first load onto an empty card).
- **`reserved` exceeding `allocated` is not data**: `allocated` is the real tensor bytes; `reserved` is the CUDA caching
  allocator's segment rounding (Windows has no `expandable_segments`; measured to reach 2~3.7x resident). When reading the
  VRAM account, look at `allocated` and `resident_bytes` first; `reserved` only answers "does the card still have a
  contiguous segment".
- `resident_bytes.<role>` is the resident bytes after loading completes (meta parameters have no storage and are not counted;
  quantized weights count only the blob itself), and `peak_bytes` is the peak of the whole job.

### Load transients (how to read the numbers in `stages`)

- **The source of transients is skeleton materialization, not dequantization**: `quant="int8"` never dequantizes (the
  quantized codes are mounted straight onto the GEMM), only `quant="bf16"` dequantizes, and dequantization is streamed
  tensor by tensor with the transient only one tensor larger — it cannot produce a transient on the scale of the whole model.
  The DiT load transient = the volume of parameters landing on the card during skeleton construction: when the skeleton is
  landed tensor by tensor via meta (`param_device="meta"` + `put_param` in `quant/mount.py:build_empty`) the transient = a
  single tensor; when the skeleton is materialized in one block the transient = the whole bf16 parameter volume (≈ 2x
  resident). The load order puts the DiT first on a completely empty card precisely to absorb this stretch (the budget gate
  is likewise enforced only on the first load onto an empty card).
- **`reserved` exceeding `allocated` is not data**: `allocated` is the real tensor bytes; `reserved` is the CUDA caching
  allocator's segment rounding (Windows has no `expandable_segments`; measured to reach 2~3.7x resident). When reading the
  VRAM account, look at `allocated` and `resident_bytes` first; `reserved` only answers "does the card still have a
  contiguous segment".
- `resident_bytes.<role>` is the resident bytes after loading completes (meta parameters have no storage and are not counted;
  quantized weights count only the blob itself), and `peak_bytes` is the peak of the whole job.