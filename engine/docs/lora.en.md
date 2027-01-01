> **English** (this document) · **中文**: [lora.md](lora.md)

> **Mirror convention**: this file is the English mirror of [`lora.md`](lora.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

# LoRA: injection and family identification

> Secondary document split out of [`engine_api.en.md`](engine_api.en.md): `engine_api.md` keeps only the HTTP / CLI
> contract itself.
> This file is the Chinese master; the English mirror is `<name>.en.md` in the same directory.

## LoRA injection (a general capability, not an image-generation mode)

The engine only recognizes the table `lora: [{"path": ..., "strength": 1.0}]`; **the request contract has no mode field**:
outpainting / head swap / body swap = a LoRA set + reference ordering + a prompt template + (optionally) a prepared image,
all combined by the caller with general-purpose primitives. Source-side evidence: the workflow of `face_swap` and
`body_swap` is byte-identical to base multi-reference editing (2232B, identical node set); the only differences are in
`config.json`'s `loras` and `default_prompt`; `identity_swap` has no `loras` at all (it goes through PE rewriting, not LoRA).

- **Entries**: `path` is required (absolute path), `strength` ∈ [-2, 2] (the source-side `LoraLoader` window);
  `strength = 0` = skip injection. LoRA is not bound to a reference image — a style LoRA + pure T2I is a legal combination.
- **Key forms**: all three of `.lora_A/.lora_B` under the `diffusion_model.*` prefix, `.lora_A.default/.lora_B.default`,
  and ComfyUI native `.lora_down/.lora_up` are accepted; the Krea2 side additionally accepts bare `.A/.B` (the
  `krea2DepthControlnet_v10` tier on this machine) and the kohya flattened form `lora_unet_blocks_0_attn_wq`.
- **alpha rule**: when `<base>.weight.alpha` exists (the flattened writer uses `<base>.alpha`), `scale = alpha / rank`;
  **when there is no alpha key, `scale = 1.0`** (all three local outpaint / head-swap / body-swap LoRAs have no alpha key).
- **LoKr form (Krea2, the Kronecker decomposition from LyCORIS)**: `<base>.lokr_w1` + `<base>.lokr_w2` are the direct form,
  ΔW = `kron(w1, w2)`, and `w1`'s row/col × `w2`'s row/col must match the base weight shape entry by entry (all 43 hits out
  of the 11008 pairs on this machine). **The direct form's `.alpha` key does not participate in the scale** — the source-side
  `calculate_weight` only has a `dim` when w1/w2 are rebuilt from `_a/_b`; for the direct form `alpha_eff = 1.0` →
  `scale = 1.0 × strength` (local alpha values are often large numbers like 1024.0; folding them LoRA-style as alpha/rank
  would inflate the injection strength by an order of magnitude). Only the `_a/_b` decomposition form has `alpha / rank`,
  and the source side's two paths disagree with themselves (in bake, `dim` gets overwritten by the w2 branch = rank_b; in
  the forward bypass, w1_b = rank_a takes priority): the engine mirrors the source side per path, computes both `scale`
  (bake) and `scale_bypass` (bypass) and records both in `metrics.lora.entries`, inventing no third rule.
  `lokr_t2` (Tucker decomposition; the source side only uses it for conv, and the Krea2 skeleton is all Linear with no conv
  targets) and `lokr_factor` (the source-side `LoKrAdapter.load` does not read this key at all) = `lora_form_unsupported`,
  not silently swallowed.
- **Two injection paths (decided per base weight type)**: quantized weights (int8 convrot / fp8 / nvfp4 `QuantizedTensor`)
  go through the **forward bypass** — the base GEMM stays bit-for-bit unchanged, and the low-rank branch is added on the
  activation side in bf16 (this is the path the source-side `sd.py:145 load_bypass_lora_for_models` uses for quantized
  weights); plain weights (bf16 dequantized tier) go through **bake** (`W += (scale · B@A)`, ΔW computed in fp32). Bake is
  not permanent: each modified old weight enters `release_loras`' restore table and is restored bit-for-bit after sampling
  (under session-cache reuse, a later run with `lora=[]` must not inherit the previous one; the cache key includes the LoRA
  fingerprint, see the lifecycle below). Permanent bake exists only in `parts/h3/lora.py:bake_lora`, reserved for offline
  scripts (`scripts/spike/m2_m4_heartbeat.py`), not on the engine path.
- **Fused layers**: the LoRA B of `img_mlp.gate_up` is split into two injection entries, `gate_layer` / `proj`, sharing the
  same A (unique to 2.1; Krea2's `mlp.gate/up/down` are three independent entries, no split into two).
- **The Krea2 key table** (`parts/krea2/lora.py`, measured against the full header set of the local LoRA directory: 177 hits
  of the signature = 133 fully mapped + 43 LoKr + 1 non-LoRA, zero shape mismatches): all three writers are normalized to
  skeleton keys — native `diffusion_model.*`, diffusers repack `transformer.*`, kohya flattened
  `lora_unet_blocks_0_attn_wq`, plus bare `.A/.B`. The repack `time_embed.linear_N` / `txt_in.linear_N` are **1-based**
  (`linear_1`→`tmlp.0`, `linear_2`→`tmlp.2`; `txt_in.linear_1`→`txtmlp.1`, `linear_2`→`txtmlp.3`); folding them as 0-based
  misaligns whole blocks. `txtfusion.0/.1/.2` are dual-key weights (`txt_norm`+`txt` / `img_norm`+`context` / `out`+`out_bias`);
  a LoRA that trained only half of one injects only its own half. The LoKr base key (the `<base>` of `<base>.lokr_w1`) goes
  through the same normalization and the same key table (a tail outside the table likewise yields `lora_target_unsupported`).
- **Lifecycle (hard rules, P2/P3)**: injection may only happen in the family's `apply_loras` (before sampling), and hook
  release only in `release_loras` (`finally` after sampling) — **no injection at load time**: load-time injection would
  persist across requests via the session cache, so a later run with `lora=[]` would silently inherit the previous run's
  LoRA. The paired hooks are enforced by the stage machine's `StageRunner.sampling` (image and video share one path; the
  media side does not call the hooks directly; a family missing the hooks = `capability_unsupported`, the core does not
  guess "no hooks means run without LoRA"). The session cache key includes the LoRA fingerprint, so a session with LoRA
  does not share with a session without it; hook release is a bit-for-bit restore (both the forward bypass and whole-weight
  overwrite enter the restore table).
- **`metrics.lora`** = `{targets, baked, bypass, unmapped, forms, entries}`: `targets` = the number of base weights injected
  into, `baked` / `bypass` = the entry counts of the two injection paths (quantized weights go through the forward bypass,
  bf16 bases go through bake), `unmapped` = LoRA keys that could not be mapped to a base weight, `forms` = the distribution
  of forms (`lora` / `lokr`), `entries` = per-entry injection detail (param/source/rank/scale/fused/form/mode).
  With no LoRA it is an all-zero empty table (given by the stage machine's `lora_stats_empty()`; the media side does not
  build its own empty table). The MOSS side's `forms` holds **writer tier names** (`diffusers` / `kohya` — the MOSS skeleton
  has no LoKr targets), plus two extra detail fields: `segmented` (the number of entries whose row slices landed in a fused
  weight) and `sources` (the list of LoRA file names for this run).
- **The prepared image is not in the engine contract**: the pad/scale for outpainting is a caller-side tool
  (`pad_for_outpaint` / `scale_to_total_pixels` / `outpaint_canvas` in `core/image_prep.py`), and the result is passed into
  `refs` as the first reference image.

## LoRA family identification (`registry.lora_family`)

A LoRA file has no base-model key (key = `<base-model weight key>` + LoRA tail), so it cannot go through `family_of`'s
root-key signature. The engine added a contract slot to families, `FamilySpec.lora_detect(keys) -> bool`
(`src/neolab/families/base.py`), with implementations living in each family's parts (`parts/q21/lora.py`,
`parts/h3/lora.py`, `parts/krea2/lora.py`, `parts/moss/lora.py`, `parts/z_image/lora.py`):

- **Criterion = the header's keys**: read only the safetensors header, no weight loading, no GPU. The tail is first
  normalized (strip the `model.diffusion_model.` / `diffusion_model.` / `transformer.` prefixes, strip the LoRA tail, fold
  numeric segments into N, drop the kohya text-tower-side keys that were trained into the same file), then the family is
  decided by **exact match on the final segment** (substring matching collides: `img_mlp.gate_up` contains the substring
  `mlp.gate`).
- **Positive and negative dual checks**: positive = hitting a weight name unique to this family (2.1's
  `img_mlp.gate_up`/`gate_layer`+`proj`, H3's `attn.qkv_proj`+`mlp.fc1/fc2`, Krea2's `attn.wq`/`attn.gate`/`mlp.gate`/
  `attn.to_gate`/`txtfusion`/`text_fusion`, MOSS's `layers.N.proj.{q,k,v,o,qkv,ffn_up_gate,ffn_down}` — both the dotted form
  and the kohya flattened form `lora_unet_layers_N_proj_q` are accepted); negative = no tail hits another family's keys
  (dual-stream `attn.add_*`/`to_add_out`, Z-Image's `attention.qkv`/`feed_forward.*`, WAN's `self_attn`/`cross_attn`/`ffn`,
  Flux's `img_attn.qkv`…). Both branches must agree for the families to be mutually exclusive — Z-Image and MOSS share the
  `layers.N` prefix and their FFN naming also collides, so deciding by `layers.` alone would classify Z-Image as MOSS.
- **Three exits**: `lora_family(path)` -> family id; zero hits -> `lora_family_unsupported`; multiple hits ->
  `lora_family_ambiguous`. The core side only iterates families that declare `lora_detect`; both zero hits and multiple
  hits fail explicitly — no guessing, no taking the first. Results are cached in
  `reports/engine_model_families.json` (the same table as base models).
- **Identification ≠ injection (the only criterion for turning the bit on = both hooks present)**: the signature lands
  first, the injection blade lands after — that is the established order. A family with `capabilities.lora` off still
  declares its signature (identification is used to filter it out of the LoRA selector; injection is still explicitly
  rejected with `capability_unsupported` by the capability-bit gate). Krea2 followed this order, and MOSS's LoRA injection
  blade has also been completed (`lora_detect` first → segment-order evidence → `apply_moss_loras`/`release_moss_loras`
  landed → the bit turned on with the blade). The latest sample to complete this order = **Z-Image (M-Z2)**: `lora_detect`
  has landed (measured on the local `F:/models/loras/zimage`, 139 files: 136 judged yes, 3 judged no and none of the judged
  ones resolved to a family outside `z_image`; among the yes-judged files the `width_mismatch` total is 0), and the injection
  blade has also landed (`apply_zimage_loras` / `release_zimage_loras`; the split form `attention.to_q/to_k/to_v` is folded
  by segment order into row slices of the fused key `attention.qkv`, bake + bypass both on the same terms as MOSS's third
  blade) → `capabilities.lora=True` + both hooks present.
  The regression that pins this order = `tests/test_registry_lora_family.py::test_lora_capability_bit_tracks_injection_hooks`.
- **File names and directory names are hints, not facts**: measurements on this machine found files named `...2.1...` whose
  key form is the dual-stream form, and files sitting in a `QwenImage2511` directory whose key form is the 2.1 form — family
  judgment recognizes only the header's keys.
- **LoRA entries in `/engine/models`**: for `role="lora"` entries, `engine_family` is now the family id
  (`qwen21` / `minimax_h3` / `krea2` / `moss` / `z_image`) or `unsupported(lora_family_unsupported)`, no longer `n/a`; the
  rules for other roles are unchanged (`engine_family` = family id or `unsupported(code)`).
  One exception: a file whose LoRA signature has zero hits but whose `adapter_detect` signature hits (the pi-H3 native-name
  distilled adapter) is relabelled as `role="adapter"` (see the "Distilled adapter" section) instead of carrying
  `unsupported(...)`.
  **The family cache is CWD-relative** (`reports/engine_model_families.json` relative to the current working directory):
  after a new family signature lands, the stale `unsupported(...)` entries in the caches of the various entry roots (engine
  root / `studio` root / `studio/app`) must be explicitly refreshed, otherwise the panel keeps reporting "unrecognized".
- **This run is the sole authority on "which family this LoRA belongs to"**: Studio's edit page pins outpainting / head swap /
  body swap to this run of that LoRA (the LoRA row in `/studio/caps` carries `family`). Picking the first family by
  capability bit pins the wrong one — on this machine krea2's `capabilities.lora` is true (`edit_multi_ref` was closed on
  2026-12-25: the Turbo few-step tier does not take reference tokens; with a reference the screen is full of noise; the
  reference surface goes through qwen21), while those three files sign out as `qwen21`; pinning to krea2 gives the kernel one
  explicit `lora_family_*`.
- **Cost**: the signature reads only the header; on this machine a full family judgment over 750 LoRAs took 2.4 s
  (`list_models` does it as it scans the disk).