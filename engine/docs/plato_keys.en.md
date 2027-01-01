# Plato Keys (donor TE projection): the ledger for a small tower passing as a large tower's conditioning

> **English** (this document) · **中文**: [plato_keys.md](plato_keys.md)

> **Mirror convention**: this file is the English mirror of [`plato_keys.md`](plato_keys.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

H3's conditioning tower is Qwen3-VL-**32B** (bf16 ~48 GiB; production int8 code mounted directly resident ~24 GiB), and
loading it per generation is slow and memory-hungry. Plato Keys instead encodes with the same family's smaller tower
Qwen3-VL-**8B** (~9 GiB of code), then uses a **learned affine mapping** to project its hidden states into the target
conditioning space (32B text tower layer 50 = last layer, before final-norm, 5120-d), approximating the conditioning
vector the 32B itself would produce. The mapping dictionary is only three tensors (~80 MB safetensors), landing under
the model root in `plato_keys/`, not stored in the repo. The corpus may carry reference-image entries, producing an
additional **vision branch** (a second affine set `weight_vision/...`, standard names interoperable with tela/ComfyUI-PlatoKeys):
fl2va first/last-frame anchors and the ref2va reference vision blocks (tag==0 rows) go through the vision-branch projection,
t2va pure text goes through the text branch — one dual key covers three video output forms.

Provenance: the idea is borrowed from tela (sfumato-ai/tela, **BUSL-1.1**) — borrowing only the idea and the public
algorithm (representation similarity + ridge projection), **not copying tela's source code**; the implementation stack is
pure torch + safetensors. Quality ledger in §5, boundaries in §6.

## 1. Principle: learn a translation dictionary

- **Observation**: same-family models' internal representations of the same text are approximately linearly related (the classic representation-similarity result).
- **Goal**: find an affine mapping so that `donor_hidden (4096-d)` looks as much like `target_hidden (5120-d)` as possible:
  `conditioning ≈ (donor_hidden - mu_x) @ Wᵀ + mu_y`, where W is [5120, 4096].
- **How to learn it**: parallel corpus (feed the same batch of prompts to both towers, tokens aligned row by row) →
  **ridge regression** closed-form solution (`parts/h3/plato.py:ridge_solve`): after mean-centering,
  `W = (XcᵀXc + λI)⁻¹ XcᵀYc`. Solve entirely in float64, downcast to fp32 at the end —
  the Gram matrix's condition number can be very poor, and solving directly in fp32 blows up; λ is Tikhonov damping
  (default 1e-3), preventing singularity, especially needed when the dimension gap is large.
- **Quality metric**: `cosine_fidelity` = mean per-token cosine similarity of projection vs target. **The holdout figure
  is the honest reading**; in-sample inflates to ~1.0 when underdetermined and must not be read as quality
  (the lesson of the first two rounds in §5).
- **Vision branch**: vision block rows (tag==0: fl2va anchors / ref2va reference images and videos) are fed by the vision
  tower in donor/target, and their distribution differs from text rows — one affine cannot cover both. So the vision branch is
  an **independent second ridge set** (`weight_vision/mu_x_vision/mu_y_vision`, same shapes), and apply routes by
  per-row tags: tag==0 rows go through the vision affine, the rest through the text affine. **A key with no vision
  component meeting vision rows = explicit reject** (tela silently routes vision rows through the text affine; we do not copy that).

## 2. key file format

Landing site: model root `plato_keys/` (assets do not enter the repo; R6: the parts layer does not land asset paths).

| Tensor | Shape | dtype | Meaning |
|---|---|---|---|
| `weight` | (5120, 4096) | fp32 | text-branch projection matrix [d_target, d_source] |
| `mu_x` | (4096,) | fp32 | donor mean |
| `mu_y` | (5120,) | fp32 | target mean |
| `weight_vision` / `mu_x_vision` / `mu_y_vision` | same as above | fp32 | vision-branch affine (only in dual keys; standard names, interoperable with tela / ComfyUI-PlatoKeys) |

Projection: text rows `(hidden - mu_x) @ weight.T + mu_y`; with tags, tag==0 rows use the vision branch with the same formula.
`has_vision(key)` judges by the presence of the standard-name tensors (same convention as tela).

metadata: `plato.schema` (=ridge), `plato.contrast` (= text holdout reading; falls back to train when holdout cannot be
cut out), `contrast_train` / `contrast_holdout`, `n_train_tokens` / `n_holdout_tokens`, `holdout_every`,
`donor` / `target` paths; dual keys additionally add `vision_contrast_train` / `vision_contrast_holdout` /
`n_vision_train_tokens` / `n_vision_holdout_tokens`. Read/write entry points:
`parts/h3/plato.py:save_plato_key(vision=...)` / `load_plato_key`.

`donor` / `target` are recorded in **distributable convention** (`parts/h3/plato.py:record_meta_path` /
`resolve_meta_path`, shared by the save side / load side): under the model root, record the root-relative path
(resolved against the current model root when switching machines); not under the root, record the absolute path verbatim;
missing file on the load side = explicit `plato_donor_missing`, no guessing, no copying. Keys and snapshots are therefore portable across machines.

schema vocabulary: `ridge` (the only current implementation) / `procrustes` (tela/ComfyUI's other R/means/scale convention,
**apply raises explicit `NotImplementedError`**, no silent wrong projection). `token0_sink` (tela's optional row-0 sink
replacement) is not adopted — this engine's conditioning convention never does sink replacement anyway.

## 3. Calibration pipeline (`tools/calibrate_plato_key.py`)

Three routes (mutually exclusive, pick one):

- **GPU route** (default; `collect_hiddens` collects in **sequential** order — 24G VRAM cannot hold both towers, peak RAM = one copy of target):
  1. target first: `load_te_full(quant="int8")` with code mounted directly (avoids bf16's 48 GiB) + `attach_te_streaming` streaming onto the GPU layer by layer
     + `build_presentation`/`encode_presentation` (`te_layer` = header `num_hidden_layers` = 50,
     hook on `layers[49]`, last-layer unnormalized hidden, same source as production `text_embeds`, so the calibration numbers align with the conditioning the DiT actually eats);
  2. after target fully encoded → release → donor after: `load_donor_full` **whole model** (visual + language_model, int8 code mounted directly,
     key mapping `model.visual.*` verbatim / the rest `model.*` -> `model.language_model.*`, lm_head skipped)
     + the same `encode_presentation` (last-layer hidden, 4096-d);
  3. entries with reference images go through the vision branch: `reference_pixels` (short side 512, production ref2va geometry) -> `patchify_image`
     -> `build_presentation` (vision block tag=0); both towers eat the same pixel table / same ids,
     row alignment is guaranteed by construction + per-entry ids/row-count validation; **both towers' patchify geometry must match exactly**
     (`check_vision_geometry`: patch/temporal/in_ch/merge; mismatch = explicit reject);
  4. after collection, split rows by tags: tag==0 -> vision matrix group, the rest -> text matrix group, fed to ridge independently.
- **Math route** (`--from-hiddens X Y [--vision-x VX --vision-y VY]`): read pre-extracted donor/target hidden
  (.pt, each [N, d]), no encoder loaded, pure CPU — in-sample readings, for sweeping λ.
- **Snapshot re-solve** (`--from-snapshot <out>.hiddens.pt`): read the GPU route's `--save-hiddens` output
  (`{"x","y","counts"}`, the vision branch additionally `x_vis/y_vis/counts_vis`, plus distributable `donor`/`target` records),
  **holdout split preserved**, λ/split can be re-run without occupying the GPU again; donor/target binding is inherited from the snapshot into the new key.
  Old snapshots predating the `donor`/`target` fields yield a key with no binding, explicitly rejected on the load side (not silently treated as present).

holdout semantics (`calibrate_holdout`): **interleaved split by prompt** (`i % holdout_every == 0` goes to holdout, default 5 ≈ 20%),
ridge is solved only on train rows; holdout and train are same-distribution; `contrast_train` (in-sample) and `contrast_holdout`
(out-of-sample) are reported separately, for both text and vision sets. `holdout_every<=1` or no holdout cuttable = fall back to fully in-sample (holdout figure empty).

**Vision-branch gate**: vision rows exist but `N_vis_train < d_source` = underdetermined, **explicit reject** (no silently producing a memorization key);
vision-branch d_source not matching the text branch (not from the same donor) is also explicitly rejected.

Corpus: `reports/plato/calib_prompts_h3_t2va.txt` (text version, 103 entries / 17824 tokens / mean 173) and
`reports/plato/calib_prompts_h3_t2va_dual.txt` (dual version, same 103 entries, of which **52 carry reference images** —
i%2==0 entries cyclically assigned 16 synthetic images). Format = the T2VA three-field template (`integrated_multimodal_description` /
`overall_soundscape` / `non_diegetic_music`); multiple lines within an entry are concatenated whole, entries separated by `===`
(or `---`); an optional `reference_images:` line inside a block = reference-image field (`;`/`,` separated paths, **relative paths resolved against the corpus file's directory**,
not entering the prompt text; missing files exit explicitly before collection). No separator lines = line mode (one entry per line, compatible with the old starter set).
Reference images are not committed (`data/calib_vision/` is in .gitignore): `scripts/spike/make_calib_vision_images.py`
deterministically redraws them (five families of synthetic content × three aspect ratios); to use real photos = point corpus fields at real paths, the tool neither picks nor crops images.

**Condition-number discipline**: `N_train ≥ d_source` (8B = 4096, 4B = 2560), same rule for text and vision branches;
below this the dictionary is mere memorization (§5 round-two lesson). Reference frame: tela uses 240 prompts; target train ratio 3–5×.

**GPU-window discipline** (hard convention): must run wrapped in `scripts/harness/gpu_window.py`; `--hold-down` prevents Strata from auto-occupying the card;
**do not interact with Strata (basalt) sessions while running** (interaction = automatic load back onto the card, and the VRAM ledger collapses); the window restores automatically afterwards.
The tool's convention matches the CLI's: stdout is always one trailing JSON report, progress goes to stderr.

Parameter surface (`--help` authoritative, main trunk):

| Parameter | Default | Description |
|---|---|---|
| `--donor` | required (GPU route) | donor conditioner safetensors (Qwen3-VL 4B/8B, **whole model**: carries `model.visual.*`) |
| `--target` | `te.TE_PATH` | target conditioner (default = the single source of truth for the H3 32B TE, including `NEO_TE` override) |
| `--prompts` / `--prompt` | — | corpus file / single entry (repeatable) |
| `--tokenizer` | `te.TOKENIZER_CANDIDATES` | tokenizer directory |
| `--out` | required | key landing-site safetensors |
| `--lambda` | 1e-3 | ridge Tikhonov damping |
| `--holdout-every` | 5 | interleaved holdout stride; <=1 = none |
| `--save-hiddens` | off | store X/Y/counts (vision branch additionally x_vis/y_vis/counts_vis) into `<out>.hiddens.pt` |
| `--device` | cuda | encoding device |
| `--rope-theta` | 5e6 | donor rope_theta (header cannot provide it, falls back to the family default; §6) |
| `--save-dtype` | fp32 | key storage dtype (fp32/fp16) |
| `--from-hiddens X Y` | — | math route: pre-extracted hidden, no encoder loaded |
| `--vision-x` / `--vision-y` | — | math route: vision-branch pre-extracted hidden (given in pairs) |
| `--from-snapshot` | — | snapshot re-solve route: holdout split preserved, for sweeping λ/split |

## 4. Inference-side wiring

### Parts layer (`parts/h3/`)

- `plato.py`: `apply_plato_key(hidden, key, tags=None)` tag-routed projection (§1); `save/load_plato_key` dual-key IO.
- `te.py`: `encode_prompt(..., plato_key=...)` text leg; `donor_config_from_header` / `load_donor_encoder`
  (text tower) / `load_donor_full` (whole model — shared by vision-leg calibration and the production donor path).
- `visual.py`: `donor_vision_cfg` / `check_vision_geometry` (enforcement gate on both towers' patchify geometry).

### Production request surface (wired; minimax_h3 is the only family to accept the `plato_keys` capability bit)

- **Contract**: `VideoRequest.plato_key` (video-only; the image contract has no such field) + CLI `--plato-key`;
  a family not accepting the capability bit = `plato_unsupported` (the core writes no vocabulary, it only accepts by the
  `capabilities.plato_keys` declaration).
- **Family donor branch** (`families/minimaxh3.py`): when `options.plato_key` is present, the `te` role switches to
  `_load_te_donor` — key path resolution (absolute path > CWD > model root > bare name landing in `plato_keys/`, missing file =
  `plato_key_missing`), metadata donor resolved by distributable convention (relative = relative to the current model root, absolute = verbatim,
  missing file = `plato_donor_missing`), schema/donor/geometry/d_source enforcement gates, `load_donor_full` whole-model loading;
  the assets identity fields (`te_path/te_layer/te_vision/te_quant`) all switch to donor identity; the two consumers `text_embeds` /
  `_ref_presentation` go through donor with **zero changes**, and the projection is applied after encode by `_apply_plato`
  (tag routing; a text-only key meeting a vision block = `plato_key_invalid`, no silent wrong projection).
- **Cache isolation**: the embeds disk-cache key mixes in the key identity (`name:size:mtime` — in-place recalibration automatically invalidates the old cache);
  the session asset-cache key mixes in `plato_key` (a donor-tower request and a target-tower request must not share loaded assets; empty string and absent share a key).
- **Ledger**: `metrics.plato_key` = the key path used this dispatch (null = target-tower path); the donor loading ledger still goes into `stats.te`.
- **Studio**: the "projection key" field on the video page's parameter panel is a **dropdown** (shown/hidden gated by the capability bit; the empty option shows as "automatic (full tower)" = target-tower path; candidates = rows in the model manifest with role `plato_keys` directly mounted under the model root's `plato_keys/`, option value = bare name — the same bare-name convention as the family path resolution;
  `.hiddens.pt` snapshots are not candidates; values previously saved but not among the candidates are still listed as "saved · not among candidates", not silently dropped),
  and parameter memory / canvas nodes / homepage preset shapes all sync `plato_key` (string key, cap 300).
- **Error codes**: `plato_unsupported` / `plato_key_missing` / `plato_key_invalid` / `plato_donor_missing`
  (details in `engine_api.md`).

## 5. Current ledger (measured on this machine, 5090D 24G)

| Round | Corpus | tokens | train | holdout | Verdict |
|---|---|---|---|---|---|
| starter | `calib_prompts_h3.txt` 48 entries | 795 | in-sample 1.0 | none | severely underdetermined (795 ≪ 4096), `_starter` key voided |
| round two | T2VA 31 entries | 5753 (train 4364) | 1.0 | 0.231 | still underdetermined + overfit; lesson = N_train ≥ d_source |
| round three | T2VA 103 entries (text only) | 17824 (train 14111 / holdout 3713) | 0.965 | 0.866 | ratio 3.45× met, text key usable |
| round four (**current dual key**) | T2VA-dual 103 entries (52 with reference images) | text 18136 (train 14357 / holdout 3779) + vision 15976 (train 12578 / holdout 3398) | text 0.967 / vision 0.971 | text **0.876** / vision **0.949** | both legs met (vision ratio 3.07×), **dual key is the main workhorse** |

Round-four window ledger: task 728 s, `window_dirty=False` (VRAM used peak 5980 MiB < dirty line 8455),
hold-down unloaded 120 more times, all `not loaded` no-ops (**agent silent throughout = zero window pollution**), restore 31.1 s cache gate ok.
Text leg 0.876 vs round three's 0.866: the donor changed from the text tower + `encode_prompt` to whole model + `encode_presentation`,
numbers of the same order = the two paths' conventions confirmed equivalent.

Current key: `plato_keys/h3_qwen3vl_8b_dual.safetensors` (160 MB, 6 tensors = text/vision two triplets;
λ=1e-3, holdout_every=5, fp32). The old text key (80 MB, 0.866) and the voided starter key have been deleted; the numbers in this table are authoritative.
hiddens snapshot: `h3_qwen3vl_8b_dual.safetensors.hiddens.pt` (text x/y + vision x_vis/y_vis + counts),
for CPU-side λ sweeps / split changes without occupying the GPU again.

Distributable ledger (2026-12-11): the dual key's metadata donor/target were rewritten to model-root-relative
(`text_encoders/qwen3vl_8b_int8_convrot.safetensors` / `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors`),
and the snapshot got matching `donor`/`target` fields — the key and snapshot still recognize the donor after switching machines (different roots);
the rewrite moved mtime, so the embeds disk cache was automatically invalidated for one round.

## 6. Boundaries and cautions

- **Linear approximation**: text and vision branches are both affine approximations; the holdout reading is not 1.0, and semantics/image quality drift slightly;
  for maximum quality still use the real 32B tower — a plato key is a VRAM/startup-speed trade, not a replacement.
- **Triple binding**: this key is valid only for "this 32B target × this 8B donor × last layer (layer 50) unnormalized × the 5120-d conditioning convention";
  changing model / layer / convention = recalibrate.
- **rope_theta unverified**: the header cannot provide it, so it falls back to the family default 5e6, never checked against the donor's original config
  (the calibration tool's `--rope-theta` is the check entry point).
- **Corpus dependence**: dictionary quality is determined by coverage; if domain drift is large, expand the corpus and recalibrate (31 → 103 entries is a ready-made lesson).
- **Vision-branch content coverage**: the current batch of reference images = synthetic images (five families of content × three aspect ratios, generator committed, images not committed);
  coverage of real-photo content is unverified; switching to real photos = point the corpus's `reference_images:` at real paths and recalibrate
  (geometry unified via `reference_pixels`, the tool neither picks nor crops images).
- **fl2va anchor geometry not separately calibrated**: the vision branch is calibrated with ref2va geometry (short side 512); anchors go through `anchor_raw_pixels`
  (bound to canvas geometry) — the vision block row mapping follows the same principle, but fidelity in the anchor case awaits measurement on real output.
- **procrustes not implemented / token0_sink not adopted**: v1 only does ridge; other schemas are explicitly rejected (§2).

## 7. Reproduction commands

```powershell
# 0) Calibrate reference images (when data/calib_vision/ is missing; deterministic redraw, idempotent, images not committed)
..\.venv\Scripts\python.exe scripts\spike\make_calib_vision_images.py

# 1) GPU dual calibration (working directory engine/; venv at the repo root; window takes ~20-25 min; do not interact with Strata/basalt inside the window)
..\.venv\Scripts\python.exe scripts\harness\gpu_window.py --hold-down --min-free-ram-gb=50 -- `
  ..\.venv\Scripts\python.exe tools\calibrate_plato_key.py `
  --donor F:\models\text_encoders\qwen3vl_8b_int8_convrot.safetensors `
  --prompts reports\plato\calib_prompts_h3_t2va_dual.txt `
  --out F:\models\plato_keys\h3_qwen3vl_8b_dual.safetensors `
  --device cuda --save-hiddens

# 2) Snapshot re-solve (CPU; change λ / change split, holdout split preserved, no need to occupy the GPU again)
..\.venv\Scripts\python.exe tools\calibrate_plato_key.py `
  --from-snapshot F:\models\plato_keys\h3_qwen3vl_8b_dual.safetensors.hiddens.pt `
  --lambda 0.01 --out <landing site>.safetensors

# 3) Guard tests (21 cases: ridge numerics, tag routing/gates, dual IO, dual-branch calibration, corpus parsing, donor header reverse-resolution)
..\.venv\Scripts\python.exe -m pytest tests\test_plato.py
```