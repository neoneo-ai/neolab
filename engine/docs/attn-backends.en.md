> **English** (this document) · **中文**: [attn-backends.md](attn-backends.md)

> **Mirror convention**: this file is the English mirror of [`attn-backends.md`](attn-backends.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

# Attention backends (flex / flex_fused / sage / sol)

> Secondary document split out of [`engine_api.en.md`](engine_api.en.md): `engine_api.md` keeps only the HTTP / CLI
> contract itself.
> This file is the Chinese master; the English mirror is `<name>.en.md` in the same directory.

## Attention backends (flex / flex_fused / sage / sol, optional minimax_h3 cores)

The `attn` tier vocabulary lives in the family's `attn_modes` (in priority order); the core only accepts what is declared.
When the request leaves `attn` empty, the family's **first available tier** is used (`default_attn_for`, minimax_h3 =
`flex`; flex_fused/sage/sol are explicitly optional tiers). Beyond the native SDPA tier, minimax_h3 (the pi-H3 family) has
two optional attention cores — **both depend only on `comfy-kitchen` (a pinned hard dependency, listed in
`constraints/gpu-deps.txt`), no new package install needed**; the pip `sageattention` is an optional enhancement, not a
requirement.

| Tier | Core | Dependency | Load/forward action |
| --- | --- | --- | --- |
| `flex` | Native best backend (cuDNN preferred, hot sub-core `NEOLAB_MINIMAX_HOT_PATH`) | None (PyTorch native) | **Default tier** (native SDPA; 2026-12-12 long-sequence 768x1024/1344 real-machine acceptance clean) |
| `flex_fused` | Native SDPA + comfy_kitchen `rms_rope_split_half_` (per-head RMSNorm + split-half RoPE fused; block-gated residual `rms_adaln`/`addcmul`) | comfy-kitchen (pinned) + CUDA | At load time, swap the fused processor onto `transformer_blocks` + `token_refiner.refiner_blocks`; **explicitly requested tier** (long sequences not yet accepted, not taken by default) |
| `sage` | INT8 dense SDPA, two kernel paths: pip `sageattention>=2.1.1` present -> diffusers native sage backend (`attention_dispatch`); absent -> `comfy_kitchen.int8_attention` (SageAttention2 style: signed INT8 Q/K/V + block-Hadamard rotation) | comfy-kitchen (pinned); pip `sageattention` optional | pip path: zero model-side change, `attention_backend("sage")` context switches the backend; ck path: at load time swap the engine's own int8 processor onto `transformer_blocks` + `token_refiner`; **explicitly optional tier** (long sequences currently numerically fall back, not the default) |
| `sol`  | `comfy_kitchen.sol_attn` block-sparse attention (arXiv 2607.24027, CUDA sm_80+) | comfy-kitchen (pinned) | At load time swap the engine's own sol processor onto `transformer_blocks[2:]` (pi-H3 model card recipe: first 2 blocks dense); conditional prefix rows go through the exact sink channel |

- **The fused variant is a separate parameter tier**: only `attn="flex_fused"` runs the `rms_rope_split_half_` fused
  forward; the default flex is unaffected. Long sequences are not yet accepted (2026-12-12 real machine produced white
  frames), it is enabled only by an explicit front-end choice.
- **Kernel path selection** (sage): the pip path is preferred (zero model-side change, already verified behaviour); when the

- **Kernel path selection** (sage): the pip path is preferred (zero model-side change, already verified behaviour); when the
  pip package is absent it automatically falls to
  the comfy_kitchen INT8 core. The path currently in effect is self-attested by `hot_path_status()["sage_kernel"]` and
  `stats.dit.attn_kernel` (`native` / `pip-sage` / `comfy_kitchen-int8` / `comfy_kitchen-sol`).
  Both families' kernels internally use an INT8 quantized carrier (there is quantization loss relative to dense bf16);
  the tier choice is a quality/speed tradeoff, with no silent switching.
- **Install rules for the optional pip `sageattention` enhancement**: 2.x is not on PyPI (`pip install sageattention`
  can only resolve to an old 1.x ≤1.0.6) — on Windows install the prebuilt wheels from the `woct0rdho/SageAttention`
  releases (pick by torch/CUDA, plus triton-windows is also needed), on Linux build `thu-ml/SageAttention` from source.
  Not installing it costs nothing: the sage tier uses the comfy_kitchen core, and the sol tier is independent of the install.
- **sol no longer depends on lakonlab**: the old LakonLab processor path is retired — its `lakonlab.models` init chain
  hard-depends on mmcv 1.x (`mmcv.utils.Registry`), which cannot be installed on Windows + Python 3.13; the comfy_kitchen
  core only needs sm_80+ (RTX 5090/sm_120 verified in place). sol parameters: tau=1.0 (model card recipe); conditional
  prefix rows = the contiguous head of the packed sequence (`num_text + n_cond_v + n_cond_a`, text + anchor/reference rows),
  supplied per-run by the family during sampling via `sol_sink`; a processor with no sink context = an explicit rejection
  `sol_sink_missing`, no silent run without sink (the conditional rows would get sparsified).
- **Two probing tiers**: manifest egress goes through **cheap probing** (`find_spec` / package metadata / core availability,
  no heavy import triggered; the `FamilySpec.attn_probe` hook filters `attn_modes` — only tiers that actually run in the
  current environment are exposed, and the front end lays out options accordingly; sage = pip package present OR ck int8
  core available, sol = ck sol_attn core available); request-side enforcement goes through **authoritative probing**
  (the sage pip path via diffusers `_check_attention_backend_requirements`, which also catches installed-but-import-fails /
  version-too-old).
- **No silent degradation**: explicitly requesting sage/sol while the environment cannot provide it = `attn_unsupported`
  (details carry the reason / the missing package name), enforced at two points, `validate_request` (before enqueue) +
  `load_assets` (pre-load path) — no wasted weight loading, no sneaky fallback to dense.
- **Session reuse**: the cache key includes `attn` — sol / sage(ck) models (processor swapped) and flex / sage(pip) models
  do not reuse each other (changing the tier = unloading and reloading the whole session).
- **Test hooks**: `NEOLAB_MINIMAX_ATTN` can force a specific tier (it does not enter the request contract); forcing still
  cannot run an unavailable tier (same enforcement as validate). `NEOLAB_MINIMAX_HOT_PATH=0` only turns off flex's native
  hot sub-core; it does not affect explicit sage/sol requests.
- Encapsulation lives in `parts/h3/attn.py` (probing + `apply_sol_attn` / `apply_int8_attn` + `sol_sink`); sol's
  DWD pixel refiner (`parts/h3/dwd.py`) does not take sparse attention this cycle (it keeps padded SDPA, consistent with
  the porting comments in dwd.py), and both sage and sol only act on DiT sampling-phase attention.