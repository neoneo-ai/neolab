> **English** (this document) · **中文**: [model-index.md](model-index.md)

> **Mirror convention**: this file is the English mirror of [`model-index.md`](model-index.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

# Model index and acquisition

> Secondary document split out of [`engine_api.en.md`](engine_api.en.md): `engine_api.md` keeps only the HTTP / CLI
> contract itself.
> This file is the Chinese master; the English mirror is `<name>.en.md` in the same directory.

## The in-process memo of `list_models` (2026-12-03, the root fix for "initialization is very slow" on the desktop side)

Not making negative judgments sticky on the read side (`_cached_positive`) is **necessary**, and the cost was exposed on the
desktop side: among the 911 weights in `F:\models` there are 343 negative signatures, of which **51 are DiT** — each of them
re-reads its header on every manifest request (a single `header_shapes` call, including the `.comfy_quant` layer table, takes
0.6~0.7 s), so one `/engine/models` = thirty-odd seconds. Studio's model panel and the home-page card popup pay this every
time, and it runs inside the aiohttp event loop = the whole screen stutters along with it.

- **The memo rule = do not re-judge on the same fingerprint** (not "make negative judgments sticky"): `list_models` first
  does a `scan` + per-file stat to compute the fingerprint, and on a hit returns the previous manifest rows directly (a shallow
  copy, so in-place field edits by the caller do not pollute the cache).
- **Four fingerprint elements**: the model root + `(path, mtime_ns, size)` for every weight file in the library +
  `(mtime_ns, size)` for the signature cache file + the set of registered families (plus the `detect` slot). A new weight
  lands on disk, the signature cache is cleared, a new family is registered, the model root is switched → the fingerprint
  changes immediately, and each file is re-judged as before — none of the three traps above is broken; "tossing one file into
  the model directory must be visible" is not allowed to wait for a restart.
- **Cost**: the fingerprint = one disk scan + per-file stat (measured 2742 files in 0.15 s); on a memo hit, no header is read
  for any file. On a miss (first scan / fingerprint change) the per-file header cost is paid as before — the Studio side
  additionally has a manifest-level cache and non-blocking reads to cover the first scan (`listingCached` in
  `host/src/core/model_families.ts`, the scan does not hang on the event loop; the old reference is `listing_cached` and
  `run_in_executor` in `studio/app/neostudio/model_families.py`).
- **Quantization form landed on disk** (the `qform:` namespace): the judgment result of `quant_form_of` (including `plain`)
  is written into the same signature cache and reused across processes, so a first scan in a new process no longer re-reads
  that batch. Not readable = empty string, **not landed on disk** (the empty string means "could not read"; landing it would
  make it stick as fact — the same rule as trap 3 above). Signatures are accounted for by path = an in-place rewritten file
  needs a rescan to update (same as the `shapes` signature).
- Criteria = `tests/test_registry_list_models_memo.py` (no re-read on the same fingerprint / copy handed over / new weights
  and mtime changes re-judge immediately / clearing the cache and registering a new family re-judge immediately / `qform:`
  landed on disk and empty strings not landed / the `detect` slot not shared).

- **Real enforcement in the resolution phase (the difference from LoRA)**: LoRA is only identified (the injection capability
  bit is enforced separately); components are enforced per role in `registry.resolve_models` — a resolved TE/VAE anatomy that
  is not this family's = `component_family_mismatch` (details carry `role` / `family` / `detected` / `file`). Installing the
  wrong component would otherwise only blow up at load time (shape/key names do not match); failing early gives you the family
  name rather than a stack trace. `tae` / `upscaler` are not in the enforcement table (`COMPONENT_ROLE_KIND`) and are
  resolved as usual.
- **TE/VAE entries in `/engine/models`**: for `role="te"` / `"vae"` / `"audio_vae"`, `engine_family` is now the family id or
  `unsupported(te_family_unsupported | vae_family_unsupported)`, no longer a uniform `unsupported(family_unsupported)`;
  `tae` / `upscaler` remain `n/a`. The selector just filters components by this column (quantized/fine-tuned variants of the
  same anatomy all sit under the same family).
- **The VAE shape kind** (the `vae_kind` contract slot): image VAEs (the q1/q21 lineage) return `"image"`; the H3 dual VAEs
  return `"video"` (`quant_conv 48 -> post_quant_conv 24` + transformer decoder) / `"audio"` (`dec_in_proj 2048 -> 32` +
  vocoder head). The VAE entries in `/engine/models` carry a `vae_kind` field (unrecognized = empty string, non-VAE role =
  empty string) — the selector's video/audio candidate cells depend on it; distinguishing by file name = a hint, not a fact.
  `registry.vae_kind_of(path)` is the exit for this field (the cache key carries a `vae_kind:` namespace).
- **Cost**: reads only the header (no weight loading, no GPU); `list_models` does it as it scans the disk and lands the cache.

## Model acquisition (`neolab download`) and the gap list

The single source of truth for the model gap list = `src/neolab/core/catalog/models.json` (v2, read by
`core/catalog.py`; Studio reads the same copy after resolving via `engine_link`, no longer keeping its own copy). A manifest
entry declares: the family id (position-for-position consistent with `families.base.FAMILIES`), the role, the model-root
relative directory `category`, the primary/alternate file names `files`/`alt_files`, and `sources` (dual-source ModelScope
`resolve/master` + HuggingFace `resolve/main`; the HF endpoint can be swapped for a mirror; an entry's `source` as a
compatibility string = single source, and as a list = a merged source of same-content mirrors — repo/path/sha256/size_bytes
shared across sources, expanded into per-source entries at load time, a mirror divergence = write two entries each pinning
its own); `path` empty = recognized only at the repo level (an engine-specific repackaged file), acquisition lands in the
`repo_only` state and gives repo guidance instead of inventing a direct file link. Optional v2 fields: source entries may
carry `sha256` / `size_bytes` (backfilled by measurement, `tools/backfill_catalog_hashes.py`).

```
neolab download <family> [--role ROLE] [--all] [--source modelscope|huggingface]
              [--hf-endpoint URL] [--token T] [--force] [--dry-run] [--quiet]
```

- **Triggered only by an explicit command**: image/video generation never acquires automatically — a missing model is an
  explicit error (`model_not_found` / `model_required`, with `details.catalog` carrying acquisition guidance: which file on
  the public dual sources can stand in + a suggested command).
- **Default acquisition surface**: all required entries of that family; `--all` includes optional entries; `--role` a single
  role.
- **Landing point**: `MODEL_ROOT / category / source file name` (the repo name is preserved as-is, not renamed — renaming
  loses the reconciliation of "which file in the repo this actually is"; when it differs from the kernel's factory name,
  pass `--model role=<name>` explicitly for image generation). The landing point must be inside the model root, and its
  first-level directory must be among the role's `ROLE_DIRS` resolution directories, otherwise `catalog_invalid_dest` (a
  manifest typo is explicitly rejected rather than landing somewhere unresolvable).
- **Resumable download**: `<name>.part` + `<name>.part.meta.json` (url/total/etag/done); before resuming, URL and ETag are
  checked, and a mismatch = the remote file changed, so it is cleared and re-downloaded; on completion the official name is
  replaced atomically, with no `.done` marker file left behind (completion = the official name exists and the size/hash
  matches). Network-class failures retry 3 rounds (backoff 5s × round number).
- **Verification**: a source with `sha256` -> verified on completion (mismatch = the `.part` is renamed `.bad` and kept as
  the scene, `checksum_mismatch`, not silently deleted); no hash -> reconciled by `size_bytes`/Content-Length byte count.
- **Disk**: before downloading, `shutil.disk_usage` reconciles the free space (reconciled only when the total size is known);
  insufficient = `disk_full` (512MB of headroom kept, so filling the disk does not harm other writes).
- **Switching source is an explicit decision**: a direct-connection failure = `download_source_unreachable` (exit code 5) +
  a proxy/mirror hint, no automatic source switch. `NEO_NO_ACQUIRE=1` = the acquisition master switch off (`acquire_disabled`).
- **Environment variables**: `NEO_MODEL_ROOT` (the model root, same source as the registry; the CLI `--model-root` explicit
  parameter takes precedence over it, the default = the derived `<repo root>/models`, created automatically),
  `NEO_HF_ENDPOINT` (the HF endpoint/mirror), `HF_TOKEN` / `MODELSCOPE_TOKEN` (per-source token fallback; `--token` is not
  echoed into the output).

The gap scan (CLI side) = `neolab models --gaps` (local mode only — the absolute paths in the rows must be matched against
the local model root's relative directories): per family, how many items are missing / how many GB / whether the required ones
are missing (`engine_family_ready` = whether the kernel recognizes this family, a data judgment that does not read headers).
The hit criterion = file name (primary or alternate) + directory; the desktop-side gap panel and `model_catalog.gaps` are on
the same rule.