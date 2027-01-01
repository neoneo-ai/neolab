> **English** (this document) · **中文**: [CHANGELOG.md](CHANGELOG.md)

> **Mirror convention**: this file is the English mirror of [`CHANGELOG.md`](CHANGELOG.md) (Chinese,
> the source of truth). When the Chinese user-facing document changes, update this mirror in the same
> commit. 改中文用户面文档同轮改本镜像。

# Changelog

All notable user-facing changes to neolab are documented here. Version numbers follow
[SemVer](https://semver.org/).

## [0.1.0] - 2026-12-31

First public release. Release-engineering close-out: documentation & license backfill, bundled
engine environment distribution (A1), bilingual mirrors (option B), release channel (`v*` tag →
GitHub Release).

### Engine (engine/, package `neolab`, Python ≥3.10)

- **Family coverage**: minimax_h3 (t2va / fl2va / ref2va / VDN plugin / pi-H3 distillation), krea2
  (T2I), qwen21 (T2I / reference editing / outpaint / local edit), moss (preview),
  z_image (T2I, three DiT loading tiers).
- **VDN-H3 R3 GPU acceptance passed** (overall=true, 4 legs baseline/parity/full/standard+turbo,
  peak 7.2–14.5 GiB; archived under `engine/reports/index.md`; `gpu_accept_vdn.json` not committed,
  acceptance script lives on the build machine's temp).
- **Batch video / batch image**: `batch_video` (N shots share one session — TE/DiT residency, settle
  once; measured 2.55× on a clean machine) and `batch_image` (prompts/seeds/refs in one batch);
  storyboard continuation records written per shot.
- **Catalog close-out**: direct-link sources completed for krea2 / z_image / qwen21 (dual-source
  verified), official H3 ref2va pruned tier as a standalone entry, dequantization close-out (mount
  directly when possible), tokenizers moved into catalog roles.
- **Portable model root**: derived default `<repo root>/models` (auto-created, no drive-letter
  special-casing) plus an explicit `--model-root` parameter; drive letters removed from docs and
  scripts repo-wide.
- **serve elasticity** (yield the GPU when idle) and a knobs catalog (`neolab knobs` prints the full
  table; the parameter surface is the single source of truth).
- **CLI conventions**: stdout is always one JSON document, progress on stderr, exit codes
  0/2/3/4/5/130.

### Studio (studio/, Node/TS host + Tauri 2 desktop shell + web frontend)

- **Phase 2: Python service stack retired**; the backend is now a Node/TS plugin-style host
  (`host/`, Cordis microkernel); the engine is spawned as an HTTP subprocess (window first, engine
  in background).
- **Agent surface**: MCP Streamable HTTP (49 tools, read / generate / write gates + audit) + agent
  loop (in-app autonomy: sessions / action protocol / SSE step stream) + bundled skills
  (storyboard_craft / director_craft / gen_preset_craft).
- **Batch generation wiring**: storyboard shot rows → a single batch job; canvas storyboard nodes
  (shot splitting / keyframe images / per-row video / recipe bridge).
- **LLM chain**: five chains (enhance / image reverse / video reverse / storyboard / free chat) via
  OpenAI-compatible endpoints; LLM VRAM window (auto/elastic/unload, yield before jobs, restore on
  completion).
- **Packaging & release**: NSIS installer + portable package; CI (host tests / web build / Windows
  NSIS, three jobs).
- **Bilingual UI**: the browser follows the system language by default (full English dictionary for
  non-Chinese environments).

### Release engineering (this entry)

- Repo-root `LICENSE` (full Apache-2.0 text) and this `CHANGELOG.md` backfilled.
- Three English mirrors: `README.en.md` / `CHANGELOG.en.md` / `docs/INSTALL.en.md` (cross-linked with
  the Chinese originals).
- New end-user installation guide `docs/INSTALL.md` (system requirements / first-run engine
  environment install / SmartScreen bypass / web client).
- Bundled engine distribution (A1): the portable package carries engine sources and a portable
  Python runtime; engine dependencies are installed explicitly on first run; a missing environment
  fails explicitly with an error code, never degrades silently.
- Release channel: `.github/workflows/release.yml` (`v*` tag → packaging → GitHub Release with
  bilingual notes).
- The NSIS installer is self-contained (Tauri resources: host/, runtime/, engine/, web/, skills/,
  plugins/ beside the exe) — installation no longer depends on a repository path; the portable form
  and the installer share one staging pass.
- Engine-environment self-healing: when the interpreter is on disk but cannot run (base files were
  cleaned away) or the base was upgraded under it (version mismatch), the environment is judged
  failed and a setup retry is offered; setup can rebuild on any available Python (no manual cleanup).
- Desktop-shell broken-image fix: the handshake token on media/recipe links is folded into the query
  parameters (always a single `?`) - previously two `?` glued the last parameter to the token, the
  media route rejected it with 400, and every image broke in the shell form (token present).
- Bundled Python pin 3.12.10 → 3.13.15 (aligned with the system launcher line; the capability gate
  remains the contract).
- The shell's model-root and engine-root defaults are now empty strings: the shell no longer pins a
  drive letter; the host-side derived default takes over (model root = a sibling `models/` next to
  the install directory, auto-created) — new machines work out of the box, consistent with the
  repo-wide portability policy.
- After the first-run setup completes, the engine retries once automatically (failed → restart):
  the user does not need to restart the app after clicking install.
- Settings → External providers split per provider: tela and ComfyUI each get their own tab (the same
  form as the in-step tabs on the preset-guide page); each tab shows only that provider's fields and
  status line - no more six fields in one flat pile.
- Engine-environment install progress bar: reported per stage (base interpreter → virtual environment →
  torch → engine dependencies → finalize), with the stage name, elapsed time, and the pip detail tail
  shown as-is; pip's piped output carries no byte-level percentage, so no fake percentages are made
  (honest accounting).
- Version update mechanism (host-driven): check for updates under Settings → About (compares the latest
  GitHub release against the local version; failures surface explicit codes, never silent). In the desktop
  shell, "Download and update" (download → silent install → auto-restart); in a direct browser connection
  the system browser downloads the installer. A quiet startup check drops one notice when a newer version
  exists. When the repo is private and no `NEO_GITHUB_TOKEN` is set, it explicitly reports
  update_repo_unreachable (expected, not faked).
- Phone-tier adaptation: on narrow screens the top bar folds into two rows (brand and status on one,
  the tab strip alone on the next) — previously the tab strip was squeezed to 102px (eight tabs need
  419px), leaving two visible; it now gets the full 370px. Touch-tier tap targets are raised by category:
  the primary action to 44px, every other button and form control to 40px minimum (checkboxes, radios,
  and sliders excluded), and icon-only buttons get their width topped up to match. On the image and video
  pages the composer's action row owns its own line, right-aligned — previously wrapped chips pushed the
  primary action into the middle of the parameter pile.
- **Unsigned in this release** (B1): the SmartScreen "More info → Run anyway" steps are written into
  the install docs and the Release notes.

[v0.1.0]: https://github.com/neoneo-ai/neolab/releases/tag/v0.1.0