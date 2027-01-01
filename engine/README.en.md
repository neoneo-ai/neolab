# neolab engine (the `engine/` subtree)

> **English** (this document) · **中文**: [README.md](README.md)

> **Mirror convention**: this file is the English mirror of [`README.md`](README.md) (Chinese, the
> source of truth). When the Chinese user-facing document changes, update this mirror in the same
> commit. 改中文用户面文档同轮改本镜像。

**No ComfyUI, straight to images and video.** It loads the quantised models already present in the
model root using public diffusers + comfy_kitchen, and one command produces one generation; stdout is
always a single JSON document, progress goes to stderr, and success or failure is read from the exit
code — built for agents, and usable by people too.

The conclusions are used to calibrate the choice between "in-house vs Unsloth integration vs an
sd.cpp subprocess".

| ![krea2 text-to-image](../docs/assets/sample-t2i-krea2.png) | ![qwen21 reference edit](../docs/assets/sample-ref-edit-qwen21.png) |
| --- | --- |
| krea2 text-to-image 512×512 | qwen21 reference edit 512×512 |

![minimax_h3 video looping preview (1280×704 · 5.2 seconds)](../docs/assets/sample-video-minimax-h3.gif)

——[Download the mp4](../docs/assets/sample-video-minimax-h3.mp4)

Documentation navigation is in [`docs/index.en.md`](docs/index.en.md) (layering + module → code →
document → evidence); acceptance evidence is archived per module, indexed at
[`reports/index.md`](reports/index.md); the agent task cookbook is in
[`skills/neolab/SKILL.md`](skills/neolab/SKILL.md) (Kilo loads it automatically through the root
`kilo.json` `skills.paths`). Milestone numbering is retired (`.clinerules/env.md`: "name directly by
functional module"); the mapping from the old M1…M10 / M-Z1 names to the new module paths is in
`reports/index.md` §3.

## Module map

| Module | Code | Responsibility | Status | Authoritative documents and evidence |
| --- | --- | --- | --- | --- |
| Quantisation and mounting base | `src/neolab/quant/` | safetensors header anatomy, quantisation signature rules, the four mounting primitives, sidecar, model_index, dequant, gguf. **Contains no model knowledge** | Complete (header classification + ComfyUI→diffusers keymap coverage 100%) | [`architecture.en.md`](docs/architecture.en.md) §2 · [`reports/quant/`](reports/quant/) |
| Engine core runtime | `src/neolab/core/` | General runtime: contract / registry / manifest / sampling lifecycle / results / serial jobs / aiohttp service / CLI. **Family-neutral** (R1 enforced: the core writes no family name) | Complete (7 smoke tests all PASS) | [`engine_api.en.md`](docs/engine_api.en.md) · [`reports/engine-core/`](reports/engine-core/) |
| H3 video family | `families/minimaxh3.py` + `parts/h3/` + `parts/qwen3vl/` | t2va dual-stream (video + audio track, `17n+5` frame grid), fl2va first/last frame anchors, ref2va full reference (images ≤9 / video ≤3 / audio ≤3), TAE preview, latent upsampling, camera-move LoRA bake, pruned skeleton + pi-H3 distillation adapter | Complete (4-row decision table all PASS; peak ≤10 GiB on a 24G card) | [`engine_api.en.md`](docs/engine_api.en.md) "video" · [`plato_keys.en.md`](docs/plato_keys.en.md) · [`reports/h3/`](reports/h3/) |
| Image engine and families (krea2 / q21) | `families/{krea2,qwen21}.py` + `parts/{krea2,q21}/` | Zero comfy import producing Krea2 T2I and Qwen2.1 T2I / reference edit / outpaint / local edit / direct control image; step-by-step latent reconciliation against a diffusers same-weight reference; LoRA injection | Complete (bf16 all-step bit-identical; int8 meets target at 2304 tokens) | [`engine_api.en.md`](docs/engine_api.en.md) · [`reports/images/`](reports/images/) |
| MOSS-Image family | `families/moss.py` + `parts/moss/` | Recognition surface (signature / cfg inversion / LoRA pairing / parse-time width check) + DiT skeleton and loading + T2I main-path forward and `predict` + Qwen3.5 condition tower wiring + LoRA injection + Flux2 AE builder | **In progress · preview** (fully verified on this machine; blocked on the reference-image condition surface `ref_conditioning`) | [`reports/moss/`](reports/moss/) |
| Z-Image family | `families/z_image.py` + `parts/z_image/` | Recognition surface + three DiT loading modes + main-path forward and a 9-step Euler sampling chain + LoRA; TE(Qwen3-4B) and AE(Flux.1 16ch) are wired | Complete (Tier A 528 passed / Tier B PASS; 832×1216 at 9 steps int8 resident 5.86 GiB · 0.367 s/step) | [`z_image.en.md`](docs/z_image.en.md) · [`reports/perf/`](reports/perf/) |
| Flux2 | `parts/flux2/ae.py` | AE parts only, **no family declaration**; borrowed by Z-Image | Parts ready, family not wired | [`docs/index.en.md`](docs/index.en.md) §3 |
| Leaf tools | `src/neolab/{errors.py,media/,metrics/}` | Reference asset decoding, image metrics, shared exception types (engine and parts share one exception, **producing no dependency edge**) | Complete | [`reports/media/`](reports/media/) |
| Drivers and tools | `scripts/{harness,spike,perf}/` · `tools/` | harness = smoke tests and benchmarks that enter CI; spike = one-off drivers (archived, not gated); perf = performance comparison; tools = developer tools | — | [`reports/perf/`](reports/perf/) · [`reports/spike/`](reports/spike/) |
| Desktop shell startup contract | `core/api.py` · `core/registry.py` · `families/minimaxh3.py` | Every engine root is configurable (`NEO_ENGINE_CACHE` / `NEO_OUT_ROOT`, **bit-for-bit unchanged when unset**) + the startup phase does not drag in the heavy official parts (official modular parts move to lazy in-function imports) | Complete (same machine, same interpreter: `import neolab.core.api` **5840→1697 ms**, `engine_link.build()` **5480→1627 ms**) | [`../RUNTIME.md`](RUNTIME.md) · [`reports/engine-core/`](reports/engine-core/) |

Per-module **capability detail is not in this table** — layering and dependency direction are in
[`architecture.en.md`](docs/architecture.en.md), the interface and parameter surface in
[`engine_api.en.md`](docs/engine_api.en.md), family mechanics in the corresponding family documents,
and the numeric and acceptance accounts in [`reports/`](reports/index.md). This table answers only
"which modules exist, where they are, what state they are in, and where to read more".

The single authority for architectural layering and dependency direction (R1–R8) is
[`docs/architecture.en.md`](docs/architecture.en.md), enforced by `tests/test_architecture.py`.

## Command-line entry (the agent tool contract)

`neolab` (a console script, effective after reinstalling the package) or `python -m neolab.core`: one
command = one image (`image`) / one video (`video`) / one query (`models` `manifest` `health` `jobs`
`job` `cancel` `unload` `serve`). stdout is always a single JSON document, progress goes to stderr, and
success or failure is read from the exit code (0 success / 2 rejected before enqueue / 3 job failed /
4 timed out with cancellation sent / 5 unreachable / 130 Ctrl-C). Without `--base-url` the engine runs
in-process (the process exits afterwards and VRAM is released automatically, at the cost of reloading
every time); with it, work is dispatched to a resident engine service (the session is reused, and after
`--detach` you check back with `job`). See [`engine_api.en.md`](docs/engine_api.en.md) for the
parameter surface, exit codes and envelope format, and [`../RUNTIME.md`](RUNTIME.md) for the runtime
contract.

```powershell
python -m neolab.core manifest --pretty
python -m neolab.core image --prompt "…" --size 1024x1024 --steps 8 --brief
python -m neolab.core image --prompt "…" --family=<family-id> --dry-run    # parse + validate only, no VRAM
# Pick parts and tiers (which file goes in which slot): --dit/--te/--vae paths, --quant=nvfp4, --lora path[:strength]
# The model root defaults to <repo root>/models (derived, created automatically); change it with --model-root or NEO_MODEL_ROOT.
python -m neolab.core image --family=krea2 --quant=nvfp4 --dit=<model root>\diffusion_models\Krea2\NVFP4\krea2_turbo_nvfp4.safetensors --lora=<model root>\loras\krea2\Official\krea2_coolblue.safetensors:0.8 --steps 4
# pi-H3 distillation adapter (pruned base + pi_flow few-step grid, accepts only 2/4 steps; a pairing violation is rejected explicitly):
python -m neolab.core video --model dit=minimax_h3_fl2va_pruned_int8_convrot.safetensors --model adapter=pi_h3_1_5_4step_adapter.safetensors --scheduler pi_flow --steps 4 --prompt "…"
# Run against a resident service (session reuse → the second call only runs sampling and decoding): serve --port 8765, then pass --base-url
python -m neolab.core serve --port 8765
python -m neolab.core image --base-url http://127.0.0.1:8765 --prompt "…" --progress --brief
```

Performance tuning contract: `--progress` sends per-stage progress to stderr, `metrics.stage_seconds` /
`metrics.spans` give per-stage wall clock (load / conditioning / LoRA injection / sampling / decoding),
`metrics.lora` gives the injection count and the bake/bypass distribution, and `unload` releases the
resident session; the family vocabulary (`quant_formats` / `attn_modes` / `roles`) is read from
`manifest`, and anything outside the table is rejected explicitly.

## Facts

- Model assets all live in the model root (`--model-root` > `NEO_MODEL_ROOT` > the derived default
  `<repo root>/models`, created automatically; no drive letter is special-cased). This project stores
  only path indexes, not copies of the large files.
- Reference implementation: the `CodeVideoModel` project (another project on this machine, not in this
  repository), `cvm/video.py` (a runnable template assembling H3 with public diffusers modular, on the
  official HF weights path).
- See [`../RUNTIME.md`](RUNTIME.md) for the runtime interpreter.

## License

Apache-2.0. Dependencies are only torch / diffusers / transformers / accelerate / safetensors / av /
einops / comfy_kitchen (Apache/BSD/MIT). No import and no copying of Unsloth Studio's AGPL source — the
project's own `.venv` (created by `scripts/setup_venv.ps1`) is the only runtime environment and does
not depend on other applications. Model files run locally under the MiniMax community licence.