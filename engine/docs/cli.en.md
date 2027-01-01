> **English** (this document) · **中文**: [cli.md](cli.md)

> **Mirror convention**: this file is the English mirror of [`cli.md`](cli.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

# Engine CLI parameter surface

> Secondary document split out of [`engine_api.en.md`](engine_api.en.md): `engine_api.md` keeps only the HTTP / CLI
> contract itself.
> This file is the Chinese master; the English mirror is `<name>.en.md` in the same directory.

### Parameter surface (flags and the request body are the same contract fields)

- Base legs of the request body (pick one of three, **mutually exclusive**): `--from artifact` (the provenance embedded
  in the artifact, see "Embedded provenance"), `--request body.json` (`-` = stdin), `--request-json '{…}'`; per-field
  flags override any base leg (**a flag is an explicit intent**). The CLI runs `schema.from_dict` before enqueueing, so the
  local and the client transport legs share the same enforcement (client mode does not send garbage).
- Generation common: `--prompt` `--negative` `--family` `--size 1024x576` `--seed` `--steps` `--cfg`
  `--sampler` `--scheduler` `--shift` `--model role=name` (repeatable) `--lora path[:strength]` (repeatable,
  strength split on the **last** colon, Windows drive letters do not break) `--out-prefix` `--out-name` `--quant`
  `--check-determinism`.
- `--dit` `--te` `--vae` are **common role shorthand slots**, equivalent to `--model role=path`; when the same role is
  written in both places **the shorthand slot wins**. Family-specific roles (`video_vae` `audio_vae` `tae` `upscaler`
  `first_frame_vae` `adapter` `vdn_stage`) have no shorthand slot and always go through `--model`; the legal roles are the
  `roles` of that family's `manifest`, a role outside the table = an explicit engine-side rejection (`model_role_unknown`).
  `vdn_stage` is a **directory role** (the resolution target = an official release directory, `resolve_model` accepts
  is_dir; a relative name is only searched among candidates directly under the role directory).
- Shared by image and video: `--attn` (attention implementation, legal values are the family's `attn_modes`),
  `--step-cache` / `--step-cache-threshold` (TeaCache inter-step caching, legal values are the family's
  `step_cache_modes`; threshold 0 = fall back to the family default).
   Image only: `--ref` (repeatable) `--ref-method` `--ref-resolution` `--residency`
   `--dit-residency`. Video only: `--frames` `--fps` `--tae` `--upscale` `--two-pass`
   (two-pass refinement, requires `capabilities.two_pass`; v1 route `simple` / first pass 8 steps / target canvas %64,
   the route enforcement lives in the family's `check_two_pass_route`) `--no-audio`
   `--first-frame` `--last-frame` `--keyframe-noise` `--ref-image/--ref-video/--ref-audio` (each repeatable),
   `--plato-key` (Plato Keys donor TE projection calibration key; requires the `plato_keys` capability bit,
   see `docs/plato_keys.md`).
   Each subcommand only declares the fields that exist in its own contract (the video side has no
   `--residency`/`--dit-residency`: `VideoRequest` has no such fields; the image side has no `--plato-key`:
   `GenerateRequest` has no such field).
- Run control: `--timeout` (seconds, 0 = unlimited; **consumes whole-run wall clock**, including queueing and loading)
  `--poll` `--progress` `--detach` (requires `--base-url`) `--dry-run` (local resolution + validation, no enqueue, no VRAM)
  `--brief` `--pretty` `--traceback`; local only: `--device auto|cuda|cpu` (auto = consult
  `torch.cuda.is_available()`), `--out <artifact root>`; client only: `--base-url` `--header K=V` (repeatable)
  `--http-timeout`.
- `--sim-vram-mib N` (`image` / `video` / `plan` only, local only): the CLI explicit parameter for the simulated VRAM
  capacity validation knob `NEO_VRAM_SIM_MIB` — precedence = **explicit parameter > env > unset**; it does not enter the
  request contract (client mode explicitly rejects it with `sim_vram_local_only`; serve scenarios keep using the env var).
  Semantics and rules are in the "Session reuse" section (used-conservation clamping, decisions are simulated but physics
  is not, invalid values fail explicitly with `residency_unsupported`).
- The `plan` subcommand: the request surface is the same as `image` / `video` (the union of image/video flags, kind comes
  from the positional argument defaulting to `image`, cross-kind mixing is explicitly rejected by the schema); output =
  `resolved` (byte-identical source to `--dry-run`) + `decisions` (per-item tier decisions and reasons under the simulated
  knob clamping: budget reminders / streaming tier / partial budget / residency tier prediction).
  The decision side reads the real card (same level as `health`), no loading, no generation, no enqueueing.
- Omitting `--quant` = ask the family side for the factory tier (`registry.family_of_request` locates the family +
  `families.base.default_quant_for` reads the factory piece's code-system fact, same source as the resolution-phase
  enforcement). A failed family location **does not silently switch tiers**: it explicitly rejects and asks for `--quant`
  (client mode locates against the **local** model root, and the message says so).
- `--brief` only strips debugging evidence such as "per-token traces / sigma tables / per-segment timing accounts / session
  loading details / per-entry LoRA injection tables" (the `targets/baked/bypass/unmapped` counts for `lora` stay), and
  explicitly prints `metrics_brief: true` + `metrics_dropped: [...]`; **it is not slim by default** (criteria and the
  debugging surface are given in full).
- The artifact path a client-mode run gets belongs to **the server machine**: the `out_root` in `health` is the artifact root.

### How to pick the two legs

- One-shot image generation, done when it finishes = give no `--base-url` (in-process engine, VRAM is released
  automatically when the process exits). The **cost** is reloading weights every time: do not insert an `unload`
  mid-way through desktop-side image generation, and do not use a one-shot process as a service.
- Attach to an already-running engine (`neolab serve` or the Studio desktop resident engine) = give `--base-url`:
  reuse the resident session and cache, and you can `--detach` and later re-check with `job`.

```powershell
neolab health
neolab manifest --family=<family-id> --pretty
neolab models --role=dit --limit=5
neolab image --prompt "…" --size 1024x1024 --steps 8 --brief
neolab video --prompt "…" --frames 39 --first-frame E:\refs\a.png
neolab image --from reports/engine/engine_x.png                   # rerun: the embedded request is the base leg
neolab image --from reports/engine/engine_x.png --seed 999        # change one and go again (flag overrides the base leg)
neolab provenance reports/engine/engine_x.png --save r.json       # export the request (editable, then replay via --request)
neolab serve --host 127.0.0.1 --port 8765          # open another terminal
neolab image --base-url http://127.0.0.1:8765 --prompt "…" --detach
neolab job <job_id>
```