# Preset guide (`#/preset-guide`)

> **English** (this document) · **中文**: [preset-guide.md](preset-guide.md)

> **Mirror convention**: this file is the English mirror of [`preset-guide.md`](preset-guide.md)
> (Chinese, the source of truth). When the Chinese document changes, update this mirror in the same
> commit.

> Secondary document: the shared components on the settings page are in [host.md](host.md); see
> [third-party-providers.md](third-party-providers.md) for external providers.

The preset guide is a step-by-step flow that **determines its step count from the content**: one action
per step, no popups, keyboard operable (↑↓ / Enter / ←→ / Esc). If image generation has no usable
acceleration, the acceleration step is not shown — the step count is decided by content, not a fixed
six steps.

## Step order

| Step | What it presents |
| --- | --- |
| **Family candidates** | Image and video **side by side**, with each family marked as missing / needs / judged + recommended |
| **Engine** (video's sub-step) | The step is named **Engine**, not provider. Explicitly choose neolab / tela / ComfyUI, **never auto-routed**; family first, then engine. Choosing an external family presents the engine settings — the same shared components as the settings page, **split by the selected engine**: only that family's fields are shown, and saving writes only that family's keys. ComfyUI / tela serve unreachable = **not started**, not "unavailable"; the process control row offers explicit start / stop |
| **Model** | Model configuration is **not split into steps**. The step begins with the **model root** field (R6 single source of truth, changes take effect on restart) + per-row role selection: STRATA-style per-item explicit ledger, each catalog row marked "present on this machine / missing", with missing rows offering a fetch. neolab selection writes the preset seed; external engines write override settings `tela_*` / `comfyui_*` in the same UI (effective hot) |
| **Parameters** | Acceleration method / size / duration / sampling / advanced grouping, laid out on one face |
| **LLM** | The same shared components as "Model (LLM)" on the settings page |
| **Verify** | Trial load / trial image generation run; **not shown for external families** (an external family's availability is stated by its own process state) |
| **Save** | The final step includes management: list of saved presets / delete. The seed carries the provider profile, and pinning back to the video page is at hand |

## Seams with the generation pages

- The generation pages' "My presets" chip **pins back in one click**; it can also save the current
  parameters inline.
- The fit badge is computed precisely against the **selected model**, not coarsely estimated per
  family.

## Why the step is named "Engine"

The user-facing semantics are "who runs this shot", not "which providers are hooked up". Calling it
provider would blur three things (who runs it / how it is installed / whether it is connected) into one
tangle; calling it engine is consistent with the "family first, then engine" order, and also lines up
with the three tabs on the settings page.