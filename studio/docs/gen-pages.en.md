# Generation pages: image / video / edit

> **English** (this document) · **中文**: [gen-pages.md](gen-pages.md)

> **Mirror convention**: this file is the English mirror of [`gen-pages.md`](gen-pages.md) (Chinese,
> the source of truth). When the Chinese document changes, update this mirror in the same commit.

> Secondary document: the "Modules and capabilities" table in `studio/README.md` keeps only a
> one-line summary; the details live here.
> See [canvas.md](canvas.md) for the same capabilities on the canvas; see
> [models-library.md](models-library.md) for model families and identification conventions.

The three pages share one chat-box style input card (`composer.ts` + the `.ns-gen-*` styles): a
full-page stage plus an input card pinned to the bottom of the page, with the stage filling the whole
page and scrolling internally. The only difference is "what this shot emits".

## Image page

- Full text-to-image pipeline.
- Prompt entry point (the prompt library sends into the image-generation handoff slot, TTL 120s, not
  through the URL).
- Lightbox for viewing large images in the results area.
- **Remembers the most recently used family and parameters** — the next time you enter, it is the
  same set as last time.
- The "My presets" chip pins back: use only; saving / deleting happens on the preset guide page.

## Video page

- Dual-stream video.
- **Frame grid `17n+5`** — the duration options give seconds, and the frame count is computed from the
  family grid (5 / 8 / 10 / 12 / 15 second options).
- **First/last frame anchors + continuation record**: accounted for per segment, and the next segment
  continues from the previous segment's last frame.
- Remembers the most recently used family and parameters; the "My presets" chip pins back (use only;
  the guide goes only as far as a trial load).

## Edit page

Nine image-generation shots, each one an independent leg:

| Shot | What it uses |
| --- | --- |
| Multi-image edit | Multiple reference images |
| Camera angle | The camera angle is a **row block above** the input card (`.neo-gallery-edit-angle`: sphere + turn / pitch / lens, three sliders), not a chip overlay — the camera-angle option collapses the prompt box along with it, and the sentence is written on the fly from the sphere's current option |
| Fusion | Fusion of multiple images |
| Partial repaint | With mask |
| Pose | Control image (output of the 3D pose extension) |
| Remove | **The mask serves as a second reference image** — no dependency on the SAM3 segmentation service (this is a deliberate omission, not a pending integration) |
| Expand | Outward expansion |
| Swap head / swap body | Reference substitution |

- **Three LoRA shots pinned to a family** (`loraFamilyFor`): LoRAs are bound to a family and are not
  forced across families.
- When the capability bits are insufficient, an explicit `capability_unsupported`, with the
  **raw code on screen**, no whitewashing.

## The action row of the input card (narrow screens)

Once the chips fold into two or three rows on narrow screens, the `.ns-gen-bar` row gets taller;
`align-items:center` would pin the main action to the middle of the chip stack — out of thumb reach
and unrecognizable. So on narrow screens the action row **takes a row of its own, right-aligned**:
chips in one row, the action in its own row. The top bar folds into two rows the same way, and the tab
strip takes the full width (see the narrow-screen and touch tiers in `styles.css`; the criteria are in
`web/tests/js/ui.test.mjs`).