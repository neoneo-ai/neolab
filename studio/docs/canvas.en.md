# Canvas page

> **English** (this document) · **中文**: [canvas.md](canvas.md)

> **Mirror convention**: this file is the English mirror of [`canvas.md`](canvas.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

> Secondary document: the "Modules and capabilities" table in `studio/README.md` keeps only a
> one-line summary; the details live here.
> See [storyboard.md](storyboard.md) for the storyboard on the canvas; see
> [extensions.md](extensions.md) for extension node registration.

## Four-layer structure

Pure frontend; it can lay out and save without the host:

| Layer | What it governs |
| --- | --- |
| Node layer | Card face rendering (`views/canvas/nodes.ts`); the type table is `NODE_TYPES` in `lib/canvas-store.ts` |
| Connection layer | SVG paths; connections whose endpoints are invalid are not drawn |
| Generation layer | Run legs on nodes (image / video / storyboard) |
| Gesture layer | Pan / zoom / marquee select / double-click to add a node (`views/canvas/interactions.ts`) |

Undo stack `HISTORY_MAX = 60`; exceeding the limits, `MAX_NODES = 400` / `MAX_CONNECTIONS = 800`,
goes on screen rather than being silently truncated.

## Offline usable

Lay out, save, and reopen offline (**bit-for-bit restoration**). Connections have each node receive
its own stream. A canvas carrying a `recipe` does not crash.

## Where the data lands

Canvas projects go through the host's `/studio/canvas/*`, landing in `<data root>/canvas/<id>.json` +
`index.json` (the index is a deletable cache — deleting it just rebuilds from the files). When
normalizing a whole project, missing fields fall back to defaults and unknown keys are ignored
project-wide; the backend does not recognize all of the frontend's faces, so **the type is stored
verbatim** — blocking at this layer means that on reopening the canvas, generation nodes turn into
prompt nodes.

## Seams with the asset library and results board

- **Drag-asset drop target**: dragging an asset onto the canvas drops an image node.
- **"Place on canvas" from the results board**: a generation result goes into the current canvas in
  one click.
- Asset coordinates are stored as **media ids** (`input/xxx.png` / `output/xxx.png`), and previews go
  through `engine.assetUrl`. Older canvas files stored absolute paths — naively concatenating them is
  guaranteed to produce a 404 broken image, so when normalization is impossible it is given an empty
  string, letting the card face fall back to a placeholder instead of throwing a broken image at the
  browser.

## Node types

| type | Card face | Notes |
| --- | --- | --- |
| `text` | Prompt | Body is editable on double-click |
| `image` | Image | A single image; unreadable ones fall back to a placeholder |
| `gen` | Image generation | One line for the family + one line for size / duration / parameters / run |
| `edit` | Image edit | Same as above, going through the edit leg |
| `video_in` / `audio_in` | Asset input | Consumes assets |
| `video` | Video | Final-film drop target (not in the menu) |
| `storyboard` | Storyboard | See [storyboard.md](storyboard.md) |
| `recipe` | Carriage | Recipe |
| `enhance` / `reverse` | LLM chain | Text enhancement / reverse inference from image |

Unrecognized types all fall back to the text face: the content stays visible and the type is written
back without loss. A type registered through an extension goes through the overlay layer (same shape
as the built-ins, plus the `render` / `run` function slots).