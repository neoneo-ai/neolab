# Home cards: custom-card configuration and parameter presets

> **English** (this document) · **中文**: [home-cards.md](home-cards.md)

> **Mirror convention**: this file is the English mirror of [`home-cards.md`](home-cards.md) (Chinese, the
> source of truth). When the Chinese document changes, update this mirror in the same commit.

The home card stack has two sources: **registry-derived** (direct cards to this page + edit-section mode cards, `web/src/lib/registry.ts`)
and **custom cards in the layout** (configured by the user in "Add card", stored in `custom` in `data/configs/home_layout.json`).

A custom card is **a configuration, not an app**: no `apps/` directory, no manifest, no runtime registry,
no generic app page; the backend has only the `/studio/home/layout` write endpoint. The reference implementation follows the same rule
(`ComfyUI-Neo-Studio/studio/home_layout.py`: the card table lives in the layout, targets are one whitelist, one route each for read and write).

## Card shape

```json
{
  "id": "custom_1",
  "section": "create",
  "title": "Flux2 32B Krea",
  "sub": "fp8 · 30 steps · 1024×1024 · 1 LoRA",
  "icon": "image",
  "target": "preset",
  "value": "image",
  "preset": {
    "page": "image",
    "seed": {
      "family": "flux2-32b-krea-k2",
      "quant": "fp8",
      "steps": 30,
      "loras": [{ "path": "kaia-lora.safetensors", "strength": 1.0 }]
    },
    "prompt": "cinematic portrait…"
  }
}
```

`target` accepts these landing points (read gate `HOME_TARGETS` / backend `CUSTOM_TARGETS`):

| target | value (`value`) | Where it opens | Still produced by the UI |
| --- | --- | --- | --- |
| `page` | page id | `#/<page>` | Direct cards from the old layout |
| `url` | empty (the address is in `url`) | Opened by browser / system | Produced |
| `preset` | landing page (`image` / `video`) | `#/<page>?preset=<card id>` | Produced |
| `edit` | edit-mode id | `#/edit?mode=<id>` (plus `&preset=<card id>` when a DiT is pinned) | Produced |
| `recipe` / `skill` | recipe / skill name | Unrecognized landing → falls back to home with an explanation | Not produced (those two on the source side have no landing here) |
| `app` | legacy app id | If the value resolves to a page name, land there; otherwise fall back to home with an explanation | Not produced (the legacy A-tier app list has been torn down) |

**Legacy landing points stay in the read gate**: deleting a target from the whitelist means the user's arranged cards are silently wiped on the next save.
The UI no longer produces `app` / `recipe` / `skill`-style targets; reading them back stores them as-is, and opening one states plainly where it lands —
"clicked, nothing happened" and "the card vanished" both count as pitfalls.

## Parameter presets (`target: "preset"`)

- `preset.page` only accepts `image` / `video`: a preset must land on a parameter panel that can consume it (`composer.genParamChips`); nowhere else has that panel;
- `preset.seed` key names mirror the frontend `GenParamSeed` verbatim (`web/src/lib/gen-params.ts`): one extra key means stuffing a key the kernel does not recognize into the request body;
- **empty presets are not accepted**: a card that "just opens the generate page" does not deserve a home slot; the image page's factory settings already look like that;
- **out-of-range is explicitly rejected, not clamped**: a preset is what the user pinned; silently changing numbers means generating with a parameter they never chose;
- LoRA count ≤ 8, strengths clamped into 0~2, empty `path` dropped; role weights ≤ 8 slots; prompt truncated to 2000 characters (newlines kept).

The backend gate is the preset shape gate in `host/src/core/home_layout.ts` (the `genSeed()` group; the old reference was `_preset()` / `_gen_seed()` in `app/neostudio/home_layout.py`);
the frontend read and write gates are `cleanPreset()` in `web/src/lib/home-layout.ts` (same shape and caps; numeric ranges are judged only by the backend).
**When a preset cannot be taken, the card stays and the preset is dropped**, the issue written to the log (`logger.warning`), and the home page does not lose a slot over one bad preset.
Presets only consume the `preset` / `edit` landing points — no slot is left on external-link cards for parameters nobody eats.

## Edit-mode cards pin a DiT (`target: "edit"` + `preset`)

A row of "open cutting room / inpaint / outpaint" cards, whose faces are distinguished entirely by "which family this batch uses". Edit cards consume the same
`preset` shape (the backend `_custom_cards` runs `preset` / `edit` through the same `_preset()`, no second gate), but the UI only offers
**the DiT slot**: the edit page's model panel can consume a family; steps / size / LoRA slots have no corresponding controls on this page, so the card does not produce them.

- Card face: the main title keeps that station's name; the subtitle states the pinned family (`Z-Image Turbo`, rule `presetCardSub`);
  **if nothing is pinned, nothing is invented** — the subtitle keeps the mode's own line ("Paint the region to repaint; the mask acts as a second reference image");
- Landing: `#/edit?mode=<id>&preset=<card id>` (`cardLanding`); the parameters themselves are read live from the layout, not put in the URL;
- The edit page (`views/edit.ts`) switches the family only upon reading this batch, and passes two gates: this family must be among the ones this machine can consume
  (`presetSeedFits`); when the three LoRA pins point to another family, do not force it (forcing it gets the explicit kernel rejection `lora_family_*`),
  and the page says "yielding to it" explicitly; if the card was deleted or the backend did not take this batch → unreadable, the family stays as currently picked on the page;
- `value: "clip"` (cutting room) in old layouts = this machine's multi-image edit: `editModeId()` recognizes this well-documented
  rename, and both the landing and the card face fall to `normal` — an arranged old card should not point forever at a nonexistent mode; other old values fall
  to "this batch is not in the edit-mode table" as-is, without guessing.

## The card face's two lines state exactly what is pinned

Preset cards share the same icon and the same landing page; configure several and they look identical. The card face finishes telling the story, using both slots:
**main title = the pinned family** (`Flux2 32B Krea`), **subtitle = the pinned batch's parameters**
(**DiT model filename · DiT tier · steps · duration · size · LoRA count**) — no extra label line: saying the same thing twice on the card face shows two numbers.
**Whatever is pinned must be stated**: pin a LoRA, pin a DiT model — the card face only counts if it can recognize them; a modification that cannot be written on the card face is as good as not shown.

- All rules live in `home-layout.ts` (pure logic, acceptance `tests/js/m8-home.test.mjs`): `presetFamilyName(seed, displayOf)`
  produces the main title; `presetCardTags(seed, displayOf, withFamily)` / `presetCardSub()` produce the subtitle.
  **Only lay out keys actually present in `seed`** — factory settings invent no numbers (if duration was not stored, no "5 seconds" may appear);
- The main title falls to "Image preset / Video preset" only when no family is pinned (a human-typed title always stays in front; the shape gate does not override it);
  when the family is on the main title, the subtitle does not repeat it (`withFamily = false`); if the title was human-written, the family goes back to the subtitle slot;
- When the subtitle does not fit, drop by least-recognizable first (`TAG_DROP_ORDER`): **DiT model filename → size → duration → DiT tier → steps →
  LoRA count → family** (the longest name goes first; family and LoRA are kept to the end — those two are what tell two preset cards apart);
  compress within `PRESET_SUB_MAX` (**80 characters**, same value as the backend `_MAX_SUB`: 60 characters cannot fit a model name, and what is pinned would not fit on the card face)
  so the persisted line is not tail-trimmed;
- The DiT model slot only takes the last filename segment of the path with the **extension stripped** (`models/dits/RedCraft2-…-Int8-Convrot.safetensors`
  → `RedCraft2-…-Int8-Convrot`, `modelBaseName()`); `.ns-home-card-sub` takes two lines (`-webkit-line-clamp: 2`),
  and the part that does not fit on one line goes into the hover line;
- The family slot shows the calling card (`manifest.families[].display`, "Flux2 32B Krea"), not the kernel signature
  (`flux2-32b-krea-k2` is what lands in the request body; the card face must not change it); the engine writes the anatomy after the name
  (`Krea2 Turbo (in-house DiT + 4B 12-tap TE + q1 VAE)`); the UI uniformly **strips the parenthesized content**
  (`familyShortName` in `gen-params.ts`: the whole anatomy string is dropped; a parenthesized word loses the parentheses and keeps the word,
  `Z-Image (Turbo)` → `Z-Image Turbo`) — consolidated at the two places in `engine.ts` that read manifest and caps,
  so dropdowns, card faces, the model library, and the settings page all get the same short face thereafter; the calling-card table lives in `home-preset.ts`
  (`setFamilyNames` / `familyDisplay` / `loadFamilyNames`); when unreadable it falls to the id, and that card-face slot must not be empty;
- The hover line on the card is `presetCardDetail()`: no character limit, **the DiT model is named to the file (with extension)**, the other pinned role weights
  are all named too (`t2v name.safetensors`), LoRA named to the file (the path only takes the last segment) —
  the size / duration / DiT tier dropped from the subtitle for the sake of one line are all visible there;
- The summary (`seedSummary` in `gen-params.ts`) does not go on the card face; it only serves the popup line "Chosen: …" and beside the save gate.

Only two DOM places lay out this face, sharing one thing: the home card and the hover quick entry (`cardFace` in `views/home.ts` —
preset cards and edit cards with a pinned DiT are both derived here) + the preview card in "Add / edit card" (when parameters change, the main title and
subtitle re-lay out on the spot). The machine-written lines in old layouts ("Image preset / Video preset", "Open with this parameter set pinned", recognized by `isAutoCardLabel()`)
and **that parameter label line written under the old rule** (`int8 · 8 steps · 1024×1024`, every segment a label, at least two segments, both Chinese and English styles accepted,
recognized by `isAutoCardSub()`) are displayed under the current rule in the UI (the pinned DiT model name thus gets written on top),
**the text stored in the layout is untouched** (a human editing that card is what persists); human-typed text stays verbatim, not a single character changed.

## Open to generate: one id, no parameter copying

Home card click → `cardLanding()` gives `#/<page>?preset=<card id>` → the generate page runs `readPreset(api, id, page)`
(`web/src/lib/home-preset.ts`, reads the layout live, one cached batch, invalidated by the `neo:home-layout` persistence broadcast) →
`genParamChips({ seed })` lays family / role weights / LoRA / size / steps / seed into the shared capsule row →
`applyGenPreset()` fills the DiT tier and prefills the prompt.

The deep link carries only the card id: a parameter batch never enters the URL, and no parameter can expire in the URL.

**Factory seed = "not fixed", rolled at the moment of send** (`gen-params.ts:rollSeed`, 2026-12-04): a seed of 0 in the capsule
means "not fixed"; `composer.payload()` / `edit-modes.buildEditPayload()` roll a real seed in 1..2³¹ before sending the request,
and the shell's text follows with "Random (not fixed)"; a human-pinned number (> 0) is sent as-is, and the reproduction path is untouched.
Why 0 cannot be sent straight from the shell: the artifact name carries the seed (engine `api.py:108`'s `{prefix}_{family}_{w}x{h}_{seed}.png`);
sending factory 0 straight means every batch writes the same file name — generate two and only the last remains on disk, and two queue cards open the same image.

**The capability gate is not here**: whether a card can actually run (whether that family is on disk) is stated at the moment the generate page lands it
(`caps.py` is the only offline gate); when the page cannot lay out this batch it says plainly "parameters as factory settings".
The card is the user's configuration; neither the UI nor the backend has the standing to take it away on their behalf.

## How to configure in the UI

Home "Edit" → "Add card" at the end of a section → choose "Parameter preset" as the jump type:

1. Which page to open (image / video) — switching pages re-lays out the parameter panel (if the family is not among those this page can consume, it falls to the first one);
   the card face main title follows this choice on the spot: whichever family is pinned writes that family (calling card); with no family pinned it falls to
   **Image preset / Video preset** (a human-typed title is not overridden);
2. Pick parameters: what is laid out is the same shared capsule row as the generate page (family + per-role weights + LoRA, size, duration, steps / CFG / seed / DiT tier…),
   with a live one-line parameter summary ("Chosen: …"), and the card preview's main title and subtitle re-lay out on the spot (only the lines no human has edited follow the landing);
   the parameter panel **lays out as soon as the manifest arrives** (family / size / parameter slots do not consume the model listing), and LoRA and role candidates
   are handed to the panel as "the in-flight batch" (`modelRows` in `composer.modelPanel` accepts arrays and Promises alike, re-laying out when rows arrive):
   the listing is scanned (seconds on a first real-machine scan, longer for a cold signature cache); the old rule waited for it before laying out the panel = staring at
   "Reading model families and LoRA listing…" and waiting idle (changed 2026-12-03; rules see [architecture.md](architecture.md) "Model library listing read path");
   each time the family dropdown is opened, candidates are re-laid out against the current value;
3. Prefill the prompt (**optional, collapsed by default**): this slot is opened by a title line — the card's intent is pinning parameters; typed text lights up on the title;
   the field itself always stays mounted; when collapsed, the save read still reads that slot (`currentPreset()`); collapsing must not swallow typed text;
4. Save = only the one card in the draft changes; persistence is consolidated at the "Done" button on the right end of the detail column (one POST `/studio/home/layout`).

Choosing "Edit mode" as the jump type gives a different set of fields: pick that mode (candidates come from the table in `lib/edit-modes.ts`, ones already arranged on home are
de-duplicated from the dropdown) + "Pin a DiT" (optional; candidates = the families the image page can consume from the manifest; if the engine is not up, it says plainly it cannot read them).
Pinning lands into the same `preset` shape (`{page: "image", seed: {family}}`), and the card-face subtitle and deep link follow (see the previous section).

## The persistence gate: a vanished card must be spoken about

"Clicked Done and the card is gone" is the hardest class of pit — the two gates each own one end, neither may be silent:

- The frontend save gate (`cardFormIssue`) says so beside the button: a preset with no family / weights / LoRA picked is not accepted (an empty preset is a card that pins nothing),
  same for a missing title, an invalid external link, or an edit mode with no landing;
- The backend gate is `_custom_cards` in `home_layout.py` (`CUSTOM_TARGETS` whitelist + non-empty title + id shape gate).
  **When the backend process is older than the code, new targets are not recognized**: the card is taken away and its slot in `order` is left as a residual slot
  (the frontend recomputes order from `custom` on read-back; the residual slot produces no card, harmless). This is no longer silent —
  `saveHomeLayout` compares the custom cards handed out against the ones handed back, names them one by one to the host, and says beside "Done"
  "The backend did not take these cards: … (the backend layout gate does not recognize this jump)".
- Changing host `host/src/**/*.ts` requires a **service restart** to take effect: neither the dev entry (tsx) nor the build output (dist) hot-reloads; the whitelist in the old process is the old one.

Acceptance: `host/tests/home_layout.test.ts` (backend gate: preset takes, out-of-range explicitly rejected; old reference `app/tests/test_home_layout.py`) and
`web/tests/js/m8-home.test.mjs` (shape gate, the card face's two lines, landing named).

Custom cards carry a pencil: editing opens the same form and modifies that card in the layout (the id does not move; its slot in `order` is kept).
Delete is a real delete (the card body, `hidden` leftovers, and every slot in `order` are cleared together). The one on built-in cards is "Remove from home" —
the card body stays in the registry derivation, and adding it back lands it in its original slot.
**These two controls are handed out by home itself**: `homeCard()` in `views/home.ts` hands the built card in edit mode to
`homeEditor.decorateCard(node, { card })` (not laid out in browse mode; clicking the card face jumps the page). The controls are handed out at this one place only —
not handing them here means "home cards cannot be deleted or edited"; the acceptance is pinned in the source guard in `m8-home.test.mjs`.

## Scale and landing points

- Custom cards ≤ 20 (`MAX_CUSTOM`), sections ≤ 20, slots ≤ 60; frontend and backend same values; the UI states the ceiling clearly up front;
- Custom cards can be moved across sections (a built-in card's section is fixed by the registry);
- `hidden` only holds registry-derived built-in cards — the UI has no entry to "hide a custom card"; custom cards hidden in old layouts still show.
- **The section table is the registry `SECTIONS`**: order = home top to bottom (**Create → Edit → Resources**). The text on screen is
  `label`; what the layout stores is `id` — renaming "Assets" to "Resources" only moves the label; old layouts' `order/hidden` still read,
  locked just like `id`/`cardId` (`sections: []` = use the registry default order; no need to clear the layout file);
- Pages with `section` and `ready` each produce one direct card (`homeCards()`, no second card table): **Model library** produces a "Model library" card in the Resources section
  (icon `cube`, subtitle `Weight and LoRA disk: family · roles · engine signatures`),
  and the top-bar tab row does not carry the four resource pages (Assets / Prompts / Skills / Models) — the entry is these direct cards;
  the card face has room, so the name is stated in full (user decision 2026-12-23).

Acceptance: `host/tests/home_layout.test.ts` (backend shape gate and persistence), `web/tests/js/m8-home.test.mjs`
(read gate / write gate / landing / shape gate / preset read side / edit-card round trip / section order and model-library card / source guard for "panel opens first, listing fills in later"),
`web/tests/js/m18-model-cache.test.mjs` (listing cache and warm-up: entering edit mode and opening the popup both warm up; no second cache is written).