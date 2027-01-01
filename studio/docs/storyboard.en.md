# Storyboard node (the director's desk on the canvas)

> **English** (this document) · **中文**: [storyboard.md](storyboard.md)

> **Mirror convention**: this file is the English mirror of [`storyboard.md`](storyboard.md) (Chinese,
> the source of truth). When the Chinese document changes, update this mirror in the same commit.

> Secondary document: the "Modules and capabilities" table in `studio/README.md` keeps only a
> one-line summary; the details live here.
> See [canvas.md](canvas.md) for the canvas itself; see [llm.md](llm.md) for the LLM chain.
> See [engine/docs/director-continuity-spike.md](../../engine/docs/director-continuity-spike.md) for
> the E1 continuity spec.

A storyboard is a node on the canvas (`type: "storyboard"`, 360×480): it splits an idea or a script
into shot rows, then produces a storyboard frame per row and a finished clip per row, and accounts for
continuity (first frame / last frame / continuation) segment by segment.

## Pipeline

```
文本节点（想法 / 剧本）
  → [故事板] 拆镜头（storyboard_shots 任务档）
  → 镜头行（景别 / 运镜 / 时长 / 续接）
  → 行级 [分镜图] / [片]
  → 坞（批量）
  → 配方桥（行 → 段）
```

- **Shot splitting** goes through the `storyboard_shots` task profile. A bad shape is an explicit
  `llm_storyboard_invalid`, with **no fallback to prose** — when structured shot rows cannot be
  obtained it says so plainly rather than forcing a paragraph to pass as the result.
- **Shot rows** carry four fields: shot size / camera movement / duration / continuation.
- **Per-row image / video generation**: frame grid `17n+5`; `first_frame` / continuation record /
  last-frame chain anchors as fallbacks — the next shot continues from the previous shot's last frame,
  and continuity does not rely on human memory.

## Dock (batch)

All images / all clips / retry only the failures / save as recipe / load recipe — every option comes
with an explicit ledger (how many succeeded, how many failed, and where they failed).

## Row menu

Insert / move / duration / mode pin / continuation / create image-generation node / delete.

## Recipe bridge

`POST /studio/recipes/from-storyboard`: rows → segments, with first frames and row references going
into `assets/`. Paired with the 54th tool, `studio_recipes_load`.

## Agent leg

The bundled task-type skill `storyboard_craft` — the agent runs the same shot-splitting and
final-clip pipeline rather than a separately written one.