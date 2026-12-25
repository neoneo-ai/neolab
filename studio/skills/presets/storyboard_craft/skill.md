---
name: storyboard_craft
cn_name: 故事板成片流程
tags: [故事板, 分镜, 成片, storyboard, 配方]
description: 故事板成片流程剧本：拆镜头 → 落画布 → 预检 → 批量分镜图 → 逐行成片 → 写回画布 → 存配方桥
category: task
---

# 故事板成片流程（画布故事板节点的全自动腿）

**适用**：目标涉及把想法 / 剧本 / 梗概拆成镜头表、逐行出分镜图与成片、或把镜头表存成配方。
两腿一契约：UI 腿是画布故事板节点的按钮（gen.ts 行级运行），本剧本是 agent 腿 ——
同一份 `metadata.shots` 契约与同一套解析校验规则（host 与 web 两份解析器 parity）。
工具只载硬契约（写闸 / 形状门 / 错误码），本剧本管过程知识。

## 一、自检（只读，规划相 / 常规相都能跑）

按序调用、缺件明账：

1. `studio_caps` —— 引擎状态与能力位（视频家族 / `keyframe_anchors` / LLM 密钥三枚决定这条链走不走得通）；
2. `studio_models_list`（lite）—— 本机有哪些家族 / 权重；
3. `studio_models_gaps` —— 缺件明账（缺的权重点名）；
4. `studio_canvas_list` —— 已有画布挑一张，或明说开新工程。

## 二、拆镜头

`studio_storyboard_shots`（prompt = 想法 / 剧本 / 梗概）→ `{shots, raw, model, usage}`。

- 行契约：`plot` / `size`（特写｜近景｜中景｜全景｜远景，认不出落空）/ `camera` / `duration_sec`（1-3600）；
  超 32 行截断、缺 plot 的行跳过；
- 坏形状显式 `llm_storyboard_invalid` + 原文上屏，**不静默回落散文**：把 raw 报给用户，
  不自行重试（重试是用户的决定）；
- token 消耗进回参明账（`usage`），顺手报一句。

## 三、落画布

`studio_canvas_get`（已有画布；不给 id 即新落一份）→ 镜头表进画布 → `studio_canvas_save`。

节点形状（`nodes[]` 里的一枚，`cleanNode` 逐字透传 `type` 与 `metadata`）：

```json
{
  "id": "sb1",
  "type": "storyboard",
  "position": { "x": 0, "y": 0 },
  "width": 360, "height": 480,
  "metadata": {
    "title": "故事板",
    "shots": [
      { "plot": "站台上，女孩回头。", "size": "中景", "camera": "缓推", "duration_sec": 5 }
    ],
    "shotsRaw": "<拆镜头那一发的原文，取证用>"
  }
}
```

- `shots[]` 每行 = `plot`（必填，空行的跳）/ `size`（特写｜近景｜中景｜全景｜远景，认不出落空）/
  `camera` / `duration_sec`（1-3600）/ `cont`（接上一行）；行跑出来的 `frame` / `video` /
  `tailFrame` / `contRecord` 是运行侧写的，拆镜头那一发不用填；
- 行提示词 = `景别 · 运镜。plot`（缺哪格落哪格），出图出片都吃这一份；
- 写闸 `agent_writes` 关着 → 显式拒 `agent_writes_disabled`：告诉用户去设置页开，不绕不重试；
- 撤销栈口径是前端口径（画布侧每改一格压一份），agent 侧整份保存一份账就够。

## 四、预检（烧显存前）

逐行 `studio_gen_preview`（行提示词 = 景别 · 运镜。plot）：判帧网格 / 能力位 / 素材面。
帧数 = 17n+5（n = ceil((duration_sec·fps − 5)/17)，fps 缺省 24）；越窗 → `frames_invalid`
原码回对话，不粉饰成「生成失败」。

## 五、分镜图（批量）

`studio_gen_image_batch`（prompts[] = 各行提示词，每发 ≤8，32 行 = 4 发）→ 作业回喂 →
`metadata.shots[i].frame` 写 `output/<名>` → `studio_canvas_save`。

## 六、成片（逐行）

`studio_gen_video_batch` 的 first_frame 是**批共享**——行首帧各不相同时拆逐行
`studio_gen_video`（detach 逐发到终态再回喂）：first_frame = 行 frame 的磁盘路径、
frames = 帧网格；续接行真链优先 —— 上一行的记录 id 进 `continue_from`（引擎账
`metrics.continuation_record.id`），记录缺失 / 被逐出时上一行的尾帧当 `first_frame`
锚点（host 抽帧），两样都没有显式拒不静默回落。
无锚点的 t2v 行可共一批。写回 `metadata.shots[i].video` → `studio_canvas_save`。

## 七、配方桥（可选收尾）

`studio_recipes_save`：segments[] 逐行一段（prompt = 景别 · 运镜。plot、duration_sec、
mode、first_frame）—— 存完 `studio_recipes_load` 读回导演 spec（配方 assets/ 复制进
input/，交回引擎可用的相对名）。

## 八、纪律

- 错误码显式原样回喂（`llm_storyboard_invalid` / `frames_invalid` / `agent_writes_disabled` /
  `recipes_*`），不吞不改写；
- 不为「跑得通」静默改用户没批准的参数（时长 / 模式 / 尺寸都是行上的账）；
- 读类工具（storyboard_shots / recipes_load / canvas_get / canvas_list / caps / models_*）
  不进审计；写侧全走 canvas_save / recipes_save（`agent_writes` 总闸 + 审计 jsonl）；
- 本剧本只能引导、不能执法 —— 硬契约全在工具里，与本文不符时以工具的显式拒为准。