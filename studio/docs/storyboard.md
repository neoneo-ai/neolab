> **中文**（本文，主档）· **English**: [storyboard.en.md](storyboard.en.md)

# 故事板节点（画布上的导演台）

> 二级文档：`studio/README.md` 的「模块与能力」表只留一行摘要，细节落这一份。
> 画布本体见 [canvas.md](canvas.md)；LLM 链见 [llm.md](llm.md)。
> E1 连续性规格见 [engine/docs/director-continuity-spike.md](../../engine/docs/director-continuity-spike.md)。

故事板是画布上的一张节点（`type: "storyboard"`，360×480）：把一段想法或剧本拆成镜头行，
再逐行出分镜图、逐行成片，并把连续性（首帧 / 尾帧 / 续接）逐段落账。

## 链路

```
文本节点（想法 / 剧本）
  → [故事板] 拆镜头（storyboard_shots 任务档）
  → 镜头行（景别 / 运镜 / 时长 / 续接）
  → 行级 [分镜图] / [片]
  → 坞（批量）
  → 配方桥（行 → 段）
```

- **拆镜头**走 `storyboard_shots` 任务档。坏形状显式 `llm_storyboard_invalid`，**不回落散文**——
  拿不到结构化镜头行就明说，不硬凑一段话当结果。
- **镜头行**带景别 / 运镜 / 时长 / 续接四栏。
- **行级出图 / 出片**：帧网格 `17n+5`；`first_frame` / 续接记录 / 尾帧链锚点兜底——
  下一镜接着上一镜的尾帧，连续性不靠人记。

## 坞（批量）

全部图 / 全部片 / 只补失败 / 存为配方 / 载入配方，每一档都带明账（成了几条、败了几条、败在哪）。

## 行菜单

插入 / 移动 / 时长 / 模式钉 / 续接 / 创建生图节点 / 删除。

## 配方桥

`POST /studio/recipes/from-storyboard`：行 → 段，首帧与行参考进 `assets/`。
配套第 54 枚工具 `studio_recipes_load`。

## Agent 腿

随包 task 类技能 `storyboard_craft`——agent 走同一套拆镜头与成片链路，不另写一份。