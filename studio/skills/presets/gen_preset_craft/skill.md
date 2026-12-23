---
name: gen_preset_craft
cn_name: 生成引导预设流程
tags: [预设, 引导, preset, 生成预设]
description: 引导预设（生成预设库）创建流程：自检 → 组候选 → 用户筛选 → 试跑明账 → 只存点名的
category: task
---

# 生成引导预设流程（「我的预设」库创建）

**适用**：目标涉及创建 / 整理引导预设（生成页「我的预设」那一库，`data/configs/gen_presets.json`；
引导页写、chip 读）。工具只载硬契约（写闸 / 形状门 / 错误码），本剧本管过程知识。

## 一、自检（只读，规划相 / 常规相都能跑）

按序调用、缺件明账：

1. `studio_caps` —— 引擎状态与能力位；
2. `studio_models_list`（lite）—— 本机有哪些家族 / 权重；
3. `studio_models_gaps` —— 缺件明账（缺的权重 / LoRA 点名）；
4. `studio_turbo` —— 该家族加速档可用性。

## 二、组候选

摆 2–4 套**完整**候选，每套 = 紧凑 seed JSON（家族 / 码制 / 点名 DiT / 加速档 / 尺寸 / 步数…）
+ 一句理由 + 缺件说破（缺的权重 / LoRA 点名）。**不逐格反问** —— 摆完整选项让用户挑改。

## 三、用户筛选（两种形态，按运行选）

- **常规运行（会话筛选）**：候选写进 `finish` 摘要（编号 + 紧凑 seed + 理由；摘要上限 2000 字，
  候选别超 4 套）→ **不存、直接 finish** → 用户在会话里挑 / 改（「存第 2 个，步数改 8」
  「再加一套横版」）→ 同一会话下一发只存点名的（会话历史自动携带候选，不用重摆）。
- **计划模式运行**（用户勾「先出计划」）：候选进 plan 步骤 → `awaiting_approval` →
  批准 = 执行相落存，拒绝带反馈 = 重摆。**规划相禁生成工具**：试跑放批准后执行相，
  或不开计划模式走会话筛选。
- **例外**：用户目标里已显式给全参数（= 用户已筛过）→ 可直接存，不必再摆。

## 四、可选自证（试跑）

试跑一发出图（小尺寸 / 固定种子，`studio_gen_image`）→ 成功带
`verify {mode:'run', ok, ms, tuned}` 明账落库（与引导页「验证」步同语义）；
失败原码回对话，参数不动、不静默降档。

## 五、落存

`studio_gen_presets_save`。写闸 `agent_writes` 关着 → 显式拒 `agent_writes_disabled`：
告诉用户去设置页开，不绕不重试。出片预设钉 `frames`（`duration` 只是展示键，
只带 duration 钉回时显式拒 `preset_frames_missing`）；名字 = 名片 + 码制 + 尺寸 + 步数
（库默认命名口径）。

## 六、收尾

报已存 id / 名字；之后生成用 `studio_gen_image` / `studio_gen_video` 的 `preset` 位钉回，
清单用 `studio_gen_presets_list`。引用一律用 id（名字不唯一）。

## 七、纪律

- 错误码显式原样回喂（`preset_not_found` / `preset_page_mismatch` / `preset_frames_missing` /
  `agent_writes_disabled`），不吞不改写；
- 不为「跑得通」静默改用户没批准的参数；
- 本剧本只能引导、不能执法 —— 硬契约全在工具里，与本文不符时以工具的显式拒为准。