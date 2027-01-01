> **中文**（本文，主档）· **English**: [features.en.md](features.en.md)

# 能力开通状态面（`GET /studio/features`）

Agent-Reach 渠道 tier 模型的 studio 化：一张只读聚合面，把「哪些功能开了、好不好、
坏了坏在哪」摆成一行一形态。**与设置页 `caps` 档（本机能力 = 机器能力位）是两个维度** ——
本面管**功能开通与好坏**，caps 档管机器能力位。

## 行形状

```
{id, kind, tier, label, state, detail, action}
```

- **tier**：
  - `default` —— neolab 引擎（缺省家）；
  - `optional` —— tela、comfyui、LLM 链；
  - `experimental` —— 扩展（进程内执行，信任观见 `docs/extensions.md`）。
- **state**（各腿各吃一份现成判据，不新造）：
  - provider 腿 → 健康漂移账 `probeAllLegs`（`core/providers/health.ts`，五枚状态
    `ok` / `missing` / `broken` / `not_started` / `unknown`）；
  - LLM 腿 → `llm.isReady`（密钥只进不出，读侧只掩码）；
  - 扩展 → `/studio/ext/list` 错误账**原样透出**（不粉饰）；
  - 模型库 → `model_families.listing`（认出 / 未分类计数，**按需加载不轮询**）——
    计数与 `/studio/models` 同源（同一份 `listingCached`）；
  - 模型家族 → 缺口扫描（`scanGaps`，与 `studio_models_gaps` 同一份）。
- **action**（开通可动作，2027-01-01 定夺），两形：
  - `{kind: 'fetch_family', family}` —— 模型家族行有缺件时摆「补缺」钮，点击走现有 hub
    路由 `POST /studio/models/hub/start_batch`（与向导一键补缺、`studio_model_fetch` 同一条路；
    用户显式动作，不经 agent 写闸，与既有 UI 取件同纪律）。家族 → 缺件 id 解析单份共用
    （`core/model_hub.ts` 的 `resolveFamilyGapIds`，三处吃同一份，不抄第二份）。
  - `{kind: 'jump', href}` —— 其余行跳现有档深链：`#/settings?tab=providers`（tela /
    comfyui，开通本质是配置路径）、`#/settings?tab=llm`（LLM）、`#/settings?tab=agent`
    （扩展）、`#/settings?tab=caps`（neolab）、`#/models`（模型库）。provider 的起停管理腿
    已在设置 / 监控摆着，本面不另造控制。

## 落点

- `host/src/core/features.ts` —— 只读聚合 `buildFeatureRows(svc)`（唯一实现）。
- `host/src/plugins/info.ts` —— `GET /studio/features` 挂 `/studio/*` 鉴权组。
- `web/src/views/monitor.ts` + `web/src/lib/monitor-view.ts` —— 监控页「能力状态」块：
  tier 徽标 + 状态 + detail（坏行原样上屏）；家族缺件行摆「补缺」钮（入队即明账，
  走 hub 现有轮询）；其余行 jump 深链。30s 一拍取数（与宿主健康巡检同节拍）+ 挂载即取。

## 口径

- **单腿炸了只落那一行**（state 明账），不炸整个聚合（probeLeg 内部已收；聚合兜底缺腿照摆）。
- 密钥只进不出：LLM 行 detail 只有掩码（`maskKey`），无原文。
- 不静默降级：LLM 未就绪 = `missing`（不装就绪）；扩展错误账原样（loaded + errors =
  `broken`，detail 原文）；模型库引擎没就绪 = `unknown`（不编数）。
- 只读：本面不写任何状态（取件走既有 hub 路由，不在本面另造写位）。