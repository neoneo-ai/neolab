> **中文**（本文，主档）· **English**: [phase3-agent-design.en.md](phase3-agent-design.en.md)

# 阶段 3 设计：dsh/agent 接入（MCP server 起步）

> 状态：**3.1 / 3.2 / 3.3 已落地（2026-12-13）；生成预设库三枚 + 会话预热补挂（2026-12-23）**——49 枚工具
> （24 只读 + 7 生成作业与会话 + 18 写操作总闸）
> + Streamable HTTP `/mcp` + 审计 jsonl + 同构契约判据；3.4 设置卡（设置页「Agent」档）已落地（2026-12-23），stdio shim 未开工。
> 锚点 = 迁移计划决策表第 6 条（`dsh 是 developer preview、明说破坏兼容；产品架构不押注它`，
> 推荐 MCP server 起步）与计划卷首（「后续阶段接入 dsh，让 agent 能驱动 studio 全部能力」）。
> 参照端曾有 `/neo_mcp/*`、`/neo_agent/*` 两组路由（迁移时砍掉，见 migration-plan 砍单）——
> 本设计**不复活旧路由**，走新插件形态。
>
> **落地定夺（2026-12-13，回填）**：SDK `@modelcontextprotocol/sdk` 钉 1.32.2；传输走 Fastify
> `reply.hijack()` + `req.raw`/`reply.raw` 直连（独立端口退路未触发）；工具挂接走低层 `Server`
> （`setRequestHandler(ListTools/CallTool)`）—— SDK 的 `McpServer.registerTool` 只吃 zod schema，
> 注册表入参是纯 JSON Schema；会话 id **预生成并立刻入 Map**（SDK 的 `sessionIdGenerator` 是
> initialize 时才回调，构造期取 `transport.sessionId` 入表会拿到空，实测修）。

## 1. 定位与不变量

- **MCP = 稳定契约；dsh 只是客户端之一。** studio 依赖图里永远不进 dsh 系包
  （dsh developer preview、明说破坏兼容）；dsh、Kilo、Claude、自研客户端一律经 MCP 进来。
  这样 dsh 怎么破坏兼容都伤不到产品架构——伤到的只是它自己的客户端代码。
- **工具 = 与 HTTP 路由同一份 core 服务的薄壳。** 不造第二份能力实现：MCP 工具与 `/studio/*`、
  `/engine/*` 路由调同一批 core 模块（media / prompts / recipes / canvas / task_center / engine 缝），
  出口错误码与能力位口径逐字同源（仓库纪律：不静默降级）。
- **继承阶段 2 的边界**：引擎留 Python（HTTP 缝不动）；web 前端阶段 3 零改动；
  内核 Cordis + 薄缝层（`ctx.studio.*`）不动。
- **agent 不越引擎权威**：家族 / 量化 / 词表 / 能力位仍以引擎 manifest 与 `caps` 为准；
  工具只转发与校验形状，不替引擎做决定。

## 2. 接入形态

### 2.1 宿主内嵌 MCP server（3.1 主体）

- **传输**：MCP **Streamable HTTP**，挂现有 Fastify 实例，路径 `/mcp`。
  理由：studio 是常驻服务；agent 与服务同进程共享 core 服务（零重复实现）；
  鉴权闸门 / 审计 / 503 策略全部复用现成件；不新增进程生命周期。
- **SDK**：`@modelcontextprotocol/sdk`（npm latest 1.32.2，活跃），钉版 + `package-lock`。
  `StreamableHTTPServerTransport` 经 `req.raw` / `res.raw` 适配 Fastify；
  **若 3.1 实测 SDK 传输与 Fastify 不贴合 → 退路 = 同进程另起 loopback 端口**，
  决策落本文档与 PROGRESS（二选一，不骑墙）。
- **鉴权**：`kernel/studio.ts` 的 `API_PATHS` 增 `'/mcp/'`——非回环对端必须带 token
  （与 UI 同一道闸）；回环直连免 token（与 UI 同口径：本机任何标签页 / 进程本就免 token，
  agent 场景多为同机同用户，风险面不新增）。
- **stdio shim（3.4 可选）**：只讲 stdio 的客户端经 `scripts/agent-shim.mjs`（stdio↔HTTP 桥）
  接进来；不进 3.1。

### 2.2 不做什么

- 不做多用户 / 远程 agent 场景（loopback + token 就是边界）。
- 不让 agent 驱动引擎内部参数（越 manifest 词表 = 引擎显式拒，码原样回给 agent）。
- 不复活 `/neo_mcp/*`、`/neo_agent/*` 旧路由形状。

## 3. 工具面（分批）

原则：每个工具 = 名称 + 输入 schema + handler（只调 `ctx.studio.*` 与 core 模块）；
输出与对应 HTTP 路由**同构**（契约测试见 §5）。

### 3.1 只读（第一批）

| 工具 | 对应路由 / core | 说明 |
| --- | --- | --- |
| `studio_media_list` | `/studio/media/list` + `media.ts` | 根 / 目录 / 分页 / kind 视图 |
| `studio_media_text` | `/studio/media/asset?mode=text` | 文本素材（提示词 / 配方原文） |
| `studio_prompts_list` / `studio_prompts_load` | `/studio/prompts/*` | 池清单 / 取正文 |
| `studio_recipes_list` | `/studio/recipes/list` | 配方清单 |
| `studio_canvas_list` / `studio_canvas_get` | `/studio/canvas/*` | 工程清单 / 单份形状 |
| `studio_tasks_list` | `/studio/tasks` | 队列 + 历史 |
| `studio_info` / `studio_caps` | `/studio/info`、`/studio/caps` | 引擎状态 + 能力位（agent 自检入口） |
| `studio_models_list` | `/studio/models` | 模型库清单 |
| `studio_settings_get` | `/studio/settings`（**只读子集**） | 不含密钥位；密钥只进不出同口径 |
| `studio_gen_presets_list` | `/studio/gen/presets`（GET） | 生成预设库清单（生成页「我的预设」那一库；与加速档 turbo 不是一回事） |

### 3.2 生成与作业（第二批）

| 工具 | 对应 | 说明 |
| --- | --- | --- |
| `studio_gen_image` / `studio_gen_video` | `/engine/image/generate`、`/engine/video/generate` 同一条转发路径 | 提交即回 job id（`--detach` 语义）；引擎 503 闸门同口径 |
| `studio_session_load` | `/engine/session/load`（POST） | 预装载（预热）：家族权重装进常驻会话，首发生成不等冷装载；`kind="preload"` 同一条串行队列；**永不取件**（缺件显式拒 `model_required` / `model_not_found`）；缓存键含 quant / attn——预热档与生成请求档一致才命中复用 |
| `studio_job_get` / `studio_job_events` | `/engine/jobs/{id}`、SSE 事件流 | 轮询或 SSE 二选一由客户端定 |
| `studio_job_cancel` | `/engine/jobs/{id}/cancel` | 步间生效，码原样回 |

实现纪律：转发逻辑若仍住在 `plugins/engine_proxy.ts` 里，3.2 先把它抽成 core 助手再挂工具——
**路由与工具共用一份转发代码**，不抄第二份。
**已落地（2026-12-13）**：抽成 `core/engine_forward.ts`（闸门三态 + 转发 + 事件轮询环 + 快照字段集），
路由的 forward / SSE 流与工具共用同一份；`studio_job_events` 的 `max_ms` 缺省 0 = 一次性快照、
>0 = 轮到终态或到点（返回 events 数组 + timed_out）；坏家族在引擎入队前显式拒（冒烟实跑
`family_unsupported`，不占 GPU）。

> 补挂（2026-12-23）：`studio_session_load`（会话预热）进 3.2 批——与 `/engine/session/load`
> 同构（入参即请求体 `{family, models?, quant?, attn?}`、越表字段引擎显式拒）；程序内循环
> 同吃生成腿轮询（`GEN_TOOLS` 集：detach 回 job id → 轮到终态再回喂），规划相与生成 / 写
> 工具同禁（`agent_plan_phase_forbidden`）；不入 LLM 显存窗口（与路由同口径：窗口只吃生成两发）。

### 3.3 写操作（第三批，总闸控着）

| 工具 | 对应 | 额外闸 |
| --- | --- | --- |
| `studio_prompts_save` / `studio_prompts_delete` | `/studio/prompts/*` | `agent_writes` |
| `studio_recipes_save` / `studio_recipes_delete` | `/studio/recipes/*` | `agent_writes` |
| `studio_canvas_save` / `studio_canvas_delete` | `/studio/canvas/save`、`/studio/canvas/delete` | `agent_writes` |
| `studio_media_take` | `/studio/media/take` | `agent_writes`；**云端取件腿是 reply 耦合的，agent 面只收本地根**（显式 `media_cloud_take_unsupported`，不静默） |
| `studio_media_delete` | `/studio/media/delete` | `agent_writes` + 审计前后在场性 |
| `studio_media_upload` | `/engine/uploads` | `agent_writes` + 体积闸同路由（base64 字节入参） |
| `studio_gen_presets_save` / `studio_gen_presets_delete` | `/studio/gen/presets`（POST / DELETE） | `agent_writes`；码与路由逐字同源（形状门拒 `preset_seed_invalid` 等、上限满 `preset_limit_reached`、不在库 `preset_not_found`） |

> 补挂（2026-12-23）：生成预设库（`data/configs/gen_presets.json`，引导页写、生成页「我的预设」
> chip 读的同一库）三枚工具进注册表（`studio_gen_presets_list` 只读 + save / delete 写闸）；
> `studio_gen_image` / `studio_gen_video` 各加一枚 `preset` 便利位：按 id（精确名字兜底）钉回库条目，
> 命中后把预设 seed 展开进这一发请求，**显式入参一律优先**；页不符 / 零命中 / 重名 / 出片只带
> duration 显式拒（`preset_page_mismatch` / `preset_not_found` / `preset_name_ambiguous` /
> `preset_frames_missing`）。**与加速档 turbo 是两个概念**（seed 里的 `preset` 键是 turbo id）——
> 两枚工具的 description 互相指清，误塞 turbo id 零命中显式拒不静默。

> 落地调整（2026-12-13）：设计稿原列 `canvas_place` / `canvas_add_node` 两枚——实现收敛为
> `canvas_save`（整份工程入参即形状，agent 拿 `canvas_get` 的形状自己摆节点再存）+ `canvas_delete`；
> 少一枚工具、少一份与路由重复的节点拼装代码。

- **`agent_writes` 设置键**（默认 `false`）：3.3 全部工具的总闸；进 `settings.ts` 白名单，
  热生效（每请求读，不进 RESTART_KEYS）。关闭时写工具显式回 `agent_writes_disabled`，不静默。
- 明确**不暴露**：`settings.update`（重启族键 = 用户决定）、model_hub 取件（大下载、人来）、
  pairing 令牌发放（安全敏感）、云端只读根之外的云端写。

## 4. 安全与审计

- **审计**：每次工具调用（名称 / 参数摘要 / 结果码 / 耗时）追加 `<数据根>/logs/agent-audit.jsonl`；
  写操作记 before/after 快照（工具可挂 `auditDetail` 钩子补遗：删除前后在场性 / 落点 / 名字等）。
  审计失败只 warn，不把工具带崩（task_center 同口径）。
- **错误码同源**：工具失败回与 HTTP 路由逐字相同的 `{code, message}` 形状（agent 侧可程序化分支）。
- **密钥只进不出**：任何工具输出不含 LLM / hub 密钥位（现有路由口径）。
- **审计查看**：设置页「Agent」档已落地（2026-12-23）：写闸 / 终端子闸开关（勾选即落盘、热生效）+ 审计尾清单（`GET /studio/agent/audit` 读侧，新在前 + 分页、坏行跳过计 skipped）；阶段 3 主体不做 UI。

## 5. 分期与验收判据

| 期 | 内容 | 判据 |
| --- | --- | --- |
| 3.1 | 传输 + 鉴权 + 只读工具 | ✅ 落地（2026-12-13）：vitest（SDK 客户端直驱 + `inject` 路由对照）+ `smoke_agent.py` 9/9 |
| 3.2 | 生成 / 作业 / 取消 | ✅ 落地（2026-12-13）：同上 + 坏家族入队前拒（`family_unsupported`，不占 GPU）+ 未知作业 `job_not_found`；GPU 腿判据手动 `--gpu`（自动冒烟不占 GPU，m9 同口径） |
| 3.3 | 写工具 + `agent_writes` 闸 + 审计 | ✅ 落地（2026-12-13）：闸关闭态显式码 + 开闸写读删闭环 + 删除前后在场性审计（vitest + smoke 双判据） |
| 3.4（可选） | 设置页 Agent 卡 + stdio shim | Agent 卡 ✅ 落地（2026-12-23）：设置页「Agent」档（写闸 / 终端子闸开关 + 审计尾入口）；stdio shim 未开工 |

**共同出口判据（阶段 3 的「parity」精神）**：同一输入下，工具输出与对应 HTTP 路由输出
结构 / 错误码 / 能力位逐字一致——契约测试进 `host/tests/agent_tools.test.ts`。

## 6. 架构落点

- `host/src/core/agent_tools.ts`：工具注册表（name → schema → handler）+ 审计落盘；
  handler 只调 core 服务与引擎缝。
- `host/src/core/engine_forward.ts`（3.2 抽出）：闸门三态 + 引擎转发 + 作业事件轮询环 +
  快照字段集——路由的 forward / SSE 流与工具共用同一份。
- `host/src/plugins/mcp.ts`：`inject: ["studio"]`；把 SDK 传输适配到 `svc.http`；从注册表挂工具。
- `kernel/studio.ts`：`API_PATHS` 增 `'/mcp/'`。
- `core/settings.ts`：`agent_writes` 键（白名单 + 校验 + `current()` 透出）。
- `GET /studio/agent/audit`（3.4 设置卡入口）：`core/agent/tools.ts` 的 `readAudit` 读侧（与
  `auditToolCall` 共用 `auditPath` 落点）+ 路由挂 agent 组（agent_loop.ts，前缀已在鉴权闸门内）。
- `kernel/seam.ts` / `kernel/cordis.ts`：零改动（`ctx.studio.*` 够用，不造第二份缝）。
- 依赖：`@modelcontextprotocol/sdk` 钉版进 `host/package.json` + lock（约束文件不涉及——纯 TS 依赖）。

## 7. 风险

| 风险 | 处置 |
| --- | --- |
| dsh 破坏兼容 | 只是客户端；studio 不 import 它（§1） |
| MCP SDK 演进 / API 不稳 | 钉版 + 传输适配层是唯一接触面（与 Cordis 缝层同一思路） |
| SDK 传输与 Fastify 不贴合 | 退路 = 同进程独立 loopback 端口（3.1 实测后定夺并落档） |
| agent 误操作 | `agent_writes` 总闸 + 审计 + 显式码（不静默降级纪律） |
| 工具面与路由面漂移 | 契约测试（同输入对照）+ 「转发逻辑共用一份代码」纪律 |

## 8. 开放问题（1–3 已按设计稿倾向落地；用户 2026-12-13 令「3.2 / 3.3 都做」即默许）

1. 写闸粒度：单一 `agent_writes` 总闸 vs 逐工具白名单？（**取总闸**，理由：简单、显式、可审计）
2. 生成工具默认语义：提交即回（detach）vs 等终态？（**取 detach** + `studio_job_get` / `studio_job_events` 复查）
3. 审计文件：单文件追加 vs 按日切？（**取单文件追加**，体量小、判据简单）
4. 3.4（设置卡 / stdio shim）进阶段 3 还是延后？（设计稿倾向延后，看 3.3 出口反馈）