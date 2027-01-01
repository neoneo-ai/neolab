> **中文**（本文，主档）· **English**: [agent-loop.en.md](agent-loop.en.md)

# Agent 循环（程序内自主）设计判据

> 状态：已落地（2026-12-16）。计划真源：仓库根 `.kilo/plans/1797411314387-self-agent-loop.md`
> （本文搬入其定夺条目与实施口径，计划与本文不一致时以计划为准并回改本文）。

## 定夺（2026-12-16 与用户确认）

1. 形态 = **通用自主任务循环**（开放规划 + 工具调用 + 迭代），不是固定管线。
2. 宿主 = **Studio Node 宿主**（TypeScript）；引擎（Python）零改动。
3. 动作协议 = **统一 JSON 动作协议**（不用 OpenAI tools 参数，全端点可跑）。
4. 动作面 = **复用 `core/agent/tools.ts` 的 49 枚工具注册表**，写工具同受 `agent_writes` 闸，
   审计同进 `agent-audit.jsonl`。一个闸、一份审计、零新概念。
5. 交互 = **专用 Agent 页 + SSE 步骤流**，带取消按钮。
6. 持久化 = **落盘历史，不续跑**；重启后进行中运行标记 `interrupted`（明账）。
7. 并发 = **单活跃运行**（跨全部会话全局只一个；第二个发起显式 409）；每次运行带**步数上限**
   （默认 40，入参 5..200 夹取），触顶显式 `agent_budget_exceeded`。
8. 会话 = **持久对话容器，一个会话可含多次运行**（会话 ⊇ run）；新建会话 = 开新上下文；
   历史 = 会话列表 + 会话内逐 run / 逐步骤可回看。
9. 上下文延续 = **自动携带 + 上限截断**：会话内新 run 自动带旧对话历史（最近 40 条 /
   60000 字符），超限从头截断并在步骤流与运行记录里明账注明；历史只用于延续，不用于续跑。
10. **决策腿 = 流式**（2026-12-16 修订，原非流式）：`llm.streamChat()` 逐段 live 帧上屏步骤流、
    收尾累积正文再解析动作 —— 解析点不在流中间；thinking 段只上屏不进解析；
    落盘账里只有收尾整段 `llm` 记录（live 帧即看即弃不落盘）。

## 边界与复用（不造第二份实现）

| 面 | 复用件 |
| --- | --- |
| LLM 腿 | `core/llm.ts` 的 `streamChat()`（流式；密钥只进不出同口径） |
| 动作面 | `core/agent_tools.ts` 注册表（查找 / 执行 / `AgentToolError` 码 / 审计全复用） |
| 引擎作业 | `core/engine_forward.ts`（`forwardEngine` / `fetchJobSnapshot` / `pollJobEvents`） |
| GPU/LLM 显存 | `core/llm_window.ts` 机器级 sharedManager —— 生成腿本来就走窗口账，循环不另开一套 |
| 任务中心 | `core/task_center.ts` `recordSnapshot`（provider = `neolab-agent` 明账） |
| 鉴权 / 路由闸 | `kernel/studio.ts` `API_PATHS`（增 `/studio/agent/`）+ token 闸 |

## 状态机与动作协议

运行状态：`running → succeeded | failed | cancelled | budget_exceeded | interrupted`。

每一步 = 一发流式 LLM 决策 + 至多一次动作执行：

1. 组装 messages：系统位（循环模板 + 运行启动时从注册表快照的工具清单，提示词与工具面不漂移）
   + 会话既有对话（按上限截断携带）+ 本次目标。
2. 流式决策：逐段 live 帧（`llm_live`）上屏，收尾累积正文。
3. 解析动作 JSON：剥 markdown 围栏、取第一个完整 `{…}`；失败 → 纠错消息重试，同一 step 内
   最多 2 次；再失败显式 `agent_action_parse_failed`，不静默换形。
4. `tool`：查注册表执行；未知工具显式 `agent_tool_unknown`（回喂对话，不炸运行）；
   生成类工具回 job id 后循环内部轮询到终态，产物引用回喂对话。
5. `finish`：运行落 `succeeded`，摘要进记录。
6. 步数触顶：显式 `agent_budget_exceeded`，不静默截断。

动作 JSON 只有两形：

```json
{"action": "tool", "tool": "<注册表工具名>", "args": {…}}
```
```json
{"action": "finish", "summary": "…"}
```

不用 `response_format: json_object`（部分端点不吃）；靠提示词契约 + 容错解析。

## 技能（Kilo 式渐进披露，2026-12-17 落地）

两形定夺（2026-12-17 与用户确认）：**A agent 自主用技能** + **B 运行级绑定技能**。
参照 = Kilo Code 的做法：紧凑目录进系统位，正文按需取（目录常驻、正文懒加载）。

- **工具面**（两枚只读工具，`core/agent/tools.ts`）：`studio_skills_list`
  （镜像 `GET /studio/skills`：`scanSkills()` 行，不含正文）与 `studio_skills_load`
  （镜像 `POST /studio/skills/load`：全行带 body + defaults）。薄壳复用 `core/skills.ts`，
  错误码与路由逐字同源（`skills_not_found` 404）；只读工具不受 `agent_writes` 闸；
  MCP 面零改动自动暴露（注册表是唯一真源，Kilo / Claude / dsh 经 `/mcp` 即用）。
- **系统位目录**：`skillSnapshot()` 运行启动时从 `scanSkills()` 快照 —— 紧凑条目
  `- <id>: <标题> [分类; 标签: …]`；字符预算 `SKILL_CATALOG_MAX = 6000`，超限从尾部截
  并追加 note 明账（不静默）。与 `toolSnapshot()` 同纪律：启动快照、提示词与技能面不漂移。
  规则 7：目标涉及风格 / 美学 / 提示词写法时，从目录挑技能 → `studio_skills_load` 取正文 →
  组提示词照正文的构图 / 词表 / 校验 / 输出格式做；`defaults` 并入生成工具入参，
  目标里显式给的参数优先于 defaults。
- **随包剧本技能**（2026-12-23）：预设池含 `task` 类流程剧本 `gen_preset_craft`
  （生成引导预设创建：自检 → 组候选 → 用户筛选 → 试跑明账 → 只存点名的）——
  过程知识进技能，硬契约（写闸 / 形状门 / 错误码）全在工具里；发现性 = 目录快照行
  + `studio_gen_presets_save` description 指路针 + 运行级绑定三路。
- **运行级绑定（B）**：`POST /studio/agent/run` 入参 `skill`（可选，技能 id）；
  `startAgentRun` 经 `loadSkill` 校验，点名不存在显式拒 404 `skills_not_found`（与路由同码），
  不建运行。绑定时系统位加规则 8 + 技能段（标题 + defaults JSON + 正文，`BODY_MAX` 20000 上限）；
  `RunRecord.skill` 字段（空串 = 未绑定，读侧回落，旧记录不炸）。绑定段与目录并存：
  agent 仍可 list / load 其它技能。
- **Web 面（kilo 式 composer）**：输入框一个带边框的盒 —— textarea 与底栏同住盒内；底栏胶囊行
  （技能 / 模型 / 思考档 —— `chipSelect` 同一胶囊形；模型列表从端点取、思考档与设置页同一名单、
  缺省跟配置档）+ 右下角单枚发起 / 停止钮（同一枚槽：空闲 = 发起 send 形，运行中 = 停止方块形）；
  删除会话移到会话行上、hover 才出现；**会话侧栏去掉 —— 会话历史进初始页居中的最近清单**
  （默认 3 行 + 「显示更多 / 收起」全开内部滚；行点开创该会话、hover 删）；新建会话钮移到底栏
  （回初始页）；绑定槽胶囊明账 `绑定技能: <标题>`（只摆标签，不铺正文）；
  绑定时目标盒摘要挂技能位；`engine.ts` `startRun` 带 skill / model / reasoning、`AgentRun.skill`。
  输入框两条增强（kilo 式）：`@` 提及**本机磁盘文件**（纯逻辑独立成件：web `lib/agent-mention`
  管词元识别 / 本机闸 / 过滤 / 选中替换；host `core/agent/mentions` 管 id 解析与系统位明账 ——
  后续逻辑如视频参考图位、更多本地来源都在这两件上长）。来源口径：本机磁盘根
  （gallery / output / input / 自定义挂载）；云端坐标不算本机不进名单；text 档不进拾取器
  （提及的是真实文件）。行带预览位（图铺缩略图、视频铺首帧 —— `preload=metadata` 浏览器自取
  第一帧、都铺不了落类型字母占位）；
  名单按类型交错（每类新在前轮流出，默认视图不让一类吃满前排）；浮层 = kilo 式菜单：
  类型顶排（全部 / 图像 / 视频 / 音频点一下收窄）→ 目录行（目录段点一下收窄、子档继续钻、
  收窄时返回行回全库）→ 文件行（目录段右对齐）→ 底两入口：**浏览素材库…**（开挑素材浮层，
  选完替换 @ 词元写回并记 id —— 不跳页）与**浏览本地文件…**（仅桌面端：壳 `pick_file` 系统
  文件对话框，浏览器直连不铺；回绝对路径照收 —— 引擎吃磁盘路径）。写回一律替换 @ 词元，
  不在它头上叠第二个 @；
  箭头 / Enter / Esc 选收、选中换 `@<basename>`；提及 id 随运行上送 `mentions`，宿主逐枚
  `resolveId`（素材坐标）或照收存在的绝对本地路径，进系统位明账（`id · 名称 · 类型 · 路径`）；规则：生视频腿把提及图
  路径进 `studio_gen_video` 素材位（参考 / 首尾帧锚点照目标意图），生图腿把提及素材内容写进
  提示词，文本正文 `studio_media_text(id)` 读。手打编辑退出召回态）；光标头位 ↑↓ 召回全局
  目标历史（`GET /studio/agent/history`，新在前、相邻重复折叠）。
- **运行级模型与推理强度覆盖**：运行入参 `model` / `reasoning_effort`（kilo 式 composer 选择档）；
  `startAgentRun` 折进 `runCfg`（`config.model` / `config.reasoning_effort` 明账），决策腿
  `streamChat` 收覆盖档；坏强度显式拒 `llm_config_reasoning_invalid`（与配置写侧同源）。
- **不做**：技能写工具（save / delete 不进 `agent_writes` 面）——本阶段只用不写；
  不新增设置键（`skill` 走请求入参，与 `max_steps` 同口径）；技能模糊匹配不做
  （agent 按目录的 id / 标题 / 标签自行匹配）。

**视觉评估**：生成终态成功后，按**端点声明口径**探视觉能力（不猜模型名）；有能力则产物经
`llm.imageDataUrl()`（长边 768 JPEG）挂进下一轮对话；无能力的档**明账**注明「本轮无视觉评估」，
不假装看过（不静默降级）。

**取消**：每运行一枚取消位；步间生效停循环；在飞引擎作业经 `studio_job_cancel` 同一条腿取消。

## 可靠性三件（借鉴 Kilo Code，2026-12-17 落地）

计划真源：`.kilo/plans/1797514303391-agent-reliability-trio.md`。不改动作协议、不改 MCP 面、
不动引擎、不新增设置键。三件全为代码常量：

| 常量 | 值 | 落点 |
| --- | --- | --- |
| `LLM_RETRY_MAX` | 2（首试外重试次数） | `llm.ts` |
| `LLM_RETRY_BASE_MS` | 1000（退避 1s / 2s） | `llm.ts` |
| `TOOL_RESULT_MAX` | 4000 字符 | `loop.ts` |
| `CONTEXT_SUMMARY_MAX` | 8000 字符 | `sessions.ts` |

- **瞬态重试落两缝**：
  - `llm.ts`：`LlmError` 加 `httpStatus`（端点原始状态码；今日 429 被压进 status 400，
    无法与永久 4xx 区分）；新增导出 `isTransientLlmError`（`llm_timeout` / `llm_unreachable` /
    `llm_http_error` 且 httpStatus 为 429 或 ≥500；密钥缺失、永久 4xx、坏 JSON 不重试）；
    非流式唯一出口 `request()` 包退避重试循环（每条链同受益），每次重试 `console.warn`
    一行英文 ASCII。**`streamChat` 不碰**（流中段重试会给前端 SSE 消费者重复帧）。
  - `loop.ts`：`executeRun` 包 `chatWithRetry`（捕 `deps.chat` 抛错，瞬态命中退避重试，
    每次重调拿全新累加正文；解析纠错循环嵌在其内）。**每次发起前查取消位**：退避期间
    取消的运行不再烧后续整发调用，抛错也落 `cancelled`（外层 catch 对取消位明账）。
    每次重试 `appendStep` 注记「LLM 瞬态错误（<code>），重试 n/2」（数据文件中文口径）。
    重数位用尽仍失败 → 走今日失败路径（码原样）。live 帧即看即弃，重复仅上屏一次窗口，
    注记明账可解释。退避公式 `transientRetryDelayMs` 与 `request()` 缝共用一份（llm.ts 导出）。
- **工具结果截顶（单缝）**：`feedText`（`tool result [name]: …`）构建处一次截顶到
  `TOOL_RESULT_MAX`（`fsutil.cpSlice`），尾注 `…[结果截顶，原 N 字符]`；dialog /
  `sessions.appendLog` / `agentRuns.appendStep` 共用同一份截顶文本，三处不分叉。
  生成腿 `compactGenResult` 与视觉评估图消息不截。
- **上下文压缩（marker 语义）**：`takeContext` 改 marker 感知（同步纯函数）——找最后一条
  `context_summary` 条目（下标 m），携带基线 = m+1，marker 正文作携带前缀（首条 user 消息，
  固定头行「此前对话摘要（已压缩）：」）；尾段按既有 40 条 / 60000 字符自尾封顶；
  丢条进 `pending: {prior, segment}`（prior = 旧 marker 正文，无 marker 为空串）。
  编排（`loop.ts executeRun`，注入缝 `summarize`，缺省 = `llm.chat` 非流式、运行级 cfg）：
  有 `pending` → 压成摘要（提示词要求保留目标演变 / 产物名与路径 / 选定参数 / 错误码 /
  用户约束与定夺，丢寒暄与冗长工具输出）→ 截 `CONTEXT_SUMMARY_MAX`（超限明账）→
  `appendSummaryMarker`（append-only 兼容，单调不重算）→ 本发对话 = 摘要前缀 + 尾段原文
  （丢条已被摘要覆盖，不再另计截断）。**摘要失败显式回落**：不写 marker、保留今日
  从头截断路径 + 注记明账（不静默降级）。运行记录加 `context_compacted` 位
  （与 `context_truncated` 并存，各自明账）。UI 回放把 `context_summary` 条目渲染为
  注记行（前缀「上下文压缩」，与 `note` 同形）。
  - 实现注记（与计划的偏差）：marker 落 log 尾部（append-only），机械重取 `takeContext`
    的尾段为空 —— 本发对话改为携带「摘要前缀 + 首轮尾段原文」，不丢尾；未来运行经
    marker 前缀路径携带摘要 + 其后新条目。配套三件：目标位日志在 marker 之后落
    （后续运行携带基线 m+1 时目标随尾段被带，不冻结在窗口外）；丢条进料超
    `CONTEXT_CHARS_MAX` 从头丢行保最近（进料有界）；marker 携带消息由
    `summaryMarkerMessage` 单一构建（takeContext 与循环侧共用，格式不漂移）。

## 路由（`plugins/agent_loop.ts`）

| 路由 | 语义 |
| --- | --- |
| `POST /studio/agent/sessions` | 新建会话 → `{session_id, title}`（201） |
| `GET /studio/agent/sessions` | 会话清单（分页） |
| `GET /studio/agent/sessions/{id}` | 会话记录 + 对话历史（limit 分页）；未知 404 `agent_session_not_found` |
| `DELETE /studio/agent/sessions/{id}` | 级联删 run 记录与步骤日志；该会话有运行在飞 409 `agent_run_busy` |
| `POST /studio/agent/run` | `{goal, session_id?, max_steps?, skill?, model?, reasoning_effort?, mentions?, plan_mode?, readonly_mode?, tool_scope?}`；goal 空 400 `agent_goal_missing`；LLM 未就绪 409 `llm_key_missing`；全局在飞 409 `agent_run_busy`；`session_id` 缺省自动新建；`skill` 点名不存在 404 `skills_not_found`；`reasoning_effort` 坏档 400 `llm_config_reasoning_invalid`；`mentions` 逐枚 `media.resolveId` 解析（认不出 400 `media_id_invalid`、不存在 404 `file_not_found`、超 12 枚 400 `agent_mentions_too_many`）；`tool_scope` 坏档 400 `agent_scope_invalid` / `agent_scope_unknown`（见下「运行级工具范围」） |
| `GET /studio/agent/history` | `{limit?}`；全局目标历史（新在前、相邻重复折叠）—— 输入框 ↑↓ 召回从这里取 |
| `GET /studio/agent/runs` | 全局运行清单（分页） |
| `GET /studio/agent/sessions/{id}/runs` | 会话内运行清单 |
| `GET /studio/agent/runs/{id}` | 单份运行全记录 + 已落盘步骤；未知 404 `agent_run_not_found` |
| `GET /studio/agent/runs/{id}/events` | SSE：先补发落盘步骤，再接 live tail；终态 `final` 收流 |
| `POST /studio/agent/runs/{id}/cancel` | 取消（步间生效） |
| `POST /studio/agent/runs/{id}/message` | 运行中插话（`{text}`）：排队不抢占，每步 LLM 决策之前注入 → `{queued}`（202）。运行不存在 404 `agent_run_not_found`；空文本 400 `agent_steer_empty`；不在飞 409 `agent_run_not_running`（文案指路：awaiting_user 走 answer、awaiting_approval 走 approve）；队满（5 条）409 `agent_steer_queue_full` |

## 持久化（`<数据根>/agent/`）

```
sessions/<sid>.json        会话记录：标题（首个 goal 截断）、created/updated、run 数
sessions/<sid>.log.jsonl   对话历史 append-only（各条带 run_id 归属；kind 含
                           goal/action/tool_result/note/context_summary/steer ——
                           context_summary 为压缩摘要 marker；steer 为运行中插话原文）
runs/<rid>.json            运行记录：session_id / goal / 状态 / 步数 / tool_scope（工具家族
                           白名单，空表 = 全放行）/ 配置快照（不含密钥）/
                           产物引用 / 终态摘要 / 耗时 / context_truncated 与 context_compacted 位
runs/<rid>.steps.jsonl     步骤日志逐步追加（ts / step / kind / 内容或摘要；插话注记带
                           data.steer 认形位）
```

写失败只 warn 不带崩运行（审计同口径）。启动清扫：`running` 态运行一律改标 `interrupted`；
会话对话历史原样保留。

## 错误码（显式，UI 原样可分支）

`agent_run_busy`（409）· `agent_run_not_found`（404）· `agent_session_not_found`（404）·
`agent_goal_missing`（400）· `agent_action_parse_failed`（运行终态 failed）·
`agent_tool_unknown`（回喂对话，不炸运行）· `agent_budget_exceeded`（运行终态）·
`agent_scope_invalid`（400：`tool_scope` 非字符串数组或空数组）·
`agent_scope_unknown`（400：认不出的工具家族，文案带有效家族清单）·
`agent_tool_out_of_scope`（回喂对话，不炸运行，文案带允许家族清单）·
`agent_steer_empty`（400）· `agent_run_not_running`（409）· `agent_steer_queue_full`（409）·
`skills_not_found`（404：绑定 / load 点名的技能不存在 —— 与 `/studio/skills/load` 逐字同源）·
`llm_config_reasoning_invalid`（400：运行级推理强度坏档 —— 与配置写侧同源）·
LLM 腿错误码原样透传（`llm_*` 不翻译）。

## 落点

- `host/src/core/agent_sessions.ts` — 会话记录 / 对话日志 / 上下文携带与截断 / 级联删除。
- `host/src/core/agent_runs.ts` — run 落盘 / 读取 / 步骤日志 + live 帧 / 启动清扫。
- `host/src/core/agent_loop.ts` — 状态机 + 动作解析 + 全局单运行闸 + 预算 + 取消；
  LLM / 工具 / 轮询 / 视觉探测全为注入缝（测试直打）。
- `host/src/plugins/agent_loop.ts` — 路由 + SSE；`kernel/studio.ts` `API_PATHS` 增 `/studio/agent/`；
  `app.ts` 挂插件 + 启动清扫。
- `web/src/views/agent.ts` + `web/src/lib/agent-view.ts` + `web/src/engine.ts`（`agent` 客户端
  与 `openAgentRunEvents`）+ 注册表 / main.ts 接线。

## 判据

- `host/tests/agent_loop.test.ts`（vitest，24 条）：finish / 解析重试 / 触顶 / 取消 /
  未知工具 / 写闸透传 / 生成腿轮询 / 全局单运行 409 / 会话增删查与级联 /
  **上下文压缩全链路（marker 落盘 + 携带带摘要前缀 + 丢条不进摘要 + 目标位落 marker 后）/
  摘要失败回落（不写 marker + 截断明账）/ 工具结果截顶单缝（dialog / log / step 同一份）/
  瞬态重试（首抛 429 注记重试后成功；永久 401 不重试码原样；退避期间取消不再烧后续调用）** /
  启动清扫 /
  **契约判据（循环内工具输出与注册表 handler 输出逐字同源）** / 路由闸 /
  **绑定技能正文 + 标题 + defaults 进系统位（运行记录带 `skill` 位）/ 未知技能 404 不建运行 /
  技能目录快照进系统位与超预算明账截断 / 运行级模型与推理强度覆盖进决策腿、坏强度显式拒 /
  @ 提及素材解析成真文件进系统位明账、认不出的 id 显式拒 / 全局目标历史扫全部会话日志、
  新在前、相邻重复折叠**。
- `host/tests/agent_loop_http.test.ts`（vitest，9 条，**全链路层**）：本地 OpenAI 兼容
  mock server（`node:http`，SSE 流式帧 + 状态码档 + 非流式 JSON 档）钉进 `llm_config.json` ——
  `streamChat` 真实接线进判据：请求体 `stream:true` 与 messages 形状 / 决策累积成动作 /
  步骤落盘 / 取消 / 全局单运行 409 / 解析重试用尽显式码 / SSE 补发（含「live 碎片不落盘」）/
  任务中心 `neolab-agent` 行 / 审计 jsonl /
  **streamChat 腿瞬态重试（首请求 503 → 循环退避重试后成功）/
  request() 腿瞬态重试（摘要请求 503→200 → marker 落盘，mock 计请求数）/
  带技能全链路（真实 `streamChat` 接线下系统位带技能正文与 defaults；点名不存在显式 404）/
  带模型与推理强度覆盖全链路（请求体带覆盖位）**。
  无密钥、无 GPU、无外网 —— CI 默认可跑。
- `web/tests/js/agent.test.mjs`：终态集同口径 / 状态人话 / 步骤行与历史行 /
  **context_summary marker 渲染注记行（前缀「上下文压缩」）** /
  产物名取末段 / 会话标题 / 接线护栏 / **绑定技能位纯逻辑（空 → 空串、命中 → 标题、
  认不出的 id 原样上屏）+ 底栏胶囊行（技能 / 模型 / 思考档）与绑定槽接线 + 单枚发起停止钮 +
  会话行 hover 删除 + 初始页最近清单居中与旧侧栏收掉 + engine 客户端 skill / model / reasoning 透传**。
- `web/tests/js/md.test.mjs`：`lib/md.ts` 最小 markdown 渲染器判据 —— 先 escape 再拼语法
  （脚本吃不掉）/ 围栏整段收且内部语法不被吃 / 未闭合围栏不炸 / 行内代码加粗斜体链接 /
  列表标题分隔线成块 / agent 页决策位（流式 live 与收尾整段、历史决策位）走 mdToHtml、
  前缀标签纯文本、工具结果位保持原样（JSON 不被语法吃）。

## 明确不做（本阶段）

引擎零改动；MCP 面不动；不做断点续跑；不做多运行并行；不新增设置键
（`max_steps` 走请求入参）；会话不做改名 / 归档 / 搜索；不做跨会话上下文共享；
上下文上限为代码常量，不进设置页。

## 计划模式（2026-12-17 追加借鉴：开关 + 暂停审批）

### 相划分与状态机

计划模式运行进**规划相**（只读工具面）→ 产出结构化步骤清单（`plan` 动作）→ 运行暂停
`awaiting_approval`（释放单运行闸）→ 用户批准进执行相（计划进系统位）/ 拒绝带反馈重规划。

- **规划相**：工具面只放行只读注册表工具，生成 / 写工具显式回喂 `agent_plan_phase_forbidden`
  （不炸运行，同 `agent_tool_unknown` 纪律）；允许 `plan`（→ `awaiting_approval` + 释放闸）与
  `finish`（succeeded，明账无生成）。
- **执行相**：系统位挂已批准计划段（步骤清单）；两相规则各自明账进系统位（提示词与相位不漂移）。

### 审批路由

`POST /studio/agent/runs/{id}/approve`，body `{decision: 'approve'|'reject', feedback?}`：
- 未知运行 404 `agent_run_not_found`；
- 非 awaiting 态 409 `agent_run_not_awaiting`；
- approve → 重抢单运行闸（占用 409 `agent_run_busy`）→ 回 `running` 进执行相；
- reject → feedback 回喂对话 + 回规划相（`plan_replans` +1）。

### 运行记录新位

- `plan_mode: boolean`（用户发起时选定）；
- `plan: PlanStep[]`（已批准的计划步骤）；
- `plan_replans: number`（重规划次数）。

启动清扫只改 `running` → `interrupted`；`awaiting_approval` 保留（用户决定悬着，无在飞）。
awaiting 期间取消允许 → `cancelled`；会话级联删除允许（awaiting 不算在飞）。

### 常量

| 常量 | 值 | 落点 |
| --- | --- | --- |
| `PLAN_STEPS_MAX` | 12（title ≤120 / detail ≤400 字符） | `loop.ts` |

### Web 面

- composer 底栏加一枚胶囊开关「先出计划」（`chipSelect` 同形，缺省关）；`engine.ts` `startRun`
  透传 `plan_mode`。
- 运行视图：`awaiting_approval` 渲染计划卡（步骤清单 + 批准 / 拒绝带反馈按钮）；决策后卡上
  明账决策结果与反馈；纯逻辑独立可测（`lib/agent-view.ts`）。

## 运行级工具范围（`tool_scope`，2027-01-01 落地）

工具按**家族**分五枚：`read` / `gen` / `write` / `shell` / `ext`（每枚工具恰好一个家族；
家族表在 `core/agent/tools.ts` —— gen / shell 按域定义块整块归、write 按名表、其余缺省 read；
扩展工具缺省 `ext`，加载器收账处定）。

- `POST /studio/agent/run` 入参 `tool_scope`（家族白名单）：缺省 = 全放行；非字符串数组或
  空数组 → 400 `agent_scope_invalid`；含认不出的家族名 → 400 `agent_scope_unknown`（文案带
  有效家族清单）。校验码同源在 loop 侧（`validateToolScope`），路由只透传。
- 运行记录 `RunRecord.tool_scope`（空表 = 全放行；旧记录缺位回落全放行，不炸）。
- **执行点闸序**（钉死，紧挨规划相闸）：
  ① 规划相 / 只读禁集 → `agent_plan_phase_forbidden`；
  ② scope 闸：家族不在范围 → `agent_tool_out_of_scope` 显式回喂（不炸运行，文案带允许家族
  清单）；
  ③ 查工具 → `agent_tool_unknown`；
  ④ 工具自身闸（writes / shell）照旧。
- `readonly_mode` 把范围再收窄到 `read`（交集，只收窄不放大总闸）。
- 系统位挂家族白名单规则（非空时，同规划相规则的形式）。
- **编排腿豁免**：`cancelJob` 等经 `runToolDefault` 直打注册表，不经 dispatch（只读范围下
  取消照常）。MCP 面不受 scope 影响（scope 是运行级的）。
- 本阶段不做 composer UI（运行记录与步骤流明摆 `tool_scope`，可回放）。

## 运行中插话（steerable，2027-01-01 落地）

借鉴 Kilo 的 steerable：**排队不抢占** —— 插话在当前步做完后的**下一个步界**注入，
不抢占在飞决策 / 生成轮询（要中断用取消，语义不混）。

- `POST /studio/agent/runs/{id}/message`（`{text}`）→ `enqueueSteer`：运行不存在 404
  `agent_run_not_found`；空文本 400 `agent_steer_empty`；不在飞 409 `agent_run_not_running`
  （文案指路：awaiting_user 走 answer、awaiting_approval 走 approve）；队满 409
  `agent_steer_queue_full`。成功回 `{queued}`（排入后的队列深度，202）。
- 队列：模块级 `Map<runId, string[]>`，上限 `STEER_QUEUE_MAX = 5`；FIFO 逐枚注入不合并。
- **注入点 = 每步 LLM 决策之前**：逐枚 `sessions.appendLog(sid, rid, 'user', 'steer', text)`
  （会话日志新 kind `steer`；`takeContext` 通用携带自动生效、`goalHistory` 不受染）+
  对话 user 消息（前「[用户插话]」）+ `appendStep` note（`data.steer` 认形位，SSE 立即可见）。
- 生成腿在飞只排不抢；awaiting 态排队消息等运行续跑（approve / answer）后在首个步界注入。
- 运行终态队列随 `active` 清（不留孤儿）；取消同清。
- Web 面：运行中输入框可打字 + 底栏单列「插话」发送钮（与停止钮分开，停止钮不动）；
  成功清空输入；输入框上方摆排队待注入计数（注入后消失）；失败码分支 toast 原码上屏；
  `historyLabelOf` 加 `steer` 分支（前「用户插话」，与 context_summary 标记同渲染形态）；
  纯逻辑在 `lib/agent-view.ts`（`steerUiState` / `pendingLabel` / `pendingAfterInjection` /
  `steerErrorText`），`engine.ts` 客户端加 `steerRunMessage`。

### 常量

| 常量 | 值 | 落点 |
| --- | --- | --- |
| `STEER_QUEUE_MAX` | 5（每运行一枚队列上限） | `loop.ts` |
| `TOOL_FAMILIES` | read / gen / write / shell / ext | `toolkit.ts` |