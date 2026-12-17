# Agent 循环（程序内自主）设计判据

> 状态：已落地（2026-12-16）。计划真源：仓库根 `.kilo/plans/1797411314387-self-agent-loop.md`
> （本文搬入其定夺条目与实施口径，计划与本文不一致时以计划为准并回改本文）。

## 定夺（2026-12-16 与用户确认）

1. 形态 = **通用自主任务循环**（开放规划 + 工具调用 + 迭代），不是固定管线。
2. 宿主 = **Studio Node 宿主**（TypeScript）；引擎（Python）零改动。
3. 动作协议 = **统一 JSON 动作协议**（不用 OpenAI tools 参数，全端点可跑）。
4. 动作面 = **复用 `core/agent/tools.ts` 的 27 枚工具注册表**，写工具同受 `agent_writes` 闸，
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

## 路由（`plugins/agent_loop.ts`）

| 路由 | 语义 |
| --- | --- |
| `POST /studio/agent/sessions` | 新建会话 → `{session_id, title}`（201） |
| `GET /studio/agent/sessions` | 会话清单（分页） |
| `GET /studio/agent/sessions/{id}` | 会话记录 + 对话历史（limit 分页）；未知 404 `agent_session_not_found` |
| `DELETE /studio/agent/sessions/{id}` | 级联删 run 记录与步骤日志；该会话有运行在飞 409 `agent_run_busy` |
| `POST /studio/agent/run` | `{goal, session_id?, max_steps?, skill?, model?, reasoning_effort?, mentions?}`；goal 空 400 `agent_goal_missing`；LLM 未就绪 409 `llm_key_missing`；全局在飞 409 `agent_run_busy`；`session_id` 缺省自动新建；`skill` 点名不存在 404 `skills_not_found`；`reasoning_effort` 坏档 400 `llm_config_reasoning_invalid`；`mentions` 逐枚 `media.resolveId` 解析（认不出 400 `media_id_invalid`、不存在 404 `file_not_found`、超 12 枚 400 `agent_mentions_too_many`） |
| `GET /studio/agent/history` | `{limit?}`；全局目标历史（新在前、相邻重复折叠）—— 输入框 ↑↓ 召回从这里取 |
| `GET /studio/agent/runs` | 全局运行清单（分页） |
| `GET /studio/agent/sessions/{id}/runs` | 会话内运行清单 |
| `GET /studio/agent/runs/{id}` | 单份运行全记录 + 已落盘步骤；未知 404 `agent_run_not_found` |
| `GET /studio/agent/runs/{id}/events` | SSE：先补发落盘步骤，再接 live tail；终态 `final` 收流 |
| `POST /studio/agent/runs/{id}/cancel` | 取消（步间生效） |

## 持久化（`<数据根>/agent/`）

```
sessions/<sid>.json        会话记录：标题（首个 goal 截断）、created/updated、run 数
sessions/<sid>.log.jsonl   对话历史 append-only（各条带 run_id 归属）
runs/<rid>.json            运行记录：session_id / goal / 状态 / 步数 / 配置快照（不含密钥）/
                           产物引用 / 终态摘要 / 耗时 / context_truncated 位
runs/<rid>.steps.jsonl     步骤日志逐步追加（ts / step / kind / 内容或摘要）
```

写失败只 warn 不带崩运行（审计同口径）。启动清扫：`running` 态运行一律改标 `interrupted`；
会话对话历史原样保留。

## 错误码（显式，UI 原样可分支）

`agent_run_busy`（409）· `agent_run_not_found`（404）· `agent_session_not_found`（404）·
`agent_goal_missing`（400）· `agent_action_parse_failed`（运行终态 failed）·
`agent_tool_unknown`（回喂对话，不炸运行）· `agent_budget_exceeded`（运行终态）·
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

- `host/tests/agent_loop.test.ts`（vitest，19 条）：finish / 解析重试 / 触顶 / 取消 /
  未知工具 / 写闸透传 / 生成腿轮询 / 全局单运行 409 / 会话增删查与级联 / 上下文截断明账 /
  启动清扫 / **契约判据（循环内工具输出与注册表 handler 输出逐字同源）** / 路由闸 /
  **绑定技能正文 + 标题 + defaults 进系统位（运行记录带 `skill` 位）/ 未知技能 404 不建运行 /
  技能目录快照进系统位与超预算明账截断 / 运行级模型与推理强度覆盖进决策腿、坏强度显式拒 /
  @ 提及素材解析成真文件进系统位明账、认不出的 id 显式拒 / 全局目标历史扫全部会话日志、
  新在前、相邻重复折叠**。
- `host/tests/agent_loop_http.test.ts`（vitest，7 条，**全链路层**）：本地 OpenAI 兼容
  mock server（`node:http`，SSE 流式帧）钉进 `llm_config.json` —— `streamChat` 真实接线进判据：
  请求体 `stream:true` 与 messages 形状 / 决策累积成动作 / 步骤落盘 / 取消 / 全局单运行 409 /
  解析重试用尽显式码 / SSE 补发（含「live 碎片不落盘」）/ 任务中心 `neolab-agent` 行 / 审计 jsonl /
  **带技能全链路（真实 `streamChat` 接线下系统位带技能正文与 defaults；点名不存在显式 404）/
  带模型与推理强度覆盖全链路（请求体带覆盖位）**。
  无密钥、无 GPU、无外网 —— CI 默认可跑。
- `web/tests/js/agent.test.mjs`：终态集同口径 / 状态人话 / 步骤行与历史行 /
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