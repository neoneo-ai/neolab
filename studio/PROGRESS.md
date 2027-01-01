# 进展日志

约定：每个里程碑收口追加一条（倒序，最新在上），写「里程碑 / 做了什么 / 判据结果 / 产物文件 / 下一步」。
判据不过也照落（写 FAIL 与原因），不粉饰。README 的里程碑表与本文同轮更新。
---
## 2027-01-01 · 文档轮（五）：引擎文档按模块化拆分——engine_api 只留契约，机制拆 11 份二级文档 + 样例与实测账

- **背景**：用户指「引擎的文档太集中于 engine_api 了，engine_api 应该只是 api，应该比较简洁；文档这块按模块化重构下，并逐步补齐样例」，追加「实测的性能也可以放入文档中」。
- **做了什么**：
  1. **`engine/docs/engine_api.md` 从 1437 行瘦到 382 行**，只留契约本身：路由、CLI 入口与子命令、退出码、出图/出片请求体、图像批与批量出片、作业快照、错误码 → HTTP、Studio 不支持节点清单。顶部加「二级文档」索引表（12 行出口）。
  2. **拆出 11 份二级文档**（脚本按标题边界逐字搬运，1051 行迁出、零改写）：`cli.md`（参数面全表 + 两条腿怎么选）· `attn-backends.md` · `lora.md`（注入 + 家族识别）· `families.md`（TE/VAE 识别 + 请求面插件 + 阶段机与角色契约 + 装载瞬态）· `model-index.md`（list_models memo + 取件与缺口）· `vram-window.md`（显存窗口 + provider 泛化 + 常驻让卡）· `session-reuse.md`（会话复用 + 预装载）· `observability.md`（逐段计时账 + 显存遥测 + 实时计时日志 + 出处内嵌）· `distill.md`（pi-H3 蒸馏 + DWD + VDN-H3）· `video-modes.md`（锚点/参考腿口径 + 帧网格 + 产物）· `continuation.md`（续接链）。
  3. **新增 `docs/samples.md`：真机样例与实测性能账**。收仓库内图像/视频样例（含本轮 4 发批量样例，已拷进 `docs/assets/` 并给雪原红狐做 560px 循环 GIF），实测性能账三条全来自本机实跑（`timings.jsonl` 摘录）：krea2 出图 512×512/4 步 墙钟 48.5 s·峰值 8464 MiB；minimax_h3 单发 1280×704×124/20 步 墙钟 2845.3 s·平均 131.75 s/步·峰值 11057 MiB；minimax_h3 批量 4 发 832×480×73/8 步 墙钟 270.8 s·峰值 9794 MiB。写清三条结论：批量省装载不省采样（几何不同不能直接相除）、显存窗口是批量跑得起来的前提（12 GB 卡不腾必 OOM）、单发 1280×704×124/20 步峰值已贴近上限（同几何批量预算预测 17921 vs 可用 11053，超 6868）。附「怎么复现」命令与「待补」清单。
  4. **导航与权威源同轮更新**：`docs/index.md` 分层表加 11 行二级文档 + 模块→文档映射补 LoRA / 注意力后端 / 显存窗口 / 模型索引 / 样例五行；`engine/AGENTS.md` 与根 `AGENTS.md` 的读顺序改成「engine_api 只放契约 + 机制指向各二级文档」；`engine/README.md` 模块地图三行改指新文档、表后指引段重写。
  5. **英文镜像同轮补齐**：`engine_api.en.md` 与 `index.en.md` 按新源重写；11 份新二级文档各配 `.en.md`（共 13 枚）。
- **判据结果**：`engine/docs` 全部中文档 + 英文镜像 **标题数逐份齐平（0 处不齐）**、**0 断链**、**0 处 U+FFFD / 0 处 mojibake**；`engine/README.md` 与两份 `AGENTS.md` 0 断链。
- **产物文件**：`engine/docs/engine_api.md`（1437→382）、`engine/docs/{cli,attn-backends,lora,families,model-index,vram-window,session-reuse,observability,distill,video-modes,continuation,samples}.md` + 各 `.en.md`、`engine/docs/{engine_api,index}.en.md`（重写）、`engine/docs/index.md`、`engine/README.md`、`engine/AGENTS.md`、`AGENTS.md`、`docs/assets/sample-batch-*.{mp4,gif}`、`studio/PROGRESS.md`。
- **下一步**：提交 / push（纯文档 + 资产，不前移 tag）。样例账「待补」清单（各模式同几何对照、蒸馏与 VDN 对照、注意力后端同机对照、图像家族批量账）逐步补。
## 2027-01-01 · 文档轮（四）：英文镜像补齐——两份子 README + 24 份 docs 二级文档

- **背景**：用户指「目前仅首页有英文，其他没有英文文档」。盘一遍：根级 README / CHANGELOG / CONTRIBUTING / CODE_OF_CONDUCT / docs/INSTALL 五枚早有镜像（SECURITY 是单档双语，GitHub 安全标签页直接渲染，不另开镜像）；缺的是 **studio/README、engine/README 与两份 docs 树下的全部二级文档**。
- **做了什么**：
  1. **新增 26 枚英文镜像**：`studio/README.en.md`、`engine/README.en.md`，加 `studio/docs/` 18 枚与 `engine/docs/` 6 枚二级文档镜像。镜像头一律照根级口径（`> **English** (this document) · **中文**: [...]`+ mirror convention 段）。
  2. **中文主档回挂镜像链**：两份 README 手工加首行；24 份二级文档用脚本统一加首行（保留各文件原有 BOM 状态——`studio/docs/*.md` 无 BOM、`studio/README.md` 有 BOM，脚本按字节探测后原样写回）。
  3. **`studio/README.en.md` 的文档出口指向 `.en.md`**（英文读者读英文档）；中文档内部链接保持指向中文档（不改写成 `.en.md`）。
- **踩坑与修法（落账，下次别再踩）**：
  - **PS 5.1 读无 BOM 的 `.ps1` 走 ANSI（cp936）**，脚本里的中文字面量会烂。第一版脚本因此写出 `涓枃` 与错名 `host.md.en.md`；第二版改用码点拼串（`[char]0x4E2D` 等）才稳。**档名 bug**：`$f.Name` 已含 `.md`，再拼 `.en.md` 得 `host.md.en.md`，须先 `GetFileNameWithoutExtension`。
  - **子 agent 写 `engine_api.en.md` 时非 ASCII 全烂**（UTF-8 字节被当 GBK 解）：144 行带烂字。修法是**逆向**——烂串按 GBK 编码回原字节再按 UTF-8 解（`$utf8.GetString($gbk.GetBytes($text))`）；第一版写成 GBK 往返（恒等）是无效操作。三字节 UTF-8 符号（`→ — … ≥ ≤ ✅ ❌`）的第三字节在 GBK 解码时落单丢失，变成字面 `?`，只能按上下文回填：表格符号按中文源逐行对回（✅/❌/—），链路上限 `≤8 / ≤4`、参考上限 `≤9 / ≤3`、`∈{2,4}`、`≥0.6` 等逐处对回；**查询串里的 `?`（`?kind=` / `?name=` / `[?wait=s]`）不动**。
- **判据结果**：26 枚镜像全数生成；**24 份二级文档 + 2 份 README 加回挂链，26 个中文文件改动、0 删除行**（只加首行两行）。链接全检：英文镜像 **26 份 0 断链**（3 个非路径目标跳过），中文档 **29 份 0 断链**。编码终检：24 份 `.en.md` **0 处 U+FFFD、0 处 mojibake**；`engine_api.en.md` 标题 **41/41**、表格行 **221/221** 与中文源齐平，残留 3 处 `?` 全是合法查询串。
- **产物文件**：`studio/README.en.md`、`engine/README.en.md`、`studio/docs/*.en.md`（18）、`engine/docs/*.en.md`（6）、26 份中文主档首行回挂、`studio/PROGRESS.md`。
- **下一步**：提交 / push（纯文档，不前移 tag）。
## 2027-01-01 · 文档轮（三）：studio/README 视觉前置 + 能力细节下沉二级文档；engine/README 同轮优化

- **背景**：用户指 `studio/README.md`「仅仅功能列表并不具有吸引力」，要求好好整理并配图配视频；随后要求「具体的能力细节还是放到 docs 目录，作为二级文档」；再指「引擎模块的文档还没有优化」。文档口径参照 GitHub `storytold/artcraft` 的「Show, Don't Tell」写法（用户指定）。
- **做了什么**：
  1. **studio/README 视觉前置**：标题居中 + 标语 + 三枚徽章 + **画布 hero 图** + 下载/安装/进展链接行 + 一段价值陈述（不再以架构表开篇）；新增「看得见的工序」能力×预览表（画布节点链 / 出图 / 出片 GIF / 监控台 / 模型库 / 首页，`<a>` 包 `<img width>`，点开看原图）。
  2. **新增三张截图** `docs/assets/screenshot-{canvas,monitor,models}.png`（1440×900）。画布那张是 seeded 出来的真节点图（提示词 + 参考图 → Krea2 Turbo 生成节点 → 出图，连线可见）；seed 工程落在装机位 `<数据根>/canvas/canvas-demo.json`，参考图落 `<数据根>/input/krea2-fox.png`。
  3. **能力细节下沉二级文档**：新增 7 份 `studio/docs/` 文档承接从 README 表搬出的细节——`host.md`（Node 宿主两组路由 / 三态闸门 / handoff 鉴权 / 请求体上限 / 为何不是 Python 栈）、`packaging.md`（NSIS + 便携 / A1 随包引擎 / 首跑自愈 / 发布通道 / 不签名）、`gen-pages.md`（出图 / 出片 / 编辑三页：帧网格 `17n+5`、首尾帧锚点、九发出图、窄屏行动行）、`canvas.md`（四层结构 / 离线可用 / 数据落点与归一化 / 节点类型表）、`storyboard.md`（拆镜头 → 镜头行 → 批量坞 → 配方桥 → agent 腿）、`preset-guide.md`（按内容定步数 / 为何步名叫「引擎」）、`llm.md`（五条链 + 显存窗口四档与家族体量预估三个量）。
  4. **README 表压成一行摘要 + 出口链接**：「模块与能力」30 行每行一行摘要 + 末尾指向二级文档；「相关文档」拆成「二级文档（能力细节）」索引表（18 份）+ 其他。
  5. **engine/README 同轮优化**：开篇改成「不启动 ComfyUI，直接出图出片」+ 两张真机样例图 + 出片 GIF 循环预览；「模块地图」10 行的职责格收短并逐行挂权威文档与证据链接（`architecture.md` / `engine_api.md` / 家族文档 / `reports/`），表后加一句「能力细节不在这一张表里」的指引。**状态列保留**（家族成熟度是产品信息，不是迁移完成度，与 studio 那次去状态列的理由不同）。
- **判据结果**：纯文档 + 资产轮，无 app 改动。studio/README 与 engine/README：模块表行数 **30 / 10 不变**（铁律 3 的唯一真源不动）；两份档 **0 断链**（逐条相对路径解析核验）、**0 本地绝对路径**。GitHub 实页核验：studio/README 7 枚 `<img>` 全部落到 `/neoneo-ai/neolab/raw/main/docs/assets/…`、GIF 带 `data-animated-image`（会动）、39 枚文档链接改写正确；7 份新二级文档均 200。
- **产物文件**：`studio/README.md`、`studio/docs/{host,packaging,gen-pages,canvas,storyboard,preset-guide,llm}.md`、`engine/README.md`、`docs/assets/screenshot-{canvas,monitor,models}.png`、`studio/PROGRESS.md`。
- **下一步**：提交 / push（纯文档，不前移 tag）。
## 2027-01-01 · 借鉴落地轮（四期）：provider/引擎健康漂移账 + 能力开通状态面 + 运行级工具范围 + 运行中插话

- **背景**：借鉴 Agent-Reach（provider/引擎健康与渠道 tier 模型）与 Kilo（steerable、可动作能力面、运行级工具范围）。四期同轮落地，文档同轮落（README 模块表 / docs/agent-loop.md / docs/third-party-providers.md / 新 docs/features.md）。
- **做了什么**：
  1. **P1 健康漂移账**（`core/providers/health.ts` 新）：状态五枚 ok/missing/broken/not_started/unknown；状态真源 `<数据根>/cache/provider_health.json` + 变化账 `<数据根>/logs/provider-changes.jsonl`（只在 state 变化时记，恢复也记；读侧照 readAudit 口径：新在前 + 分页 + 坏行计 skipped）。单腿探测一份共用（`probeLeg`）—— providers 路由行生成 / 能力面 / 巡检三处吃同一份；映射表吃现成探测结果不新造判据。**巡检范围 = 配置过的家**（neolab 恒在 ∪ tela ∪ comfyui），30s 一轮（`HEALTH_PROBE_MS` 代码常量）只探 activeLegs、只记变化；没配置的家永不探永不入账永不出日志；腿离开集合 = 静默摘账；新进入集合 = 冷启动基线；unknown 不入账不覆盖上一态（防抖动刷屏）；坏文件回落重建 + warn 一次。路由：`GET /studio/providers/changes` 新；`GET /studio/providers` 尾部带 changes（形状向后兼容）。监控页新「状态变化」块（纯逻辑在 `lib/monitor-view.ts` 的 `providerChangeRows`）。适配器缓存上移到 `core/providers/registry.ts`（`cachedAdapter`，探测腿与提交/轮询腿共用一份）。
  2. **P2 能力开通状态面**（`core/features.ts` 新 + `GET /studio/features` 挂 `plugins/info.ts`）：行 `{id,kind,tier,label,state,detail,action}`；tier = default/optional/experimental；provider 腿吃漂移账、LLM 腿吃 `isReady`（密钥只掩码）、扩展吃错误账原样、模型库计数与 `/studio/models` 同源（同一份 `listingCached`，按需加载不轮询）；家族缺件行摆 `fetch_family` 动作走既有 hub 路由。家族→缺件 id 解析单份共用：`core/model_hub.ts` 的 `resolveFamilyGapIds`（`studio_model_fetch` / hub 路由 `start_batch` 的 family 位 / 能力面三处吃同一份）；`start_batch` 入参扩展 `family`（与 item_ids 二选一；解析为空照工具侧文案显式回 note）。监控页新「能力状态」块（tier 徽标 + 状态 + 补缺钮；30s 一拍 + 挂载即取）。口径文档 `docs/features.md` 新。
  3. **P3 运行级工具范围**（`toolkit.ts` 加 `ToolFamily` 五枚 + `AgentTool.family`；家族表在 `tools.ts`：gen/shell 按域定义块整块归、write 按名表、其余缺省 read；扩展工具缺省 ext，加载器收账处定）。`POST /studio/agent/run` 入参 `tool_scope`（缺省全放行；坏档 400 `agent_scope_invalid` / `agent_scope_unknown` 带有效清单，校验码同源在 loop 侧）。执行点闸序钉死：① 规划相/只读禁集 → ② scope 闸（`agent_tool_out_of_scope` 显式回喂带允许清单，不炸运行）→ ③ 查工具 → ④ 工具自身闸。`readonly_mode` 把范围收窄到 read（交集，只收窄）。系统位挂家族白名单规则。`RunRecord.tool_scope` 落盘（旧记录缺位回落全放行）。编排腿豁免（`cancelJob` 经 `runToolDefault` 不经 dispatch）。本阶段不做 composer UI。
  4. **P4 运行中插话**（steerable，Kilo 式排队不抢占）：`POST /studio/agent/runs/:id/message`（`enqueueSteer`；四码：not_found/empty/not_running/queue_full）。模块级队列 `Map<runId,string[]>` 上限 `STEER_QUEUE_MAX=5`；注入点 = 每步 LLM 决策之前（步界排空：会话日志新 kind `steer` + 对话 user 消息前「[用户插话]」FIFO 逐枚 + `appendStep` note 带 `data.steer` 认形位）；生成腿在飞只排不抢；awaiting 态排队消息等续跑后首个步界注入；终态队列随 active 清。Web：运行中输入框可打字 + 底栏单列「插话」钮（与停止钮分开）+ 排队待注入计数（注入后消失）+ 失败码 toast 原码 + `historyLabelOf` steer 分支；纯逻辑在 `lib/agent-view.ts`，`engine.ts` 加 `steerRunMessage`。
- **判据结果**：
  - host vitest **712 条全绿**（52 文件；并跑下 `agent_tools` / `storyboard_e2e` 两条网络型 flake —— `fetch failed` / `[ERROR] llm`，单跑 51/51 过、连跑四回三回全绿，与本轮无关）：新增 `provider_health.test.ts`（12 条：映射表逐腿 / ok→broken 与 broken→ok 各记一条 / 同态不记 / 范围判据 / 静默摘账 / 冷启动 / 坏文件 warn 一次 / 读侧分页 / providers 路由形状不变）、`features.test.ts`（9 条：行形状与 tier/action 逐条 / LLM 腿密钥只掩码 / 单腿 broken 不炸聚合 / 模型库同源 / jump 深链可解析 / start_batch family 与 item_ids 同账 + 空解析 note）；`agent_loop.test.ts` 53 条（新增 15 条：坏 scope 两码 / out_of_scope 回喂 / 闸序四交集 / 只读范围取消照常 / tool_scope 持久与旧记录回落 / 扩展 ext 族受 scope 管 / 家族表完备 / 插话四码 / 步界注入 FIFO / steer 持久携带 / 生成腿只排不抢 / 终态清队 / 只读范围插话不受影响）；`agent_loop_http.test.ts` 新增全链路插话（第二发决策请求体带插话 user 消息）；`model_hub.test.ts` 新增 resolveFamilyGapIds 契约对照三条。
  - host typecheck 零错；web typecheck 零错；web test:js 全绿（monitor 53 条 + agent 21 条，含新增判据；i18n 字典 2243 项全覆盖 1883 处唯一字面量）。
  - **实跑**（起服务 `NEO_MODEL_ROOT=<仓库根>/models` + 引擎 ready）：`smoke_agent.py` **17/17 全过 exit 0**（注册表 54 枚 / 写闸闭环 / 坏家族 `family_unsupported` / 未知作业 `job_not_found`；通过判据不动）；`GET /studio/features` 活体行形状全对（neolab default·ok、tela/comfyui optional·missing 明账、LLM optional·ok 密钥只掩码 `sk-…G_lK`、模型库 default·ok「认出 31 · 未分类 4 · 共 35」与 `/studio/models` 同源、家族缺件行摆 fetch_family）；`GET /studio/providers` 形状不变 + changes 尾；`GET /studio/providers/changes` 形状照 audit；健康巡检落基线（`cache/provider_health.json` neolab·ok 冷启动无漂移、变化账空、未配置的家零探零账）。
- **产物文件**：`studio/host/src/core/providers/health.ts`（新）、`core/features.ts`（新）、`core/providers/registry.ts`、`core/providers/index.ts`、`core/model_hub.ts`、`core/model_catalog.ts`（读侧不变）、`core/agent/toolkit.ts`、`core/agent/tools.ts`、`core/agent/loop.ts`、`core/agent/runs.ts`、`core/agent/sessions.ts`、`plugins/providers.ts`、`plugins/model_hub.ts`、`plugins/info.ts`、`plugins/agent_loop.ts`、`web/src/views/monitor.ts`、`web/src/views/agent.ts`、`web/src/lib/monitor-view.ts`、`web/src/lib/agent-view.ts`、`web/src/lib/i18n-en.ts`、`web/src/engine.ts`、`web/src/styles.css`、`tests/provider_health.test.ts`（新）、`tests/features.test.ts`（新）、`tests/agent_loop.test.ts`、`tests/agent_loop_http.test.ts`、`tests/model_hub.test.ts`、`web/tests/js/monitor.test.mjs`、`web/tests/js/agent.test.mjs`、`studio/docs/features.md`（新）、`studio/docs/agent-loop.md`、`studio/docs/third-party-providers.md`、`studio/README.md`、`studio/PROGRESS.md`。
- **下一步**：提交 / push。P3 的 composer UI（运行级范围开关）与 P4 的排队计数宿主侧读位（现按客户端计数 + data.steer 减排）留后续；健康巡检的 nvidia-smi 附注口径不变。

## 2027-01-01 · UI 轮（七）：手机档适配——顶栏折两行、页签条独占整幅、点击面抬到手指档

- **背景**：用户报「使用手机查看界面还需要适配好」。先取证再改：早先用 `--window-size=390,844` 截的图不可信（视口没真收到 390，版面按更宽的幅画好再被裁，读出来全是「右边被切」的假症状）。改用 CDP `Emulation.setDeviceMetricsOverride` + `setTouchEmulationEnabled` + `setEmulatedMedia(pointer:coarse, hover:none)` 量真值，才拿到数。
- **取证（390×844 + 触摸档实测）**：
  - **页签条被挤没**：`#nav` 实宽 **102px**，8 枚页签要 **419px** —— 看得见两枚，还得在一条藏了滚动条的带里横滚。品牌 + 引擎状态 + 队列 / 通知 / 设置五枚把这一行吃满。
  - **点击面普遍偏小**：结果卡上那排小钮 **18px**、chip 胶囊 **26px**、搜索框 **24–29px**、设置里的 select **38px**、画布工具 **28px**；触摸档原本只抬 `.nav-btn / .ns-head-btn / .btn / .win-btn` 四枚到 44px，其余一律没管。「生成视频」主行动 **28px**（`.ns-gen-run` 写死 `height:28px`、且不带 `.btn` 类，四枚那一档够不着它）。
  - **主行动埋进参数堆**：`.ns-gen-bar` 是 `align-items:center` 的单行 flex，芯片在手机上折成两三行把这一行撑高之后，「生成视频」落在芯片堆**正中** —— 拇指够不着也认不出。
  - **文档横向溢出：无**（`docScrollWidth === clientWidth === 390`，八个页全过）—— 症状全在上面三条，不是溢出。
- **做了什么**：
  1. **顶栏高度收成一枚变量** `--ns-topbar-h`（`:root`，基线 44px）：顶栏本体与三个页壳（`.ns-gen-page` / `.ns-g.ns-g-page` / `.ns-canvas-page`）一律按它扣，不再各写一遍 `44px` 死数。这是折两行的前提 —— 顶栏变高之后页壳不会跟着矮一截。
  2. **窄屏（≤720px）顶栏折两行**：第一行品牌 + 引擎状态 + 队列 / 通知 / 设置（`#engine-state` 吃余隙，那一簇贴右缘，不留半幅空白）；第二行 `#nav` 独占整幅（`order:10` + `flex:1 1 100%` + 顶上一条细线）。两行各自定高 44px → 顶栏总高是确定的 **88px**，`--ns-topbar-h` 同档抬到 88px。队列 / 通知两块浮层是 `#topbar` 的直接孩子但走 `absolute`，**不进**定高那一档（套 44px 会把面板压成一条）。
  3. **触摸档点击面按类别抬**：主行动（`.ns-gen-run` / `.ns-gen-cancel`）**44px**；其余 `button / select / textarea / input`（排除 checkbox / radio / range / color）**40px 起**。图标小钮（`.ns-gen-reuse / -req / -share / -del / -compare`）宽度跟着补到 40px —— 26px 宽按 40px 高是一根竖条，按下去还是窄。字号不动，抬的是壳不是字。复选 / 单选 / 滑杆不吃这一档（壳由外观决定，抬成方块反而失真）。
  4. **输入卡行动行独占一行**（窄屏）：`.ns-gen-bar` 换行、芯片 `flex:1 1 100%` 独占一行、`.ns-gen-gap` 收掉、`.ns-gen-actions` 独占一行靠右。舞台底部留白从 340px 收到 300px（实测输入卡 199–249px 高，原值多留 120px 空白）。
- **判据结果**：
  - 折行后 `#nav` 实宽 **102px → 370px**（3.6 倍），横滚只剩最后一枚露出一截 —— 那一截就是「还能滚」的提示。顶栏 0→88、页壳 88→844，`--ns-topbar-h` 88px，**窗口无滚动、无横向溢出**。
  - 八个页（首页 / 绘图 / 出片 / 设置 / 监控 / 画布 / 提示词 / 模型库）触摸档下 **点击面偏小 0 处**（改前：首页 2、设置 1、监控 1、画布 8、提示词 11、模型库 15）。
  - 桌面档（1280×800）逐条不变：顶栏 44px 单行、`--ns-topbar-h` 44px、页壳 44→800 正好、窗口不滚。两档都只在各自媒体档里生效，桌面一条不吃。
  - web typecheck 零错；test:js 全绿（**ui 51 条**，新判据 +2：手机档顶栏折两行 / 页壳按变量扣顶栏 / 点击面按类别抬 / 行动行独占一行）；vite build 绿。host typecheck 零错、vitest 全绿（`providers.test.ts` 那一发 `free()` 在并跑时 `fetch failed`  flakes，单跑 43/43 过 —— 网络型 flake，与本轮无关）。
- **产物文件**：`studio/web/src/styles.css`、`studio/web/tests/js/ui.test.mjs`、`studio/web/tests/js/canvas.test.mjs`、`studio/web/tests/js/gallery.test.mjs`、`studio/PROGRESS.md`。
- **下一步**：提交 / push；本轮改的是 web/dist 里的样式 —— 装机位要重出包（build.ps1）才算落地。画布页在手机上仍是桌面形态（工具条横滚、节点图靠平移缩放），未动。

- **背景**：用户指两处 —— ① 文档里仍有本地路径 `F:\comfy\Comfyui-WF-2026.8.8\ComfyUI-Neo-Studio`，应改 `https://github.com/neoneo-ai/comfyui-neo-studio`（原版项目已上 GitHub）；② `studio/README.md` 要重构，不应再以「迁移」视角写——很多地方已重新实现，不能再以之前的代码逻辑为纲。
- **做了什么**：
  1. **studio/README.md 重构**：开篇改产品现状（Tauri 2 桌面壳 + Web 端、Node/TS 宿主、零 ComfyUI），去迁移视角（「独立于原版」降为一条注记、原版项目改 GitHub 链接）；「三层结构」提前；**模块表改「模块与能力」**——去状态列（迁移完成度视角），改「模块 → 能力」产品口径，逐行清迁移措辞（「随 studio 迁出」→「独立仓库」、「原开机向导并入」删），末行改「边界与刻意舍弃」（SAM3 标明**刻意不纳入**——删除已走遮罩当第二张参考图腿、非「待接入」；导演台 addon 形态后置；Agent stdio shim 未开工），尾注去状态取值行；设置页行补「外部提供方按家拆 tab / 关于档版本更新」现状；开发命令删 parity.mjs 死代码（退役参照栈留档，移 PROGRESS）；新增「更新」段（指向 docs/INSTALL.md）；「事实」改「相关文档」；跨档引用同步（AGENTS.md / CONTRIBUTING 双语 / 铁律 3 / migration-plan.md「模块状态表」→「模块与能力表」）。
  2. **本地路径改 GitHub 链接**：`studio/docs/isolation.md`（代码位置行：原版 → GitHub、本项目 → 本仓）、`studio/docs/migration-plan.md`（源 → GitHub、目标 → 本仓）、`studio/scripts/import_prompts.ps1`（用法示例去盘符）。原版仓 `neoneo-ai/comfyui-neo-studio` 实存已核（公开）。
- **判据结果**：纯文档、无 app 改动；studio/README 无残留 `F:\` / `D:\` 本地路径（0 处）；模块表 29 行全为 2 列（模块 → 能力）、状态词残留 0（导演台行内 `poll|result` 在反引号内不裂格）；目录表 / 三层结构表完好。PROGRESS / reports 属归档证据（豁免）保留历史路径。
- **产物文件**：`studio/README.md`、`studio/docs/isolation.md`、`studio/docs/migration-plan.md`、`studio/scripts/import_prompts.ps1`、`studio/PROGRESS.md`。
- **下一步**：提交 / push（纯文档，不前移 tag）。

## 2027-01-01 · 文档优化轮：README 用户面快速开始 + 功能清单、INSTALL 更新机制说明（双语）

- **背景**：仓库转公开后按公开仓视角审文档。README 偏开发 / agent 视角（缺最终用户「能做什么 / 快速开始」）；INSTALL 缺刚上线的「更新」机制说明（UI 轮（六）加的 host 驱动更新没进文档）。
- **做了什么**：
  1. **README 双语**：加「能做什么」（出图 / 出片 / 批量 / 画布故事板 / Agent / 模型库 / LLM 链 / 形态八条）+「快速开始（最终用户）」五步（下载 → 运行（SmartScreen 绕行）→ 首跑引擎环境 → 模型根 → 出图出片）；安装包名去硬编码 `Neo Studio_*_x64-setup.exe`（防过期）。
  2. **INSTALL 双语**：加「更新」段（检查更新 / 壳内静装重启 / 浏览器交系统浏览器 / 启动静检；仓库公开后无需 token、私有仓需 `NEO_GITHUB_TOKEN`；更新只换程序文件，`data/` 与模型根不动）；安装包名去硬编码。
- **取证（链接与承诺核验）**：`docs/third-party-providers.md` 与 `web.md` 实存于 `studio/docs/`（studio/README 相对链接正确；设置 UI / tela remedy 的「docs/…」措辞略缺 `studio/` 前缀——散文指引非断链，低优先未动）；便携 `启动说明.txt` 实存（build.ps1:340 生成，INSTALL 承诺落实）。
- **判据结果**：纯文档、无 app 改动；双语镜像同轮更新（README / INSTALL 主档 + 镜像）。
- **产物文件**：`README.md`、`README.en.md`、`docs/INSTALL.md`、`docs/INSTALL.en.md`、`studio/PROGRESS.md`。
- **下一步**：提交 / push（纯文档，不前移 tag）。

## 2026-12-31 · UI 轮（六）：版本更新机制（host 驱动，查新 → 下载 → 壳内静装 → 重启）

- **背景**：用户问「是不是还没有版本更新机制」——确认没有（无 updater 插件、无检查代码、release.yml 只建 Release 不带更新 feed）。要有更新机制，参照桌面版「查新 → 下载 → 装 → 重启」。
- **为什么 host 驱动（不是 tauri-plugin-updater）**：仓库当前私有 —— updater 插件用裸 HTTP 拉 latest.json 与 asset（无 token），私有仓 404。host 侧可带凭据（`NEO_GITHUB_TOKEN`，凭据类走环境变量、不进参数面，与 AGENTS 口径一致），公开仓无 token 也照查；检查失败一律显式码（update_repo_unreachable / update_check_failed / update_asset_missing / update_download_failed），不静默。
- **做了什么**：
  1. **host 核心 `core/update.ts`**：`checkUpdate`（查 GitHub releases/latest、与 `APP_VERSION` 比 semver、缓存 1 小时、force 破缓存）、`compareSemver`（纯函数）、`downloadInstaller`（流式落 `<TEMP>/neolab-update/`、进度内存态、幂等不叠发）、`resetUpdateState`（判据缝）。
  2. **host 路由 `plugins/update.ts`**：GET `/studio/update`、GET `/studio/update/progress`、POST `/studio/update/install`（不 await 装完，进度走 GET 轮询；已是最新 / 无安装包资产显式 409）。挂进 app.ts。
  3. **壳命令 `spawn_update_wrapper`（lib.rs）**：安装编排为什么在壳不在 host —— host 是 sidecar 挂进 KILL_ON_JOB_CLOSE 的作业，应用退出时 host 与引擎全收，host 拉起的壳会被 job 连坐杀掉、等不到应用退出。壳（NeoStudio.exe）不在 job 里，它拉起的壳存活：等本进程退出（`std::process::id()`）→ 静装（/S）→ 重启新 exe。进 invoke_handler + shell.toml + ACL 判据（三来源全放行）。
  4. **web `lib/update.ts`**：「关于」档更新段（检查钮 / 状态行 / 下载进度条 / 更新钮）；桌面壳走「下载 → 轮询 → spawn_update_wrapper → quit」，浏览器直连走「交系统浏览器下安装包手动装」；启动静检 `maybeToastUpdate`（有新版本落一条 toast 指路，离线静默）。engine.ts 加 updateCheck / updateInstall / updateProgress（挂 `studio` 对象，/studio/* 路由）。
- **判据结果**：host 672/672（新判据 +9：semver 比对 / release 解析 / has_update / 404 显式码 / 网络失败显式码 / 缓存命中 / 流式下载翻 done / 无资产显式码 / 装中幂等不叠发）+ typecheck 零错；web typecheck 零错、test:js 全绿（i18n 2223 项全覆盖 +15 新 EN 条目、ui 49 条）、vite build 绿；cargo 15/15（`spawn_update_wrapper` 三来源 ACL 全放行、app manifest 生成）。
- **产物文件**：`studio/host/src/core/update.ts`、`studio/host/src/plugins/update.ts`、`studio/host/src/app.ts`、`studio/host/tests/update.test.ts`、`studio/desktop/src-tauri/src/lib.rs`、`studio/desktop/src-tauri/permissions/shell.toml`、`studio/desktop/src-tauri/src/shell_acl_tests.rs`、`studio/web/src/lib/update.ts`、`studio/web/src/engine.ts`、`studio/web/src/views/settings.ts`、`studio/web/src/main.ts`、`studio/web/src/lib/i18n-en.ts`、`studio/web/src/styles.css`、`CHANGELOG.md`、`CHANGELOG.en.md`、`studio/PROGRESS.md`。
- **下一步**：提交 / push / tag `v0.1.0` 前移 → release.yml 重跑 → 装机位升级（用户在「关于」档验检查 / 更新；私有仓无 token 时显式报 update_repo_unreachable 属预期）。

## 2026-12-31 · UI 轮（五）：设置外部提供方按家拆 tab + 引擎环境装中进度条

- **背景**：用户报两件事 —— ① 设置「外部提供方」太复杂（六格 + 状态行 + 进程控制堆成一摊），应按提供方单独设置，参考预设引导页的 tab 形式；② 引擎环境安装要有进度条，参考 Unsloth 桌面版安装/更新设计。
- **做了什么**：
  1. **按家拆 tab**：设置「外部提供方」面板加 `ns-guide-tabs` / `ns-guide-tab` 页签条（tela / ComfyUI，与预设引导页步内 tab 同一形态），各 tab 吃共用件拆格档 `providerSettingsForm(cur, only)` —— 只摆那家的格、保存只写那家的键；状态行按 `only` 过滤（每档只说自己那家，别家状态不再噪声）。许可红线段恒摆 tab 下（两家共用）。
  2. **进度条（分段口径）**：host `engine_env.ts` 加五段进度（base → venv → torch → deps → finalize）：`EngineEnvProgress`（stage / index / total / started_at / detail），`setStage` 段边界落账，`pushLine` 捕 pip 明细尾（Downloading / Using cached / Installing collected packages / Successfully installed 四类）；状态加 `progress`（内存态，落定清空）。web 弹窗加真进度条（填充 = 已完成段 / 总段）+ 段名人话（i18n 查表）+ 已用时长 + pip 明细尾；非 installing 态整条藏。
  3. **取证（为何不假造百分比）**：pip 管输出口径探针（pip 26.2.1，`2>&1` 管输）—— 只有 `Downloading X (Y)` 干净行、无字节级百分比 → 进度条走分段口径，段序号如实、不插值不假造（诚实账；字节级监控留作后续）。
- **判据结果**：host 663/663（新判据 +1：分段进度如实上账 —— torch 段 index=2 / total=5、detail 捕到 torch 下载行、started_at>0、落定后 progress 清空）+ typecheck 零错；web typecheck 零错、test:js 全绿（i18n 2208 项全覆盖 +6 新 EN 条目）、vite build 绿。
- **产物文件**：`studio/host/src/core/engine_env.ts`、`studio/host/tests/engine_env.test.ts`、`studio/web/src/engine.ts`、`studio/web/src/lib/engine-env.ts`、`studio/web/src/lib/i18n-en.ts`、`studio/web/src/styles.css`、`studio/web/src/views/settings.ts`、`studio/web/src/lib/provider-settings.ts`、`CHANGELOG.md`、`CHANGELOG.en.md`、`studio/PROGRESS.md`。
- **下一步**：提交 / push / tag `v0.1.0` 前移 → release.yml 重跑 → 装机位升级（用户在桌面壳验证新界面与进度条）。
- **补记（7ffd8c2）**：拆 tab 初始态修正 —— 建完两家 body 后先收第一档（`select(PROVIDER_TABS[0])`）：此前 `hidden` 只在点 tab 时才设，初始两家设置叠着摆（用户报「初始还是有两家的设置」）。判据钉进 `ui.test.mjs`（初始收第一档 + 状态行只说自己那家）。

## 2026-12-31 · v0.1.0 发布工程收口（四）：桌面壳破图——直链双 `?` 把 mode 粘死
## 2026-12-31 · v0.1.0 发布工程收口（四）：桌面壳破图——直链双 `?` 把 mode 粘死

- **背景**：用户报「引擎起来了，但进入绘图看到一张破图」。取证：产物文件本身健康（像素统计亮底+结构）；媒体路由直取 200；**带 token 的直链才破** —— `assetUrl` 等三处把 `q(...)` 与 `qs()` 拼接，两个 `?` 使第二个落进查询串，`mode=file?neo_token=…` 粘死末位参数 → 媒体路由 mode 校验不过 → 400 → `<img>` 破图。桌面壳有 token 故中招；浏览器直连无 token 故此前未暴露。
- **做了什么**：直链拼串抽纯逻辑层 `web/src/lib/asset-urls.ts`（token 折进 params，恒一个 `?`；与 prompt-urls 同理由：判据可在 Node 跑）；engine.ts 改 import + re-export，token 注入同步 `setAssetUrlToken`；判据 `tests/js/asset-urls.test.mjs`（单 `?` / mode 不粘 / 空参数不带 / 无 token 不带 / 配方同口径）。
- **判据结果**：web typecheck 零错；test:js 全绿（asset-urls: ok，i18n 2202 项全覆盖）；vite build 绿。复现账：畸形查询串（`mode=file?neo_token=…`）对真机宿主取回 400 `media_mode_required`，修后口径 200。
- **产物文件**：`studio/web/src/lib/asset-urls.ts`、`studio/web/src/engine.ts`、`studio/web/tests/js/asset-urls.test.mjs`、`studio/web/package.json`、`CHANGELOG.md`、`CHANGELOG.en.md`、`studio/PROGRESS.md`。
- **下一步**：提交 / push / tag `v0.1.0` 前移 → release.yml 重跑 → 装机位升级（web/dist 换新）。

## 2026-12-31 · v0.1.0 发布工程收口（三）：桌面快捷方式 engine_spawn_failed 根因与自愈修复

- **背景**：用户报「桌面快捷方式打开显示 engine spawn failed」。
- **根因链（真机取证）**：快捷方式指向模拟安装残留（`%TEMP%\kilo\user-sim-nsis-…`）；该安装 `runtime\python` 的顶层件（exe/dll）在 17:24:37 被系统性清掉（Lib/Scripts 幸存；回收站空 = 永久删除；Defender 无当日记录——清理/维护事件，未定论）；engine-env 的 venv `pyvenv.cfg home` 指向被清基底 → venv 解释器报 `No Python at …`（exit 103）→ `engine_spawn_failed`。同事件波及全部 CPython 目录（含构建注册落点 `pybundle-probe\pyfull`）。另查得本机 3.13 launcher 压 3.12 安装器（Downgrade → no-op），构建钉版 3.12.10 在本机装不动。
- **做了什么**：
  1. **自愈判据（host）**：`probeInterpreter` 实跑探测（缓存按 path+mtime）——解释器在盘跑不动 = `engine_env_python_broken`；`pyvenv.cfg` 版本对账——基底升级致错位（cp312 轮子跑 3.13 → torch 载不动）= `engine_env_version_mismatch`；两者都落 failed + setup 重试档（基底候选链换可用 Python 重建）。判据 +2（662/662）。
  2. **构建钉版 3.12.10 → 3.13.15**（对齐系统 launcher 档；本机注册落点兜底即系统 Python313 树，能力闸过）。
  3. **用户侧**：新构建静装到稳定位 `%LOCALAPPDATA%\Programs\Neo Studio`（/D 强制；NSIS 升级会认旧落点，默认位覆写回了 TEMP——已纠）；桌面快捷方式随之指向稳定位；TEMP 模拟残留全清。
- **判据结果**：稳定位用户模拟 PASS（首跑 setup installed（3.13 基底）→ 引擎自动恢复 ready → krea2 出图 succeeded → × 退出干净）；host 662/662 + typecheck 零错；构建链绿（NSIS 51.2MB 自含 + 便携 77.1MB）。
- **产物文件**：`studio/host/src/core/engine_env.ts`、`studio/host/tests/engine_env.test.ts`、`studio/packaging/build.ps1`、`CHANGELOG.md`、`CHANGELOG.en.md`、`studio/PROGRESS.md`。
- **下一步**：提交 / push / tag `v0.1.0` 前移 → release.yml 重跑（核验附件与 notes）。

## 2026-12-31 · v0.1.0 发布工程收口（二）：英文文档入口 + 打包实件用户模拟验证（四条缺口修复）

- **背景**：用户反馈两件事 —— 英文文档入口看不到；需要用打包的文件模拟用户做测试验证。
- **做了什么**：
  1. **英文入口**：六份文档（README / CHANGELOG / INSTALL 中英对）头部加语言行（`**中文**（本文）· **English**: …`），入口摆在最显眼处。
  2. **用户模拟判据**：`scripts/smoke_user_first_run.ps1` —— 拿打包实件（便携 zip / NSIS 安装器 / 裸 exe）走真用户路：解包/静装 → 起 exe → 主页面就绪 → 首跑引擎环境 setup（UIA 点钮，不绕 API）→ 引擎恢复 → 出图一发 → × 退出干净。宿主端口从壳握手文件读。
  3. **模拟暴露的四条缺口（全修）**：
     - ① **setup 装好后引擎不自动重试**：`recoverEngineAfterSetup`（failed → restart）补在 setup 路由落定处；根因是 `restart()` 复用 boot 时解析的旧解释器 —— `EngineLinkOptions.pythonConfigured` + restart 重解析（监控页重启按钮同受益）。
     - ② **BOM 配置被静默丢**：外部工具（PS 5.1 `Set-Content -Encoding UTF8`）写的 `studio_config.json` 带 BOM，`paths.readJson` 与壳 `studio_config()` 都炸 → 两侧剥 BOM（与 `fsutil.readJson` 同口径），不静默丢整份配置。
     - ③ **壳的根缺省钉死盘符**：模型根 `F:\models`、引擎根 `D:\Work\projects\neolab\engine` —— 改空串缺省，宿主侧派生接住（模型根 = 安装目录同级 `models/` 自动建），与全仓可移植口径一致（paths.ts 2026-12-29 立的口径，壳是漏网）。
     - ④ **NSIS 不自含**：exe 独件，host/ 靠编译期开发路径兜底（用户机上断）—— Tauri `resources` + build.ps1 staging 先行（`nsis-staging/` 一份资产喂两种形态：NSIS resources + 便携组装），NSIS 2.3MB → 50.2MB 自含。
  4. **文档同轮**：INSTALL.md/.en 修口径（装好自动命中 + 引擎自动重试不必重启；解释器链全序）；CHANGELOG.md/.en 补壳缺省 / 自动重试 / NSIS 自含三行；web 装好文案改「正在接上新环境（无需重启应用）」+ i18n。
- **判据结果**：**用户模拟便携 PASS**（zip 解到全新目录 → setup installed → 引擎自动恢复 ready（无 GAP）→ krea2 出图 succeeded 落盘 → × 退出残留 0）；**用户模拟 NSIS PASS**（静装自含 → 同全链过）；**最终证据：GitHub Release 下载实件的用户模拟 PASS**（Release 附件 NeoStudio-portable.zip 76.8MB 下载 → 同全链过）；host 660/660（restart 重解析判据 + BOM 判据 + recoverEngineAfterSetup 判据）+ typecheck 零错；cargo 15/15（BOM 判据）；web typecheck / test:js（i18n 全覆盖）/ vite build 绿。NSIS 静装竞态（installer 退出后文件仍在落）→ 判据改落定等待（exe + uninstaller + host.js 齐才往下走）。tag `v0.1.0` 前移至 `231b8c4` → release.yml 重跑（幂等更新）→ Release 附件更新为 NSIS 49.8MB 自含 + 便携 76.8MB，notes 7107 字符（含壳缺省 / 自动重试 / NSIS 自含三行）。
- **产物文件**：`README.md`、`README.en.md`、`CHANGELOG.md`、`CHANGELOG.en.md`、`docs/INSTALL.md`、`docs/INSTALL.en.md`、`studio/scripts/smoke_user_first_run.ps1`、`studio/host/src/core/{engine_env,engine_link,paths,fsutil}.ts`、`studio/host/src/plugins/engine_env.ts`、`studio/host/src/host.ts`、`studio/host/tests/{engine_env,engine_link,paths}.test.ts`、`studio/desktop/src-tauri/src/lib.rs`、`studio/desktop/src-tauri/tauri.conf.json`、`studio/packaging/build.ps1`、`studio/.gitignore`、`studio/web/src/lib/{engine-env,i18n-en}.ts`、`.github/workflows/release.yml`、`studio/README.md`、`studio/PROGRESS.md`。
- **下一步**：无（v0.1.0 发布收口，用户模拟三形态全过）。后续候选不变：CI host-tests 跨平台判据修；故事板 parity A/B 与 P2.7 双 provider 判据回原机器跑；`gpu_accept_vdn.json` 重跑补档。

## 2026-12-31 · v0.1.0 发布工程收口（一）：文档/许可/CHANGELOG/英文镜像 + A1 随包引擎分发

- **背景**：v0.1.0 发布计划（`.kilo/plans/1798689632974-v0.1.0-release-plan.md`）第 1–2 节 —— 文档与许可补档、双语镜像（B 口径）、随包引擎环境分发（A1）。
- **做了什么**：
  1. **文档收口**：仓库根补 `LICENSE`（Apache-2.0 全文，与 README / engine README / pyproject 声明一致）+ `CHANGELOG.md` / `CHANGELOG.en.md` / `README.en.md`（镜像头部写「改中文用户面文档同轮改镜像」约定，与主档互挂链）+ `docs/INSTALL.md` / `docs/INSTALL.en.md`（最终用户安装指南：系统要求 / NSIS 与便携两形态 / 首跑引擎环境流程 / 模型根 / SmartScreen 绕行 / Web 端）；根 README 挂链。
  2. **engine_api.md 矛盾修**：VDN R3 GPU 验收改「已跑」（overall=true 4 腿，归档 `reports/index.md`），R4 三项（50 步 stage-b / ref2va 锚点质量 / int8 branch）标「未接」；`gpu_accept_vdn.json` 全仓核实不在（glob + `git ls-files` 均无）→ `reports/index.md:44` 注明「未入库，重跑补档为发布后待办」，不留悬空引用。
  3. **A1 打包链（build.ps1）**：随包 `engine/src` + `engine/pyproject.toml` + `constraints/gpu-deps.txt` → `<portable>/engine/`（对齐 `paths.ts` `engineSrcRoot()` 随包兜底）；随包 `runtime/python/`（可移植 CPython 3.12.10，完整安装器静默装目录 —— embeddable 缺 `venv` 模块被能力闸实跑拦下）；能力闸 = `--version` ≥3.10 + venv 创建 + venv pip 实跑，不载不随包；`-PythonSrc` 参数可钉打包机现成 CPython 安装目录；`启动说明.txt` 中英双语（Node/Python 随包 + 首跑 setup + SmartScreen）；控制台输出转英文 ASCII（碰到谁改谁）。
  4. **A1 宿主侧（host）**：`core/engine_env.ts` setup 状态机（missing / installing / installed / failed 四态；失败码 `engine_env_python_missing` / `engine_env_venv_failed` / `engine_env_constraints_missing` / `engine_import_failed` 显式可重试；半成品清掉重装；torch 走 CUDA 通道与 `setup_venv.ps1` 同配方）；`resolvePython` 加自动探测档（env > 设置键 > `<数据根>/engine-env` > 仓库 .venv > PATH，只加不改序）；路由 `GET/POST /studio/engine-env`；web 开机门 `lib/engine-env.ts`（missing/failed 摆 setup 入口弹窗，装中轮询进度，不自动装、不吞码）+ i18n 词条。
  5. **打包判据**：`scripts/smoke_package.ps1`（便携结构 11 项 + 随包 python/node 能力闸复跑，纯 ASCII）。
  6. **发布通道**：`.github/workflows/release.yml` —— `v*` tag push 触发 → build.ps1 打包 → runner 内置 gh 建 GitHub Release（NSIS + 便携 zip 附件；release notes = CHANGELOG 0.1.0 条目双语同文，中英两段逐字提取 + SmartScreen 绕行说明，B1 口径）。build.yml 不动。
- **判据结果**：host 全量 657/657 passed（新增 `engine_env.test.ts` 7 枚：四态 + 装中守卫 + 失败重试清半成品 + resolvePython 链序；`paths.test.ts` 加 tokenizer 供应位判据 1 枚）；host typecheck 零错；web typecheck 零错；web `test:js` 全绿（i18n 闸 2202 项全覆盖新词条）；web vite build ok；build.ps1 语法 parse 零错。**A1 打包真机验证已跑**：build.ps1 全链通过（NSIS 2.28 MiB + 便携 75.6 MB；runtime/node.exe v24.14.0 能力闸过；runtime/python 3.12.10 venv+pip 闸过；engine/src + pyproject + gpu-deps 随包）；smoke_package PASS；smoke_desktop_quit PASS（UIA 树里见「安装引擎环境」钮——首跑门在打包形态生效）；首跑 setup 真跑（missing → installing → installed，torch 2.16.0+cu132 CUDA 可用、neolab 指随包源码）；重启后引擎 4.7s 就绪（resolvePython 命中 engine-env）；krea2 出图一发 succeeded（产物落 portable/data/output）。**真跑中暴露并修掉一条**：krea2/qwen21/H3 的 tokenizer 走 `NEO_TE_TOKENIZER`（引擎 knobs 在册的机器供应位），宿主从不搬运 → 出图显式 FileNotFoundError；`applyEngineEnv` 加文件判定的搬运档（<模型根>/tokenizers/ 下 vocab.json+merges.txt 目录，不写家族知识；钉了不覆盖；找不到不设、引擎显式拒）。
- **存量红两条（真跑暴露，非本次改动引入）**：smoke_web「GET / 静态首页 no-store」判据钉死 `Cache-Control` 大小写、Fastify 线上发小写 → 判据改大小写不敏感（已修）；smoke_m9 判据 5 期望出图/作业失败、引擎解析期对缺 LoRA 件显式 `model_not_found`（`_check_lora_files` 执法）→ 判据认「出图或报内核的码」两条出口（已修）；smoke_m9 判据 8 要产物根有图片行（merge-plan P3 发现 3 既有缺陷）→ dev 数据根种一张图过判（脚本不动）。
- **产物文件**：`LICENSE`、`CHANGELOG.md`、`CHANGELOG.en.md`、`README.en.md`、`README.md`、`docs/INSTALL.md`、`docs/INSTALL.en.md`、`engine/docs/engine_api.md`、`engine/reports/index.md`、`studio/packaging/build.ps1`、`studio/host/src/core/{paths,engine_link,engine_env}.ts`、`studio/host/src/plugins/engine_env.ts`、`studio/host/src/app.ts`、`studio/host/tests/{engine_env,paths}.test.ts`、`studio/host/tests/helpers/tmp.ts`、`studio/web/src/{engine.ts,main.ts,lib/engine-env.ts,lib/i18n-en.ts}`、`studio/web/src/styles.css`、`studio/scripts/{smoke_package.ps1,smoke_web.py,smoke_m9.py}`、`studio/README.md`、`studio/PROGRESS.md`、`.github/workflows/release.yml`。
- **验收跑（任务 4）判据结果**：全 lane 重跑 —— 引擎 fast lane 1078 passed / 90 skipped（exit 0；124 deselected = GPU 窗 NO-GO）；`check_deps_sync.py` exit 0；host 657/657 + typecheck 零错；web typecheck 零错 + vite build + `test:js` 全绿；p0_smoke PASS；dev-web 三条冒烟 web=0 / m9=0 / pair=0（m9 的 7 条 GPU 判据按闸跳过属正常）。四条真机手动判据：
  - ① **agent 循环真机 GPU —— PASS**（会话 865dcff6：技能装载 → 乱码问清（ask A/B/C/D 四选一）→ 预检 negative_cfg 能力位明账不静默 → `studio_gen_image` 作业 9296cdc3 succeeded（krea2 int8 512x512 4 步）→ 产物落 data/output → finish 摘要如实；LLM 窗口让卡正常；「本轮无视觉评估（端点未声明视觉能力）」不假装看过）。
  - ④ **LLM 溢出压缩真长会话观察 —— PASS**（同会话 8 发累积超携带上限 → `context_compacted=True`，超限丢条压成 398 字符摘要、marker 落会话日志 `context_summary`，会话续跑正常；strata 上下文 512k，run 级主动压缩阈值未在本会话触及，会话级携带上限 60k 字符触发即观察点）。
  - ② **故事板 parity A/B —— 本机阻塞**：源端桌面（`F:\comfy\Comfyui-WF-2026.8.8\ComfyUI-Neo-Studio`）不在盘；`D:\Work\AiStudio\StableStudio` 为未配置 yarn 源码。判据留原机器 / 后续。
  - ③ **P2.7 外部提供方各一发 —— 本机阻塞**：`tela.exe` 不在（缺省 `%LOCALAPPDATA%\tela\bin\tela.exe` 无件）；三套 ComfyUI（windows_portable 0.18.2 / `D:\Work\ComfyUI` 0.19.1 / ComfyUI_Neo 0.18.2）都无 `MiniMaxH3ImageToVideo` 节点（台架基线件也不在 `D:\Work\ComfyUI\models`）。判据留原机器 / 后续。
- **发布核验（任务 5）**：commit `0a6ee2e`（29 文件 +1815/-68）→ push main → 注记 tag `v0.1.0` → release.yml 绿 → GitHub Release「neolab v0.1.0」published：附件 NSIS `Neo.Studio_0.1.0_x64-setup.exe` 2.4MB + `NeoStudio-portable.zip` 80.5MB；notes 6116 字符双语同文（中文段 + 英文段 + SmartScreen 绕行说明），CHANGELOG 0.1.0 条目逐字提取。
- **CI 存量红落账**：build.yml host-tests 自 2026-12-26 起连红（2a18aa7 / 7e6e281 / 073790f 三连，非本次引入）：Windows 路径字面量判据在 Linux runner 炸（`media_dirs_cloud.test.ts:32` 的 `E:/elsewhere/...`、`model_families.test.ts:60` 的 `d:\work\projects`、`llm_window.test.ts:870`）；web-build 绿、desktop-windows skipped。留专项修（非本次发布工程范围）。
- **下一步**：无（v0.1.0 发布收口）。后续候选：CI host-tests 跨平台判据修；故事板 parity A/B 与 P2.7 双 provider 判据回原机器跑；`gpu_accept_vdn.json` 重跑补档。

## 2026-12-26 · 全参考复跑收口：LLM 上下文管理 + dry_run 视频解析修复 + 会话记录媒体显示 + 故事板参考连线口径

- **背景**：全参考模式（ref2va）复跑最近一条 agent 会话，露出三层问题 —— ① LLM `max_tokens` 缺省 2048，推理模型思考吃掉 ~1551 token，`canvas_save` 的大 JSON 截断半路（Unterminated string）；② 引擎 `dry_run` 视频腿 `KeyError: 'lora'`（预检 500、实际生成 succeeded）；③ 会话记录里 `studio_media_take` 只有坐标与一墙原文 JSON，看不出取的是哪条媒体。另：故事板画布的参考连线画成了故事板的输出（sb → ref → frame）。
- **做了什么**：
  1. **LLM 上下文管理**（host）：`max_tokens` 改可空（null = 不发该键、服务端自决；配置面 / 设置页 / 类型同口径）；`estimateTokens`（字符/4）+ `contextLimitOf`（`/v1/models` 带缓存）+ `isContextOverflowLlmError`；loop 侧 Kilo 式两路 —— 主动压缩（旧段送摘要、保系统位 + 近 6 条）+ 被动溢出重试；`parseActionJson` 重写为字符串感知括号配对 + 配平修复（先直解，解不出再修）。
  2. **引擎 dry_run 修复**：`_resolved_view` 的视频分支被尾部分支 `v["lora"]` 覆写（视频视图无 lora = KeyError），中间还楔着一段读作用域外 `payload` 的 batch_image 残块；`_resolve` 缺 batch_image 分支。还原 if/elif 链 + 补分支，新增两枚回归判据。
  3. **会话记录媒体显示**：`toolFeedArtifacts` 认素材行结果（take / upload 交回 assetRow）→ `id` 坐标进缩略图条；`isMediaCoord` + 根感知直链（素材坐标任意根走素材路由，裸名 / 绝对路径走产物路由）。
  4. **故事板技能口径**：参考是故事板的**输入**不是输出 —— 与提示词同列摆上游，连线只一条 ref → sb（与 prompt → sb 同形），不连 ref → frame，后续列不右移；`shotsRaw` 改可选（原文已在会话账里，照抄只把载荷翻倍）。存量画布 `canvas-1a2b103eb72` 连线同口径修正（ref1 移提示词列、c-ref1-sb1）。
  5. **测试抖动修复**：providers / agent_tools 的外发判据挂在真 strata 上 —— 收窗的 fire-and-forget 预热（strata loading）让 `/unload?wait=30` 逐轮 409 busy 重试到 180s 截止、撑爆测试超时，模块级闸又没放（下一枚判据 409 顶替 503）。不考窗接线的两枚判据钉 `llm_window: off`。
- **判据结果**：引擎 fast lane 1204 passed（含两枚新 dry_run 回归）；host 全量 633/633 passed（首枚全绿，原 providers ×2 + agent_tools ×1 抖动清除）；web `test:js` 全 ok（含素材行缩略 / isMediaCoord 两枚新判据）+ typecheck 过；host typecheck 过。全参考复跑 run `7ad62736` succeeded：画布 `canvas-1a2b103eb72`（三行故事板 + qwen21 参考分镜图 ×3 + minimax_h3 ref2va 成片 ×3，480×832 / 124 帧 / 步数不传）。引擎重启后 `dry-run?kind=video` 实机 200（detail 全视频账）。
- **产物文件**：`studio/host/src/core/llm.ts`、`studio/host/src/core/agent/loop.ts`、`studio/web/src/{engine.ts,ui.ts,lib/llm-settings.ts,lib/llm-view.ts}`、`studio/web/src/lib/agent-view.ts`、`studio/web/src/views/agent.ts`、`studio/web/tests/js/agent.test.mjs`、`studio/host/tests/{llm,agent_loop_http,agent_tools,providers}.test.ts`、`engine/src/neolab/core/api.py`、`engine/tests/test_engine_api_schema.py`、`studio/skills/presets/storyboard_craft/skill.md`、`studio/PROGRESS.md`。
- **下一步**：溢出压缩目前只有假端点判据，真实长会话的压缩效果待真机观察；batch_image 页内入口（上条遗留）未动。

## 2026-12-26 · 图像批前端接线：`studio_gen_image_batch` 改单条 `batch_image` 作业

- **背景**：引擎已支持 `batch_image`（`POST /engine/image/batch`），但宿主图像批仍是 N 发 `image/generate` 拆作业；loop 展开只认 `shot.mp4`，图像批的 `shot.png` 会掉产物引用。
- **做了什么**：`runBatchGen` 图像腿改为一条 `batch_image` 作业（`prompts[]` + 逐发 `seeds[]`，seed 未钉逐发滚真种子，钉了全批共享），与视频批同口径窗口收账；`loop.ts` 批展开同时认 `mp4 / png / continuation_record.chain_full.mp4`。
- **判据结果**：host `npm run typecheck` 通过；`agent_loop.test.ts` 新增「batch_image 只轮一次、png 逐发回喂、record.artifacts 为媒体 id」判据，33 passed。全量宿主测试 2 个 providers 失败（409 vs 503）在 HEAD 同存，属并发隔离存量问题，非本改。
- **产物文件**：`studio/host/src/core/agent/tooldefs/gen.ts`、`studio/host/src/core/agent/loop.ts`、`studio/host/tests/agent_loop.test.ts`。
- **下一步**：Web 生图页仍是单提示词表单，没有批量入口；如要直接页内批量，另立 UI 改动。

## 2026-12-25 · 批量出片 `batch_video`：一作业 N 发（TE 一次 / DiT 全程驻留 / settle 一次）+ 逐段首尾帧与参考面

- **背景**：故事板连发——同一 DiT + 同一 TE、逐段换提示词（首尾帧 / 参考面也逐段不同）。逐发
  每发重走条件阶段（TE 升回/重读）、解码前散 DiT、下一发再升回、每发各 settle——来回装载是主浪费。
  用户口径：批量共享参数、逐发只变 prompts；首尾帧每段不一样、全参考可保持一致。
- **做了什么**：
  1. **引擎批作业**：`core/schema.py` `BatchVideoRequest`（`prompts[]` 1..8，`prompt` 与 `prompts`
     互斥；`seeds[]`/`first_frames[]`/`last_frames[]` 逐发位；`ref_images/ref_videos/ref_audios`
     收扁平共享或嵌套逐发组）；`core/{jobs,api,server}.py` kind `batch_video` +
     `POST /engine/video/batch` + `run_batch_video`；`core/batch.py` `BatchRunner`——条件批（条件角色
     装一次 → 逐条调家族 `condition` → 条件缓存逐条写满 → 条件塔落档一次）→ 采样批（DiT 装一次
     **全程驻留**、逐条采样潜变量落宿主、LoRA/插件批级 apply/release 一次）→ 解码批（DiT 只散一次、
     VAE 装一次、逐条解码写盘、逐条判据独立一败不砸整批）→ settle 一次。`validate_video` 嵌套感知
     （逐发参考面上限逐组查、不拿发数顶替）。
  2. **宿主接线**：`runBatchGen` 视频改投单条 `batch_video` 作业（逐发种子与 N 发口径一致）；
     `loop.ts` 批作业展开成逐发 shot 回喂（只轮询一次）；`MATERIAL_PATH_KEYS`+`withMaterialPaths`
     支持嵌套/逐段锚点解析；`materialVaeRoles`/`withVideoModeFields`/`hasVideoMaterial` 认逐段锚点；
     工具面加 `first_frames[]`/`last_frames[]`、`ref_*` 支持嵌套。素材是媒体路径、不进会话缓存键
     （逐段换素材不逐出）。
  3. **对比脚本**：`scripts/harness/batch_vs_sequential.py`（批 vs 逐发，两侧独立冷会话引擎、
     不同提示词避免 embeds 缓存串味）。
- **判据结果**：
  - 引擎 fast lane **1174 passed**（新增契约 20 + 批编排 7；6 failed 为存量环境账——缺权重文件，
    `git stash` 对照确认与本次无关）；架构守卫 R1–R8 全过（`batch.py` 家族中立）。
  - 宿主 vitest **625 passed**（新增批展开 + 逐段素材回归；2 providers 为并发 flaky，单独跑
    43/43 过）；typecheck 零错。
  - **GPU 真机对比**（3 发、8 步、480×256×22、int8）：干净环境（Strata 关）逐发 131.26 s vs
    批 51.55 s → **快 2.55×、省 79.71 s**；settle 3→1、升回 5→2、TE 磁盘装载 2→1、3 发全出片。
    带 Strata 一轮 121.79 s vs 59.26 s → 2.05×、省 62.53 s。
  - **关键真机账（RAM 闸逼 TE 重读、批路径免疫）**：逐发路径 TE 被磁盘逐发重读——**不是驻留政策
    卸的、也不全靠 Strata，是宿主内存容量逼的**：`te_residency="cpu"` 把 TE（25.26 GiB）pinned 常驻
    宿主，紧接着装 DiT（20 GiB）时宿主只剩 15 GiB → `paged` → `_host_ram_gate` `yield_release`
    把 TE 放掉 → 下一发磁盘重读 TE（23.1 s / 14.1 s）。关 Strata 只腾 ~12 GiB，TE(25)+DiT(20)=45 GiB
    本身顶穿宿主内存、**闸照触发**（h3 大模型内生矛盾）。批路径免疫：条件批一次装 TE 编完全部，
    装 DiT 时宿主剩 21 GiB `headroom +1584 paged=False` → 闸不触发、TE 不必逐发重读。
- **产物文件**：`engine/src/neolab/core/{batch,api,jobs,schema,server}.py`、
  `engine/tests/{test_batch_video,test_batch_runner}.py`、`engine/tests/test_architecture.py`（R4 白名单）、
  `engine/scripts/harness/{batch_vs_sequential,batch_video_smoke}.py`、`engine/docs/engine_api.md`、
  `studio/host/src/core/agent/tooldefs/gen.ts`、`studio/host/src/core/agent/loop.ts`、
  `studio/host/tests/{agent_tools,agent_loop}.test.ts`；证据档 `engine/reports/engine-core/batch-video.md`
  + `reports/Batch_vs_sequential.json`（干净轮账本，verdict 全绿）。
- **下一步**：图像批量仍走 N 发（无 `batch_image` kind、优先级低）；批路径暂不支持 `two_pass`
  （显式拒、拆单发）；逐发 TE 编码仍是 N 次独立前向（未拼成单次批前向——拼批可再省条件段，
  需家族 `condition` 钩子支持多 prompt）。

---
## 2026-12-25 · 引擎重启后数据缝停死端口 + 任务账挂「运行中」：runHooks 摘钩子与落定收陈旧态

- **背景**：用户两问 —— ① 「不是默认就使用 pika Lora 加速 8 步的么」（出片默认没落出厂配对，
  跑了 20 步）；② 「监控里面不应该有多个运行中」（监控同时挂多枚运行中）。真机排查：引擎经
  监控页重启换端口后，`studio_gen_video` 报 `fetch failed`（MCP -32603）、`/studio/models` 500、
  `caps.engine_ready` 假 false；任务账里旧作业永远挂「运行中」。
- **根因**：
  1. **数据缝停死端口**：`engine_link.ts` 的 `runHooks()` 用 `splice(0)` 摘钩子 —— boot 落定
     放一遍后钩子清空；监控页重启引擎（换端口）再落定时回调不再放，`host.ts` 的
     `HttpEngineProvider` 停在 boot 那枚死端口，而代理走 `handle.base` 是活的。于是凡走
     `svc.engine` 的腿（`turboContext`→`listingCached`→`models()`）fetch 死端口炸 `fetch failed`；
     `withFactoryVideoLora` 因 `manifest()` 落 null 提前 return —— 出厂配对（pika + 8 步）不补，
     引擎缺省 20 步。图像腿不走 `withFactoryVideoLora`，故独善其身（只视频腿炸）。
  2. **任务账挂运行中**：引擎队列是进程内存的，重启即空；旧引擎在飞作业随旧进程没了，但任务账
     （SQLite）里它们还是 queued/running。`markStaleActive()` 只在**服务启动**（app.ts）收陈旧态，
     **引擎重启**不收 —— 旧作业永远挂「运行中」，监控同时多枚。
- **做了什么**：
  1. **`engine_link.ts` `runHooks` 不摘钩子**：遍历副本、每次落定（boot / 重启 / 崩溃）都回调
     一遍。同一程内 resolve/fail 由 `settled` 守卫只落定一次，不会重放。
  2. **`host.ts` 落定回调收陈旧态**：`onSettled` 回调头部落 `markStaleActive()` —— 引擎（重）
     落定即把账里 queued/running 收进 failed。boot 那发是 no-op（启动时 app.ts 已收过，且引擎
     未就绪前提交被闸门拦着，账里无在飞）。覆盖引擎重启与崩溃退出两条路径。
  3. **回归判据**：`engine_link.test.ts` 新增「onSettled 回调不摘钩子：重启再落定回调再放一遍」
     —— 假引擎（`neolab.core.server` 起 HTTP 服务应答 health，免 torch/GPU）boot 落定放一遍、
     重启再落定再放一遍，缝落在活地址上。
- **判据结果**：host vitest **626/626** 全绿（47 文件，含新增回归判据）；host typecheck 零错。
  真机：引擎重启后 `caps.engine_ready=true`、`/studio/models` 200（852 模型）、`studio_gen_video`
  落 **steps=8 + pika LoRA + euler + shift 12**；连发两枚（f3de74b0 / a4edc3f5）succeeded，
  decode 5.98s / 3.83s、`promote_counts` 两枚 vae 全 promote（decode 设备错配消失）、
  mean_step 6.16s（TE 驻留改判后）、`dit partial_stream(43/52)`。重启收陈旧态：在飞 job
  920220c3 经引擎重启后账里落 `failed/stale_task`；账内 active 归零、监控不再挂多枚运行中。
  （同轮已验的引擎侧改判一并复核：minimax_h3 decode 角色提升、TE `te_residency=cpu`、
  krea2 `edit_multi_ref=False`、host 出厂配对默认与素材面坐标归一。）
- **产物文件**：`studio/host/src/core/engine_link.ts`、`studio/host/src/host.ts`、
  `studio/host/tests/engine_link.test.ts`。
- **下一步**：真机监控页复核：引擎重启后不再挂多枚「运行中」；出片默认落 pika + 8 步。

---
## 2026-12-23 · 清单 v4：Singularity ref2va v3 pruned int8 入册 + `recommended` 推荐标识

- **背景**：用户要把 ModelScope `DataifyTeam/Minimax-h3_Singularity_V3` 的
  `Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors` 加入清单并作为推荐模型；
  推荐是额外标识 —— 清单此前没有这一字段，新加。
- **做了什么**：
  1. **清单 v4**：新增条目 `minimax_h3/dit_singularity_ref2va_v3_pruned_int8`
     （`recommended: true`，19.53GB）；双源逐平台异名 —— ModelScope `DataifyTeam/…` /
     HuggingFace `DataifyResearch/…`（两平台 org 名不同，逐条核过线上文件树）；
     sha256 `3aa181e6…` 与字节数 20967647456 同（LFS oid 即文件 sha256）。
  2. **`recommended` 字段**：引擎 `catalog.py` 透传（缺省 False，只是标识不改口径）；
     host `model_catalog.ts` 同透传；缺口清单行上明摆「推荐」徽标（含英文 i18n）。
- **判据结果**：引擎新增 2 枚判据（真清单推荐条目双源/校验位、透传缺省 False）绿；
  host `model_catalog.test.ts` 新增透传判据绿；web typecheck 零错、i18n 全覆盖。
- **产物文件**：`engine/src/neolab/core/catalog/models.json`、`engine/src/neolab/core/catalog.py`、
  `engine/tests/test_engine_acquire.py`、`studio/host/src/core/model_catalog.ts`、
  `studio/host/tests/model_catalog.test.ts`、`studio/web/src/engine.ts`、
  `studio/web/src/views/models.ts`、`studio/web/src/styles.css`、`studio/web/src/lib/i18n-en.ts`、
  `studio/docs/models-library.md`。
- **下一步**：真机开模型页缺口清单：Singularity v3 那行带「推荐」徽标；取件面双源链接可点。

---
## 2026-12-23 · 监控页「资源占用大户」：本地占用 GPU / 内存最大的进程（各只前 3 枚）

- **背景**：监控页只有会话内驻留账，看不见本机别的进程占了多少显存 / 内存
  （引擎之外还有浏览器 / 游戏 / 别的 python 在吃卡）。
- **做了什么**：
  1. **host `sysinfo.ts`**：`processesPayload()` —— 内存轴 `tasklist /FO CSV /NH` 工作集
     （K → MiB 取整，引号 CSV 解析认千分位逗号）；显存轴 `GPU Process Memory(*)\Dedicated Usage`
     性能计数器（WDDM 视图、图形进程也在内），读不到退 `nvidia-smi --query-compute-apps`
     （只 CUDA 计算进程，部分驱动报 `[N/A]`）；两轴来源各自明账；3s 复用缓存；
     读不到 = `unavailable` 空表。
  2. **路由** `GET /studio/processes`（`sysinfo_routes.ts`）。
  3. **Web**：监控页驻留 / 分阶段网格里加第三块面板「占用大户」，显存 top / 内存 top
     两表（名字 + PID + 占用，≥1G 说 G 否则 M），脚注来源明账；`studio.processes()` 契约口。
- **判据结果**：host vitest **596/596** 全绿（新增 `processes.test.ts` 4 枚：csv 认引号 /
  工作集换算 / compute-apps 求和 / 合账两轴与空账）；web `test:js` 全绿（monitor 44 条，
  含新增 2 枚：procRows 整形、面板接线）；web / host typecheck 零错；i18n 字典 2120 项全覆盖。
- **产物文件**：`host/src/core/sysinfo.ts`、`host/src/plugins/sysinfo_routes.ts`、
  `host/tests/processes.test.ts`、`web/src/engine.ts`、`web/src/lib/monitor-view.ts`、
  `web/src/lib/i18n-en.ts`、`web/src/views/monitor.ts`、`web/tests/js/monitor.test.mjs`、
  `docs/web.md`。
- **下一步**：真机开监控页看「占用大户」：引擎跑发时显存轴应见 python/引擎进程、
  内存轴见本机大户；非 Windows 空表不编数。

---
## 2026-12-23 · 监控页即时账（每步 / 分阶段 / 驻留一步一给出）+ 驻留两轴与 K 信息

- **背景**：监控页「分阶段耗时」「驻留账」等上一发跑完才更新 —— 引擎终态才把 `metrics` 落进
  作业快照，运行中快照无账，面板只能拿上一发的顶；每步时间终态才汇总，不逐步给出。
- **做了什么**：
  1. **引擎运行中部分账**：`sampler` 的 denoise 进度第四位带本步墙钟；`api._progress_cb` 逐拍
     追加 `step_seconds` / `mean_step_seconds`，`_publish_live` 把 `stage_seconds` / `spans` /
     驻留三本账 / 峰值拷进快照（出图 / 出片 / 预装载共用一条进度回调）；`StageRunner` 复用调用侧
     预置的 collector（api 注入一本）。终态由 runner 整份覆盖 —— 形状不变，只变给出的时机。
  2. **驻留两轴与 K 信息**：`timings.jsonl` 增 `residency` / `load_modes` / `blocks` 三键
     （`timing_log._residency_projection`，角色名按键名形态反解，R1）；宿主 `timing_ledger.ts`
     同源回填；监控页驻留位置从账推导（`residency` 优先；没落档看 `<role>_load_mode`：
     `block_stream` = 流式住宿主、`partial_stream(K/N)` = 常驻 K/N 行上明写），脚注多
     **卡上驻留 / 主机驻留** 两轴合计（partial 不拆字节、不进两轴）。
  3. **Web**：`jobSpeed` 运行中优先吃引擎即时账（SSE 采样窗口退兜底）；驻留表加 K/N 后缀与
     两轴合计；4 条新 i18n 串有英文。
- **判据结果**：引擎 fast lane **1147 passed / 13 skipped**，2 条 failed 皆环境（本机缺
  `minimax_h3_re2fa_int8_convrot.safetensors`，与改动无关）；新增 `test_engine_live_metrics.py`
  5 枚绿。web `test:js` 全绿（monitor 42 条，含新增 2 枚：jobSpeed 即时账、驻留两轴与 K/N）；
  web / host typecheck 零错；host vitest **592/592** 全绿。
- **产物文件**：`engine/src/neolab/core/{sampler,pipeline,api,image,video,timing_log}.py`、
  `engine/tests/test_engine_live_metrics.py`、`engine/docs/engine_api.md`、
  `studio/host/src/core/timing_ledger.ts`、`studio/web/src/lib/{monitor-view,i18n-en}.ts`、
  `studio/web/src/views/monitor.ts`、`studio/web/tests/js/monitor.test.mjs`、`studio/docs/web.md`。
- **下一步**：真机开监控页发一发：每步时间逐拍上屏、分阶段逐段填充、驻留出两轴合计与 K/N
  （partial 档家族）。

---
## 2026-12-23 · 设置页 Agent 卡（3.4 设置卡：写闸 / 终端子闸开关 + 审计入口）

- **背景**：写闸 `agent_writes`（缺省 false）自 3.3 起就在，但设置页没有开关——撞上
  `agent_writes_disabled` 的用户只能 POST `/studio/settings` 或直接改 `studio_config.json` 开闸；
  审计 jsonl 只有写侧、没有读侧。设计稿原把 3.4 标「可选、看 3.3 出口反馈定」——出口反馈
  就是「这格要补齐」。
- **做了什么**：
  1. **宿主审计读侧**：`core/agent/tools.ts` 新增 `auditPath()`（写读两侧共用落点）与
     `readAudit(limit, offset)`——新在前 + 分页、文件缺 = 空清单、读不出的行跳过并计 skipped
     （明账，不静默）；路由 `GET /studio/agent/audit` 挂 agent 组（`agent_loop.ts`，
     `/studio/agent/` 前缀已在鉴权闸门内）。顺手把 `auditToolCall` 的 warn 转英文 ASCII
     （「日志禁用中文」纪律，碰到谁改谁）。
  2. **设置页 Agent 档**：`lib/settings-view.ts` 档表加「Agent」档（第五段）；
     `views/settings.ts` `buildAgent` = 两道热生效闸的勾选行（`agent_writes` 总闸 /
     `agent_shell` 终端子闸，勾选即落盘；存失败把勾退回去、显式码上屏）+ 状态行 +
     审计尾清单（时间 / 工具名 / 成败 chip / 结果码 / 耗时；`auditDetail` 补遗进悬浮 title；
     落点路径与「共 N 条 · 显示 M · 跳过坏行 K」明账上屏）。
  3. **Web 客户端**：`engine.ts` 新增 `AgentAuditEntry` 形状与 `agent.audit(limit, offset)`。
  4. **文档计数改准**：README Agent 行（状态列 + 审计读侧一句）、phase3-agent-design.md
     （卷首 / §4 审计查看 / §5 分期表 / §6 架构落点）。
- **判据结果**：host vitest **573/573** 全绿（新增 `agent_audit.test.ts` 6 枚：写读往返字段
  逐字同源 / 新在前 / args 是 16 位摘要不是原文 / detail 原样交回 / limit-offset 分页 /
  坏行计 skipped / limit 越界钳 1..200）；host typecheck 零错。web `test:js` 全绿
  （i18n 字典 2108 项、1752 处唯一中文字面量全覆盖——新增 13 条串全有译；ui 48 条含新增
  Agent 档契约 1 条：档表 / 面板 id / buildAgent / 两道闸键 / 审计入口都有落点）；
  web typecheck 零错。
- **产物文件**：`host/src/core/agent/tools.ts`、`host/src/plugins/agent_loop.ts`、
  `host/tests/agent_audit.test.ts`、`web/src/lib/settings-view.ts`、`web/src/views/settings.ts`、
  `web/src/engine.ts`、`web/src/lib/i18n-en.ts`、`web/src/styles.css`、`web/tests/js/ui.test.mjs`、
  `README.md`、`docs/phase3-agent-design.md`。
- **下一步**：stdio shim（`scripts/agent-shim.mjs`，stdio↔HTTP 桥）仍未开工；真机手动判据：
  设置页勾开写闸 → agent 写工具闭环 → 审计尾里 `agent_writes_disabled` 消失。

---
## 2026-12-23 · Agent 面会话预热工具 `studio_session_load`（注册表 48 → 49）

- **背景**：引擎早有预装载契约（`POST /engine/session/load`，`kind="preload"`，与生成同一条
  串行队列），引导页与 CLI 都拿它预热，但 agent 面无入口——agent 想「先热好模型再出图」
  只能干等首发生成的冷装载。
- **做了什么**：
  1. **新工具 `studio_session_load`**（`core/agent/tooldefs/gen.ts`，与 `studio_session_unload`
     成对）：与路由同构——入参即请求体 `{family, models?, quant?, attn?}` 直通，越表字段引擎
     显式拒（`request_field_unknown`，不造第二份形状门）；family 必填（auto = 由 models.dit
     反解）；**永不取件**（缺件显式拒 `model_required` / `model_not_found`，取件走
     `studio_model_fetch`）。提交落任务中心（`agent_run` 关联位）+ 诊断环一行
     （`preload submitted / rejected`，与路由同款英文 ASCII）；不入 LLM 显存窗口（与路由同口径：
     窗口只吃生成两发）。不入写闸（引擎作业面，与生成 / unload 同类）。
  2. **循环接线**：`GEN_TOOLS` 集追加（程序内循环 detach 回 job id → 轮到终态再回喂，
     预热语义同 CLI 客户端模式 / 向导页；无产物不探视觉）；`PLAN_PHASE_FORBIDDEN` 追加
     （规划相只读面，预热改引擎会话状态、占 GPU）。
- **判据结果**：vitest **567/567** 全绿（注册表 49 枚；预热工具参数面四键判据 family 必填；
  引擎缺席码与路由同源 `engine_unavailable`；规划相 forbidden 扩到 session_load；预热腿轮询
  判据——detach → 轮到终态回喂、无产物不探视觉）；typecheck 零错。smoke_agent.py
  `EXPECT_TOOLS` 补到 49（与 `TOOL_NAMES` 程序化对照一致）；计数四处改准
  （phase3-agent-design.md / README.md / agent-loop.md / core/agent/index.ts：48 → 49）。
- **产物文件**：`host/src/core/agent/tooldefs/gen.ts`、`host/src/core/agent/loop.ts`、
  `host/src/core/agent/index.ts`、`host/tests/{agent_tools,agent_loop}.test.ts`、
  `scripts/smoke_agent.py`、`docs/phase3-agent-design.md`、`docs/agent-loop.md`、`README.md`。
- **下一步**：无（真机手动判据：起服务后 MCP `studio_session_load {family}` → 作业快照
  `kind="preload"` → `studio_job_get` 终态 `metrics.loaded_seconds` 可见 → 同 quant / attn
  生成命中会话复用；缺件家族 → `model_required` / `model_not_found` 显式拒）。

---
## 2026-12-23 · Agent 面生成预设库三枚工具 + 生成工具 `preset` 便利位（注册表 45 → 48）

- **背景**：生成预设库（`data/configs/gen_presets.json`，引导页写、生成页「我的预设」chip 读的
  同一库）已有路由与形状门，但 agent 面无任何入口：既不能存 / 删 / 列预设，生成工具也不吃预设位。
  顺手修一处存量漂移：`genSeed` 形状门布尔白名单缺 `two_pass` —— 前端 `GenParamSeed` 恒带这颗键，
  UI 存的 Two Pass 预设写库被静默丢键、钉回后精修档丢失。计划真源：
  `.kilo/plans/1797988573799-agent-gen-presets.md`。
- **做了什么**：
  1. **`GEN_BOOL_KEYS` 补 `two_pass`**（`core/home_layout.ts`）：一行修，形状门两库共用
     （首页卡预设 + 生成预设库）同受益；两库测试各补往返判据。
  2. **新域定义块 `core/agent/tooldefs/gen_presets.ts`**：`studio_gen_presets_list`（只读）+
     `studio_gen_presets_save` / `studio_gen_presets_delete`（`agent_writes` 写闸）；handler 只调
     `core/gen_presets.ts`，错误码与 `/studio/gen/presets` 路由逐字同源（形状门拒 / 上限满 /
     不在库）；写工具挂审计 detail（save `{name, page, id}`、delete `{id, removed:true}`）。
  3. **生成工具加 `preset` 便利位**：新导出 `withGenPreset(args, kind, rows)` 纯缝（与
     `withSizeFields` 同款，测试直打）——id 精确命中优先、精确名字兜底（重名显式拒
     `preset_name_ambiguous`、零命中 `preset_not_found`、落点页不符 `preset_page_mismatch`）；
     命中后 seed 展开进这一发，**显式入参一律优先**（`models` 按角色逐格合并、显式 `model`
     优先于 seed 的 `models.dit`、显式 `lora` 整表替换）；seed 的 `preset`（turbo id）→ `turbo`
     位随后照走 `applyTurboArg` 展开；种子 > 0 才落；出片 duration-only 无 frames 显式拒
     `preset_frames_missing`（duration 只是展示键）；页外键不进请求。`run()` 重排：展开在最前，
     provider / t2va 素材检查改读展开后 args。
  4. **循环接线**：`PLAN_PHASE_FORBIDDEN` 追加两枚写工具（list 只读规划相放行）；MCP / 循环的
     工具清单快照从注册表现映，零额外接线、无新路由、无新设置键。
  5. **Skill 剧本层**：随包预设池新技能 `gen_preset_craft`（task 类，只读）——生成引导预设的
     过程知识（自检 → 组候选 2–4 套 → 会话筛选 / 计划模式两形态 → 可选试跑明账 → 只存点名的
     → 纪律）；工具只载硬契约。发现性三路：目录快照行 + `studio_gen_presets_save` description
     指路针 + 运行级绑定。`skills.test.ts` 新增随包剧本守门判据（`NEO_STUDIO_PACKAGED_SKILLS`
     钉仓库池 + 收尾还原，断言该行 task 类 / 只读 / 标题标签非空 / 正文 ≥200 字，不断言精确条数）。
  6. **文档与计数顺手改准**：`smoke_agent.py` `EXPECT_TOOLS` 落后注册表（列 26 vs 实际 45），
     补全到 48 枚并把控制台输出转英文 ASCII（仓库「日志禁用中文」纪律，碰到谁改谁）；
     工具计数四处改准（phase3-agent-design.md 卷首 26、README.md 27、agent-loop.md 27、
     core/agent/index.ts 26 → 48）；README Agent 行点名预设库三枚 / `preset` 位 / 剧本技能，
     agent-loop.md 技能节补随包剧本站位一句。
- **判据结果**：vitest **565/565** 全绿（agent_tools 32 枚：含预设库三枚与路由同构 / 写闸 /
  审计 detail、`withGenPreset` 纯缝 9 条、规划相 forbidden 扩到 save；skills +1 条随包剧本守门）；
  home_layout / gen_presets 各 +1 条 `two_pass` 往返；typecheck 零错。smoke_agent.py 未对活服务
  实跑（可选判据；清单与 `TOOL_NAMES` 程序化对照 48 枚一致）。
- **产物文件**：`host/src/core/home_layout.ts`、`host/src/core/agent/tooldefs/gen_presets.ts`（新）、
  `host/src/core/agent/tooldefs/gen.ts`、`host/src/core/agent/tools.ts`、`host/src/core/agent/loop.ts`、
  `host/src/core/agent/index.ts`、`skills/presets/gen_preset_craft/skill.md`（新）、
  `host/tests/{agent_tools,agent_loop,home_layout,gen_presets,skills}.test.ts`、
  `scripts/smoke_agent.py`、`docs/phase3-agent-design.md`、`docs/agent-loop.md`、`README.md`。
- **下一步**：无（真机手动判据：起服务后 MCP 存一条出片预设（seed 带 frames 与 two_pass）→
  list 见且键不丢 → `studio_gen_image {preset}` 拒 `preset_page_mismatch`、`studio_gen_video {preset}`
  形状对 → 生成页「我的预设」chip 重载可见 → delete 收账）。

---
## 2026-12-18 · 画布节点扩展面（机制加面，静态表不动）

- **背景**：扩展机制 v1 只开整页 / 路由 / 工具 / static 四面；画布节点注册是钉死的一张静态表
  （`canvas-store.ts` 的 `NODE_TYPES`）。后端 `_clean_node` 本来就不拦 type、认不出的 type 读盘原样保留
  —— 钉死的只有 web 渲染层，故照 registry / home 的覆盖层模式加面，增量不破现有契约。
- **做了什么**：
  - manifest 可选 `canvas: { module }`：加载器校验入口（缺件记错误账），描述符并进
    `/studio/ext/pages` 的 `canvas` 字段（与页同一枚回包）；模块走现成 `/ext/<id>/*` 伺服，后端零改动。
  - `canvas-store.ts` 覆盖层：`EXT_NODE_TYPES` + `registerExtNodeTypes`（撞内置 / 撞别扩展拒那一条）
    + `clearExtNodeTypes`；`faceFor` / `menuRows()` / 建节点默认框读合成结果。
  - `nodes.ts`：`body === "custom"` 分派登记的 `render`；带 `run` 的扩展节点附加栏铺运行钮。
  - `page.ts`：菜单读 `menuRows()`；`runCustom` 接运行腿（失败原样上屏；v1 运行态扩展自管）。
  - `main.ts` 开机拉 canvas 描述符登记；登记落在画布页开着时重发当前页。
- **判据结果**：host 532 全绿（ext 13 枚含画布描述符与坏 canvas 账）+ tsc 零错；
  web `test:js` 全绿（ext 9 枚含覆盖层判据）+ tsc 仅存量 3 处 + vite build 绿。
- **产物文件**：`host/src/core/ext.ts`（canvas 描述符）、`web/src/lib/canvas-store.ts`（覆盖层）、
  `web/src/views/canvas/{nodes,page}.ts`、`web/src/main.ts`、`docs/extensions.md`（画布节）。
- **下一步**：无（真机手动：装带画布节点的扩展验菜单与卡面）。

---
## 2026-12-18 · 掉落式扩展机制 + 3D 姿势整体迁出

- **背景**：姿势功能横跨四处全钉死在 studio 仓库（宿主路由插件 / 核心逻辑 / 前端视图 / dist 产物），
  加一页要点名三处。本轮立扩展机制（ComfyUI 同款信任观：装进目录即挂载、进程内执行），
  并把姿势整体迁出成第一个扩展（计划真源：`.kilo/plans/1797578780064-studio-ext-system.md`）。
- **做了什么**：
  - 宿主加载器 `core/ext.ts` + `plugins/ext.ts`：转发层模型（Fastify 无路由注销 API、Node ESM 按 URL
    缓存模块，故加载器持稳定分发、扩展只交 handler 表，重载 = 换账）；`/studio/ext/list|pages|reload`
    三路；扩展 web 目录 no-store 伺服（`?gen=` 破缓存）；listen 后热新增路由走兜底分发位（实测
    Fastify v5 拒 listen 后加路由，显式落账不静默）；`ext_watch` 防抖自动 reload（缺省关）。
  - 目录与设置：`pluginsDir/pluginsDirs/extDir` 两级（数据根先命中者胜）；`plugins_dir`（进
    RESTART_KEYS）+ `ext_watch`（热生效）两键；`ensureDirs` 补建 `plugins/`。
  - Agent 工具注册表动态化：`AGENT_TOOLS` → `BUILTIN_TOOLS` + `listAgentTools()`（内置 + 扩展，
    撞名拒那一条）；mcp / loop 消费点切换，审计与写闸口径自动继承。
  - web 扩展层：`__NEO_EXT__`（el/toast/t/tf/engine/onPageLeave/icon/lib-modal/handoff/i18n.add）、
    命名槽交接总线（`handoff-bus.ts`；`pose-handoff.ts` 改槽 "pose" 薄壳，edit.ts 消费不动）、
    动态页覆盖层（`ext-pages.ts` + registry 覆盖层 + 首页卡合成）。
  - 姿势迁出：studio 删 `plugins/pose.ts`、`core/pose.ts`、`views/pose/*`、`pose-bridge.ts`、
    registry pose 条目、i18n-en M13 段、styles.css ns-pose 段、两侧 pose 测试；新仓库
    `neolab-pose-ext`（manifest + host 七路由三前缀 + web 页模块 + dist 入库 + 20 判据，
    桥契约逐字不变）。caps `pose_3d` 改认扩展装没装。
  - 脚本：`sync_pose_dist.ps1` 落 `data/plugins/pose/dist`；`build_pose_package.ps1` 出
    `neolab-pose-ext/dist`；`packaging/build.ps1` 校验并随包 `plugins/pose`。
- **判据结果**：host `npm test` 532 全绿（含 ext 13 判据：manifest 校验 / 两级同 id / 工具撞名 /
  前缀撞名 / reload 三态 / listen 后热新增路由 / in-flight 照旧表 / effect 收账反序必跑）+
  `tsc --noEmit` 零错；web `test:js` 全绿（含 ext 8 判据）+ `tsc --noEmit` 零新增错（agent/monitor
  三处为存量）；扩展仓库 build/typecheck/test 20 全绿。
- **产物文件**：`host/src/core/ext.ts`、`host/src/plugins/ext.ts`、`web/src/lib/ext-api.ts`、
  `ext-pages.ts`、`handoff-bus.ts`、`docs/extensions.md`、`D:\Work\projects\neolab-pose-ext`（独立仓库）。
- **下一步**：真机三态手动判据（装 / 改 / 卸各跑一遍 reload 不重启 + 姿势页全链）。

---
## 2026-12-17 · Agent 计划模式（开关 + 暂停审批）

- **背景**：Studio agent 循环追加借鉴 Kilo Code 的计划模式（计划真源：
  `.kilo/plans/1797514303391-agent-reliability-trio.md`）：composer 一枚「先出计划」胶囊开关
  （缺省关）；开启的运行进规划相（只读工具面）→ 结构化步骤清单 → 运行暂停 `awaiting_approval`
  （释放单运行闸）→ 批准进执行相（计划进系统位）/ 拒绝带反馈重规划。Kilo 计划模式的
  「用户批准才动手」essence 保留；可编辑计划文档与步骤实时清单不做。
- **做了什么**：
  - **协议与状态机**（`runs.ts` + `loop.ts`）：动作协议加第三形 `{"action":"plan","steps":[…]}`；
    `parseAction` 校验 steps 1..`PLAN_STEPS_MAX`（12）、title ≤120 / detail ≤400 字符，坏形走
    解析纠错重试。运行状态加 `awaiting_approval`；`plan_mode` 运行进规划相：工具面只放行只读
    注册表工具，生成 / 写工具显式回喂 `agent_plan_phase_forbidden`（不炸运行）；规划相允许
    `plan`（→ `awaiting_approval` + 释放闸）与 `finish`（succeeded）。执行相系统位挂已批准计划段。
    运行记录加 `plan_mode` / `plan` / `plan_replans` 位；启动清扫只改 `running` → `interrupted`，
    `awaiting_approval` 保留。awaiting 期间取消允许 → `cancelled`。
  - **审批路由**（`plugins/agent_loop.ts`）：`POST /studio/agent/runs/{id}/approve`，body
    `{decision: 'approve'|'reject', feedback?}`：未知运行 404；非 awaiting 态 409；approve →
    重抢闸进执行相；reject → feedback 回喂对话 + 回规划相（`plan_replans` +1）。发起入参加
    `plan_mode`（布尔，缺省 false）。
  - **Web 面**：composer 底栏加「先出计划」胶囊开关；`engine.ts` `startRun` 透传 `plan_mode` +
    新增 `approveRun` 客户端；运行视图 `awaiting_approval` 渲染计划卡（步骤清单 + 批准 / 拒绝
    按钮）；纯逻辑独立可测（`lib/agent-view.ts` `planCardData`）。
  - **判据**：host `agent_loop.test.ts` +4（plan 形解析与校验 / 规划相 forbidden 回喂 /
    plan → awaiting + 闸释放 / reject 反馈重规划）；`agent_loop_http.test.ts` +3（全链路
    plan → awaiting → approve → 执行相成功 / approve 非 awaiting 409 / reject → 重规划）；
    web `agent.test.mjs` +1（计划卡纯逻辑：awaiting 出按钮 / 决策后出结果）。
- **产物文件**：`host/src/core/agent/{runs,loop}.ts`、`host/src/plugins/agent_loop.ts`、
  `host/tests/agent_loop{,_http}.test.ts`、`web/src/{engine.ts,lib/agent-view.ts,views/agent.ts}`、
  `web/tests/js/agent.test.mjs`、`studio/docs/agent-loop.md`。

---
## 2026-12-17 · Agent 可靠性三件（瞬态重试 · 结果截顶 · 上下文摘要压缩）

- **背景**：Studio agent 循环借鉴 Kilo Code 的剩余三件纯后端可靠性项（计划真源：
  `.kilo/plans/1797514303391-agent-reliability-trio.md`）：LLM 瞬态错误今天一发就死、
  工具结果原样回喂吃上下文、会话携带超限从头截断丢历史。不改动作协议、不改 MCP 面、
  不动引擎、不新增设置键（全部代码常量）。
- **做了什么**：
  - **瞬态重试两缝**（`core/llm.ts` + `core/agent/loop.ts`）：`LlmError` 加 `httpStatus`
    （端点原始状态码，今日 429 被压进 status 400 无法与永久 4xx 区分）；新导出
    `isTransientLlmError`（timeout / unreachable / 429 / ≥500 才重试）；非流式唯一出口
    `request()` 包退避重试（`LLM_RETRY_MAX=2`、`LLM_RETRY_BASE_MS=1000`，五条链同受益，
    每次重试 console.warn 一行英文 ASCII）；`streamChat` 不碰（流中段重试 = 前端重复帧）。
    循环侧 `executeRun` 包 `chatWithRetry`（捕 `deps.chat` 抛错退避重试，每次重调拿全新
    累加正文；解析纠错循环嵌其内），每次重试 appendStep 注记「LLM 瞬态错误（<code>），
    重试 n/2」；重数位用尽走今日失败路径（码原样）。
  - **工具结果截顶（单缝）**：`feedText` 构建处一次截顶到 `TOOL_RESULT_MAX=4000`
    （`fsutil.cpSlice`），尾注「…[结果截顶，原 N 字符]」；dialog / 会话 log / 步骤日志
    共用同一份截顶文本；生成腿 compactGenResult 与视觉评估图消息不截。
  - **上下文压缩（marker 语义）**：`sessions.ts` `takeContext` 改 marker 感知
    （找最后 `context_summary` 条目作携带基线；marker 正文作携带前缀，头行
    「此前对话摘要（已压缩）：」；丢条进 `pending{prior, segment}`）+ 新导出
    `appendSummaryMarker` + `CONTEXT_SUMMARY_MAX=8000`。`loop.ts` 编排（注入缝 `summarize`，
    缺省 = `llm.chat` 非流式、运行级 cfg，提示词保留目标演变 / 产物名与路径 / 选定参数 /
    错误码 / 用户定夺）：丢条 → 压成摘要 → 落 marker（单调不重算）→ 本发携带
    「摘要前缀 + 尾段原文」；**摘要失败显式回落**从头截断路径 + 注记明账（不静默降级）。
    运行记录加 `context_compacted` 位（与 `context_truncated` 并存）。实现注记：marker 落
    log 尾部（append-only），机械重取尾段为空 —— 本发改携带首轮尾段原文不丢尾（与计划
    「重取 takeContext」一步的偏差已在 docs 记账）。
  - **Web 面**：`agent-view.ts` `historyLabelOf` 认 `context_summary` → 注记行前缀
    「上下文压缩」（与 note 同形）；`engine.ts` `AgentRun.context_compacted` + log kind 注释；
    i18n 英文字典补一枚。
- **判据结果**：host `vitest` 501/502（唯一 FAIL = `llm_window.test.ts` elastic deferred，
  存量失败与本改动无关）；host `tsc --noEmit` 零错；web `tsc --noEmit` 零错；
  web `npm run test:js` 全绿（agent 13 项含 marker 渲染新判据）。新增判据：
  agent_loop.test.ts +5（压缩全链路 / 摘要失败回落 / 截顶单缝 / 重试与永久码不重试 /
  退避期间取消不烧后续调用）、agent_loop_http.test.ts +2（streamChat 腿 503→200 重试成功 /
  request() 腿摘要 503→200 marker 落盘，mock server 计请求数）。
- **评审修订（同日 /review 后收口）**：重试每次发起前查取消位、取消后抛错落
  `cancelled` 不落 LLM 码；目标位日志改在 marker 之后落（后续运行携带目标不冻结在
  窗口外）；摘要进料超 `CONTEXT_CHARS_MAX` 从头丢行保最近（进料有界）；退避公式收进
  `transientRetryDelayMs`、marker 携带消息收进 `summaryMarkerMessage`（单源不漂移）；
  截顶快路不展码点数组。
- **产物文件**：`host/src/core/llm.ts`、`host/src/core/agent/{loop,sessions,runs}.ts`、
  `host/tests/agent_loop{,_http}.test.ts`、`web/src/{engine.ts,lib/agent-view.ts,lib/i18n-en.ts}`、
  `web/tests/js/agent.test.mjs`、`studio/docs/agent-loop.md`。
- **下一步**：`streamChat` 重试（前端重复帧问题）与批量动作 / todo-plan / ask 暂停问话
  明确不做（计划 §明确不做）；摘要成本每次压缩事件一发 LLM 调用（单调，不随运行数重算）。

---
## 2026-12-17 · 生成参数加「加速预设」（一键设置，VDN / Pi / TeaCache）

- **背景**：出图 / 出片页与画布生成节点的加速档（VDN stage、pi-Flow adapter、TeaCache）
  此前要在模型面板与参数面板里逐格点；用户要求照 Strata 的模型预设加几套一键预设。
- **做了什么**：
  - 新件 `web/src/lib/gen-presets.ts`：预设词表（VDN 加速 / Pi 加速 / TeaCache 加速）+
    可用性判定（manifest 角色 / kernels / schedulers / steps_by_scheduler / step_cache_modes
    × 本机清单候选，清单没到手禁用说「扫描中」）+ 角色候选解析（adapter 过引擎签名闸、
    vdn_stage 目录行直取）+ 步数窗口（窗口内取最大一档）。家族中立：不写家族名与文件名。
  - `composer.ts`：「加速预设」住胶囊行（只出片链铺：出片页 + 画布视频生成节点，不打开
    模型面板就换得到；出图家族没有这些加速角色，出图页 / 画布出图节点不铺；默认 /
    四套预设 VDN / Pi / Pika 出厂配对（默认 LoRA + 出厂步数 + euler）/ TeaCache，
    不可用的禁用并在悬浮里说破原因）；模型面板只留家族 + 预设拥有的行。
    `applyPreset` 一键钉好：互斥角色先清（VDN 清 adapter + 全部 LoRA 并标记手接，防出厂
    默认 LoRA 预填回填）、角色候选钉回、采样核 / 调度器 / 步数 / shift 落预设档（shift 回
    家族出厂 —— 蒸馏轨迹只在这张格上校准）；ref2va DiT + t2va-only 预设落回自动。
    `syncAdapterPairing` 的配对收窄改为「加速角色在场」（adapter 或 vdn_stage）才摆
    steps_by_scheduler 词表（beta 归 vdn）。
  - 面板简化（2026-12-17 用户口径「选对应方案的时候，才出现对应的选项，其他都不显示」
    —— 比如选了 VDN，adapter 摆出来也是引擎显式拒的组合）：预设拥有哪几行只摆哪几行
    （词表 `lib/gen-presets.presetPanelShows`：VDN 只摆 VDN 档、Pi 只摆加速 Adapter、
    Pika 只摆 LoRA 块、TeaCache 模型面板不摆扩展行），其余整块不显示；**LoRA 块只有
    VDN 收**（LoRA 不只有加速 LoRA，Pi / Tea / Pika 照旧可加）；**加速扩展（扩展档整块，
    含 donor 投影）不加速时干脆不显示**（2026-12-17 用户口径「否则干扰」，摆着是干扰）；
    文本编码器 + VAE 收进「更多参数」默认收起档（2026-12-17 用户口径「简单点」）。落回默认档照旧全摆。
    TeaCache 预设钉 tea 档、换别的预设取消回 off；**缓存阈值不给用户选**（UI 撤掉阈值格、
    请求不发 step_cache_threshold，引擎先落家族 step_cache_default_threshold）。
    新判据并进 `gen-presets.test.mjs`。
  - `modelPanel` 加 `setRole`（程序侧钉角色格，候选认不出补「已存」一格）与 `clearLoras`。
  - 选择随 `GenParamSeed.preset` 落盘（gen-memory / 画布节点 metadata / 首页预设卡同一条
    白名单；host `home_layout.ts` GEN_TEXT_KEYS 同步 +1）；清单晚到时页面 `onLoaded` 补钉。
  - 出片页 `onPreset`：t2va-only 预设（VDN）切回文生视频并清锚点 / 参考素材
    （引擎 `vdn_pairing_violation` 显式拒，不发引擎要拒的组合）。
  - 引擎侧（`core/registry.py`）：`vdn/` 直挂目录带 `model_spec.json`（装载侧第一件必需件）
    才上 `vdn_stage` 候选清单 —— 误落的权重 bundle（真机 `edge-int8-convrot` 21GB）不是
    stage，上清单 = 把用户引向装载期显式拒；新判据 `test_registry_list_models_memo.py::
    test_list_models_vdn_dirs_gated_on_model_spec`（真机清单复核 = 只剩 6.16GB 的
    `stage-dmd-step-250`）。常驻服务要重启才吃到新清单（进程内 memo）。
- **判据结果**：web `tsc --noEmit` 零错；`npm run test:js` 全绿（新 `gen-presets.test.mjs`
  18 项判据；host `vitest` 495/496
  （唯一 FAIL = `llm_window.test.ts` elastic deferred，与本改动无关的存量失败）、
  `home_layout.test.ts` 8/8、host `tsc --noEmit` 零错。
- **产物文件**：`web/src/lib/gen-presets.ts`、`web/tests/js/gen-presets.test.mjs`。
- **下一步**：预设只此四套；家族加了新加速档（如 DWD 精修）时在 `GEN_PRESETS` 补一条即可。

---
## 2026-12-17 · 技能融入 agent（Kilo 式渐进披露）+ 运行级绑定技能

- **背景**：`studio/skills` 的 15 条预设此前只走 UI 链（`/studio/llm/stream` 带 `skill`
  → 系统位）；agent 两面（程序内循环 + MCP 客户端）共用注册表，此前没有任何技能工具。
  参照 Kilo Code 的做法（紧凑目录进系统位 + `skill` 工具按需取正文），两形一起做：
  A agent 自主用技能、B 运行级绑定（Agent 页选技能）。计划真源：
  `.kilo/plans/1797473432929-studio-skills-agent-integration.md`。
- **做了什么**：
  - 工具面（`core/agent/tools.ts`）：+`studio_skills_list` / `studio_skills_load` 两枚只读工具
    （薄壳复用 `core/skills.ts`，与 `GET /studio/skills` / `POST /studio/skills/load` 同构，
    错误码逐字同源 `skills_not_found`；不受 `agent_writes` 闸；MCP 面零改动自动暴露）。
  - 系统位（`core/agent/loop.ts`）：`skillSnapshot()` 启动快照目录（id / 标题 / 分类 / 标签，
    `SKILL_CATALOG_MAX = 6000` 预算、超限 note 明账截断）；`buildSystemPrompt` 加规则 7
    （挑技能 → load 正文 → 照正文组提示词，defaults 并入生成参数）；绑定时加规则 8
    + 技能段（标题 + defaults JSON + 正文）。
  - 运行级绑定：`POST /studio/agent/run` 入参 `skill`（可选）；`startAgentRun` 经 `loadSkill`
    校验，点名不存在显式拒 404 `skills_not_found`（与路由同码，不建运行）；`RunRecord.skill`
    字段（空串 = 未绑定，读侧回落旧记录不炸）；路由透传（`plugins/agent_loop.ts`）。
  - Web 面（kilo 式 composer）：输入框一个带边框的盒 —— textarea 与底栏同住盒内（底栏胶囊行：
    技能 / 模型 / 思考档 —— `chipSelect` 同一胶囊形，模型列表从端点取、思考档与设置页同一名单、
    缺省跟配置档）+ 右下角单枚发起 / 停止钮（同一枚槽：空闲 = 发起 send 形，运行中 = 停止方块形）；
    删除会话移到会话行上、hover 才出现；绑定槽胶囊明账 `绑定技能: <标题>`（只摆标签）；
    绑定时目标盒摘要挂技能位；`engine.ts` `startRun` 带 skill / model / reasoning；
    i18n 字典 +3 项。
  - 会话历史去侧栏（2026-12-17 用户口径）：左侧会话列表整列去掉，会话历史进初始页居中的最近
    清单（默认 3 行 + 「显示更多 / 收起」全开内部滚；行点开创该会话、hover 删、行带「N run · 多久前」）；
    新建会话钮移到底栏（回初始页）；初始页不再自动选旧会话。
  - 运行级模型与推理强度覆盖：运行入参 `model` / `reasoning_effort`（kilo 式 composer 选择档），
    `startAgentRun` 折进运行配置档（`config.model` / `config.reasoning_effort` 明账，决策腿
    `streamChat` 收覆盖档）；坏强度显式拒 `llm_config_reasoning_invalid`（与配置写侧同源）。
  - 输入框两条增强（kilo 式）：`@` 提及**本机磁盘文件**，纯逻辑独立成件（web
    `lib/agent-mention`：词元识别 / 本机闸 / 过滤 / 选中替换；host `core/agent/mentions`：
    id 解析与系统位明账）—— 后续逻辑（视频参考图位、更多本地来源）在这两件上长。来源口径：
    本机磁盘根（gallery / output / input / 自定义挂载）；云端不算本机不进名单；text 档不进
    拾取器（`GET /studio/media/kind` 按类型逐档取 ——     空 `kind` 只回计数是这一枚的坑）；行带预览位（图铺缩略图、视频铺首帧 —— `preload=metadata`
    浏览器自取第一帧、都铺不了落字母占位）；名单按类型交错（每类新在前轮流出，默认视图不让一类吃满前排 —— 最近连出的
    几条视频不该把整库的图埋掉）；浮层 = kilo 式菜单：类型顶排（全部 / 图像 / 视频 / 音频点一下
    收窄）→ 目录行（目录段点一下收窄、子档继续钻、收窄时返回行回全库）→ 文件行（目录段右对齐）→
    底两入口：**浏览素材库…**（开挑素材浮层，选完替换 @ 词元写回并记 id —— 不跳页）与
    **浏览本地文件…**（仅桌面端：壳 `pick_file` 系统文件对话框，浏览器直连不铺）；写回一律替换
    @ 词元（不叠第二个 @）；宿主提及照收存在的绝对本地路径（引擎吃磁盘路径）；提及 id 随运行上送 `mentions`，宿主逐枚 `resolveId` 解析成真文件进系统位明账，生视频腿把提及图路径进
    `studio_gen_video` 素材位。光标头位 ↑↓ 召回全局目标历史（新 `GET /studio/agent/history`：
    扫全部会话日志取 user+goal、新在前、相邻重复折叠）。
- **判据**：host `npm test` 492 全绿（agent_tools 14 条 + 技能 list/load 同构与未知 id 同码；
  agent_loop 19 条 + 绑定正文 / defaults 进系统位、未知技能 404、目录快照与超预算明账、
  模型 / 推理强度覆盖进决策腿、@ 提及素材解析明账与认不出显式拒、全局目标历史扫描折叠；
  agent_loop_http 7 条 + 技能全链路与覆盖档全链路）；
  host / web `tsc --noEmit` 干净；web `test:js` 全绿（agent 12 条 + agent-mention 6 条纯逻辑；
  m9d 字典 1920 项全覆盖）。
- **下一步**：技能写工具（save / delete 走 `agent_writes`）未做 —— 本阶段只用不写。

## 2026-12-16 · LLM 显存窗口落产品层（studio/host）+ 弹性实测更正 harness 口径

- **背景**：harness 侧弹性实测（2026-12-16，engine 0.1.79 带 `--vram-elastic` 启动）坐实：
  Strata 弹性是 **opt-in 启动参数**（`--vram-elastic` / 配置 `vram_elastic: true`），不是引擎极限 ——
  缩 2.08s（cache 12420→1536 MiB、slots 6235→772、NVML 整卡 used −10.7 GiB 且窗口期稳定）、
  收回 2.57s；全卸载/载回对照 32.4s（约 7×快）。WDDM 记账更正：跨进程 torch
  `cudaMemGetInfo` 低报释放（+1.5 GiB vs NVML −10.7 GiB；Strata expert_cache.cpp:43-49 自述，
  `STRATA_VRAM_FREE=device` 可改读 NVML）。此前「引擎不会缩放 / 只还 ~1.4 GiB」的说法作废。
- **做了什么**：
  - harness 口径更正（engine 侧）：`llm_providers.py` / `gpu_window.py` 文档串与注释、
    `engine_api.md`、`reports/llm_providers/evaluation.md`（新增 D 节：弹性实测表 + WDDM 记账 +
    状态变更记账）、`reports/index.md`；`test_llm_providers.py` 的 mock 文案换成真实引擎 400 消息。
  - 产品层缝（新 `studio/host/src/core/llm_window.ts`）：三家适配器（Strata REST 控制口 /
    LM Studio lms CLI / Ollama stop CLI）+ detect/resolve（auto 歧义、不可用、鉴权失败全是显式码）
    + `LlmWindowManager`（在飞计数：并发作业共用一窗、终态 `noteSnapshots` 驱动恢复、归零才恢复；
    elastic 恢复门 cache ≥60% 同 harness P1.4；显式回落码落窗口记录；恢复失败也落明账不静默）。
  - 接线（`engine_proxy.ts`）：设置 `llm_window`（off/auto/elastic/unload，热生效，`settings.ts`
    白名单 + 校验 + 读侧坏值落回 off）非 off 时，image/video generate 提交前开窗口；显式失败折
    409 信封上屏；submit 拿到作业 id 后 `track()` 绑窗；jobs 轮询 / jobs/{id} / SSE final 三路
    共用 `noteSnapshots` 进账；转发失败拿不到 id 就 `release()` 手动收账，不留窗悬空。
  - 接线（`providers.ts`，生成三条腿全覆盖）：neolab 腿（forwardNeolabVideo 绕开 engine_proxy
    的 forward，单独接）同口径开窗口 + `settleSubmitOutcome` 收账；外部腿（tela / comfyui）在闸
    拿到手之后、提交之前开窗，开窗显式失败放闸折 409，提交失败 `release()` 收账，成功 `track()`
    绑窗；终态收口全部进账：settleExternal（轮询 + 巡检共用，completed 映到 succeeded 再进 ——
    管理器只认引擎词表）、取消口（cancelled）、not-found 与连败 6 发收口（failed）。
    管理器升为机器级共享一枚（`llmWindow.sharedManager` + `openWindowForSubmit` /
    `settleSubmitOutcome` 两个生成路由共用helper）：一张卡一个 LLM，在飞计数必须全局一本账
    （两份实例 = A 还在跑、B 收账把 LLM 载回来，B 的恢复踩 A 的窗口期）。
  - `llm.ts`：`requiresApiKey` 认档里显式 `requires_api_key: true`（Strata 本机但鉴权，实测无
    key 回 401 —— 旧「本机不要密钥」启发式会把密钥永久挡在门外）。
- **判据**：host `npm test` **432** 全绿（llm_window 新 28 + settings 新 1 + requiresApiKey
  钉 + providers 计数 8→9 + 三条腿接线新 4：外部失败收账 / neolab 死引擎收账 /
  settleExternal 词表映射 / engine 生成腿开窗口收账）；host `tsc --noEmit` 零错；
  引擎 fast lane **1079** 全绿。
- **产物**：`studio/host/src/core/llm_window.ts`（sharedManager + helpers）、
  `studio/host/tests/llm_window.test.ts`、`settings.ts` / `engine_proxy.ts` / `providers.ts` /
  `llm.ts`（改）、engine 侧措辞更正五文件 + evaluation.md D 节。
- **下一步**：设置页 llm_window 档位（web settings.ts + i18n-en 字典 + m9d 覆盖）；真机开窗口
  验证（llm_window=auto + 真实 generate + Strata 卸/载回，或进 parity/smoke 台架）；agent 工具缝
  （agent_tools 的 gen/job）接线另议。
---
## 2026-12-15 · 修：续接 chip 不摆记录 id + chip 不再被拉成大药丸

- **背景**（用户截图指正）：出片页「续接自」chip 摆记录 id 前缀（`91d00c8fbc1059d3…`）——
  id 是内部程序关心的，用户不认；且 chip 在 deck 行里被 stretch 拉成一颗大药丸。
- **修**：chip 改摆人话标签 = 这一段的提示词前缀（活卡取提交时提示词、恢复卡取历史行
  `request.prompt`），拿不到回落「上一段」；记录 id 只进 `continue_from`，不上屏。
  画布生成节点同款 chip 同口径（`metadata.contLabel` / 节点提示词前缀 / 「上一段」）。
  chip 带 `align-self: center`（压过 deck stretch）+ 标签截断（`max-width` + ellipsis）。
  toast 与钮 title 不再念 id（「已带上这一段的续接源，接着生成下一段」）。
- **回归修复（用户截图指正：结果卡续接钮全丢）**：去重归一那轮把恢复卡产物名换成媒体
  坐标 `output/<名>` 后，`resolveContIds` 拿它直问 `/engine/continuation/record` ——
  引擎 `record_lookup` 按「根内相对名」拼 `out_root/<名>`，`output/<名>` 拼成
  `out_root/output/<名>` 查不到 → `record_id: null` → 恢复卡一枚续接钮都不铺。修：
  问 store 前先 `artifactName` 去根前缀；回执改按批发（下标对位），**不再依赖 jobId**
  （历史行缺 job_id 也照问照铺，用户定案）。m26 加防回流断言（去前缀 + 按批发）。
- **判据**：web `tsc --noEmit` 零错 + `test:js` 全绿（m26 改钉「id 不上屏」防回流断言 +
  新文案进英文字典，m9d 全量闸 1877 项全覆盖）；host typecheck 零错。
---
## 2026-12-15 · 修：一发成片摆双卡（结果区去重键不统一）

- **现象**：生成一次，结果区摆两张同样的卡——活卡标题是绝对路径、补卡是相对名。
- **根因**：结果区按产物名去重；活快照 artifacts 是绝对路径、任务行是根内相对名，
  两键不同 → 同一文件双卡。
- **修**：出片 / 生图两页全部入口（活 showBatch / 恢复 / 补卡轮询）产物名归一到
  素材坐标 `output/<相对名>`（`artifactMediaId` 幂等）；卡标题取 basename
  （`artifactName`）；删除 / URL / 上画布同走幂等口，行为不变。
- **判据**：tsc / test:js（m26 加归一判据块，11/11）/ build 全绿。
---
## 2026-12-15 · ref lane 两真 bug 修复 + 库图参考实跑（E2E 29/29）

- **Bug ①**：`condition()` 的 `ref_media` 返回只看 `ref_specs` —— 注入的相干性参考（首帧 /
  人声）进不了 prepare 的 VAE 条件行（Phase 3 seg1 参考半注入，且掩盖了 bug ②）。
- **Bug ②**：prepare 期 VAE 已被 `offload_after_condition` 落宿主，ref/anchor 条件行编码
  像素上卡 / 权重在宿主 = 设备错配（驻留重构的潜在回归，libref e2e 抓回）；修：编码前
  升卡、`finally` 落回（`ref_condition_rows` / `ref_audio_rows` / `anchor_condition_rows`）。
- **选图口径**（用户指正）：pose / 深度图是姿势参考，不当内容参考；e2e Phase 4 改选
  gallery 真内容照片。
- **判据**：引擎 fast lane **1037**；GPU 窗口 E2E **29/29**（libref 成功、条件行增长、
  输出 17 帧；Phase 1-3 全过）。
- **开放**：seg1 注入-only 参考条件行仍 0（注入-only 链路差一环）；锚点修复未 GPU 复跑。
---
## 2026-12-15 · 相干性件（首帧参考 / voice reference / hide-tail）+ 端到端 25/25

- **做了什么**：记录带全片首帧 PNG（短边 384、scale 钳 0.5×）+ 开场人声 WAV（≤6 s 立体声
  PCM16），沿链 `prev` 接力；ref2va 权重下注入参考 lane + FIRST_FRAME_NOTE（fl2va 权重无
  参考 lane = 跳过并落账，不静默）；hide-tail：continuation 发多生成 17 帧（一个网格单元，
  保音画网格对齐）再丢尾，输出与记录尾只取保留区（+ CLI `--hide-tail`）。
- **判据**：引擎 fast lane **1037** 全绿（test_coherence 4 例）；GPU 窗口 E2E **25/25**
  （ref2va 权重段链：seg0 记录带 ff+voice、seg1 接力 + hide_tail 账 {56,39} + 输出 17 帧）。
- **E2E 期修两处**：e2e 进程记录根同口径（host 注 `<数据根>/cache/continuations`）；
  save 音频尾切片轴错（ticks 在 axis 1）。
- **产物**：`engine/src/neolab/families/minimaxh3.py`（相干性件）、`engine/src/neolab/core/schema.py`
  （hide_tail）、`engine/src/neolab/core/cli.py`（--hide-tail）、`engine/tests/test_coherence.py`、
  `studio/scripts/e2e_continuation_chain.py`（Phase 3）。
- **下一步**：≥6 段人工目检；（开放）锚点/参考疑似回归复跑、错误中央表。
---
## 2026-12-15 · 一键链编排 + 任务中心链显 + D8 链限制

- **做了什么**：出片页 deck 加「链段数 + 一键链」——`runChain(n)` 串行提交 N 段：每段
  `continue_from` = 上一段记录 id（轮询终态做串行闸）、`chain_id` 全链共用（引擎
  `VideoRequest.chain_id` 透传落出处与任务账本）、`out_prefix` 带段号后缀防同参互覆；
  **D8 限制住调用方**：≤8 段、<10s 段 ≤4 段（前端拦 + toast）；任一段失败 / 无记录 =
  停链明说。submit() 重构出 `buildNeolabPayload` / `launchNeolab`（单发与链同一条路）。
  链显：任务卡标题链标签（`tasks-view.chainTagOf`）+ 队列行链标签（`ns-queue-chain`）。
- **判据**：引擎 fast lane **1033** 全绿（schema chain_id roundtrip 新增）；web
  tsc / test:js（m26 一键链判据块；i18n 漏包闸抓回一处裸模板串）/ build 全绿。
- **产物**：`studio/web/src/views/video.ts`（runChain）、`studio/web/src/lib/tasks-view.ts`
  （chainTagOf/chainIdOf）、`studio/web/src/lib/queue-panel.ts`（链标签）、
  `engine/src/neolab/core/schema.py`（chain_id）、`engine/tests/test_engine_api_schema.py`。
- **下一步**：Phase 4 相干性件（首帧参考 / voice reference / hide-tail）；≥6 段人工目检。
---
## 2026-12-15 · 外部视频续接撤销（tail 兜底）

- **定案（用户）**：成片尾重编码钉扎 = 不懂源视频的硬拼接、衔接性不足、实际意义不大；
  真正的衔接机制应是参考视频生成（ref2va 视觉 token 条件化），待方案验证后再议 ——
  没有好的改进方案就先不支持。
- **撤了**：引擎 `_tail_continuation` 一族 + tail 缓存 + 坐标解析（`resolve_source_path`）
  + 画布适配（`fit_frames_to_canvas` / `tail_adapt`）、画布探针与坐标兜底、e2e 库源
  Phase、对应测试（test_continuation_tail / test_tail_adapt / resolve 用例）；代码在 git
  历史里，参考视频方案定了再接。
- **保留与语义**：续接只认链记录 —— `continue_from` 无记录 = 显式 `continuation_missing`
  （消息明说外部视频续接暂不支持）；画布点「续接此段」无记录 = 明说不落节点。记录路 /
  链时钟接力 / 链全片 / 结果卡与画布入口不受影响。
- **判据**：引擎 fast lane **1032** 全绿 + web tsc / test:js（m25 改钉「无记录明说不落
  节点」+ 探针 / 坐标兜底不回流）/ build 全绿 + GPU 窗口 E2E **19/19**（链路径复核）。
---
## 2026-12-15 · 出片页 / 画布续接链接线（continuation）+ 端对端测试脚本

- **背景**：引擎侧 continuation 分钟级链已落地（记录 store、前缀钉扎、tail 兜底，
  Tier C 6 段真链验收 PASS），Studio 侧还没有任何入口，链只能走 CLI。
- **做了什么**：
  - 出片页结果卡「续接此段」钮：作业快照 metrics 里取 `continuation_record.id`（恢复卡 /
    别处完成补卡只有 job_id → 点按补查全快照）；带入后亮「续接自：<id 前 16>… ✕」chip
    （清除回常规作业），提交时有值才进 `continue_from`。首版手贴 id 输入格同轮撤掉
    （前端不手贴 id）。
  - 结果卡动作重组：出处三枚（图标）→ [续接此段][摆到画布] → 分隔线 → [删掉] 最右；
    「打开」直链与「目录」钮撤下（按钮摆不下），动作组 `.ns-gen-clip-actions` 接管右端
    布局 + `flex-wrap` 防裁。
  - 画布视频节点（`video` / `video_in` 有文件）工具栏「续接此段」：解析记录 id（节点坐标 →
    `/studio/tasks` 历史行 → `engine.job` 快照）后落一台预填视频生成节点（家族 / 宽 / 高 /
    帧率取自历史行 request = 产出这一段的画布；`metadata.cont` 运行时进 payload
    `continue_from`）；生成节点卡面亮同款续接 chip；**就地生成，不跳页**（首版 `?cont=`
    跳页入口已撤，防回流闸钉住）。
  - e2e 脚本 `scripts/e2e_continuation_chain.py`：走页面同一条 HTTP 契约
    （POST `/engine/video/generate?page=video`，队列受理 202；收口 GET `/engine/jobs/<id>`），
    两段链 + 页面收口契约反查。
- **判据结果**：web `tsc --noEmit` 零错 + `test:js` 全绿（m16 / m20 / m25 / m26 契约闸同步
  新契约 + 防回流断言）；GPU 窗口 e2e **PASS 13/13**（seg0 记录落账 / 39 帧；seg1
  source=record、链 {segment 2, origin 17, audio 28}、17 纯新帧；收口契约反查取得 id）；
  引擎 fast lane 1034 全绿 + Tier C 6 段链 15/15（`engine/reports/engine-core/continuation-chain-tier-c.md`）。
- **产物文件**：`studio/scripts/e2e_continuation_chain.py`、`engine/reports/continuation_chain_smoke.json`、
  `engine/reports/engine-core/continuation-chain-tier-c.md`。
- **下一步**：Phase 4 相干性件（首帧参考 / 人声参考 / hide-tail）；自动链编排（N 段一键链 +
  拼接 + 任务中心链显）；锚点 / 参考条件编码疑似回归（VAE 离卡设备错配，见 tier-c 报告）待复跑核实。
---
## 2026-12-14 · 监控页日志面板 + 外部 provider 错误的引擎标识全链路

- **背景**：外部 provider（tela / ComfyUI）作业出错时，任务卡与监控页只有通用码
  （`provider_response_invalid` 一类），认不出错是哪家；ComfyUI 作业失败甚至只有一句
  「error」。引擎子进程 stderr 只在内存里留 8KB 尾巴（装配失败才用得上），运行中无从查起。
- **做了什么**：
  - host：`core/diag_log.ts` 诊断日志环（内存 500 条 + 落盘 `<数据根>/logs/studio.log`，
    超 2MB 掐头留尾；落盘失败只 warn，不把正事带崩）；`engine_link.ts` 把引擎 stderr 逐行喂进环
    （档位按报错特征判 error / warn / info）+ 生命周期（就绪 / 退出 / 失败 / 停止）；
    `GET /studio/logs?tail=N`（sysinfo_routes，回环内最近 N 条 + 落盘路径）。
  - provider 错误引擎标识：`sendErr` 加 extra 字段（错误信封多 `provider`，码本身不变）；
    `providerTaggedText`（文案缺家名补 `[tela]` / `[comfyui]` 前缀，已含家名不重复）；
    `comfyFailureText`（ComfyUI 作业失败从 `status.messages` 捞 `exception_message` / `message`
    明细，家名恒在文案里）；tela serve 轮询失败文案带家名；外部作业失败落库带
    `code=provider_job_failed` + 带家名文案；探测 / 提交 / 轮询 / 取消全进诊断环
    （`source` = provider id）。
  - web：监控页「日志」面板（时间序铺、新的在底、滚动粘性、档位着色、落盘路径脚注 +
    「打开日志目录」钮；生命周期同页：不可见不采、离页停表）；「近期作业」多一列「提供方」
    （`JobSnapshot.provider`，实时引擎作业与旧历史行没这枚 = neolab，`providerOf` 同口径）。
  - i18n：新句全进字典；顺手补齐 P2 外部提供方界面遗留的 30 条唯一英文缺项 ——
    m9d 全量闸此前排在 m8 断链之后从没跑到，这一轮直跑才暴露（m9d 现全过：字典 1827 项）。
  - 判据修：m11「八档」→「九档」（P2 的 providers 档进了档表，判据没跟上）。
- **判据结果**：host `npm test` 395 全绿（36 文件；`diag_log.test.ts` 新 4 条、`providers.test.ts`
  新 3 条 + 信封断言）+ `npm run typecheck` 零错；web `tsc --noEmit` 零错 + m22（34 条，含日志面板
  与提供方列接线）/ m9d / m11（47 条）/ m7（11 条）全过。`test:js` 的 m8-home 仍读已退役的
  `app/neostudio/home_layout.py`（不在盘），先于本改动即坏，记档不修（同 P2 条口径）。
- **产物文件**：host `src/core/diag_log.ts`、`src/core/engine_link.ts`、`src/core/providers.ts`、
  `src/plugins/providers.ts`、`src/plugins/sysinfo_routes.ts`、`src/kernel/http.ts`、
  `tests/diag_log.test.ts`、`tests/providers.test.ts`；web `views/monitor.ts`、`views/video.ts`、
  `lib/monitor-view.ts`、`lib/tasks-view.ts`、`lib/i18n-en.ts`、`engine.ts`、`styles.css`；
  docs `docs/web.md`（数据面五条 + 日志面板 + 提供方列）、`docs/third-party-providers.md`
  （错误标识一节）、README 模块表一行。
- **下一步**：日志环目前只进引擎 stderr 与 provider 事件；宿主自身业务日志（任务中心 / 云端 /
  提示词镜像等）若要进环，在各落点调 `logLine` 即可 —— 环与落盘口径已就位。

---
## 2026-12-14 · 外部提供方 P2 双家（tela + ComfyUI）落地

- **背景**：Phase 1 双家验证过关（G1：tela serve 热态 26.3s / 引擎热轮 59.3s 同场；
  ComfyUI 用户实例口径 33.0–34.6s 热轮；产物质量目检全过，账在
  `engine/reports/tela/evaluation.md` 与 `engine/reports/comfyui-provider/evaluation.md`）。
  操作者定档：双家都做；Q1 = 仅 Studio 宿主、Q2 = 只连用户实例 8188、
  Q3 = tela CLI（缺省）+ serve 双形态、Q4 = 静图缺件不自动补。
- **做了什么**：
  - host：`core/providers.ts`（契约 + 注册表 + 三适配器 + 同卡不并发闸 + 角色解析缺件显式拒）、
    `plugins/providers.ts`（`/studio/providers` 状态面 / 显式选家生成 / 外部作业轮询 / 取消）、
    `settings.ts` 白名单四键（`comfyui_base_url` / `tela_mode` / `tela_exe` / `tela_serve_port`，
    热生效）、`task_center.ts` provider 列（旧库 ALTER 补列）。
  - web：出片页「引擎提供方」并入模型家族弹窗（面板底部独立一档 + chip 壳非缺省后缀，
     显式选、永不自动路由；不可用当场明说）、设置页「外部提供方」
    一档（四格 + 保存 + 探测状态行）、`engine.ts` 四枚封装、`StudioTaskRow.provider`。
  - 文档：`docs/third-party-providers.md`（许可红线 / 端口纪律 / 降级语义 / 边界复核）、
    README 模块表一行。
  - 配套修：`engine/scripts/harness/gpu_window.py` restore 不再主动 `/load`（Strata 会话
    自动加载）+ `restore_timeout_s` 1500→300；`engine/scripts/perf/provider_ab.py` 就绪探针
    `/readyz`、轮询时钟、serve `--steps 20`、`TELA_CACHE` 绝对路径。
- **判据结果**：`npm test` 386 全绿 + `npm run typecheck` 零错（host）；web `tsc --noEmit`
  零错 + `vite build` 过；`test:js` 依赖已退役 Python 栈（阶段 2 退役、`app/neostudio` 不在盘）
  先于本改动即坏，与本变更无关（记档不修）。
- **产物文件**：host `src/core/providers.ts`、`src/plugins/providers.ts`、`tests/providers.test.ts`；
  web `views/video.ts`、`views/settings.ts`、`lib/settings-view.ts`、`engine.ts`；
  文档 `docs/third-party-providers.md`。
- **下一步**：P2.7 真机各一发（tela H3 视频 + ComfyUI 一条 workflow）产物落 `data/output`
  且任务卡降级明账上屏；卸载/停用 provider = 回到现状逐位一致复核。

## 2026-12-14 · 结果卡各卡自然高，不再硬拉齐

- **报的症**（用户带截图拍「没有必要硬拉成一样高」）：舞台是 grid、默认 stretch 把同排矮卡
  拉到和高卡齐 —— 横屏成片卡底下拖一块空黑。
- **做了什么**：`.ns-gen-stage` 补 `align-items: start`，各卡自然高、排里留空就留空；
  「卡片与横屏同高」那句旧注释同步改口径。
- **判据结果**：build 过；探针截图确认横屏卡到内容行就收、不再空拉。
- **产物文件**：web `styles.css`。
- **下一步**：无。

## 2026-12-14 · chip 弹出给余地：尺寸改可滚列表层，原生下拉一律换列表层（行距 + 高度封顶）

- **报的症**（用户拍，带截图）：尺寸原生下拉 20 档一次铺满、占半屏还没有行距；「其他 chip
  弹出也看一下，很多也都没有留有余地」—— 家族面板里 29 枚模型文件、LoRA 7 枚那些原生弹出
  同病：系统下拉一次铺满整档、没行距没高度上限。
- **做了什么**：
  - 尺寸 chip 不再走原生 select：新件 `chipList`（chipPanel 同形：body 上 fixed、朝上开、
    点外收、离场 dispose）—— 层钉住 min(52vh, 384px) 内部滚，行距 6px×10px、悬浮亮底、
    选中档同色浅染 + 加粗，比例名进每行悬浮；壳上仍只铺像素对，自由尺寸落「自定义」。
  - 原生 select 的「打开」手势一律拦下换同一副列表层（`enhanceSelectPopover`，挂在
    `ui.select` 与 `chipSelect` 两个工厂上）：select 本身仍是状态容器（取值 / change /
    候选重铺全走原路），只换弹出 —— 模型文件清单、模式 / 时长 / 参数面板下拉都拿到行距与
    高度封顶；键盘 Enter / 空格 / 方向键同走层，Esc 收；分组标题那类锁住的候选列得见选不中。
  - 宽度两副：像素对钉 184px；下拉列表层随内容自适应（max-content、min 140px、封顶
    360px）—— 模式 / 时长那类短清单不收成窄条也不铺到顶（用户拍「现在又太宽」后改的），
    模型文件那类长名单封到 360px 单行截断（全名进悬浮），窄宽把长名字折行折成一团是
    探针实测后补的一刀。
  - **尺寸朝向记号**（用户拍「能否给一个宽屏或竖屏的图标更容易区分」）：icons 表新增
    `orient-land / orient-port / orient-sq` 三枚矩形，尺寸列表层每行与胶囊壳上关键值前
    各打一枚（横 / 竖 / 方，12px）—— 横竖像素对扫一眼分不清，朝向比比例名先认出来；
    壳上记号随当前档换（自定义档无记号）。
  - **长名单加过滤框**（用户拍「模型或 lora 列表太长建议加个快速过滤的输入框」）：
    `ui.buildListBody` 把行渲染 / 过滤 / 选中标记 / 滚进视野收成一件（尺寸列表层与 select
    换层吃同一份）—— 档数过阈值（10）顶上铺一枚 sticky 过滤框：大小写不敏感子串收窄、
    Enter 挑收窄后第一档、开层光标送进框里；阈值以下（模式三档那类）不铺。探针实测：
    DiT 权重 21 档打「int8」收窄到 16、模式层无框。
  - **过滤框钉层底、不跟着跑**（用户拍「输入框一直在跑，干脆放到锚点上方比较固定」）：
    框在层顶时一收窄重锚顶边就跳、打字时框跟着跑 —— 框改钉壳底（列表区在上滚、框不滚，
    壳底锚着触发源上方 6px），列表怎么缩框坐标不动。收窄后按新高度重锚回触发源
    （`buildListBody` 的 `onFilter`；chipPanel 让出 `reposition` —— 只挪层、不过
    onPanelOpen，那一下会收过滤框）。探针实测打「int8」前后框顶坐标 417 → 417、
    层底到触发源 6 → 6。壳改 flex 列 + overflow hidden，滚交给列表区。
  - **两条滚容器带来的连带伤一起收**（用户带截图拍：行密成一条、选中档裁半行）：
    滚挪进列表区后行成了列 flex 子项，默认 `flex-shrink` 把二十几行挤进容器高度
    （一行只剩 14px）—— 行钉 `flex: none` 回自然高度；选中档 `scrollIntoView(nearest)`
    在开层那一下会被带偏裁半行 —— 改按矩形差值自己滚、只补到整行可见。探针实测
    行高 14 → 31、选中档整行可见、过滤框打字前后不跑。
  - **点过滤框不再把家族面板拽收**（用户拍「我再点击下输入框就会这样」：浮层悬空没锚）：
    chipPanel 的「点外收」把落在 select 换层里的点击当「点外」—— 家族面板收掉、浮层
    独活悬在半空。修：点进任何 `.ns-param-panel` 浮层不拽层（两层同开合法）；另加锚看门：
    浮层开着时逐帧看触发源，节点被重铺 / 收起（rects 空）当场收层。探针实测点过滤框后
    familyOpen true / popovers 1。
  - **弹出列表键盘导航**（用户拍「支持键盘导航，默认落在第一个，回车就可选择」）：
    `buildListBody` 加光标档（is-active，与选中档 is-on 分开的一副：内描边 + 控件悬起底）——
    开层 `landFirst` 光标落第一行、列表回顶；壳上收 ArrowUp / ArrowDown 走光标（过滤滤掉
    光标行则作废、下次从第一行起）、Enter 选光标行收层；过滤框与行按钮都冒泡到壳这一条线，
    有无过滤框都走得通。探针实测：开层光标第一行 → ArrowDown 走第二行 → Enter 收层选中。
    过滤输入过程中光标跟回收窄结果第一行（用户拍「选择项没有变成过滤后的列表第一行」）：
    不跟的话光标留在被滤掉的行上、回车选的是看不见的行。探针实测 cursorIsFirst true。
  - **子目录过滤芯片**（用户拍「模型或 lora 把子目录信息拉平，最好提供按子目录过滤，
    放在输入框后面」→「标签放输入框上面可能会好点」）：模型 / LoRA 的候选 option 带 `data-dir`
    （角色格吃清单行 `dir`、LoRA 格吃相对 `dir` 兜底 `dirOf(path)`；「已存 · 不在候选」那发是
    绝对路径认不出相对目录，目录过滤开着时列不出是事实、不编）；`buildListBody` 在**输入框
    上面**补一排目录芯片（全部 + 各目录叶子段标签，单选切换、点选中的回全部；目录不足两枚
    不铺），与文字过滤是 AND、收窄后光标照旧跟第一行；芯片面只铺叶子段（相当于标签），全目录
    进悬浮 title，过滤与点亮仍认全目录（叶子撞名靠点亮态区分）。探针实测：57 档点 `lightx2v`
    （loras/MMH3/lightx2v）收窄到 7 档、芯片点亮、壳内顺序 列表→芯片→框。标签排再收一档
    （用户拍「占空间有点大，紧凑点」）：芯片 10px 字 + 1px×6px 内边距 + 3px 间距，排高封顶
    40px（两行）内滚 —— 探针实测 dirH 40，标签排不再把列表层高度吃掉。标签排再补 `flex: none`
    （用户带截图拍：半排药丸）：面板触顶时收缩原先落在标签排上，挤成半排；钉住后收缩全落
    列表区，探针实测 pillVisible true。标签排再改单行横滚（用户拍「还是放一行，可以左右箭头
    滚动」）：nowrap + 横向滚动条，左右箭头推 96px 一格（上下箭头仍是列表光标），点到的标签
    滚进视野；探针实测单行 h 33、sw 361 > cw 350、ArrowRight 后 scrollLeft 走起。横滚再换
    两侧箭头钮（用户拍「显示箭头点击换页滚动，省掉滚动条的位置」）：滚动条藏掉（scrollbar-width
    none + webkit 隐藏），‹ › 两枚钮同走 scrollBy、滚到头 disabled 压暗；顺手抓到一个真伤 ——
    芯片 10px 字一直被 `.ns-param-panel button { font: inherit }` 压成 12px（特异度输给它），
    选择器带上面板类才真收进 10px。探针实测行高 33 → 18（滚动条那几 px 没了）。
    箭头不亮 / 右标签够不着的真伤（用户拍「hover 时向右的箭头也没有出现」）：防竖挤给滚区
    的 `flex: none` 在横向 nav 行里把滚区撑成内容宽 —— sw==cw 永假溢、箭头永久 disabled、
    右侧标签被面板裁掉。改 `flex: 1 1 auto + min-width: 0`（横向可缩才滚得动，纵向由 navRow
    的 flex none 挡）。探针实测：sw 564 > cw 314、点右箭头 scrollLeft 250、末标签整行可见、
    滚到头右箭头 disabled。
  - **体积写法小于 1GB 用 MB**（用户拍「小于 1G 用 M 表示更友好」）：`models-view.sizeText`
    单一源改口径（1GB 以上一位小数、小于 1GB `Math.round(gb*1024)` MB、零短横）；生成面板
    `sizeTag` 委托它（弹层标签不取空格）、向导缺口行同一源（原先各写一份 toFixed）。
    实测 0.253 → 259 MB、0.05 → 51 MB、6.54 → 6.5 GB；m16 体积断言同步改钉。
  - **模型 / LoRA 选择复查收三点**（用户拍「看下还有没有值得优化点」）：滤空给一行压暗说明
    （空面板看着像坏了）；键盘补 Home / End / PageUp / PageDown（长列表逐格按太磨人）；LoRA
    壳上当前选中项全名进悬浮 title（壳截断长名字读不全，换一档跟着换）。**没动的**：列表按目录
    分组（目录芯片 + 过滤已覆盖，再叠一层分组是冗余）、虚拟滚动（167 行渲染无性能问题）、
    「自动」档钉角色格头（既有口径）。探针实测 emptyShown true。
  - **列表层排序切换**（用户拍「输入框后面加个排序的切换，时间和名称，默认名称」→ 再拍
    「排序放到输入框同一行，一个按钮切换即可，没有必要独占一行」）：输入框同一行右侧一枚
    药丸钮来回切，钮面显当前档（名称 / 时间），默认名称升序、时间最新在前（同 mtime 再按名称）。
    排序钮打头补一枚 `arrow-up-down` 图标（icons 表新增；光一枚「名称 / 时间」药丸看不出是
    排序，用户拍的）；标签进 span、切换只换标签不连图标一起抹掉。排序钮跟着过滤框走（用户拍
    「没输入框也不用加排序，就几行排它没必要」）：过滤框没铺（短清单）就不铺排序钮、保持原序。
    探针实测：长清单 hasSortBtn true / 短清单 shortHasSort false / 钮与框同排 / 切换实序变化。
    选行后壳不跟的真伤（用户拍「上下箭头移动后选择不管用」）：尺寸 onChange 程序化赋 width/height
    不吃 change 事件、壳停在旧档，看着像选了不管用（鼠标点行同伤）—— onChange 补 `syncSizeChip()`。
    探针实测两页键盘走光标 + 回车选行后壳跟走（1024×1024→1024×1536 / 768×768→1024×1536）。
    排序只给文件列表（用户拍「排序只用于模型或 lora 等文件列表」）：`buildListBody` 加
    `sortable`，select 换层按「候选带 data-dir」认文件列表；尺寸 / 模式 / 家族不铺排序钮。
    途中自查出一个自伤：sortable 闸门一度把过滤框也藏出 DOM（键盘导航落点没了，箭头 / 回车
    全死）—— 重构成「过滤框够阈值必进 DOM、排序钮才按文件列表加」；探针实测尺寸层
    sortBtn false 且键盘选行照旧生效、LoRA 层 hasSortBtn true、短清单 false。
    mtime 走全链：host `model_families.listing` 逐行 stat 出 `mtime_ms`（读不动 = 0，不编时间；
    LITE_KEYS 带上）→ web `ModelLibraryRow` → option `data-mtime` → 列表层排序芯片。host 判据镜像
    同步改钉（行形状多一枚记账差异字段）；host 373/373 绿、host dist 重建并原命令重启（8765）。
    探针实测：默认点亮名称、名称序 allin→krea2_bella→krea2_danxdan、切时间后最新在前、实序变化。
  - **换页不留孤儿层**：浮层挂在 body 上，开着弹层换页（路由重建）会飘在新页面上 ——
    `enhanceSelectPopover` 补听 `neo:page-leave` 收层，与 chipPanel 同一条离场线。
  - **出片页逐枚验过**（用户拍「还有出片页」）：模式（3 行）/ 时长（5 行）/ 家族面板
    DiT 权重（21 行、360px、384px 封顶内滚）/ 尺寸（20 行）/ 参数与家族面板（10px 内边距、
    封顶内滚）全有行距与余地；headless 探针截图落 `.tmp/popovers/video-*.png`。
- **判据结果**：`m11-ui` 47 条、`m9d-i18n` 1787 项、其余 12 份此前绿的用例复跑全绿（14 份
  全过）；`typecheck` 0 错、`vite build` 过。headless Edge + CDP 探针实测
  （`web/.tmp/probe-popovers.mjs`，截图落 `.tmp/popovers/`）：尺寸层 20 行 / 行高 31px /
  内滚在位；DiT 权重层 29 行 / 宽 360px / 高封顶 384px / 单行截断 / 选中档滚进视野顶。
- **产物文件**：web `ui.ts`（`enhanceSelectPopover` + select 工厂挂接）、`composer.ts`
  （`chipList`、chipSelect 挂接、`dispose` 补 sizeChip）、`styles.css`（`.ns-chip-list*`
  三副 + wide + disabled）、`.tmp/probe-popovers.mjs`（一次性探针，不进判据）。
- **下一步**：无。

## 2026-12-14 · 尺寸档（主要是出片）改参照 ComfyUI「TT 分辨率选择器」的可选分辨率（只铺引擎跑得动的）

- **报的症**（用户拍，两条）：「支持的分辨率参考 comfyui 上面的分辨率选择器里面的可选分辨率」
  「我说的主要是出片」。ComfyUI 上那颗分辨率选择器是 `ComfyUI-TT-Resolution_selector-Node`
  （TT 分辨率选择器，RESOLUTIONS 27 档）；出片页档位此前独立按引擎 `media/refs.py` 的官方
  H3 canvas 规则（短边 768、面积上限 768×1344）推 + 480P 低显存档，出图页由参照源的
  COMMON_EDGES × COMMON_RATIOS 推出来 —— 两边都不是选择器的实选档。
- **做了什么**：
  - `lib/gen-params.ts` `IMAGE_SIZE_CHOICES` = TT 选择器的可选分辨率：档位、顺序、比例名
    （第三项，进悬浮）照源选择器原样，19 档。只铺引擎真跑得动的，8 档不铺、理由写进注释：
    6 档一轴不是 32 的倍数（1280×720 / 720×1280 / 1920×1080 / 1080×1920 / 480×854 / 854×480
    —— 引擎 `size_not_aligned` 必拒，1080 连 16 都不是；UI 只铺合法值，不改数冒充支持），
    2 档超自定义尺寸窗口 64~2048（3072×2048 / 2048×3072，自定义弹窗上限同一道）。
  - `VIDEO_SIZE_CHOICES` 收成 `IMAGE_SIZE_CHOICES` 的**单源别名**（出片出图同源，不各铺一份表
    —— 各写一份就会显两个数）。H3 canvas 规则此后只是参考图归一（image_prep）的官方口径，
    引擎本就不拿它验视频请求尺寸（尺寸只执法 32 对齐）；旧 480P 低显存档（480² / 864×480 /
    640×480 / 736×480 及竖档）随旧表下线，要回加从共用表拆一份即可。出厂默认不动：
    出图 1024²、出片 768²，都在档内。
  - 出片尺寸 chip 悬浮从 canvas 规则长说明改成与出图同口径（「全部 32 对齐 · 选「自定义」
    弹窗填宽高」），i18n 字典同步（旧长条删掉、出片短条译文改 Video size 与出图区分）。
    画布节点三档未动。
- **判据结果**：`m11-ui` 47 条全过（出片档断言改钉单源别名 + 共用件按 kind 取档，负钉旧
  canvas 规则 / 480P 档不许回来；出图档断言钉 TT 档位 + 负钉非 32 对齐 / 超窗 / 旧参照档）；
  `m9d-i18n` 字典 1787 项全覆盖；此前绿的其余 12 份用例复跑全绿；web `typecheck` 0 错、
  `vite build` 过。**HEAD 上既有红与本发无关**：test:js 链在 HEAD 即断在 m8 等 9 份读已退役
  `studio/app/neostudio/*.py` 的用例（ENOENT），m16（结果卡钮 CSS 选择族）、m20（出片页
  clipNode 段）也是旧断言没跟上 —— 本轮不碰，另记。
- **产物文件**：web `lib/gen-params.ts`（IMAGE_SIZE_CHOICES 新表 + VIDEO_SIZE_CHOICES 别名）、
  `composer.ts`（出片尺寸悬浮）、`lib/i18n-en.ts`（字典同步）、`tests/js/m11-ui.test.mjs`。
- **下一步**：出片若要回加低显存档（480P 一类）从共用表拆；既有红的 9+2 份用例另修
  （退役 Python 后端文件 + 旧断言）。

## 2026-12-14 · 分享打包：产物 + 参考素材一个 zip（neolab 导入包），解包改写出处重嵌

- **做了什么**：出处复用的跨机器边界是磁盘路径 —— 单发产物分享出去，参考素材跟不过去，
  对面「复用参数」只能说「素材恢复不了」。这一发补齐：结果卡 / 素材库灯箱「分享打包」钮 →
  宿主按 request 收料打进 zip（`<产物名>-neolab.zip`：manifest + 产物 + `materials/`；
  **包标识两处** —— manifest `app: "neolab-studio"` + 文件名 `-neolab`，解包侧验标记，
  不是本功能的包显式拒；打包时没收到的素材走 `x-package-missing` 响应头点名）。素材库页头
  「解包」→ 素材落输入根 `<包名>/`、产物落产物根（撞名加序号不覆盖）、**内嵌出处改写成
  新本机路径后重嵌**（PNG = iTXt chunk 替换 + CRC32、MP4 = moov/udta uuid box 原位替换 +
  size 修正；zip 手搓 STORE 写 / 读兼容别家的 DEFLATE，零新依赖），manifest 用完即弃 ——
  契约在产物里。解包后「复用参数 / 画布落位」连素材一起回来。
- **诚实降级**：打包时不在盘上的素材进 missing（导出 toast、解包回执、复用时三处点名）；
  重嵌失败产物照常落但 `rewritten=false` 说破；同一素材被多个素材位指着只落一份
  （按 origPath 映射，一个原值换得动所有指它的格子）。
- **判据结果**：host vitest **373/373**（新增 `share-package.test.ts` 15 条：zip STORE 往返 /
  DEFLATE 兼容读 / CRC 校验，PNG 改写后出处读得回 + **sharp 验像素逐位同**，MP4 原位替换 /
  新建 udta / moov 非末尾放弃，打包收料与 missing，解包 keystone（出处已改写成新本机路径）、
  撞名序号、非 neolab 包拒，routes inject 打包 200 + 云端 403 / 解包 multipart 全链）；
  **跨语言自证**：TS 改写的 PNG/MP4 用引擎 Python `read_request` 读得回（iTXt 与盒级手术
  两侧互认）。web typecheck 零错、m26 6 条、m25 13 条、m9d i18n 1787 项、m19 17 条回归绿。
  顺手钉住一个真 bug：`sharePackageDownload` 初版漏了 `?id=`（typecheck 的 unused-param
  报出来的，m26 已加断言）。
- **产物文件**：host `core/zip.ts`（新）、`core/provenance-rewrite.ts`（新）、
  `core/share-package.ts`（新）、`plugins/media.ts`（share-package / import-package 两路由）、
  `tests/share-package.test.ts`（新）；web `engine.ts`（`sharePackageDownload` /
  `importPackageUpload`）、`lib/result-actions.ts`（`sharePackage`）、`composer.ts`
  （结果卡第三枚钮）、`styles.css`、`views/assets.ts`（灯箱钮 + 页头解包钮）、
  `views/image.ts` / `views/video.ts`（接线）、`lib/i18n-en.ts` 10 条、
  `tests/js/m26-share-package.test.mjs`（新）+ `package.json` 链尾。
- **下一步**：多选批量打包；把 zip 直接拖进素材库解包（现在要走页头钮选文件）。

## 2026-12-14 · 画布出处复用：产物节点两枚钮 + 「复用参数」落预填生成节点（出处不限根）

- **做了什么**：画布产物节点（image / video / video_in，且节点里落着文件——主图位优先，
  运行落点的图片节点只有 `images`，闸门吃 `heroOf || nodePath`）的浮出动作栏加两枚：
  **查看 request**（与出图 / 出片页结果卡同一件 `showRequestJson`）、**复用参数** =
  拉内嵌 request → 在产物节点旁落一台**预填的生成节点**（`metadata.params` 整份 +
  family/width/height 镜像）+ 一枚带提示词的**文本节点**接上游（提示词住文本节点是画布
  自己的口径，`gen.ts inputs` 认它）——画布没有全局面板，「接下来就能跑」就是这一发的恢复。
  素材位（refs / 首尾帧锚点）不重连，toast 说破；离线锁写侧先挡；整批一次压栈撤销退干净。
- **出处不限根（用户问出来的真 bug，同轮修掉）**：宿主路由本来就认所有本地素材根
  （gallery / output / input / 自定义 `d-…`，扩展名闸 + 内容说了算；云端显式拒），
  但 web 接线里画布那发走了 `artifactMediaId()`——它把任意坐标强扭成 `output/<末段>`，
  素材库 / 输入根 / 自定义根里的产物全变 404。修法：`reuseParams` / `showRequestJson`
  入参改收**媒体 id**（归一由调用方做：结果页 `artifactMediaId(产物名)`、画布
  `resolveAssetId(节点坐标)`——旧画布文件里的绝对路径也认）；m25 钉住
  `doesNotMatch(pageSrc, /artifactMediaId/)`。
- **同轮加铺 · 素材库灯箱**（用户点名「条目上可以铺」）：`openLightbox` 的动作行加同一对钮
  —— 只铺嵌得住的载体（`.png/.mp4/.mov/.m4v`，`PROVENANCE_EXTS` 住 result-actions 不各写一份）。
  「查看 request」= 同一扇窗（`showRequestJson(坐标)`）；「复用参数」= 素材库页没有面板，
  坐标进**交接槽**（新 `lib/gen-reuse-handoff.ts`，与提示词交接同形态：模块槽、取走即清、
  TTL 120s、页型对不上留着）+ 跳 `/image` 或 `/video` —— 生成页接住后走 `reuseParams`
  同一发（显式意图压过记忆种子；素材位说破 / 家族闸门都在那一发里）。槽里只存坐标不存参数：
  数据没有第二份。
- **同轮第二发 · 素材位回填**（用户点名：「基于参考图生成视频，参数虽然一样，没有参考图
  结果相差很大」——复现的另一半）：请求里的素材位（refs / ref_* / first_frame / last_frame）
  是**磁盘路径**（引擎只吃那个），新 `lib/reuse-materials.ts` 按根表归一回媒体 id
  （纯函数，m25 真跑），归不回的收名字说破不静默丢。**出视频页**接回填器：`mediaSlot`
  新增程序化入口 `set()`（先收 object URL 再整份重画），五格整份换上 —— 请求带了素材位
  就是整份复现，没带的那几格清空（不清的话上一发的锚点会漏进这一发，比缺素材还难查）；
  模式档跟着回来的素材走（锚点 → 首尾帧、参考 → 全参考），模式搬不动就说破
  （「素材在格里但不会进这一发请求」）。**画布**把素材落回上游素材节点接进生成节点
  （图 → `image` 节点、视频 / 音频各归各桶，`gen.ts inputs` 只吃直接上游）；首尾帧锚点
  画布出片链没接线，不强落（落了会被当参考图，语义就错），说破。toast 报数：回填几件 /
  哪几件恢复不了（已不在盘上）/ 模式搬不动。
- **判据结果**：web `tsc --noEmit` 零错；`m25` **13 条**（新增 planMaterialRestore 真跑
  4 断言 + 出视频页 / 画布 / 共用槽接线 3 节）；`m9d` i18n 闸 1777 项全覆盖；`m19` 17 条
  回归绿；host 侧零改动。记账不变：`test:js` 链从 m8 起红是存量破坏（9 个文件读已退役的
  `studio/app/…py`），m25 单发可跑、已挂脚本尾。
- **产物文件**：`views/canvas/nodes.ts`（两枚钮 + `PROVENANCE_BAR`）、`views/canvas/page.ts`
  （`provenanceIdOf` / `reuseRequestOnCanvas` + 素材节点）、`views/canvas/gen.ts`（桩）、
  `lib/result-actions.ts`（媒体 id 入参 + `requestHasMaterial` / `PROVENANCE_EXTS` /
  `applyMaterials` 一档）、`lib/gen-reuse-handoff.ts`（新）、`lib/reuse-materials.ts`（新）、
  `composer.ts`（mediaSlot `set`）、`views/assets.ts`（灯箱两枚 + `reuseFromLibrary`）、
  `views/image.ts` / `views/video.ts`（接槽 + 回填器）、`lib/i18n-en.ts` 13 条、
  `tests/js/m25-canvas-provenance.test.mjs` + `package.json`（编译清单 + 链尾）。
- **下一步**：「把产物拖进画布即恢复」待议；卡片面（gallery-grid）没铺这两枚——卡上动作栏
  本来只有勾选 + 删除，出处是详情级动作，铺在灯箱里不加卡面密度。
- **同日修（用户实测报的）**：画布「复用参数」落的生成节点一度建成千级方框 —— 镜像把产物
  分辨率（1024×1024）写进了 `metadata.width/height`，而那两个字段是**节点框大小**
  （`createCanvasNode` 照单读；菜单加节点不传这两枚所以没踩）。镜像已撤：参数种子整份在
  `params` 里，卡面摘要与运行侧要的散字段 `writeParams` 改参后会自己重镜；m25 加了一条
  `doesNotMatch` 钉死。顺带记一个同源存量怪癖（这一发没动）：**复制**走过 `writeParams`
  的生成节点，`duplicateNodes → createCanvasNode` 会把框大小从 metadata 带过去。
  落位同轮收紧（用户要求「别覆盖其他元素」）：生成列 → 素材列（竖排、列起点固定）→
  提示词列，三格全过 `placeGrid`（对在场全部节点逐格找空位）——覆盖在构造上不存在；
  用户看到的「压一片」正是大框 bug 的余症（查位框 330×262、实落框 1024×1024，框对不上）。
  m25 钉死三处 `placeGrid` 接线。跨机器分享的边界记一笔：
  素材位是磁盘路径，出处只保证「参数 + 坐标」——文件不在这台机器上就恢复不了，说破不装。

## 2026-12-14 · 出处复用：结果卡「复用参数 / 查看 request」两枚（引擎侧 sidecar 退役前一轮已落，`262f332`）

- **做了什么**：引擎把 request 内嵌进产物元数据（PNG 文本 chunk / MP4 moov/udta 的 `uuid` box）之后，
  Studio 接上读侧。宿主新增 `core/provenance.ts`（tEXt/zTXt/iTXt + uuid box 扫描，常量与引擎
  `core/provenance.py` 逐字对齐；读不出 = null 永不抛）+ 路由 `GET /studio/media/provenance?id=…`
  （云端坐标显式拒 403、非媒体扩展名 400、没内嵌 404 `provenance_unavailable`）。
  Web 侧结果卡加两枚图标钮（`sliders` / `eye`）：**复用参数** = 内嵌 request →
  `requestToSeed`（gen-memory 白名单映射：`lora`→`loras`、`family="auto"` 不钉）→ 换家族
  （`setFamily`；不在本页家族堆就说破不换）→ 模型面板（`applySeed`）→ 面板格钉回
  （`applyStoredValues`，本轮新钉时长 chip 的帧数——选项值就是帧数，不在表里不动）→
  提示词进框 → 落档（`flushGenMemory`）；素材位（参考图 / 首尾帧锚点）钉不回，toast 说破不静默。
  **查看 request** = 弹完整 JSON（一次一份、关窗摘 DOM）。出片页只在成片卡上铺这两枚
  （抽出来的帧图是引擎中间产物，没内嵌过出处）。
- **判据结果**：host vitest **358/358**（新增 `provenance.test.ts` 11 条 —— fixture 是引擎 Python 侧
  真实写出的 PNG/MP4，钉的是跨语言契约；合成段覆盖三种 chunk / uuid 直挂 / 截断 / 错 UUID / 坏形状；
  路由 inject 3 条）；web `tsc --noEmit` 零错、`m19` **17 条**（新增 3：requestToSeed 白名单 /
  lora 改名 / auto 家族 + 两枚动作的英文与接线）、`m9d` i18n 全量闸 1765 项全覆盖、`m7` 11 条。
  记账：`test:js` 的 `m8-home` 读已退役的 `studio/app/…py` 参照文件 ENOENT —— **存量破坏**
  （阶段 2 Python 退役时 `studio/app` 整体移除，与本轮无关），待修。
- **产物文件**：`studio/host/src/core/provenance.ts`、`studio/host/tests/provenance.test.ts`、
  `studio/host/tests/fixtures/provenance_demo.{png,mp4}`（引擎侧真产物，424 B / 2.7 KB）；
  web：`engine.ts`（`mediaProvenance`）、`gen-memory.ts`（`requestToSeed`）、`result-actions.ts`
  （`reuseParams` / `showRequestJson`）、`composer.ts`（resultCard 两钮 + 帧数钉回）、
  `views/image.ts` / `views/video.ts` 接线、`styles.css`、`i18n-en.ts` 7 条。
- **下一步**：要更贴 ComfyUI 可做「把产物拖进画布 / 生成页 = 直接恢复」；编辑页结果板暂不铺
  这两枚（改图链不吃生成参数面板）。

## 2026-12-13 · studio Node 迁移进度板（分支 `feat/studio-node-host`，每批收口同轮更新）

- **板口径**：计划 `.kilo/plans/1797132717805-studio-node-plugin-host.md`；每批收口判据 =
  vitest 全绿 + `tsc --noEmit` 零错 + parity 台架意外差异 0（引擎相关偏差按预期记账）。
- [x] 阶段 0 骨架（Cordis 内核 + 薄缝层 + 七条只读路由 + 引擎闸门 + 静态托管 + parity 台架）—— `742cdcf`
- [x] 批 1 纯逻辑/文件层（files / uploads / library / timing_ledger / home_layout 移植；
  outputs / inputs / 版式三条路由 + `/engine/inputs` 直链；请求体改收原始字符串逐路由解析，
  对齐 aiohttp `request.json()` 语义；vitest 104/104、parity 19/23 对齐 + 0 意外）—— `5d1c14f`
- [x] 批 2 只读服务（model_catalog / model_families 移植 + 模型库三条路由；引擎数据走
  `ctx.studio.engine` 缝 —— 批次 7 前恒 null = 空清单如实报；vitest 128/128、parity 22/26 对齐
  + 0 意外。记账：`/studio/models/scan` 对真实签名缓存有副作用，parity 探针不直打、单测隔离覆盖；
  caps 两枚键属引擎就绪态竞态面，按偏差记账）
- [x] 批 3 有状态 + 内容池（task_center / canvas / prompts / skills / recipes / pose 移植 +
  media_dirs 全量 + cloud/media 读侧子集 + sharp 出图腿；任务历史走内置 node:sqlite、schema 原样；
  frontmatter 解析器子集（含「闭合 --- 被块列表吞成 '--'」的参照实测行为，逐字忠实）；
  词库旧平铺迁移 + 视频分家；姿势包三级前缀挂 SPA 兜底之前的兜底链。
  两处跨栈口径对齐记账：Python len/切片 = 码点（cpSlice/cpLen，实测某预设 716 码点 = 720 UTF-16 单元）、
  sorted(iterdir()) = win32 大小写不敏感（sortPaths）；mtime 秒口径统一 mtimeSeconds。
  vitest 204/204、parity 48/52 对齐 + 0 意外）
- [x] 批 4 媒体/预览（media 1165 行全量 + preview + prompt_mirror 移植；素材库四根坐标系 /
  旁车口径 / 归类视图 / 直链拼址 / 取用-删除；ffmpeg 软依赖编码腿（480p 静音预览 + 首帧封面，
  在飞表防并发）；Pillow→sharp 同口径。云端读侧辅助全量移植，网络腿
  （main_index / dir_index / ensure_*）批次 4 按「缓存为准」语义：命中与参照逐位一致，
  没命中显式 cloud_offline 同码（批次 5 接网络腿）。台架三处口径记账：握手 token 是随机
  会话密钥、归一时整枚剥掉；info 的 cloud 子树按偏差记账；夹具 mtime 钉死消秒级竞态。
  vitest 246/246、parity 65/72 对齐 + 0 意外（预期 7 = 引擎 4 + 云端网络腿 3）、
  smoke 参照栈 0 失败）
- [x] 批 5a 重 I/O · 云端网络腿 + llm 链（cloud 的「缓存为准」桩换成真取件：原子下载 +
  体积封顶 + 进程内新鲜度窗 + 离线回落；llm 全量：配置写侧逐键校验 / 密钥掩码只进不出 /
  本机端点不吃密钥 / 模型列表三候选按序试 / SSE 流式（thinking+content+meta）帧格式逐字 /
  图片反推旁车缓存（语言+帧数标记）/ 视频取帧 ffmpeg image2pipe+FFD9 切分 /
  caps.features.llm 接上配置；代理走 undici ProxyAgent 每请求一枚。stream.py（SSE 作业事件）
  依赖 engine_link 轮询，归批 7。vitest 284/284、parity 75/79 对齐 + 0 意外（预期 4 = 引擎四发）、
  cloud-list 对真云端严格对齐；抓出一处真忠实 bug：listModels 的 `??` 放空串过去，参照是 `or`）
- [x] 批 5b 下载中心（model_hub 1107 行全量：双源 URL / 清单 allowlist 放行 / 实时文件树
  （MS 逐层下探 60 发封顶 + HF siblings）/ 单任务+队列（上限 12）/ Range 断点续传
  （.part + .part.meta.json，换源换文件清断点重下并说清）/ 暂停留断点取消清断点 /
  sha256·字节数两道校验（不吻合 .bad 隔离保留现场）/ 磁盘对账留 512MB 余量 /
  token 只进不出 / 系统代理走 EnvHttpProxyAgent（aiohttp trust_env 同语义）/
  sock_read 空闲看门狗 + timeout_total 总闸。vitest 314/314、parity 80/84 对齐 + 0 意外；
  抓出一处真 bug：BAD_FILE_CHARS 漏 /g（Python re.sub 全换、JS 默认只换首个）+
  /g 的 .test() 有 lastIndex 状态——拆成替换/检查两版正则）
- [x] 批 6 边界（pairing / handoff / auth 闸门 / launcher 口径）：一次性配对令牌
  （5 分钟 TTL、用过即作废、missing/invalid/used/expired 四码分开）、网卡排序出码
  （私网档位 + 虚拟网卡压后 + preferred 置顶，ipconfig 中英文标题行都认）、桌面握手文件
  （generation 递增、token_sha256、键序逐字）、NEO_READY 就绪行（bind 之后出，
  requested_port 留原值）、auth 闸门（onRequest 时机含未注册路径、非回环对端要
  X-Neo-Token / ?neo_token、::ffff: 回环映射归一）、host.ts 全参数
  （--listen/--token/--no-handoff/--device，token 缺省自建同 `token or new_token()`）。
  台架新增 text 模式 + outputs/inputs/pair 三探针 + NEO_READY/握手文件结构检查。
  vitest 328/328、parity 85/89 对齐 + 0 意外（预期 4 = 引擎四发）。
  归批 7：`/engine/uploads` multipart、stream.py（SSE 作业事件）、`/studio/startup/progress` SSE
  —— 三条都吃引擎句柄/轮询，与 engine_link 同批落。
- [x] 批 7 引擎链（**阶段 1 收口**）：engine_link Node 形态 = 引擎 HTTP 子进程 ——
  Python 参照是进程内直连（sys.path + import torch），Node 按迁移计划决策 4 改子进程：
  拉起 `neolab.core.server` + 健康轮询 + 三态闸门（starting/ready/failed + 显式明细）、
  stderr 特征翻参照的两枚失败码（engine_spawn_failed / engine_start_timeout 为 Node 新码，显式记账）、
  HttpEngineProvider 喂 `ctx.studio.engine` —— 就绪那一刻模型库/caps 的 manifest 与家族清单转真值；
  `/engine/*` 全量代理（jobs/generate 的读侧落库与参照同序）、SSE 作业事件流（stream.py 同口径：
  快照增量推 + 终态落库 + 超时收流 + 收流即停）、`/studio/startup/progress` SSE、uploads multipart
  （@fastify/multipart；抓到真 bug：toBuffer 脱离 part 对象调用丢 this → `_buf` 崩）。
  parity 引擎探针**全部摘 expected 改严格对**（manifest/jobs/job-404/generate/caps 家族清单逐字对齐）；
  engine-uploads-gate 按预期差异记账（参照栈非 multipart 体掀桌 500 —— aiohttp multipart() 永不回
  None 的死分支，Node 按参照**意图**实现 400 显式码）。**smoke_web.py Node 栈 0 失败（首次全绿）**。
  vitest 336/336、parity 90/91 + 0 意外、deviation 12 条（全部有头注记账）。
- [x] 阶段 2 切换（Tauri sidecar 切 node + Python 栈退役 + 打包）：壳 `resolve_node` / `resolve_host_dir`
  + sidecar 拉 `node host/dist/host.js`（引擎解释器改由宿主自解析）；设置加 `node` 键（白名单 + 重启键 +
  文件存在校验 `settings_node_missing`）；dev-web.ps1 / p0_smoke.ps1 / smoke_desktop_quit.ps1 切 Node 形态；
  build.ps1 随包 host/（staging `npm ci --omit=dev` + dist）+ runtime/node.exe；Python 栈退役
  （app/ + tests/ + pyproject.toml + conftest.py + egg-info）；依赖守卫收敛两处（constraints ↔ engine[gpu]）；
  文档面同轮收口（AGENTS / README / RUNTIME / studio README / docs 六篇 / engine_api 引用 / CI workflow）。
  vitest 336/336、tsc 零错、parity 90/91 + 0 意外（deviation 21 = 原 12 + settings 三探针 × 3 键）、
  三条冒烟全绿（web/m9/pair）、p0_smoke PASS、发布构建通过（NSIS + 便携 53MB）、
  smoke_desktop_quit 便携 exe PASS、tauri:dev 全链路通、cargo test 14/14。**阶段 2 验收全绿，可合入主干。**
- [x] 迁移分支审查收口（六轨 review，14 项发现全修）：uploads 闸门摘除（参照无闸）+ 新判据、
  提示词钳位改码点、p0_smoke 指针守卫显式无 BOM UTF-8 + trap 兜底、三处文件服务改流式、
  resolvePython 补 NEO_STUDIO_PYTHON 层、studio/RUNTIME.md 重写、build.ps1 node:sqlite 能力闸 +
  无条件 npm ci、node 探测路径与壳对齐、caps ffmpeg 探测缓存收口、device 死管道与 11 处死导出清理
  （RANDOM_MAX 转接路由常量）、gpu-deps 头注 / engine_gaps §4b / README parity 行收口。
  vitest 337/337、三条冒烟全绿、p0_smoke PASS（指针守卫实证）、parity 退役后不可复跑（留档）。
- [x] 破图事故修复（Fastify async handler + `reply.send(stream)` 空响应体）：sendFile 改
  `writeHead` + pipe `reply.raw`；routes.test 新增真闸判据（inject 实测复现该 bug）。
  vitest 338/338；用户贴的两条破图链接实测全愈。**运行中的旧 dist 实例需重启才见效。**
- [x] 阶段 3（dsh/agent = MCP server）：**3.1 / 3.2 / 3.3 已落地**——26 枚工具（12 只读 + 5 生成作业 +
  9 写操作总闸 `agent_writes`）+ Streamable HTTP `/mcp` + 审计 jsonl + 同构契约判据；
  设计稿 `studio/docs/phase3-agent-design.md` 已回填。vitest 347/347、smoke_agent 18 判据、
  smoke_web 无回归。3.4（设置卡 / stdio shim）未开工。
---
## 2026-12-13 · studio 阶段 3.2 / 3.3：生成作业面 + 写操作总闸落地（26 枚工具）

- **做了什么**：
  1. **`core/engine_forward.ts` 抽出**（3.2 纪律：路由与工具共用一份转发代码）：闸门三态 +
     HTTP 转发 + 作业事件轮询环 + 快照字段集；`engine_proxy` 的 forward 与 SSE 流改吃这一份，
     行为逐字不变（既有 347 判据全绿为证）。
  2. **3.2 五枚工具**：`studio_gen_image` / `studio_gen_video`（detach 语义 + 入队即落历史，
     与 generate 路由同一条转发路径）、`studio_job_get` / `studio_job_events`（同一个轮询环；
     `max_ms` 缺省 0 = 一次性快照）/ `studio_job_cancel`。引擎 4xx/5xx 的 `{error:{code,message}}`
     原样上抛（与路由同码）。
  3. **3.3 九枚写工具 + `agent_writes` 总闸**（设置键，默认 false，布尔校验，热生效）：
     prompts_save/delete、recipes_save/delete、canvas_save/delete（设计稿的 place/add_node 收敛为
     canvas_save——agent 拿 canvas_get 形状自己摆再存，少一份与路由重复的拼装代码）、
     media_take（云端取件腿 reply 耦合 → agent 面显式 `media_cloud_take_unsupported`）、
     media_delete（审计带删除前后在场性）、media_upload（base64 入参，64MiB 同闸）。
     闸关 = 显式 `agent_writes_disabled`，不静默。
  4. **审计升级**：`auditToolCall` 带 detail 钩子（写工具补遗：落点 / 名字 / 前后在场性 / base64 字符数）。
- **判据结果**：vitest **347/347**（新增 3 条：闸门与路由同码对照、写闸闭环 + 审计 detail、
  take/upload/delete 前后在场性）；`smoke_agent.py` **18 判据全过**（26 枚清单 / 写闸关→HTTP 开闸→
  写读删→关回 / 坏家族 `family_unsupported` 入队前拒不占 GPU / 未知作业 `job_not_found`）；
  smoke_web exit 0 无回归；typecheck 零错；dist 已重建实跑。
- **产物文件**：`studio/host/src/core/{agent_tools.ts,engine_forward.ts,settings.ts}`、
  `src/plugins/{mcp.ts,engine_proxy.ts}`、`tests/agent_tools.test.ts`、`tests/engine_link.test.ts`、
  `scripts/smoke_agent.py`、`docs/phase3-agent-design.md`（回填落地定夺与调整记账）。
- **下一步**：3.4（设置页「Agent」卡 + stdio shim）看用户反馈；导演页（E1 前置）仍是不开工项。
---
## 2026-12-13 · studio 阶段 3.1：MCP server 落地（dsh/agent 接入起步，12 枚只读工具）

- **做了什么**：
  1. `core/agent_tools.ts`：工具注册表（name → description → JSON Schema → handler）。
     12 枚只读：info / caps / media_list / media_text / prompts_list / prompts_load /
     recipes_list / canvas_list / canvas_get / tasks_list / models_list / settings_get。
     handler 只调与 HTTP 路由**同一份 core 服务**（不造第二份能力实现）；失败抛 `AgentToolError`，
     code 与路由逐字同源；输出剥 `success` 位与 `neo_token` 查询参数（agent 上下文不是凭据存放处）。
  2. 审计：每次调用追加 `<数据根>/logs/agent-audit.jsonl`（ts / tool / ok / code / ms / 参数 sha256 摘要）；
     写失败只 warn 不把工具带崩。
  3. `plugins/mcp.ts`：Streamable HTTP 挂 `/mcp`（Fastify `reply.hijack()` + `req.raw`/`reply.raw` 直连）；
     低层 `Server`（`ListTools`/`CallTool` request handler）——SDK `McpServer.registerTool` 只吃 zod；
     会话进程内 Map（id 预生成立刻入表：SDK 的 generator 是 initialize 时才回调）；GET=SSE 流、DELETE=收会话。
  4. 闸门与组装：`API_PATHS` 增 `/mcp`（非回环对端必须带 token，回环免 = 与 UI 同口径）；
     `app.ts` 挂 `mcpPlugin`（inject ["studio"]）。
  5. `strictInt` 从 media 插件移进 `core/fsutil.ts`（插件与工具共用一把尺）。
- **判据结果**：vitest **344/344**（新增 `agent_tools.test.ts` 6 条：tools/list 与注册表逐字一致、
  studio_info / media_list / settings_get 与路由剥 success+token 后**深度相等**、显式失败码同源、
  审计落盘两行口径）；`scripts/smoke_agent.py` **9/9**（stdlib 讲 JSON-RPC：initialize 握手 /
  tools/list / 同构对照 / 错误码 / 炸不了）；smoke_web exit 0 无回归；typecheck 零错；dist 已重建；
  实跑冒烟对着顺延端口 8766 全过（8765 被用户旧实例占着——旧实例仍待重启才见破图修复）。
- **产物文件**：`studio/host/src/core/agent_tools.ts`、`src/plugins/mcp.ts`、`src/app.ts`、
  `src/kernel/studio.ts`、`src/core/fsutil.ts`、`src/plugins/media.ts`、`tests/agent_tools.test.ts`、
  `scripts/smoke_agent.py`、`package.json` + lock（SDK 钉 1.32.2）、`docs/phase3-agent-design.md`（回填定夺）。
- **下一步**：3.2 生成与作业（gen_image / gen_video / job_get / job_events / job_cancel——先把
  engine_proxy 的转发逻辑抽成 core 助手再挂工具，路由与工具共用一份转发代码）；3.3 写操作 +
  `agent_writes` 总闸 + 审计前后快照；3.4（设置卡 / stdio shim）看 3.3 出口反馈。
---
## 2026-12-13 · 破图事故：Fastify async handler 里 `reply.send(stream)` 回空响应体 —— sendFile 改 writeHead + pipe

- **症状**（用户实机，2026-12-13 16:4x）：绘图页结果卡与素材页目录卡/缩略图**全破图**；
  取证：`/studio/media/asset?...mode=file` 与云端 thumb 腿一律 `200` + `content-length: 0` + 空体
  （直连与走代理同形；前端静态资源正常 = 页面能开但图全裂）。
- **根因**（隔离二分探针实锤，raw HTTP 与 `light-my-request.inject` 双复现）：本版本 Fastify 在
  **async handler 里 `reply.send(stream)` 回空响应体**（sync handler 同代码满字节 1791014/1791014）。
  素材路由全是 async handler；审查轮修复 #4 把 sendFile 从 `readFileSync` 换成 `createReadStream`
  后，凡走 sendFile 的出盘（media file / thumb / preview / cover / 云端封面）上线即全裂。
  冒烟当时没拦住是两层巧合叠着：冒烟实例跑的是**流式改动之前的旧 dist**（readFileSync 版），
  且判据里 mode=file 没对在场产物实测过字节。
- **修复**：`sendFile` 不再走 `reply.send` —— `reply.raw.writeHead(status, headers)` +
  `stream.pipe(reply.raw)`（HEAD 只写头就收、流 error 直接 destroy raw），出盘形状与 handler
  同步/异步无关；pose / 静态那几条 sync 链同走该出口，形状不变。
- **回归判据**：routes.test 新增「mode=file：async handler 下满字节 + content-type + Range 206」——
  已验证 inject 复现该 bug（200/0 字节），谁把 sendFile 改回 `send(stream)` 这条先红。
- **验证**：vitest **338/338**、`tsc --noEmit` 零错；重建 dist 后新实例实测用户贴的两条破图链接：
  output mode=file `200 / 1791014B / image/png`、云端 thumb `200 / 16609B / image/jpeg`。
- **遗留**：用户运行中的实例（16:37 起的旧 dist）需重启才见效；重启前页面仍破图属预期。
---
## 2026-12-13 · studio 迁移分支审查收口：六轨 review 14 项发现全修（分支 feat/studio-node-host）

- **做了什么**：对分支 diff（203 文件 +27403/−23432）跑六轨审查（安全 / 性能 / 业务逻辑 / 部署安全 /
  重复 / 死代码），产出 6 WARNING + 8 SUGGESTION，全部当轮修复：
  1. **`/engine/uploads` 摘引擎闸门**（engine_proxy.ts）—— 参照实现这条路由无闸（纯文件操作，
     `/engine/inputs` 参照 docstring 明说「不依赖引擎就绪」）；迁移时误吃闸门 = 引擎装配中/失败时
     上传参照图被 503 劫持。parity 探针只在引擎就绪态跑过所以没抓到。routes.test 补新判据
     （引擎未接时坏体答 400 upload_body_invalid 不答 503）。
  2. **提示词正文钳位改码点**（prompts.ts savePrompt）—— `body.length` 是 UTF-16 单元，参照是
     Python `len()`（码点）；emoji / 扩展汉字在参照上限一半处被 413 拒。改 `fsutil.cpLen`（仓库口径）。
  3. **p0_smoke 锚点指针守卫编码修正** —— PS 5.1 下 `Set-Content -Encoding UTF8` 写 BOM、
     `Get-Content -Raw` 按 ANSI 读；带 BOM / 乱码的指针会被 JSON.parse 与 serde_json 静默拒绝
     （= 守卫自己要防的「误导性冒烟失败」）。改显式无 BOM UTF-8 读写（`[IO.File]`，5.1/7 同语义）。
  4. **三处文件服务改流式**（http.ts sendFile 含 Range 分支 / pose.ts sendPoseFile / static.ts）——
     参照是 FileResponse 流式；整文件 `readFileSync` 让 MB 级视频 / GLB / 前端 chunk 每发钉满内存
     并阻塞事件循环。改 `createReadStream`（Content-Length / 206 手工对齐，字节口径不变）。
  5. **resolvePython 补 `NEO_STUDIO_PYTHON` 环境变量层**（engine_link.ts）—— 文档（RUNTIME /
     engine_gaps）与 dev-web.ps1 都还认这枚钉，宿主不认 = 照文档钉解释器的用户吃 engine_import_failed。
     与旧壳同语义：设了就用，bogus 路径显式失败不静默回落。
  6. **studio/RUNTIME.md 整篇重写** —— 旧文仍把已退役的 pytest 套件（314 passed 基线 / basetemp 沙箱）、
     壳 `resolve_python` 链、`neostudio.launcher` 入口当现行口径；按 Node 宿主现实重写（工具链 / 解释器 /
     测试 / 根搬运 / P0 冒烟 / 端口表 / 构建耗时）。
  7. **build.ps1 node 能力闸** —— 随包 node.exe 前拿打包机这枚 node 实测 `require('node:sqlite')`
     （版本号对照表会漂，能力不会）；载不动 = throw，不静默产出一个起不来的便携包。
  8. **build.ps1 依赖无条件 `npm ci`**（web + host）—— 存在性门控 + `npm install` 会改写被跟踪的
     package-lock.json，且 host/dist 可能对着旧 node_modules 构建、随包却是 npm ci 新树（包内版本偏斜）。
  9. **p0_smoke trap 兜底** —— 指针恢复只在 `$stop`；未处理终止错误（ErrorActionPreference=Stop）
     会绕过恢复留下污染指针 + 孤儿宿主。trap 任何错误路径都走 `$stop`。
  10. **node 探测路径与壳对齐**（dev-web.ps1 / p0_smoke.ps1）—— 脚本探仓库根 `runtime/`、壳探
      `<安装目录>/runtime/`（dev = `studio/runtime/`）；统一到壳的口径。
  11. **caps ffmpeg 探测缓存收口**（caps.ts / preview.ts）—— 参照 lru_cache 语义；caps.ts 自持缓存
      （caps/info 每请求一发不再重跑全 PATH 扫描），preview.ts 删自带 exeCache 改转出 caps 那枚。
  12. **studio.device 死管道删除**（kernel/studio.ts / host.ts）—— 只写不读（引擎设备走 host.ts 局部
      变量），「批次 7 消费」注释过期。
  13. **死导出清理 ×11**：geometryPath / StartupStage / resetCpuState / resetFfmpegCache / isInstalled /
      hasKey / REVERSE_TASKS / TAG_CHARACTER_SHEET / COVER_SIZE / VIRTUAL_DIR_IDS / CHUNK_SIZE
      （逐一全仓 grep 验证零引用后删）；**RANDOM_MAX 不删反接**——随机路由硬编码 16，改吃常量（防漂移）。
  14. **gpu-deps.txt 头注 + engine_gaps.md §4b 收口** —— 三处→两处、pytest 判据引用、壳解释器链
      描述按 Node 宿主现实改写（resolve_node / resolvePython / applyEngineEnv / cacheCandidates）。
  另：**parity 台架退役后不可复跑**（参照栈 studio/app 已删 —— 计划注记的既定结局）；studio/README
  的 parity 行改为自含说明（仅留档，日常判据 = vitest + 三条冒烟），最后一次全绿报告（90/91 + 0 意外）在案。
- **判据结果**：vitest **337/337**（31 文件，含新增闸门判据）、`tsc --noEmit` 零错、
  **三条冒烟全绿**（web=0 · m9=0 · pair=0：流式直链 / uploads 201 / 配对 14 项全过，
  GPU 出图 8 条按设计自动跳过）、**p0_smoke PASS**（指针守卫实证：跑后 `%APPDATA%` 指针已删净、
  引擎残留 0 —— 引擎子进程随宿主死，重复轨的孤儿进程假设实证排除）、`check_deps_sync.py` exit 0、
  三枚 PS 脚本解析零错 + p0_smoke 纯 ASCII/无 BOM 体检过 + build/dev-web BOM 保持、cargo check 干净。
- **产物文件**：`studio/host/src/**`（13 文件）+ `tests/routes.test.ts` + `studio/scripts/{p0_smoke,dev-web}.ps1` +
  `studio/packaging/build.ps1` + `studio/RUNTIME.md` + `studio/README.md` + `studio/docs/engine_gaps.md` +
  `constraints/gpu-deps.txt`（26 文件）。
- **下一步**：分支可合回主干（计划唯一合入判据满足 + 审查收口，合入由用户拍板）；
  导演页（前置 = 引擎锚点原语 E1）仍是不开工项。
---
## 2026-12-13 · studio 阶段 2 收口：Node 宿主转正为唯一后端，Python 栈退役（分支 feat/studio-node-host）

- **做了什么**：
  1. **桌面壳切 Node**（`desktop/src-tauri`）：`resolve_python` → `resolve_node`（链 = 环境变量
     `NEO_STUDIO_NODE` → 设置 `node` → 随包 `runtime/node.exe` → PATH）；`resolve_app_dir` →
     `resolve_host_dir`（exe 旁 `host/` 探测 `dist/host.js` → 仓库 `studio/host/`）；sidecar 改拉
     `node <host>/dist/host.js --port P --token T`（环境变量留 `NEO_STUDIO_DATA/INSTALL_DIR/WEB_DIST/
     NEO_ENGINE_LAB/NEO_MODEL_ROOT`，去 PYTHONPATH 三枚）；引擎解释器不再由壳经手 —— 宿主按设置键
     `python` 自解析。单测换 `node_follows_env_then_config_then_runtime`（14/14）。
  2. **设置加 `node` 键**（`host/src/core/settings.ts`）：EDITABLE / RESTART_KEYS / `current()` /
     `update()` 校验（文件存在，`settings_node_missing`）；parity 三枚 settings 探针按 deviation 记账
     （`node` / `editable` / `restart_keys` 三键 × GET/POST 两形 = 9 条，12 → 21）。
  3. **脚本面切 Node**：`dev-web.ps1` 服务改 `node host/dist/host.js`（Build-Web 同轮构宿主，
     Node 解析链同壳）；`p0_smoke.ps1` 同链拉起 + 日志改 `host.log`；`smoke_desktop_quit.ps1` 残留判据
     改认 node 进程的 `host.js`；四枚 smoke 脚本帮助文案换 Node 命令（脚本本体纯 stdlib 不动）。
  4. **打包**（`packaging/build.ps1`）：便携目录 = exe + `host/`（staging `npm ci --omit=dev` +
     `host/dist` + package.json/lock）+ `runtime/node.exe`（打包机 node 随包）+ `web/dist`；
     启动说明改「Node 已随包、引擎仍要 Python」。
  5. **Python 栈退役**：删 `studio/app/`、`studio/tests/`、`pyproject.toml`、`conftest.py`、
     `neo_studio.egg-info/`、`__pycache__/`、`.pytest_cache/`；`check_deps_sync.py` 收敛两处
     （constraints ↔ engine[gpu]）；`setup_venv.ps1` 只装 `engine[gpu,test]`；`.gitignore` 去掉
     `app/reports/`。parity 台架留档（参照栈没了，跑不起来属预期，文档已注明）。
  6. **文档面**：AGENTS.md（两子树口径 / 测试口径 / 依赖两处）、根 README、RUNTIME.md（venv 只服务
     引擎 / 测试沙箱作废 / applyEngineEnv）、studio/README（模块表 / 开发命令 / 一键启动 / 三层结构）、
     docs/{architecture,dev,web,desktop,home-cards,engine_gaps,models-library,migration-plan}、
     engine/docs/engine_api.md（clearFamilyCache / listingCached / 缓存坑三处引用）、
     `.github/workflows/build.yml`（service-tests pytest → host-tests vitest；desktop-windows 改跑
     build.ps1 全管线）。
  7. **两颗旧雷顺手拆**：① `p0_smoke.ps1` 的 data_dir 往返测试会把 `%APPDATA%` 锚点指针钉进冒烟数据根
     （两栈共有的旧缺陷）—— 之后任何不带 `NEO_STUDIO_DATA` 起的服务都跟着进那个空产物根，
     m9 判据 8 首跑红就是它；脚本现在保存/恢复指针原样（不存在就删）。② build.ps1 / dev-web.ps1 /
     smoke_desktop_quit.ps1 含中文但无 BOM —— PS 5.1 按 ANSI 解码直接解析炸（此前全靠 pwsh 7 跑，
     build.ps1 的「未跑发布构建」状态印证雷一直在）；三个脚本补 UTF-8 BOM，build.ps1 另补 web 依赖兜底。
- **判据结果**：vitest **336/336**（31 文件）、`tsc --noEmit` 零错、`cargo check` + `cargo test`
  **14/14**、parity **90/91 对齐 + 0 意外**（预期差异仍只有 engine-uploads-gate；deviation 21 条全记账）、
  **三条冒烟对 Node 栈全绿**（web=0 · m9=0 · pair=0，lan 监听；m9 首跑判据 8 红 = 锚点指针污染，
  清污染 + 修脚本后 items=37 过）、**p0_smoke.ps1 PASS**（handoff 0.4s、startup ready 4275ms、
  七路由 200、model_root 两道 400、restart_required 点名 data_dir）、**发布构建通过**
  （release 1m07s、NSIS 2.02MB、便携目录 53.1MB = exe + host/ + runtime/node.exe v26.3.0 + web/dist + pose + skills）、
  **smoke_desktop_quit.ps1 便携 exe PASS**（主页面就绪、× 走通 ACL、残留宿主=0）、
  **tauri:dev 全链路**（壳拉起 node 宿主 → 握手 generation=111 → vite 5173 → /studio/version 答话；
  收摊后 8765/5173 无监听、Job Object 收干净）、`check_deps_sync.py` exit 0（两处一致）。
- **产物文件**：`studio/desktop/src-tauri/src/{sidecar.rs,lib.rs}`、`studio/host/src/core/settings.ts`、
  `studio/host/scripts/parity.mjs`、`studio/scripts/{dev-web.ps1,p0_smoke.ps1,smoke_desktop_quit.ps1,
  smoke_web.py,smoke_m9.py,smoke_m10.py,smoke_pair.py}`、`studio/packaging/build.ps1`、
  `scripts/{check_deps_sync.py,setup_venv.ps1}`、`.github/workflows/build.yml`、`studio/.gitignore`、
  上述文档；删除 = Python 栈全量。
- **下一步**：阶段 2 验收已全绿 —— 按计划的唯一一次合入判据，分支可合回主干（合入由用户拍板）；
  导演页（前置 = 引擎锚点原语 E1）仍是不开工项；阶段 3（dsh/agent 接入 = MCP server 起步）细则另写。
---
## 2026-12-13 · studio Node 宿主阶段 0：骨架、缝层与 parity 台架（分支 feat/studio-node-host）

- **做了什么**：按迁移计划（`.kilo/plans/1797132717805-studio-node-plugin-host.md`）立起
  `studio/host/` —— Node/TS 插件式宿主：Cordis（`@deepseek-ai/cordis` 4.2.0 钉版）微内核 +
  薄缝层（`ctx.studio.{paths,config,http}`，事件总线直接用 cordis 自带、不造第二份），Fastify 5 接 HTTP。
  移植 paths / fsutil / settings / sysinfo / caps / cloud 状态 / 启动快照 / 引擎版本号，
  接通 `/studio/version|info|caps|settings|memory|telemetry|startup/status` 七条 +
  `/engine/*` 503 闸门 + 静态托管（SPA 回退 / no-store / 穿越守卫）。
- **parity 台架** `host/scripts/parity.mjs`：同一组探针分别打 Python 参照栈与 Node 栈，
  易变字段（数据根 / 端口 / elapsed_ms）归一后深比；引擎相关路由批次 7 前按预期差异记账；
  `--smoke` 加跑 `smoke_web.py` 打两栈（崩溃点即迁移欠账标记，参照脚本一字未动）。
- **判据**：vitest **65/65** 全绿（含 node:sqlite 决策门）；`tsc --noEmit` 零错；
  `npm run build` 出产物、`node dist/host.js --version` 通；parity 台架：探针 **12/16 对齐、
  静态 2/2 字节级对齐、意外差异 0**、预期差异 4（引擎未接入，批次 7）；smoke 参照栈 0 失败，
  Node 栈 3 失败（全引擎相关）后撞未迁路由 `/studio/pair` 崩 —— 差集即欠账清单。
  报告：`host/reports/parity-2026-12-13T04-13-25.json`。
- **显式记账差异**：Node 无 NVML 绑定（显存走 nvidia-smi 腿；参照 .venv 装了 pynvml，
  telemetry `source` 字段有差、读数同为驱动级）；无系统级 CPU 时间腿（telemetry cpu 恒 null，
  前端按「读不出收起」口径）；`caps.loras.*.family` 恒空串（要引擎 registry，批次 2 补）；
  llm 能力位恒 false（批次 5）；auth 中间件未接（批次 6，台架走回环不受影响）。
- **下一步**：阶段 1 批 1（library / uploads / files / timing_ledger / home_layout 及其路由），
  批批过 parity 台架。
---
## 2026-12-05 · 出图页结果区点开大图：走灯箱 + 缩放 + 去掉那圈卡框

- **报的症**（用户拍）：「绘画结果区打开详情页还是跟队列中一样灯箱方式打开，并支持缩放，去掉边框」——
  结果区那一张图原本只有一枚「打开」直链（浏览器里看原图，不能缩放），队列里的缩略图点上去反而是灯箱。
- **灯箱加一档「看片形态」`bare`**（`lib/lightbox.ts` + `styles.css` 的 `.neo-lightbox-bare`）：那圈卡框
  整圈摘掉（1px 边框 + 卡底 + 卡影 + 内边距 + 圆角 + 内层媒体区那一片灰底），图直接落在遮罩上；
  尺寸放开一档（96vw / 94vh），`:not(.fullscreen-mode)` 让 `F` 全屏那一条（100vw × 100vh）压得住。
  队列 / 素材库 / 提示词库那几处的形态不动（`compact` 那条判定原样）。
- **`composer.resultCard` 加 `onOpenDetail`**：给了才让画面可点（`ns-gen-artifact-open` = `zoom-in` 光标
  + title 说清点下去是什么）；不给就是原样。出片页**不吃**这一发 —— 播放器自带控件与全屏。
- **接线**（`views/image.ts` 的 `openDetail`）：灯箱吃「结果区现在这一叠」（`flattenBatches`，新在前），
  起点落在点开的那一张，`←/→` 在最近几发里走；出处与队列同一份（`artifactUrl`）。缩放 / 平移 / `F` 全屏 /
  `Esc` / 点空白收窗全吃共用件那一套（滚轮 0.5–5x，平移跨翻页保持）。卡上的「打开」直链与三枚动作不动。
- **i18n**：`i18n-en.ts` 补「点开大图预览 · 滚轮缩放」。
- **判据**：`web/tests/js/m20-result-lightbox.test.mjs` **12 条**（`bare` 一档 / 卡框整圈摘掉 / 尺寸不压
  `F` 全屏 / 缩放口径不动 / 单例 / `onOpenDetail` 接线与不吃时原样 / 出片页不接 / 光标 / 出图页吃那一叠 /
  三枚动作与直链不动 / 新句有英文 / 闸清单）。
- **闸**：`npm run typecheck` → 0；`npm run test:js` → 0（`m9d-i18n`：字典 1549 项 / 1297 处唯一中文
  字面量全覆盖；`m9f-lightbox` 旧判据全通）；`npm run build` → 0。引擎侧没动，`pytest` 不重跑。
- **产物**：`web/src/lib/lightbox.ts`、`web/src/composer.ts`、`web/src/views/image.ts`、
  `web/src/styles.css`、`web/src/lib/i18n-en.ts`、`web/tests/js/m20-result-lightbox.test.mjs`、
  `web/package.json`、`docs/web.md`。
- **下一步**：出片页的成片卡（播放器）要不要一发「点开灯箱」看整段（吃同一件，带原生控件）未定；
  编辑页结果区（`views/edit.ts` 自拼卡）同一发未接。
---

---
## 2026-12-05 · 出图 / 出片页记住最近用的家族与参数

- **报的症**（用户拍）：「绘图也最好记住最近使用的家族和参数」——重开出图页，家族落回列表第一家、
  去噪器档 / 采样核 / 调度器 / shift / 尺寸 / LoRA 全落出厂档，每一回都要重挑一遍。
- **新共用件 `web/src/lib/gen-memory.ts`**（进 `test:js` 编译清单，存储口可注入）：
  形状 = `GenParamSeed` 的**白名单子集**（键集逐字照引擎请求契约，与画布节点 `metadata.params`、
  首页参数预设三处同一形状）；出图 / 出片各占一格（`neo_studio_gen.image` / `.video`）互不顶掉；
  读的闸门吃这一页吃得下的那一叠家族（不在就整发不铺，`family_not_for_page` 是内核显式拒的）；
  读不到（没存过 / 存坏 / 隐私模式抛 / Node 里没有 window）一律 null，参数照出厂档铺；
  写档 = 面板逐格改动攒 400 ms 落一次 + 提交那一发立刻落档并撤掉在飞计时；空的一发不覆盖旧档。
- **composer 补一发 `applyStoredValues`**：`genParamChips({seed})` 构造末尾的 `applyFamily()` 会按家族声明
  重铺 shift / 采样核 / 调度器 / 去噪器档 / fps / 锚点噪声，负向提示与 TAE / 放大 / 音轨压根不从 seed 走
  ——存过的这几格必须在它之后钉才钉得住（数字按面板 attrs 与引擎契约夹界，选择档只认这一家列得出来的那一格）。
  首页预设的 `applyGenPreset` 一并改吃这一发（旧版只钉去噪器档，其余全落出厂）。
- **接线**：`views/image.ts` / `views/video.ts`（预设深链 `?preset=` 优先于最近一档；铺上给一句
  「已接上次的出图 / 出片参数 · 家族 · 去噪器档 · N 步」）、`views/canvas/gen.ts`（节点重铺把
  `metadata.params` 整份钉回，「参数随画布落盘」落得住全）。
- **i18n**：`i18n-en.ts` 补「已接上次的出图参数 · {0}」「已接上次的出片参数 · {0}」。
- **判据**：`web/tests/js/m19-gen-memory.test.mjs` **14 条**（白名单形状与脏格、两页分格、家族闸门、
  读不到落 null、攒档与提交落档、在飞计时不许顶掉提交的那一份、两页与画布接线、钉回跑在出厂档之后、
  编译与闸清单）。
- **闸**：`python -m pytest app/tests tests -q` → **377 passed**；`npm run typecheck` → 0；
  `npm run test:js` → 0（`m9d-i18n`：字典 1548 项 / 1296 处唯一中文字面量全覆盖）；`npm run build` → 0。
- **产物**：`web/src/lib/gen-memory.ts`、`web/tests/js/m19-gen-memory.test.mjs`、`web/src/composer.ts`、
  `web/src/views/image.ts`、`web/src/views/video.ts`、`web/src/views/canvas/gen.ts`、
  `web/src/lib/i18n-en.ts`、`web/package.json`、`docs/web.md`。
- **下一步**：编辑页（`views/edit.ts` 自拼请求体，不吃共用胶囊）的最近一档未接；引擎侧同种子同尺寸
  撞名覆盖与缺签名家族（`qwenimage2511/2512`、`flux2-klein`、`wan2.x`）两条旧账未修。
---

---
## 2026-12-04 · 出图结果直接上结果区：SSE 收口口径 + 结果区滚动档 + 打开页面恢复

- **报的症**（用户拍，附截图）：「出图结果应该直接显示到结果区」——输入卡上写「已完成 · 0 张」，
  舞台空着（只有 hero 占位「写一句话，然后生成」），而队列面板与库里有那一张图。
- **根因（两层，都在壳与页面，不在引擎）**：
  1. `app/neostudio/stream.py:_snapshot_fields` 投 `progress` 时**剥掉 `artifacts`**，而终态那一拍
     是**先发 `progress` 再发 `final`**（`stream.py:78-86`）；
  2. `views/image.ts` / `views/video.ts` 的回调签名是 `(_kind, snap)` —— **不吃事件名**，
     一看见 `status ∈ {succeeded,failed,cancelled}` 就 `stop()` 关流。
     于是页面永远只吃到第一个终态事件 = 那份没有产物的 `progress`：
     `mediaArtifacts([])` → 「已完成 · 0 张」→ 一张卡都不铺。出片页同一条（「已完成 · 0 段」）。
     编辑页与画布生成节点是轮询 `engine.job(id)` 取全快照，所以那两条一直好使 —— 症状只在出图 / 出片页。
- **壳（`app/neostudio/stream.py`）**：`_snapshot_fields` 带上 `artifacts`（原样镜像引擎快照；
  引擎只在终态才交回产物，`jobs.py:346`，载荷不因此变大），docstring 钉住「页面认第一个终态事件」。
- **新共用件 `web/src/lib/job-stream.ts`**（判据层，进 `test:js` 编译清单）：
  `runOutcome(kind,status,names)` = `run` / `await-final` / `close` —— `progress` 报成功没带产物
  不收口（等 `final`），带了立刻收口，`final` / `timeout` 一律收口；
  `mediaNamesOf` / `pickMediaNames`（sidecar `.json` 不算一张，事件空了吃作业快照）；
  `RESULT_BATCH_LIMIT = 4` + `pushBatch` / `dropFromBatches` / `flattenBatches`（结果区滚动档）；
  `restoreBatches`（历史行 → 最近几发：只吃本页成功的、`missing` 不铺，细注吃行里的家族 / 宽高 / 种子）。
- **两页接线（`views/image.ts` / `views/video.ts`）**：事件名吃到、按判据收口；收口时事件没带产物
  就补一发 `engine.job(id)` 兜底（老壳 / 丢事件不空手）；结果区改滚动档（`batches` 新在前 +
  `nodes` 名字→卡节点，过档摘最旧那一发整批、删卡随文件一起收）；「摆到画布」交最上沿那一发；
  起手 `restoreResults()` 读 `/studio/tasks` 铺最近 4 发（状态行「结果区载入最近 N 发 · M 张 / 段」），
  本次会话跑过一发就不再恢复。
- **i18n**：`i18n-en.ts` 补「结果区载入最近 {0} 发 · {1} 张 / 段」「进度流断了：这一发没交回产物」，
  并补上上一轮漏掉的「结果在画布里」（`views/canvas/gen.ts` 在用，字典里一直没有）。
- **判据**：`app/tests/test_stream_events.py`（终态 `progress` 必带产物 / 非终态不带 / 投影键不跑偏 /
  终态三字与引擎一致）；`m16-models.test.mjs` 68 → **76 条**（载荷口径、事件收口、产物出处、
  滚动档、删卡收档、历史恢复、两页接线）；`m10-canvas.test.mjs` 的「摆到画布」口径跟着改到滚动档。
- **闸**：`python -m pytest app/tests tests -q` → **377 passed**；`npm run typecheck` → 0；
  `npm run test:js` → 0（`m9d-i18n`：字典 1546 项 / 1294 处唯一中文字面量全覆盖）；`npm run build` → 0。
- **产物**：`app/neostudio/stream.py`、`app/tests/test_stream_events.py`、`web/src/lib/job-stream.ts`、
  `web/src/views/image.ts`、`web/src/views/video.ts`、`web/src/lib/i18n-en.ts`、
  `web/tests/js/m16-models.test.mjs`、`web/tests/js/m10-canvas.test.mjs`、`web/package.json`、`docs/web.md`。
- **下一步**：真机重启桌面端确认「1 张 + 卡片上屏 + 重开页面还看得见最近几发」；
  引擎侧文件名同种子同尺寸互相覆盖那条（`prefix/family/w/h/seed`）仍未收口。

---

## 2026-12-03 · 模型库手动规则整层删除：家族 = 引擎签名一条腿

- **报的症**（用户拍）：「模型库的目录设置是不是就没用了，目前都是引擎自动失败」。
- **读盘核完的实况**（不是猜，脚本 `tmp/check_family_codes.mjs` 读桌面端权威签名缓存
  `data/cache/engine_model_families.json`，949 条）：认出 **429** 条（krea2 194 · z_image 118 ·
  minimax_h3 77 · qwen21 28 · moss 12），认不出 **305** 条 =
  `lora_family_unsupported` **254** + `family_unsupported` **45** + `container_unreadable` **6**
  （K-quant GGUF，引擎 `quant/gguf.py` 显式拒）；失败集中在 `qwenimage2511` 35 / `f2k` 32 /
  `t2v` 20 / `wan2.x` 26 / `sdxl` 3 / `sd` `anima` `step` `svi` 各 1-2 条。引擎侧只登记
  5 家（`<lab>/src/neolab/engine/families/` + `parts/<资产>/lora.py` 的 `lora_detect`）。
- **根因**：不是"自动识别坏了"，是**分组与可用性有两套口径** —— 规则层四条腿里前三条（单文件 /
  目录 / 名称）是"用户说的家"，只有第四条是引擎事实；生成闸门只认引擎事实。于是 305 条在库里
  "有家、有徽标、进家族卡"，选进请求体照样显式 `family_unsupported`。用户拍板：**连名称规则一起删**。
- **后端（`app/neostudio/model_families.py` 重写 653 → 407 行）**：删掉规则读写
  （`normalize_rules` / `load_rules` / `save_rules` / `_dir_hit` / `classify` / `seed_rules` /
  `family_pattern` / `dir_tree` / `RuleError` / `RULE_*`）与 `POST /studio/models/rules` 路由；
  家族 = `_meta_family(engine_family)`，认不出（含 `n/a`）落「未分类」；新增 `fail_code()` 与
  payload 里的 `fail_codes` / `identified` / `unrecognized`；`family_source` 收成
  `engine` / `none` 两值；`main` = 引擎角色（`role == "denoiser"`），目录规则那个排除开关退场；
  缓存键摘掉规则文件指纹。**保留**：签名缓存落点组 `_cache_candidates`、`clear_family_cache`、
  `POST /studio/models/scan`、缺口清单 `model_catalog` 链路。`data/configs/model_families.json`
  停读停写（留在盘上无害）。
- **前端**：`views/models.ts` 删掉「目录设置」整窗（一卡三档：目录 / 名称 / 高级，含批量设家、
  名称规则、单文件规则、自动开关、清空规则）→ 新增**「家族识别」窗**：一开窗说「共 N 项 ·
  引擎认出 X 条 · 引擎认不出 Y 条」，铺签名家族胶囊与**认不出的码**逐条计数，放那两发
  （重扫认不出的签名 / 全清签名重扫按两下）+ 明写 TAE / 放大器的代价。家族卡徽标改口：
  签名家「引擎已验收 N 条」（整家都算），认不出的家「引擎认不出 · 生成用不了」+ 失败码逐条；
  行上徽标带码名（`failCodeLabel`）。`lib/models-view.ts`：`SOURCE_LABEL` 收两值、新增
  `FAIL_CODE_LABEL` / `failCodeLabel`、`buildTags` 摘掉 #标签那一维、`familyMatch` 只剩签名；
  `engine.ts` 删 `saveModelRules` 与规则类型，`ModelLibrary` 摘 `rules`/`dirs`/`tags` 加三枚新字段；
  `composer.ts` 给 TAE / 放大器空候选一句明话（走家族出厂默认，挑别的勾「显示全部模型」）。
- **判据**：后端 `app/tests/test_model_listing_cache.py` 换版 —— 全量口径钉"只有签名一条腿"
  （`n/a` / 两类 `unsupported(...)` 落未分类 + 失败码计数 + 签名家 `verified_count == count`）、
  主模型 = 引擎角色、缓存键吃签名缓存文件指纹（不再吃规则指纹）、HTTP 双口径、
  **`POST /studio/models/rules` 显式 404/405**（沉默成功比报错难查）、重扫后立刻见新分组。
  前端 `m16-models.test.mjs` 65 条（fixture 重铺成签名口径；新增"主模型口径只剩引擎角色"、
  "签名家整家算验收"、"失败码口径"、"家族匹配只剩一条腿"、"家族识别窗没有规则表单"、
  "composer 给 TAE / 放大器空候选明话"）；`m9d-i18n` 30 条新译文 + 零漏包。
- **验收**：`app/tests` **132 passed**、`npm run typecheck` 0 错、`npm run test:js` **EXIT=0**
  （m16 65 / m17 23 / m18 55 全通，i18n 缺项 0 漏包 0）、`npm run build` **EXIT=0**（`web/dist` 已刷新）。
- **文档**：新建 `docs/models-library.md`（口径表 + 真机数字 + 重扫语义 + "要让引擎认得只能补签名"）；
  `docs/architecture.md`（家族过滤表 / 读取路径 / 写侧作废口径）、`docs/dev.md`（缓存键与写侧）、
  `docs/web.md`（家族 = 引擎签名 + 家族识别窗）、`docs/home-cards.md` 与首页卡副标题
  （`家族 · 角色 · 引擎签名`）、`app/neostudio/model_catalog.py` 注释同轮。
- **已认出的代价（用户拍板）**：TAE 解码器与潜空间放大器没有签名 → 生成面板这两格在
  「只看本家族」下候选为空，走家族 `RoleSpec` 出厂默认（面板明说，不静默空着）。
- **下一步**：引擎侧给 wan2.x / flux2-klein / QwenImage 2511·2512 补家族与 `lora_detect` 钩子
  是把那 254 条 LoRA 变可用的唯一路径（Studio 侧不再有入口）；`data/configs/model_families.json`
  可在下次清理时删除。

---



## 2026-12-03 · 模型库「一直显示扫描中」收口（占位符没人摘）


- **报的症**（用户拍 + 截图）：模型库页顶上一句「扫描中…」挂着不走，而底下的胶囊条、摘要行（共 911 项 · 显示 83 项）、家族卡（krea2 28 项 · 引擎已验收 28/28）明明都铺出来了——数据到手了，话没撤。
- **根因**（`web/src/views/models.ts`）：进页时 `list.body.appendChild(el("p", { class: "muted", text: t("扫描中…") }))` 铺的是一句**匿名占位符**，成功路径上没人摘它——后面的 `list.body.append(bar, chips, summary, groups)` 只往后加，`draw()` 只 `clear(groups)`。只有读失败那条走了 `clear(list.body)`，所以「读成功 = 永远扫描中」。
- **修法**（只动这一处）：占位符起名字 `scanning`，清单到手（`data = cache ?? await modelLibrary(false)` 之后）立刻 `scanning.remove()`；读失败那条照旧整块 `clear(list.body)` 再摆错误码，两条路径都不留残句。缓存命中（`cache` 在手）时是同步一句，不闪。
- **判据**：`m16-models.test.mjs` 加一条源码守卫——占位符有名字、成功路径有 `scanning.remove()`、摘的位置在 `await modelLibrary(false)` 之后（与铺列表同一轮），并把「读失败走 clear + errorBox」钉在同一条里。
- **验收**：`npm run typecheck` 0 错、`npm run test:js` **EXIT=0**（m16-models 63 → **64 条**全通，全套一字未红）、`npm run build` **EXIT=0**（`web/dist` 已刷新，桌面壳直接吃到）。后端零改动，不需要重启 Python 服务。
- **下一步**：`views/assets.ts` 里那三处「读取中…」是同一节点改文字（`status.textContent = ...`），不自锁，本轮不动；参考端（`F:\comfy\...`）若要同步这一发，另拍。

---


## 2026-12-03 · 首页板块顺序（创作 → 编辑 → 资源）+ 资源板块补「模型库」入口

- **报的症**（用户拍）：①「首页编辑板块排在创作之前，挪到创作之后」；②「素材改成资源板块，并增加模型库入口」。
- **一处真值**（`web/src/lib/registry.ts`）：`SECTIONS` 顺序改 `create → edit → material`，`material` 的屏上名 `素材 → 资源`（这一板里住的不止素材库）；`models` 描述符补 `section: "material"` + `icon: "cube"` + 卡面两行字 → 首页卡表照旧由 `homeCards()` 派生，不养第二张卡表。顶栏页签顺序与短名「模型」不动（`tabAppIds()` 逐位钉死的那一条不跟着变）。
- **id 锁死**：板块 `id` 与用户版式 `data/configs/home_layout.json` 的 `order`/`hidden` 同源——改名只动 `label`，旧版式照读；`sections: []` 就是走注册表默认序，不用清版式文件。后端 `app/neostudio/home_layout.py` 只按形状存 id，**零改动**。
- **图标**：`lib/icons.ts` 新增 `cube`（一枚立方 = 一箱权重），`lib/home-layout.ts` 的 `CARD_ICONS` 收同一枚（自建卡的图标格也挑得出）。
- **判据**：`m8-home` 的 `order.material` 三条期望补 `models`（资源板块五张：素材库 / 提示词库 / 技能 / 模型库 / 设置），并在「板块顺序」那条里钉死 `SECTIONS = [create, edit, material]`、`material.label === "资源"`、模型库卡在资源板块且标题说全；`m9d-i18n` 吃 `i18n-en.ts` 新增的 `资源` 与新副标题译文。
- **验收**：`npm run typecheck` 0 错、`npm run test:js` **EXIT=0**（M7 11 条 / M8 35 条全通）、`npm run build` **EXIT=0**、`node tmp/i18n_missing.mjs` → `missing=0 unwrapped=0`；按编译产物跑渲染口径（`tmp/check_home_order.mjs`）：创作 6 张 → 编辑 4 张 → 资源 5 张，模型库卡落 `#/models`。用户版式的 `order.material` 补上 `models` 那一格（技能与设置之间，保住设置末位）。
- **下一步**：顶栏页签的「素材」要不要跟着改「资源」（`tabAppIds` 那三条逐位钉死的断言要同轮换）；资源板块里模型库与技能 / 提示词库的先后交给用户在「编辑首页」拖。

---


## 2026-12-03 · 首页卡片弹窗的参数设置初始化提速（清单三层缓存：引擎 memo / 后端线程+lite / 前端共用缓存）

- **报的症**（用户拍）：首页卡片的参数设定弹窗初始化很慢。探针定位（不是猜）：慢的不是"扫描文件"（扫 2742 文件 0.15 s），是**逐发去噪器 header 判定**——签名缓存只粘正判定（`_cached_positive`，负判定永远重判，这条刀是 Z-Image/MOSS 落地后必须有的），真机 `F:\models` 里 51 发"家族清单认不出"的去噪器每次清单都要重读 header；`/studio/models` 又整发跑在 aiohttp 事件循环里；首页卡片弹窗还 `Promise.all([manifest, library])` 都到手才铺面板（家族/尺寸/参数明明只吃 manifest）。
- **C · 引擎 memo（`neo-engine-lab/src/neolab/engine/registry.py`）**：`list_models` 拆成 memo 壳 + `_scan_models` 真扫描体。指纹 = 模型根 + 全库权重文件 `(路径, mtime_ns, size)` + 签名缓存文件 `(mtime_ns, size)` + 已注册家族集 + `detect` 位；命中交**行的浅拷贝**（Studio 的规则合并就地改字段不污染缓存）；`_MODELS_LOCK` 双检（桌面端线程池 + 事件循环并发）。刷新口径三条坑逐条不破：新权重落盘 / 原地重写（mtime 变）/ 清签名缓存 / 注册新家族 / 换根 → 立刻逐发重判。量化形态落进签名缓存（`qform:` 命名空间，含 `plain`；读不动的空串**不落盘**，与"空值粘性"那条坑同口径）。判据 `tests/test_registry_list_models_memo.py` 10 条（含"同指纹不重读""mtime 变要重判""清了缓存要重判""新家族要重判""交拷贝""空串不落盘"）。
- **B · 后端（`app/neostudio/model_families.py` + `model_hub.py`）**：`listing(api, lite)` 加 lite 口径（`LITE_KEYS` 14 枚，跳过目录树/家族汇总/tags-roles-quants-sources 计数/规则表）；`listing_cached`（TTL 30 s，键 = 模型根 + 规则文件指纹 + 签名缓存文件指纹 + 引擎就绪位 + lite 位，`LISTING_LOCK` 双检）；三条路由（`/studio/models`、`/gaps`、`/scan`）整发扫描挪进 `asyncio.to_thread`（与 canvas/media/llm 同一口径）；写侧点名作废（规则写入、生成名称规则、清签名重扫、取件补齐落位 `_finish`）。判据 `app/tests/test_model_listing_cache.py` 11 条（lite 形状、全量不削、命中、lite/全量互不顶、作废、TTL、键随规则/根变、路由在独立线程、HTTP 双口径、规则与重扫后立刻见新分组、补齐落位作废）。
- **A · 前端（`web/src/lib/model-cache.ts` 新件 + 六处接入）**：全工程唯一一份清单缓存（TTL 30 s、在飞去重、lite/全量各占一格、`generation` 作废代数 = 作废后在飞结果不落盘、失败与 null 不缓存死）+ `libraryRows/manifestOnce/warmModelLibrary/invalidateModelLibrary/modelCacheStats`；只吃 `engine.ts` 的类型，取数口默认动态 import、测试注入假口。`engine.modelsLibrary(lite)` → `?lite=1`；`composer.modelPanel/genParamChips` 的 `modelRows` 收数组**也收 Promise**（行一到就重铺角色行与 LoRA 行，面板不等它才铺；读失败写进面板提示行）；首页卡片弹窗去掉 `Promise.all` 门（面板只等 manifest 就铺）并删掉"每开一次弹窗后台重扫一发"那一刀；`main.ts` 引擎在线即预热，`views/home.ts` 进编辑态与 `lib/home-editor.ts` 开弹窗都预热；`views/models.ts` 写侧全部作废（规则/批量/重扫/刷新/补齐 `done_count` 变大）。判据 `web/tests/js/m18-model-cache.test.mjs` 53 条（含源码守卫：面板不等清单、不写第二份缓存、引擎就绪即预热）+ `m8-home` 页面契约换版 + `m16-models` 的 composer 断言换版。
- **顺带收掉的两处**：`HubState` 类型缺 `done_count`（后端一直在给，前端读不到 → 补齐落位看不见）补上；根 `tests/test_studio_api.py::test_home_layout_save_normalizes_and_reset` 的旧断言按现口径改（`target:"edit"` 没钉模式 id 的卡照存不丢——静默删用户排好的格子是最难查的一类坑，弹窗保存门才管"新卡必须挑一发模式"）。
- **验收**（真机 `F:\models` 911 发权重，脚本 `scripts/tmp/perf_m18.py`）：真冷档（签名缓存空）6.0 s → 同指纹 memo 命中 **49 ms**；进程内首扫 2.96 s → 引擎 memo 命中后 full 110 ms / lite 67 ms；`listing_cached` 命中 **1.1 ms**；payload lite/full = 90%（行本体占大头）。判据全绿：`neo-engine-lab` `python -m pytest -q` EXIT=0（GPU 件由资源窗 skip）、Neo-Studio 根 `python -m pytest -q` **375 passed**、`app/tests` **131 passed**、`npm run typecheck` 0 错、`npm run test:js` 全绿（m18 53 条）、`npm run build` 过。文档同轮：`docs/dev.md`（新建：跑测命令/纪律/实测数字/已知卡点）、`docs/architecture.md`（新增「模型库清单的读取路径」）、`docs/web.md`（新增「数据读取的共用缓存」）、`docs/home-cards.md`（配卡那一节的旧口径换版）、引擎 `docs/engine_api.md`（新增 memo 一节）。
- **下一步**：把 `.clinerules/AGENTS.md`（两份规则文件）里新增的三条口径同步进仓库内的规则文件——两份 AGENTS.md 目前不在仓库里（文档指向它的地方是悬的）；首页卡片弹窗的清单预热加"进度可见"；模型页的目录树读取也走同一份缓存键。

---


## 2026-12-01 · 同轮补丁：出片页 chip 行铺空、画布卡面停在「读取中」、出厂档收成一份、卡面胶囊不再一颗一行

- **报的症**（探针实测，非猜测）：① 出片页 `.ns-gen-chips` 行在、子为空（0 颗胶囊，页面无任何报错）；② 画布生成节点卡面停在「生成参数读取中…」；③ 新节点一上来「25 步」、出片卡写「1024×1024」（出片出厂应是 768 方档 / 8 步）；④ 卡面参数那一行铺成 2~3 行（一颗胶囊占满一行）。
- **① 出片页空行的真因**：共用件在构造末尾就铺家族出厂档（`composer.ts:1599` 的 `applyFamily()` → `:1529` 的 `o.onFamily?.(host)`，`:1122` 的 `onLoaded` 同一条线），出片页的 `onFamily / onLoaded` 直接 `applyMode()` —— 那一会儿这一发工厂还没建完，`chips` 与 `modeChip` 都还没落位（TDZ），工厂在 chip 行 append 之前抛掉，行壳留下、子全空、页面吞掉异常不留 console 痕迹。修：两处回调挪进 `queueMicrotask`，工厂建完再铺（`views/video.ts:101-104`，注释写明「为什么不能直接铺」）。
- **② 卡面停在占位行**：`warm()` 只把胶囊建起来、没重画节点层，首层是 manifest 到手之前画的那一行。修：建起控件就 `ctx.renderNodes()`（`views/canvas/gen.ts:209-218`）。
- **③ 出厂档两处各写一份** → 收成一份 `lib/gen-params.ts:GEN_KIND_DEFAULTS`（image 1024² / 25 步，video 768² / 8 步）：`composer.genParamChips` 的宽高与步数出厂值读它，画布卡面摘要 `model()` 也读它（`gen.ts:229-232`）；`canvas-store.nodeParams()` **没存过的格一律留空**（width/height/steps/cfg/shift/fps/duration 全交回家族声明），不再替家族填 1024² / 25 步 / CFG 4 —— 家族声明（`sampling.default_steps`、`video_sampling.fps/shift_video/keyframe_noise`、`default_duration_sec`）才是出厂档的出处。
- **④ 胶囊一颗一行**：`.ns-canvas-gen-ctl .ns-chip { width: 100% }` 把每颗钉成一行。修：胶囊 `width: auto; flex: 1 1 auto`，裹在 wrap 里的壳才在 wrap 内吃满（`styles.css:3930-3942`）。实测出图 / 出片卡面控件都是 26 + 28 = 60px（家族一行、参数一行）。
- **判据**：`m11-ui` 钉出厂档那一条从「composer 里写死 `isVideo ? 768 : 1024`」改成钉 `GEN_KIND_DEFAULTS` 存在且出片落 768 方档 + composer 读这一份（不许两处各写）；`m10-canvas` 的 `nodeParams` 断言补「没存过就留空」。
- **验收**：`tsc --noEmit` 0 错、`vite build` 过（480KB / gzip 172KB）、`npm run test:js` 全绿 EXIT=0、`node scripts/i18n_missing.mjs` → `TOTAL 0`。headless Edge + CDP 打 `http://127.0.0.1:8765/` 实测 DOM：出图页 4 颗单行、出片页 6 颗单行（家族 / 模式 / 尺寸 / 时长 / 参数 / 提示词），t2va 模式下五枚素材落点全 `hidden`；画布两台生成节点出真控件（家族胶囊 + 尺寸 /（时长）/ 参数 + 运行钮 + 「家族 X · W×H」摘要，出片卡写 768×768），无「生成参数读取中…」残留；节点 330×262 内 `.ns-canvas-gen` 高度 260 = clientHeight（卡面内容不溢出，scrollHeight 多出的 10px 是四角尺寸柄按设计探出框外）。**后端零改动（8765 服务不需要重启）**。
- **下一步**：画布生成节点接「一次出几张」与提示词行（参考端 `countChip` + 串联车尾那一枚）；出片节点接锚点（首帧落 `video_in`）；训练页（M16 续）。

---

## 2026-12-01 · 顶栏页签改名 + 分组，生成参数胶囊收成共用一件（出图 / 出片 / 画布生成节点）

- **报的症**（用户拍）：①「顶栏页签名太长、顺序不对、生图与生视频该挨着画布」②「画布上的生成节点只有家族 + 比例两枚下拉，参数不在卡上改 —— 与绘画页 / 出视频页那三枚胶囊是两套东西」。
- **① 页签那一排（注册表派生，只在注册表点一次名）**：`lib/registry.ts` 的 `STUDIO_APPS` 重排 —— 画布从素材之后提进核心链（紧跟出片）；页签文字收短 `生图 → 绘图`、`生视频 → 视频`、`模型库 → 模型`（首页卡的 title 保留完整说法「生成图片 / 生成视频 / 模型库」）；描述符多一枚 `tabGroup`，新增 `TAB_GROUPS` + `tabApps()`（id + 文字 + 组）。`main.ts` 的 `PAGES` 改由 `tabApps()` 派生，`buildNav()` 只在组与组的边界落一条 `.nav-sep`（1px 细线、线里不写字，参考端设置页 `.ns-settings-sep` 同一条语言）：`首页 / 绘图 / 编辑 / 视频 / 画布 | 素材 / 提示词 / 技能 / 模型`。页签条溢出横滚、触摸档 44px 那两条不变。
- **② 共用参数胶囊 `composer.genParamChips`（出图页 / 出片页 / 画布生成节点同一件）**：模型家族弹窗 + 尺寸 chip +（出片多一枚时长 chip）+ 参数面板全在这一件里，按 `kind` 分档 —— 家族出厂档（`sampling.default_steps` / `cfg_min·cfg_max` / `kernels` / `schedulers` / `shift` / `quant_formats` / `video_sampling` 的 fps·shift_video·keyframe_noise）、CFG 钉死与种子 0 不铺壳、去噪器档只一档就收行、负向提示与音轨按能力位显隐，全一份实现。档位表（出图 9 档 / 出片 7 档 / 画布 3 档）、秒数档 `5/8/10/12/15`、帧网格换算与画布出厂默认（1024² / 25 步 / CFG 4 / 24fps / 5 秒）搬进新层 `lib/gen-params.ts`（纯逻辑，进 `test:js` 编译清单）。出片页只留「模式 chip + 素材落点 + 锚点/TAE/放大/音轨的显隐」，两页不再各铺一份控件。
- **③ 画布生成节点吃同一件**：`views/canvas/gen.ts` 卡面两行 —— `.ns-canvas-gen-skill`（模型家族）+ `.ns-canvas-gen-params`（尺寸 /（出片时长）/ 参数 / 运行钮，跑着时多一枚取消），全部 `runKind(node) !== null` 三类节点都有；类名沿用参考端 `gen-controls.js` 那一族，不改名。胶囊**按节点签名存一份**（`kind|家族|家族表长|跑没跑`）：画布每改一格参数整层重画，签名没变接同一块（下拉焦点与滚动位置留着，挂在 body 上的面板不被重建），签名变了才 `dispose()` 换新的；`warm()` 在 manifest 到手时把每台生成节点的胶囊建起来（参数面板一开就有内容），页面 `renderNodesLayer` 里 `pruneNodes()` 收掉没了的节点的控件与浮层。
- **④ 参数落盘与进度**：`metadata.params`（`CanvasNodeMeta` 新键，整份 `GenParamSeed`）是节点这一发的自定参数，任何一格改动 → `values()` 写回 + 镜像 `family/width/height(/fps/duration)` 散字段 + `markDirty()`，随画布落盘、复制节点跟着走（后端 `_clean_node` 把 metadata 整份透传，无需后端配合）；`nodeParams()` 读回来时散字段优先、params 次之、契约默认最后（旧版画布文件照读）。运行请求体那一整份由 `chips.payload()` 出（出图 14 键含 `attn`、出片 18 键含 `frames/fps/tae/upscale/audio/keyframe_noise`），画布不再自己拼一份、也不自己算帧网格。进度每来一格只改那一台节点卡上的状态行（`lib/canvas-store.ts` 新增纯函数 `genStatusText`，`nodes.ts` 出 `paintGenStatus`，页面 `updateGenStatus` 接进 `ctx`），不再整层重画 —— 参考端 `gen-controls.js` 钉的就是这一条。
- **判据**：`m7-base` 10 → **11 条**（新增页签分组判据：`tabApps()` 与 `tabAppIds()` 同序、组一段排完不来回穿、`.nav-sep` 只在边界落一条 + CSS 里就一条 1px 线）、页签顺序断言三处跟着改（`m7-base` / `m10-canvas` / `m11-ui`，画布排 `video` 之后）；`m8-home` 的内置卡默认序跟着注册表改（`image, video, canvas, reverse, reverse-video, pose`）；`m11-ui` 把钉在两个生成页源码上的档位/壳值断言改钉共用件（`genParamChips` 里 `paramChipText` / `onPanelOpen` / `paramBody.querySelectorAll` / `promptCustomSize`，`gen-params.ts` 里档位值与秒数档），并把帧网格判据从「测试里复刻一份算法」改成真调 `frameGrid / framesForSeconds / frameGridOf / defaultDurationSec / secondsOfFrames`；`m16-models` 的 quant_formats 与 default_steps 断言改钉共用件；`m10-canvas` 91 → **94 条**，新增三条：`genStatusText` 五档文案（含 `{done}/{total}` 具名占位）、`nodeParams` 的整份/散字段/出片档读回、画布吃共用件（`ns-canvas-gen-skill/params` 类名、`dispose`/`pruneNodes`/`warm`、参数写回 `metadata.params` 与散字段镜像、`payload()`、状态行局部更新、`.ns-canvas-gen-ctl .ns-chip` 进手势层白名单）。
- **顺带收掉的两处旧坑**：`genStatusText` 把 `RUN_LABELS.progress/done` 的**具名占位**（`{done}` / `{total}` / `{n}`）填上了 —— 原先 `tf()` 只认 `{0}` 那形，画布状态行与 `ctx.setStatus` 铺的是模板原文；`modelPanel` 的 LoRA 行与角色行加了 `onChanged` / `seed` 还原（节点存过的主模型与 LoRA 在候选里认不出时也列在栏里，标「已存 · 不在候选」，请求照发、内核显式拒），`chipPanel` 多了 `dispose()`。
- **验收**：`tsc --noEmit` 0 错、`vite build` 过（480KB / gzip 172KB，595ms）、web `test:js` 全绿（M7 11 / M8 20 / M9a 31 / M9b 45 / m9e 32 / m9d-i18n 字典 1349 项 · 1167 处字面量全覆盖 / m9f 13 / M9g 12 / **M10 94** / M11 三份 / M13 / M14 26 / M15 28 / **m16 47**）、root `npm run test:js` 17 pass 0 fail、`node scripts/i18n_missing.mjs` → `TOTAL 0`（新译 7 条：`绘图 / 模型 / 已存 · 不在候选 / 参数面板标题 / 生成参数读取中… / 家族 {0} · {1}×{2} / 内核自定义…变体在下方提示`）。后端零改动（8765 服务不需要重启）。
- **下一步**：画布生成节点把「一次出几张」与提示词行也接进同一件（参考端 `countChip` + 串联车尾那一枚）；出片节点接锚点（首帧落 `video_in`）；训练页（M16 续）。

---
## 2026-11-30 · 尺寸档位参照源 ComfyUI-Neo-Studio 的口径（出图 / 出片），壳上只铺像素对

- **报的症**（用户拍）：尺寸档值是本仓自己定的（出图 1024×576 等、出片 480×256 等），和源项目 `ComfyUI-Neo-Studio` 出图页 / 出片页的档位口径不一致；「只是大小和比例参照一下，不加控件」。
- **① 出图页档位**（`image.ts:SIZE_CHOICES`）：参照源出图页的长边档（源 `COMMON_EDGES` = 1024 / 1280 / 1536 / 1792 / 2048 / 2560 / 3072，本仓引擎尺寸上限 2048，只取 1024 / 1280 两档）× 源常用比例 8 档（源 `COMMON_RATIOS` 里 1:1 / 16:9 / 9:16 / 4:3 / 3:4 / 3:2 / 2:3 / 21:9），宽高按引擎口径 32 对齐（16:9@1280 → 1280×736，21:9@1280 → 1280×544）。外加 1:1@1280 那档。**壳上只铺像素对**（`label: ${w}×${h}`），比例名 + 长边进 `title` 悬浮（`tf("{0} · 比例 {1} · 长边 {2}", …)`）。
- **② 出片页档位**（`video.ts:SIZE_CHOICES`）：参照引擎 `media/refs.py` 的官方 H3 canvas 规则（短边 768、面积上限 768×1344、两轴 round 到 32）—— 7 档（1:1 / 16:9 / 9:16 / 4:3 / 3:4 / 3:2 / 2:3），**16:9 = 1344×768**。壳上同样只铺像素对（比例名 + 短边进悬浮）；默认值由 `480,256` 换成 `768,768`（短边 768 的方档），`width` / `height` 两枚数值载体同步 `768`（`min: 64`，`step: 32`）。
- **判据**：`m11-ui` 的尺寸判据换成逐页断言 —— 出图：档位值钉源口径（`\[1024, 1024, "1:1"\]` / `\[1280, 736, "16:9"\]` / `\[1280, 544, "21:9"\]`）+ 壳上像素 + 悬浮模板 `{0} · 比例 {1} · 长边 {2}`；出片：7 档（`\[768, 768, "1:1"\]` / `\[1344, 768, "16:9"\]`）+ 壳上像素 + 悬浮模板 `{0} · 比例 {1} · 短边 {2}` + 默认值 `768,768`；旧值（`1024×576` / `1216×896` / `480×256` / `512×256`）整批断言不许存在。
- **验收**：`typecheck` 0 错、`vite build` 过、`test:js` 全绿（`m11-ui` 47 条 / `m10-canvas` 91 / `m16-models` 40 / `m15-reverse` 28 / `m11-llm` 31 / `m11-skills` 25 / `m9d-i18n` 1333 项字典）；布局探针 `probe.mjs`（`?cb=${Date.now()}` cache-buster 防构建缓存假象）实测出片页整行 **656px ≤ 卡内 696px（单行 +40 余量）**，出图页 420px 单行，`flex-wrap: wrap` 兜底在位。引擎 `pytest` 273 passed；studio `pytest` 208 passed（`test_gguf_role_is_directory_not_extension` 第一轮因 C 盘 Temp 满而 FAIL，`--basetemp=D:\tmp\neo-basetemp` 单跑通过）。
- **下一步**：出片页首帧图 → 画布接线 → 训练页（M16）。

---
## 2026-11-30 · 生成页两处「不一致」收掉 + 内核自定义六行下拉收成三档

- **报的症**（用户带截图拍）：①「初始化的时候是 25，点击一下才变成 8 步」②「提示词 clip 的样式不太对」（壳里一格一格方框）③「视频 VAE 在引擎中默认改成 int8；TAE 和空间放大器是可选的，作为扩展，默认不显示，否则 6 项下拉配置看起来太多；VAE 其实也很少变更，直接做成选择框显得选择很多，可以弱化」。
- **① 初始 25 步**：家族出厂档（`sampling.default_steps`）是 `applyFamily()` 写进 `steps.value` 的，**代码写的 `.value` 不吃 `input` 事件**，而 chip 上的关键值在 `applyFamily()` 之前就算好了 —— 出片页收尾调了 `applyFamily()` 没回填壳，生图页连收尾那一句都没有（只有换家族才回灌）。改：两页收尾都 `paramChip.setValue(paramChipText())`，`onFamily` 也回填。探针实测（页面一次都不点）：出图 **「8 步 · CFG 1」**、出片 **「8 步 · 种子 0」**。
- **② 壳里一格一格方框**：件是 `<button>`，`.ns-chip-part` 只写了 `border-left` 分隔线，**UA 的 button 上/右/下边框没人关**，比壳那副 6% 白显眼得多 → 三件各画一个框。改：`appearance: none` + `border: 0` 先清四边，再只留分隔线；壳自己把 `border` / `border-radius: 999px` / `background` 铺齐，`overflow: hidden` 只为把悬浮底色裁进圆角（宽度由 `flex: none` 钉住，不会被挤扁）。探针实测：件的上/右/下边框 **0px**、只有非首件 `border-left: 1px`，壳 104px / 26px / 12px / 999px。
- **③ 六行下拉收成三档**（`composer.ts` 的 `buildRoles`）：分档吃家族声明，不写角色名单 —— `RoleSpec.required=false` 的是**扩展**（视频家族的 TAE 解码 / 潜空间放大器）→ 默认收起，一行「扩展（TAE / 放大权重）▾」点开才摆（收起只是不铺这一屏，下拉照旧在 `roleSelect` 里，「只发你改过的那几格」的语义不变）；名字含 `vae` 的是**附属**（视频 VAE / 音频 VAE，很少换）→ 两格并一行 + 一行说明档「VAE（很少换 · 家族出厂那发就够）」，不各占整行；其余是**核心**（去噪器 / 文本编码器）。探针实测出片页：默认铺 **4 行**（核心 2 + VAE 并 2），`ns-model-adv` 初始 `hidden=true`，点入口后 `offsetParent !== null`。
- **判据**：`m11-ui` 43 → **44 条**，新增「六行角色下拉不铺成一堵墙 —— VAE 两格并一行、可选扩展默认收起」（含 `RoleSpec.required` 分档、`ns-model-pair` 两列、`ns-model-adv[hidden] { display: none }`、收起不许把下拉摘出状态）；控件档补 `.ns-model-adv-toggle` 12px，说明档补 `.ns-model-aux-title` 11px；`i18n-en` 补 4 条到 **1320 项**（扫描 1172 处中文字面量全覆盖）。`typecheck` 0 错、`vite build` 过、`test:js` 全绿。
- **引擎那条「视频 VAE 默认 int8」已落地**（未提交，working tree）：`minimaxh3.py` 的 `VIDEO_VAE_FILE` 换成 `minimax_h3_video_vae_int8_convrot.safetensors`（2.95GB 读盘 vs fp16 4.85GB），`RoleSpec.default` 同步换那发文件，注释写明口径 —— int8 码文件**装载时反量化成 fp16 前向**（`load_video_vae` 是 `build_empty(dtype=fp16)` + `iter_weights(out_dtype=fp16)`，量化直算核只挂 `Linear.weight`，VAE 是 conv 为主），默认省的是**读盘**，不是显存；要 fp16 原文件在「视频 VAE」行显式选。同轮把出片家族 `SamplingSpec.default_steps` 钉成 8（出片口径，与 `VideoRequest.steps` 默认 8 对齐）。引擎侧判据 `test_video_vae_factory_default_is_the_int8_file` 钉了档位文件名 == `VIDEO_VAE_FILE` == `VIDEO_VAE_DEFAULT.name`、`H3_VIDEO_VAE_FILE` 路径指向那发int8文件、`quant_ok` 空 = 不执法（int8 / fp16 两发都吃得下）。
- **下一步**：引擎侧默认口径拍定后改 `minimaxh3.py` 的 RoleSpec.default（带引擎侧判据）；出片页首帧图 → 画布接线 → 训练页（M16）。

## 2026-11-30 · 生成页 chip 行收干净：提示词入口一颗一体胶囊、壳上只显关键值、宽高不在参数面板里

- **报的症**（用户三条一起拍）：①「还不够紧凑」②「这里的步数也不一致」③「高、宽在另外一个 clip 里面，这里参数不需要」。
- **为什么不紧凑**：壳吃了通用 `.ns-chip` 的 `max-width: 250px`，而 `<select>` 照「最宽那一项」定宽 —— 池里 60 字的提示词把整颗 chip 顶成 250px 一条（Edge headless + CDP 探针量 computed 实测）。壳自己写 `overflow: hidden` 时还允许被 flex 收缩，实测壳被挤到 48px、里面的件要 120px（件被裁）。三条硬规矩钉进判据：壳不吃 250px、壳 `flex: none`、入口那件定宽 92px + 长名字交给省略号。
- **步数不一致**：家族预设那类是代码直接写的 `.value`，不吃 `input` 事件 —— 监听只认用户敲的那一下，壳上就停在「25 步」而面板里已是「8 步」。关键值改在「打开面板」那一下按输入框现值重算（`chipPanel` 的 `onPanelOpen` → `paramChip.setValue(paramChipText())`）。
- **宽高退了**：尺寸那一档（含「自定义」）全在「尺寸」chip 里，参数面板不再铺「宽 / 高」行；「自定义」走 `promptCustomSize()` 弹窗（实时 32 对齐检查，Esc / 遮罩 / × 三条退路都算不改了），`width` / `height` 两枚 input 只作数值载体（不挂载，请求体与 meta 文案照旧从它们取值）。
- **一体胶囊**：`chipGroup()` = 一副壳 + 文字入口 + 两枚 `chipIconBtn` 图标件（图标 12px，平时弱色、悬浮才亮）；生图页那颗从 250px → **110px**（件合计 108px，不被裁）。壳里不铺名称档，名字在 `title` / `aria-label`。
- **判据**：`m11-ui` 的「一体胶囊」判据补三条紧凑硬规矩；「chip 壳上不铺名称档」那条补「打开面板重算关键值 + 宽高不在参数面板里 + 自定义尺寸有弹窗」；`m9d-i18n` 字典补 4 条（自定义尺寸标题 / 需 32 对齐 / 对齐通过 / 好）到 1316 项、扫描 1168 处中文字面量全覆盖。`typecheck` 0 错、`vite build` 过、`test:js` 全绿（LLM 31 / 技能 25 / 模型 40）、`pytest` 287 passed。探针脚本 `web/.tmp/probe.mjs`（一次性量版式，不进判据）。
- **下一步**：出片页首帧图 → 画布接线 → 训练页（M16）。

## 2026-11-30 · 生图输入框收干净：增强 / 反推 / 摆到画布不在写提示词那一行，chip 字号两档统一

- **报的症**（用户四条一起拍）：①「反推按钮不应该出现在生图输入框」②「增强按钮也不出现生图输入框」
  ③「摆到画布应该在已经生成的结果上出现」④「输入框上的 chips 字体大小不一致，家族弹窗里面的字号也不一致」。
- **为什么这几颗本就不该在生图输入框**：生图页在上一轮已被拍成**纯文生图**（本页不摆参考图，图生图归编辑页），
  于是「反推」在按生成之前根本没有成片可吃（点下去只有一句"先生成一张"）；「增强」是写细提示词的链，
  出片页 / 编辑页 / 提示词库各有自己的入口；「摆到画布」是**结果**的动作，输入框那一行是写提示词与选模型的地方。
- **落点**：
  - `views/image.ts`：删掉「增强」「反推」两颗胶囊（`studio.llmEnhance` / `studio.llmReverse` 在这一页不再被调用，
    chip 行只留「存为提示词」）；`normalizeReverseLang` 的导入随之删掉（`noUnusedLocals` 会红）。
    生图页那发交画布的坐标顺手改成 `artifactMediaId(name)`（出片页早已归一，这里漏了一条）。
  - `composer.ts`：`GenPage` 新增 `resultsBar`（`.ns-gen-results-bar`，钉在舞台第一个子位），
    `addResult` 改成 `stage.insertBefore(node, resultsBar)` 并把条放开 —— 结果永远插在条之前，
    条不跟着新一发往下跑；`views/image.ts` / `views/video.ts` 的批量「摆到画布」从 `page.chips` 改钉到
    `page.resultsBar`。结果卡上那枚单张「摆到画布」（`resultCard.onPlace`）照旧。
  - `styles.css`：`.ns-gen-results-bar` 走 `grid-column: 1 / -1` + `position: sticky; top: 0` 垫一层
    `--ns-bg` 渐变（卡片从条底下滚过去不出现半张卡压在字底下）；`[hidden]` 显式收起（author 的 display 压过 UA）。
- **字号收成三档**（chip 行与家族弹窗之前是三档并排：标签 11 / 值 12 / 尖角 9，面板里 11 与 12 混铺）：
  - **控件档 12px**：`.ns-chip` 壳、`.ns-chip-label`（11→12）、`.ns-chip-value`、`.ns-chip-select`（`inherit`）、
    `.ns-param-panel` 容器、`.ns-panel-title`（11→12）、`.ns-model-row > .ns-model-label`、`.ns-param-row > .ns-param-label`、
    `.ns-model-scope-row`（11→12）、`.ns-lora-add`（11→12）、`.ns-lora-strength` / `.ns-lora-del`、
    `.ns-param-row > .input`、`.ns-gen-prompt`、`.ns-gen-run` / `.ns-gen-cancel`（顶栏页签 `.nav-btn` 是顶栏那一档 13px）；
  - **说明档 11px**：`.ns-model-hint` / `.ns-panel-hint` / `.ns-lora-hint` / `.ns-param-hint` / `.ns-param-foot` /
    `.ns-gen-count` / `.ns-param-samples`；
  - **徽标档 10px + 箭头档 11px**：`.ns-chip-badge`（计数角标）、`.ns-chip-caret`（9→11，比正文小一号）。
- **第一版收成 12px 之后用户仍说「字体大小还是不一致」—— 拿 Edge headless 探针实测才找到真根因**
  （探针：把 `dist` 的 CSS 挂到一张临时页上，`getComputedStyle` 逐元素读字号与颜色，另用 canvas 量同一串
  文字在 12/13/14px 的真字宽当尺）：
  - **`font: 12px/1 inherit` 是无效 CSS** —— `inherit` 不能当简写的一个分量，整条声明被浏览器丢掉。
    于是 `.ns-chip` 壳、`.ns-gen-prompt`（吃了 UA 的 13.33px）、`.ns-lora-add`、`.nav-btn` 全在按
    body 14px 渲染，而 `.ns-chip-label` 那条 `font-size: 12px` 认账 → 同一颗胶囊里「尺寸」12px、
    旁边的「1024×1024」（select 里的字）14px。拆成长手（`font-family: inherit; font-size: 13px; line-height: 1;`）
    才真生效，5 处全拆。
  - **同字号还不够**：标签走 `--ns-dim` 灰、值走 `--ns-fg` 亮、原生 select 吃 UA 纯白，暗底上亮字发胀，
    同字号也读成大小不齐 → 这一档的标签与值统一走 `--ns-fg`，原生控件 `color: inherit`。
  - 顺带补上此前**一条规则都没有**的三件（跟着 body 14px）：`.ns-param-select`、`.ns-model-check`、`.ns-param-samples`。
  - **弹窗自己不写字号 → 里面「通用控件」全吃 body 14px**（第二轮探针在家族弹窗里量到的，就是用户那张截图）：
    通用 `.input` 写的是 `font: inherit`，`.ns-param-panel` 容器没写字号，于是「生成家族」顶上那枚家族选择
    （`select.input.select`）14px、下面角色行 12-13px 并排。给容器钉 `font-size: 12px` +
    `.ns-param-panel .input/.textarea/select/textarea/button { font: inherit }` 整排才齐。
  - 探针同时证伪了「Chromium 把表单控件字号抬到 13px」这条猜测：12px→13px 时 select 的字宽与 canvas
    真字宽同差 8.3px，控件老实认 CSS 的字号 —— 字号漂全是 CSS 一档一类自己写出来的。
- **判据**：`m11-ui` 40→41 条（新增「chip 行与家族弹窗只三档字号」逐类钉字号与颜色 + 结果条只定义一次且
  `[hidden]` 真收起）；控件档逐类钉 **12px**（`pxOf ≠ 12` 就红，11 / 13 / 14 混铺全拦）、钉 `.ns-param-panel`
  容器字号 + 钉「弹窗原生控件 `font: inherit`」那条规则存在、钉「带 px 的 `font:` 简写里出现 `inherit` 就红」、
  钉「标签与原生控件同色」、钉「顶栏页签 `.nav-btn` 是顶栏那一档 13px，不跟 composer 控件档」；
  `sizeOf` 先剥注释再挨个规则头扫（注释里的旧写法不算生效，`font-family` 不误读成字号）；
  `m11-llm` 31 条把页面契约改钉成「生图页不接 `llmEnhance` / `llmReverse`、chip 行不铺增强 / 反推」，出片页四条照钉；
  `m15-reverse` 那条「编辑页那颗反推」（读的一直是 `views/image.ts`，标签是旧的）改钉成
  「生图页不铺反推胶囊 + 出片页那颗吃 `llmReverseVideo` 并说得出 `res.cached`」；
  `m10-canvas`「摆到画布」那条加钉 `page.resultsBar.append(placeBtn)`、`page.chips.append(placeBtn)` 不许存在、
  `stage.insertBefore(node, resultsBar)`、`.ns-gen-results-bar[hidden]`。
- **闸**：`web` 侧 `npm run typecheck` 干净、`npm run build` 过（`index-DJk4UTfN.js` / `index-KOvkfFJI.css`）、
  `npm run test:js` 全绿（`m9d-i18n` 字典 1310 项 · 1162 处唯一中文字面量全覆盖，`m10-canvas` 91、`m11-llm` 31、
  `m11-ui` 41、`m15-reverse` 28、`m16-models` 40）；本轮只动前端，`pytest -q` 287 过不变。
  8765 交的就是新构建（`/` 引 `index-KOvkfFJI.css`，取回 200，无效简写命中 0 处），浏览器逐元素实测
  chip 行 + 家族弹窗 + 参数面板：壳 / 标签 / 值 / 家族选择 / 角色标签 / 角色下拉 / LoRA 行 / `+ 添加 LoRA` /
  `✕` / 参数标签 / 数值框 / 生成钮 / 提示词框**全 12px 且全走 `rgb(221,221,221)`**，
  尖角 11px、说明 11px、角标 10px。
---
## 2026-11-29 · 任务中心持久历史 + 显存读数 + 结果卡两枚动作（M16 续 · 用户三条一起拍）

- **拍的三件**（原话）：①「任务中心要有历史，重启不能空」②「队列面板要显示显存占用（用了多少 / 一共多少）」
  ③「结果卡的图要能打开所在目录、能删掉，sidecar 不能当成品显示」。
- **口径**（先读参考端，不凭空设计）：持久化照参考端 `studio/task_center.py`（`MAX_TASKS=200` / TTL 7 天 /
  进行中优先 / 重启把 queued·running 收 `failed` / 写库失败只 warn）；读数条照参考端
  `web/queue-panel.js:94-95,411-415,454-456,546-558`（**已用/总量** + 60%/85% 两档 + 「清理」报释放量）；
  结果卡两枚动作照参考端 `web/image-edit.css:573-575` 的 `.ns-gen-open-dir` + 删除钮（类名不改名）。
- **落库点为什么在读侧**（目标端与参考端唯一的形态差）：引擎 `JobStore` 是进程内 dict、没有回调
  （`neo-engine-lab/src/neolab/engine/jobs.py:38`），迁移方案第 2 节第 4 条钉着「引擎契约不改」——
  于是 Neo-Studio 在**提交时 + `GET /engine/jobs` 读侧 + SSE 终态**三处落库，引擎仓库一行不动。
- **后端落点**：
  - `app/neostudio/task_center.py`（新增）：`studio_tasks` 表（18 列，含 `started`/`finished` 让历史行
    也算得出耗时）、`record_snapshot`（签名去重的 upsert + 裁剪）、`list_tasks`（进行中优先）、
    `mark_stale_active`、`GET /studio/tasks?limit=`（钳到 `[1, MAX_TASKS]`）；
    `paths.tasks_db()` = `<数据根>/tasks.db`（随数据根与 dev 重定向走）；
  - `service.py`：提交口 `?page=` 认页落点并落一条；`/engine/jobs` 逐条落；`/engine/jobs/{id}` 落；
    `on_startup` 收陈旧态；`task_center` 进模块路由表；
  - `stream.py`：终态那发必落库（面板没开时 SSE 是历史里唯一的终态来源）；
  - `caps.py`：`features.task_history = True`（前端按这一位决定读不读历史）；
  - `sysinfo.py`：`vram_pair()` = **NVML 驱动级优先**（多卡求和，`info.total`/`info.memory` 两代字段名都认）、
    `torch.cuda.mem_get_info` 兜底（只在 torch 已加载时；口径偏小，照参考端 `studio.py:341` 的说明）；
    `/studio/memory` 交出四枚（`ram_used_mb` / `ram_total_mb` / `vram_used_mb` / `vram_total_mb`，读不出给 null）；
  - `pyproject.toml`：主依赖加 `pynvml>=11.5`（用户点头：显存要驱动级就得吃 NVML）。
- **前端落点**：
  - `lib/tasks-view.ts`（纯逻辑只加这一层）：`taskRowToJob`（历史行 → `JobSnapshot`，行渲染不认「历史/实时」）、
    `seedJobs`（历史先铺、实时覆盖同 id、新的在前）、`queueEntryVisible`（离线有历史就留入口）、
    `memLevelClass`/`fmtMib`/`memItemText`/`vramFreeText`/`memFreedText`（阈值 0.6/0.85 与单位口径只这一份）；
  - `lib/queue-panel.ts`：展开 = 历史 + 实时两条腿一起播，轮询只跑实时那条；开机先读一次历史
    （离线时那颗钮留不留看的是「还有没有历史可读」）；读数条改成「显存 已用/总量」+ 60%/85% 变色，
    读不到驱动级读数才退回引擎契约那份「空闲」；「清理」隔 1.2s 复读，报得出差值才报「释放 X G」；
  - `lib/result-actions.ts`（新增，三页共用）：`openOutputDir()` 开产物根、`deleteOutputFile(name)`
    走 `POST /studio/media/delete {id:"output/<文件>"}` 真删（连画布引用一起摘，`media.py:304`）；
  - `composer.ts` `resultCard`：新增 `onOpenDir` / `onDelete`（给了才铺），样式 `.ns-gen-open-dir` / `.ns-gen-del`
    并入 `.ns-gen-open` 那一组，删除常态压暗、hover 吃 `--ns-err`；
  - `views/image.ts` / `video.ts` / `edit.ts`：结果板只吃 `mediaArtifacts(snap.artifacts)`，计数、
    「摆到画布」、批量落点 `lastBatch` 一起干净；两枚动作接上，删成即收卡 + 从 `shown`/`lastBatch` 摘掉；
  - `engine.ts`：`StudioTaskRow` / `studio.tasks(limit)` / `StudioMemory` 加显存两枚 /
    `submitImage(payload, page)`、`submitVideo(payload, page)` —— **页落点走查询参数**；
  - `i18n-en.ts`：补「内存 / 显存 空闲 {0} / 释放 {0} / 打开所在目录 / 删掉这张成片」。
- **踩到的三条坑（落档）**：
  1. **引擎请求体不吃额外字段**（`schema.py:63` `request_field_unknown`）：`page` 塞进 body 直接 400，
     页落点只能走 `?page=` 查询参数；
  2. **`mediaKindOf` 默认口径把认不出扩展名的当图片**（产物直链要这么活）：拿默认口径过一遍，
     `.json` 被认成图 —— 结果板多一张打不开的碎卡、计数多一张。过滤必须走 `strict`（`media-kind.ts`）；
  3. **pynvml 的字段名是 `total`，不是 NVML C API 的 `memory`**：`info.memory` 在 pynvml 12.x 是
     `AttributeError`（本机实测），读数两代字段名都认；
  4. **引擎交回的产物名是绝对路径**（`api.py` 直接给 `Path` 串）：素材坐标是「根 / 根内相对名」，
     把绝对路径整条塞进 `output/<绝对路径>`，后端一句 `path_forbidden`「文件名不允许是绝对路径」
     （真机实测踩了两次：先是删那一发，再是面板缩略图与详情全破）——归一最终收口在
     `engine.ts:artifactName` / `artifactMediaId`，见下面「修破图」那一段。
- **判据结果**：Python `pytest -q` **287 过 / 0 红**（新增 `tests/test_task_center.py` 14 条：形状 /
  sidecar 过滤 / 进行中优先 / 上限裁剪 / TTL / 重启收失败态 / 写库坏了不带崩 / 提交链落库 /
  `limit` 钳位 / 开机收陈旧 / 产物名归一 / `missing` 说真话；`app/tests/test_sysinfo.py` +5 条显存；
  `app/tests/test_service.py` `/studio/memory` 改判四枚）；Web `typecheck` / `build` / `test:js` 全过
  （`m11-ui` 40 条、`m16-models` 40 条、`m10-canvas` 91 条）；
  **真机端到端一发**（8765 重启后真跑了一张 256×256 / 4 步的 krea2）：`/engine/jobs` 交回
  `[png, json]` 两条，历史里那一行 `status=succeeded`、`page=image`、`count=1`、
  `artifacts=[.png]`（sidecar 进不去）、`label=一只在雨里的猫，写实`、`started/finished` 都在；
  `POST /studio/media/delete {id:"output/engine_krea2_256x256_7.png"}` 真把文件删掉（`Test-Path` False）；
  `/studio/memory` = `ram 91651/95859`、`vram 22865/24455`（NVML 真读数）、`/studio/caps`
  `features.task_history=true`、`data/tasks.db` 已落盘。
- **下一步**：历史行「一键再跑这一发」（吃 `row.request` 整份回灌表单）；面板行「按页分组」；
  显存读数落进桌面壳顶栏（同一条 `/studio/memory`）。
- **修：队列面板「缩略图看不见、详情也是破图」**（用户贴图：行上缩略格是空的，详情一张碎图加一行
  `D:\Work\projects\Neo-Studio\data\output\engine_krea2_256x256_7.png`）：
  - **根因两条**：① 引擎交回的产物名是绝对路径，前端六处拼 `output/${name}` 拼出
    `output/D:\...`，后端 `files.resolve_in`（`app/neostudio/files.py:57`）一句
    `path_forbidden` 403 —— 缩略格、灯箱、上画布坐标、删除四条同时破（`/studio/media/asset` 实测
    绝对名 403、末段名 200）；② 那一行的成片被「删掉这张」删过：历史行只记名字、文件没了行还在，
    面板照旧铺缩略格与「看图」，点开的就是一张永远读不出来的图；
  - **收口在一条归一**：`engine.ts` 新增 `artifactName()`（取末段，盘符与反斜杠都算分隔符）与
    `artifactMediaId()`（`output/<根内相对名>`）；`artifactUrl`、队列缩略图、灯箱标题、三页「摆到画布」
    坐标、出片反推 `llmReverseVideo`、`result-actions` 删除全吃这一条；`task_center.media_artifacts`
    落库时同样只留末段 —— 历史行交出去的就是根内相对名（旧库里那条绝对路径由前端归一兜住）；
  - **成片已删要说真话**：`task_center._annotate_missing` 逐行 stat 补 `missing`（产物非空且一条都不在
    产物根里才算），`lib/queue-panel.ts` 据此把缩略格换成明说的「已删」占位（`.ns-queue-thumb-gone`）、
    那颗钮改口「产物已不在」且点开落去输出目录；实时那一发覆盖同 id 时清掉这一位（引擎说在就是在）；
  - **判据**：`m16-models` +2 组（产物名归一 5 条、成片已删 5 条）、`m10-canvas`「交的是媒体坐标」那条
    改钉 `path: artifactMediaId(name)`、`tests/test_task_center.py` +2 条（绝对路径归一 / `missing` 翻转）；
  - **真机复验**（8765 重启后真跑一发 krea2 256×256 / 4 步）：`/studio/tasks` 那一行
    `artifacts=[engine_krea2_256x256_11.png]`（相对名）、`missing=false`；
    `GET /studio/media/asset?id=output/engine_krea2_256x256_11.png&mode=thumb&w=96` = 200 image/jpeg、
    `mode=file` = 200 image/png（84878B）；`POST /studio/media/delete` 删掉后同一行翻成 `missing=true`
    —— 那一格从此说「产物已不在」，不再摆碎图。
---
## 2026-11-29 · 生图页拆掉参考图槽：生图 = 纯文生图，图生图那条腿在编辑页

- **报的症**（用户拍在脸上，配生图页截图）：「生图是没有参考图的」—— 截图里生图页摆着「参考图 + 本地」槽、
  家族 Krea2 Turbo。
- **口径**（用户拍的）：**生图页不摆参考图**，图生图归编辑页。家族闸门因此**只吃能力位 `t2i`**，
  不吃 `edit_multi_ref` —— 上一轮我自己加的「带参考图 → `edit_multi_ref`+`references`+`ref_images`」
  那条判据是猜出来的（真机 krea2 两位都真，按它挑第一家就把纯文生图钉去多图编辑家族），
  连 `lib/capability-gate.ts` 一起被拆掉；这一轮的闸门住在生图页自己那行家族清单里。
- **做了什么**：
  1. `web/src/views/image.ts`：拆掉参考图槽（`mediaSlot` + `uploadReference` 那条链）与请求体里的
     `refs` 格；家族清单 = `manifest.media[id] === "image"` **且 `capabilities[id].t2i === true`**
     （清单由 manifest 给，页面不写家族名，一家都不吃 t2i 就显式停）；页副标改「写一句话，然后生成」；
     「反推」没图时的提示去掉「或从素材库取一张参考图」。
  2. `web/src/lib/i18n-en.ts`：两条字典跟着改（扫描 1160 处 / 字典 1302 项全覆盖）。
  3. `web/tests/js/m16-models.test.mjs`：加一条源契约 —— 生图页里不得出现 `mediaSlot` / `refs:` /
     `uploadReference` / `edit_multi_ref`，必须出现 `t2i` 清单判据，且参考图那条腿仍留在编辑页。
- **判据结果**：`npx tsc --noEmit` 0 错；`npm --prefix web run test:js` 全绿（`m16-models` **34 条**、
  `m11-ui` 35 条、`m9d-i18n` 字典 1302 项全覆盖）；`npm --prefix web run build` 通过；
  根 `npm run test:js` 17/17；`python -m pytest tests -q` **196 通过**（引擎侧本轮未动）。
- **产物文件**：`web/src/views/image.ts`、`web/src/lib/i18n-en.ts`、`web/tests/js/m16-models.test.mjs`。
- **下一步**：真机刷新生图页 —— 槽没了、副标是一句话、开局步数 8；图生图去编辑页（扩图 / 换头 / 换身
  吃 LoRA 那颗签名钉家族，M14 那条线）。
---
## 2026-11-29 · 两处口径修正：家族出厂步数 + LoRA 钉家族吃引擎签名

- **报的症**（用户拍在脸上）：① 「Krea2 turbo 默认应该是 8 步，现在是 25 步」；② 「krea2 没有编辑能力」。
- **口径**：
  - 出厂步数是**家族的事实**，不是页面的常量。Krea2 Turbo 是少步蒸馏档（已验口径 8 步出片：
    引擎 `scripts/m5_b12.py` 与 `m6_engine_smoke --family=krea2 --steps=8`），Qwen21 走 25 步。
    `GenerateRequest.steps=25` 是**请求契约**的默认（不填步数时的值），不是每一族的 UI 出厂档。
  - 「这颗 LoRA 属于哪一家」的唯一权威 = 引擎的 header 键签名（`registry.lora_family`，
    `/engine/models` 的 `engine_family` 早就是它）。能力位 `lora` 只回答「这一族能不能注入 LoRA」，
    不回答「这颗文件是谁家的」—— 本机 krea2 的 `lora` 与 `edit_multi_ref` 两位都真（M14-P3 已验收注入），
    按能力位挑第一家会把扩图 / 换头 / 换身钉到 krea2，而那三发文件签出来是 `qwen21` → 内核一句显式 `lora_family_*`。
- **做了什么**：
  1. 引擎（`neo-engine-lab`，进程内直连）：`SamplingSpec.default_steps` 新增契约位并随 manifest 的
     `families[].sampling` 透出（krea2 8 / qwen21 25 / minimax_h3 8；0 = 没声明，前端落请求契约默认）。
  2. `app/neostudio/caps.py`：`probe_loras` 每一行带 `family` = `engine_lora_family(abs_path)`
     （引擎签名，缓存走引擎的家族缓存）；引擎没起 / 读不动 / 零命中 / 多命中一律空串 —— 空串是
     「没有这条根据」，不是「某一族」。
  3. `web/src/lib/edit-modes.ts`：`loraFamilyFor(caps, mode?)` 优先吃那颗 LoRA 的 `family`
     （且该族两位都真才算），认不出才落回能力位挑第一家；`familyForMode` 按模式取那一发的签名。
     编辑页出厂档（`editFam`）与三发钉家族（`pinFamilyForMode`）跟着改判，页面不写家族名。
  4. `web/src/views/{image,edit,video}.ts`：换家族时把「步数」铺成该族 `sampling.default_steps`
     并写进格子 title（`家族默认 {0} 步`），`stepsTouched` 保住用户手改的值 —— 换家族不顶用户的步数。
  5. `web/src/engine.ts` 补 `CapsLora.family`；`i18n-en.ts` 补一条英文。
- **判据结果**：`python -m pytest tests -q` **196 通过**（新增 `test_lora_row_names_the_engine_family` /
  `test_engine_lora_family_offline_is_empty`）；`npm --prefix web run test:js` 全绿（`m14-edit` **26 条**，
  新增「LoRA 三发钉的是这颗 LoRA 真正属于的那一家」「没有签名就没有这条根据」「签名从后端透到闸门」三条；
  `m16-models` **33 条**，新增「出厂步数吃家族声明的 sampling.default_steps」一条）；
  `npx tsc --noEmit` 0 错；`npm run build` 通过；根 `npm run test:js` 17/17。
  引擎侧 `python -m pytest tests -q` **272 通过**（manifest 契约钉 `krea2.default_steps==8`、
  `qwen21==25` 且每族 `>=1`）。
- **产物文件**：`web/src/{engine.ts,lib/edit-modes.ts,lib/i18n-en.ts,views/image.ts,views/edit.ts,views/video.ts}`、
  `app/neostudio/caps.py`、`tests/test_caps_loras.py`、`web/tests/js/{m14-edit.test.mjs,m16-models.test.mjs}`；
  引擎侧 `src/neolab/engine/families/{base,krea2,qwen21,minimaxh3}.py`、`tests/test_engine_api_schema.py`、
  `docs/engine_api.md`。
- **下一步**：真机开页看一眼两处观感 —— 生图页开局步数 8（换 Q21 落 25、手改不被顶）、
  编辑页开局落 Qwen Image 2.1 且扩图 / 换头 / 换身出控件。
---
## 2026-11-28 · 验收口径：名称匹配不算验收（M16 续）

- **报的症**（用户拍在脸上）：`loras/QwenImage2512` 挂在家族 `qwen21` 的卡上，段头钉着
  「引擎已验收」。真机数据：那一条名称规则是 seed 生成的 `qwen21|qwen`，`QwenImage2512` 的
  去噪器 / LoRA / GGUF 共 13 条全被 `qwen` 收进 `qwen21`，引擎对它们逐条显式
  `unsupported(family_unsupported)` / `n/a`（逐条 `supported=false`）。名称匹配是**分组**，
  不是验收 —— 卡上钉「已验收」是把两者混成一谈。
- **口径**：`family` 是展示分组（用户说的），`engine_family` 是引擎的 header 签名（内核按它闸门）。
  一条文件算不算「引擎已验收」= **引擎签名认出的家族 == 这一家** 且它在 manifest 的家族里
  （后端 `_engine_member` / 前端 `engineVerified` 同一条 lower 归一口径）。
  按名称 / 目录规则归进来的条**一律不算**；自取的家名（`我的常用`）永远不是引擎家族。
- **做了什么**：
  1. `app/neostudio/model_families.py`：新增 `_engine_member`；`_family_summary` 的 `supported`
     不再整组 OR（一发真就全家真），改由引擎签名认出来的那些条决定，并新增 `verified_count`。
  2. `web/src/lib/models-view.ts`：新增 `engineVerified(r)`（纯逻辑，进 Node 判据）。
  3. `web/src/views/models.ts`：家族卡徽标改报比值 **`引擎已验收 7/116`**（分子只数
     `rows.filter(engineVerified)`），没有一条认得出就落「引擎未验收」；每一行另钉一枚
     「引擎认得出 / 引擎认不出」（`.ns-modelhub-vf`），把分组口径与这一发文件的真相分开。
  4. `web/src/engine.ts` 补 `verified_count` 类型；`styles.css` 补 `.ns-modelhub-vf` 三行（色值只吃 `--ns-*`）。
- **判据结果**：`python -m pytest` **260 通过**（新增 `test_family_verified_counts_only_engine_signature`：
  `qwen21` 一家 1 条全按名称归进来 → `verified_count=0` / `supported=False`；`krea2` 一家 4 条里
  只有 header 签名那一发算验收；目录规则把引擎认不出的目录钉成一家 → 未验收）；
  `npm --prefix web run test:js` 全绿（`m16-models` **20 条**，新增验收口径与徽标契约两条）；
  `npx tsc --noEmit` 0 错；`npm run build` 116 modules；`python scripts/i18n_scan.py` 0 缺项
  （英文字典补 7 项，`m9d-i18n` 1282 项全覆盖）。
- **真机对账**（重启 8765 后 `GET /studio/models`）：`qwen21` 116 条 / 验收 7、`krea2` 196 条 / 验收 9、
  `minimax_h3` 58 条 / 验收 17、`未分类` 544 条 / 验收 0 —— 徽标从「整组一枚真」变成「几条真」。
- **产物文件**：`app/neostudio/model_families.py`、`tests/test_model_families.py`、
  `web/src/lib/models-view.ts`、`web/src/views/models.ts`、`web/src/engine.ts`、
  `web/src/styles.css`、`web/src/lib/i18n-en.ts`、`web/tests/js/m16-models.test.mjs`。
- **下一步**：`qwen21|qwen` 这类宽词名称规则会把 `IndexTTS-2/qwen0.6b`（音频 TTS）也收进
  `qwen21` —— 分组本身也该收窄（按目录段边界匹配、或给名称规则加角色限定），
  这一发只把「说成验收」的那一句改诚实，没动分组口径。

---
## 2026-11-28 · 模型库：默认只出主模型，家族规则可配（M16）

- **报的症**：模型库是 `GET /engine/models` 的一行一路由平铺全表（本机 914 项），家族那一列直接印
  `engine_family` —— 附属权重（TE / VAE / 放大器）与一大半第三方去噪器在引擎侧是
  `unsupported(family_unsupported)`，界面上就是一列「未验收」，看不出「这一家有几张、缺哪张」；
  composer 的「只看本家族」靠前端硬表 `FAMILY_WORDS` 猜名字，改一家之词要改代码。
- **口径**（用户拍板）：**主模型 = 全部 `role == "denoiser"` 权重**，默认视图只出主模型，
  TE / VAE / LoRA 靠标签切换才出现。`family` 只是**展示分组**，不替换引擎的 `engine_family`：
  能力闸门照旧走引擎，选错权重内核照旧显式 `family_unsupported`。
- **做了什么**：
  1. **规则层**（`app/neostudio/model_families.py`，新增）：规则落 `data/configs/model_families.json`，
     优先级 **单文件 > 目录 > 名称 > 元信息（header 签名）> 未分类**；目录按**最长前缀 + 段边界**命中
     （照参考端 `video_gen.py:_family_tokens`，整串子串会把 Wanderlust 按 "wan" 误杀）；
     目录规则带 `display` / `tags` / `main`（`main=False` = 这一目录的去噪器不进主模型）；
     坏正则 / 缺字段 / 认不出的类别与操作一律显式报码（`model_pattern_invalid` /
     `model_rules_kind_unknown` / `model_rules_target_missing`…），不静默吞；
     名称词表的家从 composer 搬到这里（`family_pattern`：`minimax_h3 → minimax_h3|minimax`），
     生成走 `op=seed`，用户在窗里可改可删。
  2. **三条路由**（不吃引擎就绪）：`GET /studio/models`（引擎行 + 家族/标签/角色/量化汇总 + 目录树）、
     `POST /studio/models/rules`、`POST /studio/models/scan`（清引擎家族签名缓存后重扫，
     只读公开常量 `registry.FAMILY_CACHE` 拿落点，不碰私有函数；**默认只清 `unsupported(...)` 那些**，全清要显式 `all=true`，界面上那颗按两下才落）；引擎没起来时目录树与规则照读写，
     不假装有模型也不 503。
  3. **页面重写**（`web/src/views/models.ts`）：平铺表收掉，换「标签条 + 家族分组卡」——
     默认胶囊「主模型」，家族 / 角色 / 量化 / 用户标签各一枚；家族卡段头带张数·体积·
     引擎验收徽标（照参考端 `.neo-hub-ready-family` 那一形），行带家族来源徽标
     （手动文件 / 目录规则 / 名称规则 / 元信息 / 未分类）；摘要行「共 N 项 · 显示 M 项」；
     深链 `#/models?family=…&tag=…` 走 `history.replaceState`（切标签不整页重渲染）；
     「目录设置」窗 = 左栏目录树 + 右栏规则表单（家族名 / 显示名 / 标签 / 主模型开关 / 引擎家族下拉）
     + 名称规则 + 单文件规则 + 自动开关 + 生成/重扫/清空。
     筛子胶囊、搜索格、摘要行沿用队列面板那一套类名，色值只吃 `--ns-*` token。
  4. **纯逻辑进 lib**（`web/src/lib/models-view.ts`，新增）：标签模型 / 过滤 / 分组 / `familyMatch`
     从页面里抽出来跑 Node 判据；composer 删掉 `FAMILY_WORDS`，「只看本家族」=
     `engine_family === fam || family === fam`，候选改吃 `GET /studio/models`，
     没候选时把「到模型库『目录设置』给这一家配条规则」递到脸上。
- **判据结果**：`python -m pytest` **259 通过**（新增 `tests/test_model_families.py` 13 条：四层优先级逐级压、
  最长前缀、段边界不误杀、自动开关、主模型口径、拒绝码逐条、目录树计数、路由在线与离线、seed 词表、
  `n/a` 不算家族、签名缓存默认只清认不出的那些）；
  `npm --prefix web run test:js` 全绿（新增 `m16-models` **17 条**：默认视图只出去噪器、目录规则排除项不进主模型、
  标签各收一维、家族深链叠加、家族匹配两条腿、composer 硬表删净、页面契约、接口回非 JSON 报 `bad_response`）；
  `npx tsc --noEmit` 干净；`python scripts/i18n_scan.py` 后英文字典补 62 项，`m9d-i18n` 覆盖率闸通过。
  真机冒烟（引擎不启动）：`F:\models` 数出 156 目录 / 914 文件 / 2480 GB，规则写 200、坏请求 400 带码、
  离线 seed 409 `engine_unavailable`。
- **真机第一发撞到的三个坑**（浏览器里开 `#/models` 撞出来的，逐条钉住）：
  1. **旧服务进程 + SPA 兜底 = 200 的 HTML**：`/studio/models` 在改动前的进程里没注册，落进
     `service.py` 的 `/{path:.*}` 兜底拿回 `index.html`；`engine.ts` 的 `call()` 旧写法把解析失败兜成空对象，
     页面就剩一句 `TypeError: e.families is not iterable`。现在 `call()` 自己 parse，200 非 JSON 报
     `bad_response` 并把「重启服务」那句话递到脸上（`scripts\dev-web.ps1 -Stop` 再起一发）。
  2. **`engine_family == "n/a"` 不是家族名**：引擎给 LoRA / 控制网 / 放大器等角色填的是 `n/a`，
     照元信息那一条腿落家族，模型库就长出一张叫 `n/a` 的家族卡挂着 724 行。占位值
     （`n/a` / `na` / `none` / `unknown` / 带括号的 `unsupported(...)`）一律进「未分类」。
  3. **签名缓存不是「随时可重跑」的派生数据**：一发全清把 26 张 krea2 扫成 9 张 krea2 + 17 张 minimax_h3
     —— 已认出的签名是全量扫 header 才落下的，重扫不一定认得回来。重扫默认只清 `unsupported(...)` 的那些
     （真机：清 157 保 33，家族分组前后逐位一致），全清那颗按两下才落。
- **产物文件**：`app/neostudio/model_families.py`、`tests/test_model_families.py`、
  `web/src/lib/models-view.ts`、`web/tests/js/m16-models.test.mjs`、
  `web/src/views/models.ts`、`web/src/composer.ts`、`web/src/engine.ts`、`web/src/lib/registry.ts`、
  `web/src/lib/i18n-en.ts`、`web/src/styles.css`、`app/neostudio/service.py`、`web/package.json`。
- **下一步**：家族卡上补「缺哪一发角色」的齐备检查（参考端 `.neo-hub-ready-*` 那一发），
  以及把「按目录批量建规则」从手填抬成树里多选。

---
## 2026-11-28 · 设置入口统一：顶栏那枚齿轮图标位，首页卡一行不折（M11 续）

- **报的症**：① 首页四张卡里「设置」那张是散架样 —— 图标孤零零一行、标题与副标题第二行、箭头被顶到
  第一行右端（截图并排看：素材库 / 技能正常，提示词库箭头掉到右下角，设置整张卡错位）；
  ② 顶栏给「设置」铺了一枚**文字页签**，参考端那一格是**图标位**（`index.html` 的
  `.ns-head-btn#ns-settings-btn`，`app-registry.js:49` 的 settings 条目**没有 `tab` 字段**）——
  页签条被这一格吃掉一份宽度，右侧图标位那一排也对不上参考端。
- **改的口径**（形态照参考端，类名不改名）：
  1. **注册表不给 `tab`**（`lib/registry.ts`）：设置只留首页那张直连卡（素材板块）+ 顶栏图标位；
     页签表 `tabAppIds()` 与 `main.ts` 的 `PAGES` 都从这一条派生，路由照旧走 `ROUTES`
     （「出卡不出页签的页查页只走 `ROUTES`」那条坑 M13 已钉住，这一发正是同一形）；
  2. **顶栏图标位**（`index.html` + `main.ts`）：`<a class="ns-head-btn" id="ns-settings-btn" href="#/settings">`
     排在队列钮之后、窗口控件之前（参考端同一序）；字形 `setIcon(settingsBtn, "gear", 15)` 在**启动这一轮**注入
     （参考端 `initSettingsEntry` 与窗口控件同一轮上屏 —— 顶栏先空一格、过几秒才长出齿轮就是少一个入口）；
     `title` 吃 `t("设置")`（切语言走整页刷新，静态那枚中文只是 JS 跑不动时的落点）；
     换页时 `toggle("ns-head-btn-on", id === "settings")`（参考端 `showView:128`）；
  3. **样式**（`styles.css`）：`.ns-head-btn` 一族照参考端 `style.css:1154`（30×26 方钮、`margin-left:8px`、
     透明底 + 透明描边、hover 落 `--ns-raised`），点亮态 `.ns-head-btn-on` = 主蓝浅底 + 主蓝描边
     （与 `.nav-btn.active` 同一套语言）；触摸档把 `.ns-head-btn` 一并给到 44px（参考端 `:1111`）；
  4. **首页卡一行不折**：`.ns-home-card` 删掉自加的 `flex-wrap: wrap`（参考端没有这一条）——
     副标题是 `nowrap + ellipsis`，宽度不够就截字，图标 / 文字 / 箭头永远同一行、箭头贴右缘居中；
     `position: relative` 留着（编辑态那枚删除钮 `.ns-home-card-tools` 的绝对定位落点，与折行无关）。
- **判据结果**：`npm --prefix web run test:js` 全绿（`m11-ui` 33 → **35 条**：新增「顶栏『设置』是右端那枚图标位，
  不是页签：注册表不给 tab，字形在启动这一轮注入」与「CSS：图标位只定义一次、触摸档给到 44px；首页卡一行不折」；
  `m7-base` / `m10-canvas` / `m11-ui` 三处**页签顺序逐位钉死**的清单同步去掉 `settings`）；
  `npm --prefix web run typecheck` 0 错；`npm run build:web` 通过；i18n 缺口 **0 缺 0 裸**（本轮零新文案，
  `"设置": "Settings"` 早就在字典里）；`python -m pytest tests app/tests -q` → **246 passed**（没动 Python）；
  `ruff check .` 与基线同（本轮零新增）。
- **产物文件**：`web/src/lib/registry.ts`、`web/index.html`、`web/src/main.ts`（`initSettingsEntry` + 换页点亮）、
  `web/src/styles.css`（`.ns-head-btn` 一族 + 触摸档 + `.ns-home-card` 去 wrap）、
  `web/tests/js/m11-ui.test.mjs` / `m7-base.test.mjs` / `m10-canvas.test.mjs`。
- **下一步**：浏览器里看一眼顶栏（齿轮在队列之后、点亮跟着换页、窄窗口触摸档 44px）与首页四张卡同一副形。

## 2026-11-28 · 视频反推页形态照参考端：一条视频、一扇时间窗、一批帧（M15 续五）

- **报的症**：视频反推页是目标端自长的形态 —— 自制「播放」钮、20 根固定刻度 + 5 个时间标签、帧数与
  语言挂在输入卡的 chip 下拉里、结果卡常驻、状态写进卡头。参考端 `studio/web/reverse-video/reverse-video.js`
  + `.css` 是另一副：一条居中竖列（播放器 → 时间窗滑轨 → 帧数 chips + 全片 + 抽帧 → 帧预览条）+
  「出正文才现身」的结果框（语言 chips 长在结果标题行里）+ 框外的状态句 + 起手卡片。两端并排看不是同一副页面。
- **改的口径**（类名照参考端不改名，色值只吃 `:root` 的 `--ns-*` token）：
  1. **工作台换形**：`.ns-revvid-main` → `.ns-revvid-video-box`（`min(720px, 100%)` 居中列）→
     `.ns-revvid-video`（原生 `controls`，删自制播放钮）→ `.ns-revvid-timeline`（`.ns-revvid-track` +
     `.ns-revvid-range`）→ `.ns-revvid-controls`（`.ns-revvid-counts` 帧数 chips 1/2/4/6/8/12 + 全片 + 抽帧）→
     `.ns-revvid-frames`（`<figure><img><figcaption>`）。旧版自创的 `.ns-revvid-work / -player / -head / -acts /
     -grip / -timelabel / -framenote / -frame-img` 在页面与样式里一起收干净（判据钉住不许复活）；
  2. **刻度 = 这一批帧会落在哪几秒**：刻度由 `frameTimesForWindow(窗, 帧数)` 铺，帧数一换、窗一拖、
     画面一 `seeked` 都重画（参考端 `rangeTimes` + `paintTicks` 同一条线）；旧的固定 20 根刻度与时间标签删掉；
  3. **拖轨 = 拖离手最近的那根柄**：新增纯函数 `grabOnTrack`（参考端同名同口径：两柄不许交叉、最少留
     0.5s、端点钳进片长），拖的时候播放器跳到那一秒预览；键盘 `←→` 微调近侧柄、`Shift` 五倍档、
     `Home` 铺满全片（键盘那条不走 `grabOnTrack`：正对窗心时它会把柄拖到对面那端，方向反着走）；
  4. **结果框出正文才现身**：`.ns-revvid-out-box` 起手收着，第一块正文落屏才展开，并 `scrollIntoView`
     把舞台滚到框底沿（参考端 `followStream`）；语言 chips 进 `.ns-revvid-out-head`、帧数 chips 进控制行，
     输入卡 chip 行只留「技能」；状态句落 `.ns-revvid-status`（框外 —— 结果框收着的时候「反推中 / 失败」得看得见）。
     **照参考端带来的取舍**：语言 chips 只长在结果标题行里，结果框出正文之前是收着的 —— 第一次反推之前
     没有语言档可挑，落默认中文（参考端就是这一位、这一个默认）；要换语言得等第一发出来。
  5. **起手卡片 + 名胶囊**：`.ns-revvid-empty`（🎬 + 说明 +「从素材库选视频」）顶替 hero 卡，选上视频那一刻
     收掉；顶栏补 `.ns-revvid-source` 视频名胶囊 +「换视频」钮，两条取料口共用 `mediaSlot` 新增的 `pick()`
     （`library: true` 开素材库浮层，与方块里那颗「＋」同一发）；
  6. **两处刻意不照抄**：① 参考端把「反推」禁成必须先抽帧，这一端后端有 ffmpeg 兜底（没抽帧把帧数交给
     后端均分取帧），页上就不禁，只把跑钮 `title` 说清两种走法；② 目标端多出的能力留着（技能档、补充要求、
     思考过程 `<details>`、「填到生视频页」交接、取消钮）—— 它们不与参考端形态冲突。
- **判据结果**：`npm --prefix web run test:js` 全绿（`m15-reverse` 23 → **28 条**：新增 `grabOnTrack` 几何
  8 例、帧数 chips 落档 `nearestFrameCount`（旧版下拉留下的 3/5/9 落最近一档，不许出现「没有一颗亮着」）、
  「形态照参考端」两条（类名不改名 + 旧自创类名不许复活 + 结果框出正文才现身 / 状态句在框外 / 起手卡片顶替
  hero / 拖轨与键盘 / `figure` 帧条）、样式判据换成新形态类名清单并钉住旧类名收干净）；
  `npm --prefix web run typecheck` 0 错；`npm run build:web` 通过；i18n 缺口 **0 缺 0 裸**（补 17 条文案）；
  `python -m pytest tests app/tests -q` → **246 passed**（本轮没动 Python）；`ruff check .` 与基线同（123 条旧账，本轮零新增）。
- **产物文件**：`web/src/views/reverse-video.ts`（重写）、`web/src/lib/reverse-view.ts`（`REVERSE_FRAME_COUNTS` /
  `nearestFrameCount` / `grabOnTrack`）、`web/src/composer.ts`（`mediaSlot.pick()`）、`web/src/styles.css`
  （M15 块换形）、`web/src/lib/i18n-en.ts`（17 条）、`web/tests/js/m15-reverse.test.mjs`。
- **下一步**：浏览器里手测这一页（拖轨预览 / 键盘微调 / 抽帧 / 逐 token 上屏 / 换视频收掉上一条结果）；
  开发服务重启一次，让上一轮退役「视觉模型名」的 Python 改动生效。

## 2026-11-28 · 退役「视觉模型名」：视觉能力只上报、不校验（M11 续）

- **报的症**：设置页有一格「视觉模型名」，空着时图片 / 视频反推直接 409 `llm_vision_model_missing` ——
  参考端没有这一格（`studio/llm.py` 的 provider 定义与 `studio/web/llm-setting.js` 都只有一发模型名，
  `vision` 只是模型列表上的能力标），目标端这一格是自创的；现在的模型多是文本与视觉一体，
  多一格要填就多一处填错的机会，而「填了不吃图的模型」这件事没有任何标准能提前查出来。
- **改的口径**：
  1. **配置里不再有这一格**：`PROVIDERS` / `DEFAULTS` / `_clean_config` / `save_config` 白名单全摘掉。
     旧 `llm_config.json` 里残留的 `vision_model` 被白名单静默忽略；旧版前端还发这一格 → 显式
     `llm_config_field_unknown`（400），不静默收下；
  2. **反推吃哪一发**：`_vision_of` → `_reverse_model_of` —— 请求体 `model` 点名优先，没点名落配置档
     「模型名」；只有「模型名是空的」这一件确定该挡的事挡，报 409 `llm_model_missing`
     （`llm_vision_model_missing` 退役）；
  3. **视觉能力只上报**：`parse_service_models` 透传端点声明（`capabilities.vision`，或
     `supported_input_modalities` 含 `image`）—— 声明了才带 `vision`（`true` / `false` 都算声明），
     没声明就不带这一键；不猜模型名、不做校验（没有统一标准，OpenAI 兼容端点普遍不声明也照样吃图）；
  4. **界面只有一行**：设置页「服务商与模型」组里两行说明 —— 供应商 `note`（`.ns-llm-note`）+
     视觉能力三态（`.ns-llm-vision`：声明支持 / 声明不支持 / 未声明；未声明 ≠ 不支持），
     跟着换档与选模型刷新；反推两页只改文案（「填好密钥与模型名再来反推」），
     不发额外能力请求、不因能力挡任何钮；生成页那颗「反推」胶囊的说明改说「要模型支持视觉能力」；
  5. **失败时补一句人话**：带图的请求被端点回 4xx、响应里又出现 image / vision / multimodal /
     does not support 这类字样时，`llm_http_error` 的消息尾巴补「这一发模型可能不吃图片输入：
     换一发支持视觉的模型」—— 错误码与状态码不动、不拦请求（`_http_error`，流式与非流式同一处）。
- **判据结果**：`python -m pytest tests app/tests -q` → **246 passed**（`tests/test_llm.py` 26 → **29 条**：
  反推落配置档模型名 / 空模型名 409 `llm_model_missing` / `vision_model` 交回被白名单拒 /
  视觉能力三态归一化（声明 true、声明 false、未声明不带键、名字带 vision 不算声明）/
  带图 4xx 补人话且不带图不补）；`npm --prefix web run typecheck` 0 错；
  `npm --prefix web run test:js` 全绿（`m11-llm` 31 条：换档只带接口地址 + 模型名两格加一句 `note`、
  视觉能力三态、设置页契约「不得出现 `vision_model` / 视觉模型名」；`m15-reverse` 22 → **23 条**：
  两条反推页不查能力、不因能力挡钮）；`npm run build:web` 过；i18n 扫 MISSING 0 / UNWRAPPED 0；
  `ruff check .` 无新增项（123 项与本轮前基线同数）。
- **下一步**：视频反推页 UI 对齐参考端（`studio/web/reverse-video/reverse-video.js` + `.css`）。

---
## 2026-11-28 · LLM 设置照参考端重铺：供应商元数据驱动这一档摆哪几格（M11 续）

- **报的症**：① 供应商下拉里看不到 LM Studio（下拉是照后端 `PROVIDERS` 铺的，那一档被摘掉了）；
  ② LM Studio 默认端口写成 1235（真机是 1234）；③ 本机档摆着一格「API 密钥」并挡在闸门上 ——
  LM Studio / Ollama 本来不鉴权，拿 key 挡闸门等于本地用户永远看不到可选模型；④ 模型名是一格自由文本，
  端点里有什么模型要用户自己猜。
- **改的口径**（形态与判据全照参考端 `studio/llm.py` 的 provider 定义 + `studio/web/llm-setting.js`，类名不改名）：
  1. **供应商档带元数据下发**：`show_api_key / requires_api_key / model_mode`（连同出厂端点与出厂模型名）
     随 `/studio/llm/config` 的 `providers` 一起交回，前端照它铺表单 —— 前端不写死供应商名单，名单改了形态跟着走；
  2. **密钥格随档显隐**：LM Studio / Ollama 整行收起；占位语按档写（「必填：控制台创建的 API Key」/
     「可选：本地/自建服务可留空」/「已存 sk-…（留空 = 保留原值）」）；保存后只在「档必填 + 表单没填 +
     服务端也没存过」时给一句黄字（留空 = 沿用已存，不能误报）；
  3. **模型名两形态**：`model_mode=dropdown` 只出下拉（文案照参考端 `名字（id） (12.3 GB) ● 已加载 视觉`，
     已加载排前面，未加载也可选 —— 本机服务收到请求时按需加载）；`hybrid` 手填打底、列表拉通了切下拉、
     拉不通回手填；下拉为空（服务没起）时保存**不发模型名**，不把已保存的那一发覆盖成空；
  4. **端点折进「自定义端点」**（`.rs-form-group` / `.rs-remote-advanced` 照参考端）：有预设端点默认收起、
     用户改过的自动展开（不把自定义端点藏起来）；无预设的自建档常显且不给收起入口；
  5. **密钥闸门按档与端点判**：`llm.requires_api_key(cfg)`（云厂商要 key，本机 / 局域网端点与自建档不收）、
     `llm.is_ready(cfg)` 喂 `caps.features.llm`（原先只问「配置文件里有没有 key」，本机档永远显示未就位）；
  6. **取列表**（M15 那一轮已落，本轮接进形态）：候选按 LM Studio `/api/v1/models` → Ollama `/api/tags`+`/api/ps`
     → OpenAI 兼容 `/v1/models` 顺序试，12s 独立超时，三条全空逐条报为什么空；地址与密钥改动都重拉
     （去抖 700ms、只认最后一发的结果）。
- **判据结果**：`python -m pytest tests app/tests -q` → **243 passed**（`tests/test_llm.py` 26 条，新增 3 条：
  供应商档元数据逐档钉死 / 密钥闸门按档与端点判 / 本机档 caps 亮且取列表不被 409 挡在密钥上）；
  `npm run typecheck` 0 错；`npm run test:js` 全绿（`m11-llm` 25 → **31 条**：元数据驱动形态、端点折叠三态、
  黄字不误报、下拉文案照参考端、dropdown 不发空模型名、后端契约）；`npm run build` 过；i18n 扫 MISSING 0 / UNWRAPPED 0。
- **真机探针**（`http://127.0.0.1:8765`）：`/studio/llm/config` 的 providers 带 `show_api_key=false` /
  `model_mode=dropdown` / `http://127.0.0.1:1234/v1`；`/studio/llm/models` 打 1234 与 11434 → 502
  `llm_models_unreachable`（服务没起报的是连不上，不是 409 挡密钥）；打本机 `http://127.0.0.1:8080/v1`
  → 200 回 `swift-1.5-iq3_xxs`（source=openai）。
- **下一步**：起真 LM Studio（1234）与 Ollama（11434）跑一次下拉与「测通一发」；参考端的本地 GGUF / Native 两档
  （扫 `models/LLM` 与 `models/text_encoders`）目标端没有对应物，不搬。

---


## 2026-11-27 · 任务中心收进顶栏 + 设置页八档 + 「跟随系统」打通三层（M11 改版收口）

- **报的症**：① 任务中心在参考端是「顶栏一颗钮 + 弹出面板」，目标端多铺了一张整页版 Tasks Center；
  浮层里参考端有的筛子 / 搜索 / 摘要 / 空态 / 内存行被砍剩一半；② 设置页主题只有「深色 / 浅色」两档，
  没有「跟随系统」；选了系统那一档，桌面窗口与页面各读各的，没有一处把 auto 落成真深浅。
- **改的口径**：
  1. 整页版 `web/src/views/tasks.ts` 删干净（注册表 / 页签 / CSS 不留痕迹），任务中心只留顶栏那一颗钮；
     浮层类名照参考端搬齐：`.ns-queue-search / -chips / -chip / -summary / -empty / -mem-ram`，
     没得筛就不铺筛子，内存读不到那一行不占位（`/studio/memory` 出 `ram_used_mb / ram_total_mb`，
     `sysinfo.py` 不吃 psutil、不在顶层 import Windows-only 模块）；
  2. 设置页八档四段（startup / pair / llm / caps / dirs / theme / lang / about），段间一条细线、线里不写字，
     线数 = 段数 − 1（首段前不插线）；主题 / 语言 / 关于各成一档，不在「启动设置」表单里铺下拉；
  3. `/studio/info` 补 `data_dir_note`（`note` 留着兼容旧读法）；关于页一行一路径，复制 / 打开都落点
     （「打开」走桌面壳 `open_dir`，不是 `/studio/dirs` 那条路由）；
  4. **主题三档 `auto / light / dark`：设置里存的是选择，生效深浅由读的一方落** ——
     页面 `web/src/lib/theme.ts`（`resolveTheme` 吃 `matchMedia` + `watchSystemTheme` 跟系统翻面，
     `localStorage` 只当第一帧缓存，后端设置才是真值）；`index.html` 内联脚本钉第一帧（不吃浅色闪）；
     桌面启动 `app/desktop.py` 的 `_window_flags` 吃注册表 `Themes\Personalize\AppsUseLightTheme`，
     建窗之前把 auto 落成 dark/light；Rust 壳 `win_chrome.rs` 的 `system_theme()` + `resolve_theme()` 同一口径
     （`windows-sys 0.52` 里 `PCWSTR` 是 `*const u16` 类型别名、`HKEY` 在 `System::Registry` 里，宽字符自己铺）。
- **判据结果**：`npm run typecheck` 过；`npm run test:js` 全绿（m11-ui 31 条，新增「跟随系统打通三层」1 条；
  m9d-i18n 覆盖率过 —— `THEMES` 的 label 走 `t()`，与档表同一口径）；`npm run build` 过（`dist/index.html` 里第一帧脚本在）；
  `python -m pytest app/tests tests -q` → **205 passed**（新增 `app/tests/test_desktop_theme.py` 5 条、`app/tests/test_sysinfo.py` 8 条）；
  `cargo check` 过、`cargo test --lib` → **8 passed**（新增 `resolve_theme` 3 条）；
  `ruff check` 对 `sysinfo.py` 与两份新测试 All checks passed（`service.py` / `desktop.py` 沿用仓内既有的防御式 `except Exception` 口径，仓基线 115 项未清）。
- **下一步**：桌面壳要重新编译重启才吃到 auto；系统翻面时窗口标题栏与边框色由页面 `neo:theme` 回报驱动（`set_theme`）。

---


## 2026-11-27 · 「本地文件拖进画布没支持」追一刀：离线锁那两道闸把整发闷掉了（M10 补刀）

- **报的症**：用户问「本地文件系统拖放到画布没有支持」「在 web 中可以支持么」，随后拖进来时满屏 toast
  「前端异常：Uncaught ReferenceError: Cannot access 'le' before initialization」（一次拖进十几发就十几条）。
  查下来浏览器那条链是通的（`dist` 里 `dragover` / `drop` / `Files` 都在），**真凶是手势层里的一份 TDZ**：
  `interactions.ts` 的闭包在 `return () => {...}`（卸载函数）之后还挂着两句 `let dropHalo` / `let lastDragPoint` ——
  闭包跑到 `return` 就交了，那两句**永不执行**；函数声明提升、`let` 不提升，于是 `dragover` 里
  `lastDragPoint = {...}` 与 `paintDropHalo` 里的 `dropHalo` 一碰就是 TDZ ReferenceError。
  后果是整发拖放在浏览器里全废：`dragover` 抛在 `preventDefault` 之后（浏览器已放行 drop），
  `drop` 那一发里 `lastDragPoint` 又抛一次，`dropMedia` 永远轮不到 —— 画布看着就是「拖放没支持」，
  而全局异常闸把每一发兜成一句 toast（每一发 dragover 都抛，所以满屏）。
- **改的口径**：
  1. **那两句 `let` 搬到闭包起手**（`let dropHalo` / `let lastDragPoint` 挂在 `let spaceDown` 那一段）：
     卸载函数 `return` 之后不许再挂状态；顺手扫了一遍 `views/canvas/*.ts`，同类（`return` 之后的顶层 `let/const`）没有第二处；
  2. `dragover` 先认「本地文件」这一类（`hasLocalFiles`）：这一类**不吃离线锁**，锁住时也 `preventDefault`
     （不 `preventDefault` 浏览器就不发 `drop`）；素材卡片那条是画布写侧，锁住时照旧不接；
  3. `drop` 同一条：只有「没有本地文件、只有素材卡片」时才吃锁；服务真不可达时交给上传自己说一句，
     不在手势层把整发闷掉；
  4. 多接一发 `dragenter`（注册 + 卸载都补上）：Chromium 只靠 `dragover` 就放行，WebKit / Safari 那一派
     要 `dragenter` 与 `dragover` 两发都拦才给 `drop`。
- **判据结果**：`npm run test:js` 全绿（exit 0），M10 画布 **90 项通过**（新增 2 条：
  ① 那两句 `let` 必须在 `return () => {` 之前 —— 钉住这一发的就是这一句顺序；
  ② `dragover` 先认本地文件、锁住时不挡本地文件、`dragenter` 注册与卸载、`drop` 只卡素材卡片那条）；
  `npm run typecheck` 过；`npm run build` 过（新包 `index-mjZ9aSVp.js`，
  闭包起手已是 `let n=null,…,d=null,f=null`，`dragover` 里赋的 `f` 在起手那一条里，TDZ 没了）。
- **口径确认**：浏览器（`http://127.0.0.1:8765`，`Ctrl+F5`）与桌面窗口（要重新编译重启）两条都支持本地文件拖放；
  落点要在画布舞台区域内（顶部工具条不算），收的类是图 / 片 / 声 / `.txt/.md/.markdown/.csv`，`.zip` 只说一句。

---


## 2026-11-27 · 结果板 → 画布：出图 / 出片页「摆到画布」补上（M10 补刀 · 计划里没排的一条）

- **报的症**：源端 `ComfyUI-Neo-Studio` 的出图面板出完图有一枚「摆到画布」，一次把这一发的几十张铺进画布；
  新 app 里这条链**整条没有**（全仓搜 `结果板 / 摆到画布 / placeItems` 只命中 `canvas-geometry.ts:318` 的一句注释）。
  `docs/migration-plan.md` 里没有这一条 —— 计划漏排，不是实现漏写。
- **口径**（逐条对齐源端 `gen-utils.openCanvasPlace` + `canvas/page.js placeItems`）：
  1. **交接槽**（`lib/canvas-handoff.ts`，与提示词库那条同一套）：存一次 → 切页 → 画布页起手取走；
     取走即清（切两趟画布不铺两遍）、TTL 5 分钟（昨天的点今天不冒出来）、空 path 不收、一次封顶 64 张；
  2. **交的是媒体坐标**（`output/<日期>/<文件>`），**不是 `artifactUrl` 那条 http 直链** ——
     直链写进节点，换台机器、挪数据目录就是满画布破图（与 M10 素材坐标那一刀同一口径）；
  3. **落点**：主图排最前（`hero` 落进 `metadata.hero`），起点在视口中心往左一整格，
     逐张 `placeGrid` 不压已有节点；图落图片节点、片落视频输入节点（各自的默认框算网格步长）；
  4. **整批一次撤销**（撤销一次退掉这一发铺出来的全部节点）、铺完选中这一批、`fitView` 把画面拉回来
     （一次摆几十张不拉回来就是铺在看不见的地方）、说一句「已摆到画布」；
  5. **入口两处**：每张结果卡一枚「摆到画布」（摆这一张，单张就是主图）+ 页脚一颗 chip
     （摆这一发生成的那一批，首图当主图）；没出图时 chip 锁着；批量认的是「这一发」，上一发的落点不跟着下一发跑；
  6. 离线锁住时这条写侧挡下来（「离线锁住时不能改画布」），越限说「节点数量到上限 {0}，只铺得下 {1} 张」。
- **判据结果**：`npm run test:js` 全绿（exit 0），M10 画布 **88 项通过**（新增 6 条：交接槽四闸、
  排布顺序稳定、网格落点不重叠 + 起点被占往后铺 + 一次 24 张整批不重叠、出图/出片页那枚钮交的是坐标且切页、
  画布页起手取走 + 一次压栈 + 选中 + 适应内容 + 说话 + 离线闸 + 越限闸 + 主图落 hero、新句子有英文）；
  `npm run typecheck` 过；`npm run build` 过（94 modules）；`node scripts/i18n_missing.mjs` TOTAL 0。
- **产物文件**：`web/src/lib/canvas-handoff.ts`（新）、`web/src/views/{image,video}.ts`、
  `web/src/views/canvas/page.ts`（`placeHandoff` + 起手取走）、`web/src/composer.ts`（`resultCard.onPlace`）、
  `web/src/styles.css`（`.ns-gen-place`）、`web/src/lib/i18n-en.ts`、`web/tests/js/m10-canvas.test.mjs`、
  `web/package.json`（判据编译表加 `canvas-handoff.ts`）。
- **下一步 / 待用户实测**：出图页生成完 → 结果卡上「摆到画布」或页脚那颗 chip → 切到画布页应看到一批节点
  按网格铺开、画面自己适应内容、状态提示「已摆到画布」；撤销一次应退掉整批。

---

## 2026-11-27 · 画布拖进本地素材：四类落点补齐 + 桌面壳把拖放交回 HTML5（M10 补刀）

- **报的症**：从资源管理器把图拖进画布没反应 —— 源端 `ComfyUI-Neo-Studio` 里这一发是有的
  （`docs/canvas.md`「拖进来的输入（本地文件与素材卡片）」）。
- **查下来是两发**：
  1. **桌面壳把整发接走了**：Tauri 默认开着它自己那套 drag-drop 处理，Windows 上它换掉了 WebView2 的
     拖放回调 —— 原生文件拖放只发 `tauri://drag-drop`（带的是路径，前端读不到字节），画布的
     `dragover` / `drop` 永远收不到 `dataTransfer.files`。`tauri.conf.json` 里 `dragDropEnabled`
     默认 true，而窗口是代码建的（`windows: []`）→ 建窗那一串加 `.disable_drag_drop_handler()`
     （Tauri 自己的话：「Disabling it is required to use HTML5 drag and drop on the frontend on Windows」）。
     浏览器里（`http://127.0.0.1:8765`）本来就走 HTML5 那三发，这一发只影响桌面窗口。
  2. **页面那条落法只铺了一半**：`dropMedia` 只认图 / 片 / 声三类、一份一张、落点全拿 `at` 当左上角 ——
     一次拖十几张叠成一摞；`.txt` / `.md` / `.csv` 被当图发进上传；`.zip` 这类落进 `kindOf` 的兜底
     变成一张永远读不出来的图片节点；拖到类型对不上的节点上静默新建，不说一句。
- **补齐的口径**（逐条对齐源端 `docs/canvas.md` 42-48 行）：
  1. **四类落点**：图 → 图片节点、片 → 视频输入、声 → 音频输入、`.txt/.md/.markdown/.csv` → 提示词节点
     （正文本地读进 `metadata.content`，**不发上传**；超 20000 字只留前一段并说一句）；
  2. **类型闸**：`dropKindOf` 走 `mediaKindOf(name, true)`（strict）—— 认不出就是「画布不吃这个文件：{文件名}」，
     不落一张永远读不出来的节点（旧的 `kindOf` 把未知扩展名一律当图片，删掉）；
  3. **落空白是添加**：一批图按落点铺成不重叠网格（格心对落点，`placeGrid` 逐张避开已有节点），
     片 / 声 / 正文一份一张跟在后面；**落节点是换那一张**，多出来的按添加铺开；
  4. **类型对不上的那张节点不动**：按类型另建一张输入节点并说一句「这一张节点吃的是图片 · 已另建一张视频输入」
     （`DROP_ACCEPT` 表里没有 gen / edit —— 拖到生成卡上就是另建一张输入；把一段片换进图片节点，
     卡上是一张读不出来的占位图，出片也吃不到它）；
  5. **换上去的那一张收回默认框**（只给图与片那两类，音频那条固定高度的播控没有比例可重落），
     新素材的宽高读出来再按它自己的比例重落（`onMediaSize` 那一发接上）；换图同时清 `hero`，
     主图不指着上一张；
  6. **整发可撤销**：换上去的那一张算一次撤销，一次拖进来的那一批算一次撤销（撤销一次退掉整批）；
  7. **拖放不吃离线锁**：拖放是文件操作，ComfyUI 在不在跑都落得下 —— 上传走应用自己那条
     `/studio/canvas/upload`（裸字节），不吃内核队列；一份文件失败只说它自己，旁边那一张照样落；
  8. 素材库卡片走同一条规则（卡片的媒体坐标不重复上传，落节点是换它）。
- **判据结果**：`npm run test:js` 全绿（exit 0），M10 画布 **82 项通过**（新增 9 条：四类落点与 strict 闸、
  三句提示、不吃离线锁 + 上传路由、收回默认框 + 两次压栈、一批图不重叠网格（纯几何）、
  手势层收本地文件那几条不回归、素材卡片同一条落法、桌面壳 `disable_drag_drop_handler`、新句子有英文）；
  `npm run typecheck` 过；`npm run build` 过（94 modules）；`node scripts/i18n_missing.mjs` TOTAL 0；
  `cargo check`（desktop/src-tauri）过。
- **产物文件**：`web/src/views/canvas/page.ts`（`DROP_NODE` / `DROP_ACCEPT` / `DROP_TEXT_EXT` /
  `DROP_TEXT_MAX_CHARS` / `dropKindOf` / `readDroppedText` / `applyDropPick` / `placeDropItems` / `dropMedia`）、
  `web/src/lib/i18n-en.ts`（三句话 + 「正文」）、`web/tests/js/m10-canvas.test.mjs`、
  `desktop/src-tauri/src/lib.rs`（建窗 `.disable_drag_drop_handler()`）。
- **下一步 / 待用户实测**：桌面版要**重新编译并重启**才吃得到这一发；浏览器里 `Ctrl+F5` 后从资源管理器
  拖图 / 拖片 / 拖 `.txt` 进画布，看四类落点、一次拖十几张的网格、拖到图片节点上换图、拖 `.zip` 那一句
  「画布不吃这个文件」。

---

## 2026-11-27 · 画布里的素材坐标：节点只存坐标，两头各换一份（M10 补刀）

- **报的症**（浏览器实跑截图）：图片节点是一张破图，alt 里那串 `D:\Work\projects\Neo-Studio\data\input\…jpg`
  摊到节点外面压在工具条上。画布文件里 `metadata.path` / `metadata.images` 存的是**磁盘绝对路径**，
  而预览那条口 `/studio/media/asset?id=` 只认媒体坐标（`input/x.png` 这一族）—— 必是 404 破图。
  绝对路径是素材库交回来的 `MediaAsset.path` 落进了节点（`installMaterialPicker` 只给了 `path`）。
- **口径**：节点里**只存媒体坐标**，消费方各换自己要的那一份 ——
  1. 预览：`resolveAssetId(绝对路径 / 裸文件名 / 坐标, 素材根表)` → 媒体 id；根表来自 `GET /studio/media/roots`
     （固定四棵 + 自定义根，`{id, path}`），嵌套根认最深的那一棵，Windows 大小写与反斜杠不算差异；
  2. 引擎：`resolveDiskPath(坐标) → 磁盘路径` —— `docs/engine_gaps.md:17` 写明 `refs` / `ref_images` 只吃磁盘路径；
  3. 认不出的给空串：卡面落「读不到这张图」占位，不给浏览器拼一条必破的直链；alt 与音频行只写文件名；
  4. 旧画布文件里存的绝对路径**照读照跑**（旧画布不坏），新写进去的一律是坐标（换机器、挪数据目录不烂）；
  5. 形状闸复用素材库的 `splitAssetId`，不新增第二套认根的代码。
- **产物文件**：`web/src/lib/canvas-store.ts`（`resolveAssetId` / `resolveDiskPath` / `assetBaseName`）、
  `web/src/views/canvas/{page,nodes,gen,context}.ts`、`web/src/composer.ts`（`SlotItem.id`）、
  `web/src/views/assets.ts`（取用的行带上坐标）、`web/src/styles.css`（破图 alt 裁在图框里）、
  `web/src/lib/i18n-en.ts`、`web/tests/js/m10-canvas.test.mjs`、`scripts/smoke_m10.py`（判据 6 的连线改落在
  「截断后留得下来的那 400 张」之间 —— 原来那 801 条大半悬空，被 `_clean_connection` 顺手丢掉，判据没钉住截断本身）。
- **同轮补刀 · 空白处双击加节点**：这条链本来就在（`interactions.ts` 空白处双击 → `host.openAddMenu`），
  被页面两处钉死在工具条上 —— `ctx.openAddMenu` 强行 `{ ...at, anchor: addBtn }`、`openAddMenu` 又
  `menu(at.anchor || addBtn, ...)`，指针那一点永远什么也不弹。改成 `ui.ts` 的菜单收两种锚点
  （`MenuAnchor = El | {x, y}`，`.ns-menu` 是 `position: fixed`，视口坐标就是落点），画布那条交回指针位置；
  工具条那颗照旧钉在自己下方。离线锁也不再在交互层哑拦 —— 页面那一头会给一句「离线锁住时不能改画布」。
  产物：`web/src/ui.ts`、`web/src/views/canvas/{page,interactions}.ts`。
- **同轮补刀 · 画布整页样式没了**：`styles.css:3056` 的 `.ns-canvas-lock-retry` 少了收尾的 `}`，
  一路漏到 3158 行那个孤立的 `}` 才闭合 —— 中间从 `.ns-canvas-stage` 起整段被 CSS 嵌套吃进
  `.ns-canvas-lock`，变成 `.ns-canvas-lock .ns-canvas-stage` 这种永不命中的选择器：舞台底色、
  背景三挡、世界层 transform、连线与空画布提示一起失效（页面看起来就是「背景无效、什么都看不见」）。
  补回那四条声明与收尾的 `}`、删掉 3154-3158 那截无主的声明。
  **判据补一条结构闸**：`m10-canvas.test.mjs` 新增「styles.css 括号配平、样式规则不套样式规则」
  —— 原来那条「画布用到的样式类在 styles.css 里都有」照过（类名在文本里，规则不生效），
  类名在不在 ≠ 规则生不生效。
- **同轮补刀二 · 「看不见」的另一发是页壳塌成 0 高**：`.ns-canvas-page` 写 `height: 100%`，而 `#app`
  没有确定高度 —— 百分比落空（素材库那条判据早就记过同一枪：`.ns-g.ns-g-page { height: calc(100vh - 44px) }`），
  舞台那条 `flex: 1 1 auto` 跟着内容塌成 **0 高** → 画布整块看不见。连带一条症状：舞台 0 高，
  用户点的「画布空白」是页面空白、不是舞台，**双击加节点自然「没反应」** —— 上一轮改的菜单锚点是对的，
  落点根本不存在。改：照素材库手法补 `#app:has(.ns-canvas-page) { padding: 0; max-width: none; }`
  （画布不夹在 1180px 一档）+ 页壳 `height: calc(100vh - 44px)`。
- **「不能连线」是同一发括号漏的下游**（用户报第三条症状时查清的）：那一段样式被吃进 `.ns-canvas-lock` 后，
  连线层那几条全没生效 —— `.ns-canvas-links` 退回默认 300×150 且 `overflow: hidden`（线画到框外就没有）、
  `.ns-canvas-line` 退回 SVG 默认 `stroke: none`（连上了也看不见）、`.ns-canvas-line-hit` 没有
  `pointer-events: stroke`（线点不中，选不了也删不掉）、`.ns-canvas-world` 没有 `position: absolute`
  （`transform` 落在 static 元素上整条不生效 → 平移与缩放一起没，节点退回按舞台定位）。
  括号补上之后这几条回到顶层，实测发出的 CSS 逐条在位。
  **判据 +3 条**：页壳吃满整页 + 撤 1180px 夹档；世界层是定位的 0×0 且 `transform-origin: 0 0`；
  连线层活着（1×1 + `overflow: visible` + 描边色 + `vector-effect` + 宽描边吃命中 + 虚线 + 抓手光标）。
  背景层钉回 `inset: 0` 与 `pointer-events: none` —— 它是**舞台的子层**（`page.ts:61`），
  我上一轮误当它是世界层的子层、改成 `inset: -100000px`，那张 200000px 的层是绘制负担，已收回。
- **同轮补刀三 · 「拉线没有虚线、松手没有线」= 拉线分支从来没起来**（用户刷新后复测的口径：
  途中没有虚线 → `connecting` 从未被赋值 → `pointerdown` 没走进接线点那一支）。代码侧逐条排过：
  连线层样式在发出的包里逐条活着、`svg` 是 `createElementNS` 造的、落点半径（节点内 / 锚点 / 外扩 32/k）
  与 `normalizeConnection`（只拒自连）都谈得拢 —— 剩下的只有落点本身：**接线点是 11px 的圆点、
  `opacity: 0` 只在悬停/选中/拉线中露出来、浮在边框外 6px**，看不见就找不到该按哪儿，那一发落卡面上
  是拖节点、落空白是平移画面。改：常驻 `opacity: .34`（悬停/选中/拉线中亮到 1）+ `z-index: 2` 压层
  + `::after { inset: -6px }` 把命中垫到 23px（看得见 11px、按得中 23px）+ 类里带上 `type`
  （左/上入=青、右/下出=橙，`nodes.ts` 原本只落 `side`，四枚一个颜色）。判据 +1 条。
- **诊断探针 `web/public/canvas-probe.js`**（进 dist，`GET /canvas-probe.js`）：画布页控制台跑
  `import("/canvas-probe.js")`，它自己抓两张节点模拟一次完整拉线（接线点起手 → 移到目标 → 松手），
  打印现场：那一点 `elementFromPoint` 最上面是谁、虚线 path 的 `d`、落点高亮张数、松手前后线条数、
  舞台是否被当成平移（`ns-canvas-grabbing`）、离线锁与舞台尺寸。这类「样式与事件都在、就是没反应」
  的问题在代码里推不出来，只能到浏览器现场取证据。
- **服务侧核实**（用户说「是不是没有生效」）：`app/neostudio/service.py` 逐请求读盘、静态响应
  `no-store`，`GET /` 的 `index.html` 已指向新哈希，实测发出的 CSS 里 `height:calc(100vh - 44px)`、
  `#app:has(.ns-canvas-page)`、连线层那几条（`overflow:visible` / `stroke:var(--ns-accent)` /
  `pointer-events:stroke`）逐条在位，被 `.ns-canvas-lock` 吃进去的层数 = 0 ——
  **改动确实发出去了，浏览器那一侧要刷新（F5）才换新包**。
- **验证**：`npm run test:js` 全通（M10 **64 条**，新增 15 条：坐标归一 9 条 + 空白处双击钉指针 1 条 + 样式结构闸 1 条 + 页壳吃满整页 1 条 + 世界层定位 0×0 1 条 + 背景层铺满舞台 1 条 + 连线层活着 1 条 + 接线点看得见按得中 1 条）；
  `tsc --noEmit` 零错误；`vite build` 干净；`node scripts/i18n_missing.mjs`（在 `web/` 下跑）→ `TOTAL 0`；
  真服务（`127.0.0.1:8765`）上 `python scripts/smoke_m10.py` **14 项全 PASS**（判据 15 要 GPU，照口径 SKIP）；
  截图里那一张实测：绝对路径 → `input/东方异域古风人像写真_2.jpg` → `/studio/media/asset` **200 image/jpeg 3.07MB**。
- **下一步**：浏览器里过一遍画布页（列表/新建/存/改名/删、加节点（含空白处双击）、拖拽缩放连线、撤销重做、
  复制粘贴、拖素材、背景三挡、离线锁），过了就把 M10 收口，开 M11（LLM 链 + 技能 + 词库写侧）。

---
## 2026-11-26 · 云端预设只读：把口径说出口（M9f 补刀）

- **报的症**：「云端预设不支持删除」。这一条本来就是口径（`presets/` 是镜像落点，本地删了下一轮镜像就补回来），
  界面上却只剩「没有那两颗钮」——对着一张卡猜为什么没有，比铺一颗点了必红的钮更糟。
- **做法**（行为不动，只补「说」与「钉」）：
  1. 词库页预设卡底栏与灯箱侧栏各铺一行「云端预设只读」（悬停写明「由镜像写入，不能设封面，也不能删除」），
     样式落点 `.ns-pl-readonly`；两颗写侧钮照旧不铺（`writable = it.source !== "presets"`）。
  2. 判据点名到**云端预设**：`m9e-prompts` 那一条从「预设池只读」改成「云端预设只读……口径还写在界面上」，
     加钉只读那一行在源码与样式里都有落点；`tests/test_prompt_mirror.py` 新增 `test_mirrored_prompt_is_readonly`
     （镜像落点设封面 / 删除均 403 `prompts_readonly_pool`，条目与封面还在盘上，列表照旧认它是 presets 池，
     再镜像一次 `removed=0`）；`smoke_m9.py` 判据 26 标题改成「云端预设是只读池（镜像落点）」。
- **验证**：`python -m pytest tests -q` **88 passed**；`npm run test:js` 全通（m9e 32 条、m9d 字典 567 项·533 处
  字面量全覆盖）；`typecheck` 与 `build` 干净；真服务上 `smoke_m9.py` 全 PASS（5 条要 GPU 的照口径 SKIP），
  判据 26 落在真镜像条目上（`video/prompts.chat/Quiet Waitress…`：set_cover 与 delete 均 403）。
- **产物文件**：`web/src/views/prompts.ts`、`web/src/styles.css`、`web/src/lib/i18n-en.ts`、
  `web/tests/js/m9e-prompts.test.mjs`、`tests/test_prompt_mirror.py`、`scripts/smoke_m9.py`。


---
## 2026-11-26 · 自定义素材目录 + 真瀑布流（M9g）

- **报的症**：两处。① 素材库只有四棵固定根，用户自己的目录（参考图盘、共享盘）进不来——
  `media.py:ROOTS` 是写死的四棵，前端 `MEDIA_ROOT_IDS` 跟着写死；② 卡片不照媒体比例：
  页面上一个卡宽滑块 + 前端估高装箱 + `object-fit: cover`，竖图被裁成方图，「一眼看清这张是什么」做不到。
- **口径**：
  1. 自定义目录是**一条真根**，不是一份预览：坐标 `<d-短 id>/<根内相对 posix 路径>`，首段仍是根名 ——
     取文件 / 取用 / 删除 / 越界闸全走 M9b 那套现有寻址，**不新增一行取文件的代码**；
  2. 短 id 由路径归一键哈希得来（sha1 前 10 hex）：摘掉再挂同一条 → 同一个 id，收藏与直链不失效；
     归一键对 UNC 只做小写字符串，**不调 `resolve()`**（源端踩过：共享掉线时它把异常抛进事件循环，aiohttp worker 直接退出）；
  3. 两道闸各管各的：**形状闸**在前端 `splitAssetId` 与后端 `parse_id`（只认前缀），**存在闸**在后端
     `root_dir_strict` —— 摘掉的、目录被删的根显式 404 `media_root_unknown`，不给一张静默的空页；
  4. 摘掉**只摘配置，不碰磁盘**：里面是用户自己的文件，删不删由用户在文件管理器里决定；
  5. 挂入校验（空 / 相对路径 / 不存在 / 不是目录 / 与固定根重复 → 400 `media_dir_add_failed`，上限 24 条，
     尾斜杠归一后幂等）；这份账**不进设置页白名单**（两处都能写同一份账就是破图的根子）；
  6. 瀑布流与词库页共用同一份装箱器（列宽 280、上限 7 列、`ResizeObserver` 在装箱器里）；卡片按媒体
     **真实比例**占位，夹在 `[3:4, 2:1]`（横幅不占整屏高、细条不是一根线），`object-fit: contain` 不裁图；
     目录卡封面保持 `cover`；卡宽滑块、前端算列数、估高三档比例一并删掉。
- **实现**：新增 `app/neostudio/media_dirs.py`（注册表 + 归一键 + 短 id + 挂/摘 + 以配置文件
  `(mtime_ns, size)` 为键的缓存）；`media.py` 的 `parse_id` 放行前缀、`root_dir` 认注册表、
  `/studio/media/roots` 带 `custom`、根层铺 `source="custom"` 的卡、归类计数含自定义根（产物 tab 不含）；
  `engine.ts` 三条 API（`mediaDirs` / `mediaDirAdd` / `mediaDirRemove`）；`gallery-layout.ts` 换成
  `mediaRatioOf` + 自定义根形状闸；`gallery-grid.ts` 走 `attachMasonry` + `data-ratio` + 媒体加载后重排；
  `views/assets.ts` 面包屑吃后端现给的 `rootLabel`，「管理素材目录」弹窗**只开在素材库页**（取用浮层不开），
  挂/摘之后重读根表 + 计数 + 这一页，正在看的根被摘掉就落回 tab 根。
- **判据**：新增 `tests/test_media_custom_dirs.py` **6 条**（挂入即浏览：根层出卡 / 进根出清单 / 直链出图 /
  取用 / 删除只删文件；挂入校验；摘掉只摘配置 + 旧坐标显式报错 + 重挂同一条同 id；归类计数含自定义根且
  产物 tab 不受影响；越界与陌生 id 全显式拒；归一键与短 id 稳定 + UNC 不 resolve + 手改坏的配置不炸）；
  新增 `web/tests/js/m9g-media-dirs.test.mjs` **12 条**（前端形状闸 / 坐标拆回 / 换根 / 归素材 tab /
  注册表形状 / 根闸两拨合流 / 两条接口 / 不进设置白名单 / API 三条 / 弹窗只在页级 / 根名从后端读 /
  自定义卡有标签无删除钮）；`m9b-gallery.test.mjs` 的装箱判据换成瀑布流口径；
  `scripts/smoke_m9.py` 加判据 **28–32**（临时目录自建自清）。
- **验证**：`python -m pytest tests -q` **87 passed**；`npm run test:js` 全通（M7 10 / M8 20 / m9-edit /
  m9b-gallery / m9e 32 / m9d 字典 565 项·531 处字面量全覆盖 / m9c 7/7 / m9f 13 / **m9g 12**）；
  `npm run typecheck` 干净；`npm run build` 干净；真服务上 `python scripts/smoke_m9.py` **32 条 PASS**
  （5 条要 GPU 的照口径 SKIP），判据 28–32 全 PASS，跑完 `media_dirs` 账本回空、临时目录收干净。
- **产物文件**：`app/neostudio/media_dirs.py`、`app/neostudio/media.py`、`app/neostudio/settings.py`、
  `tests/test_media_custom_dirs.py`、`web/src/engine.ts`、`web/src/lib/gallery-layout.ts`、
  `web/src/lib/gallery-grid.ts`、`web/src/views/assets.ts`、`web/src/styles.css`、`web/src/lib/i18n-en.ts`、
  `web/tests/js/m9b-gallery.test.mjs`、`web/tests/js/m9g-media-dirs.test.mjs`、`web/package.json`、
  `scripts/smoke_m9.py`。
- **下一步**：浏览器里手点一遍（挂 / 摘 / 浏览 / 取用 / 删除，多窗口宽度下的瀑布流，视频与 svg 元数据到位后
  卡片变高）；自定义根上「打开根目录」的落点；没有可出图封面的自定义目录卡走占位那一发。



- **报的症**：灯箱点其他地方不收窗。根子在两处口径都只认**遮罩本体**——
  `lib/lightbox.ts` 是 `e.target === this._root`，而卡片铺 `94vw × 92vh`，遮罩只剩一圈细边；
  素材库那套是 `ui.ts` 的 `modal()`（`views/assets.ts` 自组 `.ns-g-light`），遮罩那条是
  `e.target === overlay`，卡片 860px 铺在中间，图位 `.ns-g-light-media` 整片 `--ns-code` 深色区
  **都在卡片内部**——用户点的从来是图旁边那一片，点上去没反应。
- **口径（两处共用同一套语义，实现各一份）**：
  1. 算空白 = 遮罩 / 卡片边缘 / 媒体列 / 媒体区四周 / 还没内容的侧栏 / 弹窗内边距；
  2. 不算空白 = 图本体 / 播放器 / 正文 / 坐标行 / 底栏按钮 / 侧栏内容——那一发是要选字、要播、要按；
  3. 卡片上的按钮一律自挡（`stopPropagation`），翻页 / 全屏 / 取用 / 删除不被吃成空白；
  4. 遮罩那一发不动：弹窗遮罩点击照旧收窗，空白口径**加在弹窗里面**，不替换它；
  5. 光标先说出这一发是什么：空白 `zoom-out`，图本体 `default`，正文 `text`。
- **实现**：`lightbox.ts` 加 `_isBlank(target)` 一处判定（顺带把 `_main` 接成字段）；
  `assets.ts` 的 `openLightbox` 走 `modal({ onOpen })` 拿弹窗内边距那一层，按 `BLANK` 名单收窗。
- **堵一处新坑**：灯箱能拖拽平移，`mouseup` 落在图片外时 `click` 的 target 会退到共同祖先（媒体区）——
  不堵就是「拖个图把窗拖关」。加 `_dragged` 那一位：平移收尾那一发不算点空白，关窗复位时清掉。
- **判据**：新增 `web/tests/js/m9f-lightbox.test.mjs` **13 条**（空白名单正反两面、侧栏按内容收窄、
  按钮自挡计数、Esc/F 两条退路不动、拖拽收尾让位、遮罩那条不被替换、lib-modal 的「Esc 让位给灯箱」
  不被拆、光标口径逐条钉 CSS），并接进 `npm run test:js` 链尾。
- **验证**：`npm run test:js` 全通（M7 10 / M8 20 / m9-edit / m9b-gallery / m9e-prompts 32 /
  m9d-i18n 字典 551 项·518 处字面量全覆盖 / m9c-cloud 7/7 / **m9f-lightbox 13**）；
  `npm run typecheck` 干净；`npm run build` 干净，产物 CSS 里四条光标规则逐条核实在。
- **产物文件**：`web/src/lib/lightbox.ts`、`web/src/views/assets.ts`、`web/src/styles.css`、
  `web/tests/js/m9f-lightbox.test.mjs`、`web/package.json`。
- **下一步**：浏览器里手点一遍三处灯箱（素材库 / 词库 / 右栏产物预览 compact 形态）确认手感；
  素材库「添加自定义文件夹」这条还挂着（媒体根 `ROOTS` 是四棵固定根 + 前端 `MEDIA_ROOT_IDS` 硬编码，
  要动坐标契约与 `smoke_web.py` / `m9b` / `m9c` 三处钉死的四根判据）。


- **i18n 扫描口径补盲**：扫描器此前只吃模板串的静态段，`${t("填入失败")}：${err}` 里那一发看不见 → 字典缺项扫不出来。
  改为递归扫插值区间；顺带揪出 4 处真漏包的字面量（`main.ts` 引擎状态「异常」、三页 stage「采样」）。
  补 7 条英文项（填入失败 / 复制失败 / 封面设置失败 / 删除失败 / 刷新云端索引失败 / 异常 / 采样）。
- **冒烟补写侧判据**：`scripts/smoke_m9.py` 加判据 24–27——自建 `smoke_m9f_probe` 进 custom 池 → 列表认得 →
  设封面落 sidecar 且 `/studio/prompts/cover` 出 `image/jpeg` → 预设池设封面/删除均 403 `prompts_readonly_pool` →
  删除收干净（`removed=['txt','cover','pointer']`），`finally` 自清，不碰用户条目。真服务跑下来另修两条陈旧判据：
  18（云端目录逐目录出卡，不是固定一张 `cloud` 卡）、25（`set_cover` 回 **201** 不是 200）。
- **满幅页**：词库页与素材库页此前夹在 `#app { max-width: 1180px }` 里——1180 只够排 3 列 280px 卡。
  照生成页手法各加一条 `#app:has(.ns-prompt-library)` / `#app:has(.ns-g-page)` = `padding: 0; max-width: none`。
  素材库页壳只认页级类名 `.ns-g-page`（`.ns-g` 是页与「挑素材」浮层共用的面板类，吃共享类名会连浮层一起放开）。
  效果：词库 1440→4 列 / 1920→6 列 / 2.5K 夹 7 列摊余宽；素材库 1920→9 列 / 2560→12 列（卡宽滑杆 120–320 调密度）。
- **README 补文档**：新增「一键启动（Web 端）」一节，把 `scripts\dev-web.ps1` 的 serve / -Dev / -Listen lan /
  -Smoke / -Stop / -NoBuild / -Open / -Port 逐条写清，含端口顺延与 vite 代理钉 8765 的坑；`docs/web.md` 直连一节加指路。
  开发命令里的 pytest 条数从 60 改到实测 81，并补 `npm --prefix web run test:js`。
- **写 README 时抓出脚本的接口 bug**：`dev-web.ps1` 头部注释宣传 `-Dev` / `-Smoke` / `-Stop`，`param()` 里却只有
  `-Mode`——PowerShell 的 `-File` 把认不出的 `-Xxx` 当位置参数丢给 `$Mode`，实测 `-Stop` **静默跑成 serve**
  （起了一个 launcher 占 8766，端口顺延）。修法：显式加 `[switch]$Dev/$Smoke/$Stop` 三个别名开关（开关优先于 `-Mode`），
  头部注释补两条约定——开关优先、`-Stop` 认的是端口（`8765..8770` 与 `5173` 上的监听一并收，手动起的 launcher 也会被收）。
  实测：`Get-Command -Syntax` 出 `[-Dev] [-Smoke] [-Stop]`；`-Stop` 收掉两个残留 launcher（pid 28192 / 27556），
  `8765 / 8766 / 5173` 复测 free，`neostudio` 进程残留 0。
- 判据：`npm run test:js` 全通（M7 10 / M8 20 / M9a 27 / **M9b 21** / **m9e 32** / m9d 字典 551 项·518 处字面量全覆盖 / m9c 7-7）；
  `npm run typecheck` 与 `npm run build` 干净；`python -m pytest tests -q` **81 passed**；
  真服务冒烟 `python scripts\smoke_m9.py http://127.0.0.1:8799` → 22 PASS、5 条要 GPU 的按闸 SKIP、0 FAIL。
  新增两条判据把版式钉住：m9e「词库页满幅 + `ns-pl-*` 在 styles.css 全有落点」、m9b「素材库页满幅 + 页壳禁吃共享类名」。
- 产物文件：`web/src/styles.css`、`web/src/views/{prompts,assets}.ts`、`web/src/lib/{prompts-view,i18n-en}.ts`、
  `web/src/main.ts`、`web/src/views/{edit,image,video}.ts`、`web/tests/js/{m9b-gallery,m9e-prompts,m9d-i18n}.test.mjs`、
  `scripts/smoke_m9.py`、`README.md`、`docs/web.md`。
- 下一步：`scripts/dev-web.ps1` 与本轮新文件一并入库（当前未跟踪）；出图判据要 GPU 时跑 `smoke_m9.py --gpu`。

---
## 2026-11-25 · 桌面壳命令 ACL：便携版 `Command quit not allowed by ACL`

- 症状：便携版/安装包点关闭钮 → 前端 toast「Command quit not allowed by ACL」；dev（vite dev 在 5173）同一条命令正常。
- 根因（逐层查 tauri 2.12.7 源码）：`webview/mod.rs` 只在
  `plugin_command.is_some() || has_app_acl_manifest || !is_local` 时强制 ACL；`is_local_url` 只认
  `tauri://localhost`、`devUrl`/`frontendDist`、自注册协议 —— 生产形态页面由引擎 sidecar 从
  `http://127.0.0.1:<port>/` 提供，判为 **remote**，于是所有命令（含应用自身命令）走 ACL。
  而应用命令此前**没有任何 app 层 manifest**（`gen/schemas/acl-manifests.json` 只有 `core*` 九枚），
  `resolve_access("quit", …)` 恒 `None` → 拒绝。dev 跑 devUrl 属 local，整条检查跳过，所以 dev 永远看不到。
- 修法：新增 `desktop/src-tauri/permissions/shell.toml` 声明 app 层权限 `allow-shell`（11 条应用命令全列），
  `capabilities/default.json` 授予它；capability 自带 `remote.urls = 127.0.0.1:* / localhost:*` 与 `local: true`，
  解析后每条命令拿到 Local + 两枚 Remote context，dev 与打包形态同时通。`build.rs` 补
  `cargo:rerun-if-changed=permissions`（`tauri-build` 只在 `permissions/` 已存在时才自己报这条，首次创建看不见）。
- 维护约定（写进 `permissions/shell.toml` 与 `docs/desktop.md`）：存在 app manifest 后，
  `tauri build/dev` 会把 capability 没授予的应用命令**在编译期摘掉**（`tauri-macros` 按 gen 的
  `allowed_commands` 过滤 `generate_handler!`）→ 新增 `#[tauri::command]` 必须同步进 `permissions/shell.toml`。
- 判据：新增 `desktop/src-tauri/src/shell_acl_tests.rs`，直接读 build.rs 产物 `gen/schemas/` 离线复算 ACL
  （不依赖窗口与 WebView2）→ `cargo test` **4 passed**：`__app-acl__` 存在；11 条应用命令在
  local / `http://127.0.0.1:8765/` / `http://localhost:8765/` 三种来源下全放行；
  `plugin:window|minimize` 等 core 命令在 sidecar 直连来源下仍放行；未授予命令仍被拒。
  `cargo build` 通过（`validate_capabilities` 认这条权限）；`packaging/build.ps1 -NoBundle` 出包通过。
- 真机判据：新增 `scripts/smoke_desktop_quit.ps1`（起便携 exe → 等主页面就绪 → 走 WebView2 的 UIA 树点自绘钮 → 判进程退出）。
  修前在旧便携 exe 上点 × → 进程不退出（前端 toast「Command quit not allowed by ACL」）；修后 **PASS**：
  `□` → `rect 0,0,3840,2088`（工作区，任务栏 72px 空着）、`⛶` → `0,0,3840,2160` 再 `⛶` 退回工作区、
  `—` → `-32000,-32000 offscreen=True`、`×` → 进程退出、launcher 残留 0。
- 产物文件：`desktop/src-tauri/permissions/shell.toml`、`desktop/src-tauri/capabilities/default.json`、
  `desktop/src-tauri/build.rs`、`desktop/src-tauri/src/{lib,shell_acl_tests}.rs`、`scripts/smoke_desktop_quit.ps1`、
  `docs/desktop.md`、`reports/M4-M5.md`。
- 下一步：真机点一遍便携版（关闭 / 最小化 / 最大化 / 拖动 / 全屏 / 目录打开），随后进 P1。

---
## 2026-11-25 · 桌面窗口层 P0：自绘标题栏可用（拖动 / 最小化 / 工作区最大化 / 全屏 / 无边框开关）

- 症状与根因一次修全：最小化按钮空转；启动页没有窗口控件也没有拖动手势；最大化走系统 `maximize` 给的是
  **整屏**矩形（盖住任务栏）且自铺的矩形 `is_maximized` 判不到；前端 invoke 失败静默（点了没反应查不到）；
  Tauri capabilities 缺窗口控制权限。
- 壳：新增 `desktop/src-tauri/src/win_chrome.rs` —— `Chrome{frameless,maximized,fullscreen,theme,restore}`
  挂进 `AppState`；命令 `win_state / win_minimize / win_maximize / win_fullscreen / win_start_drag /
  set_frameless / set_theme`。最大化铺 `Monitor::work_area()`（`SetWindowPos` 摆**窗口**矩形，不是客户区）；
  拖动走窗口线程自循环（`SetCapture` + `GetCursorPos` + `GetAsyncKeyState(VK_LBUTTON)`，跨 `SM_CXDRAG`
  那一刻先退全屏 / 还原最大化，再按新矩形重算抓取偏移）；DWM 把标题栏与那圈缩放边框钉成页面底色；
  建窗 `background_color` + 注入 `window.__NEO_THEME__`。tao 的无边框窗口保留 `WS_THICKFRAME`，边缘缩放
  原生可用 —— 源项目补 `WS_THICKFRAME` 那一步在这边不需要。
- 几何：最大化状态关窗存**还原矩形**（外位置 + 内尺寸，与 `win_frameless::capture` 同一套口径），
  不存那块工作区矩形（下次开机铺满工作区 = 原版踩过的坑）。
- 前端：顶栏四个钮（— □ ⛶ ×）状态化（□/❐、⛶ 亮色 + title）；顶栏拖动、双击（全屏时双击 = 退出全屏）、
  F11；拖动松手补发 `mouseup`；每一次 invoke 失败上 toast；浏览器直连 `body.shell-none` 收起控件；
  设置页新增「窗口边框」（`frameless` 交壳 `set_decorations` 并落盘）。
- 启动页：四个钮 + 整页拖动手势 + 深浅跟随壳注入（无边框窗口在启动阶段没有别的出口）。
- Python：`settings.py` 白名单加 `frameless`（只认布尔；缺键默认 `true` = 无边框，与建窗口径一致）。
- 判据：`cargo check` / `cargo build` 通过；`npx tsc --noEmit` 零错误；`npx vite build` 成功；
  `python -m pytest -q`（`app/`）**61 passed**（新增 `test_settings_frameless_roundtrip` 与坏值用例）。
  真机跑 `target/debug/neo-studio-desktop.exe`（vite dev 在 5173）：`data/logs/tauri.log` 落
  `window built · frameless true · theme dark` / `drag 59 steps` / `maximize → maximized true`；
  最大化后窗口矩形 `(0,0,3840,2088)` = 工作区矩形（屏幕 3840×2160，任务栏那 72px 空着）；
  关窗后 `window.json` 原样存回还原矩形 `(300,200,1100,700, maximized=true)`。
- 顺带清了那条长期告警 `failed to load the default window icon from the application icon resource`：
  不是没图标，是 exe 里那份 `RT_GROUP_ICON`(id=32512) 条目头 `biBitCount=0` + `BI_BITFIELDS`，
  `CreateIconFromResourceEx` 不认 → `LoadImageW` 返回 NULL 且不带错误码（日志里那句「操作成功完成 0x00000000」）。
  源头是 `scripts/gen_icon.py` 的 `struct.pack` 把 `biPlanes` 按 `I` 打包（应为 `H`）；改对后重生成图标，
  并在 `build.rs` 补 `cargo:rerun-if-changed=icons/icon.ico`（`tauri-build` 原本不盯图标文件，换图标不重编资源）。
  判据：debug 与便携 exe 里条目 `bits=32`/`comp=0`，`LoadImageW` 16~256 全 OK，起两个产物 stdout/stderr 零输出、
  `default window icon` 命中 0 次。
- 已知红：仓库根 `tests/test_paths.py::test_env_overrides_paths` 引用已删除的 `paths.data_root()`，
  M0 初始化提交起就红（本轮未动这条）；`app/tests` 全绿。
- 产物文件：`desktop/src-tauri/src/{win_chrome,lib}.rs`、`desktop/src-tauri/{Cargo.toml,build.rs,capabilities/default.json,icons/*}`、
  `scripts/gen_icon.py`、`web/src/{main,engine}.ts`、`web/src/views/settings.ts`、`web/src/styles.css`、`web/public/startup.html`、
  `app/neostudio/settings.py`、`app/tests/test_m1_gaps.py`、`docs/desktop.md`。
- 下一步：P1 —— 引擎生命周期面板、日志查看器、原生目录选择、首启引导、NSIS 打包全量验证。

---
## 2026-11-25 · 数据目录统一：一个 `data/` 装下输入 / 输出 / 日志 / 配置

- 口径：**一个数据目录装下一切** —— `data/input`（上传落点 + 素材方块「目录」入口）、`data/output`（产物）、
  `data/logs`、`data/configs`、`data/run`（握手）、`data/window.json`（窗口几何）。迁移 = 挪一个目录，
  设置页就一个目录旋钮。
- 解析顺序 **环境变量 `NEO_STUDIO_DATA` > 锚点指针 > 安装目录默认 > 回落**：默认 `<安装目录>/data`
  （dev = 仓库根，打包 = exe 所在目录 → 便携 exe 放哪个盘数据跟哪个盘）；安装目录不可写才回落
  `%APPDATA%\Neo-Studio-Desktop\data`，回落原因由 `/studio/info`、`studio_status`、设置页原样上屏。
- 锚点 `%APPDATA%\Neo-Studio-Desktop\configs\studio_config.json` 只存 `data_dir` 指针 + 旧版遗留数据：
  旧设置首次启动继承到新数据目录；旧 `outputs/` `uploads/` 只在设置页告知条目数，**不自动搬**。
- Python 层：`paths.py` 重写（`install_root` / `data_dir` / `input_root` / `out_root` / `logs_dir` /
  `configs_dir` / `run_dir` / `geometry_path` / `writable` 探针 / 锚点继承）；`settings.py` 目录旋钮收敛成
  `data_dir` 一个键（绝对路径 + 可建可写才收，显式指定不静默回落）；`files.py` 输入与产物共用同一套
  越权拒绝；`library.py` 出 `inputs()`；`service.py` 加 `GET /studio/inputs` + `GET /engine/inputs/{name}`，
  `/studio/info` 报安装目录 / 数据目录 / 输入 / 输出 / 日志与回落说明。
- 桌面壳：`win_frameless.rs` 与 Python 同口径解析数据目录（含锚点指针与可写探针），几何先读数据目录、
  读不到再读旧位置；`sidecar.rs` 传 `NEO_STUDIO_INSTALL_DIR` / `NEO_STUDIO_DATA` / `NEO_STUDIO_WEB_DIST`；
  新命令 `open_dir(data|input|output|logs)` 用 `explorer.exe` 打开（浏览器直连明说 `shell_only`）。
- 前端：设置页「数据目录」+ 打开数据/输入/输出/日志目录 + 生效目录清单（含回落与旧版遗留）；
  素材方块「目录」入口从输入目录挑现成文件（不二次上传，缩略图走 `/engine/inputs`）；任务页「打开输出目录」。
- 打包：`packaging/build.ps1` 组装便携目录 `dist/portable`（`NeoStudio.exe` + `app/` + `web/dist/`，
  数据落 `data/`）并出 zip —— 目录映射走确定性拷贝，不依赖 Tauri `bundle.resources` 的 glob 语义。
- 判据：`python -m pytest -q` **60 通过**（新增 `app/tests/test_paths_dirs.py` 覆盖默认根 / 设置覆盖 /
  环境变量优先 / 回落说明 / 旧设置继承 / 目录校验 / 输入清单与文件服务 / 越权拒绝 / 上传落点 / `/studio/info`）；
  `npx tsc --noEmit` 与 `npx vite build` 通过；`cargo check` 通过。
- 产物文件：`app/neostudio/{paths,settings,files,library,service}.py`、`app/tests/{conftest,test_paths_dirs,test_service}.py`、
  `desktop/src-tauri/src/{win_frameless,sidecar,lib}.rs`、`web/src/{engine,composer}.ts`、
  `web/src/views/{settings,image,video,tasks}.ts`、`web/src/styles.css`、`packaging/build.ps1`、
  `docs/{engine_gaps,desktop}.md`、`.gitignore`。
- 下一步：跑一次 `packaging/build.ps1` 全量产物验证 + 真机便携目录启动自检；M5 剩余项按 `reports/M4-M5.md` 收。

---


---
## 2026-11-25 · 内核自定义：模型家族弹窗 + 视频模式 chip（fl2va / ref2va）

- `composer.ts` 新增 `modelPanel()`：第一个 chip 点开 = 内核自定义弹窗（版式照参考端 `createVideoModelConfigSection`）——
  生成家族 + 按 `manifest.families[].roles` 逐角色铺权重下拉（去噪器 / 文本编码器 / 视频 VAE / 音频 VAE / TAE /
  潜空间放大器，首项「自动（家族默认）」= 这一格不发）+ LoRA 多行（模型 + 强度 −10..10 + ✕，只在
  `capabilities.lora=True` 的家族出现）+「显示全部模型」作用域开关。候选来自 `GET /engine/models`：去噪器按
  `engine_family` 认家族（权重签名，可靠），TE / VAE / 放大器认不出家族签名（索引里是 `unsupported`）只能按文件名认
  （minimax_h3 → minimax_h3 / minimax / h3）；视频 VAE 与图像 VAE 同目录，按名字里的 `video` 分。
  本机实测候选：去噪器 18 / 文本编码器 5 / 视频 VAE 2 / 音频 VAE 1 / 放大器 5 / TAE 0（那一行写「本机无候选」）/ LoRA 596。
- 只发用户真改过的那几格：`models = {role: 文件名}`（空 = 家族出厂权重，内核自己定）、`lora = [{path 绝对路径, strength}]`；
  chip 上 `+N` 角标显示自定义条数。出图页共用同一副弹窗（三行角色，LoRA 段随能力位收起）。
- `views/video.ts` 新增「模式」chip：文生视频 / 首尾帧 / 全参考，按能力位（`t2va` / `keyframe_anchors` / `references`）出现，
  一次换三件事——素材落点（首帧+尾帧 vs 参考图/视频/音频）、参数面（锚点噪声行、音轨行）、去噪器候选变体。
  变体口径与内核逐字一致（`docs/engine_api.md`：按 denoiser 文件名判 fl2va / ref2va / hybrid，锚点配 ref2va 权重 =
  `capability_unsupported`）：切到首尾帧时下拉只列 fl2va / hybrid 并自动落到第一发能吃的，状态行写明切了哪一发。
- 前端拦三条内核会显式拒的腿：首尾帧无锚点、全参考无素材、纯音频参考（官方校验：必须伴随图/视频）；
  音轨开关在双流家族（H3）整行收起并恒发 `audio=True`（`audio=False` = `capability_unsupported`）。
- 判据结果：`tsc --noEmit` 零错误；`vite build` 成功（CSS 20.92 kB / gzip 4.85 kB，JS 69.77 kB / gzip 26.49 kB）；
  `pytest` **58 passed**；`smoke_pair.py` **全 PASS**；引擎契约探针（临时脚本，跑完即删）确认 t2va / fl2va / ref2va
  三发 payload 带 `models` + `lora` 均过 `validate_video`，`audio=False` 与越格帧数按码显式拒绝。
- 下一步：M5 完整 `cargo tauri build`（NSIS + 便携 exe）与 `packaging/build.ps1` 全量验证；真机点一遍模型弹窗与模式切换。

---

## 2026-11-25 · 生图 / 生视频页改聊天框形态（对齐原桌面端输入卡）

- 新增 `web/src/composer.ts`：生成页共用骨架 —— 整页舞台（`.ns-gen-stage`）+ 钉在页底的浮动胶囊输入卡
  （`.ns-gen-dock` / `.ns-gen-card`：980px 上限、8px 10px 内衬、`:focus-within` 换蓝）+ 素材方块
  （`.ns-slot*`：空格 56px 虚线、填满转实心长到 118px、✕ 在方块内右上角）+ chip 行（`.ns-chip*`：
  胶囊壳里装原生 `select` 当状态容器）+ 自定参数浮层（`.ns-param-*`：标签定宽 84px + 控件吃余宽）
  + 起手提示卡（19px/600 主行 + 12px 细注 + 四角细线，出第一发之后淡出）。版式逐条取自参考端
  `.ns-video-dock` / `.neo-gallery-gm-composer` / `.neo-gallery-edit-refdrop` / `.ns-director-compact-form`。
- `views/image.ts` / `views/video.ts` 重写为这一副：状态行 + 进度条写在输入卡里（空着整条由 `:has` 收起），
  成片插到舞台最前，`Ctrl+Enter` 直接发，跑起来生成钮锁 + 取消钮出现（`POST /engine/jobs/{id}/cancel`）。
- 字段口径同步契约：首帧 / 尾帧走 `first_frame` / `last_frame`（原先塞进 `ref_images` —— 语义是锚点不是参考）；
  隐藏的落点不进 payload；CFG 区间、采样核 / 调度器、shift 默认值、负向提示与音轨 / TAE / 潜空间放大的显隐
  全部按 `manifest` 能力位给（Krea2 CFG 恒 1.0 → 那一格收掉；H3 无负向分支 → 那一行收起）。
- 修两处上一轮遗留：`styles.css` 的 `::selection` 少一个收尾花括号，顶栏 / 面板 / 按钮整段被嵌进
  `::selection` 里失效（构建产物已确认恢复成同级规则）；`showErr` 先给状态行落字，免得
  `:has(.ns-gen-status:empty)` 把错误框一起收起。
- 判据结果：`tsc --noEmit` 零错误；`vite build` 成功（CSS 19.10 kB / gzip 4.60 kB，JS 62.60 kB / gzip 24.02 kB）；
  `pytest` **58 passed**；`smoke_pair.py` **14 项全 PASS**；服务已托管新 `dist`。
- 下一步：M5 完整 `cargo tauri build`（NSIS + 便携 exe）与 `packaging/build.ps1` 全量验证；真机扫码与主题观感复核。

---


## 2026-11-25 · M4 收口（配对二维码）+ UI 样式对齐原桌面端

- **M4 完成**：`app/neostudio/pairing.py` 一次性配对令牌（5 分钟 TTL、单次使用，`pair_token_used` /
  `pair_token_expired` / `pair_token_invalid` / `pair_token_missing` 四个错误码原样上屏）；
  三路由 `GET /studio/pair`、`POST /studio/pair/token`、`GET /pair`（手机落地页）；
  局域网 IP 排序（私网段优先、虚拟网卡靠后、默认路由那枚优先）。
  二维码内容 = `http://<lan_ip>:<port>/pair?token=<一次性令牌>`，**长期握手 token 不进二维码** ——
  截图流出去的码不会一直有效；前端 `qrcode` 出内联 SVG，倒计时到零自动换码。
- **UI 样式对齐原桌面端**（参考 `F:\comfy\Comfyui-WF-2026.8.8\ComfyUI-Neo-Studio`）：
  `web/src/styles.css` 调色单换成参考端 `--ns-*` 族，深色基准值与 `[data-neo-theme="light"]` 浅色值逐 token 取自
  参考端 `studio/web/studio/style.css`；顶栏 tab 吃参考端 `.ns-settings-tab` 那条（选中 = 主蓝浅底 + 内描边）；
  按钮 = 参考端 `.ns-btn` 逐条同值；滚动条 = 参考端「平时不占位、悬起才现一条细的」；
  选中 chip = 参考端 `.ns-pl-chip.is-on`（描边 + 同色浅染 + 加粗，不铺实心橙）；
  「手机连接」面板的类名与文案照参考端 `js/core/pair-access.js`
  （`.ns-pair-hint` / `.ns-pair-qr` / `.ns-pair-row` / `.ns-pair-url` / `.ns-pair-status` / `.ns-pair-refresh` + native `hidden` 收起）；
  手机落地页配色照参考端 `studio/web/studio/pair.html`（`#0b0d12` 底 / `#12151f` 卡 / `#2b6ef2` 入口钮）。
  两处有意不跟参考端：① 二维码底与模块写死黑白 —— 参考端二维码底吃 `--ns-fg-strong`，浅色档那是 `#0a0a0a`，黑底黑码扫不出来；
  ② 落地页保留错误码 —— 参考端把「过期 / 无效 / 用过」并成一条提示，排障时看不见码。
- 判据结果：`pytest` **58 passed**；`tsc --noEmit` 零错误；`vite build` 出 9.31 kB CSS；
  `python scripts\smoke_pair.py` **13 项全 PASS**（LAN 兑换 200 `pair_ok`、同枚二次扫 403 `pair_token_used`、
  无 token 403 `pair_token_missing`、局域网数据路由无 token 403 `token_required`、带 token header 200、回环免校 200）。
  证据：`reports/M4-M5.md`。
- 桌面壳：建窗显式喂图标（`Image::from_app_icon_resource(32)`，取不到就不喂，不引 `image` 依赖），
  消掉「默认窗口图标」警告；`cargo check` 零错误。
- 下一步：M5 跑一次完整 `cargo tauri build` 出 NSIS + 便携 exe，并验 `packaging/build.ps1`。

---

## 2026-11-25 · M0–M3 收口 + M4/M5 推进

- **M0 完成**：Tauri 2 开窗（`MainWindowTitle = Neo Studio`）；`vite build` 出 `web/dist`（含 `startup.html`）；
  `/engine/health` → `ok:true / cuda:true / 21472 MiB / families[krea2, minimax_h3, qwen21]` 上屏。
- **M1 完成**：`files.py` / `uploads.py` / `stream.py` / `settings.py` / `library.py` / `handoff.py` 六件落地，
  新增 `GET /engine/files/{name}`、`POST /engine/uploads`、`GET /engine/jobs/{id}/events`（SSE）、
  `GET|POST /studio/settings`、`GET /studio/outputs`、`GET /studio/pair`。
  引擎侧只动一处：`registry.py` 的 `MODEL_ROOT` 改读 `NEO_MODEL_ROOT`（默认值逐位不变）。
  回归：引擎 **116 passed**；本项目 **41 passed**。
- **M2 完成**：`main.rs` / `lib.rs` / `sidecar.rs` / `handoff.rs` / `job_object.rs` / `single_instance.rs` /
  `win_frameless.rs`。实跑取证：壳拉起 sidecar（`backend_pid=29660`、`port=8765`、`generation=1`）、
  单实例第二实例自退、关窗后壳与 sidecar 同灭且 8765 释放、几何写 `window.json`。
- **M3 完成**：六页（首页/生图/生视频/任务中心/模型库/设置）全接引擎契约，表单字段取自 `manifest`；
  `capability_unsupported` / `request_field_unknown` 等错误码原样上屏；`tsc --noEmit` 零错误。
- **M4 进行中**：同一份 `dist` 由 aiohttp 托管（`no-store` + SPA 回退）、`listen` 档绑网卡、
  `GET /studio/pair` 出带令牌的配对链接。**二维码图形渲染未做**，当前给可复制链接。
- **M5 进行中**：`packaging/build.ps1` + `.github/workflows/build.yml` 落盘，未签名 SmartScreen 行为写进脚本；
  **未跑完整发布构建**（本轮止于 `cargo check` + `tauri dev` 实跑）。
- 端到端冒烟：`python scripts\smoke_web.py` → **18 项全 PASS**。证据：`reports/M0-M3.md`。
- 踩到的坑（已写进代码注释）：tauri 2.12 的 `Builder::run/build` 收 `generate_context!()`，
  handler 必须走 `.invoke_handler()`；`windows-sys` 0.52 的 `CreateJobObjectW`/`CreateMutexW` 需要
  `Win32_Security` 特性且 `HANDLE` 是 `isize`；`beforeDevCommand` 的工作目录是仓库根。
- 下一步：M4 收尾（配对二维码渲染）+ M5 跑一次完整 `cargo tauri build` 出 NSIS 与便携 exe。

## 2026-11-25 · 立项（文档集落盘）


- 计划定稿并落成项目文档：README 里程碑表 + `docs/` 五份 + RUNTIME 工具链实测 + 本文。
- **前端基线拍板**：Vite + TypeScript 从零写，只对接引擎契约，不背 ComfyUI 历史包袱。
- **内核拍板**：v1 纯引擎、零 ComfyUI（依据 `neo-engine-lab/README.md` 第 3 行「不启动 ComfyUI」）。
- **桌面框架拍板**：Tauri 2.x（Rust 壳 + WebView2），对齐本机 `C:\Users\tony\.unsloth\studio\` 的
  `src-tauri` + `run/desktop_backend.json` + Job Object 三件套。
- 可行性实测全通过：WebView2 158.0.4370.33 / cargo 1.99.0 / npm PONG / 引擎解释器 CUDA True。
- 下一步：**M0 骨架打通**。

---

## 2026-11-27 · M10 画布「不能连线 / 连太多了 / 拖动时会复制」两条真因

探针第二轮读数把范围钉死了：`起手卡挂 linking: 是` · `落点高亮: 1 张` · `起手后 虚线: d 是空的` · `松手后 可见线条数: 0` · `toast: 无`
—— 手势层与落点识别都是好的，死在**渲染层拿不到节点 / 拿到的东西越画越多**。

### 真因一：`ctx.state` 是建页快照，连线层读的是空表（→ 连不上）
`page.ts` 装配上下文时 `Object.assign(ctx, { …, state, … })` 把 `state` **按值**抄进 ctx；
而 `openCanvas()` 那一发是 `state = readCanvas(res.project)` —— **换掉的是整个对象**（`newCanvas` / `deleteCanvas` 同理）。
`ctx.state` 从此永远停在「建页那一刻的空表」上：
- `renderConnections` 在空表上遍历连线 → 一条线都画不出（连存档里已有的连线也不显示）；
- `renderActiveConnection` 在空表上找起手节点 → `node = null` → `activeConnectionPathD` 返回空串 → 虚线 `d` 落空；
- `gen.ts` 的 `upstreamNodes(ctx.state, …)` 取不到上游，`ctx.state.nodes.push(结果节点)` 写进死对象 → 生成结果节点会丢。

拖节点 / 平移 / 缩放 / 加节点都正常，是因为它们走 `gestureHost` 的闭包读活 `state`；只有按值抄进 ctx 的那一份是死的。

**修法**：`ctx.state` 改成活口 getter —— `Object.defineProperty(ctx, "state", { get: () => state, enumerable: true })`，
装配块删掉按值的 `state,`。三条整份换 state 的路径一行不改，渲染层与生成链自动跟着活表走。

### 真因二：`renderConnections` 重画时把旧连线整套留下再追加（→ 连太多了 / 拖动拖出扫帚尾巴）
旧写法：`keep = svg.children.filter(c => c.getAttribute("data-keep") !== "active")` 再 `replaceChildren(...keep, ...paths)`。
「非 active 的孩子」正是**上一轮画的全部连线** —— 留下它们再追加新的一套 = 每重画一次多一整套 path。
拖动每帧都走 `setNodePositions → renderConnectionsLayer`，拖一次节点几十帧 = 几十套线叠在一起，
屏幕上就是那种从节点边缘发散出去的粗刷子（`fill: none` 与 2px 描边都没坏，是几十条 2px 线扇开叠的）。

**修法**：`ctx.svg.replaceChildren(ensureActivePath(ctx), ...paths)` —— 常驻虚线单独留在第一格，其余整层换掉。

**判据**（M10 66 项全通）：
- 「ctx.state 是活口（getter）不是建页快照」——装配块里不许出现按值的 `state,`、必须有 `defineProperty(ctx,"state",{get:()=>state})`、
  并数住整份换 state 的路径至少 3 条；
- 「renderConnections 重画连线是整层换掉」——不许出现 `getAttribute("data-keep") !== "active"` 那种留旧的写法、
  必须是 `replaceChildren(ensureActivePath(ctx), ...paths)`，并钉住拖动每帧确实重画连线（热路径）。

**验收**：typecheck / test:js（M10 66 项）/ build / i18n 全绿。
产物核对：`dist/assets/index-Bc82uYPy.js` 里 `data-keep` 只剩 2 处（常驻虚线那一根的查询与写入），
旧叠加过滤 `data-keep!=="active"` 出现 0 次，`replaceChildren(X(U),...)` 出现 1 次 ✓。

**遗留（未改，记一笔）**：`interactions.ts:galleryPayload` 在拿不到自定义 mime 时回退吃 `text/plain`，
并用 `/^[^\s/\\]+\.[A-Za-z0-9]{1,5}$/` 认成素材文件名 —— 从节点正文框里选中一段像文件名的文字拖到画布上，
会铺出一张新节点。要收紧的话就只认 `dataTransfer.types` 里带 `application/x-neo-gallery` 的那一发。

### 追加：选中一条连线之后 Delete 删不掉
点一条线走的是 `setSelection([], connId)` —— **选中集是空的**，连线住在页面私有的 `selectedConnection` 那一位上。
而 `gestureHost.deleteSelection` 是 `() => removeIds([...selection])`，`removeIds` 第一行 `if (!ids.length) return;` 就收了：
线描成了橙色（`.ns-canvas-line-on`），按 Delete / Backspace **什么都没发生，也没有一句话**。

**修法**：页面补一发 `removeConnection(id)`（删前压撤销栈、`state.connections.filter` 掉那一条、清 `selectedConnection`、`commit()` 落盘），
`deleteSelection` 改成「先认 `selectedConnection`，没有才删节点选中集」。
顺带给连线补一句选中提示 —— 连线没有浮出栏，不说的话看不出「选中它能干什么」，删除也找不到入口：
状态行显示「已选中一条连线 · 按 Delete 删除」（i18n 已补英文词条），选中位换回节点时那句提示跟着收掉。

**判据**（M10 67 项全通）：「选中一条连线之后 Delete 删得掉」——
钉住 `deleteSelection` 里必须出现 `selectedConnection`、页面必须有 `removeConnection` 且删前压栈 + 按 id 过滤 + 清选中 + `commit()`、
键盘那一发 `Delete / Backspace` 必须交给 `host.deleteSelection()`。

**验收**：typecheck / test:js（M10 67 项）/ build / i18n（TOTAL 0）全绿；
产物 `dist/assets/index-CoQvNRQU.js` 里新提示词条在、`connections=….filter(` 恰好 1 处 ✓。

### 追加：节点卡左侧那条蓝条去掉了
用户看了截图说「生成节点样式左侧有点奇怪」，追问一句「左侧没有必要加个蓝条」。
来源是 `.ns-canvas-node--gen { border-left: 3px solid var(--ns-accent); }`（`--recipe` 灰、`--fallback / --storyboard` 黄同一族）：
卡框是 `border: 1px` + `border-radius: 10px`，**只给左边加 3px 会跟着圆角往外拐** —— 上下两端探出卡框、
看着像一根贴在旁边的圆头条；顺带把左边吃掉 2px 让卡面内容整体偏右，选中时 `border-color` 一变类型条还跟着变色。

**修法**：四类类型条**整条删掉**（我先试过换成框内竖标，用户要的是「不要这条」，就按不要的来）。
卡面只按背景分档（图位 `--ns-code`、视频位 `#000`），类型本来就写在卡里 —— 生成卡有模型下拉与「生成视频」钮，
回落面带一行说明，不需要额外标记。
顺带把回落面正文框 `padding: 6px 0` 改回 `6px 10px`，正文不再贴着卡框左沿。

**判据**（M10 68 项全通）：「节点卡左侧不挂类型条」——
钉住四类 `--gen / --recipe / --fallback / --storyboard` 既不能用 `border-left`、也不能用 `::before` 在左边挂标
（换成内侧竖标也一样拦），并钉住节点卡底形（1px 边框 + 10px 圆角）与图位/视频位那两档背景不被改动。

**验收**：typecheck / test:js（M10 68 项）/ build 全绿；
产物 `dist/assets/index-BiMeEKx6.css` 里 `.ns-canvas-node--*` 的 `border-left` 命中 **0 处**、回落面正文框 `padding:6px 10px` 在 ✓。

### 追加：连线收成一根小白线，选中收成白框（橙与红只留给异常）
用户实测「连线过于抢眼，跟源一样一个小白线即可，包括选中节点，一个白框即可，红色表示异常采用」。
原先的配色把画布最显眼的三个位置全给了强调色：

| 位置 | 原先 | 现在 |
|---|---|---|
| 常态连线 | `stroke: var(--ns-accent)` + `2px`（满屏蓝线比节点还跳） | `color-mix(in srgb, var(--ns-fg-strong) 42%, transparent)` + `1px` |
| 选中连线 | `var(--ns-orange)` + `3px` | `var(--ns-fg-strong)` + `1.5px` |
| 拉线中虚线 | `var(--ns-orange)` + `2px` | `var(--ns-fg-strong)` + `1.5px` 虚线 |
| 选中节点 | 橙框 + `0 0 0 2px var(--ns-fill-orange-12)` 橙色光晕 | 白框 + `0 0 0 1px` 22% 白描边 |

**口径**：白走 `--ns-fg-strong`（深底 #ffffff / 浅底深字，两档主题都自适应）；
橙色 `--ns-orange` 只留给**接线点出线档与停用标记**，红色一族（`--ns-err*`）只留给**异常**
（生成失败那一句、保存失败的「没保存」、菜单里的危险项）—— 选中态与连线一律不碰橙红。
`--ns-orange` 的 token 注释也跟着改了（原注释写的是「选中档主强调」，名不副实了）。
接线点的入/源分色（左/上蓝、右/下橙）与命中垫不动 —— 那是连线的抓手，不是装饰。

**判据**（M10 69 项全通）：「连线与选中态走白，橙与红只留给异常」——
四块样式（常态连线 / 选中连线 / 拉线中连线 / 选中节点）逐块钉：不得出现 `--ns-orange` / `--ns-fill-orange` / `--ns-err`，
必须走 `--ns-fg-strong`；常态连线必须 `stroke-width: 1`、选中连线必须 `1.5`、选中节点必须白框；
并钉住异常那一族照旧是红（`.ns-canvas-gen-fail`、`.ns-canvas-save[data-tone="bad"]`）。
「连线层活着」那条判据里描边色的断言从 `var(--ns-accent)` 改成 `color-mix(in srgb, var(--ns-fg-strong)`。

**验收**：typecheck / test:js（M10 69 项）/ build 全绿；
产物 `dist/assets/index-DKVFE3Go.css` 里三条新样式在、连线族里 `--ns-orange` 命中 **0 处** ✓。

### 追加：选中不再铺四角角标（尺寸柄改成悬停那一角才露）
用户实测「选中时四个角显得多余」：原先 `.ns-canvas-node-on > .ns-canvas-resize { opacity: 1 }` ——
一选中就把四枚 L 形角标全铺出来，跟刚收成的白框打架，像给节点加了裁切标记。

**修法**：底形照旧 `opacity: 0`，**鼠标落到那一角才露出角标**（`.ns-canvas-resize:hover { opacity: 1 }`，带 .12s 过渡），
拉尺寸进行中四枚留住不闪（`.ns-canvas-node-resizing > .ns-canvas-resize { opacity: 1 }`，鼠标拖出那 16px 命中区角标不会消失），
角标描色从 `--ns-line-strong`（暗灰）改 `--ns-fg-strong`（与白框同族）。
**命中区 16px 与四角拉伸光标一律不动** —— 角标收掉了，命中区就是唯一的落点，收样式不能把「改尺寸」这一发收没。

**判据**（M10 70 项全通）：「选中不铺四角角标」——
钉住底形 `opacity: 0`、**不得**再出现 `.ns-canvas-node-on > .ns-canvas-resize { opacity: 1 }`、
必须有 `:hover` 露出与 `.ns-canvas-node-resizing` 留住、命中区必须 16×16、四角光标（`nwse/nesw/nwse/nwse-resize`）一枚不缺。

**验收**：typecheck / test:js（M10 70 项）/ build 全绿；
产物 `dist/assets/index-u6_-5hL0.css` 里 `:hover` 露出在、`.ns-canvas-node-resizing>` 留住规则在、
`.ns-canvas-node-on > .ns-canvas-resize{opacity:1}` 已消失、命中区 16px 在、四角光标 4 处 ✓。

### 追加：缩放只留「适应内容」一发
用户实测「缩放仅保留一自适应就行，其他去掉，基本上滚轮操作」。
工具条原先那一排是 `适应内容(target)` + `缩到 100%(minimize)` + 百分比读数 —— 缩放本来就有滚轮那一条路
（`interactions.ts` 的 `wheel` → `zoomViewportAt`，锚点缩放、指针那一格不漂、钳在 [0.05, 5]），
工具条那一枚「缩到 100%」是重复入口。

**修法**：`page.ts` 收了 `iconBtn("minimize", t("缩到 100%"), …)` 那一发，i18n 英文词条跟着删。
**留着两样**：`适应内容`（滚轮缩过头之后要有回去的一发）与百分比读数
（滚轮缩放没有别的反馈，那一格是唯一的「现在缩到多少」）。

**判据**（M10 71 项全通）：「缩放只留适应内容一发」——
钉住页面源码不得出现「缩到 100%」与 `iconBtn("minimize"`、必须有 `iconBtn("target", t("适应内容"), () => fitView())`
与 `class: "ns-canvas-zoom"`；并钉住滚轮那一发照旧在（`addEventListener("wheel", wheel)` + `zoomViewportAt(state().viewport, …)`）
—— 收入口不能把缩放本身收没。

**验收**：typecheck / test:js（M10 71 项）/ build / i18n（TOTAL 0）全绿；
产物 `dist/assets/index-32WeNaMM.js` 里「缩到 100%」已无、「适应内容」与 `ns-canvas-zoom` 在 ✓。

### 追加：画布的新建 / 改名 / 删除收进画布下拉
用户实测「跟之前一样，将画布删除和编辑放入下拉菜单」。
原先那一族是「原生 `<select>` 清单 + 工具条三枚钮（新建 / 改名 / 删除）」——
改名与删除是低频的，常年占着工具条两格；而原生 select 里也铺不出带图标、带危险档的菜单。

**修法**（`page.ts`）：画布选择整颗换成「一颗钮 + `menu()`」——
- `canvasBtn`（`.ns-canvas-pick`，右侧一枚朝下的尖角）点开 `openCanvasMenu`；
- 菜单内容 = 画布清单（当前那张打勾 `check`）+ `重命名这张画布(pencil)` + `删除这张画布(trash, danger)` + `新建一张画布(plus)`；
- 工具条收了 `iconBtn("plus"/"pencil"/"trash")` 三枚，`select` 的 import 一并撤掉；
- 清单状态从 `canvasSel.value` 搬到 `canvasList` / `canvasValue`，`paintCanvasBtn()` 负责把钮面写成当前那张的名字
  （`loadCanvasList` / `openCanvas` 两条路都要重画，改名之后同理）；
- 写侧那一族（改名 / 删除 / 新建）在菜单里加了离线闸门 `writeOnly`（`ctx.locked` 就 toast 挡下，跟「加节点」菜单同一口径）；
  看清单与切画布是读侧的，锁着照走。

**判据**（M10 72 项全通）：「画布的新建 / 改名 / 删除收进画布下拉」——
钉住页面源码不得出现 `iconBtn("pencil"` / `iconBtn("trash"` / `iconBtn("plus", t("新建一张画布")` / `select([]`；
`openCanvasMenu` 里必须有画布清单（`canvasList.map`）、改名、删除（且走 `danger: true` 红色档）、新建、
`openCanvas(p.id)`（点清单里一张要真的打开）与 `ctx.locked` 闸门；
并钉住 `canvasBtn.addEventListener("click", () => openCanvasMenu(canvasBtn))` —— 钮点不开菜单等于整族没了入口。

**验收**：typecheck / test:js（M10 72 项）/ build / i18n（TOTAL 0）全绿；
产物 `dist/assets/index-BoWqgll3.js` 里 `ns-canvas-pick` / `ns-canvas-pick-caret` / 「画布清单」在 ✓，
`dist/assets/index-BxWpQWlW.css` 里 `.ns-canvas-pick` 在 ✓；`page.ts` 里 `canvasSel` 已无残留 ✓。

### 追加：画布改名 / 删除的弹窗从来没进过文档（「重命名和删除都无效」）
用户实测「重命名和删除都无效」。**根因不在下拉**：`ui.modal()` 只把遮罩建出来
（`open()` 只是摘掉 `ns-hidden` + 挂 Esc），**挂进文档是调用方的事** ——
`assets.ts` 那两处都是 `document.body.appendChild(win.root)` 再 `win.open()`。
画布的 `renameCanvas()` / `deleteCanvas()` 只写了 `win.open()`，遮罩从来没进过文档，
所以点菜单里那两行（以及收进下拉之前工具条那两枚钮）一直是没反应的 —— 这一发早就坏了，只是收进菜单之后才被注意到。

**修法**（`page.ts`）：两发各补 `document.body.appendChild(win.root);` 在 `win.open()` 之前，与 `assets.ts` 同一口径。
新建那一发不建窗，所以一直是好的 —— 这也是「只有改名与删除无效」的分辨依据。

**判据**（M10 73 项全通）：「画布改名 / 删除的弹窗要挂进文档」——
在 `renameCanvas` 与 `deleteCanvas` 两段里各自钉住 `document.body.appendChild(win.root)` 出现在 `win.open()` 之前，
并钉住两发都是 `const win = modal(` 每次新建（`close()` 只摘 `ns-hidden`、遮罩留在文档里，复用会把上一回的窗拖出来）。

**验收**：typecheck / test:js（M10 73 项）/ build / i18n（TOTAL 0）全绿；
产物 `dist/assets/index-C8X6o7ar.js` 里 `document.body.appendChild` 在 ✓。

**已知口径**：`ui.modal()` 的 `close()` 只摘 `ns-hidden`，遮罩节点留在 `document.body`（`assets.ts` 同此）。
画布这两发每次新建一扇窗，一个会话里攒下的是几个隐藏节点，不影响行为；要彻底收干净得改 `ui.modal()` 本体（全工程共用，另案）。


### M11 追加：任务中心与设置页改成参考端那副「按钮 + 弹窗」形态

**参考端坐标（已钉进 `.clinerules/migration-source.md`，做任何移植先读那一份）**：
`F:\comfy\Comfyui-WF-2026.8.8\ComfyUI-Neo-Studio` —— 前端 `studio\web\*.js`（页与组件平铺）+
`studio\web\js\core\`（通用件）+ `studio\web\studio\`（`app-registry.js` / `studio-app.js` / `style.css` / `index.html`）。
任务中心的出处是 `studio\web\queue-panel.js` + `queue-panel.css`；设置的出处是 `studio-app.js` 的 `buildSettings`
+ `style.css` 的 `.ns-settings*`。**类名不改名、形态照参考端**——UI 改动不凭空设计。

**改了什么**
1. **顶栏「队列」= 一颗钮 + 弹出面板**（新增 `web/src/lib/queue-panel.ts`，入口在 `index.html` 的 `#ns-queue-toggle`）：
   图标钮带右上角徽标计数，面板钉在顶栏下方那一片浮层（`.ns-queue`；`#topbar` 补 `position: relative` 当定位根）；
   一行一发 = 缩略格 + 主列（类别 / 时间·时长·张数 / 进度条）+ 右列（状态 + 取消 / 看图 / 打开 / 移除）；
   按提交日分组（今天 / 昨天 / 年月日）；**展开才轮询与订阅进度流，收起全停表**；离线收掉入口（参考端 `setQueueOnline` 同口径）。
2. **设置页 = 一张卡 + 左栏 tab**（`views/settings.ts` 换形态，类名照参考端 `.ns-settings` / `-tabs` / `-tab` / `-sep` / `-content`）：
   段间那一条细线由档表新增的 `group` 派生（`settingsTabRows()`），选中档 = 半透明蓝底 + `inset 2px 0 0` 主蓝描边；
   ≤720px 时左栏 tab 移到顶部成横滚条、描边贴底缘。深链 `#/settings?tab=xxx` 口径不动。
3. 顺手补了 `--ns-muted` 的定义：全站十几处 `var(--ns-muted)` 一直没有定义，说明文字落不回该落的灰。

**判据**（`m11-ui` 27 项全通）：新增四条——「顶栏队列：一颗钮 + 弹出面板，展开才轮询、收起全停表」、
「顶栏队列不裸奔：状态与类型过中文标签，接口串不当界面文案」、「左栏 tab 的段间线由档表派生：换段才插线，线里不写字」、
「CSS：顶栏队列每一类只定义一次，浮层钉在顶栏下方」。
CSS 定义处数改吃 `baseRule()`：`@media` 里的窄窗口档是同一份规则换档，不算第二处定义。

**验收**：`npm run test:js`（m11-ui 27 项）/ `npm run typecheck` / `npm run build` / i18n 扫（MISSING 0）/ `pytest`（133 绿）全绿。


### M10 追加：画布页形态对齐参考端（条上三组 / 画布切换面板 / 加节点菜单 / 反缩放浮层）

**参考端坐标**：`studio\web\studio\pages\canvas\page.js`（`buildBar` / `addMenu` / `renderProjectPanel` / `applyViewport`）
+ `studio\web\studio\style.css` 的 `.ns-canvas-bar*` / `.ns-canvas-tool*` / `.ns-canvas-project*` / `.ns-canvas-add*` /
`.ns-canvas-grid*` / `.ns-canvas-hint` / `.ns-canvas-active-line` / `.ns-canvas-node-bar`。
**类名不改名、形态照参考端**：目标端自造的 `.ns-canvas-pick*` / `.ns-canvas-bar-label` / `.ns-canvas-empty*` /
`.ns-canvas-line-active` 这一版全部收掉，换成参考端同名同形。

**改了什么**（`views/canvas/page.ts` + `views/canvas/connections.ts` + `styles.css`）
1. **工具条 = 三组 + 图标钮**：`.ns-canvas-bar` 整条不换行、条内横向滚（滚动条藏掉）；三组
   `.ns-canvas-bar-group`（画布本身 | 加节点与撤销重做 | 视图）+ `.ns-canvas-bar-sep` 细线 + `.ns-canvas-bar-gap` 弹性空档；
   条上每一枚是 `.ns-canvas-tool`（只有图标，名字写在 title 与 aria-label），菜单开着那枚抬 `.ns-canvas-tool-on`。
   条上不再有「画布」那颗文字标签；缩放照旧只留「适应内容」一发（2026-11-27 用户实测口径不动）。
2. **画布切换 = 自绘面板**（参考端 `renderProjectPanel` 同形态）：条上是 `.ns-canvas-project-btn`（当前画布名 + 尖角，
   `aria-expanded` 跟着开合），点开是 `.ns-canvas-project-panel`（fixed，照钮的视口矩形落点，不被条的横向滚动裁掉）；
   一画布一行 `.ns-canvas-project-row`（当前那张 `-row-on`），行名切过去，改名与删除在每一行右端
   `.ns-canvas-project-row-act`（默认 `opacity:0`，hover / `focus-within` 才亮，触屏档常显），末行 `.ns-canvas-project-new`。
   改名与删除改成**按行落**（`renameCanvas(id)` / `deleteCanvas(id)`：删别的画布这一张不动，删的正是这一张才换回空画布）；
   写侧那一族照旧走离线闸门 `writeGate`，弹窗（改名 / 删除确认）挂进文档的口径不动。
3. **「加节点」菜单 = 参考端那一层**：`.ns-canvas-add-menu`（fixed，`-open` 才 display:flex）+ 三大类标题行
   `.ns-canvas-add-group`（不可按，档与档之间一条线）+ 行 `.ns-canvas-add-item`（图标 + `.ns-canvas-add-label` 名字，
   钮就是条上那枚 `.ns-canvas-tool`）；落点两条——条上那枚钮开的钉在钮下方，双击画布空白开的钉在指针上（按视口收边）；
   收菜单三条：选完行、点外面、Esc（挂 document 捕获相）。原先走 `ui.menu()` 的「类别 · 名字」拼串形态收掉。
4. **背景三挡走类名**：`.ns-canvas-grid` / `-grid-fine` / `-grid-lines` / `-grid-lines-fine` / `-grid-blank`
   （`applyViewport` 整份重落 className），`stage.dataset.bg` 那一套机制收掉；空画布提示换成参考端那一句
   `.ns-canvas-hint`（「把图拖进来，或加一个提示词节点」，不吃命中）。
5. **反缩放浮层**：`applyViewport` 往世界层落 `--ns-canvas-inv = 1/zoom`，节点附加操作栏 `.ns-canvas-node-bar`
   与类型徽标 `.ns-canvas-node-tag` 吃 `scale(var(--ns-canvas-inv, 1))` —— 栏钉在节点上沿外 6px（`bottom: calc(100% + 6px)`、
   `transform-origin: 100% 100%`），缩到很小也按得中、不盖卡面内容。
6. 拉线中那条虚线改名 `.ns-canvas-active-line`（`connections.ts` + 样式同步）；离页时把两个弹层一起收掉
   （`closeProjectPanel()` / `closeAddMenu()`，document 上的捕获相监听跟着摘）。

**判据**（M10 91 项全通，`m10-canvas.test.mjs`）：
- 「画布空白处双击 = 就地弹加节点菜单」改钉新形态：`at.screen?.x ?? btnRect.left`（钉在指针上）、`addMenuSpot = at.world`（落点交出来）、
  `.ns-canvas-add-menu` fixed、`-open` 展开、`-add-group:not(:first-child)` 那条线、`addOutside` / `addEscape` 两条收菜单；
  `ui.menu()` 的「点锚点」契约照钉（背景三挡那一发用的就是它）。
- 「画布的新建 / 改名 / 删除收进画布切换面板」：钉 `renderProjectPanel` 里 `canvasList.map`、`-row-on`、
  `ns-canvas-project-row-name` + `openCanvas(p.id)`、`rowAct(t("重命名画布"), "pencil")` / `rowAct(t("删除画布"), "trash")`、
  `ns-canvas-project-new`、`writeGate` 闸门、`projectBtn.addEventListener("click")` 与 `aria-expanded`；
  样式钉面板 fixed、`-panel-open` 展开、`-row-act` 默认收着 + hover/`focus-within` 亮 + `@media (hover: none)` 常显。
- 新增「画布页形态与参考端同名同形」：条上三组与 `.ns-canvas-tool` 齐名、不得残留 `.ns-canvas-bar-label` / `.ns-canvas-pick*` /
  `.ns-canvas-empty*`；`--ns-canvas-inv` 落点 + 栏与徽标的反缩放 + 栏在节点上沿外头；`.ns-canvas-hint` 不吃命中。
- 「背景三挡」判据从 `[data-bg="…"] .ns-canvas-grid` 换成逐名钉 `.ns-canvas-grid` / `-lines` / `-lines-fine` / `-blank`，
  并钉住样式里不得再出现 `data-bg`；拉线中那条改吃 `.ns-canvas-active-line`。

**验收**：`npm run typecheck`（0 错）/ `npm run build`（101 modules）/ `npm run test:js`（M10 91 项 + m11-ui 27 项等全绿）/
i18n 覆盖扫（漏包 0、字典缺项 0，`m9d-i18n` 在链里）/ `pytest`（194 绿）。
产物 `dist\assets\index-DpPWpd5v.js` 与 `dist\assets\index-C3exchRX.css` 里 `ns-canvas-project-panel` /
`ns-canvas-project-row-act` / `ns-canvas-add-menu` / `ns-canvas-tool-on` / `ns-canvas-hint` / `ns-canvas-active-line` /
`ns-canvas-grid-lines` / `--ns-canvas-inv` 都在 ✓；`ns-canvas-pick` / `ns-canvas-empty` / `ns-canvas-bar-label` 已无残留 ✓。

**顺手修的一发**：条上那枚「加节点」不给屏幕点（`openAddMenu({ world: centerWorld(), anchor: addBtn })`）——
给了 `{x:0,y:0}` 就等于钉在指针上，菜单会甩到视口左上角；双击画布空白那一发才带指针坐标。
判据「画布空白处双击 = 就地弹加节点菜单」把这一条钉住了。
新增 i18n 词条：「把图拖进来，或加一个提示词节点」「新建画布」「重命名画布」「删除画布」「撤销」「重做」；
收掉不再被引用的「这张画布还是空的」「双击空白加节点 · 拖素材进来 · 滚轮缩放」「新建一张画布」「重命名这张画布」「画布清单」「撤销（Ctrl+Z）」「重做（Ctrl+Shift+Z）」。

**已知口径**：参考端节点上那排胶囊菜单住在页面级浮层 `.ns-canvas-gen-menus`（世界层带 scale、节点裁剪自己的内容）；
目标端的生成卡胶囊菜单走 `ui.menu()` 的 fixed 弹层，天然不被节点裁剪与缩放带走，所以不搬那一层浮层——形态一致、实现同效。

## 2026-11-27 · M11 续：搬参考端 15 条增强技能当预设（frontmatter + 分类分组）

**搬了什么**：参考端 `studio/skills/presets/` 里**纯 LLM 的增强技能 15 条**，逐字节搬 `skill.md` 本体：
图像提示词增强 10 条（`general_enhance / realistic_photo / fashion_photo / pure_desire_aesthetics /
chinese_classical / chinese_ancient_fantasy / chinese_ancient_movie / chinese_wuxia / my_variants / Krea2_subject`）
+ 视频提示词增强 5 条（`text_to_video / image_to_video / minimax_h3_base / minimax_h3_full_ref / minimax_h3_image_ref`）。
**不搬的 27 条**（`image_gen×12 / video_gen×11 / task×3 / audio_gen×1`）：那批靠 `workflow.json` + `models.json` 的
模板执行层跑（ComfyUI 图），目标端零 ComfyUI，搬来只是一条点了跑不出东西的技能。

**预设池落点改了**：`data/` 整目录进 `.gitignore`，预设技能落 `data/skills/presets/` 等于不随包走、换机器就没了。
新增 `paths.packaged_skills_dir()` / `packaged_skills_presets_dir()`（dev = 仓库根 `skills/presets/`，
打包 = exe 同级 `skills/`，可用 `NEO_STUDIO_PACKAGED_SKILLS` 指走）—— presets 读包内根、custom 读数据根，
与参考端 `studio/skills/` 同一形态。**M13 打包脚本要把 `skills/` 一起拷进安装目录。**

**frontmatter 解析（`skills.py: split_frontmatter`）**：参考端用 PyYAML 的事件流定位闭合分隔符，目标端不引 YAML 依赖
（`pyproject.toml` 只有 aiohttp），自带一份只吃「标量 + 流式列表 + 块列表 + 一层嵌套」这一子集的解析器。
三条坑：① 块列表与键**同缩进**（预设每条的 `tags:` 下一行就是顶格的 `- 增强`），只认「更深」会把 tags 读成空；
② `my_variants` 的 `separator` 是一段多行引号串、**值里就含一行 `---`**，按字面扫闭合符会把正文切在一坨 YAML 上
（`_scan_fence` 跳过「引号没关上」的行）；③ 正文永远按原始 Markdown 返回，绝不按 YAML 解析。
`system_prompt` 交回的是**剥掉 frontmatter 的正文**——整篇喂进系统位就是把一坨 YAML 当提示词发给模型；
编辑面板与 `chars` 计数吃的是同一份正文。

**分类表（键名逐字照参考端 `skill-core.js: CATEGORY_LABELS`）**：`image_enhance / video_enhance / vision /
image_gen / custom / video_gen / task` + 参考端 presets 里真在用、参考端 UI 却没给标签的 `audio_gen`。
落点：自定义池用户挑的 > frontmatter 写的 > 池的缺省（预设池没写落 `image_enhance`，参考端 `skill.py:959` 同口径；
自定义池没挑落 `custom`）。`image_gen / video_gen / audio_gen` 三类**隐藏**（不进技能下拉、不进编辑面板下拉）——
本引擎没有模板执行层；`task` 在参考端是隐藏的（藏的是 ComfyUI 内部任务），目标端露（随包带的就是增强与翻译类）。
`max_tokens` 只作展示，不改 LLM 请求（请求侧上限仍在 `llm.py`，8192）。

**界面**：技能页按分类分组（`.ns-sk-groups` / `.ns-sk-group` / `.ns-sk-group-title`，一档一段、空档不出标题），
筛子加一排分类档（只铺当前筛得出来的那些，选中的档被筛空自动落回「全部」），卡上加分类徽标（`.ns-sk-cat`）
与 frontmatter 元数据行（`.ns-sk-meta`：tags / 输入契约 / 声明的 tokens），编辑面板加分类下拉（预设技能那一格锁住）。
分类标签写成 `label: () => t("…")`：模块级 `t()` 在 import 那一刻就把语言钉死（`initLang()` 晚于 import），
英文档下会留下一排中文——调用时才翻译。`ui.select()` 支持 `disabled` 项，技能下拉的分组标题用它。

**判据**：`tests/test_skills.py` 13 条全通（新增 frontmatter 拆分与标题回落、无闭合分隔符与嵌套块、
分类落点三条、预设 15 条逐位钉死）；`m11-skills.test.mjs` 25 条全绿（新增分类键名与后端逐字一致、
标签全在英文字典、分组顺序、筛子交集、下拉隐藏档、页面契约）；`m11-llm.test.mjs` 技能下拉两条改钉分组形态。
**验收**：`npm run typecheck`（0 错）/ `npm --prefix web run test:js`（全链绿，含 i18n 覆盖扫 漏包 0 缺项 0）/
`npm --prefix web run build`（101 modules）/ `pytest app/tests tests -q`（209 绿）/
`ruff check` 改动文件无新增项（`skills.py:503 BLE001` 与 `test_skills.py:6 I001` 是既有项）。
冒烟（临时脚本，跑完删）：`GET /studio/skills` 交回 15 条预设、`categories` 与后端同表、
分组 `image_enhance 10 / video_enhance 5`、`system_prompt` 不含 `cn_name:` / `category:` / `multi_result:`。

## 2026-11-27 · M13 3D 姿势（姿势包原样进目标端：iframe + 一条工具条 + 桥契约）

**形态照参考端**：`studio/web/pose/pose.js` 那套姿势包**一个字不改**搬进 `pose/dist`（Vite 产物 + 两具 CC0 素体），
目标端只当宿主——SPA 出一张 iframe 加一条浮在画布上的工具条（`.ns-pose-dock`），弹层点开才有（保存 / 导出 / 画布状态）。
闸门取「最小宿主」那一档：`caps.hostUi=false` 就是**页面自己的控件全套留着**，宿主不复制第二套面板（参考端
`pose.js` 的宿主面板 `hostUi=true` 那一档目标端不实现）。姿势页在注册表里是 ready 卡、**不进顶栏页签**（首页卡片进）。

**桥契约是三处共用的钉子**（`lib/pose-bridge.ts` ↔ `app/neostudio/pose.py` ↔ 姿势包）：7 条消息名逐字同名
（页面→宿主 `pose:ready` / `pose:state`；宿主→页面 `pose:theme` / `pose:call` / `pose:export-image` /
`pose:save-scene` / `pose:open-scene`）；入站三道闸（`source` 必须是本页那张 iframe、`origin` 同源、
桥外的 postMessage 一律不收）；请求类消息带 `MessageChannel` 的**回复端口**，回复只落在这条端口上
（`event.source` 不算数），15s 超时——一次点击不许把面板锁死。

**两级落点**（`paths.pose_dist_dirs()`）：数据根 `data/pose/dist` 优先（`tools/sync_pose_dist.ps1` 灌的全量产物，
含 Mixamo / SMPL 派生素体），落不到才吃随包副本（仓库根 `pose/dist`，`NEO_STUDIO_PACKAGED_POSE` 可指走）。
**打包只带随包副本**——全量产物里那些派生素体的授权条款不在我们手里；随包那份是授权干净的最小副本
（Apache-2.0 SPA + 两具 CC0 素体，带 `LICENSE` / `THIRD-PARTY.md` / `MANIFEST.json` 校验清单）。
能力位 `caps.features.pose_3d` 就是「这两级都有没有」的纯本地探测，缺包时姿势页自己出安装指引。

**随包副本是「开箱能跑」那一级，不许拆**：装出去的机器没有 `data/pose/dist`（那一级要使用者自备完整包再跑
`tools/sync_pose_dist.ps1`），拆掉副本等于让应用开箱不可用。副本必须**可复现**——生成器就是
`tools/build_pose_package.ps1`（`MANIFEST.json` 的 `generator` 字段点的就是它；`-Check` 只比对、`-Build` 连构建一起跑）。
2026-11-27 翻过一次车：副本比姿势仓库产物旧一天、缺宿主模式那段注入，装出去直接露出姿势包自己的演示工具条
（左列那条工具栏不是宿主的面板）。判据钉在 `tests/test_pose.py`（清单逐文件 sha256 对得上、入口页带
`data-host-ui` 闸口、引用的产物在包里）与 `m13-pose.test.mjs`（生成器在仓库、副本入口页带闸口）。

**静态伺服的四颗坑**（`pose.static_routes`，注册在 SPA 兜底**之前**——落在兜底里 `/pose-dist/*` 会拿到前端 SPA）：
① 越界读在入口挡（`..` / 编码斜杠 / 绝对路径 → `403 path_forbidden`，不给 500 也不落到姿势包之外）；
② MIME 要显式给（`.wasm` → `application/wasm`，`.glb` → `model/gltf-binary`，默认表里这两项在部分平台落 `application/octet-stream`，
WebAssembly 与 GLTF 加载器直接罢工）；③ 缓存分两档（带哈希的产物 `max-age=31536000, immutable`，入口页 `no-cache` 每次问一次）；
④ 入口页**注入宿主样式**（`neo-pose-host-css` 那一块）——姿势包不认识宿主的主题色，宿主 CSS 注进去浅色/深色才跟得上。

**落盘名闸前后端同一口径**（`SCENE_NAME_RE` ↔ `sceneNameOk()`）：Windows 禁字符 `< > : " / \ | ? *` 与控制字符、
**点号收尾**（Windows 会静默吃掉）、64 字封顶。导出标签**取路径最后一段**（`deep/path/sword` → `sword`）——
标签不许把落点带出 `gallery/Pose/`；认不出才落默认名 `pose`。
**踩过的坑**：JS 侧最初把单字母当保留名挡了（`b` → `pose`），后端不吃这一套——两级口径必须逐字对齐，
测试里那条断言是错的，改测试而不是改闸门。

**导出与交接**：导出落 `gallery/Pose/`（素材页直接浏览得到），交回 `id = gallery/Pose/<文件>`；
图组**先验完再写**（半批落盘不算成功），一次 12 张 / 48 MB 封顶，**落盘顺序就是请求顺序**（前端按同下标取控制图）。
控制图挑档优先级钉死 `skeleton > depth > normal > lineart > silhouette`，**只有带光影的那一批没有控制图**
（「送进编辑页」在那一批灰着，title 说清为什么）。送进编辑页走一次性交接（`lib/pose-handoff.ts`：取一次就没了、
TTL 过期不取），编辑页认到就切姿势模式、控制图进 refs 第 2 位。

**i18n 闸的一条硬口径**（`m9d-i18n.test.mjs`）：它认的是「中文字面量紧挨着 `t(`」——把 `t()` 藏在
`btn(label)` / `field(placeholder)` 这类构造器**里面**算漏包（姿势页一次被抓 16 处）。
口径与 `views/skills.ts` 一致：**调用处写 `t("…")`**，构造器只吃翻好的字。

**「首页卡点下去崩在 `undefined.render`」是路由表的坑，记死**：`main.ts` 有两张表——`PAGES` 是**顶栏页签**表
（按 `app.tab` 筛），`ROUTES` 是**路由**表（按 `app.ready` 筛）。注册表里「有 `section` 无 `tab`」的页
（3D 姿势就是：首页一张直连卡、顶栏没有它那一格）出卡不出页签——拿 `PAGES` 查页必查成 `undefined`，
那一发就是 `TypeError: Cannot read properties of undefined (reading 'render')`；首页卡点下去与队列面板
「到该页」两条路都不经过页签，谁都救不了它。**加一页只出卡不出页签时，查页只走 `ROUTES`**；
查不到页要落可见提示（`page_not_found` + 「这一页还没有实现：{0}」），不许留 `!` 硬断言把 TypeError 甩给用户。
`m13-pose.test.mjs` 把这条钉进判据（禁 `PAGES.find(` 查页、禁 `RENDERERS[...]!.` 硬断言、缺页要有可见提示）。

**判据**：`tests/test_pose.py` 12 条（状态两级落点与缺包指引、能力位跟包走、入口页注入样式与缓存、
越界 403、缺包 503、存档原子写与坏名 400、图组先验后写与顺序、非图字节 413、读侧不依赖引擎）；
`m13-pose.test.mjs`（桥名单与后端逐字同名、入站三道闸、控制图挑档、落盘名闸同口径、回复端口与超时、
交接取一次/过期、注册表与样式接线、随包 `pose/dist` 不被 `.gitignore` 吃掉）；
`m8-home.test.mjs` 首页版式三条断言补上新 `pose` 卡位。
**验收**：`npm --prefix web run test:js` 全绿（含 i18n 覆盖扫 漏包 0 缺项 0）/ `npm run typecheck` 0 错 /
`pytest app/tests tests -q` 221 绿 / `ruff check` 改动文件无新增项（`pose.py` 三条 `BLE001` 与全站 aiohttp 处理器同规）。
打包：`packaging/build.ps1` 随包带 `pose/dist` 与 `skills/`（便携目录实测 13 + 15 个文件进包）。
冒烟（`tmp/pose_smoke.py`，真包 + 真数据根跑真 HTTP）13/13：状态报 `source=package`、入口页注入样式 + `no-cache`、
产物 JS 长缓存、`.glb` 落 `model/gltf-binary`、存读姿势往返一致、坏名 400、图组两张按序落盘、
截图交回 `gallery/Pose/smoke_shot.png`、非图字节 413、越界 `[404, 403, 404]`。

## 2026-11-27 · M13 续：姿势页版面（「UI 乱七八糟」）与自动恢复

**版面坏到「乱七八糟」是四条叠在一起的**，逐条钉死：

1. **整段 `.ns-pose*` 样式被粘进了队列页那条 `@media (max-width: 720px)` 里**（`styles.css` 里队列的媒体块
   3843 行开、文件末尾那颗多出来的 `}` 关）——桌面宽度下姿势页**一条样式都不生效**：画布没有尺寸规则
   （iframe 落回浏览器默认的矮块）、工具条与弹层裸奔，姿势包那一堆 `position:fixed` 面板
   （左工具栏 252px / 右上 `#rigPanel` 300px / `#timelinePanel top:470px` / 底部提示）全挤在矮块里互叠。
   抓它的是 `m10-canvas.test.mjs` 那条 CSS 结构闸（媒体块开了要关、花括号配平）——**搬样式进 `styles.css`
   必须落在顶层**，`m13-pose.test.mjs` 现在按「`.ns-pose` 那一族的括号深度 = 0」钉住这一条。
2. **`.ns-pose { height: 100% }` 照参考端搬过来是空的**：参考端的页面容器有确定高度，目标端 `#app` 没有，
   百分比落空、`.ns-pose-stage` 的 `flex:1` 跟着塌。画布页 `.ns-canvas-page` 早踩过同一发并写进注释，
   姿势页漏了。补 `#app:has(.ns-pose) { padding:0; max-width:none }` + `height: calc(100vh - 44px)`，
   手机端吃 `100dvh`（与生成页 / 素材库页 / 画布页同一手法）。
3. **最小宿主（`caps.hostUi=false`）下姿势包自己的 demo 控件全在场**，右上正是它的 `#rigPanel`
   （`top:16 right:16` 宽 300px）——宿主工具条照参考端钉右上就是压在它身上。挪到**右下角**
   （画布上唯一空着的一角：左上工具栏、左下模式条、底部居中提示都被它占了），弹层跟着从工具条**往上开**。
4. **姿势包是纯中文界面**，宿主工具条挂文字就是中英混排一排 → 改**纯图标钮**（`setIcon` + `title` + `aria-label`，
   画布页 `.ns-canvas-tool` 同一口径）。

**「要人工重启后端 / 人工点重新检查」也收掉了**：缺包与后端未就绪每 4 秒自动重查状态（`POSE_STATUS_POLL_MS`，
画布挂上停表、离页停表）；画布挂上后 15 秒没有 `pose:ready` 自动重载画布一次，再没接上才落可见提示 +
手动重载；渲染加 `renderSeq` 序号闸，轮询排出的旧回复不许把画布盖回提示卡。

**真机验证（headless Edge，跑完删产物）**：1440×900 截图 = 画布吃满整页、左侧工具栏一列、右上
`rigData` 折叠条不叠字、宿主三条图标钮在右下角；420×760 截图 = 手机端版面；`--dump-dom` = iframe 挂上
`/pose-dist/index.html`、dock 三条钮 `disabled` 计数 **0**（`pose:ready` 已握手、控件解锁）。
**已知限制**：手机端姿势包自己的工具栏是 252px 固定宽，最小宿主不改它内部版面。

**判据新增**（`m13-pose.test.mjs` 第 8 节）：满幅规则在位、`.ns-pose` 一族不得嵌进 `@media`、
`.ns-pose` 不得再写 `height:100%`、dock 钉右下（`bottom` 不是 `top`）、弹层朝上开、纯图标 + `aria-label`、
自动重查与看门狗与离页停表、`styles.css` 花括号配平。
**验收**：`npm --prefix web run test:js` 全绿（含 `m10-canvas` 结构闸与 i18n 覆盖扫）/ `typecheck` 0 错 /
`build` 104 modules / `pytest app/tests tests -q` 221 绿 / `ruff` 改动文件无新增项。


## 2026-11-28 · 编辑页机位：从 chip 浮层回到参考端那块行块

**「机位是个弹窗」是形态错了**：`createAngleOrb` 早就把整块造好了（线框球 + 四方位键 + 转角 / 俯仰 / 镜头三条档位滑杆），
目标端却把它塞进 `chipPanel({ label: "机位" })`——点 chip 才从输入卡上方浮出，收起什么都看不见，chip 行还多占一格。
参考端（`image-edit-panel.js:679-696`）机位不在 chip 行：模式行块 `outpaintRow / localRow / removeRow / poseRow / angleBox`
一排排在状态行与输入卡之上，只在对应那一档出现；chip 行只有 技能 / 模式 / 出图尺寸 / 生成。

- `views/edit.ts`：删 `angleChip`，改 `angleBox = el("div", { class: "neo-gallery-edit-angle" }, [angle.el])` 插在 `page.head`
  之前（参考端 rows → statusBox → composer 同序）；`setMode` 里 `angleBox.hidden = mode !== "angle"`，并照参考端
  `:1037-1040` 在机位档把提示词行收起——句子由球当前档位现写（`ANGLE_TEMPLATE` 三括号模板与 `autoPromptFor` 链不动）。
- `styles.css`：新增 `.neo-gallery-edit-angle` 行块（`flex-wrap` + 深底细边 8px 圆角，色值只吃 `--ns-*` token）与
  `[hidden]` 收口；`.neo-angle` 从「弹窗网格 + `min-width:400px`」改成行内两栏（球 `flex:none` + 滑杆列 `flex:1 1 170px`）；
  行内读数照参考端 `angle/angle-orb.css:106-108` 收起（三条滑杆的档位标签已经写了「正面0° · 平视 · 中景」）；
  `.ns-gen-input[hidden]` 补收口；手机端 ≤720px 单列居中、滑杆列吃满行宽。
- **类名不改名**：行块吃参考端 `.neo-gallery-edit-angle`，球与滑杆仍是 `.neo-angle*`。
- `docs/migration-plan.md`：M9a 那张表里「四枚 chip」改口为「家族 / 模式 / 参数三枚 chip + 机位行块」，并记下这次形态校正。

**判据新增**（`m11-ui.test.mjs` 末节两条）：`views/edit.ts` 里不得再出现 `angleChip` 与 `chipPanel({ label: t("机位") })`；
行块类名、`angle.el` 落点、`insertBefore(angleBox, page.head)`、随模式显隐、机位档收起提示词行逐条点名；
CSS 侧 `.neo-gallery-edit-angle` 与 `.neo-angle` 基础规则各只 1 处，`[hidden]` 与读数收起两条在位，球的 `.neo-angle`
不得再写 `min-width: 400px`（`min-width: 400px` 在 1874 行另有其人，闸只钉 `.neo-angle` 那一条，不误伤）。
**验收**：`npm --prefix web run test:js` 全绿（`m11-ui` 33 条 + i18n 覆盖扫）/ `typecheck` 0 错 / `build` 111 modules。
**下一步（M14 已排好的版式）**：扩图拖框行 / 涂抹删除行照同一条线插进这块行块区，不再自创形态。


## 2026-11-28 · M14 编辑页四发：扩图拖框 / 涂抹删除 / 换头 / 换身（LoRA 探测 + 注入）

**「换脸」不发**：源端 `qwen_image_21_face_swap` 技能 config 的 `loras` 吃的就是「换头」那颗 LoRA
（`data/skills/presets/qwen_image_21_face_swap/config.json`，prompt 写的是换头），盘上没有独立的换脸 LoRA。
照源端只列三颗（扩图 / 换头 / 换身），不自创第四发 —— 模式表因此是 9 发，不是 10 发。

**后端只加一张表**（`app/neostudio/caps.py`，`CAPS_VERSION` 1 → 2）：源端把 LoRA 钉在技能 config 里，目标端没有
技能层 —— LoRA 路径与强度由 `LORA_PRESETS` 给（逐字照源端三张 preset 的 `loras`，强度都是 1.0），
`probe_loras()` 只读 `<模型根>/loras/` 的磁盘，`caps.loras` 逐颗给 `{id, mode, label, path, abs_path, strength,
available}`，`features.outpaint` 跟着扩图那颗在不在盘上翻。`abs_path` **只在文件真在盘上时给**（引擎吃绝对路径，
给一条不存在的路径就是吃一次显式拒）。缺文件在 notes 里点名缺哪几颗、该放进哪；引擎未就绪那条分支同样带 `loras`。
探测纯本地，与引擎就绪无关 —— LoRA 齐了缺引擎时，设置页要说得清缺的是哪一头。

**扩图这条腿整个在前端**（`web/src/lib/outpaint-canvas.ts`）：源图按 contain 落在灰底画布中央，八向把手拖框 →
导出灰底整图 → `POST /engine/uploads` → 进 `refs[0]`；目标尺寸 = 整图按同一目标 MP 缩放 + 32 对齐
（`scaleToMp`/`round32` 与内核同算法，同局部重绘那条腿）。钉死三条：**框必须盖住源图**（往里拖到源图边缘就停）、
**只外扩不外移**（`resizeBox` 只长宽高、`boxAfterPan` 只外扩，`draw()` 永远居中画源图）、**单边不超过显示尺寸 4 倍**
（源端 `image-edit-panel.js:1144-1145`）。灰底取 `128`：源端 prompt 写的是「solid gray areas」。
**跑出来的真问题**：`ratioLockBox` 原先把锚定边放在把手那侧 —— 比例锁一开，拖完框就不盖源图了；改成锚**对侧边**
（拖右把手时左缘钉住），并补一条「跑完全部把手与全部平移后框必须仍盖住源图」的穷举判据。

**删除不依赖 SAM3**：涂抹遮罩当第二张参考图进 `refs[1]`（源端 `image-edit-panel.js:291` 同一位），行块里给一颗
「清空涂抹」；`features.sam3` 照旧 False，notes 口径改口为「删除模式不铺点选分割，要删的自己涂抹出来」。

**版式接上一条的校正**：`outpaintRow / removeRow / loraRow` 三块与 `angleBox` 同区同序插在 `page.head` 之前，
只在对应那一档出现，不嵌进 chip 浮层；扩图行 = 比例 chip 钮（`chipPanel`，与机位/参数同一族）+ 画布 + 尺寸读数 + 状态行。
CSS 新块 `.neo-gallery-edit-outpaint*` 与 `.neo-gallery-edit-angle` 同族命名，**不嵌进 `@media`**（M13 姿势页踩过的坑）。

- **判据新增**：`web/tests/js/m14-edit.test.mjs` 21 条（拖框几何 + LoRA 注入与闸门 + payload 逐字段 + 页面形态闸 +
  CSS 闸 + 后端契约）；`m9-edit.test.mjs` 改口径为 30 条（9 发 + `lora` 家族闸门 + `caps.loras` 注入 + 四发触发词逐字）；
  `tests/test_caps_loras.py` 8 条（预设路径逐字 / 缺根全 False 且不给 abs_path / 逐颗探测 / `features.outpaint`
  只跟扩图那颗翻 / notes 点名 / 引擎离线也报 loras）。判据抓到一处真问题：把手命中尺寸 22px 低于 CSS 的 26px（已对齐）。
- **跑测口径修一处**：`tests/test_studio_api.py` 的 `_data()` 把模型根一并钉进 tmp —— LoRA 探测读磁盘，
  跟着开发机真实模型根（`F:\models`，本机三颗都在）走，同一发判据在有的机器 True、有的机器 False。
- **验收**：`npm --prefix web run test:js` 全绿（15 个判据文件）/ `typecheck` 0 错 / `build` 112 modules /
  `python -m pytest tests app/tests -q` 232 绿 / `ruff` 改动文件无新增项。
- **引擎侧那一头已到位（本轮核对，别再记成未做）**：`qwen21` 的 `capabilities.lora = True`
  （`neo-engine-lab/src/neolab/engine/families/qwen21.py:211`；提交 `9e14033`「Qwen-Image 2.1 LoRA 注入 +
  出图模式校验 + 扩图备图」+ `b1c6920`「drop engine-side edit-mode awareness」—— 请求契约里**没有 mode 字段**，
  模式 = LoRA 集合 + 参考顺序 + 提示词模板 +（可选）备图，由调用方组合）。引擎判据 `tests/test_lora_q21.py` +
  `tests/test_engine_families.py` 本机 **31 条全过**（含读真 LoRA 文件的键表覆盖）。扩图备图口径与引擎
  `engine/image_prep.py` 逐字对齐：`OUTPAINT_FILL=128`（源端 0.5 中灰）/ `PIXEL_STEPS=32` / 总像素 `MP×1024²`，
  前端 `OUTPAINT_REF_MP=1.0` → 补边 → `targetMp` 两次缩放同一条链（备图在调用方做，引擎只吃成品图）。
  本机探针（真 manifest 过 `caps.build`）：`qwen21.caps.lora=true`、`features.outpaint=true`、三颗 LoRA 全
  `available=true` 带 `abs_path`，notes 里没有「出图家族未验收 LoRA」那一条 —— 三发的控件出得来。
- **真 GPU 冒烟（2026-11-28 手动 `--gpu`，RTX 5090 D v2 24G）**：**判据 34 真跑通过** —— 灰底整图进 `refs[0]` +
  `qwen-image-2.1-outpaint-v2.safetensors`（strength 1.0）进请求体，`qwen21` / 512×512 / 8 步出图，
  产物 `data/output/engine_qwen21_512x512_7.png`（sidecar 的 `request.lora` 就是那颗 LoRA）。
  判据 35（第二张参考进 `refs[1]` + 换头 LoRA）在 `condition` 阶段 **CUDA out of memory**：两张参考按
  `ref_resolution=1024` 进 Qwen3-VL TE，24G 卡装下 `qwen21`（峰值预算 20000MiB）后没有余量；判据 11 是 OOM 后
  的连带（CUDA 上下文是粘的，连 `/engine/health` 都 500，那一发在 `queued` 阶段 0.2 秒就失败）。
  冒烟跟着补三条：LoRA 腿自己挑家族（本机 `qwen21`，不跟着判据 1-4 的 `krea2`）/ 换家族前
  `POST /engine/session/unload` / CUDA OOM 记 SKIP 不记 FAIL 并照抄引擎原话 + 探到上下文污染就写明
  「重启服务再跑」。降档跑法 `NEO_SMOKE_REF_RES=640 python scripts/smoke_m9.py --gpu`。
- **口径修正（同日，界面「扩图还是选不了」）**：闸门原先按**当前选中的家族**判 LoRA 三发，而编辑页家族默认落
  `fams[0]` = 本机 `krea2`（有 `edit_multi_ref`、**没有 `lora`**）→ 扩图 / 换头 / 换身整片不出控件，页面写着
  「本机内核未验收 LoRA 注入能力（capability_unsupported）」，引擎侧 `qwen21.caps.lora=true` 明明验收了（判据 34 真跑通）。
  参考端每一发编辑**固定那一张技能**（`gen-utils.js:21-28` 的 `EDIT_MODE_SKILLS`，技能 `config.json` 钉 `model` + `loras`；
  切模式时 `image-edit-panel.js:1107-1109` 把技能选中并重放它的模型配置；编辑面板开局把技能钉在 `qwen_image_21`，`:150`）
  —— 用户从不自己挑模型。目标端没有技能层，**钉的东西落在家族上**：`edit-modes.ts` 加 `loraFamilyFor(caps)` 与
  `familyForMode(caps, mode, current)`（LoRA 三发钉死「验收 lora + 吃多图编辑」那一家，本机 `qwen21`），闸门 / 自述 /
  `loraForMode` / `buildEditPayload` 全按钉死那一家判，请求体 `family` 跟着钉，**钉到别家时面板那几格权重与 LoRA
  一格不发**（发了就是内核按权重签名显式拒）；`composer.ts` 模型面板加 `setFamily()`（参考端 `skillSel.value = …;
  skillChip.sync()` 等价物）；`views/edit.ts` 出厂档 = `loraFamilyFor(caps)` 优先，切进 LoRA 那一档把面板切过去并 toast
  报名字、离开那一档切回进档前挑的那一族。判据 `m14-edit` 21 → **23 条**、`m9-edit` 30 → **31 条**（fixture 改成本机现状
  `qwen21.lora=true`、`noLoraCaps()` 单独测 capability_unsupported 自述、当前家族 `krea2` 时扩图出控件且 payload 落
  `qwen21`）。真能力表现跑（`/studio/info` 的 caps 过 `editModesFor`）：`loraFamilyFor=qwen21`、九发全出控件、扩图请求体
  `family=qwen21` + `lora=[扩图那颗]` + `models={}` + 1568×992。
- **已知限制**：换头 / 换身这条腿在 **24G 卡 + `ref_resolution=1024` 下显存不够**（引擎侧与 LoRA 文件两头都齐，
  扩图那条腿已真跑通）；扩图初始框 = 源图（源端 `outpaintBoxFromImage` 按目标比例预扩一圈，本轮不自创预扩规则，
  用户拖多大出多大）。
- **下一步**：起真引擎跑 `scripts/smoke_m9.py` 判据 34-35 拿扩图 / 换头真出图；SAM3 分割服务（点选分割）单独迁。

## 2026-11-28 · M16 续：ComfyUI repack 前缀与 nvfp4 直挂（码制事实的出处是 header，不是文件名）

**真问题**：`F:\models\diffusion_models\Krea2\` 那 26 发去噪器只有 9 发被引擎签名认出来，17 发是 ComfyUI repack
（键名带 `model.diffusion_model.` 前缀，nvfp4 那批发还带打包形状）；同时文件名在撒谎 —— 写着 `fp8` 的 header 里
根本没有量化码，写着 `int8conv` 的实为 `fp8_scaled`。家族卡与「引擎已验收」徽标跟着少一截，用户挑的码制档与文件
实际码制对不上。

**前缀归一只在全键同前缀时生效**（`registry.weight_keys` / `krea2_header_shapes` / `iter_entries(strip_prefix=True)`
同一条规则）：混着前缀的文件不动它（剥一半比不剥更糟）。签名、cfg 反解、装载三条路都吃归一后的键，装载侧产出的键
与骨架裸键 1:1（`stats.prefix` 记下剥掉的那串）。

**nvfp4 的打包形状还原成逻辑形状**（`header.logical_weight_shape`：`[rows, cols/2]` 的 U8 → `[rows, cols]`）：cfg 反解
与裸键文件逐字相同，骨架按逻辑形状建。认 nvfp4 要**打包 U8 + `.weight_scale_2` 同时在场**（只有 `.weight_scale` 的
是 fp8/int8 系，认成 nvfp4 等于拿 fp4 核去解别人的码）。`.weight_scale_2` 在桥里是量化侧车，不算权重键、不进
missing/unexpected。

**码制形态从 header 判**（`registry.quant_form_of` → `plain` / `int8_convrot` / `int8_tensorwise` / `fp8_scaled` /
`fp8` / `nvfp4`）：家族装载侧按请求档直挂，`registry.check_role_quant` 按 header 形态执法，不吻合显式
`quant_file_mismatch`（details 带 `header_form`）。文件名标记只在 header 判不出形态时兜底，不参与家族判定、不参与计数。

**nvfp4 直挂是 Blackwell 档**：`quant=nvfp4` 且 `nvfp4_supported()`（`TensorCoreNVFP4Layout.MIN_SM_VERSION=(10,0)`）
为假时显式 `quant_unsupported`，**不静默反量化**（12.1B 反量化成 bf16 是 24 GiB 级，静默换路只会 OOM）。层表
`full_precision_matrix_mult` 为真的层由 `iter_entries` 反量化成 bf16 交过来（ComfyUI 同口径）—— 这就是 nvfp4 直挂
常驻（14.5 GiB）比文件（7.7 GB）大的全部原因。

**Studio 把 hint 与事实分家**：模型行 `quant_form`（header 事实）与 `quant`（文件名 hint）并存，`quantOf()` 优先事实；
标签计数 / 筛子 / 搜索 / 行徽标全吃事实，徽标 tooltip 写「码制形态（header 判定）」、文件名与 header 不吻合时点名
「文件名标记 {0}（与 header 不吻合）」；家族卡与库级汇总给 `quant_forms` 计数。生图页的去噪器档从家族
`quant_formats` 填（只有一档就不摆那一格），档随请求体下发。认不出的自述加「前缀归一后仍无匹配家族」——
前缀不是拒收的理由。

- **判据**：引擎 `tests/test_engine_families.py`（前缀归一不发明家族、形态从 header 读、档与形态对账按 header、
  nvfp4 进词表、**非 Blackwell 请求 nvfp4 显式报码**）、`tests/test_quant_bridge.py`（`.weight_scale_2` 侧车、
  nvfp4 条目直挂/反量化两档、`full_precision_matrix_mult` 反量化、前缀剥离、形态判定）、
  `tests/test_model_krea2_units.py`（前缀归一形状、nvfp4 逻辑形状与 cfg、量化张量契约、直挂对账反量化基准）；
  Studio `tests/test_model_families.py`（`quant_form` 透传 / 缺形态 / 重打包文件的验收计数）与
  `m16-models.test.mjs` 20 → **23 条**（事实优先于 hint、标签与筛子吃事实、徽标与 tooltip、档吃家族 `quant_formats`）。
- **验收**：`neo-engine-lab` `python -m pytest -q` **190 绿**（112s，含读真权重文件的 nvfp4 直挂对账）/
  Neo-Studio `python -m pytest -q` **263 绿** / `npm --prefix web run test:js` 全绿（m16-models 23 条）/
  `npx tsc --noEmit` 0 错 / `npm --prefix web run build` 绿 / `python scripts/i18n_scan.py`（unique=1284 total=2770，漏包 0）。
- **真机重扫**（`POST /studio/models/scan` `all=true`，清 190 条签名，RTX 5090 D v2）：库 914 发；`krea2` 家族
  `count=196 / main=28 / verified=28`（Krea2 目录 26 发去噪器全部 `engine_family=krea2`、`supported=true`，原先 9/26）；
  库级 `quant_forms` = `plain 46 / int8_convrot 35 / fp8 25 / nvfp4 15 / int8_tensorwise 5 / fp8_scaled 6`。
  文件名骗人的那些按事实落：`…_有料东方版_fp8` → `plain`、`…_kr2HybridV40Int8conv` → `fp8_scaled`、
  `moodyKrea2Mix_v20OrientalEdition`（无标记）→ `nvfp4`、`museByStableYogi_v25INT8Turbo` → `plain`。
- **真 GPU 干跑**（`scripts/harness/m6_engine_smoke.py`，576×576 / 8 步 / seed 0）：
  前缀 + int8 repack `redcraft2KREA2RedMix_2Krea2Edition.safetensors`（`quant=int8`）出图 420 KiB、非平图、
  逐位可复现，**0.903 s/步**，峰值 22.9 GiB，去噪器常驻 13.49 GB（文件 14.13 GB），直挂量化张量 224 个
  （`reports/M17_packed_int8.json`）；nvfp4 `Krea2/NVFP4/krea2_turbo_nvfp4.safetensors`（`quant=nvfp4`）**PASS**
  （首步逐位复现 / 非平图 / 逐位可复现），峰值 24.26 GiB，去噪器常驻 14.48 GB（文件 7.67 GB），
  直挂 nvfp4 量化张量 160 个（`reports/M17_nvfp4.json`）。
- **nvfp4 的速度**：最初一发 **49.9 s/步** 的真因在 comfy_kitchen `tensor/nvfp4.py`：fp4 核（`scaled_mm_nvfp4`）
  的快路要求**两个操作数都是 fp4 量化张量**，而直挂只把权重挂成 `TensorCoreNVFP4Layout`、激活仍是 bf16 →
  每次 `F.linear` 落 `_dequant_and_fallback`（逐次把权重反量化成 bf16 再 mm）。现在
  `quant/mount.py:enable_nvfp4_activation_quant()` 把激活侧现量化成 fp4（W4A4）后接 `scaled_mm_nvfp4`：
  钉在 `aten.mm` / `aten.addmm` / `aten.linear` 三处（`F.linear` 在分发层已拆成 `mm(x, w.t())` /
  `addmm(bias, x, w.t())`，只钉 `aten.linear` 一次都吃不到），进程级、幂等，`krea2` 家族在 `quant=nvfp4` 装载时装上，
  并记进 `stats.denoiser.w4a4`。
- **速度对账**（576×576 / 8 步 / seed 0 / `attn=flex`，同机 RTX 5090 D v2）：nvfp4 + W4A4 **0.913 s/步**
  （峰值 24.26 GiB，去噪器常驻 14.30 GiB，直挂 fp4 张量 160 个 —— `reports/M17_nvfp4_w4a4.json`），
  与 int8 反打包 **0.903 s/步** 持平（`reports/M17_packed_int8.json`）；不装 W4A4 时 8.93 s/步。
  数值上 W4A4 多一层激活 fp4 量化噪声（与 ComfyUI 的 nvfp4 前向同口径），正确性判据是「首步逐位复现 + 逐位可复现 +
  非平图」，不是与 bf16 逐位相同。
- **判据补两发**：`test_quant_bridge.py::test_nvfp4_w4a4_activation_quant_path`（三处 handler 真的注册成 `*_w4a4`、
  偏移参考 < 0.25、且实测快于反量化兜底）与 `test_engine_families.py::test_nvfp4_load_enables_w4a4`
  （nvfp4 档装载装快路、int8 档不装）。
- **仍存的边界**：非 Blackwell 卡的 nvfp4 请求显式 `quant_unsupported`（不静默反量化，判据钉在
  `test_engine_families.py`，本机是 Blackwell、跑不到真硬件那一发）；W4A4 是进程级全局 opt-in，
  同一进程里先跑 nvfp4 再跑 int8 会带着这套 handler（int8 权重不是 nvfp4 布局，handler 直接放行，不影响结果）。


## 2026-11-29 · 模型面板：「自动」要点名出厂那一发，顺手删掉两条噪音

**真问题**：模型家族弹窗每一格只写「自动（家族默认）」，具体文件名只藏在 `select` 的 `title` 悬浮提示里
（`composer.ts` 的 `sel.title = tf("家族默认：{0}", r.default)`）。下拉展开时看不见，用户没法确认「自动」到底吃
哪一发；同框里还夹着两条日常用不到的东西——附属权重没候选时那句「本机无候选 · 到模型库「目录设置」给这一家配条规则」，
和那颗显眼的胶囊按钮「显示全部模型」。

**出厂那一发上屏三处**（数据早就有：`GET /engine/manifest` 的 `families[].roles[].default` 一路铺到前端，本轮不动引擎）：
新增 `defaultOf(role)` / `autoLabel(role)` —— ① 那一栏写 `自动（家族默认 · krea2_turbo_int8_convrot.safetensors）`；
② 候选列表里给出厂那一发打「家族默认」标记（`krea2_turbo_int8_convrot.safetensors · int8_convrot · 12.6GB · 家族默认`），
用来核对「自动」吃的就是它；③ 面板底部那行写明主模型默认文件名，换家族经 `applyFamily → buildRoles → fillRole →
updateBadge` 跟着改。选中项仍是 `value=""`，`models()` 照旧只发用户真改过的那几格 —— 谁定默认没变，变的只是看得见。

**两条噪音删掉**：没候选那一格空着（附属权重认不出签名是模型库「目录设置」那一发的事，把配规则的话递在面板里只会吵），
空 hint 用 `.ns-model-hint:empty` 收起、不在行尾占 gap；「显示全部模型」从胶囊按钮降成一行小勾
（`label.ns-model-scope-row` + `input.ns-model-scope` + 旁边的字），胶囊样式只留给「+ 添加 LoRA」，
`state.showAll` 语义、切家族重铺角色与 LoRA 候选、说明走 `title` 悬浮，三样照旧。

**判据**：`m16-models.test.mjs` 钉住这条口径——「走 `autoLabel`、出厂名读 manifest 的 `default` 不嗅文件名、
候选里打「家族默认」、底部提示带文件名」「面板不铺『本机无候选』那条引导」「开关是 checkbox 且 `.ns-model-scope`
不再吃胶囊壳」「空 hint 收起」。

**闸**：`web` 侧 `npm run typecheck` 干净，`npm run test:js` 全绿（`m9d-i18n` 字典 1301 项 · 1159 处唯一中文字面量
全覆盖，`m16-models` 32 条）；仓库根 `npm run test:js` 17/17 通过。


## 2026-11-29 · 模型面板「自动」要点名出厂那一发（默认是哪一发，要在脸上看得到）

- **真问题**：模型家族弹窗每一格都只写「自动（家族默认）」，具体文件名只藏在 `select` 的 `title` 悬浮提示里
  （`composer.ts` 的 `sel.title = tf("家族默认：{0}", r.default)`）。下拉展开时看不见，用户没法确认「自动」到底吃
  哪一发；附属权重那格落「本机无候选」时更无从对账。
- **数据早就有**：`GET /engine/manifest` 的 `families[].roles[].default` 就是家族出厂那一发（引擎侧 `RoleSpec.default`，
  `registry.resolve_models` 的兜底来源）。前端只是没把它摆出来，本轮不动引擎、不加接口。
- **三处上屏**（`web/src/composer.ts`）：新增 `defaultOf(role)` / `autoLabel(role)` —— 「自动」那栏写成
  `自动（家族默认 · krea2_turbo_int8_convrot.safetensors）`；候选列表里给出厂那一发打「家族默认」标记
  （`krea2_turbo_int8_convrot.safetensors · int8_convrot · 12.6GB · 家族默认`），用来核对「自动」吃的就是它；
  面板底部那行写明主模型默认（`「自动」= 家族出厂权重（…）；只发你改过的那几格，其余由内核决定`），
  换家族经 `applyFamily → buildRoles → fillRole → updateBadge` 跟着改。
- **请求体逐位不变**：选中项仍是 `value=""`，`models()` 照旧只发用户真改过的那几格 —— 默认由谁定没变，变的只是看得见。
- **样式**：`.ns-model-row > select` / `.ns-lora-row > select` 补 `text-overflow: ellipsis`，收起时长文件名干净截断。
- **判据**：`m16-models.test.mjs` 钉住这条口径（走 `autoLabel`、出厂名读 manifest 的 `default` 不嗅文件名、
  候选里打「家族默认」、底部提示带文件名）；`m9d-i18n` 补 3 条英文（字典 1302 项 · 1160 处唯一中文字面量全覆盖）。
- **闸**：`web` 侧 `npm run typecheck` 干净，`npm run test:js` 全绿；仓库根 `npm run test:js` 17/17 通过。

## 2026-12-02 · M17 续：Token 明文不落盘、不进 git（`vault.py` + `.gitignore` 两头兜）

> 【同轮收口】本条的落盘加密包装已撤下，理由与保留项见下一条（末尾）。

- **真问题**：hub 设置把 HF / ModelScope Token 明文写进 `configs/model_hub.json`，LLM 的 `api_key`
  同样明文写进 `configs/llm_config.json`。读侧抹值只挡住「页面里看得见」，挡不住盘上那一份 ——
  数据根可被 `NEO_STUDIO_DATA` / 锚点指针钉到任意位置（`paths._resolve_data_dir`），钉进仓库时
  `.gitignore` 只有 `data/` 那一条，`configs/model_hub.json` 就是个躺在仓库里等一次 `git add -A` 的文件；
  设置 JSON 还会被人拷进工单、截图、备份、U 盘。
- **`app/neostudio/vault.py`（新）**：DPAPI（ctypes 直调 `CryptProtectData` / `CryptUnprotectData`，
  零新依赖）把凭证包成 `dpapi:<base64>` 再落盘，读侧解包。绑的是当前用户，不是进程 —— 这一层不打算
  挡本机恶意软件，只挡「明文跑到不该去的地方」。模块名不叫 `secrets`：包内 `handoff.py` /
  `pairing.py` 用的是标准库 `secrets`，同一个词在一个包里指两个东西迟早出错。
- **口径**：解不开（别人机器的 blob / 截断 / 非 base64）一律回空串 = 「没填」，面板那格是空的，
  绝不拿密文去发 `Authorization`；`protect()` 不吃已包装的值（不套娃）；老版本的明文文件读得进来，
  下一次保存自己换成 blob（迁移不用人管）；非 Windows 退回明文（没有等价的零依赖 API），git 那条不依赖平台。
- **两处接线**：`model_hub.save_settings()` 写侧包、`_coerce_settings()` 读侧解；`llm.save_config()`
  经 `_wrapped_for_disk()` 包、`_clean_config()` 解。返回给调用侧的都是明文，`public_settings` /
  `public_config` 那两枚抹值口不变。
- **`.gitignore` 加固**：加 `configs/`（任意深度）+ 显式点名 `**/model_hub.json` /
  `**/llm_config.json` / `**/*.local.json` / `.env` / `.env.*`；数据根钉在仓库哪一层都挡。
- **判据**：新增 `tests/test_vault.py`（包/解往返、blob 不含明文、不套娃、明文透传、坏 blob 认空、
  平台位）；`tests/test_git_hygiene.py`（`git check-ignore` 钉代表路径：仓库根直放 / `data/` /
  便携目录 / 深层目录 + `.env`；钉跟踪清单里不许有这些名字；钉 `app/neostudio/catalog/*.json` 这些
  **要进仓库**的资产不被规则顺手挡掉；钉本机实际解析出的那份设置文件在仓库里就必须被挡）；
  `tests/test_model_hub.py` 加 3 条（盘上搜不到明文 + 重读解得开、老明文文件下次保存自升级、
  外来 blob 认「没填」且面板不装填过）；`tests/test_llm.py` 加 3 条同口径，并改掉一条**编码了「明文落盘」的旧判据**
  （它断言盘上等于明文 key —— 新契约是「解得开才算原值还在」）。
- **闸**：`pytest -q` **361 passed**（本轮 +17）；`ruff check app/neostudio` **89 条**与基线同
  （`vault.py` 两条 `BLE001` 已收进 `except (ValueError, TypeError, MemoryError, OSError)`，改动文件零新增）；
  `web` 侧 `typecheck` / `build` / `test:js` 见本轮末。
- **已知限制**：DPAPI 只在 Windows 生效，Linux/macOS 盘上是明文（git 侧由 `.gitignore` 兜）；
  换机器 / 换 Windows 用户 = 凭证丢失，要重填（这是安全口径的代价，不是 bug）；DPAPI 不挡同用户的进程。
- **下一步**：P2 的进度面板拆格与 `.ns-modelhub-prog-*` 样式、源切换 UX、MOSS TTS 层级归一。

## 2026-12-02 · M17 续（安全口径收口）：撤下 `vault.py` 落盘包装，留 `.gitignore` + 读侧掩码

- **拍的板**：上一条的 DPAPI 落盘包装按「多余」撤下 —— 它绑机器 + 用户，换机即「Token 没了」，
  对单用户桌面包换不到对等收益；多出一整块 ctypes 代码和「解不开算没填」那套边界，只换来盘上不是明文。
- **撤的范围**：删 `app/neostudio/vault.py` 与 `tests/test_vault.py`；`model_hub.save_settings` /
  `_coerce_settings` 与 `llm.save_config` / `_clean_config` 回到直接读写（读侧的 `str().strip()`
  归一化留着）；13 条 blob 判据一并撤（含 `test_git_hygiene.py` 里那条端到端「盘上是 blob」）。
- **留着的东西**——这两条与平台无关，才是本轮真正的防线：
  - `.gitignore` 按「目录名 + 文件名」两头兜：`configs/`（任意深度）、`**/model_hub.json`、
    `**/llm_config.json`、`**/*.local.json`、`.env`、`.env.*`；判据 `tests/test_git_hygiene.py`（4 条）
    用 `git check-ignore` 真查规则、钉「跟踪清单里不许出现这些名字」、钉要入库的目录资产
    （`app/neostudio/catalog/*.json`）不被规则顺手挡掉。
  - 读侧永不见明文：`/studio/models/hub/*` 只回 `hf_token_set` / `ms_token_set`，`/studio/llm/config`
    只回 `api_key_masked` / `api_key_set`；清除要显式发空串（保存源与端点那一发不许连带清凭证）。
- **写进文档的已知限制**：`docs/architecture.md`「本机凭证」明写「盘上那一份是明文，随数据根目录权限走」，
  并留收紧时的三处接口（写侧包 / 读侧解 / 解不开当「没填」）—— 下次要加密从那儿接，不用重新考古。
- **闸**：`pytest -q` **348 passed**（撤掉 13 条 blob 判据）；`ruff check app/neostudio` **89 条** = 基线；
  三个测试文件 `ruff --fix` 收干净后只剩 1 条 `PLW1510`（`git check-ignore` 探针故意不带 `check`）。



## 2026-12-04 · 队列「2 张」是 sidecar 数出来的；出厂种子 0 在撞名覆盖成片

用户拿一张队列截图问「默认生成的是两张图？」。查完是**一次一张**，两处显示/落盘口径在骗人：

- **默认几张**：出图页没有「张数」这一格——`GenParamSeed` 里没有 `count`，引擎 `GenerateRequest`
  也没有批量字段；`count`（1–12）只活在技能默认值表（`skills.py:DEFAULT_KEYS` + `skills-view.ts`），
  不进请求体。库里那两行实测就是 `count=1 arts=1`（`data/tasks.db`）。
- **「2 张」哪来的**：引擎交回的产物是**一对** `[png, sidecar.json]`（引擎 `api.py:109`）。
  历史那条后端已用 `media_artifacts()` 滤过（`task_center.py:83`），面板**实时**那条吃
  `/engine/jobs` 的原样快照（`service.py:270`）并直接覆盖同 id 的历史行 → `artifacts.length = 2`，
  于是「2 张」徽标 + 那颗「2 张」的钮（点下去开的是 `.json`）。
- **更要紧的一条**：两发 seed 都是出厂 **0**（`composer.ts` 种子出厂档），产物名带 seed
  （`{prefix}_{family}_{w}x{h}_{seed}.png`）→ 后一发把前一发的成片**原地盖掉**。
  `data/output` 里 z_image 只剩一对文件（11:20 那发），两张卡缩略图一模一样就是证据。

**收口（只动前端，引擎一行没改）**

- 计数只吃媒体：`queue-panel.ts` 实时合并与 SSE 补丁两处过 `mediaArtifacts()`；
  `tasks-view.ts:taskRowToJob` 的历史行落点同样过一遍——两条腿说同一个数，sidecar 不再算一张。
- 出厂种子发送那一刻才掷：`gen-params.ts:rollSeed(seed, rand?)`（> 0 原样发，0/负/空 → 1..2³¹ 一颗），
  收口在两处请求组装——`composer.ts:genParamChips().payload()`（出图页 / 出片页 / 画布生成节点共用件）
  与 `edit-modes.ts:buildEditPayload()`（编辑页）。
- 壳上的话跟着改口：种子 0 在状态行说「随机（不固定）」，不再让人以为发的是 0；
  `values()`（画布节点参数存档）**保持** `Number(seed.value)`——「不固定」这一格要留在存档里，不提前掷掉。

**判据与闸**

- `m16-models.test.mjs` 65 → **68 条**：新增三条——面板两条腿都过 `mediaArtifacts`、
  `rollSeed` 行为（含 `rand=0 → 1`、int32 上界、连掷 8 颗不全同）、
  四个出图入口只吃这一处口径（含 `values()` 不许跟着掷）。
- `python -m pytest app/tests tests -q` **373 passed**；`npm run typecheck` **0 错**；
  `npm run test:js` **EXIT=0**（m9d-i18n 字典 1542 项全覆盖，新键「随机（不固定）」已入表）；
  `npm run build` **EXIT=0**。
- 文档：`docs/home-cards.md` 加「出厂种子 = 不固定，发送那一刻才掷」一节（含产物名撞名的因由）。
- 一次性诊断脚本留在 `tmp/check_task_count.py`（`tmp/` 不入库）：读 `data/tasks.db` 最近几发的
  `count / artifacts / request`，下次有人问「默认几张」直接跑这一发。
- 未修（留档）：产物名只由 `prefix/family/w/h/seed` 决定，同 seed 同尺寸连出必覆盖——
  引擎侧要不要加 job 后缀属引擎题，本轮只在前端把出厂 0 这条路堵上。

## 2026-12-03 · M21 Z-Image 性能对标：先量（阶段墙钟），再改政策（驻留 / 自检 / 清池）

**起点**：`z_image` 出图 13.1 s（int8 / 832x1216 / 9 步）里 DiT 采样只占 3.7 s，其余 9.4 s 在
sidecar 里是空白。差距归属要在政策与算子之间分干净，先把秒数落到阶段名上。

**引擎侧落地（`D:\Work\projects\neo-engine-lab`，数值路径一行未动）**

- 逐阶段墙钟：会话快照带 `t`，`metrics.stage_seconds` = 相邻快照差分（采样期每 5 步的
  `stepN` 刻度同表）。出处 `engine/session.py:snapshot/stage_seconds`，出图/出片 sidecar 都带。
- 首步双前向自检出厂关：`check_determinism` 默认 `True → False`（出图与出片两条请求契约）。
  关掉只影响自检，不影响轨迹；要自证显式传 `True`。
- 条件塔驻留：家族声明 `FamilySpec.te_residency`（Z-Image 出厂 `"cpu"`），阶段机安置、
  会话按余量自动降级 `vram → cpu → off`；CPU 常驻走 pinned（`quant/mount.py:module_to_cpu`，
  `QuantizedTensor.to("cpu")` 探针验真），复用前 `promote_roles` 升回卡上。
  请求位 `residency`（空串 = 家族默认）供 A/B 测量；落档/装载次数/升回次数进 sidecar
  （`te_residency` / `load_counts` / `promote_counts`）。
- 池政策：`release_role` 不再 `empty_cache()`（CUDA 段留给下一发），一发收尾
  `session.settle()` 统一交还（出图/出片入口 `finally`，失败与取消也走到）——
  共享卡上 Studio 的显存门禁看到的是真 free，不是引擎占着的空池。
- 轨迹标量改设备侧累积、收尾一次搬回（每发省 `nsteps×3` 次 GPU→CPU 同步），
  逐位不变的执法写进 `tests/test_sampler_stats.py`。
- 测量工具链：`scripts/perf/zimage_stage_bench.py`（引擎腿）+ `scripts/perf/comfyui_baseline.py`
  （ComfyUI HTTP 腿：/history 服务端时间戳 + system_stats 峰值 + /view 产物 sha256）。
  基线口径与归属表：`reports/perf/zimage_vs_comfyui.md`。

**判据与闸**

- 引擎 fast lane 全绿（`python -m pytest -q` exit 0）；新增执法
  `tests/test_engine_residency.py`（装载计数 / CPU 常驻闭环 / 降级 / 清池时机 / 阶段墙钟）、
  `tests/test_sampler_stats.py`（轨迹逐位）、`test_engine_pipeline.py` 第 5 节（驻留默认与请求位覆盖）、
  `test_engine_api_schema.py`（自检出厂关 + `residency` 词表）。
- 桌面端零改动即吃到快默认：Studio 的请求组装不写 `check_determinism`（grep 全仓零命中），
  出厂关之后 Studio 每一发少一次首步前向。

**挂账**：基线腿要 ComfyUI 在跑 + 开窗（本轮 RAM/显存窗被桌面端占着，未跑）；
批次 3/4/5（装载带宽、计算核含 fp8 定位、tiled 解码）未动。

**补记（同日·GPU 开窗实测已落地，引擎仓侧）**

- 驻留 A/B 跑出真数字（int8 / 832x1216 / 9 步 / `--no-unload-between`，`gpu_window --perf`）：
  热轮 **14.61 s → 9.77 s（-33%）**；判据全兑现 —— `load_counts.te` 1→1→1、
  `promote_counts.te` 1→2→3、`te_residency=cpu` / `te_pinned=True`，**峰值显存两档逐轮相同**
  （13806 / 13969 MiB，CPU 驻留没抬峰值）。
- 红线实测（不再是推导）：seed 42/43/44 的 PNG sha256 跨 `residency=off/cpu` ×
  `check_determinism=False/True` 逐位相同；`check_determinism=True` 腿 `first_step_bitwise=True`。
- 新抓到的靶子：**去噪器每发重读**（`release_role_before_decode="denoiser"` →
  warm 会话 `load_counts.denoiser` 1→2→3→4）；批次 3 第一刀 = 去噪器驻留 + pinned 缓冲常驻复用。
- 测量侧修了一条假账：warm 会话里 `stage_seconds` 跨发累加（`denoiser_load` 记到 300 s）→
  `EngineSession.start_job()` 按发归零时间轴（装载/升回/驻留三本账不归零），
  执法 `tests/test_engine_residency.py::test_start_job_zeroes_the_stage_clock_and_keeps_the_ledgers`。
- ComfyUI 腿：服务起得来（整合包 `--windows-standalone-build --port 8189 --disable-auto-launch`，
  `/system_stats` 的 argv 逐字入表 = **无 comfy-compiler / fast-disk / mmap**；torch 2.10.0+cu130，
  分配器 `cudaMallocAsync`）。出图腿**未跑通**：`/prompt` 校验 400 =
  `unet_name: 'zimage/z_image_turbo_bf16.safetensors' not in (list of length 129)`，且 `/view?folder=*`
  （含 `checkpoints`）全 404 → 这份 headless 启动没吃到 `extra_model_paths.yaml` 的模型库映射。
  脚本侧为此修了三处取证口径（`GET /free` 是 404 的变更口 → 改 `/system_stats` 前后两读；
  400 明细抓进报告；一腿挡下不拖垮整张表 + `blocked_legs`）。
  **下一步要用户用绘世启动器把 8189 起起来**，基线腿我再补（就绪判据：`/view?folder=diffusion_models
  &subfolder=zimage` 非 404）。
- 闸：引擎快线子集 `pytest_exit=0`；本轮改动/新增文件 `ruff` 全绿。全量套件在 host RAM 饥饿
  （`strata` unload 后仍占 54 GB）下跑到 ~68% 进程消失，全量绿灯待补。
- Studio 侧：`residency` / `check_determinism` 与 `te_residency` / `load_counts` / `promote_counts`
  的契约透传与 UI 呈现仍未接（引擎侧默认已是快默认，Studio 零改动吃到 -33% 的那一发不需要改）。

**补记二（同日·clean 态复测 + ComfyUI 对照腿跑通，差距归属定档）**

环境换了口径：用户把 Strata 整个关掉、改用线上 LLM，ComfyUI 由日常启动器起在 **8188**
（`main.py --port 8188 --listen 0.0.0.0`，comfyui 0.44.0 / torch 2.10.0+cu130 / `cudaMallocAsync`，
argv 里**没有** compile / fast-disk / mmap 开关）。clean 态起始 GPU 2484 MiB、可用物理 72.1 GB。

- **推翻上一条错判（重要）**：`/unload` 7.2 s 就把 host 内存全还了（可用物理 5.85 → 78.01 GB，
  `strata` WS 69.85 → 0.89 GB，**引擎子进程 PID 更换**）。上版的"卸载后仍占 54 GB"采在
  **它自己又加载回来之后**——卸载约 10 s 起会自动重载（用户确认：是"又有交互"触发，不交互不回来），
  50 s 内吃回 72.79 GB WS + 19 GB 显存。这就是第一版窗口跑到一半基线卡死 3 分钟的真因。
  工具侧因此加了 `--hold-down`（窗口期轮询 `/metrics`，见它回卡就再卸）与 RAM 沉降门；
  最终测量改用"Strata 关掉"的 clean 态，连窗口都不开。
- **ComfyUI 腿跑通了**，三处口径必须先修对（都记在 `scripts/perf/comfyui_baseline.py` 注释里）：
  `KSampler` 必填是 `positive`/`negative`（不是 `conditioning`）；潜空间必须
  `EmptySD3LatentImage`（ZImage 继承 Lumina2，SD3 口径 16 通道 /8）；时间戳读
  `status.messages` 的 `execution_start/execution_success`（毫秒），产物在 `outputs.<node>.images`。
  就绪判据改成 `/object_info` 的 `UNETLoader.unet_name`（129 项，含 `zimage\…`）——
  顺带纠正上版"object_info 不下发件名"的错判（那是我探针写错）。
- **clean 态数字（832x1216 / 9 步 / CFG1 / shift3 / euler+simple / 同件同 seed）**：
  - 引擎 int8 热轮 **10.96-11.01 s**（冷 19.33 s），其中装载段 6.05 s（denoiser 重读）占 55%，
    算子段 2.68 s；峰值 13969 MiB。
  - 引擎 bf16 热轮 **20.41-22.75 s**（装载段 8.81-11.20 s，算子段 4.20 s），峰值 19771 MiB。
  - ComfyUI int8 件热轮 exec **1.63-1.73 s**（墙钟 2.03-2.07 s，模型常驻 ≈13.7 GiB）；
    bf16 件 `/free` 冷腿 exec 6.93 s、热腿 **2.73-2.77 s**（≈15.5 GiB）。
- **归属定档（本轮最重要的产出）**：端到端差 5.4×（int8）/ 6.7×（bf16），但把装载段剥掉后
  算子段只差 **1.6× / 1.2-1.3×** → 差距主体是"去噪器每发重读"这条政策，不是算子。
  自检开关的墙钟价也终于可读：`step0 +0.27 s`、`mean_step +0.02 s/步`、整发 **≈+0.3 s（3%）**。
  ComfyUI warm 数字**不含 TE 编码**（同 prompt 命中 `execution_cached`），引擎每发重编码
  （int8 0.31 s / bf16 0.70 s）——这一格已在报告脚注里标死，免得读偏。
- 落盘：`reports/perf/zimage_vs_comfyui.md` §1.3/§5.2/§5.2b/§5.2c/§5.4/§6/§7/§8 全量重写；
  `docs/z_image.md` 新增 §5g；数据件 `zimage_stage_bench_20261203-185341.json` / `-190550.json` /
  `comfyui_baseline_20261203-190028.json` / `-190404.json` / `_unload_ram.log`。
- 下一刀（批次 3）：去噪器 CPU 常驻 + pinned staging 常驻复用，判据
  `load_counts.denoiser 1→1→1`、热轮 ≤ 6 s、sha256 逐位不变；兑现后端到端差距应落到
  ≈2.9×（int8）/ ≈1.5×（bf16）。
- 仍挂：`1024x1408` 两侧未测；fp8 档跨侧未配对；ComfyUI 的 TE 成本未配对；
  `window_dirty` 判据要按"本腿自身峰值"重写（现在必然误报）；全量 pytest 待补绿灯。

**补记三（同日·批次 3 收官：去噪器驻留 + pinned 宿主缓冲复用）**

- 引擎侧落地（`neo-engine-lab`，数值路径一行未动）：
  - `FamilySpec.denoiser_residency`（+ 请求位 `denoiser_residency`，词表与 `te_residency` 同一套，
    越表 `residency_unsupported`）。`unload_denoiser_before_decode` 打开时角色不再只有"当场卸"
    一条路：留卡上 / 落 CPU 常驻 / 卸掉，落档进 `metrics.denoiser_residency` +
    `denoiser_freed_bytes` + `denoiser_pinned`。
  - `quant/mount.py` 加**宿主影子表**：落 CPU 走常驻 pinned 缓冲（同形同 dtype 原地 `copy_`），
    升回从 pinned 异步上传；角色真卸掉时 `release_role` 才归还（`host_shadow_dropped_bytes`）。
  - Z-Image 出厂 `denoiser_residency="vram"` **起手 + 自动降级链**：int8 留卡零搬运，
    bf16 付不起 11.5 GB 自动退 cpu。
  - **修掉一个真 bug**：`keep_role` 的降级判据 MiB 跟字节直接比 → `vram` 档从来没生效过；
    现在余量账（`residency_room_mib` / `residency_need_mib`）也落 `session.info`。
- 实测（clean 态、832x1216 / 9 步 / 同 seed）：
  - **int8 热轮 8.75 → 3.42 s（−61%）**（对批次 2 的 10.96 s 是 −69%），
    `denoiser_load` 与 `decode_load` 双 0.000 s，`loads.denoiser` **1→1→1**，峰值 13969 → 13981 MiB。
  - **bf16 热轮 15.2 → 4.65 s（−69%）**：去噪器**真留卡**（`den=vram`，`denoiser_load` 0.000），
    `loads.denoiser` **1→1→1**、`promotes.denoiser` 归零，峰值 +8 MiB（19779）。
  - **两处"假欠账"归因并修掉**：① bf16 的 5 秒悬崖 = 自家池碎片（`_decode_probe.py` 证明
    解码前 `empty_cache()` 后只要 0.139 s）→ `session.trim_pool()` 按池占比 ≥75% 门控清池；
    ② "留卡"被当成"要从 CPU 升回"来门控（`keep_role(vram)` 拿空闲 < 常驻判），bf16 每发白搬
    1.22 s → `mount.module_on_device()` 先判整副在不在卡上（顺带修 `cuda` vs `cuda:0`）。
  - pinned 复用可读：bf16 首次落 CPU（页锁定 12.3 GB）4.64-7.53 s → 第二轮起 0.58 s。
  - 产物红线：int8 三条 + bf16 三条 sha256 与批次 2 逐位相同。
  - **跨侧端到端差：5.4× → 1.7×（int8，3.42 vs 2.04 s）、6.7× → 2.4×（bf16，7.16 vs 3.03 s）**。
- 闸：`ruff` 全绿（含被 `ruff --fix` 规整的 `families/base.py` 导入块）；
  `pytest` 五个相关文件 **exit 0**（新增 8 条：denoiser 落档 4 条、宿主影子 3 条、vram 单位回归 1 条，
  以及 schema 词表 + 家族声明各 1 条）。
- 落盘：`reports/perf/zimage_vs_comfyui.md` 新增 §5.5、§6/§7/§8 刷新；
  `docs/z_image.md` 新增 §5h；`docs/engine_api.md` 补请求位/指标键与落档口径；
  数据件 `zimage_stage_bench_20261203-192027/192307/192941/193013.json`。
- 仍挂（批次 4 候选）：int8 量化件的 pinned 上传（`QuantizedTensor.pin_memory()` 撞 group_size
  重建 bug，得直接对 `_qdata` 做影子）；注意力后端 / RoPE；fp8 定位；引擎每发 TE 重编码 0.29 s。

**监控页 + 逐段计时账（2026-12-04）**

- **页面**（Neo-Studio）：`#/monitor` 进顶栏最右一组（系统），诊断页不给首页卡。信息架构照 Strata
  的 Monitor：状态条（引擎态 / 设备 / 家族 / 显卡 / 采集源 / 采样时刻）+ 八张读数卡（显存 / GPU 利用率 /
  温度 / 功耗 / 风扇时钟 / PCIe 当前与上限 / 内存 / 作业步速，各带 60 点 spark）+ 驻留账 / 逐段耗时 /
  近期作业三块表；动作 = 卸载模型（报清理前后显存差值）/ 复制摘要 / 刷新 / 输出目录。
  采样 3s 一发，`visibilityState === "hidden"` 不采，`neo:page-leave` 立刻停表。
- **服务端**：新增 `GET /studio/telemetry`（`sysinfo.telemetry_payload`，`asyncio.to_thread`）：
  `gpu_readings()` = NVML 绑定优先（`nvidia-ml-py`，逐字段 try）→ `nvidia-smi --query-gpu=...`
  子进程兜底（与 Strata `device-probes.mjs:98` 同一组字段）→ `unavailable`；响应带内存/显存两条汇总。
  `vram_pair()` 顺带升成三级兜底（NVML → smi → torch）：服务跑在没装 NVML 绑定的解释器（引擎 venv
  实测没有 pynvml）时，队列面板那格显存也活了。`/studio/memory` 键集不动。
- **依赖口径**：`pyproject.toml` 的 `pynvml>=11.5` 换 `nvidia-ml-py>=13` —— 弃用包 `pynvml` 会装一条
  `_pynvml_redirector.pth`，每次解释器启动都喊 FutureWarning（torch 的 `cuda/__init__.py` 也 import
  它，所以服务 stderr 里那条不是我们打的）。本机已 `pip uninstall pynvml`；`import pynvml` 仍解析到
  NVIDIA 那份 `pynvml.py`，告警消失。
- **引擎侧**（`neo-engine-lab`）：新 `engine/timing.py`（只 import time 的 span 收集器）+
  `pipeline.py` 在阶段边界打 span（`load.*` / `condition` / `release.te` / `lora.apply` /
  `sampling` / `release.denoiser` / `trim.pool` / `decode`，异常段也记）；`image.py` / `video.py` 把
  `metrics.spans` 带进快照；新 `engine/timing_log.py` 每发追加一行到 `<out_root>/timings.jsonl`
  （`NEO_TIMING_LOG` 可改落点，路径回写 `metrics.timing_log`），**不记提示词 / 参考图路径 / LoRA 文件名**，
  写失败只 warning。数值路径一行未动。
- **判据**：`web/tests/js/m22-monitor.test.mjs` 26 条（聚合 / spark 几何 / 读数归一 / 驻留 / span 与
  stage 回退 / 步速 / 作业表 / 状态来源 / 摘要 / 注册表与路由 / 生命周期 / 阈值单源 / 字典）；
  `app/tests/test_sysinfo.py` 19 条（NVML 逐字段缺读 / smi 解析与失败 / 三级兜底 / 响应体形状）；
  引擎 `tests/test_engine_timing.py` 9 条（span 顺序与异常、无 collector 空操作、JSONL 追加与
  `NEO_TIMING_LOG`、写失败不抛、账本不落提示词、接线护栏）。`m7-base` / `m10-canvas` / `m11-ui`
  三处「页签顺序钉死」随新页同步（`monitor` 进系统组）。
- 真机读数（本机 5090D，resident LLM 占着 23.6 GB）：`/studio/telemetry` 27ms 返回
  `source=nvml`、`mem 23656/24455 MiB`、`util 0%`、`36 °C`、`24.4 W / 575 W`、`fan 0%`、
  `clock 195 MHz`、`PCIe Gen1×8（上限 Gen5×16，空闲降档）`、`RAM 91819/95859 MiB`；服务 stderr 无
  FutureWarning。端侧出图那一发未跑（显存被常驻 LLM 占满，引擎预算闸会拒）—— `spans` 与
  `timings.jsonl` 的形状由上述单测钉住。

**补记 · CPU 读数与「CPU 影响哪一段」（同日）**

- `/studio/telemetry` 多两枚 `cpu_util_pct` / `cpu_cores`：Windows `GetSystemTimes`、Linux
  `/proc/stat` 的累计计数差分；第一次没基线给 `null`，两拍 <0.2 s 交回上一拍，读不出不拿 0 冒充闲着。
  监控页加第九张卡「CPU」（同一份 60 点 spark）、摘要多一行 `CPU：xx%（N 逻辑核）`。
- 判据：`app/tests/test_sysinfo.py` 新增 4 条（差分与夹取 / 基线窗口缓存 / 平台无读数 /
  真机读数）；`m22-monitor.test.mjs` 加 CPU 采样与卡片接线。
- **结论**：采样环是 GPU-bound（实测 0.383 s/步，GPU 那段利用率打满）；CPU 主要吃在
  **装载与释放**——同一发里 `load.denoiser_load 29.8s`、`load.condition_load 29.1s`
  （读盘 + safetensors 解析 + 上传）与 `release.te 21.3s`（bf16 塔卸下 + 同步归还）合计占
  87 s 墙钟的九成。也就是说：**CPU 不是采样瓶颈，但冷装载 / 换档 / 卸载的墙钟由 CPU 单核
  与页缓存决定**；要压首发时间，先看「装载三段 + release」这四格，而不是去优化逐步。
- 驻留账用词校准（同日）：`落档 / 常驻 / 卡上 / 主机` → `驻留位置 / 占用` + `GPU 显存 / 主机内存 / 已卸`；
  脚注 `峰值` → `GPU 峰值`、`主机影子` → `主机 pinned 影子`；引擎没给落档但仍在会话里的角色
  （`vae` 这类非政策角色）写 **随会话常驻**（已卸的写已卸），不再一律显示 `—`。摘要同一口径
  （`denoiser → GPU 显存 6.0G`）；判据 m22 增 `residencyText` 与「混合落档」两条。
- 宽屏（同日）：监控页满幅（去掉 `max-width: 1240px`）；大窗档 ≥1400px 卡片下限 200px、
  两块表并排各占一半；超宽档 ≥1900px 九张卡一行、主值 24px / spark 42px；窄屏 ≤720 仍单列。
  判据 m22 增宽屏一条。
- 近期作业表「速度 + 四段」（同日第二轮）：速度只按**采样段**算 —— 完成的吃
  `mean_step_seconds`，运行中订 SSE 取 `stage="denoise"` 首末两拍（`10s/5步` → 2.0 s/步），
  删掉「起跑到现在」的墙钟折算（装载会混进速度）；表里加 `装载 / 条件编码 / 采样 / 解码` 四列
  （装载 = 去噪器 + 条件件，解码件装载归解码）。历史行由服务端新模块 `timing_ledger.py`
  按 job id 从引擎 `timings.jsonl` 回填 `mean_step_seconds / phases / peak_bytes / wall_seconds`
  （`(mtime,size)` 缓存；账本没这一发就 `—`）。实测两发：`bcf59feb` 装 34.3 / 条件 2.0 / 采 0.6 / 解 0.7、
  0.305 s/步；`d3737ee5` 装 58.8 / 条件 3.8 / 采 0.8 / 解 1.4、0.383 s/步。判据：后端
  `test_timing_ledger.py` 6 条、m22 现 32 条。



## 2026-12-16 · 出向让卡：ComfyUI 腿按「预留给 LLM 的底线」主动腾卡

**背景**：引擎侧弹性（`neolab serve --yield`）已落并真机验收（见
`engine/reports/engine-core/serve-elasticity.md`）。三条 provider 腿里只有 neolab
能让卡 —— 让卡动作住在**持有Weights的进程里**。tela / comfyui 是外部进程：

- **tela cli**（缺省形态）：每发一次性子进程（`tela.ts:236` spawn），发完退出、
  操作系统回收显存 —— **无事可做**，弹性天然成立。
- **tela serve**：常驻 `/v1/*`（18890+），但已知路由只有 `/health` 与 `/v1/videos`
  —— **没有卸载口**， today 让不了卡；如实说「不可让」，不假装。
- **comfyui**：常驻用户实例（8188，Studio 永不 bind）。本地 0.44.0 源核实有
  `POST /free`（`server.py:1294-1302`）+ `/api/system_stats` 的 `devices[]`
  （`vram_free` / `vram_total`，**字节**）。

**本次落点**（`studio/host/src/core/providers/comfyui.ts` + `plugins/providers.ts`）：

- `ComfyUiAdapter.vram()`：读 `/api/system_stats` → `{freeMib, totalMib}`；
  连不上 / 非 200 / 字段缺 = `null`（读数是判据输入，缺了不让，不猜）。
- `ComfyUiAdapter.free()`：`POST /api/free {unload_models, free_memory}`；
  非 200 = `provider_free_failed` 显式失败（该实例可能没这条路由），不静默当成功。
- `comfyYieldNeeded(freeMib, thresholdMib)`（纯函数）：低于底线才让；
  `null` / `NaN` 不让。
- `freeIfTight(thresholdMib)`：读 → 判 → 让；让过且卡没更紧就不重复让
  （水位 `lastFreeMib`，巡检 5 s 一轮不刷屏）；让失败不吞，抛给调用方落账。
- 巡检挂钩：外部作业空了（`externalJobs.size === 0`）才查 —— 在飞作业正用着卡，不让。
- 门槛 `COMFY_YIELD_FREE_MIB = 8192`：**预留给 LLM 的底线，暂定值不是测出来的**。
  真正「预留多少才够」要实测（LLM 引擎在该档位起得来且跑得动所需的最小显存），
  实测完改这一枚即可 —— 判据是纯函数、门槛从参数走，不动判据与调用方。
  不开环境变量（AGENTS.md 新旋钮走参数）。

**一条必须记的诚实约束**：`/free` **不是同步释放**。它只往 prompt queue 置标志
（`server.py:1294-1302`），标志由 prompt worker 在下一轮消费（`main.py:416-427`）——
跑完一发后约 10 s 内生效（worker 超时被 GC 标志收紧到 ~10 s），空转时最坏要等
worker 的 1000 s 超时。所以「让完立刻要卡」的场合别指望它；它的用处是**闲置时把卡还出去**。

**测试**：`tests/providers.test.ts` 新增 5 条（判据纯函数 / `vram()` 字节换算与缺读数 /
`freeIfTight` 三态（该让、不重复让、更紧再让）/ 卡够与读不到不动 / `free()` 非 200 显式失败），
假 ComfyUI 走真本地 HTTP server（`/api/system_stats` + `/api/free`）。
host `npm test` **437 passed**、`tsc --noEmit` 干净。

**未做**：门槛实测（8192 暂定）；tela serve 的卸载口（等外部）；
Studio 宿主 `llm_window` 的 `beforeRestore` 钩子（入向另一半，仍未接线）。
- 日志（跟踪与调门槛用）：引擎侧本就有 —— `yield_release` 落 `yield_ledger`（上限 20 条）
  + stderr 一行 `[neolab] yield reason=… freed_mib=… recovered=… free_mib_after=… seconds=…`
  （`session.py:1074-1082`），失败腿同形带 `error=`（`api.py:321-326`），并经 `health.session.yield` 透出。
  本次补两处宿主侧空白：
  · `llm_window.ts` 此前**一条都不记**（只有内存里的 `lastRestore`）—— 现记开窗
    （provider / mode / requested / 回落码与 note / reserve 状态）与收账
    （provider / mode / ok / 秒数 / error / cache_gate）；
  · comfyui 让卡：`freeIfTight` 增 `skipped` 原因（`roomy` / `unreadable` / `already_freed`），
    巡检按**状态变化**记（5 s 一轮，每轮都记会刷爆环）—— 让了 / 读不到 / 又够了停手各一条。
  「查了但够」不记：那是常态，记了只刷环。

## 2026-12-16 · 监控页日志面板：引擎自己的行被请求流水刷出去了

**现象**（用户截图）：面板里只有 `[neolab] http GET …` 一行接一行，看着像「只有调用方的日志，
没有引擎本身的日志」。

**真因不是没采**：引擎 stderr 逐行进了环（`engine_link.ts` 的 stderr 处理），
`studio.log` 里确实有引擎的阶段 / 策略 / 驻留 / 告警行（实测 13705 条 engine 行）。
问题是 **access_log 的请求流水是每秒一条**，而环只有 `LOG_RING = 500` 条 ——
几分钟就被刷满，引擎自己的行全被挤出去。面板读的是环（`logTail`），于是只剩流水。

**落点**（`studio/host/src/core/engine_link.ts` + `core/diag_log.ts`）：

- `isAccessHeartbeat(line)`（纯函数）：`[neolab] http GET … status=2xx` = 心跳。
  POST（提交 / 取消这类动作）、非 2xx（错误）、一切非 access 行照旧进环。
- 心跳 **不进环、仍落盘**：新增 `logFileOnly()` —— 环是面板的实时诊断面（500 条），
  流水刷进去会挤掉诊断；盘是完整记录，出事后照样翻得回请求流水。
- 实测：重启后打 30 发轮询，环里只剩引擎诊断与宿主行（0 条流水），
  `studio.log` 尾部照旧是完整流水。

**顺带**（同轮真端到端，走宿主不是直连引擎）：`npx tsx src/host.ts` 起宿主
（引擎由宿主自己拉起），`/engine/health` 2.1 s 就绪，
`out_root = <数据根>/output`。1344x768 / 22 帧 / 20 步那一发跑到
`denoise step=8/20` 时客户端轮询超时断开（引擎侧继续跑）——
**大分辨率下客户端超时口径值得单独收**（宿主 5 s 巡检与前端轮询各自超时）。

判据：`tests/engine_link.test.ts` 增 1 条（心跳 / 非 2xx / POST / 引擎诊断行的分流）。
host `npm test` **438 passed**、`tsc --noEmit` 干净。

## 2026-12-16 · 程序内 Agent 循环（自身驱动 LLM + AIGC 引擎）

**落地**（计划真源：仓库根 `.kilo/plans/1797411314387-self-agent-loop.md`；设计判据
`docs/agent-loop.md`）：studio 不再只当「被外部 agent（MCP 客户端）驱动的一方」——
程序内嵌自主 agent 循环：用户给自然语言目标，内嵌 agent 自己规划、调 LLM（流式决策逐段上屏）、
调 AIGC 生成、看结果、迭代，直到完成或触顶。

- **复用不造第二份**：LLM 腿 `core/llm.ts` streamChat / 动作面 `core/agent_tools.ts`
  26 枚注册表（`agent_writes` 闸与审计同面）/ 引擎作业 `core/engine_forward.ts` /
  显存窗口 `core/llm_window.ts` 既有账 / 任务中心 `recordSnapshot`（provider = neolab-agent）。
- **新增**：`core/agent_sessions.ts`（会话 + 对话日志 + 上下文携带截断）、`core/agent_runs.ts`
  （run 落盘 + 步骤日志 + live 帧 + 启动清扫 interrupted）、`core/agent_loop.ts`
  （状态机 + JSON 动作协议 + 全局单运行闸 + 预算 40/5..200 + 取消；LLM/工具/轮询/视觉全注入缝）、
  `plugins/agent_loop.ts`（10 条路由 + SSE 补发/live tail；`API_PATHS` 增 `/studio/agent/`）。
- **前端**：`views/agent.ts`（会话侧栏 + 会话视图 + 步骤时间线 + 取消）+ `lib/agent-view.ts`
  纯逻辑 + `engine.ts` agent 客户端与 `openAgentRunEvents` + 注册表 / main.ts 接线。
- **决策腿流式**（2026-12-16 修订，原非流式）：逐段 live 帧上屏、收尾累积正文再解析；
  thinking 只上屏不进解析；落盘账只有收尾整段 `llm` 记录。
- 引擎（Python）零改动；MCP 面不动；不做续跑 / 并行 / 新设置键。

判据：`host/tests/agent_loop.test.ts` 13 条全绿（含契约判据：循环内工具输出与注册表
handler 输出逐字同源）；`web` m30-agent 7 条全绿；host `tsc --noEmit` 干净、
web `tsc --noEmit` 干净、`npm run test:js` 全绿。真机 GPU 手动判据待跑。

## 2026-12-16 · 统一改名：inhouse → neolab（含引擎名）

**决定**（用户）：studio 的提供方缝里 inhouse 统一改名 
eolab —— 与引擎包名
（
eolab）同源，「inhouse」不再出现。

- **wire 值**：provider id inhouse → 
eolab（请求体 / 任务行 provider 列 / UI 选择档 /
  i18n 文案同步）；agent 循环任务中心 provider 列 inhouse-agent → 
eolab-agent。
- **代码**：PROVIDER_INHOUSE → PROVIDER_NEOLAB；providers/inhouse.ts → providers/neolab.ts；
  orwardInhouseVideo → orwardNeolabVideo；web uildInhousePayload / launchInhouse →
  uildNeolabPayload / launchNeolab。
- **旧值兼容（显式，不静默）**：
ormalizeProviderId + LEGACY_PROVIDER_ALIASES
  （inhouse → 
eolab 唯一出口）—— 落盘旧值（任务行 / 请求体 / gen-memory 存档）认回；
  认不出的照旧显式 provider_unknown。判据：providers.test.ts 增旧名认回断言。
- 引擎（Python）侧零改动（engine 树本无 inhouse 字样）。

判据：host `npm test` 451 全绿、`tsc --noEmit` 干净；web `tsc --noEmit` 干净、
`npm run test:js` 全绿（exit 0）。

## 2026-12-16 · Agent 循环全链路自动化判据（假 LLM 端点层）

`host/tests/agent_loop_http.test.ts`（vitest，5 条）：vitest 内起本地 OpenAI 兼容
mock server（`node:http`，按脚本回 SSE 流式帧），`llm_config.json` 钉过去 ——
**`streamChat` 真实接线进判据**（此前注入缝层绕过它）。经 HTTP 路由断言：
请求体 `stream:true` 与 messages 形状 / 决策累积成动作 / 步骤落盘账 /
取消步间生效 / 全局单运行 409 `agent_run_busy` / 解析重试 ×2 用尽显式
`agent_action_parse_failed` / SSE 补发（含 live 碎片不落盘）/ 任务中心
`neolab-agent` provider 行 / `agent-audit.jsonl` 工具账。

无密钥、无 GPU、无外网 —— CI 默认可跑。host `npm test` **456 passed**（39 文件）、
`tsc --noEmit` 干净。真 LLM + GPU 端到端（出图视觉评估那一发）仍留手动。

## 2026-12-16 · Agent 页时间线支持 markdown（决策位渲染）

**现象**（用户截图）：步骤时间线把 LLM 决策原文当纯文本铺 —— 围栏、列表、加粗全露原形，好乱。

**落点**：新增 `web/src/lib/md.ts` 最小 markdown → HTML 渲染器（只覆盖 LLM 真会写的语法：
围栏代码块 / 行内代码 / 加粗斜体 / 链接 / 列表 / 标题 / 分隔线 / 段落；先整段 escape 再拼语法，
脚本与属性吃不掉；不引第三方库）。`views/agent.ts` 时间线与历史行的**决策位**走 mdToHtml
（流式 live 块同样逐段渲染），前缀标签（`#N 决策 ·`）保持纯文本；**工具结果位保持原样**
（JSON 不被语法吃）。`lib/agent-view.ts` 出 `stepLabelOf` / `historyLabelOf` /
`MD_STEP_KINDS` / `MD_HISTORY_KINDS`；样式 `.ns-md*` 只吃 `--ns` token。

判据：`tests/js/m31-md.test.mjs` 7 条全绿；web `tsc --noEmit` 干净、`test:js` exit 0。

## 2026-12-16 · Agent 回看行按动作语义格式化（决策位不再露 JSON 信封）

**现象**（用户截图）：会话历史里「决策 · `{"action":"finish","summary":…}`」把 LLM 原样
动作 JSON 当人读文案铺 —— 回看时是噪音（摘要已在「完成」行、工具已在时间线）。

**落点**：`lib/agent-view.ts` 新增 `formatDecision`（与循环侧同一份容错口径：剥围栏、
取第一个完整 `{…}`）：`finish` → 「收尾 · 摘要」（正文走 markdown）；`tool` →
「工具 · 名字(参数)」（原样）；解不出照旧原样走 markdown。`views/agent.ts` 时间线决策位
与历史决策位都走它；`.ns-agent-steps:empty` 不铺空壳。对话账与上下文携带仍是原样文本，
只改回看显示。判据：`m30-agent.test.mjs` 增 `formatDecision` 三条。
web `tsc --noEmit` 干净、`test:js` exit 0。

## 2026-12-16 · Agent 页仿 kilo code 界面收口（工具结果折叠 / 状态胶囊 / 产物条）

**现象**（用户截图）：真机跑一发后时间线把 `studio_media_list` 的整份 JSON 原样铺开，好乱。

**落点**（`web/src/lib/agent-view.ts` + `views/agent.ts` + `styles.css`）：

- **工具结果折叠行**（kilo 式）：一行 `结果 · <工具名> · <摘要>`（摘要 = 码 / 状态 /
  作业 id / 产物数；认不出的形状截原文进摘要行），「展开 / 收起」才看原文（`pre` 等宽块，
  限高滚动）；结果里的产物另铺缩略图 / 直链条（不展开也看得见图）。
- **状态胶囊按状态吃色档**：running 青 / succeeded 绿 / failed 红 / cancelled·budget·interrupted 橙
  （只吃 `--ns` token）；`statusClass` 判据进 m30。
- 历史回看的工具结果位同样折叠。决策位 / markdown 渲染口径不变。

判据：`m30-agent.test.mjs` 增 `parseToolFeed` / `toolFeedArtifacts` / `statusClass` 三条。
web `tsc --noEmit` 干净、`test:js` exit 0；`build:web` 重建、运行中服务已吐新包。

## 2026-12-16 · Agent 页改单一转录流（历史不再另铺只读小盒）

**现象**（用户）：历史被塞在顶部 200px 只读小盒里、下面一大片空 —— 铺得不对。

**落点**（`views/agent.ts` + `styles.css`）：砍掉 `historyHost` 小盒与独立步骤区，
改**单一转录流**（kilo 式）：对话日志（目标 / 决策按动作语义格式化 / 结果折叠 / 注记）
与运行步骤（流式 live / 工具结果折叠 / 完成行 + 产物条）同一条流、铺满主区；
旧 run 回看按日志渲染，最新在飞 run 交 SSE 补发从头（不重不漏）；发起时本地先铺目标行。
转录流吃满视口剩余高度，输入卡钉底。等宽只留给工具名与展开原文块，正文走比例字体。

判据：m30 接线护栏照旧全绿；web `tsc --noEmit` 干净、`test:js` exit 0；
无头截屏自验：历史铺满主区、输入卡钉底。

## 2026-12-16 · Agent 转录改一步一小盒（kilo 式卡片）

**用户口径**：kilo 不是一起一个小盒，而是一步一个小盒 —— 每步自带头部行（标签 + 摘要 +
折展角标），正文可收放。

**落点**（`views/agent.ts` + `styles.css`）：转录里每一步 / 每条日志位都包成
`.ns-agent-card`：头部 = 标签（目标 / 决策 / 工具 / 结果 / 完成 / 注记）+ 单行摘要
（截断）+ 折展角标（chevron 旋转），点头部收放正文；**长正文（>200 字）默认收、
短正文默认开**；工具结果盒头部带名字与摘要（码 / 状态 / 产物数），正文里缩略图条 +
原文等宽块；决策盒按动作语义格式化（收尾 / 工具）。流式 live 行保持逐段替换不包盒。

判据：m31 接线护栏改钉「一步一小盒」分流；web `tsc --noEmit` 干净、`test:js` exit 0；
无头截屏自验：每步独立卡片、摘要单行、角标折展、输入卡钉底。

**补（同轮自验抓到的叠字）**：转录流是定高 flex 列，卡片默认 `flex-shrink: 1` 会被压得
比头部还矮（实测卡 22px / 头 31px），文字截断叠字 —— `.ns-agent-steps > * { flex: none }`
收口；CDP 几何复测卡高 = 头 + 正文，无叠字。

## 2026-12-16 · 生成工具尺寸字段对齐引擎契约（size 便利位换算）

**现象**（用户截图里的备注）：agent 首发 `studio_gen_image` 带 `size` 被引擎显式拒
`request_field_unknown` —— 工具 schema 把 `size` 当引擎字段列了，而引擎请求契约
（`engine/docs/engine_api.md`）只认 `width` / `height`（int）；`--size` 是 CLI
装配层的便利位。

**落点**（`host/src/core/agent_tools.ts`）：新增 `withSizeFields` —— `size`（"WxH"）
发出前显式换算 `width`/`height`（显式 width/height 优先；坏形状显式拒 `size_invalid`，
不静默丢）；`studio_gen_image` / `studio_gen_video` 两枚 schema 补 `width`/`height`
位并改述 `size` 为便利位；两枚 `run` 走换算后再转发。引擎零改动（契约权威仍在引擎）。

判据：`agent_tools.test.ts` 增 `withSizeFields` 一条（换算 / 显式优先 / 坏形状显式拒）。
host `npm test` **457 passed**、`tsc --noEmit` 干净。

## 2026-12-16 · Agent 展示口径再调：推理位限高展示部分，工具结果默认收

推理 / 决策位（含完成摘要）默认开但正文限高（`.is-clamped` 5.5em）展示部分，
卡内「展开 / 收起」看全文；工具结果位默认收（展开才看原文 + 缩略图条不变）。
判据照旧全绿；`dist` 重建、无头截屏自验。

## 2026-12-16 · 推理位限高改直接内滚（去掉展开钮）

推理 / 决策 / 完成位限高正文改 `overflow-y: auto` 直接内滚看全文，卡内「展开」钮撤掉；
工具结果位默认收口径不变。无头截屏自验；`dist` 重建。

## 2026-12-16 · 工具位改单行不展开（展开内容与摘要重复）

**用户口径**：工具不用展开 —— 展开也是重复的。

**落点**（`views/agent.ts` + `styles.css`）：工具调用位与工具结果位改**单行**
（`工具 · 名字(参数)` / `结果 · 名字 · 摘要`，等宽单行省略号），不再包卡 / 不再展开；
结果位有产物时行下直接铺缩略图条。决策位里工具形态同样单行（头部与正文本就重复）；
散文 / 收尾形态仍限高内滚。标签 `flex:none + nowrap` 收掉折行瑕疵。

判据照旧全绿；`dist` 重建；无头截屏自验单行无重复。

## 2026-12-16 · 工具结果缩略图默认收（点行才铺）

**用户口径**：工具结果默认页不展开，否则连铺几张图好奇怪。

**落点**（`views/agent.ts` + `styles.css`）：工具结果单行尾挂「图」提示，缩略图条
`hidden` 默认收，点行才铺 / 再点收（`[hidden]` 显式 `display:none` 压过
`.ns-agent-artifacts` 的 flex）。决策位 / 完成位口径不变。

判据照旧全绿；`dist` 重建；无头截屏自验默认无图、行带「图」提示。

## 2026-12-16 · 工具位改回默认收的小盒（可展开看全文）

**用户口径**：工具默认不展开，并不是完全取消 —— 也有很长显示不下的时候。

**落点**（`views/agent.ts` + `styles.css`）：工具调用位 / 工具结果位 / 决策位工具形态
统一改**默认收的小盒**：头部 = 名字 + 摘要（码 / 状态 / 产物数 / 参数截断），展开看全文
（等宽可滚 `pre`）+ 结果缩略图条 —— 长内容不被单行省略号吞掉，默认页也不连铺图。
散文 / 收尾形态仍限高内滚。

判据照旧全绿；`dist` 重建；无头截屏自验默认收、角标可展。

## 2026-12-16 · Agent 产物图 / 视频点开灯箱放大

产物缩略图条（工具结果展开里与完成行下）图 / 视频点击开现成 `Lightbox`
（同一份清单可翻、视频原生控件、尺寸角标），其余直链新窗口不变；缩略图 `cursor: zoom-in`。
判据照旧全绿；`dist` 重建。

## 2026-12-16 · 任务中心两本账成对读出（agent 运行行 + 引擎作业行关联）

**用户问**：任务中心里一次 agent 出图怎么出现两条 —— 上面引擎作业行（那一发图本身）、
下面 agent 运行行（程序内循环的账，provider = neolab-agent）。两本账是刻意的
（作业账记 GPU 那一发；运行账记循环的步数 / 目标 / 终态），但裸摆着读不成一件事。

**落点**：关联位打通 —— `agent_tools` 的 `setActiveRun` + `recordJobSnapshot`：
agent 循环提交的那一发作业行 request 挂 `agent_run`（运行 id）；`agent_loop` 收集
`run.jobs` 并进运行行 request.jobs。队列面板对带 `agent_run` 的作业行挂
「agent 驱动」角标（title = 运行 id），两行成对可读。判据：agent_loop 生成腿判据
增运行行 request.jobs 断言。host 457 全绿、web 判据全绿、`dist` 重建。

## 2026-12-16 · agent 代码收进 core/agent/ 目录（providers 同形状）

**用户口径**：agent 的可扩展内容后面比较多（skills 等），照 providers 的形状新建目录。

**落点**：`host/src/core/agent_{sessions,runs,loop,tools}.ts` → `core/agent/{sessions,runs,loop,tools}.ts`
+ `core/agent/index.ts` 桶入口（对外只认这一枚）；外部引用全部改指新路径
（`app.ts` / `plugins/mcp.ts` / `plugins/agent_loop.ts` / 三份测试）。后续 skills 等
同目录收口，不散落 core/ 根下。

判据：host `npm test` 457 全绿、`tsc --noEmit` 干净。

## 2026-12-16 · 步数显示去掉、上限暂时不限

**用户口径**：去掉步数显示，暂时不限制。

**落点**：状态胶囊只摆状态人话（`已完成` 等），不再带 `· 6/40 步`；循环缺省步数上限
改 0 = 不限（`MAX_STEPS_DEFAULT = 0`，触顶判据加 `max_steps > 0` 门）——显式入参
仍夹 5..200 执法（触顶判据不变，判据照绿）。

判据：agent 两批 18 条全绿；host / web `tsc --noEmit` 干净；`dist` 重建。

## 2026-12-16 · 工具调用与结果合并进同一个小盒

**用户口径**：工具与结果还是不需要隔离开。

**落点**（`views/agent.ts`）：`pushToolUnit` —— 调用位落盒（头部 = 名字 + 参数摘要），
结果到达原位换头部摘要（名字 · 码 / 状态 / 产物数）、原文与缩略图条塞进同一盒；
无对应调用的结果回退独立结果盒。对话日志回看（`appendHistory`）同口径合并。
无头截屏自验：一次调用一行盒、不再成对隔离。web 判据全绿、`dist` 重建。

## 2026-12-16 · 新测试去里程碑编号

用户口径：里程碑编号是初始计划才有的，新加测试不再带 `mNN-` 前缀。
`m30-agent.test.mjs` → `agent.test.mjs`、`m31-md.test.mjs` → `md.test.mjs`；
test:js 链、文件头注释、输出标签、`docs/agent-loop.md` 判据引用同步；
根 AGENTS.md 测试口径落命名约定。web `test:js` exit 0。

## 2026-12-16 · 会话历史去重（收尾不双显 / 目标头不摆摘要）

**现象**（用户截图）：同一段收尾摘要双显（收尾盒 + 完成卡）；目标盒头部摘要与正文重复。

**落点**（`views/agent.ts` + `lib/agent-view.ts`）：`FormattedDecision` 加 `finish` 位；
最新一发的收尾摘要由完成卡承载、不再铺收尾盒（旧运行没有完成卡，照铺）；
决策位只铺散文形态（工具形态由合并小盒承载）；目标盒头部只挂标签（正文本就全显）。
无头截屏自验：无同段双显。web 判据全绿、`dist` 重建。

## 2026-12-16 · 视频三连败复盘与整改（弹性不还宿主内存 / agent 缝接窗口 / 引擎 D4 先让再测）

**复盘**（会话 201bdd48 / 运行 00abcf51）：三发 5 秒视频全部 host_ram_insufficient
（DiT pageable 需 ~19998 MiB，宿主仅 ~1 GiB 空闲）。挡路的是宿主 RAM 被占满
（Strata 常驻 + 引擎会话驻留），与提示词/参数无关；agent 面当时既无卸会话的腿、
生成腿也不吃 LLM 窗口。

**整改**：

1. **引擎 D4 先让再测**（`engine/src/neolab/core/session.py` 新增 `_host_ram_gate`）：
   硬底判失败且会话有驻留角色 → 先 `yield_release("host_ram_gate")`（阶梯落 off + 全放、
   两轴实测）复测一次，仍不足才显式失败；无驻留不白让。判据 `test_host_ram_decision.py` +3。
2. **弹性不还宿主内存的显式回落**（`host/src/core/llm_window.ts`）：elastic 档开完读宿主
   空闲，低于 `DEFAULT_RAM_FLOOR_MIB`（24 GiB 代理门槛）显式回落全卸载
   （`elastic_ram_fell_back` 落码落账）；判据 +2（回落 / 不白卸）。
3. **agent 生成腿同吃窗口**（`host/src/core/agent/tools.ts` `submitGen` + `loop.ts` 终态
   `noteSnapshots` 收账）：提交前开窗口（mode=off / 闸门拦着不抢窗）、回执绑窗、
   生成腿终态进账触发恢复 —— 机器级 sharedManager 一本账。
4. **`studio_session_unload` 工具**（与 POST /engine/session/unload 同一条腿）：
   `host_ram_insufficient` 时 agent 先卸常驻权重再试一次；循环系统位加第 6 条规则。

判据：host `npm test` 458 全绿、`tsc --noEmit` 干净；engine fast lane 1121 全绿。

## 2026-12-16 · 真实端到端复测（最后会话目标：5 秒 480P 飞吻视频）

**Run 1（llm_window=off）**：agent 按新规约走完流程 —— 首发 `host_ram_insufficient` →
`studio_session_unload`（unloaded:true）→ 尺寸对齐重投仍不足（占用来自宿主其他大进程，
非引擎常驻）→ 按规则第 6 条带读数 finish（缺口 ~17.2 GiB，解除办法写清）。诚实失败，不空转。

**Run 2（llm_window=auto）**：窗口在生成腿前全卸载 Strata（还宿主内存）→ 引擎 D4 过 →
作业 cab30077 **succeeded**：`engine_minimax_h3_832x480x124_0.mp4`（832×480、124 帧、
24fps ≈ 5.2s，落在 17n+5 网格）。中途 `family=auto` 被引擎拒 `model_required`（需
models.dit 反解），agent 查 caps 后改显式 minimax_h3 重投 —— 自恢复正确。

**结论**：同机 LLM 常驻时出片档要宿主内存 ≥ ~25 GiB；`llm_window=auto`（全卸载）是
当前唯一能让 D4 过的档（elastic 只缩显存不还内存，回落门槛在 RAM 富余时才保得住弹性）。

## 2026-12-16 · 缺省 llm_window=auto + 家族装载体量预估门槛

**用户口径**：缺省 auto 全卸载保证成功率（一般用户内存没开发机多）；做得更仔细要
评估要装载的模型大小（moss / z_image 一类小家族需求小，不该白卸一次 LLM）。

**落点**：

1. **缺省改 auto**（`settings.ts` 读侧缺省 + 坏值落回；`engine_proxy` / `providers` /
   agent `openWindowForGen` 的 windowMode 缺省同步 auto）。
2. **auto 本机无 LLM 显式落 off**（`llm_window.ts` open()：resolveProvider 的
   provider_unavailable 在 auto 档折成 off + modeNote + 落账，不静默也不拦生成）。
3. **家族装载体量预估**（新 `core/family_ram.ts`）：引擎清单里该家族全部模型
   size_gb 和 = 驻留代理，+ 系统底线（D4 同口径 max(4 GiB, 5%×总量)）= 门槛；
   引擎没就绪 / 家族不在清单 = null 回落 blanket（明账）。
4. **门槛按家族算**：elastic 档回落判据吃家族门槛（`elastic_ram_fell_back` note 带
   basis=family:xxx）；**auto 档家族放得进余量（宿主内存 ≥ 门槛 且显存可读且 ≥ 驻留代理）
   跳过窗口不白卸 LLM**（modeUsed=off + modeNote 明账）。生成三条腿 + agent 生成腿把
   family / 引擎数据缝传进窗口（`openWindowForSubmit` 加 familyOpts）。

判据：`family_ram.test.ts` 2 条新；`llm_window.test.ts` +3（家族门槛保弹性 /
auto 跳过 / 无预估照旧全卸）；routes / providers 开窗口断言改 objectContaining；
host `npm test` **464** 全绿、`tsc --noEmit` 干净。

## 2026-12-16 · Agent 页空态改进（引导 + 候选目标 + 当前读数）

无会话 / 空转录时不再一片空白：空态面板给标题 + 一句定位 + 三枚候选目标 chips
（点击填入目标框）+ 读数行（引擎就绪/显存空闲 · LLM 模型与密钥位 · 窗口档），
读不到哪条明说哪条不装。有内容或运行中自动隐藏（syncEmptyState）。
判据：web `test:js` exit 0、`tsc --noEmit` 干净；无头截屏自验空态渲染正确。

## 2026-12-16 · 家族预估口径再修：出厂码制优先、非最大文件

**用户口径**：未显式指定码制时走家族出厂档（manifest `default_quant`），
**不是最大文件** —— 每角色取最大件的口径也错。

**落点**（`core/family_ram.ts`）：读 manifest 的 `default_quant`；每角色优先取
出厂码制件（`quant` / `quant_form` 命中）之和；该角色查不到出厂档件才回落
每角色最大件，`basis` 明账（`default-quant` / `default-quant+fallback(role…)` /
`role-max(no default_quant)`）。LoRA / adapter 仍不计入。判据行（`auto 判据` /
开窗行）带 `basis=`。判据：`family_ram.test.ts` +2（出厂档优先 / 回落明账）。
host typecheck 干净、38 条全绿；服务已重启带新口径。

## 2026-12-16 · auto 判据去掉显存条件（装载时会让）

**用户口径**：弹性看当前剩余显存意义不大 —— 装载时该让的会让（engine host_ram 门
释放 LLM 家族驻留后重查）。判据只算宿主内存账。

**落点**（`core/llm_window.ts`）：auto 档 fit 改为只看 `hostFree ≥ floorMib`
（驻留代理 + 系统底线）；删去 `vramFree ≥ residentMib` 条件与 auto 分支的 GPU 读数；
判据行（`auto 判据`）不再带 `vram_free`。测试：`llm_window.test.ts` 新增
「显存读到 0 空闲、内存够 → 跳过窗口不卸」，「无家族预估照旧全卸载」改名去显存半句。
判据：host `npm test` **468** 全绿、`tsc --noEmit` 干净；服务重启带新口径。

## 2026-12-16 · auto 判据翻正：剩余显存 + 宿主内存一起看（让卡是指令驱动的）

**用户口径**：让卡是指令驱动 —— 弹性发 `POST /v1/vram {reserve_mib: N}`（N = 要留出的
显存量，缺省 20000），全卸载发 `POST /unload`；**跳过档（auto 保活）不发任何让卡指令**，
engine host_ram 门（session.py `_host_ram_gate`）是引擎内部 `yield_release`，只释放
引擎侧会话驻留、够不到 Strata。所以 Strata 驻留显存/宿主内存原样占着 —— 判据必须把
当前剩余显存与宿主内存一起看，任一样不够就全卸载（发了 `POST /unload`，两样一起让）。

**落点**（`core/llm_window.ts`）：auto 档 fit 翻回合取 `hostFree ≥ floorMib 且
vramFree ≥ residentMib`；恢复 GPU 读数（`gpuReader` 缝）；判据行带 `vram_free`。
测试翻正：「内存够但显存紧照旧全卸载」。判据：host `npm test` **468** 全绿、
`tsc --noEmit` 干净。

## 2026-12-16 · 弹性档 N 按模型实算、被显卡实际显存封顶（blanket 20000 作废）

**用户口径**：N（要留出的显存量）不能 blanket —— 16G 卡留不出 20G；应按显卡实际显存
与模型所需量（参数量 / 文件大小）判断。图像需求天然比视频小；krea2 比 z_image / moss 都大。

**落点**（`core/llm_window.ts`）：新增 `RESERVE_MARGIN_MIB = 2048`（工作余量：权重之外
给激活/缓冲留头）。弹性档 N = 家族驻留代理（`estimate.residentMib`，出厂码制文件大小和
—— krea2 天然大于 z_image/moss）+ 余量，再 `min(·, 显卡实际显存总量)` 封顶；无预估 →
blanket 缺省同样被卡总量封顶；显式 `opts.reserveMib` 优先（测试缝）。判据行
`elastic reserve 判据` 落 model_want / family / resident / margin / total_vram / reserve。
测试：`llm_window.test.ts` +1（krea2 30 GiB + 16G 卡 → 封顶 16384；z_image 6 GiB + 24G 卡
→ 8192，图像比视频小）。判据：host `npm test` **469** 全绿、`tsc --noEmit` 干净。

## 2026-12-16 · 池化判据落地：auto 保活与弹性 N 都按「显存+内存 ≥ 文件求和」

**用户口径**：权重可拆驻显存与内存（卸载 / 分页 / 部分驻留）——可行性 = (显存空闲 + 内存空闲)
≥ 要装载的文件大小和 W；纯显存 ≥ 模型大小太严（装不下的部分本可以去内存）。

**落点**：
1. `core/family_ram.ts` 两个量：**fileSumMib**（文件求和 W，池化判据吃它）与
   **residentMib**（引擎实测峰预算优先 `budget_by_quant[tier] ?? budget_peak_mib`、
   与引擎 `budget_advisory` 同口径，没声明回落文件求和）。
2. **auto 判据 = 池化**：`(vramFree + hostFree) ≥ fileSumMib` → 跳过窗口保活；不够 → 全卸载。
   替换原合取（hostFree ≥ floorMib 且 vramFree ≥ residentMib）。
3. **弹性 N = 池化算法**：`N = max(0, W − hostFree)`，被卡总量封顶；内存那半由
   `elastic_ram_fell_back` 门把。删 `RESERVE_MARGIN_MIB`（blanket 余量作废）。

测试：`family_ram.test.ts` +3（fileSumMib / budget_peak_mib 优先 / budget_by_quant 优先）；
`llm_window.test.ts` auto 池化三条（够→保活 / 显存alone不够但池够→保活 / 池不够→全卸）
+ elastic N 池化两条。判据：host `npm test` **473** 全绿、`tsc --noEmit` 干净。

## 2026-12-16 · 弹性预留改 DiT 全驻显存口径（N ≥ ditMib）

**用户口径**：DiT 全进显存速度才快 —— 采样骨干整副驻显存；TE / VAE 只在条件阶段、
可卸内存。实测锚点：moss / z_image 8G 可跑、krea2 12G 可跑，差不多是 DiT 模型大小。

**落点**：
1. `core/family_ram.ts` 新增 **ditMib**（DiT 主生成角色 dit/main 出厂码制件大小）——
   弹性预留吃它。无 dit/main = null。
2. **弹性 N = max(MIN_RESERVE_MIB, ditMib, W − hostFree)**，被卡总量封顶：
   - `ditMib`：DiT 全驻显存（速度口径）。
   - `W − hostFree`：内存装不下 TE/VAE 时溢出回显存（池化下界）。
   - `MIN_RESERVE_MIB = 2048`：地板兜底。
   判据行 `elastic reserve 判据` 落 dit / W / host_free / need / reserve。

测试：`family_ram.test.ts` +2（ditMib dit 优先 / main 回落）；`llm_window.test.ts`
弹性两条（内存够 → N=ditMib 5120；内存紧 → N=W−hostFree 12595）。判据：host
`npm test` **475** 全绿、`tsc --noEmit` 干净。

## 2026-12-16 · 预估吃请求码制与点名 DiT 文件（用户只选文件、码制由它派生）

**用户口径**：用户侧不单独选码制——只选 **DiT 文件**，码制由文件 header 形态派生。
预估因此优先吃请求点名的 DiT 文件（直接用其 `size_gb`），没点名才按码制匹配。

**落点**：
1. `core/family_ram.ts` `estimateFamilyRam(api, family, quant?, ditFile?)`：
   - **ditFile 点名件优先**：dit/main 角色对上点名文件（basename/name）就用它的尺寸
     （basis `dit-file`），优先于码制匹配。
   - **quant 请求码制优先**：选件优先序 [请求码制 → 出厂码制]，都查不到回落该角色最大件；
     预算 `budget_by_quant[req ?? default]`（与引擎 `budget_advisory` 同口径）。
2. 透传链：`WindowOptions.quant/ditFile` → `openWindowForSubmit`；engine_proxy /
   providers 解析请求体 `models.dit`（或 `dit` 简写）+ `quant`；agent tools
   `openWindowForGen(svc, family, quant, ditFile)`、submitGen 取 `payload.models.dit`。

测试：`family_ram.test.ts` +2（reqQuant 精算 / ditFile 点名优先）。判据：host
`npm test` **477** 全绿、`tsc --noEmit` 干净。

## 2026-12-16 · agent 生成工具加 model 位（点名衍生模型）+ 保留 quant

**用户口径**：agent 工具保留 `quant` 位（输入简单），**也**加模型指定位——衍生模型多，
想用某个特定模型得能点名。

**落点**（`core/agent/tools.ts`）：
1. `studio_gen_image` / `studio_gen_video` schema 加 `model` 位（string，DiT 模型文件名）。
2. 新增 `withModelField(payload)`：`model`（string）便利位 → `models.dit`（引擎契约同形
   —— 引擎只认 `models` dict，顶层 `model` 是未知字段 = `request_field_unknown`）；
   已给 `models.dit` 不覆盖；与既有角色合并；`model` 位摘除。submitGen 用它建转发体，
   ditFile 取 `models.dit` 进窗口预估（点名文件优先于码制匹配）。

测试：`agent_tools.test.ts` +1（model 换算 models.dit / 不覆盖 / 摘除 / 合并）。判据：host
`npm test` **478** 全绿、`tsc --noEmit` 干净。

## 2026-12-16 · LoRA 透传 + agent 视频工具对齐视频页输入面（模式 / 参考素材 / LoRA）

**用户口径**：UI 生成面板的 LoRA 也应支持；agent 工具跟视频页输入框对了一遍，缺
**参考素材的输入**与**视频模式的选择**。

**落点**：
1. **LoRA 进窗口预估**（收尾前一批的半程）：`family_ram.estimateFamilyRam(api, family,
   quant?, ditFile?, lora?)` —— 点名 LoRA（按 path 全名 / basename / name 对上 lora 角色
   条目）计进 `fileSumMib` / `ditMib` / `residentMib`，basis 追加 `+lora(N)`；
   `WindowOptions.lora` 透传；`llm_window.loraPathsOf(entries)` 归一 `[{path, strength}]`
   与 `["path"]` 两形；engine_proxy / providers 解析请求体 `lora` 进窗口门槛。
2. **agent 视频工具对齐视频页**（`core/agent/tools.ts`）：
   - `studio_gen_video` schema 补 `mode` / `first_frame` / `last_frame` / `ref_images` /
     `ref_videos` / `ref_audios` / `keyframe_noise` / `continue_from` / `lora` / `negative` /
     `fps` / `cfg` / `audio`（引擎 `VideoRequest` 契约位；素材与模式是视频页输入面的主体）。
   - **新增 `withVideoModeFields(payload)`**：引擎契约**无 mode 字段**（模式由引擎按素材面
     推导）—— 本位做校验与意图声明，发出前摘除：fl2va 缺首/尾帧显式拒
     `mode_material_missing`、ref2va 无参考同码、纯音频参考 `ref_audio_lone`、
     t2va 带素材 `mode_material_conflict`（不静默让引擎按素材推成别的模式）、坏 mode 值
     `mode_invalid`。校验口径照 UI `buildNeolabPayload` 三条。
   - **新增 `withLoraField(payload)`**：`lora` 归一引擎契约形 `[{path, strength}]`；
     字符串条目补 strength 1.0；坏形状 `lora_invalid` / `lora_entry_invalid`。
     submitGen 对它与 `withModelField` 一并过，lora 路径进窗口预估。
   - `studio_gen_image` schema 补 `lora` 位（出图契约同有 lora）。
   - `openWindowForGen` 增 lora 形参；submitGen 取 `forwarded.lora` 路径进预估。

测试：`family_ram.test.ts` +2（点名 LoRA 计进三量 / basename 认形）、`llm_window.test.ts`
+1（LoRA 把池化判据从保活压成全卸载）、`agent_tools.test.ts` +2（lora 归一 / 模式校验四条
显式拒）。判据：host `npm test` **483** 全绿、`tsc --noEmit` 干净。

## 2026-12-19 · 生成预设：引导式创建（1-2-3 timeline）+ 一键选择 + 跑得动引导

- **存储**：新库 `data/configs/gen_presets.json`（上限 50 条满了显式 409，不静默丢最旧）+
  新插件 `host/src/plugins/gen_presets.ts` 三路由（GET/POST/DELETE）；形状门复用
  `core/home_layout.ts` 的 `genSeed()`（export 共用，不抄第二份）；`verify` 可选明账
  （mode load|run / ok / ms / tuned ≤4 条且 key ∈ quant·width·height，非法整字段显式拒）。
- **fit 判据**：`GET /studio/models/fit?family&quant&dit` = `family_ram.estimateFamilyRam` ×
  `sysinfo.gpuReadings/memoryPair` → 四态（fits / may_run_slower / won't_fit / unknown），
  纯函数 `core/family_fit.ts`（读数注入可测）；引擎没起 / 读数读不出 = unknown 明账不猜。
- **前端**：`lib/preset-store.ts`（缓存 + neo:gen-presets 广播作废，照 home-preset 口径）+
  `lib/preset-guide.ts`（**独立引导页** `#/preset-guide?kind=`，**步数按内容定**、一步一个动作、
  步内直接展开、无弹窗：出图没有可用加速就不摆加速步（8 步），出片 9 步；
  颗粒度对齐 LLM 装机向导：1 家族〔候选表：出图出片并排不用先选落点，缺 / 需 / 判 +
  推荐标记 + 明细行〕→ 2 模型〔逐行挑，出厂档带文件名〕→ 3 LoRA〔多选 toggles〕→ 4 加速方式
  〔出厂加速预设逐行，可用性 presetOptionOf 判；选中后明账受影响参数〕→ 5 尺寸 → 6 采样 →
  7 高级（CFG / shift / 注意力 / DiT 档 / 步间缓存 + 出片附加 + 负向提示）→ 8 验证〔试装载 /
  试跑出图；仅 vram_oom 有界降档 ≤2 次，每笔明账上屏〕；
  **缺口不是单独一步**：模型 / LoRA 步各自报基座与 LoRA 的缺；加速角色（adapter / vdn_stage /
  tae / upscaler）不算缺口，只有选中对应加速方式才在加速步按该预设要的角色报（逐条列 +
  一键补缺 + 取件进度）；家族步顶部「现有预设」入口（STRATA 式 start from a saved preset：
  点一行载入进流程）；**加速默认档 = 家族出厂加速**（sampling.default_lora 在场且可用时
  代选 pika 那套；用户显式点过「默认（不加速）」则尊重）；末步保存〔名字 / 提示词 / 存 / 管理：已存列表 + 删除〕；「存好并用」
  跳回生成页 `?use=<id>` 钉回）+「我的预设」chip（只管用：引导入口 / 点行钉回 / 家族对不上禁用说破）。
  键盘操作对齐命令行手感：↑↓ 选行 / Enter 确认或下一步 / ←→ 换步 / Esc 退出；返回键改成
  「上一步」，退出走顶栏「退出引导」。生成页参数已选好直接存，不在生成页弹窗引导；出片引导只到试装载。
- 首页预设卡链路（home_layout.json + 深链）一行未动，两库并存互不读写。
- **开机向导页并入预设引导页**（views/wizard.ts 删除，路由 / 页签同步撤）：引擎健康 / 缺口 /
  取件 / 预装载探针都在 `#/preset-guide` 这一条流程里（引擎没起第 1 步显式说破、探针 = 第 3 步
  试装载）；`lib/wizard.ts` 判据层保留（probeSizeOf / batchIdsOf / shouldPollHub 仍被引导页吃）。

测试：host `gen_presets.test.ts` +10（CRUD 往返 / 越界显式拒 / verify 拒 / 上限 409 / 坏条目
整条丢 / fit 路由 unknown / verdict 四态纯函数）；web `gen-preset-store.test.mjs` +5
（缓存 / 作废 / 页过滤 / 摘要）；`smoke_web.py` 补 gen/presets 往返 + models/fit 一条。
判据：host `npm test` 542 全绿 + `tsc --noEmit` 干净；web `test:js` / `tsc --noEmit` /
`vite build` 零错。试跑 / 自动降档要真 GPU（真机待手验）。

## 2026-12-23 · D4 硬底翻两轴：物理空闲只溢页变慢、commit 尽才显式失败

**用户口径**（会话 68af8946 / 运行 27dd3ad7 复盘）：三发 5 秒视频里两发撞
`host_ram_insufficient`（dit pageable 需 ~19996 MiB、物理仅 ~16 GiB 空闲，让卡后
仍差 ~3.8 GiB）。**物理空闲低可能跑得慢，但不应该是失败的理由**——Windows 页文件
兜底，pageable 放不下 = 溢页变慢，不是装不下；本机实测 commit 空闲 33.6 GiB ≫ 模型
19.5 GiB，连提交都够，旧判据拒得没有道理。

**落点**（`engine/src/neolab/core/session.py`，`_host_ram_check` / `_host_ram_gate`）：
D4 准入翻两轴——
1. **物理轴 = advisory，永不拒**：可用物理 < est 落 `host_paged`（页文件兜底、慢账），
   ≥ est 但 < est + 底线照旧 `host_tight`；两者只落 `stream_decisions` + 策略行，不抬错。
2. **commit 轴 = 硬底**：commit 空闲 < est（连提交都不够 = 真放不下）才
   `host_ram_insufficient` 显式失败（「不静默 OOM」的底线保留）；commit 读不到 =
   硬底不判（不猜，同 pin 口径）。`host_fail` 语义随之翻正：只标 commit 尽。
3. **闸语义随翻**：paged / commit 尽都先让一次卡（有驻留才让，`host_ram_gate` 落账）
   腾余量复测；只有 commit 尽仍不足才抬错。错误消息与 `details` 补 commit 读数。

Studio 侧一行未动：`llm_window` 全卸载照旧（先腾内存少溢页）、agent 规则 6 与
`studio_session_unload` 照旧（commit 尽时仍是正解）；`family_fit` 徽标本就是引导参考。

判据：`test_host_ram_decision.py` 翻两轴重写（物理短 advisory / commit 读不到 /
paged 策略行 / 闸 paged 放行等 +4）；engine fast lane **1131 passed**——2 failed 为
`test_engine_families.py` 吃 `minimax_h3_ref2va_int8_convrot.safetensors` 的存量环境账
（该件已改名 `*_pruned_*`，不在本机，与本改无关）。引擎已经 `/studio/engine/restart`
带新判据（health ok、vram_free ~21.6 GiB）。

## 2026-12-23 · Agent 生成腿四修：批量位、产物命名、XML tool-call 壳、种子滚算

**用户口径**（会话 68af8946 / 运行 bbe8f80c 复盘）：三发 5 秒视频账面「成功」，实际
**互相覆盖**——缺省 seed=0 + 同几何 = 同名，五发落进同一个
`engine_minimax_h3_832x480x124_0.mp4` 只剩最后一发，中途出处内嵌还撞过 WinError 5
（文件被占着锁）；agent 又对已成功的发次反复重投（`studio_artifact_request` 两发解不出
XML 壳 → 纠错重试丢原意图 → 漂去重投生成发）。用户定案：**产物名带时间避免覆盖、
文件名可由参数指定（缺省走默认名）**；同家族多发**一个窗口内按队列批量**（串行，
避免卸载来回）；**出图也支持批量**。

**落点**：
1. **产物命名（engine）**：`core/outnames.py` —— 默认名带 `YYYYMMDD-HHMMSS` 时间戳段 +
   同秒撞名递增 `_2`/`_3`（video mp4 / image png 已挂；latents sidecar 名字保持稳定，
   perf 脚本按它 glob）。请求契约加 `out_name`（图 / 视频两家都认，`check_out_name`
   只收纯文件名——路径分隔符 / 遍历 = `request_invalid`；缺扩展名补默认名的；显式点名
   优先）。CLI `--out-name`、`docs/engine_api.md` 同步。
2. **批量位（host）**：`studio_gen_video_batch` / `studio_gen_image_batch` 共用一条公共腿
   `runBatchGen`（prompts[] 1..8 发 + 共享参数展开链与单发逐字一致）：窗口只开一次 →
   全部入引擎串行队列（无上限、第二发达队列即排队；yield watch 有队列不释放 → 会话全程
   保温，发与发之间不反复装权重、不卸载 Strata）→ 回 `job_ids[]` → 循环串行轮到终态
   （进度 / 取消 / 窗口收账逐发照旧）。取消补漏：`cancelAgentRun` 只取消在飞那一发，
   批量排队中的余发在生成腿里一并尽力取消（不留半批烧队列）。系统规则 3 加「批量位 +
   重投前先查已有产物」。
3. **XML tool-call 壳（host）**：`parseAction` 加 `parseToolCallXml` —— Qwen 系漂移形
   `<tool_call><function=NAME><parameter=K> V </parameter>…` 直解（参数值先试 JSON、
   解不动留字符串；JSON 动作形优先），不再白烧纠错步、不再重试丢意图。
4. **种子滚算（host）**：`applySeedRoll` —— seed 缺 / ≤0 = 「不固定」（与前端 rollSeed
   同口径）：宿主发出前滚一颗真种子（引擎缺省 0，0 直发 = 同 seed 同几何覆盖彼此；
   预设库注释原写「引擎落随机」，实际引擎缺省 0——口径就断在这）。钉 >0 原样透传
   （复现那条路不动）。

UI 侧未动（out_name / 批量是 agent 工具面；页面出图早有客户端 rollSeed）。

判据：engine fast lane **1141 passed**（2 failed 仍为上述存量环境账；`test_outnames.py`
+8：时间戳 / 递增 / 显式名 / 纯文件名执法 / 两契约认字段）；host `npm test` **586 全绿**
+ `tsc --noEmit` 干净（注册表 52 枚、批量闸、种子滚算、XML 壳、批量生成腿串行轮询）。
活体：服务重建重启（8765 / 5173 在听、引擎 ready），dry-run 实测 `out_name="a/b.mp4"`
→ `request_invalid`、点名合法 → 200 解析账。

## 2026-12-23 · 批量位采用引导 + 视频页续接记录重复查询

**用户反馈**（运行 9c83bd5e）：复跑成功出片，XML 壳直解、`out_name` 生效、三发各自命名——
但**没走批量位**：模型沿用旧会话历史逐发手投 `studio_gen_video`（三遍窗口卸载来回 +
三遍引擎冷装权重：第三发 `load.dit_load` 22.3s / 全程 102s，pin 预算还被挤到
`bound_limit=physical`、`pinned_bytes=0` 全退化）。另发现视频页 10 秒心跳每拍整批重问
`/engine/continuation/record`（每 tick 白烧 4+ 发请求，引擎日志全是轮询流水）。

**落点**：
1. **批量引导（host）**：规则 3 升级为「同家族同参数多发（只换提示词）**必须**走批量位」
   并带实测开销账（逐发手投 = 每发一遍卸载来回 + 冷装权重，白烧 30 秒～1 分钟）；
   `studio_gen_video` / `studio_gen_image` 单发工具描述互指各自批量位——模型选工具时
   读描述，单发描述里的指针是离决策点最近的引导。历史偏置（旧会话里全是逐发手投）
   治不好，新会话 + 双引导压过去。
2. **视频页（web）**：`mergeNewResults` 只对「还有没铺过的新名字」的批查续接记录
   （`pendingAt` 过滤 + 下标映射回 `contAt`）；已铺过的旧名不再重问——10 秒心跳归零
   请求，新成片照铺、行为不变。

**判据**：host `npm test` 586 全绿 + `tsc --noEmit` 干净；web `tsc --noEmit` 干净；
服务重建重启。日志 GET 心跳落盘刷屏是 2026-12-16 既定口径（进盘不进环、「出事翻得回
请求流水」），本次不动；要压另议。

## 2026-12-23 · 窗口恢复前主动释放引擎驻留（交接班从赛跑改显式顺序）

**用户口径**：llm window load 之前是不是该主动先卸载 neolab 引擎的模型？——该。此前
交接是纯赛跑：收窗后引擎靠反应式让卡（idle yield-watch，1s 轮询）追 Strata 预热，
preheat 已开始抢显存引擎才让——实测 09:28:14 才让出 5 GiB 显存 + 5.5 GiB 宿主内存
（09:28:19 preheat 完成）；引擎驻留再大一点，装载当场被撞翻。

**落点**（host）：
1. `engine_link.releaseEngineResidency(handle)`：三条不拦路判据——引擎没就绪 / 没地址
   = 不放；有作业在队/在跑 = 不动（不砸在飞作业，引擎 yield-watch 兜底）；调用失败 =
   静默 false。成功 = `POST /engine/session/unload`（显存 + 宿主内存全放）。
2. `LlmWindowManager.setEngineRelease(fn)` 注入缝 + `restore()` 接线：**只在全卸载档**
   （unload，proactive 与 fire-and-forget 预热两分支都接）先 await 释放、再载回 LLM；
   elastic 档不接（与驻留共存是设计语义——elastic 只还 reserve）；off 档无恢复步。
   释放失败 / 没注入 = 静默跳过（yield-watch 照旧兜底），不堵恢复。
3. `host.ts` 组装根接 `sharedManager.setEngineRelease`（调用时读 handle.base——重启
   换端口不换句柄对象）。

**判据**：host `npm test` **589 全绿**（+3：释放-在-载回顺序 / elastic 不释放 /
释放失败不堵恢复）+ `tsc --noEmit` 干净；服务重建重启。附带收益：批量收窗后引擎驻留
是显式让出，不是被 Strata 装载挤让。

## 2026-12-23 · 批量窗收账闸：兄弟作业还活着不恢复（第二发不再裸跑）

**用户观察**（验证运行 ca318792 / 任务卡）：批量位确实被采用（一次
`studio_gen_video_batch` 三发、产物各自命名 `h3_480p_trio/_2/_3.mp4`），但**第二发比
第一发还慢**（455s vs 120s）且**也装载了权重**。

**根因**（引擎 + 窗口日志对账）：`track()` 只绑不计数——开窗后 inFlight=1，第一发
终态即归零触发恢复：窗早收（10:17:10 收窗 → 10:17:43 Strata 预热载回卡上），第二、
三发裸跑在已载回的 Strata 上：显存被挤（DiT 19.9 GiB 提不上卡）、宿主内存被挤（溢
页）、VAE/DiT 还得重装——慢与装载同根。批量队列本身是对的（第二发 queue=120s，
第一发终态即起）。

**落点**（`llm_window.ts`，D 型闸）：加 `jobStatus` 逐发终态明账；`closeJob` /
`release` 加 `drained()` 闸——窗里还有非终态的兄弟作业就不恢复，窗等全部 bound 作业
终态才收（观察缺席由 jobs 轮询路补账，自愈）；恢复后 `jobStatus` 清空。单发 / 并发 /
手动收账口径不变（闸只加「兄弟活着不恢复」一条）。引擎驻留恢复前释放闸同轮生效且
判据正确（10:17:10 `released=false` = 有在飞作业不动）；修复后恢复落在末发之后，
释放闸应为 `released=true`。

**判据**：host `npm test` **590 全绿**（+1：兄弟活着第一发终态不恢复、全终态才恢复）
+ `tsc --noEmit` 干净；服务重建重启。对照复测预期：第二/三发 ≈ 第一发（各 ~2 分钟，
会话保温、无挤撞）。

## 2026-12-23 · 批量退化根因修：K 单口径 + 宿主内存紧时 cpu 驻留降 off

**用户观察**（对照运行 c41c1719）：第二发比第一发慢（120.9s vs 94.8s，step 12.6s vs
5.9s）、峰值更高（23.5 vs 21.3 GiB）、第三发直接 `vram_oom`（sampling 期 CUDA OOM）。

**根因对账**（作业快照 + 引擎日志）：
1. **K 单口径分裂**：装载路 `rebalance(budget − root − lora)`、复用路 `rebalance(budget)`
   —— 第二发 K 跳 43→49（同预算 18324），峰值顶到 23.5/24.4 卡顶、激活没头寸 → step
   抖 thrash、第三发 OOM。
2. **宿主内存被挤干**：Strata 工作集卸载不还（~30 GiB）+ CPU 常驻副本 19.5 GiB → 宿主
   只剩 ~1.5 GiB → 第二发流式块踩溢页（step 翻倍）、pin 退化 `bound_limit=physical`。

**落点**：
1. `parts/h3/dit.py`：控制器记 `root_mib`（名字口径与装载路 block_holders 一致）+
   `lora_reserve_mib`；`rebalance` 内部扣减两者——装载/复用两路共用单口径。
   `families/minimaxh3.py`：attach 后设 `ctl.lora_reserve_mib`；装载路改传原始预算
   （扣减进控制器内部）。
2. `core/session.py`：`HOST_CPU_PARK_MIN_MIB=4096` + `_host_ram_critically_tight()`；
   `_keep_role_impl` 的 cpu 常驻遇宿主内存紧降 off（换一次磁盘重读换头寸；策略行
   want/mode 不一致即降级证据）。宿主内存宽时 cpu 常驻照旧（暖复用不废）。

**判据**：engine fast lane **1141 passed**（2 failed 为存量环境账：改名权重件不在本机）；
引擎重启带新判据（health ok、vram_free 22.8 GiB）。预期对照：三发 K 一致（~43）、峰值
~21.3 留头寸；宿主紧时第二/三发走磁盘重读路，不再溢页抖或 OOM。

**对照复测（运行 98b0ff57，修后）**：三发全成——98.0s / 80.7s / 64.6s，K 一致 43/52，
峰值 21.8 / 21.3 / 21.8 GiB（修前第二发 23.5 顶卡顶），step 4.9~5.9s 无抖；单窗到底
（10:59:47 开 → 11:03:52 收、`released=true`、11:04:14 preheat 回）。修前对照（c41c1719）：
94.8 / 120.9 / vram_oom。

## 2026-12-23 · 交互闸收口 race：inFlight=0 且窗开 = 放行

**现象**（运行 98b0ff57 终态 failed）：批量三发全成、产物齐，但 s4 的 LLM 调用撞
`llm_window_open`——末发终态后循环立即进下一步，恢复（引擎驻留释放 ~2s）在途、窗仍「开」，
闸按 modeUsed=unload 拦死。

**落点**（`llm_window.ts` llmInteractionGuard）：state 加 `inFlight` 判据——inFlight=0 且
窗还开 = 恢复收口期（作业全终态、卡上没引擎作业可抢）→ 放行；inFlight>0 照旧拦。
sharedManager.state 本就带 inFlight，app 接线不动。

**判据**：host `npm test` **592 全绿**（+2：收口期放行 / 在飞照旧拦）+ `tsc --noEmit`
干净；服务重建重启。

## 2026-12-24 · 导演故事板设计定稿：故事板主线先做，导演台后置走扩展

**调研**：LibTV（libtv.com）首页 bundle 内嵌 i18n 字典 + `/blender` 插件页。结论：LibTV
**没有导演页**——镜头列表以画布**分镜组**形态存在（脚本节点 → 分镜图组 ≤25 宫格 → 批量出图 →
视频组批量出片；逐镜头缺件校验、只补失败、脚本持久关联），成片合成在剪辑器；全库唯一的
「时间线」在**导演台节点**里，是 Three.js 浏览器内 3D 舞台的动画时间线（轨道/关键帧/机位轨迹/
速度曲线/陀螺仪动捕），Blender 只是插件式内容管线（「在 Blender 内完成白模视频，一键导出到
LibTV 创作成片」），时间线不驱动 Blender。

**决策**：① 故事板主线先做（想法 → 结构化镜头表 → 配方段 → 逐段出片 → 装配），导演页
Board-first（§20 的 68px 时间轴降级为排序+预览带）；② 导演台以后走扩展机制（姿势扩展同谱系），
可能结合 Blender；③ 装配不做剪辑器（E1 连续性 / ffmpeg 接缝）。

**落点**：设计计划 `director-storyboard.md`（临时，落 kilo plans：LibTV 证据、现状盘点、
`storyboard_shots` 任务档、段卡板 + 生成坞明账、画布「落成配方」桥、P0-P4 分期）。顺手记
两处写侧缺口：`saveRecipe` 不落 `identity_images`（`directorSpec` 读它但写侧丢）、没有
「清空结果」路由。未动代码。

## 2026-12-24 · 导演故事板改形：不做导演页，落画布故事板节点

**决策**（用户定夺，推翻同日上一条的决策②）：neolab 不增导演页——挨着出片页容易混淆；
故事板台直接落**画布节点**（LibTV 也是画布中心：脚本 → 分镜组 → 批量，没有导演页，唯一的
时间线在 3D 导演台里）。§20 导演页规格冻结，配方数据模型降级为故事板节点的存取桥。

**落点**：`.kilo/plans/1798082960701-director-storyboard.md` 修订——故事板节点 = 镜头板
（`metadata.shots` 镜头行：分镜图 / 视频 / 批量明账 / 只补失败 / 逐行创建生图节点 / cont
续接），决策表 §0 五条、设计 §3.2-3.4、分期 §5、判据 §6 全改画布路。同轮补 agent 支持
（新增 §3.5）：49 枚工具盘点——画布四枚 / 配方三枚（无 load）/ 生成批量两枚 / 预览 / 媒体
五枚全在、**LLM 零枚**；补法 = 非 stream 路由 `POST /studio/llm/storyboard` + 工具
`studio_storyboard_shots` 与 `studio_recipes_load` 两枚同构；两腿一契约（UI 走 stream、agent
走非 stream + 批量工具 + canvas_save），shots 契约共用、解析 parity 判据；流程剧本
`storyboard_craft`（P2），P4 一键成片 = 它在 agent 循环里跑。未动代码。

## 2026-12-24 · 故事板节点 P0：LLM 镜头表落画布（host + web 两腿）

**落点**（`.kilo/plans/1798082960701-director-storyboard.md` §3.1/3.2 的 P0 期）：

- **host**：`llm.ts` 加 `storyboard_shots` 任务档（STORYBOARD_SHOTS_SYSTEM 结构档：JSON
  镜头表）+ `parseStoryboardShots`（围栏 / 前言容忍、坏行跳过、size 枚举落空、duration 钳
  1-3600、超 32 行截断、一条不剩显式 llm_storyboard_invalid）；路由
  `POST /studio/llm/storyboard`（非流式，agent 腿）；工具 `studio_storyboard_shots`
  （第 53 枚，与路由同构；LlmError 同码转抛 AgentToolError——mcp 那层只接 AgentToolError，
  别的掀桌）。
- **web**：`lib/storyboard.ts`（同口径第二份解析器，parity fixture 与 host 共用）；
  `canvas-store.ts`（storyboard 行：标题故事板 / 360×480 / menu:true，RUN_LABELS.storyboard，
  runKind 加 storyboard，UNIMPLEMENTED_RUNS 摘掉，ADD_MENU 落一行，metadata.shots/shotsRaw，
  nodeShots）；`gen.ts`（故事板腿：inputs 正文 → `studio.llmStream` 收帧 → 解析 → 写回
  metadata.shots + shotsRaw 取证，AbortController 取消，闸只认 LLM 密钥，controls 无胶囊、
  warm 不进炉）；`nodes.ts`（nodeStoryboard 卡面：运行钮 + 状态行 + 行列表，chips + 正文框 +
  缩略位）；`page.ts` onShotText（与 onText 同一打字堆栈）；styles.css ns-canvas-sb* 一套；
  llm-view 六条任务名；engine.ts llmStoryboard 包装。
- **i18n**：新串 15 枚；i18n.test 的 EXEMPT 加 `lib/storyboard.ts`——景别词表是数据契约
  （恒中文：字典里 特写/中景/远景 已有英译，包 t() 会让 EN 档匹配全断），错误消息是取证
  文案（与 host 的 LlmError 同族）。

**踩到的两个坑**：① edit 的模糊匹配吞了一行——cleanConfig 测试的 oldString 把期望值按注释
「出厂档」猜写成厂 URL，原文是 `x/api/v1`，全套红才暴露，改回；② llmStream 挂在 studio
对象（M6 迁移层）上，不在 engine 上。

**判据**：host `npm test` **606 全绿**（+3：解析形状闸 / 任务档并存 / 工具-路由同码）+
`tsc --noEmit` 干净；web `test:js` **全绿**（storyboard 6 条 + canvas / llm / i18n 同轮改）+
`tsc --noEmit` 干净 + `vite build` 干净。

**没做**（P1）：行级 [图]/[片]、批量明账、只补失败、cont 续接、行 ⋯ 菜单、逐行创建生图
节点；镜头板卡面已立，出图出片两条腿下一期。

## 2026-12-24 · llm.ts 任务层拆出：llm-tasks.ts（系统位 + 解析）

**现象**：llm.ts 1601 行，每加一条任务系统位与回文解析都往里长（镜头表档刚塞进去 ~70 行）。

**拆法**：新 `host/src/core/llm-tasks.ts`（160 行）——五条系统位模板（ENHANCE / REVERSE /
VIDEO_REVERSE / STORYBOARD / STORYBOARD_SHOTS）+ TASK_SYSTEMS + `systemFor` + 镜头表解析
（`parseStoryboardShots` / SHOT_SIZES / SHOTS_MAX）+ 反推语言位（`REVERSE_LANGS` /
`REVERSE_LANG_NOTES` / `normalizeReverseLang` / `reverseSystem`）。`buildMessages` / 旁车 /
抽帧 / 请求体留 llm.ts（1601 → 1463）。

**口径**：依赖单向（llm-tasks → llm 的 `LlmError`），llm.ts 不回看、不重导出——消费方
（plugins/llm.ts、agent/tools.ts）各自认两个名字；`reverseVideoUserText` 被 llm.ts 里的
`reverseInputs` 调着，留原地，语言位检查内联（`=== 'en'` 与 normalizeReverseLang 同口径，
不为这一格回看）。

**落点**：`tests/llm-tasks.test.ts` 新立（3 条：系统位装配 / 镜头表形状闸 / 语言位）；
llm.test.ts 的两条与混合测试的 systemFor 部分搬出。host `npm test` **607 全绿**（46 文件）+
`tsc --noEmit` 干净。

## 2026-12-24 · 任务层拆出：llm-tasks.ts（系统位 + 解析 + 反推素材面；llm.ts 1601 → 1190）

**现象**：llm.ts 1601 行，每加一条任务系统位与回文解析都往里长（镜头表档刚塞进去 ~70 行）；
反推素材面那一簇（旁车缓存 / 抽帧 / 入参装配）也全在里面。

**拆法**：新 `host/src/core/llm-tasks.ts`（441 行）——① 系统位模板 ×5 + TASK_SYSTEMS +
`systemFor`；② 镜头表解析（`parseStoryboardShots` / SHOT_SIZES / SHOTS_MAX）；③ 反推语言位
（`REVERSE_LANGS` / `REVERSE_LANG_NOTES` / `normalizeReverseLang` / `reverseSystem`）；
④ 反推素材面（旁车四件 / 帧五件 / `reverseInputs` / `reverseModelOf` / `resolveMedia` /
`mediaOf` + `VIDEO_*` 常量 + 私有 isFile / readTextLenient）。`imageDataUrl` / `IMAGE_LONG_EDGE`
是 agent 循环 deps 也在用的公共件，留 llm.ts。llm.ts 去掉 cloud / files / media / preview /
pyRound 五枚 import（连带 fs / execFile / promisify）。

**口径**：依赖单向 llm-tasks → llm，llm.ts 不回看、不重导出；消费方（plugins/llm.ts、
agent/tools.ts、tests）各自认名字。反推素材面先单拆过一版 llm-reverse.ts（285 行），tasks
才 160 行、两份同属任务层，同日并回一份（用户定夺：少一个名字）。

**落点**：`tests/llm-tasks.test.ts` 新立（3 条：系统位装配 / 镜头表形状闸 / 语言位）；
llm.test.ts 加 `rev` 命名空间（指 llm-tasks，任务层里的反推那一截；五个测试块引用改 rev.*）。
host `npm test` **607 全绿**（46 文件）+ `tsc --noEmit` 干净。

## 2026-12-24 · 故事板链端到端测试立起：五条腿，进程内宿主 + 假 LLM 端点

**背景**：故事板链只有纯逻辑判据（test:js / llm-tasks.test）与源码契约，缺「真跑一遍」的
端到端。E2E 家底盘点：vitest 进程内宿主（createStudioHost + 临时数据根 + inject，不占端口）、
Python 真进程 smoke（e2e_continuation_chain / smoke_agent）、无 Playwright（浏览器层靠源码
契约兜）。

**关键缝**：loop.ts 的 `__setLoopDeps` 测试缝 + `chatScript / toolCall / finishAction`
脚本化大脑（agent_loop.test 现成）；工具内部的 chat 打本地假端点（配置档 base_url 指它）
——零真模型、零引擎。

**落点**：`tests/storyboard_e2e.test.ts` 新立（5 条，1.4s）：
1. 非流式路由：假端点 JSON → shots 归一；散文 → 显式 llm_storyboard_invalid；
2. SSE 路由（UI 腿进料）：收帧累计 → 解析 → 与非流式腿逐位一致；
3. 画布往返：POST project（文本 + 故事板节点 + 连线 + shots）→ GET 读回，shots /
   shotsRaw / 连线逐位落盘 + 列表认得出；
4. MCP 工具：studio_storyboard_shots 回 items；canvas_save（写闸 config.update 打开）→
   project 读回；
5. agent 会话全路径：脚本化大脑 storyboard_shots → canvas_save → finish → succeeded →
   画布有 shots + 会话日志序列（goal / action / tool_result ×3）+ 步骤账两枚 tool_call +
   审计账两枚工具（readAudit entries）。

**顺手修**：smoke_agent.py 的 EXPECT_TOOLS 缺 4 枚（storyboard_shots / image_batch /
video_batch / gen_preview，注册表 49 → 53），docstring 计数 48 → 53；GET canvas/project
回 `{success, project}` 包一层，E2E 读侧跟着（首跑三条红就是它）。

**判据**：host `npm test` **612 全绿**（47 文件，+5）+ `tsc --noEmit` 干净。

**边界**：浏览器层（节点按钮真按下去）无 Playwright，维持 test:js 源码契约 + 纯逻辑判据
兜着；Python 真进程 smoke（真 key、内容非确定、只校形状）等 P1 出图出片腿落地时再配。

## 2026-12-24 · 故事板真进程端对端验证：smoke_storyboard.py（十七查两跑全绿）

**背景**：故事板链的端对端只有进程内一档（storyboard_e2e.test.ts 五腿，vitest inject
不占端口）与纯逻辑判据，缺「真子进程 + 真线上」的一遍。同日 P0 落点全量验证轮：
host 612 / web test:js / 双 typecheck / vite build 全绿之后，补真进程 smoke 把链再走一遍。

**落点**：`studio/scripts/smoke_storyboard.py` 新立（纯 stdlib、控制台 ASCII、退出码 =
红数）。自足三件：① 临时数据根（`--data-dir`，用户配置零污染，llm_config 指假端点）；
② 假 OpenAI 兼容端点（threaded http.server 随机端口）：系统位含「拆成镜头表」→ canned
镜头表（散文开关供显式拒腿），其余（agent 循环 chat）→ 脚本化动作队列
（storyboard_shots → canvas_save → finish），GET models / tags → 模型清单（视觉探测腿）；
③ host 子进程（`node dist/host.js --port 随机 --listen loopback --no-handoff --data-dir 临时根`，
stdout 排空线程 + 失败印日志尾；teardown `taskkill /T /F` 连引擎子进程一起收）。
十七查与 storyboard_e2e 同五腿、跨真进程边界（HTTP + MCP 真线）：L0 host 就绪；
L1 非流式路由（shots 归一 / usage 明账 / 散文 → 400 llm_storyboard_invalid）；
L2 SSE 路由（收帧累计 → 与非流式腿逐位一致 → 契约形状）；L3 画布往返（存 → 读回
shots / shotsRaw / 连线 → 列表认得出）；L4 MCP（握手 / tools=list 五十三枚 /
storyboard_shots 回 items / 写闸开合 / canvas_save → 读回）；L5 agent 全路径
（201 发起 → 轮询到终态 succeeded → summary 明账 → 画布 shots → 会话日志六条序 →
步骤账两枚 tool_call → 审计账两枚工具 × MCP 与循环两腿 → 闸收）。

**踩到的坑**：GET /studio/agent/runs/:id 回 `{run, steps}` 包一层（进程内判据直读
agentRuns.getRun 看不见这层形状差）——首跑 L5.2 / L5.3 两枚红，而画布 / 日志 / 审计
三处已绿，说明运行真完成了、只是读侧形状错；顺手把 steps 也收进判据（L5.3b）。

**判据**：host `npm test` **612 全绿**（47 文件，storyboard_e2e 五腿 608ms）+
`tsc --noEmit` 干净；web `tsc --noEmit` + `test:js` 全绿（storyboard 6 + canvas 95 +
llm 33 同轮）+ `vite build` 干净；`smoke_storyboard.py` **exit 0**（十七查，两跑稳定，
无孤儿子进程、临时根收掉）。

**边界**：引擎子进程不在验证面（host 照起、链不碰它，taskkill 收走）；浏览器层维持
test:js 源码契约 + 纯逻辑判据；真 key 真模型那档（内容非确定、只校形状）仍等 P1
出图出片腿落地时再配。

## 2026-12-24 · 故事板浏览器档端对端：smoke_storyboard_browser.mjs（真进程 + Playwright + 真 LLM）

**背景**：端对端前两档都还「假」：进程内 vitest（inject 不占端口）与 smoke_storyboard.py
（真进程但假 LLM 端点、脚本化大脑）。缺最后一档：**真浏览器里真按下去、真模型真拆出来**
—— 上一条留给「P1 落地再配」的真 key 真模型档（内容非确定、只校形状）这轮一并补上。

**工具底座**：playwright 1.66.1 进 studio/web devDep（脚本仍住 scripts/，createRequire
借 web/node_modules）；chromium-1260 进本机浏览器缓存（npx playwright install chromium）。

**落点** `studio/scripts/smoke_storyboard_browser.mjs`（十五查，退出码 = 红数）：自足 ——
临时数据根 + 真 LLM 档（用户 llm_config.json 的本机 Strata 档，max_tokens 抬 8192：
thinking 也吃这个额度，2048 有截断镜头表的风险）；host 真子进程（--data-dir / --no-handoff）；
画布先经 API 铺好（文本 + 故事板 + 连线 —— 画布页起手自动打开最近一张）；写闸走 API 打开；
浏览器 context 钉 locale zh-CN + 整程录屏。两腿：
L1 画布腿 —— 故事板节点运行钮真按下：SSE 收帧 → 解析 → 行列表上屏（≥1 行、每行正文非空、
时长 chip），状态行报数，API 读回 shots 与行数对账（三跑 14 / 13 / 12 镜 —— 真模型非确定，
只校形状）；
L2 Agent 腿 —— composer 填目标 → 真大脑：storyboard_shots → canvas_list/get 摸形状 →
canvas_save 新工程 → canvas_get 回读校验 → finish；运行记录 succeeded + 摘要、新画布故事板
节点带 shots、写闸收回。五处截图 + 录屏。

**踩到的三个坑**（都是浏览器档独有）：① GET canvas/project 回 `{success, project}` 包一层，
L2.4 首跑忘内层红；② **状态 chip 是悬空节点** —— views/agent.ts 的 statusChip 只创建、被
setStatus 写，从没 appendChild 过：运行中 / 已完成那枚徽标上不了屏，L2.1 的 chip 等待白轮
480s（当时屏上唯一终态信号是完成卡与运行钮回发起形）；③ 浏览器报 en-US → 界面切英文档
（已完成→Done、发起→Start，detectLang 看 navigator.language），中文词判据全 miss。

**顺手修产品一处**：② = `runBar.append(statusChip, runBtn)` 一行（04 截图运行栏「运行中」
上屏）；③ = context 钉 locale zh-CN + 判据中英双认。

**判据**：`smoke_storyboard_browser.mjs` **exit 0**（十五查：L1 12 镜上屏且对账、L2 新画布
「ramen 故事板」12 镜落盘）；截图 + 录屏在 scripts/tmp/sb-browser/；web `test:js` 复跑全绿
（chip 修同轮）+ tsc + vite build 干净。

**边界**：这脚本是手跑档（要真 host + 真 LLM + 浏览器缓存，不进 test:js 闸清单）；假端点档
smoke_storyboard.py 留作轻量档（零真模型零浏览器）；DOM 判据全走类名 + 页内
waitForFunction，没有 page-object 式逐层断言。

## 2026-12-24 · 故事板 P1 + P2：行级 [图]/[片] + 批量明账 + 配方桥（行菜单 / 创建生图节点 / 存为·载入配方）

**背景**：P0 把镜头表落上了画布（运行钮 → SSE → metadata.shots），但行只是能看的列表。
P1 = 行能跑：每行 [分镜图] / [片] 钮 + ⋯ 行菜单（插入 / 移动 / 时长 / 模式钉 / 续接 /
创建生图节点 / 删除）+ 节点坞（全部图 / 全部片 / 只补失败 / 存为配方 / 载入配方 + 明账）。
P2 = 配方桥：整份镜头表落一条 video_director 配方（行 → 段，首帧 / 行参考复制进 assets/），
director_spec 读回落行；agent 侧第 54 枚工具 studio_recipes_load（与 director_spec 路由同构）。

**落点**（web）：
- `lib/storyboard.ts`：`shotPrompt`（景别 · 运镜。plot，host fromStoryboard 同口径）+
  `shotFrames`（17n+5 帧网格，n = ceil((sec·fps−5)/17)，至少一段）。
- `views/canvas/gen.ts`：行级运行 —— `rowRuns` 状态表按 `nodeId:index` 记（settled 是批量腿
  的等待把手）；`runShot`（prompt = shotPrompt，家族 = 节点镜像或家族表头一个，片腿
  first_frame = 行 frame 磁盘路径 / frames = 帧网格 / 续接领上一行 contRecord，没记录显式拒）；
  `runBatch`（全部图 / 全部片 / 只补失败：无 frame → 图、有 frame 无 video → 片、有 video → 跳，
  串行按行过引擎队列）；`trackRow` / `writeRow`（结果写回 shots[i].frame/video + 续接记录 ——
  行就是落点，不是下游节点）；`stop` / `stopAll` 连坐行级。
- `views/canvas/nodes.ts`：行面（序号 + 景别 / 运镜 / 时长 / 续接 / 失败 chip + 正文 textarea +
  [分镜图] / [片] / ⋯ + 缩略位）；坞（明账 `{0} 行 · {1} 有首帧 · {2} 缺首帧` + 五枚钮）；
  行菜单（九项，面板挂 body，与 .ns-menu 同口径）。
- `views/canvas/page.ts`：`onShotAction` 接十一个动作词（节点级配方桥两枚 + 行级九枚）；
  `promptText`（与改名面板同口径：Enter / 确定交回，Esc / 遮罩取消）；`saveRecipeFromNode` /
  `loadRecipeIntoNode`（桥）；`createShotGenNode`（提示词文本节点 + 生成节点接一起，家族跟板节点）。
- `engine.ts`：`recipesFromStoryboard` 包装；`styles.css` 九枚类（acts / act / chip-cont /
  chip-bad / dock / ledger / dock-btn / menu / menu-item）；`i18n-en.ts` 31 条新项（字典 2167）。

**落点**（host）：
- `core/recipes.ts`：`fromStoryboard`（逐行段：prompt = shotPromptOf、时长钳、mode 认
  DIRECTOR_MODES、首帧 resolveId → 复制进 assets/ → first_frame、行参考图去重 → identity_images
  ≤ 4；plot 空的行跳过 —— 与 web 解析器同据；帧不在盘上落纯文本段 —— 与 directorSpec 的 resolve
  同一容忍）+ `normalizeIdentity`（saveRecipe 落 identity_images —— directorSpec 读得回、写侧
   previously 丢的那道缝补上）。
- `plugins/recipes.ts`：`POST /studio/recipes/from-storyboard`（201，RecipeError →
  recipes_save_rejected）。
- `core/agent/tools.ts`：第 54 枚工具 `studio_recipes_load`（与 director_spec 同构，
  RecipeError → AgentToolError('recipes_spec_rejected')）。

**判据**：host `npm test` **616 全绿**（47 文件：recipes.test +3 枚 fromStoryboard 腿、
storyboard_e2e + 腿 6 配方桥（from-storyboard → director_spec → MCP 同构）、agent_tools
54 枚）+ `tsc --noEmit` 干净；web `test:js` 全绿（canvas 96：新行级运行契约一条；storyboard
8：shotPrompt + shotFrames；i18n 2167 全覆盖）+ `tsc --noEmit` + `vite build` 干净；
smoke_agent.py / smoke_storyboard.py 工具数同步 54。

**踩到的坑**：① 行的跳过判据原看 shotPromptOf 的输出 —— plot 空但有景别的行拼出「景别。」
是 truthy 混进来；改按 plot 空跳（与 web 解析器同据）。② directorSpec 不幂等：两发各自把
assets/ 复制进 input/，uniquePath 给第二发追加序号（f1.png → f1_1.png）—— MCP 同构判据
ref_input 看形状不看这一位。③ icons.ts 没有 arrow-down（只有 arrow-up / arrow-up-down），
下移菜单项落 arrow-up-down。

**边界**：行级状态住 gen.ts 闭包表（不落盘，切页即失 —— 行结果本身在 metadata.shots）；
续接记录领上一行的引擎账 metrics.continuation_record.id；模式钉四值（t2v / i2v / fl2v / r2v，
host 侧再认 DIRECTOR_MODES 七值白名单）；配方桥单向（故事板 → 配方），配方 → 故事板走
director_spec 段表倒映射（prompt → plot、ref_input → frame、mode 带回）。

## 2026-12-24 · 故事板 P2 收尾：技能 storyboard_craft + caps 自述对账（导演页 → 故事板节点）

**背景**：P2 清单里还差两条 —— 流程剧本技能 `storyboard_craft`（§3.5 明列，同
`gen_preset_craft` 手法）与 §6 末条的 caps 自述对账（冻结口径：导演页自述挪到故事板
节点闸门）。P3（E1 parity → 首尾帧链）与 P4（一键成片 + 导演台扩展）本就是后置。

**技能** `studio/skills/presets/storyboard_craft/skill.md`（task 类、只读）：八节 ——
自检（caps / models / canvas_list）→ 拆镜头（studio_storyboard_shots，坏形状显式拒不
回落散文）→ 落画布（canvas_get/save，shots + shotsRaw）→ 预检（studio_gen_preview，
17n+5 帧网格，frames_invalid 原码）→ 分镜图批量（studio_gen_image_batch ≤8/发）→
成片逐行（first_frame 批共享 → 行首帧各不同拆逐行 studio_gen_video detach；续接带
上一行 continue_from 记录）→ 配方桥（recipes_save → recipes_load 读回 spec）→ 纪律
（错误码原样回喂、读类不进审计、写侧 canvas_save / recipes_save 总闸）。

**caps 对账**（`core/caps.ts` 两行）：「引擎无视频家族：导演页与出视频页自述不可用」→
「故事板节点与出视频页自述不可用」；「视频家族未验收首/尾帧锚点：导演页首尾帧控件不出」→
「故事板节点 [片] 腿与出视频页首尾帧档不出」。caps.test 只认冒号前缀（「视频家族未验收
首/尾帧锚点」），两行改后判据照绿。

**判据**：host `npm test` **616 全绿**（skills.test 守门扩成两枚剧本循环；caps.test 同轮）+
`tsc --noEmit` 干净。web 无改动（caps 文案是 host 侧，不进 i18n 闸）。

**边界**：剧本只能引导不能执法（硬契约全在工具里）；`storyboard_craft` 进 agent 循环跑
= P4 的一键成片，不另写编排器。

## 2026-12-24 · 故事板 P3：E1 文档面（spike 规格 + engine_api 续接链）+ 尾帧链锚点

**背景**：P3 = 「E1 parity（引擎仓库 spike）→ 首尾帧链 + 真连续性」。盘点发现 E1 **已在
引擎主线**（monorepo `engine/src/neolab`：记录 store `core/continuation.py` + 请求面
`continue_from`/`chain_id`/`hide_tail` + H3 前缀钉扎 hook `parts/h3/continuation.py` +
链拼接 `core/concat.py` + `GET /engine/continuation/record` 路由 + 4 个测试文件；video 页
链与故事板 cont 腿 studio 侧已落）—— 缺的是**文档面**（engine_api.md 零处 continue_from、
migration-plan §20 引用的 spike 规格文档不存在）与**尾帧链锚点**（记录缺失 / 被逐出时的
兜底，计划 §3.2「E1 未到位 = 首帧链锚点 + ffmpeg 接缝」的 studio 侧落地）。

**spike 文档** `engine/docs/director-continuity-spike.md`（新建，migration-plan §20 与
风险 #8 引用的那份）：E1 是什么（前缀钉扎，源端 ComfyUI v0.44.0 同构移植）、规格六件
（记录 store 纪律 / 读侧 chain_mp4s 回溯 / 钉扎三步 / 写侧钩子 / 链全片 / 记录查询）、
parity 判据（同配方同种子与源端桌面 A/B：链形状 / 接缝 ≤ 对照 / 确定性）、出局条件
（不过则降级首帧链锚点 + ffmpeg 接缝）、已有证据（E1_layout.json 6 cases × 10 checks 全真、
E1_cont / E1_cont_swap、E1_seam_compare.png、continuation_chain_smoke 5 段 + 尾、4 单测）、
现状（主线已落 / studio 两腿已落 / parity A/B 待 GPU）。`docs/index.md` 两表各加一行。

**engine_api.md 续接链**：路由表加 `GET /engine/continuation/record`；视频请求表加
`continue_from` / `chain_id` / `hide_tail` 三行；新「### 续接链（continue_from，E1 锚点原语）」
一节（记录 / 读侧 / 能力位三道闸 / 写侧 / 链全片 / 查询）；metrics 关键字段补
`continuation_record` / `continuation_record_error`；错误码表补 `continuation_invalid` /
`continuation_missing` / `continuation_unsupported`。

**尾帧链锚点**（studio 两腿）：
- host `core/preview.ts`：`makeTailFrame`（`-sseof` 反向 seek 取尾帧，PNG 无损 —— 引擎的
  锚点输入不是摆着看的缩略图；缓存落 gallery `.tailframes/`，键含源 mtime/size，与
  preview/cover 同政策）+ 路由 `POST /studio/media/tail-frame`（name 闸 / 坐标闸 /
  类型闸「尾帧只认视频」；交回媒体坐标 `gallery/.tailframes/…`，磁盘路径走 resolveDisk）。
- web `lib/storyboard.ts`：`tailFrame?` 字段（行 N 尾帧坐标）；`gen.ts`：`writeRow` 出片
  成功 fire-and-forget 抽尾帧停行上（`extractTailFrame`，失败不砸行）；`runShot` cont 行
  **真链优先**：上一行 `contRecord` → `continue_from`（E1 前缀钉扎）；记录缺失 / 被逐出
  （LRU 64）→ 上一行 `tailFrame` → `first_frame` 锚点；两样都没有 = 显式拒。
- `storyboard_craft` 技能 §六同步（真链优先 + 尾帧兜底一句）。

**判据**：host `npm test` **618 全绿**（+2：media.test makeTailFrame 真 ffmpeg 腿 ——
venv imageio-ffmpeg v9.0.2 出 testsrc 真片抽尾帧 + 缓存命中同路径；routes.test 尾帧路由
三闸）+ `tsc --noEmit` 干净；web `test:js` 全绿（canvas 96 含 P3 契约：cont 行领尾帧 /
抽帧链接线 / engine 包装）+ typecheck + build 干净。

**边界**：parity A/B（源端桌面 v0.44.0）要 GPU，流程在 spike 文档 §3，不过则走降级路径
（首帧链锚点已就位）；尾帧锚点腿要家族 `keyframe_anchors`（H3 已验收）；`chain_id` /
`hide_tail` 两字段 studio 侧还没接（引擎透传落账，一键链编排 P4 的事）。

---
## 2026-12-25 · 导演台 D3：agent 命令桥 + 四枚扩展工具 + director_craft 技能

**背景**：3D 导演台扩展（neolab-director-ext 独立仓库，姿势扩展已并同仓）D0-D2 与
Blender 出帧闭环已就位（舞台 / 镜头存档 / 时间轴 / 截图出口 / 送生成 / 送画布互链），
agent 腿是空的：manifest 无 tools 键、host/tools.js 是空占位表。D3 = 补上 ——
硬处在 **3D 舞台在浏览器页里、工具跑在宿主进程里**，中间只有 HTTP 一条线。

**命令桥**（ext 仓 `host/src/agent.ts` + `web/src/agent-bridge.ts`）：
- host：内存命令队列 + 页存活判（PAGE_ALIVE_MS=4s 内有轮询才算活）；路由
  `GET /director/agent/poll`（页领命令，poll 即心跳）+ `POST /director/agent/result`
  （结果回账，未知 id 回 matched:false 不算错）；超时 / 队列溢出 / 执行失败各自显式拒
  （`director_page_timeout` / `director_page_action_failed`），不静默等。
- web：startAgentBridge 每 700ms 轮询（在飞单发不叠发），三个 handler ——
  scene/export（序列化 live 舞台）/ scene/apply（整场替换 + 记 currentShot，「送到画布」
  带链回去）/ snapshot（按页上已选输出规格裁切的干净帧）；离页 stop，还挂的等待方
  由宿主超时收回。

**四枚工具**（ext 仓 `host/src/tools.ts`，manifest.tools 指产物）：
`director_scene_list`（只读）/ `director_scene_save`（写闸；file 给了直存不要页）/
`director_scene_load`（写闸；读档 → 套场 → 回计数）/ `director_screenshot`（写闸；落
gallery/Director/ 回媒体坐标）。写闸与 studio requireWrites 同源（agent_writes !== true
显式拒 `agent_writes_disabled`）；三枚写工具带 auditDetail。

**host 错误归一**（studio `core/ext.ts` loadTools）：扩展抛什么都收成 AgentToolError
（code 取所抛错的 code 位逐字上账；裸错落 internal）—— 否则循环侧码掉 internal、
审计行缺一拍（runTool 只给 AgentToolError 记败账）。

**技能** `studio/skills/presets/director_craft/skill.md`（task 类五节：自检 → 摆场面 →
截图 → 喂故事板行 → 纪律）：截图 id（`gallery/Director/…`）可直接写进故事板行 `frame`
（resolveDisk 认 gallery/ 根），行级 [片] first_frame 吃它 —— 导演台截图与批量分镜图
是两条并行的帧来源。

**判据**：ext 仓 typecheck + build 干净、`npm test` **17/17 全绿**（+11：路由在账 /
只读不受写闸 / 写闸显式拒 / file 直存 / 页未开显式拒 / 三枚命令桥往返 / 失败回账 /
未知 id / 超时）；studio host `npm test` **619 全绿**（+2：ext.test 错误归一判据 /
skills.test 守门加 director_craft）+ `tsc --noEmit` 干净。

**产物文件**：ext 仓 `host/src/agent.ts`、`host/src/tools.ts`、`host/src/index.ts`、
`manifest.json`、`web/src/agent-bridge.ts`、`web/src/page.ts`、`tests/host.test.mjs`、
`README.md`；studio `host/src/core/ext.ts`、`host/tests/ext.test.ts`、
`host/tests/skills.test.ts`、`skills/presets/director_craft/skill.md`、`README.md`。

**下一步**：D3 验收 = agent 循环跑 director_craft（页打开 → 摆场面 → 截图落素材库 →
故事板行 frame 有图）；ext 侧余账（E12 送编辑、E13 批量出图、A3 时长 / 转场、道具坐标
喂 AI 提示词）独立排期，不阻塞主线。

---
## 2026-12-25 · 导演台 D3 补：director_stage 通用动作工具——摆场面的全词表遥控

**背景**：D3 首落只有四枚工具（列 / 存 / 读 / 截图），agent 摆不了场面 ——
导演台页上那一整套操作（加角色 / 套姿势 / 走位 / 道具 / 机位 / HDRI / 动画）
agent 够不着。用户口径：「导演台那么多操作，如果要摆场景呢」。

**第五枚工具 `director_stage`**（ext 仓）：live 场面的通用遥控器，action = 页的动作词表 ——
- **库命令通道**（hostCommands 的 HOST_ACTIONS，原样透出）：member/add / member/remove /
  model/set / preset/list / preset/apply / look/set / prop/list / prop/add / prop/attach /
  prop/ground / prop/remove / posemode/set / timeline/script / playback/state / playback/set /
  scene/reset / export/images / meta/list / state / motion/list …
- **页级动作**（page.ts 新增 PAGE_ACTIONS，与页上按钮同源）：`member/list`（回读位置）、
  `member/move`（x / z / rotationY 绝对或 dx / dz / dRot 相对 —— 走位钮同一支）、
  `camera/read` / `camera/frame`（景别 factor · 俯仰 elev，景别角度钮同一支 frameShot）、
  `camera/pose`（精确复位）、`camera/fov`（滑杆同窗 20-75 收口）、`hdri/set`（库名 / clear）、
  `materials/set`（clay｜source）、`subjects/visible`、`actions`（全清单自述 = 两表合并）。
- 词表住库、页自述，宿主不复刻（与「词表住家族声明、经 manifest 透出」同一条纪律）；
- 写闸分流：只读动作（actions / meta/list / state / motion/list / preset/list / prop/list /
  playback/state / member/list / camera/read）不受闸，其余过 `agent_writes`；
  等待上限 60s（素体裁齐 / 脚本动画逐帧是最重的动作）。

**判据**：ext 仓 typecheck + build 干净、`npm test` **22/22 全绿**（+5：工具表五枚在账 /
写闸分流 / 空 action 显式拒 / 动作往返原样交回 / 页上动作失败原样上抛）；
studio host `npm test` 全绿（skills.test 守门照旧）+ `tsc --noEmit` 干净；
真机冒烟：MCP `director_stage` 全链跑通（actions 自述 → meta/list 词表 → member/add →
member/move → camera/frame → director_screenshot 落 gallery）。

**产物文件**：ext 仓 `host/src/tools.ts`、`web/src/page.ts`、`tests/host.test.mjs`、
`README.md`；studio `skills/presets/director_craft/skill.md`（§二 摆场面链重写：
member/add → preset/apply → member/move → prop/add → camera/frame → screenshot）、
`README.md`、`PROGRESS.md`。

**下一步**：姿势预设只打当前素体（按成员摆姿势要库给入口）；道具坐标喂 AI 提示词
（「走到桌边」才准）仍是 ext 侧余账。

---
## 2026-12-25 · 导演台 D3 补二：姿势库检索 pose/list + 套用 pose/apply（agent 腿补齐）

**背景**：用户口径「人物姿势较多，是否支持搜索」。姿势面板（UI）早有搜索框 +
分组 chip + 分页；**agent 腿没有** —— `preset/list` 只回库的 8 条程序化预设，
100 条姿势库（pose-lib，带中文分类 / 英文 tags / gender / charKey）只能经面板点。

**补两枚页级动作**（`director_stage` 词表 +2，pose.ts 的共用腿抽出）：
- `pose/list`（只读，豁免写闸）：q 关键词命中 label / id / 中文分类 / 英文 tags / 组键，
  group 组键过滤（stand|sit|kneel|lie|move|fight|calm|express|dance|hand|other），
  gender 过滤（male|female）；**结果有顶** —— 默认 16 条（TOOL_RESULT_MAX 4000 字
  回喂预算内），limit 提到顶 100，超顶 truncated 明账（收窄 q 或提 limit 是显式决定，
  不静默截断）；条目投影（id / label / groups / categories / tags / gender / 人数 /
  道具数 —— 预览图不进工具结果）；分组词表 `withCategories: true` 显式才给
  （58 条 zh / group 要钱）；
- `pose/apply`（写闸）：id → 库条目 → 第一副 rig 经 `stage.applySubject` 只套当前素体
  （与面板卡片点击同一条腿，pose.ts 抽 `applyLibEntry` / `loadPoseIndex` 共用，
  面板的 i18n 消息不丢）。

**判据**：ext 仓 typecheck + build 干净、`npm test` 22/22 全绿（写闸判据扩 pose/list
豁免 + pose/apply 受闸）；真机冒烟：pose/list q=站 检索命中 → pose/apply 套上 →
截图落 gallery。studio host `npm test` 全绿（skills.test 守门照旧）+ typecheck 干净。

**产物文件**：ext 仓 `web/src/pose.ts`、`web/src/page.ts`、`host/src/tools.ts`、
`tests/host.test.mjs`、`README.md`；studio `skills/presets/director_craft/skill.md`
（§二 摆场面链改八步：演员 → 姿势二选一（库检索 / 程序化预设）→ 走位 → 道具 → 机位 →
环境 → 动画 → 出图）、`PROGRESS.md`。

**下一步**：同上（按成员摆姿势要库给入口；道具坐标喂 AI 提示词）。

---
## 2026-12-25 · 摆到画布带上当时的素材 + 故事板行参考图也上画布

**背景**：用户指正 —— 「摆到画布不能只看当前插槽」：插槽会被下一发挪走，历史发的素材
是当时的；agent 故事板腿用户也可以逐行指定参考图，参考图同样要摆到画布。

**出片页**（`web/src/views/video.ts`）：`placeToCanvas(names)` = 成片 + **它生成时记下
的素材** —— 产物内嵌 request 的素材位（提前记的那一份；与「复用参数」同源：
`planMaterialRestore` 按根表把磁盘路径换回媒体 id），不是插槽现值；批量钮（batches[0]）
与每张历史卡的「摆到画布」同一条腿。出处没有（链全片没内嵌 request）= 只落成片、不编素材；
已不在盘上的素材 toast 说破；音频交接没有对应节点，落不进去。

**故事板行参考图**（行契约 `refs.images`，两腿一契约）：
- `web/src/views/canvas/gen.ts` `runShot` 图腿：`payload.refs` = 行参考换磁盘路径
  （引擎只吃磁盘路径）；片腿不重发 —— 首尾帧锚点与全参考是两条管线（引擎显式拒同时
  请求），参考已经进分镜图；
- `skills/presets/storyboard_craft/skill.md`：§三 行契约补 `refs`（images ≤9 /
  videos ≤3 / audios ≤3，坐标与 frame/video 同口径）+ 坐标 / 磁盘路径的分工；§五 带 refs
  的行拆逐行 `studio_gen_image`（批的参考面共享）；§六 片腿不重发参考的理由；§七 流程图
  加「参考」列（唯一坐标一枚去重、连它服务的每行分镜图，其后各列右移一格）。

**判据**：web typecheck / build / test:js 全绿（画布 96 项，新增 `shot.refs` /
`payload.refs = refs` 判据）；真机：sbflow_shot_v1 历史卡「摆到画布」→ 画布落
`video_in output/sbflow_shot_v1.mp4` + `image output/sbflow_shot.png`（当时的 first_frame），
坐标不是绝对路径、画布已保存。

**产物文件**：`web/src/views/video.ts`、`web/src/views/canvas/gen.ts`、
`web/src/lib/i18n-en.ts`、`web/tests/js/canvas.test.mjs`、
`skills/presets/storyboard_craft/skill.md`、`PROGRESS.md`。

**下一步**：agent 腿的参考图节点落位是剧本引导 —— 等故事板技能真跑一发带 refs 的画布，
验参考列布局；音频素材节点（交接只有 image / video）仍落不进去。
