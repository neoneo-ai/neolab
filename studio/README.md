# Neo-Studio

自研引擎（同仓库 `engine/` 子树）的**桌面端与 Web 端**。零 ComfyUI：后端是 **Node/TS 插件式宿主**
（`host/`，Cordis 微内核 + 服务缝层），引擎以 HTTP 子进程拉起（窗口先出、引擎后台起）；
桌面壳是 **Tauri 2**（Rust + WebView2），形态对齐 Unsloth Studio 的桌面框架。
Python 服务栈（`app/neostudio`，aiohttp）已于阶段 2 退役，冻结历史见 PROGRESS.md 迁移进度板。

独立于原版 ComfyUI-Neo-Studio（`F:\comfy\Comfyui-WF-2026.8.8\ComfyUI-Neo-Studio`），
互不读写、互不安装、端口与锁名不重叠 → 隔离逐条见 [docs/isolation.md](docs/isolation.md)。

## 模块状态

全局状态唯一真源就是这张表：模块 → 验收要点 → 状态。逐轮判据与落地记录在
[PROGRESS.md](PROGRESS.md) 与 [docs/migration-plan.md](docs/migration-plan.md)，各模块的现行口径在 `docs/` 对应文档。

| 模块 | 验收要点 | 状态 |
| --- | --- | --- |
| 桌面壳（Tauri 2） | 开窗（WebView2）/ sidecar 拉起 Node 宿主 + Job Object 回收 / handoff 发现 / 单实例 / 无边框拖动 / 就绪原地接上 / 关窗收宿主与引擎 / `open_url` scheme 门 | 完成 |
| 应用服务（Node 宿主） | `/engine/*` 引擎契约（HTTP 子进程代理 + 三态闸门）+ `/studio/*`（首页版式 / 生成预设库 `gen_presets.json` / 素材 / 画布 / 配方 / 提示词 / 技能 / LLM / 设置 / 任务 / 模型库（含 `models/fit` 跑得动判据）/ 遥测）+ 产物文件服务 + 参考上传 + SSE 进度流 + handoff token 鉴权 + 48MB 请求体上限；`npm test` 全绿、`smoke_web.py` 全路由通 | 完成 |
| Web 端 | 同一份 `web/dist` 由 Node 宿主托管，浏览器直连 + 局域网监听 + 手机配对二维码 | 完成（`smoke_pair.py` 13 项全 PASS） |
| 前端基座 | `registry` / `lib-modal` / `media-slot` / `preset-picker` / `lightbox` / `icons` / `cache` + `engine.ts` 全路由封装；`tsc --noEmit` 零错、`vite build` 成功 | 完成 |
| 首页 | 意图卡页 + 原地编辑（卡片增删 / 排序 / 改字 / 列数）落 `home_layout.json`；坏文件回落默认版式不空屏；口径见 [docs/home-cards.md](docs/home-cards.md) | 完成 |
| 出图页 | 文生图全链路 + 提示词入口 + 结果区灯箱看大图 + 记住最近用的家族与参数 + 「我的预设」chip 钉回（只管用；存 / 删在预设引导页） | 完成 |
| 出片页 | 双流视频 + 帧网格 `17n+5` + 首尾帧锚点 + 记住最近用的家族与参数 + 「我的预设」chip 钉回（只管用；引导只到试装载） | 完成 |
| 外部提供方（P2 双家） | neolab 缺省 / tela（CLI·serve）/ ComfyUI（只客户端连 8188）；显式选永不自动路由；同卡不并发闸（409 provider_busy）；任务卡 provider 列 + 降级明账；**tela serve 选档显式警告只吃 t2va**（素材模式走 cli）；判据见 [docs/third-party-providers.md](docs/third-party-providers.md) | 完成（host 386 测试全绿；web 选择器 + 设置档；真机各一发待 P2.7） |
| 编辑页 | 九发出图（多图编辑 / 机位 / 融合 / 局部重绘带 mask / 姿势 / 删除 / 扩图 / 换头 / 换身）；LoRA 三发钉家族（`loraFamilyFor`）；能力位不足显式 `capability_unsupported` 原码上屏 | 完成 |
| 画布页 | 纯前端：节点 / 连线 / 生成 / 手势四层 + 撤销；离线可铺可存可重开（逐位还原）、连跑两节点各自收流、400 节点 / 800 连线越限上屏、带 `recipe` 的画布不崩；拖素材落点 + 结果板「摆到画布」 | 完成 |
| 素材库页 | 树 / 分页 / 缩略图 / 灯箱 / 删除 / `take` 取用链（取用一律走 `POST /studio/media/take`） | 完成 |
| 提示词库页 | 读侧 + 写侧（存 / 删 / 设封面）+ 送生图 / 送视频交接槽（TTL 120s，不走 URL） | 完成 |
| 反推页 | 图片反推（逐 token 上屏）+ 视频反推（抽帧带时间戳）；视觉能力只由端点声明、不做校验 | 完成 |
| 技能页 | 两池清单 + 编辑面板（预设池只读，写侧只认自定义池）；技能 = markdown 正文 + 默认参数 | 完成 |
| 扩展机制 | 掉落式扩展（ComfyUI 同款信任观）：`<数据根>/plugins/<id>` 装、`POST /studio/ext/reload` 热生效不重启；manifest + `apply(api)` 转发层（路由 / 兜底 / 工具 / 页描述符 / 画布节点登记记账）；动态页与画布节点覆盖层；口径见 [docs/extensions.md](docs/extensions.md) | 完成（host 13 判据 + web 9 判据全绿） |
| 3D 姿势 | **扩展**：neolab-pose-ext（独立仓库，随 studio 迁出）—— iframe 画布 + 存档读写 / 画布截图 / 控制图组 + 送编辑页；装进 `<数据根>/plugins/pose` 即挂载 | 完成（已迁扩展仓库） |
| 模型库 | 家族 = 引擎签名一条腿（手动规则层整层删除）；签名缓存重扫（默认只清认不出的）；`family` 只做展示分组，能力闸门走 `engine_family`；口径见 [docs/models-library.md](docs/models-library.md) | 完成 |
| 任务中心 | 队列面板 + 显存/内存读数（`nvidia-smi`；Node 侧 NVML 腿恒 null）+ 持久历史 `<数据根>/tasks.db` + 结果卡「打开目录 / 删掉」 | 完成 |
| LLM 链 | 五条链（增强 / 图片反推 / 视频反推 / 故事板 / 自由对话）走 OpenAI 兼容端点，密钥只进不出（读侧只有掩码）；设置页供应商元数据驱动；增强 / 反推不在生图输入框；strata 档本机但鉴权（`requires_api_key: true` 压过「本机不要密钥」启发式，实测无 key 回 401） | 完成 |
| LLM 显存窗口 | 引擎作业前腾本机 LLM 显存与宿主内存（Strata / LM Studio / Ollama 三家适配器）、作业终态后必恢复；生成三条腿 + agent 生成腿全吃窗口（提交前开、终态收账，机器级 sharedManager 一本账，外部词表 completed→succeeded 在进账处映射）；**缺省 `auto` = 全卸载，家族预估放得进则跳过保活**（保证出片成功率：同机 LLM 常驻时引擎 D4 要宿主内存 ≥ ~25 GiB，一般用户内存没这么多）；off/auto/elastic/unload 热生效；能力探测承重（弹性 = opt-in 启动参数 `--vram-elastic`，400 → unsupported → 显式回落卸载落码；弹性只缩显存不还宿主内存，空闲低于门槛显式回落全卸载；**弹性档 N = DiT 全驻显存**——N = max(ditMib, W − hostFree)（DiT 主生成角色全进显存采样才快、TE/VAE 卸内存；内存装不下 TE/VAE 时溢出回显存），被卡总量封顶（腾不出比卡还多）；blanket 20000 作废，用户口径 2026-12-16；判据按**家族装载体量预估**（`core/family_ram.ts` 三个量：**fileSumMib** = 每角色出厂码制件之和（manifest `default_quant` 优先、查不到回落每角色最大件、LoRA/adapter 不计）= 总 footprint；**ditMib** = DiT 主生成角色（dit/main）出厂码制件大小——全进显存速度才快、弹性预留吃它；**residentMib** = 引擎实测峰预算优先（`budget_by_quant[tier] ?? budget_peak_mib`，与引擎 `budget_advisory` 同口径）、没声明回落文件求和；+ 系统底线 = floorMib。预估优先吃请求码制（`quant`）与点名 DiT 文件（`models.dit`）——用户只选文件、码制由文件 header 派生，点名件优先于码制匹配、直接用其 `size_gb`，用户口径 2026-12-16；点名 LoRA 计进三个量（basis `+lora(N)` 明账，注入 DiT 加驻留）。**auto 判据 = 池化：(显存空闲 + 内存空闲) ≥ fileSumMib** —— 权重可拆驻显存与内存（卸载/分页/部分驻留），纯显存 ≥ 模型大小太严（装不下的部分本可以去内存），用户口径 2026-12-16；池不够 → 全卸载（`POST /unload` 两样一起让）；auto 本机无 LLM = 显式落 off 不拦生成；在飞计数归零才恢复；elastic 恢复门 cache ≥60% 同 harness 口径；判据见 `engine/reports/llm_providers/` | 完成 |
| 监控页 | 引擎 / 显存 / 驻留 / 逐段耗时 / 近期作业（含提供方列）/ 日志（诊断日志环：引擎 stderr 与外部 provider 错误，自带引擎标识）；`nvidia-smi` → `unavailable` 兜底（Node 侧 NVML 腿恒 null），明账不编数 | 完成 |
| 预设引导（原开机向导并入） | `#/preset-guide` 步数按内容定（出图没有可用加速就不摆加速步）、一步一个动作、无弹窗、键盘可操（↑↓/Enter/←→/Esc）：家族候选表（出图出片并排，缺 / 需 / 判 + 推荐）→ 出片次步**引擎**（2026-12-20 用户口径：步名叫引擎不叫提供方；显式选 neolab / tela / ComfyUI，永不自动路由；先家族再引擎 —— 目前只有 MiniMax H3 一个家族支持多引擎；选外部家摆引擎设置（设置页同一份共用件，**按选中引擎拆格**：只摆那家的格、保存只写那家的键），ComfyUI / tela serve 连不上 = 未启动不叫不可用（进程控制行给主动起 / 停：常驻管理腿只拉用户点名的启动入口，Studio 永不 bind；tela cli 一发一个进程不占这格）；neolab 专属步跟着收掉）→ **模型**（2026-12-20 用户口径：模型配置不拆步、不管什么引擎就这个界面 —— 步最前**模型根**格（R6 唯一真源，改重启生效，存后清单与徽标重解析）+ 角色逐行挑（STRATA 式逐件明账：catalog 每条标「本机有 / 缺」、缺的行给取件（选择后下载），新机零下载也看得到整份需求清单；neolab 的挑选写预设 seed，外部引擎同一界面写覆盖设置 tela_* / comfyui_*（热生效）；LoRA 段外部家收掉；选中区统一摆基座当前钉 + 选中的 LoRA）；步名口径：叫模型不叫权重）→ **参数**（加速方式 / 尺寸 / 时长 / 采样 / 进阶分组一面）→ **LLM**（与设置页「模型（LLM）」同一份共用件：增强 / 反推链与密钥；步名口径：就叫 LLM）→ 验证（试装载 / 试跑出图；外部家不摆 —— 作业走外部进程轮询轨）→ 保存（末步含管理：已存预设列表 / 删除；seed 带 provider 档，钉回出片页跟手）；家族步顶部「现有预设」入口点一行载入跳验证；缺口不单列一步，模型 / LoRA 步自报基座与 LoRA 的缺，加速角色选中对应加速方式才报；生成页「我的预设」chip 一键钉回 + 内联直接存当前参数；fit 徽标按所选模型精算（quant / dit / lora 点名，引擎没给该码制实测预算时所选件求和优先于峰预算） | 完成 |
| 设置页 | 数据目录旋钮 + 路径与界面 + 手机连接 + 本机能力（能力矩阵）+ 模型（LLM）供应商；入口 = 顶栏齿轮图标位 + 首页直连卡 | 完成 |
| Agent 面（MCP） | Streamable HTTP `/mcp` + 49 枚工具（24 只读同构剥 token + 7 生成作业与会话 detach + 18 写操作 `agent_writes` 总闸；2026-12-23 补挂生成预设库三枚 `studio_gen_presets_list` / `_save` / `_delete`，生成工具加 `preset` 便利位——按 id / 名字钉回「我的预设」库条目展开 seed，显式入参优先，与加速档 turbo 两回事；流程剧本 = 随包 task 类技能 `gen_preset_craft`：自检 → 组候选 → 用户筛选 → 只存点名的；另补会话预热 `studio_session_load`——家族权重装进常驻会话，首发生成不等冷装载，永不取件）+ 审计 jsonl（读侧 `GET /studio/agent/audit`：新在前 + 分页，坏行跳过计 skipped——设置页 Agent 档入口）+ `API_PATHS` 闸门；生成工具对齐出图 / 出片页输入面：`model` 点名 DiT、`quant` 码制、`lora` 注入表、视频 `mode`（t2va / fl2va / ref2va，契约无 mode 位——校验与意图声明，发出前摘除）与首尾帧 / 全参考素材位；dsh 只是客户端之一（studio 依赖图不进 dsh）；判据见 [docs/phase3-agent-design.md](docs/phase3-agent-design.md) | 完成（3.1–3.3；3.4 设置卡落地：设置页 Agent 档 = 写闸 / 终端子闸开关 + 审计尾入口；stdio shim 未开工） |
| Agent 循环（程序内自主） | 目标驱动自主循环：会话（⊇ run）+ 统一 JSON 动作协议 + 复用 49 枚工具注册表（`agent_writes` 闸与审计同面；生成腿同吃 LLM 显存窗口）+ SSE 步骤流（补发 + live tail，流式决策逐段上屏）+ 全局单活跃运行 + 步数缺省不限；持久化 `<数据根>/agent/`；重启 interrupted 明账；判据见 [docs/agent-loop.md](docs/agent-loop.md) | 完成（host 三批 + web 两批判据；真机 GPU 手动判据已跑 2026-12-31：succeeded，作业 9296cdc3，产物落 data/output；同会话长程压缩观察 compacted=True marker 落账） |
| 打包发布 | `cargo tauri build` 出 NSIS + 便携 exe；CI workflow；未签名说明；**A1 随包分发**：两种形态同带 `engine/`（src + pyproject + gpu-deps 钉版清单）与 `runtime/python/`（可移植 CPython，打包过能力闸：--version ≥3.10 + venv + pip 实跑），首跑 setup 在 `<数据根>/engine-env` 建 venv 装依赖（显式失败可重试，不静默降级），装好引擎自动重试接上新环境（不必重启应用），`resolvePython` 自动探测档命中；NSIS 自含（Tauri resources，一份 staging 喂两形态）；`smoke_package.ps1` 结构 + 运行时能力闸判据；`smoke_user_first_run.ps1` 用户模拟判据（便携 zip / NSIS / 裸 exe 首跑全链）；release.yml 发布通道（`v*` tag → 打包 → gh Release 双语 notes） | 完成（**用户模拟便携 + NSIS 双形态 PASS**：首跑 setup → 引擎自动恢复 ready → krea2 出图 succeeded → × 退出干净；NSIS 自含 50.2MB；smoke_desktop_quit / smoke_package 真机判据 PASS；host 660/660 + cargo 15/15 + typecheck 绿；**v0.1.0 Release 已出**，notes 双语同文） |
| 故事板节点 | 画布上的导演故事板：文本节点（想法 / 剧本）→ [故事板] 拆镜头（`storyboard_shots` 任务档，坏形状显式 `llm_storyboard_invalid` 不回落散文）→ 镜头行（景别 / 运镜 / 时长 / 续接）→ 行级 [分镜图] / [片]（17n+5 帧网格、first_frame / 续接记录 / 尾帧链锚点兜底）→ 坞（全部图 / 全部片 / 只补失败 / 存为配方 / 载入配方 + 明账）→ 行菜单（插入 / 移动 / 时长 / 模式钉 / 续接 / 创建生图节点 / 删除）；配方桥 `POST /studio/recipes/from-storyboard`（行 → 段，首帧 / 行参考进 assets/）+ 第 54 枚工具 `studio_recipes_load`；agent 腿 = 随包 task 类技能 `storyboard_craft`（八节：自检 → 拆镜头 → 落画布 → 预检 → 批量分镜图 → 逐行成片 → 配方桥 → 纪律）；E1 规格见 [engine/docs/director-continuity-spike.md](../engine/docs/director-continuity-spike.md) | 完成（P0-P3：host 618 判据 + web test:js 全绿；parity A/B 待 GPU） |
| 导演台 | **扩展**（neolab-director-ext 独立仓库，装进 `<数据根>/plugins/director` 即挂载；姿势扩展已并进同仓）：画布直渲 3D 舞台 —— 多角色调度 / 姿势 / 道具 / 机位（景别 · 角度 · 命名机位）/ HDRI 双侧同光 / Blender 出帧 + 镜头存档（shots CRUD）+ 时间轴动画（LLM 节拍脚本 + 根运动）+ 截图落 `gallery/Director/` + 送生成 / 送到画布 / 画布节点互链；agent 腿 = 命令桥（`/director/agent/poll|result`，页轮询领命令执行，页未开 / 超时显式拒）+ 五枚扩展工具 `director_scene_list` / `_scene_save` / `_scene_load` / `_screenshot` / `director_stage`（通用动作遥控：cast / 姿势 / 走位 / 道具 / 机位 / HDRI / 动画一口通，词表页自述；写闸 + 审计同面）+ 随包 task 类技能 `director_craft` | 完成（D0-D3；D4 的 Blender 出帧闭环已做，addon 形态后置） |
| 可选追加 | SAM3 分割服务未迁（删除已走「遮罩当第二张参考图」腿，不依赖它）；引擎侧 LoRA 注入已验收、前端已落地 | 按需排期 |

状态取值：`未开工` / `进行中` / `完成`；逐轮判据直接落 [PROGRESS.md](PROGRESS.md)（模块明细与落地记录在
[docs/migration-plan.md](docs/migration-plan.md)）。改状态同轮在 [PROGRESS.md](PROGRESS.md) 落一行。

## 开发命令（都在仓库根跑）

```powershell
npm install                      # 装 @tauri-apps/cli
npm --prefix web install         # 装 vite + typescript
npm --prefix host install        # 装 Node 宿主依赖（cordis / fastify / sharp / undici）
npm run build:web                # 前端构建 -> web/dist
npm --prefix host run build      # 宿主构建 -> host/dist/host.js
npm run tauri:dev                # 桌面壳开发（vite dev + 壳 + 宿主 sidecar 全链路）
npm run tauri:build              # 打 NSIS 安装器与便携 exe

# Web 端一键起（构建 + 起服务 + 回 URL，逐条见下节「一键启动（Web 端）」）
pwsh -File scripts\dev-web.ps1                 # → http://127.0.0.1:8765/
pwsh -File scripts\dev-web.ps1 -Dev            # 加 vite 热更新 → :5173
pwsh -File scripts\dev-web.ps1 -Smoke          # 三条冒烟全跑
python scripts\smoke_agent.py                  # MCP agent 面冒烟（对着已起的服务跑；注册表 49 枚全清单 + 与路由同构对照 + 写闸闭环）
pwsh -File scripts\dev-web.ps1 -Stop           # 收摊（含端口顺延的孤儿）

cd host && npm test               # 宿主单测（vitest；判据文件见 host/tests）
cd host && npm run typecheck      # 宿主类型判据（tsc --noEmit）
cd host && node scripts\parity.mjs  # 双栈对照台架：需要退役前的 studio/app Python 参照栈，
                                   # 阶段 2 退役后跑不起来 —— 仅留档（最后一次全绿 90/91 + 0 意外，
                                   # 报告与账目见 PROGRESS.md 迁移进度板；日常判据 = vitest + 三条冒烟）
npm --prefix web run test:js     # 前端判据（判据文件见 web/tests/js）
powershell -File packaging\build.ps1
```

> `tauri.conf.json` 的 `beforeDevCommand` / `beforeBuildCommand` 以仓库根为工作目录，
> 所以 `tauri:dev` / `tauri:build` 必须从仓库根调用。


## 一键启动（Web 端）

手动测 Web 端只敲 `scripts\dev-web.ps1` 这一发——仓库根与任意目录都能跑，脚本自己找根。

| 命令 | 干什么 | 落点 |
| --- | --- | --- |
| `pwsh -File scripts\dev-web.ps1` | 构建前端 → 起服务（回环）→ 打印 URL | `http://127.0.0.1:8765/` |
| `… -Dev` | 上面那发 + vite 热更新 | 改 `web/src` 即时生效 → `http://127.0.0.1:5173/` |
| `… -Listen lan` | 局域网监听，出手机配对直链 | 二维码页 `/pair?token=…`（一次性令牌） |
| `… -Smoke` | 三条冒烟全跑（`smoke_web` / `smoke_m9` / `smoke_pair`） | 要 GPU 的出图判据自动跳过；pair 那三条要局域网 |
| `… -Stop` | 收服务与 vite，含端口顺延留下的孤儿进程 | 清 `data/run/dev-web.json` |
| `… -NoBuild` / `… -Open` | 跳过构建用现成 `web/dist` / 起完直接开浏览器 | 可与上面任意模式叠加 |
| `… -Port 8799` | 换端口（默认 8765） | — |

- **服务 = `node host/dist/host.js`**：自己拉引擎子进程、自己托管 `web/dist`，
   首启引擎装载约 10–30s。就绪探针是 `/studio/info`；引擎起不起来服务照起，`/engine/*` 显式 503。
- **端口被占会顺延**：脚本从服务日志读「实际端口」并打出来。`-Dev` 的 vite 代理钉在 8765
  （`web/vite.config.ts`），顺延之后热更新页的 `/engine` 与 `/studio` 打不通——先 `-Stop` 收干净再起。
- 日志与状态落 `data/logs/dev-web.*.log` 与 `data/run/dev-web.json`（都在 gitignore 内），
  不往仓库根丢临时文件。
- 回环直连不需要 token；要给手机/局域网用就加 `-Listen lan`，脚本把 `direct_url` 打出来。
- `-Dev` / `-Smoke` / `-Stop` 是 `-Mode` 的别名开关，**开关优先**；`-Mode` 也走位置参数
  （`pwsh -File scripts\dev-web.ps1 dev` 与 `-Dev` 同效）。
- `-Stop` 认的是**端口**：`8765..8770` 与 `5173` 上还在听的进程一并收掉（清端口顺延留下的孤儿）。
  **手动起的宿主占着这些端口也会被一起收走**——不想被收就用 `-Port` 换端口起脚本。
- 手动等价（脚本内部就是这一发；Node 22+ 在 PATH 或仓库根 `runtime/node.exe`）：

  ```powershell
  node host\dist\host.js --port 8765
  ```


## 三层结构

| 层 | 位置 | 职责 |
| --- | --- | --- |
| 桌面壳 | `desktop/src-tauri/` | Tauri 2 Rust：建窗、拉起宿主 sidecar、Job Object 回收、handoff 发现、单实例、无边框 |
| 应用服务 | `host/` | Node/TS 插件式宿主（Cordis 微内核）：`/engine/*`（引擎契约，HTTP 子进程代理）+ `/studio/*`（素材/配方/设置/任务）+ 静态托管前端 |
| 前端 | `web/` | Vite + TypeScript，**桌面壳与浏览器共用同一份构建** |

## 目录口径（一个数据目录装下一切）

**数据目录默认 = `<安装目录>/data`**：dev 形态安装目录 = `studio/`（宿主包 `host/` 的上一级），打包形态 = exe 所在目录
（便携 exe 放哪个盘，数据就跟哪个盘）。解析顺序 **环境变量 `NEO_STUDIO_DATA` > 锚点指针 >
安装目录默认 > 回落**；安装目录不可写（Program Files 这类只读位置）才回落
`%APPDATA%\Neo-Studio-Desktop\data`，回落原因在设置页与 `/studio/info` 原样上屏。

| 目录 | 装什么 |
| --- | --- |
| `data/input` | 输入素材：上传落点，素材方块「目录」入口从这里挑 |
| `data/output` | 生成产物：产物文件服务只允许这一根内 |
| `data/logs` | `service.log` / `tauri.log` |
| `data/configs` | `studio_config.json`（设置页白名单键） |
| `data/run` | `desktop_handoff.json`（壳与服务的握手文件） |
| `data/window.json` | 窗口几何（跨重启保留） |

- 迁移 = 挪 `data/` 这一个目录；设置页只有一个「数据目录」旋钮，留空 = 回到安装目录默认。
- 锚点 `%APPDATA%\Neo-Studio-Desktop\configs\studio_config.json` 只存 `data_dir` 指针与旧版遗留数据，
  永不迁；旧版设置首次启动继承过来，旧 `outputs/` `uploads/` 只告知不自动搬。
- 逐条口径见 [docs/desktop.md](docs/desktop.md) 与 [docs/engine_gaps.md](docs/engine_gaps.md) 第 4 项。

## 事实

- 引擎：同仓库 `engine/` 子树（aiohttp 服务 + 出图 + 双流视频 + 全参考已验收）。
- 引擎契约：`engine/docs/engine_api.md`（路由、请求体、30+ 错误码、帧网格 `17n+5`）。
- 模型资产：模型根（引擎 registry 的 `MODEL_ROOT`；缺省 = `<安装目录>/../models` 派生，
  `NEO_MODEL_ROOT` / 设置键「模型根」可覆盖；不特判盘符）。
- 桌面框架范本：`%USERPROFILE%\.unsloth\studio\`（`src-tauri` / `backend` / `frontend` /
  `run/desktop_backend.json` / `desktop_capability_cache.json` / `tauri.log`）。
- 运行解释器与工具链实测见 [RUNTIME.md](RUNTIME.md)。

## 三条铁律（从引擎继承）

1. **不静默降级**：能力位不足、家族认不出、参数越界一律显式错误码上屏，UI 不粉饰。
2. **零 ComfyUI**：不 import `comfy.*` / `folder_paths` / `server`，不写 `custom_nodes`。
3. **计划即文档**：模块状态只认 README 表，进展只认 PROGRESS.md，判据证据落 `reports/`。

## 许可

Apache-2.0。不 import、不复制 Unsloth Studio 的 AGPL 源码——其 venv 仅作已装库的运行环境使用。