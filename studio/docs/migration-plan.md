# Neo-Studio 桌面端功能迁移地图（按模块）

> **阶段 2 注记（2026-12-13）**：本文是当年「ComfyUI-Neo-Studio → Python 服务栈」迁移的历史计划与验收录档。
> Python 服务栈（`app/neostudio/` + pytest）已随 Node 宿主切换退役；文中 `app/neostudio/*.py`、
> `app/tests/*`、`python -m neostudio.launcher` 等落点均为历史口径，现行后端 = `host/`（Node/TS 插件式宿主），
> 判据 = `host/tests/`（vitest）+ `studio/scripts/` 冒烟。迁移进度板见 [PROGRESS.md](../PROGRESS.md) 顶部。
>
> 状态：**迁移主体已落地**——后端 `/studio/*` 全路由、前端基座、首页 / 出图 / 出片 / 编辑 / 画布 /
> 素材库 / 提示词库 / 反推 / 技能 / 3D 姿势 / 模型库 / 任务中心 / 监控 / 向导 / 设置均已收口；
> 余**导演页**（前置 = 引擎侧锚点原语 E1）与 **SAM3 分割服务**（删除已走遮罩腿，不依赖它）。
> 全局状态唯一真源 = [README「模块与能力」表](../README.md)；逐轮判据与落地记录 = [PROGRESS.md](../PROGRESS.md)；
> 判据证据落 `reports/`。本文承载**每个模块的范围、文件、路由、关键口径与验收**。
> 基线 commit `3290b60`（桌面壳 P0 收口）
> 源：[neoneo-ai/comfyui-neo-studio](https://github.com/neoneo-ai/comfyui-neo-studio)
> **做任何移植先读 `.clinerules/migration-source.md`** —— 参考端逐目录/逐页对照表与「类名不改名、形态照参考端」两条硬规则都在那一份，UI 改动不凭空设计。
> 目标：本仓 [neoneo-ai/neolab](https://github.com/neoneo-ai/neolab)（引擎即其 `engine/` 子树）
> 前置阅读：`docs/desktop.md`、`docs/engine_gaps.md`、`docs/isolation.md`

## 0. 基线事实（已逐条读实，非推测）

**目标端现状**：Tauri 2 壳 + aiohttp 服务 + Vite/TS 前端。`app/neostudio/` 全模块落地，
`web/src/` 全页面落地。生成走 `/engine/*`，作业队列在引擎侧（`/engine/jobs` + SSE，`stream.py` 已接好）。

**源端现状**：ComfyUI 插件 + pywebview 壳，`app-registry.js` 注册 18 页。前端 ≈2.6MB JS + 0.6MB CSS，后端 `studio/*.py` ≈1.5MB。

**引擎能力位实测**（`neo-engine-lab/src/neolab/engine/families/`）：

| 家族 | t2i | edit_multi_ref | negative_cfg | lora | video | keyframe_anchors | references | outpaint / mask_edit / img2img / controlnet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `krea2` (`:99`) | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | **全 False** |
| `qwen21` (`:184`) | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | **全 False** |
| `minimaxh3` (`:768`) | ❌ | ❌ | ❌ | ✅ | ✅ | ✅ | ✅ | **全 False** |

引擎闸门（`schema.py`）：`refs` 需 `edit_multi_ref`（`:139-142`）、`lora` 需 `lora`（`:146-148`）、`negative`/`cfg>1` 需 `negative_cfg`（`:133-138`）、出图请求打到视频家族直接拒（`:112-114`）。`LoraLoader` / `LoraLoaderModelOnly` / `ControlNetApply*` / `HiResFix` / `UpsampleImage` 等在 `UNSUPPORTED_NODES`（`:12-26`）。

参考面上限：图 ≤9 / 视频 ≤3 / 音频 ≤3（`engine_api.md:174`）。视频帧数网格 `17n+5`（22 / 39 / 56 / 73 …）。

**依赖确认**：目标 venv 已装 **Pillow 12.3.0**（Python 3.13.15）—— 缩略图不需要降级，不新增依赖。

## 1. 三条全局规则

1. **后端**：新模块落 `app/neostudio/`，路由前缀统一 `/studio/*`。源端 `/neo_*`、`/rs_*` 逐条改名，**不留兼容别名**。
2. **前端**：页面落 `web/src/views/*.ts`，共享件落 `web/src/*.ts`，样式进 `web/src/styles.css` 沿用已对齐的 `--ns-*` token。生成只走 `/engine/*`，错误码原样上屏（`ui.ts:81 errorBox` 口径）。
3. **闸门**：能力表由后端下发（`/studio/info` 增 `caps`），前端只读这一张表。能力位为假的功能**不出控件**，并在页面写明原因（源端 `AGENTS.md` 产品不变量）。

**隔离铁律不破**（`docs/isolation.md`）：不 import `comfy.* / comfy_extras.* / folder_paths / nodes / server`；不写 `custom_nodes`；不占 8188 / 8191。

## 2. 数据根映射

`app/neostudio/paths.py` 的 `configs_dir() / logs_dir() / run_dir() / input_root() / out_root()` 之外，补五个业务根：

| 源根（`studio/plugin_paths.py`） | 目标 | 落点 |
| --- | --- | --- |
| `CONFIGS_DIR` | `configs_dir()` | `data/configs` |
| gallery 根 | `gallery_dir()` | `data/gallery` |
| `PROMPTS_DIR` | `prompts_dir()` | `data/prompts` |
| `SKILLS_DIR` | `skills_dir()` | `data/skills` |
| `RECIPES_DIR`（custom + presets） | `recipes_dir()` | `data/recipes/{custom,presets}` |
| `CANVAS_DIR` | `canvas_dir()` | `data/canvas` |

`paths.py` 的 `ensure_dirs()` 一并扩全。**不继承源端用户数据**（`isolation.md:13` 钉死数据根隔离）—— 只搬代码，不搬资产。

## 3. 路由映射表

| 源路由 | 目标路由 | 模块 |
| --- | --- | --- |
| `/neo_home/layout` GET·POST · `/neo_home/layout/reset` | `/studio/home/layout` · `/studio/home/layout/reset` | 首页 |
| `/neo_gallery/tree·list·preview·thumbnail·delete·copy_to_input` | `/studio/media/*` | 素材库 |
| `/neo_canvas/list·project·rename·delete·upload` | `/studio/canvas/*` | 画布 |
| `/rs_recipes/list·load·save·copy·delete·set_segment_duration·asset·thumbnail·export·import·add_results·set_hero·delete_sample·delete_result·director_spec` | `/studio/recipes/*` | 配方 / 导演 |
| `/rs_prompts/list_prompt_names·list_prompts·load_prompt·prompt_previews·list_prompt_lines·random_prompts·prompt_cover` | `/studio/prompts/*`（读侧） | 提示词库 |
| `/rs_prompts/save_prompt·delete_prompt·set_prompt_cover` | `/studio/prompts/*`（写侧） | 提示词库 |
| `/neo_llm/*` | `/studio/llm/*` | LLM 链 |
| `/neo_skill/*` | `/studio/skills/*` | 技能 |
| **砍掉** | `/neo_gallery/cs_*·cg_*·oss_import·waveform·video_thumb·favorites·save_video·open_folder`、`/rs_recipes/workflow·send_to_workflow`、`/neo_frames/*`、`/neo_voice/*`、`/neo_mcp/*`、`/neo_agent/*`、model_hub、backyard | — |
| **已迁** | `/neo_pose/*`（3D 姿势：状态 / 存档读写 / 画布截图 / 控制图组 + `/pose-dist/*`、`/models/*` 静态伺服）→ `/studio/pose/*` | 3D 姿势 |
| **待定** | SAM3 分割服务 | 可选追加 |

## 4. 能力闸门 `caps.py`

`GET /studio/info` 增 `caps` 字段（`GET /studio/caps` 同源一份），由 `GET /engine/manifest` 的 `families[].capabilities` 派生 + 本项目落地开关：

```
caps = {
  image:      { t2i, edit_multi_ref, negative_cfg, lora },   // 按当前选定家族
  video:      { t2va, keyframe_anchors, references, lora },  // 仅 minimaxh3
  frames_grid: "17n+5",
  ref_limits: { images: 9, videos: 3, audios: 3 },
  features:   { outpaint: false, mask_edit: false, controlnet: false,
                llm: <有 key 才 true>, sam3: false }
}
```

前端 `registry.ts` 与各页控件全部读 `caps`，**不各自判断**。

LoRA 探测（`CAPS_VERSION` 2 起）：`LORA_PRESETS` 逐字照源端三张 preset 技能 `config.json` 的 `loras`
（路径 + 强度 1.0）；`probe_loras()` 只读 `<模型根>/loras/` 磁盘，`caps.loras` 逐颗给
`{id, mode, label, path, abs_path, strength, available}`。`abs_path` **只在文件真在盘上时给**——
引擎吃绝对路径，给一条不存在的路径就是吃一次显式拒。缺文件在 `notes` 里点名缺哪几颗、该放进哪；
引擎未就绪分支同样带 `loras`。探测纯本地，不发网络请求，与引擎就绪无关。

## 5. 桌面壳（Tauri 2）

**范围**：`desktop/src-tauri/` Rust 壳。建窗（WebView2）/ 拉起引擎 sidecar / handoff 发现 / 单实例 / 无边框 / 关窗收尾 / 几何记忆。

**文件**：`main.rs`（建窗 / 启动页 / 就绪后导航）、`sidecar.rs`（拉起 python 引擎服务，挂进 Job Object，KILL_ON_JOB_CLOSE）、`handoff.rs`（读 `run/desktop_handoff.json` 拿 `{port, token}`）、`job_object.rs`、`single_instance.rs`（命名互斥体 `Local\Neo.Studio.Desktop.SingleInstance`）、`win_frameless.rs`。

**关键口径**：

- 握手文件服务侧写、壳侧读；`generation` 每轮启动递增，壳认新 `generation` 不认旧文件；端口被占时 `port` 顺延、`requested_port` 留原值。
- `token` 是桌面端口上的私有鉴权：壳注入前端 → 前端每个请求带 `X-Neo-Token` → 中间件校验。
- `open_url` 命令：scheme 门在 Rust 这一侧（只认 http / https，判据 `shell_acl_tests.rs::open_url_scheme_gate`）；用 `explorer.exe` 交地址，**不走 `cmd /C start`**——`start` 会把 URL 里的 `&` 当命令分隔符拆掉，带查询串的外链必碎。

**判据**：`cargo test --lib`（含 scheme 门）；全链路判据见 `reports/`。

## 6. 应用服务（`app/neostudio/`）

**范围**：aiohttp 服务。`/engine/*` 引擎契约（`engine_link.py` 进程内直连 EngineAPI，同进程省一次序列化）+ `/studio/*` 业务路由 + 静态托管 `web/dist`。

**文件与职责**：

| 件 | 关键实现点 |
| --- | --- |
| `launcher.py` | 桌面 / Web 入口：自检 → 建服务 → 写 handoff；引擎装不起来服务照起，`/engine/*` 显式 503 |
| `service.py` | aiohttp 装配全部路由；`/studio/info` 增 `caps` + `data_dir_note` + 五个业务根路径；**请求体上限 64MB**（画布上传要用，不设默认会先截断 48MB 级上传） |
| `fsutil.py` | `read_json` 用 **`utf-8-sig`**（PowerShell 重定向写的文件带 BOM，严格 utf-8 会让画布永远打不开）；`write_json_atomic` = `tmp + os.replace`；`safe_id` 防路径穿越；`inside_root` 防越权；媒体扩展名白名单 |
| `home_layout.py` | 首页版式形状门：`{sections, hidden_sections, order, hidden, custom, cols, hero}`；上限照源端（板块 20 / 卡 60 / 自建卡 20 / 标题 40 / 副标 60 / 图标 24 / 值 120 / URL 500 / `cols ∈ {0,2,3,4,5}`）；自建卡 `target` 白名单 `("url","recipe","skill","page")`；URL 只认 `http(s)://`；参数预设形状门 `_preset`（落点页只认 image/video、seed 键名白名单、超界显式不收，**卡照留、预设照丢**） |
| `canvas.py` | 画布项目形状门：`{nodes, connections, viewport{x,y,k∈[0.05,5]}, background_mode∈dots\|lines\|blank, title, updated}`；上限节点 400 / 连线 800 / 标题 120 / 上传 48MB；`index.json` 当可删缓存；写入走 `threading.Lock`（页面「改一下就存一次」会撞同一轮网络请求）；NaN 视口钳回；`upload` 走 `uploads.py` |
| `media.py` | 素材库：目录树 + 分页清单 + 预览 + 缩略图（缓存 `data/gallery/.thumbs/`）+ 单条删除 + `copy_to_input` + `take`。**媒体坐标收成一个 `id`** = `"<根>/<相对 posix 路径>"`（根不带尾斜杠）；直链一律后端拼好下发（列表行带 `url` 缩略图与 `src` 原文件，`neo_token` 只留在服务端）；`_resolve_id` 先认目录 id 再 `files.resolve_in`——目录坐标当文件用显式 `400 / media_id_invalid`。**三套分类口径分开不并成一套**：浏览是宽的（图/视频/音频/文本都进目录）、缩略图能力是窄的（只有出得了图的走 thumb）、引擎上传验收另是一张表；`kind` 由后端定，前端照 `kind` 过滤槽位 |
| `recipes.py` | 配方 = `recipe.json` + `assets/`；`custom` 优先于 `presets`；导演 spec 照源端：`{shared, segments:[{prompt, duration_sec, first_frame, last_frame, refs{images,videos,audios}, skill_id}], identity_images[]}`，素材解析成 input 相对名；`workflow` / `send_to_workflow` 砍掉 |
| `prompts.py` | 条目 = `.txt` + 同名封面 + `tags.json` 索引；读侧七条 + 写侧（存 / 删 / 设封面）；正文只在点读时才发（列表只发摘要，一批 `PREVIEW_MAX_NAMES` 个名字） |
| `caps.py` | 见第 4 节 |
| `tasks.py` | 任务中心持久历史落 `<数据根>/tasks.db`（引擎队列是进程内存的：读侧落库 + 重启收陈旧态 + `GET /studio/tasks`，离线有历史就留入口）；成片已被删掉的历史行逐行报 `missing` |
| `llm.py` | LLM 链，见第 12 节 |
| `sysinfo.py` | 遥测采集，见第 16 节 |
| `model_families.py` | 模型库清单缓存与家族汇总，见第 15 节 |

**判据**：`app/tests/test_studio_api.py` 逐路由覆盖（越权拒绝 / 路径穿越 / 缺文件回落 / 单条删除 / BOM 文件可读 / NaN 视口钳回 / 越上限截断）；`test_no_comfy_import.py` 覆盖全模块；`scripts/smoke_web.py` 全 `/studio/*` 路由（跑在临时数据根的一次性服务上，不污染桌面端数据）。

## 7. 前端基座（`web/src/`）

**范围**：页面描述符、共用控件、引擎客户端、样式 token。**桌面壳与浏览器共用同一份构建**。

**文件**（合计约 1.5k 行 TS）：

| 文件 | 内容 | 源参照 |
| --- | --- | --- |
| `lib/registry.ts` | 页描述符一张表三处用（首页卡 / 路由 / 页签），`ready` 闸门：没到位的不出页签不出卡、路由落回首页 | `app-registry.js` 18 条 → 只留落地页 |
| `lib/lib-modal.ts` | 素材库 / 配方弹窗外壳：几何存 localStorage、Esc·遮罩·✕ 三收、拖窗与右缘调宽、底部取用条 | `js/core/lib-modal.js` |
| `lib/media-slot.ts` | 素材方块：类型归类 + 各类上限（图 9 / 视频 3 / 音频 3）+ 技能槽位门控 + 落盘前那道闸 | `js/core/media-slot.js` |
| `lib/preset-picker.ts` | 提示词浮层（挂按钮下方）+ 骰子随机 + 池子归属唯一出处 | `js/core/preset-picker.js` |
| `lib/lightbox.ts` | 灯箱：缩放平移跨翻页保持、邻居预取与 blob 回收、异步侧栏过期丢弃；看片形态 `compact` / `bare` 两档 | `lightbox.js` |
| `lib/icons.ts` | inline SVG 图标全表（`currentColor` 描边，不用字形） | `js/core/icons.js` |
| `lib/cache.ts` | 带 TTL 的条目缓存 + 显式失效 | `js/core/cache.js` |
| `lib/media-kind.ts` | 素材类型判定唯一口径（strict 认不出给 null） | `js/core/media-href.js` |
| `engine.ts` | 引擎契约客户端（**唯一网络出口**）：`/engine/*` + `studio` 命名空间全路由封装 + 直链拼址（缩略图 / 预览 / 封面 / 配方资产，全部带握手 token）；类型与后端逐字段对齐 | — |
| `ui.ts` | 基件 + `iconBtn` / `checkbox` / `menu()`（⋯ 浮层菜单，点外与 Esc 双收）/ `modal()`（轻量弹窗，几何存 localStorage）；错误码原样上屏走 `errorBox` | — |
| `main.ts` | 路由与页签**由注册表派生**（`tab && ready && 有实现`），不再硬写页清单；顶栏页签、路由、首页卡从此处同源，加一页只在注册表点一次名 | — |
| `styles.css` | 类名与源端保持一致、续搬不改名；色值全吃 `:root` 的 `--ns-*` token，浅色档自动跟上 | — |

**落地时钉死的真实口径**（写判据时撞出来的，不是推测）：

1. `mediaKindOf` 的扩展名 lookahead 只认 `&` / `#` / 结尾，**紧跟 `?` 不认**（源端口径）；已写进判据当契约钉住。
2. `ttlCache(0)` 不会「下一次读就过期」——判定是 `Date.now() - at > ttl`，同毫秒内为假。
3. `PAGES` 改由注册表派生后，页签顺序跟着注册表书写顺序走——已把注册表顺序钉回基线，并加**页签顺序逐位钉死**的判据（派生出来的东西不写判据，就是没人发现的静默改动）。
4. 判据跑 tsc 现编产物，无扩展名 import 在 Node ESM 里 `ERR_MODULE_NOT_FOUND`：`tests/js/fix-esm-specifiers.mjs` 只给临时产物补扩展名，`src` 里的 import 形状不为判据让路。

**判据**：`npm run typecheck`（`tsc --noEmit`）零错；`npm run build`（`vite build`）成功；`npm run test:js`（tsc 现编纯模块进 `web/.tmp-*/` 再跑 node，零新增依赖）。

## 8. 首页

**范围**：意图卡页 + 原地编辑，版式落 `data/configs/home_layout.json`（**一份配置，不是一枚应用**：没有 `apps/` 目录、没有 manifest、没有运行时注册表、没有通用应用页；后端只有 `GET/POST /studio/home/layout` 这一条读写口）。

**文件**：`lib/home-layout.ts`（版式形状门 / 卡表派生 / 落位算法，纯逻辑不碰 DOM）、`lib/home-editor.ts`（原地编辑控件：卡上删除、标题区点字改、细栏列数与开关、添加卡片弹窗）、`lib/drag-reorder.ts`（落位手势自研 Pointer Events：拖拽期间完全不动 DOM，落点只按指针与真实矩形算，**不引 vendored Sortable**）、`lib/shell.ts`（外链出口两条路：壳里交 `open_url`，浏览器直连走 `window.open`）、`views/home.ts`（渲染 + 顶栏「首页」悬浮快捷面板）。全文口径与卡的字段表：`docs/home-cards.md`。

**与源端的取舍**（逐条写在 `lib/home-layout.ts` 文件头）：

1. 特效卡与七发编辑模式卡当时出局（落点页未落地）——现已随编辑页 / 技能页落地收回；
2. 「添加卡片」能配的跳转收窄成外部链接一种（`FORM_TARGETS = ["url"]`）；读门（`HOME_TARGETS`）照旧全收，旧版式里存的配方卡与技能卡照读照跳，一条不丢；
3. 落位手势不引 vendored Sortable；
4. 拆成「纯逻辑 + DOM 控件」两份，形状门与落位算法能在 Node 里跑判据，不引 jsdom。

**落地时钉死的真实口径**：

1. `uniq` 与后端 `fsutil.ids` 同口径：`value ? String(value).trim() : ""`——`String(null)` 得到的 `"null"` 是幽灵 id，会一路混进 `order` 与 `hidden`。
2. `parseHash` 放宽成 `^#?\/?`（无前导 `#` 的深链也认）。
3. 「编辑」板块默认没有卡是**假口径**——注册表里有 `ready` 的 edit 页之后板块长出卡来；判据按「默认铺的就是注册表那一叠 + 整页不能空」写。
4. **版式落后端不落本机**：桌面窗口、手机页与浏览器打开同一份首页；三份互看不见的本机存储等于每台各排一套首页——与源端 localStorage 的口径明确分道。
5. 能力矩阵从首页搬到设置页：首页说「我要做什么」，能力矩阵说「这台机器能做什么」，两者不该挤在同一页上。
6. 首页卡片弹窗的参数面板**只等 manifest 就铺**（家族 / 尺寸 / 参数三格不吃清单），LoRA 与角色候选以「在飞的那一发」交进面板（`modelRows` 收数组也收 Promise）——那一发扫描在真机是几秒到几十秒，用户不对着「读取模型家族与 LoRA 清单中…」干等。

**判据**：版式落盘 / 切页 / 深链 / 编辑态四判据；坏文件回落默认版式**不空屏**；`app/tests/test_home_layout.py`、`web/tests/js/m8-home.test.mjs`。

## 9. 出图页

**范围**：文生图输入卡 → `POST /engine/image/generate`；提示词入口；结果区。

**文件**：`views/image.ts`（页本体）、`lib/gen-memory.ts`（最近家族与参数）、`lib/job-stream.ts`（结果区收流口径）、`composer.ts`（生成页共用胶囊：家族 / 模式 / 参数 chip 行 + 模型面板 + 结果卡）。

**关键口径**：

- **绘画页不新建第二页**：`views/image.ts` 就是迁移计划里的 `views/paint.ts`——页 id 锁在用户版式的 `order/hidden` 里，改名等于把用户排好的首页拖散。
- 提示词入口：浮层挑一条 + 骰子抽一条（词库为空与服务离线分开说）；chip 行只留「存为提示词」——**增强 / 反推不在生图输入框**（生图是纯文生图，生成之前没有成片可反推）。
- **结果区收口吃带产物的那一份事件**：壳的 SSE 在终态那一拍先发 `progress` 再发 `final`；`progress` 报成功却没带产物 = 不收口，等 `final`；`final` / `timeout` 一律收口，收口时事件没有产物就补一发 `engine.job(id)` 取全快照兜底。
- **结果区留最近 4 发**（`RESULT_BATCH_LIMIT`）：新一发进来摘掉最旧一发整批；「摆到画布」交最上沿那一发。
- **打开页面先恢复最近几发**：起手读 `/studio/tasks`（落点 `page=image` / `video`），只铺成功的、成片还在盘上的（`missing` 行不摆破图）；本次会话已跑过一发就不再恢复；服务不可达就安静空着。
- **结果区点开大图走灯箱**（2026-12-05）：`bare` 形态整圈摘卡框（96vw / 94vh，`:not(.fullscreen-mode)` 让 `F` 全屏压得住）；`composer.resultCard` 给了 `onOpenDetail` 才让画面可点；灯箱吃「结果区现在这一叠」（`flattenBatches`，新在前），`←/→` 在最近几发里走。
- **记住最近用的家族与参数**（`lib/gen-memory.ts`）：形状 = `GenParamSeed` 的白名单子集（与画布节点 `metadata.params`、首页参数预设三处同一形状）；出图 / 出片各占一格（`neo_studio_gen.image` / `.video`）互不顶掉；存的家族不在这一页闸门里整发不铺（`family_not_for_page` 是内核显式拒的）；读不到一律 null 照出厂档铺；写档 = 面板逐格改动攒 400 ms 落一次 + 提交那一发立刻落档并撤掉在飞计时，空的一发不覆盖旧档；**钉回要跑在家族出厂档之后**（`composer.applyStoredValues`——构造末尾的 `applyFamily()` 会按家族声明重铺，存过的格在它之后钉才钉得住）；首页预设深链 `?preset=` 是显式意图，压过最近一档。
- 目标尺寸与内核同算法：`pyRound`（四舍六入五取偶）+ `scaleToMp` + `round32`，只封顶不放大——JS 的 `Math.round` 会把 .5 进位，尺寸正好差半格就出差 32px 的目标。

**判据**：`scripts/smoke_m9.py` 出图腿（t2i / refs / 带遮罩 / 机位改写句进请求体 + 原码判据；服务不可达走 SKIP 退出码 2，不报假失败）；`web/tests/js/` 的 `m16-models` / `m19-gen-memory` / `m20-result-lightbox`；`app/tests/test_stream_events.py`。

## 10. 出片页

**范围**：一句话加首帧出一段视频 → `POST /engine/video/generate`。

**关键口径**：帧网格 `17n+5` **只列合法值**（22/39/56/73…）；首尾帧锚点走 `first_frame` / `last_frame`；全参考 ≤9 图 / ≤3 视频 / ≤3 音频；quant / tae / upscale 参数行；播放器自带控件与全屏（**不吃**结果区灯箱 `onOpenDetail` 那一发——点下去是要播、拖进度条）。最近家族与参数记忆与出图页同一件（`neo_studio_gen.video` 一格，另含 fps / 时长 / TAE / 放大 / 音轨 / 锚点噪声）。

**判据**：`web/tests/js/m19-gen-memory.test.mjs`（两页分格）；出片链判据见 `reports/` 与 `scripts/smoke_web.py`。

## 11. 编辑页

**范围**：原图加指令，**九发模式**（`normal · blend · angle · local · pose · remove · outpaint · head_swap · body_swap`），出不出控件由闸门定。

**文件**：`lib/edit-modes.ts`（模式表 / 能力门 / refs 位序 / 目标尺寸算法 / 请求组装，纯逻辑零 DOM）、`lib/angle-orb.ts`（机位球：Canvas2D 线框球 + 机身面剔除 + 档位吸附 + 触发词改写）、`lib/mask-canvas.ts`（涂抹遮罩：笔刷/橡皮/清空/导出 PNG + 覆盖率与包围盒纯函数，空遮罩不发空图）、`lib/outpaint-canvas.ts`（扩图拖框）、`views/edit.ts`（页装配）。

**源端七发的真实实现对照**（`gen-utils.js:21-27` + 七张 preset 技能 `config.json` 逐张读实）：

| 模式 | preset 技能 | LoRA | 实际机制 | 目标端 |
| --- | --- | --- | --- | --- |
| `normal` 多图编辑 | `qwen_image_21` | ❌ | 多参考 + prompt | ✅ |
| `angle` 机位 | `qwen_image_21_camera_angle` | ❌ | 纯 prompt 模板 + `angleOrb` 三档改写 | ✅ |
| `blend` 融合 | `qwen_image_21` + `BLEND_DEFAULT_PROMPT` | ❌ | 多参考 + prompt | ✅ |
| `local` 局部重绘 | `qwen_image_21_local_edit` | ❌（源码注释明写「无额外 LoRA」）| 涂抹遮罩 canvas → **当第二张参考图**（`image-edit-panel.js:291`） | ✅ |
| `pose` 姿势 | `qwen_image_21_controlnet` | ❌ | 控制图进 refs 第 2 位 + prompt | ✅（3D 编辑器另行落地） |
| `remove` 删除 | `qwen_image_21` + `REMOVE_DEFAULT_PROMPT` | ❌ | 源端要 SAM3；目标端走「遮罩当第二张参考图」腿 | ✅ 不依赖 SAM3 |
| `outpaint` 扩图 | `qwen_image_21_outpaint` | ✅ | LoRA + 备图 + 两次缩放 | ✅（引擎 `qwen21.lora=True` 已验收） |

**关键口径**：

- **触发词逐字取自源端**：`BLEND_DEFAULT_PROMPT`（`image-edit-panel.js:51-53`）、姿势句、机位模板（三个方括号就是三档）；删除与扩图的句子照抄在常量里。
- **局部重绘这条腿逐位照源端**：涂抹遮罩 → 导出黑底白区 PNG → `POST /engine/uploads` 落盘 → 进 `refs[1]`；引擎 `mask_edit` 全家族 False，这条腿本来就是源端做法——页面写明「不是 VAE 局部去噪」。
- **机位三档只改写 prompt**：引擎 `request_fields` 没有 `angle`，档位不进请求体。**形态校正（2026-11-28）**：机位从来不在 chip 行——模式行块（`outpaintRow / localRow / removeRow / poseRow / angleBox`）排在状态行与输入卡之上、只在对应那一档出现；切进机位档一并收起提示词行（句子由球当前档位现写）。
- **扩图这条腿在前端**（`lib/outpaint-canvas.ts`）：源图按 contain 落在灰底（`128`，源端 prompt 写的是「solid gray areas」）画布中央，八向把手拖框 → 导出「灰底整图」→ 进 `refs[0]`。钉死三条：① 框必须盖住源图；② 只外扩、源图不外移；③ 单边不超过显示尺寸 4 倍。比例锁（`ratioLockBox`）把**对侧边**钉住——锚在把手那侧拖完框就不盖源图了。备图与引擎逐字对齐：`OUTPAINT_FILL = 128`、`PIXEL_STEPS = 32`、总像素 `megapixels × 1024²`——备图在调用方做（前端画布），引擎只吃成品图。
- **LoRA 三发（扩图 / 换头 / 换身）钉家族**（口径修正 2026-11-28）：闸门原先按**当前选中家族**判，家族默认落 `krea2`（没有 `lora`）→ 三发整片不出控件，而引擎 `qwen21.caps.lora=true` 明明验收了。参考端的口径是「每一发编辑固定那一张技能」（技能 config 钉着 model 与 loras，用户从来不用自己挑模型）；目标端没有技能层，**钉的东西落在家族上**：`loraFamilyFor(caps)`（第一个 `lora && edit_multi_ref` 的出图家族）与 `familyForMode(caps, mode, current)`——LoRA 三发钉死那一家，其余跟着用户挑的那一家；钉到别家时面板那几格权重与 LoRA 一格不发；`composer.setFamily()` 重铺角色行 + chip 标签 + 回灌 `onFamily`；出厂档 = `loraFamilyFor(caps)` 优先，切进 LoRA 档把面板切到钉死那一家并 toast 报名字，离开切回（`pinGuard` 挡递归）。**换脸不发**：源端 `qwen_image_21_face_swap` 吃的就是换头那颗，盘上无独立换脸 LoRA——照源端只列三颗，不自创第四发。「放大」不进编辑页模式表：引擎的 `upscale` 是出片页那条参数行，编辑页没有这一发请求字段。
- **换头 / 换身**：第二张参考图 = 要换进画面的人（`refs[1]`）；LoRA 由 `caps.loras[mode]` 注入请求体（`lora: [{path, strength}]`，路径取 `abs_path`）。
- 能力闸门只读 `/studio/caps` 那一张表——家族不吃多参考时编辑页整页没有腿，九发全部不出控件并逐条自述（`capability_unsupported` 原码上屏，不粉饰成「生成失败」）。
- CSS 新块一律 `.neo-gallery-edit-*` 同族命名，**不嵌进 `@media`**（嵌进媒体块的基础规则在窄窗口下整块失效——姿势页踩过的坑）。

**判据**：`web/tests/js/m9-edit.test.mjs` / `m14-edit.test.mjs`（拖框几何穷举 / LoRA 注入与闸门 / payload 逐字段 / 页面形态闸 / 模式表九发逐字）；`scripts/smoke_m9.py` 判据 33–35（`caps.loras` 三颗齐 / 扩图腿 / 换头腿——要「GPU 闸开 + LoRA 在盘上 + 出图家族验收 `lora`」三样齐才跑，缺任一头记 SKIP 并点名）。真 GPU 冒烟（RTX 5090 D v2 24G）：扩图腿真跑通过；换头腿在 `ref_resolution=1024` 下 **CUDA out of memory**——**OOM 记 SKIP 不记 FAIL** 并照抄引擎原话，降档跑法 `NEO_SMOKE_REF_RES=640`；换家族前先 `POST /engine/session/unload`（引擎 `vram_budget` 闸门只在会话第一次装载时执法）。

## 12. LLM 链 + 反推 + 技能

**范围**：五条链（增强 / 图片反推 / 视频反推 / 故事板 / 自由对话）+ 技能页 + 词库写侧。

**文件**：`app/neostudio/llm.py`（**只走 OpenAI 兼容端点**——源端本机 8080 属 ComfyUI 侧，目标端起不来；key 走现有 `keys.py`）、`lib/llm-view.ts` / `lib/reverse-view.ts`、`views/reverse.ts` / `views/reverse-video.ts`、`lib/skills-view.ts` / `views/skills.ts`。

**关键口径**：

- **LLM 设置照参考端重铺**（口径修正 2026-11-28）：供应商档带参考端元数据（`show_api_key / requires_api_key / model_mode`）下发，设置页照 `studio/web/llm-setting.js` 铺形态（密钥格随档显隐、模型名下拉/手填两态、端点折进「自定义端点」）；密钥闸门改按档与端点判（`llm.requires_api_key` / `llm.is_ready` 喂 `caps.features.llm`）：LM Studio（`http://127.0.0.1:1234/v1`）、Ollama（`11434`）与局域网端点**不收 key**；模型名从端点自动取（`/api/v1/models` → `/api/tags`+`/api/ps` → `/v1/models`）。参考端的本地 GGUF / Native 两档目标端无对应物，不搬。
- **退役「视觉模型名」**：目标端自创过一格 `vision_model`（空着就把反推挡在 409），参考端没有——已全摘。反推吃「请求体 `model` → 配置档模型名」，只有模型名空着才 409（`llm_model_missing`）。视觉能力**只上报不校验**：`parse_service_models` 透传端点声明（`capabilities.vision` / `supported_input_modalities` 含 `image`），不猜模型名、不做闸门（没有统一标准）；能力只出现在设置页，反推页不查能力也不因能力挡钮；带图请求被端点回 4xx 且响应提到不吃图时，`llm_http_error` 消息尾巴补一句人话（错误码不变）。
- **密钥只进不出**：读侧只有掩码（`api_key_masked` + `api_key_set`），值交回前端是空串——进度面板每秒重画，明文进页面就是进 devtools。
- **反推两条页形态照参考端**：图片反推逐 token 上屏（`/studio/llm/stream task=reverse`）+ 旁车 `.txt`；视频反推页 = 播放器 + 时间窗滑轨（刻度 = 采样落点）+ 帧数 chips + 出正文才现身的答案框 + 框外状态句 + 起手卡片，抽帧带时间戳、旁车 `.rp.txt`（不覆盖生成参数的 `.txt`），类名 `.ns-revvid-*` 不改名。
- **技能降级为「markdown 正文 + 默认参数」**，`workflow.json` 整条出局；技能页两池清单 + 编辑面板（预设池只读，写侧只认自定义池）；15 条预设。
- 无 key 时页面自述不可用（**不给只会报错的按钮**）；增强链流式落屏。

**判据**：`web/tests/js/` 的 `m11-llm` / `m11-skills` / `m15-reverse`；设置页形态判据 `m11-ui`。

## 13. 画布页

**范围**：纯前端画布（离线可铺可存可重开），生成走引擎两条链（出图 / 出片节点）。

**文件**：`lib/canvas-geometry.ts`（视口变换 k∈[0.05,5] / 屏幕↔画布坐标 / 命中测试 / 贝塞尔连线路径）、`lib/canvas-store.ts`（节点+连线状态 / 撤销 / 上限 400·800 / 脏标记 / 未知类型回落）、`lib/canvas-handoff.ts`、`views/canvas/`（`nodes.ts` / `connections.ts` / `interactions.ts` / `gen.ts` / `page.ts` / `context.ts`）。

**关键口径**：

- 渲染 = DOM 节点层（CSS transform 承担视口）+ 单张 SVG 连线层。
- **类型边界**：`CanvasProject.nodes` 是松类型，在 `canvas-store.ts` 定义精确 `CanvasNode` / `CanvasConnection`，在 API 边界归一化，默认值与后端 `_clean_node` 逐位对齐（type `text`、340×240、position 0/0、k 1.0、background `dots`）。
- `CanvasSummary.nodes` 改可选：索引条目两端都只发 `{id, title, updated}`（后端不动，与源端逐位一致）。
- **离线判据 = `engine.health()` + `service_unreachable`**（`main.ts` 已有机制，不是 `/studio/status`）：锁前复探一次、WS 抖动不算掉线、解锁还原用户自己的锁状态、底部居中胶囊。
- **配方节点先不支持**：读进来 `type:"recipe"` 渲染成正文面，存回去类型原样保留（后端已写明），以后支持了旧画布不坏。
- 生成节点重铺时 `applyStoredValues` 把 `metadata.params` 整份钉回——「参数随画布落盘」落得住全；连跑两节点，两条进度流各自收流。
- 交互：拖节点 / 缩放 / 框选 / 连线拖拽 / 右键加节点 / 键盘删除；拖进本地素材四类落点；结果板「摆到画布」——单张在结果卡上、整批在结果条 `.ns-gen-results-bar` 上，**不在输入框 chip 行里**。

**判据**：① 离线可铺可存可重开，存完重开节点/连线/视口/背景四项逐位还原 ② 连跑两节点各自收流 ③ 400 节点 / 800 连线越限上屏 ④ 带 `recipe` 的画布打开不崩、回落正文面、存回类型不丢；`web/tests/js/m10-canvas.test.mjs`。

## 14. 素材库页 + 提示词库页

**素材库**（`lib/gallery-layout.ts` / `lib/gallery-grid.ts` / `lib/gallery-masonry.ts` / `views/assets.ts`）：

- **页面定名 `assets`，不叫 `gallery`**：后端媒体根 id 就叫 `gallery`（磁盘上是 `data/gallery`，改名要迁用户数据，不值得）；页若同名，`mediaList({id:"gallery/…"})` 里的 `gallery` 是根、`#/gallery` 里的 `gallery` 是页，读代码的人要在两层同名之间分辨。定名在这一步定——等用户把卡排进首页之后再改名就要迁版式。
- **排版 = 等宽列 + 最短列装箱**，卡片高度由 `aspect-ratio` 钉死：默认朝向 3:4，拿到真像素后按 0.92 / 1.1 分三档（3:4 / 1:1 / 3:2）——分档让同一批卡片高度落在少数几档上，装箱不留空缝；`aspect-ratio` 固定后图片加载成功与否都不改变卡片高度，不会出现「图片一加载整屏往下蹿」。列数由 `ResizeObserver` + `requestAnimationFrame` 重算；尺寸滑杆改的是卡宽，不重新拉数据。
- **目录卡只进不出**：三棵根里都是用户自己铺的层级，删目录不是素材库该办的事；目录的勾选态不参与取用——目录不是素材槽位。封面吃后端下发的 `cover_url`，没有封面走占位。
- **取用一律走 `POST /studio/media/take`**：素材库里的文件要先落进输入根，引擎才吃得到那条 path。前端手拼 `inputUrl` 的旧链整条删除；输入卡上的入口与编辑页取源图走同一副面板——同一件事不在两处各摆一副界面。
- **取用口径吃后端 `kind`**：`acceptsPick(accept, kind)` 不再吃文件名正则；`PickedMedia` 带 `id` / `filename` / `subfolder` / `kind`。目录与文本不进槽位——走灯箱浏览。
- 判据：`scripts/smoke_m9.py` 判据 7–13（三根齐 / 列表行带齐 `id`·`url`·`src`·`kind`·`thumb_ok` / 缩略图直链出 `image/*` 字节（token 在前端手里拼不出这条链）/ take 落输入根并交回 path / take 的 path 直接进 `refs` 出图 / 删除按 id 落盘 / 认不出的根显式报错码不静默给空列表）。

**提示词库**（`lib/prompts-view.ts` / `views/prompts.ts`）：

- 页壳照素材库那一副（`ns-g-*` 一族），只补词库独有的四样：正文摘要行、池子角标、送生成动作排、空态句。词库卡是文字卡，网格走 `auto-fill` 等高格子，不套素材库按朝向装箱的列算法；卡片宽度滑杆各记各的偏好（`neo_studio_prompt_card_w`，200–420px）。
- **送生成走交接槽，不走 URL**：一条提示词是整段文字（多行、上千字常见），塞进 hash 会把地址栏撑爆。槽存在模块里（`setPromptHandoff` / `takePromptHandoff`），取走即清、配 TTL 120s 防「昨天点的词今天突然冒出来」；生图页取 `image` 那一发、生视频页取 `video` 那一发，页根进 DOM 就取，不等引擎就绪。正文只在点这一发才读（列表只发摘要）。
- **池子规则只有一处出处**：`preset-picker.ts` 改吃 `prompts-view.ts` 的 `isVideoPromptName` / `promptDisplayName`——两边各写一遍迟早分叉，钉成契约判据（首段 `video/` 归视频池，唯一出处）。

**冒烟钉住的一条硬口径**：`run_job` 只认 200/201 是**错的**——受理码 **202** 必须认（`smoke_web.py` 钉的就是 202）；被拒 / 失败的原 body 打进 detail，非 JSON 响应不当 dict 取。

## 15. 模型库

**现行口径 = 家族只有一个来源：引擎的 header 签名**（2026-12-03 收口，手动「目录 / 名称 / 单文件」规则层整层删除，`data/configs/model_families.json` 停读停写）。完整口径、删除理由、真机签名缓存数字、「家族识别」窗与边界：**见 [docs/models-library.md](models-library.md)**，本文不重复。

**清单读取路径三层**（破任何一条都是「刷新看不见」或「整屏陪卡」，实测数字在 [dev.md](dev.md)）：

| 层 | 件 | 口径 |
|---|---|---|
| 引擎 | `neolab.engine.registry.list_models` | 进程内 memo：同指纹不重判；交出去的是行的浅拷贝 |
| 后端 | `model_families.listing_cached` + 三条路由 | 整发扫描跑在 `asyncio.to_thread`；缓存 TTL 30 s，键吃模型根 / 签名缓存文件指纹 / 引擎就绪位 / lite 位；`?lite=1` 只出挑候选要用的字段；写侧点名作废 |
| 前端 | `web/src/lib/model-cache.ts` | 全工程**唯一一份**清单缓存：TTL 30 s 与后端同口气、在飞去重、lite 与全量各占一格、作废后在飞的那一发结果不落盘。**页面里不许写第二份清单缓存** |

- 接口口径：`engine.modelsLibrary(lite)` → `/studio/models`（或 `?lite=1`）；接口回非 JSON 报 `bad_response`（旧进程 + SPA 兜底不再剩一句 TypeError）。
- 生成页家族面板的过滤四条线（主模型 / TAE·放大器 / LoRA / TE·VAE 各吃各的签名与认不出口径）：**见 [architecture.md](architecture.md)「模型面板的家族过滤」**。
- 产物坐标只吃根内相对名（`engine.ts:artifactName` / `artifactMediaId` 归一——引擎交回的是绝对路径，整条塞进 `output/<绝对路径>` 后端一句 `path_forbidden` = 缩略图与详情破图）。

**判据**：`web/tests/js/m16-models.test.mjs` / `m18-model-cache.test.mjs`、`app/tests/test_model_families.py` / `test_model_listing_cache.py`、引擎侧 `test_registry_list_models_memo.py`。

## 16. 任务中心 + 监控页

**任务中心**（`lib/tasks-view.ts` / `lib/queue-panel.ts` / `app/neostudio/tasks.py`）：

- 队列面板读数条 = 显存**已用/总量**（NVML 驱动级，`pynvml`，torch 只兜底）+ 内存，60%/85% 变色、「清理」报释放量（卸载模型报的是清理前后显存差值，读得出差值才报）。
- 持久历史落 `<数据根>/tasks.db`：读侧落库 + 重启收陈旧态 + `GET /studio/tasks`，离线有历史就留入口；成片已被删掉的历史行明说「产物已不在」（逐行报 `missing`，缩略格换占位、点开落去输出目录）。
- 结果卡两枚动作「打开所在目录 / 删掉这张」（走 `/studio/media/delete` 真删）；引擎 sidecar `.json` 不进结果板、计数与画布（`mediaArtifacts` 走 strict）。

**监控页**（`views/monitor.ts` / `lib/monitor-view.ts` / `app/neostudio/sysinfo.py`，2026-12-04）：顶栏系统组多一页 `#/monitor`——引擎 / 显存 / 驻留 / 逐段耗时 / 近期作业。信息架构照 Strata 的 Monitor，数据面换成本引擎契约，**不引第二套 UI 框架**。完整口径（数据面四条 / 采集三级兜底 / CPU 差分 / 驻留账说法 / 采样生命周期 / 宽屏档 / spans 与 `timings.jsonl` / 作业表四段墙钟 / 明账不编数）：**见 [web.md](web.md)「监控页」一节**，本文不重复。

## 17. 开机向导 + 设置页

**开机向导**（`views/wizard.ts` / `lib/wizard.ts`）：缺口 · 取件 · 预装载，一路走到底。

**设置页**（`views/settings.ts` / `lib/settings-view.ts`）：

- 数据目录旋钮（留空 = 回到安装目录默认）+ 路径与界面 + 手机连接（局域网监听与配对二维码）+ 本机能力（能力矩阵）+ 模型（LLM）供应商档。
- **设置入口统一** = 顶栏右端那枚齿轮图标位（`.ns-head-btn#ns-settings-btn`，注册表不给 `tab`、页签条不吃这一格宽度）+ 首页一张直连卡（卡面一行不折，副标题截字）。
- LLM 供应商档形态见第 12 节；模型源 Token / LLM api_key 的凭证口径见 [architecture.md](architecture.md)「本机凭证」。

## 18. Web 端

**范围**：同一份前端构建的另一种打开方式，不做第二套 Web 代码。口径全文见 [web.md](web.md)：直连（`python -m neostudio.launcher`）、局域网监听（只绑某块网卡时回环一起带上）、手机配对（一次性令牌 5 分钟过期、二维码前端现场生成不引第三方库）、静态资源 `no-store`、窄屏档两档媒体查询。

**判据**：`scripts/smoke_pair.py` 13 项全 PASS。

## 19. 打包发布（进行中）

`cargo tauri build` 出 NSIS 安装器 + 便携 exe；`packaging/build.ps1`（带 `--collect-all neolab`，**严禁**在 `app/` 下裸跑 `pyinstaller`——产物一样、运行时缺件）；CI workflow；未签名说明。**脚本与 workflow 已落盘，未跑发布构建**——状态见 README 模块表。

## 20. 导演页（未开工）

- **前置 = 引擎侧锚点原语（E1）**：官方布局步只认 `first` / `last`、每锚点固定 1 帧，源端的多帧单次与跨段连续性都要自研布局步。规格、判据与出局条件见 `neo-engine-lab/docs/director-continuity-spike.md`（**在引擎仓库，不在本项目范围**）。E1 先跑 parity spike：同配方同种子与源端桌面端 A/B 出片。
- **parity 不过则降级**为「分段出片 + 首帧链锚点 + ffmpeg 接缝」，页面不宣称源端连续性，此时工作量与判据按降级路径重定。
- `views/director.ts` + `timeline.ts`：配方条 + 时间轴（68px 净高、勾选框、⋯ 段菜单、缩放档）+ 生成坞。
- 逐段出片：`duration_sec` → 帧数 **`17n+5`** 映射，越窗显式拒绝上屏（`frames_invalid`）；首帧 / 尾帧 / 参考素材走 `first_frame` / `last_frame` / `ref_images`（仅 `minimaxh3`）；段产物回填时间轴 + `add_results` 落配方。
- **前置确认**：导演页只在 MiniMax H3 家族可用（`krea2` / `qwen21` 无 video 能力）——写进 `caps`，页面自述原因，不出控件。
- 判据：一份三段配方逐段出片成功；帧数越格上屏 `frames_invalid`。

## 21. 可选追加（按需排期，不进主线）

- **3D 姿势编辑器**：**已落地**（2026-11-27）——姿势包原样进目标端（SPA 只出 iframe + 一条工具条，桥契约逐字照参考端），落地记录见 [PROGRESS.md](../PROGRESS.md)。
- **SAM3 分割服务**（`sam3_seg.py`，独立模型依赖）：**未迁**——删除模式已走「遮罩当第二张参考图」这条腿，不依赖 SAM3；点选分割要做得单独迁这一服务。
- **引擎侧 LoRA 注入**：**已验收**（`neo-engine-lab`，`qwen21` 的 `capabilities.lora = True`；请求契约里**没有 mode 字段**——扩图 / 换头 / 换身 = LoRA 集合 + 参考顺序 + 提示词模板 +（可选）备图，全由调用方组合，引擎不预设模式）。前端侧已落地（见第 11 节），引擎 `lora` 能力位一验收就出控件。

## 22. 风险清单

| # | 风险 | 影响 | 缓解 |
| --- | --- | --- | --- |
| 1 | ~~Pillow 未在目标 venv~~ | ~~缩略图~~ | **已解除**：venv 实测 Pillow 12.3.0 |
| 2 | 导演页仅 `minimaxh3` 可用 | 导演页范围 | 写进 `caps`，页面自述；需引擎补视频家族才能扩 |
| 3 | 扩图 / 换头 / 换身依赖 LoRA | 编辑页少 3 发 | **已解**：前端这条腿落地（`caps.loras` 探测磁盘 + 注入请求体），引擎侧 `qwen21` `lora=True` 已验收；界面闸门口径 =「模式钉死家族」（`loraFamilyFor` / `familyForMode`，参考端「技能钉模型」同一条线）；真 GPU 冒烟扩图腿已跑通，换头/换身在 24G 卡 + `ref_resolution=1024` 下显存不够（降档 `NEO_SMOKE_REF_RES=640` 或更大显存的卡） |
| 4 | 删除依赖 SAM3 服务 | 编辑页少 1 发 | **已解**：删除走「遮罩当第二张参考图」（源端 `refs[1]` 同一位），不依赖 SAM3 |
| 5 | 画布连跑多节点 = 多个引擎作业排队 | 画布体验 | 引擎队列串行已可用；前端做「一次只跑一个」的排队提示 |
| 6 | aiohttp 默认请求体上限截断 48MB 上传 | 画布上传 | `service.py` 装配时显式设上限（64MB） |
| 7 | 源端 2.6MB JS 里的 ComfyUI 侧模块是死码 | 若误搬 | 只按第 3 节路由表逐条移植，不整片搬 |
| 8 | **导演页的成片连续性要引擎侧锚点原语** | 导演页前置 | 官方布局步只认 `first`/`last`、每锚点固定 1 帧（`before_denoise.py:270-340`）。上游 ComfyUI 内核已有这套 machinery（`ldm/minimax/model.py:379` + `context_windows.py`），引擎侧是**往 diffusers 移植**；规格与判据见 `neo-engine-lab/docs/director-continuity-spike.md`（E1 spike，**在引擎仓库**）。parity 基线要钉源端内核版本号（上游 `v0.44.0`）。parity 不过则降级为「分段出片 + 首帧链锚点 + ffmpeg 接缝」 |

## 23. 开工前确认（已按默认口径落定）

1. **Pillow**：✅ 已确认在 venv（12.3.0），缩略图不降级。
2. **导演页仅 MiniMax H3 可用**：按接受处理——写进 `caps`，页面自述原因，不出控件。
3. **数据根完全隔离**：维持（`isolation.md:13`）——源端现有 gallery / prompts / skills / recipes / canvas 资产不出现在新端。

## 24. 总验收

- **模块验收以 [README「模块与能力」表](../README.md) 为准**；逐轮判据记录在 [PROGRESS.md](../PROGRESS.md)，判据证据落 `reports/`。
- **全程铁律**：与原版桌面端**可同时运行**（锁名 / 端口 / 数据根三者互不重叠，逐条见 `docs/isolation.md`）；错误码原样上屏，UI 不粉饰（`capability_unsupported` 不许显示成「生成失败」）。