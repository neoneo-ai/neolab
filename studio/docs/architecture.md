> **中文**（本文，主档）· **English**: [architecture.en.md](architecture.en.md)

# 架构

## 进程拓扑

```
┌─ Tauri 壳 (Rust, desktop/src-tauri)
│   ├─ 单实例互斥体  Local\Neo.Studio.Desktop.SingleInstance
│   ├─ 拉起宿主 sidecar（挂进 Job Object，KILL_ON_JOB_CLOSE）
│   ├─ 读 run/desktop_handoff.json 拿 {port, token}
│   ├─ 无边框窗口 / 拖动 / 最大化 / 几何记忆 / 关窗收尾
│   └─ WebView2 加载前端（dev: vite devUrl；prod: 静态托管的 web/dist）
│
├─ Node 应用服务 (host/, Cordis 微内核 + Fastify)
│   ├─ engine_link.ts  引擎 HTTP 子进程（拉起 neolab.core.server + 健康轮询 + 三态闸门）
│   ├─ /engine/*   引擎契约路由（health/manifest/models/jobs/image/video/cancel/unload，代理到引擎端口）
│   ├─ /studio/*   素材库 · 配方 · 技能 · 设置 · 任务中心（数据根持久化）
│   ├─ 引擎服务面   产物文件服务 / 参考上传 / SSE 进度流 / handoff token 鉴权
│   └─ 静态托管 web/dist  → 浏览器直连同一份 UI（Web 端）
│
├─ 引擎 (engine/, Python, neolab.core.server)  ← 宿主拉起的 HTTP 子进程
│
└─ 前端 (web/, Vite + TS)  ← 同一份构建，桌面壳与浏览器共用
```

**桌面端与 Web 端不是两套代码**：前端只有一份，桌面壳只是「带进程生命周期管理的 WebView2 容器」。
这正是 Unsloth Studio 的做法（`site-packages/studio/{src-tauri,backend,frontend}`）。
阶段 2 起后端从 Python/aiohttp（`app/neostudio`，已退役）换成 Node/TS 宿主（`host/`）：
Cordis 微内核 + 薄缝层（`ctx.studio.{paths,config,http}`），引擎从「进程内直连」改为「HTTP 子进程」。

## 目录结构

```
Neo-Studio/
├─ desktop/src-tauri/
│  ├─ Cargo.toml                # tauri = "2"
│  ├─ tauri.conf.json           # identifier ai.neoneo.neostudio, withGlobalTauri
│  ├─ build.rs
│  ├─ src/
│  │  ├─ main.rs                # 建窗 / 启动页 / 就绪后导航
│  │  ├─ sidecar.rs             # 拉起 Node 宿主（node host/dist/host.js），挂进 Job Object
│  │  ├─ handoff.rs             # 读 run/desktop_handoff.json 拿 {port, token}
│  │  ├─ job_object.rs          # KILL_ON_JOB_CLOSE 兜子进程
│  │  ├─ single_instance.rs     # 命名互斥体
│  │  └─ win_frameless.rs       # 无边框 / 拖动 / 最大化 / 几何
│  ├─ capabilities/default.json
│  └─ icons/
├─ host/
│  ├─ src/
│  │  ├─ host.ts                # 入口：参数 → 数据根 → 引擎子进程 → bind → 握手/就绪行
│  │  ├─ app.ts                 # Cordis 装配（内核 + 缝层 + 插件）
│  │  ├─ kernel/                # cordis.ts / seam.ts / http.ts / studio.ts（薄缝层）
│  │  ├─ core/                  # paths/settings/files/uploads/library/home_layout/engine_link/
│  │  │                          #   model_catalog/model_families/model_hub/media/preview/llm/
│  │  │                          #   task_center/canvas/prompts/skills/recipes/pose/cloud/...
│  │  ├─ plugins/               # 路由插件（files/media/models/tasks/... + static/engine_proxy）
│  │  └─ tests/                 # vitest 判据（按模块对）
│  ├─ scripts/parity.mjs        # 双栈对照台架（迁移工具；Python 参照栈退役后仅留档）
│  └─ package.json  tsconfig*.json
├─ web/
│  ├─ src/
│  │  ├─ main.ts                # 路由与页签
│  │  ├─ engine.ts              # 引擎契约客户端（唯一网络出口）
│  │  └─ views/{home,image,video,tasks,models,settings}.ts
│  ├─ index.html  vite.config.ts  tsconfig.json  package.json
├─ packaging/build.ps1          # cargo tauri build → NSIS + 便携 exe（host/ + runtime/node.exe 随包）
├─ docs/  reports/  scripts/
├─ README.md  PROGRESS.md  package.json
```

## 握手文件（照 Unsloth 的 `run/desktop_backend.json` 形状）

```json
{
  "schema_version": 1,
  "kind": "tauri",
  "token": "<hex32>",
  "token_sha256": "<hex64>",
  "app_pid": 0,
  "backend_pid": 0,
  "generation": 1,
  "requested_port": 8765,
  "port": 8765,
  "started_at_ms": 0,
  "updated_at_ms": 0
}
```

- 服务侧写、壳侧读；`generation` 每轮启动递增，壳认新 `generation` 不认旧文件。
- `token` 是桌面端口上的私有鉴权：壳注入前端 → 前端每个请求带 `X-Neo-Token` → 中间件校验。
- 文件落 `run/desktop_handoff.json`（git 忽略），端口被占时 `port` 顺延、`requested_port` 留原值。

## 本机凭证（模型源 Token / LLM api_key）

- **读侧永不见明文**：`/studio/models/hub/state`、`/studio/models/hub/settings` 与 `/studio/llm/config`
  只回「填过没有」的位（`hf_token_set` / `ms_token_set` / `api_key_masked` + `api_key_set`），值交回
  前端是空串 —— 进度面板每秒重画，明文进页面就是进 devtools。
- **只写本机那两份文件**：`configs/model_hub.json` 与 `configs/llm_config.json`，权限随所在目录走；
  凭证只由出网请求头消费（`model_hub.source_headers` 的 `Authorization` 与 `llm` 的那一路）。
- **不进 git**：数据根可被 `NEO_STUDIO_DATA` / 锚点指针钉到任意位置（含仓库里任何一层，
  `paths._resolve_data_dir`），`.gitignore` 按「目录名 + 文件名」两头兜（`configs/`、
  `**/model_hub.json`、`**/llm_config.json`、`**/*.local.json`、`.env*`）。判据
  `tests/test_git_hygiene.py` 用 `git check-ignore` 真查规则，并钉「跟踪清单里不许出现这些名字」。
  缺口清单的真源已迁去引擎侧（`engine/src/neolab/core/catalog/models.json`，Studio 经
  `paths.engine_src_root()` 解析、不再随包副本），原先那条「目录资产不许被挡」的守卫随迁出退役。
- **清除要显式**：保存口是 merged 语义（留空 = 不改），清除必须发显式空串（前端「清除 Token」按钮）。
- **已知限制（当前接受）**：盘上那一份是明文，随数据根目录的权限走。落盘加密（DPAPI 一类）做过
  一轮后撤下 —— 它绑机器 + 用户，换机即「Token 没了」，对单用户桌面包换不到对等收益；要收紧时
  接三处即可：写侧包、读侧解、解不开当「没填」。


## 前端 ↔ 引擎契约映射（落点表）

| 页面 | 引擎落点 |
| --- | --- |
| 首页 | `GET /engine/health` + `GET /engine/manifest`（能力矩阵 = UI 唯一真值） |
| 生图 | `POST /engine/image/generate`（prompt / cfg / sampler / scheduler / refs / lora / attn） |
| 生视频 | `POST /engine/video/generate`（帧网格 `17n+5` 只列合法值 22/39/56/73…；首尾帧锚点；全参考 ≤9 图 / ≤3 视频 / ≤3 音频；quant / tae / upscale） |
| 任务中心 | `GET /engine/jobs` + `GET /engine/jobs/{id}/events`（SSE）+ `POST /engine/jobs/{id}/cancel` + `POST /engine/session/unload` |
| 模型库 | `GET /studio/models`（引擎行 + **签名家族** / 角色 / 码制计数 / 失败码统计；清签名缓存重扫 `POST /studio/models/scan`（默认只清 `unsupported(...)` 那些，全清要 `all=true`）；手动规则写侧 `POST /studio/models/rules` 已随规则层删除（旧请求显式 404/405）；引擎平铺全表照旧是 `GET /engine/models`） |
| 设置 | 模型根 / 输出目录 / 端口 / 局域网监听 / 主题与语言 |

错误码**原样上屏**（`capability_unsupported` / `frames_invalid` / `refs_limit` / `size_not_aligned` …），
与引擎「不静默降级」口径对齐：UI 不许把 `capability_unsupported` 显示成「生成失败」。

## 模型面板的家族过滤（主模型 + LoRA 下拉）

生成页第一枚胶囊（`composer.modelPanel`）里的下拉按家族自动过滤，两条口径分开：

| 候选 | 过滤依据 | 认不出时 |
| --- | --- | --- |
| 主模型（DiT） | `lib/models-view.ts:familyMatch`：**只吃引擎签名 `engine_family`**（2026-12-03 手动规则层删除，没有"后端家族"第二条腿） | 落「未分类」，只在「显示全部模型」里出现 |
| TAE / 放大器 / LLM（引擎不给签名的附属位） | 不认家族：`familyMatch` 对家族名一律 false | 生成面板走家族 `RoleSpec` 出厂默认，那一格明说「没有签名可认」；挑别的勾「显示全部模型」 |
| LoRA | **只吃引擎的 LoRA header 键签名**（`registry.lora_family` → `engine_family`） | `unsupported(lora_family_unsupported)` / `n/a` 不是家族名，不进任何家族的候选 |
| TE / VAE（图像 / 视频 / 音频） | **只吃引擎的形状签名**（`registry.te_family` / `registry.vae_family` → `engine_family`），VAE 再叠 `vae_kind`（image / video / audio）的 kind 分家 | `unsupported(te_family_unsupported)` / `unsupported(vae_family_unsupported)` / `n/a` 不是家族名，不进任何家族的候选；视频 / 音频按 kind 定，文件名只是 hint |

- LoRA 没有第二条腿（`loras/QwenImage2512/` 那 35 发就是例子）：签名零命中 =
  `unsupported(lora_family_unsupported)`，不进任何家族的候选 —— 以前目录规则把它归进 `qwen21`
  时，把它当候选就是把「用户说的家」说成内核验收。规则层已删，只剩签名。
- TE / VAE 同口径：`text_encoders/` / `vae/` 按目录归进某一家的是「用户说的家」，内核按形状
  签名闸门 —— 目录 / 名称认出的 TE / VAE 不当候选（`lib/models-view.ts:componentCandidates`）。
  视频 / 音频 VAE 不靠文件名区分（`/video/i`、`/audio/i` 那两行正则被删），按引擎 `vae_kind`
  由 `registry.vae_kind_of`（header 形状：video = quant_conv 48→24 + decoder.mask_token，
  audio = dec_in_proj 2048→32 + pre_block/mean_proj/logs_proj；图像 = q1/q21 那套解剖）说出的 kind
  定分：`video_vae` 槽只收 kind=video，`audio_vae` 槽只收 kind=audio，图像槽只收 kind=image，
  「显示全部模型」丢家族收窄，不丢 kind 收窄。
- 已选 LoRA 会**反向限定主模型**：`inLoraScope` 要求每一发已选 LoRA 都吃得下这一发 DiT
  （LoRA 只能注入同家族）。只属于另一家时面板自动切到那一族并 toast 说明；两家的 LoRA 都选了
  就没有一发 DiT 同时吃得下，主模型候选清空并把冲突写进提示，不静默丢 LoRA。
- 换家族 / 切「显示全部模型」/ 模型清单回来都要重铺 LoRA 下拉（`fillLoraRows`）：选中项不在
  新候选里就落到第一发候选，不留下「面板写着 qwen21、请求体发的是 krea2 那发」。
- 「显示全部模型」回到 lora 全表，标签上写清每一发被判成哪一家 / 判不出；模型库的 LoRA 行钉
  同一份口径的家族徽标（`LoRA · qwen21` / `LoRA · 引擎判不出`）。
- 判据：`web/tests/js/m16-models.test.mjs` 第 6 段（LoRA：纯逻辑 + composer / 模型库页面契约）与
  第 7 段（TE / VAE：纯逻辑 + composer / 模型库页面契约）、
  `tests/test_model_families.py::test_lora_engine_family_is_the_filter_source`（LoRA 后端那一串口径）
  与 `tests/test_model_families.py::test_vae_kind_passes_through`（VAE kind 后端透传）。

## 模型库清单的读取路径（缓存、线程与 lite 形状，2026-12-03）

`/studio/models` 是模型页、生成页家族面板与首页卡片弹窗共同吃的一发：一发 = 扫盘 + 逐发 header
家族判定 + 家族汇总 + 911 行 JSON。三层各守一段（破任何一条都是「刷新看不见」
或「整屏陪卡」，实测数字在 [dev.md](dev.md)）：

| 层 | 件 | 口径 |
|---|---|---|
| 引擎 | `neolab.core.registry.list_models` | 进程内 memo：同指纹不重判（模型根 + 全库文件 `(路径, mtime_ns, size)` + 签名缓存文件 `(mtime_ns, size)` + 家族集 + `detect` 位）；交出去的是行的浅拷贝。量化形态落进签名缓存（`qform:` 命名空间，含 `plain`；读不动的空串不落盘） |
| 后端 | `model_families.listing_cached` + 三条路由 | 整发扫描不挂事件循环（同步扫盘 = 同一时刻的 `/engine/manifest` 与其余 UI 请求全排队；旧参照是 `asyncio.to_thread`）；缓存 TTL 30 s，键吃模型根 / 签名缓存文件指纹 / 引擎就绪位 / lite 位（**规则文件指纹随规则层删除一起退场**）；`?lite=1` 只出挑候选要用的字段（跳过家族汇总与计数）；写侧（清签名重扫、取件补齐落位 `_finish`）点名作废 |
| 前端 | `web/src/lib/model-cache.ts` | 全工程**唯一一份**清单缓存：TTL 30 s 与后端同口气、在飞去重、lite 与全量各占一格、作废后在飞的那一发结果不落盘（`generation` 位）；引擎在线即预热（`main.ts`），进首页编辑态与开卡片弹窗也预热。**页面里不许写第二份清单缓存** |

- 首页卡片弹窗的参数面板**只等 manifest 就铺**（家族 / 尺寸 / 参数三格不吃清单），LoRA 与角色候选
  以「在飞的那一发」交进 `composer.modelPanel`（`modelRows` 收数组也收 Promise，行一到就重铺）：
  旧口径是 `Promise.all([manifest, library])` 都到手才铺面板 —— 那一发扫描在真机是几秒到几十秒，
  用户对着「读取模型家族与 LoRA 清单中…」干等。
- 刷新口径逐条不破：新权重落盘 / 清过签名缓存 / 注册新家族 / 换模型根 = 引擎指纹变 → 逐发重判；
  清签名重扫 = 后端缓存作废；补齐落位 = 后端 + 前端两侧一起作废（`done_count` 变大即触发）。
- 判据：`engine/tests/test_registry_list_models_memo.py`（memo 边界与 `qform:` 落盘）、
  `host/tests/model_families.test.ts`（lite 形状 / 命中 / 作废 / TTL / 键敏感性 / 路由线程 /
  补齐落位作废）、`web/tests/js/m18-model-cache.test.mjs`（去重 / 作废代数 / 失败不缓存 / 预热 /
  页面契约）、`web/tests/js/m8-home.test.mjs`（「面板先开、清单随后补」）。

## 首页卡片的配置链（自建卡 + 参数预设）

首页那一叠卡只有两份来源：注册表派生（`web/src/lib/registry.ts`）与版式里的自建卡
（`data/configs/home_layout.json` 的 `custom`）。自建卡是**一份配置，不是一枚应用**：
没有 `apps/` 目录、没有 manifest、没有运行时注册表、没有通用应用页——后端只有
`GET/POST /studio/home/layout` 这一条读写口，参考端同一口径（`host/src/core/home_layout.ts`）。

| 环 | 文件 | 守的是什么 |
| --- | --- | --- |
| 卡表派生 | `web/src/lib/registry.ts:homeCards` | 直连卡与编辑模式卡由那一张表派生，不两处点名 |
| 形状门与落位 | `web/src/lib/home-layout.ts` | 读门全收（旧版式一条不丢）、写门只给落得了地的三发、落位算法 |
| 预设形状门 | `host/src/core/home_layout.ts:_preset` | 落点页只认 image/video、seed 键名白名单、超界显式不收；**卡照留、预设照丢**；`preset` / `edit` 两发落点过同一道门，不养第二道 |
| 卡上的编辑 | `web/src/lib/home-editor.ts` | 「添加 / 编辑卡片」同一副表单；参数面板就是生成页那副共用胶囊（不写第二份控件）；编辑模式那一发多给一颗「钉一枚 DiT」的下拉 |
| 卡面两行字 | `web/src/lib/home-layout.ts:presetFamilyName` / `presetCardSub` + `views/home.ts:cardFace` | 主标题 = 钉的那一家（名片，不吃内核签名），副标题 = 钉的那一发参数（DiT 模型文件名 / DiT 档 / 步数 / 时长 / 尺寸 / LoRA 颗数，只铺 seed 里真存着的键；**钉住了什么就要说什么**——模型名去路径去扩展名，`.safetensors` 不上卡面）；挤不下先收模型名，收进 `PRESET_SUB_MAX`（80 字，与后端 `_MAX_SUB` 同值）；钉了 DiT 的编辑卡在同一处说那一家 |
| 家族名片 | `web/src/lib/gen-params.ts:familyShortName`（收口在 `engine.ts` 读 manifest / caps 处） | 引擎把解剖学写在 display 里（`Krea2 Turbo（自研 DiT + 4B 12-tap TE + q1 VAE）`）：界面统一去掉括号里的内容，单词括号脱括号留词（`Z-Image (Turbo)` → `Z-Image Turbo`）；只动名片，家族 id 一个字符不改 |
| 点开到出图 | `web/src/lib/home-preset.ts` → `composer.applyGenPreset` | 深链只带卡 id，参数在版式里现读；本机跑不起来说一句并落出厂档；编辑卡的 `?preset=` 由 `views/edit.ts` 现读并过能力闸（LoRA 三发钉走别家时不硬顶） |
| 卡上的控件 | `views/home.ts:homeCard` → `home-editor.ts:decorateCard` | 编辑态每张卡长出一枚删除（自建卡多一枚铅笔）；控件只在这一处交，不交就是「卡不能删除和编辑」 |
| 落盘点名 | `web/src/lib/home-layout.ts:saveHomeLayout` | 交出去的自建卡没在回包里就逐张点名交回宿主——「点了完成卡就没了」不许静默 |

- 落点：`target: "preset"` + `value: "image" | "video"` → `#/<页>?preset=<卡 id>`；
  `target: "edit"` + `value: <模式 id>` → `#/edit?mode=<id>`，钉了 DiT 再带 `&preset=<卡 id>`
  （旧版式的 `clip` = 这台的多图编辑，`editModeId` 认这一发有据可查的改名）；
- 卡面两行字说的就是钉的那一套：主标题 = 钉的那一家（没钉家族才落**出图预设 / 出片预设**），
  副标题 = 钉的那一发参数（家族上了标题就不重复一遍）——`cardShapeForTarget`，人点字写过的字不覆盖；
  钉了 DiT 的编辑卡：主标题保持那张台的名字，副标题说开这一发用的是哪一家，没钉就不编；
  旧版式里机器写的那两句与旧口径那一行参数标签在界面上换成现口径显示（`isAutoCardLabel` / `isAutoCardSub` 认脸），
  版式里存着的字不动——口径换版前落盘的卡也要把钉住的 DiT 模型名说得出；
  卡上参数面板的家族表与模型清单在铺面板之前一起读到，LoRA 候选不从空下拉起手；
  预填提示词是可选的一格，默认收起（框本体照样挂着，落盘取值读它）；
- 能力闸门不在这条链上：哪一家庭在不在盘上由生成页落地那一刻说（`host/src/core/caps.ts` 是唯一的离线闸门）；
- 旧版式里的 `target: "app"`（旧版 A 档应用清单）留在读门里：界面不再产出，
  读回来照存，点开认不出落点就落回首页并说明——「卡不见了」与「点了没反应」都算坑。

全文口径与卡的字段表：`docs/home-cards.md`。判据：`host/tests/home_layout.test.ts`、
`web/tests/js/m8-home.test.mjs`。
