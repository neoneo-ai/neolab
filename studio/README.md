> **中文**（本文，主档）· **English**: [README.en.md](README.en.md)

<h1 align="center">Neo Studio</h1>

<p align="center">
  <a href="https://github.com/neoneo-ai/neolab/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/neoneo-ai/neolab"></a>
  <a href="https://github.com/neoneo-ai/neolab/releases"><img alt="Release" src="https://img.shields.io/github/v/release/neoneo-ai/neolab"></a>
  <a href="https://github.com/neoneo-ai/neolab/actions/workflows/build.yml"><img alt="Build" src="https://img.shields.io/github/actions/workflow/status/neoneo-ai/neolab/build.yml"></a>
</p>

<p align="center"><strong>把提示词做成看得见的工序——节点画布、故事板分镜、可控出图出片。</strong></p>

<p align="center">
  <a href="../docs/assets/screenshot-canvas.png"><img src="../docs/assets/screenshot-canvas.png" width="760" alt="Neo Studio 画布页：提示词节点与参考图接进生成节点，出图落在同一张画布上"></a>
</p>

<p align="center">
  <a href="https://github.com/neoneo-ai/neolab/releases">下载 Windows 安装包</a> ·
  <a href="../docs/INSTALL.md">安装与首跑</a> ·
  <a href="PROGRESS.md">进展日志</a> ·
  <a href="../README.md">仓库总览</a>
</p>

Neo Studio 是自研 `neolab` 引擎的**桌面端与 Web 端**。它不把生成当成「填一句提示词、等一张图」：
提示词、参考素材、生成节点与产物摆在同一张画布上，分镜在故事板里逐行落账，显存占用与逐段耗时
摆在监控台上——每一步都读得见、改得动、留得住。

- **零 ComfyUI**：后端是 **Node/TS 插件式宿主**（`host/`，Cordis 微内核 + 服务缝层），引擎以 HTTP
  子进程拉起（窗口先出、引擎后台起）。
- **引擎**：同仓库 `engine/` 子树（包 `neolab`，Python ≥3.10），家族中立、出图出片。
- **前端**：`web/`（Vite + TypeScript），桌面壳与浏览器共用同一份构建。
- 与原版 [ComfyUI-Neo-Studio](https://github.com/neoneo-ai/comfyui-neo-studio)（ComfyUI 插件形态）
  相互独立：互不读写、互不安装、端口与锁名不重叠——隔离逐条见 [docs/isolation.md](docs/isolation.md)。

## 看得见的工序

能力配预览，点开看原图。这一节说的是**人能用它做什么**；模块与能力的完整台账在下一节。

| 能做什么 | 预览 |
| --- | --- |
| **画布节点链**<br>提示词与参考素材接进生成节点，出图落在同一张画布上；连线即数据流，撤销可回退。 | <a href="../docs/assets/screenshot-canvas.png"><img src="../docs/assets/screenshot-canvas.png" width="220" alt="画布节点链"></a> |
| **出图**<br>文生图全链路，结果区直接看大图；家族与参数记住最近用的一组，「我的预设」一键钉回。 | <a href="../docs/assets/screenshot-image.png"><img src="../docs/assets/screenshot-image.png" width="220" alt="出图页"></a> |
| **出片**<br>多段视频，首尾帧锚点与续接记录逐段落账；下面是真机出片的循环预览。 | <a href="../docs/assets/sample-video-minimax-h3.gif"><img src="../docs/assets/sample-video-minimax-h3.gif" width="220" alt="minimax_h3 出片循环预览"></a> |
| **监控台**<br>显存 / 温度 / 功耗 / 占用大户 / 角色驻留账 / 逐段耗时，读不到就落 `unavailable`，不编数。 | <a href="../docs/assets/screenshot-monitor.png"><img src="../docs/assets/screenshot-monitor.png" width="220" alt="监控页"></a> |
| **模型库**<br>家族由引擎签名识别，逐件标「本机有 / 缺」，缺的行给「补缺」；能力闸门走 `engine_family`。 | <a href="../docs/assets/screenshot-models.png"><img src="../docs/assets/screenshot-models.png" width="220" alt="模型库"></a> |
| **首页**<br>意图卡起手，卡片可增删 / 排序 / 改字 / 改列数，版式落盘；坏文件回落默认不空屏。 | <a href="../docs/assets/screenshot-home.png"><img src="../docs/assets/screenshot-home.png" width="220" alt="首页"></a> |

出片样例的完整产物（1280×704 · 5.2s · minimax_h3 fl2va + LoRA）见仓库
[README 的生成样例](../README.md#生成样例)。

## 三层结构

| 层 | 位置 | 职责 |
| --- | --- | --- |
| 桌面壳 | `desktop/src-tauri/` | Tauri 2 Rust：建窗、拉起宿主 sidecar、Job Object 回收、handoff 发现、单实例、无边框拖动、`open_url` scheme 门 |
| 应用服务 | `host/` | Node/TS 插件式宿主（Cordis 微内核）：`/engine/*`（引擎契约，HTTP 子进程代理 + 三态闸门）+ `/studio/*`（首页版式 / 生成预设库 / 素材 / 画布 / 配方 / 提示词 / 技能 / LLM / 设置 / 任务 / 模型库 / 遥测）+ 产物文件服务 + 参考上传 + SSE 进度流 + handoff token 鉴权 + 48MB 请求体上限 |
| 前端 | `web/` | Vite + TypeScript，**桌面壳与浏览器共用同一份构建** |

## 模块与能力

这张表是模块与能力的唯一真源：**模块 → 能力**（说的是现在有什么，不是迁移完成度）。
表里只留**一行摘要**——具体的能力细节落 `docs/` 的二级文档，每行末尾给出口。
逐轮落地记录在 [PROGRESS.md](PROGRESS.md)。按用途分五组；行数不按组增减。

### 壳与宿主

| 模块 | 能力 |
| --- | --- |
| 桌面壳（Tauri 2） | 开窗 / sidecar 拉起宿主 + Job Object 回收 / handoff 发现 / 单实例 / 无边框拖动 / `open_url` scheme 门 → [docs/desktop.md](docs/desktop.md) |
| 应用服务（Node 宿主） | Cordis 微内核：`/engine/*` 引擎契约（三态闸门）+ `/studio/*` 应用服务 + 产物服务 / 上传 / SSE / token 鉴权 → [docs/host.md](docs/host.md) |
| Web 端 | 同一份 `web/dist` 由宿主托管；浏览器直连 + 局域网监听 + 手机配对二维码 → [docs/web.md](docs/web.md) |
| 前端基座 | `registry` / `lib-modal` / `media-slot` / `preset-picker` / `lightbox` / `icons` / `cache` + `engine.ts` 全路由封装 |
| 打包发布 | NSIS + 便携两形态；A1 随包引擎分发，首跑显式装依赖、失败可重试 → [docs/packaging.md](docs/packaging.md) |

### 生成面

| 模块 | 能力 |
| --- | --- |
| 首页 | 意图卡起手 + 原地编辑（增删 / 排序 / 改字 / 列数）落 `home_layout.json`；坏文件回落不空屏 → [docs/home-cards.md](docs/home-cards.md) |
| 出图页 | 文生图全链路 + 灯箱看大图 + 记住最近用的家族与参数 + 预设钉回 → [docs/gen-pages.md](docs/gen-pages.md) |
| 出片页 | 双流视频 + 帧网格 `17n+5` + 首尾帧锚点与续接记录 → [docs/gen-pages.md](docs/gen-pages.md) |
| 编辑页 | 九发出图（多图 / 机位 / 融合 / 局部重绘 / 姿势 / 删除 / 扩图 / 换头 / 换身）；LoRA 钉家族 → [docs/gen-pages.md](docs/gen-pages.md) |
| 画布页 | 节点 / 连线 / 生成 / 手势四层 + 撤销；离线可铺可存可重开（逐位还原） → [docs/canvas.md](docs/canvas.md) |
| 故事板节点 | 拆镜头 → 镜头行 → 逐行分镜图 / 成片 → 批量坞 → 配方桥 → [docs/storyboard.md](docs/storyboard.md) |
| 素材库页 | 树 / 分页 / 缩略图 / 灯箱 / 删除 / `take` 取用链 |
| 提示词库页 | 读侧 + 写侧（存 / 删 / 设封面）+ 送生图 / 送视频交接槽（TTL 120s） |
| 反推页 | 图片反推（逐 token 上屏）+ 视频反推（抽帧带时间戳） |
| 技能页 | 两池清单 + 编辑面板（预设池只读）；技能 = markdown 正文 + 默认参数 |
| 外部提供方 | neolab / tela / ComfyUI 三家，显式选永不自动路由 + 健康漂移账 → [docs/third-party-providers.md](docs/third-party-providers.md) |
| 预设引导 | 按内容定步数的分步流程，一步一个动作、无弹窗、键盘可操 → [docs/preset-guide.md](docs/preset-guide.md) |

### 模型与运行

| 模块 | 能力 |
| --- | --- |
| 模型库 | 家族 = 引擎签名一条腿；`family` 只做展示分组，能力闸门走 `engine_family` → [docs/models-library.md](docs/models-library.md) |
| 任务中心 | 队列面板 + 显存/内存读数 + 持久历史 `<数据根>/tasks.db` + 结果卡动作 |
| LLM 链 | 五条链（增强 / 图片反推 / 视频反推 / 故事板 / 自由对话）走 OpenAI 兼容端点，密钥只进不出 → [docs/llm.md](docs/llm.md) |
| LLM 显存窗口 | 作业前腾 LLM 显存与宿主内存、终态必恢复；off / auto / elastic / unload 四档 → [docs/llm.md](docs/llm.md) |
| 监控页 | 引擎 / 显存 / 驻留 / 逐段耗时 / 近期作业 / 能力状态 / 状态变化 / 日志环 |
| 能力开通状态面 | `GET /studio/features` 只读聚合（tier 徽标 + 状态 + 缺件「补缺」动作） → [docs/features.md](docs/features.md) |
| 设置页 | 数据目录 / 路径与界面 / 手机连接 / 本机能力 / LLM 供应商 / 外部提供方按家拆 tab / 关于与更新 |

### Agent 与扩展

| 模块 | 能力 |
| --- | --- |
| Agent 面（MCP） | `/mcp` + 49 枚工具（读 / 生成 / 写三档闸）+ 审计 jsonl → [docs/phase3-agent-design.md](docs/phase3-agent-design.md) |
| Agent 循环 | 目标驱动自主循环 + 运行级工具范围 + 运行中插话 → [docs/agent-loop.md](docs/agent-loop.md) |
| 扩展机制 | 掉落式扩展（ComfyUI 同款信任观）：`plugins/<id>` 装、热生效不重启 → [docs/extensions.md](docs/extensions.md) |
| 3D 姿势 | 扩展 neolab-pose-ext：iframe 画布 + 存档读写 + 控制图组 + 送编辑页 → [docs/extensions.md](docs/extensions.md) |
| 导演台 | 扩展 neolab-director-ext：画布直渲 3D 舞台 + Blender 出帧 + 镜头存档 + 时间轴动画 → [docs/extensions.md](docs/extensions.md) |

### 边界与刻意舍弃

| 模块 | 能力 |
| --- | --- |
| 边界与刻意舍弃 | SAM3 分割服务**刻意不纳入**——删除已走「遮罩当第二张参考图」腿，不依赖它（是舍弃，不是待接入）；引擎侧 LoRA 注入已落地；导演台 addon 形态后置（D4 Blender 出帧闭环已落地）；Agent stdio shim 未开工。 |

逐轮落地记录与判据直接落 [PROGRESS.md](PROGRESS.md)。增删模块或改能力，同轮在
[PROGRESS.md](PROGRESS.md) 落一行。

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
npm --prefix web run test:js      # 前端判据（判据文件见 web/tests/js）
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

## 更新

设置 → 关于 → 「版本更新」段：

- **检查更新**：对照 GitHub 最新 release 与本机版本；查不动时显式落码（`update_repo_unreachable` /
  `update_check_failed`），不静默。
- **桌面壳内更新**：点「下载并更新」→ 下载安装包 → 应用自动静装并重启（安装壳等应用退出后才装，
  不碰正在用的文件）。
- **浏览器直连**：没有壳内编排——点「去下载新版本」交系统浏览器，下载并运行安装包即可。
- 仓库公开后检查无需 token；私有仓需 `NEO_GITHUB_TOKEN`。更新只换程序文件，`data/` 与模型根不动。

完整说明见 [docs/INSTALL.md](../docs/INSTALL.md)。

## 三条铁律（从引擎继承）

1. **不静默降级**：能力位不足、家族认不出、参数越界一律显式错误码上屏，UI 不粉饰。
2. **零 ComfyUI**：不 import `comfy.*` / `folder_paths` / `server`，不写 `custom_nodes`。
3. **计划即文档**：模块与能力只认 README 表，进展只认 PROGRESS.md，判据证据落 `reports/`。

## 相关文档

### 二级文档（能力细节）

「模块与能力」表每行末尾指向的就是这些。表里只留一行摘要，细节落在这里。

| 文档 | 管什么 |
| --- | --- |
| [docs/host.md](docs/host.md) | Node 宿主：两组路由、三态闸门、handoff 鉴权、请求体上限 |
| [docs/desktop.md](docs/desktop.md) | 桌面壳（Tauri 2）：sidecar、Job Object、handoff、单实例 |
| [docs/web.md](docs/web.md) | Web 端：同一份构建的两种打开方式、局域网与手机配对 |
| [docs/packaging.md](docs/packaging.md) | 打包发布：NSIS / 便携、A1 随包引擎、发布通道、不签名说明 |
| [docs/gen-pages.md](docs/gen-pages.md) | 出图 / 出片 / 编辑三页：帧网格、首尾帧锚点、九发出图 |
| [docs/canvas.md](docs/canvas.md) | 画布页：四层结构、离线可用、数据落点、节点类型 |
| [docs/storyboard.md](docs/storyboard.md) | 故事板节点：拆镜头 → 镜头行 → 批量坞 → 配方桥 |
| [docs/preset-guide.md](docs/preset-guide.md) | 预设引导：按内容定步数的分步流程 |
| [docs/llm.md](docs/llm.md) | LLM 五条链 + 显存窗口四档与家族体量预估 |
| [docs/models-library.md](docs/models-library.md) | 模型库与家族识别（引擎签名一条腿） |
| [docs/features.md](docs/features.md) | 能力开通状态面（`GET /studio/features`） |
| [docs/third-party-providers.md](docs/third-party-providers.md) | 外部提供方（tela / ComfyUI）与健康漂移账 |
| [docs/phase3-agent-design.md](docs/phase3-agent-design.md) | Agent 面（MCP）设计与工具闸 |
| [docs/agent-loop.md](docs/agent-loop.md) | Agent 循环（程序内自主） |
| [docs/extensions.md](docs/extensions.md) | 掉落式扩展机制（含 3D 姿势与导演台两枚扩展） |
| [docs/home-cards.md](docs/home-cards.md) | 首页卡片：自建卡的配置与参数预设 |
| [docs/isolation.md](docs/isolation.md) | 与原版 Neo-Studio 的隔离 |
| [docs/architecture.md](docs/architecture.md) | 分层与依赖方向 |

### 其他

- 引擎契约：[engine/docs/engine_api.md](../engine/docs/engine_api.md)（路由、请求体、30+ 错误码、帧网格 `17n+5`）。
- 模型资产：模型根（引擎 registry 的 `MODEL_ROOT`；缺省 = `<安装目录>/../models` 派生，
  `NEO_MODEL_ROOT` / 设置键「模型根」可覆盖；不特判盘符）。
- 运行解释器与工具链实测见 [RUNTIME.md](../RUNTIME.md)。
- 桌面框架范本（设计参照，非依赖）：Unsloth Studio（`%USERPROFILE%\.unsloth\studio\`）。

## 许可

Apache-2.0。不 import、不复制 Unsloth Studio 的 AGPL 源码——其 venv 仅作已装库的运行环境使用。