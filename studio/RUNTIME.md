# 运行环境

> 阶段 2（2026-12-13）起后端是 **Node 宿主**（`host/`）：Python 服务栈（`app/neostudio` + pytest）已退役，
> 引擎以 HTTP 子进程拉起。本文口径随该切换重写；根 `RUNTIME.md` 与 `docs/dev.md` 同一口径。

## 工具链（实测数字勿凭记忆改）

| 项 | 值 |
| --- | --- |
| Rust | cargo 1.99.0 / rustc 1.99.0（Tauri 要求 rust-version ≥1.95） |
| Tauri | **钉 2.x 稳定线**。crates.io 的 `tauri` latest 是 `3.0.0-alpha.6`，alpha 不用 |
| Node | v26.3.0；**宿主硬要求 ≥22.13**（`node:sqlite` 免旗标线，task_center 依赖；打包脚本带能力闸实测）；npm registry 可达 |
| WebView2 Runtime | `158.0.4370.33` @ `C:\Program Files (x86)\Microsoft\EdgeWebView\Application` |
| 系统 Python | 3.13.15（只跑纯 stdlib 件：冒烟脚本、依赖守卫；服务层不再依赖系统 Python） |
| 引擎解释器 | 仓库根 `.venv\Scripts\python.exe`（`scripts/setup_venv.ps1` 创建）
  = py3.13 / torch 2.15.0+cu132 / `torch.cuda.is_available() == True` —— **这份 venv 只服务引擎** |

## 解释器口径

- **仓库根 `.venv` 只服务引擎**（`scripts/setup_venv.ps1` 创建，依赖按 `constraints/gpu-deps.txt` +
  `engine[gpu,test]`，全 Apache/BSD/MIT）—— 不依赖任何别的应用的环境。宿主拉起引擎子进程的解释器链
  （`host/src/core/engine_link.ts::resolvePython`）：**环境变量 `NEO_STUDIO_PYTHON` → 设置「引擎解释器」
  （`data/configs/studio_config.json` 的 `python`）→ 仓库根 `.venv` → PATH**。
- **Node 宿主**（`host/dist/host.js`，开发期 `tsx src/host.ts`）吃 Node ≥22.13，不吃 Python。
  桌面壳定位运行时（`lib.rs::resolve_node`）：**环境变量 `NEO_STUDIO_NODE` → 设置 `node` →
  `<安装目录>/runtime/node.exe`（随包形态；dev = `studio/runtime/`）→ PATH 里的 `node`**；
  `scripts/dev-web.ps1` 与 `scripts/p0_smoke.ps1` 走同一条探测链。
  代码里不写死任何机器上的绝对路径 —— 换机器改设置那一格，重启生效（设置页按 `restart_required` 点名）。
- 纯 stdlib 件（冒烟脚本、`scripts/check_deps_sync.py`）任意 Python ≥3.10 可跑。
- 发布形态随包 `runtime/node.exe` + `host/`（dist + 生产 node_modules）；**引擎仍要目标机有带引擎依赖的
  Python**（设置页「引擎解释器」可钉绝对路径）。

## 测试口径（跑套件前先对号）

| 套件 | 跑法 | 为什么 |
| --- | --- | --- |
| `engine/tests`（引擎） | `.venv\Scripts\python -m pytest`（`cd engine`） | `.venv` 里 neolab 是 editable（指 `engine/src`）+ torch CUDA 通道；lane 门禁见 `engine/RUNTIME.md` |
| `host/tests`（宿主） | `cd host && npm test`（vitest）+ `npm run typecheck` | 后端已是 Node；判据按模块对（routes/paths/settings/media/…），契约钉在 routes.test.ts |
| `web/tests/js`（前端） | `npm --prefix web run test:js` + `typecheck` | 前端判据不变 |
| 桌面壳 | `cd desktop/src-tauri && cargo test` | 解析链 / 握手 / 启动进度离线单测 |

- 基线（2026-12-13 实测）：host vitest = **337 passed**；`cargo test` = 14 passed；
  `web` 与 `host` 的 `typecheck` 干净。
- 旧「Studio pytest 沙箱（basetemp 钉 D:）」约定随 Python 栈退役**作废**：vitest 无大文件落盘问题。

## 数据根与引擎侧根（一次搬运，重启才生效）

- Studio 侧解析顺序（宿主 `paths.resolveRoot` ↔ 桌面壳 `lib.rs::resolve_root` 同一条链）：
  **环境变量 > 设置键（`data/configs/studio_config.json`）> 探测 > 本机默认**；
  来源逐格上报（`env / config / packaged / probe / default`），设置页显示的是真来源，不谎报「用户钉的」。
- 引擎是 **import 期读 env** 的：宿主 `paths.applyEngineEnv()` 在**拉起引擎子进程之前**把生效根搬进
  `NEO_MODEL_ROOT` / `NEO_ENGINE_CACHE`（家族签名缓存 → `<数据根>/cache/`）；产物根走
  `paths.outRoot()` 显式传参（引擎子进程的 `--out`）。引擎侧那三枚环境变量的生效处与缺省值
  见 `engine/RUNTIME.md` 的「引擎侧根」表。
- 于是 `data_dir` / `model_root` / `engine_repo` / `python` / `node` / `port` / `listen` 改了要**重启**
  才生效：设置页按启动快照比对，用 `restart_required` 点名要重启的那几格 —— 界面不假装当场生效。
- 「重扫家族」清的签名缓存候选第一项就是 `<数据根>/cache/engine_model_families.json`
  （引擎真读的那一份），其余相对路径候选（进程 CWD / 安装根 / 引擎仓库根）逐份清。

## P0 冒烟（桌面启动链，脚本 `scripts/p0_smoke.ps1`）

- 链的入口是 `node host/dist/host.js --port 8765 --listen loopback`：握手
  `run/desktop_handoff.json` 与就绪行**不等引擎子进程**（本机实测 0.4s 出握手，引擎随后就绪）；
  引擎没起来 `/engine/*` 显式 503，服务照起。
- 脚本口径：`NEO_ENGINE_LAB` 填**引擎仓库根**（其下有 `src/neolab`），`NEO_STUDIO_DATA` 指临时数据根，
  `NEO_MODEL_ROOT=F:\models`；先查 8765 是否被上一发遗留的 sidecar 占住（直接点名 pid，不白等），
  收尾按 handoff 端口收监听者 + 收宿主 pid。
- **锚点指针守卫**：data_dir 往返测试会写 `%APPDATA%\Neo-Studio-Desktop\configs\studio_config.json`，
  脚本先备份（显式无 BOM UTF-8 读）、收尾原样恢复（原本没有就删）；`trap` 兜底任何未处理错误也走恢复 ——
  指针被冒烟数据根污染的话，之后不带 `NEO_STUDIO_DATA` 起的服务全会跟进去（空产物根 = 误导性冒烟红）。
- 判据：`/studio/startup/status` 走到 `ready`；`/studio/version`、`/studio/inputs`、`/studio/outputs`、
  `/engine/health`、`/engine/models`、`/studio/settings`、`/studio/startup/status` 全 200；模型数 > 0；
  根与来源上报齐；相对路径 / 建不出的模型根 → 400；改 `data_dir` → 200 且 `restart_required` 点名。
- 脚本源码**保持纯 ASCII**：Windows PowerShell 5.1 按 ANSI 代码页解码无 BOM 文件，字符串字面量里的
  全角标点会把闭合引号吃掉，脚本死在解析器（本机实测）。

## 端口约定

| 端口 | 用途 |
| --- | --- |
| 8765 | **Studio 宿主服务**默认端口（`host.js --port`），Web 端直连同一端口；被占时顺延 8766..8784（tries=20） |
| 18866..18905 | 引擎子进程端口段（基准 18866 顺延探测；`NEO_ENGINE_PORT` 可显式指定） |
| 5173 | vite 热更新 dev（`dev-web.ps1 -Dev`；代理钉 8765） |
| 8188 / 8191 | **不碰** —— 原版 ComfyUI 与原版 Neo-Studio 桌面服务的端口 |

## 构建耗时预期

- 首次 `cargo build` 拉全量 crates：**10–20 分钟**（crates.io 已实测可达；有缓存实测 ~1 分钟）。
- `npm ci`（web + host，打包脚本无条件跑）+ `vite build` + `tsc`：分钟级。