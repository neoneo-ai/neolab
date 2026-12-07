# 运行环境

## 工具链（2026-11-25 实测，勿凭记忆改）

| 项 | 值 |
| --- | --- |
| Rust | cargo 1.99.0 / rustc 1.99.0（Tauri 要求 rust-version ≥1.95） |
| Tauri | **钉 2.x 稳定线**。crates.io 的 `tauri` latest 是 `3.0.0-alpha.6`，alpha 不用 |
| Node | v26.3.0；npm registry 可达（`npm ping` PONG 1005ms） |
| WebView2 Runtime | `158.0.4370.33` @ `C:\Program Files (x86)\Microsoft\EdgeWebView\Application` |
| 系统 Python | 3.13.15（`aiohttp` 已装，`pywebview` 已装 —— 本项目不用 pywebview） |
| 引擎解释器 | `C:\Users\tony\.unsloth\studio\unsloth_studio\Scripts\python.exe`
  = 3.13.15 / torch 2.10.0+cu130 / `torch.cuda.is_available() == True` |

## 解释器口径

- **M0–M1 用 unsloth venv 跑**（`engine/RUNTIME.md` 指定的试验解释器，免重复下载 ~4GB GPU 库）。
  只 import 其中的 Apache/BSD 库（torch / diffusers / transformers / av / safetensors），
  **不 import `studio` 包本体** —— 该 venv 是库环境，不构成 AGPL 派生。
- 发布构建建独立 venv（以 `pyproject.toml` 的 dependencies 为准）。
- 纯 stdlib 件（handoff、自检、脚本）任意 Python ≥3.10 可跑。
- 桌面壳定位解释器（`lib.rs::resolve_python`）：**环境变量 `NEO_STUDIO_PYTHON` → 设置「引擎解释器」
  （`data/configs/studio_config.json` 的 `python`）→ `<安装目录>/.venv` → PATH 里的 `python`**。
  代码里不写死任何机器上的绝对路径 —— 本机这一发写进设置那一份（上表「引擎解释器」那一行），
  换机器就改那一格；改了要重启服务才生效（设置页会点名 `engine_repo` / `python` 等要重启的格）。

## 测试解释器口径（跑套件前先对号）

| 套件 | 解释器 | 为什么 |
| --- | --- | --- |
| `engine/tests`（引擎） | 系统 Python 3.13（neolab 的 editable 安装指 `engine/src`，torch 2.13+cu132 已装） | 2026-12-07 迁移实测：unsloth venv 没装 neolab、跑不了引擎测试（旧口径有误）；lane 门禁见 `engine/RUNTIME.md` |
| `Neo-Studio/tests` + `app/tests` | **系统 Python 3.13**（`C:\Users\tony\AppData\Local\Programs\Python\Python313\python.exe`） | `tests/test_media_preview.py` 要 `imageio-ffmpeg`（自带那份 ffmpeg），unsloth venv 没装 → 用它跑就是 6 条红项假警报 |

- 基线（2026-12-02 实测）：`tests + app/tests` = **314 passed**；
  `cargo test --lib root_resolution` = 3 passed；`web` 的 `npm run typecheck` 干净。
- Studio 的测试沙箱一发要写十几份 60MB 级假权重，默认 basetemp 在 `%TEMP%`（C:）——
  实测把 C: 写到 0 剩余、套件报 `[Errno 28] No space left on device`。跑全量加
  `--basetemp=D:\tmp\np-studio-basetemp`；长跑后清 `C:\Users\tony\AppData\Local\Temp\pytest-of-*`
  （本机实测一次堆 24.7GB）。

## 数据根与引擎侧根（一次搬运，重启才生效）

- Studio 侧解析顺序（`paths._resolve_root` ↔ 桌面壳 `lib.rs::resolve_root` 同一条链）：
  **环境变量 > 设置键（`data/configs/studio_config.json`）> 探测 > 本机默认**；
  来源逐格上报（`env / config / packaged / probe / default`），设置页显示的是真来源，不谎报「用户钉的」。
- 引擎是 **import 期读 env** 的：`paths.apply_engine_env()` 在 import 引擎之前把生效根搬进
  `NEO_MODEL_ROOT` / `NEO_ENGINE_CACHE`（家族签名缓存 → `<数据根>/cache/`）；产物根走
  `paths.out_root()` 显式传参（`EngineAPI(out_root=...)`）。引擎侧那三枚环境变量的生效处与缺省值
  见 `engine/RUNTIME.md` 的「引擎侧根」表。
- 于是 `data_dir` / `model_root` / `engine_repo` / `python` / `port` / `listen` 改了要**重启**才生效：
  设置页按启动快照比对，用 `restart_required` 点名要重启的那几格 —— 界面不假装当场生效。
- 「重扫家族」清的签名缓存候选第一项就是 `<数据根>/cache/engine_model_families.json`
  （引擎真读的那一份），其余三份相对路径（进程 CWD / 安装根 / 引擎仓库根）逐份清。

## P0 冒烟（桌面启动链，脚本 `scripts/p0_smoke.ps1`）

- 链的入口是 `python -m neostudio.launcher --port 8765`（`app` 进 `PYTHONPATH`）：握手
  `run/desktop_handoff.json` 与就绪行**不等引擎装配**（本机实测 0.7s 出握手，装配线程随后走完）。
- 脚本口径：`NEO_ENGINE_LAB` 填**引擎仓库根**（其下有 `src/neolab`），`NEO_STUDIO_DATA` 指临时数据根，
  `NEO_MODEL_ROOT=F:\models`；先查 8765 是否被上一发遗留的 sidecar 占住（直接点名 pid，不白等），
  收尾按 handoff 端口收监听者 —— 只杀 launcher 会留下服务占着端口。
- 判据：`/studio/startup/status` 走到 `ready`；`/studio/version`、`/studio/inputs`、`/studio/outputs`、
  `/engine/health`、`/engine/models`、`/studio/settings`、`/studio/startup/status` 全 200；模型数 > 0；
  根与来源上报齐；相对路径 / 建不出的模型根 → 400；改 `data_dir` → 200 且 `restart_required` 点名。
- 脚本源码**保持纯 ASCII**：Windows PowerShell 5.1 按 ANSI 代码页解码无 BOM 文件，字符串字面量里的
  全角标点会把闭合引号吃掉，脚本死在解析器（本机实测）。

## 端口约定


| 端口 | 用途 |
| --- | --- |
| 8765 | 引擎服务默认端口（`neolab.engine.server --port`），Web 端直连同一端口 |
| 动态 | 桌面 handoff 里下发的实际端口（8765 被占时顺延） |
| 8188 / 8191 | **不碰** —— 原版 ComfyUI 与原版 Neo-Studio 桌面服务的端口 |

## 构建耗时预期

- 首次 `cargo build` 拉全量 crates：**10–20 分钟**（crates.io 已实测可达）。
- `npm install` + `vite build`：分钟级。
