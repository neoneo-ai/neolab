# 引擎服务面缺口

引擎本体（同仓库 `engine/` 子树）已验收的是**生成契约**，不是**应用契约**。桌面端要跑起来缺五件。
约束：**只加不改** —— 不动 `docs/engine_api.md` 已验收的路由、请求体、错误码语义，
不动 `tests/` 里已验收单测（现 300+ 条）的判据（新增件配新增单测）。

## 1. 产物文件服务

- 现状：`api.py:_run_job` 把 png/mp4 落 `out_root`（默认 `reports/engine`），HTTP 侧无任何取文件的口。
  UI 出图后拿不到图 —— 作业快照里只有磁盘路径。
- 新增：`GET /engine/files/{name}` → 流式回 `image/png` / `video/mp4` / `application/json`（sidecar）。
- 判据：出图作业 `succeeded` 后，前端用快照里的产物名直接 `<img src>` 出图；越出 out_root 的路径 = 404。
- 安全：只允许 `out_root` 内的文件名，路径穿越（`..`、绝对路径）一律拒。

## 2. 参考图上传

- 现状：`schema.py` 的 `refs` / `first_frame` / `last_frame` / `ref_images` 只吃**磁盘路径**。
  桌面端用户选的是本地文件，不在 `F:\models` 体系里。
- 新增：`POST /engine/uploads`（multipart）→ 落 `<数据根>/uploads/` → 回 `{path}`，把 path 填进请求体。
- 判据：上传一张图 → 用它跑 `refs=[path]` 出图成功；`ref_images=[path]` 走 ref2va 腿成功。

## 3. 进度流（SSE）

- 现状：`server.py` 只有 `GET /engine/jobs/{id}` 轮询，无事件流。H3 出片是分钟级响应，
  轮询口径做不到「步间进度 + 取消即时生效」的体验。
- 新增：`GET /engine/jobs/{id}/events`（SSE，`stage` / `step` / `total` / `status` / `metrics` 增量）。
  终态（`succeeded` / `failed` / `cancelled`）后服务端主动收流。
- 判据：跑 8 步视频作业，前端收到 ≥8 条 step 事件且终态只有一条；取消后流内出现 `cancelled`。

## 4. 路径配置化（已落地：一个数据目录装下一切）

- 现状：`registry.py:15` 写死 `MODEL_ROOT = Path(r"F:\models")`；`server.py:97` 的 `--out` 默认 `reports/engine`。
- 落地口径：**一个数据目录 `data/` 装下输入 / 输出 / 日志 / 配置 / 握手 / 窗口几何**，
  迁移 = 挪一个目录，设置里就一个目录旋钮。
  - `data/input` 输入素材（上传落点 + 素材方块「目录」入口的挑图来源）；
  - `data/output` 生成产物（产物文件服务只允许这一根内）；
  - `data/logs` `service.log` / `tauri.log`；`data/configs` `studio_config.json`；
    `data/run` `desktop_handoff.json`；`data/window.json` 窗口几何。
- 解析顺序：**环境变量 `NEO_STUDIO_DATA` > 锚点指针 > 安装目录默认 > 回落**。
  安装目录默认 = `<安装目录>/data`（dev = 仓库根，打包 = exe 所在目录 → 便携 exe 放哪个盘，
  数据就跟哪个盘）；安装目录不可写（装进 Program Files 这类只读位置）才回落
  `%APPDATA%\Neo-Studio-Desktop\data`，回落原因由 `/studio/info` 与设置页原样上屏。
- 锚点 = `%APPDATA%\Neo-Studio-Desktop\configs\studio_config.json`：只存 `data_dir` 指针与旧版遗留数据，
  永不迁；旧版设置首次启动继承到新数据目录，旧 `outputs/` `uploads/` 只在设置页告知，不自动搬。
- 引擎侧（已落地 · 2026-12-02，时在旧引擎仓库）：import 期读三枚环境变量，**不设时逐位保持现状**
  （引擎既有冒烟脚本与单测一字不改）——
  - `NEO_MODEL_ROOT` → `registry.MODEL_ROOT`（模型根，早已有）；
  - `NEO_ENGINE_CACHE` → `registry.FAMILY_CACHE`（家族签名缓存整份落点，缺省
    `reports/engine_model_families.json`；桌面端把它指到 `<数据根>/cache/engine_model_families.json`
    —— 换数据目录 = 缓存跟着走，不丢、不污染安装目录）；
  - `NEO_OUT_ROOT` → `api.DEFAULT_OUT_ROOT`（产物根默认，缺省 `reports/engine`；
    `server.py --out` 显式传时压过它，Neo-Studio 进程内直连走 `paths.out_root()` 显式传参）。
  Neo-Studio 侧由 `host/src/core/paths.ts` 统一给根，`paths.applyEngineEnv()` 在 **拉起引擎子进程之前**把生效根搬进这三枚。
- 判据：`engine/tests/test_startup_import_budget.py`（不设 = 相对落点与 `reports/engine` 逐位一致；
  设了 = `FAMILY_CACHE` / `DEFAULT_OUT_ROOT` 跟着走）；`host/tests/paths.test.ts`（搬运那一步）；
  `host/tests/model_families.test.ts` 的 `cacheCandidates`（`<数据根>/cache/` 那份在
  清缓存候选里 —— 桌面端清的是引擎真读的那一份）。`GET /studio/outputs` / `/studio/inputs` 报的是生效目录。

### 4b. 根设置生效链（已落地：模型根 / 引擎仓库根 / 解释器 填了就用）

- 老毛病：设置页能写 `model_root` / `engine_repo` / `python` 到 `studio_config.json`，
  读侧只认环境变量与写死默认（`paths.py` 的 `os.environ.get(...)` + `lib.rs` 里一条写死的解释器路径），
  于是「填了不生效、不填就撞默认」，界面还把它显示成用户钉的。
- 现口径（阶段 2 后宿主与壳同一条链，`paths.resolveRoot` ↔ `lib.rs::resolve_root`）：
  **环境变量 > 设置键 > 探测 > 本机默认**；
  - 引擎仓库根的探测两级：随包 `<安装目录>/engine` → 安装目录同级 `engine`（开发形态 = monorepo `neolab/engine`）→ `DEFAULT_ENGINE_LAB`；
  - 引擎包目录 = `<仓库根>/src`（`paths.engineSrcRoot()`，引擎子进程的 `--src` 参数吃这一发）；
  - Node 运行时（桌面壳 `resolve_node`）：环境变量 `NEO_STUDIO_NODE` → 设置 `node` → `<安装目录>/runtime/node.exe` → PATH 的 `node`；
  - 引擎解释器（宿主 `engine_link.resolvePython`）：环境变量 `NEO_STUDIO_PYTHON` → 设置 `python` → 仓库根 `.venv` → PATH；
    **不再写死任何机器上的绝对路径**，本机 dev 那一条写进 `data/configs/studio_config.json` 的 `python`。
- 生效根在 **拉起引擎子进程之前** 由 `paths.applyEngineEnv()` 落进 `NEO_MODEL_ROOT` / `NEO_ENGINE_CACHE`
  （引擎是 import 期读 env 的，晚一步就装配不到）；这一发只是搬运，来源上报仍报真正那一层。
- 签名缓存的**落点与清缓存候选是同一份**：`model_families.cacheCandidates()` 第一项就是
  `paths.familyCachePath()`（`<数据根>/cache/engine_model_families.json`，引擎读 `NEO_ENGINE_CACHE`
  写的正是这一发），其余相对路径候选（进程 CWD / 安装根 / 引擎仓库根）是历史遗留，逐份清 ——
  旧实现只清 import 侧那一份，等于「重扫了但什么都没变」。
- 启动期 import 预算（引擎侧，2026-12-02）：`families/minimaxh3.py` 的官方 modular 件从模块顶部挪进
  函数内惰性 import —— 同机同解释器同模型根、`git worktree` 取 HEAD 逐位对照：
  `import neolab.engine.api` **5840ms → 1697ms**、`engine_link.build()` 全程 **5480ms → 1627ms**
  （账本存于旧引擎仓库 `tmp/acct_*.txt`，常驻判据 `tests/test_startup_import_budget.py`）。
  桌面壳的窗口与握手不为这 3.8s 等 —— 官方件在真要用的那一发才付税（3887ms，出片路径上）。
- 设置页逐格给 `*_source`（env / config / packaged / probe / default）与 `engine_src` + `engine_src_ready`；
  改了 `data_dir` / `model_root` / `engine_repo` / `python` / `port` / `listen` 后 `restart_required`
  点名要重启的那几格（与启动快照比对），界面不假装当场生效。
- 写入校验（`settings.update`）：根必须绝对路径；模型根建不出来就拒（`settings_path_unwritable`）；
  引擎仓库根必须下面有 `src/neolab`（`settings_engine_repo_invalid`）；解释器必须是存在的文件（`settings_python_missing`）。
- 装配失败的明细带 `remedy`（下一步做什么：改哪一格、装什么依赖），启动页红项不再只有一句异常文本。
- 判据：`host/tests/paths.test.ts` + `host/tests/settings.test.ts`（解析顺序 / 来源 / 校验 / 重启清单）+
  `desktop/src-tauri` 的 `root_resolution_tests`（壳侧同一条链，离线跑）。

## 5. handoff token 鉴权

- 现状：`server.py` 无鉴权、无 CORS 策略。桌面端口一旦被局域网监听放开，`/engine/*` 对全网敞开。
- 新增：`handoff.py` 生成 token 并写握手文件；中间件校验 `X-Neo-Token`；
  回环对端放行（本机浏览器直连），非回环对端必须带 token。
- 判据：无 token 的非回环请求 = 403；带 token = 200；回环无 token = 200。

## 落地位置

新增件落在**本项目**（当时是 `app/neostudio/`：`files.py` / `uploads.py` / `stream.py` / `handoff.py`，
由 `service.py` 装配；阶段 2 起对应 `host/src/core/` 与 `host/src/plugins/` 的 Node 实现）——
引擎仓库只加「路径配置化」一处（第 4 项），其余不改引擎。
这样引擎的 116 条单测与各轮验收报告保持原样，回归风险为零。
