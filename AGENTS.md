# AGENTS.md

neolab：自研图像/视频生成引擎（`engine/` 子树，包 `neolab`）+ 桌面与 Web 端（`studio/` 子树：
Node/TS 插件式宿主 `host/` + Tauri 2 壳 + Vite/TS 前端；Python 服务栈已于阶段 2 退役），
一个仓库两个包。模型资产全在模型根（`--model-root` > `NEO_MODEL_ROOT` > 派生缺省 `<仓库根>/models`，
自动建；不特判盘符），仓库只存路径索引、不复制大文件。

## 读顺序（权威源）

1. `README.md` —— 仓库定位、两子树导航、CLI 入口
2. `engine/docs/architecture.md` —— 分层与依赖方向的**唯一权威**（R1–R8，`engine/tests/test_architecture.py` 执法）
3. `engine/docs/engine_api.md` —— **只放契约本身**：HTTP 路由、CLI 入口与退出码、请求体、作业快照、错误码。
   机制拆在二级文档：家族识别 / 阶段机 `families.md`、LoRA `lora.md`、注意力后端 `attn-backends.md`、
   蒸馏与 VDN `distill.md`、视频腿口径 `video-modes.md`、续接链 `continuation.md`、显存窗口
   `vram-window.md`、会话复用 `session-reuse.md`、模型索引与取件 `model-index.md`、计时与出处
   `observability.md`、CLI 参数面 `cli.md`。导航在 `engine/docs/index.md`；真机样例与实测账在
   `engine/docs/samples.md`。
4. 根 `RUNTIME.md` —— 解释器映射（仓库自有 `.venv`，只服务引擎）、安装口径、端口表、GPU window 纪律
5. `engine/RUNTIME.md` —— 引擎侧根环境变量、CLI 运行口径、lane 门禁明细
6. `studio/README.md` —— Studio 模块与能力表（唯一真源）与开发命令
7. `engine/reports/index.md` —— 验收证据的模块归档
8. `engine/skills/neolab/SKILL.md` —— agent 任务式 cookbook（Kilo 经根 `kilo.json` 自动加载）

引擎内部细则以 `engine/AGENTS.md` 与 `engine/docs/` 为权威；Studio 进展明细以 `studio/PROGRESS.md` 为准。

## 硬口径

- CLI stdout 恒为一份 JSON、进度走 stderr、成败看退出码（0/2/3/4/5/130）；不要解析人读文本。
- 家族中立（R1）：engine 核心不写家族名、不写角色词表；词表住家族声明、经 `manifest` 透出。
- monorepo 隔离（R8）：`engine/src/neolab/**` 不得 import / 引用 `neostudio`（`scripts/`、`tools/` 驱动脚本豁免）。
- 依赖清单两处一致：`constraints/gpu-deps.txt` ↔ `engine[gpu]`，`scripts/check_deps_sync.py` 执法（阶段 2 起 studio Python 栈退役，`studio[engine]` 那一处随之消失）。
- GPU 任务先开显存窗口（`engine/scripts/harness/gpu_window.py`），跑完必恢复；门禁只认
  `torch.cuda.mem_get_info`，`nvidia-smi` 在 Windows 虚高、只作报告附注。
- 只 import Apache/BSD 库，不 import、不复制 Unsloth Studio 的 AGPL 源码。
- 不静默降级：能力位不足、家族认不出、参数越界、出图 nan/inf/平坦 = 显式失败。
- 文档/脚本不写机器本地绝对路径（`C:\Users\<用户名>\...` 这类）；用环境变量
  （`%USERPROFILE%` / `%LOCALAPPDATA%` / `%TEMP%`）或项目相对描述；归档证据（`reports/`、PROGRESS.md）除外。
- 日志禁用中文：控制台 / 管道输出（脚本与 harness 的 print、stderr 进度、host 诊断日志）
  一律英文 ASCII —— Windows 控制台代码页（cp936）在管道 / 捕获时把中文变乱码；中文只进
  UI 文案（i18n 字典）与落盘数据文件（JSON / JSONL / reports，UTF-8）。引擎侧消息必须进
  日志时转义（`backslashreplace`），原文回数据文件查。存量脚本（spike / smoke 一族）
  随手清：碰到谁改谁，不另开专项；新写脚本 / harness 一律照本条。
- **新旋钮默认走参数，不开环境变量**（2026-12-16 立）：环境变量散在模块里、看不见、跨进程传不动，
  参数面至少有一处能读全（`neolab knobs` 打全表，目录唯一真源 `engine/src/neolab/core/knobs.py`）。
  例外只有**凭据类**（`*_TOKEN` 这种不该明文进参数面 / 不回显进输出的）。
  存量环境变量不主动改：**碰到哪块逻辑就顺手把那块转成参数**，转完同步目录与
  `engine/tests/test_knobs.py` 的 env-only 基线（新增一枚 env-only = 红）。

## 测试口径（细节与实测数字见根 RUNTIME.md）

- 解释器：仓库根 `.venv`（`scripts/setup_venv.ps1` 创建，不依赖别的应用的环境）
- 引擎 fast lane（editable 指 `engine/src`）：`cd engine && ..\.venv\Scripts\python -m pytest`
- 引擎 pytest **不要再叠 `-q`**：`engine/pytest.ini` 的 addopts 已含 `-q -m "not gpu" --durations=15 -ra`，
  命令行再给一个 `-q` 合成 `-qq`，会吞掉末尾计数行（`N passed, M skipped` 消失，只剩 durations 与
  short summary，成败账只能靠退出码读）。
- Studio 宿主（Node）：`cd studio/host && npm test`（vitest）+ `npm run typecheck`；
  Python 服务栈已退役，Studio 侧不再有 pytest。
- 依赖同步：`python scripts/check_deps_sync.py`（exit 0 = 两处一致）
- Studio 冒烟：`studio/scripts/p0_smoke.ps1`；Web 三条冒烟 `dev-web.ps1 -Smoke`（pair 那条要 `-Listen lan`）
- 测试文件命名：**新加的测试不带里程碑编号**（`mNN-` 前缀是初始计划那一批的产物，
  此后新增判据直接按主题命名，如 `agent.test.mjs` / `md.test.mjs`）。
