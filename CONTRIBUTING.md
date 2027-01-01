> **中文**（本文，主档）· **English**: [CONTRIBUTING.en.md](CONTRIBUTING.en.md)

# 贡献指南

感谢你有兴趣参与 neolab。本仓库是**一个仓库、两个包**：

- [`engine/`](engine/README.md) —— 自研图像/视频生成引擎（Python ≥3.10，包 `neolab`）。
- [`studio/`](studio/README.md) —— 桌面端与 Web 端（Node/TS 宿主 + Tauri 2 壳 + Vite/TS 前端）。

权威源按序读：根 `README.md` → `engine/docs/architecture.md`（分层与依赖方向 R1–R8）→
`engine/docs/engine_api.md` → 根 `RUNTIME.md`（解释器映射 / 端口表 / GPU 窗口纪律）→
`engine/RUNTIME.md` → `studio/README.md`（模块与能力表与开发命令）→ `engine/AGENTS.md`。

## 开发环境

| 依赖 | 用途 | 备注 |
| --- | --- | --- |
| Python ≥3.10（仓库根 `.venv`） | 引擎 | `scripts/setup_venv.ps1` 创建，只服务引擎 |
| Node.js（LTS） | Studio 宿主 / 前端 | `studio/host` 与 `studio/web` 各自 `npm install` |
| Rust（stable） | Tauri 2 桌面壳 | 仅打包桌面端时需要 |

仓库不钉盘符：模型根 = `--model-root` > `NEO_MODEL_ROOT` > 派生缺省 `<仓库根>/models`（自动建）。

## 常用命令

```powershell
# 引擎 fast lane（editable 指 engine/src；不要再叠 -q，pytest.ini 已含）
cd engine; ..\.venv\Scripts\python -m pytest

# Studio 宿主（Node）
cd studio/host; npm install; npm test; npm run typecheck

# Studio 前端
cd studio/web; npm install; npm run typecheck; npm run test:js; npm run build

# 依赖清单同步对账（constraints/gpu-deps.txt ↔ engine[gpu]，exit 0 = 一致）
python scripts/check_deps_sync.py

# 打包（NSIS + 便携目录；随包 engine/ + runtime/python）
powershell -File studio/packaging/build.ps1
```

GPU 任务先开显存窗口（`engine/scripts/harness/gpu_window.py`），跑完必恢复；门禁只认
`torch.cuda.mem_get_info`（`nvidia-smi` 在 Windows 虚高，只作报告附注）。

## 约定（提 PR 前请对照）

- **CLI 口径**：stdout 恒为一份 JSON、进度走 stderr、成败看退出码（0/2/3/3/4/5/130）；不解析人读文本。
- **家族中立（R1）**：engine 核心不写家族名、不写角色词表；词表住家族声明、经 `manifest` 透出。
- **monorepo 隔离（R8）**：`engine/src/neolab/**` 不得 import / 引用 `neostudio`。
- **依赖清单两处一致**：`constraints/gpu-deps.txt` ↔ `engine[gpu]`（`scripts/check_deps_sync.py` 执法）。
- **只 import Apache/BSD 库**：不 import、不复制 Unsloth Studio 的 AGPL 源码。
- **不静默降级**：能力位不足、家族认不出、参数越界、出图 nan/inf/平坦 = 显式失败（带码上屏）。
- **文档/脚本不写机器本地绝对路径**：用环境变量或项目相对描述（归档证据除外）。
- **日志禁用中文**：控制台 / 管道输出一律英文 ASCII（cp936 在管道下把中文变乱码）；中文只进 UI 文案与落盘数据文件。
- **新旋钮默认走参数，不开环境变量**：参数面是唯一真源（`neolab knobs` 打全表）；例外只有凭据类（`*_TOKEN`）。
- **测试命名**：新加测试不带里程碑编号（`mNN-` 前缀是初始计划那一批的产物），按主题命名。
- **双语镜像同轮更新**：改中文用户面文档（`*.md`）同轮改英文镜像（`*.en.md`）；CHANGELOG 双语同文。

## 提交流程

1. 改中文用户面文档时，同轮更新英文镜像与 `CHANGELOG.md` / `CHANGELOG.en.md`。
2. 每个里程碑收口在 `studio/PROGRESS.md`（或 `engine/` 对应日志）追加一条：里程碑 / 做了什么 /
   判据结果 / 产物文件 / 下一步。判据不过也照落（写 FAIL 与原因），不粉饰。
3. 跑对应 lane 的测试与 typecheck（上表命令），全绿再提。
4. 提交信息按仓库既有风格（区域前缀 + 中文摘要）。

安全漏洞上报见 [`SECURITY.md`](SECURITY.md)。