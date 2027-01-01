> **中文**（本文，主档）· **English**: [host.en.md](host.en.md)

# 应用服务（Node 宿主）

> 二级文档：`studio/README.md` 的「模块与能力」表只留一行摘要，细节落这一份。
> 进程拓扑与依赖方向见 [architecture.md](architecture.md)。

## 职责

Node/TS 插件式宿主，Cordis 微内核 + 服务缝层。它是桌面壳与引擎之间的那一层：壳拉起它（sidecar），
它再拉引擎（HTTP 子进程），前端与壳都只跟它说话。

两组路由：

| 命名空间 | 管什么 |
| --- | --- |
| `/engine/*` | 引擎契约：HTTP 子进程代理 + 三态闸门（引擎没起来时显式 503，不静默） |
| `/studio/*` | 应用服务：首页版式 / 生成预设库 `gen_presets.json` / 素材 / 画布 / 配方 / 提示词 / 技能 / LLM / 设置 / 任务 / 模型库（含 `models/fit` 跑得动判据）/ 遥测 |

另加：产物文件服务、参考上传、SSE 进度流、handoff token 鉴权、48MB 请求体上限。

## 为什么是宿主而不是 Python 服务栈

阶段 2 退役了 Python 服务栈（2026-12-13）。后端只剩这一份 Node/TS 宿主：

- 桌面壳本来就是 Node 生态（Tauri sidecar），少一门进程就少一处口径分歧。
- 引擎的契约是 HTTP（`engine/docs/engine_api.md`），代理层不需要懂模型，只需要转发与守闸。
- 判据与壳同语言（TypeScript），`npm test` / `tsc --noEmit` 一套工具链贯穿。

## 闸门与鉴权

- **三态闸门**：引擎未就绪时 `/engine/*` 一律显式 503，错误码原样上屏，不假装成功。
- **handoff token**：壳与宿主的握手令牌走 `data/run/desktop_handoff.json`；浏览器回环直连不需要 token，
  局域网 / 手机配对走一次性令牌（`/pair?token=…`）。
- **请求体上限 48MB**：参考图与素材上传的上界；越限显式拒，不截断。

## 判据

- `cd host && npm test`（vitest；判据文件在 `host/tests`）
- `cd host && npm run typecheck`（`tsc --noEmit`）
- `scripts/smoke_web.py` 全路由通
- CI 的 `host-tests` job 跑在 **windows-latest**——宿主是 Windows sidecar，单测通篇是 Windows
  行为假设（盘符、`PATHEXT`、`Scripts/python.exe`、`.exe` 命名的 CLI）。换平台跑会红，那不是回归。