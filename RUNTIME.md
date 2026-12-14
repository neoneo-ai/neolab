# 运行环境

## 解释器映射（仓库自有 `.venv`，2026-12-07 立口径，勿凭记忆改）

仓库带一份独立虚拟环境 **`.venv/`**（仓库根，不入库，`scripts/setup_venv.ps1` 创建）：基底系统 Python 3.13，
torch 走 PyTorch 官方 CUDA 通道（`+cu132`），其余按 `constraints/gpu-deps.txt` 装 `engine[gpu,test]`。
**这份 venv 只服务引擎**（阶段 2 起 Studio Python 栈退役，后端是 `studio/host/` 的 Node 宿主，
引擎以 HTTP 子进程拉起、解释器解析链 = 设置键 `python` → 仓库根 `.venv` → PATH）。
开发、测试、出图出片、桌面壳引擎全用 `.venv\Scripts\python.exe` —— **不依赖任何别的应用的环境**
（旧口径「借 unsloth venv 省下载」与「系统 py3.13 跑测试」均作废）。

| 要跑的活 | 解释器 / 运行时 | 为什么 |
| --- | --- | --- |
| 引擎测试（fast lane）/ GPU 出图出片 / 桌面壳引擎子进程 | `.venv\Scripts\python.exe` | 一份环境装下全部：neolab + torch CUDA 齐 |
| Studio 宿主测试 / 构建 / 服务 | `studio/host/` 的 Node 22+（`npm test` / `npm run build`；随包形态 `runtime/node.exe`） | 后端已是 Node/TS 插件式宿主 |
| 纯 stdlib 件（冒烟脚本、`scripts/check_deps_sync.py`、header 解剖） | 任意 Python ≥3.10 | — |

## 安装口径

```powershell
pwsh -File scripts\setup_venv.ps1   # 建仓库根 .venv：torch（CUDA 通道）+ engine[gpu,test]
```

GPU 依赖版本唯一一份钉在 `constraints/gpu-deps.txt`；`scripts/check_deps_sync.py` 执法
「constraints ↔ `engine[gpu]`」两处逐项一致（阶段 2 前还有第三处 `studio[engine]`，随 Python 栈退役消失）。

## 测试沙箱

Studio 的 Python 测试沙箱约定（basetemp 钉 D:）随 Python 栈退役作废；Node 宿主测试走 vitest
（`cd studio/host && npm test`），无大文件落盘问题。引擎 fast lane 口径不变。

## 端口表

| 端口 | 用途 |
| --- | --- |
| 8765 | 引擎服务 / Studio 服务默认端口（被占时宿主顺延 8766..8770，`studio/scripts/dev-web.ps1` 从日志读实际端口） |
| 5173 | vite 热更新 dev（`studio/scripts/dev-web.ps1 -Dev`；代理钉 8765，服务顺延后热更新页代理不通） |
| 8188 / 8191 | **永不 bind** —— 原版 ComfyUI 与原版 Neo-Studio 桌面服务的端口；8188 = 用户管理的 ComfyUI，Studio provider 只许作客户端连接（HTTP + WS），台架临时实例走 8195 段 |

## GPU window 纪律

- GPU 任务先开显存窗口（`engine/scripts/harness/gpu_window.py`），跑完必恢复。
- 门禁只认 `torch.cuda.mem_get_info`（显存余量 ≥ `NEO_GPU_MIN_FREE_MB`，默认 12000）与
  `GlobalMemoryStatusEx`（RAM ≥ `NEO_RAM_MIN_FREE_MB`，默认 20000）；`nvidia-smi` 在 Windows 虚高，
  只作报告附注、绝不当开跑判据。
- lane 切分（fast / heavy / gpu / all）与门禁明细见 `engine/RUNTIME.md`「测试 lane 与资源门禁」；
  NO-GO 下的 skip 是明账不是失败。

## 构建耗时预期

- 首次 `cargo build` 拉全量 crates：预估 10–20 分钟；合并迁移实测 **~4 分钟**（有缓存时更快）。
- `npm install` + `vite build`：分钟级（vite build 实测 <2s）。

## 引擎侧根（环境变量）

`NEO_MODEL_ROOT` / `NEO_ENGINE_CACHE` / `NEO_OUT_ROOT` 三枚在 **import 期读一次**（改根 = 重启进程才生效）；
生效处、缺省值与桌面端搬运（Node 宿主 `host/src/core/paths.ts` 的 `applyEngineEnv()`）见 `engine/RUNTIME.md` 的表。