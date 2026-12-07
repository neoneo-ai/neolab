# 运行环境

## 双解释器映射（2026-12-07 合并实测，勿凭记忆改）

| 要跑的活 | 解释器 | 为什么 |
| --- | --- | --- |
| 引擎测试（fast lane） | **系统 Python 3.13**（`C:\Users\tony\AppData\Local\Programs\Python\Python313\python.exe`） | neolab 的 editable 安装指 `engine/src`（torch 2.13+cu132 已装）。旧口径「引擎测试用 unsloth venv」**有误**：venv 没装 neolab |
| Studio 测试（`tests` + `app/tests`） | 同上系统 Python 3.13 | `studio/tests/test_media_preview.py` 要 `imageio-ffmpeg`（unsloth venv 没装 → 用它跑是 6 条假红） |
| 桌面壳引擎解释器 / 独立跑引擎试验 | unsloth venv `C:\Users\tony\.unsloth\studio\unsloth_studio\Scripts\python.exe`（torch 2.10+cu130） | 只 import 其中的 Apache/BSD 库（torch/diffusers/transformers/av/safetensors），不构成 AGPL 派生；**注意它没装 neolab** |
| 纯 stdlib 件（handoff、`scripts/check_deps_sync.py`、header 解剖） | 任意 Python ≥3.10 | — |

## 安装口径

```powershell
python -m pip install -c constraints/gpu-deps.txt -e engine[gpu,test]   # 引擎；console script（neolab.exe）要重装才出
python -m pip install -e studio                                         # Studio 服务侧（aiohttp / nvidia-ml-py）
```

GPU 依赖版本唯一一份钉在 `constraints/gpu-deps.txt`；`scripts/check_deps_sync.py` 执法
「constraints ↔ `engine[gpu]` ↔ `studio[engine]`」三处逐项一致（判据挂 Studio pytest）。

## 测试沙箱（basetemp 约定）

Studio 测试沙箱一发写十几份 60MB 级假权重，默认 basetemp 在 C: —— 实测把 C: 写到 0 剩余。
全量跑必须加 `--basetemp=D:\tmp\np-studio-basetemp`；长跑后清 `%TEMP%\pytest-of-*`。

## 端口表

| 端口 | 用途 |
| --- | --- |
| 8765 | 引擎服务 / Studio 服务默认端口（被占时 launcher 顺延 8766..8770，`studio/scripts/dev-web.ps1` 从日志读实际端口） |
| 5173 | vite 热更新 dev（`studio/scripts/dev-web.ps1 -Dev`；代理钉 8765，服务顺延后热更新页代理不通） |
| 8188 / 8191 | **不碰** —— 原版 ComfyUI 与原版 Neo-Studio 桌面服务的端口 |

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
生效处、缺省值与桌面端搬运（`paths.apply_engine_env()`）见 `engine/RUNTIME.md` 的表。