# AGENTS.md

neolab 引擎（monorepo `engine/` 子树）：自研图像/视频生成引擎的验证实验室——不启动 ComfyUI，用公开 diffusers + comfy_kitchen
直接加载模型根里现存的量化模型出图/出片；结论用于校准「自研 vs Unsloth 集成 vs sd.cpp 子进程」选型。

## 读顺序（权威源）

1. `README.md` — 项目定位、模块地图、CLI 入口
2. `docs/architecture.md` — 分层与依赖方向的**唯一权威**（R1–R5，`tests/test_architecture.py` 执法）
3. `docs/engine_api.md` — HTTP 路由、CLI 参数面、退出码、家族识别、LoRA、会话复用
4. `RUNTIME.md` — 解释器、环境变量、测试 lane 与资源门禁
5. `reports/index.md` — 验收证据的模块归档
6. `skills/neolab/SKILL.md` — agent 任务式 cookbook（Kilo 经根 `kilo.json` 的 `skills.paths` 自动加载）

## 硬口径

- CLI stdout 恒为一份 JSON、进度走 stderr、成败看退出码（0/1/2/3/4/5/130）；不要解析人读文本。
- 家族中立（R1）：engine 核心不写家族名、不写角色词表；词表住家族声明、经 `manifest` 透出。
- GPU 任务先开显存窗口（`scripts/harness/gpu_window.py`），跑完必恢复；门禁只认
  `torch.cuda.mem_get_info`，`nvidia-smi` 在 Windows 虚高、只作报告附注。
- 模型资产全在模型根（`--model-root` > `NEO_MODEL_ROOT` > 派生缺省 `<仓库根>/models`，自动建；
   不特判盘符），仓库只存路径索引，不复制大文件；只 import Apache/BSD 库，不 import、不复制
   Unsloth Studio 的 AGPL 源码。
- 不静默降级：能力位不足、家族认不出、参数越界、出图 nan/inf/平坦 = 显式失败。
- **新旋钮默认走参数，不开环境变量**（2026-12-16 立，根 AGENTS.md 同条）：目录唯一真源
  `core/knobs.py`（`neolab knobs` 打全表）；例外只有凭据类（`*_TOKEN`）。存量 env 不主动改，
  碰到哪块逻辑就把那块转成参数并同步 `tests/test_knobs.py` 的 env-only 基线。