# AGENTS.md

neolab 引擎（monorepo `engine/` 子树）：自研图像/视频生成引擎的验证实验室——不启动 ComfyUI，用公开 diffusers + comfy_kitchen
直接加载模型根里现存的量化模型出图/出片；结论用于校准「自研 vs Unsloth 集成 vs sd.cpp 子进程」选型。

## 读顺序（权威源）

1. `README.md` — 项目定位、模块地图、CLI 入口
2. `docs/architecture.md` — 分层与依赖方向的**唯一权威**（R1–R5，`tests/test_architecture.py` 执法）
3. `docs/engine_api.md` — **只放契约本身**：HTTP 路由、CLI 入口与退出码、请求体、作业快照、错误码。
   机制不在这里：家族识别 / 阶段机看 `docs/families.md`，LoRA 看 `docs/lora.md`，注意力后端看
   `docs/attn-backends.md`，蒸馏与 VDN 看 `docs/distill.md`，视频腿口径看 `docs/video-modes.md`，
   续接链看 `docs/continuation.md`，显存窗口看 `docs/vram-window.md`，会话复用看 `docs/session-reuse.md`，
   模型索引与取件看 `docs/model-index.md`，计时与出处看 `docs/observability.md`，CLI 参数面看 `docs/cli.md`。
   **加速方式的测试用例与实测总结**看 `docs/acceleration.md`（本机复现入口 `scripts/perf/accel_cases.py`）。
   导航在 `docs/index.md`。
4. `RUNTIME.md` — 解释器、环境变量、测试 lane 与资源门禁
5. `reports/index.md` — 验收证据的模块归档
6. `docs/samples.md` — 真机样例与实测性能账（逐步补齐）
7. `skills/neolab/SKILL.md` — agent 任务式 cookbook（Kilo 经根 `kilo.json` 的 `skills.paths` 自动加载）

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