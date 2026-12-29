# 运行环境

- header 解剖/索引脚本纯 stdlib，任意 Python ≥3.10 可跑。
- 引擎侧需要 torch+diffusers+comfy_kitchen。出图/出片与试验一律用仓库根 **`.venv`**
  （`scripts/setup_venv.ps1` 创建：基底系统 py3.13、torch 走 PyTorch CUDA 通道、其余按
  `constraints/gpu-deps.txt`；不入库，不依赖任何别的应用的环境）：

  ```
  ..\.venv\Scripts\python.exe   # py3.13、torch 2.15+cu132、diffusers 0.42.1、transformers、av（以 .venv 实装为准）
  ```

  说明：依赖全为 Apache/BSD/MIT 开源库（以 `constraints/gpu-deps.txt` 与 pyproject 为准），不 import、不复制任何 AGPL 源码。
- 正式引擎发布时建独立 venv（pyproject 的 dependencies 为准）。

## 引擎侧根（环境变量是唯一配置口径）

**旋钮的统一查看口 = `neolab knobs`**（`engine/src/neolab/core/knobs.py` 是唯一目录）：
环境变量 + CLI 参数 + 缺省 + 本机实际值一张表打出来，`--scope` 取一档（`engine` / `serve` /
`harness` / `scripts` / `credential`）、`--set-only` 只看环境里真设了的。
`unregistered_env` 非空 = 环境里有目录没登记的旋钮，该补登记（`tests/test_knobs.py` 执法：
`src/neolab/**` 里的 env 字面量必须全在目录里，新增即红）。
下面这张表只列**三枚根路径**（import 期读一次的那类），全表以 `neolab knobs` 为准。

| 变量 | 生效处（都是 import 期读一次） | 不设时的默认 | 桌面端（studio/ 子树）填的 |
| --- | --- | --- | --- |
| `NEO_MODEL_ROOT` | `registry.MODEL_ROOT`（扫盘与解析根）；CLI 显式参数 `--model-root` 优先于它 | `<仓库根>/models`（marker 上溯派生，自动建；不特判盘符） | 设置「模型根」→ `paths.model_root()` |
| `NEO_ENGINE_CACHE` | `registry.FAMILY_CACHE`（家族签名缓存整份落点） | `reports/engine_model_families.json`（跟进程 CWD） | `<数据根>/cache/engine_model_families.json` |
| `NEO_OUT_ROOT` | `api.DEFAULT_OUT_ROOT` = `EngineAPI(out_root=)` 的默认值；`server.py --out` 显式传时压过它 | `reports/engine` | 进程内直连显式传 `<数据根>/output` |

- 三枚全在 **import 期读一次**：改根 = 重启引擎进程才生效（桌面端设置页因此报 `restart_required`，
  不假装当场生效）。搬运那一步在 import 引擎之前：`paths.apply_engine_env()`。
- 不设 = 现状逐位一致 —— 引擎独立跑与既有冒烟脚本不依赖任何环境变量。
- 诊断类环境变量不进上表（不是根路径、不必重启生效）：`NEO_TIMING_LOG`（计时账本落点，
  见 docs/engine_api.md「逐段计时账」）、`NEO_PERF_LOG=0`（关实时 stderr 计时日志，默认开，
  每次作业构造时读）、`NEO_VRAM_TELEMETRY=1`（逐窗口显存遥测窗口，默认关；报告进
  `metrics.vram_telemetry` + `telemetry.jsonl` 账本，见 docs/engine_api.md「逐窗口显存遥测」）、
  `NEO_TELEMETRY_LOG`（遥测账本落点）。
- **让卡旋钮不是环境变量**：serve 弹性（闲置/压力让卡）走 `neolab serve` 的
  `--yield on|off` / `--yield-idle-s` / `--yield-other-mib` / `--yield-poll-s`，缺省即判据常数，
  生效口径从 `health.yield_watch` 读 —— 明细见 docs/engine_api.md「常驻服务的闲置让卡」。
  环境里没有对应项（曾有过 `NEO_YIELD*` 四枚，2026-12-16 收进参数面）。
- **新旋钮默认走参数，不开环境变量**（2026-12-16 立，根/引擎 AGENTS.md 同条）：例外只有
  凭据类（`*_TOKEN`）。存量 env 不主动改，碰到哪块逻辑就把那块转成参数，并同步
  `core/knobs.py` 目录与 `tests/test_knobs.py` 的 env-only 基线（新增一枚 env-only = 红）。
- 签名缓存跟着数据根走之后，Studio 侧「重扫家族」清的候选第一项就是这一发
  （`model_families._cache_candidates()`：只清自己 CWD 那份 = 重扫了但什么都没变）。

## 命令行入口（`neolab`）的运行口径

命令面、参数表与退出码在 `docs/engine_api.md` 的「命令行入口」节；这里只记运行侧的四件事：

| 要跑的活 | 用哪个解释器 | 说明 |
| --- | --- | --- |
| 真发图 / 真出片（`image` / `video`） | 仓库根 `.venv`（上面的解释器） | 本地模式 = 进程内 `EngineAPI`，要 torch/diffusers 全套 |
| 查询与干跑（`health` / `models` / `manifest` / `--dry-run`） | 装了引擎依赖的解释器 | 引擎包 import 期就拖 torch/diffusers 级重件（家族注册表随包走） |
| 客户端模式（给了 `--base-url`） | 同上，**本机不需要有 GPU** | HTTP 腿是 stdlib `urllib.request`，不引第三方 HTTP 依赖；产物路径看 `health` 的 `out_root` |
| 起服务（`serve`） | GPU 解释器 | 转接 `neolab.core.server.main`，与独立入口逐位同源 |

- console script（`neolab.exe` / `.cmd`）要 `pyproject.toml` 的 `[project.scripts]` 生效后
  **重装一次包**才出：`python -m pip install -e .[gpu,test]`。装不装都不影响 `python -m neolab.core`
  （两者同一份 `cli.main`）。
- 根照旧吃环境变量（`NEO_MODEL_ROOT` / `NEO_OUT_ROOT`，import 期读一次）；CLI 侧的显式位是
  本地模式 `--out` 与 `serve` 的 `--out`，模型根的显式位是 `--model-root`（优先级 = 显式参数 >
  env > 派生缺省 `<仓库根>/models`）。给了 `--base-url` 时产物落在**服务端那台**的根里 ——
  命令行只转述路径，不臆造本地路径。
- `--quant` 缺省的出厂档要**读盘**（家族定位 + 出厂件 header），与入队执法同源；客户端模式下这发
  读的是本地模型根，本机没有该权重就显式给 `--quant`（CLI 明说这条，不猜档）。
- 离线契约件 `tests/test_engine_cli.py` 在 fast lane：桩门面 + 桩 HTTP 传输，零 GPU、零权重、零网络。

## 启动期 import 预算（桌面壳「窗口先出」口径）

引擎门面 `neolab.core.api` 的导入期**不拖**官方 `diffusers.modular_pipelines.minimax_h3.*`：
官方件在 `condition` / `prepare_streams` / `predict_streams` / `decode_video` 真要用的那一发才取
（`src/neolab/families/minimaxh3.py` 函数内惰性 import）。同机、同解释器、同模型根、
`git worktree` 取 HEAD 逐位对照：`import neolab.core.api` **5840 → 1697 ms**，
`engine_link.build()` 全程 **5480 → 1627 ms**（官方件那 ~3.9s 税挪到出片路径上付）。

- 常驻判据：`tests/test_startup_import_budget.py`（子进程探针 —— `sys.modules` 是进程级共享的，
  同一次 pytest 里 parity 测试必须真 import 官方件，主进程断言会被收集顺序坑）。
- 复测账本：`python scripts\harness\startup_account.py --probe import|build [--src <引擎 src>]`
  （两条探针**分进程**跑；同进程里 import 过一遍，`build` 就是缓存命中）。
  对照基线取法与逐轮数字见 `reports/engine-core/startup-import-budget.md`。

## 测试 lane 与资源门禁（GPU window 口径）

本机常驻大模型（Strata / unsloth）时实测余量：显存 ~1.3GB / 95GB 物理内存剩 ~9GB。
**全量套件与常驻大模型同跑会把机器压死**（实测卡死到只能重启：内存分页风暴 + 全核 torch 并发）。
测试侧的口径不是"跑快点"，是 lane 切分 + 收集期门禁（`tests/conftest.py`）：

| lane | 命令 | 门槛（不满足就 skip，不收进队列） |
| --- | --- | --- |
| fast（默认） | `python -m pytest` / `scripts/test.ps1` | 无（`-m "not gpu"` 已进 `addopts`，重件另有闸） |
| heavy | `scripts/test.ps1 -Lane heavy` | RAM window GO：内存余量 ≥ `NEO_RAM_MIN_FREE_MB`（默认 20000MB） |
| gpu | `scripts/test.ps1 -Lane gpu` | GPU window GO：显存余量 ≥ `NEO_GPU_MIN_FREE_MB`（默认 12000MB，多卡看最空那张） |
| all | `scripts/test.ps1 -Lane all` | 双 GO —— 即 `.clinerules/env.md` 的「开 GPU window」（先停常驻大模型） |

- 门禁吃**实测余量**（显存 = `torch.cuda.mem_get_info`、RAM = `GlobalMemoryStatusEx`，一进程一测；
  `nvidia-smi` 在 Windows 虚高、只作报告附注绝不当判据——见 `scripts/harness/gpu_window.py`），
  收尾必打明账：余量实测、window GO/NO-GO、摘掉几发、CPU 线程压顶值。
  LLM 侧已泛化：`gpu_window.py --provider=strata|lmstudio|ollama|auto|none`（默认 `auto`）经
  `scripts/harness/llm_providers.py` 适配器契约协调任一本地 LLM；能力逐 provider 探测
  （当前 Strata Qwen4 引擎 `reserve=unsupported` → 弹性显式回落全卸载，落码不静默），
  契约与实测见 `docs/engine_api.md`「GPU 显存窗口」与 `reports/llm_providers/`。
- `heavy` marker = 真件权重装载/大前向级别（`pytest.ini` 有说明）：这类件在内存 NO-GO 时 skip，
  就是为了让"Studio 在跑、LLM 在跑"的机器还能跑测试。
- 人为确认过余量够才强制开门：`NEO_GPU_WINDOW=1`、`NEO_RUN_HEAVY=1`；线程压顶 `NEO_TEST_THREADS`。
- 默认 lane 实测（2026-12-04，本机满载常驻 LLM 时）：**547 passed / 144 skipped / 51 s**
  （690 发进队列；144 发是 RAM window NO-GO 摘掉的 `heavy` 明账，含命令行入口契约件
  `tests/test_engine_cli.py` 38 条 —— 桩门面 + 桩 HTTP 传输，不吃显存也不吃权重）。
  重件与显存件在 NO-GO 下是 skip 明账，不是失败。

