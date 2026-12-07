# 启动期 import 预算（桌面壳「窗口先出」那一段的账）

日期：2026-12-02。起因：桌面壳要先开窗、再装引擎（`engine_link.build()` 在后台线程）。
引擎侧 import 税直接落在「窗口出来 → 状态变绿」那条链上，与出片快慢无关。

## 口径（逐位对照，只换引擎源码那一份）

- 同一台机器、同一解释器（unsloth venv：py3.13 / torch 2.10.0+cu130）、同一模型根 `F:\models`、
  同一数据根 `D:\tmp\startup-account-data`；
- **惰性前** = `git worktree add D:\tmp\before-wt --detach HEAD` 取改动前那一份源码，
  账本脚本靠 `--src D:\tmp\before-wt\src` 走同一枚 `NEO_ENGINE_LAB`；
- 探针两条**必须分进程**跑（同进程里 import 过一遍，`build` 就是缓存命中，量不出装配那一段）；
- 复测件：`scripts/harness/startup_account.py`（`--probe import|build`）。

## 账

| 项 | 惰性前（两轮） | 惰性后（两轮） | 中位差 |
| --- | --- | --- | --- |
| `import neolab.engine.api` | 5840 / 4336 ms | **1697 / 1667 ms** | **−3406 ms（−67%）** |
| `engine_link.build()` 全程 | 5480 / 4173 ms | **1627 / 1575 ms** | **−3231 ms（−60%）** |
| └ 其中 `torch` 那一发 | 928 / 923 ms | 925 / 924 ms | 同一发（不在本轮范围） |
| └ 其中引擎 import + `EngineAPI` 初始化 | 5479 / 4172 ms | 1627 / 1574 ms | −3852 / −2598 ms |
| 官方 `diffusers.modular_pipelines.minimax_h3.*` 在 api 导入期已加载 | **True** | **False** | 税挪到用时 |
| `minimaxh3` 模块级还挂着的官方名 | 4 个 | **0 个** | 同上 |
| 函数内那一发晚取官方件（`from diffusers.modular_pipelines.minimax_h3.before_denoise import ...`） | 0 ms（已在内存） | 3887 / 2664 ms | 出片路径才付 |
| 首份 `/engine/models` 扫盘（签名缓存热） | 3584 / 4805 ms | 3685 / 4651 ms | 同一发，无变化 |
| 扫到的模型数 | 911 | 911 | 同一根同一份 |

第一轮的绝对值偏高 = 冷 FS cache（`git worktree` 新建的目录树 + diffusers 全量文件首读）。
**稳定项是比值**：引擎侧装配那一眼从 **4.3–5.8s** 掉到 **1.6–1.7s**。

## 判据与不变性

- 常驻判据：`tests/test_startup_import_budget.py` 3 条 ——
  ① `import neolab.engine.api` 后官方 `minimax_h3.*` 不在 `sys.modules`（子进程探针：
  `sys.modules` 进程级共享，同一次 pytest 里 parity 件必须真 import 官方件，主进程断言会被收集顺序坑）；
  ② `minimaxh3` 模块级零官方名（挂着 = 官方件又在 import 期被拖起来）；
  ③ 引擎根走环境变量（`NEO_ENGINE_CACHE` / `NEO_OUT_ROOT` 定落点，不设时逐位保持现状）。
- 出片功能零漂移：官方件只是从模块顶部挪进 `condition` / `prepare_streams` / `predict_streams` /
  `decode_video` 函数内，逐字搬运，无逻辑改动。H3 全家族单测（parity / 条件面 / 音频侧栈 /
  数值 / 契约）全绿，911 发扫描结果逐位一致。
- 引擎侧 API 面不新增符号：`api.DEFAULT_OUT_ROOT` 是 `EngineAPI(out_root=)` 的默认值，
  `server.py --out` 显式传时压过它（Neo-Studio 进程内直连一直显式传 `paths.out_root()`）。

## 一句话

桌面壳开窗后等引擎那一段，**引擎侧 import 税从 ~5s 降到 ~1.6s**；官方 MiniMax H3 modular 件
（diffusers 的 stream/图/块视图）是这一发的全部净增，torch 那一发本来就在。
要出片时那一发税照付（2.7–3.9s），只是不再让窗口陪着等。
