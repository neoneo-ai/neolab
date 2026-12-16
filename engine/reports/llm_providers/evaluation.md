# LLM provider 协调评估（plan 1797339889476 · P1/P3）

日期：2026-12-15。对象：本地 LLM 侧泛化 —— `scripts/harness/llm_providers.py` 适配器契约 +
`scripts/harness/gpu_window.py --provider=strata|lmstudio|ollama|auto|none`。
机器：RTX 5090 D v2 24GB（24455 MiB）；常驻模型 `qwen4-35b-a3b-ud-q4_k_xl`（Strata，preset
"UD-Q4_K_XL 1M"）。控制面实测口径见下；**别再重探**，结论已钉进 `llm_providers.py` 文档串。

## A. 控制面统一性（实测，2026-12-15）

| provider | 探测口 | 控制面 | 运行期 VRAM 缩放 | 卸载 | 载回 |
|---|---|---|---|---|---|
| Strata | REST :8080 `/metrics`（200/401 都算在） | REST：`/unload` `/load` `/v1/vram`，Bearer key | `POST /v1/vram`：弹性是 **opt-in 启动参数**（`--vram-elastic` / 配置 `vram_elastic: true`），不是引擎极限——未带弹性启动回 **400**（"VRAM needs an engine started with --vram-elastic"）→ `reserve=unsupported`；带弹性启动的同一引擎回 **200 ok**（实测 2026-12-16，见 D 节）→ 探测自动标 `supported`，两个方向都零改码 | `POST /unload[?wait=s]`（200 `unloaded|not loaded` / 409 `busy`） | 会话自动载回（`load_proactive=False`） |
| LM Studio | REST :1234 `/v1/models`（只推理） | `lms` CLI：`ps --json` / `load` / `unload --all` | 无 API → 恒 `unsupported` | `lms unload <model>`（probe 记录的逐个卸；无记录则 `--all`） | 主动 `lms load`（`load_proactive=True`） |
| Ollama | REST :11434 `/api/tags` | REST `/api/ps` + `ollama stop` CLI | 无 API → 恒 `unsupported` | `ollama stop <model>`（无 REST 卸载口） | 请求自动载回（keep_alive，`load_proactive=False`） |

要点：

- **能力探测是承重设计**：`capabilities()["reserve"]` 逐 provider 探测、不硬编码。Strata 引擎
  未带 `--vram-elastic` 启动时 400 → `unsupported` → `--mode=elastic` 显式回落全卸载（落码
  `reserve_unsupported_fell_back`，报告 + stderr，不 die 不静默）。带弹性启动的同一引擎回
  200 ok → 探测自动标 `supported`、同一套代码走弹性全程（实测 2026-12-16，见 D 节），零改码；
  `tests/test_llm_providers.py` 钉住两个方向的性质。
- **auto 歧义**：strata 与 lmstudio/ollama 同时响 = 显式拒（`provider_ambiguous`，要点名）。
  LM Studio 只按 :1234 探测 —— app 在跑但 server 没起不算 auto 候选；点名 `--provider=lmstudio`
  时经 `lms` CLI 协调（app-only 可用，probe 落 `server_up=false, lms_available=true`）。
- **key 发现**（Strata）：`--api-key=` > env `STRATA_API_KEY` > `%LOCALAPPDATA%\Strata\launch\*.json`
  里 port 匹配且 `api_key` 以 `sk-` 开头；`key_source` 落报告。
- **请求头口径**：Strata 三条控制口都要 Bearer + JSON body 且**不带 Origin**（`_own_page` 把无
  Origin 视作非浏览器才放行）；urllib 默认不发 Origin。

## B. 启动期 VRAM 上限（P3 测量矩阵，`strata launch --set vram_reserve_mib=N`）

启动期 `--vram-reserve-mib` 是**另一条杠杆**（引擎在 sizing 前扣减），与运行期 `/v1/vram` 不同源。
每腿 = `strata launch --preset "UD-Q4_K_XL 1M" [--context N] [--set vram_reserve_mib=N] [--mtp off]
--no-tui --yes --restart` 后读 `/metrics` + 引擎日志 + 解码测速：

| reserve (MiB) | context | 硬件已用 (MiB) | 引擎空闲 (MiB) | expert cache (MiB) | 兑现? | 解码 (tok/s) |
|---|---|---|---|---|---|---|
| 512（默认） | 1M | 23415 | 624 | 11502 | — | — |
| 12288 | 1M | 16593 | 9225 | 943 | 部分（日志"12293 free; 3068 taken since"） | ~60–89（被 13 GiB 探测污染） |
| 12288 | 256K | 12734 | **12407** | 4247 | **是**（"12485 free; 78 taken since"） | **146.4** |
| 16384 | 256K | 11293 | 13947 | **344（地板）** | 是（"16387 free; 2440 taken"） | 68.2 |
| 16384 + `--mtp off` | 256K | **8648（8.4 GiB）** | **16513** | 1070 | **是** | 67 |

结论：

- 启动期上限**在 cache sizing 时被兑现**，但会被运行期分配顶穿（1M 上下文下尤甚：12 GiB 预留
  仍被拿走 3068 MiB）。
- expert cache 地板约 ~11 GiB（16 GiB 预留时 cache 只剩 344 MiB）；要真 8 GiB 级 Strata 占用
  必须 `--mtp off`（8.4 GiB 实测）。
- 速度档：12 GiB 预留 @256K = 146 tok/s（快）；8 GiB 级（16 GiB 预留 + mtp off）= 67 tok/s
  （约 2× 慢）。**8 GiB cap 的速度代价实测确认**。
- torch（门禁唯一判据 `mem_get_info`）在封顶状态下仍报 ~22.8 GiB free、13 GiB 分配成功
  （free → 9487 MiB）；nvidia-smi 同刻只报 7849 MiB free（**虚低**），卸载后两者一致（~22 GiB）。
  与既往"nvidia-smi 虚高"相反 —— 封顶状态下 nvidia-smi 把已扣预留算进 used，**只作附注**。

## C. 验收

- fast lane：`tests/test_llm_providers.py` 42 条全绿（mock http_json / runner / shutil.which /
  LAUNCH_DIR；含弹性回落两码、能力探测零改码、provider 解析、find_api_key 优先级、
  LM Studio/Ollama CLI 路径、gpu_window P1.4 回落）。
- live：`tests/test_llm_providers_live.py`（gpu 件，默认 lane 排除）—— 真件 probe/capabilities/
  watch 形状 + 一次 unload/load 往返。
- 窗口实测（2026-12-15，本机）：`--dry-run` auto→strata、`--provider=lmstudio`（app-only）、
  `--mode=elastic` 回落卸载、default auto→unload、`--provider=none` 强制 off，全部 PASS rc=0。
- 状态变更（2026-12-16）：为验证弹性执行了
  `strata launch --preset "UD-Q4_K_XL 1M" --set vram_elastic=true --restart --no-tui --yes`。
  按 arg_layers 语义 `--set` 是显式启动值、不落为常驻选择（`launch_set: ["--vram-elastic"]`，
  下次裸 launch 会丢）；同一重启也把此前一次性的 `--vram-reserve-mib 512` 带出 `user_args`
  （它此前就在 launch_set 里，行为与文档一致）。当前状态：1M 上下文、`vram_elastic=1`、
  reserve 512 已不在 user_args。

## D. 弹性实测（2026-12-16，engine 0.1.79，带 `--vram-elastic` 启动）

方法：`POST /v1/vram` 真实调用 + 同刻三路读数（nvidia-smi=NVML 整卡、引擎自报、
跨进程 torch `cudaMemGetInfo`）。

| 阶段 | 调用 | 耗时 | 引擎 cache / slots | nvidia-smi used / free (MiB) | 跨进程 torch free |
|---|---|---|---|---|---|
| 满 | — | — | 12420 / 6235 | 23211 / 825 | 21344 |
| 缩 | `{"reserve_mib":12000}` → 200 ok | **2.08 s** | 1536 / 772 | **12524 / 11512**（−10.7 GiB，+0/+2/+4s 稳定） | 22839（仅 +1.5 GiB） |
| 收 | `{"reserve_mib":null}` → 200 ok | **2.57 s** | 12422 / 6235 | 23419 / 617 | 21363 |

对照：全卸载 `/unload` 6.0 s + `/load` 26.4 s = **32.4 s**；弹性往返 **~4.7 s**（约 7×快）。
同租户测试：窗口期内另一进程 `torch.empty(6 GiB)` 分配**成功**（首笔大分配 62.8 s，实用前需复测）。
生成 sanity：周期后 chat completion "OK" 2.5 s（thinking disabled）。

要点：

- **释放是真的**：`engine/src/core/expert_cache.cpp` 的 segmented arena 走 CUDA VMM——
  `shrink()`（:503-541）逐尾段 `cuMemUnmap` + `cuMemRelease`（:526-537），物理段真还给驱动；
  `grow()`（:544-581）重建；`release_segmented()`（:468-486）关时全放。NVML 整卡 used 随
  cache 状态同幅摆动（23211 ↔ 12524），证实不是账面动作。
- **跨进程 torch 读数会低报**：WDDM 下 `cudaMemGetInfo` 只回答调用进程（Strata 自己的注释
  expert_cache.cpp:43-49 写明，并因此提供 `STRATA_VRAM_FREE=device` 改读 NVML）。判断
  "provider 还了多少显存"以 NVML 整卡为准；仓库门禁口径（torch `mem_get_info`、nvidia-smi
  只作附注）仍适用于引擎测**自己**的分配。
- 400 的正确解读：`VRAM needs an engine started with --vram-elastic` = 启动参数没给，
  不是"引擎不会缩放"。harness 措辞已按此更正（`llm_providers.py`、`gpu_window.py`、
  `test_llm_providers.py` mock 文案）。