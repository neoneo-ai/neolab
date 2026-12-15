# Phase 0 三级驻留现状标定（FreeVideo 借鉴研究 §9.5 Phase 0）

> 实测日期：2026-12-15。机器：RTX 5090 D v2（24455 MiB）/ 95.8 GB RAM / Windows。
> 目的：为 `STREAM_MARGIN_MIB`（`session.py:45`，自书「初值待实测标定」）、Phase 1 pin 预算初值、
> D3 盘直读档触发线提供前提数据。纯测量、零政策改动。
> 原始账：`phase0_residency_{analysis,gpu_window,summary}.json`（同目录）；逐腿 telemetry.jsonl + 产物在
> `%TEMP%\kilo\phase0_campaign\`（运行时落点，不入库）。

## 1. campaign 设计

驱动 `scripts/spike/phase0_campaign.py`，在 `gpu_window.py` 窗口内跑（`--mode=unload
--min-free-mib=20000 --hold-down --settle-ram-gb=55 --dirty-above-mib=24400`）。每腿 = 独立
`neolab video` 进程（冷装载 = 逐腿干净的宿主/显存账），`NEO_VRAM_TELEMETRY=1`，逐腿 out root 独立。

| 腿 | 形状 | env | 目的 |
|---|---|---|---|
| `v73_sync_prod` | 864x480x73f / 20 步 int8 flex | （自动判定） | 生产基线：门禁自动档 + partial K |
| `v73_forced_prefetch` | 同上 | `NEO_DIT_STREAM=1` `NEO_DIT_RESIDENT_BUDGET_MIB=8000` `NEO_STREAM_PREFETCH=1` | 强制预取档：K≈21、流式块 31≥8 → DiT 预取真生效，~19 GiB pin staging 压力 |
| `v39_small_sync` | 512x288x39f / 20 步 | （自动判定） | 激活缩放 + 小形状驻留档 + TE 装载宿主峰 |

H3 是纯视频家族（manifest `t2i:false`），「图腿」以第二形状视频替代。窗口干净：host 可用最低
25.44 GB、nvidia-smi used 最高 23235 < 脏线 24400、hold-down 30 次全 `not loaded`（Strata 全程没回卡）、
`alloc_retries=0`、`allocator_ooms=0`、三腿遥测 `errors=[]`。

## 2. 门禁决策与显存峰（逐腿）

| 指标 | v73_sync_prod | v73_forced_prefetch | v39_small_sync |
|---|---|---|---|
| DiT 判定 | `block_stream` auto | `block_stream` env | **`resident`** auto |
| margin_mib（家族钩子） | 3019 | 3019 | **1411** |
| est / usable MiB | 19998 / 22836 | —（env 强制） | 19998 / 22642 |
| 常驻 K/52 | **50**（流式 2） | **21**（流式 31，预取生效） | **52**（全驻，零搬运） |
| mean_step s | 2.065 | 2.203 | **0.255** |
| alloc 峰 MiB | 20238 | 11656 | 20324 |
| reserved 峰 MiB | 20516 | 12128 | 20418 |
| driver free 最低 MiB | **708** | 10447 | **860** |
| WDDM local 峰 / 预算 | 21206 / 21914（96.8%） | 12820 / 23267（55%） | 21044 / 21892（96.1%） |
| WDDM local over_budget | **0** | 0 | **0** |
| WDDM nonlocal 峰 / 预算 | 1280 / 75918 | **19840** / 75918 | 1280 / 75918 |
| nonlocal over_budget | 0 | **0** | 0 |
| host commit 最低 MiB | 50652 | 50181 | **22572** |
| host 物理可用最低 MiB | 51808 | 44252 | **25635** |
| 进程 WS 峰 MiB | 25136 | 32485 | **51264** |
| 缺页差 | 19.8M | 17.0M | 19.6M |

TE 装载宿主峰（`v39_small_sync`，embeds 冷 → TE 真装载；及首跑崩溃腿的对照行）：
**进程 WS 峰 ≈ 50–51 GiB** = TE 宿主 25.26 GiB（`resident_bytes.te=27126810080`，int8 convrot）
+ DiT 宿主副本 19.5 GiB + VAE 3.2 GiB + 工作区。`te_load_mode` 全程 `off`/宿主（TE 不驻卡，逐层流式）。

## 3. 标定结论

### 3.1 STREAM_MARGIN_MIB（核心默认 3072 / H3 钩子 3019@73f、1411@39f）

- **73f 绑定腿**：margin 3019 → K=50（流式 2）。真实激活瞬态 = alloc 峰 20238 − 常驻 18528 ≈
  **1710 MiB**；margin/瞬态 ≈ **1.76×**（`session.py:33` 自书 Windows 段取整 2~3.7×，略低于下沿但
  实测安全：driver free 最低 708 MiB、WDDM local 96.8% 预算、over_budget=0、0 OOM/0 retry）。
- **39f 腿**：margin 1411 → 全驻（est 19998+1411=21409 < usable 22642）。瞬态 = 20324−19999 ≈
  **326 MiB**；margin/瞬态 ≈ **4.3×**，driver free 最低 860 MiB、over_budget=0。安全裕度充足。
- **判定：现值经验证安全，落在安全下沿附近，不改。** 调小 → K=51/52 会把 driver free 压到 ~300 MiB
  以下（OOM 风险，违「宁可早流式」哲学）；调大 → K 下降、流式块增多、步时变慢，而 over_budget 已为 0
  无安全收益。核心默认 3072 ≈ H3 73f 钩子 3019，在已验证区间内（H3 用钩子覆盖核心默认；无钩子家族
  沿用 3072，本 campaign 只跑 H3，核心默认的跨家族标定不在本期）。

### 3.2 Phase 1 pin 预算初值

- **生产档（K=50，流式 2）**：pinned ≈ 2 块 + VAE → WDDM nonlocal 峰仅 **1280 MiB**（预算 75918 的 1.7%）。
- **受限档（K=21，流式 31，预取生效）**：pinned staging ≈ **19840 MiB（19.4 GiB）** nonlocal 峰，
  预算 75918 MiB（**74 GiB**）的 **26%**，over_budget=0；WS 峰 31.7 GiB、commit 最低 49 GiB、物理最低
  43 GiB（Strata 已还 RAM 的干净宿主）。**19.4 GiB 页锁定在本机轻松容纳。**
- **关键机器事实**：WDDM nonlocal 实测预算 = **75918 MiB ≈ 74 GiB ≈ RAM×0.77**，高于 FreeVideo 默认假设
  「non-local = RAM/2 = 47.9 GiB」。→ **Phase 1 的 WDDM nonlocal 限额应读真实 DXGI 预算
  （`vram_telemetry.WddmMemory.sample()` 已具备），不要写死 RAM/2**；FreeVideo 初值仅当 DXGI 读不到时的
  兜底。物理/commit 限额用 `GlobalMemoryStatusEx`（`host_memory_mib()` 已有）减宿主底线。
- **降级语义（D4）触发面**：本机干净宿主下 19.4 GiB pin 距三条限额都远（nonlocal 26%、物理/commit 充裕），
  pin 退 pageable 只在 Strata 共卡（见 3.3）或更小 RAM 机器上才会绑定——正是 Phase 1 三限额记账要落账的点。

### 3.3 D3 盘直读档触发线

- 全管线宿主最小需求 = TE 25.26 + DiT 19.5 + VAE 3.2 ≈ **48 GiB**（实测 WS 峰 50–51 GiB 含工作区）。
- 机器 RAM 95.8 GiB；Strata 共卡实测持有 WS ≈ **48.8 GiB**（本 campaign 前 `Get-Process` 实测；
  §5.1 亦记 50+ GB）。95.8 − 48.8（Strata）− 51（neolab 峰）− ~8（系统/其他）≈ **−13 GiB → 宿主超售**。
- **触发线：Strata 驻留（WS ≥ ~40 GiB）且跑 TE+DiT 作业 → 宿主物理可用会跌破 TE 峰（25.3 GiB）+ DiT 宿主
  （19.5 GiB）所需，page-cache 饥饿/溢页。** 本 campaign 未直接跑压力腿（`--settle-ram-gb=55` 在开窗即
  达标，Strata 已还 RAM），但由实测峰 + Strata 持有量算术可证超售必然。→ **D3（TE QT 盘直读，避免
  25 GiB 宿主物化）触发成立**；直接压力腿复证为可选后续。
- 注：`v39_small_sync` 在 Strata 缺席下 commit 最低已降到 22.6 GiB / 物理 25 GiB（WS 峰 50 GiB）——
  即便 Strata 完全还了 RAM，单发 H3 全管线就吃掉一半宿主内存；共卡时必超售。

## 4. 数值口径（红线验证）

`v73_sync_prod`（K=50 同步档）与 `v73_forced_prefetch`（K=21 预取档）同 prompt/seed/形状/步数，
只差常驻档与搬运源（pinned 同步 DMA vs 预取异步 DMA）：

- **产物 mp4 sha256 逐位相同**：`79644db757e1723bd6346a1dc11ca873879a94fd58ba2a02e46bf17a110022da`（两腿同值）。
- → **搬运源变化（pinned→预取→同步、K 50→21）不改张量值**，与预取档既有「PNG/帧逐位同」判据一致。
  Phase 1 的 pin 超预算退 pageable 沿用此判据（只慢不错）。

## 5. 性能旁证（非验收，仅记录）

- 全驻（K=52，39f）：**0.255 s/步**——零搬运，比流式快一个量级（形状不同，仅示驻留收益上限）。
- 同形状（73f）：K=50 同步 2.065 s/步 vs K=21 预取 2.203 s/步（+6.7%）——流式块 2→31 且预取生效，
  步时仅微增；预取把搬运藏进计算，K 敏感度低（与 `H3QtStreaming` docstring 预期一致）。
- 生产默认（73f 自动 → K=50）步时 2.065 s/步、整发 58.6 s，与 2026-12-13 基线（`h3_prof_step`）同档。

## 6. 对后续阶段的输入

- **Phase 1（pin 预算记账）**：三限额初值 = 物理余量底（`host_margin` = max(4 GiB, 5%)）/ commit 余量 /
  **WDDM nonlocal 真实 DXGI 预算**（本机 74 GiB，非 RAM/2）；`pin_limit` 点名 bind 限额；生产档 pin ~1.3 GiB、
  受限档 ~19.4 GiB 均远未绑定 → 降级记账只在共卡/小 RAM 机器触发。验收沿用「搬运源变化逐位同」。
- **Phase 2（宿主 RAM 进决策 + 不可变）**：`_decide_stream_mode`/K rebalance 输入加宿主侧 advisory + 硬底
  显式失败（D4）；判据输入落 `stream_decisions`。TE 宿主峰 25.26 GiB 是宿主底线的最大单件。
- **D3（盘直读档，缓议）**：触发线 = Strata 共卡 + TE+DiT 作业（§3.3 算术）；`dequant.py:_read_worker`
  基建可复用。本期不动工，待 Phase 2 数据或压力腿复证。