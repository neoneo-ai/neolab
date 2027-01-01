# 显存窗口与常驻让卡

> 从 [`engine_api.md`](engine_api.md) 拆出的二级文档：`engine_api.md` 只留 HTTP / CLI 契约本身。
> 本文是中文主档；英文镜像在同目录 `<name>.en.md`。

## GPU 显存窗口（跑 GPU 任务前腾显存，跑完必恢复）

24 GiB 卡上引擎与本机 LLM 服务（Strata，`127.0.0.1:8080`）抢显存，跑 GPU 任务要先开窗。
封装脚本 = `scripts/harness/gpu_window.py`：

```
python scripts/harness/gpu_window.py --reserve-mib=20000 -- python scripts/harness/m6_engine_smoke.py --family=krea2 --lora=...
python scripts/harness/gpu_window.py --perf -- python scripts/harness/m6_engine_smoke.py --family=krea2 --size=1024x1024 --steps=20 --lora=... --baseline
python scripts/harness/gpu_window.py --dry-run -- python scripts/harness/lokr_gpu_check.py
```

- **两个卸载口，别混**：`POST :8765/engine/session/unload` 只释放引擎常驻权重（无鉴权）；
  Strata 侧 `POST :8080/unload` 才是把 LLM 整块显存还给卡。
- **Strata 控制口契约**（`Authorization: Bearer <key>` + `Content-Type: application/json` + 带 body，
  且请求不能带 `Origin` 头 —— 它的 `_own_page` 把「无 Origin」视作非浏览器才放行）：
  `GET /metrics`（新 schema 不再带 `engine.vram_free_mib` / `expert_cache_mib` / `vram_elastic`；只有
  `live.state` 可作窗口态读，恢复验证一律走 `/v1/vram` 响应 body，不依赖 `/metrics` 字段）、
  `POST /v1/vram {"reserve_mib": N|null}`（弹性归还，`null` = 回到启动预留）、
  `POST /unload[?wait=s]`（200 `unloaded|not loaded` / 409 `busy`）、
  `POST /load`（200 `loaded` / 503 + `Retry-After`）。key 从 `--api-key=` > env > `%LOCALAPPDATA%\Strata\launch\*.json` 取。
- **门禁只认 `torch.cuda.mem_get_info`**（与 `probe_vram` 实时显存账同源）。`nvidia-smi` 在 Windows 上虚高
  （本机实测：nvidia-smi 报 1369 MiB free，引擎报 21767 MiB free），只进报告作附注，不当开跑判据。
- **模式口径**：默认 `auto` = **全卸载**（`/unload` -> 任务 -> `/load`）。弹性（`--mode=elastic`）会把 expert
  cache 从 13 GiB 压到 1 GiB 级（实测 13068 -> 1024 MiB），窗口期间 Strata 的 prefill 明显变慢，所以只在
  「小窗口 + 要秒级收回」时显式要它；**性能测量必须 `--perf`**（强制全卸载：弹性残留分配会污染显存账与步时）。
  全卸载的恢复代价：`/load` 0.01 s 就回 `loaded` 是**假快**，expert cache 填回实测 **145 s**（cache 6548→12960 MiB，
  `vram_free_mib_after=2116`）。恢复门禁 = `/load` 200；只有有基线可校验的弹性路径才判 expert cache
  填回窗口前 ≥60%（`cache_refilled`），全卸载路径新 schema 下缺基线，标注 `cache_gate=unavailable`（不假 PASS，
  不因此硬失败）。`--keep-down` 连跑多轮时跳过恢复。
- 恢复在 `finally` 里做（任务失败也要把 LLM 载回去），恢复失败 = 非零退出 + 打印监控页链接；
  全过程落 `reports/gpu_window.json`（前后空闲 MiB、归还 MiB、实际模式与是否降级、任务退出码）。

### provider 泛化（`--provider=strata|lmstudio|ollama|auto|none`，默认 `auto`）

LLM 侧不再硬编码 Strata：窗口逻辑经 `scripts/harness/llm_providers.py` 的适配器契约
（`probe/unload/load/reserve/reserve_release/capabilities/watch`）协调任一本地 LLM。provider 名
只住 harness 层（R8 豁免 `scripts/`），引擎核心不见 provider 名。

- `auto`：探已知口（strata:8080 / lmstudio:1234 / ollama:11434）取响应的一个；多个同时响 =
  显式拒（`provider_ambiguous`，要 `--provider` 点名，不静默选）；全不应 = `provider_unavailable`。
  LM Studio 只按 :1234 探测（app 在跑但 server 没起不算 auto 候选，避免与 Strata 歧义）；
  点名 `--provider=lmstudio` 时经 `lms` CLI 协调（app-only 也可用）。
- `none`：不协调任何 LLM，mode 强制 `off`（落 `mode_note`），窗口门禁/监视照跑。
- **能力探测是承重设计**：`reserve()` 逐 provider 探测、绝不假设。Strata 弹性是 **opt-in 启动
  参数**（`--vram-elastic` / 配置 `vram_elastic: true`），不是引擎极限：引擎未带弹性启动时
  `POST /v1/vram` 回 400（"VRAM needs an engine started with --vram-elastic"）→
  `reserve=unsupported`；带弹性启动的同一引擎回 200 ok（实测 2026-12-16，缩 2.08 s /
  收回 2.57 s，NVML 整卡 used −10.7 GiB，见 `reports/llm_providers/evaluation.md` D 节）→
  探测自动标 `supported`、同一套代码走弹性全程，两个方向都**零改码**
  （`tests/test_llm_providers.py` 钉住该性质）。LM Studio / Ollama 无运行期 VRAM 缩放 → 恒
  `unsupported`。
- **显式回落，不 die 不静默**（P1.4）：`--mode=elastic` 在不支持弹性的引擎上回落全卸载，落码
  `reserve_unsupported_fell_back`；引擎地板低于所请求 reserve 时落 `reserve_insufficient_fell_back`
  并回落。两者都进报告（`reserve_fell_back` / `mode_used`）与 stderr。
- 控制面（2026-12-15 实测）：Strata REST :8080（Bearer key，`/metrics /unload /load /v1/vram`）；
  LM Studio REST :1234 只推理，控制面 = `lms` CLI（`load/unload/ps`）；Ollama REST :11434
  （`/api/tags /api/ps`）+ `ollama stop` CLI（无 REST 卸载口，请求自动载回）。
- 启动期 VRAM 上限是另一条杠杆（`strata launch --set vram_reserve_mib=N`，引擎在 sizing 前扣减）：
  实测 256K 上下文下兑现（12 GiB 预留 → 引擎留 12407 MiB，146 tok/s；16 GiB → cache 地板 344 MiB，
  68 tok/s；16 GiB + `--mtp off` → 8.4 GiB 占用、引擎留 16513 MiB，67 tok/s），1M 上下文下被运行期
  分配顶穿（证据 `reports/llm_providers/`）。运行期 `/v1/vram` 与该启动期上限不同源。

### provider 泛化（`--provider=strata|lmstudio|ollama|auto|none`，默认 `auto`）

LLM 侧不再硬编码 Strata：窗口逻辑经 `scripts/harness/llm_providers.py` 的适配器契约
（`probe/unload/load/reserve/reserve_release/capabilities/watch`）协调任一本地 LLM。provider 名
只住 harness 层（R8 豁免 `scripts/`），引擎核心不见 provider 名。

- `auto`：探已知口（strata:8080 / lmstudio:1234 / ollama:11434）取响应的一个；多个同时响 =
  显式拒（`provider_ambiguous`，要 `--provider` 点名，不静默选）；全不应 = `provider_unavailable`。
  LM Studio 只按 :1234 探测（app 在跑但 server 没起不算 auto 候选，避免与 Strata 歧义）；
  点名 `--provider=lmstudio` 时经 `lms` CLI 协调（app-only 也可用）。
- `none`：不协调任何 LLM，mode 强制 `off`（落 `mode_note`），窗口门禁/监视照跑。
- **能力探测是承重设计**：`reserve()` 逐 provider 探测、绝不假设。Strata 弹性是 **opt-in 启动
  参数**（`--vram-elastic` / 配置 `vram_elastic: true`），不是引擎极限：引擎未带弹性启动时
  `POST /v1/vram` 回 400（"VRAM needs an engine started with --vram-elastic"）→
  `reserve=unsupported`；带弹性启动的同一引擎回 200 ok（实测 2026-12-16，缩 2.08 s /
  收回 2.57 s，NVML 整卡 used −10.7 GiB，见 `reports/llm_providers/evaluation.md` D 节）→
  探测自动标 `supported`、同一套代码走弹性全程，两个方向都**零改码**
  （`tests/test_llm_providers.py` 钉住该性质）。LM Studio / Ollama 无运行期 VRAM 缩放 → 恒
  `unsupported`。
- **显式回落，不 die 不静默**（P1.4）：`--mode=elastic` 在不支持弹性的引擎上回落全卸载，落码
  `reserve_unsupported_fell_back`；引擎地板低于所请求 reserve 时落 `reserve_insufficient_fell_back`
  并回落。两者都进报告（`reserve_fell_back` / `mode_used`）与 stderr。
- 控制面（2026-12-15 实测）：Strata REST :8080（Bearer key，`/metrics /unload /load /v1/vram`）；
  LM Studio REST :1234 只推理，控制面 = `lms` CLI（`load/unload/ps`）；Ollama REST :11434
  （`/api/tags /api/ps`）+ `ollama stop` CLI（无 REST 卸载口，请求自动载回）。
- 启动期 VRAM 上限是另一条杠杆（`strata launch --set vram_reserve_mib=N`，引擎在 sizing 前扣减）：
  实测 256K 上下文下兑现（12 GiB 预留 → 引擎留 12407 MiB，146 tok/s；16 GiB → cache 地板 344 MiB，
  68 tok/s；16 GiB + `--mtp off` → 8.4 GiB 占用、引擎留 16513 MiB，67 tok/s），1M 上下文下被运行期
  分配顶穿（证据 `reports/llm_providers/`）。运行期 `/v1/vram` 与该启动期上限不同源。

## 常驻服务的闲置让卡（serve 弹性，`neolab serve`）

常驻服务把权重装进会话后**一直占着卡**：别的程序（LLM 引擎、别的服务）要显存时无处可去。
让卡观察线程（`EngineAPI.start_yield_watch`，`server.main` 起、`on_shutdown` 收）在**空闲时**
把驻留让出去，让完由调用侧按需重装 —— 判据与阈值全在参数面，**不开环境变量**。

参数（`neolab serve` 与 `python -m neolab.core.server` 同一份，缺省即下表右列）：

| 参数 | 缺省 | 含义 |
| --- | --- | --- |
| `--yield on\|off` | `on` | 让卡总开关：`on` = 闲置/别家要卡时让出去；`off` = 权重常驻、从不让卡 |
| `--yield-idle-s N` | `60` | 闲置满这么多秒就让卡；`0` = 不看闲置，只按压力让 |
| `--yield-other-mib N` | `512` | 别家在**显存**上占走的量到阈值就让卡（baseline 在持有开始时刻取） |
| `--yield-poll-s N` | `1.0` | 观察轮询间隔秒（下限 `0.01`） |

非数字或越界 = **服务起不来**（`yield_knob_invalid`，退出码 2，stderr 一行），不静默按缺省跑。
非 cuda 设备不起观察（卡上没有可让的东西）。

判据顺序 = 严重度：`gpu_unreadable` > `idle` > `other_program_gpu` > `ram_low`。
三条纪律（FreeVideo §4 / plan §4.7 同形）：

- **无读数不持有**：读不到卡 = 立即让，不带看不见的口径硬撑；
- **baseline 在持有开始时刻取**（队列排空、会话有驻留的那一刻）—— 卡上的下降 = 别家拿走的；
- **让完必实测**：`EngineSession.yield_release` 走梯度（`keep_role(role, off)` → `unload`），
  再按**平台（3 s 停止上涨）/ 封顶（20 s）**口径落账，读不到 = 该轴 `false`，永不虚构。

**两轴同测，轴名一律 `vram` / `ram`**（2026-12-16）：实测表明同机争用卡在**内存**上而不是
显存（显存空着 21 GiB 而 LLM 仍掉到 3.97 tok/s，让卡后回到 61.56），所以让卡账两轴都记，
且轴名就叫 `vram` / `ram` —— 不再混用 host / 「内存」/「显存」多套词：

| 轴 | 字段 |
| --- | --- |
| 显存 | `vram_freed_mib` / `vram_free_mib_after` / `vram_recovered` |
| 内存 | `ram_freed_mib` / `ram_free_mib_after` / `ram_recovered` |

**两轴都平台才算两轴都还回来了**（任一轴封顶 = 该轴如实记 `false`）；只还一轴不假装两轴都好。

作业在飞（`queued` / `running`）= 不让卡也不评估，下一发排空再取 baseline。
每次让卡落进 `session.yield_ledger`（上限 20 条，含失败原因），经 `health` 的
`session.yield` 透出；当前生效口径在 `health.yield_watch`。

```
neolab serve --port 8765                                  # 缺省：闲置 60 s 就让卡
neolab serve --yield off                                  # 只持有，不让（独占机器时）
neolab serve --yield-idle-s 30 --yield-other-mib 1024     # 紧一点：与 LLM 引擎同机常驻
```

`health` 例（让卡口径 + 让卡账，两轴都在）：

```json
{"yield_watch": {"idle_limit_s": 60.0, "other_growth_mib": 512.0, "poll_s": 1.0},
 "session": {"yield": {"count": 1, "last": {"reason": "ram_low",
   "vram_freed_mib": 8, "vram_free_mib_after": 22641, "vram_recovered": true,
   "ram_freed_mib": 27171, "ram_free_mib_after": 28853, "ram_recovered": true,
   "seconds": 6.3}}}}
```
