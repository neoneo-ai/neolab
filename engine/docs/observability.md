# 计时、遥测与出处

> 从 [`engine_api.md`](engine_api.md) 拆出的二级文档：`engine_api.md` 只留 HTTP / CLI 契约本身。
> 本文是中文主档；英文镜像在同目录 `<name>.en.md`。

### 逐段计时账（`spans` 与 `timings.jsonl`）

`metrics.stage_seconds` 是"快照与快照之间"的差分，**释放角色 / 清缓存池**这两段以前落在
"墙钟 − 阶段和"的残差里。本版起阶段机在边界上直接打 span，出图/出片同一份名字：

| span | 含义 |
| --- | --- |
| `load.dit_load` / `load.condition_load` / `load.decode_load` | 该组角色的装载墙钟 |
| `condition` | 家族 `condition`（TE 编码 + 参考图预处理） |
| `release.te` | 按 `te_residency` 安置条件塔（卸 / 落 CPU / 留卡） |
| `lora.apply` / `lora.release` | LoRA 挂 / 卸（只有请求带 LoRA 时出现） |
| `sampling` | 采样段（与 `stage_seconds.sampling` 同口径） |
| `release.dit` | 解码前按 `dit_residency` 安置 DiT |
| `trim.pool` | 解码前清缓存池（`session.trim_pool`） |
| `decode` | 解码段 |

- 形状：`metrics.spans = [{"name": "...", "seconds": 0.0}, ...]`，**按发生顺序追加**；
  异常段也记（失败的那一发看得见"卡在哪一段"），同名段不去重（逐步 / 逐次都留着）。
- 落盘：每发作业在 `<out_root>/timings.jsonl` 追加一行 —— `NEO_TIMING_LOG` 显式给就落那份，
  路径回写进 `metrics.timing_log`（监控页把它原样显示出来）。
  一行 = `at / job / kind / family / wall_seconds / condition_seconds / mean_step_seconds /
  step_seconds / settle_seconds / stage_seconds / spans / peak_bytes / load_counts /
  promote_counts / resident_bytes / request(形状)`。
- **不记提示词正文、参考图路径、LoRA 文件名**：账本要小、要能整份贴出来；完整 request 内嵌在产物元数据里（见「出处内嵌」）。
- 写失败只落一条 warning，作业照常成功（账本是账，不是产物）；`timing.py` 只 import 标准库，
  不拖 GPU 库进启动链。

### 逐窗口显存遥测（`NEO_VRAM_TELEMETRY=1`，默认关，`core/vram_telemetry.py`）

一发作业 = 一个遥测窗口（`api` 的执行体整段包裹：执行 → settle），0.5 s 后台线程**只采数、
零政策**（不拦、不降档、不碰分配）。报告进 `metrics.vram_telemetry`（`--brief` 剔除）+ 追加
一行 `<out_root>/telemetry.jsonl` 账本（`NEO_TELEMETRY_LOG` 可覆盖落点；写失败只 warn）。

- 账目：驱动空闲 min/max 与总量、分配器采样峰值与 `peak_*`/重试/OOM 计数、WDDM local/nonlocal
  预算与用量（峰值 / 预算变化数 / 超预算采样数；仅 Windows，读不到 = `status="unavailable"`
  其余账照常）、宿主 commit/物理可用 min、进程工作集峰值与缺页差。
- 读数口径 = **原始** `torch.cuda.mem_get_info` 物理真值（不走 `NEO_VRAM_SIM_MIB` 钳制 ——
  模拟旋钮是决策端的，遥测记真实物理）；任何一路读失败进 `errors`（封顶 8 条、去重），
  窗口照常收口 —— 遥测永不砸作业。
- 用途：`STREAM_MARGIN_MIB` / partial K 预算初值的实测标定、Tier C 基线与 doctor 的前提数据
  （借 FreeVideo `sampling_memory.py` 的模式，Apache-2.0，按本仓风格自实现）。

### 实时计时日志（stderr，`core/perflog.py`）

`spans` / `timings.jsonl` 是**事后**账本；定位"这一发慢在哪一段"不该先跑完再开 JSON。
`perflog.PerfLog` 把同一本账**实时**打到 stderr（stdout 恒为一份 JSON 的口径不变），
阶段一收尾就落一行；关键策略决策与资源占用走同一条通道：

```
[neolab] job=<id> stage=<分段名> seconds=<本段墙钟> peak_mib=<打点时显存峰值> t=<相对起点秒>s
[neolab] job=<id> stage=<分段名> resources alloc_mib=... reserved_mib=... free_mib=... peak_mib=... t=...s
[neolab] job=<id> strategy=<决策名> <k>=<v> ... t=<相对起点秒>s
```

- 行协议与 CLI `--progress` 同一条通道、同一 `[neolab]` 前缀；整行一次 write+flush，
  多线程（服务进程的队列线程 / aiohttp 事件循环）不交错。值为 None 的键跳过
  （判据缺席 ≠ 判据为 0）。
- `stage=` 名字与 `spans` 同一本账：阶段机边界段（`load.dit_load` / `condition` / `sampling` /
  `decode` / `settle` ...）、媒体核心的后处理段（`post.write_mp4` / `post.save_latents` /
  `post.video_stats` ...）、家族内部段（`family.load.te` / `family.condition.text_embeds` /
  `family.decode.video_vae` / ...，家族经 `timing.span(options|assets, "<名>")` 打）。
  `Timing(perf=...)` 每记一段 span 同步镜像一行 —— 账本与日志是同一本账的两个出口。
- 作业级行：`job.start`（带 `queue=` 排队秒与 kind/family/quant/attn，t0 对齐入队时刻）、
  `job.done`（整发墙钟 + family/steps/frames）、`job.failed`（错误码 + 一句话）。
- **策略行**（`strategy=<决策名>`，不带 seconds）：关键决策当场落一行，"为什么走这条路"
  不必事后翻账本 ——

  | 决策 | 行上的键 |
  | --- | --- |
  | `load_mode` 流式档判定 | `role` / `mode=resident\|block_stream` / `source=env\|auto\|no-cuda\|est-failed` / 判据的数 `est_mib` / `margin_mib` / `usable_mib` |
  | `partial_rebalance` partial 常驻重夹 | `role` / `budget_mib`（可用 − 余量）/ `resident_blocks` / `total_blocks` |
  | `residency` 驻留落地 | `role` / `want` / `mode`（不一致 = 本发真降级，另带 `room_mib` / `need_mib`）/ `freed_gib` / `pinned` |
  | `budget` 显存预算预估 | `tier` / `predicted_mib` / `usable_mib` / `over_mib` |
  | `session_reuse` 会话复用 | `roles`（整组角色都没重读磁盘才落） |
  | `promote` CPU 常驻升回 | `role` / `pinned` |
  | `fragment_guard` / `pool_trim` | 真触发才落：`note` + 判据的数（缓存块 / 峰值 / 池占比） |
  | `cond_cache` 条件缓存命中 | `hit=True` |

- **资源行**（`stage=<分段名> resources`）：阶段边界上的占用账 —— `alloc_mib` / `reserved_mib` /
  `free_mib` / `peak_mib`；有宿主驻留时另带 `cpu_resident_mib` / `host_shadow_mib`。
  全零账（无卡会话）不落行。
- 开关：`NEO_PERF_LOG=0|false|off|no` 关掉（默认开）；关掉时零 stderr 输出。
  写失败（流坏了）落一条 warning 后静默，不砸作业。
- HTTP 服务（`neolab serve`）另有一条**每请求访问行**（aiohttp 中间件）：
  `[neolab] http <METHOD> <path> status=<n> [<ms>]`；`/engine/health` 高频探测不进日志。

### 出处内嵌（`core/provenance.py`：request 进产物元数据）

产物旁**不再有 sidecar `.json`**（已退役）：完整 request 内嵌进产物自己，分享 / 复跑 / 管理
都只围着一份文件转；metrics 走易失账本（响应 JSON / 作业快照 / `timings.jsonl` / stderr
perflog），不进产物。

- 键名 `neolab`，值 = 紧凑 JSON 信封 `{"v": 1, "request": {...}}`（request 即 `req.to_dict()` 原样）；
- 载体：PNG = zTXt/iTXt 文本 chunk（PIL `PngInfo` 写入、`Image.open().text` 读回）；
  MP4 = moov/udta 下的 `uuid` user-data box（PyAV 容器元数据只读，走盒级后处理注入；
  注入要求 moov 是最后一个盒 = pyav 默认布局，否则放弃并 warning、产物照常）；
- 读回：`provenance.read_request(path)` → 信封 dict（读不出 / 没嵌过 = None，永不抛）；
- CLI 入口：`neolab image/video --from <产物>` 复跑（打底腿，逐字段 flag 覆盖；与
  `--request`/`--request-json` 互斥，读不出 = `request_invalid` 显式拒）；
  `neolab provenance <产物> [--save r.json]` 检视/导出 —— 落的文件与 `--request` 同一契约，
  导出与回放闭环；
- 内嵌失败只落 warning 不砸作业（出处是附加不是产物 —— 与计时账本同一条纪律）；内嵌不改
  像素/帧：PNG 与不内嵌版解码逐位同，同 request 产物仍逐位确定（确定性判据不受影响）。
