> **中文**（本文，主档）· **English**: [engine_api.en.md](engine_api.en.md)

# 引擎 HTTP API

服务入口：`python -m neolab.core.server --host=127.0.0.1 --port=8765 --device=cuda --out=reports/engine`。
`neolab.core.api.EngineAPI` 是同一门面的进程内入口（冒烟脚本与测试直调 `api.run(payload)`）。

约定三条：

1. 校验在入队前完成（家族、能力位、模型路径、参数范围）。失败 = 显式 `EngineError`，直接 400，不进队列。
2. GPU 上作业串行执行；取消在步间生效。
3. 不静默降级：能力位不足、家族认不出、出图 nan/inf/平坦，一律显式失败。

本文只放**契约本身**：路由、CLI 入口与退出码、请求体、作业快照、错误码。机制与口径拆在二级文档里，
按需读：

| 二级文档 | 管什么 |
| --- | --- |
| [cli.md](cli.md) | CLI 参数面全表（flag 与请求体同一份契约字段）、两条腿怎么选 |
| [attn-backends.md](attn-backends.md) | 注意力后端 flex / flex_fused / sage / sol 的取舍与验收 |
| [lora.md](lora.md) | LoRA 注入（通用能力）与 LoRA 家族识别 |
| [families.md](families.md) | 家族识别（TE / VAE）、请求面插件、阶段机与角色契约、装载瞬态 |
| [model-index.md](model-index.md) | `list_models` 进程内 memo、模型取件与缺口清单 |
| [vram-window.md](vram-window.md) | 显存窗口、provider 泛化、常驻服务闲置让卡 |
| [session-reuse.md](session-reuse.md) | 会话复用（缓存键与动态显存调度）、预装载与就绪探测 |
| [observability.md](observability.md) | 逐段计时账、显存遥测、实时计时日志、出处内嵌 |
| [distill.md](distill.md) | 蒸馏 adapter（pi-H3）、DWD 像素精修档、VDN-H3 运行时补丁 |
| [video-modes.md](video-modes.md) | 锚点腿 / 参考腿权重口径、帧网格、产物 |
| [continuation.md](continuation.md) | 续接链（`continue_from`，E1 锚点原语） |
| [samples.md](samples.md) | 真机样例与实测性能账（逐步补齐） |
| [acceleration.md](acceleration.md) | 加速面测试用例与实测总结：每种加速方式的可复制命令 + 本机实测账 + 取舍结论 |

## 路由

| 方法 | 路径                           | 成功返回                                   |
| ---- | ------------------------------ | ------------------------------------------ |
| GET  | `/engine/health`               | `{ok, device, cuda, vram_free_mib, session, families, out_root, yield_watch}`（`out_root` = 产物根：客户端侧靠它定位 `metrics.png` / `artifacts` 落在哪台机器的哪条路径；`yield_watch` = 常驻让卡口径，`null` = 没起观察，见「常驻服务的闲置让卡」） |
| GET  | `/engine/manifest`             | 家族能力矩阵（UI 的能力真值）              |
| GET  | `/engine/models`               | `{models: [...]}` 模型索引（LoRA / TE / VAE 条目带 `engine_family`，见「LoRA 家族识别」「TE / VAE 家族识别」） |
| POST | `/engine/image/generate`       | 202 + 作业快照                             |
| POST | `/engine/image/batch`          | 202 + 作业快照（`kind="batch_image"`）：一作业承载 N 发（`prompts[]` 1..8），共享参数全批一致，逐发只有 `prompts[]` / `seeds[]` / `refs` 组；条件/采样/解码各一次装载、settle 一次（见「图像批」） |
| POST | `/engine/video/generate`       | 202 + 作业快照（`kind="video"`）           |
| POST | `/engine/video/batch`          | 202 + 作业快照（`kind="batch_video"`）：一作业承载 N 发（`prompts[]` 1..8），共享参数全批一致（进会话缓存键），`prompts[]` 为唯一逐发变化位；批路径 TE 一次编码全部、DiT 全程驻留、解码前只散一次、settle 一次（见「批量出片」） |
| GET  | `/engine/jobs`                 | `{jobs: [...]}` 按创建时间排序             |
| GET  | `/engine/jobs/{job_id}`        | 作业快照                                   |
| POST | `/engine/jobs/{job_id}/cancel` | 取消后的作业快照                           |
| POST | `/engine/session/load`         | 202 + 作业快照（`kind="preload"`）：预装载常驻会话（与生成同一条串行队列，见「预装载与就绪探测」） |
| POST | `/engine/session/unload`       | `{unloaded: true}` 释放常驻权重            |
| POST | `/engine/dry-run?kind=image\|video\|batch_video` | 入队前解析账（**不入队、不占显存、不读卡**）：与 generate 共用同一条解析链（`from_dict → resolve_* → validate*`），拒绝码与逐字消息一致；烧显存前先判家族 / 能力位 / 码制 / 采样配对 / 素材面 / 帧网格过不过 |
| GET  | `/engine/continuation/record` | `{record_id}` 成片名 → 续接记录 id（`null` = 没记录 / 已逐出；记录在盘上不在内存，引擎重启不影响，见「续接链」） |

## 命令行入口（`neolab`，agent 工具口径）

同一条契约的第二张脸：命令行**不新增能力**，只做参数装配、传输选择、作业轮询、退出码。
生成逻辑照旧经 `EngineAPI` 门面 / `/engine/*` 路由 —— 命令行出的一发与进程内直调、桌面端出的一样。
实现：`src/neolab/core/cli.py`（家族中立：不写家族名、不写角色词表，R1 守卫扫得到它）。

三种叫法（同一份 `cli.main`）：

| 形态 | 命令 | 前提 |
| --- | --- | --- |
| console script | `neolab image --prompt ...` | 装过包（`pip install -e .[gpu,test]`；`pyproject.toml` 新加 `[project.scripts]` 后要**重装一次**才出 exe） |
| 模块入口 | `python -m neolab.core image --prompt ...` | 包在 `sys.path` 上（editable 安装，或 `$env:PYTHONPATH='src'`） |
| 直跑文件 | `python src\neolab\core\cli.py image ...` | 同上（`python -m neolab.core.cli` 的平替） |

### 子命令

| 子命令 | 动作 | 本地（不给 `--base-url`） | 客户端（给 `--base-url`） |
| --- | --- | --- | --- |
| `image` / `video` | 入队 + 轮询到终态 | ✅ | ✅（`--detach` = 只入队即返回） |
| `plan [image\|video]` | 容量决策预览：dry_run 的解析账 + 逐条档位决策（与装载期同一套决策函数，只预测不拦请求；不装载不入队） | ✅（决策端读真实卡） | ❌ `plan_local_only` |
| `models` / `manifest` / `health` | 查询 | ✅ | ✅ |
| `models --gaps` | 清单缺口扫描（按家族汇总缺几项/缺多少 GB） | ✅ | ❌ `gaps_local_only` |
| `jobs` / `job` / `cancel` / `unload` | 常驻服务的作业与会话 | ❌ `client_mode_required` | ✅ |
| `download` | 模型取件（清单驱动本地下载：断点续传 + 校验 + 落位） | ✅（仅本地，不建 EngineAPI） | ❌（无 `--base-url`） |
| `provenance` | 读产物内嵌的 request（出处）：`--save` 落一份可直接喂回 `--request` 的请求体文件 | ✅（仅本地，不建 EngineAPI） | ❌（无 `--base-url`） |
| `knobs` | 旋钮全表：环境变量 + CLI 参数 + 缺省 + 本机实际值（一处看全；`--scope` 取一档、`--set-only` 只看设了的） | ✅（仅本地，不建 EngineAPI、不碰 GPU） | ❌（无 `--base-url`） |
| `preload` | 预装载家族权重进常驻会话（轮询到终态；`--detach` 只入队） | ✅（本机冷装载基准） | ✅（给常驻服务预热） |
| `serve` | 起引擎 HTTP 服务（转接 `server.main`，口径不变） | ✅ | — |

作业表与常驻会话活在**常驻服务进程**里：一次性进程看不见它，所以这四条显式要 `--base-url`。

### 输出与退出码

stdout **恒为一份 JSON**（一行；`--pretty` 缩进 2）；`--progress` 的进度行与诊断走 stderr；
`--traceback` 才把栈放进 `details.traceback`。信封头三项 = `command` / `transport` /（本地）`device`
与 `out_root`，或（客户端）`base_url`。

成功：

```json
{"command":"image","transport":"local","device":"cuda","out_root":"E:/studio/data/output",
 "ok":true,"job":{…作业快照…},"metrics":{…指标，与 /engine/jobs/{id} 逐字…},
  "artifacts":["E:/…png"],"wall_seconds":12.3}
```

被拒 / 作业失败 / 连不上（`code` 逐字透传引擎侧，不翻译）：

```json
{"command":"image","transport":"http","base_url":"http://127.0.0.1:8765",
 "ok":false,"code":"quant_file_mismatch","message":"…","details":{"form":"plain"}}
```

| 退出码 | 含义 |
| --- | --- |
| 0 | 成功（含 `--detach` 入队成功） |
| 2 | 入队前被拒：家族 / 能力位 / 码制 / 路径 / 参数越界 / CLI 参数自相矛盾（argparse 自身也是 2） |
| 3 | 作业终态 `failed` / `cancelled`：`code` 取快照的 `code`，缺则 `job_failed` / `job_cancelled` |
| 4 | `--timeout` 到点：**已对作业发取消**（`details.last_status` 给最后一眼） |
| 5 | 传输层失败：连不上 `engine_unreachable` / 响应体违约 `engine_response_invalid` |
| 130 | Ctrl-C：**已发取消** |
| 1 | 未预期异常（`code=internal`，`details.exception` 给异常名） |

## 请求体（`POST /engine/image/generate`）

| 字段               | 类型    | 默认     | 说明                                              |
| ------------------ | ------- | -------- | ------------------------------------------------- |
| `prompt`           | string  | 必填     | 空 = `request_invalid`                            |
| `family`           | string  | `"auto"` | `auto` = 由权重 header 反解家族                   |
| `negative`         | string  | `""`     | 需要家族 `negative_cfg=True`                      |
| `width` / `height` | int     | 1024/576 | 需满足家族 latent 对齐（否则 `size_not_aligned`） |
| `seed`             | int     | 0        |                                                   |
| `steps`            | int     | 25       | 1..150；UI 的出厂档看家族 `sampling.default_steps`（krea2 8 / qwen21 25 / minimax_h3 8） |
| `cfg`              | float   | 1.0      | 家族 `cfg_min..cfg_max` 内                        |
| `sampler`          | string  | `"euler"`| 必须在家族 `sampling.kernels` 内                  |
| `scheduler`        | string  | `"simple"`| 必须在家族 `sampling.schedulers` 内               |
| `shift`            | float   | null     | null = 家族出厂 shift                             |
| `models`           | dict    | `{}`     | role -> 相对模型文件名                            |
| `refs`             | list    | `[]`     | 参考图路径；需要 `edit_multi_ref=True`            |
| `ref_method`       | string  | `"index_timestep_zero"` |                             |
| `ref_resolution`   | int     | 1024     |                                                   |
| `lora`             | list    | `[]`     | `[{path, strength}]`，strength ∈ [-2,2]；需要 `lora=True` |
| `out_prefix`       | string  | `"engine"`| 产物文件名前缀                                   |
| `out_name`         | string  | `""`（空 = 默认名） | 显式产物文件名（2026-12-23）：只收纯文件名（路径分隔符 / 遍历 = `request_invalid`）；缺扩展名补默认名的；被占撞名递增 `_2`/`_3`——永不覆盖 |
| `check_determinism`| bool    | false    | 首步双前向逐位自检（出厂**关**：既往默认开 = 每发为自检多跑一次首步前向）。关掉不改任何数值轨迹，自证要显式传 `true` |
| `attn`             | string  | `""`（空 = 家族首个可用档） | 合法值在家族 `attn_modes` 内（qwen21 = `flex`/`segmented`；krea2 不消费 = 只 `flex`；minimax_h3 = `flex`/`flex_fused`/`sage`/`sol`，缺省取首个可用档 = **flex**（原生 SDPA；flex_fused 长序列未验收、sage 长序列数值回退，均显式选），见「注意力后端（flex / flex_fused / sage / sol）」） |
| `step_cache`       | string  | `"off"` | TeaCache 步间缓存档：合法值在家族 `step_cache_modes` 内（越表 = `step_cache_unsupported`）；`"tea"` 需阈值 > 0（请求与家族都给不出 = `step_cache_threshold_invalid`） |
| `step_cache_threshold` | float | 0.0 | 步间缓存阈值（0 = 落家族 `step_cache_default_threshold`；越高跳步越激进、越省但越糙） |
| `quant`            | string  | `"int8"` | DiT 装载档：合法值在家族 `quant_formats` 内（krea2 = `int8`/`fp8`/`nvfp4`，qwen21 = `int8`/`bf16`，minimax_h3 = `int8`/`int4`/`w4a8`/`w6a8`/`nvfp4`/`bf16`） |
| `residency`        | string  | `""`     | 条件塔驻留档（政策位，纯装载/驻留，不改数值）：`""` = 家族声明的默认档，`"off"`/`"cpu"`/`"vram"` = 显式要求；越表 = `residency_unsupported`。会话按显存余量自动降级（vram→cpu→off），**落档**在 `metrics.te_residency` |
| `dit_residency` | string | `""`   | 解码前 DiT 落档（同一套词表与同一条降级链）：`""` = `FamilySpec.dit_residency`；**落档**在 `metrics.dit_residency`，释放/常驻字节在 `dit_freed_bytes`，CPU 档的 pinned 缓冲字节在 `session.host_shadow_bytes` |

词表住在家族声明里，核心不写词表：`attn`/`quant` 越出家族声明 = `attn_unsupported` / `quant_unsupported`。
`quant` 与权重文件的码制形态也要吻合，形态的出处是 **header**（`registry.quant_form_of`：int8 码 + 层表 /
`.weight_scale` / `.weight_scale_2` / `.weight_s_rel`），文件名里那串标记只在 header 判不出形态时兜底，不参与家族判定；
不吻合 = `quant_file_mismatch`（details 带 `header_form`）。`int8`/`fp8`/`nvfp4` 是量化码直挂 GEMM，
`bf16` 是**无码制事实的 plain 件**专属档 —— 有码件请求它同样 `quant_file_mismatch`：码本来就能直挂，
反量化只是把尺寸翻倍换一次 bf16 前向。量化的目的就是省尺寸，能直挂就不展开。
`minimax_h3` 另支持显式 `w4a8` / `w6a8` 请求档；`int4` 保留为旧的分组量化总档，
三个 grouped header 形态都映射到它；显式档按 header 形态集合校验，允许原生 int8 伴层，不静默换档。
W4A8/W6A8 共用 `AsymW4A8Int8Layout`，逻辑宽度按 `s_rel` 分组数与 `group_size` 还原；`int4` 总档可挂 grouped/int8 混合文件，其他不匹配混合码制显式拒绝。
`nvfp4` 直挂要 Blackwell（sm_100+）的 fp4 核，非 Blackwell 卡请求它
= `quant_unsupported`（不静默反量化：12.1B 反量化成 bf16 是 24 GiB 级）。`nvfp4` 装载时装**激活侧现量化（W4A4）**
快路（`quant/mount.py:enable_nvfp4_activation_quant`，钉在 `aten.mm`/`addmm`/`linear`）：与 ComfyUI 的 nvfp4 前向
同口径，真机同尺寸 0.913 s/步（不装快路 8.93 s/步）。ComfyUI repack 的
`model.diffusion_model.` 前缀在签名、cfg 反解、装载三条路上同一条规则归一（全键同前缀才剥）。
装载瞬态与 `quant` 档无关（量化码全程直挂、不反量化），见"阶段机与角色契约"节的装载瞬态口径。

未知字段 = `request_field_unknown`（不忽略、不静默丢弃）。

## 作业快照

`id, request, status, stage, step, steps, family, created, started, finished, artifacts, metrics, code, error`

- `status`：`queued / running / succeeded / failed / cancelled`
- `stage`：`queued / load / condition / denoise / decode / done`
- 出图失败（`image_nonfinite`、`image_flat`、`internal`）落在快照的 `code`/`error`，不是 HTTP 状态码——生成是异步的。

`metrics` 关键字段：`family, grid, tokens, shift, quant, attn, sigmas, trajectory, step_seconds, mean_step_seconds,
first_step_bitwise, peak_bytes, condition_seconds, cond_cache_hit, stage_seconds, spans, timing_log, load_counts, promote_counts, residency,
te_freed_bytes, te_residency, te_pinned, dit_freed_bytes, dit_residency, dit_pinned,
dit_load_mode, te_load_mode, dit_resident_blocks, dit_total_blocks, image, png, png_bytes, latent_shape, lora, session`。
`session.stages` 是分阶段显存账，出图/出片同一份阶段名（见下节"阶段机与角色契约"）：
`dit_load / condition_load / condition / [lora_apply] / sampling / decode_load / decode`，
出片侧在 `sampling` 内额外一个 `streams`。旧阶段名 `sampling_load` / `stepN` 已废弃。
每条快照带 `t`（相对**这一发起点**的秒）：`metrics.stage_seconds` 就是相邻 `t` 的差分逐段墙钟
（同名阶段累加），采样期每 5 步的 `stepN` 刻度也进这张表。**"装载吃了多少秒"从此不靠推断。**
每发起点由 `session.start_job()` 归零（出图/出片入口调用）—— 常驻会话连发时阶段名会重复，
不归零就会把前一发的耗时并进后一发（实测到 `dit_load` 累到 300 s 的假账）。
`load_counts` = 本会话每角色装载次数（**跨发累积，不归零**：连发复用时第 2 发起应为 0 增量，
DiT 若每发 +1 就是"每发重读磁盘"的实证），
`promote_counts` = CPU 常驻升回卡上的次数，`residency` = 角色落档（`vram`/`cpu`）。

运行中快照即带部分账（监控页即时读数，不等上一发跑完）：每拍进度
`progress(stage, step, total[, seconds])`（第四位 = 本步墙钟，一步完成即给出）都把
`stage_seconds` / `spans` / `load_counts` / `promote_counts` / `residency` / `resident_bytes` /
`peak_bytes` 拷进 `job.metrics`（`api._publish_live`），`step_seconds` / `mean_step_seconds`
逐拍追加（`api._progress_cb`）。终态 metrics 由 runner 整份覆盖 —— 形状不变，只变给出的时机。

## 请求体（`POST /engine/video/generate`）

视频与出图是**两条独立契约**：`/engine/image/generate` 不接受视频家族（`capability_unsupported`），
反之亦然。字段集与出图**不共用**——视频没有 `cfg` 自由度、没有 `refs` 单列；`attn` 两边共有
（合法值看家族 `attn_modes`，minimax_h3 = `flex`/`sage`/`sol`，见「注意力后端（sage / sol）」）。

| 字段               | 类型   | 默认      | 说明                                                       |
| ------------------ | ------ | --------- | ---------------------------------------------------------- |
| `prompt`           | string | 必填      | 空 = `request_invalid`                                     |
| `family`           | string | `"auto"`  | `auto` = 由权重 header 反解家族                            |
| `negative`         | string | `""`      | H3 官方无负向分支 → 非空即 `capability_unsupported`        |
| `width` / `height` | int    | 480 / 256 | 需满足家族 latent 对齐（`size_not_aligned`）               |
| `frames`           | int    | 22        | 解码帧数，`17n+5` 网格；越出家族时长窗 = `frames_invalid`  |
| `fps`              | int    | 24        | 只写进容器，不改采样（1..240）                             |
| `seed`             | int    | 0         |                                                            |
| `steps`            | int    | 20        | 1..150；8 步只对 turbo 权重或加 LoRA 成立；带蒸馏 adapter 只收 2/4（见「蒸馏 adapter」） |
| `cfg`              | float  | 1.0       | H3 窗口 `[1.0, 1.0]`，越界 = `cfg_out_of_range`            |
| `sampler`          | string | `"euler"` | 必须在家族 `sampling.kernels` 内                           |
| `scheduler`        | string | `"simple"`| 必须在家族 `sampling.schedulers` 内（H3 另有 `pi_flow`：蒸馏 adapter 专用少步格） |
| `shift`            | float  | null      | null = 家族 `video_sampling.shift_video`（H3 是 12.0）     |
| `models`           | dict   | `{}`      | role -> 相对模型文件名（`dit/te/video_vae/audio_vae/tae/upscaler/lora/adapter`） |
| `lora`             | list   | `[]`      | 需要 `lora=True`                                           |
| `quant`            | string | `"int8"`  | DiT 装载档：合法值在家族 `quant_formats` 内（H3 = `int8`/`int4`/`w4a8`/`w6a8`/`nvfp4`/`bf16`；码档 = 码直挂 GEMM，`bf16` = 无码制事实的 plain 件档 —— 有码件请求它 = `quant_file_mismatch`，不反量化） |
| `attn`             | string | `""`（空 = 家族首个可用档） | 注意力实现：合法值在家族 `attn_modes` 内（minimax_h3 = `flex`/`flex_fused`/`sage`/`sol`，缺省 = **flex**；flex_fused 长序列未验收、sage 长序列数值回退，均显式选），见「注意力后端（flex / flex_fused / sage / sol）」；越表 = `attn_unsupported`） |
| `tae`              | bool   | false     | taeh3 预览解码（跳过视频 VAE），需要 `tae_preview=True`；`false` 时解码阶段不装 TAE 角色 |
| `upscale`          | float  | 0.0       | latent 空间上采样倍数，需要 `latent_upscale=True`；`0` = 不升且不装上采样角色，负数 = `request_invalid` |
| `two_pass`         | bool   | false     | 两遍精修（首遍目标/2 画布 -> 2x latent 上采样 -> 重噪 -> N 步精修 @目标），需要 `capabilities.two_pass=True`（H3 唯一）；v1 路线 = `scheduler=simple` + 首遍 steps=8 + 目标画布 %64==0 + 无视频/音频参考 + 不接 continuation（家族 `check_two_pass_route` 执法，拒 = `request_invalid` / `capability_unsupported`） |
| `audio`            | bool   | true      | 双流家族必须出音轨（`audio=False` 无意义）                 |
| `first_frame`      | string | `""`      | 首帧锚点（i2v / fl2v），需要 `keyframe_anchors=True`       |
| `last_frame`       | string | `""`      | 尾帧锚点（l2v / fl2v），同上                               |
| `keyframe_noise`   | float  | 0.999     | 锚点噪声档（官方钉 t=0.999，随快照落盘）                   |
| `ref_images`       | list   | `[]`      | ≤9；需要 `references=True` + `ref_images=True`                  |
| `ref_videos`       | list   | `[]`      | ≤3，第一个即源视频；需要 `references=True` + `ref_videos=True`  |
| `ref_audios`       | list   | `[]`      | ≤3；需要 `references=True` + `ref_audios=True`，必须伴随图/视频 |
| `out_prefix`       | string | `"engine"`| 产物文件名前缀                                             |
| `out_name`         | string | `""`（空 = 默认名） | 显式产物文件名（口径同出图请求 `out_name`：纯文件名、缺扩展名补齐、被占递增——永不覆盖） |
| `check_determinism`| bool   | false     | 首步双前向逐位自检（出厂关，口径同出图请求）              |
| `step_cache`       | string | `"off"`   | TeaCache 步间缓存档：合法值在家族 `step_cache_modes` 内（越表 = `step_cache_unsupported`；与出图请求同一条词表口径） |
| `step_cache_threshold` | float | 0.0   | 步间缓存阈值（0 = 落家族 `step_cache_default_threshold`；越高跳步越激进、越省但越糙） |
| `plato_key`        | string | `""`      | Plato Keys donor TE 投影标定 key（见下「Plato Keys donor 投影」；需 `plato_keys=True`，越能力位 = `plato_unsupported`） |
| `continue_from`    | string | `""`      | 续接源：记录 id（64-hex）或成片 mp4 路径（引擎算媒体包哈希得 id）；需要 `capabilities.continuation`（见下「续接链」） |
| `chain_id`         | string | `""`      | 链标识（Studio 一键链编排）：同一条链各段共用，进出处与任务账本 `request_json`，引擎只透传落账不解释语义 |
| `hide_tail`        | bool   | false     | 多生成 17 帧（一个帧网格单元）再丢尾 —— 段末不让模型「跑飞」；只对 continuation 发有意义（链段头被钉扎，尾是自由发挥区）；采样按 `frames+17` 走，输出与记录尾只取保留区 |

未知字段 = `request_field_unknown`。参考面拆两条能力位：锚点走 `keyframe_anchors`（已验收），
全参考走 `references`（需要 TE 视觉塔）——请求带参考而家族没验收 = 显式失败，**不静默丢参考**。

### 图像批（`POST /engine/image/batch`）

一作业承载 N 发（`prompts[]` 1..8）：请求体与单发出图**同形**，只把 `prompt` 换成
`prompts`（字符串数组），可选 `seeds`（逐发种子，长度 = `prompts` 数；缺省全批用 `seed`）。
`prompt` 与 `prompts` 互斥——给了 `prompts` 时 `prompt` 必须为空（`request_invalid`）；
空 `prompts` = `request_invalid`；超 8 发 = `batch_prompts_overflow`。

**逐发参考面**：`refs` 收 `list[str]`（全批共享）或 `list[list[str]]`（逐发组，长度 = `prompts` 数）；
逐发组由 `image_shot_request` 逐发取用。参考不进会话缓存键。

**共享参数全批一致**：family / models / quant / attn / lora / 几何进会话缓存键，差一条整会话逐出重读；
`prompts[]` / `seeds[]` / `refs` 是逐发变化位。画幅批内一致是调用方纪律。

**批路径编排**（`core/batch.py` 的 `BatchRunner`，按媒体分派）：条件批 → 采样批
（逐条 `prepare_latent + sample`，潜变量住宿主，LoRA / 插件批级 apply/release 一次）→
解码批（逐条 `spec.decode` → 有限 / 非平坦判据 → PNG 写盘）→ settle 一次。
逐条判据独立（一败记 error 不砸整批）；采样硬错（OOM / 取消）掀整批。
响应 metrics 顶层给 `family / media / count / succeeded / failed` 与 `shots[]`
（每发 `png / image / error / steps`），`artifacts` 为 PNG扁平列表。
`dry_run` / `plan` 支持 `kind=batch_image`。

### 批量出片（`POST /engine/video/batch`）

一作业承载 N 发（`prompts[]` 1..8）：请求体与单发视频**同形**，只把 `prompt` 换成
`prompts`（字符串数组），可选 `seeds`（逐发种子，长度 = `prompts` 数；缺省全批用 `seed`）。
`prompt` 与 `prompts` 互斥——给了 `prompts` 时 `prompt` 必须为空（`request_invalid`）；
空 `prompts` = `request_invalid`；超 8 发 = `batch_prompts_overflow`（拆批不囤队列）。

**逐段首尾帧**（故事板：上一段尾帧 ≈ 下一段首帧，或每段各自关键帧）：可选 `first_frames[]` /
`last_frames[]`（长度 = `prompts` 数），给了则逐发取用（空串 = 该发无此锚点）；缺省全批用共享
`first_frame` / `last_frame`。锚点是媒体路径、**不进会话缓存键**（不逐出），逐段锚点各自进该发
条件编码与家族条件缓存键（磁盘 embeds / 会话条件缓存）。

**逐段参考面**：`ref_images` / `ref_videos` / `ref_audios` 收 `list[str]`（全批共享，与单发同形）
或 `list[list[str]]`（逐发组，长度 = `prompts` 数）。逐发组逐发取用；上限 / 空判在 `validate_video`
逐组查（嵌套感知——逐发上限不拿发数顶替）。参考同样不进会话缓存键。

**共享参数全批一致**：family / models / quant / attn / lora / 几何 / frames
进会话缓存键（`session.cache_key`），差一条整会话逐出重读；`prompts[]`（与可选 `seeds[]` /
`first_frames[]` / `last_frames[]` / 嵌套参考面）是逐发变化位。画幅 / 帧数批内一致是调用方纪律
（故事板天然如此；几何进条件缓存键与流式余量判据）。

**继续记录**：批内每镜写 mp4 后调用家族 `save_continuation`，逐镜存内容寻址记录并接力 prev；
只有最后一镜拼 `chain_full`（artifacts 附加），中间镜跳过拼接避免 O(N²)。`batch_video` 暂不支持
`continue_from` Continuation 生成（显式 `capability_unsupported`，改单发作业）。

**分组批（异构扩展）**：请求体也可写成 `{"groups": [<完整批量视频请求>, ...]}`（顶层只认
`groups` 一个键，多出字段 = `request_field_unknown`；嵌套 `groups` 同样拒）。每组独立
`from_dict → resolve_video_request → validate_video`（入队前全组校验，缺件 / 能力不足 = 400 不排队），
执行时按组顺序各走一次 BatchRunner：组内仍是一次装载 + 一次 settle，组间按会话缓存键自然分开。
作业 `family="mixed"`、`steps` = 全部分组「镜数 × 步数」之和；响应 metrics 顶层给
`count / succeeded / failed / peak_bytes / settle_seconds` 聚合与 `groups[]`（每组 family +
完整 metrics），`artifacts` 为各组产物扁平列表。任一组采样硬错 / 取消 = 整作业失败；
解码逐条判据仍在组内独立。`dry_run` / `plan` 对分组 Payload 返回每组解析视图
（plan 的 `decisions` 同序成列表）。

**批路径编排**（`core/batch.py` 的 `BatchRunner`，与单发共用会话与家族钩子，只编排不同）：
- **条件批**：条件角色装一次（TE 升回/装载只付一次）→ 逐条调家族 `condition` 钩子 →
  家族条件缓存（磁盘 embeds / 会话条件缓存）逐条写满 → 条件塔按 `te_residency` 落档一次；
- **采样批**：DiT 装一次、全程驻留（批内不散）→ 逐条 `prepare_streams + sample_streams`、
  潜变量落宿主 → LoRA / 插件批级 apply / release 一次；
- **解码批**：解码前 DiT 只散一次（`dit_residency`）→ VAE 装一次 → 逐条解码写盘；
- **settle 一次**：批末尾统一交还缓存池，批内不发不清池。

逐条判据独立：解码段一败记 `error` 不砸整批；采样段硬错（OOM / 取消）掀整批。
取消整批生效（步间生效，与单发同口径）。产物 metrics 带 `batch=true` / `count` /
`succeeded` / `failed` / `shots[]`（逐发 mp4 + video 判据 + error）与 `te_residency` /
`dit_residency` / `load_counts` / `promote_counts` / `settle_seconds`（批优化证据）。

## 错误码 -> HTTP

`job_not_found` -> 404，其余 -> 400，响应体 `{"error": {"code", "message", "details"}}`
（`details` 是结构化补充，只在错误带的时候出现，例如 `vram_oom` 给 `context` / `probe`
（实时显存账）/ `memory_summary_tail`，`quant_file_mismatch` 给 `markers` / `file`；
作业快照同名字段落盘）。

| code                      | 触发点                                   |
| ------------------------- | ---------------------------------------- |
| `request_invalid`         | prompt 空、steps 越界、参考路径为空、adapter 配对违规（steps/scheduler/shift/refs 任一）、DWD × upscale/tae（D7） |
| `request_field_unknown`   | 请求体出现契约外字段                     |
| `family_unsupported`      | 请求家族与权重家族不一致、家族未注册     |
| `family_ambiguous`        | `auto` 反解命中多个家族                  |
| `sampler_unsupported`     | sampler 不在家族 kernels 内              |
| `scheduler_unsupported`   | scheduler 不在家族 schedulers 内         |
| `kernel_unsupported`      | 采样核心未实现该 kernel                  |
| `attn_unsupported`        | `attn` 越出家族 `attn_modes` 声明，或请求可选核（sage/sol）而环境不可用（details 带原因） |
| `step_cache_unsupported`  | `step_cache` 越出家族 `step_cache_modes` 声明      |
| `step_cache_threshold_invalid` | 要 `tea` 档而请求与家族都给不出 >0 阈值（不静默跑满步） |
| `plato_unsupported`       | 请求带 `plato_key` 而家族未验收 `plato_keys` 能力位 |
| `plato_key_missing`       | plato_key 文件找不到（消息列全部解析候选）        |
| `plato_key_invalid`       | key schema 非 ridge / key 与 donor 的 d_source 不合 / 纯文本 key 遇视觉块（锚点、参考） |
| `plato_donor_missing`     | plato key 元数据未记录 donor 路径，或记录处（相对 = 模型根相对、绝对 = 原样）本机没件 |
| `cfg_out_of_range`        | cfg 越出家族区间                         |
| `capability_unsupported`  | 负 prompt / CFG / 多参考 / LoRA 能力位不足|
| `size_not_aligned`        | 尺寸不满足 latent 对齐                   |
| `latent_grid_indivisible` | latent 网格无法被家族 patch 整除         |
| `frames_invalid`          | 视频帧数越出家族时长窗（`17n+5` 网格）    |
| `refs_limit`              | 参考面数量越出上限（图 ≤9 / 视频 ≤3 / 音频 ≤3） |
| `quant_unsupported`       | `quant` 越出家族 `quant_formats` 声明      |
| `quant_file_mismatch`     | `quant` 档与权重文件的 header 码制形态不吻合（`registry.quant_form_of`）|
| `vram_oom`                | 运行期 CUDA OOM（装载/采样/解码任一段；`details` 给 `probe` + `memory_summary_tail`，完整卸载不落半截会话）|
| `anchor_not_found`        | 首/尾帧锚点图像文件不存在                |
| `anchor_invalid`          | 锚点图像尺寸非法或位置不是 first/last    |
| `continuation_invalid`    | 续接记录拒存（id 非 64-hex / 无张量 / 非浮点 / 含非有限值 / metadata 不可序列化 / 超 64 MiB）或记录缺潜变量网格 |
| `continuation_missing`    | 续接源记录不存在 / 源成片不在盘上（`continue_from` 读侧） |
| `continuation_unsupported`| 家族侧续接能力闸（`capabilities.continuation` 家族内再拒） |
| `ref_image_invalid`       | 参考图缺失/尺寸非法/宽高比越出 1:4..4:1  |
| `te_required`             | embeds 缓存缺失且 TE 未装载（无法编码）  |
| `decode_failed`           | 视频/音频 VAE（或 TAE）解码抛错          |
| `video_nonfinite`         | 出片含 nan/inf                           |
| `video_flat`              | 出片平坦（最大通道 std < 1e-3）          |
| `video_static`            | 出片逐帧全等（运动量 < 1e-5）            |
| `audio_silent`            | 音轨逐样本全零（要求出音轨时）           |
| `model_role_unknown`      | `models` 里出现家族没有的 role           |
| `model_not_found`         | 角色对应的文件不存在（`details.catalog` 带取件指引） |
| `model_required`          | 家族必需 role 未提供（`details.catalog` 带取件指引） |
| `steps_invalid`           | sigma 表步数 < 1                         |
| `streams_empty`           | 多流采样没有流                           |
| `streams_mismatch`        | 流数量与 sigma 表/速度场数量不一致       |
| `streams_steps_mismatch`  | 各流 sigma 表步数不一致                  |
| `sigmas_empty`            | sigma 表少于 2 项（缺末端 0）            |
| `job_not_found`           | 查询/取消不存在的 job_id（404）          |
| `job_cancelled`           | 步间取消（落在作业快照）                 |
| `image_nonfinite`         | 出图含 nan/inf                           |
| `image_flat`              | 出图平坦（最大通道 std < 1e-3）          |
| `lora_entry_invalid`      | `lora` 条目不是 dict                   |
| `lora_field_unknown`      | `lora` 条目出现 `path`/`strength` 之外的字段 |
| `lora_not_found`          | LoRA 文件不存在或缺 `path`             |
| `lora_strength_invalid`   | `strength` 越出 [-2, 2] 或非数值       |
| `lora_key_unmapped`       | LoRA 键映射不到基座权重                |
| `lora_target_unsupported` | 目标层不在注入白名单（含 gate_up 拆分越界） |
| `lora_rank_mismatch`      | 同一基座权重的 A/B rank 不一致         |
| `lora_shape_mismatch`     | A/B 与基座权重形状不吻合（LoKr = `kron(w1,w2)` 的行列不吻合） |
| `lora_form_unsupported`   | LoKr 形态不在注入契约里（`lokr_t2` Tucker / `lokr_factor` / 部件不成对） |
| `lora_family_unsupported` | LoRA 键签名无匹配家族（识别出口，见「LoRA 家族识别」） |
| `lora_family_ambiguous`   | LoRA 键同时命中多个家族，需显式指定目标家族 |
| `adapter_family_unsupported` | adapter 键签名无匹配家族（识别出口，见「蒸馏 adapter」） |
| `adapter_family_ambiguous`   | adapter 键同时命中多个家族，需显式指定目标家族 |
| `adapter_unsupported`     | adapter 文件不是 pi-H3 原生名形态（键集/格式校验，见「蒸馏 adapter」） |
| `adapter_keys_mismatch`   | adapter 键集与期望不符（缺键 = 半截，多键 = 未验收形态；DWD 变体走 456 键固定集 + 块键正则） |
| `adapter_shape_mismatch`  | adapter 与骨架/内置键形表不吻合（典型 = 标准骨架配 pruned adapter；DWD 新建模块键形不符） |
| `adapter_base_not_pruned` | 带 adapter 的请求基座不是 pruned 档（需 `adaln_t_table` + rank-8 AdaLN） |
| `dwd_incomplete`          | DWD 解码半缺（末步捕获 features 或 refiner 其一不在——钩子未挂/已被清） |
| `dwd_geometry_mismatch`   | DWD 解码像素几何 ≠ 请求（token 网格/帧数/分辨率闭环破） |
| `te_family_unsupported`   | TE 形状签名无匹配家族（识别出口，见「TE / VAE 家族识别」） |
| `te_family_ambiguous`     | TE 形状同时命中多个家族，需显式指定目标家族 |
| `vae_family_unsupported`  | VAE 形状签名无匹配家族（识别出口） |
| `vae_family_ambiguous`    | VAE 形状同时命中多个家族，需显式指定目标家族 |
| `component_family_mismatch` | 解析出的 TE/VAE 不是本族的解剖（解析期执法，details 带 `role`/`family`/`detected`） |
| `catalog_unavailable`     | 清单缺失/损坏（取件与 `models --gaps` 拒绝瞎猜） |
| `not_in_catalog`          | `download` 的家族/角色不在清单里          |
| `catalog_invalid_dest`    | 清单落点越出模型根或不在该角色的解析目录里 |
| `source_invalid`          | `--source` 越出 modelscope/huggingface    |
| `http_error`              | 源返回 4xx（除 408/429），不重试；401/403 带 token 提示 |
| `download_source_unreachable` | 网络类失败重试耗尽（CLI 退出码 5），带代理/镜像提示 |
| `checksum_mismatch`       | sha256 与清单 pin 不吻合（`.part` 改名 `.bad` 保留现场） |
| `disk_full`               | 磁盘剩余空间不足（总大小已知才对账，留 512MB 余量） |
| `acquire_disabled`        | `NEO_NO_ACQUIRE=1` 取件总开关关           |
| `gaps_local_only`         | `models --gaps` 给了 `--base-url`（远程路径对不了本地模型根） |

## Studio 不支持节点清单

`manifest()` 里的 `nodes_unsupported` 是引擎 v1 明确不接的 ComfyUI 节点（合并 checkpoint、LoRA
加载、ControlNet、TAESD、tiled 编解码、放大/高清修复等）。Studio 侧的翻译表命中即报
`node_unsupported`，引擎不接、也不悄悄丢掉该节点。
