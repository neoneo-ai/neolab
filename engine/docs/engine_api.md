> **中文**（本文，主档）· **English**: [engine_api.en.md](engine_api.en.md)

# 引擎 HTTP API

服务入口：`python -m neolab.core.server --host=127.0.0.1 --port=8765 --device=cuda --out=reports/engine`。
`neolab.core.api.EngineAPI` 是同一门面的进程内入口（冒烟脚本与测试直调 `api.run(payload)`）。

约定三条：

1. 校验在入队前完成（家族、能力位、模型路径、参数范围）。失败 = 显式 `EngineError`，直接 400，不进队列。
2. GPU 上作业串行执行；取消在步间生效。
3. 不静默降级：能力位不足、家族认不出、出图 nan/inf/平坦，一律显式失败。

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

### 参数面（flag 与请求体是同一份契约字段）

- 请求体打底腿（三选一，**互斥**）：`--from 产物`（产物内嵌的出处，见「出处内嵌」）、
  `--request body.json`（`-` = stdin）、`--request-json '{…}'`；逐字段 flag 覆盖任何打底腿
  （**flag 是显式意图**）。CLI 在入队前先过一遍 `schema.from_dict`，
  本地/客户端两条传输腿共用同一份执法（客户端模式不发垃圾）。
- 生成通用：`--prompt` `--negative` `--family` `--size 1024x576` `--seed` `--steps` `--cfg`
  `--sampler` `--scheduler` `--shift` `--model 角色=名`（可重复）`--lora 路径[:强度]`（可重复，
  按**最后一个**冒号切强度，Windows 盘符不碎）`--out-prefix` `--out-name` `--quant` `--check-determinism`。
- `--dit` `--te` `--vae` 是**公共角色简写位**，等价 `--model 角色=路径`；两处同写同一角色时
  **简写位赢**。家族专有角色（`video_vae` `audio_vae` `tae` `upscaler` `first_frame_vae` `adapter`
  `vdn_stage`）没有简写位，一律走 `--model`；合法角色看该家族 `manifest` 的 `roles`，越角色表 =
  引擎侧显式拒（`model_role_unknown`）。`vdn_stage` 是**目录角色**（解析对象 = 官方发布目录，
  `resolve_model` 收 is_dir；相对名只在角色目录直挂候选里找）。
- 出图与出片共有：`--attn`（注意力实现，合法值看该家族 `attn_modes`）、
  `--step-cache` / `--step-cache-threshold`（TeaCache 步间缓存，合法值看该家族
  `step_cache_modes`；阈值 0 = 落家族默认档）。
   出图另有：`--ref`（可重复）`--ref-method` `--ref-resolution` `--residency`
   `--dit-residency`。出片另有：`--frames` `--fps` `--tae` `--upscale` `--two-pass`
   （两遍精修，需 `capabilities.two_pass`；v1 路线 `simple` / 首遍 8 步 / 目标画布 %64，
   路线执法住家族 `check_two_pass_route`）`--no-audio`
  `--first-frame` `--last-frame` `--keyframe-noise` `--ref-image/--ref-video/--ref-audio`（各自可重复）、
  `--plato-key`（Plato Keys donor TE 投影标定 key；需家族验收 `plato_keys` 能力位，
  口径见 `docs/plato_keys.md`）。
  子命令只声明自己契约里存在的字段（出片侧没有 `--residency`/`--dit-residency`：
  `VideoRequest` 没这两字段；出图侧没有 `--plato-key`：`GenerateRequest` 没这字段）。
- 运行控制：`--timeout`（秒，0 = 不限；**吃整发墙钟**，含排队与装载）`--poll` `--progress`
  `--detach`（需 `--base-url`）`--dry-run`（本地解析 + 校验，不入队不占显存）`--brief` `--pretty`
  `--traceback`；本地另有 `--device auto|cuda|cpu`（auto = 看 `torch.cuda.is_available()`）
  `--out <产物根>`；客户端另有 `--base-url` `--header K=V`（可重复）`--http-timeout`。
- `--sim-vram-mib N`（仅 `image` / `video` / `plan`，仅本地）：模拟显存容量验证旋钮
  `NEO_VRAM_SIM_MIB` 的 CLI 显式参数 —— 优先级 = **显式参数 > env > 未设**；不进请求契约
  （客户端模式显式拒 `sim_vram_local_only`；serve 场景继续用 env）。语义与口径见
  「会话复用」节（used 守恒钳制、只模拟决策不模拟物理、非法值 `residency_unsupported` 显式失败）。
- `plan` 子命令：请求面与 `image` / `video` 同（图/片 flag 并集，kind 走位置参缺省 `image`，
  跨 kind 混用由 schema 显式拒）；输出 = `resolved`（与 `--dry-run` 逐字同源）+ `decisions`
  （模拟旋钮钳制下的逐条档位决策与理由：预算提醒 / 流式档 / partial 预算 / 驻留档预测）。
  决策端读真实卡（与 `health` 同级别），不装载不生成不入队。
- `--quant` 不给 = 问家族侧要出厂档（`registry.family_of_request` 定位家族 +
  `families.base.default_quant_for` 读出厂件码制事实，与解析期执法同源）。
  家族定位失败**不静默换档**：显式拒并要 `--quant`（客户端模式的定位吃**本地**模型根，消息里说破）。
- `--brief` 只剔「逐 token 轨迹 / sigma 表 / 逐段计时账 / 会话装载明细 / 逐条 LoRA 注入表」这类调试证据
  （`lora` 的 `targets/baked/bypass/unmapped` 计数留着），并显式打 `metrics_brief: true` +
  `metrics_dropped: [...]`；**默认不瘦**（判据与调试面照全给）。
- 客户端模式拿到的产物路径是**服务端那台的**：`health` 里的 `out_root` 就是产物根。

### 两条腿怎么选

- 一次性出图、跑完收工 = 不给 `--base-url`（进程内引擎，进程退出显存自动释放）。
  **代价**是每次重装载权重：别在桌面端出图中途插 `unload`，也别把一次性进程当服务用。
- 接已起的引擎（`neolab serve` 或 Studio 桌面端的常驻引擎）= 给 `--base-url`：
  复用常驻会话与缓存，可 `--detach` 之后拿 `job` 复查。

```powershell
neolab health
neolab manifest --family=<族id> --pretty
neolab models --role=dit --limit=5
neolab image --prompt "…" --size 1024x1024 --steps 8 --brief
neolab video --prompt "…" --frames 39 --first-frame E:\refs\a.png
neolab image --from reports/engine/engine_x.png                   # 复跑：产物内嵌 request 打底
neolab image --from reports/engine/engine_x.png --seed 999        # 改一位再来（flag 覆盖打底腿）
neolab provenance reports/engine/engine_x.png --save r.json       # 导出 request（可改后可 --request 回放）
neolab serve --host 127.0.0.1 --port 8765          # 另开终端
neolab image --base-url http://127.0.0.1:8765 --prompt "…" --detach
neolab job <job_id>
```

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

## 注意力后端（flex / flex_fused / sage / sol，minimax_h3 可选核）

`attn` 档词表住家族 `attn_modes`（按优先级序），核心只按声明验收；请求 `attn` 留空时取家族**首个可用档**（`default_attn_for`，minimax_h3 = `flex`；flex_fused/sage/sol 为显式可选档）。除原生 SDPA 档外，minimax_h3（pi-H3 家族）
有两档可选注意力核——**都只依赖 `comfy-kitchen`（钉版硬依赖，`constraints/gpu-deps.txt` 在列），
无需新装包**；pip `sageattention` 是可选增强，不是必需。

| 档 | 核 | 依赖 | 装载/前向动作 |
| --- | --- | --- | --- |
| `flex` | 原生最优后端（cuDNN 优先，热子核 `NEOLAB_MINIMAX_HOT_PATH`） | 无（PyTorch 原生） | **缺省档**（原生 SDPA；2026-12-12 长序列 768x1024/1344 真机验收干净） |
| `flex_fused` | 原生 SDPA + comfy_kitchen `rms_rope_split_half_`（per-head RMSNorm + split-half RoPE 融合；块门控残差 `rms_adaln`/`addcmul`） | comfy-kitchen（钉版）+ CUDA | 装载期给 `transformer_blocks` + `token_refiner.refiner_blocks` 换融合处理器；**显式请求档**（长序列尚未验收，缺省不走） |
| `sage` | INT8 稠密 SDPA，双核路径：pip `sageattention>=2.1.1` 在位 -> diffusers 原生 sage 后端（`attention_dispatch`）；缺席 -> `comfy_kitchen.int8_attention`（SageAttention2 式：signed INT8 Q/K/V + block-Hadamard 旋转） | comfy-kitchen（钉版）；pip `sageattention` 可选 | pip 路径：模型侧零改动，`attention_backend("sage")` 上下文切后端；ck 路径：装载期给 `transformer_blocks` + `token_refiner` 换引擎自有 int8 处理器；**显式可选档**（长序列当前数值回退，不作缺省） |
| `sol`  | `comfy_kitchen.sol_attn` 块稀疏注意力（arXiv 2607.24027，CUDA sm_80+） | comfy-kitchen（钉版） | 装载期给 `transformer_blocks[2:]` 换引擎自有 sol 处理器（pi-H3 模型卡配方：前 2 块稠密）；条件前缀行走 sink 精确通道 |

- **融合版是独立参数档**：`attn="flex_fused"` 才走 `rms_rope_split_half_` 融合前向；
  缺省 flex 不受影响。长序列尚未验收（2026-12-12 真机出白片），前端显式选择才启用。
- **核路径选择**（sage）：pip 路径优先（模型侧零改动、既有已验行为），pip 包缺席自动落

- **核路径选择**（sage）：pip 路径优先（模型侧零改动、既有已验行为），pip 包缺席自动落
  comfy_kitchen INT8 核。当前生效路径自证于 `hot_path_status()["sage_kernel"]` 与
  `stats.dit.attn_kernel`（`native` / `pip-sage` / `comfy_kitchen-int8` / `comfy_kitchen-sol`）。
  两族的核内部都走 INT8 量化载体（相对 bf16 稠密有量化损失），档位选择即质量/速度取舍，无静默切换。
- **pip `sageattention` 可选增强的安装口径**：2.x 不在 PyPI（`pip install sageattention` 只能
  解析到 ≤1.0.6 的旧 1.x）——Windows 装 `woct0rdho/SageAttention` releases 的预编译 wheel
  （按 torch/CUDA 选档，另需 triton-windows），Linux 从源码编 `thu-ml/SageAttention`。
  不装不欠：sage 档走 comfy_kitchen 核，sol 档与安装无关。
- **sol 不再依赖 lakonlab**：旧 LakonLab 处理器路径已退役——其 `lakonlab.models` 初始化链硬依赖
  mmcv 1.x（`mmcv.utils.Registry`），Windows + Python 3.13 装不上；comfy_kitchen 核 sm_80+ 即可
  （RTX 5090/sm_120 实测在位）。sol 参数：tau=1.0（模型卡配方）；条件前缀行 = packed 序列连续
  头部（`num_text + n_cond_v + n_cond_a`，text + 锚点/参考行），家族在采样期逐发经 `sol_sink`
  提供，处理器缺 sink 上下文 = 显式拒 `sol_sink_missing`，不静默跑无 sink（条件行被稀疏化）。
- **探测两档**：manifest 透出走**便宜探测**（`find_spec` / 包元数据 / 核可用性，不触发重 import；
  `FamilySpec.attn_probe` 钩子过滤 `attn_modes`——只透当前环境真跑得动的档，前端照此铺选项；
  sage = pip 包在位 OR ck int8 核可用，sol = ck sol_attn 核可用）；请求侧执法走**权威探测**
  （sage pip 路径经 diffusers `_check_attention_backend_requirements`，装了但 import 失败 /
  版本过老也抓）。
- **不静默降级**：显式请求 sage/sol 而环境不可用 = `attn_unsupported`（details 带原因 / 缺的包名），
  `validate_request`（入队前）+ `load_assets`（预装载路径）两道执法，不白装权重、不偷回 dense。
- **会话复用**：缓存键含 `attn`——sol / sage(ck) 模型（换了处理器）与 flex / sage(pip) 模型不互相
  复用（换档 = 整会话卸载重装）。
- **测试位**：`NEOLAB_MINIMAX_ATTN` 可强制指定档（不进请求契约）；强制也跑不了不可用的档
  （执法同 validate）。`NEOLAB_MINIMAX_HOT_PATH=0` 只关 flex 的原生热子核，不影响显式 sage/sol 请求。
- 封装住 `parts/h3/attn.py`（探测 + `apply_sol_attn` / `apply_int8_attn` + `sol_sink`）；sol 的
  DWD 像素精修器（`parts/h3/dwd.py`）本期不接稀疏注意力（保持 padded SDPA，与 dwd.py 移植注释
  一致），sage/sol 都只作用 DiT 采样期注意力。

## LoRA 注入（通用能力，不是出图模式）

引擎只认 `lora: [{"path": ..., "strength": 1.0}]` 这张表，**请求契约里没有 mode 字段**：
扩图 / 换头 / 换身 = LoRA 集合 + 参考顺序 + 提示词模板 +（可选）备图，全部由调用方用
通用原语组合。源端判据：`face_swap` 与 `body_swap` 的 workflow 与基础多参考编辑逐字节
相同（2232B、节点集合一致），差异只在 `config.json` 的 `loras` 与 `default_prompt`；
`identity_swap` 干脆没有 `loras`（走 PE 扩写，不是 LoRA）。

- **条目**：`path` 必填（绝对路径），`strength` ∈ [-2, 2]（源端 `LoraLoader` 窗口）；
  `strength = 0` = 跳过注入。LoRA 不绑参考图——风格 LoRA + 纯 T2I 是合法组合。
- **键式**：`diffusion_model.*` 前缀下的 `.lora_A/.lora_B`、`.lora_A.default/.lora_B.default`、
  ComfyUI 原生 `.lora_down/.lora_up` 三种都吃；Krea2 侧还吃裸 `.A/.B`（本机
  `krea2DepthControlnet_v10` 那一档）与 kohya 平铺的 `lora_unet_blocks_0_attn_wq` 形。
- **alpha 规则**：存在 `<base>.weight.alpha`（平铺写者是 `<base>.alpha`）时 `scale = alpha / rank`；
  **没有 alpha 键时 `scale = 1.0`**（本机 outpaint / 换头 / 换身三条 LoRA 均无 alpha 键）。
- **LoKr 形（Krea2，LyCORIS 的 Kronecker 分解）**：`<base>.lokr_w1` + `<base>.lokr_w2` 是直接档，
  ΔW = `kron(w1, w2)`，`w1` 行列 × `w2` 行列必须逐条 == 基座权重形状（本机 43 发 11008 对全中）。
  **直接档的 `.alpha` 键不参与 scale** —— 源端 `calculate_weight` 只在 w1/w2 由 `_a/_b` 重建时
  才有 `dim`，直接档 `alpha_eff = 1.0` → `scale = 1.0 × strength`（本机 alpha 常是 1024.0 这类
  大数，按 LoRA 口径折成 alpha/rank 会把注入强度放大一个数量级）。`_a/_b` 分解档才有
  `alpha / rank`，而源端两条路取法自己不一致（bake 的 `dim` 被 w2 分支覆盖 = rank_b，
  前向旁路优先 w1_b = rank_a）：引擎逐路径镜像源端，`scale`（bake）与 `scale_bypass`（旁路）
  两条都算出来并落进 `metrics.lora.entries`，不自创第三条规则。
  `lokr_t2`（Tucker 分解，源端只给 conv 用，Krea2 骨架全 Linear 无 conv 目标）与 `lokr_factor`
  （源端 `LoKrAdapter.load` 根本不读这个键）= `lora_form_unsupported`，不静默吞。
- **注入路径两条（按基座权重类型逐条分）**：量化权重（int8 convrot / fp8 / nvfp4 的
  `QuantizedTensor`）走**前向旁路** —— 基座 GEMM 逐位不变，低秩支路在激活侧以 bf16 相加
  （源端 `sd.py:145 load_bypass_lora_for_models` 就是给量化权重用的那条路）；普通权重
  （bf16 反量化档）走 **bake**（`W += (scale · B@A)`，ΔW 在 fp32 里算）。bake 不是永久的：
  被改的旧权重逐条进 `release_loras` 的还原表，采样后逐位还原（会话缓存复用下下一发
  `lora=[]` 不许继承上一发；缓存键含 LoRA 指纹，见下条生命周期）。永久 bake 只有
  `parts/h3/lora.py:bake_lora`，留给离线脚本用（`scripts/spike/m2_m4_heartbeat.py`），不在引擎路径里。
- **融合层**：`img_mlp.gate_up` 的 LoRA B 拆成 `gate_layer` / `proj` 两条注入条目，共用同一条 A
  （2.1 独有；Krea2 的 `mlp.gate/up/down` 三条独立，没有拆二）。
- **Krea2 键表**（`parts/krea2/lora.py`，本机 LoRA 目录全量 header 实测：177 发签名命中 = 133 发全映射
  + 43 发 LoKr + 1 发非 LoRA，形状零不符）：写者三种都归一到骨架键 ——
  native `diffusion_model.*`、diffusers repack `transformer.*`、kohya 平铺 `lora_unet_blocks_0_attn_wq`，
  外加裸 `.A/.B`。repack 的 `time_embed.linear_N` / `txt_in.linear_N` 是 **1-based**（`linear_1`→`tmlp.0`、
  `linear_2`→`tmlp.2`；`txt_in.linear_1`→`txtmlp.1`、`linear_2`→`txtmlp.3`），按 0-based 折会整片错位。
  `txtfusion.0/.1/.2` 是双键权重（`txt_norm`+`txt` / `img_norm`+`context` / `out`+`out_bias`），
  只训一半的 LoRA 只注入它自己的那半。LoKr 的基键（`<base>.lokr_w1` 的 `<base>`）走同一条归一，
  同一张键表（越表尾巴同样 `lora_target_unsupported`）。
- **生命周期（P2/P3 硬口径）**：注入只准发生在家族的 `apply_loras`（采样前），卸钩只准发生在
  `release_loras`（采样后 `finally`）——**装载期不注入**：装载期注入会随会话缓存跨请求残留，
  下一发 `lora=[]` 静默继承上一发的 LoRA。成对钩子由阶段机 `StageRunner.sampling` 强制（出图/
  出片同一条路径，媒体侧不直接调钩子；家族缺钩 = `capability_unsupported`，核心不猜"没钩子当
  无 LoRA 跑"）。会话缓存键含 LoRA 指纹，带 LoRA 的会话不与无 LoRA 的会话共用；卸钩是逐位还原
  （前向旁路与整权重覆盖都进还原表）。
- **`metrics.lora`** = `{targets, baked, bypass, unmapped, forms, entries}`：`targets` = 注入到的基座权重数，
  `baked` / `bypass` = 两条注入路径的条数（量化权重走前向旁路，bf16 基座走 bake），`unmapped` =
  映射不到基座权重的 LoRA 键，`forms` = 形态分布（`lora` / `lokr`），`entries` = 逐条注入明细
  （param/source/rank/scale/fused/form/mode）。
  无 LoRA 时为全零空表（由阶段机的 `lora_stats_empty()` 给出，媒体侧不自己造空表）。
  MOSS 侧的 `forms` 是**写者档名**（`diffusers` / `kohya` —— MOSS 骨架没有 LoKr 目标），并额外给
  `segmented`（走行切片落进融合权重的条目数）与 `sources`（这一发的 LoRA 文件名清单）两条明细。
- **备图不在引擎契约里**：扩图的 pad/scale 是调用方工具（`core/image_prep.py` 的
  `pad_for_outpaint` / `scale_to_total_pixels` / `outpaint_canvas`），产出当第 1 张参考图传进 `refs`。

## 请求面插件（通用槽，`FamilySpec.plugins`）

蒸馏 adapter 与 VDN stage-dmd 补丁都是**角色面插件**——请求面是 `models.<role>` /
`--model 角色=<名>`，不是 `lora` 条目表。家族声明一张 `PluginSpec` 表
（`families/base.py`）：角色 + `check`/`apply`/`release` 钩子 + 空账形（`stats_empty`）。
阶段机按声明表迭代——装载前 `validate_plugins` 按声明序调 `check`（配对校验，家族
注入自家知识：dit 默认名/变体判定）、声明序 `apply` → 采样 → `finally` 逆序 `release`；
账落 `metrics.<角色名>`（无请求 = `stats_empty` 空账页，不藏状态）。插件表不进 manifest
（`FamilySpec.to_dict` 白名单外）。新增插件面 = 家族声明一枚 PluginSpec + 插件模块承载
请求面规则，核心机制零改动（核心零插件词表）。下面两节各是一个实例。

## 蒸馏 adapter（pi-H3，`pi_flow` 调度）

MiniMaxH3 家族的少步蒸馏 adapter（pi-Flow v2，`Lakonik/pi-H3` 1.5，非 DWD 与 DWD 像素
精修两档）——与 LoRA 分开的注入面：adapter = rank-64 LoRA（前向旁路）+ 整权重覆盖
（AdaLN/输出头），请求面是**角色** `adapter`（`models.adapter` / `--model adapter=<名>`），
不是 `lora` 条目表。

- **配对纪律（装载前执法，全部显式拒、不静默降级）**：
  - `pi_flow` 调度只在带 adapter 时成立（少步 sigma 表对基座模型没有依据）；
    带 adapter 时：`scheduler=pi_flow`、`steps ∈ {2, 4}`、`shift` 必须出厂档（12）——
    adapter 在这张格上蒸馏，换格 = 口径外；
  - 基座必须 **pruned 档**（header 事实：`adaln_t_table` 查表 + AdaLN 入维 == 表秩；
    本机 `minimax_h3_fl2va_pruned_int8_convrot.safetensors` 一档）——标准骨架 =
    `adapter_base_not_pruned`；
  - ref2va 变体与全参考输入（refs）都拒——adapter 只训了文本/首帧/尾帧条件面。
- **sigma 表**（`core/sampler.py:pi_flow_sigmas`，逐位口径 = LakonLab `FlowEulerODEScheduler`，
  Apache-2.0）：raw `linspace(1.0, 0.5/(n-0.5), n)` → shift(12) → 末端补 0；音频表走核心
  既有 `time_shift_sigma(12→3)` 链（与对同一 raw 格单独 shift3 数学恒等，黄金值测试执法）。
- **装载**（`parts/h3/adapter.py`）：两阶段（先全量键集/形状/格式校验后改动，失败零残留）；
  LoRA 走前向旁路（基座 GEMM 逐位不变，无 alpha 键 → 强度 = 1.0，与 peft `alpha=rank` 同语义），
  覆盖 dtype 跟随目标参数 + 可还原 state 表；生命周期与 LoRA 同纪律
  （`apply_adapters` → 采样 → `finally release_adapters`，会话复用：下一发不带 adapter
  回到基座）。期望键集 = 357 键（300 LoRA + 57 覆盖），多键/缺键 = `adapter_keys_mismatch`。
- **pruned 骨架**（`parts/h3/pruned.py`）：pruned 件在标准骨架上原位换子模块（查表 embedder +
  rank-8 AdaLN，无 silu），不分叉 forward；`adaln_t_table` 按 fp32 单独落 buffer。
  pruned 档不带 adapter 也能跑（骨架独立可用，`reuse` 验收腿执法）。
- **`metrics.adapter`** = `{file, lora, overrides, scale}`；无 adapter 时空表
  （家族插件模块 `minimaxh3_adapter.py:adapter_stats_empty()`）。
- **取件**：`neolab download minimax_h3 --role adapter`（双源 ModelScope/HuggingFace
  `Lakonik/pi-H3`，落 `loras/pi_h3/pi_h3_1_5_{2,4}step_adapter.safetensors`，sha256 pin，
  源条目 `dest_name` 解决 HF 子目录通用 basename 撞名）；许可 = MiniMax H3 Community
  License（与 H3 权重同口径，本地运行 OK）。
- **能力位**：`capabilities.distill_adapter`（manifest 透出）；`adapter` 角色住家族 roles 表。
- **清单识别与改标**（`registry.adapter_family`，2026-12-08）：adapter 文件与 LoRA 文件同目录
  （`loras/`），`list_models` 对 LoRA 签名（ComfyUI / kohya 键形）零命中的发再跑家族声明的
  `adapter_detect` 签名（pi-H3 原生块路径键，与 LoRA 键形互斥），命中即把该行 `role` 改标成
  `adapter`、`engine_family` 落家族 id —— 否则 adapter 永远落「认不出的 LoRA」、前端的 adapter
  角色格空着。出口三条与 `lora_family` 同形：零命中 -> `adapter_family_unsupported`、
  多命中 -> `adapter_family_ambiguous`；缓存键带 `adapter:` 命名空间。改标行另带
  `adapter_variant` 字段（`phase1` / `dwd`，家族 `adapter_variant` 钩子判、只粘正判定）——
  Studio 的 D7 预收显隐（dwd 与 TAE / 放大不兼容）吃这一枚，执法权威仍在 `validate_request`。
- **manifest 透出配对档**：`families[].sampling.steps_by_scheduler`（家族 `SamplingSpec` 声明，
  H3 = `{"pi_flow": [2, 4], "beta": [8]}`）—— 住表里的调度器就是配对档：`pi_flow` = 蒸馏
  adapter 档、`beta` = stage-dmd 补丁档（见下节）：前端选了对应角色才摆它们、步数收进白名单；
  没选不摆（引擎对无角色的少步/契约调度显式拒）。执法权威仍是 `validate_request`，这一枚只是
  同一规则的 manifest 投影（两处同源家族常量）。
- 未接：pi-H3 1.0 变体（机制相同，将来只是 catalog 加条目）——验收证据见
  `reports/h3/pi_h3.md`（phase 1）与 `reports/dwd_accept.json`（phase 2 DWD）。

### DWD 像素精修档（pi-H3 1.5 DWD，Phase 2 已接）

- **工件形态**：`pi_h3_1_5_{4,2}step_dwd_adapter.safetensors`（456 键 / 3.55 GiB，全 F16）：
  blocks 0–45 = phase1 形态（LoRA ×6 + adaln weight）；blocks 46–49 = 整权重覆盖 5 键
  （adaln w/b + `attn.to_out.0` / `ff.net.0.proj` / `ff.net.2` 整权重，替代该四块 LoRA；
  int8 基座下这三处是 QuantizedTensor → 显式 bf16 Parameter 替换，流式 hook 类型守卫认它，
  否则覆盖被静默打回基座量化权重）；另 `dwd_norm_out.linear.{weight,bias}` ×2 +
  `dwd_pixel_refiner.*` ×105 = 新建模块。块分类**由键集派生**（`classify_dwd_blocks`），
  46/4 分界不写死；键形表内置（`expected_dwd_module_shapes`，不依赖 config.json），
  不符 = `adapter_shape_mismatch` 显式拒。
- **解码分支**：末步 `norm_out` pre-hook 捕获入参元组（diffusers 0.42.1 :660 位置调用已核，
  forward 零改动）→ 家族侧 `dwd_norm_out` 换算 features → refiner（Sol 精修解码器，
  `parts/h3/dwd.py`，LakonLab Apache-2.0 逐式复刻）**解码才上卡**（采样期留 CPU）→
  affine RGB codec → [0,1] 帧；跳过 video VAE / upscale / tae；audio 路径不动。
  `metrics.decode_meta.dwd` = `{seconds, token_grid, features_shape, pixels_shape,
  rgb_mean, rgb_std}`。
- **几何约束**：像素 = 16 × Sol 网格；帧数 ≡ 5 (mod 17) ⇔ 潜帧 ≡ 2 (mod 5)
  （124 帧 → 37 潜帧 → 124，`FRAMES_TO_TRIM=3`）；解码像素几何 ≠ 请求 =
  `dwd_geometry_mismatch`；features/refiner 半缺 = `dwd_incomplete`（不静默回退 VAE 解码）。
- **拒绝面**：D7 —— DWD 与 `upscale>0` / `tae` 不兼容：`validate_request` 读文件头判变体，
  **装载前** `request_invalid` 显式拒（不白装几十 GB 权重）；ref2va / 全参考拒绝同 phase1。
- **int8_convrot DWD 变体不收**：ComfyUI 键名 + refiner 量化，保真未验 —— 范围外，
  catalog 不列条目（碰到 = `adapter_unsupported`）。
- **账**：`metrics.adapter` = `{file, lora: 138, overrides: 73, scale, dwd: {module_keys: 107,
  capture_hooks: 1}}`（456 键全入账 = 276 LoRA A/B + 73 覆盖 + 107 新建模块键）。
- **取件**：catalog `minimax_h3/adapter_dwd_{4,2}step`（双源 `Lakonik/pi-H3`；落
  `loras/pi_h3/`，sha256 pin —— ModelScope 镜像 sha256/size 逐发对账与 HF 一致）。
  许可 = MiniMax H3 Community License（权重）+ LakonLab Apache-2.0（代码逐式复刻）。

## VDN-H3 运行时补丁（stage-dmd hybrid attention，`beta` 调度）

MiniMaxH3 家族的 8 步契约运行时补丁（VDN-H3 stage-dmd；移植自 ComfyUI-VDN-H3 插件，
Apache-2.0 v1.5.2）——窗口注意力 + 线性支 hybrid 块，**merge-only**（bypass/激活空间叠加
不移植：stage-dmd 档实测发散）。请求面是**角色** `vdn_stage`（目录角色：
`models.vdn_stage` / `--model vdn_stage=<目录名或绝对路径>`，模型根 `vdn/` 下），
生命周期与 adapter 同纪律（`apply_vdn` → 采样 → `finally release_vdn`，逆序卸）。

- **配对纪律（装载前执法，全部显式拒、不静默降级；`validate_request` +
  `vdn_pairing_violation`）**：
  - 采样契约：`sampler=er_sde` + `scheduler=beta` + `steps=8` + 出厂 shift（12）——
    蒸馏轨迹只在这张格上校准；**裸 er_sde/beta（无 vdn_stage）= 验收面外显式拒**
    （与 pi_flow「少步格对基座没有依据」同纪律）；
  - 与 pi-H3 adapter 互斥（两者都动 adaln/权重路径，叠加未验收）；与 LoRA 互斥
    （turbo adapter 替代而非叠加社区 turbo LoRA，插件 README 原文，v1 从严）；
  - v1 验收面 = t2va 风格：全参考（refs）/ 首尾帧锚点 / ref2va 变体都拒（VDN 训练
    只覆盖 t2va 风格布局；锚点+VDN 质量 = R4 用户目检）；
  - 基座 × 工件配对按**骨架事实**选（pruned 判定 = 查表 buffer + adaln 入维 == 表秩）：
    pruned dit → `adapters/turbo_pruned_curve_fl2va` 必需（标准 turbo 的 adaln 入维
    2688 与 pruned rank-8 不合）；标准 dit → `adapters/turbo` 必需。工件缺 = 目录级
    预检显式拒（不白装权重）；深度配对（branch 800 键 / adapter 键集 / 形状仲裁）在
    `load_vdn_stage`（阶段一）。
- **sigma 表**（`core/sampler.py:beta_sigmas`，逐位口径 = ComfyUI `beta_scheduler`，
  arXiv 2407.12173）：`1-linspace(0,1,n,False)` → `rint(beta.ppf(·,0.6,0.6)·999)` →
  去重索引同一张 shift 后 1000 步表 → 末端补 0；ppf 为纯实现（正规化不完全 beta
  连分数 + 二分，零 scipy），金标测试钉 ComfyUI 实测值（8/50 步双档索引逐位一致，
  表值 vs float32 参照差 < 1e-6）。音频表沿用核心 `time_shift_sigma(12→3)` 链。
- **加载**（`parts/h3/vdn.py`，两阶段）：阶段一 `load_vdn_stage`（mtime 戳缓存）全量
  校验零改动——spec/transform 字段、branch 键集+形状 vs 骨架仲裁、adapter 键集 vs
  targets 展开、A(r,in)/B(out,r) 形状仲裁；pruned 配对的 `turbo_pruned_curve_fl2va`
  （ComfyUI 融合格式、无 adapter_config、manifest 驱动）做**逐位无损**逆向转换
  （qkv 块对角三分 + 重建校验兜「静默丢失」/ fc1 半交换逆 / refiner 改根）+ 查表
  sha256 锚定 + `diff_b` ≡ bias 加（pruned linear bias=True 且 forward 直通 → 权重域
  折叠，bias 影子复用 weight 影子机制）。阶段二 `attach_vdn`：VDN processor × 50 块 +
  惰性 merge 钩子——**权重从未被持久改动**（逐块逐访问物化：QT dequantize +
  Σ scale·B@A → bf16 影子；post 还原原引用 → 构造性零残留，比快照还原更强）。
- **内存账（用户机器口径）**：CPU 净增量 = adapter 常驻 ~1.1GB（BF16 = 盘上 dtype，
  访问期 GPU 升 fp32 无损）；大头（32GB int8 基座）是全量 fl2va 路径的既有成本、与
  补丁无关；branch 4GB = mmap 页缓存（OS 可回收）。48–64GB 舒适；**主流机器路 =
  pruned 配对（~22GB owned，32GB 级可跑）**。attach 期 RAM 余量门（`ram_insufficient`：
  adapter + 2GB 余量；探测失败不拦）把 OOM-kill 变显式失败。
- **窗口 softmax 只走精确 SDPA**（插件纪律：量化/优化 override 会软化输出——released
  模型在精确局部注意力上验收）；full-cover（短 clip 窗口全覆盖）= dense 回退（骨架
  base 语义）+ 门仍生效 + 线性支不激活（避免双重计数）。fast_kernels / flex 后端
  不移植（DMD 8 步档实测发散，插件默认关仅消融）——vendor 死代码永不启用，
  `engine/vendor/comfyui_vdn_h3/VENDOR.md` 落档。
- **取件**：catalog `minimax_h3/vdn_stage`（HF `OpenVDN/vdn-minimax-h3` 单源，官方 8 件
  sha256 pin——大文件对 LFS oid、小文件逐发取回对账；缺口判据 = branch 主文件 3.99GB）。
  `adapters/turbo_pruned_curve_fl2va` = pruned 配对转换件（**不在官方仓库**，出处在其
  manifest；逆向逐位无损 + 表锚已实证）。取件 = `huggingface-cli download
  OpenVDN/vdn-minimax-h3 --include stage-dmd-step-250/*`。许可 = Apache-2.0（插件代码
  vendor 子集）；权重按官方仓库口径。
- **能力位与账**：`capabilities.vdn`（manifest 透出）；`vdn_stage` 角色住家族 roles 表；
  `metrics.vdn_stage` = `{stage, branch_blocks, adapters, merge_targets,
  adapter_resident_bytes, pruned, bias_deltas, processors}`，无 vdn_stage 时空表
  （家族插件模块 `minimaxh3_vdn.py:vdn_stats_empty()`）。
- 未接：50 步 default-only（stage-b）路线、ref2va/锚点质量验收、int8 branch 变体
  （插件 A/B 输出一致）= R4。勘察与证据链 = `reports/vdn-plugin/r0-survey.md`；
  R3 GPU 验收（冒烟 / parity / 全几何）**已跑**：overall=true，4 腿
  baseline/parity/full/standard+turbo，峰值 7.2–14.5 GiB（归档见 `reports/index.md`；
  证据 `gpu_accept_vdn.json` 未入库，验收脚本在打包机 temp，重跑补档为发布后待办）。

## LoRA 家族识别（`registry.lora_family`）

LoRA 文件没有基模键（键 = `<基模权重键> + LoRA 尾巴`），所以它不能走 `family_of` 的根键签名。
引擎给家族加了一个契约位 `FamilySpec.lora_detect(keys) -> bool`（`src/neolab/families/base.py`），
实现住在各族零件里（`parts/q21/lora.py`、`parts/h3/lora.py`、`parts/krea2/lora.py`、
`parts/moss/lora.py`、`parts/z_image/lora.py`）：

- **判据 = header 的键**：只读 safetensors header，不载权重、不要 GPU。尾巴先归一
  （剥 `model.diffusion_model.` / `diffusion_model.` / `transformer.` 前缀、剥 LoRA 尾巴、
  数字段折成 N、去掉 kohya 顺带训进同一文件的文本塔侧键），再按**末段精确匹配**判族
  （子串匹配会撞：`img_mlp.gate_up` 含子串 `mlp.gate`）。
- **正/负双判**：正 = 命中本族独有的权重命名（2.1 的 `img_mlp.gate_up`/`gate_layer`+`proj`、
  H3 的 `attn.qkv_proj`+`mlp.fc1/fc2`、Krea2 的 `attn.wq`/`attn.gate`/`mlp.gate`/`attn.to_gate`/
  `txtfusion`/`text_fusion`、MOSS 的 `layers.N.proj.{q,k,v,o,qkv,ffn_up_gate,ffn_down}` —— 点号形
  与 kohya 平铺形 `lora_unet_layers_N_proj_q` 两条都吃）；负 = 没有任何尾巴命中别族键（双流
  `attn.add_*`/`to_add_out`、Z-Image 的 `attention.qkv`/`feed_forward.*`、WAN 的
  `self_attn`/`cross_attn`/`ffn`、Flux 的 `img_attn.qkv`…）。两支同判才让各族互斥 ——
  Z-Image 与 MOSS 同为 `layers.N` 前缀、FFN 命名还相撞，只靠 `layers.` 判族会把 Z-Image 判进 MOSS。
- **出口三条**：`lora_family(path)` -> 家族 id；零命中 -> `lora_family_unsupported`；
  多命中 -> `lora_family_ambiguous`。核心侧只遍历声明了 `lora_detect` 的家族，零命中与多命中
  都显式失败，不猜、不取第一个。结果缓存在 `reports/engine_model_families.json`（与基模同表）。
- **识别 ≠ 注入（位开的唯一判据 = 双钩齐）**：签名先落地、注入刀后落地是既定顺序 ——
  `capabilities.lora` 关着的家族照样声明签名（识别用来在 LoRA 选择器里筛掉它，注入仍由能力位门
  显式拒绝 `capability_unsupported`）。Krea2 走过这条顺序，MOSS 的 LoRA 注入刀也走完了
  （`lora_detect` 先落 → 段序取证 → `apply_moss_loras`/`release_moss_loras` 落地 → 位随刀开）。
  走完这条顺序的最新样本 = **Z-Image（M-Z2）**：`lora_detect` 已落地（本机
  `F:/models/loras/zimage` 139 发实测 136 发判是、3 发判否且判族不落 `z_image`；判是的发
  `width_mismatch` 合计 0），注入刀也已落地（`apply_zimage_loras` / `release_zimage_loras`，
  拆开形 `attention.to_q/to_k/to_v` 按段序折进融合键 `attention.qkv` 的行切三段，bake + 旁路两路
  同 MOSS 第三刀口径）→ `capabilities.lora=True` + 双钩齐。
  钉死这条顺序的回归 = `tests/test_registry_lora_family.py::test_lora_capability_bit_tracks_injection_hooks`。
- **文件名与目录名是 hint，不是事实**：本机实测有发文件名叫 `...2.1...` 而键形是双流形，
  也有发躺在 `QwenImage2511` 目录里而键形是 2.1 形 —— 判族只认 header 的键。
- **`/engine/models` 的 LoRA 条目**：`role="lora"` 的条目 `engine_family` 现在是家族 id
  （`qwen21` / `minimax_h3` / `krea2` / `moss` / `z_image`）或 `unsupported(lora_family_unsupported)`，
  不再是 `n/a`；其余角色的口径不变（`engine_family` = 家族 id 或 `unsupported(code)`）。
  例外一条：LoRA 签名零命中而 `adapter_detect` 签名命中的发（pi-H3 原生名蒸馏 adapter）
  改标成 `role="adapter"`（见「蒸馏 adapter」一节），不再挂 `unsupported(...)`。
  **家族缓存是 CWD 相对的**（`reports/engine_model_families.json` 相对当前工作目录）：
  新家族签名落地后，各入口根（引擎根 / `studio` 根 / `studio/app`）的旧缓存里的
  `unsupported(...)` 条目要显式刷新，否则面板照旧报「认不出」。
- **这一发就是"这颗 LoRA 属于哪家"的唯一权威**：Studio 的编辑页把扩图 / 换头 / 换身钉在
  它那颗 LoRA 的这一发上（`/studio/caps` 的 LoRA 行带 `family`）。按能力位挑第一家会钉错 ——
  本机 krea2 的 `capabilities.lora` 真（`edit_multi_ref` 2026-12-25 关：Turbo 少步档不吃参考
  token，带参考满屏噪点；参考面走 qwen21），而那三发文件签出来是 `qwen21`，
  钉到 krea2 就是内核一句显式 `lora_family_*`。
- **成本**：签名只读 header，本机 750 发 LoRA 全量判族 2.4 s（`list_models` 扫盘时顺带做完）。

## TE / VAE 家族识别（`registry.te_family` / `vae_family`）

TE（文本编码器）与 VAE 也没有基模键，但它们**有完整的形状**：判族走家族声明的
`te_detect(shapes) -> bool` / `vae_detect(shapes) -> bool`（`src/neolab/families/base.py` 契约位），
实现住在零件里（`parts/qwen3vl/te.py`、`parts/h3/te.py`、`parts/q21/vae.py`、`parts/h3/vae.py`
的 `te_signature` / `vae_signature`）：

- **判据 = header 的形状，不是键名尾巴**：同一族的量化变体（fp8/int8/nvfp4）键名会变、形状不变 ——
  TE 靠 hidden/ffn/层数/视觉塔在不在分档（4B 2560/9728 + 36 层、8B 4096/12288 + 36 层、
  32B 截断 50 层 5120/25600），VAE 靠 conv 通道（`conv1 = 2z`）、潜通道 z、`downsamples/upsamples`
  一级还是两级嵌套、`quant_conv`/`post_quant_conv`/`dec_in_proj` 形状分解剖。
- **口径 = 装载兼容，不是"出处"**：签名通过 = 本族的 `load_*` 装得下。16 潜通道的 q1 解剖被
  Wan2.1 / Qwen-Image 1.0 / Krea2 三支共用（同一 VAE 谱系，`Krea2-HD-vae` 与 `qwen_image_vae`
  逐键同形），所以它们都判成 `krea2`；64 潜通道 + 两级嵌套的 2.1 解剖才唯一。
- **负标记**（本机实测都进测试）：纯文本 Qwen3-4B/8B 与 VL 文本塔**同形状但没有视觉塔**、
  `model.language_model.*` 前缀（transformers v5 布局）不是 `map_te_key` 认的键、完整 64 层 32B
  （不是截断 50 层）、wan2.2 VAE（conv1=96）、flux2 VAE（quant_conv 64）、music3 声码器
  （`dec_in_proj` 64 通道）—— 谁都不命中。
- **出口三条**（与 LoRA 同形）：`te_family(path)` / `vae_family(path)` -> 家族 id；
  零命中 -> `te_family_unsupported` / `vae_family_unsupported`；多命中 ->
  `te_family_ambiguous` / `vae_family_ambiguous`。缓存与基模/LoRA 同一张表
  （`reports/engine_model_families.json`），但键带 `te:` / `vae:` 命名空间 —— 同一路径在
  "基模族"与"条件件族"两个维度上可以给出不同答案，裸路径键会互相污染。
- **缓存只在「没记过」时补算**：`family_of` / `te_family` / `vae_family` / `lora_family` 命中缓存直接返，
  新家族落地后旧条目**不会自动重算** —— 落地前被判成 `unsupported(...)` 的权重会一直挂着旧答案。
  真机故障（2026-12-01）：MOSS 三刀落地后，本机 7 发 MOSS DiT + 5 发 MOSS LoRA 在
   Studio 侧的 `reports/engine_model_families.json` 里仍是 `unsupported(...)`，UI 侧就是
   「这一家没有能吃的 DiT / 找不到默认模型」。重扫口径 = `host/src/core/model_families.ts:clearFamilyCache`
   （旧参照 `studio/app/neostudio/model_families.py:clear_family_cache`；默认只清 `unsupported(...)` 那批，
   认出的签名不碰）+ 下一次 `list_models` 逐发重落真值。
- **刷新口径的三条坑**（2026-12-01 实测，MOSS TE/VAE 行就卡在这上面）：
   1. **清的是哪份文件**：`model_families.clear_family_cache` 按 Studio 自己的根落盘（`studio/app/reports/…`），
      而服务端吃的是**进程 CWD 相对**的那份（`studio/reports/…`）—— 在根目录跑它清不到服务读的那份。
      （Node 宿主起这一坑已收：`applyEngineEnv()` 在拉引擎子进程前把 `NEO_ENGINE_CACHE` 钉到数据根，
      `clearFamilyCache` 的候选清单（`cacheCandidates`）第一份就是引擎真读的那份。）
  2. **同进程重扫等于没扫**：`registry` 在导入时就把缓存读进内存，清空文件后在同一进程里 `list_models`
     会把**旧内存值**重新写回文件。清与扫必须分两个进程。
  3. **空串也是粘性值**：默认清理只动 `unsupported(...)`，`vae_kind: -> ""` 这类空值不会被重算
     （真机 `flux2-vae_small` 的 kind 就一直空着，UI 的图像/视频/音频候选格因此筛不到它）。
     要全量重落就把整份文件删掉再重扫（`list_models` 会重建），本机三根（引擎根 / `studio` 根 / `studio/app`）
     删档重扫后 = 911 行、17 行签成 `moss`（7 dit + 5 lora + 3 te + 2 vae）、`vae_kind=image` 9 行。

## `list_models` 的进程内 memo（2026-12-03，桌面端「初始化很慢」的根治）

负判定不粘读侧（`_cached_positive`）是**必要的**，代价实测在桌面端暴露：`F:\models` 的 911 发权重里
有 343 条负签名，其中 **51 发是 DiT** —— 它们每次清单请求都要重读 header（一发 `header_shapes`
连 `.comfy_quant` 层表 0.6~0.7 秒），一次 `/engine/models` = 三十多秒。Studio 的模型面板与首页
卡片弹窗每次都付这一笔，且跑在 aiohttp 事件循环里 = 整屏陪着卡。

- **memo 口径 = 同指纹不重判**（不是"负判定变粘"）：`list_models` 先 `scan` + 逐文件 stat 算指纹，
  命中就直接回上一份清单行（浅拷贝，调用侧就地改字段不污染缓存）。
- **指纹四要素**：模型根 + 全库权重文件 `(路径, mtime_ns, size)` + 签名缓存文件 `(mtime_ns, size)`
  + 已注册家族集（外加 `detect` 位）。新权重落盘、清过签名缓存、注册新家族、换模型根 → 指纹立刻变，
  照旧逐发重判 —— 上面那三条坑逐条不破，"往模型目录丢一发就要看得见"不许等重启。
- **成本**：指纹 = 一次扫盘 + 逐文件 stat（实测 2742 文件 0.15 秒）；memo 命中不再读一发 header。
  未命中（首扫/指纹变）照旧付逐发 header 的钱 ——  Studio 侧另有清单级缓存与非阻塞读取兜住首扫
  （`host/src/core/model_families.ts` 的 `listingCached`，扫描不挂事件循环；旧参照是
  `studio/app/neostudio/model_families.py` 的 `listing_cached` 与 `run_in_executor`）。
- **量化形态落盘**（`qform:` 命名空间）：`quant_form_of` 的判定结果（含 `plain`）写进同一张签名缓存，
  跨进程复用，换进程首扫不再重读那一批发。读不动 = 空串**不落盘**（空串是"读不到"，落盘就粘成事实，
  与上面第 3 条坑同一口径）。签名按路径记账 = 原地重写过的文件要重扫才更新（与 `shapes` 签名同样）。
- 判据 = `tests/test_registry_list_models_memo.py`（同指纹不重读 / 交拷贝 / 新权重与 mtime 变化立刻重判 /
  清缓存与注册新家族立刻重判 / `qform:` 落盘与空串不落盘 / `detect` 位不共用）。

- **解析期真执法（与 LoRA 的差别）**：LoRA 只识别（注入能力位另执法），条件件在
  `registry.resolve_models` 里逐角色执法 —— 解析出的 TE/VAE 解剖不是本族的 =
  `component_family_mismatch`（details 带 `role` / `family` / `detected` / `file`）。装错条件件
  本来要到装载期才炸（形状/键名不吻合），早失败拿的是族名不是堆栈。`tae` / `upscaler` 不在
  执法表里（`COMPONENT_ROLE_KIND`），照常解析。
- **`/engine/models` 的 TE/VAE 条目**：`role="te"` / `"vae"` / `"audio_vae"` 的 `engine_family`
  现在是家族 id 或 `unsupported(te_family_unsupported | vae_family_unsupported)`，
  不再是清一色 `unsupported(family_unsupported)`；`tae` / `upscaler` 仍是 `n/a`。
  选择器按这一列筛条件件即可（同解剖的量化/微调变体都在同一族下）。
- **VAE 的形状 kind**（`vae_kind` 契约位）：图像 VAE（q1/q21 谱系）返回 `"image"`，H3 双 VAE 返回
  `"video"`（`quant_conv 48 -> post_quant_conv 24` + transformer 解码器）/ `"audio"`（`dec_in_proj
  2048 -> 32` + 声码器头）。`/engine/models` 的 VAE 条目带 `vae_kind` 字段（认不出 = 空串，
  非 VAE 角色 = 空串）—— 选择器看视频/音频两格的候选就靠它，文件名区分 = hint 不是事实。
  `registry.vae_kind_of(path)` 是这一枚字段的出口（缓存键带 `vae_kind:` 命名空间）。
- **成本**：只读 header（不载权重、不要 GPU）；`list_models` 扫盘时顺带做完并落缓存。

## 模型取件（`neolab download`）与缺口清单

模型缺口清单的唯一真源 = `src/neolab/core/catalog/models.json`（v2，`core/catalog.py`
 读取；Studio 经 `engine_link` 引导解析后读同一份，不再各存副本）。清单条目声明：
家族 id（与 `families.base.FAMILIES` 逐位一致）、角色、模型根相对目录 `category`、
 正选/备选文件名 `files`/`alt_files`、`sources`（双源 ModelScope `resolve/master` +
 HuggingFace `resolve/main`，HF 端点可换镜像；条目 `source` 兼容字符串 = 单源与列表 =
 同内容镜像合源 —— repo/path/sha256/size_bytes 各源共享、装载时展开成逐源条目，
 镜像分叉 = 分写两条各 pin 各的）；`path` 为空 = 只认到仓库（引擎专属
重打包件），取件落 `repo_only` 状态并给仓库指引，不编造文件直链。v2 可选字段：
source 条目可带 `sha256` / `size_bytes`（实测回填，`tools/backfill_catalog_hashes.py`）。

```
neolab download <family> [--role ROLE] [--all] [--source modelscope|huggingface]
              [--hf-endpoint URL] [--token T] [--force] [--dry-run] [--quiet]
```

- **只由显式命令触发**：出图/出片永不自动取件 —— 缺模型显式报错（`model_not_found` /
  `model_required`，`details.catalog` 带取件指引：公开双源哪一发能顶 + 建议命令）。
- **缺省取件面**：该族全部必填条目；`--all` 连可选条目；`--role` 单一角色。
- **落点**：`MODEL_ROOT / category / 源文件名`（仓库名原样保留、不改名 —— 改名会让
  「这发文件在仓库里到底是哪一发」失去对账；与内核出厂名不同时出图显式传
  `--model 角色=<名>`）。落点必须在模型根内、且一级目录在该角色的 `ROLE_DIRS`
  解析目录里，否则 `catalog_invalid_dest`（清单写错显式拒，不落解析不到的地方）。
- **断点续传**：`<name>.part` + `<name>.part.meta.json`（url/total/etag/done），续传前对
  URL 与 ETag，对不上 = 远端文件换了，清掉重下；完成后原子替换正式名，不留 `.done`
  标记文件（完成 = 正式名存在且大小/hash 吻合）。网络类失败重试 3 轮（退避 5s×轮次）。
- **校验**：source 带 `sha256` -> 完成即校验（不吻合 = `.part` 改名 `.bad` 保留现场、
  `checksum_mismatch`，不静默删）；没有 hash -> 按 `size_bytes`/Content-Length 字节数对账。
- **磁盘**：下载前 `shutil.disk_usage` 对账剩余空间（总大小已知才对账），不足 =
  `disk_full`（留 512MB 余量，别把盘顶满殃及别的写）。
- **换源是显式决定**：直连失败 = `download_source_unreachable`（退出码 5）+ 代理/镜像
  提示，不自动换源。`NEO_NO_ACQUIRE=1` = 取件总开关关（`acquire_disabled`）。
- **环境变量**：`NEO_MODEL_ROOT`（模型根，与 registry 同源；CLI `--model-root` 显式参数优先于它，
  缺省 = 派生 `<仓库根>/models`，自动建）、`NEO_HF_ENDPOINT`（HF
  端点/镜像）、`HF_TOKEN` / `MODELSCOPE_TOKEN`（对应源的 token 兜底；`--token` 不回显进输出）。

缺口扫描（CLI 侧）= `neolab models --gaps`（仅本地模式 —— 行内绝对路径要按本地
模型根对相对目录）：按家族汇总缺几项 / 缺多少 GB / 必需缺不缺（`engine_family_ready`
= 内核认不认这一家，数据判定不读 header）。命中判据 = 文件名（正选或备选）+ 目录，
桌面端缺口面板与 `model_catalog.gaps` 同口径。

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


## 会话复用（缓存键与动态显存调度）

会话按 `(家族, device, dtype, 权重路径集, quant, attn, LoRA 指纹, plato_key)` 建键——装载产物由这些共同
决定，少一项就会跨请求复用错权重（换了 `quant`/`attn` 的第二发会直接复用上一发装载好的模型；
`plato_key` 改变条件角色装的是哪座塔——donor 投影塔 vs 目标塔，空串与缺席同键）。
键变即整会话卸载重装，不做部分失效。

显存预算是**预估提醒，不是门槛**（动态感知版；与 ComfyUI 装载/逐出策略的对标见
`reports/engine-core/comfyui-loading-comparison.md`）：会话首次装载前 `budget_advisory` 探测实时显存账
（`info["budget_probe"]`：驱动空闲 + 进程内缓存块 + allocated/reserved），预估按档取家族
`budget_by_quant[quant]`（缺档回退 `budget_peak_mib` 标量），再加家族钩子
`budget_transient_mib(options)` 的**形状感知瞬态项**（激活随分辨率/帧数变，ComfyUI
`estimate_memory` 同概念；形状输入走 options 的 width/height/frames，出图/出片两侧核心都注入；
钩子缺席/None = 0，档基准自足），预估 > 可用时把
`info["budget_advisory"]` 落进会话（**每会话一次**，Studio 读 metrics 做提醒展示；键形含
`base_peak_mib` / `transient_mib` / `shape` 分账）——**永不拒绝**。不做门槛的理由：静态阈值看不见
其他进程占用、分辨率驱动的激活需求与碎片状态；不够显存的真实出口是运行期 `vram_oom`
（结构化诊断 + 完整卸载，不重试）。

运行期两件执法（ComfyUI 同口径）：
- **碎片守卫**（`fragmentation_guard`，两道边界）：进程内缓存块（reserved − allocated）
  > 25% × 总可用时 `empty_cache()` 交还段。① TE 先行家族的装 DiT 边界（`pre_dit_load`）——
  TE 卸完后池里是按旧权重形状切的大段，DiT 要的是另一批形状的段，不还段则 reserved 顶过
  allocated（不守卫实测 16692 vs 13146 MiB，16G 卡必 OOM）；② 条件边界（`post_condition`，
  TE 安置后、采样前）——`release_role` 不再 `empty_cache`（池政策），不 trim 则采样期
  reserved 顶过物理显存走 WDDM 溢页系统内存（q21 512² 实测 31.5GB > 24.4GB、步时
  0.08→4.6 s/step；trim 后逐 leg 150.9→27.6s / 103.6→16.9s，PNG 逐位同，reports §7.4）。
  子显存家族阈值自闸不触发（krea2/z_image，连发提速面不受影响）。
- **OOM 兜底**（`run_guarded`，装载/采样/解码三段包裹）：CUDA OOM = probe + 显存账尾部
  （`memory_summary_tail`）落 `details` → 完整卸载 → `vram_oom` 显式失败。

预估值必须取**开窗实测**，不是估的（纪律不变：假数字让提醒失信。Z-Image 的档：出图路径 M-Z2
`reports/gpu_window_zimage_t2i_{int8,bf16}.json`，832x1216 / 9 步 / CFG=1.0，全程驻留 TE+DiT+AE ——
int8 码直挂 peak 13969 MiB、bf16 档 peak 19769 MiB；家族 `budget_peak_mib=21000` 取 bf16 档
+ 1024x1408 放大余量。M-Z1 的 16000 是 DiT-only 口径（`reports/gpu_window_zimage.json`，
int8 6.48 GiB / bf16 12.14 GiB），角色面一变就要重取实测）。

分阶段装载的显存政策由家族声明（核心不写角色字面量）：`condition_roles` / `sampling_roles` /
`decode_roles` 决定每阶段装谁，`te_unload_after_condition` + `release_role_after_condition`
= 条件编完安置条件塔（Z-Image 实测释放 7.49 GiB），`unload_dit_before_decode` +
`release_role_before_decode` = 解码前散 DiT 再装 AE。

条件塔驻留档（`FamilySpec.te_residency` + 请求位 `residency`）三档：
`off` = 当场卸（出厂默认，既往逐条一致）；`cpu` = 落 CPU 常驻（pinned 优先，下一发复用前
`promote_roles` 升回卡上，比从磁盘重读同一副权重快一个量级）；`vram` = 留在卡上（采样期
峰值要付这份常驻）。会话按余量**自动降级**（`vram` 付不起退 `cpu`，量化件落不了 CPU 退 `off`），
落档写进 `metrics.te_residency` —— 声明与兑现分开记。Z-Image 出厂声明 `cpu`：int8 档 TE
4.2 GiB / bf16 档 7.5 GiB，落 CPU 常驻让采样期峰值一位不长（`vram` 会把 bf16 档顶穿 24G 卡）。

解码前 DiT 走**同一套**落档（`FamilySpec.dit_residency` + 请求位
`dit_residency`）：`unload_dit_before_decode` 打开时，那个角色不再只有"当场卸"一条路，
而是按落档留在卡上 / 落 CPU 常驻 / 卸掉。降级判据用真实空闲显存，余量账
（`residency_room_mib`）与需求账（`residency_need_mib`）都进 `session.info`，落档进
`metrics.dit_residency`。Z-Image 出厂声明 `vram`（起手留卡）：
int8 档 6.3 GB 解码期付得起 → **每发零搬运**；bf16 档 11.5 GB 也**真留卡**
（"留卡"是零分配动作，不该用"空闲 < 常驻"去门控 —— 那条判据只对"从 CPU 升回"成立；
实测这让 bf16 每发白搬 1.22 s），只有在**要搬张量**时才按余量降级。
（解码峰值不变，下一发 pinned 升回 0.43 s，仍比磁盘重读 8.9-9.4 s 快 20 倍）。
CPU 档的 pinned 缓冲由 `quant/mount.py` 的**宿主影子表**常驻复用（`host_shadow_bytes` 落账），
角色真正卸掉时由 `release_role` 归还（`host_shadow_dropped_bytes`）。

块级流式自动降档（显存不足时）：装载前核心按「角色常驻体积（header 估计）+ 余量 vs 可用显存」
给家族声明的可流式角色（`FamilySpec.stream_roles`，默认 dit/te）定档——放得下 = `resident`
（整副驻卡，旧行为），放不下 = `block_stream`（块组留宿主内存、前向逐块上卡/归还，峰值 ≈
单块 + 激活；基座 `quant/streaming.py`，与 MiniMaxH3 常开的流式同构）。**降档是显式落账的**：
实际档位写 `metrics.dit_load_mode` / `metrics.te_load_mode`（`null` = 本发没走核心决策；
流式档可为 `block_stream` 或 `partial_stream(K/N)`，见下段）。
流式档角色与驻留政策的交互：`vram` 兑现不了（整副放不放得下正是流式的前提）→ 落 `cpu` 账且
`freed` 记 0（没搬张量不报"省了显存"）；布局（常驻小块在卡 + 块组在宿主 + hook）本身就是
可复用状态，`promote_roles` 对流式档跳过（整副升回 = 块组全上卡，流式失去意义）。

partial residency（2026-12-11，MiniMax-H3 int8 起）：流式档不再二选一。核心把
`<role>_resident_budget_mib = usable_mib − margin`（与门禁同一余量口径）传给家族；家族按
组实算字节（`resident_bytes`，不用整副均值）选常驻前缀 K/N，余块仍走流式 hook。落账：
`metrics.dit_load_mode=partial_stream(K/N)`、`dit_resident_blocks` / `dit_total_blocks`；
每个 job 起点核心按**当前形状**重算预算并 `rebalance`（先降后升，K 不跨足迹粘住），
解码前 `keep_role` 只把常驻子集落 CPU、下一发升回同一子集（流式块本来就在宿主）。
预算缺失（家族不消费该键）= 保守全流（旧行为）。控制器只搬权重位置，不改计算顺序/dtype
（驻留/流式/partial 三档逐位同）。
 验证用强制开关（不进请求契约）：`NEO_DIT_STREAM` / `NEO_TE_STREAM` = `1` 强制流式、`0` 强制驻卡、
 未设 = 自动。流式常开自管的家族（视频家族）声明 `stream_roles=()` 排除在决策外。
 `NEO_<ROLE>_RESIDENT_BUDGET_MIB`（如 `NEO_DIT_RESIDENT_BUDGET_MIB`，整数 MiB）= 强制 partial
 预算，覆盖"可用 − margin"自动值（装载期与每发起点 rebalance 同一口径），用于"门禁若放行 K
 会怎样"的对照实验；非法值显式拒（`residency_unsupported`）。2026-12-12 实测（reports/perf/
 h3_video_bench_20261212-150458.json，864x480x73/20 步 int8）：强制 K=52 全驻留反而比门禁
 自动的 partial 47/52 慢（mean_step 2.69-2.76 vs 2.08-2.26 s，采样期 free_mib=0、WDDM 溢页），
 三档产物 sha 逐位同——margin 模型的保守头寸是性能最优而非仅安全，勿放宽。
  `NEO_VRAM_SIM_MIB`（整数 MiB）= 模拟总显存（小卡对照验证，不进请求契约）：门禁 / advisory /
  驻留降级 / 池交还的决策端读数按 used 守恒钳制（free = cap − 真实 used，下限 0），24G 卡由此
  走 16G/12G 小卡的降档决策路径；**只模拟决策不模拟物理**（分配仍落真卡，不产生小卡真机的
  OOM / 溢页）。非法值显式拒。CLI 显式参数 `--sim-vram-mib`（`image` / `video` / `plan`，
  本地进程级）与该 env 同义且优先（显式参数 > env > 未设；构造期即校验）——「12G 卡会走
  哪档 + 逐条决策理由」的打印面就是 `neolab plan`。同轮实测 cudaMallocAsync 后端（`PYTORCH_CUDA_ALLOC_CONF=
 backend:cudaMallocAsync`）不缩池（reserved 22176 vs 原生 22000）、free 仍 0、步时更慢且不稳
 （reports/perf/h3_video_bench_20261212-164817.json）——分配器后端不是驻留溢页的瓶颈。
margin 初值 `STREAM_MARGIN_MIB=3072`（待流式验收实测标定；krea2 试点：图像足迹下驻卡 DiT 瞬态
≤250 MiB，默认余量已 ~12x 保守，四族斜率标定欠专用探针口径——阶段快照看不见步中真峰，
`reports/perf/p2_prefetch_krea2_20261210.json` §p3_methodology_finding）。

流式预取档（`prefetch=True` 或 `NEO_STREAM_PREFETCH=1`，默认关，不进请求契约）：组 i 计算期间
组 i+1 的权重在专用 copy stream 上从 pinned 宿主 staging 异步 DMA 上卡（双流 + event，借
ComfyUI WF `model_prefetch` 的"单块前瞻"概念）。**峰值 ≈ 两组权重 + 激活**（比同步档多一组块，
krea2 实测 +842 MiB；余量未含预取项前小卡慎开）。纯搬运优化：数值路径零改动，验收判据 = PNG
逐位同（krea2 256² 实测：预取 == 同步 == 驻卡逐位，warm 步时 0.98→0.59 s ≈ 1.66x，第一发付
一次性 pinned staging 冷启动 ~2 s、连发摊薄；证据 `reports/perf/p2_prefetch_krea2_20261210.json`）。
默认关的原因：收益已实测但峰值头寸未进门禁余量、冷启动成本未标定——待标定批次定默认值。

池政策：一发之内卸角色**不** `empty_cache()`（CUDA 段留给下一阶段与下一发复用；
Windows 无 `expandable_segments`，每发重建段 = 采样期 `reserved` 涨到 2x、`free` 归 0），
一发收尾由 `session.settle()` 统一交还操作系统（出图/出片入口的 `finally`，失败与取消也走到）。
缓存键变（换家族/换权重/换 quant）= 整会话卸载，那时就清池。

条件缓存（家族钩子 `condition_cache_key`，2026-12-10 性能对标）：阶段机在装条件角色**之前**
查会话级缓存（LRU 上限 4，条目张量住宿主内存、命中时升回卡上 MB 级 ~ms）——命中即跳过条件
角色的升回/编码/安置整段（z_image int8 实测省 ~1.05 s/发：连发热轮 2.91→1.86 s，与 ComfyUI
节点缓存同语义），未命中走原路并写入缓存。键由家族声明、**缓存正确性是家族的责任**：影响条件
张量的全部输入必须进键（z_image = TE 件 + TE 量化档 + prompt；带 refs 给 `None` = 不缓存），
拿不准给 `None`。会话换模型集 / 整卸（`get_assets` 键变 → `unload`）即清缓存，跨请求不残留。
命中落账 `metrics.cond_cache_hit=true` 且 `promote_counts` 不增（证据在账不在声明）；数值路径
不动——同 seed 产物逐位复现由 PNG sha256 自证（探针与账本：`reports/perf/cond_cache_probe_*.json`、
`reports/perf/zimage_vs_comfyui_20261210.md` §3.2）。


LoRA 只在采样期注入（`apply_loras` / `release_loras` 成对，由阶段机 `StageRunner.sampling` 的
`finally` 保证卸钩），装载期不注入。快照里 `metrics.lora` 的口径见上节 LoRA 注入。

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

## 预装载与就绪探测（`POST /engine/session/load`）

向导式「下载 → 校验 → 启动」的最后一环：把家族权重装进常驻会话，首发出图不必再等冷装载。
契约与生成作业同形 —— 入队 202 + 作业快照，`kind="preload"`，与出图/出片**同一条串行队列**
（显存不打架、可取消、监控页可见）：

```json
{"family": "z_image", "models": {}, "quant": "", "attn": ""}
```

- `family` 必填（`auto` 要靠 `models` 给出 DiT 权重路径反解，与生成请求同一条路）；
  `models` / `quant` / `attn` 与生成请求同词表同口径，缺省落家族出厂档 / 首个合法注意力档
  （`default_quant_for` 的码制事实口径），落值回写进作业请求并在成功快照的 `metrics` 里回显。
- 角色集 = 家族声明的条件/采样/解码三段 ∩ 已解析路径（`ref_condition_roles` 与
  `decode_role_flags` 开关角色不预载 —— 预装载服务的是无参考的探测/首发出图）。
  全角色同驻的显存账只是预估提醒（`budget_advisory` 落 `metrics.session`，非门槛；不够显存表现为运行期 `vram_oom`）。
- **永不取件**：缺件 = 400 `model_required` / `model_not_found`（`details.catalog` 给取件指引）。
  取件（`download` / Studio 模型页）与启动（本路由）显式分离 —— 与生成路径同一条纪律。
- 成功快照的 `metrics`：`{family, roles, quant, attn, loaded_seconds, session}`（`--brief`
  剔掉 `session` 明细）。`loaded_seconds` 是这一发的装载墙钟（冷/热差别一目了然）。
- **会话复用对齐**：缓存键含 `quant`/`attn`（见上节）—— 预装载的档与生成请求的档一致
  才命中复用（复用实证 = 生成作业的装载次数不涨）。Studio 向导的就绪探测按这个口径对齐：
  预装载回显解析后的档，探测发用同一档提交最小生成（`steps=1`、最小合法尺寸、固定 seed、
  `out_prefix="probe/…"`），作业成功 = 就绪是**验过的**，不是假设。
- 命令行：`neolab preload <family> [--model 角色=路径] [--quant] [--attn]
  [--base-url]` —— 客户端模式给常驻服务预热（轮询到终态，`--detach` 只入队）；
  本地模式 = 本机冷装载基准（进程退出即释放显存）。

## 阶段机与角色契约（出图 / 出片同一份）

出图与出片共用 `core/pipeline.py:StageRunner` 的同一份生命周期阶段机。快照 `stages` 是固定
阶段名序列（无 LoRA 时不含 `lora_apply`）：

```
dit_load → condition_load → condition → [lora_apply] → sampling → decode_load → decode
```

出片侧在 `sampling` 内部额外打一个 `streams` 快照（多流分配的显存账，出片特有）。逐阶段快照 +
`resident_bytes` / `peak_bytes` 让"哪一步把显存吃满"可定位——出片 OOM 时不必再靠人肉计时。

**角色（role）是家族声明的契约键**，核心侧不写家族角色名（`tests/test_engine_pipeline.py` 的
`test_core_has_zero_role_literals` 执法）。家族在 `FamilySpec` 声明：

| 字段 | 含义 |
|---|---|
| `condition_roles` / `sampling_roles` / `decode_roles` | 出图侧三阶段各装哪些角色 |
| `video_condition_roles` / `video_sampling_roles` / `video_decode_roles` | 出片侧同上 |
| `ref_condition_roles` | 参考图编码角色：请求无 `refs` 时不装（无参考不装 VAE） |
| `decode_role_flags` | 解码角色 → 请求字段名开关，例 `{"tae": "tae", "upscaler": "upscale"}`；关着不装 |
| `release_role_after_condition` / `release_role_before_decode` | 卸载政策指向的角色名（配合 `te_unload_after_condition` / `unload_dit_before_decode`） |

角色集最终还要与 `paths` 取交集：家族目录里没有该角色的路径就不装（不猜）。`upscale` 为负 =
`request_invalid`（0 = 不升，没有负数档位）。

新增家族只写 `families/<家族>.py` 的声明 + 家族模块；核心侧改动只允许出现在 `pipeline.py` 的
政策位。出片侧不再有第二份解码角色函数（原 `video.decode_roles_for` 已删除）。
**`RoleSpec.default` 是家族声明的出厂权重**（随 manifest 的 `families[].roles[].default` 透出）：
请求 `models` 不给某一角色时，`registry.resolve_models` 用这一格兜底；家族不给、请求也不给 =
显式 `model_required`（前端表现就是「找不到默认模型」——没有任何可点的默认发）。默认必须是
**本族形状签名认得出的那一发**：解析期的 `check_role_quant`（DiT 码制）与 `check_role_family`
（条件件解剖）两道执法当场把它钉住，`tests/test_moss_header.py::test_moss_family_defaults_are_named_and_self_family`
按 MOSS 执法这一条。MOSS（preview 家）三档出自官方模板 `image_moss_image_t2i.json`：DiT
`moss_image_sft_int8_convrot`（header 码制 `int8_convrot` = 出厂 `quant="int8"` 的直挂档）、
TE `qwen3.5_9b_int8_convrot`（模板点名 `qwen3.5_9b_w4a8_gptq`，本机无件 → 取同解剖那发，判族吃
header 形状不吃文件名）、VAE `flux2-vae_small`（模板的 Flux2 小号 AE）。



**`sampling.default_steps` 是家族声明的出厂步数**（`SamplingSpec.default_steps`，随 manifest 的
`families[].sampling` 透出）：少步蒸馏档与常规家族的出厂档不是一回事 —— Krea2 Turbo 实测 8 步出片
（`scripts/m5_b12.py` 与 `m6_engine_smoke --family=krea2 --steps=8` 同一口径），Qwen21 走 25 步。
前端照这一格铺「步数」的出厂值，写死在前端就是每个家族一张卡。请求契约的
`steps=25` 是**不填步数时**的默认，与这一格是两份口径：前者管请求，后者管 UI 开局给什么。
0 = 家族没声明（前端落请求契约的默认，不猜）。

**`sampling.default_lora` 是出厂档默认/推荐 LoRA**（模型根相对路径，随 manifest 的
`families[].sampling` 透出；空串 = 家族没声明）。UI 照它预填默认配方；**引擎侧也照它自动挂** ——
不带 `lora` 的请求由引擎按 `default_lora` 自动挂上出厂配对（按模型根解析成绝对路径），API/CLI 与
UI 同一口径。三条同时成立才挂，缺一不挂（不静默替用户做主）：① `req.lora` 空 —— 显式给了就
原样尊重，引擎不叠；② 家族声明了 `default_lora`；③ 请求不在已加速的步数档上 ——
`req.scheduler` 落在家族 `steps_by_scheduler` 表里 = 该调度自带步数契约（少步蒸馏档，H3 的
pi_flow adapter {2,4} / beta VDN {8}），蒸馏档自带步数与配对，再叠出厂 LoRA 是口径外。
MiniMaxH3 出厂 8 步 = 少步档，出厂配对 = `loras/MMH3/pika_h3_flex_fl2va_comfy_bf16.safetensors`
（fl2va，配本族默认 dit fl2va pruned；spike 实证 8 步 + pika ≈ 20 步质量，见
`reports/h3/two-pass-ab.md`）。落名 = 上游发布名（取件链落点 = 源路径 basename，引擎照同一名找）；
旧机器的 v1 本地名 `pika_h3_flex_fl2va_v1_bf16.safetensors` 走清单 alt_files（同一发 release）。
常规权重不带 LoRA 跑 8 步会欠步（画面与提示词对不上）——
**无硬性执法**，欠步是质量问题（用户自选），UI 照 `default_lora` 预填 pika。krea2/z_image 是
turbo 档（无 LoRA 仍 8 步），`default_lora` 空串。

### 装载瞬态（`stages` 里的数怎么读）

- **瞬态的来源是骨架实体化，不是反量化**：`quant="int8"` 全程不反量化（量化码直挂 GEMM），
  只有 `quant="bf16"` 反量化，且反量化逐张量流式、瞬态只多一张量，撑不出整模型量级的瞬态。
  DiT 装载的瞬态 = 骨架构造时参数落卡的体积：骨架走 meta 逐张量落地
  （`quant/mount.py:build_empty` 的 `param_device="meta"` + `put_param`）时瞬态 = 单张量；
  骨架整块实体化时瞬态 = 整副 bf16 参数体积（≈ 2x 常驻）。装载顺序把 DiT 排在全空卡
  第一位，就是为了吸收这一段（预算门同样只在空卡的首次装载执法）。
- **`reserved` 高于 `allocated` 不是数据**：`allocated` 是真实张量字节，`reserved` 是 CUDA
  缓存分配器的段取整（Windows 无 `expandable_segments`，实测可达常驻的 2~3.7x）。
  读显存账先看 `allocated` 与 `resident_bytes`，`reserved` 只回答"卡上还有没有连续段"。
- `resident_bytes.<role>` 是装载完成后的常驻字节（meta 参数无存储不计数，量化权重只数
  blob 本体），`peak_bytes` 是整发作业峰值。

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

### 锚点腿的权重口径

首尾帧锚点走 **fl2va** 的条件行（video VAE 编码 -> 0.999 噪声 -> 打包序列前置行）；
`ref2va` 权重的 `condition_proj` 是全参考的出口，没有训练过锚点行——拿它跑锚点
不会报错但锚点不生效。变体判定住在家族里：`families/minimaxh3.py` 读自己的权重文件名得出
`assets["variant"]`（fl2va / ref2va / hybrid），并在 `condition` 里自己拒绝"锚点 + ref2va 权重"；
核心只把家族自报的变体记进 metrics 的 `variant`，**不按文件名嗅探**（变体名是家族知识，
核心侧零变体名，由 `tests/test_architecture.py` 的 R1 守卫执法）。冒烟脚本的锚点腿在未显式给
`models.dit` 时自动选 `minimax_h3_fl2va_int8_convrot.safetensors`。

### 参考腿的权重口径（图 / 视频 / 音频）

参考请求统一走 **ref2va** 权重：条件行（video / audio VAE）+ Qwen3-VL presentation，布局直接用官方
`build_ref2va_packed_sequence`。图/视频/音频可混合，顺序即请求顺序（`ref_images` -> `ref_videos` ->
`ref_audios`），presentation 依次给 `<Picture i>` / `<Video k>` / `<Audio j>` 标签。

- **图参考（≤9）**：短边 **512**（官方 checkpoint 是 2048；24G 显存偏离，报告登记）、两轴 32
  对齐、LANCZOS；同一份像素进 video VAE（官方 `encode_vae_condition` 链：seed42 采样 → 先 fp16
  舍入再归一化 → 0.999 噪声）与视觉塔 vision block。
- **视频参考（≤3）**：24 fps 重采样（整帧丢/重复）→ 截断到目标帧数 → `17n+5` 下取整 →
  canvas → LANCZOS；画布用**目标画布**（官方按参考自身比例落到 768 短边、面积上限 `768*1344`，
  24G 上放不下，报告登记为显式偏离）。视觉塔按官方 **2 fps** 采样 + temporal patch 2，块标签带
  时间戳（`<0.2 seconds>`），块数 = `ceil(采样帧数/2)`。参考视频自带音轨时同时产出音频条件行
  （`n_cond_a = ceil(samples/800) * 2`，单声道上混立体声）。
- **音频参考（≤3）**：截断到目标时长 → 上混 stereo → 32 kHz → audio VAE `posterior.mode()`
  （不采样、无随机性）→ channel-major `[latents*2, 32]` 行，时间步 t=1.0（干净行）。纯音频参考
  必须至少伴随一个图/视频参考（官方校验），只有音频 = `capability_unsupported`。
- **行数一致性**：音频条件行编码后若与布局的 `ceil(samples/800)*2` 不符 = `ref_audio_invalid`
  （前置行数与布局音频 token 数不匹配会让模型 `index_copy` 直接失败，引擎在条件阶段提前报错）。
- **解码失败**：参考视频/音频不存在、无对应流 = `ref_invalid`（`ref_video_not_found` /
  `ref_video_invalid` / `ref_audio_not_found` / `ref_audio_invalid` 的正文随错误码返回）。
- 参考视频若取自同 prompt/seed 的出片，"带参考 vs 无参考" 的 delta 会很小（模型本来就收敛到同一
  内容），这是机制自证而非条件失效；G5 对视频参考用**换参考**（A vs B）做强判据。

### Plato Keys donor 投影（`plato_key`）

`plato_key` = 标定 key 文件路径（**模型根 `plato_keys/` 下的产物**，`tools/calibrate_plato_key.py`
标定、原理与质量账见 `docs/plato_keys.md`）。给了 key，条件段就不装 32B 目标塔，改装 key 元数据
记录的 8B donor 塔，hidden 经学出来的仿射映射投影回 5120-d 条件空间 —— 省装载时间与 host 常驻，
换的是近似（当前 dual key 实测 holdout：文本 0.876 / 视觉 0.949）。元数据 donor/target 记**可分发
口径**（模型根下记根相对路径，换机器按当前模型根解析），key 与标定快照因此跨机器移植。

- **路径解析**（家族执法）：绝对路径 > CWD 相对 > 模型根相对 > 裸名落模型根 `plato_keys/` 子目录；
  找不到 = `plato_key_missing`（消息列全部候选）。
- **执法闸**（装载前/装载后立刻做，不静默降级）：家族没验收 `plato_keys` = `plato_unsupported`；
  key schema 非 ridge / key 的 d_source 与 donor 不合 / 纯文本 key 遇视觉块（锚点、参考）=
  `plato_key_invalid`；key 元数据无 donor 路径、或记录处（相对 = 当前模型根相对、绝对 = 原样）
  本机没件 = `plato_donor_missing`；donor 塔 patchify 几何与目标塔不合 = 显式拒（`check_vision_geometry`）。
- **缓存身份**：embeds 磁盘缓存键掺 key 身份（名:大小:mtime —— 原地重标自动作废旧缓存）；
  会话资产缓存键掺 `plato_key`（plato 请求与目标塔请求不得互用装载资产，见「会话复用」）。
- **落账**：`metrics.plato_key` = 本发用的 key 路径（null = 目标塔路）；donor 分支的装载账
  （resident/file bytes）照旧进 `stats.te`。
- **能力位**：manifest `capabilities.plato_keys`（minimax_h3 = true，其余家族 false）。

### 帧网格口径（写死，UI 侧照此生成候选）

`帧数 = 17n + 5`，`latent 时间格数 = 5n + 2`（n ≥ 1），即 `22, 39, 56, 73, ...`。
这条网格就是出厂视频 VAE 的 encode/decode 几何（`clip_length=17`、`tokens_chunk_size=5`、
`token_drop=3`）：`n=0` 的 5 帧在 `_decode` 里得到 0 个 chunk，直接 `torch.cat` 空列表，所以不进窗口。
H3 时长窗 `[22, 362]`（22 帧 = 0.92 秒，362 帧 = 24fps 下 15.08 秒）。越格/越窗即 `frames_invalid`，
UI 侧只列合法值。

### 续接链（`continue_from`，E1 锚点原语）

段与段之间真连续：上一段**尾部的潜变量行**作为干净前缀钉进下一段的条件行（前缀钉扎，
源端 ComfyUI 内核 v0.44.0 同构移植），而不是拿尾帧图当锚点硬贴。规格、判据与出局条件
见 [director-continuity-spike.md](director-continuity-spike.md)；这里只列请求面与账本。

- **记录**：一段产出的尾潜变量 + geometry/clock/identity 元数据，内容寻址（record id =
  媒体包哈希）—— 成片改名 / 移动 / remux 保 id，重编码失效。store 纪律：fp16 打包 +
  逐键最大绝对误差落账、非有限值拒存（`continuation_invalid`）、原子写、64 MiB 上限、
  LRU keep 64、读侧 fail-closed（None = tail 兜底）。根目录 `NEO_CONTINUATION_ROOT`
  （缺省随 registry 缓存同级 `continuations/`）。
- **读侧**：`continue_from` = 记录 id 或成片路径；`chain_mp4s` 沿记录 `prev` 指针回溯链头
  （缺记录 / 缺段 / 成环：走到哪算哪）。几何 / 时钟 / 身份校验同画布同帧率才放行。
  链限制（≤8 段、<10s 段 ≤4 段）住调用方，引擎只管单段续接。
- **能力位**：`capabilities.continuation`（H3 唯一）；越位 = `capability_unsupported`。
  家族侧另三道闸：`continuation_unsupported`（家族能力闸）/ `continuation_missing`
  （记录不存在 / 源文件不在盘上）/ `continuation_invalid`（记录缺潜变量网格）。
- **写侧**：mp4 写成功后家族钩子 `save_continuation` → `metrics.continuation_record`
  （记录 id / 路径 / `chain_full`）；失败只 warning + `metrics.continuation_record_error`，
  不砸作业（记录是缓存副产物，缺记录下一段走 tail 兜底）。
- **链全片**：续接发写侧按链序拼 `<stem>.chain.mp4`（一趟重编码），是一等产物进 artifacts。
- **查询**：`GET /engine/continuation/record?name=` → `{record_id}`（成片名 → 记录 id；
  `null` = 没记录 / 已逐出 —— Web 据此不摆死按钮；引擎重启不影响，记录在盘上）。

### 产物

`{out}_{WxH}_{seed}_{YYYYMMDD-HHMMSS}.mp4`（含音轨时带 AAC 流；时间戳段 2026-12-23 起，
同秒撞名再递增 `_2`/`_3`——同名不覆盖，见 `core/outnames.py`；请求 `out_name` 显式点名
文件名时优先走它，缺扩展名补齐）+ `{out}_latents.pt`
（sidecar 名字保持稳定，perf 脚本按它 glob）。request 内嵌在 mp4 的
元数据里（见「出处内嵌」）；metrics 记录双流 sigma 表（`sigmas_video` / `sigmas_audio`）、
`streams_shape`、`trajectory`、`decode_meta`（潜变量形状 / 解码帧数 / 条件行数 / 上采样与 TAE
标记 / audio VAE 采样率）、分阶段显存账与逐秒耗时（响应 JSON / 作业快照 / `timings.jsonl`）。

`metrics` 关键字段：`family, grid, tokens, shift, shift_audio, quant, variant, sigmas_video, sigmas_audio,
streams_shape, trajectory, mean_step_seconds, condition_seconds, first_step_bitwise, peak_bytes,
mp4, mp4_bytes, latents_pt, decode_meta, video, session`。续接发另有 `continuation_record`
（记录 id / 路径 / `chain_full`）与 `continuation_record_error`（记录没存成的原因）。
`variant` = 家族自报的训练变体（`assets["variant"]`，核心不嗅探文件名）。
`video` 是出片判据：`shape, nan, inf, rms, channel_stats, flat, static, motion, audio_shape,
audio_rms, audio_peak, audio_silent`。音轨采样率取 audio VAE 的 `config.sampling_rate`（32000），
出片容器按它写 AAC 流。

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
