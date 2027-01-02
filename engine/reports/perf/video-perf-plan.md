# 视频生成性能测试计划（minimax_h3 · 12GB 卡档）

> 制定：2026-12-30 · 状态：**计划，未跑**（本文所有「预期」都是预填，以本机实测为准）。
> 本机：RTX 4070 Ti **12282 MiB**（sm_89，Ada）/ **64 GB RAM** / Windows / 仓库根 `.venv`。
> 出片家族唯一 = `minimax_h3`（manifest `media=video`、`t2i:false`）；其余四家（krea2 / qwen21 / moss / z_image）是图像家族，不进本计划。

---

## 0. 结论速览（推荐配置预填，待实测验证）

| 场景 | 推荐配置 | 理由 |
| --- | --- | --- |
| **日常主力（质量/速度平衡）** | pruned int8 fl2va 基座 + **pi-H3 4step adapter**（`--scheduler pi_flow --steps 4`），864x480 或 640x352，`--attn flex`，带音轨，**常驻会话**（serve + preload）或 batch | 5090D 实测 4 步比 20 步基线采样快 ~3.7×，旁路开销 ~6.5%（`h3/pi_h3.md`）；12GB 上装载占大头 → 会话复用比单发提速更关键 |
| **质量优先** | 出厂档 8 步 + pika LoRA（引擎自动挂 `default_lora`），或 20 步契约默认；更高分辨率走 `--two-pass --size 896x512` | spike 实证 8 步 + pika ≈ 20 步质量（`families/minimaxh3.py:2124` 注） |
| **速度优先（草稿/迭代）** | pi-H3 **2step** adapter 或社区 turbo 4step LoRA + TeaCache（`--step-cache tea`） | 2 步最快但质量降；tea 跳步换速度 |
| **显存优先（12GB 最省）** | **fl2va pruned W6A8**（14.89GB，`--quant w6a8`）或 Singularity ref2va **W4A8**（10.96GB） | 文件更小 → 流式搬运更少 → 12GB 上端到端可能反而更快；精度损失待目检 |
| **TE 减负（冷装载提速）** | **Plato dual key**（8B donor 冒充 32B 塔，`--plato-key`） | TE 装载 25.28GB → 8.71GB；holdout 余弦 0.876（文本）/0.949（视觉），轻微漂移（`docs/plato_keys.md`） |
| **大批量出片** | `/engine/video/batch`（N=4–8，共享参数） | TE 一次编码、DiT 驻留、解码一次、settle 一次 —— 装载成本摊薄 |

**12GB 硬边界（预填，负腿验证）**：`nvfp4` 要 Blackwell（sm_100+），4070 Ti 请求 = `quant_unsupported` 显式拒（不静默反量化）；`sol` 注意力要 sm_80+ → 本机可用；`sage` 走 comfy_kitchen INT8 核（pip wheel 可选，缺席不欠）。

---

## 1. 背景与现状盘点（2026-12-30 本机实测）

### 1.1 资产在位情况（`neolab models --gaps`）

| 件 | 在位 | 备注 |
| --- | --- | --- |
| DiT `minimax_h3_fl2va_pruned_int8_convrot`（19.53GB） | ✅ | 出厂档，清单注「12GB 卡可吃」；pi-H3 adapter / DWD / VDN pruned 配对都要求 pruned 档 |
| TE `qwen3vl_32b_minimax_h3_int8_convrot`（25.28GB） | ✅ | H3 专用重打包 32B 截断 50 层；`te_signature` 严格判族（hidden 5120、恰 50 层、无 final norm），**4B/8B 纯文本塔不命中** —— 小塔只能走 Plato donor 路 |
| TE `qwen3vl_8b_int8_convrot`（8.71GB） | ✅ | Plato donor 用 |
| video VAE int8（2.62GB）/ audio VAE fp32（0.56GB） | ✅ | |
| LoRA `pika_h3_flex_fl2va_comfy_bf16`（1.82GB） | ✅ | `sampling.default_lora`，无 lora 的请求自动挂（pi_flow / beta 调度**不挂**） |
| pi-H3 adapter ×4（2/4step + DWD 2/4step，共 ~8GB） | ❌ | `neolab download minimax_h3 --role adapter` |
| VDN stage 目录（6.2GB，8 件） | ❌ | `neolab download minimax_h3 --role vdn_stage`（MS/HF 双源）；**pruned 配对另需 `adapters/turbo_pruned_curve_fl2va` 转换件 —— 不在官方仓库**，缺 = 目录级预检显式拒（`minimaxh3_vdn.py` check_request_surface） |
| 社区 turbo LoRA 4/8step（各 1.82GB） | ❌ | `--role lora` 连 pika ref2va 一起取（已存在的跳过） |
| 全量 fl2va int8（31.7GB）/ ref2va / Singularity w4a8·w6a8·v3 | ❌ | 清单 alt/extra 条目；「更大模型」腿的取件源 |
| TAE `taeh3` / latent upscaler | ❌ | **Neo 侧件，任何仓库都没有**（清单 path 为空）→ `--tae` / `--upscale` 腿本机阻塞，除非从旧机器拷件 |
| Plato key `plato_keys/h3_qwen3vl_8b_dual.safetensors` | ❌ | 本机模型根无 `plato_keys/`；元数据按模型根相对路径绑定 donor/target（两件都在盘）→ **本机可标定**（GPU 窗 ~20–25 min）或从旧机器拷 |

### 1.2 dry-run 决策预览（`neolab plan video`，不入队不占显存，2026-12-30 实测）

864x480x73f / 20 步 / int8 / flex 在本机（free 10022 MiB）的解析账：

- tokens 8910，grid [22, 30, 54]；默认 lora 自动挂 pika（simple 调度）。
- DiT 判定 = **block_stream**（est 19998 + margin 3019 > usable 10022）→ K 自动压低、多数块流式搬运；predicted_peak 17995 vs usable 10022 → **over 7973 MiB**。
- TE / video VAE / audio VAE / DiT 驻留档全部预测 **cpu**（宿主常驻、逐层流式上卡）。
- 宿主 RAM：physical free **18764 MiB**（tight=true、paged=true）—— 全管线宿主峰参照 5090D 机 ~50–51 GiB（TE 25.26 + DiT 19.5 + VAE 3.2 + 工作区），64GB 机器**必须卸掉常驻 LLM 才放得下**（RAM 门禁默认 20000 MiB，当前 NO-GO）。

**结论**：本计划一切真机腿都在 `gpu_window.py --perf` 窗口内跑（卸 LLM → 跑 → 恢复），且先做 P0 dry-run 腿把决策映射打完，再烧卡。

### 1.3 参照基线（5090D 24GB，只作参照，本机必须重测）

| 来源 | 腿 | 数字 |
| --- | --- | --- |
| `engine-core/phase0-residency-calibration.md` | 864x480x73f / 20 步 int8 flex，K=50 | 2.065 s/步、整发 58.6 s、峰 20516 MiB |
| 同上 | 512x288x39f 全驻 K=52 | 0.255 s/步（驻留收益上限） |
| `h3/pi_h3.md` | pi4（768x1344x124，4 步） | 稳态 16.56 s/步、采样 ~85 s、峰 17054 MiB |
| 同上 | 基线 20 步同形状 | 15.55 s/步、采样 ~313 s、wall 396 s |
| 同上 | pi2（480x256x56，2 步） | 2.27–4.05 s/步、峰 ~7564 MiB |
| `h3/pi_h3.md` Phase 2 | dwd4 同形状 | 稳态 17.75 s/步（+7.2%）、峰 +2.1%、refiner 解码 2.00 s |
| `h3/video-engine.md`（旧档） | 480x256x22 / 8 步 int8 | 4.64–8.35 s/步、峰 6602–8108 MiB |

4070 Ti 张量吞吐约为 5090D 的一半上下，且 K 被压到远低于 50 → 流式搬运占比上升。**预期：基线 480p 整发墙钟从分钟级（5090D）变本机的数分钟级；少步档的采样提速仍在，但墙钟收益被装载/搬运摊薄 —— 这正是会话复用与 batch 要量化的东西。**

---

## 2. 几何与帧网格口径

- 像素边长必须 **%32**（H3 `LatentSpec.align=32`，越界 `size_not_aligned`）；`--two-pass` 目标画布 **%64**（v1 路线执法，首遍 = 目标/2）。
- 帧网格 **17n+5**（`frames_min=22`、`frames_max=362`，越界 `frames_invalid`）；fps 出厂 24。DWD 几何 = 16 × Sol 网格 + 同帧网格（360p/480p 档均整除）。
- 本计划档位：

| 档 | 尺寸 | 帧（时长 @24fps） | 用途 |
| --- | --- | --- | --- |
| T1「360p 档」 | **640x352**（352=11×32，最接近 360p 的对齐值） | 39（1.63s）/ 56（2.33s） | 最小真机档，加速对照主力 |
| T2「480p 档」 | **864x480** | 39 / 56 / **73（3.04s）** | 主力档（与 phase0 基线同形，可跨机对照） |
| T3「拉伸档」 | 864x480 × **124f（5.17s）**；**768x1344 × 124f**（竖幅，5090D 验收形） | 124 | 「更大跑不动但值得试」腿 |
| two_pass 目标 | **896x512**（首遍 448x256） | 按 T1/T2 帧档 | 两遍精修腿 |

> 640x360 / 854x480 这类「标称分辨率」不对齐 32，一律取上表对齐值；报告里写明等价关系。

---

## 3. 加速轴评估矩阵（每条轴 = 一个可开关的请求位）

| # | 轴 | 请求面 | 机制与预期 | 既有证据 / 风险 |
| --- | --- | --- | --- | --- |
| A1 | **步数蒸馏**（最大杠杆） | `--model adapter=… --scheduler pi_flow --steps {2,4}` | 少步轨迹替代 20 步；采样提速 ~3.7×（20→4） | pi_h3.md T7/T8 全验收；配对执法：pruned dit、shift 出厂 12、拒 refs / ref2va；4 步锚点不收敛（预期行为） |
| A2 | **DWD 像素精修** | adapter 换 `*_dwd_*` + pi_flow | 末步 features 经 Sol 头直出像素，**跳过 video VAE 解码**（本机省 2.62GB VAE 装载 + 解码段） | dwd_accept.json：采样 +7.2%、峰 +2.1%、解码 0.26–2.0 s；D7 = 与 upscale/tae 互斥（装载前显式拒） |
| A3 | **VDN-H3 8 步**（hybrid attention） | `--model vdn_stage=stage-dmd-step-250 --sampler er_sde --scheduler beta --steps 8` | 窗口注意力 + 线性支，长序列每步更省；merge-only | r0-survey：pruned 配对需 curve 转换件（本机缺 → 显式拒）；标准基座配对（31.7GB 全量 fl2va + 官方 turbo）是「更大」腿；与 pi-H3 adapter / LoRA 互斥；v1 面 = t2va 风格（拒锚点/refs） |
| A4 | **社区 turbo LoRA** | `--lora …turbo_4step…:1.0 --steps 4`（euler/simple，无调度约束） | LoRA 面少步，不动调度契约 | 与 adapter 同档对照；质量待目检 |
| A5 | **量化档** | `--quant int8\|w6a8\|w4a8\|bf16\|nvfp4` + 对应码制文件 | int8 = 出厂；w6a8（14.89GB）/ w4a8（10.96GB）文件更小 → 12GB 流式更少；bf16 = 反量化前向（「更大」参照）；**nvfp4 = sm_100+ → 本机显式 `quant_unsupported`（负腿）** | quant_file_mismatch 执法（header 形态判）；bf16 旧档 ~10 s/步（5090D 全驻口径） |
| A6 | **注意力后端** | `--attn flex\|flex_fused\|sage\|sol` | flex = 缺省 SDPA；flex_fused = 融合 RMSNorm+RoPE（长序列未验收）；sage = INT8 稠密（ck 核免装包）；sol = 块稀疏（sm_80+ ✓，tau=1.0 配方） | 缓存键含 attn → 换档 = 整会话卸载重装（逐腿独立进程）；sage 长序列数值回退、sol 只作用 DiT 采样期 |
| A7 | **TeaCache 步间缓存** | `--step-cache tea --step-cache-threshold {0.1,0.2,0.3}` | 相似步跳过 → 有效步数下降；阈值越高越省越糙 | 家族默认阈值 0.1（需开窗标定）；`metrics.cache_skipped` 是账 |
| A8 | **TE 减负（Plato donor）** | `--plato-key h3_qwen3vl_8b_dual.safetensors` | te 角色改走 8B donor 整模 + 仿射投影进 5120-d；装载 25.28GB → 8.71GB | holdout 0.876/0.949 = 轻微漂移非替代；donor/target 根相对绑定（本机两件在盘，可标定）；embeds 缓存键掺 key 身份 |
| A9 | **驻留 / 流式** | 自动判定（video 无 `--dit-residency` 位）；`--sim-vram-mib N` 预演 | 12GB → block_stream 自动压 K；预取档（K 低）步时 +6.7%（5090D 实测）；搬运源变化逐位同 | phase0 标定：margin 3019@73f / 1411@39f 安全；本机 K 会更低 → 步时膨胀是主要观测项 |
| A10 | **会话热态** | 冷 = 一次性进程；热 = `serve` + `preload` + 客户端 `--base-url` | 冷腿每次重装载（DiT 19.5GB 流式 + TE 25.3GB 宿主）；热腿 embeds 缓存 + 权重驻留 | 12GB 上装载占墙钟大头 → 冷热差是本计划核心观测 |
| A11 | **批出片** | `POST /engine/video/batch`（prompts[] 1..8，HTTP 腿；CLI 无 batch 子命令） | TE 一次编码全部、DiT 全程驻留、解码前只散一次、settle 一次 | `engine-core/batch-video.md` 有逐发对照账；共享参数进缓存键 |
| A12 | **音轨关** | `--no-audio` | 音频行（每帧 2 行 × 40 latent/s）不进打包序列 → tokens 降 → 步时降；无音轨 | 出片判据 audio_silent 相应豁免 |
| A13 | **TAE 预览 / latent 超分 / two_pass** | `--tae` / `--upscale 2` / `--two-pass` | TAE+upscale：本机**缺件阻塞**（Neo 侧件）；two_pass：8 步首遍 + 3 步精修出更高分辨率 | two_pass 目标 %64 = 896x512；v1 拒 video/audio refs |

---

## 4. 测试腿（分阶段；每腿记录字段见 §5）

> 命令一律在 `engine/` 下跑、用仓库根 `.venv`；真机腿包 `gpu_window.py --perf`（卸 LLM → 跑 → 恢复）；
> `--out reports\perf` 落账；stdout 恒一份 JSON（`--pretty` 可加）。**显式失败也是结果：记 code，不绕。**

### P0 · dry-run 决策映射（免费，不烧卡，可现在跑）

| 腿 | 命令（`neolab plan video …`） | 观测 |
| --- | --- | --- |
| p0-geo | T1/T2/T3 各尺寸 × 各步数档（8/20/pi4/vdn8）逐一 plan | residency 判定、K 预算、over_mib、tokens/grid —— 先摸清 12GB 上哪些几何进 block_stream、哪些参数被显式拒 |
| p0-reject | `--quant nvfp4`；DWD + `--upscale 2`；VDN + `--first-frame`；adapter + refs | 预期 `quant_unsupported` / `request_invalid`（D7）/ `vdn_pairing_violation` / ref2va 拒 —— 负腿账 |

### P1 · 基线（冷 / 热对照）

| 腿 | 配置 | 预期 |
| --- | --- | --- |
| p1-cold-20 | T2 864x480x73f，20 步，int8，flex，带音轨，一次性进程 | exit 0；墙钟 = 装载 + 采样 + 解码全账（本机首份真基线） |
| p1-cold-8 | 同形，8 步（出厂档，pika 自动挂） | 采样 ≈ 20 步的 2/5；质量 ≈ 20 步（spike 证） |
| p1-warm | `serve` + `preload` 后同参两发（第 2 发起 embeds 命中） | 第 2 发 wall 显著降；`load_counts` / `te_residency` 是账不是声明 |
| p1-noaudio | p1-cold-8 + `--no-audio` | tokens 降、步时降多少 = A12 的账 |

### P2 · 少步蒸馏档（取件后跑；T1 640x352x39f 与 T2 864x480x56f 各一发）

| 腿 | 配置 | 对照 |
| --- | --- | --- |
| p2-pi4 | `--model adapter=pi_h3_1_5_4step_adapter --scheduler pi_flow --steps 4` | vs p1-cold-8 / p1-cold-20：采样提速比、峰、质量目检 |
| p2-pi2 | 2step adapter，`--steps 2` | 同上；质量降级幅度 |
| p2-dwd4 | `--model adapter=pi_h3_1_5_4step_dwd_adapter --scheduler pi_flow --steps 4`（无 upscale/tae） | 解码段 vs VAE 腿；省 VAE 装载的冷腿收益 |
| p2-dwd2 | 2step DWD | 同上 |
| p2-turbo4 | `--lora …turbo_4step…:1.0 --steps 4`（euler/simple） | LoRA 面少步 vs adapter 面少步 |
| p2-vdn8 | `--model vdn_stage=stage-dmd-step-250 --sampler er_sde --scheduler beta --steps 8` | **本机阻塞**：pruned 基座需 curve 件（缺 → 显式拒，记 code）；或走标准基座腿（见 P7） |

### P3 · 量化与显存档（取件后跑；T2 864x480x56f）

| 腿 | 配置 | 观测 |
| --- | --- | --- |
| p3-w6a8 | `--model dit=minimax_h3_fl2va_pruned_w6a8 --quant w6a8 --steps 8` | 14.89GB 文件 → 流式 K 更高？步时 vs int8；质量目检 |
| p3-w4a8 | Singularity ref2va v1.3 pruned w4a8（10.96GB，`--quant w4a8`） | 12GB 最省档；ref2va 变体 = 无锚点面（t2va 可用） |
| p3-bf16 | 出厂 int8 件 + `--quant bf16`（装载期反量化） | 「更大」参照腿：步时 / 宿主 RAM 峰；预期显著慢于 int8 |
| p3-nvfp4 | `--quant nvfp4` | 预期 `quant_unsupported`（sm_89 负腿，p0 已预演） |

### P4 · 注意力 × 步间缓存（T2 864x480x56f，8 步；每腿独立进程 = 会话缓存键隔离）

| 腿 | 配置 | 观测 |
| --- | --- | --- |
| p4-flex | `--attn flex`（缺省） | 基线步时 |
| p4-flexfused | `--attn flex_fused` | 长序列未验收 → 出片判据 + 步时 |
| p4-sage | `--attn sage`（ck int8 核，免装 pip；pip wheel 在位则走 pip 路，`stats.dit.attn_kernel` 自证） | 步时 + 数值回退观测 |
| p4-sol | `--attn sol`（sm_80+ ✓） | 步时 + 质量 |
| p4-tea{1,2,3} | `--step-cache tea --step-cache-threshold 0.1/0.2/0.3`（叠在 flex 上） | `cache_skipped` 账 + 质量随阈值 |

### P5 · TE 减负（Plato donor；T1 640x352x39f，8 步）

| 腿 | 配置 | 观测 |
| --- | --- | --- |
| p5-plato | `--plato-key h3_qwen3vl_8b_dual`（先标定或拷件） | `condition_seconds` vs p1（32B 塔）；宿主 RAM 峰降多少；`metrics.plato_key` 落账；条件向量漂移 → 出片目检 |

### P6 · 批出片（serve 常驻；T1 640x352x39f，8 步）

| 腿 | 配置 | 观测 |
| --- | --- | --- |
| p6-batch4 | `POST /engine/video/batch`，prompts[] 4 发（共享参数） | 每发摊销墙钟 vs p1-cold-8 ×4；`load_counts` 单次 |
| p6-batch8 | 同上 8 发 | 摊销曲线 |

### P7 · 拉伸「更大」腿（「12G 可能跑不动，可以尝试」——显式失败也记）

| 腿 | 配置 | 预期 |
| --- | --- | --- |
| p7-124f | T2 864x480x**124f**，8 步 | tokens ×1.7 → 步时膨胀曲线；峰 vs 12GB |
| p7-portrait | **768x1344x124f**，pi4（4 步） | 5090D 验收形（峰 17GB）→ 本机重流式；能跑 = 记录，OOM/超时 = 记 code |
| p7-full-fl2va | 全量 fl2va int8 **31.7GB** 基座 + 8 步 + VDN 官方 turbo 配对（`--model vdn_stage=… --sampler er_sde --scheduler beta --steps 8`） | 标准基座免 curve 件；31.7GB 宿主 + 12GB 卡重流式；「更大」腿主力 |
| p7-te-bf16 | TE 换 bf16 档（47.97GB，宿主） | 宿主 RAM 极限腿（64GB 机 + 窗口内）；装载时长 |

---

## 5. 测量与门禁口径

1. **窗口纪律**：真机腿一律 `..\.venv\Scripts\python.exe scripts\harness\gpu_window.py --perf -- ..\.venv\Scripts\python.exe -m neolab.core video …`（engine/ 下跑）。门禁只认 `torch.cuda.mem_get_info`（`nvidia-smi` 虚高，只作附注）；RAM 门同理（`GlobalMemoryStatusEx`）。**本机现状 free：VRAM 9975 MiB / RAM 18764 MiB —— 双门 NO-GO，跑前必卸常驻 LLM。**
2. **遥测**：腿级 `NEO_VRAM_TELEMETRY=1`（`metrics.vram_telemetry` + `telemetry.jsonl`）；`NEO_TIMING_LOG` 落逐段计时账。`NEO_PERF_LOG` 默认开（stderr 进度）——**不要**把 stdout 管进 tail（曾误判卡死），前台跑或落文件。
3. **每腿记录字段**（CLI stdout JSON + metrics，全入账）：`wall_seconds`、`metrics.mean_step_seconds` / `step_seconds[]` / `stage_seconds{}` / `condition_seconds`、`peak_bytes`、`tokens` / `grid`、`load_counts` / `te_residency` / `dit_residency`、`cache_skipped`、`video.{shape,nan,inf,rms,flat,static,motion,audio_rms,audio_silent}`、mp4 路径 + **sha256**、退出码 / code。
4. **判据**：
   - 硬判据：exit 0；非平坦 / 非静止 / 非静音（带音轨腿）；无 nan/inf；`motion > 0`。
   - 确定性：同 seed 同 prompt 复跑 → mp4 sha256 逐位同（`--check-determinism` 只加首步自检，默认关）。
   - 提速比：同几何同 prompt 下 `mean_step_seconds` 与 `wall_seconds` 对基线腿的比值；冷/热分开报。
   - 显存：`peak_bytes`、driver free 最低值、WDDM over_budget = 0（遥测开时）。
   - 质量：有损加速腿（w4a8/w6a8/sage/sol/tea/plato/少步）= 指标 sanity + **用户目检**（R4 口径，mp4 并排对比）；不做自动质量分。
5. **账本落点**：逐腿 JSON → `reports\perf\video_perf\<stamp>_<leg>.json`（stdout 转写）；mp4 → `reports\samples\`；汇总报告 → `reports/perf/video-perf-report.md`（矩阵 × 实测 × 推荐配置验证结论）。

---

## 6. 准备任务（跑 P2+ 之前）

```powershell
# 取件（engine/ 下；已存在的跳过；sha256 pin 校验）
..\.venv\Scripts\python.exe -m neolab.core download minimax_h3 --role adapter        # pi-H3 ×4（~8GB）
..\.venv\Scripts\python.exe -m neolab.core download minimax_h3 --role vdn_stage      # VDN 8 件（6.2GB，MS/HF 双源）
# 可选（P3/P6/P7 腿）：--role lora（turbo ×2 + pika ref2va）、--role dit 或按清单路径单取
#   w6a8 / Singularity w4a8 / 全量 fl2va 31.7GB / TE bf16 —— 用 download --dry-run 先看取件计划

# Plato dual key 标定（GPU 窗 ~20-25 min；或从旧机器拷 plato_keys/h3_qwen3vl_8b_dual.safetensors）
..\.venv\Scripts\python.exe scripts\harness\gpu_window.py --hold-down --min-free-ram-gb=50 -- `
  ..\.venv\Scripts\python.exe tools\calibrate_plato_key.py --donor ..\models\text_encoders\qwen3vl_8b_int8_convrot.safetensors `
  --prompts reports\plato\calib_prompts_h3_t2va_dual.txt --out ..\models\plato_keys\h3_qwen3vl_8b_dual.safetensors `
  --device cuda --save-hiddens

# harness 扩展（P2/P5/P7 腿超出 h3_video_bench.py 现有 flag 面）：
#   给 scripts/perf/h3_video_bench.py 补 --adapter / --plato-key / --vdn / --two-pass / --no-audio / --lora /
#   --sampler 透传（payload 现硬编码 audio=True、models={}、无 two_pass）；或逐腿 CLI 直跑 + stdout 落账。
```

**缺件阻塞项（不绕、显式记）**：VDN pruned 腿缺 `turbo_pruned_curve_fl2va`（官方仓库无此件，出处在其 manifest；旧机器 `F:\models\vdn` 有完整目录可拷）；TAE / upscaler 缺件（Neo 侧件，仓库无）；Plato key 缺件（本机可标定）。

---

## 7. 风险与已知边界

- **12GB 流式膨胀**：pruned int8 19.5GB > usable 10GB → K 大幅压低（phase0 在 22.8GB usable 上 K=50；本机估算 K ≈ 20 上下，**以 plan 腿实测为准**）→ 每步 PCIe 搬运占比上升，步时可能数倍于 5090D；这是本计划要量化的第一现象，不是异常。
- **宿主 RAM**：全管线峰 ~51 GiB（TE 25.3 + DiT 19.5 + VAE 3.2 + 工作区）；64GB 机器 + 常驻 LLM = 超售（phase0 §3.3 算术）→ 窗口内必卸 LLM；p7-te-bf16 腿（48GB TE）是极限腿。
- **会话缓存键**：attn / LoRA / plato_key 都进缓存键 —— 换档 = 整会话卸载重装；P4 逐腿独立进程即为隔离，热态对照另腿单测。
- **默认 lora 语义**：simple 调度无 lora 请求自动挂 pika；**pi_flow / beta 不挂**；VDN 与 LoRA 互斥（turbo adapter 替代而非叠加）。对照腿要写明 lora 面状态（`metrics.lora` 是账）。
- **配对执法全显式**：adapter 拒 refs / ref2va / 非 pruned；DWD 拒 upscale/tae；VDN 拒锚点/refs/ref2va、缺 curve 件拒、RAM 余量不足 `ram_insufficient` 拒；`--quant` 与文件码制不符 `quant_file_mismatch` 拒。**负腿 = 验收面，记 code 不算失败。**
- **sage pip wheel**：2.x 不在 PyPI，Windows 装 woct0rdho 预编译 wheel（按 torch/CUDA 选档，另需 triton-windows）；不装不欠（落 ck int8 核）。腿跑前以 `hot_path_status()["sage_kernel"]` / `stats.dit.attn_kernel` 自证生效路径。
- **参照数字不可直搬**：§1.3 全部是 5090D 24GB 口径；本机结论以 P1 基线重测后为准，跨机对照只作附注。

---

## 8. 执行顺序与产出

1. P0（免费）→ 决策映射表 + 负腿账，**先跑**。
2. 准备任务（取件 / 标定 / harness 扩展）→ 缺件阻塞项显式记账。
3. P1 → 本机首份真基线（冷/热/无音轨）——**之后所有提速比以它为分母**。
4. P2 → P7 按阶段推进，每阶段落账 `reports\perf\video-perf\`。
5. 汇总 `reports/perf/video-perf-report.md`：矩阵实测 + §0 推荐配置逐条验证（成立/修正/推翻）+ 12GB 档最终推荐。