# MiniMax-H3 视频性能实测报告（RTX 4070 Ti 12GB / 64GB RAM / Windows）

> 执行面 = `.kilo/plans/1798612170672-video-perf-plan.md`（唯一权威）；T0 明细账本 =
> `reports/perf/t0/T0-findings.md`；本文件是 T10 汇总。
> 生成：2026-12-30（rev.2 —— 补 upscaler 取件源后 t9-twopass 跑通，§6/§7/§8/§10 同步）。
> 所有真机腿都在 `scripts/harness/gpu_window.py --perf` 窗内跑
> （卸 LLM → 跑 → 恢复）；窗参数 `--min-free-mib=10500 --dirty-above-mib=12200 --allow-dirty`。

## 总览

**34 腿：29 实测 / 5 显式拒**（负腿 = 验收面，记 code 不算失败）。
逐腿 JSON 在 `reports/perf/video_perf/`，汇总用
`python scripts/perf/vp_summarize.py` 重出。

| 档 | 腿数 | 结论一句话 |
| --- | --- | --- |
| T3 基线 | 4 实测 + 1 拒 | 步数线性；会话复用 0.49× 是最大单点收益 |
| T4 少步蒸馏 | 6 实测 + 1 拒 | 省的是步数不是步均；固定开销占 44.8% |
| T5 量化 | 3 实测（nvfp4 待件，无腿） | w4a8 最快 0.77×；bf16 倒退 3.54× |
| T6 attn × TeaCache | 5 实测 | TeaCache 0.66× 最大；attn 档 ≤0.84× |
| T7 Plato / 驻留档 | 9 实测 + 1 拒 | plato 码直挂后**既快又省**（90.520 vs 104.537 s、宿主省 16.56 GiB）；驻留档保留 `"cpu"` |
| T8 批量 | 2 实测 | 每发 0.80×；LLM 占卡 7.1× 代价 |
| T9 极限 | 1 实测 + 2 拒 | two-pass 跑通；portrait 124f OOM |

> T4 的 6 = pi4 跑了两遍（63.048 / 61.126）。T9 的 2 拒 = portrait OOM +
> twopass 首次 `model_not_found`（补件后重跑即 ok，同一腿）。

## 0. 机器与口径

| 项 | 值 |
| --- | --- |
| GPU | RTX 4070 Ti，12282 MiB（sm_89，Ada） |
| RAM | 64 GB（窗内可用最低 9.97 GB —— Strata 卸载后仍占宿主） |
| 解释器 | 仓库根 `.venv`（py3.13 / torch 2.15+cu132） |
| 模型根 | `<repo>/models`（派生缺省） |
| 出厂 DiT | `minimax_h3_fl2va_pruned_int8_convrot.safetensors`（20.97 GB，sha256 `e889202c…c47a`） |
| 档位 | int8 码直挂，`attn=flex`，`scheduler=simple`，`sampler=euler`，seed 0 |
| 窗内脏线 | 12200 MiB（显式给；默认算法 `total-min_free+2000` 在 12GB 卡上必误报） |

**窗参数口径修正（记入账）**：`gpu_window.py` 的 `--min-free-mib` 缺省 18000 是为 24GB 卡定的；
12GB 卡上永远过不了闸（实测 `free=11056 < 18000` 直接 die）。本批一律显式
`--min-free-mib=10500`。同理脏线缺省 `12282-10500+2000 = 3782 MiB`，而本腿自己就吃到
11.6 GB → **每条腿都会被判 polluted**；显式 `--dirty-above-mib=12200` 后才只抓「别人把模型搬回卡上」。

## 1. T3 · P1 基线（864x480x73f，int8，flex，带音轨）

| 腿 | 步数 | 整发墙钟 s | 步均 s | 峰值 MiB | tokens | embeds | 判据 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| p1-cold-20 | 20 | **210.981** | 6.583 | 9880 | 8910 | encode | sha `3758367161ce` |
| p1-cold-8 | 8 | **95.570** | 6.559 | 9880 | 8910 | cache | sha `3d7e29cfb2fd` |
| p1-warm r1（冷进程首发） | 8 | 136.274 | 6.445 | 9878 | 8910 | encode | — |
| p1-warm r2（会话复用） | 8 | **66.907** | 6.464 | 8770 | 8910 | cache | — |
| p1-noaudio | 8 | — | — | — | — | — | `capability_unsupported` |

**读数**：

- **步数线性**：20 步 210.98 s vs 8 步 95.57 s = 0.453×（步数比 0.4）。步均几乎不动
  （6.583 vs 6.559）→ 12GB 上**每步成本与步数无关**，省时间只能省步数。
- **会话复用是真提速**：同参数第二发 66.907 s vs 冷进程 136.274 s = **0.49×**。
  差在 `dit_load` 65.65 → 4.16 s 与 `condition` 4.132 → 0.018 s；
  `load_counts` 两发都是 `{dit:1, video_vae:1, audio_vae:1}`（会话内不重读磁盘）。
- **p1-cold-8 不是真冷腿**：它命中了 embeds 磁盘缓存（`embeds_source=cache`、
  `cond=0.08`），因为与 p1-cold-20 同 prompt。**要真冷 8 步腿必须换 prompt**——
  embeds 缓存按 prompt 内容寻址，同 prompt 必命中。这条记进口径。
- **p1-noaudio 是显式拒，不是缺失**：minimax_h3 是双流家族，
  `audio=False` 无意义 → `capability_unsupported`。计划里「tokens 降、步时降量」
  这一腿**在本家族不成立**（改口径，不算失败）。

## 2. T4 · P2 少步蒸馏（864x480x56f；同几何 8 步基线 = 79.445 s / 步均 4.915）

| 腿 | 配对 | 步数 | 整发墙钟 s | 步均 s | 峰值 MiB | vs 基线 |
| --- | --- | --- | --- | --- | --- | --- |
| p2-pi4 | pi-H3 1.5 4-step | 4 | 63.048 / 61.126 | 6.305 / 5.493 | 10998 | 0.79× / 0.77× |
| p2-pi2 | pi-H3 1.5 2-step | 2 | 51.289 | 5.830 | 10998 | **0.65×** |
| p2-dwd4 | pi-H3 1.5 DWD 4-step | 4 | 61.765 | 6.974 | 11039 | 0.78× |
| p2-dwd2 | pi-H3 1.5 DWD 2-step | 2 | 47.565 | 7.018 | 11039 | **0.60×** |
| p2-turbo4 | 官方 turbo LoRA | 4 | 54.674 | 4.927 | 9661 | 0.69× |
| p2-vdn8 | VDN stage-dmd（er_sde/beta/8） | 8 | — | — | — | `vdn_pairing_violation` |

**读数**：

- **提速来自步数，不来自步均**：pi4 步均 6.305 s **高于** 8 步基线的 4.915 s ——
  adapter 的整权重覆盖 + LoRA 旁路让每步更贵，但 4 步抵掉了单价。**计划预期
  「采样段 ≈ 1/2 / 1/4」在整发墙上不成立**：实测 pi2 = 0.65×、pi4 = 0.79×，
  不是 1/4 / 1/2。原因是 12GB 上固定开销占比大：基线腿 79.445 s 里
  `condition_load 2.49 + dit_load 24.95 + lora_apply 2.11 + decode_load 1.12 + decode 4.90`
  = **35.6 s（44.8%）** 与步数无关，步数减半只动那 43.8 s。
- **DWD 比同名非 DWD 更贵**（dwd4 6.974 vs pi4 6.305 步均；dwd2 7.018 vs pi2 5.830）：
  DWD 的 `adapter_apply` 6.03 s vs 非 DWD 0.81–1.06 s —— DWD 件带更多整权重覆盖。
  **DWD 在 12GB 上不划算**（改口径）。
- **turbo LoRA 是这一档的最优**：步均 4.927（唯一低于基线的），整发 0.69×。
- **VDN pruned 腿显式拒**：pruned 基座要 `adapters/turbo_pruned_curve_fl2va`，
  官方仓库无此件 → `vdn_pairing_violation`（目录级预检，不白装权重）。
  标准基座腿（p7-vdn-standard）待全量 fl2va 31.7 GB（alt_files，内部 CLI 无取件路径）。

## 3. T5 · P3 量化与精度档（864x480x56f，8 步，基线 = int8 flex 79.445 s / 步均 4.915）

| 腿 | 档 | 权重件 | 整发墙钟 s | 步均 s | 峰值 MiB | dit_load s | vs int8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| p3-int8（基线） | int8 | fl2va_pruned_int8_convrot | 79.445 | 4.915 | 9661 | 24.95 | 1.00× |
| p3-w6a8 | w6a8 | fl2va_pruned_w6a8 | 66.894 | 4.172 | 9738 | 18.46 | **0.84×** |
| p3-w4a8 | w4a8 | Singularity ref2va v1.3 Pruned w4a8 | 61.308 | 4.108 | 10266 | 13.30 | **0.77×** |
| p3-bf16 | bf16 | 出厂 int8 件反量化 | 281.637 | 22.267 | **4966** | 88.73 | **3.54×** |
| p3-nvfp4 | nvfp4 | —（清单无 nvfp4 码直挂件） | — | — | — | — | 待件 |

**读数**：

- **w4a8 是本机最快档**：0.77×，且 `dit_load` 13.30 s（int8 的 53%）。
  峰值反而比 int8 高（10266 vs 9661）—— 权重小了但激活/流式缓冲没省。
- **bf16 反直觉地慢 3.54×**：步均 22.267 vs 4.915。bf16 走反量化后前向，
  在 Ada（sm_89，无 fp8 tensor core 优势）上**打不过 int8 码直挂 GEMM**。
  峰值只有 4966 MiB —— 说明 bf16 档走的是另一条流式路径，不是「更省显存」。
  **12GB 上 bf16 不是精度升级选项，是性能倒退**（改口径）。
- **nvfp4 待件**：`quant_ok` 含 nvfp4 是角色白名单，不是件在场。清单里 fl2va 无
  nvfp4 码直挂件 → 该腿记「待件」，不算失败。（T0.3 实测 `--quant nvfp4` 配 int8 件
  = `quant_file_mismatch`，档位闸先于 sm_100 能力闸触发。）

## 4. T6 · P4 attn 档 × TeaCache（864x480x56f，8 步）

| 腿 | attn | step_cache | 整发墙钟 s | 步均 s | 峰值 MiB | cache_skipped | vs flex |
| --- | --- | --- | --- | --- | --- | --- | --- |
| p4-flex（基线） | flex | off | 79.445 | 4.915 | 9661 | 0 | 1.00× |
| p4-flex_fused | flex_fused | off | 73.953 | 4.474 | 9661 | 0 | 0.93× |
| p4-sage | sage | off | 67.051 | 4.209 | 9661 | 0 | 0.84× |
| p4-sol | sol | off | 66.454 | 4.078 | 9661 | 0 | 0.84× |
| p4-tea-0.2 | flex | tea@0.2 | **52.359** | **2.486** | 9667 | **4 / 8** | **0.66×** |

**读数**：

- **TeaCache 是单点最大收益**：0.66×，跳过 4/8 步（`cache_skipped=4`），步均减半。
- **attn 档收益有限且互相接近**：sage / sol 都 0.84×，flex_fused 0.93×。
  12GB 上瓶颈不在 attention 核，而在流式搬运与固定开销。
- **组合未测**：tea × sage/sol 未跑（时间盒）；记为后续。

## 5. T7 · P5 Plato Keys + 条件塔驻留档（864x480x56f，8 步 —— 与 T4/T5/T6 同几何）

### 5.1 先修一个假账：`session_resident_bytes` 是装载时旧数

`core/session.py` 的 `release_role` 卸掉角色后**不清** `info["resident_bytes"][role]`，
于是「TE 已释放」与「TE 仍占 25 GiB 宿主」同时进 metrics，读账的人无法判哪个真。
已修（释放前 `freed` 已取走，归零不改返回值）。**本节之前所有常驻数字都要按此重读。**

修后单进程探针（`assets["te"] is None` + `released=['te']` 为真释放判据）：
`residency="off"` 下 TE 确实卸掉；家族默认 `"cpu"` 下确实常驻。

### 5.2 驻留档：`cpu` 是对的档，`off` 只省这一发

`off` 把 TE 整副卸掉 —— **这一发**宿主确实轻了，但**下一发要重读磁盘**。
`cpu` 落宿主 pinned 常驻，连发不重读。单发腿测不出这个代价，所以先前
「`off` 是正解」是**拿单发账推连发**，判错。

| 腿 | TE | `--residency` | 整发墙钟 s | te 常驻 | dit 常驻 | 宿主合计 |
| --- | --- | --- | --- | --- | --- | --- |
| res-cpu-nokry | 32B | *（家族默认 cpu）* | 102.420 | **25.26 GiB** | 0 | **28.43 GiB** |
| res-off-nokry | 32B | `off` | 89.065 | **0** | 19.52 | **22.68 GiB** |
| res-off-plato | 8B donor | `off` | 90.618 | **0** | 19.52 | **22.68 GiB** |

`off` 的 −5.75 GiB 与 0.87× 都**只在单发成立**；连发要把重读磁盘算回来。
**家族默认 `"cpu"` 保留**，`off` 是「这一发宿主紧、且不在乎下一发重读」时的手动档。

### 5.3 cpu-vs-cpu 同 prompt 对：donor 慢是反量化档的假象，码直挂后反超

同几何同步数同 prompt、都 `cpu`、都冷（`embeds=encode`）。三条腿，中间那条是已删的旧档：

| 腿 | TE | 整发墙钟 s | `condition_load` s | `condition` s | `dit_load` s | `sampling` s | te 常驻 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| te-cpu32 | 32B int8 | 104.537 | 18.341 | 3.885 | 20.454 | 12.491 | 25.26 GiB |
| te-cpuplato | 8B donor（bf16 反量化档，**已删**） | 113.449 | 20.290 | 4.931 | 22.648 | 11.363 | 15.17 GiB |
| te-cpuplato-int8 | 8B donor（int8 码直挂） | **90.520** | **9.183** | **3.083** | 25.313 | **9.920** | **8.70 GiB** |

**旧结论「件小反而更慢」不是 plato 的代价，是反量化档的假象。**

- 32B 走 `load_te_full(quant="int8")` = int8 码直挂，不反量化。
- donor 旧路 `load_donor_full(..., dtype=bf16)` = `iter_weights(out_dtype=bf16)`
  **逐张量 CPU 反量化**：8.71 GB / 20.290 s = **0.43 GB/s**，32B 25.28 GB / 18.341 s =
  **1.38 GB/s** —— 每字节慢 3.2 倍，「件小 3 倍」被反量化吃掉。
- donor 现路 `load_donor_full()` = **int8 码直挂**（`attach_qt`、骨架走 meta）：
  装载 9.183 s，**比 32B 快 9.16 s**，常驻 8.70 vs 25.26 GiB。

**结论订正**：plato 在本机**既快又省** —— 墙钟 90.520 vs 104.537 s（**快 13.4%**），
宿主 8.70 vs 25.26 GiB（**省 16.56 GiB**）。旧账（慢 8.5%、省 10.09 GiB）是 bf16
反量化档的产物；该档已删，`load_donor_full` 不再有 `quant` 参数。

单件装载对照（同一份 donor，冷读）：bf16 反量化档 **21.41 s** → int8 码直挂
**12.62 s**（含查表位反量化）；不含查表位的纯码直挂 **8.12 s**。

**查表位是直挂不了的那一个**：donor 件 `model.embed_tokens.weight` 是 I8 + `comfy_quant`，
而 `encode_presentation:464` 用 `lm.embed_tokens.to(device)` 搬它 —— `module.to()` 搬不动
QuantizedTensor（非 Parameter），实测 index 在 cuda:0、权重在 cpu 显式炸。按既有口径
（`parts/z_image/te.py:74`、`parts/moss/qwen35.py:50` 的 `_NO_QT_TARGETS`：查表路要 fp 域
权重，int8 核只吃矩阵乘）在装载期反量化落地，`parts/h3/visual.py` 补同一份 `_NO_QT_TARGETS`。
这是**直挂不了**的位，不属于「能直挂却反量化」。

### 5.4 契约补位（本轮新增）

`VideoRequest` 此前**没有** `residency` 字段 —— 视频路只能吃家族默认 `"cpu"`，
所以 donor 塔与 32B 塔都必然常驻，没有请求级开关。已补：

- `core/schema.py`：`VideoRequest.residency: str = ""`（与 `GenerateRequest` 同词表
  `RESIDENCY_STAGES`），`validate_video` 越表显式拒 `residency_unsupported`。
- `core/cli.py`：`--residency` 移到**共用段**（图/片契约都有这一位）。放任何一侧都会让
  `plan`（`video=None`，两侧都加）撞 argparse 重名 —— 实测 `conflicting option string`。
- `scripts/perf/h3_video_bench.py`：`--residency` 透传 + 腿级落 `residency` /
  `te_residency_actual`。

验证：`plan video --residency off` exit 0；`--residency bogus` → `residency_unsupported`；
`plan image --residency off` 仍 exit 0。

### 5.5 Plato key 事实（不变）

- key 元数据（模型根相对，跨机可分发）：donor `text_encoders/qwen3vl_8b_int8_convrot.safetensors`
  （在盘 8.71 GB）→ target `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors`（在盘 25.28 GB）；
  `weight (5120, 4096)`，`d_source 4096`；holdout `contrast 0.875863` / `vision 0.949081`。
- **donor 路真的走了**：`metrics.plato_key` 落账 = key 文件名；`load_counts` 里 `te:1`。
- **出片不同**（donor 投影改嵌入）—— 属预期漂移，不是回归；目检归用户（R4）。
- **裸名要带扩展名**：`--plato-key h3_qwen3vl_8b_dual`（无 `.safetensors`）→
  `plato_key_missing`；解析候选是 `CWD/<名>`、`<根>/<名>`、`<根>/plato_keys/<名>`，
  **不补扩展名**。CLI 文档若写「裸名」需指明含扩展名。
- 旧 640x352x39f 腿（99.143 s / 步均 3.125）几何不同，**不与 §5.3 混用**；
  它只证 donor 路走通与裸名口径。
- **key 与 donor 装载档不再对齐（待重标）**：`h3_qwen3vl_8b_dual.safetensors` 的仿射是
  对着 **bf16 反量化档**的 donor hidden 拟合的。donor 现恒 int8 码直挂，前向数值变了
  —— key 是拿旧投影投新 hidden。**性能账（§5.3）不受影响**（量的是墙钟），
  **数值质量账要重标后才算数**：`tools/calibrate_plato_key.py`，GPU 窗内 sequential。

### 5.6 结论

**驻留档保留家族默认 `"cpu"`**（pinned 宿主常驻，连发不重读）。`off` 是
「这一发宿主紧、且不在乎下一发重读磁盘」时的手动档 —— 单发账好看，连发要还。

**plato 在本机既快又省**：cpu-vs-cpu 同 prompt 对 90.520 vs 104.537 s（**快 13.4%**），
宿主 8.70 vs 25.26 GiB（**省 16.56 GiB**）。「件小 → 装载与编码都快 → 总时间更小」
这条在本机**成立**。旧账（慢 8.5%、省 10.09 GiB）是 donor 走 bf16 反量化档的产物
（0.43 GB/s vs 32B 1.38 GB/s），该档已删 —— `load_donor_full` 不再有 `quant` 参数。

**代价换到了数值侧**：key 是对着 bf16 donor hidden 拟合的，donor 现走 int8 GEMM
—— 重标前 Plato 腿的质量账不作数（§5.5）。

计划 §0「TE 减负」与 §7 已按此订正。

## 6. T8 · P6 批量出片（864x480x56f，8 步，N=2）

| 腿 | 窗口 | N | 成功 | 整批墙钟 s | 每发摊 s | load_counts |
| --- | --- | --- | --- | --- | --- | --- |
| p8-batch2 | `--perf` 卸 LLM | 2 | 2 / 0 败 | **126.453** | 63.2 | `{video_vae:1, audio_vae:1, dit:1}` |
| p8-batch2 | 无窗口（Strata 占卡） | 2 | 2 / 0 败 | 896.325 | 448.2 | `{te:1, video_vae:1, audio_vae:1, dit:1}` |

**读数**：

- **批级共享装载成立**：`load_counts` 每角色 = 1（两发共享同一次装载与一次 settle）。
  窗内那发 `te` 缺席不是没走 TE 路，是 **embeds 磁盘缓存命中**（同 prompt），
  TE 塔整座跳过 —— 与 §1 的 p1-cold-8 同因。
- **批量摊薄显著**：2 发 126.453 s = 每发 63.2 s，对比单发 8 步 56f 的 79.445 s
  → **每发 0.80×**，且省掉一次冷装载。
- **LLM 占卡的代价是数量级**：同一腿在 Strata 未卸载时 896.325 s（**7.1×**）。
  这直接印证计划 §1 的「窗内不与 LLM 交互」纪律 —— 不是提醒，是 7 倍差距。
  那一发还多背了 `te:1` 整座装载（缓存未命中路径）。

## 7. T9 · 极限腿

| 腿 | 几何 | 结果 | 判词 |
| --- | --- | --- | --- |
| t9-portrait | 768x1344x124f | `vram_oom` | 采样段 CUDA driver out of memory |
| t9-twopass | 896x512x56f | **ok** 68.405 s | 补到 upscaler 后跑通（sha `5d381dad9b09`） |

**读数**：

- **竖屏 124 帧在 12GB 上炸**：tokens 37296（plan 决策侧 `over_mib` 22447），
  采样段真 OOM。T3 腿的上限在 480p/73f 附近，portrait 124f 越界。
- **two-pass 跑通**（2026-12-30 补件后）：清单新增直链源
  `modelscope:alex191/minimax_h3_latent_upscaler_3d_fp16.safetensors`
  （690,592,672 B，sha256 `043e5a48…55c2`，下载即校验通过）。
  落名 = 源 basename = 清单 `alt_files` 里那一发，**不是** RoleSpec 出厂名
  `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors` → 引擎按出厂名找，
  必须显式 `--model upscaler=minimax_h3_latent_upscaler_3d_fp16.safetensors`。
  权重键集与 `MiniMaxH3Upscaler` 双向全覆盖实测（322/322，F16，无缺无余）。
  出片判据全过：nan/inf = 0、非平坦/静止、motion 0.9625、音轨非静音（rms 0.413）；
  `load_counts` 含 `upscaler: 1`；峰值 8448 MiB（**比同几何单遍还低**——
  首遍 448x256 画布小，精修段重噪 3 步而非 8 步）。

## 8. 本轮修的引擎缺陷（真机才炸出来的）

| 文件 | 缺陷 | 修法 |
| --- | --- | --- |
| `src/neolab/parts/h3/plato.py` | `apply_plato_key` 只把 key 张量 `.to(hidden.dtype)`，**不搬 device**；donor hidden 在卡上、key 在宿主 → `(hidden - mu_x)` 混 device 显式炸 | weight / mu_x / mu_y / vision 三支全部 `.to(device=hidden.device, dtype=hidden.dtype)` |
| `src/neolab/families/minimaxh3.py` `_load_te_donor` | donor 分支**没调 `attach_te_streaming`**（目标分支有）；donor 整模留宿主、`encode_presentation` 把 embed/rotary/norm 搬上卡 → 层权重与 hidden 混 device | donor 装载后补 `attach_te_streaming(donor, device=device, buffer_device="cpu")` |
| `src/neolab/families/minimaxh3.py` `load_assets` | 点名要而盘上无件的角色（two-pass 的 upscaler）走到 `paths[role]` = **裸 KeyError**，炸在装载段中段 | 入口显式拒 `model_not_found`，带 `details.roles` |
| `src/neolab/parts/h3/two_pass.py` | 同上，精修段 `up_assets["upscaler"]` 裸 KeyError | 显式 `model_not_found`，指明家族缺省件名 |
| `src/neolab/core/session.py` `release_role` | 卸掉角色后**不清** `info["resident_bytes"][role]` → 「TE 已释放」与「TE 仍占 25 GiB 宿主」同时进 metrics，常驻账是**装载时旧数**（本轮 §5 的错判根因） | 释放前 `freed` 已取走，之后归零；不改返回值 |
| `src/neolab/core/schema.py` `VideoRequest` | **缺 `residency` 字段** —— 视频路只能吃家族默认 `"cpu"`，条件塔必然常驻，无请求级开关（图契约早有） | 补 `residency: str = ""` + `validate_video` 越表显式拒 `residency_unsupported` |
| `src/neolab/core/cli.py` | `--residency` 只在图分支 → 视频没有；直接加到视频分支会让 `plan`（`video=None`，两侧都加）撞 argparse 重名 | 移到共用段（图/片契约都有这一位） |

**回归**：`pytest`（fast lane，`--continue-on-collection-errors`）
**1075 passed / 6 failed / 7 errors / 80 skipped** —— 与改动前逐位同（6 败 7 错全是存量：
`reports/keys_m5.json` 缺、`m10_probe_families` 模块缺、krea2/z_image 存量判据）。
`test_plato.py` + `test_plato_wiring.py` 32 passed；
`test_engine_video.py` + `test_engine_pipeline.py` + `test_plato_wiring.py` 72 passed；
`-k "catalog or acquire or download"` 38 passed。

### 8.1 清单改动（2026-12-30 rev.2）

`src/neolab/core/catalog/models.json` 的 `minimax_h3/upscaler` 新增直链源：

```
source: modelscope
repo:   alex191/minimax_h3_latent_upscaler_3d_fp16.safetensors
path:   minimax_h3_latent_upscaler_3d_fp16.safetensors
sha256: 043e5a48e161610ef6c3ea974645220354d06fa618abca15f76d084812eb55c2
size:   690592672
```

原有 `Comfy-Org/MiniMax-H3` 那条 `repo_only` 保留作兜底（该仓实测无此件）。

**落名 ≠ 出厂名（关键坑）**：落名 = 源 basename = 清单 `alt_files` 里那一发
`minimax_h3_latent_upscaler_3d_fp16.safetensors`，而 RoleSpec 出厂名是
`minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors`。引擎按出厂名找
（`resolve_models` 只吃 `RoleSpec.default`，不读 `alt_files`；`alt_files` 只供缺口扫描），
故 two-pass / upscale 腿必须显式点名。权重键集与 `MiniMaxH3Upscaler` 双向全覆盖
实测 322/322（F16，无缺无余）。

## 9. 本轮新增/改动的脚本

| 文件 | 作用 |
| --- | --- |
| `scripts/perf/h3_video_bench.py`（改） | 补透传位 `--adapter/--vdn/--plato-key/--lora/--two-pass/--no-audio` 与通用 `--model 角色=名`（可重复，upscaler/tae 一类落名≠出厂名的角色走它）；`models` 真正进 payload（原硬编码 `{}`）；LoRA 路径落绝对（裸名/模型根相对名）；腿级与 meta 落账新字段 |
| `scripts/perf/vp_batch_leg.py`（新） | T8 批量腿（`--prompt` 可重复 = N），落同一腿形 JSON |
| `scripts/perf/vp_summarize.py`（新） | T10 汇总：读全部腿 JSON 出一张表 |
| `scripts/perf/vp_t0_matrix.py` / `vp_t0_piflow.py`（新） | T0.2 决策映射矩阵 |

## 10. 结论（12GB / 4070 Ti 上的可用加速面）

按整发墙钟相对同几何 int8-flex 基线，**从大到小**：

1. **会话复用 / 批量**：第二发 0.49×，2 发批 0.80×/发 —— 最大且最稳的收益。
2. **TeaCache**：0.66×（跳 4/8 步）。
3. **少步蒸馏**：turbo LoRA 0.69×、pi2 0.65×、dwd2 0.60× —— 但**步均不降反升**，
   收益全来自步数；固定开销（条件 + DiT 装载 + LoRA + 解码 = 35.6 s）在 56f 腿上占 **44.8%**。
4. **量化档**：w4a8 0.77×、w6a8 0.84×；**bf16 反而 3.54×慢**。
5. **attn 档**：sage/sol 0.84×、flex_fused 0.93× —— 收益最小。
6. **two-pass 不是「更大更慢」**：896x512x56f 两遍 68.405 s / 峰值 8448 MiB，
   对比 864x480x56f 单遍 8 步（79.445 s / 9661 MiB）—— **画幅更大反而又快又省**
   （首遍 448x256 画布小，精修段只 3 步重噪而非 8 步）。
   注：画幅不同（896x512 vs 864x480），不是同几何对照；同几何单遍两遍对照未测。

**不成立的预期（改口径）**：
- 「采样段 ≈ 1/2 / 1/4」（T4）→ 实测 0.60–0.79×，固定开销稀释。
- 「DWD 比非 DWD 快」→ 实测 DWD 更贵（整权重覆盖更多）。
- 「bf16 是精度升级」→ 本机性能倒退 3.54×。
- 「p1-noaudio 省 tokens」→ 双流家族，`audio=False` 无意义。
- 「pi4/pi2 步均下降」→ 步均上升，省的是步数。
- **「Plato TE 减负 → 宿主常驻降」（T7）→ 先修假账再判**：`release_role` 不清
  `resident_bytes`，常驻账是装载时旧数。修后 cpu-vs-cpu 同 prompt 对：donor 宿主
  **8.70 GiB** vs 32B **25.26 GiB**（省 16.56 GiB），墙钟 **90.520 vs 104.537 s
  （快 13.4%）**。旧账（15.17 GiB / 113.449 s / 慢 8.5%）是 donor 走 bf16 反量化档
  的产物（0.43 GB/s vs 32B 1.38 GB/s），该档已删。**plato 既快又省**，代价换到数值侧
  —— key 对着 bf16 donor hidden 拟合，重标前质量账不作数（§5.5）。
- **「`--residency off` 是正解」→ 单发账推连发，判错**：`off` 这一发宿主
  28.43 → 22.68 GiB、墙钟 0.87×，但**下一发要重读磁盘**。保留家族默认 `"cpu"`。

**待件 / BLOCKED**：VDN pruned 腿（curve 件，官方仓库无）、VDN 标准基座腿（全量
fl2va 31.7 GB，alt_files 无 CLI 取件路径）、TAE（`taeh3.safetensors` 仍 Neo 侧件，
仓库无）、nvfp4 档（清单无 nvfp4 码直挂件）。

**已解阻**：upscaler —— 清单新增直链源 `modelscope:alex191/minimax_h3_latent_upscaler_3d_fp16.safetensors`
（690,592,672 B，sha256 `043e5a48…55c2`），t9-twopass 腿跑通（68.405 s，峰值 8448 MiB）。
**落名 ≠ 出厂名**，two-pass / upscale 腿必须显式
`--model upscaler=minimax_h3_latent_upscaler_3d_fp16.safetensors`。

**未测（时间盒）**：tea × sage/sol 组合、640x352 无-key 基线（plato 对照）、
T1 几何（640x352）的完整腿矩阵、TAE 预览腿（`--tae`，件仍缺）。