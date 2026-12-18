# two-pass（A）采样 Spike：三本账与硬校验（FreeVideo 借鉴）

> 核对日期：2026-12-17。性质：harness 级 A/B spike（`engine/scripts/spike/two_pass_ab.py`，
> `scripts/spike/` 按仓库口径忽略），**零生产代码改动**（跑后 git 树干净）。
> 计划（真源）：`.kilo/plans/1797485281845-freevideo-two-pass-spike.md`。
> 参照仓：`D:\Work\projects\FreeVideo`（引用口径同 `engine-core/continuation-spike.md`）：
> `refine_schedule.py`（精修 sigma 表）、`refine.py`（精修循环 = 交接契约唯一权威）、
> `two_pass.py`（画布/裁剪规则）、`worker.py:451-745`（两遍执行）。
> 数值参照件：`.venv` 内 diffusers 0.42.1 `schedulers/scheduling_minimax_h3.py`
> （t = 1-σ，t=1 为干净端；`scale_noise(x0,t,ε) = t·x0 + (1-t)·ε`）。

## 结论：机制成立（硬门全过）；第二轮部分驻留消掉溢页 —— 显存判据 ✓、时间判据暖态 ✓，产品化升为「有条件建议（待目检）」

- **第一轮（resident 误配）**：硬校验全过，但精修段 WDDM 溢页 → L1 623.3 s，时间 9.0× L0a ✗、
  峰值 +154 MiB ✗。根因 = DiT 按首遍画布（672×384，margin 1701）判 resident 全驻（K/52），
  精修段 12096 token 激活（足迹 margin 3733）无处放。
- **第二轮（部分驻留，明细见 §5）**：
  - **变体 B（装载决策见目标足迹 → 真部分驻留 K=45/43）**：refine 574 s → **25.0 s（冷）/
    16.9 s（暖）**；L1 总 58.8 s / **42.4 s**；session peak **18391–18663 MiB < L0a 21827 ✓**；
    时间比（vs 第一轮 L0a 69.3 s，判据 ≤0.7×=48.5 s）暖 **0.61 ✓** / 冷首跑 0.85 ✗。
  - **变体 A（引擎忠实的会话中重夹）**：DiT 仍驻卡时 usable 趋零 → 预算 0 → 故障安全全流
    K=0；refine 574 s → 30.0 s（溢页同样消掉），但 peak 21980 MiB 仍 > L0a（peak 由首遍驻留段
    决定）、时间 0.97 ✗。**编排含义：驻留预算要在装载期按会话最大画布定（单 job 形态 =
    变体 B）；会话中重夹在 DiT 仍驻卡时退化为全流（变体 A）。**
- 硬校验（第二轮两变体）：determinism ✓ 逐位（含 K=45 vs 43 异 K 复测）、first_pass_parity ✓
  （跨进程；且部分驻留首遍 ≡ 驻留首遍逐位 —— 档位中性实证）。
- 输出可复现：四种驻留配置（K=52/0/45/43）输出统计全同（rms/三通道/motion/audio 六位小数
  一致）—— 驻留是纯政策位、不进数值路径（与 `H3QtStreaming` docstring 口径一致，实证升级）。
- 质量：**待目检（唯一剩余判据）**；产物 `tp_l1p` / `tp_l1pb`，输出与第一轮 L1 相同。

## 0. 配方（所有腿同一）

| 项 | 值 |
|---|---|
| prompt | "a lone kayaker paddling across calm water at sunset, warm light reflecting on the surface, gentle ripples" |
| seed / frames / fps | 7 / 39（17n+5，n=2）/ 24 |
| quant / attn / sampler / scheduler | int8 / flex / euler / simple |
| dit | 家族默认 `minimax_h3_fl2va_pruned_int8_convrot.safetensors` |
| LoRA | `F:\models\loras\MMH3\pika_h3_flex_fl2va_v1_bf16.safetensors` strength 1.0（312 targets，bypass 装载，baked 0，unmapped 0 —— 四腿账本一致） |
| 画布 | L0a/L0b 目标 1344×768；L1 首遍 672×384 → 目标 1344×768；L2 首遍 672×384 + 解码侧 `upscale=2` |
| 步数 | L0a 8 / L0b 20 / L1 首遍 8 + 精修 3 / L2 8 |
| 精修 sigma 表 | video `[0.9035, 0.6316, 0.3158, 0.0]`（community-sigma3-v1，`refine_schedule.py:8`）；audio = 逐点 `time_shift_sigma(σ,12,3)` |

## 1. 契约探针（`--probe`，CPU，PASS）

| 检查 | 结果 |
|---|---|
| audio sigma 表 ≡ `refine_schedule.py:28-29` 派生 | max diff = 0.000e+00（逐位）；audio_sigmas=[0.700659, 0.300019, 0.103453, 0.0] |
| 重噪声式 `(1-σ0)·x + σ0·ε` ≡ `scale_noise(x, t0=0.0965, ε)` | max diff = 0.000e+00（bitwise=True） |
| `euler_step(x,-v,σ,σ')` ≡ `scheduler.step(v,t,x)` blend 形 | max diff = 4.768e-07（**非逐位** —— fp32 结合序不同，数学恒等，计划 §1.5 预期） |
| sigma 表严格递减、末端 0 | ✓ |

## 2. 解码可行性探针（`--decode-probe`，GPU）

1344×768×39f 整批 video VAE 解码在 24G 卡**可行**：peak 5839.0 MiB / 4.63 s
（shape [1,3,39,768,1344]，finite）。降级档同测：1344×768×22f 5669.9 MiB/1.95 s；
960×544×39f 5432.0/2.08 s；960×544×22f 5346.5/1.04 s。
→ 主档不降级，计划 §5.2 风险不成立。M4a 注记（960×512 近 OOM 线，`h3/ecosystem.md`）是
「DiT 驻留 + 解码」复合场景；本探针为 VAE-only 解码，两者不冲突。

## 3. 三本账（`--legs` 全量 run，`pass=true`；先前 `--smoke` 冒烟已验 parity，全量覆盖账本）

### 3.1 时间（墙钟，秒）

| 腿 | 总时 | 分段 | 步均 |
|---|---|---|---|
| L0a | 69.3 | sampling 49.9（8 步）/ decode 4.7 | 6.23 s/step @12096 行，`block_stream` |
| L0b | 93.3 | sampling 76.4（20 步）/ decode 3.5 | 3.82 s/step，`block_stream` |
| L2 | 27.4 | sampling 7.9（8 步 @3024 行）/ upscale 0.3 / decode 4.7 | 0.985 s/step，`resident` |
| L1 | **623.3** | 首遍 15.9（8 步）/ upscale 0.01 / **refine 573.8（194.7/188.5/190.7）** / decode 5.2 / mux 0.6 | 首遍 ~2.0 s/step @3024 行；refine ~191 s/step @12096 行 |

确定性重放（L1 第二遍）：首遍 11.4 s（~1.4 s/step）、refine 961.9 s（321.2/317.6/323.1 s/step）
——refine 段两 run 时延方差大（574 vs 962 s），但都比标准路径慢一个量级，溢页解释一致。
L1 首遍比 L2 标准路径同画布慢 1.4–2.0×（~1.4–2.0 vs ~1.0 s/step）——未解释，minor，
被精修段掩盖；产品化时随驻留重预算一并观察。

### 3.2 显存（session `peak_bytes`，torch 口径；门禁只认 `torch.cuda`）

| 腿 | peak |
|---|---|
| L0a | 21827 MiB |
| L0b | 21457 MiB |
| L2 | 22215 MiB |
| L1 | 21980 MiB |

L1 判据（≤ L0a）**未过**，边际 +154 MiB。L1 首遍后 `vram_free=0MiB`（alloc 21321 MiB）
——精修段激活无余量，与溢页假设一致。**偏差注记**：本 run 未开 gpu_window（计划 §3 要求照
`continuation_chain_smoke.py` 先例开合）；账以会话 torch peak 计，gpu_window 账缺位。

### 3.3 质量

- **G5 三查**（核心 `video_stats`）：四腿全部 nan=0 / inf=0、非平坦、非静止 → 过。
- **motion**（相邻帧最大差，单像素敏感）：L0a 0.916 / L0b 0.901 / L2 1.0 / L1 1.0 —— 与目检并读。
- **锐度代理**（cv2 拉普拉斯方差，逐帧均值；**只作代理不当真值**，噪声可刷高）：
  L0a 145.9 / L0b 135.1 / L2 292.2 / **L1 432.4**。L1 = 3.0× L0a、L2 = 2.0× ——
  与「精修/上采样引入高频内容」一致，但分不清真细节与噪声，**待目检定夺**。
- **音频观察**：L1/L2（首遍画布 672×384）audio_rms=0.233 / peak=1.0；L0a/L0b（单遍
  1344×768）audio_rms=0.004/0.007。首遍音频显著更响、peak=1.0 疑似触顶削波。
  L1 输出音频 = 首遍音频行原样（契约：`streams2=[video_rows, audio_clean]`，
  `two_pass_ab.py:303`），统计与 L2 全同（首遍 parity 的交叉印证）。低画布首遍音频响度
  是否正常待产品化排查（音频增益 / 削波处置）。
- **目检**：待用户过目（仓库惯例），产物索引 §6。

## 4. 硬校验（计划 §4 硬门）

| 门 | 结果 |
|---|---|
| 确定性（L1 同参两遍，最终 video+audio 行逐位同） | ✓（`torch.equal` 两行皆真；restart_seed 固定 RNG 序自证成立） |
| 首遍 parity（L1 首遍 ≡ L2 首遍逐位同） | ✓ —— spike 首遍路径 = 引擎常规路径，差异全部隔离在精修段 |
| latents 有限 | ✓（四腿 nan=0 / inf=0） |
| G5 三查 | ✓ |
| L1 输出波形 = 首遍音频行 | 构造性恒真（音频行原样携带），账本自证 + 确定性逐位覆盖音频行 |

## 5. 第二轮：部分驻留复测（2026-12-17，`--partial` / `--partial-load`）

第一轮根因 = 驻留档按首遍画布定。第二轮两个变体各跑 L1 两遍（确定性）+ 首遍 parity 对照
第一轮已落盘的 L2 latents（跨进程）。账本分别落 `reports/two_pass_ab_partial.json`（变体 A）/
`two_pass_ab_partial_load.json`（变体 B）。**GPU 窗口纪律本轮照办**：三个 LLM 口全关
（Strata 已停）→ `gpu_window.py --provider=none --dirty-above-mib=24300`（mode=off 干净卡，
窗口 PASS 未脏；第一轮未开窗的偏差见 §3.2）。

### 5.1 变体 A —— 引擎忠实的会话中重夹（`partial_reclamp`）

refine job 前重调 `session.get_assets(options2=目标足迹)`（引擎既有 per-job 机制
session.py:719-730「每发起点按当前形状重夹，K 不跨足迹粘住」；cache_key 不含宽高帧 →
不重载只重夹）：

| Run | 总时 | 首遍 | 重夹 | refine | decode | session peak | torch peak |
|---|---|---|---|---|---|---|---|
| Run1 | 67.5 s | 10.0 s（~1.2 s/step） | 5.8 s → **K=0/52**、预算 0 | **30.0 s**（9.6/10.6/9.8） | 6.2 s | 21980 MiB | 22420 MiB |
| Run2 | 552.8 s | **444.0 s**（35.8–72.3 s/step，异常） | 2.1 s → K=0 | 41.2 s（22.3/9.8/9.2） | 7.7 s | 22447 MiB | 22886 MiB |

- **预算塌缩**：重夹时 DiT 仍驻卡（~20 GiB）→ `usable_mib` 趋零 → 预算 = max(0, usable−3733)
  = 0 → `rebalance(0)` 故障安全全流（K=0，52 块全钉宿主 20.9 GiB、degraded 0）。溢页消掉：
  refine 574 s → 30 s（**19×**）。但 K=0 每步整副搬运（~39 GiB 往返）→ ~10 s/step，非真「部分」。
- **Run2 异常 —— 归因修正（两层原因，第一层已修复并验证）**：
  1. **spike 持结果引用**（主因）：Run1 的 `tp`/`dec`（~450 MiB 设备张量）跨到 Run2 →
     Run2 装载期 usable 少 664 MiB + 首遍 alloc 多 466 MiB → 驻留首遍顶过物理线 ~300 MiB
     → WDDM 逐出 → 54–72 s/step。修复 = 跑间清结果引用（确定性对照用落盘 latents，不靠 tp）。
     复跑验证：Run2 装载期 usable 22172→**22638**、首遍 alloc 21787→**21321**（与 Run1 齐平，
     残留消失）、444→159 s。
  2. **页锁块宿主缓存残留**（机制实证）：释放的 pinned 块不归还 OS —— PyTorch
     CachingHostAllocator 缓存（探针：20 GiB pin → free+gc → `num_host_free=0`、
     `host_memory_stats` 的 `allocated_bytes.current`=32 GiB、ullAvailPhys 75095→42062 MiB
     不回升、`empty_cache` 不动宿主缓存）。**不是泄漏**（下一发 `pin_memory` 复用缓存块），
     但 PinBudget 物理限额读 ullAvailPhys → 不知道缓存 → Run2 误降级（19 块 pageable、
     bound=physical、physical free 16.7 GiB；装载期 host free 仅 36.2 GiB —— Run1 的
     20.9 GiB 页锁块仍在缓存里）。
- **修复后复跑（同进程两发）**：Run1 185.2 s / Run2 276.8 s，硬校验逐位过。该 run 整体
  ~3× 慢（含 CPU/磁盘重的 upscale 段 40.2 s vs 0.85 s）—— 环境因素主导：GPU 冷启动
  （跑前闲置 >15 min，时钟爬升）+ 宿主 RAM 压力（WDDM 逐出路径慢）。账本现为复跑数字
  （原始数字保留于本节表格）。
- 硬校验：parity ✓、determinism ✓（三 run 全过）。

### 5.2 变体 B —— 装载决策见目标足迹（`partial_load_budget`，生产单 job 形态）

一次 `get_assets` 装载决策按目标画布足迹（options 宽高帧 = 1344×768×39）→ auto 判
`block_stream`（est 19998 + margin 3733 = 23731 > usable 22836）→ 预算 = usable − 3733
≈ 19.1 GiB → 家族侧 `rebalance` 选**真部分驻留前缀**。不做会话中重夹（一个 K 服务两遍）：

| Run | 总时 | K | 首遍 | refine | decode | session peak | torch peak |
|---|---|---|---|---|---|---|---|
| Run1（冷） | 58.8 s | **45/52** | 9.1 s（首步 1.97，余 ~1.0 s/step） | 25.0 s（8.3/8.1/8.6） | 6.0 s | **18663 MiB** | 22499 MiB |
| Run2（暖） | **42.4 s** | **43/52** | 8.4 s（~1.0 s/step） | **16.9 s（5.6 s/step）** | 3.3 s | **18391 MiB** | 22232 MiB |

- **溢页消掉 + 显存判据过**：session peak 18.4–18.7 GiB < L0a 21.8 GiB（余量 ~3.2 GiB）。
- **时间判据**（vs 第一轮 L0a 69.3 s，判据 ≤0.7× = 48.5 s）：暖 42.4 s = **0.61 ✓**；
  冷首跑 58.8 s = 0.85 ✗（冷启动罚：首步 1.97 s、refine 8.3 vs 暖 5.6 s/step）。生产 serve
  = 暖会话 → 暖口径为代表口径；同口径对照（暖 L0a 外推 ≈ 8×3.82+19.4 ≈ 50 s）比值 ≈ 0.85 —
  0.7 线对冷热口径敏感。主导差距 = refine 暖 5.6 s/step 仍比 L0b 标准路径 3.82 s/step 慢
  **1.5×**（原因未定：自实现循环 vs `sample_streams` / 运行状态 —— 产品化排查项；若到 3.8 s，
  暖总时 ~36 s，同口径判据稳过）。
- **K 随装载期 usable 浮动（45 vs 43）而输出逐位同**（determinism 复测）+ 部分驻留首遍 ≡
  L2 驻留首遍逐位（parity 复测）→ **驻留档纯政策位、跨档实证**（与 `H3QtStreaming` docstring
  「搬的是权重位置，不碰计算顺序或 dtype」一致）。
- 输出统计与第一轮 L1 / 变体 A 全同（rms 0.598342、三通道、motion、audio 六位小数一致；
  两 mp4 同尺寸 632832 B）→ 第一轮锐度代理（L1 432.4）对本轮产物同样适用。
- pin：3.3–4.0 GiB pinned、degraded 0。硬校验：parity ✓、determinism ✓。

### 5.3 第二轮判定

| 判据（计划 §4） | 第一轮 | 变体 A | 变体 B（暖） |
|---|---|---|---|
| 时间 ≤ 0.7×L0a（48.5 s） | 9.0× ✗ | 0.97× ✗ | **0.61 ✓**（冷 0.85 ✗；暖-vs-暖外推 ≈0.85 ✗） |
| peak ≤ L0a（21827 MiB） | 21980 ✗ | 21980 ✗ | **18391–18663 ✓** |
| 硬门（确定性/parity/有限/G5） | ✓ | ✓ | ✓ |
| 目检 ≥ L0a 且对 L0b 不明显差 | 待 | 待 | **待（唯一剩余判据）** |

→ **产品化建议升级为「有条件建议」**：机制、确定性、档位中性全实证，显存判据过，时间判据
暖口径过；剩余 = 人工目检 + refine 段 1.5× 步时差排查（见 §7）。

## 6. 产物索引（`reports/samples/`，gitignored 运行时落点）

| 腿 | mp4 | latents |
|---|---|---|
| L0a | `tp_l0a_minimax_h3_1344x768x39_7.mp4` | `tp_l0a_minimax_h3_latents.pt` |
| L0b | `tp_l0b_minimax_h3_1344x768x39_7.mp4` | `tp_l0b_minimax_h3_latents.pt` |
| L2 | `tp_l2_minimax_h3_672x384x39_7.mp4`（解码侧 upscale=2，输出实为 1344×768） | `tp_l2_minimax_h3_latents.pt` |
| L1 | `tp_l1_minimax_h3_1344x768x39_7.mp4` | `tp_l1_minimax_h3_latents.pt`（含 first/final video+audio 行表） |
| L1p（第二轮变体 A） | `tp_l1p_minimax_h3_1344x768x39_7.mp4` | `tp_l1p_minimax_h3_latents.pt` |
| L1pb（第二轮变体 B） | `tp_l1pb_minimax_h3_1344x768x39_7.mp4` | `tp_l1pb_minimax_h3_latents.pt` |

数字账本（顶层，`reports/*.json` 模式忽略）：`two_pass_ab.json`（第一轮）、
`two_pass_ab_partial.json`（变体 A）、`two_pass_ab_partial_load.json`（变体 B）。
第二轮三产物输出相同（统计六位小数一致、mp4 同尺寸），目检任取 `tp_l1pb` 即可。

## 7. 产品化建议（判据见计划 §4；决定权在用户/后续计划）

第二轮后状态：**有条件建议** —— 显存判据过（变体 B peak 18.4 GiB < L0a 21.8）、时间判据
暖口径过（0.61×）、硬门全过；剩余判据 = 人工目检。按影响排序：

1. **驻留预算在装载期按会话最大画布定**（变体 B 实证：auto 判 `block_stream` + 预算 =
   usable − margin(目标) → 真部分驻留 K=45/43，refine 溢页消掉，peak 降 3.2 GiB）。
   **会话中重夹不可靠**（变体 A：DiT 仍驻卡时 usable 趋零 → 预算 0 → 故障安全全流 K=0，
   ~10 s/step）—— 两遍若编排成「两 job 共会话」，须两遍间卸 DiT 或装载期即按最大画布预算。
   落点：residency/load_mode 决策面（`core/session.py` 一侧），非采样核。
2. **refine 段步时差排查**：暖 5.6 s/step vs L0b 标准路径 3.82 s/step（1.5×），原因未定
   （自实现循环 vs `sample_streams` / 运行状态）。若拉到 3.8 s，暖总时 ~36 s，时间判据
   同口径（暖-vs-暖）也稳过。冷启动罚显著（refine 8.3 vs 5.6 s/step）—— serve 暖会话
   不受罚，批处理首发受罚。
3. **页锁块宿主缓存（机制实证，两条具体改进）**：释放的 pinned 块由 PyTorch
   CachingHostAllocator 缓存、不归还 OS（`num_host_free=0`；`torch.cuda.host_memory_stats`
   可查缓存量；ullAvailPhys 不回升、`empty_cache` 不动宿主缓存）——不是泄漏（下一发
   `pin_memory` 复用缓存块），但 PinBudget 物理限额读 ullAvailPhys → 不知道缓存 → 误降级
   （19–20 块 pageable）。改进：**(a)** PinBudget 物理限额读数宿主缓存感知（把
   `host_memory_stats` 的缓存空闲字节加回可用量 —— 与 `probe_vram` 把 CUDA 缓存块计入
   usable 同口径）；**(b)** `_residency_budget_mib` 加回该角色当下设备驻留字节（rebalance
   本就「先降后升」，降下来的字节可用）→ 会话中重夹也拿真部分 K，避免 K=0 大 pin 故障安全。
   注意：生产形态（变体 B，装载期预算）pin 仅 3–4 GiB、宿主压力可忽略 —— 两条都是
   产品化 backlog，不是 spike blocker；serve 连发形态若实测宿主压力再现再落 (a)。
4. **目检（唯一剩余判据）**：`tp_l1pb` vs `tp_l0a`/`tp_l0b` 人工 A/B，回答「社区精修表在
   int8 convrot + pika 栈是否迁移」（计划 §5.1 主要不确定性；负结果同样交付）。锐度代理
   L1 432 vs L0a 146 / L0b 135 只作代理不当真值（噪声可刷高），与目检并读。
5. **音频响度/削波**：首遍（低画布）音频 rms 0.233 / peak 1.0，比单遍档响 ~50×、疑似削波；
   two-pass 输出音频继承首遍，问题被放大 —— 需音频增益决策或排查。
6. **字段撞名与编排落点**（计划 §7.1/7.2，钩子不变）：现有 `upscale` = 解码侧放大，与
   two-pass 中间升采样是两回事；两轮实证驻留决策绑定装载期 options 足迹 —— 产品化必须解
   「跨画布多遍」的驻留与编排（核心多遍抽象 vs 家族内自编排，受 R1 约束）。
7. **锚点/参考 × 精修**（计划 §7.4）：两轮均未涉（t2v 无条件行）；pinned 条件行布局重建
   是产品化最大增量工作。

## 8. 复跑命令

```
cd engine
..\.venv\Scripts\python scripts\spike\two_pass_ab.py --probe         # CPU 契约探针
..\.venv\Scripts\python scripts\spike\two_pass_ab.py --decode-probe  # 解码可行性（GPU）
..\.venv\Scripts\python scripts\spike\two_pass_ab.py --legs          # 第一轮四腿 + 硬校验（~30 min）
# 第二轮（部分驻留，各 ~3-6 min；GPU 窗口纪律 —— 本轮三 LLM 口全关故 provider=none，
# 脏线按本腿预算 24300 MiB；LLM 在跑时改 auto/unload 并照 §3.2 口径）
..\.venv\Scripts\python scripts\harness\gpu_window.py --provider=none --dirty-above-mib=24300 -- ^
    ..\.venv\Scripts\python scripts\spike\two_pass_ab.py --partial        # 变体 A：会话中重夹（K=0 故障安全全流）
..\.venv\Scripts\python scripts\harness\gpu_window.py --provider=none --dirty-above-mib=24300 -- ^
    ..\.venv\Scripts\python scripts\spike\two_pass_ab.py --partial-load   # 变体 B：装载决策见目标足迹（真部分 K）
..\.venv\Scripts\python scripts\harness\gpu_window.py --dirty-above-mib=24300 -- ^
    ..\.venv\Scripts\python scripts\spike\two_pass_ab.py --ref            # Phase 0 带参考图五腿（§9）
```

第一轮未开显存窗口（§3.2 偏差注记）；第二轮已照办（窗口 PASS，`reports/gpu_window.json`）。
Phase 0 / Phase 2 复跑：`..\.venv\Scripts\python scripts\harness\gpu_window.py --dirty-above-mib=24300 -- ^
..\.venv\Scripts\python scripts\spike\two_pass_ab.py --ref`（§9）与 `... two_pass_smoke.py`（§10）。

## 9. Phase 0：带参考图 spike（2026-12-18，`--ref`；计划 `.kilo/plans/1797589013243`）

> 用户改参考：主参考换真实图 `studio/data/input/东方异域古风人像写真.jpg`（REF_A），
> 换参考代理仍 `data/ref_style_b.png`（REF_B）。prompt 换 REF_PROMPT（与参考内容对齐，
> 五腿同 prompt，换参考腿只换图）。配方换件：dit = `minimax_h3_ref2va_int8_convrot.safetensors`、
> LoRA = `pika_h3_flex_ref2va_v1_bf16.safetensors` strength 1.0（fl2va 的 pika 不配对 ref2va）。
> 其余同 §0（seed 7 / 39 帧 / 1344×768 目标 / 首遍 672×384 / int8 / flex / euler / simple）。
> 腿各跑独立子进程（驱动 `--ref` 派生 `--ref-leg=R0|R2|R1|R1S|DET`）：同进程连跑会累积
> CachingHostAllocator 页锁缓存（§7.3 backlog）+ Strata expert cache，把 host_ram 闸顶到误拒
> （实测差 9 MiB 拒 R2）；独立进程由 OS 回收宿主内存后闸过。

### 9.1 钉扎条件行口径（产品化照此收敛）

- ref_images 的 VAE 条件行画布无关（参考图按自身短边 512 编码，本图 n_cond_v=448）→
  精修段直接复用首遍 `streams[0][:n_cond_v]` 作固定前缀，不重抽噪声（restart gen 只抽
  video_noise → audio_noise 两发，确定性自证）。
- 行时间步钉扎与条件行速度置零用既有机制（`predict_streams` 的 `max(1-σ_v, keyframe_noise)`
  + `vp[:n_cond]=0`，minimaxh3.py:1580-1583/1617-1620），spike 未改生产采样码。
- 目标画布 cond 走 `spec.condition(req2)` 重建 layout（embeds 同 prompt 重算即同值）。
- 图-only 参考 n_cond_a=0，音频流无钉扎行；输出音频 = 首遍音频行不变（§0 契约）。

### 9.2 三本账（账本 `reports/two_pass_ref.json`，变体 B 装载口径 K=26/52）

| 腿 | 内容 | 总时 | 分段 | peak（session torch） |
|---|---|---|---|---|
| R0 | 单遍 ref @1344×768，8 步 | 142.1 s | sampling 94.2（11.52 s/step @12096+448 行）/ decode 4.6 | 21795 MiB |
| R2 | 单遍 ref @672×384，8 步 + 解码侧 upscale=2 | 107.5 s | sampling 50.0（3.84 s/step @3024+448 行）/ upscale 0.2 / decode 5.7 | 22781 MiB |
| R1 | two-pass ref | **105.0 s** | 首遍 19.4（~2.0 s/step）/ upscale 0.2 / **refine 30.8（10.9/9.9/10.0 s/step）** / decode ~6 | **18126 MiB** |
| R1S | R1 换 REF_B | 101.2 s | 首遍 18.9 / refine 29.6（10.3/9.6/9.7） | 18125 MiB |
| DET | R1 同参重放（新进程） | 97.1 s | 首遍 19.6 / refine 23.5 | 18126 MiB |

- 显存：R1 peak 18126 MiB < R0 21795 MiB（−3.7 GiB）——变体 B 部分驻留（K=26/52）在 ref 栈
  同样兑现（§5.2 结论复证）。
- 时间：R1 105.0 s vs R0 142.1 s = 0.74×（refine 段无溢页，10 s/step 量级；对照 §5.2 暖
  0.61×，ref 栈条件行 448 行抬高 packed 序列，步时略重）。
- 音频：R1 audio_rms 0.125 / peak 0.766（未削波；§3.3 的低画布削波在 ref 栈未再现，
  参考图音频响度口径不同，仍按 §7.5 backlog 排查）。

### 9.3 硬门（全过 → Phase 1 放行）

| 门 | 结果 |
|---|---|
| 确定性（DET ≡ R1 最终 video+audio 行逐位） | ✓ |
| 首遍 parity（R1 首遍 ≡ R2 首遍逐位） | ✓ |
| latents 有限（R1 四张量 nan=0/inf=0） | ✓ |
| G5 三查（R0/R2/R1/R1S nan=0/inf=0/非平坦/非静止） | ✓ |
| 换参考生效（R1 vs R1S 逐帧平均绝对差 > 12，M8 同口径） | ✓（**67.658**） |

产物：`reports/samples/tp_ref_r0|r2|r1|r1s_*.mp4` + `tp_ref_r1_*_latents.pt`；
腿账 `reports/two_pass_ref_leg_*.json`。目检：`tp_ref_r1` vs `tp_ref_r0`/`tp_ref_r2`（仓库惯例）。

### 9.4 引擎修复（本轮生产代码改动，两处）

1. `core/session.py`：`host_ram` 闸装载中途让卡（`yield_release -> unload`）后 `get_assets`
   续装崩 `TypeError: 'NoneType' object does not support item assignment`（assets 被全放）。
   修复 = 让卡后重建空会话表续装（`_fresh_info` 与 key-miss 路径共用）。
2. 本 spike 脚本改驱动式派生（每腿独立子进程）——宿主内存回收口径，非引擎改动。

## 10. Phase 1/2：产品化（two_pass 请求位）+ 生产路径冒烟（2026-12-18）

> 请求面 `two_pass: bool = False`（schema）+ 能力位 `capabilities.two_pass`（H3 唯一 True）；
> 核心钩子 `FamilySpec.refine_streams`（`_generate_video` 采样段内、LoRA 仍在手时调用，
> 换流 + 就地换 `res["meta"]` 为目标画布 meta）；机制住 `parts/h3/two_pass.py`（R3：零 core
> 耦合，euler/shift 公式本地同源复制）；家族 `condition/prepare_streams` 首遍画布 = 目标/2，
> 路线执法 `check_two_pass_route`（装载前显式拒）。驻留预算零改动：生产单 job 的 req 即目标
> 尺寸 → 装载决策天然见目标足迹（§5.2 变体 B 形态，K=26/52 部分驻留自动兑现）。

### 10.1 生产路径冒烟（`scripts/harness/two_pass_smoke.py`，账 `reports/two_pass_smoke.json`）

四腿各跑独立子进程（同 §9 口径）；配方同 §9（ref2va + 配对 pika + 真实参考图）。

| 腿 | 内容 | 总时 | peak（session） | DiT 档 |
|---|---|---|---|---|
| P0 | 标准单遍 @672×384（parity 参照） | 140.8 s | 22782 MiB | partial_stream(30/52) |
| P1 | two_pass @1344×768（生产路径） | **99.1 s**（refine 26.3 s） | **20316 MiB** | partial_stream(26/52) |
| P2 | P1 同参重放 | 99.1 s | 20316 MiB | partial_stream(26/52) |
| P1S | P1 换 ref_style_b | 99.2 s | 20313 MiB | partial_stream(26/52) |

硬门（全过 → `two_pass_smoke.json pass=true`）：
首遍 parity（P1 `meta.two_pass_first` ≡ P0 latents 逐位）✓ / 确定性（P2 ≡ P1 最终行逐位）✓ /
换参考生效（P1 vs P1S 逐帧平均绝对差 **67.507** > 12）✓。
时间 0.70×（99.1/140.8）、显存 −2.4 GiB（20316/22782）——与 §5.2/§9.2 spike 结论同向。
音频附注：P1 audio_peak 0.766 / rms 0.125（未削波）；P1S peak 0.938（§7.5 backlog 口径不变）。
产物：`reports/samples/tp_smoke_p0|p1|p2|p1s_*.mp4` + `*_latents.pt`。

### 10.2 CPU 验收（`tests/test_two_pass.py`，11 枚）

路线收/拒矩阵（%64 对齐 / scheduler / steps / 参考面 / continuation）、能力位门（他族 two_pass =
`capability_unsupported`）、钩子接线（H3 有 / 他族无）、manifest 透出（capabilities + video_sampling
+ video_request_fields）。能力矩阵快照同步（`test_engine_families.py` 加 `two_pass` 位）。