# ComfyUI 加载策略对比（vs neolab TE-first）

日期：2026-12-05 · 参照：`F:\comfy\Comfyui-WF-2026.8.8\ComfyUI`（WF 分支）· neolab 侧：krea2 TE-first 实测（`reports/M6_te_first_krea2.json`，峰值 13146 MiB / reserved 峰 16692 MiB）

> 范围说明：WF 分支新增的 aimdo 系（`comfy/memory_management.py` 文件 backing 权重流、`comfy/model_prefetch.py` malloc_graph/prefetch）是专用加速器集成，不属于通用加载策略，本文不展开。核心 `comfy/model_management.py` 与上游同构。

## 1. ComfyUI 核心机制

### 1.1 装载入口：按需、按节点、图序驱动
- 所有 GPU 装载唯一入口 `load_models_gpu()`（model_management.py:939），由节点触发：
  - **TE**：`CLIPTextEncode` → `clip.load_model(tokens)`（sd.py:469-474）→ `load_models_gpu([clip_patcher], memory_required=est)`
  - **DiT**：`KSampler` → `prepare_sampling`（sampler_helpers.py:188-204）→ `estimate_memory(model, noise_shape, conds)` → `load_models_gpu([model]+aux, memory_required, minimum_memory_required)`
  - **VAE**：sd.py 多处（:1350-1562），按 budget 部分装载
- `estimate_memory`（sampler_helpers.py）调 `model.model.memory_required(noise_shape×2, cond_shapes)`：**按 latent/条件形状估算权重+激活的总推理显存**，分"完整"（batch×2，CFG）与"最小"（batch×1）两档。
- 装载顺序 = 图拓扑（t2i 天然 TE→DiT→VAE），**没有硬编码的角色顺序策略**。

### 1.2 Smart memory = 跨 prompt LRU 缓存 + 压力驱动驱逐
- 所有已加载模型驻留 `current_loaded_models`（最近用插 index 0）。
- 装载新模型前 `free_memory(required*1.1 + extra_mem, device)`（:999-1004）：
  - `memory_to_free = memory_required − get_free_memory(device)`（:913）
  - 驱逐排序 `(-offloaded_mem, refcount, memory_size, index)`（:905-908）
  - `model_unload(memory_to_free)` 支持**部分驱逐**到 CPU RAM（`partially_unload`，:835-845）；卸载去向 = `text_encoder_offload_device()` = CPU（:1213-1217），**不丢权重，留在内存**
- prompt 结束后**默认全部驻留缓存**（第二条 prompt 免装载，吞吐大头）；仅 `--disable-smart-memory` 触发 `unload_all_models()`（execution.py:842-843）。
- OOM：打印 `torch.cuda.memory_summary()` + `unload_all_models()`，**不自动重试**（execution.py:646-650）。

### 1.3 空闲显存口径与碎片守卫
- `get_free_memory` = 驱动空闲（`mem_get_info`）+ **torch 缓存块**（`reserved − active`）（:1855-1863）→ 缓存块算可用（比 neolab `check_budget` 只看驱动空闲乐观）。
- **碎片守卫**（free_memory:930-936）：卸载过模型 → `soft_empty_cache()`；没卸但 `mem_free_torch > mem_free_total × 0.25` → 也 `soft_empty_cache()`（synchronize + empty_cache + ipc_collect，:2153-2169）。

### 1.4 余量常数
- `EXTRA_RESERVED_VRAM`：Linux 400MB / **Windows 600MB，>15GB 卡再 +100MB**（:877-881）；`--reserve-vram` 可覆盖（:883-885）。
- `minimum_inference_memory = 0.8GB + extra_reserved`（:890-891）。

### 1.5 TE 放置策略（:1213-1247）
- LOW/MED/NO_VRAM 档：TE 恒 CPU。
- NORMAL/HIGH_VRAM 档：`should_use_fp16(prioritize_performance=False)` 为真才 GPU，否则 CPU。
- 大模型（>1GB）初始放置：`mem_gpu_free > mem_cpu_free×0.5 且 size×1.2 < mem_gpu_free` 才放 GPU（:1244），否则 CPU。
- `CLIPLoader` 暴露 `device:"cpu"` 显式选项（nodes.py:1024）。

### 1.6 紧张显存的逃生门
- **权重 patching / 部分装载**：`lowvram_model_memory` 预算（:1020-1034）——只把部分权重放 GPU，其余 forward 时从 CPU 流式补；`MIN_WEIGHT_MEMORY_RATIO=0.4`（NVIDIA 为 0.0）（:458-460）。
- `VAEDecodeTiled` 节点分块解码（nodes.py:348）。
- VRAMState 由 CLI 旗标定（--lowvram/--novram/--highvram/--gpu-only），默认 NORMAL_VRAM，**不按空闲显存自动降档**（:573-597）。

## 2. 与 neolab 对照

| 维度 | ComfyUI | neolab（现状） |
|---|---|---|
| 装载触发 | 按节点按需（load_models_gpu） | 按 pipeline 分阶段（角色化） |
| 顺序来源 | 图拓扑（t2i 天然 TE 先） | 硬编码策略 `condition_before_denoiser` |
| 阶段间驻留 | 缓存 + 压力驱逐（TE 留到 DiT 要显存才逐） | 显式卸载 `te_unload_after_condition` |
| 卸载去向 | pinned CPU RAM（warm，可复用） | 彻底释放 |
| 峰值显存 | 不最小化：放得下就同驻；放不下时动态驱逐 ≈ TE-first 剖面 | 构造性最小化（实测 13146 MiB） |
| 跨 run | LRU 缓存，第二条 prompt 免装载 | 每 run 全量重读 |
| 紧张显存 | 权重分块流式装载 + VAE 分块 | budget 门拒 + trim_pool（16GB 未测） |
| 碎片处理 | 25% 守卫 → soft_empty_cache | 无（容忍 reserved 16692 vs allocated 13146） |
| 空闲口径 | 驱动空闲 + 缓存块 | 仅驱动空闲（保守） |
| 余量 | 600-700MB（Win，按卡容量分档） | ~1300MB（18000 − 16692） |
| 装载预算 | 形状感知（weights+激活按 latent 形状估算） | 静态实测 budget_peak_mib |
| OOM | summary 日志 + 全卸，不重试 | 事前 budget 门 |
| run 后 | 默认驻留缓存 / --disable-smart-memory 全卸 | 角色化释放（更细粒度） |

## 3. 核心判断

1. **ComfyUI 没有显式 `condition_before_denoiser`**——t2i 图拓扑天然 TE 先，显存紧张时 `free_memory` 在 DiT 装载前动态驱逐 TE。在 24G 卡上 TE+DiT 同驻放不下时，其**有效显存剖面收敛到与我们 TE-first 相近**（~13-14GB 峰）。
2. 差异是哲学：**ComfyUI = 缓存吞吐优先、峰值靠压力管理**（交互式多发出图）；**neolab = 确定性峰值优先、无缓存**（嵌入式批处理）。24G 卡上我们的 denoiser-first 旧序会 OOM 而 ComfyUI 不会（它会逐 TE）——说明 TE-first 不是"我们的偏门"，而是紧卡上的必然收敛序。
3. 我们相对 ComfyUI 的净优势：峰值确定（不赌 OOM）、事前门拒、阶段间立即释放（比"prompt 后才清"更细）。净劣势：无跨 run 缓存（每 run 重读盘）、无碎片守卫（reserved 比 allocated 高 3.5GB）、无形状感知预算。

## 4. 可借鉴点（按 ROI 排序）

1. **阶段边界碎片守卫**（直接解 16GB 问题）：TE 卸载后、DiT 装载前，若 `torch缓存块 > 0.25 × mem_free_total` → `torch.cuda.empty_cache()`。
   - 按实测代入：TE 卸后缓存块 ≈ 9.9GB（resv 10068 − 条件输出小 alloc），驱动空闲 ≈ 14.4GB → 比值 ≈ 41% > 25%，**守卫会触发**；empty_cache 后 DiT 全新 cudaMalloc 12900 → reserved 峰收敛到 ~13.5-14.2GB。
   - 预期效果：**16GB 卡（可用 ~15.8GB）变得可行**（现 reserved 峰 16692 > 15.8 必 OOM）；24G 卡上代价 = 每 run 一次 cudaMalloc（~1-2s 量级，摊到 8+ 步）。
   - 配套：`budget_peak_mib` 需从 18000 下调到 ~15000 才能让 16G 卡过门（否则门先拒）。
   - 风险：empty_cache 在阶段边界（非步内），不应触发 M6 的 3.7s/step 慢路径——但必须实测（E1）。
2. **形状感知的装载预算**：`estimate_memory` 按 latent 形状估激活，装载门随分辨率/视频帧数自适应；我们是静态实测值。高分辨率/长视频场景值得引入。
3. **TE 常驻 CPU RAM warm 缓存**：ComfyUI 最大吞吐优势（第二条 prompt 免读盘）。neolab 可给 condition 阶段加 `keep_cpu_copy`（pinned host RAM，零显存代价）。改动较大，取决于 Strata 内存模型，先做 PoC。
4. **OOM 诊断钩子**：OOM 时打印 `torch.cuda.memory_summary()` + 强制全卸。低成本、高调试价值（harness 尤其受益）。
5. **空闲口径对齐**：诊断/报告用"驱动+缓存"双口径（`get_free_memory(torch_free_too)` 语义）；**门禁仍用驱动空闲**（保守正确）。

## 5. 不借鉴

- 权重 patching 流式装载：工程量大，仅 <12GB 卡需要；budget 门 + 碎片守卫路径更简单。
- HIGH_VRAM 全驻留 / 跨 prompt LRU 缓存：与确定性峰值目标冲突；若将来要批量吞吐，以借鉴点 #3 的形态 reintroduce。
- VRAMState 按旗标手动降档：我们按实测 budget 自动门控，已是更优形态。

## 6. 后续实验建议

- **E1（优先）**：实现阶段边界碎片守卫（te_unload 后、denoiser_load 前，25% 阈值），重测 krea2 256x256/8st：预期 reserved 峰 16692 → ~14GB、步时持平、16GB 卡可行；budget_peak_mib 同步评估下调至 ~15000。
- **E2**：OOM 诊断钩子（memory_summary + 全卸）。
- **E3（大）**：TE CPU warm 缓存 PoC，量化第二条 prompt 的 condition 阶段提速。

## 7. E1 实测结果与新发现（2026-12-05，碎片守卫落地后）

### 7.1 E1：碎片守卫落地验证（krea2 256x256/8步/int8，TE-first）

窗口：`gpu_window.py --perf --hold-down`（`reports/gpu_window_frag_guard.json`）。`window_dirty=True`：
Strata 自动回卡循环（hold-down 重卸 28 次，nvidia-smi used 峰 23833 MiB 超脏线）——**引擎侧数字是
进程本地的（torch 账、逐位判据），不受外部争用影响**；墙钟受 page cache 冷热影响，不跨窗口比。
冒烟：`reports/M6_frag_guard_krea2.json`（PASS，逐位可复现）。

| 指标 | 基线（无守卫） | E1（有守卫） | Δ |
| --- | --- | --- | --- |
| denoiser_load reserved 峰 | 16692 MiB | **12984 MiB** | −22% |
| sampling reserved | 16692 | **13028** | −22% |
| decode reserved 峰 | 16700 | **13582** | −19% |
| allocated 峰 | 13146 | 13148 | ≈0（PNG 逐位同） |
| 步时 | 0.659 s/step | 0.095 s/step | 不跨窗比（见下） |
| fragment_guards | — | 1（`pre_denoiser_load`） | 按设计触发 |

- 守卫触发账（sidecar `fragment_guard_log`）：TE 卸后 `allocated=34 / reserved=10068 /
  cache_blocks=10034 > 25%×22607` → `empty_cache()` 交还段 → DiT 全新 cudaMalloc →
  reserved 收敛到 allocated 层。§4.1 的预期「reserved 峰收敛到 ~13.5-14.2GB」实证兑现（13582）。
- **16G 卡可行性从推断升级为实测背书**：无守卫 reserved 峰 16692 > 16G 可用（~15.5-15.8GB）必 OOM；
  有守卫 13582 + CUDA 上下文 ≈ 14.2GB < 可用 → 可行（余量 ~1.3GB；高分辨率激活需另测）。
- `budget_by_quant={"int8": 15000}` 落定（13582 + ~10% 余量）；标量 18000 保留为未实测档
  （fp8/nvfp4）的回退基准。
- 数值路径不变：同参数两发 PNG 逐位同（`bitwise_reproducible: True`）。
- 墙钟不跨窗可比：基线窗（cond=10.9s、步时 0.659s）被冷 page cache 与 Strata 争用抬高；
  E1 窗（cond=1.6s、步时 0.095s，达 ≤0.3s 的 warm 预期）干净。数值路径不变的判据是
  **PNG 逐位同**，不是墙钟。

### 7.2 资产键名错位：去噪器政策静默空转 → 已修（2026-12-05）

**发现与机制**（E1 两轮 sidecar 一致）：
- krea2/qwen21 的 `load_assets` 用内部键 `"dit"` 存模型（krea2.py:64、qwen21.py:101 旧值），而
  z_image/minimaxh3/moss 用角色名 `"denoiser"`——会话机制（`get_assets` 复用判定、
  `keep_role`/`release_role` 安置、`load_counts` 计数）全按**角色名**查。
- 后果①：两族的 `unload_denoiser_before_decode` 声明**静默空转**——`release.denoiser` span
  在但 `denoiser_freed_bytes=0`（keep_role 对 `assets.get("denoiser") is None` 早退），
  DiT 12860 MiB 与 VAE 同驻贯穿解码（decode allocated 13148）。
- 后果②：会话复用失效——`missing` 恒为 `("denoiser",)`，每发从盘重读 DiT，且重读永远
  不进装载账（`load_counts` 只有 `{'te': …, 'vae': 1}`）。

**升级：连发第二发静默劣化**（E1 窗 repro leg sidecar `M6_frag_guard_krea2_rep` 实账）：
第二发必须重读 DiT，但旧 DiT 还压在 `assets["dit"]` 里没卸 → **新旧同瞬态**：
- `condition_load allocated=22407 MiB`（旧 DiT 12860 + 重读 TE ~9.5k 同驻）；
- `peak=26017 MiB` **超卡总量 24455 MiB（RTX 5090 D v2）**——WDDM 把 ~1.5GB 溢到系统
  内存（本机 93.6GB RAM，静默降级不报错）；
- 步时 0.80 s/step vs leg0 的 0.095 s/step（**8.4x 劣化**）：权重在系统内存里逐 GEMM 走 PCIe；
- `den_freed=0`、`release.denoiser`=0.0s、`released=['te','te']`（政策全空转）。

结论：本机（大内存 + WDDM 溢页兜着）是「跑得动但慢 8 倍」；**小内存机 / Linux 溢页不可用
时，同会话第二发直接 OOM**。API 服务端（api.py 持有同一 session）第二个请求就会踩中。

**修复**：
- krea2.py 4 处 / qwen21.py 5 处：资产键 `"dit"` → 角色名 `"denoiser"`（`load_assets` 写入 +
  `predict`/`apply_loras`/`release_loras` 内部引用），两处写入点加键名契约注释。
- 回归测试 `test_engine_families.py::test_load_assets_stores_models_under_role_names`
  （打桩装载器只判键名契约：`assets["denoiser"]` 在、`"dit"` 不在；轻，不搬权重）。
- **政策声明零改动**：`denoiser_residency` 未声明 = 家族默认 `"off"`（当场卸、下一发重读盘
  —— 即 `unload_denoiser_before_decode=True` 的本意）。档位调优（cpu/vram）是独立决策，见下。

**验证**（`M6_keyfix_krea2`，同窗口纪律 `--perf --hold-down`；窗 dirty 但进程内账不受影响）：

| 指标 | bug 时代 repro leg | 修复后 repro leg |
|---|---|---|
| peak | 26017 MiB（> 卡总量，WDDM 溢页） | **13186 MiB**（减半） |
| condition_load allocated | 22407（旧 DiT + TE 同驻） | 9541（干净） |
| decode allocated | 13148（DiT 与 VAE 同驻） | **277**（仅 VAE） |
| den_freed | 0（空转） | **12860 MiB**（政策生效） |
| load_counts | te:2，denoiser 从不进账 | te:2，**denoiser:2**，vae:1（诚实） |
| 步时（repro） | 0.80 s/step（溢页劣化） | **0.053 s/step** |
| released | ['te','te'] | ['te','denoiser','te','denoiser'] |

- leg0 同步兑现：`den_freed=12860`、decode allocated 277、peak 12943、guards=1、步时 0.078。
- **PNG 跨运行逐位同**：keyfix leg0 = keyfix repro = E1 leg0（sha256 前缀 `e6713266…`）——
  数值路径零改动，修复只动显存政策。
- 碎片守卫照常：guards 累计 2（每发各 1 次，都在 `pre_denoiser_load` 边界）。
- `trim_pool` 未触发（peak 12943 < 0.75×24455）——int8 档在本卡的既定门控行为。

**预算值**：修复后真峰 = 采样期 reserved 13028（leg0）～13348（repro，含窗态波动）；
`budget_by_quant={"int8": 15000}` 余量 ~12-15%，维持。E1 的 13582 含解码同驻（bug 时代），
16G 余量账比 §7.1 口径更有利（同驻已消除）。

**遗留（档位调优，不阻塞）**：修复后机制生效，但 krea2/qwen21 仍在默认 `"off"` 档 = 每发
从盘重读 12.9GB DiT（~10 s/发，`load.denoiser_load` span 实测 9.8-10.5 s）。连发提速可选
`denoiser_residency="cpu"`（pinned 升回，估秒级/发，代价 ~12.9GB host RAM 常驻）或 `"vram"`
（留卡零搬运，但解码无腾显存收益——z_image 的 M21 批次 3 有实证）。判据已就位：三档各跑
`load_counts` + `promote_counts` + `den_freed` + 步时对比即可。qwen21 已于 12/5 开窗复验（off 档）：
PNG 对三基线逐位同、`dit_*` 契约键全到位、释放政策实证（decode_load 7607→683 MiB）——见 §7.4；
cpu/vram 档实测仍未覆盖（键名同构、机制与 krea2 同一条路）。复验同时发现与改名无关的 512² 步时
回归（~7x），已定位 + 一行修复验证，亦见 §7.4。

**补记（2026-12-05，角色名收敛）**：引擎全域角色名 `denoiser` 已统一为 `dit`（与 ComfyUI 的
`diffusion_models` 词汇收敛，Commit E）：阶段名 `denoiser_load` → `dit_load`、release span
`release.denoiser` → `release.dit`、契约键 `denoiser_freed_bytes` / `denoiser_residency` /
`denoiser_pinned` → `dit_freed_bytes` / `dit_residency` / `dit_pinned`、CLI `--denoiser` /
`--denoiser-residency` → `--dit` / `--dit-residency`（无旧名别名，干净切断）、清单条目 id
`krea2/denoiser` / `qwen21/denoiser` → `krea2/dit` / `qwen21/dit`。本节与历史 sidecar 里的
`denoiser` 字样一律原样保留（历史记录不改写）；修复机制与实测数值不受影响（纯命名收敛，
不动数值路径）。

### 7.3 `dit_residency` 三档实测对比（2026-12-05，§7.2 遗留判据落地）

**跑法**：krea2 / 256x256 / 8 步 / seed0 / int8 / 同 prompt（与 §7.2 keyfix 基线同参），
每档 3 发连打、每档一个全新会话（跨档不串 VRAM，档间 `session.unload()` + 清缓存）。
探针 `reports/scratch/krea2_tiers.py`（不入仓），原始数据 `reports/krea2_dit_residency_tiers.json`。

| 档 | shot0 墙钟 | 连发墙钟（shot1/2） | loads.dit（累计） | promotes.dit | dit_freed | 连发 peak |
|---|---|---|---|---|---|---|
| off（默认） | 23.1s | 20.7 / 23.5s | 1→2→3（每发盘重读） | — | 12860 MiB | 13186 MiB |
| cpu | 26.6s | **12.9 / 12.6s** | 1→1→1（一次盘读） | →1→2（主机升回） | 12860 MiB | 13187 MiB |
| vram | 23.5s | **9.0 / 8.5s** | 1→1→1（留卡） | — | 0（不腾） | **23150 MiB** |

shot0 三档峰值同量级（12943–13147 MiB，冷装载一致）；分叉在连发：vram 把 DiT 留在卡上，
解码期 DiT+TE+VAE 同驻，峰冲到 23150 MiB。

**判读**：
- **PNG 九发逐位同**（sha256 前缀 `e6713266`，与 §7.2 基线同）——驻留档不动数值路径；
  改名后冒烟重跑（`reports/M6_rename_krea2.json`）亦逐位同，阶段名 `dit_load` /
  span `release.dit` / 契约键 `dit_freed_bytes`（13485053080，与改名前逐位同）全部到位。
- **cpu = 连发甜点**：每发省 ~8s（DiT 盘重读 → 主机升回），峰值不变，
  代价 = ~12.9GB pinned 主机 RAM 常驻（本机 93.6GB 无压力）；shot0 因钉住慢 ~3.5s。
  §7.2 遗留的「估秒级/发」实测兑现：连发整发 12.6–12.9s。
- **vram = 最快但峰最高**：连发 8.5–9s（零搬运），但解码无腾显存收益（dit_freed=0），
  23150 MiB 在 24.4G 卡只剩 ~1.3G 余量——16G 卡即 WDDM 溢页风险，小显存机禁用。
- **off = 显存安全默认**：峰最低，但连发每发付 ~10s 盘重读（`unload_dit_before_decode=True`
  的本意，维持默认）。

**决策**：默认维持 off（显存安全优先）；连发工作负载显式选 cpu（整发秒级实测兑现）；
vram 仅限显存余量充足且单发延迟优先的场景。qwen21 已复验（12/5 开窗，off 档，见 §7.4）：PNG 逐位
同、`dit_*` 契约键到位；cpu/vram 档实测仍未覆盖（键名同构、会话同一条路）。

### 7.4 qwen21 改名 GPU 复验（绿）+ 512² 步时回归定位与修复验证（2026-12-05）

**复验跑法**：与 11/27 基线同参——512x512 / 25 步 / seed0 / segmented / int8 / 默认双 prompt，
`--out=M6_rename_q21`（新前缀避开基线样本）。GPU 窗干净（831 MiB 常驻、strata 未载）。

**复验结论——改名对 qwen21 零数值影响**：
- **PNG 对双独立基线逐位同**：leg0 `ded9c49a…` = 11/24 与 11/27 两参照（两跑 sha 互同）；
  leg1 `0b374d56…` = 基线。
- 阶段逐位对照：`dit_load 6921 MiB` == 基线 `denoiser_load 6921`；condition/step0-20/sampling
  逐段一致；`peak_bytes` 逐位同（33002818048）。
- 契约键全到位：`dit_freed_bytes=7250927616`、`load_counts={'dit':1,'te':1,'vae':1}`、
  `release.dit` span、`dit_residency=off`、`dit_pinned=False`；sidecar `denoiser` 字样 = 0。
- keyfix 释放政策在 q21 实证：`decode_load` 基线 7607 MiB（DiT 同驻解码）→ **683 MiB**（DiT 已卸、
  仅 VAE）——§7.2 的修复对 qwen21 同样生效。
- OVERALL PASS（not_flat / bitwise_first_step / prompt_delta_gt12 / bitwise_reproducible 全 True）。
- 证据：`reports/M6_rename_q21.json` + `reports/samples/M6_rename_q21_*`（本地，gitignore 惯例）。

**发现：512² 步时回归（~7x，与改名无关）**：
当前代码 leg 墙钟 150.9/103.6s、步时 4.648/3.263 s/step；基线时代（11/24、11/27）18.8–27.5s、
0.057–0.586 s/step。稳健性：3 次独立运行 + 双 attn 模式（flex 5.923/3.325 ≈ segmented），GPU 实测
100% @ 2925 MHz（非排队假数、非窗态争用——§7.1「墙钟不跨窗可比」的排除项）。
排除面：权重（`F:\models` mtime 9/20 未动）、torch 2.13.0+cu132 / diffusers 0.43.0（11/23 装，
两时代同；pyproject 钉 0.42.1 与环境的漂移早于基线）、krea2 对照（0.155 vs 0.159 无漂移——其峰
13.6GB < 物理显存）、d441789 SDPA 优先级队列（z_image 局部 `with _sdpa_kernel(...)` 上下文，非全局）。

**定位（worktree 探针，同 25 步参数，全程 PNG 逐位同）**：

| 代码态 | leg0 墙钟/步时 | leg1 墙钟/步时 | 状态 |
|---|---|---|---|
| ≤3fa1243 基线时代 | 18.8s / 0.082 | 15.9s / 0.057 | 旧 release_role 含 empty_cache → 池在 condition 边界回收（res 33064→8288） |
| 3864415 M21 | 106.1s / 3.377 | 16.65s / 0.057 | 池不回收（res 31534 > 物理 24.4G）；leg1 快 = 旧 DiT 驻留复用假象 |
| 2097ac4 碎片守卫 | 144.6s / 4.835 | 17.65s / 0.076 | 守卫只在 pre_dit_load（此时池空，no-op） |
| e48f537 keyfix | 138.5s / 4.694 | 88.6s / 2.883 | 释放政策生效 → leg1 冷池，「侥幸快」消失 |
| 16f277e 当前 | 150.9s / 4.648 | 103.6s / 3.263 | 改名中性（e48f537 ≈ 当前） |

**机制**（与 §7.2 keyfix 实测同型）：M21 把 `release_role` 改为不 `empty_cache`（连发提速 + z_image
解码慢路径修复，动机正当）→ 池留住 TE 大段 + 装载瞬态 → q21 512² 采样期 reserved 31.5GB > 物理
24.4GB → WDDM 溢 ~7GB 系统内存 → **逐 GEMM 走 PCIe**（步时 0.08→4.6s，与 §7.2 的 8.4x 同型、与
M21 提交信息「碎片慢路径 0.14→4.8-5.7s」同量级）。基线时代 condition 边界回收池 → 工作集进物理
显存 → 快。**数值路径全程零影响**（全部探针运行 PNG 逐位同）。

**修复验证（worktree 探针先行，落地见下）**：`pipeline.py condition()` 尾部（TE 释放后、采样前）加一行
`self.session.fragmentation_guard("post_condition")`——复用现有守卫机制（session.py:116），25% 阈值
门控天然自闸：
- q21 512²：leg0 **27.6s / 0.29 s/step**、leg1 **16.9s / 0.058 s/step**——较修复前 5.5x/6.1x 提速，
  回到基线时代量级（leg0 含边界 empty_cache + 段重建成本）；采样 reserved 31534→7172 / 32248→7850 MiB；
  `fragment_guards=1`。
- **PNG 与基线逐位同**（`ded9c49a…`/`0b374d56…`）——清池不动张量值。
- 连发提速面（cpu/vram 驻留档）不受影响——但机制描述按主树复验修正：krea2 的
  `post_condition` 同样触发（TE 卸后池一样超阈值，与峰是否子显存无关），`pre_dit_load`
  因池已净成 no-op，empty_cache 总次数不变（1）；z_image 未实测，同 profile 推断成本中性。
- 证据：`reports/scratch/PROBE_{ctrl,m21,2097,kf,fix}.json` + 同名 `.log`（本地）。

**落地（主树 `2b7c7c5`，2026-12-05）**：那一行已进 `condition()` 收尾；设计注记（原
pipeline.py:126-130「DiT 先行家族不触发」）按实测修订——DiT 先行家族的池边界移到条件边界；
`docs/engine_api.md` 守卫词条同步为两道边界；调用点钉进单测
`test_post_condition_guard_covers_the_sampling_boundary`。主树复验（Strata 未运行、卡净
22839 MiB free）：
- q21 512²/25 步 ×3 leg（`M6_fix_q21`）：leg0 **0.232 s/step**（39.7s）、leg1 **0.103 s/step**
  （23.3s），守卫每腿触发（`post_condition`）；PNG 与 rename 基线逐位同
  （`DED9C49A…`/`0B374D56…`），OVERALL PASS。
- krea2 256²/8 步（`M6_fix_krea2`）：**0.14 s/step**（基线 0.155，无回归），PNG 逐位同
  （`E6713266…`），`fragment_guards=1`（`post_condition` 先触发、`pre_dit_load` no-op）。
- 回归参照（本决策建议的「记入」口径）：q21 512² 步时 0.232/0.103 s/step、krea2 256² 步时
  0.14 s/step——后续改动若步时超基线量级 2x，先查池政策（本节机制：reserved > 物理显存
  ⇒ WDDM 溢页 ⇒ 逐 GEMM 走 PCIe）。
- 证据：`reports/M6_fix_q21.json`、`reports/M6_fix_krea2.json` + `reports/samples/M6_fix_*`
  （本地，gitignore 惯例）；探针 `reports/scratch/PROBE_{ctrl,m21,2097,kf,fix}.json`（本地）。

## 8. §4 借鉴点落地状态（2026-12-10 补记）

| §4 项 | 状态 | 落点与证据 |
|---|---|---|
| 1 阶段边界碎片守卫 | ✅ 已落地 | `session.fragmentation_guard` 两道边界（`pre_dit_load` / `post_condition`）；§7.1/§7.4 实测 |
| 2 形状感知装载预算 | ✅ 机制已落地 | `FamilySpec.budget_transient_mib(options)` 钩子 + 出图/出片两侧核心注入 width/height/frames；advisory 预估 = 档基准 + 瞬态项（`base_peak_mib`/`transient_mib`/`shape` 分账）。h3 首发声明（与流式余量共用 2026-12-10 标定模型）；其余四族斜率待专用探针标定（sidecar 阶段快照看不见步中真峰，见 `reports/perf/p2_prefetch_krea2_20261210.json` §p3） |
| 3 TE 常驻 CPU warm 缓存 | ✅ 已落地 | `te_residency`/`dit_residency` 三档（off/cpu/vram）+ pinned 宿主影子表；§7.3 实测 cpu = 连发甜点（12.9 s/发 vs off 20.7 s） |
| 4 OOM 诊断钩子 | ✅ 已落地 | `session.run_guarded`：OOM = probe + `memory_summary_tail` 落 details + 完整卸载（`vram_oom`），不重试 |
| 5 空闲口径对齐 | ✅ 已落地 | `session.probe_vram`：驱动空闲 + 进程内缓存块（ComfyUI `get_free_memory` 同账） |

另：§5「权重 patching 流式装载不借鉴」的原判断已被 2026-12-07 推翻落地（块级流式自动降档，
`reports/engine-core/block-streaming-image-families.md`）；其上再借 ComfyUI WF `model_prefetch`
的"单块前瞻 DMA 重叠"概念（只借概念不借实现）= 流式预取档（`NEO_STREAM_PREFETCH`，默认关）：
krea2 256² 实测 warm 步时 0.98→0.59 s（~1.66x）、PNG 逐位同、峰值 +1 组块（+842 MiB）——
`reports/perf/p2_prefetch_krea2_20261210.json`。同窗勘定：M6_fix 时代 256²/portrait 基线
（`e6713266…`）产於 12/7 venv 升级（torch 2.13→2.15、transformers→5.26）之前，当前参照重立为
`500c9704…`（当日 4 腿逐位同）；升级后数值线自洽（512²/apple 对 12/7 parity 记录逐位复现）。