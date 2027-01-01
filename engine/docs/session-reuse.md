# 会话复用与预装载

> 从 [`engine_api.md`](engine_api.md) 拆出的二级文档：`engine_api.md` 只留 HTTP / CLI 契约本身。
> 本文是中文主档；英文镜像在同目录 `<name>.en.md`。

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
