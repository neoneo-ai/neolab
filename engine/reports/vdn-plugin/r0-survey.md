# R0 勘察落档：ComfyUI-VDN-H3 → neolab 移植面（VDN-H3 运行时补丁路线）

> 日期：2026-12-09。计划：`.kilo/plans/1796782968587-vdn-h3-runtime-patch.md`（R0 出口 = 本文四件）。
> 插件源：`F:\comfy\Comfyui-WF-2026.8.8\NeoStudio-Minimal-1.6.1\ComfyUI\custom_nodes\ComfyUI-VDN-H3`
> （Apache-2.0；pyproject 版本 **1.5.2**——计划文本写 v1.5.1，以盘上为准；检出无 .git，
> 上游 pin 取示例工作流 `cnr_id/ver` = registry commit `29ed2a2cdc45d97bdfb54dd6bc43b8ecb7f021b4`）。
> 权重：`F:\models\vdn\stage-dmd-step-250`（完整）；基座/TE 均在盘（见 §2.4）。
> 环境：RTX 5090 D v2 24GB（sm_120）/ RAM 93.6GB / torch 2.15.0+cu132 / neolab .venv 无 scipy。
> 用户指示（2026-12-09）：暂停分支不再参考，**直接在主干实现**；暂停分支收割清单降级为
> 「机制级参考」（DIR_ROLES 目录角色、vendor_path 惰性挂载均按主干现状重写，不 cherry-pick）。

## 0. 结论速览

1. **vendor 子集 = `branch.py` + `window.py`（逐字节）**：两文件模块级纯 torch（branch.py 零 comfy
   import；window.py 的 comfy import 全部惰性/带 ImportError 回退），在 neolab 环境可原样导入运行。
   其余 6 个核心文件（spec/adapters/hybrid/apply/nodes/__init__）全部按 neolab 纪律重写，不 vendor。
2. **adapter 键名 = diffusers peft 格式**（官方 OpenVDN 发布的 HybridAttention 布局，含 `.orig.` 中缀与
   adapter 名后缀 `.lora_A.turbo.weight`）→ neolab diffusers 骨架映射 = **仅剥 `.orig`**；无 qkv 融合、
   无 swiglu 半交换（插件那两步是 ComfyUI 专属）。比预想更直接。
3. **pruned 配对：同源确认 → 优先级上提 → 已实现（R1.5，2026-12-09 用户指示）**：
   `turbo_pruned_curve_fl2va` 的 manifest 钉的 pruned 基座 sha256 与 neolab 出厂 pruned 件
   **逐字节同文件**；该件虽是 ComfyUI 融合格式（无 adapter_config、插件 loader 也不收），
   但**五点证据链**证明可无损消费（§2.4 修订）：direct 部分逆向**逐位**还原标准 turbo
   （qkv 块对角三分 / fc1 半交换逆 / refiner 改根，真件对账 err=0）；投影 adaln A 入维
   = 查表秩（形状恰合 pruned `Linear(rank, ·)`）；查表 sha256 锚定 manifest；`diff_b`
   ≡ bias 加（pruned linear bias=True 且 forward 直通）→ 权重域折叠。配对集按**骨架事实**
   自动选（pruned → default+curve；标准 → default+turbo）。**v1 验收基座仍是全量 fl2va
   int8**（parity 锚），pruned 腿 = R3 冒烟+目检（无跨栈 parity 参照——插件不消费该件，
   转换件自标 HUMAN_REVIEW_PENDING）。
4. **采样契约（示例工作流实提）**：er_sde + beta(0.6/0.6) + 8 步 + seed 981445682258077 +
   **1280×704×124f**（124 = 17·7+5，**在 neolab 帧网格上**——145f 只是 Benchmarks.md 的另一条腿，
   R3.2 的网格交集问题由工作流几何直接消解）+ cfg 1 + fps 24 + merge + turbo+default + grouped。
   neolab 已有 er_sde kernel；beta sigma 表需新增（scipy-free 实现或金标钉死，零新依赖）。
5. **示例工作流 `fast_kernels=True`**（末位 widget）——插件自己警告 DMD 8 步档发散（torch 2.10 实测）、
   N2 已排除；parity 参照腿必须以 fast_kernels=false 重跑 ComfyUI，不与该存档输出直接对。
6. **merge 内存可行性（按一般用户机器校准，非开发机 90G 口径）**：全量 571 模块 eager
   merge ≈ 66GB bf16 + 32GB int8 原件 ≈ 98GB，远超任何一般用户机器 → **块流式惰性
   merge**（pre-hook 解量化+加 delta → bf16 本次访问；post-hook 还原原引用）。绝对账：
   VDN 的 CPU 净增量只有 adapter 常驻 ~1.1GB（BF16 = 盘上 dtype，访问期 GPU 升 fp32
   无损）；大头（32GB int8 基座）是**全量 fl2va 路径的既有成本**，与 VDN 无关；branch
   4GB = mmap 页缓存（OS 可回收，非 owned）→ VDN 请求总 owned ≈ 34GB。机器档：48–64GB
    舒适；32GB 机器装不下全量 fl2va 基座本身（既有约束）；**主流机器路 = pruned 配对
    （≈22GB owned）——已实现（R1.5，见 §2.4 修订）**。attach 期 RAM 余量门
    （`ram_insufficient`）把 OOM-kill 变显式错误。release = 卸钩（权重从未持久改动 →
    构造性零残留）。
7. **registry**：新立 `vdn_stage` 目录角色（主干重写 DIR_ROLES 机制 ~20 行）；CLI `--model vdn_stage=<目录>`。
8. **错误码**：`vdn_checkpoint_invalid` / `vdn_pairing_violation` / `vdn_unsupported` + 复用既有码；
   退出码契约不变。`test_engine_video.py` 两行裸 er_sde/beta 拒绝期望需在 R2 随能力面更新。

## 1. R0.1 移植面清单

### 1.1 插件文件逐个耦合分析（8 个核心文件全读）

| 文件 | 行数 | ComfyUI 耦合点 | 处置 |
|---|---|---|---|
| `branch.py` | 668 | **零**（import 仅 collections/functools/logging/math/warnings/torch）。内容：delta-rule 三族（Vdn/Sana/VdnScaled）、frame_statistics、双向扫描（`_run_compiled` 仅 fuse=True 才走，默认关）、gather/scatter、short_conv 特征、alpha 门、RMSNorm、linear_epilogue、`LinearBranch`（逐块权重容器+forward） | **vendor 逐字节**（fuse/flex 路径 = 死代码，N2 永不启用，VENDOR.md 落档） |
| `window.py` | 375 | 模块级纯 torch；compy import 全惰性/守卫：`_sdpa` 里 `from comfy.ops import ...` 带 ImportError 回退 F.sdpa（注释明说「unit tests run without comfy on path」）；`comfy.ldm.modules.attention` 仅当 transformer_options≠None（neolab 恒传 None）。flex 后端（flex_attention+compile）调用期才 import，永不调用。另有后端优先级链、`VDN_H3_WINDOW_SDPA` 强制后端 env、有界 LRU 缓存（_SCAN_BANKS/_PLAN_CACHE/_KV_SCRATCH/_DELTA_SCRATCH/_GATHER_INDEX_CACHE）与 `clear_scan_banks/clear_window_state` 清理钩子 | **vendor 逐字节**（comfy/flex 路径在 neolab 用法下不可达） |
| `spec.py` | 290 | `folder_paths`（**模块级硬 import**，模型目录发现）；`comfy_kitchen.tensor` QuantizedTensor（int8 branch 变体路径，盘上 stage 无此件）；`auto_branch_policy/auto_retain_policy` 走 `comfy.model_management.get_free_memory`。纯件：`transform_config` 校验（SUPPORTED 集合）、`_read_header`、`LazyBranchTensor`/`_lazy_branch_sd`（safetensors mmap）、`_group_branch_tensors`（剥 `linear_attention.` 前缀）、adapter 发现（adapter_spec/adapter_config + adapter_model.safetensors 配对，缺一跳过）、`_branch_file`（int8_convrot_comfyui 优先）、mtime 缓存 | **重写**（parts/h3/vdn.py）：路径解析走 registry `vdn_stage` 目录角色；校验面照搬（transform_config 规则 + 分支键分组 + adapter 发现）；VRAM 策略简化（stream 默认 + retain on）；mmap LazyBranchTensor 模式照搬 |
| `adapters.py` | 125 | 模块级纯 torch，但转换目标空间是 ComfyUI：`_comfy_path`（attn.orig.to_q/k/v → 融合 qkv_proj 块对角折叠、swiglu 半交换、refiner 改根）、`load_comfy_lora_format`（alpha=scale·rank·strength）、`parse_adapter_state`（`.lora_` 切分 + side 判定）、`per_module_scale`（alpha/rank × rank_pattern/alpha_pattern） | **重写**（小型 neolab 映射器）：骨架是 diffusers 原生分离 to_q/to_k/to_v → 仅需剥 `.orig`；parse/scale 概念照搬但代码新写（~40 行） |
| `hybrid.py` | 510 | 重耦合：`comfy.ldm.minimax.model`（PackedLayout/pad_to_patch_size）、`comfy.cli_args`、`comfy.model_management`、`comfy.quant_ops`（rms_rope_split_half_ 融合核）、`comfy.ldm.modules.attention`（AttentionTensorContainer/optimized_attention）、`comfy.patcher_extension`（WrappersMP 布局包装）、object patches 机制。`_StreamPrefetcher` 纯 torch.cuda（可移植，可选）。数学核心 = `make_vdn_forward` 体：raw q/k/v 捕获（norm/rope 前）→ 窗口 softmax（grouped SDPA）→ softmax 门 → out_proj → 线性支 readout → to_out_linear 加回视频行；`VDNState/VDNLayout/layout_from_payload` 概念可移植 | **重写**（parts/h3/vdn.py，对着 diffusers 骨架：分离 to_q/k/v、norm_q/norm_k RMSNorm、骨架 rope、vendor window grouped 路径、布局从家族 cond 派生——见 §4 D4） |
| `apply.py` | 337 | `comfy.lora.load_lora` + `ModelPatcher.add_patches`（merge）、`_FrugalLoRA` 旁路（激活空间叠加）、`weight_adapter`/`patcher_extension`、`_TURBO_GRID` **外部件依赖**（ComfyUI-MiniMax-H3-Turbo/h3_silu_temb_grid.safetensors，本机未装该节点——已核 custom_nodes 清单）、pruned/curve 基座 e-grid adaln 重注入、LIFO eject/stack-proof（`_install_injection/_clear_injections`） | **不移植**：N4 只 merge → neolab `adapter.py` 两阶段纪律替代；pruned 缓议 → e-grid/_TURBO_GRID 不需要。LIFO/stack-proof 教训已由 `release_adapter` 逆序纪律体现 |
| `nodes.py` | 380 | folder_paths、comfy.model_management/model_prefetch/cli_args（编译器规避探测，comfy 特有） | **不移植 UI**；校验面移植：期望形状表（:119-130）、块数对账（:100-104）、重复挂载守卫（:106-113）、必需 adapter 集 {default}+可选 {turbo}（:162-170）、LinearBranch 构造（:139-144）、cfg_overrides 偏离告警（:87-92）、fast_kernels DMD 告警（:147-152，N2 排除后仅落档） |
| `__init__.py` | 0 | 空 | vendor 包内放空文件（命名空间隔离） |

### 1.2 外部件依赖清单

| 依赖 | 状态 | 处置 |
|---|---|---|
| `_TURBO_GRID` = ComfyUI-MiniMax-H3-Turbo/`h3_silu_temb_grid.safetensors` | **本机未装**（custom_nodes 无 Turbo 节点，已核） | 仅 pruned+curve e-grid 路径需要 → 不移植（pruned 缓议） |
| Python 依赖 | 插件 pyproject `dependencies = []`（torch + safetensors 即可） | **零新依赖**；`check_deps_sync.py` 应无操作 |
| scipy | neolab .venv **无**（已核 ModuleNotFoundError）；ComfyUI venv 有 1.16.0 | beta 表 scipy-free 实现或金标钉死（R2，见 §4 D6）；金标值可在 ComfyUI venv 生成 |
| comfy_kitchen QuantizedTensor | neolab 已有（int8 码直挂） | branch int8 变体路径不启用（盘上 stage 只有 bf16 件；int8 branch = R4） |

### 1.3 单测移植清单（R1.3）

| 插件测试 | 处置 |
|---|---|
| `test_vdn_math.py` | **移植**：窗口 softmax oracle（grouped vs 逐帧参考）、delta-rule 扫描 vs 递推、vdn_solve 分解——纯数学对 vendor branch/window，CPU |
| `test_review_regressions.py` | **部分移植**：检查点 adapter 元数据发现（adapter_spec/adapter_config 命名 → stage loader 校验）、短 clip 门控（skip_ends，num_frames≤2 → 零 readout） |
| `test_window_dispatch.py` | 跳过（comfy dispatch 桩；neolab 走 raw SDPA 路径） |
| `test_window_flex_mask.py` | 跳过（flex 排除，N2） |
| `test_fused_epilogue.py` | 跳过（compile-fused epilogue；eager 对账已由移植的 test_vdn_math 覆盖） |
| `test_bypass_reinject.py` | 跳过（bypass 拒绝，N4；释放纪律已有 neolab adapter 测试覆盖） |
| 新增（neolab） | adapter 键名映射对账（真件 header 级：键集+形状 vs 骨架）、branch 张量键集/形状 vs 期望表（nodes.py:119-130 移植）、merge/release 零残留（mock 模型）、配对拒绝矩阵、VDNLayout 从 cond 派生、beta sigma 金标表（R2） |

## 2. R0.2 键名映射表 + pruned 同源结论

### 2.1 adapter 键名 → neolab 骨架映射（盘上真件实测）

盘上键形态（`adapters/{default,turbo}/adapter_model.safetensors`，census 实提）：
default = 416 键（208 模块×A/B）；turbo = 726 键（363 模块×A/B）。peft 后缀内嵌 adapter 名
（`.lora_A.default.weight` / `.lora_A.turbo.weight`，区别于 pi-H3 的 `.lora_A.weight`）——解析按
`.lora_` 切分后取 side token（插件 `parse_adapter_state` 同法，两种形态都兼容）。

| adapter 键（实测） | 形状（A / B） | neolab 骨架模块路径 | 变换 |
|---|---|---|---|
| `transformer_blocks.N.attn.orig.to_q.lora_*` | (64,5376) / (7168,64) | `transformer_blocks.N.attn.to_q` | **剥 `.orig`** |
| `transformer_blocks.N.attn.orig.to_k.lora_*` | 同上 | `...attn.to_k` | 剥 `.orig` |
| `transformer_blocks.N.attn.orig.to_v.lora_*` | 同上 | `...attn.to_v` | 剥 `.orig` |
| `transformer_blocks.N.attn.orig.to_out.0.lora_*` | (64,7168) / (5376,64) | `...attn.to_out.0` | 剥 `.orig` |
| `transformer_blocks.N.adaln_proj.linear.lora_*`（turbo） | (16,2688) / (96768,16) | `...adaln_proj.linear` | 直映（**仅全量基座**；pruned rank-8 → 形状不合 → 拒） |
| `transformer_blocks.N.ff.net.0.proj.lora_*`（turbo） | (64,5376) / (28672,64) | `...ff.net.0.proj` | 直映，**无半交换**（adapter 存 diffusers [main;gate] 布局 = 骨架原生；插件的交换是 ComfyUI fc1 [gate;value] 专属） |
| `transformer_blocks.N.ff.net.2.lora_*`（turbo） | (64,14336) / (5376,64) | `...ff.net.2` | 直映 |
| `token_refiner.refiner_blocks.N.attn.to_*`（default+turbo，N∈{0,1}） | 同块级 | `token_refiner.refiner_blocks.N.attn.to_*` | 直映（骨架即用 refiner_blocks 命名） |
| `token_refiner.refiner_blocks.N.ff.net.{0.proj,2}.lora_*`（turbo） | 同块级 | 同名 | 直映 |
| `norm_out.linear.lora_*`（turbo） | (16,2688) / (10752,16) | `norm_out.linear` | 直映 |

- 骨架 = diffusers 0.42.1 `MiniMaxH3Transformer3DModel`（neolab `parts/h3/dit.py` 构建）：分离
  to_q/to_k/to_v（无融合 qkv——比插件的 ComfyUI 目标更简单）、norm_q/norm_k RMSNorm、to_out[0]、
  ff=FeedForward(swiglu)→net.0.proj/net.2、adaln_proj=MiniMaxH3AdaLayerNormModulation→.linear、
  norm_out=MiniMaxH3AdaLayerNormOut→.linear、token_refiner.refiner_blocks。全部对得上。
- `.orig` 中缀来历：官方发布用 HybridAttention 把基座注意力包成 `attn.orig`；neolab 骨架无该包装层。
- 尺度：per_module_scale = alpha/rank（turbo：基 64/64，adaln+norm_out pattern 16/16 → **全模块有效
  scale 1.0**；default：64/64 → 1.0）。出厂 strength=1.0 → delta = B@A。实现仍照 peft 语义写全。
- 集合关系：turbo ⊇ default（default 的 208 模块全在 turbo 363 内）；插件两枚都 merge
  （wanted={default,turbo}，sorted 序 → 先 default 后 turbo）。neolab 同序。
- 形状对账：所有 A/B 形状与骨架维度一致（hidden 5376、inner 7168=56×128、ffn 14336、time_embed 2688、
  adaln out 96768=6·5376·3、norm_out out 10752=2·5376）——已逐条对真件核过。

### 2.2 branch 张量（`linear_branch/model.safetensors`，3.99GB bf16，800 键 = 50 块 × 16）

| 键（剥 `linear_attention.` 前缀后 = LinearBranch 裸名） | 形状 | 对账 |
|---|---|---|
| `to_out_linear.weight` | (5376, 7168) | (hidden, heads·lin_dim=56·128) ✓ |
| `beta_proj.weight` | (56, 5376) | (heads, hidden) ✓ |
| `alpha.A_log` / `alpha.dt_bias` | (56,) / (7168,) | ✓ |
| `alpha.down.weight` / `alpha.up.weight` | (128,5376) / (7168,128) | (lin_dim,hidden) / (heads·lin,lin) ✓ |
| `output_gate.down.weight` / `up.weight` / `up.bias` | (128,5376) / (7168,128) / (7168,) | ✓ |
| `softmax_gate.up.weight` / `up.bias` | (56,5376) / (56,) | ✓ |
| `norm.weight` | (128,) | (lin_dim,) ✓ |
| `short_conv.{k,v}_{sp,tm}.weight` | (7168,1,5,5) / (7168,1,5) | 通道 = heads·head_dim = 56·128 ✓ |

与插件期望形状表（nodes.py:119-130）逐项一致；骨架 heads=56、head_dim=128、hidden=5376 ✓。
`linear_branch/config.json` == `model_spec.json` transforms[0].config（hybrid_attention v2）✓。

### 2.3 model_spec.json / metadata.json 校验面

- `format_version: 2`；transforms[0] = hybrid_attention v2：delta_rule=vdn_solve、bridge=alpha、
  anchor_frames=both、radius=1、chunk=5、short_conv.targets=[k,v]、linear_head_dim=128、
  a_fp32=true、enable_text_state=true、enable_softmax_gate=true——**全部落在插件 transform_config
  SUPPORTED 集合内** ✓（校验规则移植）。
- base：class_name=MiniMaxH3Transformer3DModel、library=diffusers、revision=939557dc…、
  config_hash=fa5c3b3b…（conversion  stamped，load 时验证 → 骨架类名校验移植）。
- metadata.json：turbo_num_steps=**8**、video_shift=**12.0**、audio_shift=**3.0**（= 家族出厂 shift ✓）、
  objective=dmd2_no_gan、stage=dmd、step=250、weights_dtype=bfloat16。
- model_spec.json 内嵌 adapters 配置（default+turbo）与 `adapters/*/adapter_config.json` 一致。

### 2.4 pruned 同源结论（R0.2 出口）+ 修订（2026-12-09：优先级上提，R1.5 已实现）

- **同源确认**：`adapters/turbo_pruned_curve_fl2va/adapter_model.safetensors.manifest.json` 的
  `inputs.pruned_model.sha256 = e889202c41dafb…c47a` == neolab 出厂
  `minimax_h3_fl2va_pruned_int8_convrot.metadata.json` 的 sha256——**同一文件**。
- **初始判断（R0 时点）**：该件是 ComfyUI 融合格式（`diffusion_model.blocks.N.attn.qkv_proj…`、
  fused_qkv_groups=52、swiglu_half_swaps=52）、无 adapter_config（插件 loader 也跳过）、带 51 条
  `diff_b` adaln 曲线键、e-grid 消费路径依赖 Turbo 节点网格文件（本机未装）→ 缓议 R4+。
  标准 turbo/default 配 pruned 骨架：adaln/norm_out 入维 2688 vs rank-8 形状不合 → 显式拒。
- **修订：优先级上提（用户指示）后完成五点证据链，pruned 配对可无损实现**：
  1. **基座同源**：manifest `inputs.pruned_model.sha256` == 出厂 pruned 件（上条）；
  2. **投影空间锚定**：manifest `adaln_t_table.raw_sha256 = ac8727…` == neolab 装载的
     `adaln_t_table`（F32 [1025,8]）原始字节 sha256——**逐字节一致**（真件实测；错表 = 错投影
     坐标 → loader 实验证拒）；
  3. **direct 部分逆向逐位无损**：569 键 = 208 个 ComfyUI 融合模块（= 312 个 diffusers 投影）
     + 51 条投影 adaln（A/B）+ 51 条 diff_b。逆向 = qkv 块对角三分（A 行切三段、B 取对角块，
     带**块对角重建校验**兜「非块对角 = 静默丢失」→ 拒）、fc1 B 半交换逆（对合）、out_proj/fc2
     直取、refiner 改根、`diffusion_model.blocks.N` → `transformer_blocks.N`。真件对账：块 0/49 +
     refiner 对标准 turbo **err=0 逐位一致**（不交换 fc1 则 err≈5e-3，证明逆向必要）；
  4. **投影 adaln 形状恰合**：A (16, 表秩 8) == pruned `Linear(rank, ·)` 入维；B (96768/10752, 16)
     == 出维——标准 LoRA merge 路径直接消费（pruned adaln/norm_out 是 bf16 Parameter → shadow 模式）；
  5. **diff_b ≡ bias 加**：pruned `PrunedAdaLayerNormModulation/Out.linear` 均 `bias=True` 且
     forward 直通 linear 输出（无 silu）→ `bias += diff_b` 与输出加**等价**，走权重域
     （bias 影子复用 weight 影子机制：pre 物化 / post 还原 / release 扫描）。
  scale 全 1.0（转换件无 config；turbo 原 scale 即 1.0，逆向无损已证）。**e-grid/_TURBO_GRID
  仍不需要**——curve 件的消费路径是「逆向 + 投影 + bias 折叠」，不是插件的 e-grid 重注入。
- **实现落点（R1.5）**：`vdn.py` — `skeleton_is_pruned`（骨架事实判定：查表 buffer + adaln 入维
  == 表秩）→ 配对集自动选（pruned → default+curve；标准 → default+turbo，curve 目录在场则
  忽略并落日志）；`_load_pruned_curve`（manifest schema 校验 + 表锚 + 569 键精确普查 + 逆向 +
  形状对骨架仲裁，load 期常驻 bf16）；merge 计划条目带 `bias_delta`；`reverse_qkv_fold` /
  `undo_swiglu_swap` 公开（单测对账用）。单测：`test_h3_vdn_pruned.py` 14 件全绿（真件逐位
  对账 + 表锚 + sidecar 同源 + 假 pruned stage 生命周期 + tamper 矩阵 6 形态全拒 + bias 影子
  机制 3 件）。
- **仍成立的边界**：标准 turbo 对 pruned 骨架 = 形状不合（loader 配对集选择让它死在明处）；
  插件不消费 curve 件 → **pruned 腿无跨栈 parity 参照**（R3 = 冒烟 + 用户目检；转换件自标
  `LOW_HEADROOM_HUMAN_REVIEW_PENDING`、验证口径 320×192×39 DMD8 Euler/native_flow、
  「仅 T2VA/I2VA 过 512MiB 精确余量、无感知质量声明」照录）。TE 在盘两档：int8_convrot
  25.28GB（家族出厂）+ nvfp4_awq 14.61GB（工作流用）——parity 腿 TE 对齐可选（§5）。

## 3. R0.3 配对矩阵 + 错误码清单

### 3.1 采样契约（示例工作流 `vdn_h3_t2v_8step.json` 实提）

| 项 | 值 | neolab 对应 |
|---|---|---|
| 基座 | `minimax_h3_fl2va_int8_convrot.safetensors`（全量 fl2va int8） | 在盘 ✓；`--model dit=` 显式给 |
| TE | `qwen3vl_32b_minimax_h3_nvfp4_awq`（type=minimax） | 家族出厂 = int8_convrot（两档都在盘）；量化差 = parity caveat（计划 §2 已记，门有容忍度；对齐腿可选 §5） |
| VAE | video `minimax_h3_video_vae_int8_convrot` + audio `minimax_h3_audio_vae_fp32` | = 家族出厂 ✓ |
| 采样器 | `er_sde`（KSamplerSelect） | kernel 已在 core（`make_er_sde_stepper`，逐行对齐上游、seeded）；家族 kernels 需 += er_sde（R2） |
| 调度 | `beta`（BasicScheduler，alpha=0.6/beta=0.6 默认），steps=**8**，denoise=1 | 家族需新增 beta sigma 表（scipy-free 或金标钉死，R2/D6） |
| seed | 981445682258077（fixed） | `--seed` ✓ |
| 几何 | **1280×704×124f**（124=17·7+5 **在 neolab 网格**）；fps 24；音轨出 | ✓ 直接可复现；145f 是 Benchmarks.md 另一条腿（离网格，R3.2 不用或按 neolab 网格重跑） |
| CFG | BasicGuider（无 CFG 节点）→ cfg=1 | 家族 cfg 窗 [1,1] ✓ |
| VDN 节点 | ApplyVDNH3Advanced：stage-dmd（default+turbo、**merge**、strength 1/1）、branch_weights=auto、retain=auto、**grouped**、radius=1、chunk=5、anchors=both、text_state=on、linear_branch=on、**fast_kernels=on** | neolab：merge-only（N4）、grouped-only（N2）、fast_kernels 排除 → **parity 参照腿必须 fast_kernels=false 重跑**（插件自警 DMD 发散 + N2）；工作流存档的 fast_kernels=true 输出不作 parity 靶 |
| 其它节点 | MiniMaxChunkFeedForward(chunks=2, seq_threshold=4096)（kjnodes，VRAM 分块、数学中性）、ModelPreviewOverrideKJ（预览） | neolab 块流式覆盖 VRAM，不需对应物；参照重跑可去掉（门限边缘时消变量） |
| VDN 检查点名 | `stage-dmd-step-250-int8_convrot_comfyui`（int8 branch 变体，drbaph 仓） | neolab 盘上 = `stage-dmd-step-250`（bf16 branch）；插件 A/B 实证两档**输出一致**；int8 branch = R4 提速选项 |

### 3.2 配对矩阵（v1 定稿）

| 基座 | adapter 集 | 步数 | 采样器/调度 | shift | v1 状态 |
|---|---|---|---|---|---|
| 全量 fl2va int8 | default+turbo（merge） | 8 | er_sde/beta（工作流契约） | 12/3 出厂 | **R3 验收腿** |
| 全量 fl2va int8 | default+turbo（merge） | 8 | euler/simple（benchmark 配置） | 12/3 | 次级 parity/消融腿 |
| 全量 fl2va int8 | 仅 default | 50 | — | — | R4（v1：steps≠8 拒） |
| pruned fl2va int8（出厂默认） | default + **turbo_pruned_curve_fl2va**（merge，curve 逆向+投影+bias 折叠） | 8 | er_sde/beta（或 benchmark 的 euler/simple——转换件验证口径） | 12/3 出厂 | **parts 层已实现（R1.5）**；R2 接线 + R3 pruned 腿（冒烟+目检；无跨栈 parity 参照——插件不消费该件）；≈22GB owned = 32GB 级机器主流路 |
| pruned fl2va int8 + 标准 turbo（无 curve 件） | — | — | — | — | **拒**（§2.4：adaln/norm_out 入维 2688 vs rank-8 形状不合；loader 配对集选择让它死在明处） |
| 全量 ref2va int8 | default+turbo | 8 | er_sde/beta | 12/3 | v1 **拒**（插件实测可工作、有 int8-ref2va-8step-vdn 资产，但 VDN 训练只覆盖 t2va 风格布局 → R4 用户目检） |
| 任意 + 首尾帧锚点 | — | — | — | — | v1 **拒**（锚点+VDN 质量 = R4） |
| 任意 + 社区 LoRA | — | — | — | — | **拒**（README：turbo adapter 替代而非叠加社区 turbo LoRA；v1 从严：lora+vdn_stage 一律拒） |
| 任意 + pi-H3 adapter | — | — | — | — | **显式拒**（原「构造性互斥」理由已失效——pruned 配对上提后两者同基座；改为显式配对拒：VDN 与 pi-H3 都动 adaln/权重，叠加未验收，R2 validate_request 落） |
| mode=bypass / fast_kernels / flex 请求 | — | — | — | — | **拒**（N2/N4 → `vdn_unsupported`） |

几何：冒烟 512×320×56f（56=17·3+5 ✓）；parity 1280×704×124f（工作流）；全量验收 1344×768×124f
（768/16=48、1344/16=84，align 32 ✓）。

### 3.3 错误码注册草案

| 码 | 触发面 |
|---|---|
| `vdn_checkpoint_invalid` | stage 目录缺件/损坏（model_spec.json、linear_branch/、adapters/ 任一缺失）；format_version≠2；transform 字段不受支持（transform_config 规则移植）；块数≠骨架（50）；branch 张量键集/形状不符（nodes.py:119-130 期望表移植）；adapter 配置缺失/畸形；必需 `default` adapter 缺失；**pruned 骨架缺 curve 件 / curve 件 manifest 缺、schema 不合、查表锚定失败、569 键普查不符、qkv B 非块对角、形状仲裁不合、diff_b 目标无 bias**（R1.5 新增面） |
| `vdn_pairing_violation` | steps≠8（turbo 契约）；采样器/调度在契约窗外（带 vdn_stage 必须 er_sde+beta；**裸** er_sde/beta 无 vdn_stage 也拒）；lora + vdn_stage（互斥）；锚点 + vdn_stage（v1）；ref2va + vdn_stage（v1）；vdn_stage + pi-H3 adapter（显式互斥，R2 落——原构造性互斥理由随 pruned 上提失效） |
| `vdn_unsupported` | bypass 模式请求（N4）；fast_kernels 请求（N2）；flex 后端请求（N2）；图像家族请求 VDN |
| `ram_insufficient` | attach 期 RAM 余量门：可用物理内存 < adapter 常驻 + 2GB 余量（探测失败 = 不拦）。把系统 OOM-kill 变显式失败；message 带绝对内存档口径（全量 fl2va 配对 ≈ 34GB owned） |
| 复用既有 | `model_not_found`（stage 目录不存在）、`adapter_shape_mismatch` / `adapter_keys_mismatch`（merge 校验，adapter.py 码）、`request_invalid`、`kernel_unsupported` / `scheduler_unsupported`（schema 门） |

测试注记：`test_engine_video.py` 现有 `(dict(sampler="er_sde"), "sampler_unsupported")` 与
`(dict(scheduler="beta"), "scheduler_unsupported")` 两行——R2 把 er_sde/beta 提进家族声明后（schema
放行、validate_request 按配对拒），这两行期望码要更新（能力面合法变化，随 R2 落）。
退出码契约不变（0/2/3/4/5/130）。

## 4. R0.4 决策记录（R1 照此执行）

**D1 vendor 子集**：`branch.py` + `window.py` 逐字节 → `engine/vendor/comfyui_vdn_h3/vdn_h3/`
（`__init__.py` 空 + LICENSE(Apache-2.0) + NOTICE + VENDOR.md）。依据：两文件模块级纯 torch、
comfy import 全惰性/守卫（ImportError 回退），neolab 可原样导入；逐字节保持与上游可 diff。
fuse/flex 路径 = 死代码（N2 永不启用），VENDOR.md 落档。pin：上游
github.com/Saganaki22/ComfyUI-VDN-H3 @ v1.5.2（pyproject）+ registry commit `29ed2a2c…`（工作流
cnr_id/ver）+ 逐文件 sha256（VENDOR.md）。挂载：调用期惰性 sys.path（vendor_path 模式主干重写；
模块导入期不碰 sys.path → 导入预算不受影响）。架构守卫：vendor 在 src/neolab 扫描面外 ✓。
**不 vendor**：spec/adapters/hybrid/apply/nodes（comfy 耦合或目标空间不合）→ 重写进 parts/h3/vdn.py
+ 家族校验，数学/校验面以插件为参照。

**D2 parts 落点**：`parts/h3/vdn.py` 单模块（VDN = H3 家族专属运行时补丁，镜像 adapter.py/dwd.py/
lora.py 惯例；估 700–1000 行，超 ~1200 行再拆 `parts/h3/vdn/` 包）。暂停分支的 parts/vdn/ 是新家族
路线产物，不适用。

**D3 registry 角色**：新立 `vdn_stage` **目录角色**——主干重写 DIR_ROLES 机制（~20 行：
ROLE_DIRS["vdn_stage"]=["vdn"] + DIR_ROLES 集合 + resolve_model 对目录角色收 is_dir；机制参照暂停
分支已核 diff，代码新写）。家族：`RoleSpec("vdn_stage", False, "", ())` + `vdn_stage_role` 声明；
核心 pipeline：镜像 adapter_role 先例加平行 apply/release 槽（pipeline.py ~10 行，R1 干净——核心
不写家族名）。CLI：`--model vdn_stage=<目录名>`（镜像 `--model adapter=` 先例）。catalog：HF pin
`OpenVDN/vdn-minimax-h3` stage-dmd-step-250 + sha256（R2.2 现算 branch 文件 sha256，3.99GB）；
`models --gaps` 报缺。

**D4 hybrid forward 重写要点（R1.2 核心工作）**：对 diffusers 骨架——
q/k/v 走分离 to_q/to_k/to_v（无融合，比插件的 qkv split 更简单）；raw（norm/rope 前）捕获喂线性支；
norm_q/norm_k（RMSNorm）+ 骨架 rope（MiniMaxH3RotaryPosEmbed → _apply_rotary_emb；head_dim 128，
rotary 3×16×2=96 通道 + 32 直通）；窗口 softmax 走 vendor `window_softmax_grouped`
（transformer_options=None → 只走精确 SDPA，插件纪律；后端 = raw F.sdpa 优先级链或
VDN_H3_WINDOW_SDPA=cudnn 强制，R3 实测）；softmax 门（branch 权重）→ to_out.0 → +
to_out_linear(readout) 加回视频行。布局：VDNLayout 从家族 cond 派生（video_indices 跨度——t2va 无
锚点时 = 连续尾段；num_frames=lt；tokens_per_frame=(lh//2)·(lw//2)；frame_size=(lh//2,lw//2)；
text 跨度=text_indices；seq_len），家族在采样前发布进补丁 state（predict_streams 拥有模型调用 →
不需要插件的 wrapper 机制）。补丁安装：逐块 attn processor/forward 替换 + state 表还原
（adapter.py "forward" kind 先例；LIFO release）。v 不 clone（插件优化：窗口路径 index_select 拷贝）
照搬。branch 权重：CPU 常驻 3.99GB bf16 + 逐块 H2D 对齐块流式（v1 同步取数；prefetcher 可选 R3+；
cache_gpu 选项 R3+）。清理：release/interrupt 时调 vendor `clear_scan_banks/clear_window_state`
（VRAM 卫生；缓存是有界 LRU scratch、逐调用全重写——无正确性残留）。

**D5 merge 机制（R1.2，N4）**：只 merge；bypass 请求 → `vdn_unsupported`。int8 基座内存账
（**按一般用户机器校准，非开发机 90G 口径**）：eager merge 全 571 模块 ≈ 66GB bf16 +
32GB int8 原件 ≈ 98GB，远超任何一般用户机器 → **块流式惰性 merge**：既有块流式 pre-hook
里对 merge 目标模块「解量化 QT + 加 scale·B@A → bf16 安装（本次访问用）」，post-hook 还原
原引用。**绝对账**：VDN 的 CPU 净增量 = adapter 常驻 ~1.1GB（**BF16 常驻 = 盘上 dtype**——
真件 A/B 盘上就是 BF16，H2D 流量减半、访问期 GPU 升 fp32 无损）；大头（32GB int8 基座）
是全量 fl2va 路径的既有成本、与 VDN 无关；branch 4GB = mmap 页缓存（可回收，非 owned）
→ VDN 请求总 owned ≈ 34GB。**机器档口径**：48–64GB 舒适；32GB 机器装不下全量 fl2va 基座
本身（既有约束，与 VDN 无关）；**主流机器路 = pruned 基座配对（19.5GB 基座 + VDN ≈
22GB owned，32GB 级可跑）——已实现（R1.5，D9/§2.4 修订：curve 件逆向逐位无损 + 投影
adaln + diff_b bias 折叠）**。GPU 瞬时 ~1.3GB/块、merge 计算 ~2–3 TFLOP +
解量化带宽全程（<1–2s）、release = 卸钩（权重从未持久改动 → **构造性零残留**，比快照
还原更强）。merge 序：先 default 后 turbo（插件 sorted 序），strength 1.0。QT 类型守卫
沿用 `dit.py:attach_qt_streaming` 既有机制（bf16 Parameter 覆盖先例 = DWD blocks 46–49）。
attach 期 RAM 余量门（`ram_insufficient`：adapter 常驻 + 2GB 余量；探测失败不拦）把
OOM-kill 变显式失败。

**D6 采样器/调度契约（R2）**：家族 kernels += ("er_sde",)（core 已有、seeded、逐流 generator
seed+j 纪律）、schedulers += ("beta",)；validate_request 钉契约：带 vdn_stage → 必须 er_sde+beta+
steps=8；裸 er_sde/beta 无 vdn_stage → 拒（配对码）。beta sigma 表 = 同一 shifted 1000 步表按
beta.ppf(0.6,0.6) 8 个分位点取索引（ComfyUI `beta_scheduler` 公式，comfy/samplers.py:696）；
实现 = scipy-free ppf（正规化不完全 beta 的连分数 + 二分/Newton，~50 行）或金标钉死索引——R2 定；
金标值在 ComfyUI venv（scipy 1.16.0）生成；表约定（model_sampling.sigmas vs neolab tab）对账逐位。
音频表沿用既有 time_shift_sigma(12→3) 链 ✓。

**D7 单测移植清单**：§1.3。

**D8 校验面移植**：nodes.py 期望形状表（:119-130）+ 块数对账 + 必需 adapter 集 {default}(+turbo)
→ parts/家族校验；transform_config SUPPORTED 集合 → parts/h3/vdn.py spec 校验；model_spec
base.class_name=="MiniMaxH3Transformer3DModel" + library=="diffusers" 校验。

**D9 pruned 配对上提（2026-12-09 用户指示；R1.5 已实现）**：主流机器路（32GB 级内存档，
≈22GB owned）从 R4+ 上提到 R1.5/R2/R3 序列。消费路径 = `turbo_pruned_curve_fl2va` 逆向
（五点证据链见 §2.4 修订：基座同源 / 表锚定 / direct 逆向逐位无损 / 投影 adaln 形状恰合 /
diff_b ≡ bias 加），**不是**插件的 e-grid 重注入（_TURBO_GRID 仍不需要）。配对集按骨架事实
自动选（`skeleton_is_pruned`：查表 buffer + adaln 入维 == 表秩），标准骨架上的 curve 目录
忽略并落日志。bias_delta 走 weight 影子同机制（pre 物化 / post 还原 / release 扫描）。
验证边界照录：无跨栈 parity 参照（插件不消费该件）；转换件自标
`REAL_RUNTIME_AND_NINE_ROUTE_MATRIX_PASS_LOW_HEADROOM_HUMAN_REVIEW_PENDING`、验证口径
320×192×39 DMD8 Euler/native_flow、「仅 T2VA/I2VA 过 512MiB 精确余量、无感知质量声明」。
R3 pruned 腿 = 冒烟 + 用户目检。pi-H3 与 VDN 的互斥理由从「构造性」（pruned vs 全量基座）
改为「显式配对拒」（两者现在同基座可并存，但都动 adaln/权重、叠加未验收）。

## 5. 未决项（挂起，不阻塞 R1）

| 项 | 挂到 |
|---|---|
| ComfyUI parity 重跑接线：包内 models 目录为空 → 需把 F:\models 接进 ComfyUI（extra_model_paths/启动器映射），参照腿 fast_kernels=false 重跑；TE 档选择（nvfp4_awq 对齐 vs int8 caveat 落档；neolab nvfp4 门在 sm_120 的放行情况 R2/R3 验证） | R3.2 |
| 显存账：budget_peak_mib=16000 是出厂档校准；VDN 腿峰值 R3 实测落档（插件参照：同级几何 stream 模式采样峰 11.9–13.1GiB；暂停分支 20236MiB 是 edge 路线数字、非门）——N5 只记不设硬门；家族预算如需调整凭证据 | R3 |
| ~~turbo_pruned_curve_fl2va 逆向转换~~ **已实现（R1.5，D9/§2.4 修订）**；~~R2 接线~~ **已落地（2026-12-09：vdn_stage 目录角色 + 配对校验 + beta 表 + catalog + metrics.vdn + engine_api.md，全套 810 passed）**——剩余：R3 pruned 腿（冒烟 + 用户目检；无跨栈 parity 参照，转换件 HUMAN_REVIEW_PENDING 口径照录） | R3 |
| int8 branch 变体（drbaph 预量化，插件 A/B 输出一致） | R4 |
| 50 步 default-only（stage-b）路线 | R4 |
| ref2va + VDN、锚点 + VDN（质量 = 用户目检领域） | R4 |
| _StreamPrefetcher 移植（单块前瞻 H2D 重叠） | R3+（实测 H2D 停顿才做） |
| cache_gpu branch 策略（4.3GB VRAM 常驻） | R3+ 选项 |
| MiniMaxChunkFeedForward 数学中性验证（仅 parity 门边缘时） | R3.2 |
| beta 表约定对账（ComfyUI model_sampling.sigmas vs neolab tab 逐位） | R2 |
