# 蒸馏 adapter 与 VDN-H3

> 从 [`engine_api.md`](engine_api.md) 拆出的二级文档：`engine_api.md` 只留 HTTP / CLI 契约本身。
> 本文是中文主档；英文镜像在同目录 `<name>.en.md`。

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
