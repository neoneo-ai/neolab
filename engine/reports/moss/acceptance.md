# MOSS-Image 家族验收明细

> 出处：原 `README.md` 里程碑表的「M10 MOSS-Image」行（2026-12-01 时点）。README 去里程碑化后，
> 这份明细从表格里挪出来，按主题分节，事实与数字逐条保留。LoRA 注入的专项账在 [`lora.md`](lora.md)，
> 探针原始输出在 `reports/spike/m10_*.txt`。

## 0. 验收口径

新家族进引擎：识别面（签名 / cfg 反解 / LoRA 配对 / 解析期验宽）+ DiT 骨架与装载
（header 驱动逐键计划、int8 码直挂落参）本机全验真；T2I 主路前向（含上游模型类逐位同）/
TE / VAE 角色接线 / 采样链（shift 5.0 与 `er_sde` 均已落地，逐步 parity 未跑）+
融合核 parity 按缺件显式 not_ready。

## 1. 总状态：进行中·第三刀

识别面 + DiT 骨架/装载 + T2I 主路前向与 `predict` + Qwen3.5 条件塔接线（装载 / 官方模板编码 /
CFG 负向腿 / 编完卸塔）本机验真；LoRA 注入本机验真（段序 = 源端 MOSSImage 映射）+ 端侧真发三档
出图 delta（拆开形 20.78 / 融合形 31.47 / kohya 平铺 35.93，同 seed 画面差、零 unmapped、
卸钩逐位还原，[`lora.md`](lora.md)）+ UI 数据面实测（`:8765` 的 `capabilities.moss.lora=True`、
17 行 `engine_family=moss` = 7 dit + 5 lora + 3 te + 2 vae、`POST /engine/image/generate` 作业
`succeeded` 且 `metrics.lora.targets=246` / `forms={diffusers:246}`，`reports/M10_lora_ui.json`），
UI 零代码改动。**卡在参图条件面。**

代码落点：`src/neolab/parts/moss/{keymap,lora,te,vae,dit,qwen35}.py` +
`src/neolab/engine/families/moss.py`，`status="preview"`、`capabilities.lora=True`。

## 2. 识别面探针

持久探针 `scripts/spike/m10_probe_families.py` → `reports/spike/m10_probe_families.txt`：
7 发 DiT（6 int8_convrot + 1 fp8_scaled）+ 7 发 LoRA 全命中、7 族控制零假阳性、
合成件守卫 18 项 ALL_OK。

新增「骨架/装载对账计划」节 = int8 发全 378 模板键 = 168 进量化域 + 210 直落、
fp8 发 185 个 `weight_scale` 进量化域、`.comfy_attention.config` 只允许 0 或 42 且被剪的键
必须能被已登记 sidecar 解释、零 unmapped / 零 shape_bad、7 族控制全 `family_unsupported`。

## 3. DiT 前向 · 数学口径

新增「DiT 前向 · 数学口径」节（6 槽 adaLN 段序 / head_mod 段序 / 四轴 32×4 轴宽 / situ 公式 /
timestep 与 krea2 逐位同 / pe 配对数 = head_dim/2 / 融合段序参照口径 = 逐条与参照公式一致）
+ `forward` 子命令（载权重真件 CPU 前向烟雾）。

持久单测：`tests/test_moss_header.py` 31 条 + `tests/test_moss_dit.py` 18 条 +
`tests/test_moss_dit_forward.py` 16 条 + `tests/test_moss_ref_runner_parity.py` 7 条 +
`tests/test_sampler_er_sde.py` 5 条 + `tests/test_flux2_ae.py` 6 条。

断言口径（签名与宽度事实 / 融合档与拆开档骨架 / 缺层·宽度篡改·异族键拒绝 / 附属键明账 /
前缀混记的量化域分类 / 参图与 `rope_options` 面 `component_not_ready`）；前向 = 独立张量级
转写逐段对账，不吃参照运行器：situ 门控软封顶、timestep（time_factor=1000，与 krea2 逐位同）、
四轴 RoPE 坐标 (r,f,h,w) 与 32×4 轴宽、半拆旋转对 (j, j+head_dim/2)、融合/拆开 qkv 等价、
bf16 容差、零调制逐位 passthrough、六槽 adaLN、head_mod shift+scale、联合序列图段先文本段后、
输出只取图段、patchify/unpatchify 通道序 c·ph·pw。

本机真件 CPU int8 直挂：168 把 QuantizedTensor + 210 参数、常驻 5,408,276,480 B ≈
文件 5,413,698,958 B，42 层前向出 (1,128,4,4) 有限值 4.7–5.8 s。

## 4. 上游模型类 parity 逐位同

新增「DiT 前向 · 上游模型类 parity」节与 `refparity` 子命令（真跑上游 `MOSSImage`，
fused/拆开两档 `max_abs=0`）。

`scripts/spike/moss_ref_runner.py` 只垫 ComfyUI 管道件（prefetch 队列 / wrapper 执行器 /
注意力派发），上游 `MOSSImage.forward` 本体在 `in_training=True` 纯张量路径下真跑，
同一份 state_dict 与引擎比 fused/拆开两档 + 非方形 4×6 latent + 7 token：
`max_abs=0.0 / cos=1.0`（`tests/test_moss_ref_runner_parity.py` 7 条，含 timestep/rope/situ
三件逐位与上游 `rope` 坐标表对照）。

GPU int8 前向 parity 已跑通：`test_forward_int8_parity_on_gpu`（seed=0、x=(1,128,8,8)、
ctx=(1,64,4096)）cos=0.996736、rel_max=0.119629、64 s；扫参 cos=0.963–0.998 /
rel_max=0.09–0.33（`tmp/_quant_parity_probe.py`）→ 判据取 cosine≥0.95，rel_max 只记账
（输出近零元多 + 42 层残差流放大）；全量非 GPU 套件 385 条全绿。

## 5. 家族接线与 `predict`

`load_assets` 三角色全通 = `dit` / `vae` / **`te`**（Qwen3.5 条件塔 = `parts/moss/qwen35.py`）。

家族钩子 `predict` 已就绪 = `patchify -> DiT -> unpatchify`（sigma 直接进、模型侧乘
`time_factor=1000`），`NOT_READY_STAGE="ref_conditioning"`、blockers =
`visual_tower_no_consumer`（视觉塔权重无消费者 = 参图 `ref_kv` 条件路未实现，纯文本 T2I
不消费它）/ `moss_forward_sampling_chain_parity`。

## 6. Flux2 AE builder 已落地

`parts/flux2/ae.py`：真件 `flux2-vae_small` 251 键 = diffusers `Encoder`/`Decoder` 248 键 +
`bn.*` 3 键，strict 一键不差（编码端 128/256/512/512、解码端 96/192/384/384 —— 上游
`decoder_ddconfig` 那条分支），`encode` = 高斯 mode → 2×2 打包(128) → BN(`eps=1e-4`,
running stats)，`decode` = BN 反归一化 → 解包 → decoder；平滑图往返
`latent std=0.877 / absmax=5.48 / MSE=0.00226 / 解码确定`，零潜变量解码有限；
`tests/test_flux2_ae.py` 6 条。

**家族接线已通**：`load_assets` 的 `vae` 角色直连 builder、`prepare_latent` 出 AE 格噪声
`(1,32,H/8,W/8)`（seed 逐位复现）、`decode` = patchify → AE（AE 格 -> 128ch 打包 -> 像素 16×）；
端到端冒烟（`image` 子命令）= int8 DiT + er_sde 10 步 + 零条件 → `(1,3,64,64)`、rms 0.328、
非平坦、零 nan/inf、采样 41.6 s / 解码 0.03 s，产物 `reports/spike/m10_latent_only.png`
（零条件 = 有结构的纹理，内容不对是预期的）。

## 7. 采样口径已从「unmeasured」改为有出处

三条本机来源：

- **官方模板** `<comfy>/user/default/workflows/image_moss_image_t2i.json` 给出
  UNET=`moss_image_sft_int8_convrot.safetensors`（本机有件、42 层、判族 `moss`）、
  TE=`qwen3.5_9b_w4a8_gptq.safetensors`（`CLIPLoader` type=`moss_image`；本机无这一档，
  同解剖的 `qwen3.5_9b_int8_convrot` 在）、VAE=**`flux2-vae_small.safetensors`**
  （本机有件 → MOSS 的 AE 就是 Flux2 小号 AE，`vae.py` 已改成 BN 两形态都认 `bn_mode`，
  官方件签名 True / 判族 moss），KSampler 25 步 / cfg 2.5（负 prompt 在 → 双路 CFG）/
  `er_sde` / `simple` / denoise 1.0，`EmptyFlux2LatentImage` 1024²，SLG 默认 off、
  prompt upsampler 默认 on（同一发 TE，不属采样链）。
- `supported_models.py:2061-2064` 给出 `shift=5.0` / `multiplier=1.0`，
  `simple_sigmas(25, 5.0)` 首项 1.0、单调降、末端 0。
- 本机自用工作流 = 同 25 步口径 + **Krea2 二采**（8 步 `beta`、start 4，跑在
  `LatentUpscaleBy 1.2` 之后，换 Krea2 UNET + qwen VAE）+ 第三方
  `SpectrumMOSSImageAdaptive` 加速节点（可能改写真实 sigma）。

`er_sde` 已按上游 `k_diffusion/sampling.py:sample_er_sde` 逐行实现（flow 分支：
`er_lambda=σ`、`alpha=1`、3 级积分 + 噪声注入、`σ→0` 早停；有状态 stepper，seed 逐位可复现）
→ `kernels=("euler","er_sde")`（`tests/test_sampler_er_sde.py` 5 条对上游转写**逐位同**，
含 stage 1/2/3 与 s_noise=0 两档），`default_steps=25`、`cfg 出厂 2.5`、`sigma_max` 4.0→1.0；
`beta` scheduler 未实现（官方模板主路也不用它）。

真权重潜空间采样已联调（`sample` 子命令）：int8 DiT + `simple_sigmas(10, 5.0)` + 零条件
（隔离 TE 方差；TE 已通）= er_sde 10 步出 (1,128,4,4) 有限值、4.95 s/步、同 seed 复跑
**bitwise=True**；euler 与 er_sde 轨迹 `cos=0.9449`（kernel 选择真的改变轨迹，不是空转）。

## 8. 条件件本机有件

TE `qwen3.5_9b_int8_convrot`（1409 键 / v5 / 32 层 / hidden 4096 / vocab 248320 /
线性注意力 + visual + MTP 全可见 / `missing=[]`，签名 True）与 AE `flux2-vae*`
（251 键 / latent 32 / conv 64·32 / BN running-stats）都已真件验真，
`TE_LOADABLE/VAE_LOADABLE/LORA_INJECT_READY` 三块板子 = **True / True / True**
（M10c：TE 装载 + 条件编码 + 条件进 DiT 三条真件验真；M10 第三刀：LoRA 注入落地）。

LoRA 侧本机 7 发全签名命中 + 全键可映射 + 宽度对账零失配（融合形 2 发整块直落、
拆开形 5 发走行切片，段序 = 源端映射，见 [`lora.md`](lora.md)）。

## 9. M10c · Qwen3.5 条件塔接线

`src/neolab/parts/moss/qwen35.py` 用 transformers 5.24 原生 `Qwen3_5TextModel` 建 v5 骨架
（`model.language_model.*` 就是它自己的布局，参图逐位同）+ 双 profile 逐位对账
（官方值头 16 / 本机 32；`auto` 只放行「恰好命中一个」，命中 0 与命中 2 都显式拒）+
header 驱动 meta 构图 + 逐张量流式落参（量化码直挂，bf16 只在请求 `quant="bf16"` 时展开）。

真件 strict 逐键账 = int8 发 426/426（`filled=426` = 200 直挂量化码 + 225 plain + 1 展开，
missing=0 / unexpected=0，丢弃分桶 `model.visual` 333 + `mtp` 15 + `lm_head` 1，
常驻 8.346 GiB）与 w4a8 发 426/426（168 个 `qweight` 与 168 个 `q_scale` 成对直挂：
GPTQ int4 的 128 组在 `comfy_quant` 的 JSON 里，装载器不读 `gptq.pack_factor`）。

条件面 = 官方 chat template（im_start/im_end/assistant/`<think>`）+ `add_special_tokens=False`
+ 无 BOS + 4096 硬截断（tokenizer = 官方 `Qwen2Tokenizer` 本机件，pad 248044 与官方常数对账）
→ **末层 hidden 单抽头 `(1,S,4096)`**（不是 35 层 concat 的 143360）。

正/负向同批编码（同一 S）→ CFG 双批 `cat([x,x]) + cat([ctx,neg_ctx])` 取前一半，
两条腿 S 不等显式拒 `cond_seq_len_mismatch`，负向腿只由请求字段 `negative` + `cfg>1` 决定；
`te_unload_after_condition=True` = 摘引用 + `te_release` 归还 8,961,156,096 B +
条件张量 `grad_fn=None`（9 GB 的塔不跟着采样）。

真件端到端 `scripts/spike/m10_te_cond_probe.py cpu`（74.9 s）= 条件 (1,17,4096) →
DiT 出 (1,32,8,8) 有限，与零条件 maxdiff=1.414 / 换 prompt maxdiff=1.143 /
CFG 腿 vs 正向 maxdiff=0.082；采样链本身仍走零条件冒烟（隔离 TE 方差）。

catalog 面 = 本机三发 Qwen3.5 9B TE 判族 `moss`（含官方模板 CLIPLoader 那发
`qwen3.5_9b_int8_convrot`），家族查表探针新增 `qwen3.5_9b_i8` / `flux2_vae_small` 两行 +
`verify` 全节 ALL_OK（18 项守卫）。

单测 `tests/test_qwen35_te.py` 24 条（22 无盘：参图合同 / profile 双档与三条歧义负例 /
模板与 4096 截断 / 家族接线三条 + 2 真件与 GPU）+ `tests/test_moss_te.py` 4 条
（3 disk + 1 gpu：int8 与 w4a8 strict 装载、pad token 合同、`(1,S,4096)` 形状族、卸塔、
DiT 输出随条件变、参图面 `component_not_ready`）。

## 10. M10 · LoRA 注入刀（第三刀）

`src/neolab/parts/moss/lora.py` 的段切片注入：拆开形 `proj.{q,k,v}` 按源端 MOSSImage 映射
（`comfy/lora.py:359-369`：`(proj.qkv, (0, i*third, third))`，i=0/1/2 依次给 q/k/v）
行切进融合 `proj.qkv` 的第 0/1/2 段，融合形 `proj.qkv`/`proj.ffn_up_gate`/`proj.o`/
`proj.ffn_down` 整块直落；源端对 MOSSImage **不映射** `proj.ffn_up`/`proj.ffn_gate` →
引擎显式 `lora_target_unsupported`（本机 7 发零样本，不替源端猜段序），越表键在 header 侧进
`unmapped` 明账；scale = alpha/rank × strength（无 alpha 键恒 1.0，kohya 252 个 /
pussy_8steps 168 个 `.alpha` 逐目标取）、strength 窗口 [-2,2]、strength 0 跳过。

量化基座（真件 168 把 QuantizedTensor）走前向旁路（钩子在融合输出对应段 `index_add`，
与 `chunk(3)` 读法同一份段序，基座 int8 GEMM 逐位不变），bf16 基座 bake
（ΔW 在 fp32 里算、只写进目标行切片）+ `release_moss_loras` 卸钩与逐位还原。

段序的**证明式**判据 = 同一份权重下「拆开形参数化」与「融合行切」前向逐位同、
q 的 ΔW 落两边后仍逐位同。

单测 `tests/test_moss_lora.py` 20 条（12 无盘 + 7 发真件 disk + 1 真件 GPU 旁路）+
探针 `scripts/spike/m10_lora_probe.py`（`plan` = 7 发 mapped==pairs、width_ok=True、
segmented 123/0/0/123/126/105/57；`inject` = int8 DiT + 拆开形 + 融合形 414 条全 bypass、
maxdiff=1.094、**restore_bitwise=True**、hooks_left=0；`sample` = er_sde 10 步带 LoRA vs
基座 image_maxdiff=1.141、非平坦零 nan/inf、同 seed 逐位复现）→
`reports/spike/m10_lora_probe.txt` + `reports/spike/m10_lora_image.png`；
全量非盘非 GPU 套件 400 条全绿。