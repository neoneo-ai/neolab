# M5 图像引擎验证计划（2026-11-22）

> 编号说明：upscale 2x 的分块解码尾巴记作 **M4a**（见 reports/h3/ecosystem.md 第 4 节），
> `M5` 这个编号给图像引擎验证用。M5 的出图判据不进 pytest（引擎侧惯例：数值/图像判据落 reports，
> pytest 只收纯函数：键位映射、尺寸对齐、pad/mask 计算、tile 计算）。

## 1. 口径（做什么、不做什么）

只验 **Neo 侧要自己实现** 的部分。两条排除口径：不依赖 ComfyUI 的功能不验；就是 ComfyUI 节点/插件的功能不验。

**做**：int8-convrot / fp8-scaled / nvfp4 读端（复用 `neolab.quant_bridge`）· QwenImage2.1 DiT 装配与前向 ·
**Krea2 自研 DiT 装配与前向（28 blocks + txtfusion + 12-tap）** · Qwen3-VL 多模态编码（文本 + 参考图，
权重含 `visual.*` 351 张量）· 两套 VAE 的 encode/decode（32ch 与 128ch 两个潜空间）· sigma/CFG 采样循环
（模板真值 `cfg 1.0 / euler / simple / denoise 1.0`）· LoRA 注入与强度扫描 · 控制网 patch 注入 + 控制图直连
强度 · mask→latent 合成 · 32 像素对齐尺寸链与扩图双次归一化链。

**不做**：任何 ComfyUI 节点图执行（`KSampler`/`VAEDecode`/`SaveImage`/`CLIPLoader` 已由生产验过）·
SAM3 点选分割（`sam3_seg.py` 零 comfy 依赖）· Canvas 上传/画廊/任务中心/模型下载/LLM 反推提示词。

## 2. 实测事实（M5 难度依据，2026-11-22 本机解剖；试验解释器 diffusers 0.42.1 / transformers 5.5.4）

| 组件 | diffusers/transformers 现成类 | 与本地权重的关系 |
| --- | --- | --- |
| QwenImage 2.1 DiT | `QwenImage21Transformer2DModel(patch_size=1, in_channels=64, out_channels=64, num_layers=32, attention_head_dim=128, num_attention_heads=32, context_in_dim=4096, mlp_ratio=3, causal_condition=True)` | `qwen_image_2.1_int8_convrot`：32 个 `transformer_blocks`、hidden 4096、`img_in[4096,64]` — 与默认 config 逐项吻合 |
| Qwen-Image 原 DiT | `QwenImageTransformer2DModel(patch_size=2, in_channels=64, out_channels=16, num_layers=60, num_attention_heads=24, joint_attention_dim=3584, zero_cond_t, use_layer3d_rope)` | 本地无 24B 原图，仅作对照 |
| VAE（Krea2 用） | `AutoencoderKLQwenImage(base_dim=96, z_dim=16, dim_mult=[1,2,4,4], temperal_downsample=[F,T,T])` | `qwen_image_vae`：194 张量，`conv1[32,32,1,1,1]` |
| VAE（2.1 用） | `AutoencoderKLQwenImage21(base_dim=96, decoder_base_dim=144, z_dim=64, dim_mult=[1,2,4,8,8], temperal_downsample=[F,T,T,T], is_residual=True, scale_factor_spatial=16)` | `qwen_image_2.1_vae_bf16`：238 张量，`conv1[128,128,1,1,1]` → z_dim 64 + 2×2 patch = 128 |
| 控制网 | `QwenImageControlNetModel(num_layers=60, extra_condition_channels=0)` | `qwen_image_2.1_fun_controlnet_union_int8_convrot`：390 张量，`control_blocks.*` + `control_img_in`（覆盖率见 `images/keymap.md`） |
| 文本编码器 | `transformers.models.qwen3_vl`：`Qwen3VLForConditionalGeneration` + `Qwen3VLTextConfig/Qwen3VLVisionConfig` | TE 权重是 HF 命名：`model.layers.N.{input_layernorm, self_attn.q/k/v/o_proj, self_attn.q/k_norm, mlp.gate/up/down_proj}` + `model.embed_tokens` + `model.norm` + `lm_head` + 351 个 `visual.*` |
| 生图 pipeline | `pipelines/qwenimage*`（t2i/img2img/edit/edit_plus/edit_inpaint/inpaint/controlnet/controlnet_inpaint/layered/qwenimage21）+ `modular_pipelines/qwenimage21_turbo` | 参照 A 的直跑范本 |


Krea2 DiT 解剖（`krea2_turbo_int8_convrot`，12.57GB，header 878 项 = 430 主键 + 448 量化附属，
F32 354 / BF16 76 / I8 224 / U8 224）：
`blocks.0..27`（hidden 6144）、`first.weight[6144,64]`、`last.linear[64,6144]`、`last.modulation.lin[2,6144]`、
`tmlp.N` / `tproj.N` / `txtmlp.N{weight,bias,scale}`、`txtfusion.{layerwise_blocks.0, refiner_blocks.0, projector[1,12]}`。
→ **diffusers 无对应类**，Krea2 是自研 DiT；`projector[1,12]` 是 12 个 tap 的混合权重。
（口径修正，详见 reports/images/keymap.md：Krea2 图像流 hidden **6144**，其文本塔与 4B TE 同在 **2560** 域，跨域只走
`txtmlp.1[6144,2560]` 一次；先前笔记的「2560 无依据」不准确，8B TE 才是 4096。）

量化签名与 M1 一致：`<key>.weight`(I8/F8_E4M3) + `<key>.weight_scale`(F32) + `<key>.comfy_quant`(U8 JSON)
→ 复用 `src/neolab/quant_bridge.py`，不新增读端框架。

## 3. 判据设计（两条参照腿，主判据说清）

- **参照 A（硬判据）＝ diffusers pipeline 直跑同一套权重**（dequant 到 bf16，CPU/分档上卡）：同权重同数学
  → 逐 latent 数值对齐。门限：**逐步潜变量 cosine ≥ 0.999**、**首步去噪速度余弦 ≥ 0.999**（沿用 M3 口径：
  M3 用 1 步速度余弦 0.9997 当主判据，整图 SSIM 0.674 只作参考）。
- **参照 B（软判据）＝ ComfyUI 真跑产物**：同 seed / 同 prompt / 同技能参数的 PNG，作语义与可用性对照。
  **不追逐像素一致**——KSampler 的 sigma 表、CFG 分支写法、VAE scale 参数与 diffusers 必然不同。
- 每族功能加「接一件且改变输出」判据（M4 风格）+ 定向不变量：LoRA 强度曲线单调、mask 区外逐像素
  max diff ≈ 0、扩图区外不变、控制图直连强度单调影响姿态。


## 5. 步骤

### M5a Qwen Image 2.1 线打穿（diffusers 有类，先建参照系，估 3 人日）

| 步 | 内容 | 判据 | 产物 |
| --- | --- | --- | --- |
| a1 | 键位解剖：ComfyUI 键 vs diffusers/transformers 模板键（小尺寸实例，`scripts/m5_keys.py`） | DiT 类选定且覆盖 100%；两套 VAE 各自结论；控制网 patch 覆盖率结论；Krea2 判「无 diffusers 类」 | `reports/keys_m5.json`、`reports/images/keymap.md` |
| a2a | 键映射 + 全尺寸形状校验：ComfyUI 键 → 模板键的纯函数映射，meta 骨架逐键形状比对 | 逐键形状零差异（missing / unexpected / shape_bad 全零）；控制网与 Krea2 出建模输入表 | **完成**：`src/neolab/keymap_image.py`、`scripts/m5_shapes.py`、`reports/images/shapes.md` + `M5_shapes.json` + `tests/test_keymap_image.py` |
| a2b | 读端三件：VAE / DiT（int8 常驻）/ TE（含 visual 塔） | 装载无 missing/unexpected key；1024² 图 encode→decode 往返 SSIM ≥0.98；TE 条件形状正确、同 prompt 可复现 | `src/neolab/{load_vae_image,load_dit_image,load_te_image}.py` + 纯函数单测 |
| a3 | T2I 心跳：`cfg1 / euler / simple / steps 25` 出 1024×1024 | 图不是噪声；同 seed 换 prompt 画面变；对参照 A 逐步 latent cosine ≥0.999 | `scripts/m5_a3_e2e.py`（e2e 出图）+ `scripts/m5_a3_refA.py`（参照 A 直跑） |
| a4 | 参考编辑：`TextEncodeQwenImage21` 数学口径（参考图→VAE latent→token 拼接、`resolution` 归一、多图槽、正负同节点两路） | 身份/服饰语义保持 + 对参照 A latent 轨迹对齐 | **完成**：`scripts/m5_a4_e2e.py` + `scripts/m5_a4_refA.py` + `reports/images/ref-edit-parity.md`（int8/bf16 全步 x+pred 逐位同，双参考图与负 prompt CFG 逐位同，出图 identical） |
| a5 | 扩图链：四边 pad + 两次 32 对齐归一化（1MP → target MP）+ outpaint LoRA | 区外像素变化 ≈0；新增区连续无缝；与 ComfyUI 产物语义对照 | findings |
| a6 | 局部编辑：mask→latent 合成 + 强度扫描 + 区域约束 prompt | 区内变、区外不变（区外逐像素 max diff 门限） | findings |
| a7 | 控制网直连：patch 注入 + pose 骨架图 + 直连强度扫描 | 姿态随强度单调趋近骨架图 | findings |

状态（2026-11-23）：**a1 / a2a / a2b / a3 / a4 完成**。a3 的硬判据（对参照 A 逐步 cosine ≥0.999）用
`scripts/m5_a3_refA.py`（安装版 `QwenImage21Pipeline` 直跑，`use_kv_cache=False`，显式 26 点阶梯与参考噪声）
对 `scripts/m5_a3_e2e.py --dump-traj` 逐位对账：bf16 全步 x cos ≥0.999、与 pipeline 全步逐位同（出图
identical），4320 token 最终 latent 0.999076；int8 在 2304 token 达标、4320 token 未达标
（`reports/images/t2i-parity.md` §5.12 遗留项）。a4 用 `scripts/m5_a4_refA.py`（范本 `image=` 分支 + 注入引擎腿的参考
潜变量）对 `scripts/m5_a4_e2e.py --dump-traj` 逐位对账：条件（hidden + img_mask）逐位同，512x512 与
1024x576 全 28 步 x/pred 逐位同（双参考图 4 步、负 prompt CFG2.0 4 步亦逐位同），出图 identical；语义侧
红 cube 换蓝保持几何与机位（`reports/images/ref-edit-parity.md`）。a5–a7 未开始。

a4 int8 基线复跑（2026-11-23，对照 `logs/_baseline_a4_int8.json`）：TE 骨架改 dict config 构造后 TE hidden
rms 9.895624→9.861742、absmax 700→688，28 步 latent rms 1.282951→1.283506，出图 273841→273775 字节，
filled=297 / qt=224 / 常驻比例 0.9992 不变、首步逐位复现、`pass` 仍 True。基线位移来自 TE 骨架构造，不是生成路径回归。

### M5b Krea2 线（自研 DiT，估 3 人日）

b1 自写 `src/neolab/model_krea2.py`（blocks / txtfusion / tmlp / tproj / txtmlp / last.modulation）；
b2 12-tap 条件注入 + TE 4096 → DiT 6144 的投影口径定案（`txtfusion.projector[1,12]` 用法，**最高风险点**）；
b3 RoPE/位置编码口径（权重无位置参数 → 纯计算，与参照 A/B 交叉验证）；
b4 出片判据同 a3（`steps 8`）；Krea2 无 bf16 金标准 → 判据降为「int8 / fp8_scaled / nvfp4 三档互比 +
与 ComfyUI 产物语义对照」。

状态（2026-11-23）：**b1 / b2 / b3 / b4 完成**（零 `comfy` import，24G 卡 576×576 8 步全 PASS）。
b1 骨架 430 键 1:1：header=430 template=430，missing/unexpected/shape_bad 全零（cfg layers=28、features=6144、
patch=2、channels=16、heads=48、kvheads=12）→ `src/neolab/model_krea2.py` + `tests/test_model_krea2_units.py` 13 例。
b2 12-tap 条件：TE 4b taps [2,5,…,35] 展成 [1,seq,12×2560]，prefix drop 34、seq=12，`txtfusion` 在 DiT 内拆回 12 轴。
b3 参考编辑：参考图 VAE 编码 → 归一潜变量接在目标图 token 之后（72×72 整除 patch 2），RoPE 第一轴 = 参考图编号；
`--ref-method=index_timestep_zero` 给参考段用 t=0 调制行（tvec 前 bs 行当前 sigma、后 bs 行 t=0，切点 = 文本长 + 目标图
token 数）。参考腿 8 步 0.123s/step、峰值 16701 MiB，出图与无参考出图逐像素平均绝对差 48.839（参考确实改画面）。
b4 量化自洽：int8_convrot 与 fp8_scaled 同 seed 各 8 步，int8 qt=224 常驻 12.56 GiB 0.080s/step、fp8_scaled qt=256
常驻 12.24 GiB（常驻/文件量 = 1.0）0.267s/step，两档潜变量平均绝对差 0.096489、像素平均绝对差 0.099，两档首步逐位
可复现 → `reports/M5_b4_quant.json` + `reports/images/quant-tiers/*.png`。fp8_scaled 的 scale 表在
`__metadata__._quantization_metadata` 层表里（没有逐键 `.comfy_quant`，scale 键 = 去 `.weight` 的前缀 + `.weight_scale`），
`quant_bridge.iter_entries` 读它并把 fp8 权重留在量化域。nvfp4 档未跑。

### M5c 扫表与收口（估 0.5–1 人日）

c1 量化变体扫（DiT int8/fp8/nvfp4 + TE int8/fp8/nvfp4，同 seed 图指标 SSIM ≥0.97、cosine ≥0.999）
→ `scripts/m5_quant_scan.py`；c2 显存/耗时表（沿用 `render_h3.py` 的采样口径）；c3 写 `reports/M5_findings.md`（计划件，未落地）。

## 6. 里程碑验收句

零 `comfy` import，加载本地 int8/fp8 生图权重，出 Krea2 1024² T2I 与 Qwen2.1 的 T2I / 参考编辑 / 扩图 /
局部编辑 / 控制图直连五类图；对 diffusers 同权重参照逐步潜变量 cosine ≥0.999，24G 卡峰值 ≤20 GiB；
LoRA 与 mask 的定向不变量成立。

## 7. 风险

1. **Krea2 无范本**（RoPE、12-tap、txtfusion 语义全靠反推）→ 卡住则判据降级为「三档量化自洽 + 语义出图」，
   不把 Krea2 写成硬门槛。
2. **文本编码的 ComfyUI 数学口径**要「读参照、不 import」：`TextEncodeQwenImage21` 的图 tile 与 `resolution`
   语义、`CLIPTextEncode(type=krea2)` 的 tap 选择、KSampler sigma 表、VAE scale/shift（与 M2 一样只读公式）。
3. **显存**：24G 卡靠 int8 常驻 + 串行换入换出（TE 编码完卸载，与 Studio 换入换出行为一致）。
4. 参照 B 需要生产侧配合出一次图（五个技能、同 seed）。

采样真值（技能模板写死，不猜）：Krea2 `cfg1 / euler / simple / denoise1.0 / steps 8`；Qwen2.1
`cfg1 / euler / simple / steps 25`，编辑族 `steps 30`；Krea2 文本编码走 `CLIPTextEncode(type=krea2)` 正负两节点，
Qwen2.1 走 `TextEncodeQwenImage21`（带 VAE、`resolution 0`、`images.image_1/image_2` 槽，同节点出正负两路）。
基础分辨率 1024、默认比例 16:9、32 对齐（编码器只吃 32 的倍数）。

## 4. 权重集与显存账（5090D 24G）

| 线 | 权重（磁盘实测） | 文件量 | 常驻显存预估 |
| --- | --- | --- | --- |
| Krea2 | `Krea2/krea2_turbo_int8_convrot` 13.49 + TE 4b（**int8 版缺文件，用 `qwen3vl_4b_fp8_scaled` 5.24 替**）+ `qwen_image_vae` 0.25 | ≈18.98 GB | DiT int8 ≈7 GiB + TE fp8 ≈5 GiB + VAE/激活 → 1024² 峰值 ≈12–14 GiB |
| Qwen2.1 | `Qwen/qwen_image_2.1_int8_convrot` 7.26 + `qwen3vl_8b_int8_convrot` 9.35 + `qwen_image_2.1_vae_bf16` 0.68 + 控制网 patch 3.78 + LoRA 0.34 | ≈21.4 GB | DiT int8 ≈4 GiB + TE int8 ≈9 GiB + patch ≈3.7 GiB；TE 编码完即卸载 → 峰值 ≈14–17 GiB |
| 金标准 | `qwen_image_2.1_bf16` 14.23 GB（Krea2 无 bf16 文件，只能 int8↔fp8↔nvfp4 互比） | — | CPU 参照，不上卡 |

前提：**必须复用 M3 的 int8-GEMM 桥**，不做「整模型 dequant 到 bf16 上卡」（Krea2 bf16 = 27 GB，必 OOM）。

磁盘缺文件（预设 alt 列出但本机没有，属独立小账，可另开修默认名）：`qwen3vl_4b_int8_convrot`、
`krea2_turbo_bf16`、`krea2_turbo_mxfp8`、`krea2_raw_*`、`qwen3vl_8b_bf16`、`qwen3vl_8b_w4a8`、
`qwen_image_2.1_turbo_bf16`。
