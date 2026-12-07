# M5a-a3：直挂端到端出图（TE → DiT int8 → VAE）

脚本 `scripts/m5_a3_e2e.py`（`python scripts/m5_a3_e2e.py [vae] [bf16] [--seg] [--cfg=W] [--no-gate] [--size=N] [--steps=N] [--seed=N] [--prompt=...]`），
产物按变体命名 `M5_a3_e2e_{int8|bf16|int8_cfg4}.png` + 同名 `_latents.pt`，对照 JSON
`M5_a3_e2e_{int8|bf16|int8cfg4}.json`。
数据 `reports/M5_a3_e2e.json`，产物 `reports/M5_a3_e2e.png`、`reports/M5_a3_e2e_latents.pt`
（出图与 latent 快照已在结论后清理，见 §5.10 末尾保留清单；指标记录保留在各 `.json`）。
运行环境：RTX 5090 D v2 24GiB，torch 2.10.0+cu130，diffusers 0.42.1，transformers 5.5.4。
全链路只走自家装载器（`load_te_image` / `load_dit_image` / `load_vae_image`）+
diffusers `FlowMatchEulerDiscreteScheduler`（dynamic shift），无 ComfyUI 运行时。

结论：**OVERALL PASS**。512px 与 1024px 均出图（非平、结构随 prompt），三段全绿；
与 ComfyUI 参考出图逐图对账到 SSIM 0.964 / 最终 latent cos 0.999915（§5.10）。
途中修掉四个决定性 bug（见 §3）。

## 1. 采样口径（对齐 diffusers `QwenImage21Pipeline`）

- TE 条件：raw 模板串 → 丢 system 前缀 → 取 final RMSNorm **前** 的 hidden（post-hook 返回 `args[0]`）；
  8B int8 直挂，hidden `(1,15,4096)` rms **13.106**。
- 初始 latent：`randn(1,64,1,h/8,w/8)` → `pack_latents` → `(1, (h/16)(w/16), 64)`。
- 步长：`sigmas = linspace(1, 1/N, N)`，`mu = calculate_shift(num_image_tokens, 256, 4096, 1024, 4096)`
  （512px→0.63，1024px→1.15），`retrieve_timesteps(scheduler, N, sigmas, mu=mu)`。
- **timestep 传 `t/1000`**：模型 `QwenImage21TemporalTimesteps.time_factor=1000`，
  docstring 要求 timestep∈[0,1]，pipeline 源码即 `timestep=t/1000`。
- 注意力 mask：`append_target_slots(text_only_mask(text_len), n_target)`（True 槽 = 4 个 2×2 latent token），
  与 a2b 的 `cat([zeros(text_len), ones(grid²/4)])` 恒等。
- 解码：joint 输出取目标切片 → `unpack_latents` → `latents/std + mean`（q21 64 通道 5D）→ `vae.decode`。

## 2. 结果

| 运行 | 注意力 | 步数 | 平均步时 | DiT 峰值 | 最终 latent rms | 解码 | PNG |
|---|---|---|---|---|---|---|---|
| 512px int8 | flex 默认 | 28 | 0.93s | 7.08GiB | 0.5208 | (1,4,512,512) 0.45s | 587KB 非平 |
| 512px **bf16** | flex 默认 | 28 | 0.098s | 13.73GiB | 0.5212 | 0.52s | 598KB 非平 |
| 512px int8 **cfg4.0** | flex 默认 | 28 | 1.67s | 7.23GiB | 0.6039 | 0.53s | 545KB 非平 |
| 1024px int8 `--seg` | 分段 SDPA | 28 | 6.50s | 7.52GiB | 0.5277 | (1,4,1024,1024) 0.74s | 2.17MB 非平 |

产物按变体命名互不覆盖：`M5_a3_e2e_{int8|bf16|int8_cfg4}.png` + 同名 `_latents.pt`。
步时/峰值在 GPU 共享环境下测得（`--no-gate` 功能口径，不作性能判据；早期 bf16 bug 期对照见 §3）。
表内 latent rms 为 §3 第 4 条（MLP 两半顺序）修复前测得；修复后参考 B 的 1024×576 运行为
`lat_rms=1.0894`（§5.10）。

- TE：8B int8 编码 1.8–2.3s、峰值 10.11GiB、hidden `(1,15,4096)` rms **13.106**、`img_mask_true=0`。
- DiT：224 个 QuantizedTensor 直挂，常驻 7.251GiB（文件 7.257GiB 的 0.9992），首步逐位确定；
  1024px 轨迹 per-token rms 0.9907 → 0.5277 单调下降，NaN/Inf 均 0。
- VAE q21：decode 0.45s(512)/0.74s(1024)，峰值 2.34GiB/7.74GiB；通道 std 0.240/0.275/0.280、
  alpha 均值 0.929、`flat=False`。
- 图像侧证：1024px 图 8×8 亮度栅格 53→225，R−B 全图基本为正（prompt
  "a red cube on a white table" 的暖红倾向）。无 CFG、28 步、极简 prompt，粗结构图属预期。
- bf16 对照证明当时的"latent 停在噪声"与量化无关（bug 期 bf16 同样 rms≈1.01）。

## 2.5 出图级量化对照（同 seed 512px，`neolab.image_metrics`）

| 对照 | SSIM | PSNR |
|---|---|---|
| int8 vs bf16（同 seed） | **0.94828** | **28.71 dB** |
| int8 vs int8+cfg4.0 | 0.56591 | 17.58 dB |
| bf16 vs int8+cfg4.0 | 0.56680 | 17.58 dB |

- F 层余弦 0.967 的出图后果 = **SSIM 0.948 / PSNR 28.7dB**：同 seed 下 int8 与 bf16 出图高度一致，
  量化噪声沿 28 步累积为可见但不破坏结构的差异（latent rms 0.5208 vs 0.5212 几乎相同）。
- CFG 效果跨精度一致（bf16/int8 对 cfg 图的 SSIM 均 0.566）⇒ CFG 口径无精度依赖；
  cfg4 的 latent rms 0.604 > 无 CFG 0.521（引导幅度增大，属预期）。
- CFG 实现（diffusers 口径）：正向 + 负向（`""`）拼 batch，`encoder_hidden_states_mask` 标有效位
  排除 0-padding，`pred = neg + W·(pos − neg)`。
- 这三张 512px 变体出图与 latent 快照属 MLP 两半顺序修复前产物，已清理；对照数值保留在
  `reports/M5_a3_comfy_compare.json` 与 `M5_a3_e2e_*.json`。

## 3. 本轮修掉的四个决定性 bug

1. **TE 条件应取 norm 前 hidden**：transformers 5.x 的 `hidden_states[-1]` 已过 final RMSNorm，
   原 pre-hook `inputs[0]` 实为 no-op（实测 rms 3.24）；正确写法是 post-hook 返回 `args[0]`
   （实测 rms **13.106**，与 diffusers 参考口径一致，约 4× 强）。修复于 `neolab/load_te_image.py::encode_te`。
2. **timestep 尺度**：原实现传 scheduler 的 0–1000 尺度 `t`，模型内部 `time_factor=1000` →
   实际嵌入 t≈1e6，调制全毁，latent 停在 rms≈1.01（≈纯噪声），出图为"均匀色+高频噪"。
   改 `t/1000` 后 latent rms 落到 0.52，图出现真实结构。
3. **VAE 出图切片**：解码张量 `(1,4,H,W)` 被按 `img[0, :, :4]` 切成高度（产出 512×4 假图），
   改为 `img[0, :4]` + 形状护栏 + 通道级统计 + `flat` 检测。
4. **MLP 融合权重两半顺序**：`img_mlp.gate_up.weight` 拆二时前半喂 `img_mlp.proj`、后半喂
   `img_mlp.gate_layer`，与检查文件行序（`[gate; up]`）相反 → SiLU 门与乘数项互换。
   block0 子层对账抓出：`mlp` cos **0.7998**（`q/k/v/attn` 全 0.99998），手工按 `silu(前)*后`
   重算得 cos 0.99982。改 `GATE_UP_TARGETS` 前=gate_layer、后=proj 后 `mlp` cos **0.99981**、
   `block_out` 0.8421→0.99982（`neolab/keymap_image.py`）。这一条是 25 步轨迹分叉的根因，
   单看 512px 出图"非平"看不出问题。

## 4. M5a-a2c 归因修正（重要）

- 复盘事实：parity 的 `build_inputs()` 用 `append_target_slots(text_only_mask(64), 1024)`
  **显式**把同一份文档 mask 同时喂给 bf16 与 int8，两者 attention 路径同源
  （int8 的 qtensor 路只替换 GEMM，不动 attention）；a2b 的 mask 与该 mask 恒等。
  ⇒ a2c 的 F 余弦 0.967 **不是**"int8 忽略 img_mask"造成的。
- 复跑（`scripts/m5_dit_parity.py` → `reports/M5_a2c_dit_parity.json`）：
  T max rel_rms **0.00885** / cos_min **0.999961**；F cos **0.967**（rel_rms 0.256）；
  N 负对照 cos **0.252** → PASS。
- F 差距归因改为：int8 量化噪声沿 60 层累积（tensorwise + Hadamard 码的固有噪声）。

## 5. 全分辨率注意力

- 默认 `QwenImage21FlexAttnProcessor` 未编译时张开全量分数矩阵（4096+15 token ≈ 40GB，实跑 34s）；
  a3 用 `--seg` 切到 `QwenImage21AttnProcessor`（分段 SDPA，同一 block-causal 结构），
  1024px 单步 6.5s、峰值 7.52GiB。
- 注意：分段处理器按前缀段展开循环（段数 = 文本 token 数），长 prompt（数百 token）会显著加循环，
  生产化需 flex-compiled 或自研 CUDA 核（M5b）。

## 5.5 ComfyUI 参考出图口径（`scripts/m5_comfy_meta.py` 解析 PNG tEXt 元数据）

解析方法同 Neo-Studio `studio/util.py:_extract_media_metadata`（PNG `tEXt` 块里的 `prompt` = API 执行图、
`workflow` = 完整图）。已解析 `F:\comfy\Comfyui-WF-2026.8.8\ComfyUI\output` 下 11 张 Q21 出图：

| 口径项 | ComfyUI 参考实际值 | 我方 a3 现值 | 判定 |
|---|---|---|---|
| DiT | `qwen_image_2.1_int8_convrot.safetensors` | 同一文件 | ✅ 同 |
| TE | `qwen3vl_8b_int8_convrot.safetensors`（type=qwen_image） | 同一文件 | ✅ 同 |
| VAE | `qwen_image_2.1_vae_bf16.safetensors` | 同一文件 | ✅ 同 |
| **CFG** | **cfg=1.0（全部 11 张，无 CFGGuider / ModelSampling 节点）** | 默认 1.0（另有 cfg4 变体） | ✅ 默认口径同；**cfg4 是我方设计项，非参考口径** |
| 采样 | `euler` + `scheduler=simple` + denoise=1.0，steps 25/30/50 | FlowMatchEulerDiscrete + Euler | ✅ 同族（simple = 移位后的均匀 sigma 阶梯） |
| shift | 无 shift 节点 → 模型自带动态 shift（`model_sampling`，base 0.6 / max 2.6） | `true_shift=True` 显式设 base/max | ✅ 同（mu 与参考日志数值一致） |
| 其它 | 多数带 `QwenImage21Cache`（TeaCache）+ LoRA + img2img（LoadImage） | 纯 t2i、无 Cache、无 LoRA | ⚠️ 逐图对照须挑无 Cache 无 LoRA 的干净图 |

干净的纯 t2i 参考只有 `Qwen_image_2.1_00013.png`（1376×768、seed=0、25 步、cfg=1.0、无 Cache/LoRA），
但其提示词为裸露内容，我方不生成该类图像 → 逐图对照改用良性提示词的参考图（待生成）。

口径结论：**参考侧本来就没有 CFG 4.0**，§2.5 的 cfg4 变体是我方设计项，逐图对照一律按 cfg=1.0 比。
种子可复现性：参考侧 `KSampler.seed` 写进元数据（如 seed=0），我方 `--seed` 同值时初始噪声与
ComfyUI 的 `torch.randn(generator)` 同源，具备逐位复现条件。

### 5.6 新增干净 t2i 参考（`output/NeoAgent/2026-11-23_*`，用户新出）

| 参考 | 尺寸 | seed | steps | cfg | 采样 | 提示词 |
|---|---|---|---|---|---|---|
| `2026-11-23_00004_.png` | 864×1280 | 3661503154834421156 | 25 | 1.0 | euler/simple | 中国美女 |
| `2026-11-23_00001_.png` | 1024×576 | 226815474809770250 | 25 | 1.0 | euler/simple | 古装美女 |

两张均无 LoRA、无 TeaCache、纯 t2i，是逐图对齐的可用参考（§5.5 里唯一干净的 00013 提示词不可用）。

### 5.7 为逐图对齐补的能力（`scripts/m5_a3_e2e.py`、`scripts/m5_comfy_compare.py`）

- `--size=WxH`：非方图贯通 latent 形状、`pack/unpack_latents`、DiT ids、VAE 往返断言与出图尺寸；
  产物与 JSON 名带尺寸后缀（`M5_a3_e2e_int8_864x1280.png`），互不覆盖。
- `--prompt-file=<utf8>`：中文提示词经命令行传参会被代码页转码打碎（实测 `中国美女` 进 TE 变乱码），
  改从 UTF-8 文件读。
- `scripts/m5_comfy_compare.py`：同尺寸逐图 SSIM / PSNR / 亮度与 R−B 偏差，累积进
  `reports/M5_a3_comfy_compare.json`。

### 5.8 复现状态：已完成（见 §5.10）

- 参考 A 复现（864×1280、seed 3661503154834421156、25 步、cfg 关、`--seg`）：TE 段 PASS
  （`hidden=(1, 10, 4096)`、seq=10、2.21s、峰值 10118MiB，证明非方图 + 中文 prompt 路径已通），
  DiT 段曾报 `RuntimeError: cuBLAS handle creation error: 1`（`comfy_kitchen` int8_linear）——
  同机 unsloth studio 占 20GB / 88% util，显存不足以建 cuBLAS 句柄。GPU 空出后未复跑（参考 B 已通）。

### 5.9 逐图复现命令（需先空出 ≥11GiB 显存：关掉/暂停 unsloth studio）

```powershell
cd D:\Work\projects\neo-engine-lab
$py = 'C:\Users\tony\.unsloth\studio\unsloth_studio\Scripts\python.exe'
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader   # 先确认空闲显存

# 参考 A：864x1280 / seed 3661503154834421156 / 25 步 / cfg=1.0（= 不传 --cfg）
& $py scripts/m5_a3_e2e.py --seg --no-gate --size=864x1280 --steps=25 `
  --seed=3661503154834421156 --prompt-file=reports/images/_prompt_refA.txt

# 参考 B：1024x576 / seed 226815474809770250 / 25 步 / cfg=1.0 / 模型自带 shift 0.69
& $py scripts/m5_a3_e2e.py --no-gate --shift=0.69 --size=1024x576 --steps=25 `
  --seed=226815474809770250 --prompt-file=reports/images/_prompt_refB.txt

# 逐图对照（SSIM / PSNR / 亮度与 R-B 偏差 -> reports/M5_a3_comfy_compare.json）
$O = 'F:\comfy\Comfyui-WF-2026.8.8\ComfyUI\output\NeoAgent'
& $py scripts/m5_comfy_compare.py reports/M5_a3_e2e_int8_864x1280.png "$O\2026-11-23_00004_.png" refA
& $py scripts/m5_comfy_compare.py reports/M5_a3_e2e_int8_1024x576.png "$O\2026-11-23_00001_.png" refB
```

要点：中文提示词必须走 `--prompt-file`（命令行传参会被代码页打碎）；不传 `--cfg` 即参考口径
cfg=1.0；`--shift` 必须按参考模型自带值（Q21 出厂 0.69），`--no-shift` 走的是 diffusers 动态
shift，与参考 sigmas 不同阶梯。1024x576（2304 图像 token）用默认 flex 处理器即可
（实测 0.101s/step、峰值 7262MiB）；864x1280 这类长流才需要 `--seg`。
产物：`reports/M5_a3_e2e_int8_1024x576.png` + 同名 `_latents.pt`/`.json`（保留）；864x1280 的
修复后出图与参考 A 的逐位对账见 §5.11，人眼核对图集中在 `reports/samples/`。
`m5_comfy_compare.py` 已用 int8 vs bf16 两张 512 出图做过口径校验：SSIM 0.94828 / PSNR 28.705 dB，
与 §2.5 记录一致。

### 5.10 逐图对齐结果（参考 B：1024×576 / seed 226815474809770250 / 25 步 / cfg 1.0 / euler+simple）

逐步对账与 VAE 侧对账的一次性探针脚本已在结论后清理。参考侧数据保留：
`reports/_comfy_latents_refB.pt`（31MB，由 `reports/images/_comfy_e2e_refB.py` 在 ComfyUI 环境跑同一
KSampler 导出 noise/sigmas/逐步 x 与 x0/层输出）与 `reports/_comfy_latents_refB_bf16.pt`
（101MB，bf16 权重同口径）。参考 A 的同口径导出是 `reports/_comfy_latents_refA.pt` /
`_comfy_latents_refA_bf16.pt`（`_comfy_e2e_refB.py refA [权重]`）。重跑逐图对齐只需 §5.9 的
`scripts/m5_a3_e2e.py` + `scripts/m5_comfy_compare.py`。

| 环节            | 对账口径                              | 结果                                  |
|----------------|--------------------------------------|--------------------------------------|
| 初始噪声        | ComfyUI `prepare_noise` vs `randn(seed)` | cos **1.0**（逐位同）                |
| sigmas         | `simple` 25 步阶梯                   | **26 点逐位同**（1.0, 0.9795, 0.9582, 0.936 … 0.0767, 0.0） |
| temb / modulation | ComfyUI 层抓取 vs 我方层抓取        | 逐位同                               |
| block0 子层    | q/k/v/attn/mlp 逐层（sigma 0.6）     | q/k/v/attn cos 0.99998，mlp cos 0.99981 |
| block0 流切片  | 我方 joint 尾 2304 token vs 参考图像流 | cos **0.999997**（rel 0.00265）        |
| 逐步 x         | 25 步轨迹                            | cos ≥ **0.99992**                    |
| 逐步 v         | v = (x − x0)/σ（ComfyUI `CONST` 口径） | cos ≥ **0.9991**                     |
| 最终 latent    | 归一（DiT）空间                      | cos **0.999915**，rms 1.0884 vs 1.0881 |
| VAE 侧基线     | 我方 VAE 解码参考 latent vs 参考 PNG  | SSIM **0.96616** / PSNR 30.90dB       |
| 全链出图       | e2e 出图 vs 参考 PNG                 | SSIM **0.96405** / PSNR 30.30dB       |

口径要点（逐图对账必须按这三条做，否则读数全是假的）：

1. **latent 空间**：ComfyUI KSampler 的返回是 VAE raw 空间（`process_out = latent*std + mean`，
   rms **4.18**），我方 DiT 轨迹是归一空间（rms ~1.0）。对账必须把参考侧还原回归一空间
   （64 通道 mean/std 见 `comfy/latent_formats.py:QwenImage21`）；直接比 raw 得 cos 0.29。
2. **布局**：packed `(1, 2304, 64)` 的行序是 `(h, w, c)`，unpacked `(1, 64, 36, 64)` 是 `(c, h, w)`，
   两者直接 flatten 比 cos 得 0.005（正交假象，v rel 恒为 √2）。必须
   `reshape(1, h, w, 64).permute(0, 3, 1, 2)` 之后再比。
3. **流/token**：我方 joint 流 = 11 文本前缀 + 2304 图像 = **2315** token；ComfyUI 的图像流是
   **2304**（文本经 cross-attn 注入，不进流）。取我方输出尾 2304 即与参考侧图像流对应，
   层对账也用这个切片。

结论：**DiT 侧已无残余**（轨迹逐步 cos ≥0.9991、最终 latent cos 0.999915）。整图 0.964 与
VAE 侧基线 0.966 只差 0.002，残余在解码数值路径（同一份 bf16 VAE 权重，ComfyUI 的 conv/归一
实现与 diffusers `AutoencoderKLQwenImage21` 类不同）；参考出图亮度 0.2936±0.1617、我方 0.3041±0.1654，
R−B 偏差 0.0934 vs 0.0940 —— 早期"均匀色 + 高频噪 / 灰白高饱和"的平图症状已消失。

### 5.11 参考 A（864×1280 / 4320 token）逐位对账与归因

参考 A：864×1280（latent `(1, 64, 80, 54)` = 80×54 = 4320 token）、prompt `中国美女`、
seed 3661503154834421156，同模型同采样口径（euler+simple 25 步、cfg 1.0、shift 0.69）。
探针 `reports/images/_cmp_refA.py`（argv 接我方 traj 与参考 pt，`final` 在 VAE raw 空间比）与
`scripts/m5_a3_e2e.py --dump-traj`（逐步落 x/pred）保留，可复跑。人眼核对图在
`reports/samples/`（`ours_*` 与 `ref_comfy_*` 成对摆放）。

| 环节              | 对账口径                                    | 结果                                                       |
|------------------|--------------------------------------------|-----------------------------------------------------------|
| 全链出图（int8）   | e2e 出图 vs 参考 PNG                        | SSIM **0.85483** / PSNR 18.93dB（亮度 0.667 vs 0.661）      |
| 灌入 ComfyUI 噪声  | `--init-latents=reports/_refA_noise.pt`     | `lat_rms` 与随机噪声跑逐位同（1.161544），SSIM 不变          |
| 分段注意力         | B（2304 token）用 `--seg` 出图              | SSIM **0.96405**，与 flex 逐位同（`lat_rms` 1.089439）      |
| bf16 ↔ bf16      | 我方 bf16 轨迹 vs 参考 bf16 轨迹            | step1 v cos **0.999961** → step25 0.97725，final cos 0.98756 |
| int8 ↔ int8      | 同上 int8 对照                             | step1 v cos **0.999920** → step25 0.95312，final cos 0.96294 |

归因：step 1 的 v 只有 ~4e-5 相对差，经 25 步**指数放大**到 1e-2 级；B（2304 token）全程
≥0.9991，放大系数随序列长度增长。初始噪声、int8 量化、`--seg`、VAE 解码四条逐一排除
（bf16↔bf16 同样放大，灌入参考噪声后逐位同）。参考 A 出图亮度 0.667±0.282、参考
0.661±0.288，R−B 0.0559 vs 0.0479 —— 构图与语义都在，逐像素对不上的是长流放大后的细节。

未结项（修前）：>2304 token 长流下逐步发散的具体来源。§5.12 定位到主因是 timestep 舍入次序，
修后 bf16 达标；残余的 int8 长流发散属 M5b 分段注意力/量化累加项。

精度无关性：`bf16` 权重对 `bf16` 参考（`reports/_comfy_latents_refB_bf16.pt`）得逐步 v cos ≥0.9993、
最终 latent cos **0.999913**，与 int8 对 int8 的 0.999915 同量级 ⇒ 残余 ~1e-3 不是 int8 量化噪声，
是两侧 transformer 实现差（flex/eager attention 路径与 bf16 舍入顺序）。

本轮定位链（每一步都是数值对账，不是猜）：
`img_in`/`txt_in` cos 1.000000 → `temb`/`modulation` 逐位同（timestep 传 `sigma`，`time_factor=1000`
内部乘回）→ `q/k/v/attn` cos 0.99998 → **`mlp` cos 0.7998**（`img_mlp.gate_up` 两半顺序反了：
`GATE_UP_TARGETS` 前=gate_layer、后=proj，实测 0.7998→0.99982）→ 修后 `block_out` 0.8421→0.99982，
轨迹逐步 x cos 修前末步只剩 0.386，修后全程 ≥0.99992。
清理与保留清单（结论后，删 74 个文件 / 257MB）：全部 `_probe_*`（`traj_cmp`、`traj_layers`、
`block0`、`cond`、`uncond`、`shift`、`pipe`、`text`、`spectra`、`te_cmp`、`dit_cmp`、`layer_cmp`、
`bf16`）、`_cmp_refB.py`、`_comfy_block0*`（135MB）、`_comfy_dit_layers*`（120MB）、`_comfy_dit_ref*`、
`_comfy_te_ref*`、`_e2e_refB*.log`、`_a3_refA*`、`_size_probe.png`，以及 MLP 两半顺序修复前
（11-22 23:55 → 11-23 11:47）的 e2e 出图与 latent 快照。保留：上面两个参考 latent 与生成器
`reports/images/_comfy_e2e_refB.py`、`_prompt_refA/B.txt`、`_meta_refAB.txt`、修复后的
`M5_a3_e2e_int8_1024x576.png` + `_latents.pt`、VAE 基线图 `_decode_comfy_latents_our_vae.png`、
全部 `.json` 指标记录。


### 5.12 参照 A（diffusers pipeline 直跑）腿与 timestep 口径修正

计划 §3 的参照 A = **diffusers 直跑同一套权重**（不是 ComfyUI）。`scripts/m5_a3_refA.py` 把 neolab 装载的
transformer / TE / VAE 塞进安装版 `QwenImage21Pipeline`，显式传 26 点阶梯与参考噪声，`use_kv_cache=False`
（范本自述 kv 缓存让首块差 1 ULP 并被 32 层与每步放大，逐位比必须先固定这条），逐步抓 transformer 的
`noise_pred`。**不从 bf16 潜变量差值反解 v**：`x1-x0` 是近等数相消，舍入噪声被 sigma 步长放大，读数会假到
1e-3（第一版探针就是这么读出 512px 的 v cos 0.9990）。

修掉的口径差：我方 e2e 传 `bf16(t/1000)`，范本（`pipeline: timestep.to(dtype)/1000`）与 ComfyUI
（`qwen_image21/model.py:440` 的 `((timesteps*1000).to(dtype)/1000)`）都传 `bf16(t)/1000`。两者是 sinusoid
自变量差 1 ULP（`1000*bf16(σ)` vs `bf16(1000σ)`，634 这类值落在 4 的量化格点上），被 25 步放大。

| 腿（同 seed 同阶梯）                  | 步1 v cos | 步25 x / v cos    | 最终 VAE raw cos     | 出图 vs 参考            |
|--------------------------------------|-----------|-------------------|----------------------|------------------------|
| pipeline bf16 ↔ e2e bf16 512（28 步）  | 1.000000  | 1.000000          | 1.000000（逐位同）    | SSIM 1.0 identical      |
| pipeline bf16 ↔ e2e bf16 4320 token    | 1.000000  | 1.000000          | 1.000000（逐位同）    | SSIM 1.0 identical      |
| e2e bf16 ↔ ComfyUI bf16 A（4320）      | 0.999961  | 0.999142 / 0.996419 | 0.999076（修前 0.987556） | pipeline 图 0.84041/18.14dB |
| e2e int8 ↔ ComfyUI int8 A（4320）      | 0.999920  | 0.956875 / 0.943890 | 0.955070            | 0.84331 / 18.39dB       |
| e2e int8 ↔ ComfyUI int8 B（2304）      | 0.999892  | 0.999633 / 0.997449 | 0.999616            | 0.96766 / 30.97dB（修前 0.96405/30.30） |
| pipeline bf16 ↔ ComfyUI bf16 B（2304） | 0.999941  | 0.999875 / 0.998935 | 0.999866            | 0.96567 / 30.70dB       |

结论（a3 的硬判据到这条腿才算完）：

1. **循环逐位性达成**：e2e 与安装版 pipeline 在 512 与 864×1280 全步 x/v cos 1.000000，出图 `identical=true`
   （`use_kv_cache=False` + `--seg`）。我方采样循环 = 范本循环，无残留口径差。
2. §5.11 的"长流放大"主因是 **timestep 舍入次序**，不是注意力。修后 bf16 在 4320 token 达标：
   逐步 x cos ≥0.999、首步速度余弦 0.999961、最终潜变量 0.999076。
3. **未结（M5b）**：同一条循环、同一份权重族下 bf16 与 int8 分化——int8 在 4320 token 步 25 只剩
   v cos 0.94389、最终 0.95507，在 2304 token 达标（0.999616）。指向 int8 GEMM/注意力累加与 ComfyUI
   int8 kernel 的差，属分段注意力 + 量化累加项。

复跑命令（`reports/images/_cmp_refA.py` 第二参数给 traj.pt 即同布局逐位比，给参考 pt 即 v=(x-x0)/sigma 比；
B 腿要带 `--grid=1024x576` 换 latent 格 36×64）：

```powershell
cd D:\Work\projects\neo-engine-lab
$py = 'C:\Users\tony\.unsloth\studio\unsloth_studio\Scripts\python.exe'
# 参照 A 腿（pipeline 直跑，逐位对账用）
& $py scripts/m5_a3_refA.py bf16 --seg --shift=0.69 --size=864x1280 --steps=25 `
  --seed=3661503154834421156 --init-latents=reports/_refA_noise.pt --prompt-file=reports/images/_prompt_refA.txt
& $py reports/images/_cmp_refA.py reports/M5_a3_refA_bf16_864x1280_shift_traj.pt reports/M5_a3_e2e_bf16_864x1280_traj.pt
& $py reports/images/_cmp_refA.py reports/M5_a3_refA_bf16_864x1280_shift_traj.pt reports/_comfy_latents_refA_bf16.pt
# e2e 腿（同参数，int8 / bf16）
& $py scripts/m5_a3_e2e.py bf16 --seg --no-gate --shift=0.69 --size=864x1280 --steps=25 `
  --seed=3661503154834421156 --init-latents=reports/_refA_noise.pt --prompt-file=reports/images/_prompt_refA.txt --dump-traj
```

## 6. 回归

- `python -m pytest tests -q`：**51 passed**。
- 临时探针 `_probe_a3_decode.py` / `_probe_te_norm.py` 已按结论清理。
- `python scripts/m5_a2b.py vae dit te --no-gate` + `python scripts/m5_a2b.py ditstream --no-gate`
  已复跑并合并入 `M5_a2b.json`：**OVERALL PASS（vae / dit / ditstream / te 四段全绿）**，
  TE 按修复后口径记录（8B hidden rms 13.106、4B fp8 8.809）；
  DiT 块级流式 GPU 峰值 **638MiB**（常驻 7091MiB 的 1/11.1）、与常驻输出逐位一致。
  流式必须独立进程跑：Windows WDDM 下常驻显存同样占主机内存，同进程"常驻 + 块留 CPU"双份必超。

## 7. 遗留

1. fp8 4B TE 属 Qwen-Image 1.0 口径（2560 维），与 Q21 DiT（4096 维）不同链路，Q21 侧无 fp8 12B。
2. **int8 长流累加**：4320 token 下 int8 步 25 只剩 v cos 0.94389（bf16 同腿 0.996419），2304 token 达标。
   逐层定位 int8 GEMM/注意力累加与 ComfyUI int8 kernel 的差，属 M5b 核心。
3. 长前缀分段注意力下的耗时/显存/数值一致性（当前 `--seg` 分段数随前缀段数增长）。

已完成（原遗留项）：CFG 负向批（§2.5）；bf16 vs int8 同 seed 出图量化（§2.5，SSIM 0.948 / PSNR 28.7dB）；
DiT 块级流式（`m5_a2b.py ditstream`，GPU 峰值 638MiB，逐位一致）；
与 ComfyUI 出图的逐图对账（§5.10，最终 latent cos 0.999915、整图 SSIM 0.96405）；
**参照 A（diffusers pipeline 直跑）腿与 timestep 口径修正**（§5.12，e2e 与 pipeline 全步逐位同、出图
identical，bf16 长流 4320 token 达标 0.999076）。
