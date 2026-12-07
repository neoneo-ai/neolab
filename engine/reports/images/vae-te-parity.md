# M5a-a2b：生图组件装载验证（VAE / DiT / TE）

脚本 `scripts/m5_a2b.py`（`python scripts/m5_a2b.py [vae] [dit] [ditstream] [te] [--no-gate]`；
`--no-gate` 为功能验证模式：忽略显存/软内存门槛走显存超分，耗时/峰值不作性能判据，
段级 OOM 记为该段失败并继续；DiT 块级流式的 ≥9GiB 主机内存硬门槛不可绕过，且必须与 `dit`
分进程跑（Windows WDDM 下常驻显存同样占主机内存，同进程双份必超）；分段跑完各段时结果
自动并入同一份 `M5_a2b.json`），
数据 `reports/M5_a2b.json`，产物 `reports/M5_a2b_vae_q1.png`、`M5_a2b_vae_q21.png`、
`M5_a2b_latent_*.pt`、`M5_a2b_dit_smoke.pt`、`M5_a2b_te8b_hidden.pt`、`M5_a2b_te4b_hidden.pt`。
运行环境：RTX 5090 D v2 24GiB，torch 2.10.0+cu130，diffusers 0.42.1，transformers 5.5.4。
装载实现：`neolab/load_vae_image.py`、`neolab/load_dit_image.py`、`neolab/load_te_image.py`；
指标：`neolab/image_metrics.py`（纯 torch SSIM/PSNR）。

结论：**OVERALL PASS**（vae / dit / ditstream / te 四段全绿；`section_pass` 见 `M5_a2b.json`）。

## 1. VAE 两套（1024x1024 encode->decode 往返）

| 变体 | 模板 | 填满 | 5D->4D | latent 形状 | SSIM | PSNR(dB) | 往返耗时 | 峰值显存 |
|---|---|---|---|---|---|---|---|---|
| q1  | AutoencoderKLQwenImage  | 194/194  | 0  | (1,16,1,128,128) | **0.99214** | 45.75 | 1.77s | 4.70GB |
| q21 | AutoencoderKLQwenImage21 | 238/238 | 76 | (1,64,1,64,64)   | **0.99533** | 47.77 | 1.09s | 7.75GB |

- 判据：missing/unexpected 双零 + latent 形状 == `latent_shape()` 口径 + SSIM ≥ 0.98 + PSNR > 0
  + norm/denorm 互逆相对误差 < 1e-2（实测 6.8e-3 / 5.1e-3；bf16 下逐位相等不可能，故用相对判据）。
- 图内容 = `reports/_turbo8.png` 中心裁方 LANCZOS 放大到 1024（本机无 ComfyUI 出图基准，
  本判据是**自洽/可用性**判据；与 ComfyUI 的语义对齐留给出图阶段对比参考输出）。
- q21 的 76 个 5D 键（时序维=1 的视频版打包）由 `keymap_image.fit_shape` 归一到 2D 卷积模板。

## 2. Q21 DiT（int8_convrot 直挂常驻）

- 键覆盖：265 权重键 -> **297 目标参数**（`img_mlp.gate_up` 一拆二 ×32 块），missing/unexpected 双零。
- 量化域直挂：**224 个 QuantizedTensor + 73 个 plain 参数**；常驻 **7.251GB ≈ 文件 7.257GB**
  （比值 0.9992，即权重全程留在 int8 域，无 bf16 展开）。
- 单步前向（smoke 网格 32x32 latent = 512px 口径，文本 64 token，t=0.75）：
  joint 输出 `(1,1088,64)`，目标切片 `noise_pred[:, -1024:]` = `(1,1024,64)`，
  rms 1.187 / nan 0 / inf 0；2.62s，峰值显存 7.43GB。
- 口径自洽：`pack_latents`/`unpack_latents` 恒等；`img_mask` = 文本段全 False + 目标段每 4 token 一槽。
- 块级流式（`ditstream` 段，独立进程）：**PASS** — 块权重常驻主机内存 6.75GiB，逐块上卡/归还，
  GPU 峰值 **638MiB**（常驻 7091MiB 的 1/11.1），单前向 2.52s（常驻 3.50s，同环境共享 GPU 口径），
  与常驻段输出 **逐位一致**（`maxdiff = 0.0`，基准 `M5_a2b_dit_resident_out.pt`，32 块全流式）。
  要点：`model.to(device)` 只搬 Parameter/buffer（小块），QuantizedTensor 留主机内存由 hook 逐块搬运。
- 注意：1024px 全网格（4096 目标 token）在 diffusers 的 flex attention 下会张开 ~40GB 注意力矩阵
  （实跑 34s / 峰值统计 39GB，靠 sysmem 兜底），出图阶段需换 flash/分段注意力实现。
## 2.5 DiT 数值对照（M5a-a2c：`scripts/m5_dit_parity.py` → `reports/M5_a2c_dit_parity.json`）

`img_mlp.gate_up` 半区顺序（本机无非融合金标准：扫 993 个 safetensors header，0 个含独立
`img_mlp.gate_proj/up_proj` 键）采用 diffusers 0.42.1 的官方融合约定
（`QwenImage21AttnResSwiGLUMLP.to_fused() = cat([proj.weight, gate_layer.weight], dim=0)`，
`_split_fused_weight = fused[:inter] -> proj / fused[inter:] -> gate_layer`），三层验证全部通过：

| 层 | 对照 | 结果 |
|---|---|---|
| T 张量级 | `transformer_blocks.{0,1,16,31}.img_mlp.gate_up`：int8 完整反量化（tensorwise + convrot Hadamard 逆变换，走 `quant_bridge.iter_weights`）vs bf16 变体同键 | max 相对 RMS 差 **0.00885**，余弦最低 **0.999961** |
| F 前向级 | 同输入（seed 噪声 32×32 latent + 64 文本 token + t=0.75）bf16 vs int8 目标预测 | 余弦 **0.967**，相对 RMS 差 0.256；bf16 1.85s/峰值 13.7GiB，int8 2.03s/峰值 7.1GiB |
| N 负对照 | bf16 模型交换 `proj <-> gate_layer` 半区后 vs 正确版 | 余弦 **0.252**（相对 RMS 差 0.97）——顺序敏感，当前顺序显著更优 |

- ~~F 层差距归因：bf16 走 flex 文档掩码注意力，int8 的 qtensor 路忽略 `img_mask`~~
  —— **M5a-a3 复盘证伪**：parity 显式把同一份文档 mask 喂给两个模型，且 int8 qtensor 路只换 GEMM、
  不动 attention。F=0.967 的真实归因 = int8 量化噪声沿 60 层累积（详见 `reports/images/t2i-parity.md` §4）。
- 踩坑：`quant_bridge.iter_entries` 对 int8 键只给 convrot 域内原始码，直接与 bf16 比较会得到
  rel_rms≈1.2e3 的假差；必须走 `iter_weights`/`dequant_group` 的完整反量化。



## 3. Qwen3-VL 条件器

| 文件 | 填满 | 直挂/反量化/plain | lm_head | 常驻/文件 | 结构推导 | 编码 |
|---|---|---|---|---|---|---|
| 8B int8 | 750/750 | 254 / 0 / 496 | 有 | 8.70GiB / 8.71GiB (0.9993) | 36 层·视觉 27·deepstack 3 | hidden (1,15,4096) rms 13.1065 逐位一致 |
| 4B fp8  | 713/714 | 0 / 252 / 461 | 无（显式允许） | 8.99GiB | 36 层·hidden 2560 | hidden (1,15,2560) rms 8.8094 逐位一致 |

- 编码口径 = `QwenImage21Pipeline._get_qwen3_prompt_embeds`：raw 模板串（不经
  `apply_chat_template`）、丢 system 前缀（本机 tokenizer 下 14 token）、取 final RMSNorm 前
  的层输出（transformers 5.x 用 pre-hook 让 `norm` 原样返回）。只走 `model.model`，不算 logits。
- 同 prompt 两次编码 hidden **逐位一致**（bf16/int8 确定性）；8B 编码 1.4-3.3s、峰值 10.1GB。
- **hidden 口径更正（M5a-a3）**：条件取 **norm 前** hidden——transformers 5.x 的
  `hidden_states[-1]` 已过 final RMSNorm，pre-hook `inputs[0]` 实为 no-op（rms 3.236）；
  改为 post-hook 返回 `args[0]`（与 diffusers 管线一致）后 8B rms **13.1065**、4B fp8 **8.8094**，
  上表即修复后复跑值（`python scripts/m5_a2b.py vae dit te --no-gate` → PASS，vae/dit/te 全绿）。
- fp8 家族识别口径：`.comfy_quant` 的 format（本检查写作 `float8_e4m3fn`）+ 基键 dtype `F8_E4M3`
  ——与 `quant_bridge.dequant_group` 同判据（首版按 dtype 计数会漏，已修）。

## 4. 回归

- `python -m pytest tests -q`：**51 passed**（新增 `tests/test_image_metrics.py` 6 项、
  `tests/test_load_image_units.py` 8 项）。
- `python scripts/m5_shapes.py`：**ALL PASS**（TE 推导实现已并入 `neolab/load_te_image.py`，
  校验与装载同源，脚本改为 import）。
- 顺带修掉两处实现 bug：`image_metrics.ssim` 结构项缺因子 2（`ssim(x,x)` 曾为 0.74）；
  高斯窗 `expand` 维度错。

## 5. 未确认项（留给 a3）

1. ~~`img_mlp.gate_up` 拆分的半区顺序~~ —— **已确认**（见 2.5：张量级 0.00885 / 负对照 0.252）。
2. ~~**qtensor 注意力尊重文档掩码**~~ —— **证伪并关闭**（M5a-a3）：mask 口径全线一致，
   int8 路不动 attention；F=0.967 归因为量化噪声沿 60 层累积（`reports/images/t2i-parity.md` §4）。
3. ~~DiT 块级流式的显存收益曲线~~ —— **已跑通**（见 2：`ditstream` 段 GPU 峰值 638MiB，
   常驻 7091MiB 的 1/11.1，逐位一致）。硬门槛是 ≥9GiB 空闲主机内存（块权重常驻），与 GPU 占用无关。
4. ~~1024px 全网格前向的注意力实现选择~~ —— **已解决**（a3 `--seg` 分段 SDPA，1024px 6.5s/步、7.5GiB）。
5. 与 ComfyUI 出图的语义对齐（需参考输出）。
