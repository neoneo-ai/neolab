# M3 结论（进行中）

目标：峰值 ≤20GB（已达标）、速度、与 ComfyUI 的逐帧 SSIM 对齐。

## 阶段 A：int8-GEMM 流式（已完成）

- 权重留在量化域（`TensorWiseINT8Layout` QuantizedTensor），`F.linear` 直接派发到
  `torch.ops.comfy_kitchen.int8_linear`（triton 后端，convrot 组内旋转在核内完成）。
- 装配：`load_transformer(..., int8=True)`；350 个 QT，**30.1 GiB**（bf16 路径 62GB）。
- 逐层数值：与 bf16 反量化路径 cos 0.99994–0.99995，max_rel ~1%（W8A8 激活量化）。
- 性能：加载 **21s**（bf16 124s）、**2.5s/步**（bf16 ~10s/步）、整跑 **48s**（bf16 190s），
  峰值显存 7.0 GiB 不变。

| 指标 | bf16 流式 | int8-GEMM 流式 |
| --- | --- | --- |
| 加载 | 124s | 21s |
| 单步 | ~10s | 2.5s |
| 整跑（8 步 + 解码） | 190s | 48s |
| 权重内存 | 62 GiB | 30.1 GiB |
| 峰值显存 | 7.0 GiB | 7.0 GiB |

## 阶段 B：ComfyUI 逐帧对标（已打通）

**参考口径**（ComfyUI 0.33.1，独立进程经 HTTP API 驱动，引擎侧零 comfy import）：
fl2va int8 检查点、`KSamplerSelect=euler`、`BasicScheduler=simple`、8 步、无 LoRA、
480x256、length 22（17k+5 栅格）、seed 0、同一 prompt。参考耗时 47s。

**对标方法**：临时探针节点导出 ComfyUI 的 AV 嵌套 latent（tests 脚手架），
与引擎的 `video_rows/audio_rows` 在打包行空间逐行对比；用 `LoadLatent→VAEDecode`
反向校验解码器。

**本轮修掉的 4 个 bug（全部是引擎侧）**：

1. **unpatchify 维度顺序**：`pt` 必须紧跟在 `T'` 之后（官方 permute 0,4,1,5,2,6,3,7），
   原先写成 `(T',C,H',pt,...)` → 视频被瓦片化。
2. **Euler 更新符号**：官方约定 `x0 = x + (1−t)·v`、`t = 1−σ`，即 `x_next = x + (σ−σ_next)·v`；
   手写 parity 分支写成了 `+(σ_next−σ)·v` → 速度逐行余弦恰为 **−1.000**。
3. **VAE 注意力 qkv 切分**：DiT 是连续三段 `[q;k;v]`，而 VAE 是 **per-head 交错**
   `view(heads,3,dim_head,in)` → 按三段切会混合 q/k/v，出现马赛克。
4. **VAE SwiGLU 半区顺序与 DiT 相反**：`ff.w1` 需要半区交换；不交换时高频细节全错
   （oracle latent 解码 SSIM 0.502 → **0.923**）。

**量化结果**：

| 项目 | 结果 |
| --- | --- |
| 1 步速度余弦（vs ComfyUI） | video **0.9997** / audio **0.9997**，幅度差 1.9% |
| 8 步 latent 行余弦 | video 0.970（中位 0.995）/ audio 0.999 |
| 8 步终态 std | video 1.1029 vs 1.105 / audio 0.4999 vs 0.500 |
| 同一 latent 解码一致性（我们 vs ComfyUI） | SSIM 0.907 / PSNR 34.5 dB |
| **端到端 SSIM（int8 引擎 vs ComfyUI 参考）** | **0.674** / PSNR 20.9 dB |

- 端到端差距几乎全部来自 latent 漂移：ComfyUI 解码我们的 latent 与参考也是 0.674，
  与我们自己的解码一致 → 解码路径已对齐，剩余是 int8 W8A8 激活量化误差。
- bf16 上限运行与参考服务抢 50GB 级内存（TE 被换出而停滞），留待单独跑；
  参考侧同参 47s，引擎 int8 全流程（含 TE）~182s。

## 阶段 C：LoRA 与步数配方（已完成）

**LoRA 注入**（`src/neolab/lora_h3.py`）：ComfyUI 通用 LoRA 布局 → diffusers 运行时低秩分支
（`y = base(x) + scale·(α/r)·(x @ Aᵀ @ Bᵀ)`，base 可为 int8 GEMM）。处理规则：

- `qkv_proj`：B 行按 q|k|v 三段；A 为 3r 拼接时判块对角并逐段配对
- `mlp.fc1`：B 行与基座同样做 SwiGLU 半区交换
- `*.alpha` 按 `α/r` 生效；整权重覆盖做形状校验（ali 的 PDD 32 头 `[32,32,5376]` 语义不同，安全跳过）
- 装载统计：turbo 312 分支 / pika 312 分支 / ali 362 分支 + 4 跳过，均 0 未映射

**配方对比**（同一 prompt、480x256、22 帧、seed 0；均 int8-GEMM）：

| 配方 | 步数 | 去噪器 | LoRA | 总耗时 | 峰值显存 | 画面 |
| --- | --- | --- | --- | --- | --- | --- |
| base20 | 20 | fl2va | 无 | 224s（冷 TE） | 7.0 GiB | 干净 |
| turbo4 | 4 | fl2va | `minimax_h3_fl2v_turbo_4step` | 179s（冷 TE） | 8.3 GiB | 干净 |
| turbo8 | 8 | fl2va | 同上 | 184s（冷 TE） | 8.3 GiB | 干净，细节略多 |
| **pika8** | 8 | ref2va | `pika_h3_flex_ref2va_v1` | **70s（嵌入缓存）** | 8.3 GiB | **最干净** |

- **prompt 嵌入缓存**（`reports/embeds/<sha1>.pt`）让二次出片省掉 90–160s 的 TE 阶段。
- 默认推荐：日常出片 `--steps 8 --lora pika_h3_flex_ref2va_v1_bf16`（ref2va 检查点）；
  极速预览 `--steps 4 --lora minimax_h3_fl2v_turbo_4step`（fl2va 检查点）。
- ali `pdd_acc_8step` 的 LoRA 部分可用，但其 PDD 多头输出头（`[32,32,5376]`）语义未实现，
  暂不建议作为默认（音视频头会缺蒸馏增益）。


