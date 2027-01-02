> **中文**（本文，主档）· **English**: [acceleration.en.md](acceleration.en.md)

# 加速面：测试用例与实测总结

> 二级文档：本文按**加速方式**组织——每种加速方式给三样东西：**它是什么**、**本机怎么跑它**
> （可复制的测试用例）、**本机实测账与取舍结论**。
> 契约看 [`engine_api.md`](engine_api.md)，注意力机制细节看 [`attn-backends.md`](attn-backends.md)，
> 蒸馏与 VDN 看 [`distill.md`](distill.md)，显存窗口看 [`vram-window.md`](vram-window.md)。

## 口径

- **机器**：RTX 4070 Ti **12 GB** / 64 GB RAM / Windows。
- **参考几何**：`864×480×56f`、**8 步**、seed 0、带音轨、int8 + flex + simple。
  选这个几何是因为既有实测账（[`reports/perf/video-perf-report.md`](../reports/perf/video-perf-report.md)）
  全在它上面——新跑的一腿与已发表的数**直接可比**。
- **基线**：`vp_p4_flex` = **79.445 s** 墙钟 / **4.915 s** 步均 / **9661 MiB** 峰值。
  下表每一行都与这条基线比，倍数是相对它的。
- 显存读数只认 `torch.cuda.mem_get_info`；`nvidia-smi` 在 Windows 虚高，只作附注。

## 在本机上跑

```powershell
# 看全部测试用例（不烧显存，只打印命令）
.venv\Scripts\python engine\scripts\perf\accel_cases.py --dry

# 只跑关心的几种（逗号分隔用例 id）
.venv\Scripts\python engine\scripts\perf\accel_cases.py --only base,attn-sol,tea,quant-w4a8

# 全跑（GPU；每腿约 1 分钟，整表约 25 分钟）
.venv\Scripts\python engine\scripts\perf\accel_cases.py

# 把新腿折进一张表
.venv\Scripts\python engine\scripts\perf\vp_summarize.py
```

用例 id 与对应加速方式：

| id | 加速方式 |
| --- | --- |
| `base` | 基线（int8 + flex + simple，8 步） |
| `attn-flexfused` / `attn-sage` / `attn-sol` | 注意力后端 flex_fused / sage / sol |
| `tea` | 步间缓存 TeaCache |
| `quant-w6a8` / `quant-w4a8` / `quant-bf16` | 量化档 w6a8 / w4a8 / bf16 |
| `piflow-4` / `piflow-2` | 蒸馏 pi-H3，pi_flow 4 / 2 步 |
| `dwd-4` / `dwd-2` | DWD 像素精修档，pi_flow 4 / 2 步 |
| `turbo4` / `turbo8` | Comfy-Org fl2v turbo LoRA，4 / 8 步 |
| `twopass` | 两遍上采样 |
| `res-off` / `res-cpu` | 驻留档 off / cpu |
| `batch2` | 批量 n=2（共享会话装载） |

## 实测总结

**一轮全矩阵实跑**（2027-01-02，`accel_cases.py` 全用例，864×480×56f · 8 步 · seed 0）。
**冷 / 热要分清**：矩阵按用例顺序跑，第一腿（`base`）是**冷腿**——含 TE 与 DiT 装载；
其后各腿在同会话里跑，是**热腿**。所以 `base` 的墙钟**不与热腿直接比**。
热腿之间的相对倍数，用既有账里的同几何热基线 `vp_p4_flex` = **79.445 s** 做分母
（[`reports/perf/video-perf-report.md`](../reports/perf/video-perf-report.md)）。

| 用例 | 墙钟 | 步均 | 峰值 | 相对热基线 79.445 s | **损失**（SSIM / PSNR，对基线） | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| `base`（冷） | 157.541 s | 5.364 s | 9661 MiB | — | —（参照） | 冷腿：含 TE+DiT 装载，不做分母 |
| `attn-flexfused` | 68.060 s | 4.790 s | 9661 MiB | **1.17×** | **0.216 / 11.16 dB** | 融合核；损失反而最大（见下） |
| `attn-sage` | 64.383 s | 4.599 s | 9661 MiB | **1.23×** | **0.709 / 17.97 dB** | **加速档里损失最小的一档** |
| `attn-sol` | 63.115 s | 4.240 s | 9661 MiB | **1.26×** | 0.450 / 12.47 dB | 本轮最快，但损失不小 |
| `tea` | 53.822 s | 3.152 s | 9666 MiB | **1.48×** | **0.536 / 14.61 dB** | 最快之一，**损失大**——不能光看速度 |
| `quant-w6a8` | 60.099 s | 4.265 s | 9738 MiB | **1.32×** | 0.590 / 14.82 dB | 需点名 w6a8 的 DiT 件 |
| `quant-w4a8` | 56.091 s | 4.283 s | 10266 MiB | **1.42×** | 0.445 / 12.63 dB | 需点名 w4a8 的 DiT 件；峰值略升 |
| `quant-bf16` | — | — | — | — | — | `quant_file_mismatch`：本机没有 fl2va 的 bf16 DiT 件 |
| `turbo4` | 53.472 s | 5.852 s | 9661 MiB | **1.49×** | **0.240 / 10.58 dB** | 砍步数不抬峰值，但轨迹偏移大 |
| `turbo8` | 77.333 s | 6.172 s | 9661 MiB | **1.03×** | 0.349 / 10.99 dB | 8 步档收益很小、损失也不小 |
| `res-off` | 73.875 s | 5.839 s | 9661 MiB | **1.08×** | **∞ / ∞（逐位同）** | **零损失**：只挪权重位置 |
| `res-cpu` | 72.468 s | 5.751 s | 9661 MiB | **1.10×** | **∞ / ∞（逐位同）** | **零损失** |
| `piflow-4` | 83.380 s | 12.200 s | 10997 MiB | 0.95× | 0.365 / 11.27 dB | 换调度器要重载，墙钟被装载吃掉 |
| `piflow-2` | 175.470 s | 70.355 s | 10997 MiB | 0.45× | 0.361 / 11.58 dB | 同上，需同会话受控重跑 |
| `dwd-4` | 211.702 s | 45.123 s | 11038 MiB | 0.38× | 0.379 / 11.35 dB | DWD 像素精修加活，峰值最高 |
| `dwd-2` | 165.520 s | 64.967 s | 11038 MiB | 0.48× | 0.378 / 11.60 dB | 同上 |
| `twopass` | — | — | — | — | — | 864×480 不满足 `%64==0`；改 896×512 后 `te_required` |

**损失怎么量的**：[`scripts/perf/accel_quality.py`](../scripts/perf/accel_quality.py) 把候选腿的 mp4
与基线腿的 mp4 逐帧对齐（同 seed、同 prompt、同几何、56 帧），走引擎自己的纯 torch 指标
（[`neolab.metrics.image`](../src/neolab/metrics/image.py) 的 SSIM / PSNR，口径对齐 scikit-image
默认：SSIM 11×11 高斯窗 sigma 1.5，值域 [0,1]）。长度不符显式报错，不截断。

**读法与结论**（速度与损失要一起看）：

- **TeaCache 不能光看速度**。它是单旋钮里最快的一档（1.48×、步均 3.15 s、峰值不动），
  但**轨迹偏移大**：SSIM 0.536 / PSNR 14.61 dB。它跳算（skip-recompute），省的是真计算，
  偏移也是真的。**要保真就别只冲它。**
- **驻留档是唯一的零损失旋钮**：`res-off` / `res-cpu` 与基线**逐位相同**（PSNR = ∞）。
  它只挪权重位置、不动计算，所以零代价换约 1.1×。**先调它，再谈别的。**
- **sage 是「加速且损失最小」的一档**：1.23× 且 SSIM 0.709 / PSNR 17.97 dB——
  非逐位档里偏移最小。**要加速又要保真，取 sage。**
- **flex_fused 是个反直觉账**：它是「融合核」，本该与 flex 同数学，实测却是**损失最大**的一档
  （SSIM 0.216 / PSNR 11.16 dB）。融合核在这张卡上走了近似路径，不是等价改写——**别当免费加速用**。
- **砍步数（turbo / 蒸馏）偏移都大**：turbo4 SSIM 0.240、piflow/dwd 约 0.36–0.38。
  步数砍得狠，轨迹就偏得狠；蒸馏峰值还升到 11.0 GiB 贴顶、换调度器触发重载。
- **量化要点名件**：`--quant w6a8` / `w4a8` 光给 flag 不够——DiT 头的静态档不匹配就
  `quant_file_mismatch`。用例已把 `--dit` 指到对应件。**bf16 本机没有 fl2va 件**，跑不了。

**测量的边界（重要）**：SSIM / PSNR 对同 seed 基线量的是**轨迹偏移**，不是感知质量分。
扩散采样是混沌的，任何近似都会把轨迹推开，所以这些数读作「近似误差的代理」——
偏移大不等于一定更糊，但偏移大就是**偏离参照更多**。`res-off` / `res-cpu` 逐位相同证明
采样本身是确定的，所以上表的偏移是真实输出差异，不是运行间噪声。要感知质量分得另上 LPIPS
一类指标（本机没有，待补）。

### 显式不可用（不是慢，是拒）

| 用例 / 腿 | 拒因 | 含义 |
| --- | --- | --- |
| `quant-bf16` | `quant_file_mismatch` | 本机没有 fl2va 的 bf16 DiT 件 |
| `twopass` @864×480 | `request_invalid` | two_pass v1 要求宽高都 `%64==0`；864/64=13.5 不满足 |
| `twopass` @896×512 | `te_required` | upscaler / TE 件没点名 |
| `--no-audio` | `capability_unsupported` | 双流家族必出音轨，关不掉 |
| VDN 8 步（未配对） | `vdn_pairing_violation` | VDN 要配对件，缺了就显式拒 |
| Plato key 缺失 | `plato_key_missing` | donor key 没给就不跑 |
| 768×1344 竖构图 | `vram_oom` | 12 GB 卡上竖构图超限 |

### 批量（既有账）

| 方式 | 墙钟 | 峰值 | 结论 |
| --- | --- | --- | --- |
| batch n=2（冷） | 896.325 s | 9661 MiB | 首腿含装载 |
| batch n=2（热） | 126.453 s | 9661 MiB | 会话保温后两发共 126 s |

批量省的是**装载**，不是采样。口径见 [`engine_api.md`](engine_api.md)「批量出片」。

## 选择指南（12 GB 卡）——速度与损失一起选

**先调零损失的，再谈拿偏移换速度的。**

1. **零损失先拿满**：`res-off` / `res-cpu` 与基线逐位相同（PSNR ∞），约 1.1×——这是白给的。
   批量 + 驻留档 `off` 同理（省装载不省采样，输出不变）。
2. **要加速又要保真** → `sage` 注意力：1.23× 且偏移最小（SSIM 0.709 / PSNR 17.97 dB）。
3. **要最快、能接受偏移** → `tea`（1.48×，SSIM 0.536）或 `turbo4`（1.49×，SSIM 0.240）。
   **别只冲墙钟选 tea**——它跳算，偏移是真的。
4. **别把 flex_fused 当免费加速**：实测损失最大（SSIM 0.216），融合核在这张卡上走了近似路径。
5. **别用蒸馏追墙钟**：piflow / dwd 峰值 11.0 GiB 贴顶、换调度器触发重载，偏移也大（~0.37）。
6. **12 GB 是硬约束**：864×480×56f 的腿峰值 9.6–11.0 GiB 已经吃满；再抬几何或抬批量并发就会 OOM。

## 复现与补账

- 用例矩阵：[`scripts/perf/accel_cases.py`](../scripts/perf/accel_cases.py)（`--dry` 看命令、`--only` 跑子集）。
- **损失测量**：[`scripts/perf/accel_quality.py`](../scripts/perf/accel_quality.py)
  （`--pair vp_base:vp_tea` 逐帧 SSIM / PSNR；走引擎自己的纯 torch 指标）。
- 单腿基准：[`scripts/perf/h3_video_bench.py`](../scripts/perf/h3_video_bench.py)。
- 批量腿：[`scripts/perf/vp_batch_leg.py`](../scripts/perf/vp_batch_leg.py)。
- 汇总：[`scripts/perf/vp_summarize.py`](../scripts/perf/vp_summarize.py)。
- 既有完整账（含驻留 / Plato / 极限腿）：[`reports/perf/video-perf-report.md`](../reports/perf/video-perf-report.md)。

**待补**：
- **感知质量分**：本机只有 SSIM / PSNR（轨迹偏移代理），没有 LPIPS 一类感知指标——
  「偏移大」不等于「更糊」，要下结论得补感知指标。
- 蒸馏（piflow / dwd）的**同会话受控重跑**——本轮它们换了调度器触发重载，墙钟被装载吃掉。
- `sol` + `tea` / `sage` + `tea` **叠加**腿的速度与损失（叠加是候选组合，没实测过）。
- `flex_fused` 损失最大的**归因**：是近似核还是数值路径差异，要读核实现才能定论。
- `twopass` 点名 upscaler / TE 件后重跑（本轮 `te_required`）。
- bf16 需要一个 fl2va 的 bf16 DiT 件（本机没有）。
- 图像家族（krea2 / qwen21 / z_image）的同构用例矩阵与损失账。