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

| 用例 | 墙钟 | 步均 | 峰值 | 相对热基线 79.445 s | 备注 |
| --- | --- | --- | --- | --- | --- |
| `base`（冷） | 157.541 s | 5.364 s | 9661 MiB | — | 冷腿：含 TE+DiT 装载，不做分母 |
| `attn-flexfused` | 68.060 s | 4.790 s | 9661 MiB | **1.17×** | 融合核 |
| `attn-sage` | 64.383 s | 4.599 s | 9661 MiB | **1.23×** | 量化注意力 |
| `attn-sol` | 63.115 s | 4.240 s | 9661 MiB | **1.26×** | 本轮最快的一档 |
| `tea` | 53.822 s | 3.152 s | 9666 MiB | **1.48×** | **性价比最高**：步均砍到 3.15 s，峰值不动 |
| `quant-w6a8` | 60.099 s | 4.265 s | 9738 MiB | **1.32×** | 需点名 w6a8 的 DiT 件 |
| `quant-w4a8` | 56.091 s | 4.283 s | 10266 MiB | **1.42×** | 需点名 w4a8 的 DiT 件；峰值略升 |
| `quant-bf16` | — | — | — | — | `quant_file_mismatch`：本机没有 fl2va 的 bf16 DiT 件 |
| `turbo4` | 53.472 s | 5.852 s | 9661 MiB | **1.49×** | 砍步数**不抬峰值**，比蒸馏干净 |
| `turbo8` | 77.333 s | 6.172 s | 9661 MiB | **1.03×** | 8 步档 turbo LoRA 收益很小 |
| `res-off` | 73.875 s | 5.839 s | 9661 MiB | **1.08×** | 腿间散权重 |
| `res-cpu` | 72.468 s | 5.751 s | 9661 MiB | **1.10×** | 权重留 CPU |
| `piflow-4` | 83.380 s | 12.200 s | 10997 MiB | 0.95× | 换调度器要重载，墙钟被装载吃掉 |
| `piflow-2` | 175.470 s | 70.355 s | 10997 MiB | 0.45× | 同上，且本轮排序使然；需同会话受控重跑 |
| `dwd-4` | 211.702 s | 45.123 s | 11038 MiB | 0.38× | DWD 像素精修加活，峰值最高 |
| `dwd-2` | 165.520 s | 64.967 s | 11038 MiB | 0.48× | 同上 |
| `twopass` | — | — | — | — | 864×480 不满足 `%64==0`；改 896×512 后 `te_required`（upscaler 件没点名） |

**读法与结论**：

- **注意力后端是零成本加速**：sol / sage / flex_fused 峰值与基线同为 9661 MiB，墙钟省 17–26%。
  **取 sol**。机制见 [`attn-backends.md`](attn-backends.md)。
- **TeaCache 是性价比最高的一档**：步均从 5.36 s（冷）/ 4.9 s（热基线）压到 **3.15 s**，
  峰值几乎不动（9666 MiB）。代价是步间一致性让一点。
- **砍步数不如 TeaCache**：turbo4 与 tea 墙钟相近（53.5 vs 53.8 s），但 turbo4 要换 LoRA、
  tea 不动权重；蒸馏 adapter（piflow / dwd）峰值升到 11.0 GiB **贴近 12 GB 上限**，
  且换调度器触发重载，墙钟反而被装载吃掉。**要墙钟选 tea / turbo4，别用蒸馏追墙钟。**
- **量化要点名件**：`--quant w6a8` / `w4a8` 光给 flag 不够——DiT 头的静态档不匹配就
  `quant_file_mismatch`。用例已把 `--dit` 指到对应件（w6a8 用 fl2va w6a8、w4a8 用 ref2va v1.3 w4a8）。
  **bf16 本机没有 fl2va 件**，跑不了；它是精度对照档不是加速档。
- **驻留档单腿看不出差别**（off 73.9 vs cpu 72.5 s）：驻留的价值在**跨腿**会话复用，
  单腿比不出。口径见 [`vram-window.md`](vram-window.md) 与 [`session-reuse.md`](session-reuse.md)。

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

## 选择指南（12 GB 卡）

1. **要最快且不动峰值** → `sol` 注意力 + `tea` 步间缓存（两项叠加，峰值都不变）。
2. **要砍步数** → turbo LoRA 4 步（峰值不动）；**不要**用蒸馏 adapter 追墙钟（峰值 11.0 GiB 贴顶）。
3. **要精度对照** → bf16（本机缺 fl2va 件，跑不了；它是「不省显存换精度」的反例档）。
4. **要多发连跑** → 批量 + 驻留档 `off`；会话保温后批量才划算。
5. **12 GB 是硬约束**：864×480×56f 的腿峰值 9.6–11.0 GiB 已经吃满；再抬几何或抬批量并发就会 OOM。

## 复现与补账

- 用例矩阵：[`scripts/perf/accel_cases.py`](../scripts/perf/accel_cases.py)（`--dry` 看命令、`--only` 跑子集）。
- 单腿基准：[`scripts/perf/h3_video_bench.py`](../scripts/perf/h3_video_bench.py)。
- 批量腿：[`scripts/perf/vp_batch_leg.py`](../scripts/perf/vp_batch_leg.py)。
- 汇总：[`scripts/perf/vp_summarize.py`](../scripts/perf/vp_summarize.py)。
- 既有完整账（含驻留 / Plato / 极限腿）：[`reports/perf/video-perf-report.md`](../reports/perf/video-perf-report.md)。

**待补**：
- 蒸馏（piflow / dwd）的**同会话受控重跑**——本轮它们换了调度器触发重载，墙钟被装载吃掉，
  与热基线不可直接比；要在同一会话里先跑基线再跑蒸馏才读得出净收益。
- `sol` + `tea` **叠加**腿（两项都不动峰值，叠加是首选组合，但没实测过）。
- `twopass` 点名 upscaler / TE 件后重跑（本轮 `te_required`）。
- bf16 需要一个 fl2va 的 bf16 DiT 件（本机没有）。
- 图像家族（krea2 / qwen21 / z_image）的同构用例矩阵。