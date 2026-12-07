# int8 直挂 fp 分支丢 SwiGLU 行交换 —— 出片与提示词无关的回归定位与修复（2026-12-07）

## 症状

- H3 int8 档出片与提示词无关：A/B（同几何 480x256x22 / 同 seed 0 / 20 步，只换 prompt）
  `video_rows` cos=**0.962** / rel_l2=0.274（`reports/perf/ab/AB_ab.json`）；
  bf16 档同口径 cos=**0.128** / rel_l2=1.395（`AB_ab_bf16.json`，敏感 = 正常）。
- 同 prompt 跨档近正交：cos(int8_a, bf16_a)=0.1016（由 `AB_a_minimax_h3_latents.pt` 与
  `AB_a_bf16_minimax_h3_latents.pt` 跨文件算出，矩阵存会话档）。
- latent 无塌陷（norm/std 满幅），排除「零权重死层」。

## 定位链（排除法 → 二分 → 静态对账）

1. **GEMM 层排除**：`scripts/perf/h3_quant_sweep.py` 对全文件 250 条 int8 张量按引擎真实
   挂载形态（qkv 三分 / fc1 行交换）native vs eager 反量化 matmul：worst rel_l2=**0.0095**、
   阈值 0.05 下 flagged=0（`reports/perf/quant_sweep.json`）。
   `h3_quant_group_probe.py`：group=64 adaln 0.0078 / group=256 qkv 0.0095
   （`quant_group_probe.json`）—— 组宽与核选择无问题。
2. **块级二分**：`scripts/perf/h3_block_bisect.py`（本轮新增）同 prompt/seed/几何两档各跑一发，
   逐块记录前向输入/输出指纹（norm/mean/std/absmax + 8192 点跨步采样，前 3 步）。
   修复前：block 50（token_refiner）**rel_in=0.0 / rel_out=1.22** —— 全图唯一
   「输入位级一致但输出发散」的点；block 0 rel_in=0.19 是其输出混入 packed 序列后的稀释；
   其余 50 块 rel_in≈前块 rel_out = 纯传播。`first_divergence` 判据 = rel_out>0.10 且 rel_in<0.05。
3. **文件事实**：`minimax_h3_fl2va_int8_convrot.safetensors` 里 token_refiner 17 键全 BF16、
   无 sidecar（全文件 250 条 int8 全在 blocks.*）；其中 `token_refiner.blocks.{0,1}.mlp.fc1.weight`
   是 fused [28672,5376]。
4. **静态对账**：bf16 腿（`iter_weights` 路径）对 `.mlp.fc1.weight` 应用 `swiglu_fused`；
   int8 量化腿（QT 行交换 index_select）同一置换；**唯独 `_inject_quant` 的 fp 早分支裸
   `set_param(entry[2])`** —— ComfyUI fc1=[gate;up] 未换成 diffusers SwiGLU.proj=[main;gate]，
   token_refiner 文本流被搅乱 → 条件失效 → 出片与提示词无关。

## 回归窗口（源仓库 neo-engine-lab 考古）

| 提交 | 日期 | 状态 |
|---|---|---|
| `d016153`（m3a int8-GEMM streaming） | 11-22 | 统一路径，fp/int8 的 fc1 都走行交换 ✓ |
| M7 基线件（`reports/M7_*.json`，int8） | 11-24 | 提示词贴合（早于重构） |
| `1f390bb`（码制面补齐，引入 `_inject_quant` + fp 早分支） | 11-28 | **fp fc1 交换丢失**；且 fp qkv 3 目标直接 KeyError（int8 装载崩） |
| `3a98d15`（fp 分支补 qkv 三分） | 12-05 | qkv 修了、fc1 仍裸 → **静默错值窗口开始** |

## 修复与验证

- 修复：`src/neolab/parts/h3/dit.py::_inject_quant` fp 分支对 `.mlp.fc1.weight` 应用
  `swiglu_fused`（与 bf16 腿、QT 腿同一置换）。int4/nvfp4 直挂档同受益（同一 fp 分支）。
- 回归测试：`tests/test_model_minimaxh3_units.py::test_fp_entries_get_row_permutations`
  （合成 safetensors 钉住 fc1 半行交换 + qkv 连续三分，1.5s）。
- pytest fast lane：**772 passed, 1 skipped, exit 0**（309.8s）。
- 修复后 bisect（同口径重跑）：token_refiner rel_in=0.0 / **rel_out=0.0** / norm_ratio=1.0
  （位级一致）；`first_divergence=null`；step0 峰值 rel_out=0.108（block 42），block 0
  rel_out=0.0116 ≈ sweep 的 GEMM 噪声地板 0.0095，逐块累积-回落是教科书式量化噪声曲线
  （`reports/perf/block_bisect.json`，修复前数据见会话存档）。
- 修复后 A/B（22 帧 / 20 步 / seed 0，`AB_ab_int8.json`）：int8 video_rows cos=**0.143** /
  rel_l2=1.383，与 bf16 档（0.128 / 1.395）同档 → **提示词敏感性恢复**；
  audio_rows cos=0.920（bf16 档 0.931，两档一致，音频本来就不吃 prompt 差异）。
  mean_step：a=3.79s / b=3.45s（480x256x22，TE embeds 缓存命中）。

## 证据清单

| 文件 | 内容 |
|---|---|
| `reports/perf/block_bisect.json` | 修复后逐块指纹对比（first_divergence=null） |
| ~~`reports/perf/block_bisect_fingerprints.pt`~~ | 两档 52 块 × 3 步指纹张量（20.7MB 原始件已随会话临时产物清理，结论账在 `block_bisect.json`） |
| `reports/perf/quant_sweep.json` / `quant_group_probe.json` | GEMM 层排除证据 |
| `reports/perf/ab/AB_ab.json` | 修复前 int8 A/B（cos 0.962 = 病征） |
| `reports/perf/ab/AB_ab_int8.json` | 修复后 int8 A/B（cos 0.143 = 痊愈） |
| `reports/perf/ab/AB_ab_bf16.json` | bf16 档参照（cos 0.128） |
| `reports/perf/Bisect_{int8,bf16}_*.mp4` | 两档 bisect 实跑产物 |
| 探针脚本 | `scripts/perf/h3_block_bisect.py`（新增）、`h3_quant_sweep.py`、`h3_quant_group_probe.py` |