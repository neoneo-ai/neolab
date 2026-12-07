# M7：Neo-Engine-Lab 视频引擎（双流 t2va + 首尾帧锚点）

引擎核心不认识视频家族：一个视频家族 = `src/neolab/engine/families/<id>.py` 里的一个 `FamilySpec`，
核心只读 `media="video"`、3 个多流钩子（`prepare_streams` / `predict_streams` / `decode_video`）与视频口径
（`video_sampling` / `video_condition_roles` / `video_sampling_roles` / `video_decode_roles`）。
帧网格、sigma 表、锚点几何、解码与容器全在家族侧；核心负责串行队列、分阶段装载、多流采样、
出片判据与产物落盘，不写家族分支。错误一律显式 `EngineError`，没有静默降级：
能力位不足、帧数越格、锚点缺失、出片 nan/平坦/静止/静音都直接失败。

产物件：`src/neolab/engine/video.py`（多流出片核心）、`engine/families/minimaxh3.py`（MiniMaxH3 插件）、
`src/neolab/load_te_visual.py`（Qwen3-VL 视觉塔 presentation）、`engine/sampler.sample_streams`（多流采样核）、
`scripts/m7_video_smoke.py`（G5 冒烟）、`scripts/m7_summary.py`（判定表）、`tests/test_engine_video.py`。

## 1. 口径（逐条对齐官方 modular pipeline / 已验脚本）

| 环节        | 官方 / 已验证口径                                                        | 引擎实现（家族插件）                                      |
|-------------|--------------------------------------------------------------------------|----------------------------------------------------------|
| 帧网格      | `17n+5` 像素帧 <-> `5n+2` latent 帧（n ≥ 1）                              | `LatentSpec.video_grid`；越格/越窗 = `frames_invalid`     |
| sigma 表    | 视频 ComfyUI `simple`（shift=12）；音频由视频表平移到 shift=3             | `simple_sigmas` + `time_shift_sigma`                      |
| 行时间步    | 视频目标 `1-σ`；视频条件行 `max(1-σ, 0.999)`；音频目标 `1-σ_a`；音频条件行 `1.0` | `build_row_timesteps`                                 |
| 多流前向    | 视频 [rows,96] + 音频 [rows,32] 一次联合前向；条件行速度场置零            | `sample_streams` + `predict_streams`                      |
| 锚点几何    | 首帧等比拉伸填满；尾帧等比放大后中心裁剪                                  | `anchor_raw_pixels`                                       |
| 锚点编码    | ImageNet 归一化 -> video VAE -> seed42 posterior 采样 -> fp16 舍入 -> latents 归一化 | `anchor_condition_rows`                          |
| 锚点噪声    | `x_t = 0.999·x0 + 0.001·noise`，条件行逐步冻结                           | 同式 + `vp[:n_cond]=0`                                    |
| 视觉塔      | `<Picture i>: ` + vision block + prompt；`(px-0.5)/0.5` 归一化；vision block 打 `video_tag` | `load_te_visual`（`build_presentation` / `encode_presentation`） |
| 打包布局    | `[text | keyframe conditions | target audio | target video]`；锚点行时间 = 首/尾 latent 帧的 RoPE 时间 | `MiniMaxH3PrepareLayoutStep.build_packed_sequence` |
| 解码        | 切条件行 -> unpatchify -> （latent 上采样）-> 视频 VAE / taeh3           | `decode_video`                                            |
| 音轨        | audio VAE 解码；采样率取 `config.sampling_rate`（32 kHz）                 | `decode_video` + `write_mp4`                              |
| 容器        | pyav x264 + AAC                                                          | `write_mp4`                                               |

`quant` 是装载档：`int8` 走 int8-GEMM 直算，`bf16` 反量化后前向。int8 检查点里
`proj_in` / `audio_proj_in` / `time_embedder` / `proj_out` / `audio_proj_out` 与 `rope.inv_freq`
在参照实现里保持 fp32，`load_h3._pin_fp32` 从检查点**重读原始 fp32 张量**再挂回去
（bf16 降精度会把 streams 从 fp32 拖到 bf16，参照的 streams 全程 fp32）。

## 2. G5 判定表

`python scripts/spike/m7_summary.py` 生成 `reports/h3/validation.md` / `.json`（只认 `M7_g5_*` 前缀，
`M7_te*` / `M7_anchor*` 是调试腿，不进总判定）：

| 报告 | 家族 | 输入 | 输出 | 帧 | 步 | 装载 | 锚点 | s/步 | 条件 s | 峰值 MiB | 判定 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M7_g5_t2va | minimax_h3 | 480x256 | 480x256 | 22 | 8 | int8 | - | 8.35 / 4.64 | 0.08 / 32.16 | 6602 / 8108 | PASS |
| M7_g5_anchor | minimax_h3 | 480x256 | 480x256 | 22 | 8 | int8 | first | 4.52 | 0.08 | 6626 | PASS |
| M7_g5_fl2v | minimax_h3 | 480x256 | 480x256 | 22 | 8 | int8 | fl2v | 6.25 | 0.09 | 6649 | PASS |
| M7_g5_tae_upscale | minimax_h3 | 480x256 | 960x512 | 22 | 8 | int8+tae+up2 | first | 7.78 | 0.12 | 6626 / 9918 | PASS |

判据：首步双前向逐位同（`first_step_bitwise`）、非平坦/非静止/非静音、同 seed 换 prompt 逐帧平均绝对差
> 12、同参数两遍 mp4 字节 + latent 张量逐位同、锚点腿相对无锚点腿的首/尾帧增益 > 10。

## 3. 显存账（`session.snapshot` 逐阶段 reserved，MiB）

| 腿                 | denoiser_load | condition_load | condition | sampling | decode |
|--------------------|---------------|----------------|-----------|----------|--------|
| t2va               | 132           | 5390           | 5390      | 6910     | 6090   |
| first 锚点         | 132           | 5390           | 5390      | 7104     | 6086   |
| fl2v（双视觉块）   | 132           | 5390           | 9002      | 7106     | 6084   |
| TAE + 2x 上采样    | 132           | 5390           | 5390      | 7104     | 9918   |

峰值 allocated 6.6–7.8 GiB；TAE + 2x 解码阶段 9.9 GiB。采样期 reserved 全程平，没有逐步增长
（核心 `no_grad` 兜底）。decode 前卸去噪器，视频/音频 VAE 与 upscaler 才装得下。

## 4. 关键判定

- **帧网格的 n=0 是硬下沿**：5 帧（n=0）在视频 VAE 的 `_decode` 里得到 0 个 chunk，
  `torch.cat` 空列表直接崩（`logs/M7_anchor1.log` 的现场）。网格把 22 帧定为下沿，
  17/21/40/400 之类越格值一律 `frames_invalid`，绝不向下取整。
- **锚点条件行独立复算逐位同**：`tmp/_m7_cond_verify.log` 按官方 `encode_vae_condition` 链
  （fp32 像素 -> VAE -> seed42 采样 -> **先 fp16 舍入再归一化** -> 0.999 噪声 -> patchify）
  对引擎落盘的 120 条条件行做独立复算，`diff max = 0.0`。锚点行的生成顺序（先条件噪声、
  后目标噪声）是请求 generator 复现的一部分。
- **锚点必须走 fl2va 权重**：`ref2va` 的 `condition_proj` 是全参考（M8）的出口，没有训练过锚点行。
  同一 prompt/锚点下，ref2va 锚点增益 **-14.1**（首帧仍是 prompt 主体，`M7_te3`），
  fl2va 增益 **+61.5**（首帧与锚点图平均绝对差 5.1，`M7_g5_anchor`）。引擎按 denoiser 文件名
  （fl2va / ref2va / hybrid）判变体，锚点 + ref2va = `capability_unsupported`，不静默丢锚点。
- **fl2v 双锚点的首帧对内容敏感**：太阳图（`ref_style_a`）作首帧、蓝绿图（`ref_style_b`）作尾帧时，
  尾帧生效（增益 +105）而首帧不复制（增益 -23，仍是 prompt 主体）；交换两端（蓝绿首、太阳尾）
  后两端都生效（G5：首帧增益 **+106.2**、尾帧增益 **+66.9**；目标首帧 vs 首条件行 MAE 0.054，
  末帧 vs 尾条件行 MAE 0.449）。条件行内容逐位相同、行序与位置分配均按官方，说明这是模型对
  抽象首帧的响应差异，不是布局 bug。G5 的 fl2v 腿用蓝绿首 + 太阳尾验收。
- **视觉塔归一化不是 CLIP**：Qwen3-VL image processor 是 `(px-0.5)/0.5`。用 CLIP 的
  0.485/0.229 会把视觉输入尺度放大约 2.2 倍、中心偏移，锚点视觉特征失真（M7_te1/te2 的迭代现场）。
  缓存键里带归一化指纹，常量一改旧 embeds 自动失效。
- **多流采样对条件行透明**：`sample_streams` 只认"N 条流 + N 张 sigma 表"，条件行由家族前置；
  条件行的速度场置零 = 官方"条件行不进 scheduler 更新"的等价实现。单流（图像）走 N=1 特例，
  与 M6 出图逐位同（单测守）。
- **判据本身也要对口径**：锚点目标图必须取 RGB 三通道（`anchor_raw_pixels(...)[0, :, 0]`）；
  早先写成 `[0, 0]` 退化成单通道，与 RGB 帧广播后比的是"帧三通道 vs 锚点 R 通道"，增益失真。
  upscale 腿的锚点目标图要落到产物画布（`h*u x w*u`），否则形状不匹配。
- **缓存命中的腿仍装 TE**：`condition_roles` 含 te，embeds 命中缓存后 TE 仍会装载（~1 分钟/腿）。
  不影响显存账（TE 流式峰值 5.4 GiB），但拖慢复现腿；见遗留。

## 5. 复现命令

```powershell
# t2va（2 条 prompt + 复现腿）
python scripts/m7_video_smoke.py --out=M7_g5_t2va --limit=2 --steps=8 --frames=22 --size=480x256 --seed=0
# 首帧锚点（未显式给 models.denoiser 时脚本自动选 fl2va）
python scripts/m7_video_smoke.py --out=M7_g5_anchor --limit=1 --steps=8 --frames=22 --size=480x256 `
  --seed=0 --anchor=data/ref_style_a.png
# 首尾帧锚点（蓝绿首 + 太阳尾）
python scripts/m7_video_smoke.py --out=M7_g5_fl2v --limit=1 --steps=8 --frames=22 --size=480x256 `
  --seed=0 --anchor=data/ref_style_b.png --anchor-last=data/ref_style_a.png
# TAE 预览 + latent 2x 上采样
python scripts/m7_video_smoke.py --out=M7_g5_tae_upscale --limit=1 --steps=8 --frames=22 `
  --size=480x256 --seed=0 --anchor=data/ref_style_a.png --tae=1 --upscale=2.0
# 判定表
python scripts/m7_summary.py
# 服务（契约见 docs/engine_api.md）
python -m neolab.engine.server --host=127.0.0.1 --port=8765 --device=cuda
```

## 6. 单测

`python -m pytest -q` = **112 passed**（~70–100s）。M7 新增 `tests/test_engine_video.py`（16 条）：
请求契约/未知字段、帧网格与越格、能力位逐条显式失败、媒体位分派、锚点几何与值域、
多流采样契约（N 条流/N 张表/条件行冻结/单流逐位同）、锚点行数 = 打包索引长度、
出片统计（平坦/静止/静音）、mp4 容器、作业 kind、API 入队前校验。

## 7. 遗留

- 官方 modular pipeline 的**多块 `17n+5` 网格**（39/56/73… 帧）未接；引擎当前一次出片单块（22 帧，0.92s）。
- **M8 全参考**：ref2va 的 `condition_proj` + 视觉塔 reference presentation（图 ≤9 / 视频 ≤3 / 音频 ≤3）。
  字段契约已在 `VideoRequest` 里定死，能力位 `references=False`，带参考 = 显式失败。
- **fl2v 首帧的内容敏感性**待扩样：太阳图作首帧不复制、蓝绿图正常。需要更多锚点图评估
  "首帧锚定强度"，或加一条"首帧复制率"指标。
- 缓存命中的腿仍装载 TE（~1 分钟/腿）：可在装载前按 embeds 缓存跳过 `te` 角色。
- `bf16` 装载档未跑 G5（int8 是主验收档）；长时长（362 帧）与多块网格未验。
- 音轨 RMS 跨度大（0.003–0.13），只做了"非静音"硬判据，未做主观听感评估。


