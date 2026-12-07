# M8：全参考（ref2va）—— 图 / 视频 / 音频参考

M8 把参考面从"首尾帧锚点"扩到 ref2va 的全参考：图/视频/音频按请求顺序打包成参考块，视觉塔
presentation 带 `<Picture i>` / `<Video k>` / `<Audio j>` 标签，VAE 条件行前置在目标行之前。
M8a 接参考图（≤9）；M8b 接参考视频（≤3，参考自带音轨时同时产出音频条件行）；M8c 接参考音频
（≤3，必须伴随图/视频参考）。

产物件：`load_te_visual.reference_pixels`（参考图几何）、`ref_media.py`（视频 24fps/canvas/
2fps 采样与音频解码）、`families/minimaxh3.py` 的 `_prepare_ref_media` / `_ref_layout` /
`ref_condition_rows` / `ref_audio_rows` / `condition` refs 分支、`scripts/m8_ref_smoke.py`（G5 冒烟）。

## 1. 口径（逐条对齐官方 ref2va）

| 环节        | 官方 `MiniMaxH3Ref2VASetupStep` / `ReferenceEncoderStep` / `TextEncoderStep` | 引擎实现 |
|-------------|-----------------------------------------------------------------------------|----------|
| 参考图几何  | 宽高比 1:4..4:1；`scale = reference_image_short_edge / min(w,h)`；两轴 round 到 32；PIL LANCZOS | `reference_pixels`（短边 512，见下） |
| 参考视频几何| 24 fps 重采样（整帧丢/重复）→ 截断到目标帧数 → `17n+5` 下取整 → 按参考自身比例 resolve 到 768 短边（面积上限 `768*1344`）→ LANCZOS | `ref_media.normalize_video_frames`（画布 = 目标画布，见下） |
| 参考音频    | 截断到目标时长 → mono 上混 stereo → 32 kHz；audio VAE `posterior.mode()`（不采样） | `ref_media.decode_audio` + `ref_audio_rows` |
| 视频视觉塔  | 2 fps 采样 + temporal patch 2；块标签带时间戳（`<0.2 seconds>`）；`<Video k>: ` + 块 | `ref_media.sample_video_blocks` + `build_ref_presentation` |
| 音频标签    | `<Audio j>: ` 前缀（无 vision block） | 同 |
| VAE 编码    | `encode_vae_condition`：fp32 像素 -> ImageNet 归一化 -> VAE -> seed42 采样 -> 先 fp16 舍入再归一化 | `ref_condition_rows`（与锚点同一条链） |
| 条件噪声    | `scale_noise(x0, keyframe_noise_aug=0.999, noise)`；噪声按请求 generator 顺序先抽 | 同式（0.999 常量） |
| 音频条件行  | `audio_condition_latents`：channel-major `[latents*2, 32]`，t=1.0 干净行 | `ref_audio_rows` + 行数一致性校验 |
| 视觉塔      | 同一份像素 -> Qwen3-VL processor；presentation = `<Picture i>: ` + vision block | `reference_pixels` + `patchify_image` + `build_presentation` |
| 模态 tag    | vision block 的 token tag = video(0)，标签文本 = text(1)；`mm_token_type` 图=1、视频=2 | 同 |
| 打包布局    | `build_ref2va_packed_sequence`：图/视频/音频统一入口，`rotary_time += max(1.0, 音频行, 视频跨度)` | 直接调官方静态方法 |
| 采样        | 条件行速度场不进 scheduler 更新；行时间步 `max(t, 0.999)` | 核心 `vp[:n_cond]=0` + `build_row_timesteps` |
| 解码        | 切掉前 `num_condition_video_rows` / `num_reference_audio_rows` 行 | `decode_video` 的 `n_cond_v` / `n_cond_a` |
| 权重        | ref2va 权重 | 家族按文件名判变体；fl2va + 参考 = `capability_unsupported` |

**短边 512 是显式偏离**：官方 checkpoint 的 `reference_image_short_edge = 2048`。2048 的参考图在
24G 卡上 VAE 单帧编码 + 4k vision tokens/图会把条件阶段顶到卡外（M8a 实测：512 短边 1 图 =
256 条件行，cond 阶段 36.9s、峰值 7.8 GiB）。引擎把 512 作为 24G 验收档，2048 未验（遗留）。

**参考视频画布用目标画布（第二处显式偏离）**：官方按参考自己的宽高比 resolve 到 768 短边（面积
上限 `768*1344`）。引擎把参考视频重采样到**目标画布**（480x256 验收档），条件行数 = `7 帧 × 120 行
= 840`。依据：参考视频按目标画布编码时首腿冷启动实测峰值 **21.3 GiB**（nvidia-smi，含 TE / video
VAE / audio VAE / 去噪器常驻与 22 帧编码激活），而官方 768 短边（1344x768 ≈ 8.4 倍像素）在 24G 上
不可行。官方口径保留为 `normalize_video_frames(short_edge=...)` 参数，未在 24G 上验（遗留）。

**`condition_proj` 不是额外模块**：ComfyUI 权重里的 `condition_proj` 在 diffusers 的
`single_file_utils` 里映射为 `context_embedder`（文本条件投影）。ref2va 的参考条件走
「VAE 条件行 + 视觉塔 presentation」，没有单独的 condition_proj 前向。

## 2. G5 判定表

| 报告 | 家族 | 输入 | 参考 | 条件行 v/a | s/步 | 条件 s | 峰值 MiB | 判定 |
|---|---|---|---|---|---|---|---|---|
| M8_g5_ref | minimax_h3 | 480x256x22 | 1 图（太阳） | 256 / 0 | 12.38 | 36.87 | 7792 | PASS |
| M8_g5_ref_swap | minimax_h3 | 480x256x22 | A/B 双图对照 | 256 / 0 | 5.08 / 4.76 / 4.61 | 0.26 / 0.31 / 30.77 | 6650 / 7192 / 8385 | PASS |
| M8_g5_ref_video | minimax_h3 | 480x256x22 | 1 视频（M7 出片，自带音轨） | 840 / 74 | 10.11 | 0.20 | 7740 | PASS |
| M8_g5_ref_video_swap | minimax_h3 | 480x256x22 | A/B 双视频对照 | 840 / 74 | 7.65 / 6.13 / 5.20 | 0.19 / 0.55 / 0.43 | 7740 / 7191 / 7750 | PASS |
| M8_g5_ref_audio | minimax_h3 | 480x256x22 | 1 图 + 1 音频 | 256 / 74 | 8.32 | 26.05 | 8381 | PASS |
| M8_g5_ref_audio_swap | minimax_h3 | 480x256x22 | 图+音频 vs 同图无音频 | 256 / 74 / 256 / 0 | 5.38 / 5.17 / 5.79 | 0.42 / 0.11 / 29.53 | 7241 / 7191 / 8383 | PASS |

判据（M8a 图参考）：参考生效（带参考 vs 无参考 **94.1** > 12）、换参考生效（A vs B **32.8** > 12）。
判据（M8b 视频参考）：**换参考生效**（A vs B **116.3** > 12，强判据）、同内容参考 vs 无参考
**6.39** > 3（参考视频取自同 prompt/seed 出片时，无参考腿本就收敛到同一内容，小 delta 是机制自证
而非条件失效）。所有腿过逐位复现（mp4 字节 + latent 张量）、首步双前向逐位同、非平坦/非静止/非静音。
视频参考腿的音频 RMS 随参考音轨走：A（同 prompt 出片）0.038、B（另一 prompt 出片）**0.144**，
参考音轨经音频条件行进入生成。

判据（M8c 音频参考）：**参考音轨生效**（图+音频 vs 无参考的波形 MAE **0.0270** > 0.01；
图+音频 vs **同图无音频** 的波形 MAE **0.0242** > 0.01，画面条件完全相同，只差音轨）、
参考图生效（画面 delta **93.98** > 12）、加音频后画面也随音频行变化（delta **30.1**，音频行与
视频行共享注意力）、逐位复现与首步逐位同。`n_cond_a = 74` 与布局的音频 token 数一致
（`ceil(29333/800)*2 = 74`），条件阶段编码行数不符会显式失败。

## 3. 显存账（reserved，MiB）

| 腿 | denoiser_load | condition_load | condition | streams/step0 | decode |
|---|---|---|---|---|---|
| 图参考（1 图 512，缓存命中） | 132 | 5390 | 5390 | 7104 | 6084 |
| 无参考（ref2va 权重） | 6146 | 6146 | 6146 | 7450 | 6116 |
| 图参考（1 图 512，首次编码） | 6178 | 6178 | **9524** | 7670 | 6116 |
| 视频参考（1 视频 840+74 行，缓存命中） | 6154 | 6134 | 6134 | **8334** | 6092 |
| 无参考（M8b 现场） | 6154 | 6154 | 6154 | 7472 | 6092 |
| 图 + 音频参考（256+74 行，首次编码） | 132 | 6134 | **9524** | 7700 | 6098 |

`denoiser_load` 是阶段快照：首腿在全空卡上是 132 MiB，后续腿去噪器常驻（6.1–6.2 GiB）。首次编码
参考图的 `condition` 阶段峰值 **9.5 GiB**（TE + video VAE + 512 参考单帧编码），采样期 7.7 GiB。
视频参考的 840 行条件前置把采样期 reserved 顶到 **8.3 GiB**（无参考 7.5 GiB），torch 分配的峰值
allocated 7.7 GiB。**进程级冷启动峰值 21.3 GiB**（nvidia-smi，首腿 22 帧参考视频 VAE 编码 + 三个
模型常驻）是参考视频画布偏离到目标画布的直接依据。

## 4. 关键判定

- **参考图与锚点是两条几何**：锚点图先落到目标画布（480x256，first=stretch / last=cover-crop）；
  参考图**不绑目标画布**，按短边重采样后进 VAE 与视觉塔。两者都走 `encode_vae_condition`，
  但像素来源不同，不能共用 `anchor_raw_pixels`。
- **布局直接复用官方静态方法**：`_ref_layout` 只造参考对象（读 kind）与 latent 形状占位，
  行数/旋转时钟/位置分配全部由 `build_ref2va_packed_sequence` 给，避免手写漂移。
- **参考行的行数 = 视觉 token 数**：512x512 参考 -> latent 32x32 -> 256 行；视觉网格
  `(1,32,32)/merge² = 256`。这条恒等式是 VAE 与视觉塔几何一致性的现场校验（单测守）。
- **参考生效**：同 prompt/seed，带参考 vs 无参考 delta **94.1**；画面从"暗背景侧脸"变成
  "暖光正脸窗户"（太阳参考的暖色调/构图进入生成）。
- **换参考生效**：太阳 A vs 蓝绿 B delta **32.8**；画面从"正脸暖光"变成"侧脸仰头"——
  参考影响的是构图/姿态/风格，不是像素复制（ref2va 的语义）。
- **ref2va 权重**：无参考腿在 ref2va 权重上照常跑 t2va（delta 基线），锚点/参考的权重互斥由
  文件名判变体，显式失败不静默。
- **视频条件行 = latent 帧 × 每帧 token**：22 帧参考 -> `17*1+5` -> 7 个 latent 帧，每帧
  `16*30/4 = 120` 行，合计 **840** 行，与布局 `video_indices` 的参考段逐位一致（模型
  `index_copy` 对行数敏感，不等会直接崩）。
- **视频参考的判据要选对**：参考视频取自同 prompt/seed 的出片时，带参考 vs 无参考只有 **6.39**
  （模型无参考时本来就生成同样内容，小 delta 是机制自证）；换成另一 prompt 的出片作参考，
  delta 跳到 **116.3**。所以视频参考用"换参考"做强判据，同内容参考只做 >3 的下界。
- **参考视频的 2fps 视觉块**：22 帧 @24fps 采样 2 帧 -> temporal patch 2 -> 1 块（120 tokens），
  块标签 `<0.2 seconds>` 的时间戳由采样序号给出；帧数不足 `17+5` 的视频显式失败（`ref_video_invalid`），
  不会产出负的 latent 帧数。

- **音频条件行 = channel-major 干净行**：参考音轨截断到目标时长 → 立体声 32 kHz → audio VAE
  `posterior.mode()`（不采样、无随机性）→ `[latents*2, 32]`（74 = 37×2），时间步 t=1.0；
  行数 = `ceil(samples/800)*2`，与布局的音频 token 数逐位一致，不等就在条件阶段显式失败。
- **音频解码必须用平面立体声**：pyav `flt`（交错）的 `to_ndarray()` 返回 `(1, 2N)`，按声道维拼接会把
  时间轴拉长两倍、声道交错（M8c 首次运行时踩到，波形内容整体错位）；改 `fltp` + 就地解交，单测用
  mono wav 钉死"1 s -> 32000 采样、双声道"的契约。
- **音频参考的判据**：图+音频 vs 同图无音频的波形 MAE **0.0242**（画面条件完全相同，只差音轨），
  比"vs 无参考"更干净地归因到音频通道；加音频后画面 delta 30.1（音频行与视频行共享注意力）。

## 5. 复现命令

```powershell
# 单图参考（参考 / 无参考 / 复现 三腿）
python scripts/m8_ref_smoke.py --ref=data/ref_style_a.png --limit=1 --steps=8 --frames=22 `
  --size=480x256 --seed=0 --out=M8_g5_ref
# 换图对照（A / 无参考 / B / 复现 四腿）
python scripts/m8_ref_smoke.py --ref=data/ref_style_a.png --ref-b=data/ref_style_b.png `
  --limit=1 --steps=8 --frames=22 --size=480x256 --seed=0 --out=M8_g5_ref_swap
# 视频参考（参考 / 无参考 / 复现 三腿；参考视频取自 M7 出片，自带音轨）
python scripts/m8_ref_smoke.py --ref-video=reports/samples/M7_g5_t2va_0_minimax_h3_480x256x22_0.mp4 `
  --limit=1 --steps=8 --frames=22 --size=480x256 --seed=0 --out=M8_g5_ref_video
# 换视频对照（A / 无参考 / B / 复现 四腿）
python scripts/m8_ref_smoke.py --ref-video=reports/samples/M7_g5_t2va_0_minimax_h3_480x256x22_0.mp4 `
  --ref-video-b=reports/samples/M7_g5_t2va_1_minimax_h3_480x256x22_0.mp4 `
  --limit=1 --steps=8 --frames=22 --size=480x256 --seed=0 --out=M8_g5_ref_video_swap
# 图 + 音频参考（参考 / 无参考 / 复现 三腿；音频从 M7 出片的音轨提取，32 kHz 立体声 wav）
python scripts/m8_ref_smoke.py --ref=data/ref_style_a.png --ref-audio=data/ref_audio.wav `
  --limit=1 --steps=8 --frames=22 --size=480x256 --seed=0 --out=M8_g5_ref_audio
# 音频单独归因（图+音频 / 无参考 / 同图无音频 / 复现 四腿）
python scripts/m8_ref_smoke.py --ref=data/ref_style_a.png --ref-audio=data/ref_audio.wav `
  --ref-b=data/ref_style_a.png `
  --limit=1 --steps=8 --frames=22 --size=480x256 --seed=0 --out=M8_g5_ref_audio_swap
```

## 6. 单测

全量 `python -m pytest -q` = **116 passed**（~80s）。M8b/M8c 新增
`test_ref_media_error_paths`（缺文件 / 有效帧数不足 `17n+5` 下界 / 无音轨文件当音频参考）、
`test_pure_audio_reference_is_rejected`（纯音频参考 = `capability_unsupported`），并扩展
`test_ref_media_normalization_contract`（mono 上混 stereo 后的采样数契约）。

## 7. 遗留

- **官方 768 短边参考视频画布**未验：24G 卡按目标画布编码已到 21.3 GiB 冷启动峰值，768 短边
  （≈8.4 倍像素）不可行；`normalize_video_frames(short_edge=...)` 保留官方口径参数。
- **参考图 2048 短边**（官方口径）未验；多图（2..9）与多视频（2..3）的显存/时间账未跑。
- **音频参考**只验了 0.92 s 截断档（目标时长）；长参考/等长参考的注意力成本未测。
- 缓存命中的腿仍装 TE（M7 遗留，~1 分钟/腿）。
