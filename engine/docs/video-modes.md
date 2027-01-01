# 视频腿口径：锚点 / 参考 / 帧网格 / 产物

> 从 [`engine_api.md`](engine_api.md) 拆出的二级文档：`engine_api.md` 只留 HTTP / CLI 契约本身。
> 本文是中文主档；英文镜像在同目录 `<name>.en.md`。

### 锚点腿的权重口径

首尾帧锚点走 **fl2va** 的条件行（video VAE 编码 -> 0.999 噪声 -> 打包序列前置行）；
`ref2va` 权重的 `condition_proj` 是全参考的出口，没有训练过锚点行——拿它跑锚点
不会报错但锚点不生效。变体判定住在家族里：`families/minimaxh3.py` 读自己的权重文件名得出
`assets["variant"]`（fl2va / ref2va / hybrid），并在 `condition` 里自己拒绝"锚点 + ref2va 权重"；
核心只把家族自报的变体记进 metrics 的 `variant`，**不按文件名嗅探**（变体名是家族知识，
核心侧零变体名，由 `tests/test_architecture.py` 的 R1 守卫执法）。冒烟脚本的锚点腿在未显式给
`models.dit` 时自动选 `minimax_h3_fl2va_int8_convrot.safetensors`。

### 参考腿的权重口径（图 / 视频 / 音频）

参考请求统一走 **ref2va** 权重：条件行（video / audio VAE）+ Qwen3-VL presentation，布局直接用官方
`build_ref2va_packed_sequence`。图/视频/音频可混合，顺序即请求顺序（`ref_images` -> `ref_videos` ->
`ref_audios`），presentation 依次给 `<Picture i>` / `<Video k>` / `<Audio j>` 标签。

- **图参考（≤9）**：短边 **512**（官方 checkpoint 是 2048；24G 显存偏离，报告登记）、两轴 32
  对齐、LANCZOS；同一份像素进 video VAE（官方 `encode_vae_condition` 链：seed42 采样 → 先 fp16
  舍入再归一化 → 0.999 噪声）与视觉塔 vision block。
- **视频参考（≤3）**：24 fps 重采样（整帧丢/重复）→ 截断到目标帧数 → `17n+5` 下取整 →
  canvas → LANCZOS；画布用**目标画布**（官方按参考自身比例落到 768 短边、面积上限 `768*1344`，
  24G 上放不下，报告登记为显式偏离）。视觉塔按官方 **2 fps** 采样 + temporal patch 2，块标签带
  时间戳（`<0.2 seconds>`），块数 = `ceil(采样帧数/2)`。参考视频自带音轨时同时产出音频条件行
  （`n_cond_a = ceil(samples/800) * 2`，单声道上混立体声）。
- **音频参考（≤3）**：截断到目标时长 → 上混 stereo → 32 kHz → audio VAE `posterior.mode()`
  （不采样、无随机性）→ channel-major `[latents*2, 32]` 行，时间步 t=1.0（干净行）。纯音频参考
  必须至少伴随一个图/视频参考（官方校验），只有音频 = `capability_unsupported`。
- **行数一致性**：音频条件行编码后若与布局的 `ceil(samples/800)*2` 不符 = `ref_audio_invalid`
  （前置行数与布局音频 token 数不匹配会让模型 `index_copy` 直接失败，引擎在条件阶段提前报错）。
- **解码失败**：参考视频/音频不存在、无对应流 = `ref_invalid`（`ref_video_not_found` /
  `ref_video_invalid` / `ref_audio_not_found` / `ref_audio_invalid` 的正文随错误码返回）。
- 参考视频若取自同 prompt/seed 的出片，"带参考 vs 无参考" 的 delta 会很小（模型本来就收敛到同一
  内容），这是机制自证而非条件失效；G5 对视频参考用**换参考**（A vs B）做强判据。

### Plato Keys donor 投影（`plato_key`）

`plato_key` = 标定 key 文件路径（**模型根 `plato_keys/` 下的产物**，`tools/calibrate_plato_key.py`
标定、原理与质量账见 `docs/plato_keys.md`）。给了 key，条件段就不装 32B 目标塔，改装 key 元数据
记录的 8B donor 塔，hidden 经学出来的仿射映射投影回 5120-d 条件空间 —— 省装载时间与 host 常驻，
换的是近似（当前 dual key 实测 holdout：文本 0.876 / 视觉 0.949）。元数据 donor/target 记**可分发
口径**（模型根下记根相对路径，换机器按当前模型根解析），key 与标定快照因此跨机器移植。

- **路径解析**（家族执法）：绝对路径 > CWD 相对 > 模型根相对 > 裸名落模型根 `plato_keys/` 子目录；
  找不到 = `plato_key_missing`（消息列全部候选）。
- **执法闸**（装载前/装载后立刻做，不静默降级）：家族没验收 `plato_keys` = `plato_unsupported`；
  key schema 非 ridge / key 的 d_source 与 donor 不合 / 纯文本 key 遇视觉块（锚点、参考）=
  `plato_key_invalid`；key 元数据无 donor 路径、或记录处（相对 = 当前模型根相对、绝对 = 原样）
  本机没件 = `plato_donor_missing`；donor 塔 patchify 几何与目标塔不合 = 显式拒（`check_vision_geometry`）。
- **缓存身份**：embeds 磁盘缓存键掺 key 身份（名:大小:mtime —— 原地重标自动作废旧缓存）；
  会话资产缓存键掺 `plato_key`（plato 请求与目标塔请求不得互用装载资产，见「会话复用」）。
- **落账**：`metrics.plato_key` = 本发用的 key 路径（null = 目标塔路）；donor 分支的装载账
  （resident/file bytes）照旧进 `stats.te`。
- **能力位**：manifest `capabilities.plato_keys`（minimax_h3 = true，其余家族 false）。

### 帧网格口径（写死，UI 侧照此生成候选）

`帧数 = 17n + 5`，`latent 时间格数 = 5n + 2`（n ≥ 1），即 `22, 39, 56, 73, ...`。
这条网格就是出厂视频 VAE 的 encode/decode 几何（`clip_length=17`、`tokens_chunk_size=5`、
`token_drop=3`）：`n=0` 的 5 帧在 `_decode` 里得到 0 个 chunk，直接 `torch.cat` 空列表，所以不进窗口。
H3 时长窗 `[22, 362]`（22 帧 = 0.92 秒，362 帧 = 24fps 下 15.08 秒）。越格/越窗即 `frames_invalid`，
UI 侧只列合法值。

### 产物

`{out}_{WxH}_{seed}_{YYYYMMDD-HHMMSS}.mp4`（含音轨时带 AAC 流；时间戳段 2026-12-23 起，
同秒撞名再递增 `_2`/`_3`——同名不覆盖，见 `core/outnames.py`；请求 `out_name` 显式点名
文件名时优先走它，缺扩展名补齐）+ `{out}_latents.pt`
（sidecar 名字保持稳定，perf 脚本按它 glob）。request 内嵌在 mp4 的
元数据里（见「出处内嵌」）；metrics 记录双流 sigma 表（`sigmas_video` / `sigmas_audio`）、
`streams_shape`、`trajectory`、`decode_meta`（潜变量形状 / 解码帧数 / 条件行数 / 上采样与 TAE
标记 / audio VAE 采样率）、分阶段显存账与逐秒耗时（响应 JSON / 作业快照 / `timings.jsonl`）。

`metrics` 关键字段：`family, grid, tokens, shift, shift_audio, quant, variant, sigmas_video, sigmas_audio,
streams_shape, trajectory, mean_step_seconds, condition_seconds, first_step_bitwise, peak_bytes,
mp4, mp4_bytes, latents_pt, decode_meta, video, session`。续接发另有 `continuation_record`
（记录 id / 路径 / `chain_full`）与 `continuation_record_error`（记录没存成的原因）。
`variant` = 家族自报的训练变体（`assets["variant"]`，核心不嗅探文件名）。
`video` 是出片判据：`shape, nan, inf, rms, channel_stats, flat, static, motion, audio_shape,
audio_rms, audio_peak, audio_silent`。音轨采样率取 audio VAE 的 `config.sampling_rate`（32000），
出片容器按它写 AAC 流。
