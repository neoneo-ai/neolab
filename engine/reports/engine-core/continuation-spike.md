# continuation 链 Phase 0 Spike：注入面核对（FreeVideo 借鉴研究 §10.4 Phase 0）

> 核对日期：2026-12-15。性质：纯代码核对（读 diffusers 0.42.1 + neolab 家族/核心源码），
> 不改架构、不占 GPU。目的：给 §10.3 D1（注入点）出 go/no-go，并核对网格/时钟/patchify 三面。
> 参照：`D:\Work\projects\FreeVideo` 的 `continuation.py` Prefix pre-hook 机制（§10.1）。

## 结论：**GO**（pre-hook 面成立；另发现一条更简的 B 路，见 §2.3）

- pre-hook（FreeVideo 同构）在 neolab 的 DiT forward 面上**可行**，不需要退 `step_hook` 案。
- 核对中发现 neolab 已有的**条件行冻结机制**（`predict_streams` 对前导条件行速度置零）与
  FreeVideo 的前缀钉扎**结构同构**——存在一条零 hook 的 B 路（条件行前置钉扎）。
  两路都不需要改 core；选择属实施期决策（D1 复核点），本报告不替拍板。

## 1. DiT forward kwargs 面（spike item 1）

调用点 `families/minimaxh3.py:1304-1311`（`predict_streams`）：

```python
vp, ap = model(
    hidden_states=xs[0][None].to(device, torch.float32),      # [1, n_video_rows, 96]
    audio_hidden_states=xs[1][None].to(device, torch.float32),# [1, n_audio_rows, 32]
    encoder_hidden_states=cond["embeds"]...,
    timestep=unique_ts...,                                    # (num_distinct,) 排序去重
    timestep_indices=ts_indices...,                           # (seq_len,) 行→去重表下标
    return_dict=False,
    **cond["layout_kwargs"])                                  # 按 forward 签名过滤（:1281）
```

逐项核实（diffusers `transformer_minimax_h3.py:564-666`）：

1. **全 kwargs 调用** → PyTorch `register_forward_pre_hook(hook, with_kwargs=True)` 返回
   `((), new_kwargs)` 即可整体替换入参。FreeVideo 的同款装法直转。
2. **`hidden_states` 已是 patchify 后的 2-D 行表**（家族层 `patchify_video_latents` 出口，
   `prepare_streams` docstring :1210「与模型入参 hidden_states 同形，采样期零 reshape」；
   模型内部只做 `proj_in` 投影 + `index_copy` 散射，:630-638，**无 patchify**）。
   → hook 直接按行覆写，比 FreeVideo（hook 内还要 patchify 对行）更简。
3. **时钟重建机械可行**：`(timestep, timestep_indices)` 由
   `MiniMaxH3SetTimestepsStep.build_row_timesteps`（before_denoise.py:1197-1236）生成，
   实现就是 `torch.unique(row_timesteps, sorted=True, return_inverse=True)`。hook 改逐行 t 后
   重跑 unique/inverse 即得新对；模型两处消费（`adaln_indices = timestep_indices*MOD + token_tags`
   :647、`norm_out(..., timestep_indices)` :660）都出自同一对，重建一致即全覆盖。
4. **hook 次序无冲突**：`H3QtStreaming` 的 hook 挂在子块（transformer_blocks/token_refiner/
   norm_out）上，模型级 pre-hook 先于任何子块 hook 执行。
5. **确定性不破**：`check_determinism` 首步双调（sampler.py:366-368）下 hook 幂等
   （同一份存尾行覆写），逐位判据不受影响。
6. **收尾写回落点**：core 把 `res["x"]` 直接交给 `spec.decode_video(..., meta=res["meta"])`
   （video.py:181-182）——A 路的 `finish()` 写回 + trim（段输出裁 overlap）都在家族
   `decode_video` 内做，meta 同对象挂链信息沿用既有约定（minimaxh3.py:1248-1252）。
   **core 零改动**（A、B 两路皆然）。

## 2. 两条注入路线（spike 的关键发现）

### 2.1 A 路：模型级 pre-hook（FreeVideo 同构，计划 D1 原案）

- 每步 `before()`：覆写 video/audio overlap 行 → 钉 t=CLEAN_T → 重建 (timestep,
  timestep_indices)；`decode_video` 内 `finish()` 写回 xs 前缀 + trim。
- **注意**：`sample_streams` 克隆 xs 并逐步 Euler 推进（sampler.py:336/374-375），overlap 若是
  **目标行**，其 xs 值会被 Euler 改写而 hook 只改模型入参——所以 finish 写回不可省
  （FreeVideo 的「每步恢复 overlap 行」正对此因，其 :604-693 注释同口径）。
- 能力：video 行精确钉 t=1.0；audio 每步 `scale_noise` 重噪声（D6 独立 RNG knob）可做。

### 2.2 B 路：条件行前置钉扎（neolab 原生机制，零 hook）

- 把存尾 latents 作为**条件行**前置（扩 `n_cond_v`/`n_cond_a`）：
  `predict_streams` 对前导条件行速度置零（minimaxh3.py:1314-1319）→ Euler 加 0 → 行**冻结在初值**；
  时钟由 `build_row_timesteps` 自动钉（video 条件行 t=max(1−σ, keyframe_noise)=0.999、
  audio 条件行 t=1.0「干净端」）；`decode_video` 切条件行后**输出天然 = 纯新帧**（trim 自动）。
- 这正是官方 keyframe/参考条件行的消费路径（锚点行同样冻结、同样 t 钉扎）——**已被官方链证明**。
- 代价/差异：① video 前缀按 t=0.999 读（官方条件约定，非精确 1.0；如走此路应与锚点同款
  0.001 噪声增广保持一致）；② D6 的 audio 每步重噪声 knob 做不了（冻结在初值，默认 clean 够用）；
  ③ 与 FreeVideo 的 CLEAN_T=1.0 钉扎有一档约定差，接缝 metrics 是判据。
- 改动面：仅家族 `condition()`/`prepare_streams`/layout（见 §3.3）+ store；无 hook、无 core。

### 2.3 判定

- **D1 go/no-go：GO**——pre-hook 面成立（§1 全部核实），`step_hook` 退路不需要。
- A 与 B 的取舍（含「B 先行、接缝 metrics 不达标再上 A」的选项）是实施期决策；
  两路的 store/身份/校验件（§10.4 Phase 1）完全共用，先做 store 不后悔。

## 3. 网格/时钟/patchify 三面核对（spike items 2-3）

### 3.1 音频时钟

- `audio_latent_num_frames(num_frames, fps, latents_per_second=40) = int(round(num_frames/fps*40))`
  （diffusers `modular_pipeline.py:133-147`）——24 fps 下与 FreeVideo
  `audio_origin(frame)=round(frame*40/24)` 同式。✓
- 22 帧段 → 37 ticks；overlap 音频 = 前段尾 37 ticks → 74 行（channel-major，
  `AUDIO_PACK_CHANNELS=2`，行表 [2·ticks, 32]，与 `ref_audio_rows`/`prepare_streams` :1235-1236 同形）。✓
- **注意**：`req.fps` 可配 1..240（schema.py:139/389-390），tick 公式吃 `req.fps`。
  continuation 记录 geometry 必须带 fps（或链约束 24 fps），否则跨段 origin 公式失配。

### 3.2 视频网格

- 17n+5 帧 ↔ 5n+2 潜帧（diffusers `video_latent_num_frames`；neolab
  `LatentSpec.video_grid` base.py:70+，越格 = `frames_invalid` 显式拒）。✓
- 22 帧 → 7 潜帧；overlap 22 像素帧 = 尾 7 潜帧 = `7·(lh/2)·(lw/2)` patchify 行
  （PATCH=(1,2,2)）。链段需 ≥39 帧（n≥2）才有「纯新帧」余量——链限制（D8）住调用方，
  引擎侧 `validate_video` 只挡帧网格。

### 3.3 patchify / rope 时钟常量（含一处交接更正）

- **DiT 输入 patchify = `PATCH=(1,2,2)`**，住 `families/minimaxh3.py:80`（`parts/h3/sigmas.py:18`
  同值镜像）；行宽 96 = 24·1·2·2（模型 docstring :581 与 `prepare_streams` :1208 同口径）。✓
- **更正**：交接笔记指向的 `parts/h3/dwd.py` 的 `PATCH=16, PATCH_T=4`（dwd.py:49）是
  **DWD/Sol 像素精修头**的解码侧几何（`DWD_PIXEL_PATCH=(4,32,32)`），不是 DiT 输入面。
  continuation 的 patchify 对行以 minimaxh3.py 的 PATCH 为准。
- **rope 时钟可参数化**：`_temporal_position_grid(num_latent_frames, origin)` 本就收任意
  origin（before_denoise.py:89；ref2va 布局 :682/:708 已用 `rotary_time` 偏移）。
  但 `build_packed_sequence` 把目标行 origin 写死 `num_text_tokens`（:357），且 "last" 锚点
  时间从 span 求和派生（:335-338）——continuation 的「前段尾接 origin」需要在家族布局层
  自建/后调整 `position_ids[:,0]`（video+audio 目标行同移）。可行，属家族 `condition()` 改动。
- 布局一致性硬约束：`video_indices`/`audio_indices`/`position_ids`/`token_tags` 长度必须与
  行数一致（模型 :615-622 显式校验）——A/B 两路扩行都过这里，家族布局层统一执法。

## 4. 对 §10.4 后续阶段的落点修正（据本 spike）

1. **Phase 1 store 写侧**：尾数据（最终 latents 尾 7 潜帧 + overlap ticks 音频）在家族
   `decode_video` 处最全（xs + meta 都在手）；xs[0] 是 patchify 行表，存 latent 形状
   (1,24,7,lh,lw) 需家族侧 unpatchify（`patchify_video_latents` 之逆）。core 保持中立。
2. **Phase 2**：A 路 hook 装 `parts/h3/continuation.py`（计划原案，面已核实）；若选 B 路则
   无新件、改动集中在 `minimaxh3.py` 条件行扩展。路线校验（`continuation_unsupported` 等
   错误码）与 geometry/identity 校验两路共用。
3. **trim/拼接**：A 路 `decode_video` 裁 overlap；B 路切条件行天然裁——段输出都是纯新帧（D5）。