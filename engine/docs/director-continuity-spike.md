> **中文**（本文，主档）· **English**: [director-continuity-spike.en.md](director-continuity-spike.en.md)

# 导演连续性 spike（E1 锚点原语）

> Studio 迁移计划两处引用它：§20「导演页（未开工）—— 前置 = 引擎侧锚点原语（E1）」
> 与风险清单 #8。本文 = E1 的规格、判据、出局条件与现状。
>
> E1 = 引擎侧锚点原语 / 续接链：官方布局步只认 `first` / `last`、每锚点固定 1 帧
> （`before_denoise.py:270-340`），源端的多帧单次与跨段连续性都要自研布局步。
> 上游 ComfyUI 内核已有这套 machinery（`ldm/minimax/model.py:379` + `context_windows.py`，
> parity 基线钉源端内核 **v0.44.0**），引擎侧是**往 diffusers 移植**。

## 1. 是什么

一段想法拆成多段成片（故事板行序 / 导演页段序）时，段与段之间要**真连续**：
下一段的开头接上一段的结尾，而不是拿一张尾帧图当锚点硬贴。源端（Neo-Studio 桌面，
ComfyUI 内核）靠**前缀钉扎**（prefix pinning）做到：把上一段尾部的若干潜变量行
（overlap）作为干净前缀写进下一段的条件行，时钟重建后照常采样。

引擎侧的对应形态（plan §10.4，Phase 1-4 已落主线）：

| 件 | 住哪 | 干什么 |
| --- | --- | --- |
| 记录 store | `core/continuation.py` | 一段产出的**尾部**潜变量 + geometry/clock/identity 元数据落盘（内容寻址） |
| 请求面 | `core/schema.py` | `continue_from`（记录 id 或成片路径）+ `chain_id`（链标识透传）+ `hide_tail`（多生成 17 帧丢尾） |
| 能力位 | `families/base.py` | `capabilities.continuation`（家族能存/取尾部记录）+ `save_continuation` 钩子（写侧） |
| 钉扎 hook | `parts/h3/continuation.py` | 模型级 `register_forward_pre_hook`：overlap 行覆写存尾前缀、时钟钉 CLEAN_T |
| 链拼接 | `core/concat.py` | 链各段 mp4 按链序一趟重编码拼成全片（`<stem>.chain.mp4` 一等产物） |
| 记录查询 | `core/api.py` / `core/server.py` | `GET /engine/continuation/record?name=` → 成片名 → 记录 id（引擎重启不影响） |

## 2. 规格（已落盘面）

**记录 = 内容寻址的尾潜变量包**：record id = 媒体包哈希（`media/refs.py:media_package_id`）——
成片改名 / 移动 / remux 保 id，重编码失效。store 纪律（与 FreeVideo `continuation_store.py`
同口径）：

- fp16 打包 + 逐键最大绝对误差落 `metadata.storage_max_abs_error`（打包代价显式落账）；
- 非有限值 = 拒存（`continuation_invalid`，不静默丢）；原子写（temp + `os.replace`）；
- 单记录上限 64 MiB；LRU 逐出 keep 64（按 mtime）；load 成功 touch mtime；
- 读侧失败一律 None（fail-closed：调用方显式走 tail 兜底，不抛）。

**读侧**：`continue_from` = 记录 id（64-hex）或成片 mp4 路径（引擎算媒体包哈希得 id）。
`chain_mp4s` 沿记录的 `prev` 指针回溯到链头（防御：记录缺失 / prev 不在盘上 / 成环 ——
走到哪算哪，能拼几段拼几段）。几何 / 时钟 / 身份校验：同画布同帧率才放行。
链限制（≤8 段、<10s 段 ≤4 段）住**调用方**（D8），引擎只管单段续接。

**钉扎**（H3 家族侧，FreeVideo :604-693 同构）：模型级 pre-hook（跑在块级 hook 之前，
采样器与其 RNG 零改动）；每步 before()：

1. clone hidden/audio 行表，覆写 overlap 视频行为存尾前缀行（clone 永不写回流存储）；
2. overlap 音频行按声道写回 clean 行（两声道 overlap ticks 不连续，逐声道写）；
3. overlap 行 timestep 钉 `CLEAN_T=1.0`（H3 clean-at-1 约定），(timestep, timestep_indices)
   用 unique+inverse 重建（与官方 `build_row_timesteps` 同口径，AdaLN 调制时钟正确性）。

**写侧**：mp4 写成功后家族钩子 `save_continuation` → `metrics.continuation_record`；
失败只 warning + `metrics.continuation_record_error`，不砸作业（记录是缓存副产物，
缺记录时下一段走 tail 兜底，显式落账）。

**链全片**：续接发写侧按链序拼 `<stem>.chain.mp4`，是一等产物（独立结果卡，段卡上不切换播放）。

**错误码**：`continuation_invalid`（store 拒存 / 记录缺潜变量网格）、`continuation_missing`
（读侧：记录不存在 / 源文件不在盘上）、`continuation_unsupported`（家族侧能力闸）、
`capability_unsupported`（核心能力位闸，schema 校验）。

## 3. 判据（parity）

E1 先跑 parity spike：**同配方同种子与源端桌面端 A/B 出片**——

1. **链形状**：段数 / 帧数 / fps / 画布几何逐段一致；
2. **接缝**：seam_delta（链接缝处帧差）≤ 无上下文对照的接缝差（接缝不劣于对照）；
3. **确定性**：同种子同记录 → 同段潜变量（或容差内）。

**出局条件**：parity 不过（接缝显著劣于对照 / 几何不吻合）→ 降级为「分段出片 +
首帧链锚点 + ffmpeg 接缝」，页面不宣称源端连续性（§20 同口径），工作量与判据按
降级路径重定。

## 4. 已有证据

- `reports/E1_layout.json`：布局步 6 cases（smoke / align_up / align_down / min_window /
  long_window / portrait）× 10 checks（grid / lattice / row_counts / seq_len / indices_order /
  tags / timeline_copy / copy_is_effective / clock_advance / target_time_grid）**全 true**；
- `reports/E1_cont.json` / `E1_cont_swap.json`：continuation 真跑（context 22 帧 → 出 17 帧；
  seam_delta 93.083 vs 对照 52.884 —— M7 时代数字，最终布局步之前的 spike 记录）；
- `reports/samples/E1_seam_compare.png` + `E1_seam_cont.mp4` / `E1_seam_noctx.mp4`：接缝对照三件；
- `reports/samples/continuation_chain_smoke_seg0..5` + `tail` / `tail2`：链 smoke（5 段 + 尾）；
- 单测：`tests/test_chain_concat.py` / `test_continuation_lookup.py` /
  `test_continuation_pinning.py` / `test_continuation_store.py`；
- **parity A/B（源端桌面 v0.44.0）：未跑** —— 要 GPU + 源端内核，流程见 §3。

## 5. 现状

- **引擎主线**：已落（plan §10.4 Phase 1-4：store → 请求面 → 钉扎 → 拼接 + hide-tail）；
- **Studio**：视频页链已落（「续接此段」/ 链全片卡 / `GET continuation/record` 恢复卡预解析）；
  故事板 cont 腿已落（P1：行 N 的 `contRecord` → 行 N+1 的 `continue_from`）+
  尾帧链锚点（P3：记录缺失 / 逐出时行 N 尾帧接行 N+1 的 `first_frame`，host ffmpeg 抽帧）；
- **parity A/B**：待 GPU 跑（§3 流程）；不过则走降级路径（首帧链锚点 + ffmpeg 接缝已就位）。