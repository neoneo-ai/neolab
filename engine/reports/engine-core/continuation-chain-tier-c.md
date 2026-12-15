# continuation 链 Tier C 验收：6 段真链冒烟（plan §10.4 Phase 3/4 引擎侧）

> 验收日期：2026-12-15。环境：RTX 5090 D v2（24G），GPU 窗口（Strata 全卸载，`--dirty-above-mib=24400`，
> 窗口干净未污染，恢复 ok）。模型：`minimax_h3_fl2va_pruned_int8_convrot`（出厂档 int8，partial
> residency 52/52 全驻留）。作业口径：480x256x39f@24fps，20 步，euler/simple，seed 7，同 prompt。
> 脚本：`scripts/harness/continuation_chain_smoke.py`（harness，可重跑）；证据：
> `reports/continuation_chain_smoke.json` + `reports/samples/continuation_chain_smoke_seg*.{mp4,pt}`。

## 结论：**PASS**（15/15 硬校验全绿；自动判据齐，人工目检待用户过目 seg* 产物）

## 腿序与判据

**Phase A 纯记录链**（seg0 常规 -> seg1..seg5 记录路钉扎，`continue_from=前段.mp4`）：

| 校验 | 结果 |
|---|---|
| seg0 `first_step_bitwise`（hook 失活=纯放行，非 continuation 路不回退） | ✅ True |
| seg0 记录写侧：`continuation_record` 落账、id = 成片媒体包哈希 | ✅ |
| 每段 `source=record`、链时钟接力（segment 2..6；origin 17/34/51/68/85；audio_origin 28/57/85/113/142 = round(origin·40/24)） | ✅ 全对 |
| 每段输出 = frames−22 = 17 纯新帧（trim 生效，D5） | ✅ |
| 每段记录 id = 本段成片媒体包哈希 | ✅ |
| 确定性重放（seg2b）：latents 逐位同（video_rows/audio_rows/sigmas） | ✅ |
| 逐接点接缝：前段末帧→本段首帧 平均绝对差 **3.28 / 3.02 / 3.06 / 2.83 / 2.85**，对照（seg0 首帧→本段首帧）**4.96–6.58** —— 5/5 接点 seam < control（钉扎时限内连续） | ✅ |
| G5 复核（全腿非平坦/非静止） | ✅ |

**Phase B tail 兜底**（删 seg0 记录 -> `continue_from=seg0.mp4`）：

| 校验 | 结果 |
|---|---|
| `source=tail`、链从 segment 1 重启（无记录=链位置未知，诚实落账） | ✅ |
| tail 缓存落盘（`continuations/tail_cache/`，键=源 id+画布+编码器身份+设备） | ✅ |
| trim 生效（17 纯新帧） | ✅ |
| tail 产物再走记录路：`source=record`、segment 2、origin 17（重启后接力） | ✅ |

## 实测注记（进后续决策，不当失败）

1. **mp4 字节不是确定性判据**：uuid 出处盒（`neolab-req`）内嵌请求 JSON（含 `out_prefix`），
   前缀不同则字节必不同（实测 seg1 vs seg1b：latents 逐位同、mdat 载荷同、仅出处盒+尺寸字段差）。
   确定性判据 = latents 逐位（m7 的 `latents_equal` 同口径）。
2. **tail 腿一次性开销 ~90s**（96.7s vs 记录腿 ~8s）：首跑含视频 VAE（2.6 GiB）升卡/落回 +
   22 帧重编码；缓存命中后应回落到记录腿量级（未在本轮复测）。DiT 全驻留下 VAE 升卡与
   采样余量同窗，属兜底路可接受成本。
3. **窗口脏线**：H3 全驻留腿 nvidia-smi 峰值 ~23.7–23.9 GiB（Windows 虚高口径），
   `--dirty-above-mib=24400` 才不误报污染；默认脏线（~8.5 GiB）适用小足迹家族。
4. **发现（不在本链范围，需另行核实+修）**：`offload_after_condition`（fb67591 起）把
   video_vae/audio_vae 落宿主后，**锚点/参考的条件编码路径**（`anchor_condition_rows` /
   `ref_condition_rows` / `ref_audio_rows`）在 `prepare_streams` 期直接用 CPU 上的 VAE 编码
   ——与 tail 腿首跑踩中的设备错配同型（本轮 tail 已用 `module_to_device/module_to_cpu`
   显式升落解决）。M7/M8 的锚点/参考验收早于 VAE 离卡特性，疑似潜在回归，**建议尽快用
   `m7_video_smoke.py --anchor` / `m8_ref_smoke.py` 复跑核实**；修法同 tail（编码前升卡、
   编码后落回，~6 行×3 处）。

## 与 plan 验收口径的差距

- ✅ ≥6 段真链（自动判据全绿）；⏳ 人工目检（seg0..seg5 产物在 `reports/samples/`，
  接缝观感请过目）；⏳ Phase 4 相干性件（首帧参考/人声参考/hide-tail）与 Studio 上层编排
  未动工（引擎侧 CLI `--continue-from` 已通，serve 路径 `from_dict` 已通）。