# 批量出片（`batch_video`）—— 批路径编排与逐发对比真机账

证据日期：2026-12-25。家族：minimax_h3（H3 视频）。档位：int8 / 480×256 / 22 帧 / 8 步 / audio。
代码：`core/{batch,api,jobs,schema,server}.py`（批作业）；宿主 `studio/host/.../gen.ts`（`runBatchGen`）。

---

## 1. 背景与动机

故事板连发：同一 DiT + 同一 TE、逐段换提示词（首尾帧 / 参考面也可逐段不同）。逐发手投或逐发
作业每发都重走条件阶段（TE 升回/重读）、解码前散 DiT、下一发再升回、每发各 settle —— 来回装载
是主要浪费。批路径把 N 发收进**一条作业**，编排成"TE 一次、DiT 全程驻留、解码前只散一次、
settle 一次"。

## 2. 批路径编排（`core/batch.py` 的 `BatchRunner`）

与单发（`core/video.py`）共用同一套会话与家族钩子，只编排不同：

- **条件批**：条件角色（te / video_vae / audio_vae）装一次 → 逐条调家族 `condition` 钩子 →
  家族条件缓存（磁盘 embeds / 会话条件缓存）逐条写满 → 条件塔按 `te_residency` 落档一次。
- **采样批**：DiT 装一次、**全程驻留**（批内不散）→ 逐条 `prepare_streams + sample_streams`、
  潜变量落宿主 → LoRA / 插件批级 apply / release 一次。
- **解码批**：解码前 DiT 只散一次（`dit_residency`）→ VAE 装一次 → 逐条解码写盘；
  逐条出片判据独立（一败记 `error` 不砸整批）。
- **settle 一次**：批末尾统一交还缓存池，批内不发不清池。

逐段素材：`first_frames[]` / `last_frames[]`（逐发首尾帧）、`ref_images/ref_videos/ref_audios`
收扁平（全批共享）或嵌套（逐发组）。素材是媒体路径、**不进会话缓存键**（`session.cache_key`
只吃 family / 模型路径 / quant / attn / lora / plato_key），逐段换素材不逐出会话。
画幅 / 帧数批内一致是调用方纪律（故事板天然如此）。

契约：`BatchVideoRequest`（`prompts[]` 1..8，`prompt` 与 `prompts` 互斥）；作业 kind
`batch_video`；路由 `POST /engine/video/batch`。详见 `docs/engine_api.md`「批量出片」节。

## 3. 对比真机账：批 vs 逐发（同规模 3 发）

两侧各起独立冷会话引擎、不同提示词（避免 embeds 磁盘缓存串味）。量墙钟、settle 次数、
升回次数、磁盘装载次数。

| 轮次 | 路径 | 总墙钟 | settle | 升回总次数 | TE 磁盘装载 | DiT 磁盘装载 | 出片 |
|---|---|---|---|---|---|---|---|
| **带 Strata**（宿主内存有压力） | 逐发 ×3 | 121.79 s | 3 | 5 | 2 | 1 | 3/3 |
| | 批 ×1 | 59.26 s | 1 | 2 | 1 | 1 | 3/3 |
| | **省** | **−62.53 s（2.05×）** | −2 | −3 | −1 | 0 | — |
| **干净环境**（Strata 已关） | 逐发 ×3 | 131.26 s | 3 | 5 | 2 | 1 | 3/3 |
| | 批 ×1 | 51.55 s | 1 | 2 | 1 | 1 | 3/3 |
| | **省** | **−79.71 s（2.55×）** | −2 | −3 | −1 | 0 | — |

干净环境一轮的完整账本：`reports/Batch_vs_sequential.json`（verdict 全绿：
`batch_produced_all / seq_produced_all / batch_promotes_fewer / batch_settles_fewer` 皆 true）。
复跑：`scripts/harness/batch_vs_sequential.py`（GPU 窗口下 `gpu_window.py --provider=none` 包裹）。
带 Strata 一轮的账本被干净轮覆盖（同一落点），数字记于上表。

## 4. 关键真机账：RAM 闸逼 TE 重读，批路径免疫

**逐发路径下 TE 被磁盘重读，不是驻留政策卸的、也不全靠 Strata——是宿主内存容量逼的。**

逐发 job 1 装 DiT 那一步（干净环境、Strata 已关仍触发）：

```
host_ram role=dit physical_free_mib=15346 headroom_mib=-4652 paged=True tight=True
yield reason=host_ram_gate ram_freed_mib=25766 ram_recovered=true
residency role=te want=off mode=off freed_gib=25.26 pinned=False
```

机制：
- 驻留政策 `te_residency="cpu"`（`families/minimaxh3.py`）把 TE（**25.26 GiB**）pinned 常驻宿主
  内存——**政策本身不卸 TE**。
- 紧接着装 DiT（**20 GiB**）时宿主只剩 15 GiB（TE 25 + VAE 3 + 其它已占），DiT 放不下 →
  `paged` → `_host_ram_gate`（`core/session.py`）`yield_release("host_ram_gate")` 把 CPU 常驻的
  TE 放掉腾内存 → 下一发条件段只能**磁盘重读 TE**（实测 23.1 s / 14.1 s）。
- 关 Strata 只腾出它那 ~12 GiB；TE(25) + DiT(20) = 45 GiB 本身就顶穿宿主内存，**闸照触发**。
  这是 h3 大模型（大 TE + 大 DiT 都要宿主常驻）的**内生矛盾**，不是环境脏。

**批路径免疫**：条件批一次装 TE、三条 prompt 一遍编完，之后不再需要 TE 常驻；装 DiT 时宿主剩
21 GiB、`headroom +1584 paged=False` → **闸不触发**，TE 不必为给 DiT 腾内存而被放掉、更不必
逐发重读。批的"TE 一次"绕开了"TE 常驻 vs DiT 装载"的宿主内存争用——这是批编排在 h3 上的
真实价值，逐发路径则被 RAM 闸反复打回磁盘重读。

## 5. 判据

- 引擎 fast lane：**1174 passed**（新增 `tests/test_batch_video.py` 契约 20 条、
  `tests/test_batch_runner.py` 批编排 7 条；6 条 failed 为存量环境账——缺权重文件，
  `git stash` 对照确认与本次无关）。架构守卫 R1–R8 全过（`batch.py` 家族中立）。
- 宿主 vitest：**625 passed**（新增批作业展开、逐段素材回归；2 条 providers 失败为并发 flaky，
  单独跑 43/43 过）；typecheck 零错。
- GPU：批路径 3 发全出片（非平坦 / 静止 / 静音），`load_counts` / `promote_counts` /
  `settle_calls` 如 §3 表；GPU 窗口 PASS（rc=0）。

## 6. 产物

- `reports/Batch_vs_sequential.json`（干净轮完整账本）
- `scripts/harness/batch_vs_sequential.py`（对比脚本）、`scripts/harness/batch_video_smoke.py`（批冒烟）
- `reports/samples/Cmp_minimax_h3_*.mp4`（对比出片，运行时落点）
- 代码：`core/{batch,api,jobs,schema,server}.py`、`studio/host/.../{gen.ts,loop.ts}`