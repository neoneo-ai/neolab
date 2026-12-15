# Phase 1/2 端到端验证（serve 路径，2026-12-15）

> 目的：验证 Phase 1（pin 预算）+ Phase 2（宿主 RAM 决策 / 不可变 / 遥测增补）的接线在**真实服务路径**
> （前端经宿主代理走的同一条：`POST /engine/video/generate` → 轮询 `/engine/jobs/{id}`）上端到端工作，
> 且无回归。顺序按用户修正：**先拉起 `neolab serve`（lazy，启动 GPU-free，不需窗口），只在发请求时开 GPU 窗口**。
> 驱动 `scripts/spike/e2e_orchestrate.py` + `scripts/spike/e2e_request.py`（spike，gitignore）；
> 原始账 `%TEMP%\kilo\e2e_serve\`（e2e_metrics.json / gpu_window.json / serve.log / telemetry.jsonl / 视频）。

## 执行

- `neolab serve --port 8765 --device cuda --out <e2e>`（`NEO_VRAM_TELEMETRY=1`）→ TCP 就绪探针（**不用 /health**——它建 CUDA 上下文）。
- `gpu_window.py --mode=unload --min-free-mib=20000 --hold-down --settle-ram-gb=55 --dirty-above-mib=24400` 包裹 CLI 客户端请求（864x480x73f / 20 步 / int8 / flex，= Phase 0 生产档）。
- 窗口干净：host 可用最低 25.52 GB、nvidia-smi used 最高 23366 < 脏线 24400、hold-down 16 次全 `not loaded`（Strata 全程没回卡）、`errors=[]`。窗口 PASS rc=0。

## 验证结果（作业 rc=0，wall 89.0 s，mean_step 2.096 s，K=50/52）

| 阶段 | 落账 | 实测 |
|---|---|---|
| **Phase 1** pin 预算 | `dit_pin_accounting` | pinned_bytes=**1.44 GiB**、degraded_blocks=**0**、bound_limit=null；limits 快照 nonlocal_free=**74638 MiB**（真实 DXGI 预算，Phase 0 结论在 serve 路径复现）；binding=physical |
| **Phase 2-1** 宿主 RAM | `stream_decisions.dit` host 字段 | host_free=46356、host_floor=4792、**host_tight=False、host_fail=False**（判据落账、无误报） |
| **Phase 2-2** 不可变 | `model_identities`（session.info） | 全 4 角色捕获 5 元组身份 + 内容指纹（dit size=20970379616 ≈19.5 GiB、te/video_vae/audio_vae 各一） |
| **Phase 2-3** 遥测增补 | telemetry 窗口 | `stream_decisions`=True + `pin_accounting`=True 增补进 L7 窗口；samples=165 |

## 无回归（对齐 Phase 0 生产档）

driver free min **697** MiB（Phase 0 同腿 708）、WDDM local 峰 21206 / 预算 21885 / **over_budget=0**、
WDDM nonlocal 峰 1280 / 预算 75918、host commit/phys min 20074/26094、进程 WS 峰 **51299 MiB**（TE 物化峰，
Phase 0 ~50 GiB 一致）、`errors=[]`。→ serve 路径与 CLI 本地路径行为一致，Phase 1/2 改动零回归。

## 边界与结论

- **帧逐位同**（搬运源变化不改张量值）由 Phase 0 验证（K=50 同步 vs K=21 预取 mp4 sha256 逐位同）；本 E2E 用生产档（K=50 同步）验证 serve 路径接线，不重复逐位判据。
- **Tier C**（serve 路径透传 + 无回归）由本 E2E 覆盖；**挤压降级**（degraded_blocks>0、pageable 退让）由 Phase 1 Tier A 覆盖（生产档 pin 1.44 GiB 远未触限额，degraded=0 是预期的透传）。
- Strata 于窗口后自恢复（vram_free 948、expert_cache 11502、idle），无需干预。
- **结论：Phase 1/2 在真实服务路径端到端工作，判据落账齐全，零回归。**