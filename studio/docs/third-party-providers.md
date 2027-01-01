> **中文**（本文，主档）· **English**: [third-party-providers.en.md](third-party-providers.en.md)

# 第三方引擎提供方（tela / ComfyUI）

Studio 的引擎提供方缝（P2 双家）：一次生成作业**显式选** provider —— `neolab`（缺省，自研引擎）/
`tela` / `comfyui`。**永不自动路由**：自动降级 / 自动换 provider 违反「不静默降级」铁律；
provider 不可用 = 显式失败码上屏（`provider_unavailable` / `provider_job_failed` /
`provider_response_invalid` / `provider_asset_missing` / `provider_busy`）。

> 2026-12-16 改名：旧名 `inhouse` 统一为 `neolab`（与引擎包名同源）。落盘旧值
> （任务行 provider 列 / 请求体 / gen-memory 存档）经 `normalizeProviderId` 显式认回
> （`inhouse` → `neolab` 唯一出口）；认不出的照旧显式 `provider_unknown`。

## 接入形态

| 家 | 形态 | 接入方式 | 端口 |
| --- | --- | --- | --- |
| neolab | 缺省 | 现成 `/engine/*` 代理（引擎 HTTP 子进程） | 18866+ 顺延 |
| tela | CLI 一次性（缺省）/ serve 常驻 | 子进程 `tela render` / 客户端连 `tela serve` | serve 18890+ 顺延 |
| ComfyUI | 只客户端连用户实例 | `/api/prompt` + `/api/history_v2` + `/api/view` + `/api/interrupt` | 用户实例 8188（**永不 bind**） |

## 许可红线（三家统一口径）

1. 第三方 provider = 独立进程 / HTTP 服务；neolab **零 import、零源码复制、零随包分发**
   （不 vendor 二进制、不自动下载）。
2. provider = 文档化的**用户自装前置条件**（tela：`install.ps1`；ComfyUI：用户既有整合包/启动器）。
3. tela BUSL-1.1：个人/非商业或营收 < USD 1M 允许生产使用，2030-12-07 转 Apache-2.0 ——
   本机个人用途在 grant 内；若未来 Studio 商业化分发，需复核 grant 条款或让用户自装自理。
4. ComfyUI GPL-3.0：HTTP 客户端连接不构成衍生；custom nodes 许可 = 用户安装面责任，文档声明；
   workflow 来自第三方 = 任意节点执行面，分发场景须声明。
5. 先例锚点：`engine/docs/plato_keys.md`（借 tela 思路不抄源码）、
   `engine/vendor/comfyui_vdn_h3/VENDOR.md`（Apache-2.0 子集 + sha256 对账）。

## 降级语义（不假数）

provider 作业无 neolab 的 metrics / 出处内嵌 / 确定性自检 / 会话账 —— 任务卡
`provider` 列显式标注（neolab 缺省），`request._degraded` 列降级项
（`metrics` / `provenance` / `determinism` / `session_ledger`），上屏可查。

## 错误标识（2026-12-14）

外部 provider 返回的错误全链路带引擎标识，排查时一眼认得出是哪家：

- **错误信封**：`{"error":{"code","message","provider"}}` —— `provider` 字段写着
  `tela` / `comfyui`（`sendErr` 的 extra；码本身不变，文档化的五个失败码照旧）。
- **错误文案**：缺家名就补 `[tela]` / `[comfyui]` 前缀（`providerTaggedText`；文案已含家名
  不重复前缀）—— 任务卡、监控页、toast 都原样上屏，标识跟着文案走。
- **作业失败明细**：ComfyUI 的 `status_str` 只会说「error」，`comfyFailureText` 从
  `status.messages` 尽力捞 `exception_message` / `message` 明细；tela CLI 的失败照旧带
  stderr 里的 OOM / 报错行（`telaFailureError`）。
- **落库**：外部作业失败落任务历史时带 `code=provider_job_failed`，错误文案含家名 ——
  监控页「近期作业」的提供方列与错误码列据此对得上。
- **诊断日志**：provider 的探测失败 / 提交被拒 / 轮询失败 / 作业失败 / 取消都进宿主
  诊断日志环（监控页「日志」面板，`source` = provider id；落盘 `<数据根>/logs/studio.log`）。

## 健康漂移账（2027-01-01）

借鉴 Agent-Reach 的渠道健康 tier 模型：「上次还好现在坏了」比「一直不好」更值得响。
单腿探测一份共用（`core/providers/health.ts` 的 `probeLeg`）——providers 路由行生成、
能力面（`GET /studio/features`）、巡检三处吃同一份，不抄第二份；映射表吃现成探测结果
（引擎句柄三态 / 适配器 probe / 管理腿 proc 状态），不新造判据。

- **状态五枚**：`ok` / `missing` / `broken` / `not_started` / `unknown`。
  - neolab：`engineHandle.ready` → ok；unavailable 带码 → broken；starting → unknown（不记抖动）。
  - tela cli：exe 缺 → missing；在 → ok。
  - tela serve：proc 未跑 → not_started；跑了但探针失败 → broken；就绪 → ok。
  - comfyui：exe 未设且探不通 → missing；管理腿 proc 未跑 → not_started；应答报错 → broken；200 → ok。
  - 读不出 / 异常 → unknown（**不入变化账、不覆盖上一已知态** —— 防抖动刷屏）。
- **状态真源** `<数据根>/cache/provider_health.json`：每腿一行 `{state, code, message, ts}`。
- **变化账** `<数据根>/logs/provider-changes.jsonl`：只在 state **变化**时追加
  `{ts, leg, from, to, code, message}`；恢复（broken→ok）也记。读侧
  `GET /studio/providers/changes`（新在前 + limit/offset 分页，形状照 `/studio/agent/audit`；
  坏行跳过计 skipped）。`GET /studio/providers` 尾部带 `changes`（最近若干条）。
- **巡检范围 = 配置过的家**（「配置过 = 被选」）：neolab 恒在（缺省家）∪
  tela（`tela_exe` 非空或 `tela_mode=serve`）∪ comfyui（`comfyui_base_url` 或 `comfyui_exe`
  非空）。**没配置的家永不探、永不入账、永不出日志**（无关日志的根）。配置热生效：
  30s 巡检（`HEALTH_PROBE_MS`，代码常量）每轮现读设置，改动下一轮就换集。
- **腿离开集合**（用户清掉配置）= 静默摘账：删状态条目、不记变化、不出日志
  （用户自己的动作不是漂移）；腿新进入集合 = 按冷启动建基线（首发不报漂移）。
- **冷启动**：状态文件缺 = 建基线不报漂移；坏文件 = 回落重建 + warn 一次（不静默）。
- 写失败只 warn 不带崩（账不是巡检的成功判据）。

## GPU 纪律（P2.5 政策位）

同卡不并发两 provider 重作业：外部作业在途时新外部提交**显式拒**（409 `provider_busy`），
不做隐形排队；neolab 不参与该闸（引擎自有预算与流式）。门禁读数口径不变
（`torch.cuda.mem_get_info` 实测余量，`nvidia-smi` 仅附注）。

## 端口纪律

- 8188 / 8191 **永不 bind**（原版 ComfyUI 与原版 Neo-Studio 桌面服务）；8188 = 用户管理的
  ComfyUI，provider 只作客户端连接。
- tela serve 用宿主端口段 18890+（避开引擎 18866+ 与 Studio 8765）。
- 台架临时实例（A/B 对账用）走 8195 段，跑完即收。

## 资产口径

模型路径唯一真源仍是模型根（R6，`NEO_MODEL_ROOT` 默认 `F:\models`）；适配器把角色解析成
**绝对路径**喂给外部引擎（tela 必须 —— 裸名解析平面一层不递归；ComfyUI 经
`extra_model_paths` 天然同源）。缺件 = 显式拒（`provider_asset_missing`），不静默挑别的件、
不自动取件（生成永不自动取件纪律）。

## 边界复核记录（Phase 1 T2.3）

- 不 import ComfyUI 运行时：引擎核心 R2 守卫（`test_no_comfy_import.py`）未触碰；
  Studio 侧 provider 适配器只发 HTTP，零 import。
- 不写 `custom_nodes`：本项目无插件形态，ComfyUI 腿只连用户实例。
- 端口不重叠：见上；临时实例跑完收进程树（`taskkill /T /F`）。
- 证据账：`engine/reports/comfyui-provider/evaluation.md`、`engine/reports/tela/evaluation.md`。
