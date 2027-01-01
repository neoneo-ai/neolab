> **中文**（本文，主档）· **English**: [web.en.md](web.en.md)

# Web 端

**同一份前端构建，两种打开方式**：桌面壳的 WebView2 与浏览器打的是同一个 Node 宿主服务
（`host/`，阶段 2 起；旧 aiohttp 服务栈已退役）。不做第二套 Web 代码。

## 直连

一键起（构建 + 起服务 + 回 URL）：`pwsh -File scripts\dev-web.ps1`，逐条见 [README](../README.md)
的「一键启动（Web 端）」。手动等价就是这一发：

```
node host\dist\host.js --port 8765
→ 浏览器打开 http://127.0.0.1:8765/
```

前端资源由宿主静态插件（`host/src/plugins/static.ts`）托管 `web/dist`；`/engine/*` 与 `/studio/*` 同源，无跨域、无代理。

## 局域网监听

- 设置项 `listen`：`仅本机`（默认，只绑 127.0.0.1）/ `全部网卡 0.0.0.0` / 指定网卡 IP。
- 只绑某块网卡时**回环一起带上**：桌面壳跳的是 `127.0.0.1`，不带回环的话本机窗口打不开。
- 放开监听 = 这台机器对局域网敞开。鉴权走 handoff token（见 [engine_gaps.md](engine_gaps.md) 第 5 项）：
  非回环对端必须带 token，回环放行。
- 静态资源响应带 `no-store`（与桌面端一致），避免旧 JS 被缓存端出来和新模块拼成 ES 模块图后
  链接错误、整页只剩顶栏（原版踩过这条坑）。

## 手机配对

- 设置页给二维码与配对链接：`http://<局域网 IP>:<端口>/pair?token=<一次性令牌>`。
- 手机扫码即在浏览器里验证令牌，成功后给 `http://<局域网 IP>:<端口>/` 入口。手机侧不装任何东西。
- 令牌 5 分钟过期，面板倒计时到零自动换码；出码地址按私网档位排序（192.168 → 10 → 172.16/12），
  名字带 `vEthernet` / `Hyper-WSL` / `Loopback` 的虚拟网卡压到最后，169.254 链路本地与公网地址不出码。
- 二维码前端现场生成（QR Model 2 字节模式 + 纠错 L + 掩码选优），不引第三方库。

## 窄屏档

两档媒体查询，只在窄屏/触摸档生效，桌面窗口一条都不吃：

- `max-width: 720px`：六页全单列，页内不出横向滚动。
- `(hover: none) and (pointer: coarse)`：44px 触摸目标、输入框 16px、平时靠悬停显形的控件在触摸设备上常驻。
- 刘海与圆角走 `viewport-fit=cover` + `env(safe-area-inset-*)`，钉在页底的「生成」钮不被手势条压住。

## 数据读取的共用缓存（2026-12-03）

- **模型库清单只有一份缓存**：`web/src/lib/model-cache.ts`（TTL 30 s 与后端 `listing_cached` 同口气、
  在飞去重、lite 与全量各占一格、写侧作废后在飞的那一发结果不落盘）。`composer.ts`（生成页 / 出片页 /
  画布生成节点）与首页卡片弹窗都吃它；`views/models.ts` 只保留页面自己那一份渲染用快照，写侧动作
  （清签名重扫 / 刷新 / 补齐落位）一律 `invalidateModelLibrary()`。
  **页面里再写一份清单缓存 = 判据红**（`m18-model-cache.test.mjs` 扫源码）。
- 接口口径：`engine.modelsLibrary(lite)` → `/studio/models` 或 `/studio/models?lite=1`；
  lite 只出挑候选要用的字段（后端跳过家族汇总与计数）。
- 预热：`main.ts` 在引擎在线时 `warmModelLibrary()`；`views/home.ts` 进编辑态、`lib/home-editor.ts`
  开卡片弹窗时也预热。首屏的模型候选因此不等那一发扫描。
- **进页那句「扫描中…」只是占位符**：`views/models.ts` 在清单到手之后 `scanning.remove()` 把它摘掉——
  `draw()` 只清 `groups`，占位符不会自清，留着就是「模型库一直显示扫描中」（底下的九百行早已铺好）。
- **家族 = 引擎签名**（2026-12-03 收口）：手动「目录设置」窗整层删除（目录 / 名称 / 单文件规则、
  「自动认家族」开关、`data/configs/model_families.json` 停读停写），模型页顶栏那颗钮是
  「家族识别」窗 —— 说引擎认出几条、认不出的码逐条计数，放着唯一那两发（重扫认不出的签名 /
  全清签名重扫按两下）。口径与真机数字见 [models-library.md](models-library.md)。

- 判据：`web/tests/js/m18-model-cache.test.mjs`（缓存语义）+ `m8-home.test.mjs` / `m16-models.test.mjs`
  的页面契约。口径与实测数字见 [architecture.md](architecture.md) 与 [dev.md](dev.md)。

## 生成页的结果区（2026-12-04）

出图 / 出片页的结果区 = 舞台里那一叠成片卡（`composer.genPage` 的 `.ns-gen-stage`，卡插在结果条之前）。
口径三条，判据在 `web/src/lib/job-stream.ts`：

- **收口吃带产物的那一份事件**：壳的 SSE 在终态那一拍**先发 `progress` 再发 `final`**
  （`host/src/plugins/engine_proxy.ts` 的作业事件流，参照实现是旧 `app/neostudio/stream.py`）。页面（`views/image.ts` / `views/video.ts`）认事件名：
  `progress` 报成功却没带产物 = 不收口，等 `final`；带了产物立刻收口；`final` / `timeout` 一律收口，
  收口时事件没有产物就补一发 `engine.job(id)` 取全快照兜底。
  壳侧配套：`_snapshot_fields` 投 `progress` 时带 `artifacts`（只在终态有，载荷不因此变大）——
  少了这一条，页面只会拿到「已完成 · 0 张」+ 空舞台，图在库与队列面板里躺着。
- **结果区留最近 7 发**（`RESULT_BATCH_LIMIT`）：新的一发进来把最旧那一发整批发摘掉（卡一起收）；
  「摆到画布」交的是**最上沿那一发**（最新一发），删掉一张时那一发空了就整发从档里收掉。
- **打开页面先恢复最近几发**：起手读 `/studio/tasks`（落点 `page=image` / `video`），
  只铺成功的、成片还在盘上的（`missing` 行不摆破图），细注吃历史行里的家族 / 宽高 / 种子；
  本次会话已经跑过一发就不再恢复（恢复的卡不压在正在跑的这一发底下）。服务不可达就安静空着。

判据：`host/tests/engine_link.test.ts`（载荷口径；旧参照是 `app/tests/test_stream_events.py`）+ `web/tests/js/m16-models.test.mjs`
（事件收口 / 产物出处 / 滚动档 / 历史恢复 / 两页接线）+ `m10-canvas.test.mjs`（结果条与「摆到画布」）。

## 生成页记住最近用的家族与参数（2026-12-05）

出图 / 出片页起手不再落回出厂档：这一页**最近用过的那一发**（家族 + 各角色权重 + LoRA + 尺寸 / 步数 /
CFG / 种子 / shift / 采样核 / 调度器 / 注意力 / DiT 档 / 负向提示，出片另有 fps / 时长 / TAE / 放大 /
音轨 / 锚点噪声）本机存一份，重开页面钉回面板。

- **形状 = `GenParamSeed` 的白名单子集**（`web/src/lib/gen-memory.ts`）：与画布节点 `metadata.params`、
  首页参数预设三处同一形状；认不出的键整颗丢、数值认不出丢这一格（种子 0 = 不固定要留住）。
  存储口可注入（页面吃 `localStorage`，判据吃内存表）：键是 `neo_studio_gen.image` / `.video` 两格，
  两页互不顶掉。
- **家族吃这一页的闸门**：存的家族不在这一页吃得下的那一叠里（引擎换了家族表、这家没验收 t2i）
  整发不铺 —— 拿 A 家的档喂 B 家是内核显式拒的（`family_not_for_page`），宁落出厂档。
- **预设深链优先**：首页参数卡点进来的 `?preset=<id>` 是显式意图，压过最近一档；两者都不吃时按出厂铺。
- **钉回要跑在家族出厂档之后**（`composer.applyStoredValues`）：`genParamChips({seed})` 在构造末尾会按
  家族声明重铺 shift / 采样核 / 调度器 / DiT 档 / fps / 锚点噪声，存过的这几格在它之后钉才钉得住；
  选择档只认这一家此刻列得出来的那一格（`sampler_not_allowed` / `quant_file_mismatch` 是内核显式拒的）。
  首页预设的 `applyGenPreset` 也吃这一发（旧版只钉 DiT 档）。
- **写档口径**：面板里逐格改动攒 400 ms 落一次盘（在负向提示里打字不逐键写 localStorage）；
  提交那一发立刻落档并撤掉在飞的计时；空的一发不覆盖旧档。读不到（没存过 / 存坏 / 隐私模式抛）
  一律 null，参数照出厂档铺，不编一发假的。
- 画布生成节点同一件：节点重铺时 `applyStoredValues` 把 `metadata.params` 整份钉回，「参数随画布落盘」
  落得住全。

判据：`web/tests/js/m19-gen-memory.test.mjs`（白名单形状 / 两页分格 / 家族闸门 / 读不到落 null /
攒档与提交落档 / 两页与画布接线 / 出厂档之后钉回）。



## 出图页结果区点开大图（2026-12-05）

结果区那一张成图**点画面就开灯箱**，与队列里缩略图那一发同一件（`lib/lightbox.ts`）：滚轮缩放 0.5–5x、
放大后拖拽平移、`F` 全屏、`Esc` 关窗、点空白收窗。灯箱吃的是「结果区现在这一叠」（`flattenBatches`，
新在前），从点开的那一张起，`←/→` 在最近几发里走 —— 不用收窗再点下一张。

- **看片形态 `bare`**：灯箱那圈卡框整圈摘掉 —— 1px 边框、卡底、卡影、内边距、圆角与内层媒体区那一片
  灰底全去，图直接落在深色遮罩上；尺寸放开一档（96vw / 94vh）。`:not(.fullscreen-mode)` 让 `F` 全屏
  那一条（100vw × 100vh）压得住这一发的尺寸。队列 / 素材库 / 提示词库那几处的灯箱形态不受影响。
- **`composer.resultCard` 的 `onOpenDetail`**：给了才让画面可点（class `ns-gen-artifact-open` = `zoom-in`
  光标 + title 说清点下去是什么）。出片页不吃这一发：播放器自带控件与全屏，那一发点下去是要播、拖进度条。
- 卡上的「打开」（浏览器直链）与「摆到画布 / 目录 / 删掉」三枚动作原样不动。

判据：`web/tests/js/m20-result-lightbox.test.mjs`（`bare` 一档 / 卡框整圈摘掉 / 尺寸不压 `F` 全屏 /
缩放口径不动 / 单例 / `onOpenDetail` 接线 / 出片页不吃 / 三枚动作与直链不动 / 新句有英文 / 闸清单）。

## 监控页（2026-12-04）

顶栏最右一组（系统）多了一页 `#/monitor`：**引擎 / 显存 / 驻留 / 逐段耗时 / 近期作业**。
信息架构照 Strata 的 Monitor（Strata 项目 `app/host/src/screens/Monitor.tsx`）——
状态条 + 读数卡 + 三块表；数据面换成本引擎的契约，**不引第二套 UI 框架**（仍是 `views/*.ts` + `el()`）。

- **数据面五条**：`/studio/telemetry`（本轮新增：`nvidia-smi` 采集 —— Node 侧 NVML 腿恒 null，逐卡
  util / 显存 / 温度 / 功耗 / 风扇 / 时钟 / PCIe 当前与上限）、`/engine/health`（device / cuda /
  空闲显存 / `session.loaded` 驻留账）、`/engine/jobs`（实时队列 + `metrics`）、`/studio/tasks`
  （持久历史：引擎停着也读得到）、`/studio/logs`（2026-12-14 新增：诊断日志环的最近 N 条 + 落盘路径）。
- **服务端采集**（`host/src/core/sysinfo.ts`；旧参照是 `app/neostudio/sysinfo.py`）：`gpuReadings()` = NVML → `nvidia-smi` → `unavailable`，
  **Node 侧 NVML 腿恒 null**（无绑定，Python 独有；参照实现的 .venv 实测也没装 pynvml，两边实际都落 `nvidia-smi` 子进程，读数同源同形）；
  **逐字段 try**（老卡没有风扇 / 功耗只丢那一格）；`telemetryPayload()` 同响应带内存/显存两条汇总，
  与 `/studio/memory` 同一单位口径。**CPU 利用率**参照实现是差分口径（Windows `GetSystemTimes`、
  Linux `/proc/stat` 累计计数取两次差）—— **Node 无内置系统级 CPU 时间 API，这一腿恒 null**
  （记账差异：`cpu_util_pct` / `cpu_cores` 给 null，前端按「读不出」把那一格收起）。
  `nvidia-smi` 走异步 `execFile`（不阻塞事件循环，SSE 进度流照走）；
  `/studio/memory` 的键集**不动**（队列面板与它的判据都吃那一份）。
- **读数卡**：显存 / GPU 利用率 / 温度 / 功耗 / 风扇时钟 / PCIe（当前与上限）/ **CPU** / 内存 / 作业步速 ——
  九张卡各带一条 60 点 spark；CPU 那格的副读数是逻辑核数（`/studio/telemetry` 的 `cpu_cores`）。
- **驻留账的说法**（别把引擎黑话原样上屏）：`驻留位置` 里 `vram` / `cpu` / `off` 分别写成
  **GPU 显存 / 主机内存 / 已卸**，引擎没给落档、但还在会话里的角色写 **随会话常驻**（悬停说明它是
  非政策角色）；`占用` = 该角色的常驻字节（不是配额）；`装载 / 升回` 是本会话累计次数
  （升回 = 从主机内存搬回 GPU）。脚注里 `GPU 峰值` 是这一发的 CUDA 峰值、`主机 pinned 影子` 是落 CPU
  角色那块页锁定缓冲（升回时不用重新读盘）。
- **两轴驻留与 K 信息（2026-12-23）**：住哪从引擎账推导、不猜 —— `residency`（vram/cpu/off）优先；
  没落档的角色看 `<role>_load_mode`：`block_stream` = 块组住宿主内存、标 **流式**；
  `partial_stream(K/N)` = K 块在卡余块流式、行上明写 **常驻 K/N**；两者都没有 = 随会话常驻，
  实时会话按会话设备定（装载落在会话设备上）。脚注多 **卡上驻留 / 主机驻留** 两轴合计 ——
  partial 角色不拆字节、不进这两轴（它的 K/N 在行上明账）。历史回填同源：引擎 `timings.jsonl`
  同步追加 `residency` / `load_modes` / `blocks` 三键（`timing_log._residency_projection`），
  老账本行没有这三键就空着，不编。
- **资源占用大户（2026-12-23）**：满幅面板（显存 / 内存两轴并排两栏，窄屏回单列） —— 本地占用显存与
  主机内存最大的几枚进程（`/studio/processes`，host `sysinfo.processesPayload`）：内存轴 =
  `tasklist` 工作集（K → MiB 取整）；显存轴 = `GPU Process Memory(*)\Dedicated Usage`
  性能计数器（**WDDM 视图、图形进程也在内**），读不到退 `nvidia-smi --query-compute-apps`
  （只 CUDA 计算进程，且部分驱动报 `[N/A]`）；两轴来源各自明账（脚注上屏）；
  各只前 3 枚（`host` 侧 `PROC_LIMIT` 一处收口）；3s 复用缓存（子进程不必每拍都起）；
  读不到 = 空表，不编数。
- **采样口径**：3s 一发；`document.visibilityState === "hidden"` 不采；离开页面（`neo:page-leave`）
  立刻停表（与 `views/models.ts` 取件轮询、`queue-panel.ts` 显存轮询同一条生命周期）。
  历史 60 点（3 分钟）只画 spark；缺口（读不到）断开不连。
- **宽屏**：满幅（`width: 100%`，不再钉 1240px 的窄柱）；大窗档 ≥1400px 卡片下限放到 200px、
  两块表并排各占一半；超宽档 ≥1900px 九张卡正好一行、主值与 spark 放大一档。窄屏仍是
  720px 单列（≤720 那条媒体查询排在最后，压得住宽档）。
- **逐段计时（引擎侧）**：引擎阶段机在边界打 span（`metrics.spans`：装载三段 / condition /
  release.te / lora.apply / sampling / release.dit / trim.pool / decode），比
  `metrics.stage_seconds` 多出「释放角色 / 清缓存池」两段以前藏在残差里的时间；面板优先吃 span，
   老 sidecar 没有 `spans` 时退回 `stage_seconds`。**面板只上屏 1 秒以上的段**
   （`STAGE_MIN_SECONDS`，短段不用怎么关注；合计仍按全账算 —— 藏行不藏账，面板说明里写明）。
   每发作业另落一行 `<out_root>/timings.jsonl`（`NEO_TIMING_LOG` 可改），
   面板把 `metrics.timing_log` 的路径原样显示出来 —— 复盘用 jq/pandas 读。
- **近期作业表 = 速度 + 四段墙钟**：列是 `采样秒/步`（**只按采样段**：完成的吃
  `metrics.mean_step_seconds`；运行中先吃引擎即时账 —— 引擎在跑动期间把部分账拷进作业快照，
  `step_seconds` 一步完成即追加、`mean_step_seconds` 同步累计（`api._publish_live` /
  `_progress_cb`），快照没到账才退页面订 SSE 取 `stage="denoise"` 首末两拍折算；
  不拿含装载的墙钟冒充）与 `装载 / 条件编码 / 采样 / 解码` 四段（`phases`：装载 = DiT +
  条件件两段装载，**解码件的装载算「解码」**；采样 = 整段 `sampling`，老 sidecar 退回
  `sampling` + 逐 `stepN` 之和）—— 运行中四段同样吃即时账的 `stage_seconds` / `spans`，
  一段完成即上屏，不等上一发跑完。历史行不落 metrics，服务端按 job id 从引擎 `timings.jsonl`
  回填 `mean_step_seconds / phases / peak_bytes / wall_seconds`（`host/src/core/timing_ledger.ts`，吃
  `(mtime,size)` 缓存）—— 账本里没有那一发就整格 `—`，不编数。
- **日志面板（2026-12-14）**：近期作业之下多一整幅「日志」—— `GET /studio/logs?tail=N` 读的是
  宿主诊断日志环（`host/src/core/diag_log.ts`：内存 500 条 + 落盘 `<数据根>/logs/studio.log`，
  超 2 MB 掐头留尾）。进环的三股：引擎子进程 stderr（`engine_link` 逐行喂，档位按报错特征判）、
  外部 provider 的错误与作业失败 / 取消（providers 路由）、引擎链接生命周期（就绪 / 退出 / 失败）。
  面板时间序铺（新的在底、滚动粘性：翻旧行不被下一拍拽回）、档位着色（error 红 / warn 黄），
  脚注给落盘路径，标题行带「打开日志目录」钮。**每条日志的 `source` 就是引擎标识**
  （engine / tela / comfyui / host）—— 错误认得出是哪家。
- **近期作业表多一列「提供方」（2026-12-14）**：`provider`（neolab / tela / comfyui；
  实时引擎作业与旧历史行没这枚 = neolab，`providerOf` 同口径）。配套地，外部 provider 的错误
  全链路带引擎标识：错误信封多 `provider` 字段（`sendErr` 的 extra）、文案缺家名补 `[tela]` 一类
  前缀（`providerTaggedText`，含家名不重复）、ComfyUI 作业失败从 `status.messages` 捞明细
  （`comfyFailureText`，不再只有一句「error」）、失败作业落库带 `code=provider_job_failed`。
- **明账不编数**：任一读数读不到就是 `—`，卡面上 `data-level` 只按 60% / 85%（显存/内存，阈值只有
  `tasks-view.memLevelClass` 一份）与 80 / 90 °C（温度）变色；`采集源` 徽标写着这一发走的是
  `nvml` / `nvidia-smi` / `unavailable`。卸载模型报的是**清理前后显存差值**（读得出差值才报）。

判据：`web/tests/js/monitor.test.mjs`（聚合口径 / spark 几何 / 读数归一 / 驻留与历史回填 / 溢页与让卡明账 /
分阶段与 span（含 step 合并）/ 步速 / 作业表（含提供方列）/ 日志面板接线 / 重启入口 / 状态与来源 /
摘要 / 注册表与路由接线 / 生命周期 / 阈值单源 / 字典），后端 `host/tests/sysinfo.test.ts`（NVML 逐字段缺读、smi 解析与失败口径、三级显存兜底、响应体形状）、
`host/tests/diag_log.test.ts`（环上限 / 落盘格式 / `/studio/logs` 路由）、`host/tests/providers.test.ts`
（`providerTaggedText` / `comfyFailureText` / 错误信封带 `provider`）。

