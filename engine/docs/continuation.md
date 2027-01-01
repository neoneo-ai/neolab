# 续接链（continue_from）

> 从 [`engine_api.md`](engine_api.md) 拆出的二级文档：`engine_api.md` 只留 HTTP / CLI 契约本身。
> 本文是中文主档；英文镜像在同目录 `<name>.en.md`。

### 续接链（`continue_from`，E1 锚点原语）

段与段之间真连续：上一段**尾部的潜变量行**作为干净前缀钉进下一段的条件行（前缀钉扎，
源端 ComfyUI 内核 v0.44.0 同构移植），而不是拿尾帧图当锚点硬贴。规格、判据与出局条件
见 [director-continuity-spike.md](director-continuity-spike.md)；这里只列请求面与账本。

- **记录**：一段产出的尾潜变量 + geometry/clock/identity 元数据，内容寻址（record id =
  媒体包哈希）—— 成片改名 / 移动 / remux 保 id，重编码失效。store 纪律：fp16 打包 +
  逐键最大绝对误差落账、非有限值拒存（`continuation_invalid`）、原子写、64 MiB 上限、
  LRU keep 64、读侧 fail-closed（None = tail 兜底）。根目录 `NEO_CONTINUATION_ROOT`
  （缺省随 registry 缓存同级 `continuations/`）。
- **读侧**：`continue_from` = 记录 id 或成片路径；`chain_mp4s` 沿记录 `prev` 指针回溯链头
  （缺记录 / 缺段 / 成环：走到哪算哪）。几何 / 时钟 / 身份校验同画布同帧率才放行。
  链限制（≤8 段、<10s 段 ≤4 段）住调用方，引擎只管单段续接。
- **能力位**：`capabilities.continuation`（H3 唯一）；越位 = `capability_unsupported`。
  家族侧另三道闸：`continuation_unsupported`（家族能力闸）/ `continuation_missing`
  （记录不存在 / 源文件不在盘上）/ `continuation_invalid`（记录缺潜变量网格）。
- **写侧**：mp4 写成功后家族钩子 `save_continuation` → `metrics.continuation_record`
  （记录 id / 路径 / `chain_full`）；失败只 warning + `metrics.continuation_record_error`，
  不砸作业（记录是缓存副产物，缺记录下一段走 tail 兜底）。
- **链全片**：续接发写侧按链序拼 `<stem>.chain.mp4`（一趟重编码），是一等产物进 artifacts。
- **查询**：`GET /engine/continuation/record?name=` → `{record_id}`（成片名 → 记录 id；
  `null` = 没记录 / 已逐出 —— Web 据此不摆死按钮；引擎重启不影响，记录在盘上）。
