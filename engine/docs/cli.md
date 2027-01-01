# 引擎命令行参数面

> 从 [`engine_api.md`](engine_api.md) 拆出的二级文档：`engine_api.md` 只留 HTTP / CLI 契约本身。
> 本文是中文主档；英文镜像在同目录 `<name>.en.md`。

### 参数面（flag 与请求体是同一份契约字段）

- 请求体打底腿（三选一，**互斥**）：`--from 产物`（产物内嵌的出处，见「出处内嵌」）、
  `--request body.json`（`-` = stdin）、`--request-json '{…}'`；逐字段 flag 覆盖任何打底腿
  （**flag 是显式意图**）。CLI 在入队前先过一遍 `schema.from_dict`，
  本地/客户端两条传输腿共用同一份执法（客户端模式不发垃圾）。
- 生成通用：`--prompt` `--negative` `--family` `--size 1024x576` `--seed` `--steps` `--cfg`
  `--sampler` `--scheduler` `--shift` `--model 角色=名`（可重复）`--lora 路径[:强度]`（可重复，
  按**最后一个**冒号切强度，Windows 盘符不碎）`--out-prefix` `--out-name` `--quant` `--check-determinism`。
- `--dit` `--te` `--vae` 是**公共角色简写位**，等价 `--model 角色=路径`；两处同写同一角色时
  **简写位赢**。家族专有角色（`video_vae` `audio_vae` `tae` `upscaler` `first_frame_vae` `adapter`
  `vdn_stage`）没有简写位，一律走 `--model`；合法角色看该家族 `manifest` 的 `roles`，越角色表 =
  引擎侧显式拒（`model_role_unknown`）。`vdn_stage` 是**目录角色**（解析对象 = 官方发布目录，
  `resolve_model` 收 is_dir；相对名只在角色目录直挂候选里找）。
- 出图与出片共有：`--attn`（注意力实现，合法值看该家族 `attn_modes`）、
  `--step-cache` / `--step-cache-threshold`（TeaCache 步间缓存，合法值看该家族
  `step_cache_modes`；阈值 0 = 落家族默认档）。
   出图另有：`--ref`（可重复）`--ref-method` `--ref-resolution` `--residency`
   `--dit-residency`。出片另有：`--frames` `--fps` `--tae` `--upscale` `--two-pass`
   （两遍精修，需 `capabilities.two_pass`；v1 路线 `simple` / 首遍 8 步 / 目标画布 %64，
   路线执法住家族 `check_two_pass_route`）`--no-audio`
  `--first-frame` `--last-frame` `--keyframe-noise` `--ref-image/--ref-video/--ref-audio`（各自可重复）、
  `--plato-key`（Plato Keys donor TE 投影标定 key；需家族验收 `plato_keys` 能力位，
  口径见 `docs/plato_keys.md`）。
  子命令只声明自己契约里存在的字段（出片侧没有 `--residency`/`--dit-residency`：
  `VideoRequest` 没这两字段；出图侧没有 `--plato-key`：`GenerateRequest` 没这字段）。
- 运行控制：`--timeout`（秒，0 = 不限；**吃整发墙钟**，含排队与装载）`--poll` `--progress`
  `--detach`（需 `--base-url`）`--dry-run`（本地解析 + 校验，不入队不占显存）`--brief` `--pretty`
  `--traceback`；本地另有 `--device auto|cuda|cpu`（auto = 看 `torch.cuda.is_available()`）
  `--out <产物根>`；客户端另有 `--base-url` `--header K=V`（可重复）`--http-timeout`。
- `--sim-vram-mib N`（仅 `image` / `video` / `plan`，仅本地）：模拟显存容量验证旋钮
  `NEO_VRAM_SIM_MIB` 的 CLI 显式参数 —— 优先级 = **显式参数 > env > 未设**；不进请求契约
  （客户端模式显式拒 `sim_vram_local_only`；serve 场景继续用 env）。语义与口径见
  「会话复用」节（used 守恒钳制、只模拟决策不模拟物理、非法值 `residency_unsupported` 显式失败）。
- `plan` 子命令：请求面与 `image` / `video` 同（图/片 flag 并集，kind 走位置参缺省 `image`，
  跨 kind 混用由 schema 显式拒）；输出 = `resolved`（与 `--dry-run` 逐字同源）+ `decisions`
  （模拟旋钮钳制下的逐条档位决策与理由：预算提醒 / 流式档 / partial 预算 / 驻留档预测）。
  决策端读真实卡（与 `health` 同级别），不装载不生成不入队。
- `--quant` 不给 = 问家族侧要出厂档（`registry.family_of_request` 定位家族 +
  `families.base.default_quant_for` 读出厂件码制事实，与解析期执法同源）。
  家族定位失败**不静默换档**：显式拒并要 `--quant`（客户端模式的定位吃**本地**模型根，消息里说破）。
- `--brief` 只剔「逐 token 轨迹 / sigma 表 / 逐段计时账 / 会话装载明细 / 逐条 LoRA 注入表」这类调试证据
  （`lora` 的 `targets/baked/bypass/unmapped` 计数留着），并显式打 `metrics_brief: true` +
  `metrics_dropped: [...]`；**默认不瘦**（判据与调试面照全给）。
- 客户端模式拿到的产物路径是**服务端那台的**：`health` 里的 `out_root` 就是产物根。

### 两条腿怎么选

- 一次性出图、跑完收工 = 不给 `--base-url`（进程内引擎，进程退出显存自动释放）。
  **代价**是每次重装载权重：别在桌面端出图中途插 `unload`，也别把一次性进程当服务用。
- 接已起的引擎（`neolab serve` 或 Studio 桌面端的常驻引擎）= 给 `--base-url`：
  复用常驻会话与缓存，可 `--detach` 之后拿 `job` 复查。

```powershell
neolab health
neolab manifest --family=<族id> --pretty
neolab models --role=dit --limit=5
neolab image --prompt "…" --size 1024x1024 --steps 8 --brief
neolab video --prompt "…" --frames 39 --first-frame E:\refs\a.png
neolab image --from reports/engine/engine_x.png                   # 复跑：产物内嵌 request 打底
neolab image --from reports/engine/engine_x.png --seed 999        # 改一位再来（flag 覆盖打底腿）
neolab provenance reports/engine/engine_x.png --save r.json       # 导出 request（可改后可 --request 回放）
neolab serve --host 127.0.0.1 --port 8765          # 另开终端
neolab image --base-url http://127.0.0.1:8765 --prompt "…" --detach
neolab job <job_id>
```
