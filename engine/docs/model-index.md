# 模型索引与取件

> 从 [`engine_api.md`](engine_api.md) 拆出的二级文档：`engine_api.md` 只留 HTTP / CLI 契约本身。
> 本文是中文主档；英文镜像在同目录 `<name>.en.md`。

## `list_models` 的进程内 memo（2026-12-03，桌面端「初始化很慢」的根治）

负判定不粘读侧（`_cached_positive`）是**必要的**，代价实测在桌面端暴露：`F:\models` 的 911 发权重里
有 343 条负签名，其中 **51 发是 DiT** —— 它们每次清单请求都要重读 header（一发 `header_shapes`
连 `.comfy_quant` 层表 0.6~0.7 秒），一次 `/engine/models` = 三十多秒。Studio 的模型面板与首页
卡片弹窗每次都付这一笔，且跑在 aiohttp 事件循环里 = 整屏陪着卡。

- **memo 口径 = 同指纹不重判**（不是"负判定变粘"）：`list_models` 先 `scan` + 逐文件 stat 算指纹，
  命中就直接回上一份清单行（浅拷贝，调用侧就地改字段不污染缓存）。
- **指纹四要素**：模型根 + 全库权重文件 `(路径, mtime_ns, size)` + 签名缓存文件 `(mtime_ns, size)`
  + 已注册家族集（外加 `detect` 位）。新权重落盘、清过签名缓存、注册新家族、换模型根 → 指纹立刻变，
  照旧逐发重判 —— 上面那三条坑逐条不破，"往模型目录丢一发就要看得见"不许等重启。
- **成本**：指纹 = 一次扫盘 + 逐文件 stat（实测 2742 文件 0.15 秒）；memo 命中不再读一发 header。
  未命中（首扫/指纹变）照旧付逐发 header 的钱 ——  Studio 侧另有清单级缓存与非阻塞读取兜住首扫
  （`host/src/core/model_families.ts` 的 `listingCached`，扫描不挂事件循环；旧参照是
  `studio/app/neostudio/model_families.py` 的 `listing_cached` 与 `run_in_executor`）。
- **量化形态落盘**（`qform:` 命名空间）：`quant_form_of` 的判定结果（含 `plain`）写进同一张签名缓存，
  跨进程复用，换进程首扫不再重读那一批发。读不动 = 空串**不落盘**（空串是"读不到"，落盘就粘成事实，
  与上面第 3 条坑同一口径）。签名按路径记账 = 原地重写过的文件要重扫才更新（与 `shapes` 签名同样）。
- 判据 = `tests/test_registry_list_models_memo.py`（同指纹不重读 / 交拷贝 / 新权重与 mtime 变化立刻重判 /
  清缓存与注册新家族立刻重判 / `qform:` 落盘与空串不落盘 / `detect` 位不共用）。

- **解析期真执法（与 LoRA 的差别）**：LoRA 只识别（注入能力位另执法），条件件在
  `registry.resolve_models` 里逐角色执法 —— 解析出的 TE/VAE 解剖不是本族的 =
  `component_family_mismatch`（details 带 `role` / `family` / `detected` / `file`）。装错条件件
  本来要到装载期才炸（形状/键名不吻合），早失败拿的是族名不是堆栈。`tae` / `upscaler` 不在
  执法表里（`COMPONENT_ROLE_KIND`），照常解析。
- **`/engine/models` 的 TE/VAE 条目**：`role="te"` / `"vae"` / `"audio_vae"` 的 `engine_family`
  现在是家族 id 或 `unsupported(te_family_unsupported | vae_family_unsupported)`，
  不再是清一色 `unsupported(family_unsupported)`；`tae` / `upscaler` 仍是 `n/a`。
  选择器按这一列筛条件件即可（同解剖的量化/微调变体都在同一族下）。
- **VAE 的形状 kind**（`vae_kind` 契约位）：图像 VAE（q1/q21 谱系）返回 `"image"`，H3 双 VAE 返回
  `"video"`（`quant_conv 48 -> post_quant_conv 24` + transformer 解码器）/ `"audio"`（`dec_in_proj
  2048 -> 32` + 声码器头）。`/engine/models` 的 VAE 条目带 `vae_kind` 字段（认不出 = 空串，
  非 VAE 角色 = 空串）—— 选择器看视频/音频两格的候选就靠它，文件名区分 = hint 不是事实。
  `registry.vae_kind_of(path)` 是这一枚字段的出口（缓存键带 `vae_kind:` 命名空间）。
- **成本**：只读 header（不载权重、不要 GPU）；`list_models` 扫盘时顺带做完并落缓存。

## 模型取件（`neolab download`）与缺口清单

模型缺口清单的唯一真源 = `src/neolab/core/catalog/models.json`（v2，`core/catalog.py`
 读取；Studio 经 `engine_link` 引导解析后读同一份，不再各存副本）。清单条目声明：
家族 id（与 `families.base.FAMILIES` 逐位一致）、角色、模型根相对目录 `category`、
 正选/备选文件名 `files`/`alt_files`、`sources`（双源 ModelScope `resolve/master` +
 HuggingFace `resolve/main`，HF 端点可换镜像；条目 `source` 兼容字符串 = 单源与列表 =
 同内容镜像合源 —— repo/path/sha256/size_bytes 各源共享、装载时展开成逐源条目，
 镜像分叉 = 分写两条各 pin 各的）；`path` 为空 = 只认到仓库（引擎专属
重打包件），取件落 `repo_only` 状态并给仓库指引，不编造文件直链。v2 可选字段：
source 条目可带 `sha256` / `size_bytes`（实测回填，`tools/backfill_catalog_hashes.py`）。

```
neolab download <family> [--role ROLE] [--all] [--source modelscope|huggingface]
              [--hf-endpoint URL] [--token T] [--force] [--dry-run] [--quiet]
```

- **只由显式命令触发**：出图/出片永不自动取件 —— 缺模型显式报错（`model_not_found` /
  `model_required`，`details.catalog` 带取件指引：公开双源哪一发能顶 + 建议命令）。
- **缺省取件面**：该族全部必填条目；`--all` 连可选条目；`--role` 单一角色。
- **落点**：`MODEL_ROOT / category / 源文件名`（仓库名原样保留、不改名 —— 改名会让
  「这发文件在仓库里到底是哪一发」失去对账；与内核出厂名不同时出图显式传
  `--model 角色=<名>`）。落点必须在模型根内、且一级目录在该角色的 `ROLE_DIRS`
  解析目录里，否则 `catalog_invalid_dest`（清单写错显式拒，不落解析不到的地方）。
- **断点续传**：`<name>.part` + `<name>.part.meta.json`（url/total/etag/done），续传前对
  URL 与 ETag，对不上 = 远端文件换了，清掉重下；完成后原子替换正式名，不留 `.done`
  标记文件（完成 = 正式名存在且大小/hash 吻合）。网络类失败重试 3 轮（退避 5s×轮次）。
- **校验**：source 带 `sha256` -> 完成即校验（不吻合 = `.part` 改名 `.bad` 保留现场、
  `checksum_mismatch`，不静默删）；没有 hash -> 按 `size_bytes`/Content-Length 字节数对账。
- **磁盘**：下载前 `shutil.disk_usage` 对账剩余空间（总大小已知才对账），不足 =
  `disk_full`（留 512MB 余量，别把盘顶满殃及别的写）。
- **换源是显式决定**：直连失败 = `download_source_unreachable`（退出码 5）+ 代理/镜像
  提示，不自动换源。`NEO_NO_ACQUIRE=1` = 取件总开关关（`acquire_disabled`）。
- **环境变量**：`NEO_MODEL_ROOT`（模型根，与 registry 同源；CLI `--model-root` 显式参数优先于它，
  缺省 = 派生 `<仓库根>/models`，自动建）、`NEO_HF_ENDPOINT`（HF
  端点/镜像）、`HF_TOKEN` / `MODELSCOPE_TOKEN`（对应源的 token 兜底；`--token` 不回显进输出）。

缺口扫描（CLI 侧）= `neolab models --gaps`（仅本地模式 —— 行内绝对路径要按本地
模型根对相对目录）：按家族汇总缺几项 / 缺多少 GB / 必需缺不缺（`engine_family_ready`
= 内核认不认这一家，数据判定不读 header）。命中判据 = 文件名（正选或备选）+ 目录，
桌面端缺口面板与 `model_catalog.gaps` 同口径。
