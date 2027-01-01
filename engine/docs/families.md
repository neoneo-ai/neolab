# 家族识别与角色契约

> 从 [`engine_api.md`](engine_api.md) 拆出的二级文档：`engine_api.md` 只留 HTTP / CLI 契约本身。
> 本文是中文主档；英文镜像在同目录 `<name>.en.md`。

## 请求面插件（通用槽，`FamilySpec.plugins`）

蒸馏 adapter 与 VDN stage-dmd 补丁都是**角色面插件**——请求面是 `models.<role>` /
`--model 角色=<名>`，不是 `lora` 条目表。家族声明一张 `PluginSpec` 表
（`families/base.py`）：角色 + `check`/`apply`/`release` 钩子 + 空账形（`stats_empty`）。
阶段机按声明表迭代——装载前 `validate_plugins` 按声明序调 `check`（配对校验，家族
注入自家知识：dit 默认名/变体判定）、声明序 `apply` → 采样 → `finally` 逆序 `release`；
账落 `metrics.<角色名>`（无请求 = `stats_empty` 空账页，不藏状态）。插件表不进 manifest
（`FamilySpec.to_dict` 白名单外）。新增插件面 = 家族声明一枚 PluginSpec + 插件模块承载
请求面规则，核心机制零改动（核心零插件词表）。下面两节各是一个实例。

## TE / VAE 家族识别（`registry.te_family` / `vae_family`）

TE（文本编码器）与 VAE 也没有基模键，但它们**有完整的形状**：判族走家族声明的
`te_detect(shapes) -> bool` / `vae_detect(shapes) -> bool`（`src/neolab/families/base.py` 契约位），
实现住在零件里（`parts/qwen3vl/te.py`、`parts/h3/te.py`、`parts/q21/vae.py`、`parts/h3/vae.py`
的 `te_signature` / `vae_signature`）：

- **判据 = header 的形状，不是键名尾巴**：同一族的量化变体（fp8/int8/nvfp4）键名会变、形状不变 ——
  TE 靠 hidden/ffn/层数/视觉塔在不在分档（4B 2560/9728 + 36 层、8B 4096/12288 + 36 层、
  32B 截断 50 层 5120/25600），VAE 靠 conv 通道（`conv1 = 2z`）、潜通道 z、`downsamples/upsamples`
  一级还是两级嵌套、`quant_conv`/`post_quant_conv`/`dec_in_proj` 形状分解剖。
- **口径 = 装载兼容，不是"出处"**：签名通过 = 本族的 `load_*` 装得下。16 潜通道的 q1 解剖被
  Wan2.1 / Qwen-Image 1.0 / Krea2 三支共用（同一 VAE 谱系，`Krea2-HD-vae` 与 `qwen_image_vae`
  逐键同形），所以它们都判成 `krea2`；64 潜通道 + 两级嵌套的 2.1 解剖才唯一。
- **负标记**（本机实测都进测试）：纯文本 Qwen3-4B/8B 与 VL 文本塔**同形状但没有视觉塔**、
  `model.language_model.*` 前缀（transformers v5 布局）不是 `map_te_key` 认的键、完整 64 层 32B
  （不是截断 50 层）、wan2.2 VAE（conv1=96）、flux2 VAE（quant_conv 64）、music3 声码器
  （`dec_in_proj` 64 通道）—— 谁都不命中。
- **出口三条**（与 LoRA 同形）：`te_family(path)` / `vae_family(path)` -> 家族 id；
  零命中 -> `te_family_unsupported` / `vae_family_unsupported`；多命中 ->
  `te_family_ambiguous` / `vae_family_ambiguous`。缓存与基模/LoRA 同一张表
  （`reports/engine_model_families.json`），但键带 `te:` / `vae:` 命名空间 —— 同一路径在
  "基模族"与"条件件族"两个维度上可以给出不同答案，裸路径键会互相污染。
- **缓存只在「没记过」时补算**：`family_of` / `te_family` / `vae_family` / `lora_family` 命中缓存直接返，
  新家族落地后旧条目**不会自动重算** —— 落地前被判成 `unsupported(...)` 的权重会一直挂着旧答案。
  真机故障（2026-12-01）：MOSS 三刀落地后，本机 7 发 MOSS DiT + 5 发 MOSS LoRA 在
   Studio 侧的 `reports/engine_model_families.json` 里仍是 `unsupported(...)`，UI 侧就是
   「这一家没有能吃的 DiT / 找不到默认模型」。重扫口径 = `host/src/core/model_families.ts:clearFamilyCache`
   （旧参照 `studio/app/neostudio/model_families.py:clear_family_cache`；默认只清 `unsupported(...)` 那批，
   认出的签名不碰）+ 下一次 `list_models` 逐发重落真值。
- **刷新口径的三条坑**（2026-12-01 实测，MOSS TE/VAE 行就卡在这上面）：
   1. **清的是哪份文件**：`model_families.clear_family_cache` 按 Studio 自己的根落盘（`studio/app/reports/…`），
      而服务端吃的是**进程 CWD 相对**的那份（`studio/reports/…`）—— 在根目录跑它清不到服务读的那份。
      （Node 宿主起这一坑已收：`applyEngineEnv()` 在拉引擎子进程前把 `NEO_ENGINE_CACHE` 钉到数据根，
      `clearFamilyCache` 的候选清单（`cacheCandidates`）第一份就是引擎真读的那份。）
  2. **同进程重扫等于没扫**：`registry` 在导入时就把缓存读进内存，清空文件后在同一进程里 `list_models`
     会把**旧内存值**重新写回文件。清与扫必须分两个进程。
  3. **空串也是粘性值**：默认清理只动 `unsupported(...)`，`vae_kind: -> ""` 这类空值不会被重算
     （真机 `flux2-vae_small` 的 kind 就一直空着，UI 的图像/视频/音频候选格因此筛不到它）。
     要全量重落就把整份文件删掉再重扫（`list_models` 会重建），本机三根（引擎根 / `studio` 根 / `studio/app`）
     删档重扫后 = 911 行、17 行签成 `moss`（7 dit + 5 lora + 3 te + 2 vae）、`vae_kind=image` 9 行。

## 阶段机与角色契约（出图 / 出片同一份）

出图与出片共用 `core/pipeline.py:StageRunner` 的同一份生命周期阶段机。快照 `stages` 是固定
阶段名序列（无 LoRA 时不含 `lora_apply`）：

```
dit_load → condition_load → condition → [lora_apply] → sampling → decode_load → decode
```

出片侧在 `sampling` 内部额外打一个 `streams` 快照（多流分配的显存账，出片特有）。逐阶段快照 +
`resident_bytes` / `peak_bytes` 让"哪一步把显存吃满"可定位——出片 OOM 时不必再靠人肉计时。

**角色（role）是家族声明的契约键**，核心侧不写家族角色名（`tests/test_engine_pipeline.py` 的
`test_core_has_zero_role_literals` 执法）。家族在 `FamilySpec` 声明：

| 字段 | 含义 |
|---|---|
| `condition_roles` / `sampling_roles` / `decode_roles` | 出图侧三阶段各装哪些角色 |
| `video_condition_roles` / `video_sampling_roles` / `video_decode_roles` | 出片侧同上 |
| `ref_condition_roles` | 参考图编码角色：请求无 `refs` 时不装（无参考不装 VAE） |
| `decode_role_flags` | 解码角色 → 请求字段名开关，例 `{"tae": "tae", "upscaler": "upscale"}`；关着不装 |
| `release_role_after_condition` / `release_role_before_decode` | 卸载政策指向的角色名（配合 `te_unload_after_condition` / `unload_dit_before_decode`） |

角色集最终还要与 `paths` 取交集：家族目录里没有该角色的路径就不装（不猜）。`upscale` 为负 =
`request_invalid`（0 = 不升，没有负数档位）。

新增家族只写 `families/<家族>.py` 的声明 + 家族模块；核心侧改动只允许出现在 `pipeline.py` 的
政策位。出片侧不再有第二份解码角色函数（原 `video.decode_roles_for` 已删除）。
**`RoleSpec.default` 是家族声明的出厂权重**（随 manifest 的 `families[].roles[].default` 透出）：
请求 `models` 不给某一角色时，`registry.resolve_models` 用这一格兜底；家族不给、请求也不给 =
显式 `model_required`（前端表现就是「找不到默认模型」——没有任何可点的默认发）。默认必须是
**本族形状签名认得出的那一发**：解析期的 `check_role_quant`（DiT 码制）与 `check_role_family`
（条件件解剖）两道执法当场把它钉住，`tests/test_moss_header.py::test_moss_family_defaults_are_named_and_self_family`
按 MOSS 执法这一条。MOSS（preview 家）三档出自官方模板 `image_moss_image_t2i.json`：DiT
`moss_image_sft_int8_convrot`（header 码制 `int8_convrot` = 出厂 `quant="int8"` 的直挂档）、
TE `qwen3.5_9b_int8_convrot`（模板点名 `qwen3.5_9b_w4a8_gptq`，本机无件 → 取同解剖那发，判族吃
header 形状不吃文件名）、VAE `flux2-vae_small`（模板的 Flux2 小号 AE）。



**`sampling.default_steps` 是家族声明的出厂步数**（`SamplingSpec.default_steps`，随 manifest 的
`families[].sampling` 透出）：少步蒸馏档与常规家族的出厂档不是一回事 —— Krea2 Turbo 实测 8 步出片
（`scripts/m5_b12.py` 与 `m6_engine_smoke --family=krea2 --steps=8` 同一口径），Qwen21 走 25 步。
前端照这一格铺「步数」的出厂值，写死在前端就是每个家族一张卡。请求契约的
`steps=25` 是**不填步数时**的默认，与这一格是两份口径：前者管请求，后者管 UI 开局给什么。
0 = 家族没声明（前端落请求契约的默认，不猜）。

**`sampling.default_lora` 是出厂档默认/推荐 LoRA**（模型根相对路径，随 manifest 的
`families[].sampling` 透出；空串 = 家族没声明）。UI 照它预填默认配方；**引擎侧也照它自动挂** ——
不带 `lora` 的请求由引擎按 `default_lora` 自动挂上出厂配对（按模型根解析成绝对路径），API/CLI 与
UI 同一口径。三条同时成立才挂，缺一不挂（不静默替用户做主）：① `req.lora` 空 —— 显式给了就
原样尊重，引擎不叠；② 家族声明了 `default_lora`；③ 请求不在已加速的步数档上 ——
`req.scheduler` 落在家族 `steps_by_scheduler` 表里 = 该调度自带步数契约（少步蒸馏档，H3 的
pi_flow adapter {2,4} / beta VDN {8}），蒸馏档自带步数与配对，再叠出厂 LoRA 是口径外。
MiniMaxH3 出厂 8 步 = 少步档，出厂配对 = `loras/MMH3/pika_h3_flex_fl2va_comfy_bf16.safetensors`
（fl2va，配本族默认 dit fl2va pruned；spike 实证 8 步 + pika ≈ 20 步质量，见
`reports/h3/two-pass-ab.md`）。落名 = 上游发布名（取件链落点 = 源路径 basename，引擎照同一名找）；
旧机器的 v1 本地名 `pika_h3_flex_fl2va_v1_bf16.safetensors` 走清单 alt_files（同一发 release）。
常规权重不带 LoRA 跑 8 步会欠步（画面与提示词对不上）——
**无硬性执法**，欠步是质量问题（用户自选），UI 照 `default_lora` 预填 pika。krea2/z_image 是
turbo 档（无 LoRA 仍 8 步），`default_lora` 空串。

### 装载瞬态（`stages` 里的数怎么读）

- **瞬态的来源是骨架实体化，不是反量化**：`quant="int8"` 全程不反量化（量化码直挂 GEMM），
  只有 `quant="bf16"` 反量化，且反量化逐张量流式、瞬态只多一张量，撑不出整模型量级的瞬态。
  DiT 装载的瞬态 = 骨架构造时参数落卡的体积：骨架走 meta 逐张量落地
  （`quant/mount.py:build_empty` 的 `param_device="meta"` + `put_param`）时瞬态 = 单张量；
  骨架整块实体化时瞬态 = 整副 bf16 参数体积（≈ 2x 常驻）。装载顺序把 DiT 排在全空卡
  第一位，就是为了吸收这一段（预算门同样只在空卡的首次装载执法）。
- **`reserved` 高于 `allocated` 不是数据**：`allocated` 是真实张量字节，`reserved` 是 CUDA
  缓存分配器的段取整（Windows 无 `expandable_segments`，实测可达常驻的 2~3.7x）。
  读显存账先看 `allocated` 与 `resident_bytes`，`reserved` 只回答"卡上还有没有连续段"。
- `resident_bytes.<role>` 是装载完成后的常驻字节（meta 参数无存储不计数，量化权重只数
  blob 本体），`peak_bytes` 是整发作业峰值。

### 装载瞬态（`stages` 里的数怎么读）

- **瞬态的来源是骨架实体化，不是反量化**：`quant="int8"` 全程不反量化（量化码直挂 GEMM），
  只有 `quant="bf16"` 反量化，且反量化逐张量流式、瞬态只多一张量，撑不出整模型量级的瞬态。
  DiT 装载的瞬态 = 骨架构造时参数落卡的体积：骨架走 meta 逐张量落地
  （`quant/mount.py:build_empty` 的 `param_device="meta"` + `put_param`）时瞬态 = 单张量；
  骨架整块实体化时瞬态 = 整副 bf16 参数体积（≈ 2x 常驻）。装载顺序把 DiT 排在全空卡
  第一位，就是为了吸收这一段（预算门同样只在空卡的首次装载执法）。
- **`reserved` 高于 `allocated` 不是数据**：`allocated` 是真实张量字节，`reserved` 是 CUDA
  缓存分配器的段取整（Windows 无 `expandable_segments`，实测可达常驻的 2~3.7x）。
  读显存账先看 `allocated` 与 `resident_bytes`，`reserved` 只回答"卡上还有没有连续段"。
- `resident_bytes.<role>` 是装载完成后的常驻字节（meta 参数无存储不计数，量化权重只数
  blob 本体），`peak_bytes` 是整发作业峰值。
