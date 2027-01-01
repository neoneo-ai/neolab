> **中文**（本文，主档）· **English**: [models-library.en.md](models-library.en.md)

# 模型库与家族识别（2026-12-03 收口）

> 相关：`docs/home-cards.md`（首页「模型库」卡）、`docs/engine_gaps.md`（引擎侧家族与签名缓存落点）、
> `docs/web.md`（模型页深链）、`docs/architecture.md`（家族口径那条表）。

## 一句话

**家族只有一个来源 = 引擎的 header 签名。** 手动规则那一层（目录规则 / 名称规则 / 单文件规则 /
「自动认家族」开关）整层删除，`data/configs/model_families.json` 停读停写。

## 为什么删（不是"没用了"，是"它会骗人"）

规则层当时有四条腿给权重安家：单文件 > 目录 > 名称 > header 元信息。前三条全是**用户说的**，
只有第四条是引擎的事实。而生成侧的闸门只认引擎事实 —— 结果就是同一发文件在模型库里
"属于 krea2 / 已验收 3/116"，选进请求体吃显式 `family_unsupported`。

真机那份签名缓存（`<数据根>/cache/engine_model_families.json`）说得很清楚：

| 码 | 条数 | 是什么 |
|---|---|---|
| `lora_family_unsupported` | 254 | LoRA 的 header 键没有一家家族的 `lora_detect` 钩子认得 |
| `family_unsupported` | 45 | 基模根键签名零命中（引擎没登记的家族） |
| `container_unreadable` | 6 | K-quant 码制 GGUF（`quant/gguf.py` 显式拒绝） |
| 认出 | 429 | `krea2` 194 · `z_image` 118 · `minimax_h3` 77 · `qwen21` 28 · `moss` 12 |

引擎只登记 5 家（`<lab>/src/neolab/families/`：`krea2 / minimaxh3 / moss / qwen21 / z_image`，
LoRA 钩子在 `src/neolab/parts/<资产>/lora.py`）。**认不出 = 引擎没有这一家的签名，不是识别算法坏了**；
配任何规则都改不动这件事，于是分组与可用性出现两套口径 —— 删。

## 现在的口径（逐条钉死）

| 界面 | 口径 | 落点 |
|---|---|---|
| 家族 | `family = engine_family`（签名），认不出（含 `n/a`）落「未分类」 | `model_families.listing` |
| `family_source` | 只剩两值：`engine` / `none` | 前端徽标「引擎签名 / 未分类」 |
| 主模型 | `role == "dit"`（引擎角色），没有目录规则那个排除开关 | `MAIN_ROLE` |
| 「已验收」 | 签名认出来的整家都算；「未分类」永远 0 条 | `_engine_member` / `engineVerified` |
| 未分类卡 | 徽标「引擎认不出 · 生成用不了」+ 失败码逐条（`fail_codes`） | `familyCard` |
| 逐行徽标 | 「引擎认得出」/「引擎认不出 · 码」 | `modelRow` |
| LoRA / TE / VAE 候选 | 只吃签名（不变） | `loraCandidates` / `componentCandidates` |
| DiT / TAE / 放大器候选 | `familyMatch` 只吃签名 | `roleCandidates` |

**已认出的代价（用户拍板）**：引擎不给 TAE 解码器与潜空间放大器跑签名（`registry._scan_models`
只签 DiT / TE / VAE / LoRA），它们在生成面板「只看本家族」下候选为空 → 走家族 `RoleSpec`
的出厂默认；要挑别的勾「显示全部模型」。面板那一格明说这件事，不静默空着。

## 「家族识别」窗（模型页顶栏那颗钮）

一开窗先说三条数：`共 N 项 · 引擎认出 X 条 · 引擎认不出 Y 条`；下面铺引擎认得出的家族
（签名条数）与**认不出的码**（逐条计数）。两颗钮是全平台唯一能改变「引擎认不认」的入口：

- **重扫认不出的签名**：只清值为 `unsupported*` 的缓存条目（默认口径）。
- **全清签名重扫**：连已认出的签名一起清 —— 按两下才落。已认出的签名是全量扫 header 才落下的，
  重扫不一定认得回来（真机一发全清把 26 张 krea2 扫成 9 + 17 张，分组与徽标跟着抖）。

引擎读侧对负判定**每次扫描都重判**（`registry._cached_positive`：值以 `unsupported` 打头当"没缓存"），
所以那批负条目是新鲜的，不是缓存中毒；引擎侧补一家签名后，下一发扫描自动认回来。
清缓存的落点是**一组**（`_cache_candidates`：`<数据根>/cache/` + 进程 CWD / 安装根 / 引擎仓库根的
`reports/`），只清一处 = 清了一份服务端不读的文件（`docs/engine_api.md` 的三根坑）。

## 要让引擎认得新的权重，只有一条路

在引擎仓库补这一家的签名：`<lab>/src/neolab/families/<家>.py`（基模根键 + `te_detect` /
`vae_detect`）与 `<lab>/src/neolab/parts/<资产>/lora.py`（`lora_detect` 钩子）。
Neo-Studio 侧没有任何"配一条规则就认得"的入口 —— 有的话就是又一次分组与可用性两张皮。

## 边界

- `data/configs/model_families.json` 不再被读：留在盘上无害，可直接删。
- `GET /studio/models` 交回的字段变了：`rules` / `dirs` / `tags` 没了，新增
  `fail_codes` / `identified` / `unrecognized`；旧 `POST /studio/models/rules` 显式不认（404/405）。
- 缺口清单（loader `host/src/core/model_catalog.ts`；数据真源在引擎侧
  `src/neolab/core/catalog/models.json`，经 `paths.engine_src_root()` 解析，不再随包副本）的
  家族闸门吃 `family` 或 `engine_family` 任一对上 —— 两者自 2026-12-03 起同源，语义不变。
- 推荐标识（2026-12-23 立，清单 v4）：条目可带可选 `recommended`（布尔，缺省 False）——
  缺口清单行上明摆「推荐」徽标，指「这一族缺省档优先看它」；只是标识，装载 / 校验口径不动。
  首枚推荐档：`minimax_h3/dit_singularity_ref2va_v3_pruned_int8`（Singularity ref2va v3
  pruned INT8，19.53GB；双源逐平台异名：ModelScope `DataifyTeam/Minimax-h3_Singularity_V3` /
  HuggingFace `DataifyResearch/Minimax-h3_Singularity_V3`，sha256 / 字节数同）。
