> **中文**（本文，主档）· **English**: [architecture.en.md](architecture.en.md)

# 架构宪法（neolab 引擎）

> 这份文件是**分层与依赖方向的唯一权威**。改代码前先读这里；`tests/test_architecture.py` 按这份文件执法。
> 立宪日期：2026-11-27（S0）。修订：2026-12-07（S5 目录形态对齐——`engine/`→`core/`、`families/` 提升根层）。执法机制见 §6。

---

## 1. 一句话架构

**引擎是通用运行时，家族是插件，零件是资产。** 三者依赖方向单向向下，永不回头：

```
        scripts/  tools/          驱动与工具（不是库，不被 import）
                    ↓
        core/                     通用运行时（家族中立）
                                  api · schema · registry · manifest · sampler
                                  image · video · image_prep · provenance · server
                                  规则：不 import Comfy、不写家族名、不 import 上层零件
                    ↓  插件契约：core 只 import families/base，不 import 具体家族
        families/                 家族声明（插件挂载点，import 即注册）
                                  base · minimaxh3 · qwen21 · krea2 · moss · z_image
                                  插件层允许 import core 的工具件（sampler/registry）
                    ↓
        parts/                    模型零件（按**模型资产**分组）
                                  qwen3vl/ · q21/ · krea2/ · h3/
                    ↓
        quant/                    量化与挂载基座（无模型知识）
                                  header · mount · sidecar · model_index
                    ↓
        errors.py · media/ · metrics/                叶子
```

**依赖方向规则（守卫执法）**

| # | 规则 | 执法 |
|---|---|---|
| R1 | `core/` 运行时**不得出现家族名**（家族声明住 `families/`，不在扫描面） | 守卫 1 |
| R2 | `core/` **不得 import Comfy**（`comfy*` / `custom_nodes`） | `test_no_comfy_import.py` |
| R3 | 下层（`parts/ quant/ media/ metrics/` 与根模块）**不得 import `neolab.core`**；`families/` 是插件层，允许 import core 的工具件 | 守卫 2 |
| R4 | 跨模块**不得 import 下划线私有名** | 守卫 3 |
| R5 | `src/neolab/` 根层**不得平铺业务模块**（只允许 `__init__.py` 与包） | 守卫 4 |
| R6 | 零件层/家族层**不得自带盘符资产路径**（资产路径唯一真源 = `core/registry.py`） | `test_architecture.py` |
| R7 | 零件**不得跨资产 import**（`parts/<A>` 不得 import `parts/<B>`；共享件住基座 quant/media/metrics） | `test_architecture.py` |
| R8 | `src/neolab/**` **不得 import / 引用 `neostudio`**（monorepo 隔离：引擎是下层，不得知道桌面端存在；`scripts/`/`tools/` 驱动脚本豁免） | `test_architecture.py` |

R1 的理由：引擎里写家族名 = 引擎知道家族 = 加家族要改引擎。普查实证这条已造成真实故障（见 §5 债 1）。

---

## 2. 各层职责

### `core/` —— 通用运行时
契约、生命周期、注册表、产物、采样、服务。**只认「家族声明」这个数据结构，不认任何具体家族。**

- `schema.py`：请求/校验/默认值。只做**类型与范围**校验；「这个家族能不能干这件事」在 `registry.py`。
- `registry.py`：按 manifest 探测家族 → 校验能力 → 解析角色。**能力检查的唯一落点。**
- `image.py` / `video.py`：采样生命周期。家族专属逻辑一律经 `spec.hooks` 注入，**不得在生命周期里写家族名**。
- `image_prep.py`：通用图像预处理。参考口径**从家族声明的 `latent.align` 读取**，不写家族名。
- `api.py` / `server.py` / `jobs.py`：进程内门面、aiohttp 服务、串行作业表（同一门面的三张脸）。
- `cli.py`：命令行入口（agent 工具口径，口径见 `docs/engine_api.md` 的「命令行入口」节）——
  只做**参数装配、传输选择、作业轮询与退出码**，零数值路径：出图出片一律经 `EngineAPI` 门面或
  `/engine/*` 路由。家族中立同受 R1 执法（不写家族名，出厂码制档经 `registry.family_of_request`
  + `families.base.default_quant_for` 问家族侧）；客户端腿用 stdlib `urllib.request`，不引 HTTP 依赖。

### `families/` —— 家族声明插件
**家族名唯一允许出现的地方**（R1 的扫描面只剩 `core/`）。import 即注册：加一个家族 = 新增一个
插件文件 + `__init__.py` 加一行 import，core 零改动。

- `base.py`：家族声明的数据结构 + 注册表 + `EngineError`。
- `<家族>.py`：家族声明 + 家族专属 hook（`ref_slots` / `ref_layout` / `ref_audio_rows`）。
- `__init__.py`：注册面（import 即注册）。
- 插件层允许 import `core` 的工具件（`sampler.simple_sigmas` 等；`base.py` 对 `registry` 的
  import 保持函数内惰性）——这是依赖方向上唯一的「向上」边，R3 守卫对 `families/` 豁免。

### `parts/` —— 模型零件
按**模型资产**分组，不按引擎家族分组。理由：普查发现真实共享结构与引擎家族不一致 ——

| 资产 | 被哪些引擎家族用 |
|---|---|
| Qwen3VL tokenizer | h3 · q21 · krea2（**三个全用**） |
| Qwen3VL TE | q21 · krea2 |
| Qwen3VL visual tower | q21 · h3 |
| Qwen VAE | q21 · krea2 |

按引擎家族分会导致家族之间互相 import，所以分组轴必须是资产：

```
parts/qwen3vl/   te.py                                          # 跨家族共享条件器（q21 · krea2）
parts/q21/       keymap.py  dit.py  vae.py  lora.py
parts/krea2/     dit.py  lora.py
parts/h3/        keymap.py  keymap_vae.py  dit.py  vae.py  te.py  visual.py
                 tae.py  upscaler.py  lora.py  sigmas.py
parts/moss/      keymap.py  dit.py  te.py  vae.py  lora.py  qwen35.py
parts/z_image/   keymap.py  dit.py  te.py  vae.py  lora.py      # M-Z2：DiT + TE(Qwen3-4B) + AE(Flux.1) 已接
```

S3 实测落位说明：tokenizer 不单独成模块 —— 它长在条件器装载件里（`parts/h3/te.py` 与
`parts/qwen3vl/te.py` 各一份，两族的截断层数与键表不同）。`parts/h3/sigmas.py` 是
parity-critical 的 sigma 数学与口径常量，从心跳驱动里拆出（驱动在 `scripts/spike/`）。

### `quant/` —— 量化与挂载基座
**不含任何模型知识。** 只认「量化格式 + 挂载协议」。

- `header.py`：safetensors header 读取（全库唯一一份，含 mmap 偏移）+ 键形归一
  （ComfyUI repack 前缀、LoRA 尾巴归一 `lora_tails`/`lora_dit_tails`/`lora_tail_marks` ——
  家族 LoRA 签名的共用底座，家族知识不住在这里）。
- `mount.py`：挂载 4 原语 + 空壳构建 + 常驻显存计算（公开 API，无下划线）。
- `sidecar.py`：量化附属键判定（`is_sidecar`）。
- `model_index.py`：模型库扫描与解析。

### `media/` `metrics/` —— 叶子工具
参考素材解码（`media/refs.py`）、图像指标（`metrics/image.py`）。被 core/families 与 parts 使用，自身无上层依赖。

### `errors.py` —— 叶子异常
`EngineError` 的家。engine 与 parts 共用同一异常类型，**不产生依赖边**。

### `scripts/` `tools/` —— 驱动与工具
**不是库，不被 import。**
- `scripts/harness/`：有回归价值的冒烟与基准，进 CI。
- `scripts/spike/`：里程碑一次性驱动，归档，不进门禁。
- `tools/`：开发者工具（模型检查、GPU 门禁）。

---

## 3. 命名规则

| 规则 | 普查依据 |
|---|---|
| **模块名按语义角色，不带里程碑编号** | 21 个根模块的名字全部是里程碑语义，新代码无法从名字判断该放哪 |
| 公开 API **不得用下划线前缀** | `_set_param`/`_attach_qt`/`_qt_from` 是跨模块核心 API，下划线导致 27 处跨模块私有 import |
| 家族专属模块放 `parts/<资产>/`，文件名不重复家族名 | `parts/q21/lora.py`，不是 `lora_q21.py` |
| 一个模块一个职责 | `load_h3.py` 332 行同时是 H3 装载器 + 挂载基座 + 采样口径参考 |

---

## 4. 加一个家族要动哪几个文件（验收标准）

| # | 动作 | 文件 |
|---|---|---|
| 1 | 写家族声明（roles/latent/sampling/caps/hooks） | `families/<新家族>.py` |
| 2 | 注册 | `families/__init__.py` 加一行 import |
| 3 | 零件装载 | `parts/<新资产>/`（复用已有资产则不新建） |
| 4 | 测试 | `tests/test_engine_families.py` 加断言 |
| 5 | （可选）LoRA 签名 | `parts/<新资产>/lora.py` 的 `lora_signature(keys)`，接到 `FamilySpec.lora_detect` |
| 6 | （可选）TE / VAE 签名 | `parts/<新资产>/te.py` / `vae.py` 的 `te_signature(shapes, …)` / `vae_signature(shapes, …)`，接到 `FamilySpec.te_detect` / `vae_detect` |
| 7 | （可选）VAE kind | `parts/<新资产>/vae.py` 的 `vae_kind(shapes)`（`"image"` / `"video"` / `"audio"`），接到 `FamilySpec.vae_kind` |

第 5 步是**识别**用（`registry.lora_family` 与 `/engine/models` 的 LoRA 条目），与注入能力位
`capabilities.lora` 解耦：不注入的家族照样可以声明签名 —— 签名先落地、注入实现后补齐的家族就是
这一类（Krea2 走的正是这条顺序：先靠签名把 LoRA 分对家，注入补齐后才把能力位置真）。签名必须带
**负标记**（别族的键形）—— 只写正标记的签名会越界判族，`tests/test_registry_lora_family.py`
的互斥测试与 `lora_family_ambiguous` 出口就是这条的执法。

**注入形态同样住在零件层**：`parts/<资产>/lora.py` 认哪些键形（低秩 `A/B`、裸 `.A/.B`、kohya
平铺、LoKr 的 `lokr_w1/lokr_w2` 直接档与 `_a/_b` 分解档）由零件自己定，引擎核心与请求契约不认
"形态"这个概念。口径基准 = 源端 `comfy/weight_adapter/`：scale 公式与 bake/前向旁路两条路逐式
镜像源端；源端两条路自己不一致时（LoKr 双分解：bake 的 `dim` 取 rank_b、旁路取 rank_a）逐路径
镜像并把两条 scale 都落进 `metrics.lora`，**不在零件里自创第三条规则**；源端不读的键形
（`lokr_t2` Tucker —— 源端只给 conv 用，Krea2 骨架全 Linear；`lokr_factor`）显式
`lora_form_unsupported`，不静默吞。

第 6 步是**条件件识别 + 解析期执法**：TE/VAE 的判据是 **header 形状**（不是键名尾巴，见
`docs/engine_api.md` 的「TE / VAE 家族识别」）—— 量化变体键名会变、形状不变，所以签名写成
`te_signature(shapes, size)` / `vae_signature(shapes, variant)` 的布尔谓词。出口在
`registry.te_family` / `vae_family`（零命中/多命中都显式失败），执法在 `registry.resolve_models`
（`component_family_mismatch`）—— 与 LoRA 签名"只识别"不同，条件件装错在解析期就拒。签名必须带
**形状负标记**（无视觉塔的纯文本同形塔、v5 `model.language_model.` 布局、96/48 的别家 VAE 解剖），
`tests/test_registry_component_family.py` 的负样本与 `tests/test_engine_families.py` 的互斥测试
就是这条的执法。口径是**装载兼容**而不是"出处"：16 潜通道的 q1 解剖被 Wan2.1 / Qwen-Image 1.0 /
Krea2 共用，判成 krea2 的含义是"这族吃得下"。

**core（api/schema/registry/manifest/sampler/image/video/image_prep）零改动。** 做不到就是架构破了 —— 这条是 R1 的存在理由。

---

## 5. 立宪时点已知的架构债（普查实证）

| # | 债 | 实证 | 消除步骤 | 状态 |
|---|---|---|---|---|
| 1 | 引擎核心写家族名 | **11 处 / 3 文件**：`image_prep.py` ×3、`schema.py` ×7、`sampler.py` ×1（守卫实测，比人工普查多找出 5 处 —— `schema.py` 的默认值注释里写满家族出厂参数） | S3 | ✅ |
| 2 | 根层平铺 21 个模块 | 13 个是家族专属件 | S3+S4 | ✅ |
| 3 | 挂载基座隐形 + 私有名跨模块 | `_set_param`/`_attach_qt`/`_qt_from` 等被 **27 处**跨模块 import（src 19 + tests 8） | S2+S4 | ✅ |
| 4 | 依赖成环 | `lora_q21.py:29` import `engine.families.base`（取 `EngineError`）；`engine/registry.py:12` import `keymap_image`（取 `is_sidecar`） | S1 | ✅ |
| 5 | 两份 `read_header` 重复 | `quant_bridge.py:41` 与 `inspect_files.py:41` | S1 | ✅ |
| 6 | 驱动混进库 | `render_h3.py` 341 行，主体是 CLI 驱动 | S3 | ✅ |
| 7 | 仓库污染 | 39 个里程碑脚本 + 60+ 个 `tmp/` 脚本 + 90+ 个 `logs/` | S4 | ✅（scripts 已拆 harness/spike；`tmp/` 83 项与 `logs/` 93 项均为 gitignore scratch，未替用户删） |

**债 1 已造成真实故障**：引擎侧曾实现「编辑模式枚举」（`GenerateRequest.mode` + `EDIT_MODES` + `EDIT_MODE_CAPS` + 校验门）。源码普查证明该枚举**零信息量** —— `face_swap`/`body_swap` 预设的工作流与基座多参考编辑**逐字节相同**，差异只有 `loras` 与 `default_prompt`；`outpaint` 只多一段图像预处理，latent 路径与 `EmptyLatentImage` 等价。引擎枚举模式换来的是「加模式要改引擎」+「引擎能力表与真实模型能力打架」。已于 commit `LoRA: drop engine-side edit-mode awareness` 删除。

**结论：模式是调用方组合（LoRA 集 + 参考顺序 + 提示词模板 + 可选图像预处理），不是引擎概念。引擎只认通用契约。**

---

## 6. 执法机制：棘轮（ratchet）

`tests/test_architecture.py` 每条守卫带一份 `BASELINE`（已登记的历史违规）。断言是**「当前违规计数 == BASELINE」**：

- 新增违规 → 立刻红；
- 修掉一处 → 也红（要求同步删 `BASELINE` 条目）。

于是守卫**从立宪第一天就有效**，且强制迁移只能前进不能后退。S4 收尾时全部 `BASELINE` 清零，规则转为硬约束。

| 守卫 | 执法规则 | 立宪时基线（实测） | S4 终态 |
|---|---|---|---|
| 守卫 1 | R1 家族名隔离 | 11 处 / 3 文件 | **0** ✅（S3） |
| 守卫 2 | R3 依赖方向 | 1 处（`lora_q21.py`） | **0** ✅（S1） |
| 守卫 3 | R4 私有名跨模块 | 27 处（白名单除外） | **0** ✅（S2 + S4） |
| 守卫 4 | R5 根层平铺 | 21 个模块 | **0** ✅（S4 删 shim） |
| `test_no_comfy_import.py` | R2 | 0 | 0 ✅ |

四条守卫的 `BASELINE` 已全部清空，规则从「棘轮」转为**硬约束**：任何新增违规直接红。

R5 有**永久叶子豁免**（`ROOT_FLAT_EXEMPT = {"errors.py"}`）：宪法 §2 把 `errors.py` 画在根层，它不计入平铺债。

S2 后剩余的 6 处 R4 全是 LoRA 内部件（`_collect_entries`/`_is_block_diag`/`_split_qkv_lora`/`_attach_bypass`/`_pairs`/`_qt_fp8_from`），S3 随 `parts/*/lora.py` 归位时公开化。

白名单（守卫 3）：`tests/test_engine_video.py` 的 `_ref_layout` / `_ref_audio_rows` —— 该测试**目的就是测家族内部实现**，允许跨模块取私有名，在测试里显式登记。

S5（目录形态对齐）后守卫扫描面同步更新：R1 只扫 `core/`（`families/` 提升根层后天然出局）；R3 正则钉 `neolab.core`、对 `core/` 与 `families/` 豁免；R6 扫描目标 = `parts/` + `families/`、豁免键改 `core/registry.py`。各 BASELINE 计数不变。

---

## 7. 验证门禁（三层，GPU 感知）

本机显存 24GB，完整 DiT 上卡需 ~20GB。**显存被占满时禁止真跑**，只跑 A/B 两层。

| 层 | 内容 | 何时跑 | 吃显存 |
|---|---|---|---|
| **Tier A** | `python -m pytest tests -q --tb=short`（全量） | **每步必跑** | 否（实测全部测试走 CPU + 磁盘读 header，零 `cuda`） |
| **Tier B** | `python scripts/harness/import_smoke.py`（import 图 + 注册表 + manifest + 契约） | **每步必跑** | 否 |
| **Tier C** | `scripts/harness/gpu_window.py` 包 `m6_engine_smoke.py` + `m6_bench.py`（真出图 + 显存/耗时基线） | **GPU 门禁放行才跑** | 是（~20GB） |

GPU 门禁：`python tools/gpu_gate.py` —— 空闲显存 ≥ 8192 MiB 且 util < 20% 判 GO，否则 NO-GO 并打印占用进程（exit 1）。NO-GO 时 commit message 标注 `gpu-smoke: deferred`，交付说明列出未验项与复跑命令。与本机 LLM 服务（Strata）共卡时，门禁判据只认 `torch.cuda.mem_get_info`（`nvidia-smi` 在 Windows 虚高），开窗与恢复用 `scripts/harness/gpu_window.py`，契约见 docs/engine_api.md「GPU 显存窗口」。

Tier C 基线（`reports/engine-core/validation.md`）：**13.9GB / 10.9s**。搬迁后复现同量级才算数值路径未被改动。

---

## 8. 迁移状态

| 步 | 内容 | 状态 |
|---|---|---|
| **S0** | 立宪：本文档 + 4 条守卫 + `pytest.ini` + `tools/gpu_gate.py` + `import_smoke.py` | ✅ |
| **S1** | 断环：`errors.py`；`quant/header.py` 合并两份 `read_header`；`quant/sidecar.py` 解 `registry.py` | ✅ |
| **S2** | 拆隐形基座：`quant/mount.py` 公开化 6 原语，改 12 处私有 import | ✅ |
| **S3** | 零件归位：`parts/*` + `media/` + `metrics/` + `tools/`；根层家族名清零 | ✅ |
| **S4** | 清仓：scripts/tests 改新路径 → 删 shim；`tmp/` 清理；`logs/` 归档；`scripts/` 拆 harness/spike；基线清零 | ✅ |
| **S5** | 目录形态对齐（参考 Strata engine/src）：`engine/`→`core/`、`families/` 提升根层；CLI 入口 `python -m neolab.core`；守卫与文档同步，无 shim | ✅ |

迁移完成：`scripts/` 已拆成 `scripts/harness/`（进 CI 的冒烟：`import_smoke` · `m6_engine_smoke` ·
`m7_video_smoke` · `m8_ref_smoke`）与 `scripts/spike/`（33 个一次性驱动，归档不进门禁）。21 个兼容 shim 全部删除，
四条守卫基线清零。

搬迁期间旧路径保留**显式 re-export shim**（按实测 import 面逐名导出），S4 收尾统一删除。

---

## 9. 边界（不在本宪法管辖内）

- **Neo-Studio 侧**（LoRA 选择器、outpaint 预处理入口、模式预设）：模式组合属于调用方，Studio 侧实现，不进引擎。
- **GPU 端到端 LoRA 冒烟**：S0-S3 受显存门禁限制，最终确认推迟到 S4 的 Tier C。
- **`minimaxh3.py`（793 行 / 44KB，视频生产验收在用）**：迁移只搬它 import 的东西，**不动本体**。
- **`core/__init__.py` 的 `PYTORCH_CUDA_ALLOC_CONF`**：在 torch 初始化 CUDA 前设环境变量，**import 顺序敏感**。下层包不得在 core 之前触碰 CUDA；Tier B 的 import 遍历覆盖这条。
