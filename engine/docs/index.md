> **中文**（本文，主档）· **English**: [index.en.md](index.en.md)

# 文档索引（neolab 引擎）

文档按**功能模块**组织，不按里程碑编号（依据：`.clinerules/env.md`「现在开始不用里程碑编号……
直接基于功能模块命名」）。本目录与 `README.md` 已不带里程碑编号；旧编号只剩在
`reports/` 的证据正文与 `src/`、`tests/`、`scripts/` 的溯源注释里（那是历史账，不追改）。
新旧对照表在 [`reports/index.md`](../reports/index.md) §3。

---

## 1. 文档分层

| 层 | 文件 | 读它干什么 |
|---|---|---|
| 入口 | [`../README.md`](../README.md) | 项目是什么、模块地图、命令行入口、许可 |
| 宪法 | [`architecture.md`](architecture.md) | **分层与依赖方向的唯一权威**；改代码前先读；`tests/test_architecture.py` 按它执法（R1–R5 + 棘轮基线） |
| 契约 | [`engine_api.md`](engine_api.md) | **只放契约本身**：HTTP 路由、CLI 入口与退出码、请求体、作业快照、错误码。机制拆在下列二级文档 |
| 二级·契约外围 | [`cli.md`](cli.md) | CLI 参数面全表（flag 与请求体同一份契约字段）、两条腿怎么选 |
| 二级·机制 | [`families.md`](families.md) | 家族识别（TE / VAE）、请求面插件、阶段机与角色契约、装载瞬态 |
| 二级·机制 | [`lora.md`](lora.md) | LoRA 注入（通用能力）与 LoRA 家族识别 |
| 二级·机制 | [`attn-backends.md`](attn-backends.md) | 注意力后端 flex / flex_fused / sage / sol 的取舍与验收 |
| 二级·机制 | [`distill.md`](distill.md) | 蒸馏 adapter（pi-H3）、DWD 像素精修档、VDN-H3 运行时补丁 |
| 二级·机制 | [`video-modes.md`](video-modes.md) | 锚点腿 / 参考腿权重口径、帧网格、产物 |
| 二级·机制 | [`continuation.md`](continuation.md) | 续接链（`continue_from`，E1 锚点原语） |
| 二级·运行 | [`vram-window.md`](vram-window.md) | 显存窗口、provider 泛化、常驻服务闲置让卡 |
| 二级·运行 | [`session-reuse.md`](session-reuse.md) | 会话复用（缓存键与动态显存调度）、预装载与就绪探测 |
| 二级·运行 | [`model-index.md`](model-index.md) | `list_models` 进程内 memo、模型取件与缺口清单 |
| 二级·观测 | [`observability.md`](observability.md) | 逐段计时账、显存遥测、实时计时日志、出处内嵌 |
| 二级·样例 | [`samples.md`](samples.md) | **真机样例与实测性能账**（逐步补齐） |
| 二级·加速 | [`acceleration.md`](acceleration.md) | **加速面测试用例与实测总结**：每种加速方式 → 可复制命令 + 本机实测账 + 取舍结论；`scripts/perf/accel_cases.py` 是本机复现入口 |
| 家族 | [`z_image.md`](z_image.md) | Z-Image 的识别面、DiT 几何、采样链、LoRA、性能账 |
| 机制 | [`plato_keys.md`](plato_keys.md) | Plato Keys（H3 条件塔 donor 投影）：原理、key 格式、标定管线、当前账 |
| 机制 | [`director-continuity-spike.md`](director-continuity-spike.md) | E1 锚点原语 / 续接链：记录 store、前缀钉扎、链拼接的规格、parity 判据与出局条件 |
| 运行 | [`../RUNTIME.md`](../RUNTIME.md) | 解释器、三个环境变量、测试 lane 与资源门禁、启动期 import 预算 |
| 证据 | [`../reports/index.md`](../reports/index.md) | 验收报告与判定表按模块归档；旧里程碑名对照；运行时落点清单 |
| 技能 | [`../skills/neolab/SKILL.md`](../skills/neolab/SKILL.md) | agent 任务式 cookbook：出图/出片/查询/常驻服务/取件/预装载/显存窗口的可复制配方（Kilo 经根 `kilo.json` 的 `skills.paths` 自动加载；契约权威仍是 `engine_api.md`） |

读顺序：README → architecture → engine_api → RUNTIME → reports/index。
**架构问题看 `architecture.md`，接口问题看 `engine_api.md`，机制问题看上表对应二级文档，
数值/性能账看 `samples.md` 与 `reports/`。**

---

## 2. 功能模块 → 代码 → 文档 → 证据

| 模块 | 代码 | 文档 | 证据 |
|---|---|---|---|
| 量化与挂载基座 | `src/neolab/quant/`（header · mount · sidecar · model_index · dequant · gguf · anatomy） | `architecture.md` §2 `quant/` | `reports/quant/` |
| 引擎核心运行时 | `src/neolab/core/`（api · schema · registry · manifest · sampler · image · video · image_prep · server · jobs · cli · session · pipeline · timing · catalog · acquire · wizard） | `engine_api.md`（契约）+ [`session-reuse.md`](session-reuse.md) + [`observability.md`](observability.md) + [`cli.md`](cli.md) | `reports/engine-core/` |
| 家族插件 | `src/neolab/families/`（base · minimaxh3 · qwen21 · krea2 · moss · z_image） | `architecture.md` §4「加一个家族要动哪几个文件」+ [`families.md`](families.md) | 按家族分目录，见下 |
| ├ H3 视频 | `families/minimaxh3.py` + `parts/h3/` + `parts/qwen3vl/` | [`video-modes.md`](video-modes.md) + [`continuation.md`](continuation.md) + [`distill.md`](distill.md) + `plato_keys.md` + `director-continuity-spike.md` | `reports/h3/` + `reports/plato/` |
| ├ 图像（krea2 / q21 / flux2） | `families/{krea2,qwen21}.py` + `parts/{krea2,q21,flux2}/` | — | `reports/images/` |
| ├ MOSS-Image | `families/moss.py` + `parts/moss/` | — | `reports/moss/` |
| └ Z-Image | `families/z_image.py` + `parts/z_image/` | `z_image.md` | `reports/spike/` + `reports/perf/` |
| 模型零件（按资产分组） | `src/neolab/parts/`（qwen3vl · q21 · krea2 · h3 · moss · z_image · flux2） | `architecture.md` §2 `parts/`（**为什么按资产而不按家族分组**） | 随家族 |
| LoRA | `core/registry.lora_family` + 家族注入腿 | [`lora.md`](lora.md) | `reports/images/` |
| 注意力后端 | 家族 `attn_modes` 词表 + 采样腿 | [`attn-backends.md`](attn-backends.md) | `reports/perf/` |
| 显存窗口 | `scripts/harness/gpu_window.py` + serve 让卡 | [`vram-window.md`](vram-window.md) | `reports/engine-core/` |
| 模型索引与取件 | `core/catalog` · `core/acquire` | [`model-index.md`](model-index.md) | `reports/engine-core/` |
| 叶子工具 | `src/neolab/{errors.py,media/,metrics/}` | `architecture.md` §2 | `reports/media/` |
| 驱动与工具 | `scripts/{harness,spike,perf}/` · `tools/` | `architecture.md` §2「不是库，不被 import」+ §7 三层门禁 | `reports/{perf,spike}/` |
| 样例与实测账 | —（产物根） | [`samples.md`](samples.md) | `<产物根>/timings.jsonl` |
| 加速面 | 家族 `attn_modes` / 调度器 / 量化 / LoRA / adapter | [`acceleration.md`](acceleration.md) | `reports/perf/` + `scripts/perf/accel_cases.py` |

**`parts/` 按模型资产分组、不按引擎家族分组**（`architecture.md` §2）：Qwen3VL 的
tokenizer / TE / 视觉塔 / VAE 被 h3 · q21 · krea2 交叉共用，按家族分会导致家族之间互相 import。

---

## 3. 家族状态

| 家族 | 引擎声明 | 零件 | 状态 |
|---|---|---|---|
| `minimax_h3` | `families/minimaxh3.py` | `parts/h3/` · `parts/qwen3vl/` | **完成**：t2va 双流（`17n+5` 帧网格）、fl2va 首尾帧锚点、ref2va 全参考（图 ≤9 / 视频 ≤3 / 音频 ≤3）、TAE 预览、latent 上采样 |
| `krea2` | `families/krea2.py` | `parts/krea2/` · `parts/qwen3vl/` | **完成**：T2I、参考编辑、LoRA（`capabilities.lora=True`） |
| `qwen21` | `families/qwen21.py` | `parts/q21/` · `parts/qwen3vl/` | **完成**：T2I、参考编辑 |
| `moss` | `families/moss.py` | `parts/moss/` | **进行中·preview**：识别面 + DiT 骨架/装载 + T2I 主路前向 + `predict` + Qwen3.5 条件塔 + LoRA 注入本机验真；卡在参图条件面 |
| `z_image` | `families/z_image.py` | `parts/z_image/` · `parts/flux2/` | **完成**：DiT-only 一刀已验真；TE(Qwen3-4B) 与 AE(Flux.1 16ch) 已接 |
| `flux2` | 无家族声明 | `parts/flux2/ae.py` | **零件已备、家族未接**：只有 AE 件，被 `z_image` 借用 |

---

## 4. 验证门禁（三层）

| 层 | 命令 | 吃显存 |
|---|---|---|
| Tier A | `python -m pytest tests -q --tb=short` | 否 |
| Tier B | `python scripts/harness/import_smoke.py` | 否 |
| Tier C | `scripts/harness/gpu_window.py` 包 `m6_engine_smoke.py` + `m6_bench.py` | 是（~20 GB，门禁放行才跑） |

GPU 门禁 `python tools/gpu_gate.py`；lane 切分与资源门禁见 [`../RUNTIME.md`](../RUNTIME.md)。
Tier C 基线 13.9 GB / 10.9 s，账在 `reports/engine-core/validation.md`。