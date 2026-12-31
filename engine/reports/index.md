# reports/ 目录索引

证据档案按**功能模块**归档（不再按里程碑编号）。导航入口在 [`docs/index.md`](../docs/index.md)。

---

## 1. 目录树

```
reports/
  index.md                  本文件
  quant/                    量化与挂载基座（无模型知识）
  h3/                       H3 视频家族
  images/                   图像引擎与图像家族（krea2 / q21 / flux2）
  moss/                     MOSS-Image 家族
  engine-core/              engine/ 核心运行时（api/server/cli/registry/session/vram/启动预算）
  media/                    media/ + metrics/ 叶子工具
  perf/                     [保留] 跨家族性能对标
  tela/                    外部 Provider tela 评估（evaluation.md + raw/）
  comfyui-provider/         外部 Provider ComfyUI 评估（evaluation.md + raw/）
  llm_providers/            LLM provider 协调（Strata/LM Studio/Ollama 适配器 + 启动期 VRAM 上限测量 + 弹性实测 2026-12-16）
  spike/                    [保留] 一次性探针归档
  engine/                   [运行时落点，勿动] NEO_OUT_ROOT 默认产物根
  embeds/                   [运行时落点，勿动] minimaxh3 的 prompt 嵌入缓存
  samples/                  [运行时落点，勿动] harness 冒烟产物根
  scratch/                  [gitignored] 一次性脚本
  gpu_window*.json          [运行时落点，勿动] scripts/harness/gpu_window.py 的账本
  cli_*/                    [gitignored] CLI 冒烟产物
  <未入库逐发产物>            [勿动] *.pt / *.png / *.mp4 / *.log / *.json，见 §4
```

`engine-core/` 而不叫 `engine/`，是为了不与运行时产物根 `reports/engine/` 撞名。
`z-image/` 未建目录：Z-Image 的证据当前全在 `spike/`（探针 txt/json）、`perf/`（性能对标）
与顶层 `zimage_dit_parity.json`（未入库），活文档在 [`docs/z_image.md`](../docs/z_image.md)。

---

## 2. 模块 → 证据

| 模块 | 代码 | 证据 |
|---|---|---|
| 量化基座 | `src/neolab/quant/` | `quant/anatomy.md` |
| H3 视频家族 | `families/minimaxh3.py` + `parts/h3/` + `parts/qwen3vl/` | `h3/{heartbeat,text-encoder,vram-quality,ecosystem,video-engine,ref2va,validation,int8-fc1-regression,pi_h3,dwd,two-pass-ab}.md` |
| VDN-H3 R3 GPU 验收 | `scripts/harness/gpu_window.py` + 打包机 temp 验收脚本（`gpu_accept_vdn.py`） | `gpu_accept_vdn.json`（overall=true，4 腿：baseline/parity/full/standard+turbo，peak 7.2–14.5 GiB）**未入库**（2026-12-31 全仓 glob + `git ls-files` 均无；重跑补档为发布后待办） |
| 图像引擎与家族 | `core/{image,image_prep}.py` + `families/{krea2,qwen21}.py` + `parts/{krea2,q21,flux2}/` | `images/{plan,keymap,shapes,vae-te-parity,t2i-parity,ref-edit-parity,qwen21-processor-transformers526}.md` + `images/quant-tiers/` |
| MOSS-Image 家族 | `families/moss.py` + `parts/moss/` | `moss/acceptance.md`（家族验收明细）· `moss/lora.md` |
| 引擎核心运行时 | `engine/{api,server,cli,registry,session,pipeline,sampler,manifest,jobs}.py` | `engine-core/{families-api,validation,startup-import-budget,comfyui-loading-comparison,block-streaming-image-families,phase0-residency-calibration,phase12-e2e-serve-verification,continuation-spike,continuation-chain-tier-c}.md` |
| 批量出片（batch_video） | `core/{batch,api,jobs,schema,server}.py` + 宿主 `gen.ts`/`loop.ts` | `engine-core/batch-video.md`（批路径 vs 逐发对比真机账 + RAM 闸逼 TE 重读 / 批路径免疫；含逐段首尾帧与逐段参考面契约） |
| serve 弹性（闲置让卡）+ 旋钮目录 | `core/{api,server,session,cli,knobs}.py` | `engine-core/serve-elasticity.md`（真机端到端：出图 + **出片**压力档让卡实测、`--yield off` 对照、参数拒绝路径、宿主 RAM 约束） |
| 叶子工具 | `src/neolab/{media,metrics}/` + `errors.py` | `media/review.md` |
| 性能对标 | `scripts/perf/` + `tools/reference/` | `perf/`（保留原名） |
| 视频性能实测（12GB / 4070 Ti） | `scripts/perf/{h3_video_bench,vp_batch_leg,vp_summarize,vp_t0_matrix,vp_t0_piflow}.py` + `scripts/harness/gpu_window.py` | `perf/video-perf-report.md`（T3–T9 全腿真机账 + T0 决策映射 `perf/t0/T0-findings.md`） |
| 外部 Provider 对标 | `scripts/perf/provider_ab.py` + `scripts/harness/gpu_window.py` | `tela/evaluation.md` · `comfyui-provider/evaluation.md`（原始账在各自 `raw/`） |
| LLM provider 协调 | `scripts/harness/llm_providers.py` + `scripts/harness/gpu_window.py` | `llm_providers/evaluation.md` |
| 一次性探针 | `scripts/spike/` | `spike/`（保留原名） |

---

## 3. 旧里程碑名 → 新路径

| 旧 | 新 |
|---|---|
| `M1_findings.md` | `quant/anatomy.md` |
| `M2_findings.md` | `h3/heartbeat.md` |
| `M2b_findings.md` | `h3/text-encoder.md` |
| `M3_findings.md` | `h3/vram-quality.md` |
| `M4_findings.md` | `h3/ecosystem.md` |
| `M5_plan.md` | `images/plan.md` |
| `M5_keys.md` | `images/keymap.md` |
| `M5_shapes.md` | `images/shapes.md` |
| `M5_a2b.md` | `images/vae-te-parity.md` |
| `M5_a3.md` | `images/t2i-parity.md` |
| `M5_a4.md` | `images/ref-edit-parity.md` |
| `M6.md` | `engine-core/families-api.md` |
| `M6_engine_validation.md` | `engine-core/validation.md`（+ 同名 `.json`） |
| `M7.md` | `h3/video-engine.md` |
| `M7_engine_validation.md` | `h3/validation.md`（+ 同名 `.json`） |
| `M8.md` | `h3/ref2va.md` |
| `M10_lora.md` | `moss/lora.md` |
| `REVIEW_media.md` | `media/review.md` |
| `startup_import_budget.md` | `engine-core/startup-import-budget.md` |
| `comfyui_loading_comparison.md` | `engine-core/comfyui-loading-comparison.md` |
| `M5_b4_quant/` | `images/quant-tiers/` |

字母后缀的编号（`M4a`、`M5a`/`M5b`、`M8a`/`M8b`/`M8c`、`M9b`/`M9c`、`M10b`/`M10c` 等）是
里程碑**内部的分刀标记**，不是独立里程碑。本目录的报告正文保留它们（证据账，改了会对不上当时的
run 键与探针脚本名）；`docs/` 与 `README.md` 已不再使用，代码侧只在溯源注释里残留。

随报告一起搬进模块目录的入库产物件（**文件名不变**，run 键名被复跑命令引用）：
`h3/` 收 16 件（`heartbeat*.mp4`、`m4_*.mp4`、`pika8.mp4`、`turbo4/8.mp4`、`base20.mp4`、
`decode_final.mp4`、`engine_cat_final.mp4`、`ref_cat_euler8.mp4`、`probe_{tae,vae}_conv.jpg`）；
`images/` 收 8 件对账脚本与提示词（`_cmp_refA.py`、`_comfy_e2e_refB.py`、`_probe_*.py`、
`_prompt_ref{A,B}.txt`、`_meta_refAB.txt`）。

---

## 4. 运行时落点与未入库产物（**不要搬**）

两类东西留在 `reports/` 顶层或原目录，是有意为之：

1. **运行时落点**——代码写死的路径，搬了要改代码或破坏跨项目契约：
   `engine/`（`core/api.py` 的 `DEFAULT_OUT_ROOT`）、`engine_model_families.json`
   （`core/registry.py` 的 `FAMILY_CACHE`，**Studio（studio/ 子树）按 CWD 相对读它**）、
   `embeds/`（`families/minimaxh3.py` 的 `EMBEDS_CACHE`）、`samples/`（harness 冒烟根）、
   `gpu_window*.json`（`scripts/harness/gpu_window.py`）、`pi_h3_accept.json` /
   `dwd_accept.json`（`scripts/harness/pi_h3_accept.py` / `dwd_accept.py` 的验收账本，
   证据文档在 `h3/pi_h3.md`）。
2. **未入库的逐发产物**——`*.pt` / `*.png` / `*.mp4` / `*.log` / `*.json`。
   `.gitignore` 的模式是**顶层限定**的（`reports/*.json` 而非 `reports/**/*.json`），
   一旦搬进子目录就会全部失去忽略、变成未跟踪件。所以它们留在顶层，文档按原路径引用。
   2026-12-10 已 sweep 一轮：清掉历史逐发产物 249 件（~1.04 GB，大头是 `.pt` 轨迹/潜变量转储），
   保留测试 fixture（见下）、`engine_model_families.json`、验收账本（`pi_h3_accept.json` /
   `dwd_accept.json`）与 `gpu_window*.json`；忽略模式保留，新产物照旧落顶层并被忽略。
   **事故记录**：该轮误删了三份测试真读盘的 keymap fixture（`keys.json` / `keys_ref2va.json` /
   `keys_m5.json`，当时保护名单只登记了两份 sigma 基线），fast lane 收集期即红；
   已用 `scripts/spike/list_keys.py` 与 `scripts/spike/m5_keys.py` 原地再生并全量复跑通过
   （`keys.json` 的源是 `turbo/fasth3_omniref_8step_pruned_int8_convrot.safetensors`，
   键集含社区剪枝独有的 `to_gate_compress`，与 `tests/test_keymap_h3.py` 的 unsupported 名单对账一致）。

> 再清一轮直接删顶层未跟踪件即可（模式顶层限定，删除不涉及 `.gitignore` 改动）；
> 「搬进子目录」才需要把模式改递归。`samples/`、`engine/`、`embeds/`、`cli_*/` 是运行时落点，未动。
> `perf/` 同日清过一轮：删无引用的 `_*` 运行日志、`m21_*` 逐发转储、attn 探针产物与对照视频
> （约 325 件）；已入库件与两份对标报告引用的证据 json 全保留（`perf/` 现约 79 件 / 0.6 MB）。

被测试真读盘的 fixture 都在顶层、**不搬、不清**（没有 skip 守卫 —— 缺文件就是 ERROR，不是 skip）：

| fixture | 读它的测试 | 再生命令（模型根就位时） |
| --- | --- | --- |
| `M5_b12_int8.json` / `M5_a3_e2e_int8.json` | `tests/test_engine_families.py` | 历史 e2e 产物，**不可再生**，删了只能从备份找 |
| `keys.json` | `tests/test_keymap_h3.py` | `scripts/spike/list_keys.py <turbo/fasth3_omniref_8step_pruned_int8_convrot.safetensors> reports/keys.json` |
| `keys_ref2va.json` | `tests/test_keymap_h3.py` | `scripts/spike/list_keys.py <MiniMaxH3/minimax_h3_ref2va_int8_convrot.safetensors> reports/keys_ref2va.json` |
| `keys_m5.json` | `tests/test_keymap_image.py` / `tests/test_model_krea2_units.py` | `scripts/spike/m5_keys.py`（默认落点即 `reports/keys_m5.json`） |

清理顶层未跟踪件前，先对照本表与 `tests/` 里的 `reports` 字面量。

---

## 5. 已知死链（历史件，已不在库；不新建空文件去填）

| 死链 | 出处 | 处理 |
|---|---|---|
| `reports/M3_parity.md` | `parts/h3/sigmas.py` | 已改指 `tests/test_m3_parity.py` + `h3/vram-quality.md` |
| `reports/M5_dit_te.md` | `parts/qwen3vl/te.py` | 已改指 `images/vae-te-parity.md` |
| `reports/spike/m10_moss_facts.md` | `parts/moss/keymap.py` | 已标注，改指 `spike/m10_facts_dump.txt` |
| `reports/spike/m10_dit_header.json` | `parts/moss/te.py` | 已标注，改指 `spike/m10_facts_dump.txt` |
| `reports/perf/_decode_probe.log` | `engine/session.py` | 已标注，改指 `_decode_probe.py` |
| `reports/perf/_unload_ram.log` | `scripts/harness/gpu_window.py` | 未改（归档脚本），探针 `_unload_ram_probe.py` 在库 |
| `reports/_q21_mem.py` | `engine-core/families-api.md` ×3 | 未改（历史探针，未入库） |
| `reports/zimage_dit_profile_*.json` | `perf/zimage_vs_comfyui.md` | 未改（`perf/` 保留原名，本轮不动） |
| `reports/M5_findings.md`、`reports/M4a_findings.md` | `images/plan.md`、`h3/ecosystem.md` | 计划件从未落地，已就地标注 |
| `reports/spike/upstream/*`（`ldm_moss_image_model.py`、`supported_models.py`、`ops.py`） | `parts/moss/{dit,te}.py`、`families/moss.py`、`scripts/spike/{moss_ref_runner,m10_probe_families}.py`、`tests/test_moss_{dit_forward,ref_runner_parity}.py` | **本机只读参照源件，不入库**（`.gitignore` 有 `reports/spike/upstream/`）；本机当前不在盘上，缺它时 parity 测试按设计 skip / 显式 not_ready |
| `reports/perf/gpu_window.json` | `scripts/perf/_zimage_parity_ledger.py` | 已改指 `reports/gpu_window.json`（账本落在 `reports/` 顶层，不在 `perf/`） |