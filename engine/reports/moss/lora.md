# M10 · MOSS 家族 LoRA 端侧验真报告（Neo-Studio 出图口径）

生成：2026-12-01（本机 RTX 4090 24G / torch 2.10.0+cu130 / `C:\Users\tony\.unsloth\studio\unsloth_studio` venv）
范围：MOSS-Image 家族 LoRA **注入**在真件引擎里出图的端到端证据（三发写者档）+ 非 GPU 套件 + 家族能力位钉。
参照口径：官方 KSampler 出厂档（25 步 / cfg 2.5 / shift 5.0 / `simple` 调度 / 1024×1024 / int8_convrot / flex 注意力；采样核 = 请求契约默认 `euler`，见第 2 节口径注）。

## 0. 结论（一句话 + 判定表）

MOSS 家族 LoRA 在引擎侧已**真发可用**：三发本机真件 LoRA（拆开形 / 融合形 / kohya 平铺形）在同 seed 同 prompt 下**零 unmapped 全命中**、走前向旁路注入、出图与基座产生可见画面差、同 seed 逐位复现，卸钩后权重逐位还原。UI 侧零改动即出卡（能力位驱动）。

| 判据 | split 发 | fused 发 | kohya 发 |
| --- | --- | --- | --- |
| `not_flat`（非平坦出图） | PASS | PASS | PASS |
| `bitwise_first_step`（首步逐位） | PASS | PASS | PASS |
| `bitwise_reproducible`（同 seed 逐位复现） | PASS | PASS | PASS |
| `lora_targets_gt0`（注入落点数 > 0） | PASS（246） | PASS（168） | PASS（252） |
| `lora_no_unmapped`（零未映射键） | PASS | PASS | PASS |
| `lora_changed_image_gt1`（同 seed 画面差 > 1） | PASS（20.784） | PASS（31.471） | PASS（35.933） |
| `pass`（全表） | **True** | **True** | **True** |

## 1. 口径（能力位 / 注入路径 / forms 语义）

- **能力位与钩子成对**：`capabilities.lora` 打开的前提是家族同时提供 `apply_loras` 与 `release_loras`。MOSS 两者齐备 → `capabilities.lora=True`、`lora_inject_ready=True`。该不变量由家族级回归钉住死：`tests/test_registry_lora_family.py::test_lora_capability_bit_tracks_injection_hooks`，LoRA 能力家族集合钉为 `{qwen21, minimax_h3, krea2, moss}`。
- **注入路径按基座类型分流**（`src/neolab/parts/moss/lora.py`）：
  - **量化基座（本机 int8_convrot / fp8_scaled）** → **前向旁路**（`mode="bypass"`，注册 forward hook 叠增量，卸钩逐位还原）。故本机三发的 `baked=0`、`bypass=targets`。
  - **bf16 普通权重** → **烘焙 + 还原表**（`baked`，`release_loras` 逐张还原）。
  - **永久烘焙**只作为离线工具语义存在，不在运行时路径。
- **`metrics.lora.forms` = 写者档，不是 LoKr 档**：MOSS 的 LoRA 只有 `diffusers`（`.lora_A.` 前缀 / `base_model.model.` 前缀）与 `kohya`（`lora.0.` 前缀 + `.dora_scale` 附属）两档；本次三发分别落 `{"diffusers": 246}` / `{"diffusers": 168}` / `{"kohya": 252}`。`form` 字段随注入条目走完全链：`moss_lora_expand` 携带 → `load_moss_loras` 传播 → `apply_moss_loras` 统计聚合 → 条目 `sample` 可见（本轮把 `form` 打通的改动点）。
- **拆开形 → 融合形段序**：`proj.q/proj.k/proj.v` 切片进 `proj.qkv` 的行段（`fused="proj.qkv"`，`row=[seg*third, third]`），段序 = 源端 `comfy/lora.py:359-369`（`MOSSImage`）的 `(proj.qkv, (0, i*third, third))` 映射，已在本机探针里逐段对账。

## 2. 端侧三发（出图口径）

公共参数（harness `scripts/harness/m6_engine_smoke.py --family=moss`，经 `scripts/harness/gpu_window.py` 开窗）：

- prompt：`a portrait of an elderly woman with silver hair, warm window light, shot on 85mm`（单发，`--limit=1`）
- seed 0 / steps 25 / cfg 2.5 / `--neg=low_quality_blurry` / `--attn=flex` / `--quant=int8` / size 1024×1024（token 4096，grid 128×128）
- 采样链 = 请求契约默认：`sampler=euler`、`scheduler=simple`、`shift=5.0`（harness 不传 `sampler`，落请求契约默认；家族出厂档 `er_sde` 在 `sampling.kernels` 内但本轮未请求 —— UI 不选核时同样是 `euler`，第 6 节那一发的 `request.sampler="euler"` 同档）
- 权重（MOSS 家族默认件，registry 解析）：denoiser `moss_image_sft_int8_convrot.safetensors` + TE `qwen3.5_9b_int8_convrot.safetensors` + VAE `flux2-vae_small.safetensors`
- `--baseline` = 同 seed 同 prompt 加跑一条无 LoRA 对照腿，`lora_pixel_delta` = 两腿 PNG 的 RGB 逐像素平均绝对差（0–255 尺度，`m6_engine_smoke.py:198-206`）

| LoRA 文件（`F:\models\loras\MOSS\`） | 写者档 | rank | targets | bypass | baked | forms（对数） | unmapped | 画面差 | 步时 | 基座步时 | 峰值 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Moss-RealismEnhancer-V1.safetensors`（拆开形，strength 1.0） | diffusers | 16 | 246 | 246 | 0 | `{"diffusers": 246}` | 0 | **20.784** | 0.878 s | 0.710 s | 13780 MiB |
| `moss_pussy_lora_v3.0_face.safetensors`（融合形，strength 1.0） | diffusers | 32 | 168 | 168 | 0 | `{"diffusers": 168}` | 0 | **31.471** | 0.833 s | 0.676 s | 13780 MiB |
| `PenisLoraMossNoTriggerwords.safetensors`（kohya 平铺形，strength 1.0） | kohya | 18 | 252 | 252 | 0 | `{"kohya": 252}` | 0 | **35.933** | 2.660 s | 1.507 s | 13780 MiB |

- 三发的基座腿 LoRA 统计均为 `{"targets": 0, "baked": 0, "bypass": 0, "forms": {}, "unmapped": []}`（基座腿零注入，明账）。
- 段序切片在真件条目里可见（`sample` 摘录）：
  - split 发：`{"param": "layers.0.proj.qkv.weight", "target": "proj.k", "form": "diffusers", "rank": 16, "scale": 1.0, "fused": "proj.qkv", "row": [3072, 3072], "mode": "bypass"}`（拆开形 123/246 条走切片）
  - kohya 发：`{"param": "layers.0.proj.qkv.weight", "target": "proj.k", "form": "kohya", "rank": 18, "scale": 1.0, "fused": "proj.qkv", "row": [3072, 3072], "mode": "bypass"}`（126/252 条走切片）
  - fused 发无切片条目（本就是融合形 `proj.qkv` 直连，168 条全平铺）
- 出图样本：`reports/samples/M10_lora_{split,fused,kohya}_0_moss_1024x1024_0.png`，复现腿 `*_rep_*.png`，基座腿 `*_base_*.png`（逐字节相等判据在 harness 里做）。

## 3. 复现与还原证据

- **同 seed 逐位复现**：三发 `bitwise_reproducible=True`（第二次跑同 payload，PNG 逐字节相等）。
- **卸钩逐位还原（GPU 单测）**：`pytest tests/test_moss_lora.py -m gpu -q` → **1 passed, 19 deselected, 16.60s**（`test_real_lora_on_real_int8_dit_bypass_and_restore`，真件 int8 DiT 上注入→前向→卸钩，权重逐位还原）。
- **真件注入探针**（既有产物，口径与本轮一致）：`scripts/spike/m10_lora_probe.py` → `reports/spike/m10_lora_probe.txt`：int8 DiT + 拆开形 + 融合形 414 条全 bypass、`maxdiff_vs_base=1.09375`、**`restore_bitwise=True`**、`hooks_left=0`；出图影响节 `image_maxdiff=1.1406`、同 seed 逐位复现。
- 7 发本机真件 LoRA 的 plan 面（签名 / 对数 / rank / forms / 分段数 / 宽度校验）全命中且零假阳性，同一探针文件里在账。

- **kohya 平铺形**：`alpha/rank` 折入条目 `scale`（本机发 `alpha=18, rank=18 → scale=1.0`，再乘 strength）。
- **UI 侧不需要开关**：`capabilities.lora` + 模型行缓存里 `engine_family=moss` 即出 LoRA 卡与候选（Neo-Studio `composer.ts` 的能力位驱动路径 + 家族筛选），**无 UI 代码改动**。

## 4. 非 GPU 套件（本轮同步后）

```powershell
& 'C:\Users\tony\.unsloth\studio\unsloth_studio\Scripts\python.exe' -m pytest `
  tests/test_moss_lora.py tests/test_moss_header.py tests/test_registry_lora_family.py tests/test_engine_families.py -q
# 91 passed, 1 skipped（跳过项为 GPU 标记的 test_real_lora_on_real_int8_dit_bypass_and_restore）
```

- `tests/test_moss_lora.py`：断言注入条目与统计里带 `form`，并钉 MOSS 的 `forms` 契约（只允许 `diffusers` / `kohya`）。
- `tests/test_moss_header.py`：新增空 LoRA 统计契约检查（空载统计必须含 `forms` 与 `unmapped`）。
- `tests/test_registry_lora_family.py`：新增 `test_lora_capability_bit_tracks_injection_hooks`（能力位 == `apply_loras`/`release_loras` 成对存在）。
- 本轮附带：对 3 个测试文件跑 `ruff check --fix`（28 处自动修，均为 `I001` 导入块与 `RUF100` 无用 `noqa: E402` 噪声），修后重跑套件仍全绿；余 2 处为仓库存量风格项（`PIE810` / `RUF007`，需 `--unsafe-fixes`），未动。

## 5. 显存窗口与 harness 侧记录

- 三发分别在 `scripts/harness/gpu_window.py` 开窗下跑（`--mode=unload --keep-down` / `--mode=off`），开窗判据用 torch 侧 free（≥15000–17000 MiB），日志：`tmp/m10_lora_split.log`、`tmp/m10_lora_fused.log`、`tmp/m10_lora_kohya.log`。
- **修掉 harness 一个收尾 bug**（`scripts/harness/gpu_window.py`）：`--mode=off` 且非 `--keep-down` 时，恢复段从不写 `rep["restore"]` 且 `ok` 从 `False` 起，收尾打印直接 `KeyError: 'restore'` → 任务已 PASS 但 report 写不出去、退出码丢失、并被误判「恢复失败」（rc=3）。修法：`ok` 从 `True` 起 + 无恢复动作的 mode 落 `{"mode": ..., "skipped": ...}` + 取值统一走 `.get`。
  - 验证：`--mode=off` 空任务 → `restore (off) ok=True ... gate=skipped`、`PASS rc=0`、report 落盘（`reports/gpu_window_selftest.json`）；`--mode=unload` 真恢复路径 → `restore (unload) ok=True in 63.16s free=20832MiB cache=12370MiB gate=ok`（GPU pytest 那一发）。
  - 该文件 lint 计数与 HEAD 一致（5 处存量项，未新增）。
- 步时/峰值口径提示：`lora_step_delta_s` = 同进程内 LoRA 腿减基座腿，**基座腿在 LoRA 腿之后跑，受分配器与热身状态影响，不能当 LoRA 开销定论**（三发的基座步时分别 0.710 / 0.676 / 1.507 s，本身就不齐）。`lora_peak_delta_mib = -120.3`（LoRA 腿峰值反而低于基座腿）同理是进程内先后与缓存状态差异，不是「LoRA 省显存」。kohya 发 `2.66 s/step` 明显高于另两发（252 把 hook 的旁路路径），未归因到行级，留作后续性能题（旁路 hook 数量/切片方式对步时的影响）。


## 6. UI 数据面（Neo-Studio 服务实测，UI 零代码改动）

驱动脚本 = `scripts/harness/m10_ui_gen.py`（走 UI 同一套路由；`8765` 要鉴权时自动退到自起 `8766` 同源引擎）。日志 `tmp/m10_lora_uigen.log`，汇总 `reports/M10_lora_ui.json`。

| 检查 | 实测 |
| --- | --- |
| `GET :8765/engine/manifest` | 200；`capabilities.moss = {lora: True, t2i: True, img2img: True, negative_cfg: True}` → `composer.ts:949` 的 `loraBlock.hidden = !capabilities.lora` 直接出卡 |
| MOSS 家族在 manifest | `families.moss.roles` 三档默认全部给出：denoiser `moss_image_sft_int8_convrot` / te `qwen3.5_9b_int8_convrot` / vae `flux2-vae_small`（+ `lora` 角色，非必填）→ 默认选择器可点名，「找不到默认模型」消失 |
| `GET :8765/engine/models` | 911 行中 `engine_family=moss` **17 行** = 7 denoiser + 5 lora + 3 te + 2 vae；MOSS 的 VAE 行 `vae_kind=image`（UI 图像/视频/音频候选格筛得到） |
| MOSS LoRA 候选 | 5 行：`Moss-RealismEnhancer-V1` / `moss_pussy_lora_v3.0_face` / `moss_pussy_lora_v3.0_8steps` / `MysticXXX-Moss-V1` / `PenisLoraMossNoTriggerwords`（全 `engine_family=moss`） |
| `POST :8765/engine/image/generate` | `202` 作业 `c3c81efa`：`family=moss`、`models={}`（吃家族默认三件）、`lora=[RealismEnhancer:1.0]`、seed 0 / 25 步 / cfg 2.5 / 1024×1024 / int8 / flex → **status=succeeded**，`metrics.lora = {targets: 246, bypass: 246, forms: {"diffusers": 246}, unmapped: []}`，`first_step_bitwise=True`，`mean_step_seconds=0.894`，峰值 13805 MiB，条件 0.455 s，产物 `D:\Work\projects\Neo-Studio\data\output\m10_ui_moss_1024x1024_0.png`（1527751 B） |
| 阶段显存账 | `denoiser_load 5436 → condition_load 13776 → condition 13824 → lora_apply 13868 → sampling 13880 → decode 14650`（`lora_apply` 阶段在账 = 注入发生在采样期） |
| 同队列对照 | 队列里另有一发无 LoRA 的 MOSS T2I（`9a148ead`，`targets=0`，succeeded，1.864 s/步）= UI 侧自己跑过的基线腿 |

- 口径注：这一发的 `sampler` 由请求契约兜底为 **`euler`**（UI 不显式选核时的同一档），与第 2 节三发同档；家族声明的 `er_sde` 未被请求。
- 服务侧快照提示：这台 `:8765` 服务（`neostudio.launcher`，进程起于 11:54）在导入时把 `neolab` 读进内存，**晚于它的代码改动要重启才进它进程**；本轮的 `forms` 统计链（第 8 节）在重启后才会从它的 `metrics.lora` 里露出来。家族缓存是**每请求现读文件**，所以刷新缓存不用重启（本轮就是这么把它从 `unsupported(...)` 掰到 `moss` 的）。

## 7. 家族缓存刷新（UI 出卡的前置，本轮踩平的坑）

- 现象：`:8765/engine/models` 一度给出 `denoiser=moss` 而 `te=unsupported(te_family_unsupported)`、`vae=unsupported(vae_family_unsupported)`、`vae_kind=""` —— MOSS 三件默认在 UI 里点不出。
- 三条坑（已写进 `docs/engine_api.md` 的「TE / VAE 家族识别 → 刷新口径的三条坑」）：① `model_families.clear_family_cache` 落盘在 `Neo-Studio/app/reports/…`，服务读的是进程 CWD 相对的 `Neo-Studio/reports/…`；② `registry` 导入即把缓存读进内存，清空文件后**同进程**重扫会把旧内存值写回（清与扫必须分进程）；③ 默认清理只动 `unsupported(...)`，`vae_kind: -> ""` 这类空值粘性不重算。
- 本轮口径 = 对三根（`neo-engine-lab` / `Neo-Studio` / `Neo-Studio/app`）**删档 + 新进程重扫**（`registry.list_models(MODEL_ROOT)`），结果：911 行 / 17 行签成 `moss` / `vae_kind=image` 9 行；备份文件 `*.bak-m10lora`（旧 `.bak-mossfix` 保留）。


## 8. 已知边界（与 LoRA 无关的 MOSS 卡点）

- MOSS 家族状态仍是 **`preview`**：LoRA 注入已通，**参图条件面**（参考图 / 非方形）仍 `component_not_ready`；`er_sde` 逐步 parity 未跑（公式逐行对齐上游，未做逐步对账）。
- 融合核 parity 按缺件显式 `not_ready`（与 LoRA 无关）。
- 家族缓存是 **CWD 相对**：每个 Neo-Studio / 引擎工作目录都要各自刷过 MOSS 家族缓存（本轮默认模型修复已为 Neo-Studio 根刷好，带 `.bak-mossfix` 备份）；UI 侧 MOSS 行 `engine_family=moss` 是出卡前提。
- 基座为 int8 时 `baked` 恒为 0（走旁路）；bf16 基座的烘焙路径有单测覆盖，端侧未发（本机无 bf16 MOSS 主件跑端侧）。

## 9. 产物清单

- 报告 JSON：`reports/M10_lora_split.json`、`reports/M10_lora_fused.json`、`reports/M10_lora_kohya.json`
- 出图 PNG：`reports/samples/M10_lora_{split,fused,kohya}_0_moss_1024x1024_0.png`（+ `*_rep_` / `*_base_` 同网格）
- 运行日志：`tmp/m10_lora_split.log`、`tmp/m10_lora_fused.log`、`tmp/m10_lora_kohya.log`、`tmp/m10_lora_gpupytest.log`
- 窗口报告：`reports/gpu_window.json`（逐发覆写）、`reports/gpu_window_m10_gpupytest.json`、`reports/gpu_window_selftest.json`
- 既有探针：`reports/spike/m10_lora_probe.txt` + `reports/spike/m10_lora_image.png`

## 10. 本轮代码/文档改动点（与 LoRA 相关）

- `src/neolab/parts/moss/lora.py`：模块定位由「识别 only」改为「识别 + 注入」；`moss_lora_expand` 携带写者 `form`；`load_moss_loras` 传播 `form`；`apply_moss_loras` 统计聚合 `forms`（空载统计同样含 `forms`）。
- `src/neolab/engine/families/moss.py`：空 LoRA 返回路径补 `"forms": {}`（与 `apply_loras`/`release_loras` 的统计形状一致）。
- `docs/engine_api.md`：注入路径三分（量化=旁路 / bf16=烘焙+还原表 / 永久烘焙=离线）、`parts/moss/lora.py` 进 LoRA 实现清单、MOSS 家族签名规则、`engine_family` LoRA 枚举含 `moss`、能力位与注入钩子成对规则、`metrics.lora.forms` 对 MOSS 是 `diffusers`/`kohya` 非 LoKr、CWD 相对家族缓存刷新规则。
- `scripts/harness/gpu_window.py`：`--mode=off` 收尾 `KeyError` 修复（见第 5 节）。
- 测试：`tests/test_moss_lora.py`、`tests/test_moss_header.py`、`tests/test_registry_lora_family.py`（+ 3 个测试文件 lint 自动修）。

