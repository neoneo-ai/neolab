> **中文**（本文，主档）· **English**: [plato_keys.en.md](plato_keys.en.md)

# Plato Keys（donor TE 投影）：小号塔冒充大号塔条件的账

H3 的条件塔是 Qwen3-VL-**32B**（bf16 ~48 GiB；生产 int8 码直挂常驻 ~24 GiB），每次生成装载它又慢又吃内存。
Plato Keys 改用同家族小号塔 Qwen3-VL-**8B**（码 ~9 GiB）编码，再用一把**学出来的仿射映射**把它的 hidden
投影到 target 条件空间（32B text 塔第 50 层=末层、final-norm 前、5120-d），逼近 32B 本尊会给的条件向量。
映射字典只有三个张量（~80 MB safetensors），落模型根 `plato_keys/`，仓库不存。
语料可带参考图条目，额外产**视觉支**（第二套仿射 `weight_vision/...`，标准名与 tela/ComfyUI-PlatoKeys 互通）：
fl2va 首尾帧锚点、ref2va 参考的视觉块（tag==0 行）走视觉支投影，t2va 纯文本走文本支 —— 一把 dual key 覆盖三种出片形态。

出处：idea 借自 tela（sfumato-ai/tela，**BUSL-1.1**）——只借 idea 与公开算法（表征相似性 + ridge 投影），
**不抄 tela 源码**；实现栈纯 torch + safetensors。质量账见 §5，边界见 §6。

## 1. 原理：学一本翻译字典

- **观察**：同家族模型对同一段文本的内部表征近似线性相关（表征相似性的经典结论）。
- **目标**：找仿射映射使 `donor_hidden (4096-d)` 尽量像 `target_hidden (5120-d)`：
  `conditioning ≈ (donor_hidden - mu_x) @ Wᵀ + mu_y`，W 为 [5120, 4096]。
- **学法**：平行语料（同一批 prompt 同时喂两塔、token 逐行对齐）→ **ridge 回归**闭式解
  （`parts/h3/plato.py:ridge_solve`）：去均值后 `W = (XcᵀXc + λI)⁻¹ XcᵀYc`。全程 float64 解、收尾降 fp32
  ——Gram 矩阵条件数可能很差，fp32 直接解会炸；λ 是 Tikhonov 阻尼（默认 1e-3），防奇异、维数差大时尤要。
- **质量度量**：`cosine_fidelity` = 投影 vs target 的逐 token 余弦相似度均值。**holdout 档才是诚实读数**；
  in-sample 在欠定时会虚高到 ~1.0，不能当质量看（§5 前两轮的教训）。
- **视觉支**：视觉块行（tag==0：fl2va 锚点 / ref2va 参考图与视频）在 donor/target 里由视觉塔喂出，
  分布与文本行不同 —— 不是同一条仿射能管的。所以视觉支是**独立的第二套 ridge**
  （`weight_vision/mu_x_vision/mu_y_vision`，同形），apply 按逐行 tags 路由：tag==0 行走视觉仿射、
  其余走文本仿射。**key 无 vision 分量而遇视觉行 = 显式拒**（tela 是把视觉行静默走文本仿射，这点不学）。

## 2. key 文件格式

落点：模型根 `plato_keys/`（资产不进仓库；R6：零件层不落地资产路径）。

| 张量 | 形状 | dtype | 含义 |
|---|---|---|---|
| `weight` | (5120, 4096) | fp32 | 文本支投影矩阵 [d_target, d_source] |
| `mu_x` | (4096,) | fp32 | donor 均值 |
| `mu_y` | (5120,) | fp32 | target 均值 |
| `weight_vision` / `mu_x_vision` / `mu_y_vision` | 同上 | fp32 | 视觉支仿射（dual key 才有；标准名，与 tela / ComfyUI-PlatoKeys 互通） |

投影：文本行 `(hidden - mu_x) @ weight.T + mu_y`；带 tags 时 tag==0 行走视觉支同式。
`has_vision(key)` 按标准名张量在场判（与 tela 同口径）。

metadata：`plato.schema`（=ridge）、`plato.contrast`（=文本 holdout 读数；切不出 holdout 时退 train 档）、
`contrast_train` / `contrast_holdout`、`n_train_tokens` / `n_holdout_tokens`、`holdout_every`、
`donor` / `target` 路径；dual key 另加 `vision_contrast_train` / `vision_contrast_holdout` /
`n_vision_train_tokens` / `n_vision_holdout_tokens`。读写口：`parts/h3/plato.py:save_plato_key(vision=...)` /
`load_plato_key`。

`donor` / `target` 记**可分发口径**（`parts/h3/plato.py:record_meta_path` / `resolve_meta_path`，
存侧/装载侧共用一份）：在模型根下记根相对路径（换机器按当前模型根解析），不在根下记绝对原样；
装载侧件不在 = 显式 `plato_donor_missing`，不猜不抄。key 与快照因此跨机器移植。

schema 词表：`ridge`（当前唯一实现）/ `procrustes`（tela/ComfyUI 的另一套 R/means/scale 口径，
**apply 显式 `NotImplementedError`**，不静默投错）。`token0_sink`（tela 的可选 row-0 sink 替换）
不引入 —— 本引擎 conditioning 口径本就不做 sink 替换。

## 3. 标定管线（`tools/calibrate_plato_key.py`）

三条路（互斥挑一条）：

- **GPU 路**（默认，`collect_hiddens` **sequential** 收数——24G 显存装不下两塔，峰值 RAM = target 一档）：
  1. target 先：`load_te_full(quant="int8")` 码直挂（免 bf16 的 48 GiB）+ `attach_te_streaming` 逐层流式上卡
     + `build_presentation`/`encode_presentation`（`te_layer` = header `num_hidden_layers` = 50，
     hook 在 `layers[49]`，末层未归一化 hidden，与生产 `text_embeds` 同源，标定数值对齐 DiT 真实吃的条件）；
  2. target 全编完 → 释放 → donor 后：`load_donor_full` **整模**（visual + language_model，int8 码直挂，
     键映射 `model.visual.*` 原样 / 其余 `model.*` -> `model.language_model.*`，lm_head 跳过）
     + 同一套 `encode_presentation`（末层 hidden，4096-d）；
  3. 带参考图的条目走视觉支：`reference_pixels`（短边 512，生产 ref2va 几何）-> `patchify_image`
     -> `build_presentation`（视觉块 tag=0）；两塔吃同一份像素表/同一份 ids，
     行对齐由构造保证 + 逐条 ids/行数校验；**两塔 patchify 几何必须全同**
     （`check_vision_geometry`：patch/temporal/in_ch/merge，不合显式拒）；
  4. 收完按 tags 拆行：tag==0 -> 视觉矩阵组，其余 -> 文本矩阵组，两套独立喂 ridge。
- **数学路**（`--from-hiddens X Y [--vision-x VX --vision-y VY]`）：读预抽取的 donor/target hidden
  （.pt，各 [N, d]），不装编码器、纯 CPU——in-sample 读数，扫 λ 用。
- **快照重解**（`--from-snapshot <out>.hiddens.pt`）：读 GPU 路 `--save-hiddens` 的产物
  （`{"x","y","counts"}`，视觉支另有 `x_vis/y_vis/counts_vis`，另带 `donor`/`target` 可分发记录），
  **holdout 切分保留**、λ/切分可重跑，免再占 GPU；donor/target 绑定跟着快照继承进新 key。
  带 `donor`/`target` 字段之前的老快照重解出的 key 无绑定，装载侧显式拒（不装成有）。

holdout 语义（`calibrate_holdout`）：**按 prompt 交错切分**（`i % holdout_every == 0` 入 holdout，默认 5 ≈ 20%），
ridge 只在 train 行上解，holdout 与 train 同分布；`contrast_train`（in-sample）与 `contrast_holdout`
（out-of-sample）两档分开报，文本/视觉两套。`holdout_every<=1` 或切不出 = 退回全 in-sample（holdout 档为空）。

**视觉支闸**：视觉行存在但 `N_vis_train < d_source` = 欠定，**显式拒**（不静默产死记硬背的 key）；
视觉支 d_source 与文本支不齐（不是同一发 donor）也显式拒。

语料：`reports/plato/calib_prompts_h3_t2va.txt`（文本版，103 条 / 17824 token / 平均 173）与
`reports/plato/calib_prompts_h3_t2va_dual.txt`（dual 版，同 103 条，其中 **52 条带参考图**——
i%2==0 的条目循环挂 16 张合成图）。格式 = T2VA 三字段模板（`integrated_multimodal_description` /
`overall_soundscape` / `non_diegetic_music`），条内多行整体拼接、条与条用 `===`（或 `---`）分隔；
块内可选 `reference_images:` 行 = 参考图字段（`;`/`,` 分隔路径，**相对路径按语料文件目录解析**、
不进 prompt 文本；缺件在收数前显式退）。无分隔行 = 行模式（一行一条，兼容旧起步集）。
参考图不入库（`data/calib_vision/` 在 .gitignore）：`scripts/spike/make_calib_vision_images.py`
确定性重画（五族合成内容 × 三种宽高比）；换真实照片 = 语料字段指真实路径，工具不挑图不裁图。

**条件数纪律**：`N_train ≥ d_source`（8B = 4096，4B = 2560），文本/视觉支同一规则，低于此字典就是
死记硬背（§5 第二轮教训）。参照系：tela 用 240 条 prompt；目标 train ratio 3–5×。

**GPU 窗纪律**（硬口径）：必须包 `scripts/harness/gpu_window.py` 跑；`--hold-down` 防 Strata 自动回卡；
**运行中不与 Strata（basalt）会话交互**（交互 = 自动 load 回卡，显存账即崩）；跑完窗自动恢复。
工具口径与 CLI 同款：stdout 恒为末尾一份 JSON 报告、进度走 stderr。

参数面（`--help` 为准，主干）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--donor` | 必填（GPU 路） | donor 条件器 safetensors（Qwen3-VL 4B/8B，**整模**：带 `model.visual.*`） |
| `--target` | `te.TE_PATH` | target 条件器（缺省 = H3 32B TE 唯一真源，含 `NEO_TE` 覆盖） |
| `--prompts` / `--prompt` | — | 语料文件 / 单条（可重复） |
| `--tokenizer` | `te.TOKENIZER_CANDIDATES` | tokenizer 目录 |
| `--out` | 必填 | key 落点 safetensors |
| `--lambda` | 1e-3 | ridge Tikhonov 阻尼 |
| `--holdout-every` | 5 | 交错 holdout 步长；<=1 = 不留 |
| `--save-hiddens` | off | X/Y/counts（视觉支另加 x_vis/y_vis/counts_vis）存 `<out>.hiddens.pt` |
| `--device` | cuda | 编码设备 |
| `--rope-theta` | 5e6 | donor rope_theta（header 给不出，落家族默认；§6） |
| `--save-dtype` | fp32 | key 存储 dtype（fp32/fp16） |
| `--from-hiddens X Y` | — | 数学路：预抽取 hidden，不装编码器 |
| `--vision-x` / `--vision-y` | — | 数学路：视觉支预抽取 hidden（成对给） |
| `--from-snapshot` | — | 快照重解路：holdout 切分保留，扫 λ/切分用 |

## 4. 推理侧接线

### 零件层（`parts/h3/`）

- `plato.py`：`apply_plato_key(hidden, key, tags=None)` tag 路由投影（§1）；`save/load_plato_key` dual key IO。
- `te.py`：`encode_prompt(..., plato_key=...)` 文本腿；`donor_config_from_header` / `load_donor_encoder`
  （文本塔）/ `load_donor_full`（整模 —— 视觉腿标定与生产 donor 路共用）。
- `visual.py`：`donor_vision_cfg` / `check_vision_geometry`（两塔 patchify 几何执法闸）。

### 生产请求面（已接线；minimax_h3 是唯一验收 `plato_keys` 能力位的家族）

- **契约**：`VideoRequest.plato_key`（出片专属，出图契约无此字段）+ CLI `--plato-key`；
  家族没验收能力位 = `plato_unsupported`（核心不写词表、只按 `capabilities.plato_keys` 声明验收）。
- **家族 donor 分支**（`families/minimaxh3.py`）：`options.plato_key` 在场时 `te` 角色改走
  `_load_te_donor` —— key 路径解析（绝对路径 > CWD > 模型根 > 裸名落 `plato_keys/`，缺件 =
  `plato_key_missing`）、元数据 donor 按可分发口径解析（相对 = 当前模型根相对、绝对 = 原样，
  件不在 = `plato_donor_missing`）、schema/donor/几何/d_source 执法闸、`load_donor_full` 整模装载；
  assets 身份字段（`te_path/te_layer/te_vision/te_quant`）全换 donor 身份，`text_embeds` /
  `_ref_presentation` 两个消费者**零改动**走 donor，投影由 `_apply_plato` 在 encode 后补
  （tag 路由；纯文本 key 遇视觉块 = `plato_key_invalid`，不静默投错）。
- **缓存隔离**：embeds 磁盘缓存键掺 key 身份（`名:大小:mtime` —— 原地重标自动作废旧缓存）；
  会话资产缓存键掺 `plato_key`（donor 塔与目标塔请求不得互用装载资产，空串与缺席同键）。
- **落账**：`metrics.plato_key` = 本发用的 key 路径（null = 目标塔路）；donor 装载账照旧进 `stats.te`。
- **Studio**：出片页参数面板「投影 key」一格是**下拉**（能力位门控显隐；空档 UI 作「自动（完整塔）」= 目标塔路；候选 = 模型清单里
  角色 `plato_keys`、模型根 `plato_keys/` 直挂的 `*.safetensors` 行，选项值 = 裸名 —— 与家族路径解析的
  裸名口径同一处；`.hiddens.pt` 快照不进候选；存过但不在候选里的值照列「已存 · 不在候选」，不静默丢），
  参数记忆 / 画布节点 / 首页预设形状门同步收 `plato_key`（字符串键，上限 300）。
- **错误码**：`plato_unsupported` / `plato_key_missing` / `plato_key_invalid` / `plato_donor_missing`
  （明细见 `engine_api.md`）。

## 5. 当前账（本机 5090D 24G 实测）

| 轮 | 语料 | tokens | train | holdout | 判定 |
|---|---|---|---|---|---|
| starter | `calib_prompts_h3.txt` 48 条 | 795 | in-sample 1.0 | 无 | 严重欠定（795 ≪ 4096），`_starter` key 作废 |
| 第二轮 | T2VA 31 条 | 5753（train 4364） | 1.0 | 0.231 | 仍欠定 + 过拟合；教训 = N_train ≥ d_source |
| 第三轮 | T2VA 103 条（纯文本） | 17824（train 14111 / holdout 3713） | 0.965 | 0.866 | ratio 3.45× 达标，文本 key 可用 |
| 第四轮（**当前 dual key**） | T2VA-dual 103 条（52 条带参考图） | 文本 18136（train 14357 / holdout 3779）+ 视觉 15976（train 12578 / holdout 3398） | 文本 0.967 / 视觉 0.971 | 文本 **0.876** / 视觉 **0.949** | 双腿达标（视觉 ratio 3.07×），**dual key 为主力** |

第四轮窗口账：任务 728 s、`window_dirty=False`（显存 used 峰值 5980 MiB < 脏线 8455）、
hold-down 再卸 120 次全部 `not loaded` no-op（**agent 全程静默 = 窗口零污染**）、restore 31.1 s cache gate ok。
文本腿 0.876 vs 第三轮 0.866：donor 从文本塔 + `encode_prompt` 改为整模 + `encode_presentation`，
数字同量级 = 两路口径等价确认。

当前 key：`plato_keys/h3_qwen3vl_8b_dual.safetensors`（160 MB，6 张量 = 文本/视觉两套三元组；
λ=1e-3、holdout_every=5、fp32）。旧文本 key（80 MB，0.866）与作废 starter key 已删，数字以本表为准。
hiddens 快照：`h3_qwen3vl_8b_dual.safetensors.hiddens.pt`（文本 x/y + 视觉 x_vis/y_vis + counts），
供 CPU 侧扫 λ / 改切分，免再占 GPU。

可分发账（2026-12-11）：dual key 元数据 donor/target 已重写为模型根相对
（`text_encoders/qwen3vl_8b_int8_convrot.safetensors` / `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors`），
快照补了同口径 `donor`/`target` 字段 —— key 与快照换机器（根不同）都还认得回 donor；
重写动过 mtime，embeds 磁盘缓存自动作废一轮。

## 6. 边界与注意

- **线性近似**：文本/视觉支都是仿射近似，holdout 读数不是 1.0，语义/画质会有轻微漂移；
  追求极致质量仍用真 32B 塔 —— plato key 是显存/启动速度的 trade，不是替代品。
- **三重绑定**：这把 key 只对「这个 32B target × 这个 8B donor × 末层（第 50 层）未归一化 × 5120-d 条件口径」
  有效；换模型 / 换层 / 换口径 = 重新标定。
- **rope_theta 未验真**：header 给不出，落家族默认 5e6，未对 donor 原 config 校过
  （标定工具 `--rope-theta` 是校核入口）。
- **语料依赖**：字典质量由覆盖面决定；域漂移大就扩语料重标（31 → 103 条是现成教训）。
- **视觉支内容覆盖**：当前批参考图 = 合成图（五族内容 × 三种宽高比，生成器入库、图不入库），
  真实照片内容的覆盖度未验；换真实照片 = 语料 `reference_images:` 指真实路径重标
  （几何由 `reference_pixels` 统一，工具不挑图不裁图）。
- **fl2va 锚点几何未单独标定**：视觉支按 ref2va 几何（短边 512）标定；锚点走 `anchor_raw_pixels`
  （绑画布几何）—— 视觉块行映射同一原理，但锚点档的保真度待出片实测。
- **procrustes 未实现 / token0_sink 不引入**：v1 只走 ridge，其它 schema 显式拒（§2）。

## 7. 复现命令

```powershell
# 0) 标定参考图（data/calib_vision/ 缺件时；确定性重画、幂等，图不入库）
..\.venv\Scripts\python.exe scripts\spike\make_calib_vision_images.py

# 1) GPU dual 标定（工作目录 engine/；venv 在仓库根；开窗 ~20-25 min；窗内不与 Strata/basalt 交互）
..\.venv\Scripts\python.exe scripts\harness\gpu_window.py --hold-down --min-free-ram-gb=50 -- `
  ..\.venv\Scripts\python.exe tools\calibrate_plato_key.py `
  --donor F:\models\text_encoders\qwen3vl_8b_int8_convrot.safetensors `
  --prompts reports\plato\calib_prompts_h3_t2va_dual.txt `
  --out F:\models\plato_keys\h3_qwen3vl_8b_dual.safetensors `
  --device cuda --save-hiddens

# 2) 快照重解（CPU；改 λ / 改切分，holdout 切分保留，免再占 GPU）
..\.venv\Scripts\python.exe tools\calibrate_plato_key.py `
  --from-snapshot F:\models\plato_keys\h3_qwen3vl_8b_dual.safetensors.hiddens.pt `
  --lambda 0.01 --out <落点>.safetensors

# 3) 守卫测试（21 条：ridge 数值、tag 路由/闸、dual IO、双支标定、语料解析、donor header 反解）
..\.venv\Scripts\python.exe -m pytest tests\test_plato.py
```