> **中文**（本文，主档）· **English**: [z_image.en.md](z_image.en.md)

# Z-Image（Lumina-NextDiT）验收单：DiT-only → 出图路径

分两刀落地：第一刀**只接 DiT**（探测 / header 反解 / 装载 / 前向 / 采样链逐位定档）；
第二刀接上 **TE（Qwen3-4B 模板塔）+ AE（Flux.1 16 通道）** → 文本进、PNG 出整条路真跑通
（`scripts/spike/zimage_t2i.py`，开窗验收），LoRA 注入刀同批落地（§5）。未接面（img2img/hi_res/inpaint/refiner、
视频/音频/TAE）一律显式 `component_not_ready` / `capability_unsupported`，绝不静默降级。

## 1. 家族面（`src/neolab/families/z_image.py`）

- 注册：`z_image`（`status="preview"`），`media="image"`，manifest / capability_matrix 可见。
- 角色（M-Z2 起）：`dit` / `te` / `vae` **三件必填**，`lora` 可选（探测可见 + 注入已接，§5）。
  默认件 = 本机验真的三发：`zimage/z_image_turbo_bf16.safetensors`、`qwen_3_4b.safetensors`、
  `ae.safetensors`；角色目录由 `registry.ROLE_DIRS` 独家（零件层不落地资产路径，体系闸 R6）。
- 分阶段装载：条件只装 TE、采样只装 DiT、解码只装 AE（`condition_roles` / `sampling_roles` /
  `decode_roles`）；`te_unload_after_condition=True` + `release_role_after_condition="te"`
  （编完卸塔，实测 `freed_bytes=8,044,936,192` = 7.49 GiB），`unload_dit_before_decode=True` +
  `release_role_before_decode="dit"`（解码前散 DiT 再装 AE）；`ref_condition_roles=()`（无参考编码面）。
- 量化档（请求词表）：`int8 / fp8 / bf16`。`nvfp4 / int4 / mxfp4 / fp16` 显式不进表
  （Z-Image 侧无取证件 → `quant_unsupported`；装载器 `keep_nvfp4=False` 同口径）。
  请求档与权重码制不吻合 = `quant_file_mismatch`（点名 `int8` 却给 plain bf16 发 → 显式拒，不静默换档）。
- Turbo 口径：steps 9、shift 3.0（`supported_models.py` ZImage.sampling_settings）、
  `cfg_min == cfg_max == 1.0`（CFG>1 → `cfg_out_of_range`；negative → `capability_unsupported`）、
  sampler `euler`、scheduler `simple`、attn 只 `flex`。
- `budget_peak_mib=21000`：取出图路径开窗实测（bf16 档 19769 MiB + 1024x1408 放大余量，§3.5）。
  M-Z1 的 16000 是 DiT-only 口径已作废。该值现在是**预估提醒基准**（`budget_advisory`，非门槛），
  但"必须取实测"的纪律不变：declare 低于实测峰值 = 提醒失真 + 运行期真 OOM（`vram_oom`）。
- 潜变量格：AE 格 16 通道 / 8 倍下采样 / `align=16`（AE/8 × patch 2），patchify 在模型内做。

## 2. DiT 几何（`src/neolab/parts/z_image/dit.py`，逐式转写本机 ComfyUI `comfy/ldm/lumina/model.py`）

- 骨架参数名逐键 = 权重键名（`layers.7.attention.qkv` / `cap_embedder.1` / `x_pad_token`），装载零改名。
- 时间：`t = 1 - timesteps` 再过 `t_embedder(t * 1000)`（`model.py:830/841` + `model_detection.py:585`）。
- 联合序列：`cat([cap, x])`，出口只取图像段并取负（`return -img`）= 速度场 v = x1 - x0。
- adaLN 四段 `scale_msa | gate_msa | scale_mlp | gate_mlp`，门过 `tanh`，调制 `x*(1+scale)`；
  块内 adaLN 无 SiLU（`z_image_modulation`），`FinalLayer` 的 adaLN 带 SiLU。
- pad token：cap 段与 x 段各 pad 到 32 的倍数，pad 位参与注意力（`cap_mask` 在参照被钉成 None）。
- RoPE：`pos_ids_x` 三轴**不居中**，轴0 = `cap_len+1`；旋转矩阵是**相邻对**口径（`flux/math.py:33`），
  与 MOSS 的跨半对 split-half 不同一条，接错整层错位。
- patchify 通道序 = `(ph*patch + pw)*C + c`（Lumina 把 (ph,pw) 放通道序高位），
  与 Flux2/MOSS 的 `c*patch² + …` 不是同一格。
- 批口径（本轮修）：条件段按批重复到潜变量批（参照的 CFG 双批语义），批不成整数倍 =
  显式 `cond_batch_mismatch`，不让 `cap_pe`（批 b）与 `cap`（批 1）走隐式广播。

## 3. 真件验真（开窗 `scripts/harness/gpu_window.py --perf`，5090D 24G）

跑法（GPU/性能档必须开窗，门禁口径见 `docs/engine_api.md`「GPU 显存窗口」）：

```bash
python scripts/harness/gpu_window.py --perf --report=reports/gpu_window_zimage.json -- python reports/scratch/zgpu.py
```

832x1216 / 9 步 / shift 3.0 / CFG=1.0 / ctx 896（实测，`reports/gpu_window_zimage.json`）：

| 档 | 装载 | 常驻 | 量化件/原样件 | 采样 mean_step | peak | 逐位定档 |
|---|---|---|---|---|---|---|
| `int8`（convrot 直挂） | 6.8–7.5 s | 5.86 GiB | 170 / 283 | 0.347–0.367 s | 6.40 GiB | ✓ |
| `fp8`（直挂） | 6.9–7.2 s | 5.73 GiB | 413 / 40 | 0.418 s | 6.27 GiB | ✓ |
| `bf16`（反量化） | 16–18 s | 11.46 GiB | 0 / 453 | 0.304–0.307 s | 12.07 GiB | ✓ |

逐算子（同一窗口，token 格 = 52x76 → 3952 + pad 16 = 3968，cap 896，joint 4864）：

| 档 | layer0 | joint0 | ctx_refiner0 | noise_refiner0 | ffn | attention | full_forward | peak |
|---|---|---|---|---|---|---|---|---|
| `int8`（`QuantizedTensor`） | 9.8–10.3 ms | 14.2–14.4 ms | 1.6–1.8 ms | 7.5–9.5 ms | 2.9–3.6 ms | 7.0–8.3 ms | 326–327 ms | 6.48 GiB |
| `bf16`（`Parameter`） | 11.8–34.0 ms | 14.9–19.7 ms | 2.0 ms | 10.9–11.2 ms | 5.3–10.7 ms | 8.2–8.3 ms | 472–636 ms | 12.14 GiB |

口径提醒（两次跑数差异的来源）：**不开窗直接跑 = 数字不可信**。卡与本机 LLM 服务（Strata）
共用时，bf16 腿在争用下量到 52 s/步；开窗（`--perf` = 全卸载）才拿到上表的亚秒级步时。

## 4. 探测与装载的账（`scripts/spike/zimage_dit_check.py`、`scripts/spike/zimage_dit_load.py`）

- 本机 8 发真件 header 逐发：`unmapped == []`、`shape_bad == []`、层数 30 + 2/2 refiner，
  `zero_fill` 只补骨架 bias（真件零条），`dropped` 记账 `norm_final.weight`（参照自己注释掉的件）。
- 三档装载：`int8` 码直挂量化域（前向出口仍是 `QuantizedTensor`，不反量化）、
  `fp8` 直挂（含无 scale 附属键的 E4M3 直存）、`bf16` 连码一起反量化。
- 请求档与文件码制对不上 = 显式 `quant_file_mismatch`（家族默认是 bf16 件，
  请求 `quant=int8` 又不点名文件就必炸在这条上）。

## 5. LoRA 面（识别 = header-only 探测；注入 = M-Z2 刀6 已落地）

`scripts/spike/zimage_lora_probe.py` 本机实测（`F:/models/loras/zimage`，139 发）：

- 签名判是 **136/139**，判否的 3 发判族也不落 `z_image`（`lora_family_unsupported`）；
  判是的发 `width_mismatch` 合计 **0**。
- 写法分布：`diffusers` 28454 对 / `comfy` 1588 / `kohya` 1570 / `lokr` 960；
  前缀 `diffusion_model.` 124 发 + 裸键 15 发。
- 目标表两份（`ZIMAGE_LORA_LAYER_TARGETS` 层内 10 件 + `ZIMAGE_LORA_GLOBAL_TARGETS` 块外 6 件）：
  真件里块外尾巴常带索引（`cap_embedder.1` / `final_layer.adaLN_modulation.1`）——
  数字段折 `N` 后进同一张表，落点由实测 (in, out) 定档。
- `.N` 折叠形在签名层合法但没有宽度档 → 显式进 `unmapped`（`lora_target_unresolved`），
  绝不让宽度对账 KeyError。LoKr-Kron 方阵对（`w1 (a,a)` × `w2 (b,b)`）记 `lora_rank_mismatch`。
- 注入（M-Z2 刀6，`parts/z_image/lora.py` 与 MOSS 第三刀同源）：`LORA_INJECT_READY=True` →
  `capabilities.lora=True` + 双钩齐（家族面 `apply_loras` / `release_loras` 接
  `apply_zimage_loras` / `release_zimage_loras`）；请求带 LoRA 不再被闸门挡（识别 ≠ 注入这条口径不变，
  只是注入现在真在）。执法件 = `tests/test_z_image_lora_inject.py`（识别面仍由
  `tests/test_z_image_lora.py` 单独执法）。
  - 段序映射（严格、不猜）：融合形 `attention.qkv`（`3*DIM × DIM`）与拆开形
    `attention.to_q/to_k/to_v`（`DIM × DIM`）同表；拆开形按 `ZIMAGE_FUSED_SEGMENTS` 的行序折进融合键
    的行切三段 —— `to_q`→段 0（`row=[0, DIM]`）、`to_k`→段 1（`[DIM, DIM]`）、`to_v`→段 2
    （`[2*DIM, DIM]`），`segment_index` 由源侧段表给，绝不按 LoRA 自身宽度猜。
    改名形 `attention.to_out.0` → 骨架键 `attention.out`（`ZIMAGE_LORA_RENAME`）；块外全局目标按
    实测 `(in, out)` 定档（`keymap.ZIMAGE_WIDTHS` → `lora.ZIMAGE_LORA_WIDTH`）。
  - scale：`scale = (alpha / rank) * strength`；无 alpha 键时 `alpha = rank` → `scale = strength`；
    `strength == 0` 整发跳过（不建钩子、不改权重）。
  - bake（可写权重）：`ΔW = scale * (B @ A)` 只写进目标行切片 —— 段外逐位不动、别层逐位不动，
    `release_zimage_loras` 逐位还原基座（三条层路径 `layers` / `noise_refiner` / `context_refiner`
    同表同法，主干不受 refiner 注入影响）。
  - 旁路（量化基座）：`QuantizedTensor` 一律旁路、**绝不 bake** —— 前钩把
    `x + scale * ((x @ Aᵀ) @ Bᵀ)` 加在目标段的输出列上（与 bake 同落点），卸钩即还原；实测行重量化码
    逐位不动、带钩/卸钩前向逐位同基线，且旁路输出与 bake 输出在 fp32 容差内相等（`allclose`）。
  - 显式失败码（不静默、不降级）：`lora_entry_invalid`（条目非 dict / 缺 `path` = `lora_not_found`）、
    `lora_strength_invalid`、`lora_target_unsupported`（MOSS/Flux 外族键）、`lora_key_unmapped`
    （纯权重文件）、`lora_rank_mismatch`、`lora_target_unresolved`（`.N` 折叠形无宽度档）、
    `lora_shape_mismatch`（装载侧与施加侧两道验宽）；骨架外层只进 `stats["unmapped"]` 记账，不注入。

## 5b. TE 面（Qwen3-4B，`src/neolab/parts/z_image/te.py`，M-Z2 刀2）

条件口径（全部本机真件实测，不是抄参照）：

- 模板 = `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`，pad id = `151643`；
  实测 `"a red fox"` → `ids[:6]=[151644, 872, 198, 64, 2518, 38835]`，`n=11`。
- 抽头 = `hidden_states[-2]`（**不是** final norm 出口）→ context 宽 **2560** = DiT `cap_feat_dim`；
  实测 `ctx=(1, 15, 2560)`、`mask_true=15`（pad 位不激活）。
- 出厂解剖：36 层 / hidden 2560 / FFN 9728 / 32 heads / 8 KV heads / head_dim 128 / vocab 151936；
  签名判据全是形状档位 —— `qwen3vl_4b`（同形状带视觉塔）与 Qwen3.5 系整发拒绝。
- 装载：plain bf16 = 398 键 strict 零差（resident **7.492 GiB**）；`int8_convrot` = 1133 键 →
  398 映射、**245 组量化 + 153 plain** 码直挂（resident **4.203 GiB**），`input_scale` 245 条记账为 dropped。
- `qwen_3_4b_fp8_mixed` = nvfp4 混装（`float8_e4m3fn` 177 + `nvfp4` 12）→ 装载位整发
  `quant_unsupported`（Z-Image 侧无 nvfp4 证据，不承诺）。
- tokenizer 目录 = 包内 tokenizer（`TE_TOKENIZER_DIR`，不算模型资产，R6 口径）。
- 复现性：同 prompt 逐位同；换 prompt `max_abs=164.0`（非零）；双 prompt `(2, 15, 2560)`；
  卸塔实测 `freed_bytes=8,044,936,192`、`resident_after=0`。
- **未证**：与 Comfy 定制 TE 塔（`z_image.py` 的 `te()` 塔）的逐位 parity —— 本实现走 transformers
  `Qwen3Model`，记入阻塞清单，不宣称逐位等价。

## 5c. AE 面（Flux.1 AE，`src/neolab/parts/z_image/vae.py`，M-Z2 刀1）

- 解剖：`ch=128`、`ch_mult=(1,2,4,4)`、`block_out=(128,256,512,512)`、`layers_per_block=2`、
  `mid.attn_1`、`double_z=True`、`latent_channels=16`、`spatial_down=8`；244 键 strict 双向零差，
  resident **0.312 GiB**（`file_bytes=335,306,212`）。
- latent 归一化常数（`latent_formats.Flux`）：`process_in = (z - 0.1159) * 0.3611`、
  `process_out = z / 0.3611 + 0.1159`；编码取**后验均值**（不采样）。
- 解码骨架自搭（件是 ldm 拼写，不是 diffusers `Decoder` 兼容形）；`map_ae_key` 只认一条名字轴，
  `encoder.*` / `decoder.*` 两套拼写共用同一判据。
- 实测：64x64 合成图 roundtrip `mse=0.00206`（`absmax=4.92` latent），encode/decode 各自逐位复现；
  `randn` latent → `(1,3,128,96)` 有限（min −1.466 / max 1.397）；
  家族格 `832x1216 → (104,152)` 与 AE 的 `latent_shape=(1,16,104,152)` 完全对齐（3952 token）。

## 5d. 出图路径实测（M-Z2 刀4，`scripts/spike/zimage_t2i.py`，**必须开窗**）

跑法：

```bash
python scripts/harness/gpu_window.py --perf --report=reports/gpu_window_zimage_t2i_int8.json -- \
  python scripts/spike/zimage_t2i.py --quant int8 --size 832x1216 --steps 9
```

四发判据（同 prompt+seed / 重跑 / 换 seed / 换 prompt），832x1216 / 9 步 / CFG=1.0（5090D 24G）：

| 档 | 稳态步时 | 首发（含装载） | peak（全程驻留 TE+DiT+AE） | PNG 像素 mean/std | 逐位复现 | Δseed / Δprompt |
|---|---|---|---|---|---|---|
| `int8`（`z_image_turbo_int8_convrot`） | 13.1–13.7 s | 20.1–20.7 s | **13969 MiB** | 0.321 / 0.133 | ✓ | 28.26 / 65.22 |
| `bf16`（`z_image_turbo_bf16`） | 17.6–18.9 s | 29.9–33.4 s | **19769 MiB** | 0.323 / 0.132 | ✓ | 28.25 / 63.31 |

> 步时随开窗时段波动（bf16 两次实测 17.6–17.8 s 与 18.7–18.9 s），**peak 逐位稳定**（19769 / 13969 MiB
> 两次复现一致）—— 计时不作判据，峰值与逐位复现才是。

- 四发全部 `succeeded`，PNG 尺寸对（832x1216），像素非退化（std ≫ 0.05，无 NaN）；
  同 seed 同 prompt 的 **PNG 字节逐位同**（`png_bytes_bitwise_same_seed_prompt=true`）；
  换 seed / 换 prompt 的画面平均绝对差 28+/63+（条件真进 DiT 的证据，不是纯噪声图）。
- **语义落位闸**（`whale_blue_dominant`，脚本执法）：把 prompt 换成 "a blue whale swimming in deep
  water" 后，主色必须随语义走 —— int8 档 RGB 均值 `71.8 / 118.9 / 159.5`（蓝通道高出红通道 87.7），
  而 "a red fox sitting on a bench at dusk" 发是 `83.9 / 75.9 / 85.9`（暖暗、无蓝主导）、竖向梯度
  0.0098 vs 0.0406、std 0.133 vs 0.252：文字真的决定了画面内容，而不只是换了个噪声种子。
- 窗口口径：`mode=unload --perf`，restore `ok=True`（61–74 s 后 `free=22839 MiB`，gate=ok），
  报告 `reports/gpu_window_zimage_t2i_{int8,bf16,quick}.json`。
- `peak` 比 §3 的 DiT-only 数（6.40 / 12.07 GiB）高一档是**预期的**：这一路径同场还要有
  TE（7.49 GiB bf16 / 4.20 GiB int8）与 AE（0.31 GiB）；家族预算按这条实测路径声明。

## 5e. 性能对标政策与测量工具链

对标口径（计划红线）：**先量，再改，改完再量**；报告必须先写清 ComfyUI 基线自己开了什么
（mmap / fast-disk / comfy-compiler / VAE tile / attention 后端），否则"政策差"会被读成"算子差"。
DiT 数学/采样链的逐位 parity 早已定档（§5b/§5c + `reports/zimage_dit_profile_*.json`），
差距归属在**装载与驻留政策**，不在算子。

出厂政策改动（三条都不进数值路径，红线：关掉/降级后轨迹与产物逐位不变）：

1. **首步双前向自检出厂关**：`ImageRequest.check_determinism` / `VideoRequest.check_determinism`
   默认从 `True` 改 `False`。既往默认开 = 每一发出图都为自检多跑一次首步 DiT 前向。
   要自证的脚本/测试显式传 `True`（执法：`tests/test_engine_api_schema.py::test_determinism_check_is_off_by_default`、
   `tests/test_sampler_stats.py::test_determinism_off_keeps_trajectory_identical`）。
2. **条件塔驻留（Z-Image 出厂 `te_residency="cpu"`）**：既往 `condition()` 自己 `te_release` + 置 None
   = 连发每发重读 4.2 GiB（int8）/ 7.5 GiB（bf16）的 TE。现在家族不卸塔，由阶段机按
   `FamilySpec.te_residency` 安置，会话按余量自动降级（`vram`→`cpu`→`off`）。
   CPU 常驻 = pinned 落 CPU（`quant/mount.py:module_to_cpu`，量化件落 CPU 已探针验真），
    复用前 `promote_roles` 升回卡上（pinned + non_blocking）。落档、装载次数、升回次数全进
    metrics（`te_residency` / `load_counts` / `promote_counts`）。
3. **池政策**：`release_role` 不再 `empty_cache()`（一发内 CUDA 段复用），一发收尾
   `session.settle()` 统一交还（出图/出片入口 `finally`，失败与取消也走到）。

测量工具链（全部走引擎真路，脚本不造第二份计时器）：

```bash
# 逐阶段墙钟 + 装载/驻留账（必须开窗，性能数字要干净卡）
# 驻留 A/B 必须 `--no-unload-between`：会话一卸，每轮都是冷会话，驻留没有兑现面
python scripts/harness/gpu_window.py --perf -- python scripts/perf/zimage_stage_bench.py \
  --quant=int8 --dit=zimage/z_image_turbo_int8_convrot.safetensors \
  --residency=off,cpu --determinism=off --sizes=832x1216 --steps=9 --rounds=4 --no-unload-between
python scripts/harness/gpu_window.py --perf -- python scripts/perf/zimage_stage_bench.py \
  --quant=bf16,fp8 --sizes=832x1216,1024x1408 --rounds=2

# ComfyUI 侧基线（对照腿，HTTP /prompt + /history + /view 拉产物算 sha256）
python scripts/perf/comfyui_baseline.py --rounds=3 --sizes=832x1216 --dtype=default
```

阶段墙钟的出处是会话快照的时间戳差分（`metrics.stage_seconds`：`dit_load / condition_load /
condition / sampling / decode_load / decode`，采样期每 5 步的 `stepN` 刻度同表）。
**warm 会话里这条轴按发归零**（`session.start_job()`，实测到跨发累加会把 `dit_load`
记成 300 s 的假账；装载/升回/驻留三本账**不**归零，跨发复用才是政策兑现的证据）。
基线与归属表写在 `reports/perf/zimage_vs_comfyui.md`。

### 5f. 首轮实测（2026-12-03，开窗 `--perf`，5090D 24G）

出处：`reports/perf/zimage_stage_bench_20261203-162332.json`（驻留 A/B）与
`-162530.json`（自检开关 A/B）；口径 int8 / 832x1216 / 9 步 / `--no-unload-between`。

| residency | 热轮墙钟（第 2-4 轮均值） | `load_counts.te` | `promote_counts.te` | `te_residency` / `te_pinned` | 峰值 |
| --- | --- | --- | --- | --- | --- |
| off（旧政策） | 14.61 s | 2→3→4（每发重读） | – | off / False | 13969 MiB |
| cpu（出厂新政策） | **9.77 s（-33%）** | **1→1→1** | **1→2→3** | cpu / True | **13969 MiB（同）** |

红线（产物逐位）：seed 42/43/44 的 PNG sha256 在 `residency=off/cpu` × `check_determinism=False/True`
全部逐位相同（`c8aead6e…5401` / `90ce937c…5d32` / `075b3782…1140`），`check_determinism=True`
的腿里 `first_step_bitwise=True`。**政策改动没动数值，这条现在是实测的，不是推导的。**

两条实测副产品（下一刀的靶子，详见报告 §5.4 / §6）：

- **DiT 每发重读**：Z-Image 声明 `release_role_before_decode="dit"`，warm 会话里
  `load_counts.dit` = 1→2→3→4 —— 9.77 s/发里最大一块就是它（批次 3 头号靶子）。
- **host RAM 曾经污染过测量（已推翻旧判据）**：旧版写"`/unload` 之后 `strata` 仍占 host 54 GB"，
  **是错读**——探针 `reports/perf/_unload_ram_probe.py` 实测 `/unload` 在 7.2 s 内把可用物理
  5.85 → **78.01 GB** 全还（子进程 PID 都换了）；旧读数采在"它自己又加载回来"之后（约 10 s 起
  重载、50 s 吃满 72.79 GB WS + 19 GB 显存）。所以 bf16 那次 829 s 的 `dit_load` 是
  **自动重载撞进窗口**，不是"卸载不还内存"。clean 态（Strata 关掉）bf16 `dit_load` 回到
  **8.8-12.4 s**，bf16 数字因此重新可读（§5g）。

### 5g. clean 态复测 + ComfyUI 对照腿（2026-12-03 晚，Strata 关闭、ComfyUI 8188 空闲）

出处：`reports/perf/zimage_stage_bench_20261203-185341.json`（int8 主表）、
`zimage_stage_bench_20261203-190550.json`（bf16）、`comfyui_baseline_20261203-190028.json`（int8 件）、
`comfyui_baseline_20261203-190404.json`（bf16 件，`/free` 冷腿 + 2 热腿）。
口径：832x1216 / 9 步 / CFG=1.0 / shift=3.0 / euler+simple / 同件同 seed / `--no-unload-between`。

| 侧 | 码制 | 冷/热 | 整发墙钟 | 算子段 | 装载段 | peak |
| --- | --- | --- | --- | --- | --- | --- |
| 引擎 | int8 | 冷 | 19.33 s | – | – | 13806 MiB |
| 引擎 | int8 | 热 | **10.96 / 11.01 s** | 2.68 s | **6.05 s（DiT 重读）** | 13969 MiB |
| 引擎 | bf16 | 热 | **20.41 / 22.75 s** | 4.20 s | **8.81-11.20 s** | 19771 MiB |
| ComfyUI | int8 件 | 热 | 2.03-2.07 s | 1.63-1.73 s（exec，不含 TE 编码） | 0 | ≈13.7 GiB |
| ComfyUI | bf16 件 | 冷（`/free` 后） | 7.06 s（exec 6.93 s） | – | – | ≈15.5 GiB |
| ComfyUI | bf16 件 | 热 | 3.03-3.05 s | 2.73-2.77 s | 0 | 同上 |

**归属结论**：端到端差 5.4×（int8）/ 6.7×（bf16），但剥掉装载段后算子段只差 **1.6× / 1.2-1.3×**
—— 差距主体是"DiT 每发重读"这条政策（占整发 55% / 43-49%），批次 3 先拿这一块。
自检开关的墙钟价也终于可读：`step0 +0.27 s`、`mean_step +0.02 s/步`、**整发 ≈+0.3 s（3%）**。

ComfyUI 侧三条口径（写死，免得下次再踩）：就绪判据用 `/object_info` 的
`UNETLoader.unet_name`（129 项，含 `zimage\…`）而不是 `/view`；`KSampler` 必填
`positive`/`negative`；潜空间必须 `EmptySD3LatentImage`（16 通道/8）。时间戳读
`status.messages` 的 `execution_start/execution_success`（毫秒），产物在 `outputs.<node>.images`。
另外 ComfyUI 的 warm 数字**不含 TE 编码**（同 prompt 命中 `execution_cached`），引擎每发都重编码
（int8 0.31 s / bf16 0.70 s）——这一格不能读成"ComfyUI 白赚"。

执法与门禁：`tests/test_engine_residency.py`（含新增
`test_start_job_zeroes_the_stage_clock_and_keeps_the_ledgers`）+ 引擎快线子集 `pytest_exit=0`，
本轮改动/新增文件 `ruff` 全绿。ComfyUI 侧本轮已跑通（见 §5g）：服务由用户日常启动，
`/system_stats` 的 argv 逐字入表（**无 comfy-compiler / fast-disk / mmap**），
出图腿的阻塞点是**工作流口径**三条（KSampler 键名 / 16 通道潜空间 / 时间戳位置），已逐条修掉。

### 5h. 批次 3：DiT 驻留 + pinned 宿主缓冲复用（2026-12-03 晚，clean 态实测）

上一节（§5g）把差距归到了"DiT 每发重读磁盘"这一条政策上（int8 6.05 s / bf16 8.86-9.44 s，占整发
55% / 43-49%）。批次 3 就是把这条政策改掉：

- **政策化**：`FamilySpec.dit_residency`（+ 请求位 `dit_residency`，词表与 `te_residency`
  同一套）。`unload_dit_before_decode` 打开时，那个角色不再只有"当场卸"一条路，而是按落档
  留卡上 / 落 CPU 常驻 / 卸掉；落档进 `metrics.dit_residency`，与条件塔那本账对称。
- **pinned 宿主缓冲常驻复用**（`quant/mount.py: HOST_SHADOW_ATTR`）：落 CPU 不再
  `to("cpu").pin_memory()` 每次重新分配 + 重新页锁定，而是原地覆盖一块常驻 pinned 缓冲；
  角色真正卸掉时 `release_role` 才归还（`host_shadow_dropped_bytes`）。
- **顺手修掉一个真 bug**：`keep_role` 的降级判据把 MiB 和字节直接比（`room < resident`），
  于是 `vram` 档**从来降级过**——也就是从来没有生效过。修好后余量账
  （`residency_room_mib` / `residency_need_mib`）也落进 `session.info`。
  回归：`tests/test_engine_residency.py::test_vram_residency_keeps_the_role_when_there_is_room`。

出厂档：`dit_residency="vram"` **起手 + 自动降级链**（int8/bf16 都真留卡；门控只对
"要从 CPU 升回"生效，留卡本身零分配）。

| 码制 | 腿 | 热轮墙钟 | `dit_load` | `decode_load` | `loads.dit` | `promotes.dit` | peak | sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| int8 | 基线（`dit_residency=off`，同一会话） | 8.75 / 8.79 s | 5.12 / 5.14 s | 0.14 s | 1→2→3（每发重读） | – | 13969 MiB | 不变 |
| int8 | **出厂（vram）** | **3.42 / 3.49 s** | **0.000 s** | **0.000 s** | **1→1→1** | – | **13981 MiB（+12）** | 不变 |
| bf16 | 基线（off） | 15.35 / 15.20 s | 8.97 / 8.86 s | 0.13 s | 1→2→3 | – | 19771 MiB | 不变 |
| bf16 | **出厂（vram，真留卡）** | **4.65 / 4.67 s** | **0.000 s** | 0.17-0.19 s（清池） | **1→1→1** | –（不再搬） | 19779 MiB（+8） | 不变 |

读法：

- **int8 −61%**（8.75 → 3.42 s，同一会话配对；对 §5g 的 10.96 s 是 −69%）：解码期这 6.3 GB 还付得起，
  DiT 干脆不出卡，`dit_load` 与 `decode_load` 都是 **0.000 s**。
- **bf16 −69%**（15.2 → 4.65 s）：11.5 GB 也**真留卡**（`den=vram`，`dit_load` 0.000）——
  代价只有解码前 0.17 s 的清池，仍比磁盘重读 8.9 s 便宜 40 倍。
  中间那两刀（清池 + 留卡判据）见本节末尾。
- **pinned 复用在数上看得见**：bf16 首次落 CPU（要页锁定 12.3 GB）`decode_load` = **4.64-7.53 s**，
  第二轮起同一块缓冲原地覆盖 = **0.58 s**（差 8-13 倍）。
- 峰值两档都没变（+12 MiB int8 / 持平 bf16），四条 int8 sha256 与 bf16 三条 sha256 全部与 §5g 逐位相同
  —— **政策改动没动数值**这条红线继续成立。

**归因时挖到的两处"假欠账"（都已修）**：

1. **bf16 的"5 秒悬崖"是自家缓存池的碎片**：`image_stats` 里量到 4.8-5.7 s 的同步等待，
   `reports/perf/_decode_probe.py` 三口径（raw / sync / free）证明——同一发在解码前
   `empty_cache()` 后 `decode` 只要 **0.139 s**（Windows 无 `expandable_segments`，
   池在 19.8/24 GB 峰值下满足不了解码那批新形状 → `cudaFree`+`cudaMalloc` 慢路径）。
   已修：`session.trim_pool()` 解码前按**池占比 ≥75%** 门控清池（int8 不触发，bf16 触发）。
2. **"留卡"被当成"要从 CPU 升回"来判**：`keep_role(vram)` 的余量门控套在**本来就在卡上**的
   角色上，于是 bf16 每发白搬 1.22 s（升回 0.43 + 落 CPU/清池 0.79）。已修：
   `mount.module_on_device()` 先判整副是否在卡上（顺带修 `cuda` vs `cuda:0` 的判据坑），
   在卡上 = 零分配动作、不门控；只有真要搬张量时才谈余量。
   回归：`test_vram_residency_does_not_gate_an_already_resident_role`。

两刀合计：bf16 **7.16 → 5.69（清池）→ 4.65 s（留卡判据）**；int8 一直是 **3.49 s**
（清池对它不触发、留卡本来就生效）。同一次归因还量到**每发首步固定 +0.44 s**（int8/bf16 都有，
不是冷会话才有）→ 批次 4 第一刀。


### 5i. DiT 热子核刀（2026-12-04，`scripts/perf/zimage_kernel_probe.py` → `src/neolab/parts/z_image/dit.py`）

口径：三条热子核全部**照本机参照的出厂态**搬（参照 = `F:\comfy\Comfyui-WF-2026.8.8\ComfyUI`），
只换实现、不改数值语义；A/B 开关 = 环境变量 `NEOLAB_ZIMAGE_HOT_PATH=0`（一键回逐式复刻），
当前机器走哪条由 `model.info()["hot_path"]` 自证。干净窗复跑：

```powershell
python scripts/harness/gpu_window.py --perf --hold-down --dirty-above-mib=20000 -- python scripts/perf/zimage_kernel_probe.py
```

（脏窗阈值要按本腿预算给：int8 真载 6.5 GB + 激活本来就占 17 GB 级，默认阈值会把自家占用误判成脏窗。）

| 腿（真几何 832×1216 → 3952→3968 token，联合 4864，30+2+2 层） | 改前 | 改后（出厂口径） | 倍数 | 逐位/偏离 |
| --- | --- | --- | --- | --- |
| SDPA 单层 (1,4864,30,128) bf16 | 直连 0.299 ms（torch 出厂落 mem-efficient） | 参照优先级 0.228 ms（另一次干净窗 0.171 ms） | 1.3–1.75× | maxabs 0.0039 / meanabs 6e-8 |
| qk_norm + RoPE 每层 | 逐式复刻 1.174 ms（另窗 0.641 ms） | `ck.rms_rope` 融合核 0.157 ms | 4.0–7.5× | maxabs 0.0156 / meanabs 2e-8（bf16 1 ulp） |
| 前处理 RMSNorm（每层 ×4） | fp32 往返 0.0317 ms | 模型 dtype `F.rms_norm` 0.0296 ms | 1.07× | **逐位同（maxabs 0.0）** |
| 注意力块全形（×34 层） | 4.689 ms/层 | 2.165 ms/层（优先级 + 融合 + 去 contiguous） | 2.17× | maxabs 4.0 / meanabs 0.0037 |
| DiT 单步（int8 真载） | 226.2 ms | **148.2 ms** | **1.53×** | 去噪 top-100 重合 93 |
| 9 步整链（euler，simple_sigmas(9,3.0)） | 0.2264 s/步 | **0.1491 s/步** | **1.52×** | 链终 top-100 重合 60；x0_absmean 两口径同为 1.304688 |

两次干净窗（14:24 与 14:27 两份 JSON 同源脚本）的**比值稳定**：单步 1.53–1.54×、整链 1.51–1.52×、
注意力块 2.16–2.17×；单腿毫秒有 1.3 倍级窗内漂移（Windows 调度 + cuDNN 图构建的热身次序）。

读法：

- **口径 = 参照的优先级队列，不是"指定 cuDNN"**：参照在 `comfy/ops.py:83-105` 用
  `sdpa_kernel([FLASH, CUDNN, EFFICIENT, MATH], set_priority=True)` + 小输入（`nelement < 1024*128`）
  直连旁路；torch 出厂优先级不含 cuDNN、本机 torch 无 FLASH → 直连只会落 mem-efficient。
  单腿数字要谨慎：显式 `sdpa_kernel([CUDNN])` 腿两次窗给出 **2.51 ms** 与 **0.23 ms** ——
  cuDNN 首次调用的图构建落在"谁第一个用它"的那条腿上，所以单腿毫秒含热身次序噪声，
  倍数只信整网腿与整链腿。
- **融合核的收益与偏离同级**：`ck.rms_rope` 就是参照在用的核，偏离 = bf16 1-ulp 级。
  门 = CUDA + bf16/fp16 + `head_dim % 4 == 0` + q/k 同头数 + fp32 freqs，不中走逐式复刻
  （GQA / fp32 / CPU / 无 `comfy_kitchen` 一律不改数值）。
- **重合形态是预期的**：单步去噪 top-100 = 93，9 步链终 = 60 —— 1-ulp 级偏离在 9 步 × 34 层
  噪声链上的自然放大，绝对幅度（`x0_absmean`）与改前完全一致；同图率判据仍以 §5d 的 PNG/SSIM
  面为准（挂账复测，见下）。
- **确定性自证**：同种子同噪声把出厂口径跑两遍逐位同（探针 `chain9.hot_on_repeat_bitwise=true`）。
- **参照出厂封装的正面对表 = 参照侧脚本**：直接调 `comfy.ops.attention` 要 comfy 全家
  （`comfy.model_management` → `comfy_aimdo`，引擎解释器没有），而零 comfy 红线
  （`tests/test_no_comfy_import.py`）禁 `src/`+`scripts/` import comfy —— 所以参照腿搬到
  `tools/reference/zimage_ref_attention.py`，用整合包 python 跑（同种子同形状），
  引擎探针的 `reference_sdpa` 腿只读它的 JSON 产物；产物不在就落 "参照腿未跑" + 复跑命令。
  跨解释器只比量级不比逐位（两侧 torch/cudnn 版本不同）。
- **参照侧实测（整合包 python 2026-12-04，`(1,30,4864,128)` bf16，干净窗）**：
  参照出厂封装 `comfy.ops.scaled_dot_product_attention` = **1.635 ms/层**；
  引擎采用的那只优先级队列在同一解释器里 = **1.644 ms/层，逐位同（`bitwise_same_ref=true`，maxabs 0.0）**；
  引擎改前的直连口径 = 4.071 ms/层（对参照 maxabs 6.1e-05 / meanabs 6.2e-07）。
  参照环境 torch 2.10.0+cu130 / cuDNN 91200，引擎环境 torch 2.13.0+cu132 / cuDNN 92000
  —— 绝对毫秒只在各自环境内可比，方向一致（参照侧 2.5×、引擎侧 1.75×）。
  产物 = `reports/perf/zimage_ref_attention.json`。
- 首轮数字取自被自家占用误判的窗（`reports/perf/zimage_kernel_probe_dirtywindow_20261204.json`，
  1.53×），正式数字取 `--hold-down` 干净窗（`reports/perf/zimage_kernel_probe.json`，1.53–1.54×）；
  改前基线探针留档在 `reports/perf/zimage_kernel_probe_prefire_20261204.json`。
- 账本 = `reports/zimage_dit_parity.json`（逐位/偏离/倍数/窗规约/复跑命令，含参照侧 JSON 摘要），
  生成 = `python scripts/perf/_zimage_parity_ledger.py`（读上面两份 JSON 现值刷新，幂等）。
- 回归网：`tests/test_z_image_dit.py` 默认腿（状态自证 / 开关生效 / RMSNorm 逐位 / 小输入旁路逐位 /
  融合门在 CPU 永不进）+ `-m gpu` 腿（融合核实卡逐位对照，200 token 真几何，门 maxabs ≤ 0.06）；
  `tests/test_engine_families_z_image.py` 全绿（默认腿 + `-m gpu` 腿 4 通过）。

挂账：

- §5d 出图路径在热路径下复测：步时跟着掉，PNG sha256 会变 → 同图率 SSIM 面重记。
- 链终 top-100 = 60/100 的**多种子稳定性未复测**：Strata 常驻时 host 稳态占用 80.6 GB，
  探针 RAM 门（空闲 ≥20 GB）必 NO-GO（两次 rc=2 留证）。要跑得趁 Strata 载入前/后的空闲窗，
  命令 = `python scripts/harness/gpu_window.py --perf --hold-down --dirty-above-mib=20000 --
  python scripts/perf/zimage_kernel_probe.py --seed=12 --out reports/perf/zimage_kernel_probe_seed12.json`。
- 参照解释器侧的 `tools/reference/zimage_ref_attention.py` 产物（`reports/perf/zimage_ref_attention.json`）
  已进探针对表腿；每回热路径改动都要用整合包 python 重跑一次它，才谈"正面对表"。


## 6. 采样链口径（能证的证到位，证不了的挂账）


- 家族 sigma 表 = `engine/sampler.simple_sigmas(steps, shift)`：
  `simple_sigmas(9, 3.0) = [1.000, 0.960, 0.913, 0.857, 0.790, 0.706, 0.601, 0.463, 0.275, 0.000]`。
- **sigma 表逐位 parity 已证**（M-Z2 刀5）：参照 = `comfy/model_sampling.py:298-302` 的
  `ModelSamplingDiscreteFlow.set_parameters(shift=3.0, multiplier=1.0, timesteps=1000)`，
  表 = `time_snr_shift(shift, arange(1,1001)/1000 * multiplier)`（`time_snr_shift(alpha,t) =
  alpha*t/(1+(alpha-1)*t)`，同文件 :280-282），`BasicScheduler("simple")` 再按 `int(x*ss)` 取档、末端补 0。
  家族侧用**独立转写**做对照，`steps ∈ {1,4,9,20,50}` 全档逐位相等
  （`tests/test_z_image_dit.py::test_sigma_table_bitwise_parity_with_comfy_flow_shift`），
  并钉边界（首档 = shift 后 `sigma_max`=1.0、末档=0、严格递减、shift=1 退化为恒等取点）。
- `LuminaFlowRMSResSamplingLayer`（token 距离加权）**在本机参照源里不存在** ——
  `comfy/text_encoders/lumina2.py`（74 行）与 `comfy_extras/nodes_lumina2.py`（129 行）都无该类；
  无源可考 ⇒ **不宣称 parity**，`sampling_chain_reference_parity` 留在阻塞清单（连"净零"也不写进结论）。
- 已验的**自洽定档**：同 seed 首步逐位同（`check_determinism=True`）、9 步链有限、
  批式不扰单条（`tests/test_z_image_dit.py::test_euler_chain_is_bitwise_and_finite`）；
  出图级复现见 §5d（PNG 字节逐位同 + Δseed/Δprompt 非零）。
- CFG 只有 Turbo 单支（`cfg_min == cfg_max == 1.0`）：负向 prompt / CFG>1 未实现，显式失败。

## 7. 验收件

- 单测（Tier A，CPU + 只读 header；真件档带 `disk`/`gpu` 标记）：
  `tests/test_z_image_keymap.py`、`tests/test_z_image_dit.py`（含 §6 sigma parity 件）、
  `tests/test_z_image_te.py`、`tests/test_z_image_vae.py`、`tests/test_z_image_lora.py`（识别面）、
  `tests/test_z_image_lora_inject.py`（注入面：段序 / bake 落点 / 旁路 / 量化基座 / 失败面 +
  真骨架与真件 LoRA 的 disk 件）、
  `tests/test_engine_families_z_image.py`；家族集合与判族快照同步在
  `tests/test_engine_families.py` / `tests/test_engine_api_schema.py` /
  `tests/test_registry_lora_family.py` / `tests/test_registry_component_family.py`
  （`qwen_3_4b` → `z_image`、Flux.1 AE → `z_image`/kind=`image`）。
- 冒烟/探针：`reports/scratch/zsmoke2.py`（注册表面 + 闸门）、`reports/scratch/zsmoke3.py`
  与 `reports/scratch/zgpu.py`（家族级装载/前向/9 步采样，**开窗跑**）、
  `scripts/spike/zimage_dit_check.py`、`scripts/spike/zimage_dit_load.py <int8|fp8|bf16>`、
  `scripts/spike/zimage_dit_profile.py <int8|bf16>`（**开窗跑**）、`scripts/spike/zimage_lora_probe.py`。
- M-Z2 新增（真件判据脚本，`ALL_OK=True` 才算过）：
  `scripts/spike/zimage_ae_check.py`（AE 签名/键映射/roundtrip/格对齐）、
  `scripts/spike/zimage_te_check.py`（TE 签名/模板/装载三档/nvfp4 拒装/条件复现/卸塔）、
  `scripts/spike/zimage_t2i.py`（出图四发判据，**开窗跑**，见 §5d）。

## 8. 阻塞清单（M-Z2 后现状，代码侧 = `NOT_READY_BLOCKERS`）

已接：TE/AE 接线（`te_qwen3_not_wired` / `ae_flux1_not_wired` 已销）—— 出图路径可用（§5d）；
LoRA 注入刀（`lora_injection_not_wired` 已销：双钩齐、`capabilities.lora=True`，见 §5）。

仍挂账：

- `sampling_chain_reference_parity`：sigma 表逐位 parity **已证**（§6）；未证的是参照侧
  token 距离加权采样层（本机参照源无此类，无源可考）。
- `te_reference_parity_unproven`：本实现走 transformers `Qwen3Model` + `hidden_states[-2]`，
  与 Comfy 定制 TE 塔的**逐位**等价未证（形状/宽度/模板已逐位钉住，见 §5b）。
- `img2img_refiner_hires_inpaint`：`preprocess_refs` / img2img / hi_res / inpaint / refiner 未实现。
- `video_audio_tae`：视频 / 音频 / TAE 不在本族范围。

能力位现状：`t2i=True`（唯一真通的面）、`negative_cfg=False`、`img2img=False`、`lora=True`（注入刀已落）。
未接面的闸门码在 `validate_request` 里逐面显式拒绝（`refiner_faces` 系列 = `capability_unsupported`）。

