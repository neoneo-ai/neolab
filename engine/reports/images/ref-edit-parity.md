# M5a-a4：参考编辑端到端（参考图 -> TE 视觉塔 -> DiT int8 -> VAE）

参考图两条路进模型：视觉这一路进 TE（Qwen3-VL 视觉塔 + deepstack + M-RoPE），像素这一路进 VAE 编码成参考潜变量，
接在噪声 token 之前。循环与 a3 同一份。逐位对账对象 = 安装版 `QwenImage21Pipeline` 的 `image=` 分支（参照 A）。

产物件：`src/neolab/load_te_image.py`（`ref_size` / `build_processor` / `encode_te_image`）、
`src/neolab/load_vae_image.py`（`image_tensor`）、`scripts/m5_a4_e2e.py`（引擎腿）、
`scripts/m5_a4_refA.py`（参照 A 腿）、`reports/images/_cmp_refA.py`（embeds / 逐步 x+pred / PNG 三档对账）。

## 1. 口径（逐条对齐范本）

| 环节         | 范本（`QwenImage21Pipeline`）                                        | 我方实现                                             |
|--------------|--------------------------------------------------------------------|----------------------------------------------------|
| 参考图归一   | `calculate_dimensions(1024^2, w/h)`，边长 32 对齐，LANCZOS          | `ref_size()`（同公式，实测 864x1280 -> 832x1248）  |
| 条件模板     | `<image1><|vision_start|><|image_pad|><|vision_end|>{prompt}`      | `PROMPT_TEMPLATE_TI2I`（逐字照抄）；多图把 `<image1>` 段复制成 `<image1> <image2> ...` |
| processor    | `Qwen3VLProcessor`（TE 目录无 `preprocessor_config.json`）         | 现场装配：patch 16 / temporal 2 / merge 2 / mean·std 0.5 / min_pixels 3136 / max_pixels 12845056（ComfyUI `process_qwen2vl_images` 默认） |
| 视觉读数     | RGBA 压白底读 3 通道（检查点是这么训练的）                        | `encode_te_image` 用 alpha 贴白底                   |
| 参考潜变量   | 4 通道 LANCZOS -> fp32 -> /255 -> 2x-1 -> dtype -> `vae.encode` -> `latent_dist.mode()` -> (raw-mean)/std -> pack | `image_tensor()` + `normalize_latent()` + `pack_latents()` |
| 条件取层     | final RMSNorm **之前**的最后一层                                    | norm 的 post-hook 取 `args[0]`（同 a3，见 `encode_te` 注释） |
| 循环         | `x = cat([image_latents, latents])`；`img_mask` = pad 位 + 目标槽（4x 展开）；`img_shapes` = [参考格..., 目标格]；`timestep = bf16(t)/1000`；pred 取后段；`scheduler.step` 只作用目标段 | `dit_phase` 同结构（`append_target_slots` 给目标槽） |
| CFG（正负同节点两路） | `pred = neg + true_cfg_scale*(pos - neg)`，负分支用同一组参考图再跑一次 `encode_prompt` | `--neg=` 给负 prompt，`encode_te_image(neg=)` 出 `neg_hidden`/`neg_img_mask`，合成式在 bf16 上算 |

## 2. 逐位对账结果（e2e vs 参照 A）

参照 A 的参考潜变量由引擎腿注入（`--image-latents`），这样剩下的差异只剩循环本身。

| 运行                     | 参考格               | joint token        | 步数 | 平均步时 e2e/refA | DiT 峰值 | x bitwise | pred bitwise | latent cos | PNG SSIM/PSNR |
|--------------------------|----------------------|--------------------|------|-------------------|----------|-----------|--------------|------------|---------------|
| int8 512x512             | (1,64,64)            | 1045+4096+1024     | 28   | 0.397 / 0.397     | 7.50GiB  | 28/28     | 28/28        | 1.000000   | 1.0000 / inf  |
| int8 1024x576 `--seg`    | (1,48,86)            | 1053+4128+2304     | 28   | 0.568 / 0.554     | 7.69GiB  | 28/28     | 28/28        | 1.000000   | 1.0000 / inf  |
| int8 512x512 双参考图    | (1,64,64)+(1,78,52)  | 2065+8152+1024     | 4    | 0.844 / 0.87      | 8.09GiB  | 4/4       | 4/4          | 1.000000   | 1.0000 / inf  |
| int8 512x512 负 prompt CFG2.0 | (1,64,64)       | 1045+4096+1024     | 4    | 0.997 / 0.869     | 7.52GiB  | 4/4       | 4/4          | 1.000000   | 1.0000 / inf  |
| bf16 512x512             | (1,64,64)            | 1045+4096+1024     | 28   | 0.588 / 0.592     | 14.00GiB | 28/28     | 28/28        | 1.000000   | 1.0000 / inf  |

TE 相峰值 9.92GiB（含 processor 展开 + 视觉塔），VAE 编参考图 2.3GiB、解码峰值 2.30GiB。
每条腿的 `hidden` 与 `img_mask` 都逐位相同（`--embeds` 对账，cos 1.00000000）。

## 3. 关键判定

- **格对齐是硬约束**：`grid_h*grid_w` 必须等于 `latent_h*latent_w/4`，只有 32 对齐的参考尺寸成立。processor 的
  `min_pixels/max_pixels` 必须覆盖归一后的面积（3136 / 12845056），否则视觉格与潜变量格对不上，范本
  `build_token_metadata` 直接报 `img_shapes` 与 `img_mask` 不一致（`reports/images/_probe_processor.py`）。
- **参考潜变量必须注入参照 A**：VAE 编码的 cuDNN 卷积算法随显存分配选择变化，同进程逐位可复现、跨进程不可
  （`reports/images/_probe_imglat.py`）。注入后逐位对账才有意义，否则第一步就断。
- **bf16 门槛修正**：bf16 文件 13.25GiB，实测峰值 14.00GiB，旧门槛照 a2 估的 20GiB 会把 bf16 腿白跳过；
  同时 int8 的 `quantized > 0` 判定改为只对 int8 生效——bf16 没有量化张量，旧判定把 bf16 腿判成 FAIL。
- **CFG 合成式在 bf16 上逐位敏感**：`neg + scale*(pos - neg)` 必须在 bf16 张量里算；先在 fp32 算再转回会差 ULP。
- `--kv-cache` 保持关闭（同 a3：范本自述缓存让首块差 1 ULP 并被 32 层与每步放大）。

## 4. 语义保持（身份/服饰）

参考图 = 红 cube（512x512，seed 0，28 步）：

- prompt 与参考图原提示词同（"a red cube on a white table"）-> 出图逐位等于参照 A，构图/机位/光照保持。
- prompt 改 "the same red cube, now painted blue, same camera angle, white studio background" -> 几何、机位、阴影、
  透视全保持，只有颜色换蓝（`reports/samples/M5_a4_semantic_blue_cube.png`）。

## 5. 复现命令

```powershell
$py = 'C:\Users\tony\.unsloth\studio\unsloth_studio\Scripts\python.exe'
# 引擎腿（参考图 -> 出图 + traj + embeds + 参考潜变量）
& $py scripts/m5_a4_e2e.py int8 --image=reports/samples/ours_int8_512x512_enprompt.png `
  --size=512x512 --steps=28 --seed=0 --dump-traj --dump-embeds
# 参照 A（注入引擎腿的参考潜变量，只比循环）
& $py scripts/m5_a4_refA.py int8 --image=reports/samples/ours_int8_512x512_enprompt.png `
  --image-latents=reports/M5_a4_e2e_int8_imglat.pt --size=512x512 --steps=28 --seed=0 --dump-embeds
# 三档对账（embeds 逐位 / 逐步 x+pred 逐位 / PNG SSIM+PSNR）
& $py reports/images/_cmp_refA.py reports/M5_a4_e2e_int8_traj.pt reports/M5_a4_refA_int8_traj.pt `
  --grid=512x512 --bitwise `
  --embeds=reports/M5_a4_e2e_int8_embeds.pt,reports/M5_a4_refA_int8_embeds.pt `
  --png=reports/M5_a4_e2e_int8.png,reports/M5_a4_refA_int8.png
```

负 prompt（正负同节点两路）加 `--neg="low quality, blurry, watermark"`，两条腿都加；参照 A 侧
`true_cfg_scale=2.0` 由 `--neg` 自动开。

## 6. 单测

`tests/test_load_image_units.py` 加 3 条（纯 CPU，不碰权重大文件）：
`ref_size` 面积/32 对齐 + 与 `latent_shape` 同源、`PROMPT_TEMPLATE_TI2I` 与多图槽、`image_tensor` 4 通道与值域。
全量 `python -m pytest -q` = 54 passed（~59s）。

## 7. 遗留

- 双参考图只做到 4 步逐位（循环口径已确认），28 步全长逐位未跑。
- 参考图非 32 倍数尺寸（如 550x1234）由 `ref_size` 归到 32 倍，只实测 864x1280 -> 832x1248 一例。
- ComfyUI 侧 `TextEncodeQwenImage21` 参考出图的逐图对照（a5 扩图 / a6 局部编辑）未开始；本层只对齐安装版
  diffusers 范本。
- `reports/images/_probe_vaeip.py` 的 image_processor 逐像素探针仍是 a2b 口径，未覆盖参考图的 RGBA 压白底分支。
