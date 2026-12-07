# M2 心跳结论

目标：不 import ComfyUI，用公开库（diffusers 0.42.1 + comfy_kitchen）在本机把 MiniMax-H3
跑成一段带音轨的 mp4。产物：`reports/h3/heartbeat.mp4`。

## 结论

- 心跳打通：本地 ComfyUI 量化权重（int8_convrot）→ 反量化 → diffusers
  `MiniMaxH3Transformer3DModel` + `AutoencoderKLMiniMaxH3` + `AutoencoderKLMiniMaxH3Audio`
  → 双流 Euler 去噪 → 视频/音频 VAE 解码 → pyav 封装 mp4。
- 产物：`reports/h3/heartbeat.mp4`（480x256，h264 17 帧 24fps + aac 立体声）。
  注意：第一版产物生成于"量化附属键未命中 + rope buffer 被 to_empty 清空"两个 bug 修复之前，
  已用修复后的代码重跑覆盖；M3 又修掉 VAE 解码布局（qkv 交错 / SwiGLU 半区）后再次重跑。
- 峰值显存 7.0 GiB（RTX 5090 D v2 24G）；整跑 190s（文件缓存热态）：去噪器加载 124s、
  7 次 Euler step 各 ~10s、解码封装 ~2s。冷缓存首跑 300s 级（首遍 PCIe 踩页）。
- 去噪器装配 639 个参数全命中、0 missing、0 pruned（33.12B，bf16 61.7 GiB 内存态）。
- 终态 latent std：video 1.02 / audio 0.39（修复后即稳定收敛；旧产物为 5–6 的噪声态）。
- `import comfy` 计数为 0（tests/test_no_comfy_import.py 守护）。

## 装配链

| 组件 | 文件 | 加载方式 |
| --- | --- | --- |
| 去噪器 | `minimax_h3_ref2va_int8_convrot.safetensors` | `quant_bridge` 反量化 + `keymap_h3` 映射（qkv 三分、SwiGLU 行交换） |
| 视频 VAE | `minimax_h3_video_vae_fp16.safetensors` | `keymap_vae` 映射（HF 上游命名→diffusers），latents_mean/std 从 metadata 写入 config |
| 音频 VAE | `minimax_h3_audio_vae_fp32.safetensors` | legacy weight_norm 去除参数化后直接对齐裸 weight |
| 调度器 | — | `MiniMaxH3Scheduler(shift=12.0)` / `(shift=3.0)`，8 步 → 7 次 Euler step |
| 布局 | — | `MiniMaxH3PrepareLayoutStep.build_packed_sequence` + `build_row_timesteps`（官方公开 API） |

## 踩坑记录（按修复顺序）

1. **量化附属键命名**：本地 ComfyUI 检查把 `comfy_quant`/`weight_scale` 挂在
   `<prefix>.comfy_quant`（prefix 不含 `.weight`），旧桥按 `<key>.comfy_quant` 查找 →
   从未命中 → int8 码被当权重直接转 bf16（q_proj std 33 而非 0.019）。修好后
   `{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}` 正常走 convrot 反量化。
2. **`to_empty()` 清空非持久 buffer**：meta 构图 + `to_empty` 会把 `__init__` 里算好的
   rope `inv_freq` 一并清成未初始化内存，位置编码变垃圾。改用 accelerate
   `init_empty_weights(include_buffers=False)`，buffer 保持真实值、只实体化参数
   （`neolab.load_h3.build_empty`）。这一条同时修正了去噪器的 RoPE。
3. **metadata config 不能直接喂 `__init__`**：ComfyUI 侧命名（`token_refiner_num_layers`、
   `ffn_hidden_size`…）与 diffusers 参数名不同，且 `text_dim`/`timestep_input_dim` 在
   diffusers 语义下会和张量形状冲突。最终构图统一用 diffusers 默认 config，权重注入按形状仲裁。
4. **`image_model` kwarg**：该参数会让 `__init__` 返回 `ImagePipelineModel` 包装器，必须过滤。
5. **`norm_out` / `token_refiner` 自带 `final_norm`**：AdaLayerNorm 的 RMSNorm 挂在
   `norm_out`（根模块）与 `token_refiner`（根模块）下，块内 hook 覆盖不到 → 一起纳入流式搬运。
6. **`denoise` 必须 `torch.no_grad()`**：否则 autograd 图持有每个 block 的 1.34 GiB 权重，
   逐块累加 → 显存"峰值"72.7 GiB（WDDM 溢出到共享内存）、单步 4 分钟。加 no_grad 后
   峰值 9.8 GiB、单步 ~10s。
7. **视频 VAE 键名是上游 HF 命名**：`x_embedder→proj_in`、`to_qkv` 三分、`to_out→to_out.0`、
   `ff.w1→ff.net.0.proj`、`ff.w2→ff.net.2`、`down.N.block.M→down_blocks.N.resnets.M`、
   `downsample→downsamplers.0`、`nin_shortcut→conv_shortcut`、`mask_token` 丢弃。
8. **音频 VAE 用 legacy weight_norm**（`weight_g/weight_v`）：`remove_weight_norm` 去掉参数化后，
   文件里的裸 `weight` 直接对齐。
9. **VAE 空间下采样是 16**：latent = pixel/16，patch (1,2,2) → 像素边长必须是 32 的倍数；
   先前误用 /32 导致出片 256x128。
10. **音频解码输出 `(2,1,T)`**：`permute(1,0,2)[0] → (2,T)`；pyav 打包 s16 立体声需要
    `(1, N*2)` 交错数组。

## 本轮限制（M3 起处理）

- 文本条件暂用随机 embedding（TE 权重加载是 M2b）；因此画面内容是噪声状、音轨近似静音——
  随机条件下模型输出趋条件均值。音频 VAE 解码路径已单测验证（随机 latent 解码为满幅波形，
  abs mean 0.43 / max 1.0），静音是模型输出而非装配缺陷。
- 未接 Turbo LoRA（8 步为演示值）。
- 62GB bf16 权重常驻内存 + 每步 PCIe 全量搬运：热身后 ~10s/步。M3 方向：int8 常驻 +
  按块上卡反量化（comfy_kitchen INT8 GEMM），把内存压到 31.7GB、首步踩页也消掉。
- 8 步计划实际是 7 次 Euler step（`MiniMaxH3Scheduler.set_timesteps(8)` 返回 7 个 timestep，
  官方行为）。
