# M1 文件解剖结论（2026-11-21）

## 判定表（reports/inspect_m1.json，11 文件 0 unknown）

| 文件 | 家族 | 量化格式 | 体积 |
| --- | --- | --- | --- |
| fasth3_omniref_8step_pruned_int8_convrot | h3_denoiser | int8_tensorwise + convrot 256 | 20.69GB |
| minimax_h3_fl2va_pruned_int8_convrot | h3_denoiser | int8_tensorwise + convrot 256 | 19.53GB |
| minimax_h3_ref2va_int8_convrot（未剪枝） | h3_denoiser | int8_tensorwise + convrot 256 | 31.74GB |
| qwen3vl_8b_fp8_scaled | text_encoder | float8_e4m3fn + weight_scale | 9.86GB |
| qwen3vl_8b_int8_convrot | text_encoder | int8_tensorwise + convrot 256 | 8.71GB |
| minimax_h3_video_vae_fp16 | vae | plain F16（metadata 带官方 AutoencoderKLLegacy config + latents_mean/std） | 4.85GB |
| minimax_h3_video_vae_int8_convrot | vae | int8_tensorwise + convrot 256 | 2.95GB |
| minimax_h3_audio_vae_fp32 | audio_vae | plain F32 | 0.56GB |
| taeh3 | tae | plain F32（TAEHV nn.Sequential 数字键） | 0.01GB |
| minimax_h3_latent_upscaler_3d_conv_v1_fp16 | upscaler | plain F16（in/out_blocks 自定义图） | 0.64GB |
| minimax_h3_fun_controlnet_union_pruned_int8_convrot | controlnet | int8_tensorwise + convrot 256（control_blocks 平行块图） | 2.14GB |
| minimax_h3_turbo_4STEPS_comfyui（LoRA） | lora | PEFT 风格 lora_A/B + 基座兼容矩阵 metadata | 0.73GB |

## 量化事实

- ComfyUI 量化签名 = `<key>.comfy_quant`（U8 张量内 JSON）+ `<key>.weight`（I8/F8 码）+ `<key>.weight_scale`（F32）。
- `int8_convrot` 文件实为 **int8_tensorwise + Hadamard convrot group 256**（W8A16 域变换权重，非逐行）。
- `fp8_scaled` 为 float8_e4m3fn + per-tensor weight_scale。
- safetensors header 用老式 `data_offsets` 字段（非官方 `data_off`）。

## keymap 结论（tests/test_keymap_h3.py 全绿）

- **未剪枝官方图（ref2va/fl2va int8_convrot）→ diffusers 0.42.1 `MiniMaxH3Transformer3DModel`：映射覆盖 100%，0 剪枝键，0 未映射目标。**
- 规则：`blocks.N→transformer_blocks.N`；`token_refiner.blocks.N→refiner_blocks.N`；`attn.qkv_proj→to_q/k/v 拆三`；`attn.out_proj→to_out.0`；`q_norm/k_norm→norm_q/norm_k`；`mlp.fc1→ff.net.0.proj`（fused [gate;up]→[main;gate] 行序交换）；`mlp.fc2→ff.net.2`；`video_patch_proj→proj_in`；`audio_patch_proj→audio_proj_in`；`condition_proj→context_embedder`；`time_embedder.proj_in/out→linear_1/2`；`final_layer.{norm,adaln_proj,video_out,audio_out}→{norm_out.norm,norm_out.linear,proj_out,audio_proj_out}`；`rope.inv_freq` 由 config 运行时生成。
- **剪枝变体（fasth3 等）与 diffusers 图不兼容**：`adaln_t_table`（8 步预计算表取代 time_embedder MLP）、`attn.to_gate_compress`（diffusers 无此模块）。心跳必须用未剪枝文件。
- denoiser metadata 的 config 与 diffusers 默认 config 逐字吻合（hidden 5376 / 50 层 / refiner 2 / 56×128 / ffn 14336 / vae 24ch / audio 32ch / patch (1,2,2) / text 5120 / shift 12 音频 3）。
- turbo LoRA metadata 自述基座兼容：`non-pruned bf16 或 int8_convrot 可用；pruned 不兼容（AdaLN 输入 8 vs 2688）`。

## M2 心跳选型

- denoiser：`F:\models\diffusion_models\MiniMaxH3\minimax_h3_fl2va_int8_convrot.safetensors`（未剪枝首帧→视频，31.7GB）
- TE：`F:\models\text_encoders\qwen3vl_8b_int8_convrot.safetensors`（transformers 原生键）
- VAE：`minimax_h3_video_vae_fp16.safetensors`（metadata 自带官方 config + latents 统计）
- scheduler：shift 12（视频）/ 3（音频），双流联合去噪，patchify/unpatchify 按 cvm/video.py 范本
- 装配全部在进程内：diffusers 组件 + 自写 int8_tensorwise convrot dequant（comfy_kitchen Apache layouts）
