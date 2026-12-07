# M2b 文本条件结论

目标：把 `qwen3vl_32b_minimax_h3_int8_convrot` 接进心跳，让画面由 prompt 决定。

## 文件事实

- `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`，metadata
  `{"num_hidden_layers": 50, "output": "unnormalized_hidden_after_layer_50"}`。
- LM 键为 `model.layers.N.*`（50 层，hidden 5120，q 8192=64×128，kv 1024=8×128，ffn 25600），
  **无 final norm、无 lm_head**；另有 `visual.*`（Qwen3-VL 视觉塔，t2va 不用）。
- 量化 schema：`{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`，
  附属键挂在 `<prefix>.comfy_quant`（prefix 不含 `.weight`）。
- 8b 变体是通用 Qwen3-VL-8B（36 层、4096 维、有 norm/lm_head），不是 H3 conditioner。

## 口径（与 ComfyUI `comfy/text_encoders/minimax.py` 一致）

- tokenizer：Qwen2 BPE（`qwen25_tokenizer` 的 vocab/merges），`add_special_tokens=False`；
  t2va presentation 就是 **prompt 原文**，无 chat 模板、无特殊 token（空串回退 151643）。
- conditioning：`Qwen3VLTextModel` 第 50 层输出（在 final norm 之前），hook 在最后一层取。
- token tags：全 1（文本模态）。

## 结果

- 装配：`Qwen3VLTextModel`，50 层参数全命中（`norm.weight` 缺失属预期，置 1 占位不参与输出）。
- 耗时：TE 加载 74s（int8→bf16，CPU 常驻 ~50GB），单 prompt 前向 10–12s，逐层流式峰值显存 2.4 GiB；
  整个 prompt 渲染 346–365s（TE 86s + 去噪器 124–144s + 7 步 ×10s + 解码封装）。
- 语义区分：两个中文 prompt 的逐 token 余弦均值 0.62（随机 embedding 基线无意义）。
- 条件敏感性（同 seed，仅换 prompt）：
  - video latent `mean|A-B| = 1.38`（相对 151%），audio `0.36`（117%）；
  - 终态 latent std：A video 1.02 / audio 0.50，B video 1.11 / audio 0.39
    （随机 embedding 时 video std 5–6，属噪声态）。
- 产物：`reports/h3/heartbeat_prompt.mp4`、`reports/h3/heartbeat_prompt_b.mp4`（480x256，17 帧 + AAC）。
  M3 阶段修复 VAE 解码器（qkv 按 head 交错、SwiGLU 半区交换）后已重跑，画面为正常的
  猫/夜景内容；int8-GEMM 模式下整跑（含 TE）约 **170–190s**。
- 峰值显存 7.0 GiB。

## 踩坑

1. **`to_empty()` 清空非持久 buffer**（与 M2 同根）：rope `inv_freq` 变垃圾 → 改用
   `init_empty_weights(include_buffers=False)` + 只实体化参数（`load_h3.build_empty`），
   buffer 设备随 `device` 参数走（否则 decode 时 CPU buffer vs CUDA 张量报错）。
2. **量化附属键命名**：`<prefix>.comfy_quant`，旧桥按 `<key>.comfy_quant` 找不到 →
   int8 码直当权重（q_proj std 33 而非 0.019）。
3. **`norm` 也要上卡**：conditioning 取 norm 之前，但 forward 仍会执行 final norm，
   CPU 权重会和 CUDA 激活设备冲突。
