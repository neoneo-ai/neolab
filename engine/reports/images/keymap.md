# M5a-a1 生图权重键位解剖（2026-11-22）

工具：`scripts/m5_keys.py`（只读 safetensors header + diffusers/transformers **小尺寸模板**取模板键；
模板 `num_layers=2`、CPU 秒级，键名与全尺寸一致）。产物：`reports/keys_m5.json`。
键名按 `.\d+.` → `.N.` 折叠后比对；量化附属键（`.weight_scale`/`.comfy_quant` 等）不计入键位比对
（走 `neolab.quant_bridge`）。形状级校验是 a2 的活（需全尺寸实例，几 GB 内存）。

## 1. 文件解剖

| 标签 | 文件 | GB | 张量 | 量化附属 | dtype 分布 | 结构计数 |
| --- | --- | --- | --- | --- | --- | --- |
| krea2_dit | `Krea2/krea2_turbo_int8_convrot` | 12.57 | 430 | 448 | F32 354 / BF16 76 / I8 224 / U8 224 | blocks 28、txtfusion.layerwise 2、refiner 2、tmlp 2、tproj 1、txtmlp 2（+scale） |
| q21_dit | `QwenImage2.1/qwen_image_2.1_int8_convrot` | 6.76 | 265 | 384 | F32 192 / BF16 73 / I8 192 / U8 192 | transformer_blocks 32 |
| q21_dit_bf16 | 同族金标准 | 13.25 | 265 | 0 | BF16 265 | transformer_blocks 32 |
| te_8b | `qwen3vl_8b_int8_convrot` | 8.71 | 750 | 508 | F32 254 / BF16 496 / I8 254 / U8 254 | text layers 36 + visual 351 |
| te_4b | `qwen3vl_4b_fp8_scaled` | 4.88 | 713 | 504 | F32 252 / BF16 461 / F8_E4M3 252 / U8 252 | text layers 36 + visual（**无 lm_head**） |
| vae_qwen | `qwen_image_vae` | 0.24 | 194 | 0 | BF16 194 | encoder 84 / decoder 106 / conv1 32ch / conv2 16ch |
| vae_q21 | `qwen_image_2.1_vae_bf16` | 0.63 | 238 | 0 | BF16 238 | encoder 102 / decoder 132 / conv1 128ch / conv2 64ch |
| cn_union | `qwen_image_2.1_fun_controlnet_union_int8_convrot` | 3.52 | 164 | 226 | F32 113 / BF16 51 / I8 113 / U8 113 | control_blocks 16、`control_img_in[4096,129]` |
| lora_outpaint | `qwen-image-2.1-outpaint-v2` | 0.15 | 384 | 0 | BF16 384 | 全 `diffusion_model.*`（PEFT 风格） |

量化签名与 M1 一致（`.comfy_quant` U8 内嵌 JSON + `.weight_scale` F32 + I8/F8 码）；`te_4b` 是 fp8_scaled
（F8_E4M3 + weight_scale）→ M1 的 `quant_bridge` 两条路都现成。

## 2. 键位覆盖率（折叠键集比对）

| 权重 × 模板 | comfy | 模板 | 命中 | 覆盖率 | 判定 |
| --- | --- | --- | --- | --- | --- |
| q21_dit × `QwenImage21Transformer2DModel` | 17 | 18 | 16 | **0.9412** | **选定**：1 条拆分规则即 100% |
| q21_dit × `QwenImageTransformer2DModel` | 17 | 45 | 11 | 0.6471 | 落选（6 处结构不同） |
| q21_dit_bf16 × 同两模板 | 17 | 18/45 | 16/11 | 0.9412/0.6471 | 同上（int8 与 bf16 键集一致，量化不改名） |

## 3. 逐条结论

**Qwen2.1 DiT ＝ `QwenImage21Transformer2DModel`（选定）**。默认 config 与权重逐项吻合：32 层、hidden 4096
（heads 32 × dim 128）、`img_in[4096,64]`、`context_in_dim 4096`、`patch_size 1`、`modulation` 是 ParameterList
（键呈 `modulation.N.weight`）。唯一差异是 MLP 融合写法：权重侧 `transformer_blocks.N.img_mlp.gate_up.weight`
↔ 模板侧 `img_mlp.gate_layer.weight` + `img_mlp.proj.weight`（融合 [gate;up] 拆二，行序由 a2 用形状与数值定）。
对照落选证据（`QwenImageTransformer2DModel`）：权重里没有 `txt_in.in_layer/out_layer/text_norm`（Q1 是双流文本塔）、
没有 `img_mod.1`/`txt_mod.1`/`attn.add_*`/`txt_mlp.*`，而 `modulation.N.weight`、`img_mlp.out` 在 Q1 模板无对应。

**TE ＝ `transformers.models.qwen3_vl`（选定）**。唯一差异是前缀改名：`model.layers.N.* →
model.language_model.layers.N.*`、`model.embed_tokens → model.language_model.embed_tokens`、
`model.norm → model.language_model.norm`。visual 塔键（含 `visual.deepstack_merger_list.*`）全部直接命中
→ 参考图条件用现成 `Qwen3VLForConditionalGeneration` 装配即可。`te_4b` 无 `lm_head.weight`（编码不需要，
键映射里显式记为可缺失）。维度事实：**8B hidden 4096**（`model.norm[4096]`、`q_proj[4096,4096]`、36 层、
`visual.pos_embed[2304,1152]`）；**4B hidden 2560** 且 `q_proj[4096,2560]`（GQA 出 32×128）、
`visual.pos_embed[2304,1024]`。→ **口径修正**：先前笔记「2560 在权重里找不到依据」不准确——2560 是 **4B TE 的
hidden**（Krea2 用的正是 4B TE），Krea2 图像流 hidden 是 6144，8B TE 才是 4096。

**两套 VAE 都要自写键映射**（0 命中，命名族不同）。权重侧是上游 HF 风格：`encoder.head.N.{gamma,weight,bias}`、
`encoder.downsamples.N.{residual.N,shortcut,resample,time_conv}`、`encoder.middle.N.{norm,to_qkv,proj,residual.N}`、
`decoder.upsamples.N.*`（2.1 多一层嵌套 `encoder.downsamples.N.downsamples.N.*`）；diffusers 侧是
`encoder.conv_in/conv_out`、`encoder.down_blocks.N.{conv1,conv2,conv_shortcut,norm1,norm2,resample}`、
`encoder.mid_block.attentions.N`、`decoder.{mid_block,up_blocks,norm_out,conv_out}`。a2 映射草案（照
`keymap_vae.py` 写法）：`encoder.conv1→encoder.conv_in`；`encoder.head→{encoder.norm_out.gamma,
encoder.conv_out}`；`encoder.downsamples.N→encoder.down_blocks.N`；`residual.N→conv1/conv2`、
`shortcut→conv_shortcut`、`norm→norm1/norm2`；`encoder.middle.N→encoder.mid_block`；
`to_qkv→attn.to_q`（三分注入，复用 `keymap_vae.qkv_split_heads`）；`decoder.conv1→conv_in`、
`decoder.upsamples→up_blocks`、`decoder.head→{norm_out,conv_out}`。权重侧的 `conv1[32,32,1,1,1]` /
`conv2[16,16,1,1,1]`（2.1 为 128/64）在两个模板里**无对应参数**（Qwen VAE 的 patchify 侧层）→ 键映射显式判
`None`，由 loader 单独接。潜空间通道：`vae_qwen` 出 16ch（conv2 16）配 Krea2 `first[6144,64]`（patch 2 → 64）；
`vae_q21` 出 64ch（conv2 64）配 `QwenImage21Transformer2DModel(in_channels=64, patch_size=1)`。

**控制网 patch 与 diffusers 类是不同物种**：权重侧是 Fun-ControlNet 浅塔——16 个 `control_blocks`
（`before_proj/after_proj` + `attn.to_q/k/v/to_out.0` + `attn.norm_q/norm_k` + `img_mlp.gate_up/out`），
hidden 4096，输入 `control_img_in[4096,129]`＝128ch 潜变量 + 1ch 条件掩码；diffusers 的
`QwenImageControlNetModel` 是 Qwen-Image 60 层双流水塔（hidden 3072、64ch、`controlnet_blocks.N` 输出层 +
`controlnet_x_embedder`）。→ a7 自研轻量控制网类（16 blocks、与 2.1 DiT 同 hidden、逐层残差注入）。

**Krea2 是自研 DiT，架构已从键位解开**（无 diffusers 类，0 命中）：
- 图像流 28 × `blocks.N`，hidden 6144：`attn.wq[6144,6144]` + `wk/wv[1536,6144]` → **GQA 48 q heads / 12 kv
  heads（head_dim 128）**；`attn.gate[6144,6144]`（门控注意力输出）；`attn.qknorm.{qnorm,knorm}.scale[128]`
  （逐 head RMS QK-norm）；`prenorm/postnorm.scale[6144]`；`mod.lin[36864]`＝6×6144 每块调制基底；
  `mlp.{gate,up}[16384,6144]` / `down[6144,16384]`（SwiGLU，ffn 16384 ≈ 8/3×hidden）。
- 进出：`first.weight[6144,64]`（16ch latent × 2×2 patch）、`last.linear[64,6144]` + `last.modulation.lin[2,6144]`
  + `last.norm.scale`。
- 时间路：`tmlp.0[6144,256]`（256 维 sinusoid → 6144）、`tmlp.2[6144,6144]`、`tproj.1[36864,6144]`
  （时间 → 6×6144 全局调制）。
- 文本路＝**独立文本塔，hidden 2560（＝4B TE 的 hidden）**：`txtfusion.layerwise_blocks.{0,1}` 与
  `txtfusion.refiner_blocks.{0,1}`（2560、MHA 20 heads、mlp 6912）＋ `txtfusion.projector.weight[1,12]`
  （12 个 TE tap 的混合权重，配 `txtmlp.0.scale[2560]`）＋ `txtmlp.1[6144,2560]`（文本 2560 → 图像 6144 的桥）
  ＋ `txtmlp.3[6144,6144]`。
- 权重内无位置编码/RoPE 参数 → 纯计算（head_dim 128），与 M3 视频侧同源做法一致。
→ M5b 的 b2 风险（4096↔6144 投影口径）实质消解：**Krea2 配 4B TE（2560），文本塔在 2560 域内运行，跨域只走
`txtmlp` 一次**。

**LoRA**：384 键全 `diffusion_model.*`（PEFT `lora_A/B` 风格，bf16），基座是 2.1 DiT（`transformer_blocks.*`），
走 M3 的 `lora_h3` 同类通道，无需 diffusers 类。

## 4. a2 待办（键位 → 形状/数值）

1. 全尺寸 `QwenImage21Transformer2DModel(num_layers=32)` 建骨架（meta/低内存），逐键形状比对 265 键；
   `img_mlp.gate_up` 拆分规则用 `q21_dit_bf16` 金标准做数值校验（int8 与 bf16 键集一致）。
2. VAE 键映射落 `src/neolab/keymap_image.py`（含 `to_qkv` 三分、`conv1/conv2 → None`），配纯函数单测。
3. TE 前缀改名落 `src/neolab/load_te_image.py`，`lm_head` 显式判可缺失。
4. 控制网自研类的形状表（16 blocks 的 before/after proj 与 DiT 注入点）。

**a2 已完成（2026-11-22，详见 reports/images/shapes.md）**：meta 骨架逐键形状比对**全 PASS**——
2.1 DiT 265 键 → 297 模板位（gate_up 拆二）、两套 VAE 194/238 键 1:1、TE 750/713 键 1:1，
missing / unexpected / shape_bad 全零；键映射落 `src/neolab/keymap_image.py`，
配 `tests/test_keymap_image.py` 5 条纯函数测试。本节三处口径修正：① `conv1/conv2` 就是
`quant_conv/post_quant_conv`（非“无对应”）；② `to_qkv` 两侧同为融合写法，不需三分注入；
③ 折叠键不可反推具体键，形状校验与单测一律直读 header。`gate_up` 两半行序由 a3 数值收口。

| te_8b × `Qwen3VLForConditionalGeneration` | 41 | 41 | 28 | 0.6829 | **改名后 100%**（纯前缀差） |
| te_4b × 同上 | 40 | 41 | 27 | 0.6750 | 改名后 100% 减 `lm_head`（打包剥掉） |
| vae_qwen × `AutoencoderKLQwenImage` | 48 | 58 | 0 | 0.0 | 需自写键映射 |
| vae_q21 × `AutoencoderKLQwenImage21` | 48 | 60 | 0 | 0.0 | 需自写键映射（与上同族命名） |
| cn_union × `QwenImageControlNetModel` | 14 | 45 | 0 | 0.0 | **不同物种**，需自研 |
| krea2_dit × 两个 DiT 模板 | 51 | 45/18 | 0 | 0.0 | **diffusers 无对应类** |
