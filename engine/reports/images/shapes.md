# M5a-a2 形状校验（2026-11-22）

工具：`scripts/m5_shapes.py`。骨架在 **meta device** 上构建（`accelerate.init_empty_weights`），
只登记参数形状，不搬权重、不占显存（2.1 DiT 14.2B、Qwen3-VL 8B 都零分配），整轮秒级。
判定口径 = 键映射后 **missing / unexpected / shape_bad / unmapped 全零**。产物：`reports/M5_shapes.json`。

## 1. 判定表

| 权重 | 模板 | 权重键 | 模板位 | missing | unexpected | shape_bad | unmapped | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `q21_dit`（int8_convrot） | `QwenImage21Transformer2DModel`（默认 config） | 265 | 297 | 0 | 0 | 0 | 0 | **PASS** |
| `q21_dit_bf16`（金标准） | 同上 | 265 | 297 | 0 | 0 | 0 | 0 | **PASS** |
| `vae_qwen` | `AutoencoderKLQwenImage` | 194 | 194 | 0 | 0 | 0 | 0 | **PASS** |
| `vae_q21` | `AutoencoderKLQwenImage21` | 238 | 238 | 0 | 0 | 0 | 0 | **PASS** |
| `te_8b`（int8_convrot） | `Qwen3VLForConditionalGeneration`（header 推导 config） | 750 | 750 | 0 | 0 | 0 | 0 | **PASS** |
| `te_4b`（fp8_scaled） | 同上（4B 维度） | 713 | 713 | 0 | 0 | 0 | 0 | **PASS** |

`q21_dit` 的模板位比权重键多 32：32 个融合 `img_mlp.gate_up` 一拆二（`proj` + `gate_layer`）。

## 2. Qwen2.1 DiT：默认 config 与权重逐项吻合

类默认值（实测打印）：`num_layers=32, patch_size=1, in_channels=64, heads 32x128, context_in_dim=4096`。
header 推导值：`{num_layers 32, inner_dim 4096, heads 32, head_dim 128, in_channels 64, ffn 12288,
context_in_dim 4096, out_channels 64, modulation 行 16384 = 4x4096}` → **无需任何 config 覆写**。

`img_mlp.gate_up[24576,4096]` → `proj[12288,4096]` + `gate_layer[12288,4096]`（形状自洽，
`out[4096,12288]` 对上 ffn 宽）。diffusers 的 `QwenImage21SwiGLUFeedForward` 是
`out(silu(gate_layer(x)) * proj(x))`，两半的**行序**（前 proj / 后 gate）形状上无法判定，
留给 a3 用 `q21_dit_bf16` 金标准 + 逐步潜变量 parity 定（规则集中在 `keymap_image.split_gate_up`，
改一处即可）。控制网 `control_blocks.N.img_mlp.gate_up[24576,4096]` 共用同一条规则。

## 3. 两套 VAE：键位 100%，命名规则定型

`src/neolab/keymap_image.py` 的 `map_vae_key` 规则（已 100% 覆盖两套，无 `to_qkv` 拆分）：

| 权重侧 | diffusers 侧 | 备注 |
| --- | --- | --- |
| `conv1` / `conv2` | `quant_conv` / `post_quant_conv` | 1.0 是 32/16ch，2.1 是 128/64ch（**a1 说模板无对应，是错的**） |
| `encoder.conv1` / `decoder.conv1` | `encoder.conv_in` / `decoder.conv_in` | |
| `{side}.head.0.gamma` / `head.2.weight,bias` | `{side}.norm_out.gamma` / `{side}.conv_out.weight,bias` | head 是 `[GroupNorm, SiLU, conv]` |
| `{side}.middle.N.residual.{0,2,3,6}` | `{side}.mid_block.resnets.N.{norm1,conv1,norm2,conv2}` | Sequential 下标 0=norm1 2=conv1 3=norm2 6=conv2 |
| `{side}.middle.{norm,to_qkv,proj}` | `{side}.mid_block.attentions.k.*` | attention 下标按键集结构判定（第几个 attention 块），序列是 `[resnet, attn, resnet]` |
| `encoder.downsamples.N.*`（1.0，扁平） | `encoder.down_blocks.N.*` | **逐号 1:1**（含 `resample.1`/`time_conv`/`shortcut→conv_shortcut`） |
| `decoder.upsamples.N.*`（1.0，扁平） | `decoder.up_blocks.(N//4).{resnets.(N%4) | upsamplers.0.*}` | **4 槽一组**：3 个 resnet + 1 个 upsample |
| `encoder.downsamples.L.downsamples.M.*`（2.1，嵌套） | `encoder.down_blocks.L.{resnets.M, downsampler.*}` | |
| `decoder.upsamples.L.upsamples.M.*`（2.1，嵌套） | `decoder.up_blocks.L.{resnets.M, upsampler.*}` | 2.1 是 `upsampler`，1.0 是 `upsamplers.0` |

形状：`vae_qwen` 权重与模板同为 5D 因果 conv3d，**零形状归一**。`vae_q21` 权重是从视频版打包的
5D（时序维恒为 1），模板是 4D → 装载时必须走 `fit_shape` 的 `squeeze(2)`（`conv1/conv2`、
`conv_in`、`residual.2/6`、`time_conv` 全在这条路上）；`norm.gamma [C,1,1,1]` 两侧同为 4D。

`to_qkv` 两侧都是融合写法（1152 = 3x384、2304 = 3x768、3456 = 3x1152）→ **不需要三分注入**
（a1 草案里复用 `keymap_vae.qkv_split_heads` 的判断取消）。

## 4. Qwen3-VL TE：前缀改名即 100%

`map_te_key`：`model.* → model.language_model.*`；`model.visual.*`、`lm_head.weight` 原样透传。
形状校验用 header 推导的 config 建骨架（`build_te_template`）：

| 派生项 | te_8b | te_4b |
| --- | --- | --- |
| vocab / hidden / layers | 151936 / 4096 / 36 | 151936 / 2560 / 36 |
| heads（GQA）/ head_dim / ffn | 32 / 8 / 128 / 12288 | 32 / 8 / 128 / 9728 |
| visual depth / hidden / ffn / out | 27 / 1152 / 4304 / 4096 | 24 / 1024 / 4096 / 2560 |
| pos_embed / patch / deepstack | 2304 / 2x16x16 / 3 段 | 2304 / 2x16x16 / 3 段 |
| lm_head | 有（I8） | **无**（打包剥掉，编码不需要；模板侧 `tie_word_embeddings=False` 时唯一允许缺失项） |

`o_proj[2560,4096]`（4B）这类 GQA 出宽的形状全部命中 → 参考图条件（visual 塔 + deepstack）可直接装配。

## 5. 控制网与 Krea2：无 diffusers 模板，出建模输入表

`cn_union`（164 键，无模板）：16 个 `control_blocks`，每块
`before_proj[4096,4096]` + `after_proj[4096,4096]` + `attn.{to_q,to_k,to_v,to_out.0}[4096,4096]` +
`attn.{norm_q,norm_k}[128]` + `img_mlp.{gate_up[24576,4096], out[4096,12288]}`；输入
`control_img_in[4096,129]`（128ch 潜变量 + 1ch 条件掩码）。→ a4 自研轻量控制网按这张表建模。

`krea2_dit`（430 键，无模板）probe：`attn.{wq,wo,gate}[6144,6144]`、`attn.{wk,wv}[1536,6144]`
（GQA 48/12，head_dim 128）、`attn.qknorm.{qnorm,knorm}.scale[128]`、`mod.lin[36864]=6x6144`、
`mlp.{gate,up}[16384,6144]` / `down[6144,16384]` → M5b 建模输入。

## 6. 工程口径修正（a1 → a2）

1. **折叠键不能反推具体键**：a1 的 `re.sub(r"\.\d+\.", ".N.", k)` 在相邻下标处共享点会吞号，
   且 `resample.1` 的下标折叠后无法还原 → a2 的形状校验与单测一律**直读 safetensors header**。
   `keymap_image.collapse` 改为逐段替换（`split(".")` 后数字段换 `N`）。
2. a1 §3 的 `conv1/conv2 无模板对应` → 修正为 `quant_conv/post_quant_conv`。
3. a1 §3 的 `to_qkv 三分注入` → 取消（两侧同为融合 `to_qkv`）。
4. 键映射侧新增显式无对应判定 `VAE_EXTRA_TAILS`（上游个别实现给 LayerNorm 加仿射
   `weight/bias`，diffusers 是 gamma-only 图）：本地权重里没有这类键，规则是防御性的，
   装载侧遇到时校验 `weight≈1 / bias≈0` 后丢弃。

## 7. a2 判定与 a3 起点

- a2 的验收（**逐键形状零差异 + 无 missing/unexpected**）对 `q21_dit / q21_dit_bf16 / vae_qwen /
  vae_q21 / te_8b / te_4b` **全部达成**；`cn_union`、`krea2_dit` 无 diffusers 模板，出结构表交自研类。
- 回归：`pytest tests -q` → 37 passed（新增 `tests/test_keymap_image.py` 5 条：DiT 100% 覆盖、
  两套 VAE 100% 覆盖、VAE 规则逐条、TE 改名规则、gate_up 拆分与 `fit_shape`）。
- a3 起点：`src/neolab/load_vae_image.py`（`fit_shape` 走 squeeze，1024x1024 往返 SSIM ≥0.98）
  → `load_dit_image.py`（int8 常驻）→ `load_te_image.py`（前缀改名 + 可缺 lm_head + visual 条件）。
  `gate_up` 行序与 DiT 前向口径由 a3 的 bf16 金标准 + 潜变量 parity 收口。
