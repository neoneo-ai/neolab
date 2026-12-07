# M4 结论（生态件三件套，已完成）

目标：运镜 LoRA bake、latent upscaler、taeh3 各接一件且改变输出。三件全部在引擎进程内装配，
零 comfy import；对照物是 ComfyUI 侧的生产节点/插件口径（`tools/reference` 里的一次性参照脚本）。

## 1. LoRA bake（合入基座权重）

`src/neolab/lora_h3.py` 的 `bake_lora()`：把 `lora_A/lora_B` 合入基座权重，推理时不再有低秩分支。
规则与运行时分支完全同源，因此两者结果等价：

- `eff = scale * alpha / rank`（缺 alpha 用 scale），与 `apply_lora` 同一算法；
- `qkv_proj`：B 行按 q|k|v 三段、A 为 3r 时判块对角逐段配对；qkv 的 rank 取**整块 A 的行数**
  （不是 `A.rows//3`），这样 qkv 的 alpha/rank 与运行时分支一致；
- `mlp.fc1`：B 行与基座同样做 SwiGLU 半区交换（`ff.net.0.proj` 半区顺序与 DiT 相反）；
- 基座是 int8 时先反量化到 bf16 再合并：`W += BA.to(bf16)`，量化模板被丢弃，
  合并后基座权重离开 int8 量化域（int8-GEMM 路径不可用，回到 bf16 流式）。
- 整权重覆盖有形状校验（ali 的 PDD 头 `[32,32,5376]` 语义不同，安全跳过）。

CLI：`--bake-lora <path>`（与 `--lora` 互斥，可重复）。实测两把 LoRA：

| LoRA                        | 基座      | 合并 | 整权重覆盖 | 未映射 |
| --------------------------- | --------- | ---- | ---------- | ------ |
| `VBVR_H3_attn_only.safetensors` | bf16 冷加载 | **208** | **0** | **0** |
| `pika_h3_flex_ref2va_v1_bf16`  | int8-GEMM   | **208** | **0** | **0** |

（attn-only 配方：52 块 × q/k/v/out_proj = 208 条基座权重，无 fc1 条目。）

单测（`tests/test_lora_h3.py`，13 例全过）关键三条：
- 分支 vs bake 的前向逐元素相等（bf16 舍入下 `atol=2e-2, rtol=1e-2`）；
- qkv/out_proj/fc1 合入值与 bf16 的 `A@B` 精确相等（fc1 用交换后的半区）；
- 真实 VBVR LoRA 的键覆盖与 qkv 拆分。

出片验证：`--steps 8 --int8 --bake-lora pika_h3_flex_ref2va_v1_bf16` 出片干净
（`reports/h3/m4_bake_pika.mp4`，202s / 峰值 7.0 GiB），与 `--lora` 分支跑法同画质。

## 2. Latent upscaler

`src/neolab/load_upscaler.py`：`minimax_h3_latent_upscaler_3d_conv_v1_fp16` 的 357 个键与模块名 1:1，
不需要 keymap；装配时双向校验（文件缺槽、多余键都报错）。结构：`conv_in` 24→512，`embed` 是
scale-1 的标量嵌入，in/out 各 18 块（12 残差 + 6 时间块，时间块是 depthwise `(5,1,1)` + 1×1×1），
in 段后 trilinear 到目标 latent 尺寸（时间维不变），`mean + out*std` 回到 VAE 归一化空间。

单测（`tests/test_m4_upscaler.py`，5 例）：键覆盖、块排布、形状/有限性、归一化包装精确、
2x 与 3x 给出不同结果（scale 嵌入真的进网络）。

对照（参照侧 = ComfyUI `MinimaxH3LatentUpcscaler3D`，base_precision 16，输入是 8 步 pika 的收敛 latent）：

| 项目     | 结果                                                        |
| -------- | ----------------------------------------------------------- |
| 引擎产物 | (1,24,7,16,30) → (1,24,7,32,60)，**0.07s**                  |
| 逐元素   | cosine **1.000001**，mean\|diff\| 0.0011，max\|diff\| 0.0236 |
| 显存     | 权重 1.4 GiB（fp16），对照跑峰值 3.0 GiB                     |

CLI：`--upscale 2` 把 480×256 出片变 960×512。8 步 pika 配方（`--steps 8 --int8 --lora pika`）
的 2x 出片干净（`reports/h3/m4_up2x_8.mp4`，71s / 峰值 8.3 GiB）。

## 3. taeh3 预览解码

`src/neolab/load_tae.py`：24 模块扁平索引图（键是裸索引，缺号是无形参模块：0=Clamp、2=ReLU、
6/11/16/20=2x 上采样），权重 9.8MB，构建口径与插件 `h3_preview.py` 的 `_build_decoder` 同源。
逐帧 2D 解码，latent 24 通道 → 3 通道 [0,1]，空间 16 倍。

**taeh3 吃的是归一化 latent**（插件 `decode_frame` 把 latent 直接喂进模型，不做去归一化）。
首层是 `Clamp(±3)`（`tanh(x/3)*3`）：去归一化后的原始 latent 顶到钳位的比例是归一化 latent 的
14 倍（14.8% vs 1.0%），解码前做 `z*std+mean` 的预览是泛黄的条纹。`decode_video` 因此直接收
归一化 latent，单测 `test_normalized_latent_is_the_tae_input` 钉住这条比例。

单测（`tests/test_m4_tae.py`，6 例）：键覆盖、扁平图结构、16x 输出落在 [0,1]、钳位敏感比、
整批与逐帧等价（插件是逐帧解的）、upscaler→tae 链路。

对照（参照侧 = 插件口径逐帧解同一个 8 步 pika latent，`tools/reference/ref_tae.py`）：

| 项目     | 结果                                                                        |
| -------- | --------------------------------------------------------------------------- |
| 引擎产物 | (1,24,7,16,30) → (1,3,7,256,480)，**0.009s**（0.001s/帧）                   |
| 逐元素   | cosine **0.999937**，mean\|diff\| 0.0004，max\|diff\| 0.0095，SSIM **0.9999** |
| 预览档   | TAE 预览 vs 整体 VAE 解码逐帧 SSIM **0.332**（`scripts/m4_preview_check.py`）  |

预览是粗档：画面内容/动作对齐，细节与色彩明显弱于整体解码（`reports/h3/m4_tae_8.mp4` 第 4 帧与
`reports/h3/probe_vae_conv.jpg` 同场景）。CLI：`--tae` 跳过视频 VAE，8 步 pika 配方 50s / 峰值 3.5 GiB
（同配方整体解码 71s / 8.3 GiB）。`--upscale` 与 `--tae` 可叠加：upscaler 先跑，TAE 解 2x latent，
`--tae --upscale 2` 出 960×512 预览（`reports/h3/m4_tae_up2x.mp4`，65s / 峰值 3.5 GiB）。

## 4. 验收与运行记录

- 三件均"接一件且改变输出"：bake 改基座权重、upscaler 改输出尺寸（2x）、tae 改解码路径。
- `python -m pytest -q`：**32 passed / 63s**；`python tests/test_no_comfy_import.py`：no-comfy 检查通过。
- `scripts/m4_parity.py` 产出上面两节的对照数字（参照产物 `reports/ref_up2x.pt`、`reports/ref_tae.pt`，
  latent 输入 `reports/m4_rows.pt`：8 步 pika 的 `video_rows`）。
- `scripts/m4_preview_check.py` 产出"预览档"那行的逐帧 SSIM。
- 集成跑（17 帧 480×256，8 步 + pika + int8-GEMM）：`--tae` 50s / 3.5 GiB；`--upscale 2` 71s / 8.3 GiB；
  `--tae --upscale 2`（960×512 预览）65s / 3.5 GiB；`--bake-lora pika` 202s / 7.0 GiB。
- 未做（记作 **M4a**：upscaler 2x 的解码尾巴，不独立成里程碑，验证完再补报告（计划件，未落地））：
  upscaler 2x 与 ComfyUI 整条 2x 出片链（VAE Decode 分块）的逐帧对照——本项目的 2x 解码是整批解
  （`render_h3.py` 的 `vae.decode()` 一次收整 latent），960×512 的 7 帧整批解码在 24G 卡上会 OOM，
  生产侧靠 VAE 分块。
  - 起点（已探明，M4a 不必从零写分块）：diffusers 0.42.1 的 `AutoencoderKLMiniMaxH3` 自带空间 tiling
    （`use_tiling` 默认开、tile 256 / overlap 64、`enable_tiling()` 四参数、`_split_tiles()` 带 blend），
    发布的参考帧就是 blended-tile 产物；因果是 padding 式（`MiniMaxH3VideoCausalConv3d` 的
    `temporal_padding=2` + `F.pad`，**无 feat_cache**），时间维分块只要每块带 2 帧左上下文取尾段。
    零 comfy import 的约束不变。
  - 判据口径（两条坑）：主判据写「分块 vs 分块」——生产侧 `VAEDecodeTiled` 的 tile 网格与 diffusers 不同，
    本文那档 SSIM 0.9999 是整批对整批，不能直接拿来要求分块；时间维取段按该模块的派生几何
    （`clip_length=17`、`token_drop=3`、`frame_pre_padding`）补左 padding，边界算错就是运动闪动。
  - 要出的数：`--upscale 2` 分块解码的峰值 GiB 与耗时、分块 vs 整批逐帧 cosine/SSIM、
    引擎分块 vs `VAEDecodeTiled` 同网格逐帧 SSIM、tile/overlap 扫表（256/192/128 × 64/32）。

