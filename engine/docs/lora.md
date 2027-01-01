# LoRA：注入与家族识别

> 从 [`engine_api.md`](engine_api.md) 拆出的二级文档：`engine_api.md` 只留 HTTP / CLI 契约本身。
> 本文是中文主档；英文镜像在同目录 `<name>.en.md`。

## LoRA 注入（通用能力，不是出图模式）

引擎只认 `lora: [{"path": ..., "strength": 1.0}]` 这张表，**请求契约里没有 mode 字段**：
扩图 / 换头 / 换身 = LoRA 集合 + 参考顺序 + 提示词模板 +（可选）备图，全部由调用方用
通用原语组合。源端判据：`face_swap` 与 `body_swap` 的 workflow 与基础多参考编辑逐字节
相同（2232B、节点集合一致），差异只在 `config.json` 的 `loras` 与 `default_prompt`；
`identity_swap` 干脆没有 `loras`（走 PE 扩写，不是 LoRA）。

- **条目**：`path` 必填（绝对路径），`strength` ∈ [-2, 2]（源端 `LoraLoader` 窗口）；
  `strength = 0` = 跳过注入。LoRA 不绑参考图——风格 LoRA + 纯 T2I 是合法组合。
- **键式**：`diffusion_model.*` 前缀下的 `.lora_A/.lora_B`、`.lora_A.default/.lora_B.default`、
  ComfyUI 原生 `.lora_down/.lora_up` 三种都吃；Krea2 侧还吃裸 `.A/.B`（本机
  `krea2DepthControlnet_v10` 那一档）与 kohya 平铺的 `lora_unet_blocks_0_attn_wq` 形。
- **alpha 规则**：存在 `<base>.weight.alpha`（平铺写者是 `<base>.alpha`）时 `scale = alpha / rank`；
  **没有 alpha 键时 `scale = 1.0`**（本机 outpaint / 换头 / 换身三条 LoRA 均无 alpha 键）。
- **LoKr 形（Krea2，LyCORIS 的 Kronecker 分解）**：`<base>.lokr_w1` + `<base>.lokr_w2` 是直接档，
  ΔW = `kron(w1, w2)`，`w1` 行列 × `w2` 行列必须逐条 == 基座权重形状（本机 43 发 11008 对全中）。
  **直接档的 `.alpha` 键不参与 scale** —— 源端 `calculate_weight` 只在 w1/w2 由 `_a/_b` 重建时
  才有 `dim`，直接档 `alpha_eff = 1.0` → `scale = 1.0 × strength`（本机 alpha 常是 1024.0 这类
  大数，按 LoRA 口径折成 alpha/rank 会把注入强度放大一个数量级）。`_a/_b` 分解档才有
  `alpha / rank`，而源端两条路取法自己不一致（bake 的 `dim` 被 w2 分支覆盖 = rank_b，
  前向旁路优先 w1_b = rank_a）：引擎逐路径镜像源端，`scale`（bake）与 `scale_bypass`（旁路）
  两条都算出来并落进 `metrics.lora.entries`，不自创第三条规则。
  `lokr_t2`（Tucker 分解，源端只给 conv 用，Krea2 骨架全 Linear 无 conv 目标）与 `lokr_factor`
  （源端 `LoKrAdapter.load` 根本不读这个键）= `lora_form_unsupported`，不静默吞。
- **注入路径两条（按基座权重类型逐条分）**：量化权重（int8 convrot / fp8 / nvfp4 的
  `QuantizedTensor`）走**前向旁路** —— 基座 GEMM 逐位不变，低秩支路在激活侧以 bf16 相加
  （源端 `sd.py:145 load_bypass_lora_for_models` 就是给量化权重用的那条路）；普通权重
  （bf16 反量化档）走 **bake**（`W += (scale · B@A)`，ΔW 在 fp32 里算）。bake 不是永久的：
  被改的旧权重逐条进 `release_loras` 的还原表，采样后逐位还原（会话缓存复用下下一发
  `lora=[]` 不许继承上一发；缓存键含 LoRA 指纹，见下条生命周期）。永久 bake 只有
  `parts/h3/lora.py:bake_lora`，留给离线脚本用（`scripts/spike/m2_m4_heartbeat.py`），不在引擎路径里。
- **融合层**：`img_mlp.gate_up` 的 LoRA B 拆成 `gate_layer` / `proj` 两条注入条目，共用同一条 A
  （2.1 独有；Krea2 的 `mlp.gate/up/down` 三条独立，没有拆二）。
- **Krea2 键表**（`parts/krea2/lora.py`，本机 LoRA 目录全量 header 实测：177 发签名命中 = 133 发全映射
  + 43 发 LoKr + 1 发非 LoRA，形状零不符）：写者三种都归一到骨架键 ——
  native `diffusion_model.*`、diffusers repack `transformer.*`、kohya 平铺 `lora_unet_blocks_0_attn_wq`，
  外加裸 `.A/.B`。repack 的 `time_embed.linear_N` / `txt_in.linear_N` 是 **1-based**（`linear_1`→`tmlp.0`、
  `linear_2`→`tmlp.2`；`txt_in.linear_1`→`txtmlp.1`、`linear_2`→`txtmlp.3`），按 0-based 折会整片错位。
  `txtfusion.0/.1/.2` 是双键权重（`txt_norm`+`txt` / `img_norm`+`context` / `out`+`out_bias`），
  只训一半的 LoRA 只注入它自己的那半。LoKr 的基键（`<base>.lokr_w1` 的 `<base>`）走同一条归一，
  同一张键表（越表尾巴同样 `lora_target_unsupported`）。
- **生命周期（P2/P3 硬口径）**：注入只准发生在家族的 `apply_loras`（采样前），卸钩只准发生在
  `release_loras`（采样后 `finally`）——**装载期不注入**：装载期注入会随会话缓存跨请求残留，
  下一发 `lora=[]` 静默继承上一发的 LoRA。成对钩子由阶段机 `StageRunner.sampling` 强制（出图/
  出片同一条路径，媒体侧不直接调钩子；家族缺钩 = `capability_unsupported`，核心不猜"没钩子当
  无 LoRA 跑"）。会话缓存键含 LoRA 指纹，带 LoRA 的会话不与无 LoRA 的会话共用；卸钩是逐位还原
  （前向旁路与整权重覆盖都进还原表）。
- **`metrics.lora`** = `{targets, baked, bypass, unmapped, forms, entries}`：`targets` = 注入到的基座权重数，
  `baked` / `bypass` = 两条注入路径的条数（量化权重走前向旁路，bf16 基座走 bake），`unmapped` =
  映射不到基座权重的 LoRA 键，`forms` = 形态分布（`lora` / `lokr`），`entries` = 逐条注入明细
  （param/source/rank/scale/fused/form/mode）。
  无 LoRA 时为全零空表（由阶段机的 `lora_stats_empty()` 给出，媒体侧不自己造空表）。
  MOSS 侧的 `forms` 是**写者档名**（`diffusers` / `kohya` —— MOSS 骨架没有 LoKr 目标），并额外给
  `segmented`（走行切片落进融合权重的条目数）与 `sources`（这一发的 LoRA 文件名清单）两条明细。
- **备图不在引擎契约里**：扩图的 pad/scale 是调用方工具（`core/image_prep.py` 的
  `pad_for_outpaint` / `scale_to_total_pixels` / `outpaint_canvas`），产出当第 1 张参考图传进 `refs`。

## LoRA 家族识别（`registry.lora_family`）

LoRA 文件没有基模键（键 = `<基模权重键> + LoRA 尾巴`），所以它不能走 `family_of` 的根键签名。
引擎给家族加了一个契约位 `FamilySpec.lora_detect(keys) -> bool`（`src/neolab/families/base.py`），
实现住在各族零件里（`parts/q21/lora.py`、`parts/h3/lora.py`、`parts/krea2/lora.py`、
`parts/moss/lora.py`、`parts/z_image/lora.py`）：

- **判据 = header 的键**：只读 safetensors header，不载权重、不要 GPU。尾巴先归一
  （剥 `model.diffusion_model.` / `diffusion_model.` / `transformer.` 前缀、剥 LoRA 尾巴、
  数字段折成 N、去掉 kohya 顺带训进同一文件的文本塔侧键），再按**末段精确匹配**判族
  （子串匹配会撞：`img_mlp.gate_up` 含子串 `mlp.gate`）。
- **正/负双判**：正 = 命中本族独有的权重命名（2.1 的 `img_mlp.gate_up`/`gate_layer`+`proj`、
  H3 的 `attn.qkv_proj`+`mlp.fc1/fc2`、Krea2 的 `attn.wq`/`attn.gate`/`mlp.gate`/`attn.to_gate`/
  `txtfusion`/`text_fusion`、MOSS 的 `layers.N.proj.{q,k,v,o,qkv,ffn_up_gate,ffn_down}` —— 点号形
  与 kohya 平铺形 `lora_unet_layers_N_proj_q` 两条都吃）；负 = 没有任何尾巴命中别族键（双流
  `attn.add_*`/`to_add_out`、Z-Image 的 `attention.qkv`/`feed_forward.*`、WAN 的
  `self_attn`/`cross_attn`/`ffn`、Flux 的 `img_attn.qkv`…）。两支同判才让各族互斥 ——
  Z-Image 与 MOSS 同为 `layers.N` 前缀、FFN 命名还相撞，只靠 `layers.` 判族会把 Z-Image 判进 MOSS。
- **出口三条**：`lora_family(path)` -> 家族 id；零命中 -> `lora_family_unsupported`；
  多命中 -> `lora_family_ambiguous`。核心侧只遍历声明了 `lora_detect` 的家族，零命中与多命中
  都显式失败，不猜、不取第一个。结果缓存在 `reports/engine_model_families.json`（与基模同表）。
- **识别 ≠ 注入（位开的唯一判据 = 双钩齐）**：签名先落地、注入刀后落地是既定顺序 ——
  `capabilities.lora` 关着的家族照样声明签名（识别用来在 LoRA 选择器里筛掉它，注入仍由能力位门
  显式拒绝 `capability_unsupported`）。Krea2 走过这条顺序，MOSS 的 LoRA 注入刀也走完了
  （`lora_detect` 先落 → 段序取证 → `apply_moss_loras`/`release_moss_loras` 落地 → 位随刀开）。
  走完这条顺序的最新样本 = **Z-Image（M-Z2）**：`lora_detect` 已落地（本机
  `F:/models/loras/zimage` 139 发实测 136 发判是、3 发判否且判族不落 `z_image`；判是的发
  `width_mismatch` 合计 0），注入刀也已落地（`apply_zimage_loras` / `release_zimage_loras`，
  拆开形 `attention.to_q/to_k/to_v` 按段序折进融合键 `attention.qkv` 的行切三段，bake + 旁路两路
  同 MOSS 第三刀口径）→ `capabilities.lora=True` + 双钩齐。
  钉死这条顺序的回归 = `tests/test_registry_lora_family.py::test_lora_capability_bit_tracks_injection_hooks`。
- **文件名与目录名是 hint，不是事实**：本机实测有发文件名叫 `...2.1...` 而键形是双流形，
  也有发躺在 `QwenImage2511` 目录里而键形是 2.1 形 —— 判族只认 header 的键。
- **`/engine/models` 的 LoRA 条目**：`role="lora"` 的条目 `engine_family` 现在是家族 id
  （`qwen21` / `minimax_h3` / `krea2` / `moss` / `z_image`）或 `unsupported(lora_family_unsupported)`，
  不再是 `n/a`；其余角色的口径不变（`engine_family` = 家族 id 或 `unsupported(code)`）。
  例外一条：LoRA 签名零命中而 `adapter_detect` 签名命中的发（pi-H3 原生名蒸馏 adapter）
  改标成 `role="adapter"`（见「蒸馏 adapter」一节），不再挂 `unsupported(...)`。
  **家族缓存是 CWD 相对的**（`reports/engine_model_families.json` 相对当前工作目录）：
  新家族签名落地后，各入口根（引擎根 / `studio` 根 / `studio/app`）的旧缓存里的
  `unsupported(...)` 条目要显式刷新，否则面板照旧报「认不出」。
- **这一发就是"这颗 LoRA 属于哪家"的唯一权威**：Studio 的编辑页把扩图 / 换头 / 换身钉在
  它那颗 LoRA 的这一发上（`/studio/caps` 的 LoRA 行带 `family`）。按能力位挑第一家会钉错 ——
  本机 krea2 的 `capabilities.lora` 真（`edit_multi_ref` 2026-12-25 关：Turbo 少步档不吃参考
  token，带参考满屏噪点；参考面走 qwen21），而那三发文件签出来是 `qwen21`，
  钉到 krea2 就是内核一句显式 `lora_family_*`。
- **成本**：签名只读 header，本机 750 发 LoRA 全量判族 2.4 s（`list_models` 扫盘时顺带做完）。
