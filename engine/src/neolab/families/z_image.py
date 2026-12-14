"""Z-Image（Lumina-NextDiT）家族插件（M-Z1）：DiT-only。

契约口径 = `families/base.py` 的 `FamilySpec` 面（与 MOSS 同一条形状）：
`roles / latent / sampling / capabilities` 声明 + `detect / cfg_from_header / load_assets /
condition / prepare_latent / predict / decode / lora_detect` 回调。**M-Z1 只接 DiT**：
TE（Qwen3-4B 双向塔 + 模板）与 AE（Flux.1 系 16 通道）不在本里程碑，
`condition` / `decode` 与 `te/vae` 角色的装载一律显式 `component_not_ready`（显式失败，
绝不静默降级）。

架构事实（本机 `z_image_turbo_*` 的 header 逐键量出，`parts/z_image/keymap.py` 钉死）：
  dim 3840 / heads 30 / kv_heads 30 / head_dim 128 / FFN 10240（8/3 取整 256）
  layers 30 + noise_refiners 2 + context_refiners 2 / cap_feat_dim 2560
  in_channels 16 / out_channels 16 / patch 2 -> `embed_in` 64
  pad_tokens_multiple 32（`x_pad_token` / `cap_pad_token` 在根）/ time_scale 1000
  axes_dims [16,56,56] = 128 = head_dim / rope_theta 256 / norm_eps 1e-5
潜变量格 = AE 格（Flux.1 AE：16 通道 / 8 倍下采样），patchify 在模型内做
（`parts/z_image/dit.py:ZImageDiT.forward`，与参照 `model.py:825-874` 同一条）。

Turbo 口径（真件取证，写死在 spec 里）：
  - `supported_models.py`：Z-Image 默认 `shift=3.0`（与 MODSO 系的 1.15 不同一条）。
  - 官方 turbo 配方：9 步、CFG=1.0（`comfy.json` 真件同档）→ `cfg_min=cfg_max=1.0`：
    `cfg>1` 在 `schema.validate` 直接 `cfg_out_of_range`，`negative` 走 `negative_cfg=False`。
  - 调度器只声明 `simple`：sigma 表 = `engine/sampler.simple_sigmas(steps, shift)`（本仓
    既有的流式 shift 扭曲均匀表，MOSS 同源）。Z-Image 参照的
    `LuminaFlowRMSResSamplingLayer`（`base.py:526`）在 sigma 前**先按 token 距离加权**
    （`g = (x - x0) / max(1-σ, 1e-6)`），`noise += g·(σ_next-σ)` 再 `x = x - noise`
    与 `x = x - (σ_next-σ)·v` 代数恒等 —— 距离权重对 Euler **净零**，权重逐位不变；
    但参照的 `LinearInterpolation` sigma 表口径**未在本仓逐位复现**（本机实测
    `simple_sigmas(9, 3.0) = [1.000, 0.960, 0.913, 0.857, 0.790, 0.706, 0.601, 0.463,
    0.275, 0.000]`），采样链逐位 parity 记入阻塞清单，不吹。
    `er_sde` 不在本里程碑验收 → 家族只声明 euler。

量化口径（`load_z_image_dit` 的三档请求，逐件真验真，`scripts/spike/zimage_dit_load.py`）：
  int8 = int8 码直挂量化域（convrot / tensorwise / per-channel，170 张量化件 + 283 件原样）；
  fp8  = fp8 码直挂（含无 scale 附属键的 E4M3 直存件）；
  bf16 = 连量化码一起反量化成 bf16 前向。
`nvfp4` 显式不在 `quant_formats`（`load_z_image_dit` 的 `keep_nvfp4=False` 是同一条口径：
Z-Image 侧没有 nvfp4/mxfp4 真件取证件 → 无证据不承诺，请求侧 `quant_unsupported`）。

LoRA：`lora_detect` = header-only 家族可见性（`parts/z_image/lora.py` 的键名式签名）；
`apply_loras` / `release_loras` = 注入刀（M-Z2）：拆开形 `attention.to_q/to_k/to_v` 按源端段序
行切进融合 `attention.qkv` 的 0/1/2 段（`comfy/utils.py:z_image_to_diffusers` 的
`(0, i*hidden, hidden)`），整块形（`attention.qkv` / `attention.out` / `feed_forward.w1/w2/w3` /
`adaLN_modulation.0` / `x_embedder` / `cap_embedder.1` / `t_embedder.mlp.0/2` /
`final_layer.linear` / `final_layer.adaLN_modulation.1`）直落；量化基座走前向旁路、
bf16 基座 bake + 卸钩还原（`capabilities.lora=True`）。
`describe_ready()` 把探测（`lora_detect`）与注入（`lora_apply`）分开报。
"""
from __future__ import annotations

import torch

from neolab.families.base import (
    Capabilities,
    EngineError,
    FamilySpec,
    LatentSpec,
    RoleSpec,
    SamplingSpec,
    register,
)
from neolab.core.sampler import simple_sigmas
from neolab.parts.z_image import dit as zimage_dit
from neolab.parts.z_image import keymap as zimage_keymap
from neolab.parts.z_image import lora as zimage_lora
from neolab.parts.z_image import te as zimage_te
from neolab.parts.z_image import vae as zimage_vae
from neolab.quant.streaming import place_streaming

status = "preview"
STATUS_NOTE = ("M-Z2：DiT 三档装载 + 主路前向 + 9 步 Euler 逐位定档；TE（Qwen3-4B，模板 + "
               "hidden_states[-2] 单抽头，编完卸塔）与 AE（Flux.1 16 通道，后验均值 + "
               "scale/shift 常数）已接线 -> 出图路径可用；LoRA 注入刀已接（拆开形 q/k/v "
               "行切进融合 qkv、量化基座前向旁路、bf16 基座 bake + 卸钩还原）")
NOT_READY_STAGE = "refiner_faces"
NOT_READY_BLOCKERS = ("sampling_chain_reference_parity",
                      "te_reference_parity_unproven",
                      "img2img_refiner_hires_inpaint", "video_audio_tae")

# ---------------------------------------------------------------- 契约常量

# 角色目录走 `registry.ROLE_DIRS`（家族不声明目录）；默认权重 = 各角色目录下的相对文件名
DIT_DEFAULT = "zimage/z_image_turbo_bf16.safetensors"
TE_DEFAULT = "qwen_3_4b.safetensors"          # text_encoders/（本机 plain bf16 发，4B 出厂档）
VAE_DEFAULT = "ae.safetensors"                # vae/（Flux.1 官方 AE，modelspec.architecture=Flux.1-AE）

LATENT_CHANNELS = zimage_keymap.ZIMAGE_LATENT_CHANNELS   # 16（Flux.1 AE）
SPATIAL_DOWN = zimage_keymap.ZIMAGE_SPATIAL_DOWN         # 8
PATCH = zimage_keymap.ZIMAGE_PATCH                       # 2
PACKED_CHANNELS = LATENT_CHANNELS * PATCH * PATCH        # 64 = x_embedder 入口宽
COND_WIDTH = zimage_keymap.ZIMAGE_CAP_FEAT_DIM           # 2560 = cap_feat_dim
PAD_MULTIPLE = zimage_keymap.ZIMAGE_PAD_MULTIPLE         # 32
TIME_SCALE = zimage_keymap.ZIMAGE_TIME_SCALE             # 1000.0
DEFAULT_STEPS = zimage_keymap.ZIMAGE_STEPS_DEFAULT       # 9（turbo 配方）
SHIFT = zimage_keymap.ZIMAGE_SHIFT                       # 3.0（supported_models 口径）
CFG_MIN = CFG_MAX = zimage_keymap.ZIMAGE_CFG_DEFAULT     # 1.0：Turbo 出厂无 CFG 分支
LATENT_ALIGN = zimage_keymap.ZIMAGE_LATENT_ALIGN         # 16（AE /8 x patch 2）

# 装载请求档（schema 侧的 quant 词表 = `load_z_image_dit` 的三档）
QUANT_STAGES = ("int8", "fp8", "bf16")


def _not_ready(what: str):
    """未接面统一显式失败：报当前阶段 + 阻塞清单，绝不静默降级。"""
    raise EngineError("component_not_ready",
                      f"Z-Image 未接面：{what}",
                      details={"family": "z_image", "stage": NOT_READY_STAGE,
                               "blockers": list(NOT_READY_BLOCKERS),
                               "status_note": STATUS_NOTE})


# ---------------------------------------------------------------- 装载 / 条件 / 解码

def load_assets(paths, device="cuda", dtype=torch.bfloat16, options=None, roles=None):
    """分阶段装载（显存账）：三角色（dit / te / vae）全通。

    角色集口径（`condition_roles=("te",)` / `sampling_roles=("dit",)` /
    `decode_roles=("vae",)`）：
      · `dit` = `parts/z_image/dit.load_z_image_dit`（meta 骨架 + 逐张量落地，装载瞬态 =
        单张量；int8/fp8 码直挂量化域，不做整文件反量化）；
      · `te` = `parts/z_image/te.load_qwen3_te`（Qwen3-4B 文本塔：header 反解逐键对账 +
        int8 码直挂 + `.input_scale` 计划内丢弃记账）+ tokenizer（Comfy 随包带的那一份）；
      · `vae` = `parts/z_image/vae.load_flux1_ae`（Flux.1 AE：244 键 strict 双向对账）。
    `stats[role]` 带 `resident_bytes` / `file_bytes` / `quantized` / `plain`
    （`session.get_assets` 的常驻预算口径吃它）。
    """
    roles = tuple(roles) if roles else ("te", "vae", "dit")
    options = options or {}
    quant = str(options.get("quant", "int8"))
    assets, stats = {}, {}
    if "dit" in roles:
        if "dit" not in paths:
            raise EngineError("model_required", "Z-Image 出图缺 dit 权重路径")
        if quant not in QUANT_STAGES:
            raise EngineError("quant_unsupported",
                              f"Z-Image 已验收 quant {list(QUANT_STAGES)}，收到 {quant!r}"
                              "（nvfp4 / int4 / mxfp4 / fp16 在 Z-Image 侧无取证件 -> 显式拒绝）",
                              details={"quant": quant, "supported": list(QUANT_STAGES)})
        # 流式档（核心按显存自动降档）：30 联合块留宿主内存逐块上卡/归还；refiner 块
        # （noise/context 各 2）与入口/时间路/出口/位置路常驻上卡——refiner 归属
        # （流式 or 常驻）待峰值实测后定，先按常驻（体量小、每发只跑一遍）。
        if options.get("dit_streaming"):
            model, arch, dit_stats = zimage_dit.load_z_image_dit(str(paths["dit"]),
                                                                  device="cpu", dtype=dtype,
                                                                  quant=quant)
            place_streaming(model, device, ("layers",))
        else:
            model, arch, dit_stats = zimage_dit.load_z_image_dit(str(paths["dit"]),
                                                                  device=device, dtype=dtype,
                                                                  quant=quant)
        assets["dit"] = model
        assets["arch"] = arch
        stats["dit"] = dit_stats
    if "te" in roles:
        if "te" not in paths:
            raise EngineError("model_required", "Z-Image 装载要 te 权重路径（Qwen3-4B 条件塔）")
        # 请求档 = 计算档（与 DiT 同一条口径）：int8 码直挂；bf16 档连码一起展开
        te_quant = "bf16" if quant == "bf16" else "int8"
        if options.get("te_streaming"):
            te_model, te_cfg, te_stats = zimage_te.load_qwen3_te(
                str(paths["te"]), device="cpu", dtype=dtype, quant=te_quant)
            zimage_te.attach_zimage_te_streaming(te_model, device=device)
        else:
            te_model, te_cfg, te_stats = zimage_te.load_qwen3_te(
                str(paths["te"]), device=device, dtype=dtype, quant=te_quant)
        assets["te"] = te_model
        assets["te_cfg"] = te_cfg
        assets["tokenizer"] = zimage_te.zimage_tokenizer()
        stats["te"] = te_stats
    if "vae" in roles:
        if "vae" not in paths:
            raise EngineError("model_required", "Z-Image 装载要 vae 权重路径（Flux.1 AE）")
        ae, ae_stats = zimage_vae.load_flux1_ae(str(paths["vae"]), device=device, dtype=dtype)
        assets["vae"] = ae
        stats["vae"] = ae_stats
    assets["stats"] = stats
    return assets


def condition(assets, req, device, dtype, force=False):
    """文本条件：Qwen3-4B 模板编码 -> `(1, S, 2560)` 单抽头 hidden（末层丢掉、不吃 final norm）。

    口径三条在 `parts/z_image/te.py` 逐条取证：模板逐字、`hidden_states[-2]`、批侧 pad 位
    mask=False。出数宽必须等于 DiT 的 `cap_feat_dim`（2560），对不上显式 `cond_width_mismatch`。
    Turbo 口径 CFG=1.0（`cfg_min=cfg_max=1.0` 在 schema 侧挡掉）-> 只编正向一条腿，
    `neg_context` 恒 None。

    卸塔/驻留**不在家族里做**（M21）：家族把 `te`/`tokenizer` 留在 assets 上，由阶段机按
    `te_residency` 安置（"off" 卸 / "cpu" 落 CPU 常驻 / "vram" 留卡上）。既往家族自己
    `te_release` + 置 None 的写法等于把政策写进家族，连发复用无从谈起。
    """
    te = assets.get("te")
    if te is None:
        raise EngineError("model_required",
                          "Z-Image condition 需要 assets['te']（Qwen3-4B 条件塔，"
                          "load_assets 的 te 角色）")
    if assets.get("tokenizer") is None:
        raise EngineError("model_required", "Z-Image condition 需要 assets['tokenizer']")
    ctx, mask, pad_id = zimage_te.encode_zimage_cond(te, assets["tokenizer"], [str(req.prompt)],
                                                     device=device, dtype=dtype)
    if int(ctx.shape[-1]) != COND_WIDTH:
        raise EngineError("cond_width_mismatch",
                          f"条件宽 {int(ctx.shape[-1])} != 骨架 cap_feat_dim {COND_WIDTH}"
                          "（TE 出口对不上骨架）",
                          details={"got": int(ctx.shape[-1]), "want": COND_WIDTH})
    return {"context": ctx[:1], "neg_context": None, "text_mask": mask[:1], "pad_id": pad_id,
            "seq_len": int(ctx.shape[1]),
            "seq_lens": [int(mask[i].sum()) for i in range(mask.shape[0])]}



def condition_cache_key(req, paths, options):
    """条件缓存键（z_image）：TE 件 + TE 量化档 + prompt 全定条件产出。

    Turbo 口径 CFG=1.0 单腿编码（`neg_context` 恒 None）、refs 面未接（`ref_condition_roles=()`，
    请求带 refs = 显式不缓存、不猜键的覆盖面）：条件张量只由这三样决定。attn/steps/seed/
    分辨率不进条件张量，不进键；dtype/device 是会话常量（会话换档即整卸清缓存，见
    `session.cache_key`）。`te_quant` 推导与 `load_assets` 同源：bf16 档 = bf16，其余 = int8。
    """
    if getattr(req, "refs", None):
        return None
    quant = str((options or {}).get("quant", "int8"))   # 与 `load_assets` 同一推导（缺省 int8）
    te_quant = "bf16" if quant == "bf16" else "int8"
    return f"te={(paths or {}).get('te')}|te_quant={te_quant}|prompt={req.prompt}"


def prepare_latent(assets, req, cond, device, dtype):
    """初始潜变量：AE 格 randn（16 通道，H/8 x W/8）。

    尺寸走 `ZIMAGE.latent.grid()`（家族对齐位 16 -> 128 的整数倍像素），
    在 `schema.validate` 的 `grid()` 步已核；patchify 在模型内做，家族层不碰。
    """
    lh, lw = ZIMAGE.latent.grid(int(req.height), int(req.width))
    seed = int(req.seed if req.seed is not None else 0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x0 = torch.randn(1, LATENT_CHANNELS, lh, lw, generator=gen)
    return x0.to(device=device, dtype=dtype)


def predict(assets, x, sigma, cond, req, device, dtype):
    """单步去噪：`v = model(x, sigma, context)`（AE 格直接进出，patchify 在模型内）。

    出口口径 = 参照 `-img`（`model.py:640-642` 的 `unpatchify` 取图像段后取负），
    即 v = x1 - x0，与 `sampler.simple_step` 的 `x - (σ_next-σ)·v` 相减方向配套。
    CFG 双支在 Turbo 口径下不存在（`cfg_max=1.0` 已在 schema 侧挡掉）。
    """
    model = assets.get("dit")
    if model is None:
        raise EngineError("model_required", "Z-Image predict 缺 dit 句柄")
    context = cond.get("context") if isinstance(cond, dict) else None
    if context is None:
        _not_ready("predict 的 context 输入（cond['context'] (B,S,2560)：TE 未接入，"
                   "直给档由调用方提供）")
    if cond.get("neg_context") is not None:
        _not_ready("CFG 双支前向（Turbo 口径 CFG=1.0，负支未取证）")
    if int(context.shape[-1]) != COND_WIDTH:
        raise EngineError("cond_width_mismatch",
                          f"Z-Image 条件宽 {int(context.shape[-1])} != 骨架 cap_feat_dim "
                          f"{COND_WIDTH}（TE 出口对不上骨架）",
                          details={"got": int(context.shape[-1]), "want": COND_WIDTH})
    timesteps = torch.full((int(x.shape[0]),), float(sigma), device=x.device, dtype=x.dtype)
    out = model(x.to(device=x.device, dtype=dtype), timesteps,
                context.to(device=x.device, dtype=dtype))
    if tuple(out.shape) != tuple(x.shape):
        raise EngineError("latent_shape_mismatch",
                          f"Z-Image 前向出口 {tuple(out.shape)} 与潜变量 {tuple(x.shape)} 不同形",
                          details={"got": tuple(out.shape), "want": tuple(x.shape)})
    return out


def decode(assets, x, req, device, dtype):
    """解码：AE 格潜变量 `(1,16,h,w)` -> Flux.1 AE -> 像素 `[1,3,H,W]`（值域 `[-1,1]`）。

    归一化反解（`z/0.3611 + 0.1159`）在 AE 件里做（`parts/z_image/vae.py`），家族层不碰公式；
    值域不夹取，交给出图侧（与 krea2/q21 同一条出口口径）。
    """
    vae = assets.get("vae")
    if vae is None:
        raise EngineError("model_required",
                          "Z-Image decode 需要 assets['vae']（Flux.1 AE，load_assets 的 vae 角色）")
    return zimage_vae.decode_latent(vae, x.to(device=device))


# ---------------------------------------------------------------- 探测 / 头部 / LoRA

def detect(keys):
    """根键签名认家族（`registry.family_of` 的 `spec.detect` 面）：只认真 Z-Image DiT。

    负标记（MOSS / Lumina2 / QwenImage / 通用 DiT）在
    `parts/z_image/keymap.zimage_is_dit_keys` 钉死：`x_embedder.weight` 在 QwenImage /
    MOSS / FLUX 系里都在，单靠它认家族必串家族。
    """
    return bool(zimage_keymap.zimage_is_dit_keys(keys))


def cfg_from_header(shapes):
    """骨架事实（header 反解）+ 家族侧的采样/潜空间事实。

    `shapes` 是 registry 的 `header_shapes` 产物（裸键 -> 逻辑形状，附属键已去、前缀已剥）：
    直接交给 `zimage_dit_arch`（三道执法：签名 / 宽度锚点 / 层完整性，对不上显式
    `weights_unsupported`，读不到就显式失败，不猜默认值）。
    """
    facts = dict(zimage_dit.zimage_dit_arch(dict(shapes)))
    facts.update({"family": "z_image", "status": status,
                  "latent_channels": LATENT_CHANNELS, "spatial_down": SPATIAL_DOWN,
                  "patch": PATCH, "packed_channels": PACKED_CHANNELS,
                  "embed_in": zimage_keymap.ZIMAGE_EMBED_IN,
                  "cap_feat_dim": COND_WIDTH, "pad_tokens_multiple": PAD_MULTIPLE,
                  "shift": SHIFT, "shift_source": "comfy_supported_models:ZImage.sampling_settings",
                  "sigma_max": zimage_keymap.ZIMAGE_SIGMA_MAX, "sigma_min": 0.0,
                  "sampler": "euler", "scheduler": "simple",
                  "steps_default": DEFAULT_STEPS, "cfg_scale_default": CFG_MIN,
                  "ae_scale_factor": zimage_vae.FLUX1_AE_SCALE_FACTOR,
                  "ae_shift_factor": zimage_vae.FLUX1_AE_SHIFT_FACTOR,
                  "ae_capture": zimage_te.TE_CAPTURE, "te_hidden": zimage_te.TE_HIDDEN,
                  "te_layers": zimage_te.TE_LAYERS, "te_template_source": "comfy z_image.py:15",
                  "not_ready_stage": NOT_READY_STAGE,
                  "not_ready_blockers": list(NOT_READY_BLOCKERS)})
    return facts


def lora_detect(keys):
    """LoRA 家族可见性（`registry.lora_family` 的 header-only 探测）：键名式签名。

    只做判族，不碰权重；注入面在 `apply_loras` / `release_loras`（M-Z2 已落地），
    `describe_ready()` 把两件事分开报（`lora_detect` / `lora_apply`）。
    """
    return bool(zimage_lora.lora_signature(keys))


def te_detect(shapes):
    """TE 家族签名（解析期执法）：纯文本 Qwen3-4B 的 4B 形状档位（无视觉塔）。

    判据在 `parts/z_image/te.py:te_signature`；Qwen3-VL 4B（同形状带视觉塔）与 MOSS Qwen3.5
    （`model.language_model.*` 键轴）都不命中 —— 装错 TE 在装载期就 `component_family_mismatch`。
    """
    return zimage_te.te_signature(dict(shapes))


def vae_detect(shapes):
    """VAE 家族签名：Flux.1 AE 解剖（16 潜通道、无 quant_conv、无 BN、全 4D）。

    判据在 `parts/z_image/vae.py:vae_signature`；q1 谱系（16 潜通道 + quant_conv + 5D）与
    Flux2 AE（quant_conv 64 + 潜空间 BN）都不命中。
    """
    return zimage_vae.vae_signature(dict(shapes))


def vae_kind(shapes):
    """VAE 形状 kind：Flux.1 AE = 图像 AE -> "image"；认不出给空串（不猜）。"""
    return zimage_vae.vae_kind(dict(shapes))


# ---------------------------------------------------------------- LoRA 注入刀（M-Z2）

def apply_loras(assets, req, device, dtype):
    """LoRA 注入：采样前挂到 DiT，采样后由核心调 `release_loras` 还原（`finally` 保证）。

    落点段序 = 源端 `comfy/utils.py:z_image_to_diffusers` 的行切三段（拆开形
    `attention.to_q/to_k/to_v` -> 融合 `attention.qkv` 的第 0/1/2 段，与 DiT 侧
    `JointAttention.split([qd, kd, kd], dim=-1)` 互锁），整块形直落
    （`attention.out` / `feed_forward.w1/w2/w3` / `adaLN_modulation.0` / `x_embedder` /
    `cap_embedder.1` / `t_embedder.mlp.0/2` / `final_layer.linear` /
    `final_layer.adaLN_modulation.1`，含 `noise_refiner.*` / `context_refiner.*` 路径）。
    基座是 int8/fp8 的 QuantizedTensor -> 前向旁路（基座 GEMM 逐位不变，低秩支路在激活侧相加）；
    bf16 档的普通权重 -> bake + 还原。alpha / 强度口径 = 源端 `calculate_weight`
    （零 alpha 键 = scale 1.0，本机 Z-Image LoRA 档常态）。宽度对账在这里逐条执法。
    """
    entries = zimage_lora.load_zimage_loras(req.lora, device=device, dtype=dtype)
    if not entries:
        return {"stats": {"targets": 0, "baked": 0, "bypass": 0, "segmented": 0, "forms": {},
                          "sources": [], "unmapped": [], "entries": []},
                "hooks": [], "restores": []}
    return zimage_lora.apply_zimage_loras(assets["dit"], entries)


def release_loras(assets, state, device, dtype):
    """卸旁路钩子 + 还原 baked 权重（会话复用：下一发请求回到基座权重，逐位还原）。"""
    return zimage_lora.release_zimage_loras(assets["dit"], state)


# 已验面 / 阻塞面（探测与测试取数用；`status` 是模块级字符串，FamilySpec 上没有这一位）
READY_COMPONENTS = ("detect", "cfg_from_header", "lora_detect", "lora_pairing",
                    "lora_width_enforce", "lora_injection",
                    "dit_arch_from_header", "dit_skeleton", "dit_keymap_plan", "dit_load",
                    "dit_forward_t2i", "dit_forward_packed_parity", "predict", "prepare_latent",
                    "te_detect", "vae_detect", "vae_kind", "load_assets:te", "load_assets:vae",
                    "qwen3_te_builder", "qwen3_te_encode", "condition", "decode",
                    "ae_roundtrip_local")
BLOCKED_COMPONENTS = ("flowrms_shift_token_weighting", "sampling_chain_reference_parity",
                      "te_reference_parity", "preprocess_refs", "img2img", "hi_res", "inpaint",
                      "refiner", "video", "audio", "tae")


def describe_ready() -> dict:
    """这一族现在能跑什么、卡在哪（能力位不许吹：探测与注入分开报，装载与注入分开报）。"""
    return {"id": ZIMAGE.id, "status": status, "note": STATUS_NOTE,
            "ready": list(READY_COMPONENTS), "blocked": list(BLOCKED_COMPONENTS),
            "dit_forward": True, "lora_detect": True, "lora_apply": True,
            "lora_release": True, "te": True, "ae": True, "refiner": False,
            "hi_res": False, "img2img": False, "inpaint": False, "video": False,
            "tae": False, "te_loadable": True, "vae_loadable": True,
            "lora_inject_ready": zimage_lora.LORA_INJECT_READY,
            "stage": NOT_READY_STAGE, "blockers": list(NOT_READY_BLOCKERS)}


# ---------------------------------------------------------------- 家族 spec

ROLES = (
    # DiT：真件验收 = int8 码直挂（convrot/tensorwise/per-channel）、fp8 直挂、bf16 反量化。
    # `nvfp4` / `mxfp4` / `int4` 不在 markers：本机 Z-Image 侧没有该类真件，
    # `load_z_image_dit` 的 `keep_nvfp4=False` 是同一条口径（无证据不承诺）。
    RoleSpec("dit", default=DIT_DEFAULT,
             quant_ok=("int8_convrot", "int8_tensorwise", "int8", "fp8_scaled", "fp8",
                       "bf16", "plain")),
    RoleSpec("lora", required=False),
    # TE / AE 是出图路径的必填角色（M-Z2 接线）：默认件 = 本机验真的两发真件
    # （TE 量化 markers 不含 nvfp4：本机 `qwen_3_4b_fp8_mixed` 是 nvfp4 混装，装载位整发拒绝）
    RoleSpec("te", default=TE_DEFAULT,
             quant_ok=("int8_convrot", "int8_tensorwise", "int8", "bf16", "plain")),
    RoleSpec("vae", default=VAE_DEFAULT, quant_ok=("bf16", "fp16", "fp32", "plain")),
)

LATENT = LatentSpec(latent_channels=LATENT_CHANNELS, spatial_down=SPATIAL_DOWN,
                    patch=PATCH, align=LATENT_ALIGN)

# sigma 表 = LinearInterpolation（`sampler.simple_sigmas`，与 Lumina `sigma_of` 逐位同）：
# 参照 `LuminaFlowRMSResSamplingLayer` 的 token 距离加权对 Euler 净零（见模块 docstring）。
SAMPLING = SamplingSpec(shift=SHIFT, kernels=("euler",), schedulers=("simple",),
                        sigmas=lambda steps, tokens, shift: simple_sigmas(steps, shift),
                        cfg_min=CFG_MIN, cfg_max=CFG_MAX, default_steps=DEFAULT_STEPS)

# Turbo 口径的诚实能力位：t2i 真通（出图路径 TE/AE 已接线，M-Z2 验真）；
# `lora=True` = 注入刀已落地（`parts/z_image/lora.py` 的 apply/release，段序 = 源端行切）；
# `negative_cfg=False` = Turbo 出厂只有 CFG=1.0 单支（负支未取证）。
CAPS = Capabilities(t2i=True, negative_cfg=False, img2img=False, lora=True)

ZIMAGE = register(FamilySpec(
    id="z_image", display="Z-Image (Turbo)",
    roles=ROLES, latent=LATENT, sampling=SAMPLING, capabilities=CAPS,
    quant_formats=QUANT_STAGES,
    # 显存账取 M-Z2 出图路径实测（`reports/gpu_window_zimage_t2i_{int8,bf16}.json`，832x1216/9 步，
    # 全程驻留 TE+DiT+AE）：int8 码直挂 peak=13969MiB，bf16 档 peak=19769MiB。
    # 预算取 bf16 档 + 1024x1408（tokens 5632 vs 3952）的放大余量：
    # declare 低于实测峰值 = 门禁放行后真跑 OOM（M-Z1 的 16000 是 DiT-only 口径，已作废）。
    budget_peak_mib=21000,
    detect=detect, cfg_from_header=cfg_from_header,
    load_assets=load_assets, condition=condition, prepare_latent=prepare_latent,
    predict=predict, decode=decode, lora_detect=lora_detect,
    apply_loras=apply_loras, release_loras=release_loras,
    te_detect=te_detect, vae_detect=vae_detect, vae_kind=vae_kind,
    condition_roles=("te",), sampling_roles=("dit",), decode_roles=("vae",),
    # 显存政策（M-Z2）：条件塔编完即卸（bf16 档 7.5 GiB 不占采样期），解码前散 DiT 再装 AE
    te_unload_after_condition=True, unload_dit_before_decode=True,
    # 驻留档（M21 性能对标）：CPU 常驻 —— 连发出图既往每发重读 4.2 GiB（int8 档）/ 7.5 GiB
    # （bf16 档）的 TE，实测占整发墙钟的大头。落 CPU 常驻后下一发只付一次 pinned 上传
    # （`session.promote_roles`，~0.3 s 量级），采样期显存峰值**一位不长**（这就是不选 "vram"
    # 的原因：bf16 档 TE 7.5 GiB 进采样期会把 24G 卡顶穿）。显存不足/量化件落不了 CPU 自动降级
    # 回 "off"（= 旧行为），落档进 metrics 的 `te_residency`。
    te_residency="cpu",
    # 条件缓存（性能对标 2026-12-10）：同 prompt 连发时命中即跳过 TE 升回/编码/落档整段
    # （int8 档实测 ~0.77 s/发：promote 0.29 + 编码 0.05 + 落档 0.43）。键的正确性口径
    # 在 `condition_cache_key`（TE 件 + TE 量化档 + prompt）；命中/未命中落 metrics 的
    # `cond_cache_hit`，产物逐位复现由同 seed 的 PNG sha256 自证（缓存不动数值路径）。
    condition_cache_key=condition_cache_key,
    # 解码前 DiT（M21 批次 3）：既往 `unload_dit_before_decode` 只有"当场卸"一条路 ——
    # 热轮实测每发重读 6.05 s（int8 6.3 GB）/ 8.86-9.44 s（bf16 12.3 GB），占整发墙钟 55% / 43-49%。
    # 现在同一套落档口径也管它，出厂选 **"vram" 起手 + 自动降级链**：
    #   · int8：解码期这 6.3 GB 还付得起 → 留在卡上，**一个字节都不搬**（热轮 dit_load = 0.00 s）；
    #   · bf16：卡上余量不够 11.5 GB（采样峰值已到 19.7 GB）→ `keep_role` 自动退 "cpu"，
    #     解码前落 CPU（解码峰值不变），下一发 pinned 上传升回 0.43 s，仍比磁盘重读快 20 倍。
    # 降级判据用真实空闲显存（`residency_room_mib` / `residency_need_mib` 落 metrics），
    # 所以共享卡（Studio + ComfyUI 在跑）上也安全：付不起就退，退到哪一档都写进 `dit_residency`。
    dit_residency="vram",

    # 参考编码面未接（`preprocess_refs` 在阻塞清单）：参考角色给空元组，核心不猜
    ref_condition_roles=(),
    # 卸载政策的角色名（核心不写角色字面量）
    release_role_after_condition="te", release_role_before_decode="dit"))


__all__ = ["BLOCKED_COMPONENTS", "CAPS", "CFG_MAX", "CFG_MIN", "COND_WIDTH",
           "DEFAULT_STEPS", "DIT_DEFAULT", "LATENT", "LATENT_ALIGN", "LATENT_CHANNELS",
           "NOT_READY_BLOCKERS", "NOT_READY_STAGE", "PACKED_CHANNELS", "PAD_MULTIPLE",
           "PATCH", "QUANT_STAGES", "READY_COMPONENTS", "ROLES", "SAMPLING", "SHIFT",
           "SPATIAL_DOWN", "STATUS_NOTE", "TE_DEFAULT", "TIME_SCALE", "VAE_DEFAULT",
           "ZIMAGE", "apply_loras", "cfg_from_header", "condition", "condition_cache_key",
           "decode", "describe_ready",
           "detect", "load_assets", "lora_detect", "predict", "prepare_latent", "release_loras",
           "status", "te_detect", "vae_detect", "vae_kind"]

