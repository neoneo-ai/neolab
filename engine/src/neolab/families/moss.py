"""MOSS-Image 家族插件（M10 第一刀识别面 + 第二刀装载面与前向）：签名 + cfg 反解 + DiT 装载 + T2I 前向。

家族状态 = **preview**。M10 交付的面是"看得见、判得准、装得下、跑得动主路一层、不静默"：

  · `detect` / `cfg_from_header` —— DiT 签名与骨架事实（42 层 / hidden 3072 / qkv 9216 /
    ffn 8192 / 入口 128 通道 / patch 2），逐键归类零未映射（`parts/moss/keymap.py`）；
  · `lora_detect` —— LoRA 签名（`parts/moss/lora.py`，本机 5 发真 MOSS LoRA 全命中、
    别族零假阳性，含 Z-Image 的同前缀碰撞负标记）；
  · `te_detect` / `vae_detect` / `vae_kind` —— 条件件解剖识别 + 形状档位（`parts/moss/{te,vae}.py`）；
  · `load_assets` 的 **dit 角色** —— `parts/moss/dit.py` 按 header 建骨架（meta 构图）、
    逐键对账、int8 码直挂（第二刀·第一层）；
  · `predict` —— **T2I 主路前向挂钩**（第二刀·第二层）：patchify -> DiT -> unpatchify，
    每一段数学对着本机参照源件逐段对账（`tests/test_moss_dit_forward.py` 的独立转写），
    并把上游 `MOSSImage` 类**真跑起来**逐位比（`scripts/spike/moss_ref_runner.py` 垫片 +
    `tests/test_moss_ref_runner_parity.py`：fused/拆开两档、非方形 latent，max_abs = 0）；
  · TE（Qwen3.5 条件塔）与 VAE（Flux2 AE）角色、`condition` / `prepare_latent` / `decode`
    **已接线**（M10c）：官方模板条件编码 + 末层 hidden 单抽头 + 编完卸塔 + CFG 负向腿双批前向；
  · `apply_loras` / `release_loras` —— **LoRA 注入刀（M10 第三刀）**：拆开形 `proj.q/k/v` 按
    源端段序行切进融合 `proj.qkv`，量化基座走前向旁路、bf16 基座 bake + 还原（`capabilities.lora`
    随此位开）；越表目标（`proj.ffn_up`/`ffn_gate`、块外矩阵）显式失败，不静默降级。

为什么参图条件面必须显式失败（M10 硬口径：写出来的每一行都要能被本机文件验真）：
  · DiT 是联合注意力流形（`layers.N.proj.{qkv,o,ffn_up_gate,ffn_down}` + 全 42 层 adaLN +
    四轴 RoPE + `(img,txt)` 联合序列）—— 骨架/装载/T2I 主路前向已交付、公式逐段对完账，
    上游模型类在训练态纯张量路径下**逐位同**（`max_abs = 0`）；**参图面**
    （`ref_latents` / `ref_kv` / `preprocess_refs`）与文本注意力偏置仍未实现，
    剩下没验的是**采样链**（ComfyUI 的 sigma 表 / 真 shift）与**融合核**
    （`ck.rms_adaln` / `ck.rms_rope_split_half` / 量化 GEMM）—— 记在
    `moss_forward_sampling_chain_parity` 这一条里；
  · TE 是 Qwen3.5（`model.language_model.*` v5 布局 + 线性注意力块 + `lm_head`）：
    builder 已在 `parts/moss/qwen35.py` 落地（transformers 5.24 原生 `Qwen3_5TextModel` 骨架 +
    header 逐位对账 + 量化码直挂），**本引擎不再借用 Qwen3-VL 的经典布局**；剩下的 blocker 是
    `model.visual.*` 视觉塔权重**无消费者** —— 纯文本 T2I 不消费它，参图（`ref_kv` 联合序列）
    条件路未实现；
  · VAE 是 Flux2 AE 解剖（`quant_conv` 64→64 + `post_quant_conv` 32→32 + 潜空间 BatchNorm），
    **builder 与潜空间 BN 运行时已在 `parts/flux2/ae.py` 落地**（真件 251 键 strict 装载、
    打包/BN 往返 MSE 0.00226）；还差家族侧 `vae` 角色与 `decode` 钩子的接线；
  · LoRA 注入刀**已落地**（M10 第三刀，`parts/moss/lora.py`）：段序取证两条互锁 ——
    源端 MOSSImage 映射（`comfy/lora.py:359-369`：`proj.{q,k,v} -> (proj.qkv, (0, i*third,
    third))`，行切三段、顺序 q|k|v）与 DiT 侧 `chunk(3)` 读法（`tests/test_moss_dit_forward.py`
    / `tests/test_moss_ref_runner_parity.py` 逐位对账）。本机 7 发落点全覆盖：融合形 2 发
    整块直落、拆开形 5 发走行切片。**不在注入面里的**：源端对 MOSSImage 不映射的
    `proj.ffn_up`/`proj.ffn_gate`（引擎显式拒绝，本机零样本）与块外矩阵
    （`video_embedder`/`time_embedding`/`text_embedder.*`）—— 后者在 header 侧进 `unmapped`
    明账，装载侧显式失败，不静默丢。

采样口径（三条本机可验来源，都有文件行号）：
  · **官方模板** `<comfy>/user/default/workflows/image_moss_image_t2i.json`：
    UNET = `moss_image_sft_int8_convrot.safetensors`（本机有件、42 层）、
    TE = `qwen3.5_9b_w4a8_gptq.safetensors`（`CLIPLoader` type = `moss_image`；本机无这一档，
    同解剖的 `qwen3.5_9b_int8_convrot` 在）、VAE = `flux2-vae_small.safetensors`
    （本机有件，Flux2 小号 AE，见 `parts/moss/vae.py`）；KSampler = 25 步 / cfg 2.5
    （负 prompt 在 -> 双路 CFG）/ `er_sde` / `simple` / denoise 1.0；`EmptyFlux2LatentImage`
    1024×1024；SLG 默认 **off**（`ComfySwitchNode False` 直连模型）、prompt upsampler 默认 **on**
    （同一发 TE 的 LLM 改写，不属采样链，本引擎不做）；
  · 官方模型配置 `reports/spike/upstream/supported_models.py:2056-2064`：
    `MOSSImage.sampling_settings = {"multiplier": 1.0, "shift": 5.0}` -> 出厂 shift = **5.0**；
  · 本机自用工作流 `.../workflows/MOSS/▶MOSS-Image-25步Spectrum加速+Krea2二采....json`：
    MOSS 主路同 25 步口径 + **Krea2 二采**（8 步 `beta`、start 4，跑在 `LatentUpscaleBy 1.2`
    之后，换 Krea2 UNET + qwen VAE）+ 第三方加速节点 `SpectrumMOSSImageAdaptive`
    （不在 comfy 核心，可能改写真实 sigma 表）—— 二采与加速都不属 MOSS 家族口径。
  因此 `shift=5.0`、`default_steps=25`、`cfg` 出厂 2.5、`sigma_max=1.0` 都有出处（flow 档：
  `simple_sigmas(25, 5.0)` 的首项 = 1.0）。
  `er_sde` 已实现（`engine/sampler.py:make_er_sde_stepper`，逐行对齐上游 `sample_er_sde` 的 flow
  分支：`er_lambda = σ`、`alpha = 1`、3 级积分 + 噪声注入、`σ_next = 0` 直接落 x0），
  `kernels = ("euler", "er_sde")`；与官方工作流的**逐步**逐位 parity 仍要同 seed/同 RNG 才谈得上，
  记在 `moss_forward_sampling_chain_parity` 里，不混进前向 parity。

出厂默认权重（M10 续 · 家族默认口径）：`ROLES` 的三档 `default` 取自官方模板
`image_moss_image_t2i.json` 点名的三件 —— dit `moss_image_sft_int8_convrot`（模板 UNET
原发）/ te `qwen3.5_9b_int8_convrot`（模板点名 `qwen3.5_9b_w4a8_gptq`，本机无件，取同解剖那发）/
vae `flux2-vae_small`（模板的 Flux2 小号 AE）。家族不给默认时，`registry.resolve_models` 在请求
未显式给模型的情况下落显式 `model_required` —— 前端选择器只能显示「自动（家族默认）」而点不出
文件名，UI 侧就是「找不到默认模型」。

"""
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
from neolab.core.sampler import (
    simple_sigmas,  # 共用 sigma 表口径（与 minimax_h3 同一条）
)
from neolab.parts.moss import dit as moss_dit
from neolab.parts.moss import lora as moss_lora
from neolab.parts.moss import qwen35 as moss_qwen35
from neolab.parts.moss import te as moss_te
from neolab.parts.moss import vae as moss_vae
from neolab.parts.moss.keymap import MOSS_PATCH, moss_cfg_from_header, moss_is_dit_keys
from neolab.quant.streaming import place_streaming

status = "preview"
STATUS_NOTE = ("识别/签名/cfg/解析期执法 + DiT 骨架装载（逐键对账、int8 直挂）+ T2I 主路前向"
               "（四轴 RoPE / 6 段 adaLN / situ / 联合序列，公式逐段对账 + 上游模型类逐位同）+"
               "Qwen3.5 条件塔装载（header 逐位对账 + 量化码直挂 + strict 逐键对账）+ 官方模板条件编码"
               "（末层 hidden 单抽头 (1,S,4096)，编完卸塔）+ CFG 负向腿双批前向 + LoRA 注入"
               "（q|k|v 行切片进融合 proj.qkv，量化基座旁路 / bf16 基座 bake，卸钩还原）可用；"
               "参图条件面（ref_latents/ref_kv）与采样链/融合核 parity 显式 not_ready")
NOT_READY_STAGE = "ref_conditioning"
LATENT_CHANNELS, SPATIAL_DOWN, COND_LEN = 32, 8, 1280
PACKED_CHANNELS = LATENT_CHANNELS * MOSS_PATCH ** 2      # 32 x 2x2 = 128 = DiT 入口宽
LATENT_ALIGN = 16                                        # AE /8 x patch 2（官方模板：16 的倍数）
NOT_READY_BLOCKERS = ("visual_tower_no_consumer", "moss_forward_sampling_chain_parity")

# ---- 出厂默认权重（RoleSpec.default 的落点）：官方模板点名 + 本机逐发验真 ----
# 口径：`registry.resolve_models` 用 `req.models.get(role, r.default)` 兜底，家族无默认 =
# 显式 `model_required`（请求不给模型时）。三档全出自官方模板
# `<comfy>/user/default/workflows/image_moss_image_t2i.json`：
#   · dit = `moss_image_sft_int8_convrot.safetensors`（模板的 UNET 原发，本机在，
#     header 码制实测 `int8_convrot` = 与 `req.quant="int8"` 的直挂档吻合）；
#   · te = `qwen3.5_9b_int8_convrot.safetensors`（模板点名的 `qwen3.5_9b_w4a8_gptq`
#     本机无件，取同解剖的 int8_convrot 那发 —— 判族走 header 形状签名，不吃文件名）；
#   · vae = `flux2-vae_small.safetensors`（模板的 Flux2 小号 AE，`parts/flux2/ae.py` 的真件）。
DIT_DEFAULT = "moss_image_sft_int8_convrot.safetensors"
TE_DEFAULT = "qwen3.5_9b_int8_convrot.safetensors"
VAE_DEFAULT = "flux2-vae_small.safetensors"
# 条件塔 tokenizer = 自足词表文件（Qwen2Tokenizer，vocab 248044，pad <|endoftext|>）。文件角色：
# 经 registry ROLE_DIRS["tokenizer"] 从模型根 tokenizers/ 解析，与 dit/te/vae 同一条可移植链。
TOKENIZER_DEFAULT = "qwen35_tokenizer/tokenizer.json"


def _not_ready(what):
    raise EngineError("component_not_ready",
                      f"MOSS 家族交付到「识别面 + DiT 骨架装载」，{what} 未实现："
                      f" blockers={list(NOT_READY_BLOCKERS)}")


def load_assets(paths, device="cuda", dtype=torch.bfloat16, options=None, roles=None):
    """分阶段装载（显存账）：**三角色（dit / vae / te）全通**。

    角色集口径（`FamilySpec.condition_roles/sampling_roles/decode_roles`）：
      · `dit` = `parts/moss/dit.py` 的骨架 + 逐张量落参 + int8 码直挂（M10 第二刀·第一层）；
      · `vae` = `parts/flux2/ae.py`（Flux2 AE：真件 strict 装载 + 潜空间 BN 往返已验真）；
      · `te` = `parts/moss/qwen35.py:load_qwen35_te`（官方 `Qwen3_5TextModel` 文本塔：
        header 反解逐位对账 + 逐张量流式 + 量化码直挂 + 视觉塔/mtp/lm_head 显式丢弃）。
        **视觉塔按设计不装载**：T2I 主路只吃文本 token 的末层 hidden，装载侧把
        `model.visual.*` 记进 stats 的 dropped 账（静默装进骨架 = 白占 1 GB 显存的死重）。
    """
    roles = tuple(roles) if roles else ("te", "vae", "dit")
    opts = options or {}
    assets, stats = {}, {}
    if "te" in roles:
        if "te" not in paths:
            raise EngineError("model_required", "MOSS 装载要 te 权重路径（Qwen3.5-9B 条件塔）")
        # 条件塔的码制策略与 DiT 同一条口径：请求档 = 计算档。
        # `quant="int8"`（默认）= 量化码直挂（int8 GEMM / fp8_scaled / w4a8），9B 塔 ≈ 9 GB；
        # `quant="bf16"` = 连 int8 码一起展开成 bf16 前向（≈ 18 GB 常驻，显存够才勾）。
        # 流式档（核心按显存自动降档）：decoder 层留宿主内存逐组上卡/归还，
        # embed_tokens（fp 域查表热路径）常驻上卡。
        te_model, _te_cfg, te_stats = moss_qwen35.load_qwen35_te(
            str(paths["te"]), device="cpu" if opts.get("te_streaming") else device,
            dtype=dtype, profile=str(opts.get("te_profile", "auto")),
            dequant_int8=(str(opts.get("quant", "int8")) == "bf16"))
        if opts.get("te_streaming"):
            moss_qwen35.attach_moss_te_streaming(te_model, device=device)
        assets["te"] = te_model
        assets["te_path"] = str(paths["te"])
        assets["tokenizer"] = moss_qwen35.moss_tokenizer(paths.get("tokenizer"))
        stats["te"] = te_stats
    if "vae" in roles:
        if "vae" not in paths:
            raise EngineError("model_required", "MOSS 装载要 vae 权重路径")
        from neolab.parts.flux2.ae import load_flux2_ae

        vae, vae_stats = load_flux2_ae(str(paths["vae"]), device=device, dtype=dtype)
        assets["vae"] = vae
        resident = sum(p.numel() * p.element_size() for p in vae.vae.parameters())
        stats["vae"] = dict(vae_stats, resident_bytes=int(resident))
    if "dit" in roles:
        if "dit" not in paths:
            raise EngineError("model_required", "MOSS 装载要 dit 权重路径")
        # 请求档（req.quant，家族 quant_formats 验收）：int8 = int8 码直挂 GEMM，
        # bf16 = 连 int8 码一起反量化成 bf16 前向。档由请求给，装载器不嗅探文件名。
        quant = str(opts.get("quant", "int8"))
        # 流式档：42 联合块留宿主内存逐块上卡/归还；入口/时间路/文本塔/调制/出口常驻上卡。
        if opts.get("dit_streaming"):
            dit, _arch, dit_stats = moss_dit.load_moss_dit(str(paths["dit"]), device="cpu",
                                                           dtype=dtype, quant=quant)
            place_streaming(dit, device, ("layers",))
        else:
            dit, _arch, dit_stats = moss_dit.load_moss_dit(str(paths["dit"]), device=device,
                                                           dtype=dtype, quant=quant)
        assets["dit"] = dit
        stats["dit"] = dit_stats
    assets["stats"] = stats
    return assets



def condition(assets, req, device, dtype, force=False):
    """prompt -> DiT 条件张量 `(B, S, 4096)`（Qwen3.5 文本塔末层 hidden，单抽头）+ 负向腿。

    口径（`parts/moss/te.py:MOSS_TE_COND` 钉死，参考端 `moss_te_cond` 就是这一条）：
      · 官方 chat template（`<|im_start|>user…assistant\n<think>`）+ `add_special_tokens=False`
        + 无 BOS + 4096 硬截断；
      · 正/负向**同一次批量编码**（pad 到批内最大长度）：负向与正向的 S 天然相等，
        CFG 的 `cat([pos, neg])` 是逐位对齐的（参考端 `moss_te_forward` 就是批量编码）；
      · 单条 prompt 时 `mask.all()` —— 批内长度一致，不注入 pad token（"prompt 不 padding" 的口径）；
      · 只抽最后一层 hidden（过完 final RMSNorm），4096 直接进 DiT `text_embedder.proj`，
        **不 concat 35 个抽头**（concat 就是 143360 宽，DiT 入口是 4096）。
    编完即卸塔：家族 `te_unload_after_condition=True`，9 GB 的条件件不占采样期显存。
    """
    te = assets.get("te")
    if te is None:
        raise EngineError("model_required",
                          "MOSS condition 需要 assets['te']（Qwen3.5 条件塔，load_assets 的 te 角色）")
    tok = assets.get("tokenizer")
    prompts = [str(req.prompt)]
    neg_leg = bool(req.negative) and float(req.cfg) > 1.0
    if neg_leg:
        prompts.append(str(req.negative))
    enc = moss_qwen35.encode_moss_cond(te, tok, prompts, device=device, dtype=dtype)
    ctx, mask, _ids, pad_id = enc      # ids 只作装载侧记账，不进 cond（DiT 吃 hidden，不吃 token id）
    cond = {"context": ctx[:1], "neg_context": ctx[1:2] if neg_leg else None,
            "text_mask": mask[:1], "pad_id": pad_id,
            "seq_len": int(ctx.shape[1]),
            "seq_lens": [int(mask[i].sum()) for i in range(mask.shape[0])]}
    # 卸塔（te_unload_after_condition）：先摘引用再 te_release，条件张量已经离开塔
    assets["te"], assets["tokenizer"] = None, None
    cond["te_release"] = moss_qwen35.te_release(te)
    return cond


def prepare_latent(assets, req, cond, device, dtype):
    """空潜变量：`(1, 32, H/8, W/8)`（**AE 格**）。

    格序与采样循环一致：`predict` 内部 patchify（32ch H/8 -> 128ch H/16）喂 DiT，
    出口 unpatchify 回 AE 格；`decode` 再 patchify 一次交给 Flux2 AE。噪声按 `req.seed`
    在 CPU 生成再搬设备（跨设备逐位复现）。
    """
    lh, lw = MOSS.latent.grid(req.height, req.width)                 # H/8, W/8
    g = torch.Generator(device="cpu").manual_seed(req.seed)
    x = torch.randn(1, LATENT_CHANNELS, lh, lw, generator=g)
    return x.to(device=device, dtype=dtype)


def predict(assets, x, sigma, cond, req, device, dtype):
    """T2I 主路前向挂钩（第二刀·第二层）：patchify -> DiT -> unpatchify。

    格序：引擎潜变量 `(B, 32, h, w)`（AE 的 `spatial_down=8`）经 patch 2 -> 模型入口
    `(B, 128, h/2, w/2)`（`patchify` 的通道序 = `c*patch² + ph*patch + pw`）；出口逆格回引擎格。
    模型侧 `time_factor=1000` 会乘回，所以这里传 sigma 本体（与 krea2 同一条口径）。

    CFG = 正向与负向**双批同跑**（`cat([x, x])` + `cat([ctx, neg_ctx])`，取前一半）：
    条件侧把正负向编进同一个 batch（同一 S），两条腿的序列几何逐位一致，天然可 cat。
    参图面（`ref_latents` / `ref_kv`）与文本注意力偏置未实现 -> 显式 `component_not_ready`。
    """
    if cond.get("ref_latents") or cond.get("ref_kv") is not None:
        _not_ready("predict 的参图路（ref_latents / ref_kv：preprocess_refs 与联合序列参图段）")
    model = assets["dit"]
    ctx = cond["context"].to(device=device, dtype=dtype)
    neg = cond.get("neg_context")
    b = int(x.shape[0])
    if neg is not None and float(getattr(req, "cfg", 1.0)) > 1.0:
        neg = neg.to(device=device, dtype=dtype)
        if int(neg.shape[1]) != int(ctx.shape[1]):
            raise EngineError("cond_seq_len_mismatch",
                              f"CFG 两条腿序列长不等（正 {int(ctx.shape[1])} / 负 {int(neg.shape[1])}）："
                              "condition 必须把正负向编进同一批（pad 到同长）")

        def _bcast(t):
            """条件批 1 -> 批 b（图 = 1 时是恒等；批式/多流复用同一条口径）。"""
            return t.repeat(b, *([1] * (t.dim() - 1))) if int(t.shape[0]) == 1 and b > 1 else t

        # 双批同跑：批数 = x 的批数（正向 + 负向各 b 条，出口取前一半）
        x_in = torch.cat([x, x], dim=0)
        t = torch.full((2 * b,), float(sigma), device=device, dtype=dtype)
        ctx = torch.cat([_bcast(ctx), _bcast(neg)], dim=0)
    else:
        x_in = x
        t = torch.full((b,), float(sigma), device=device, dtype=dtype)
    out = model(moss_dit.patchify(x_in, MOSS_PATCH), t, ctx)
    return moss_dit.unpatchify(out[:b], MOSS_PATCH)


def decode(assets, x, req, device, dtype):
    """AE 格潜变量 `(1,32,h,w)` -> patchify `(1,128,h/2,w/2)` -> Flux2 AE -> 像素 `[1,3,H,W]`。

    AE 侧自己做 BN 反归一化 + 解包（`parts/flux2/ae.py:Flux2AE.decode`），这里只负责
    把采样循环的 AE 格打包成 AE 的入口格（与 `predict` 的 patchify 同一条格序）。
    """
    vae = assets["vae"]
    ae_dtype = next(vae.vae.parameters()).dtype
    packed = moss_dit.patchify(x.to(dtype=ae_dtype), MOSS_PATCH)
    return vae.decode(packed)


def apply_loras(assets, req, device, dtype):
    """LoRA 注入（M10 第三刀）：采样前挂到 DiT，采样后由核心调 `release_loras` 还原。

    落点段序 = 源端 MOSSImage 映射（`comfy/lora.py:359-369`）：拆开形 `proj.q/k/v` 按行切
    进融合 `proj.qkv` 的第 0/1/2 段，融合形 `proj.qkv`/`proj.ffn_up_gate`/`proj.o`/
    `proj.ffn_down` 整块直落；`proj.ffn_up`/`proj.ffn_gate` 源端无映射 -> 显式拒绝。
    基座是 int8 convrot / fp8 / nvfp4 的 QuantizedTensor -> 前向旁路（基座 GEMM 逐位不变，
    低秩支路在激活侧相加）；bf16 档的普通权重 -> bake + 还原。alpha / 强度口径见
    `parts/moss/lora.py`（源端 `calculate_weight:248`：无 alpha 键 = 1.0）。
    """
    entries = moss_lora.load_moss_loras(req.lora, device=device, dtype=dtype)
    if not entries:
        return {"stats": {"targets": 0, "baked": 0, "bypass": 0, "segmented": 0, "forms": {},
                          "sources": [], "unmapped": [], "entries": []},
                "hooks": [], "restores": []}
    return moss_lora.apply_moss_loras(assets["dit"], entries)


def release_loras(assets, state, device, dtype):
    """卸旁路钩子 + 还原 baked 权重（会话复用：下一发请求回到基座权重）。"""
    return moss_lora.release_moss_loras(assets["dit"], state)


def detect(keys):
    """DiT 签名 = `parts/moss/keymap.moss_is_dit_keys`：层数窗 + 块外必需键 + 半数以上层键形齐全。"""
    return moss_is_dit_keys(keys)


def cfg_from_header(shapes):
    """骨架事实（header 反解）+ 家族侧的采样/潜空间事实。形状读不到给 None，不猜默认值。"""
    facts = dict(moss_cfg_from_header(shapes))
    facts.update({"family": "moss", "status": status,
                  "latent_channels": LATENT_CHANNELS, "spatial_down": SPATIAL_DOWN,
                  "cond_len": COND_LEN, "shift": 5.0, "shift_source": "comfy_supported_models",
                  "sigma_max": 1.0, "sigma_min": 0.0, "sampler": "er_sde", "scheduler": "simple",
                  "steps_default": 25, "cfg_scale_default": 2.5,
                  "not_ready_stage": NOT_READY_STAGE,
                  "not_ready_blockers": list(NOT_READY_BLOCKERS)})
    return facts


def lora_detect(keys):
    return moss_lora.lora_signature(keys)


def te_detect(shapes):
    return moss_te.te_signature(shapes)


def vae_detect(shapes):
    return moss_vae.vae_signature(shapes)


def vae_kind(shapes):
    return moss_vae.vae_kind(shapes)


# 已验面 / 阻塞面（探测与测试取数用；`status` 是模块级字符串，FamilySpec 上没有这一位）
READY_COMPONENTS = ("detect", "cfg_from_header", "lora_detect", "te_detect", "vae_detect",
                    "vae_kind", "lora_pairing", "lora_width_enforce", "lora_injection",
                    "dit_arch_from_header", "dit_skeleton", "dit_load", "dit_keymap_plan",
                    "dit_forward_t2i", "dit_forward_ref_model_parity", "predict",
                    "load_assets:vae", "load_assets:te", "condition",
                    "qwen35_te_builder", "qwen35_encode", "prepare_latent", "decode")
# `load_assets` 三个角色全通（dit / vae / te）；`condition` 已落地（官方模板 + 末层 hidden）；
# `apply_loras` / `release_loras` 已落地（M10 第三刀）→ 阻塞面清空，剩下的是参图与采样链 parity
BLOCKED_COMPONENTS = ()


def describe_ready():
    """这一族现在能跑什么、卡在哪：三块板子（`TE_LOADABLE` / `VAE_LOADABLE` /
    `LORA_INJECT_READY`）+ 七条钩子的状态一次摊开（M10 的"只到 header"口径就是这张表）。"""
    return {"id": MOSS.id, "status": status, "note": STATUS_NOTE,
            "ready": list(READY_COMPONENTS), "blocked": list(BLOCKED_COMPONENTS),
            "te_loadable": moss_te.TE_LOADABLE, "vae_loadable": moss_vae.VAE_LOADABLE,
            "lora_inject_ready": moss_lora.LORA_INJECT_READY,
            "blockers": list(NOT_READY_BLOCKERS)}


ROLES = (RoleSpec("dit", default=DIT_DEFAULT,
                  quant_ok=("int8_convrot", "int8_tensorwise", "fp8_scaled",
                            "fp8", "nvfp4", "plain")),
         RoleSpec("te", default=TE_DEFAULT,
                  quant_ok=("fp8_scaled", "fp8", "int8_convrot", "bf16", "plain")),
         RoleSpec("vae", default=VAE_DEFAULT, quant_ok=("fp8_scaled", "fp8", "bf16", "plain")),
         RoleSpec("tokenizer", default=TOKENIZER_DEFAULT),
         RoleSpec("lora", required=False))
LATENT = LatentSpec(latent_channels=LATENT_CHANNELS, spatial_down=SPATIAL_DOWN,
                    patch=MOSS_PATCH, align=LATENT_ALIGN, tokens_per_slot=1)
SAMPLING = SamplingSpec(shift=5.0, kernels=("euler", "er_sde"),
                        schedulers=("simple",),
                        sigmas=lambda steps, tokens, shift: simple_sigmas(steps, shift),
                        cfg_min=1.0, cfg_max=12.0, default_steps=25)
# shift = 5.0 出自官方 `supported_models.py:2061-2064`（`{"multiplier": 1.0, "shift": 5.0}`）；
# 25 步 = 官方模板主路。`er_sde` 已按上游 `k_diffusion/sampling.py:sample_er_sde` 逐行实现
# （`engine/sampler.py:make_er_sde_stepper`，flow 分支：er_lambda = σ、alpha = 1、3 级 + 噪声注入），
# 与 euler 并存：官方工作流点名 `er_sde`，euler 留作确定性/低噪对照。
# 能力位记的是**架构面 + 已落地钩子**：`lora` 位随注入刀落地开（M10 第三刀：段序取证 =
# `comfy/lora.py:359-369` + DiT 侧 `chunk(3)`，本机 7 发全在键表里，注入/卸钩生命周期已通）。
CAPS = Capabilities(t2i=True, negative_cfg=True, img2img=True, lora=True)

MOSS = register(FamilySpec(
    id="moss", display="MOSS-Image", roles=ROLES, latent=LATENT, sampling=SAMPLING,
    capabilities=CAPS, quant_formats=("int8", "bf16"), budget_peak_mib=22000,
    detect=detect, cfg_from_header=cfg_from_header, load_assets=load_assets,
    condition=condition, prepare_latent=prepare_latent, predict=predict, decode=decode,
    te_unload_after_condition=True, apply_loras=apply_loras, release_loras=release_loras,
    # 驻留档（Z-Image 同口径）：TE 编完落 CPU 常驻（pinned 升回），连发不重读磁盘权重
    te_residency="cpu",
    lora_detect=lora_detect, te_detect=te_detect, vae_detect=vae_detect, vae_kind=vae_kind,
    attn_modes=("flex", "segmented")))

__all__ = ["BLOCKED_COMPONENTS", "CAPS", "COND_LEN", "DIT_DEFAULT", "LATENT", "LATENT_ALIGN",
           "LATENT_CHANNELS", "MOSS", "NOT_READY_BLOCKERS", "NOT_READY_STAGE",
           "PACKED_CHANNELS", "ROLES", "SAMPLING", "SPATIAL_DOWN",
           "STATUS_NOTE", "TE_DEFAULT", "VAE_DEFAULT", "apply_loras", "cfg_from_header",
           "condition", "decode", "describe_ready", "detect", "lora_detect", "predict",
           "prepare_latent", "release_loras", "status", "te_detect", "vae_detect", "vae_kind"]

