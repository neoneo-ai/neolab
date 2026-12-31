"""Qwen-Image 2.1 家族插件（M6-P1）：diffusers 模板 DiT + Qwen3VL-8B TE + q21 VAE（4ch/64ch）。

口径来源 = 已验脚本 `scripts/m5_a3_e2e.py`（T2I 逐位对账参照 A）与 `scripts/m5_a4_e2e.py`
（多参考编辑逐位对账参照 A）：
  timestep = `bf16(sigma*1000)/1000`（不是 `bf16(sigma)`，差 1 ULP 会累积到出图）；
  pred 取后段 `out[:, -target_tokens:]`（参考段在 x 前面）；
  sigma 表 = `linspace(1,1/N,N)` + mu 动态 shift（exp 形式，与 `_time_shift_exponential` 同式）；
  `img_mask` = TE 的 pad 位 + 目标槽（4x 展开）；
  参考图：32 对齐归一面积 -> LANCZOS，视觉路 RGBA 压白底，VAE 路读 4 通道；
  CFG 合成式 = 范本 `do_true_cfg`：`pred = neg + cfg * (pos - neg)`。
"""
import math
import re

import numpy as np
import torch
from pathlib import Path
from PIL import Image

from neolab.families.base import (Capabilities, FamilySpec, LatentSpec, RoleSpec,
                                          SamplingSpec, register)
from neolab.parts.q21.dit import (append_target_slots, load_q21_dit, pack_latents,
                                   resident_bytes, unpack_latents)
from neolab.parts.q21.lora import lora_signature
from neolab.parts.h3.te import load_tokenizer
from neolab.parts.qwen3vl.te import (attach_qwen3vl_streaming, build_processor, encode_te,
                                     encode_te_image, load_qwen3vl_te, ref_size, te_signature)
from neolab.parts.q21.vae import (denormalize_latent, image_tensor, load_qwen_vae,
                                   normalize_latent, vae_kind, vae_signature)
from neolab.quant.streaming import place_streaming


def detect(keys):
    """根键签名：`transformer_blocks` + `img_in` + `txt_in`（与 Krea2/Moss 的根键互斥）。"""
    return ("transformer_blocks.0.attn.to_q.weight" in keys
            and "img_in.weight" in keys and "txt_in.in_layer.weight" in keys)


def cfg_from_header(shapes):
    """骨架参数反解（G1 门）：层数/头数/hidden/ffn 全从 header 形状推，不硬编码。"""
    blocks = sorted({int(m.group(1)) for k in shapes
                     if (m := re.search(r"transformer_blocks\.(\d+)\.", k))})
    head_dim = shapes["transformer_blocks.0.attn.norm_q.weight"][0]
    hidden = shapes["img_in.weight"][0]
    gate_up = shapes["transformer_blocks.0.img_mlp.gate_up.weight"][0]
    return {
        "layers": len(blocks),
        "hidden": hidden,
        "heads": shapes["transformer_blocks.0.attn.to_q.weight"][0] // head_dim,
        "head_dim": head_dim,
        "in_channels": shapes["img_in.weight"][1],
        "out_channels": shapes["proj_out.weight"][0],
        "mlp_ratio": round(gate_up / 2 / hidden),
        "context_in_dim": shapes["txt_in.in_layer.weight"][1],
        "patch_size": 1,
        "time_factor": 1000,
        "causal_condition": True,
    }


def calc_shift(seq_len, base_seq=256, max_seq=4096, base_shift=0.5, max_shift=1.15):
    """`QwenImage21Pipeline.calculate_shift`：mu 随目标 token 数线性插值。"""
    m = (max_shift - base_shift) / (max_seq - base_seq)
    return base_shift - m * base_seq + m * seq_len


def q21_sigmas(steps, tokens, shift):
    """sigma 表（G4 门）：`shift>0` = ComfyUI `ModelSamplingDiscreteFlow`（shift 取 exp）；
    `shift<=0` = 范本的 mu 动态 shift。末端补 0。"""
    base = np.linspace(1.0, 1.0 / steps, steps)
    e = math.exp(shift if shift > 0 else calc_shift(tokens))
    s = e * base / (e * base + 1.0 - base)
    return [float(v) for v in s] + [0.0]


def load_assets(paths, device="cuda", dtype=torch.bfloat16, options=None, roles=None):
    """分阶段装载（显存账）：条件阶段 TE/VAE，采样阶段 DiT，解码阶段 VAE。

    流式档（`options["te_streaming"]` / `["dit_streaming"]`，核心按显存自动降档，
    见 `core/session.py:_decide_stream_mode`）：以 `device="cpu"` 装载（块组落宿主
    内存）→ 常驻小块上卡 → 块组挂逐块搬运 hook。驻卡档 = 旧行为（整副上卡）。
    """
    roles = tuple(roles) if roles else ("te", "vae", "dit")
    options = options or {}
    assets, stats = {}, {}
    if "te" in roles:
        tok = load_tokenizer()
        if options.get("te_streaming"):
            te, derived, te_stats = load_qwen3vl_te(str(paths["te"]), device="cpu", dtype=dtype)
            attach_qwen3vl_streaming(te, device=device)
        else:
            te, derived, te_stats = load_qwen3vl_te(str(paths["te"]), device=device, dtype=dtype)
        assets.update({"tokenizer": tok, "te": te, "te_derived": derived,
                       "processor": build_processor(tok, derived)})
        stats["te"] = te_stats
    if "vae" in roles:
        vae, vae_stats = load_qwen_vae(str(paths["vae"]), variant="q21", device=device, dtype=dtype)
        assets["vae"] = vae
        stats["vae"] = dict(vae_stats, file_bytes=Path(paths["vae"]).stat().st_size,
                            resident_bytes=resident_bytes(vae))
    if "dit" in roles:
        # 请求档（req.quant，家族 quant_formats 验收）：int8 = int8 码直挂 GEMM，
        # bf16 = 连 int8 码一起反量化成 bf16 前向。档由请求给，装载器不嗅探文件名。
        quant = str(options.get("quant", "int8"))
        if options.get("dit_streaming"):
            # 流式档：32 块留宿主内存逐块上卡/归还；入口/出口/时间路/调制等常驻小块
            # （pos_embed/time_text_embed/txt_in/img_in/modulation/norm_out/proj_out）上卡。
            dit, dit_stats = load_q21_dit(str(paths["dit"]), device="cpu", dtype=dtype,
                                          quant=quant)
            place_streaming(dit, device, ("transformer_blocks",))
        else:
            dit, dit_stats = load_q21_dit(str(paths["dit"]), device=device, dtype=dtype,
                                          quant=quant)
        if options.get("attn") == "segmented":
            # 默认 flex 处理器未编译时张开全量注意力矩阵（全分辨率爆显存）；分段处理器拆成逐段 SDPA。
            from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21AttnProcessor

            dit.set_attn_processor(QwenImage21AttnProcessor())
        # 键名 = 角色名（dit）：与 krea2 同理 —— 会话机制全按角色名查，键名与角色名漂移
        # 会让卸载政策空转 + 复用判定落空（连发第二发新旧权重同瞬态）。详见 krea2.py 同处注释。
        assets["dit"] = dit
        stats["dit"] = dit_stats
    assets["stats"] = stats
    return assets


def condition(assets, req, device, dtype):
    """T2I 与多参考编辑共用：kw/neg_kw 是模型完整前向参数，参考潜变量 pack 后接在目标段之前。"""
    lh, lw = QWEN21.latent.grid(req.height, req.width)
    target_tokens = lh * lw
    grids, ref_tokens, neg_hidden, neg_mask = [], None, None, None
    if req.refs:
        pils = []
        for p in req.refs:
            with Image.open(p) as src:
                w, h = ref_size(src, req.ref_resolution)
                pils.append(src.resize((w, h), Image.LANCZOS))
        r = encode_te_image(assets["te"], assets["tokenizer"], assets["processor"],
                            req.prompt, pils, device=device, dtype=dtype,
                            neg=req.negative or None)
        lats = []
        for pil in pils:
            x = image_tensor(pil, pil.width, pil.height, dtype=dtype, device=device)
            enc = assets["vae"].encode(x).latent_dist.mode()  # argmax = 后验均值（确定性）
            lats.append(pack_latents(normalize_latent(enc, assets["vae"])))
        ref_tokens = torch.cat(lats, dim=1)
        down = QWEN21.latent.spatial_down
        grids = [(pil.height // down, pil.width // down) for pil in pils]
        img_shapes = [[(1, gh, gw) for gh, gw in grids] + [(1, lh, lw)]]
        neg_hidden, neg_mask = r.get("neg_hidden"), r.get("neg_img_mask")
    else:
        r = encode_te(assets["te"], assets["tokenizer"], req.prompt, device=device, dtype=dtype)
        if req.negative:
            rn = encode_te(assets["te"], assets["tokenizer"], req.negative,
                           device=device, dtype=dtype)
            neg_hidden, neg_mask = rn["hidden"], rn["img_mask"]
        img_shapes = [[(1, lh, lw)]]
    kw = dict(encoder_hidden_states=r["hidden"], img_shapes=img_shapes,
              img_mask=append_target_slots(r["img_mask"], target_tokens).to(device),
              encoder_hidden_states_mask=None, return_dict=False)
    neg_kw = None
    if neg_hidden is not None:
        neg_kw = dict(encoder_hidden_states=neg_hidden, img_shapes=img_shapes,
                      img_mask=append_target_slots(neg_mask, target_tokens).to(device),
                      encoder_hidden_states_mask=None, return_dict=False)
    return {"kw": kw, "neg_kw": neg_kw, "ref_tokens": ref_tokens, "grids": grids,
            "seq_len": int(r["hidden"].shape[1]), "img_mask_true": int(r["img_mask"].sum()),
            "target_tokens": target_tokens}


def prepare_latent(assets, req, cond, device, dtype):
    lh, lw = QWEN21.latent.grid(req.height, req.width)
    g = torch.Generator(device="cpu").manual_seed(req.seed)
    # txt2img 初始噪声不做 mean/std 归一（范本 prepare_latents），原样 pack
    noise = torch.randn(1, QWEN21.latent.latent_channels, 1, lh, lw, generator=g)
    return pack_latents(noise.to(device=device, dtype=dtype))


def predict(assets, x, sigma, cond, req, device, dtype):
    ts = (torch.tensor(float(sigma), dtype=torch.float32, device=device) * 1000).to(dtype) / 1000
    x_full = torch.cat([cond["ref_tokens"], x], dim=1) if cond["ref_tokens"] is not None else x
    with torch.no_grad():
        p = assets["dit"](hidden_states=x_full, timestep=ts.expand(1), **cond["kw"])[0][:, -x.shape[1]:]
        if cond["neg_kw"] is not None and req.cfg > 1.0:
            n = assets["dit"](hidden_states=x_full, timestep=ts.expand(1),
                              **cond["neg_kw"])[0][:, -x.shape[1]:]
            p = n + req.cfg * (p - n)  # 范本 do_true_cfg 合成式
    return p


def decode(assets, x, req, device, dtype):
    lh, lw = QWEN21.latent.grid(req.height, req.width)
    raw = denormalize_latent(unpack_latents(x, lh, lw).to(assets["vae"].dtype), assets["vae"])
    with torch.no_grad():
        return assets["vae"].decode(raw, return_dict=False)[0][:, :, 0]


def apply_loras(assets, req, device, dtype):
    """LoRA 注入（M9）：采样前挂到 DiT，采样后由核心调 `release_loras` 还原。

    基座是 int8 convrot 的 QuantizedTensor -> 前向旁路（基座 GEMM 逐位不变，低秩支路 bf16 相加）；
    bf16 权重 -> bake。口径与 alpha 规则见 `neolab/lora_q21.py`（源端 `LoRAAdapter` 两条路径）。
    """
    from neolab.parts.q21.lora import apply_q21_loras, load_q21_loras

    entries = load_q21_loras(req.lora, device=device, dtype=dtype)
    if not entries:
        return {"stats": {"targets": 0, "baked": 0, "bypass": 0, "unmapped": [], "forms": {},
                          "entries": []},
                "hooks": [], "restores": []}
    return apply_q21_loras(assets["dit"], entries)


def release_loras(assets, state, device, dtype):
    """卸旁路钩子 + 还原 baked 权重（会话复用：下一发请求回到基座权重）。"""
    from neolab.parts.q21.lora import release_q21_loras

    return release_q21_loras(assets["dit"], state)


def te_detect(shapes):
    """TE 家族签名（Qwen-Image 2.1 = Qwen3-VL-8B 条件器）：hidden 4096 档的 VL 解剖。

    判据在 `parts/qwen3vl/te.py:te_signature(shapes, "8b")`：视觉塔在 + 36 层 + final norm 在 +
    hidden/ffn = 4096/12288。4B（2560/9728）、32B（5120/25600）与纯文本 Qwen3-8B（无视觉塔）都不命中。
    """
    return te_signature(shapes, "8b")


def vae_detect(shapes):
    """VAE 家族签名（Qwen-Image 2.1 = q21 解剖：4 通道进、64 潜通道、空间 /16）。

    判据在 `parts/q21/vae.py:vae_signature(shapes, "q21")`：conv1 (128,128,1,1,1) + conv2 (64,64,1,1,1)
    + 两级嵌套 upsamples/downsamples。q1（32/16 + 一级）与 wan2.2（96/48）都不命中。
    """
    return vae_signature(shapes, "q21")


QWEN21 = register(FamilySpec(
    id="qwen21",
    display="Qwen-Image 2.1（diffusers 模板 DiT + Qwen3VL-8B TE + q21 VAE）",
    roles=(RoleSpec("dit", True, "qwen_image_2.1_int8_convrot.safetensors",
                    ("int8_convrot", "fp8_scaled", "bf16")),
           RoleSpec("te", True, "qwen3vl_8b_int8_convrot.safetensors",
                    ("int8_convrot", "fp8_scaled")),
           RoleSpec("vae", True, "qwen_image_2.1_vae_bf16.safetensors", ())),
    latent=LatentSpec(latent_channels=64, spatial_down=16, patch=1, align=32,
                      tokens_per_slot=4),
    sampling=SamplingSpec(shift=0.0, kernels=("euler",), schedulers=("simple",),
                          sigmas=q21_sigmas, cfg_min=1.0, cfg_max=12.0,
                          # 出厂 25 步 = 请求契约的默认（这一族不是少步蒸馏档，M6 冒烟与 M5 参照都按 25 步跑）
                          default_steps=25),
    capabilities=Capabilities(t2i=True, edit_multi_ref=True, negative_cfg=True,
                              lora=True, tae_preview=False, video=False),
    quant_formats=("int8", "bf16"),     # 请求档：码档 = 码直挂 GEMM；bf16 = plain 件档（有码件请求它显式拒）
    attn_modes=("flex", "segmented"),   # 家族消费 attn：segmented = 拆成逐段 SDPA
    budget_peak_mib=20000,
    te_unload_after_condition=True,
    unload_dit_before_decode=True,
    # 驻留档（Z-Image 同口径）：TE 编完落 CPU 常驻（pinned 升回），DiT 解码前 vram 起手
    # + 自动降级链（vram→cpu→off）——连发不重读磁盘权重；显式卸载才整会话释放。
    te_residency="cpu",
    dit_residency="vram",
    detect=detect,
    cfg_from_header=cfg_from_header,
    load_assets=load_assets,
    condition=condition,
    prepare_latent=prepare_latent,
    predict=predict,
    decode=decode,
    apply_loras=apply_loras,
    release_loras=release_loras,
    lora_detect=lora_signature,
    te_detect=te_detect,
    vae_detect=vae_detect,
    vae_kind=vae_kind,
))
