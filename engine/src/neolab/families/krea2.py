"""Krea2 家族插件（M6-P1）：已验的自研 Krea2DiT + Qwen3VL-4B 12-tap TE + q1 VAE。

口径来源 = 已验脚本 `scripts/m5_b12.py`（int8/fp8 自洽出图 + `index_timestep_zero` 参考编辑）。
本插件只做"把已验函数挂到家族契约上"，公式零改动（G3 门 = 与参照公式逐条对齐）。
"""
import torch
from pathlib import Path
from PIL import Image

from neolab.families.base import (Capabilities, FamilySpec, LatentSpec, RoleSpec,
                                          SamplingSpec, register)
from neolab.errors import EngineError
from neolab.parts.q21.dit import resident_bytes
from neolab.parts.h3.te import load_tokenizer
from neolab.parts.qwen3vl.te import (attach_qwen3vl_streaming, encode_krea2, load_qwen3vl_te,
                                     te_signature)
from neolab.parts.q21.vae import (decode_latent, image_tensor, load_qwen_vae, normalize_latent,
                                   vae_kind, vae_signature)
from neolab.parts.krea2.dit import krea2_cfg, load_krea2_dit, simple_sigmas
from neolab.parts.krea2.lora import lora_signature
from neolab.quant.mount import (enable_nvfp4_activation_quant, nvfp4_activation_quant_enabled,
                                nvfp4_supported)
from neolab.quant.streaming import place_streaming


def detect(keys):
    """根键签名：自研 Krea2 骨架独有的 3 个非 blocks 键 + blocks 层。"""
    return ("txtfusion.projector.weight" in keys and "first.weight" in keys
            and "last.linear.weight" in keys and any(k.startswith("blocks.") for k in keys))


def cfg_from_header(shapes):
    return krea2_cfg(shapes)


def load_assets(paths, device="cuda", dtype=torch.bfloat16, options=None, roles=None):
    """分阶段装载（显存账）：条件阶段 TE/VAE，采样阶段 DiT，解码阶段 VAE。

    流式档（`options["te_streaming"]` / `["dit_streaming"]`，核心按显存自动降档）：
    `device="cpu"` 装载 → 常驻小块上卡 → 块组挂逐块搬运 hook；驻卡档 = 旧行为。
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
        assets.update({"tokenizer": tok, "te": te, "te_derived": derived})
        stats["te"] = te_stats
    if "vae" in roles:
        vae, vae_stats = load_qwen_vae(str(paths["vae"]), variant="q1", device=device, dtype=dtype)
        assets["vae"] = vae
        stats["vae"] = dict(vae_stats, file_bytes=Path(paths["vae"]).stat().st_size,
                            resident_bytes=resident_bytes(vae))
    if "dit" in roles:
        dit_path = str(paths["dit"])
        # 请求档（req.quant，家族 quant_formats 验收）：int8/fp8/nvfp4 = 码直挂 GEMM。
        # 档由请求给，装载器不嗅探文件名；码制事实由 `registry.check_role_quant` 按 header 执法。
        quant = str((options or {}).get("quant", "int8"))
        keep_nvfp4 = quant == "nvfp4"
        if keep_nvfp4 and not nvfp4_supported():
            # 不静默反量化：12.1B 反量化成 bf16 是 24 GiB 级，这张卡装不下，静默换路只会 OOM
            raise EngineError("quant_unsupported",
                              "nvfp4 直挂需要 Blackwell（sm_100+）的 fp4 核，本机 GPU 不支持；"
                              "改 quant=int8/fp8 档（需对应码制文件）—— 有码就直挂，"
                              "不为绕过能力位把码反量化")
        if keep_nvfp4:
            # fp4 核的快路要两个操作数都是 fp4：装激活侧现量化（W4A4），否则逐次反量化权重
            enable_nvfp4_activation_quant()
        if options.get("dit_streaming"):
            # 流式档：28 块留宿主内存逐块上卡/归还；first/tmlp/txtfusion/txtmlp/last/
            # tproj/pe_embedder 常驻上卡（txtfusion 自带文本塔层，体量小，驻卡口径同 H3 root）。
            dit, cfg, dit_stats = load_krea2_dit(dit_path, device="cpu", dtype=dtype,
                                                 keep_fp8=quant == "fp8", keep_nvfp4=keep_nvfp4)
            place_streaming(dit, device, ("blocks",))
        else:
            dit, cfg, dit_stats = load_krea2_dit(dit_path, device=device, dtype=dtype,
                                                 keep_fp8=quant == "fp8", keep_nvfp4=keep_nvfp4)
        # 键名 = 角色名（dit）：会话机制（复用判定 / 驻留安置 / 装载计数）全按角色名查。
        # 键名与角色名漂移就会让 keep_role 空转 —— 卸载政策失效 + 连发第二发新旧权重
        # 同瞬态（实测峰 26017 > 卡总量 24455 MiB，WDDM 溢到系统内存，步时劣化 8 倍；
        # 历史上真踩过，修定后角色名与 ComfyUI diffusion_models 词汇收敛为 dit）。
        # 回归测试：test_engine_families.py::test_load_assets_stores_models_under_role_names。
        assets.update({"dit": dit, "cfg": cfg})
        stats["dit"] = dict(dit_stats, w4a4=nvfp4_activation_quant_enabled())
    assets["stats"] = stats
    return assets


def condition(assets, req, device, dtype):
    """12 tap（hidden_states[2,5,...,35]）展平成 [1,seq,12*2560]，参考图走 q1 VAE 归一潜变量。"""
    enc = encode_krea2(assets["te"], assets["tokenizer"], req.prompt, device=device, dtype=dtype)
    refs = []
    for p in req.refs:
        with Image.open(p) as src:
            x = image_tensor(src.convert("RGB"), req.width, req.height, dtype=dtype,
                             device=device, channels=3)  # q1 VAE 读 3 通道（2.1 才是 4 通道）
        lat = normalize_latent(assets["vae"].encode(x).latent_dist.mode(), assets["vae"])
        refs.append(lat.squeeze(2))  # [1,16,1,h,w] -> [1,16,h,w]（b12 的 ref_latents 布局）
    return {"context": enc["context"], "ref_latents": refs,
            "ref_method": req.ref_method if refs else None,
            "seq_len": enc["seq_len"], "taps": enc["taps"], "prefix_drop": enc["prefix_drop"]}


def prepare_latent(assets, req, cond, device, dtype):
    lh, lw = KREA2.latent.grid(req.height, req.width)
    g = torch.Generator(device="cpu").manual_seed(req.seed)
    x = torch.randn(1, assets["cfg"]["channels"], lh, lw, generator=g)
    return x.to(device=device, dtype=dtype)


def predict(assets, x, sigma, cond, req, device, dtype):
    """模型侧 time_factor=1000 会乘回，所以这里传 sigma 本体（与 b12 的 `step()` 逐字同）。"""
    t = torch.full((1,), float(sigma), device=device, dtype=dtype)
    return assets["dit"](x, t, cond["context"], ref_latents=cond["ref_latents"],
                         ref_method=cond["ref_method"])


def decode(assets, x, req, device, dtype):
    """归一潜变量 -> q1 VAE（16ch、空间 /8）-> 像素图 [1,3,H,W]（值域 [-1,1]）。"""
    return decode_latent(assets["vae"], x.unsqueeze(2), device)[:, :, 0]


def apply_loras(assets, req, device, dtype):
    """LoRA 注入：采样前挂到 DiT，采样后由核心调 `release_loras` 还原。

    基座是 int8 convrot / fp8 / nvfp4 的 QuantizedTensor（`load_krea2_dit` 直挂）→ 前向旁路
    （基座 GEMM 逐位不变，低秩支路 bf16 相加）；bf16 反量化档的普通权重 → bake + 还原。
    键表与三套写者（原生 / diffusers repack / kohya 平铺）的归一见 `parts/krea2/lora.py`。
    """
    from neolab.parts.krea2.lora import apply_krea2_loras, load_krea2_loras

    entries = load_krea2_loras(req.lora, device=device, dtype=dtype)
    if not entries:
        return {"stats": {"targets": 0, "baked": 0, "bypass": 0, "unmapped": [], "forms": {},
                          "entries": []},
                "hooks": [], "restores": []}
    return apply_krea2_loras(assets["dit"], entries)


def release_loras(assets, state, device, dtype):
    """卸旁路钩子 + 还原 baked 权重（会话复用：下一发请求回到基座权重）。"""
    from neolab.parts.krea2.lora import release_krea2_loras

    return release_krea2_loras(assets["dit"], state)


def te_detect(shapes):
    """TE 家族签名（Krea2 = Qwen3-VL-4B 12-tap 条件器）：hidden 2560 档的 VL 解剖。

    判据在 `parts/qwen3vl/te.py:te_signature(shapes, "4b")`：视觉塔在 + 36 层 + final norm 在 +
    hidden/ffn = 2560/9728。8B（4096/12288）与纯文本 Qwen3-4B（无视觉塔）都不命中。
    """
    return te_signature(shapes, "4b")


def vae_detect(shapes):
    """VAE 家族签名（Krea2 = q1 解剖：3 通道进、16 潜通道、空间 /8）。

    判据在 `parts/q21/vae.py:vae_signature(shapes, "q1")`：conv1 (32,32,1,1,1) + conv2 (16,16,1,1,1)
    + 一级 upsamples/downsamples。q21（128/64 + 两级嵌套）与 wan2.2（96/48）都不命中。
    口径 = 装载兼容：q1 解剖被 Wan2.1 / Qwen-Image 1.0 / Krea2 三支共用（本族出厂默认就是
    `qwen_image_vae.safetensors`），结构判据分不出来源也不该分。
    """
    return vae_signature(shapes, "q1")


KREA2 = register(FamilySpec(
    id="krea2",
    display="Krea2 Turbo（自研 DiT + 4B 12-tap TE + q1 VAE）",
    roles=(RoleSpec("dit", True, "krea2_turbo_int8_convrot.safetensors",
                    ("int8_convrot", "fp8_scaled", "nvfp4")),
           RoleSpec("te", True, "qwen3vl_4b_fp8_scaled.safetensors",
                    ("fp8_scaled", "int8_convrot")),
           RoleSpec("vae", True, "qwen_image_vae.safetensors", ())),
    latent=LatentSpec(latent_channels=16, spatial_down=8, patch=2, align=32,
                      tokens_per_slot=1),
    sampling=SamplingSpec(shift=1.0, kernels=("euler",), schedulers=("simple",),
                          sigmas=lambda steps, tokens, shift: simple_sigmas(steps, shift),
                          cfg_min=1.0, cfg_max=1.0,
                          # 出厂 8 步 = 已验口径（scripts/m5_b12.py 与 m6_engine_smoke --steps=8 都是 8 步出片）：
                          # 这张 Turbo 是少步档，前端照 manifest 铺 8，不给用户一个 25 步的默认。
                          default_steps=8),
    # edit_multi_ref 关（2026-12-25 真机账）：Turbo 少步档不吃参考 token —— 带 refs 出图
    # 满屏块状噪点（同几何 8 步无参考干净；带参考 8 步噪、25 步 OOM），用户口径「krea2
    # 不支持图生图」。参考面走 qwen21（edit_multi_ref 真，25 步干净且跟随参考图）。
    # 换满步 checkpoint（models.dit 显式指）能不能吃参考是另一本账，要验再开，不静默。
    capabilities=Capabilities(t2i=True, edit_multi_ref=False, negative_cfg=False,
                              lora=True, tae_preview=False, video=False),
    quant_formats=("int8", "fp8", "nvfp4"),   # 请求档：int8/fp8/fp4 码直挂（码制事实在 header，见 registry.check_role_quant）
    # 开窗实测（reports/M6_te_first_krea2.json，256x256/8步/int8）：TE-first 后 allocated 峰 13146 /
    # reserved 峰 16692 MiB；碎片守卫落地后 reserved 峰收敛到 13582（reports/M6_frag_guard_krea2.json，
    # E1 实测）。预算是**预估提醒**非门槛（budget_advisory），执法 = 碎片守卫 + vram_oom 兜底。
    # DiT-first 旧峰 22873（DiT+TE 同驻）超 24G 卡开跑空闲（22839），故切 TE-first ——
    # 角色面或档位一变就要重取实测。
    # 标量 18000 = 未实测档（fp8/nvfp4）的回退基准；int8 档走 budget_by_quant 实测值。
    budget_peak_mib=18000,
    budget_by_quant={"int8": 15000},   # 键名修复后实测 reserved 峰 13348（reports/M6_keyfix_krea2.json，
                                       # 采样期）+ ~12% 余量；E1 时代 13582 含解码同驻（bug 已修，报告 §7.2），
                                       # 修复后真峰 = 采样期 13028-13348
    te_unload_after_condition=True,
    unload_dit_before_decode=True,
    # 驻留档（Z-Image 同口径）：TE 编完落 CPU 常驻（pinned 升回），DiT 解码前 vram 起手
    # + 自动降级链（vram→cpu→off）——连发不重读磁盘权重；显式卸载才整会话释放。
    te_residency="cpu",
    dit_residency="vram",
    # meta 骨架（逐张量落地，瞬态=单张量）→ 条件先装 TE、编码完卸掉、再装 DiT，
    # 避免 DiT+TE 同驻把 allocated 峰值顶到 ~22G（目标 ~13G）。字段语义见 base.py。
    condition_before_dit=True,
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
