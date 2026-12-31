"""MiniMaxH3 家族插件（M7）：t2va 双流（视频 + 音频）+ 首尾帧锚点。

口径来源 = 已验脚本 `src/neolab/render_h3.py`（M2 心跳 / M2b 锚点链 / M3 对标 / M4 TAE+upscaler+LoRA）。
本插件只做"把已验函数挂到家族契约上"，公式零改动（G3 门 = 与官方 modular pipeline 逐条对齐）。

官方口径锚点（逐条对齐 `diffusers/modular_pipelines/minimax_h3/*`）：
  首帧 = 等比拉伸填满目标画布（`resize`）；尾帧 = 等比放大后中心裁剪（`resize_for_crop` + `center_crop`）；
  锚点潜变量 = 视频 VAE 编码，`latent_dist.sample` 用固定 seed 42 的 CPU generator（与请求 seed 无关）；
  锚点行 = `scale_noise(cond, t, noise) = t*x0 + (1-t)*noise`，t = `keyframe_noise`（官方钉 0.999）；
  条件行前置进 `[text | keyframe conditions | target audio | target video]`，采样期永不覆盖；
  条件行时间步 = `max(t, keyframe_noise)`（视频流）/ `1.0`（音频流）；
  速度场符号：官方 `x0 = x + (1-t)·v` 且 `t = 1-σ` ⇒ 核心 euler（`x += (σ_next-σ)·v`）的 v 取负。

CFG 口径：H3 权重是 guidance 蒸馏产物，官方每步一次前向、无负向分支 —— 家族把 cfg 窗口钉死在
[1.0, 1.0]，`negative_cfg=False`。请求 cfg>1 由核心显式拒绝，不存在"悄悄跑 CFG"。

帧网格口径（与官方 17n+5 的偏离，M7 记录在案）：引擎走 `4n+1` 单块网格（17 帧 ↔ latent 5），
与已验脚本 `render_h3` 的默认口径同源；官方 modular pipeline 的多块 17n+5 网格不在 M7 范围。
"""
import contextlib
import base64
import dataclasses
import hashlib
import inspect
import io
import math
import os
import time
import wave
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from neolab.families.base import (Capabilities, EngineError, FamilySpec, LatentSpec,
                                  PluginSpec, RoleSpec, SamplingSpec, default_attn_for,
                                  register, validate_plugins)
from neolab.core import timing
from neolab.core.pipeline import ENSURE_OPTION
from neolab.core.sampler import beta_sigmas, pi_flow_sigmas, simple_sigmas
from neolab.core.vram_telemetry import read_pin_limits
from neolab.parts.q21.dit import resident_bytes
from neolab.parts.h3.dit import (attach_block_streaming, attach_qt_streaming, load_transformer,
                            move_qt_weights)
from neolab.parts.h3.attn import (apply_fused_attn, apply_int8_attn, apply_sol_attn,
                                  fused_available, int8_attention_available, sage_backend_available,
                                  sage_package_available, sol_available, sol_sink)
from neolab.quant.mount import int4_supported, nvfp4_supported
from neolab.quant.immutability import content_fingerprint
from neolab.quant.pin_budget import PinBudget
from neolab.parts.h3.continuation import CONTINUATION_ATTR, attach_continuation_hook
from neolab.families.minimaxh3_adapter import (PI_FLOW_STEPS, adapter_stats_empty,
                                                apply_adapters, check_adapter_request,
                                                clear_stale_dwd_refiner, release_adapters,
                                                take_dwd_refiner)
from neolab.families.minimaxh3_vdn import (VDN_STEPS, apply_vdn, check_request_surface,
                                            release_vdn, vdn_publish, vdn_stats_empty)
from neolab.parts.h3.adapter import adapter_signature
from neolab.parts.h3.adapter import adapter_variant as h3_adapter_variant
from neolab.parts.h3.tae import decode_video as tae_decode
from neolab.parts.h3.tae import load_tae
from neolab.parts.h3.te import load_tokenizer, te_meta
from neolab.parts.h3.te import te_signature as h3_te_signature
from neolab.parts.h3.visual import (VISION_MEAN, VISION_STD, attach_te_streaming,
                                    build_presentation, build_ref_presentation,
                                    check_vision_geometry, donor_vision_cfg, encode_presentation,
                                    load_donor_full, load_te_full, patchify_image, reference_pixels,
                                    vision_cfg_from_path)
from neolab.parts.h3.plato import SCHEMA_RIDGE, apply_plato_key, load_plato_key, resolve_meta_path
from neolab.media.refs import (decode_audio, decode_video_frames, media_package_id,
                               normalize_video_frames, sample_video_blocks)
from neolab.parts.h3.upscaler import latent_stats, load_upscaler
from neolab.parts.h3.vae import load_audio_vae, load_video_vae, vae_kind as h3_vae_kind
from neolab.parts.h3.vae import vae_signature as h3_vae_signature
from neolab.parts.h3.lora import apply_lora, lora_signature, release_lora

# 官方件（G3 门口径的锚点）一律**函数内惰性 import**，不在模块导入期取。
# 口径零改动：同一批官方对象、逐条对齐。变的只有时机 ——
# `diffusers.modular_pipelines.minimax_h3.before_denoise` 一条累计 import 税 3.77s
# （`-X importtime` 本机实测：modular_pipeline 2.87s + modeling_utils / quantizers 1.43s
#  + transformers 0.63s），挂在模块顶部就让桌面壳的窗口与握手多等 3.7s。
# 窗口口径 = 先把「引擎启动中」端出来（见 Neo-Studio 的 launcher / engine_link），
# 官方件留到 `condition` / `prepare_streams` / `predict_streams` / `decode_video`
# 真要用的那一发再取。

# 官方打包常量（`before_denoise.py` 与已验脚本同源）
PATCH = (1, 2, 2)
VIDEO_TAG, AUDIO_TAG, TEXT_TAG = 0, 2, 1
AUDIO_CHANNELS = 32

# continuation 链 overlap 窗口（plan §10.1，与 FreeVideo / Neo Studio Director 同源同值）：
# 22 像素帧 = 一个帧网格单元（17+5）= 7 潜帧；音频 overlap = 尾 round(22*40/fps) ticks。
# 链段须长于 overlap 才有纯新帧（D8 链限制住调用方，引擎只挡帧网格）。
CONTINUATION_OVERLAP_FRAMES = 22
CONTINUATION_OVERLAP_LATENT_FRAMES = 7
# hide-tail（Phase 4 相干性件）：多生成的尾 = 一个帧网格单元（17 帧 = 5 潜帧），
# 保持 17n+5 网格对齐（音画同网格才不错位）。
HIDE_TAIL_FRAMES = 17
# 音频 VAE 潜变量速率（40 ticks/s = 32 kHz / 800 样本；`audio_latent_num_frames` 同源）
AUDIO_TICKS_PER_SECOND = 40

# ================= 热子核落档（MiniMaxH3：SDPA 后端选择）=================
# 参照 z_image 口径：本机 RTX 5090D 实测 cuDNN 最快（0.17-0.23 ms/层 vs 直连 0.30 ms/层）。
# 通过 diffusers 的 attention_backend 上下文管理器指定后端，不改模型权重、不改数值语义。
# 环境变量 NEOLAB_MINIMAX_HOT_PATH=0|false|off|no 关掉优化，回到默认后端（逐式复刻口径）。
_HOT_PATH_OFF = os.environ.get("NEOLAB_MINIMAX_HOT_PATH", "1").strip().lower() in (
    "0", "false", "off", "no")

# 推荐后端优先级（按本机实测速度排序）：cuDNN > Flash > Efficient > Math
# 注：Flash 需要编译支持，cuDNN 是 PyTorch 原生 SDPA 支持的后端之一。
_RECOMMENDED_BACKENDS = [
    "_native_cudnn",
    "_native_flash",
    "_native_efficient",
    "_native_math",
]

# 惰性探测可用后端：None=未探 / 列表=可用后端名
_AVAILABLE_BACKENDS: list[str] | None = None


def _probe_available_backends() -> list[str]:
    """探测当前环境可用的 diffusers 原生注意力后端。"""
    global _AVAILABLE_BACKENDS
    if _AVAILABLE_BACKENDS is not None:
        return _AVAILABLE_BACKENDS
    if _HOT_PATH_OFF or not torch.cuda.is_available():
        _AVAILABLE_BACKENDS = []
        return _AVAILABLE_BACKENDS
    try:
        from diffusers.models.attention_dispatch import (
            AttentionBackendName,
            _AttentionBackendRegistry,
            _check_attention_backend_requirements,
        )
    except Exception:
        _AVAILABLE_BACKENDS = []
        return _AVAILABLE_BACKENDS
    available = []
    for backend_name in _RECOMMENDED_BACKENDS:
        try:
            backend_enum = AttentionBackendName(backend_name)
            if backend_enum in _AttentionBackendRegistry._backends:
                _check_attention_backend_requirements(backend_enum)
                available.append(backend_name)
        except Exception:
            continue
    _AVAILABLE_BACKENDS = available
    return _AVAILABLE_BACKENDS


def _get_optimal_backend() -> str | None:
    """获取当前环境下的最优后端（按推荐优先级返回第一个可用的）。"""
    available = _probe_available_backends()
    return available[0] if available else None


def hot_path_status() -> dict:
    """热子核落档自证：当前机器上 MiniMaxH3 的注意力后端优化状态。"""
    pip_ok, _pip_why = sage_backend_available()
    ck_ok, _ck_why = int8_attention_available()
    return {
        "off_env": _HOT_PATH_OFF,
        "recommended_backends": _RECOMMENDED_BACKENDS,
        "available_backends": _probe_available_backends(),
        "optimal_backend": _get_optimal_backend(),
        # pi-H3 可选注意力档（sage / sol）的探测结果（manifest 透出同源）：
        # sage = pip 可选增强路径 OR comfy_kitchen int8 兜底核，任一在位即可用；
        # sol = comfy_kitchen sol_attn 核（不再看 lakonlab）
        "sage": pip_ok or ck_ok,
        "sage_kernel": "pip" if pip_ok else ("comfy_kitchen" if ck_ok else None),
        "sol": sol_available()[0],
    }


# ================= pi-H3 注意力档（sage / sol，封装住 parts/h3/attn.py） =================
# flex = 原生最优后端（上面热子核的 cuDNN 优先，默认档）；
# sage = INT8 稠密 SDPA，双核路径（环境探测决定，hot_path_status 自证）：
#        pip `sageattention>=2.1.1`（可选增强）在位 -> diffusers 原生 sage 后端（模型侧零改动，
#        `attention_backend("sage")` 上下文切）；缺席 -> comfy_kitchen `int8_attention`
#        （装载期换引擎自有处理器，零额外安装）；
# sol  = comfy_kitchen `sol_attn` 块稀疏（arXiv 2607.24027）：装载期给 blocks[2:] 换引擎自有
#        处理器（pi-H3 模型卡配方），条件前缀行走 sink 精确通道；不再依赖 lakonlab。
# 两档都只依赖 comfy-kitchen（钉版硬依赖）：Windows 无需新装包；pip sageattention 是可选增强。
# 环境缺档 = manifest 不透出（attn_probe 过滤）；
# 显式请求 = 显式拒 `attn_unsupported`（validate_request + load_assets 两道执法），不静默回退 dense。

def _sage_kernel():
    """sage 档走哪条核路径（权威探测）：'pip' / 'comfy_kitchen' / None（两路都不可用）。

    pip 路径优先（模型侧零改动、既有已验行为）；comfy_kitchen int8 核是零额外安装的兜底。"""
    if sage_backend_available()[0]:
        return "pip"
    if int8_attention_available()[0]:
        return "comfy_kitchen"
    return None


def lora_reserve_mib(lora_reqs):
    """LoRA 在 partial residency 下的额外显存预留（MiB）。

    LoRA 在 `apply_loras` 里才注入，核心的驻留门禁算不到它；bypass 档权重留在卡上，
    不把这部分从常驻块预算里扣掉，就会在 768x1344 + 8 步这类贴顶形状 OOM。按文件
    字节保守估（读不到就按 1 GiB/条），再加 512 MiB 旁路/激活余量。
    """
    if not lora_reqs:
        return 0
    total = 0
    for entry in lora_reqs:
        path = entry.get("path") if isinstance(entry, dict) else entry
        try:
            size = Path(str(path)).stat().st_size
            total += (size + (1 << 20) - 1) >> 20
        except (OSError, TypeError, ValueError):
            total += 1024
    return total + 512


def _attn_mode_available(mode):
    """attn 档环境探测（manifest 透出过滤，便宜检查不触发重 import）：flex 恒可用。"""
    if mode == "flex":
        return True
    if mode == "flex_fused":
        return fused_available()[0]
    if mode == "sage":
        # pip 可选增强路径 OR comfy_kitchen int8 兜底核——任一在位即档可用
        return sage_package_available()[0] or int8_attention_available()[0]
    if mode == "sol":
        return sol_available()[0]
    return False


def _check_attn_available(attn):
    """请求侧权威执法（validate_request + load_assets 共用）：flex_fused = comfy_kitchen
    融合核 + CUDA；sage = pip 路径（diffusers 权威检查，装了但 import 失败 / 版本过老也抓）
    OR comfy_kitchen int8 核，任一可用即放行；sol = comfy_kitchen sol_attn 核。
    不可用 = 显式拒，不静默回退。"""
    if attn == "flex_fused":
        ok, reason = fused_available()
        if not ok:
            raise EngineError("attn_unsupported", f"flex_fused attention 不可用：{reason}",
                              details={"attn": "flex_fused", "reason": reason})
        return
    if attn == "sage":
        if _sage_kernel() is not None:
            return
        _, pip_why = sage_backend_available()
        _, ck_why = int8_attention_available()
        raise EngineError("attn_unsupported",
                          f"sage attention 不可用：pip 路径 {pip_why}；comfy_kitchen {ck_why}",
                          details={"attn": "sage", "pip_reason": pip_why, "ck_reason": ck_why})
    elif attn == "sol":
        ok, reason = sol_available()
        if not ok:
            raise EngineError("attn_unsupported", f"sol attention 不可用：{reason}",
                              details={"attn": "sol", "reason": reason})


def _resolve_attn_backend(attn):
    """attn 档 -> diffusers 后端名（None = 不进上下文：默认派发，或装载期已换引擎处理器）。

    `NEOLAB_MINIMAX_ATTN` 强制指定（测试位，不进请求契约）：设了就覆盖请求档。
    sage 档：pip 路径 -> "sage"（上下文切后端）；pip 缺席而 comfy_kitchen int8 可用 ->
    None（int8 处理器装载期已换，注意力不走 dispatch）。两路都不可用 = 显式拒
    （环境变量强制也跑不了不可用的档，执法同 validate）。
    """
    forced = os.environ.get("NEOLAB_MINIMAX_ATTN", "").strip().lower()
    if forced:
        attn = forced
    if attn == "sage":
        kernel = _sage_kernel()
        if kernel == "pip":
            return "sage"
        if kernel == "comfy_kitchen":
            return None
        _, pip_why = sage_backend_available()
        _, ck_why = int8_attention_available()
        raise EngineError("attn_unsupported",
                          f"sage attention 不可用：pip 路径 {pip_why}；comfy_kitchen {ck_why}",
                          details={"attn": "sage"})
    return _get_optimal_backend()


# `build_packed_sequence` 的 audio_channels 是**声道数**（打包成 channel-major 行表），不是 32 潜变量通道。
# 传 32 会让 audio_indices 长度 = num_audio*32，与音频流真实行数 num_audio*2 差 16 倍。
AUDIO_PACK_CHANNELS = 2
# 出片容器的采样率 = audio VAE 的原生采样率（官方 `components.audio_sampling_rate`）。
# 用 44100 写 32000 Hz 波形会把音轨拉快 1.378 倍。
AUDIO_SAMPLE_RATE_DEFAULT = 32000
VIDEO_CHANNELS = 24
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
ANCHOR_ENCODE_SEED = 42          # 官方：锚点编码的 generator 固定 seed 42
EMBEDS_CACHE = Path("reports") / "embeds"
# 视频 VAE 默认吃 int8 码制那发（2.95GB 文件 vs fp16 4.85GB），**码直挂 int8 GEMM**：
# `parts/h3/vae.py:load_video_vae` 走 `iter_entries` + `attach_qt`，36 个 transformer 块的
# to_qkv/to_out/w1/w2（144 条 2D 权重）保持 int8 码直接前向，不再 CPU 反量化成 fp16；
# conv/norm 等非量化项照常 fp16。int8 档常驻 ~2.4GB（vs fp16 4.85GB），装载免反量化。
# 要 fp16 原文件在「视频 VAE」行显式选（那发走 plain 注入，无量化码）。
VIDEO_VAE_FILE = "minimax_h3_video_vae_int8_convrot.safetensors"


def video_vae_default():
    """缺省视频 VAE 的绝对路径：家族层经 `registry.MODEL_ROOT` 解析相对名（R6：零件/家族
    不自带盘符路径；调用期解析，`set_model_root` 显式覆盖后跟着走）。"""
    from neolab.core import registry
    return str(registry.MODEL_ROOT / "vae" / VIDEO_VAE_FILE)
# 剪枝版把时间嵌入 MLP 换成查表（`adaln_t_table` [table_size, rank-8]）：`dit.load_transformer`
# 按 header 事实判定后走 pruned 骨架（parts/h3/pruned.py），查表按 fp32 单独落 buffer；
# keymap 仍把它映射 None + 白名单放行（消费与跳过是两本账）。
# 门压缩的 `to_gate_compress`（fasth3 一类）骨架无对应支，仍显式拒。
PRUNED_ALLOWED = {"adaln_t_table"}


def detect(keys):
    """根键签名：双流投影 + 双流输出头（图像家族没有 audio_patch_proj）。"""
    return ("video_patch_proj.weight" in keys and "audio_patch_proj.weight" in keys
            and "final_layer.video_out.weight" in keys
            and any(k.startswith("blocks.") for k in keys))


def unmapped_variant_keys(pruned):
    """装载侧「骨架无家可归」的键里，扣掉已验白名单后还剩什么。

    非空 = 这发权重带标准骨架没有的一整支（真机 `MiniMaxH3/turbo/fasth3_omniref_8step_pruned_int8_convrot`
    每块多一条 `attn.to_gate_compress`）：装载它等于跑一个缺这一支的模型，必须显式拒绝。
    """
    return sorted(set(pruned) - PRUNED_ALLOWED)


def cfg_from_header(shapes):
    """骨架参数反解：投影权重 = [hidden, channels*patch]，通道数从入参维除掉 patch 得到。

    `condition_proj` 是 ref2va/fl2va 的条件投影槽（M8 的视觉塔输出要挂这里）；纯 t2va 权重没有它。
    """
    blocks = {k.split(".")[1] for k in shapes if k.startswith("blocks.")}
    vproj = shapes.get("video_patch_proj.weight")
    aproj = shapes.get("audio_patch_proj.weight")
    patch = PATCH[0] * PATCH[1] * PATCH[2]
    return {"video_channels": int(vproj[1]) // patch,
            "audio_channels": int(aproj[1]),
            "layers": len(blocks),
            "hidden_size": int(vproj[0]),
            "video_in_features": int(vproj[1]),
            "audio_in_features": int(aproj[1]),
            "has_condition_proj": "condition_proj.weight" in shapes}


def variant_of(path):
    """dit 文件名 -> 训练变体（fl2va / ref2va / hybrid / unknown）。

    header 结构上三者同骨架、无法区分；文件名是唯一可用的能力声明。锚点条件行是 fl2va 的
    训练目标，ref2va 的条件槽（condition_proj）属 M8 全参考——拿 ref2va 跑锚点不会报错，
    但锚点不生效，所以这里必须按文件名显式判一遍，不做"看起来变了"的静默降级。
    """
    name = Path(path).name.lower()
    fl, ref = "fl2va" in name, "ref2va" in name
    if fl and ref:
        return "hybrid"
    if fl:
        return "fl2va"
    if ref:
        return "ref2va"
    return "unknown"


# ---------------- 蒸馏 adapter 配对（pi-H3 一类；核心 validate_video 末尾调 validate_request） ----------------

# 调度词表常量与配对规则住插件模块：pi_flow/adapter 面 = `minimaxh3_adapter.py`、
# VDN stage-dmd 面 = `minimaxh3_vdn.py`（插件专属代码分离，2026-12-09）——本文件只
# import 接线；PI_FLOW_STEPS 供 SamplingSpec 步数档透出（manifest 同源）。


def _check_continuation_route(req, v):
    """continuation 路线校验（plan §10.3 D7 / §10.4 Phase 2 item 1）：装载前显式拒。

    · pi_flow 少步蒸馏格 v1 未接通（D7：实测验收后再开）；
    · 段必须在 overlap 窗口外留有新内容（lt > 7 ⇔ frames >= 39，否则段输出 = 空帧）。
    记录存在性/几何/身份校验在 `prepare_streams`（要读 store 与装载期指纹，晚于本钩子）。
    """
    if not str(getattr(req, "continue_from", "") or "").strip():
        return
    if str(req.scheduler) == "pi_flow":
        raise EngineError("continuation_unsupported",
                          "continuation 链 v1 未接通 pi_flow 少步蒸馏格（D7：显式拒，"
                          "实测验收后再开）；请用 scheduler=simple")
    if int(v["grid"][0]) <= CONTINUATION_OVERLAP_LATENT_FRAMES:
        raise EngineError("frames_invalid",
                          f"continuation 段 frames={req.frames} 在 overlap 窗口外没有新内容"
                          f"（潜帧 {int(v['grid'][0])} <= {CONTINUATION_OVERLAP_LATENT_FRAMES}，"
                          f"段输出将是空帧；最小 39）")


def check_two_pass_route(req, v):
    """two-pass 路线校验（plan §2/§3）：装载前显式拒。

    v1 窄面：scheduler=simple、首遍步数 = 声明 first_pass_steps、目标画布 %64==0
    （首遍 = 目标/2，32 对齐自动满足）、无视频/音频参考（音频条件行首遍原样携带，
    n_cond_a 必须为 0）、continuation 未接通（显式拒，不静默跑单遍）。
    """
    if not bool(getattr(req, "two_pass", False)):
        return
    tp = dict(MINIMAXH3.video_sampling.get("two_pass") or {})
    if str(req.scheduler) != "simple":
        raise EngineError("request_invalid",
                          f"two_pass v1 only accepts scheduler=simple (got {req.scheduler!r})")
    if int(req.steps) != int(tp.get("first_pass_steps", 8)):
        raise EngineError("request_invalid",
                          f"two_pass v1 first-pass steps fixed at {tp.get('first_pass_steps', 8)} "
                          f"(got {req.steps})")
    if int(req.width) % 64 or int(req.height) % 64:
        raise EngineError("request_invalid",
                          f"two_pass v1 requires target width/height both %64==0 "
                          f"(got {req.width}x{req.height}; first pass = target/2, 32-aligned)")
    if req.ref_videos or req.ref_audios:
        raise EngineError("capability_unsupported",
                          "two_pass v1 does not accept video/audio references "
                          "(first-pass audio rows carry as-is; n_cond_a must be 0)")
    if str(getattr(req, "continue_from", "") or "").strip():
        raise EngineError("capability_unsupported",
                          "two_pass v1 is not wired to continuation chains")


def validate_request(req, v):
    """配对校验（装载前调用——拒绝不白装几十 GB 权重）。

    通用入口：`validate_plugins` 按声明序迭代 plugins 表、逐插件调 `check` 钩子——
    请求面规则全住插件模块（VDN 契约/互斥 = `minimaxh3_vdn.py`，pi-H3 调度/步数/
    pruned 基座/D7 = `minimaxh3_adapter.py`），本文件只注入家族知识（dit 默认名 +
    variant_of）。新增插件面 = 声明一枚带 check 的 PluginSpec，这里零改动。

    声明序 = 校验序：vdn_stage 在前（与 adapter 互斥——两者都给时先报 VDN 的配对错，
    与历史错误优先级一致；两者互斥，apply/release 次序不可观测）。
    """
    models = dict(req.models or {})
    dit_default = next((r.default for r in MINIMAXH3.roles if r.role == "dit"), "")
    validate_plugins(MINIMAXH3, req, v, models, dit_default=dit_default,
                     variant_of=variant_of)
    _check_continuation_route(req, v)
    check_two_pass_route(req, v)
    # attn 档环境执法（sage/sol 可选依赖；词表外的档核心 schema 已拒，这里拒"词表内但环境不可用"）
    _check_attn_available(str(getattr(req, "attn", "")) or default_attn_for(MINIMAXH3))



# ---------------- 装载（G2 门：量化直挂 + 常驻字节 + 分阶段角色集） ----------------

# ---- 足迹感知流式余量（驻留快路门禁，2026-12-10 首标定 / 2026-12-11 复标定）----
# 驻留判据：est(整副 int8 权重) + margin > 可用显存 → 流式。margin = 采样期驻留余量
# （激活瞬态随 token 数线性 + 段取整头寸），token 模型 = latent_t × 每 latent 帧 patch 格。
# 形状缺失（预装载/非请求路径）→ None = 核心默认余量（保守流式，宁可早流式）。
# 头寸 = 采样期非权重开销的实测量 + 安全系数。2026-12-10 深夜卡净复测翻案
# （reports/scratch/verify_resident_retest.py → perf/h3_resident_retest_20261210-221248.json）：
# 驻留实测 peak_bytes 20,386 MiB = 权重 19,998 + 真开销 ~388（另有 reserved 碎片 ~500、
# CUDA context 在分配器外）；此前"非权重开销 3,134 MiB"出自 nvidia-smi 峰值（23,132 − 19,998），
# 而 nvidia-smi 在 Windows 虚高（同日对照：Studio 空载时 nvidia-smi used 5,292 vs
# mem_get_info used 1,788）。当时的 WDDM 溢页元凶是**并发抢显存**，不是驻留在 24G 装不下。
# 头寸 4,096 → **2,048**（用户决策 2026-12-10）：干净 24G 卡（可用 22,839）
# 小足迹（480x256x56 / 2,040 token）19,998 + 2,048 + 瞬态 685 = 22,731 ≤ 可用 → 仍自动开驻留；
# 并发服务上卡时决策时刻可用显存下降，门禁自动降档流式（溢页只慢不改数值；
# 决策后才起竞争仍可能溢页，是放宽的已接受代价）。≥32G 卡照常自动驻留。
_DIT_RESIDENT_HEADROOM_MIB = 1024
# 标定口径修正（2026-12-11）：12-10 的斜率读的是**步后快照 allocated − dit_load**——流式下
# 步后权重已回宿主、激活已释放，A 只剩 1-14 MiB，把 37k token 的真实采样池记成 14 MiB
# （约 1000 倍低估）。门禁因此在 768x1344x124/20 步上放行驻留：19.53 GiB int8 权重 + 激活
# 超出 24G 卡，Windows WDDM 溢页 6.3 GB 进共享内存，第一步 11 分钟（Studio 表现为一直
# 停在「装载」）。正确口径 = 采样期 **reserved 高水位**（本机实测：流式 18,870 token →
# 4.81 GiB、37,296 token → 8.93 GiB；驻留 2,040 token → 权重外 +0.48 GiB），斜率 224
# MiB/ktoken 与三点均吻合（±10%），沿用同口径安全系数 1.5。证据：
# reports/perf/h3_resident_gate_20261210-212311.json + 2026-12-11 流式探针（768x1344x124/
# 4 步：每步 14.6 s、采样 reserved 8.93 GiB）。
_DIT_TRANSIENT_SLOPE_MIB_PER_KTOK = 224.0
_DIT_TRANSIENT_SAFETY = 1.0
# 线性外推保护：驻留只在实测最大足迹（37,296 token）的 4 倍内成立；越界 = 显式流式
# （margin 永不可满足），不赌超线性区。
_DIT_RESIDENT_TOKEN_CAP = 150_000
_DIT_NEVER_RESIDENT_MIB = 10 ** 9


def _h3_sampling_tokens(frames, height, width):
    latent_t = 5 * ((frames - 5) // 17) + 2
    return latent_t * (height // 16) * (width // 16) // 4


def _h3_transient_mib(options):
    """形状感知瞬态项（MiB，`FamilySpec.budget_transient_mib` 钩子）：采样瞬态 = ktoken ×
    斜率 × 安全系数（与流式余量钩子同一线性模型，2026-12-11 按 reserved 高水位复标定）。形状缺失 →
    None（核心回退 0：档基准自足）。这里**没有**越界哨兵——advisory 永是提醒不是门槛，
    越界线性外推只影响预估值；"永不驻留"哨兵归 `_h3_stream_margin`（驻留门禁可以
    永不满足，预估不行）。"""
    opts = options or {}
    frames = int(opts.get("frames") or 0)
    height = int(opts.get("height") or 0)
    width = int(opts.get("width") or 0)
    if not frames or not height or not width:
        return None
    tokens = _h3_sampling_tokens(frames, height, width)
    return int(_DIT_TRANSIENT_SLOPE_MIB_PER_KTOK * (tokens / 1e3) * _DIT_TRANSIENT_SAFETY)


def _h3_stream_margin(role, options):
    if role != "dit":
        return None
    opts = options or {}
    frames = int(opts.get("frames") or 0)
    height = int(opts.get("height") or 0)
    width = int(opts.get("width") or 0)
    if not frames or not height or not width:
        return None
    tokens = _h3_sampling_tokens(frames, height, width)
    if tokens > _DIT_RESIDENT_TOKEN_CAP:
        return _DIT_NEVER_RESIDENT_MIB
    return _DIT_RESIDENT_HEADROOM_MIB + (_h3_transient_mib(options) or 0)


def _resolve_plato_key(value):
    """plato_key 路径解析：绝对路径 > CWD 相对 > 模型根相对 > 模型根 plato_keys/ 子目录找裸名。

    找不到显式拒并列出全部候选（不猜、不静默退回目标塔）。模型根唯一真源 = registry.MODEL_ROOT。
    """
    from neolab.core import registry

    p = Path(str(value))
    if p.is_absolute():
        candidates = [p]
    else:
        candidates = [Path.cwd() / p, registry.MODEL_ROOT / p,
                      registry.MODEL_ROOT / "plato_keys" / p.name]
    for c in candidates:
        if c.is_file():
            return c
    raise EngineError("plato_key_missing",
                      f"plato_key 文件找不到（候选：{'、'.join(str(c) for c in candidates)}）")


def _load_te_donor(tok, plato_key_value, te_path, device, dtype):
    """Plato Keys donor 分支：装 key 元数据记录的小号 donor 塔，代替 32B 目标塔。

    key 是标定产物（`tools/calibrate_plato_key.py`，账目见 docs/plato_keys.md）：元数据里记录
    donor 路径，**可分发口径**解析（相对 = 当前模型根相对、绝对 = 原样；不在就显式拒，不猜不抄）。donor 整模（visual + language_model，bf16
    反量化 ~17.5 GiB host 常驻）与目标塔同一流式档（attach_te_streaming）；assets 身份字段
    （te_path/te_layer/te_vision/te_quant）全部换 donor 身份 —— text_embeds/_ref_presentation
    两个消费者不改道就走 donor，投影由它们在 encode 后按 assets["plato"] 补（tag 路由）。

    执法闸（都在重载装载之前/之后立刻做，不合显式拒）：key schema 只认 ridge；donor 塔
    patchify 几何必须与目标塔全同（标定的行对齐前提，目标塔只读 header 不装权重）；key 的
    d_source 必须与 donor hidden 一致（key 与 donor 不是同一发 = 拒）。
    """
    key_file = _resolve_plato_key(plato_key_value)
    key = load_plato_key(key_file)
    schema = str(key.get("schema") or SCHEMA_RIDGE)
    if schema != SCHEMA_RIDGE:
        raise EngineError("plato_key_invalid",
                          f"plato key（{key_file.name}）schema={schema!r} 不验收 —— 本引擎只走 "
                          f"ridge（procrustes 是后续面，口径见 parts/h3/plato.py）")
    from neolab.core import registry
    donor_raw = str((key.get("metadata") or {}).get("donor") or "").strip()
    donor_path = resolve_meta_path(donor_raw, registry.MODEL_ROOT)
    if donor_path is None:
        raise EngineError("plato_donor_missing",
                          f"plato key（{key_file.name}）元数据 donor（{donor_raw!r}）在本机找不到："
                          f"相对按模型根（{registry.MODEL_ROOT}）解析、绝对原样 —— key 若是在"
                          f"别的机器/根下标的，把件放到记录处或重标（tools/calibrate_plato_key.py）")
    check_vision_geometry(vision_cfg_from_path(str(te_path)), donor_vision_cfg(donor_path))
    # donor 件本来就是 int8_convrot —— 码直挂，与目标塔同档，不反量化。
    donor, dstats = load_donor_full(donor_path, device="cpu", dtype=dtype)
    # 与目标塔同一流式档：donor 权重常驻宿主，逐层上卡前向、算完回 CPU。缺这一手，
    # `encode_presentation` 把 embed_tokens/rotary/norm 搬上卡而后层权重留在宿主
    # = cuda/cpu 混device 显式炸（真机实测）。
    attach_te_streaming(donor, device=device, buffer_device="cpu")
    d_key = int(key["weight"].shape[1])
    if d_key != int(dstats["d_source"]):
        raise EngineError("plato_key_invalid",
                          f"plato key d_source {d_key} != donor hidden {dstats['d_source']}"
                          f"（key 与 donor 不是同一发）")
    return ({"tokenizer": tok, "te": donor,
             "te_vision": donor_vision_cfg(donor_path),
             # embeds 缓存的 TE 身份：哪座 donor / 什么 dtype / 第几层 + key 文件身份
             # （名:大小:mtime —— 原地重标自动作废旧缓存，见 _te_fingerprint）
              "te_path": donor_path, "te_dtype": str(dtype),
              # 档进身份：换档（bf16 标定档 <-> int8 生产档）= hidden 不是同一发能用的东西，
              # embeds 缓存键必须带它，否则跨档读到旧档的嵌入。
              "te_quant": f"donor-{dstats.get('quant', 'bf16')}",
             "te_layer": int(dstats["num_layers"]),
             "plato": key, "plato_path": str(key_file)},
            {"resident_bytes": resident_bytes(donor),
             "file_bytes": Path(donor_path).stat().st_size, "quantized": 0,
             "plato_key": str(key_file), "plato_donor": donor_path,
             "plato_key_bytes": int(key_file.stat().st_size)})


def load_assets(paths, device="cuda", dtype=torch.bfloat16, options=None, roles=None):
    """分阶段装载（显存账）：条件阶段 TE/视频 VAE，采样阶段 DiT，解码阶段双 VAE/TAE/upscaler。"""
    options = dict(options or {})
    roles = tuple(roles) if roles else tuple(r for r in ("te", "video_vae", "audio_vae",
                                                         "dit", "tae", "upscaler") if r in paths)
    # 点名要而盘上无件的角色：`resolve_models` 对可选角色是「跳过不挡」（请求没点名它），
    # 但调用方显式点名（two-pass 精修要 upscaler、解码要 tae）时缺件 must be explicit —
    # 不在这里拦，下面 `paths[role]` 就是裸 KeyError，炸在装载段中段而非入口。
    absent = [r for r in roles if r not in paths]
    if absent:
        raise EngineError(
            "model_not_found",
            f"role(s) {absent} requested but not resolved from the model root "
            f"(optional roles skip silently upstream; this call named them explicitly)",
            details={"roles": absent})
    assets, stats = {}, {}
    if "te" in roles:
        with timing.span(options, "family.load.te"):
            tok = load_tokenizer()
            plato_key = str(options.get("plato_key") or "").strip()
            if plato_key:
                # Plato Keys donor 分支：装 key 元数据记录的小号 donor 塔代替 32B 目标塔
                # （执法闸与身份字段全在 _load_te_donor；会话资产缓存键吃 options 的 plato_key）
                te_assets, te_stats = _load_te_donor(tok, plato_key, paths["te"],
                                                     device=device, dtype=dtype)
                assets.update(te_assets)
                stats["te"] = te_stats
            else:
                # 全条件器（visual + 50 层 language_model）：纯文本腿与锚点腿同一份权重，
                # 视觉塔只 ~0.9GB，常驻开销相对文本塔可忽略，所以无条件装。
                # 装载档默认 int8 码直挂：常驻 ~24 GiB（bf16 反量化档是 ~48 GiB），且装载免掉
                # 24.4B 参数的 CPU 反量化。落档写进 assets（embeds 缓存键吃它）与 stats（metrics 自证）。
                te_quant = str(options.get("te_quant", "int8"))
                te, te_stats = load_te_full(str(paths["te"]), device="cpu", dtype=dtype, quant=te_quant)
                attach_te_streaming(te, device=device, buffer_device="cpu")
                assets.update({"tokenizer": tok, "te": te,
                               "te_vision": vision_cfg_from_path(str(paths["te"])),
                               # embeds 缓存的 TE 身份（哪份权重 / 什么 dtype / 什么装载档 / 第几层）：
                               # 任一变了，缓存里的 hidden 就不是本次能用的东西，键里必须带
                               "te_path": str(paths["te"]), "te_dtype": str(dtype),
                               "te_quant": te_stats["quant"],
                               "te_layer": int(te_meta(str(paths["te"]))["num_hidden_layers"])})
                stats["te"] = {"resident_bytes": resident_bytes(te),
                               "file_bytes": Path(paths["te"]).stat().st_size, "quantized": 1,
                               "te_quant": te_stats["quant"],
                               "te_int8_weights": te_stats["int8_weights"]}
    elif "te_path" not in assets and paths.get("te") and not str(options.get("plato_key") or "").strip():
        # 命中 embeds 缓存跳过 TE 装载时，仍要落 TE 身份（embeds 缓存键靠它，见
        # condition_role_filter）；只读 header，便宜。失败就留空——text_embeds 会显式拒。
        try:
            assets.update(_te_identity(paths, options, dtype))
        except Exception:
            pass
    if "video_vae" in roles:
        with timing.span(options, "family.load.video_vae"):
            vae = load_video_vae(str(paths["video_vae"]), device=device)
            assets["video_vae"] = vae
            # tail 兜底缓存键的编码器身份（te_path 同模式：运行时状态，不是硬编码路径）
            assets["video_vae_path"] = str(paths["video_vae"])
            stats["video_vae"] = {"resident_bytes": resident_bytes(vae),
                                  "file_bytes": Path(paths["video_vae"]).stat().st_size, "quantized": 0}
    if "audio_vae" in roles:
        with timing.span(options, "family.load.audio_vae"):
            avae = load_audio_vae(str(paths["audio_vae"]), device=device)
            assets["audio_vae"] = avae
            assets["audio_vae_path"] = str(paths["audio_vae"])
            stats["audio_vae"] = {"resident_bytes": resident_bytes(avae),
                                  "file_bytes": Path(paths["audio_vae"]).stat().st_size, "quantized": 0}
    if "dit" in roles:
        with timing.span(options, "family.load.dit"):
            quant = str(options.get("quant", "int8"))
            # continuation 记录校验的身份指纹（plan §10.4 Phase 2）：与 §9 Phase 2 的
            # as-loaded 骨架同源（quant.immutability content_fingerprint = header +
            # 4×64 KiB 采样 sha256，读 256 KiB 便宜）。读不出 = 留空（身份校验会显式拒
            # continuation——宁可不能续，不可猜着续）。
            try:
                assets["dit_fingerprint"] = content_fingerprint(str(paths["dit"]))
            except (OSError, ValueError):
                assets["dit_fingerprint"] = None
            # 装载档 = 家族 quant_formats：int8/int4/w4a8/w6a8/nvfp4 = 码直挂 GEMM；
            # bf16 = 无码制事实的 plain 件专属档（有码件请求它由 registry 显式拒）。
            # 码制事实由 `registry.check_role_quant` 按 header 执法，装载器不嗅探文件名。
            quantized = quant != "bf16"
            if quant == "nvfp4" and not nvfp4_supported():
                raise EngineError("quant_unsupported",
                                  "nvfp4 直挂需要 Blackwell（sm_100+）的 fp4 核，本机 GPU 不支持；"
                                  "改 quant=int8/int4 档（需对应码制文件）—— 有码就直挂，"
                                  "不为绕过能力位把码反量化成 bf16")
            if quant in ("int4", "w4a8", "w6a8") and not int4_supported():
                raise EngineError("quant_unsupported",
                                  "int4/w4a8/w6a8 直挂需要 sm_80 起的 int4/int8 分组核（convrot_w4a4 / "
                                  "asym_w4a8_int8 / w6a8_int8），本机 GPU 不支持；"
                                  "改 quant=int8 档（需对应码制文件）—— 有码就直挂，不为绕过能力位把码反量化")
            try:
                model, injected, _missing, pruned = load_transformer(
                    str(paths["dit"]), device="cpu", dtype=dtype, quant=quant, verify=True)
            except ValueError as exc:
                # quantfunc（ComfyUI-QuantFunc 运行时容器）：装载侧显式拒绝，这里换成引擎错误码
                if "quantfunc" in str(exc):
                    raise EngineError("quant_unsupported",
                                      f"{Path(str(paths['dit'])).name} 是 quantfunc 码制"
                                      f"（ComfyUI-QuantFunc 运行时容器），本引擎无该运行时；"
                                      f"请用 int8_convrot / int4_convrot / w4a8 / nvfp4 码制的权重"
                                      f"（{exc}）") from exc
                raise
            # 骨架无家可归的权重键 = 架构变体：显式失败，不许"装得上就跑"（跑了就是少一整支）。
            # 白名单只有一条：剪枝版的 `adaln_t_table` —— 它已被 pruned 骨架消费（fp32 查表
            # buffer，parts/h3/pruned.py），keymap 仍走 None 映射，白名单保留（消费与跳过两本账）。
            extra = unmapped_variant_keys(pruned)
            if extra:
                raise EngineError(
                    "weights_unsupported",
                    f"{Path(str(paths['dit'])).name} 带 {len(extra)} 条骨架没有的权重键"
                    f"（前 3 条：{extra[:3]}）—— 这发是架构变体，本引擎的 MiniMaxH3 骨架没有这一支；"
                    f"装载它等于跑一个缺这一支的模型，显式拒绝",
                    details={"file": Path(str(paths['dit'])).name,
                             "unmapped_keys": extra[:12], "unmapped_total": len(extra)})
            # 安置档由核心门禁落 options["dit_streaming"]；partial residency（2026-12-11）：
            # 量化档一律经 H3QtStreaming 控制器——门禁判整副驻留 = K/52 全开；判流式则按
            # options["dit_resident_budget_mib"]（可用显存 − 家族采样余量）选常驻前缀 K/52。
            # 控制器在每个 job 起点按当前形状 rebalance，K 不跨足迹粘住。
            # root 小块（入口/出口/时间路）始终上卡；bf16 档不做 partial（沿用整副/整流两档）。
            resident = not options.get("dit_streaming")
            lora_reserved_mib = lora_reserve_mib(options.get("lora"))
            block_holders = ("transformer_blocks", "token_refiner", "norm_out")
            for name, child in list(model.named_children()):
                if name in block_holders:
                    continue
                child.to(device)
                if quantized:
                    move_qt_weights(child, device)
            block_total = len(model.transformer_blocks) + 2
            resident_blocks = 0
            if quantized:
                # pin 预算记账（plan §9 Phase 1）：三限额读数端 = core.vram_telemetry
                # .read_pin_limits（families 层注入，R3：parts 不得 import core）。超预算的
                # 被流块不 pin（退 pageable，显式落账，D4）。生产档 pin 峰远未触及限额。
                ctl = attach_qt_streaming(model, device=device, buffer_device="cpu",
                                          pin_budget=PinBudget(limits_reader=read_pin_limits))
                assets["dit_partial"] = ctl
                ctl.lora_reserve_mib = lora_reserved_mib
                if resident:
                    resident_blocks = ctl.set_all_resident()
                else:
                    budget = int(options.get("dit_resident_budget_mib") or 0)
                    if budget > 0:
                        # root / lora 头寸在控制器 rebalance 内部扣——装载与复用两路
                        # 同一口径（2026-12-23 修：此前复用路漏扣，K 跳 43→49 顶卡顶）
                        resident_blocks = ctl.rebalance(budget)
            elif resident:
                for name in block_holders:
                    child = getattr(model, name)
                    for b in (child if isinstance(child, torch.nn.ModuleList) else [child]):
                        b.to(device)
                resident_blocks = block_total
            else:
                attach_block_streaming(model, buffer_device="cpu")
            # attn 档第二道执法 + 处理器施加（pi-H3 flex_fused/sage/sol，parts/h3/attn.py）：
            # validate_request 已在入队前执法过一道，这里兜住不走 validate 的路径（预装载）；
            # sol / sage(comfy_kitchen 路径) / flex_fused 在装载期换引擎自有处理器（模型态改动），
            # 会话缓存键含 attn（不同档的模型不互相复用）；sage(pip 路径) 无装载期动作
            # （后端切换在 predict 上下文）。
            attn = str(options.get("attn") or default_attn_for(MINIMAXH3))
            _check_attn_available(attn)
            attn_kernel = {"flex": "native", "flex_fused": "fused-flex", "sage": "pip-sage",
                           "sol": "comfy_kitchen-sol"}.get(attn, attn)
            if attn == "sol":
                apply_sol_attn(model, device=device)
            elif attn == "sage" and not sage_backend_available()[0]:
                apply_int8_attn(model, device=device)    # pip 缺席 -> comfy_kitchen int8 核路径
                attn_kernel = "comfy_kitchen-int8"
            elif attn == "flex_fused":
                # 融合档（显式参数 attn="flex_fused"）：rms_rope_split_half_ 替换
                # norm_q/k+rope。2026-12-12 真机长序列尚未验收，缺省 flex 不动它。
                apply_fused_attn(model, device=device)
            # LoRA 不在装载期注入（P2 生命周期）：注入只发生在 apply_loras，卸钩只发生在
            # release_loras —— 装载期注入会随会话缓存跨请求残留，下一发 lora=[] 静默继承上一发的 LoRA。
            assets["dit"] = model
            # 训练变体由家族自己报（家族认自己的权重名）：核心只读 assets["variant"] 这一个契约键，
            # 不再按文件名嗅探（变体名是家族知识，核心里出现 fl2va/ref2va = 家族知识漏进核心）。
            assets["variant"] = variant_of(paths["dit"])
            stats["dit"] = {"resident_bytes": resident_bytes(model),
                             "file_bytes": Path(paths["dit"]).stat().st_size,
                             "quantized": 1 if quantized else 0, "injected": len(injected),
                             "quant_mode": quant, "variant": assets["variant"],
                             "attn_kernel": attn_kernel,
                             # partial residency 落账：K/52 常驻、余块逐前向流式；
                             # stream_prefetch = 预取档此刻是否真正生效（流式块够多才开）
                             "resident_blocks": resident_blocks, "total_blocks": block_total,
                             "lora_reserve_mib": lora_reserved_mib,
                             "stream_prefetch": bool(quantized and getattr(ctl, "prefetch_active", False))}
    if "tae" in roles:
        with timing.span(options, "family.load.tae"):
            tae = load_tae(str(paths["tae"]), device=device, dtype=torch.float16)
            assets["tae"] = tae
            stats["tae"] = {"resident_bytes": resident_bytes(tae),
                            "file_bytes": Path(paths["tae"]).stat().st_size, "quantized": 0}
    if "upscaler" in roles:
        with timing.span(options, "family.load.upscaler"):
            up = load_upscaler(str(paths["upscaler"]), device=device, dtype=torch.float16)
            assets["upscaler"] = up
            assets["upscaler_stats"] = latent_stats(device=device, dtype=torch.float16,
                                                    path=str(paths.get("video_vae") or video_vae_default()))
            stats["upscaler"] = {"resident_bytes": resident_bytes(up),
                                 "file_bytes": Path(paths["upscaler"]).stat().st_size, "quantized": 0}
    assets["stats"] = stats
    return assets



# ---------------- 条件（G3 门：只读参照公式，prompt -> 第 50 层未归一化 hidden + 打包布局） --------

def _te_identity(paths, options, dtype):
    """非 donor 的 TE 身份段（哪份权重 / dtype / 装载档 / 取第几层）。

    与 `load_assets` 装载 TE 时写进 `assets` 的值逐字一致；TE **未装载**（命中 embeds 缓存
    跳过装载）时也靠它算出同一把缓存键——装与不装算出的是同一条路径，缓存命中判定才可信。
    """
    return {"te_path": str(paths["te"]), "te_dtype": str(dtype),
            "te_quant": str(options.get("te_quant", "int8")).lower(),
            "te_layer": int(te_meta(str(paths["te"]))["num_hidden_layers"])}


def _te_fingerprint(assets):
    """embeds 缓存的 TE 身份段：哪份 TE 权重、什么 dtype、什么装载档、取第几层 hidden。

    缓存命中会**完全跳过 TE**（省 32B 装载），所以键里必须带 TE 身份：换了 TE 文件、
    换了 dtype、换了装载档（int8 码直挂 vs bf16 反量化）、换了取层，hidden 的生产者就变了，
    复用旧 embeds = 静默错条件。

    Plato Keys donor 分支：te_* 身份段自然是 donor 塔（te_path=donor 件、q=donor、layer=36），
    另加 key 身份段 `|plato=名:大小:mtime` —— 原地重标（同名不同内容）自动作废旧缓存，
    与 TE 身份的「名级」口径不同：key 是标定可再生产物，重标频率高，账要更硬。
    """
    fp = (f"|te={Path(str(assets.get('te_path', '?'))).name}"
          f"|dt={assets.get('te_dtype', '?')}"
          f"|q={assets.get('te_quant', '?')}"
          f"|layer={assets.get('te_layer', '?')}")
    key_path = assets.get("plato_path")
    if key_path:
        st = Path(str(key_path)).stat()
        fp += f"|plato={Path(str(key_path)).name}:{st.st_size}:{int(st.st_mtime)}"
    return fp


def _embeds_cache_path(assets, prompt, anchors, height, width):
    """缓存键含锚点：fl2va 的 presentation 带视觉块，embeds 随锚点图/画布变。

    键里带视觉归一化指纹：归一化常量一改，旧缓存自动失效（否则锚点腿会读到 CLIP 归一化时代的
    脏 embeds，且缓存命中会完全跳过 TE）。
    键里带 TE 身份（权重文件 / dtype / 层）：见 `_te_fingerprint`。
    """
    key = prompt + "|" + "|".join(f"{a}:{p}" for a, p in anchors) + f"|{height}x{width}"
    key += "|vis=" + ",".join(f"{m:.6f}/{s:.6f}" for m, s in zip(VISION_MEAN, VISION_STD))
    key += _te_fingerprint(assets)
    return EMBEDS_CACHE / (hashlib.sha1(key.encode("utf-8")).hexdigest()[:16] + ".pt")


def condition_role_filter(req, paths, options, roles, dtype):
    """命中 embeds 磁盘缓存时不装 32B TE（省 ~11s/次冷启；`families/base.condition_role_filter`）。

    保守边界（宁可不省，不可错）：
      - 无参考（t2va / fl2va 锚点）：`text_embeds` 的缓存键覆盖锚点视觉块，命中即文本嵌入
        可直接读盘，TE 完全不参与；
      - ref2va（带 refs）：`ref_embeds` 是另一把缓存键，保留 TE（这里不催它）；
      - plato donor 塔：身份走 key 元数据（非 `_te_identity`），保留 TE。
    探测失败 / 键不可算 = 原样返回 roles（正确性优先，不因装载优化砸作业）。
    """
    roles = tuple(roles)
    if "te" not in roles:
        return roles
    try:
        if str(options.get("plato_key") or "").strip():
            return roles
        if _ref_specs(req):
            return roles
        ident = _te_identity(paths, options, dtype)
        anchors = tuple((kind, p) for kind, p in
                        (("first", req.first_frame), ("last", req.last_frame)) if str(p).strip())
        if _embeds_cache_path(ident, req.prompt, anchors, req.height, req.width).is_file():
            return tuple(r for r in roles if r != "te")
    except Exception:
        return roles
    return roles


def _apply_plato(assets, hidden, tags):
    """donor 分支投影：assets["plato"] 为 None = 目标塔路直通（no-op，数值逐位同既往）。

    dual key 按 tag 路由：tag==0（视觉块行）走 vision 仿射、其余走文本仿射；纯文本 key 遇
    视觉块（fl2va 锚点 / ref2va 参考）= 显式拒 —— key 只承载它标定语料覆盖的形态，
    不静默投错。ValueError 转 EngineError（用户侧条件，退出码走家族口径）。
    """
    plato = assets.get("plato")
    if plato is None:
        return hidden
    try:
        return apply_plato_key(hidden, plato, tags)
    except ValueError as exc:
        raise EngineError("plato_key_invalid", str(exc)) from exc


def text_embeds(assets, req, device, images):
    """presentation -> (1,N,5120) + 逐行 modality tag + 每张图的像素几何。命中缓存则不装 TE。

    `images` 是 `(kind, path)` 序列，kind ∈ first / last / ref：
      - 空 = t2va（prompt 原文，tag 全 1）；
      - first/last = fl2va 锚点（目标画布几何，`anchor_raw_pixels`）；
      - ref = ref2va 图参考（短边 `REF_IMAGE_SHORT_EDGE`，`reference_pixels`）。
    有视觉块时 presentation = 每图 `"<Picture i>: "` + vision block + prompt，vision block
    整段打 video_tag(0)，与官方 FL2VA / Ref2VA 文本步骤逐条同。
    """
    cache = _embeds_cache_path(assets, req.prompt, images, req.height, req.width)
    if cache.is_file():
        saved = torch.load(cache, map_location="cpu")
        return (saved["embeds"], saved["tags"], "cache",
                [tuple(s) for s in saved.get("shapes", [])])
    if assets.get("te") is None:
        raise EngineError("te_required",
                          f"文本 embedding 缓存缺失（{cache.name}）且 TE 未装载，无法编码 prompt")
    vision = assets["te_vision"]
    # 像素 -> 视觉块 patch 表（几何先算，presentation 的 token 数靠它）
    flats, grids, shapes = [], [], []
    for kind, path in images:
        try:
            px = (reference_pixels(path) if kind == "ref"
                  else anchor_raw_pixels(path, req.height, req.width, kind))
        except ValueError as exc:
            raise EngineError("ref_image_invalid", str(exc)) from exc
        shapes.append((int(px.shape[3]), int(px.shape[4])))
        flat, grid = patchify_image(px, vision)
        flats.append(flat)
        grids.append(grid)
    ids, tags = build_presentation(assets["tokenizer"], req.prompt, grids,
                                   vision["spatial_merge_size"], TEXT_TAG, VIDEO_TAG)
    pixel_values = torch.cat(flats, dim=0) if flats else None
    grid_thw = torch.tensor(grids, dtype=torch.long) if grids else None
    hidden = encode_presentation(assets["te"], assets["tokenizer"], ids, pixel_values, grid_thw,
                                 int(assets["te_layer"]), device, torch.bfloat16)
    hidden = _apply_plato(assets, hidden, tags)
    emb, tag_t = hidden.detach().cpu(), torch.as_tensor(tags, dtype=torch.long)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"embeds": emb, "tags": tag_t, "ids": ids, "shapes": shapes}, cache)
    return emb, tags, "encode", shapes


def _ref_specs(req):
    """请求 -> 有序参考列表（图 -> 视频 -> 音频）。

    契约把三类参考分成三个字段，没有统一的请求顺序；引擎把顺序写死为图、视频、音频，
    presentation 的 `<Picture i>` / `<Video k>` / `<Audio j>` 编号与条件行的 packed 顺序都按它。
    """
    specs = []
    for p in req.ref_images:
        if str(p).strip():
            specs.append({"kind": "image", "path": str(p)})
    for p in req.ref_videos:
        if str(p).strip():
            specs.append({"kind": "video", "path": str(p)})
    for p in req.ref_audios:
        if str(p).strip():
            specs.append({"kind": "audio", "path": str(p)})
    return specs


def _prepare_ref_media(req, specs):
    """解码参考媒体并归一化（图不在这里编码，只留 [0,1] 像素）。

    视频：24fps -> 目标帧数截断 -> `17n+5` -> 自己的 canvas；音轨截断到目标时长。
    音频：截断到目标时长。解码/几何错误抛 ValueError，由 condition 包成显式错误码。
    """
    max_seconds = float(req.frames) / float(req.fps)
    media = []
    for spec in specs:
        kind, path = spec["kind"], spec["path"]
        if kind == "image":
            media.append({"kind": "image", "path": path, "pixels": reference_pixels(path)})
        elif kind == "video":
            frames, fps = decode_video_frames(path)
            # 引擎 24G 验收档：参考视频与目标同画布（官方按参考自己的比例 resolve 到 768 短边；
            # 目标画布 22 帧编码的冷启动峰值已到 21.3 GiB，1344x768 是它的 ~8.4 倍像素）。
            frames = normalize_video_frames(frames, fps, int(req.frames),
                                            canvas=(int(req.height), int(req.width)))
            media.append({"kind": "video", "path": path, "frames": frames,
                          "audio": decode_audio(path, max_seconds=max_seconds)})
        else:
            audio = decode_audio(path, max_seconds=max_seconds)
            if audio is None:
                raise ValueError(f"ref_audio_invalid: 参考音频没有可解码音轨：{path}")
            media.append({"kind": "audio", "path": path, "audio": audio})
    return media


def _ref_latent_shape(item):
    """参考的 VAE latent 形状 `(t, h, w)`：图 = 单帧，视频 = `5n+2` 帧。"""
    if item["kind"] == "image":
        return (1, item["pixels"].shape[3] // 16, item["pixels"].shape[4] // 16)
    return ((item["frames"].shape[0] - 5) // 17 * 5 + 2,
            item["frames"].shape[1] // 16, item["frames"].shape[2] // 16)


def _ref_audio_rows(item):
    """参考音轨的音频条件行数 = `ceil(samples/800) * 2`（audio VAE 的 hop 与双声道）。"""
    waveform = item.get("audio")
    if waveform is None:
        return 0
    return int(math.ceil(waveform.shape[-1] / 800.0)) * 2


def _ref_embeds_cache_path(assets, req, media):
    """参考 presentation 的缓存键：路径/类型/目标帧数 + 视觉归一化指纹 + TE 身份。"""
    key = req.prompt + "|" + "|".join(f"{m['kind']}:{m['path']}" for m in media)
    key += f"|{req.frames}x{req.width}x{req.height}"
    key += "|vis=" + ",".join(f"{m:.6f}/{s:.6f}" for m, s in zip(VISION_MEAN, VISION_STD))
    key += _te_fingerprint(assets)
    return EMBEDS_CACHE / (hashlib.sha1(key.encode("utf-8")).hexdigest()[:16] + ".pt")


def _ref_presentation(assets, req, media, device):
    """ref2va presentation：图块 / 视频 2fps 时间戳块 / 音频纯标签 -> 第 50 层 hidden。

    图与视频的视觉像素按模态分别批给 Qwen3-VL（`pixel_values` / `pixel_values_videos`），
    音频不进条件器。命中缓存则完全不装 TE。
    """
    cache = _ref_embeds_cache_path(assets, req, media)
    if cache.is_file():
        saved = torch.load(cache, map_location="cpu")
        return saved["embeds"], saved["tags"], "cache"
    if assets.get("te") is None:
        raise EngineError("te_required",
                          f"文本 embedding 缓存缺失（{cache.name}）且 TE 未装载，无法编码参考")
    vision = assets["te_vision"]
    merge = int(vision["spatial_merge_size"])
    segments, image_flats, image_grids, video_flats, video_grids = [], [], [], [], []
    for item in media:
        if item["kind"] == "image":
            flat, grid = patchify_image(item["pixels"], vision)
            image_flats.append(flat)
            image_grids.append(grid)
            segments.append({"kind": "image", "tokens": grid[0] * grid[1] * grid[2] // merge ** 2})
        elif item["kind"] == "video":
            sampled, timestamps = sample_video_blocks(item["frames"])
            px = (torch.from_numpy(np.stack(sampled)).permute(3, 0, 1, 2)[None].float() / 255.0)
            flat, grid = patchify_image(px, vision)
            video_flats.append(flat)
            video_grids.append(grid)
            tokens = grid[1] * grid[2] // merge ** 2
            segments.append({"kind": "video", "blocks": [(ts, tokens) for ts in timestamps],
                             "has_audio": item.get("audio") is not None})
        else:
            segments.append({"kind": "audio", "has_audio": True})
    ids, tags = build_ref_presentation(assets["tokenizer"], req.prompt, segments, merge,
                                       TEXT_TAG, VIDEO_TAG)
    pixel_values = torch.cat(image_flats, dim=0) if image_flats else None
    grid_thw = torch.tensor(image_grids, dtype=torch.long) if image_grids else None
    pv_videos = torch.cat(video_flats, dim=0) if video_flats else None
    v_grid = torch.tensor(video_grids, dtype=torch.long) if video_grids else None
    hidden = encode_presentation(assets["te"], assets["tokenizer"], ids, pixel_values, grid_thw,
                                 int(assets["te_layer"]), device, torch.bfloat16,
                                 pixel_values_videos=pv_videos, video_grid_thw=v_grid)
    hidden = _apply_plato(assets, hidden, tags)
    emb, tag_t = hidden.detach().cpu(), torch.as_tensor(tags, dtype=torch.long)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"embeds": emb, "tags": tag_t, "ids": ids}, cache)
    return emb, tags, "encode"


def _ref_layout(media, shapes, audio_rows, lt, lh, lw, num_audio, tags):
    """ref2va 打包布局：直接调官方 `build_ref2va_packed_sequence`（图/视频/音频同一入口）。

    `media` 给参考类型与 `has_audio`；`shapes` 是视觉参考的 latent 形状（按 media 顺序）；
    `audio_rows` 是有音轨参考的音频行数（同样按 media 顺序）。布局只读形状，不编码。
    """
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        MiniMaxH3Ref2VAPrepareLayoutStep)
    from diffusers.modular_pipelines.minimax_h3.references import (
        MiniMaxH3AudioReference, MiniMaxH3ImageReference, MiniMaxH3VideoReference)

    references = []
    for item in media:
        if item["kind"] == "image":
            references.append(MiniMaxH3ImageReference(image=Image.new("RGB", (32, 32))))
        elif item["kind"] == "video":
            audio = torch.zeros(1) if item.get("audio") is not None else None
            references.append(MiniMaxH3VideoReference(
                frames=np.zeros((1, 32, 32, 3), np.uint8), fps=24.0, audio=audio))
        else:
            references.append(MiniMaxH3AudioReference(audio=torch.zeros(2, 10)))
    condition_latents = [torch.empty(1, VIDEO_CHANNELS, *shape) for shape in shapes]
    audio_condition_latents = [torch.empty(rows, AUDIO_CHANNELS) for rows in audio_rows]
    return MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
        torch.as_tensor(tags, dtype=torch.long), references, condition_latents,
        audio_condition_latents, lt, lh, lw, num_audio, PATCH, AUDIO_PACK_CHANNELS,
        AUDIO_TAG, VIDEO_TAG)


# ---------------- 相干性件（plan §10.4 Phase 4：首帧参考 / voice reference / hide-tail） ----------------

# 全片首帧参考：短边缩到 384（scale 不低于 0.5×，LANCZOS）→ PNG base64 进记录；
# 开场人声参考：≤6 s 立体声 PCM16 WAV base64 进记录（ref2va 音频 lane）。两项沿链逐段
# 接力（segment 1 从自身成片取，后续段承上一段记录）—— 全片身份 / 音色 coherence。
# 注入只走 ref2va 参考 lane（fl2va 权重没有参考 lane：跳过注入并落 assets 账，不静默）。
FIRST_FRAME_NOTE = ("\n[continuity] The first frame of the full video is attached as a reference "
                    "image: keep composition, color and characters consistent with it.")
COHERENCE_FF_SHORT_EDGE = 384
COHERENCE_FF_MIN_SCALE = 0.5
COHERENCE_VOICE_SECONDS = 6.0


def _continuation_record_for(req):
    """continue_from -> 记录 dict（None = 无记录：常规作业或断链；调用方显式处置）。"""
    from neolab.core import continuation
    raw = str(getattr(req, "continue_from", "") or "").strip()
    if not raw:
        return None
    if len(raw) == 64 and all(c in "0123456789abcdef" for c in raw):
        return continuation.load_record(raw)
    p = Path(raw)
    if not p.is_file():
        return None
    return continuation.load_record(media_package_id(p))


def _first_frame_png_b64(mp4_path):
    """成片首帧 -> 短边 384 缩（scale 不低于 0.5×）-> PNG base64。"""
    frames, _fps = decode_video_frames(mp4_path)
    img = Image.fromarray(frames[0])
    w, h = img.size
    scale = max(COHERENCE_FF_MIN_SCALE,
                min(1.0, COHERENCE_FF_SHORT_EDGE / float(min(w, h))))
    if scale < 1.0:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _voice_wav_b64(mp4_path):
    """成片头 ≤6 s 音频 -> 立体声 PCM16 WAV base64（无音轨 = None）。"""
    audio = decode_audio(mp4_path, sample_rate=AUDIO_SAMPLE_RATE_DEFAULT,
                         max_seconds=COHERENCE_VOICE_SECONDS)
    if audio is None or audio.shape[1] == 0:
        return None
    samples = audio.detach().cpu().numpy() if isinstance(audio, torch.Tensor) else audio
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")     # (channels, samples)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(int(pcm.shape[0]))
        wf.setsampwidth(2)
        wf.setframerate(AUDIO_SAMPLE_RATE_DEFAULT)
        wf.writeframes(pcm.T.tobytes())                            # 交织 (samples, channels)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _coherence_media(rec, ff, voice):
    """相干性参考落临时文件 + 解码载荷（ref lane 的 media 契约：image=pixels / audio=waveform）。"""
    from neolab.core import continuation
    rdir = continuation.continuation_root() / "refs"
    rdir.mkdir(parents=True, exist_ok=True)
    rid = str((rec or {}).get("record_id") or "chain")
    out = []
    if ff:
        p = rdir / f"{rid}_ff.png"
        p.write_bytes(base64.b64decode(ff))
        out.append({"kind": "image", "path": str(p), "pixels": reference_pixels(str(p))})
    if voice:
        p = rdir / f"{rid}_voice.wav"
        p.write_bytes(base64.b64decode(voice))
        audio = decode_audio(str(p), sample_rate=AUDIO_SAMPLE_RATE_DEFAULT,
                             max_seconds=COHERENCE_VOICE_SECONDS)
        if audio is None:
            raise EngineError("ref_invalid", f"相干性人声参考解码不出音轨：{p}")
        out.append({"kind": "audio", "path": str(p), "audio": audio})
    return out


def condition(assets, req, device, dtype):
    """打包序列：t2va `[text|target]`、fl2va `[text|keyframes|target]`、ref2va `[text|refs|target]`。"""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        MiniMaxH3PrepareLayoutStep,
    )
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
        audio_latent_num_frames,
    )

    # hide-tail（Phase 4 相干性件）：continuation 发多生成一个帧网格单元（17 帧）再丢尾 ——
    # 段末不让模型「跑飞」；采样按 frames+17 走，输出 / 记录尾只取保留区（decode 侧裁）。
    gen_frames = int(req.frames)
    hide_tail = bool(getattr(req, "hide_tail", False))
    is_cont = bool(str(getattr(req, "continue_from", "") or "").strip())
    if hide_tail and is_cont:
        gen_frames = int(req.frames) + HIDE_TAIL_FRAMES
    elif hide_tail:
        assets["hide_tail_ignored"] = "hide-tail 只对 continuation 发有意义，本发忽略"
    # two-pass：condition/prepare_streams 跑首遍画布（目标/2）；精修钩子用
    # req.two_pass=False 重建目标画布条件（embeds 同 prompt 重算即同值）。
    if bool(getattr(req, "two_pass", False)):
        req = dataclasses.replace(req, width=int(req.width) // 2, height=int(req.height) // 2)
    lt, lh, lw = MINIMAXH3.latent.video_grid(gen_frames, req.height, req.width)
    num_audio = audio_latent_num_frames(gen_frames, float(req.fps))
    anchors = tuple((a, p) for a, p in (("first", req.first_frame), ("last", req.last_frame))
                    if str(p).strip())
    ref_specs = _ref_specs(req)
    variant = assets.get("variant", "unknown")
    # 相干性件注入（ref2va lane）：首帧参考 = 图 lane、人声参考 = 音 lane + FIRST_FRAME_NOTE。
    injected: list = []
    note_req = req
    if is_cont:
        rec = _continuation_record_for(req)
        ff = str((rec or {}).get("first_frame_png") or "")
        voice = str((rec or {}).get("voice_wav_b64") or "")
        if ff or voice:
            if variant == "ref2va":
                injected = _coherence_media(rec, ff, voice)
                note_req = dataclasses.replace(
                    req, prompt=str(req.prompt or "") + FIRST_FRAME_NOTE)
            else:
                assets["coherence_skipped"] = (
                    f"weights={variant} lack ref lane（首帧 / 人声参考未注入）")
    if anchors and (ref_specs or injected):
        raise EngineError("capability_unsupported",
                          "首尾帧锚点（fl2va）与全参考（ref2va）是两条独立管线，不能同时请求")
    if anchors and variant == "ref2va":
        raise EngineError(
            "capability_unsupported",
            "首尾帧锚点走 fl2va 的条件行（video VAE 编码 + 0.999 噪声 + 前置行），"
            "当前 dit 是 ref2va 权重；"
            "请用 models.dit=minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    if ref_specs and variant == "fl2va":
        raise EngineError(
            "capability_unsupported",
            "全参考走 ref2va 的条件行（参考 VAE 潜变量 + 视觉塔 presentation），"
            "fl2va 权重只训练了首尾帧锚点；"
            "请用 models.dit=minimax_h3_ref2va_int8_convrot.safetensors")

    if ref_specs or injected:
        try:
            with timing.span(assets, "family.condition.ref_media"):
                media = (_prepare_ref_media(req, ref_specs) if ref_specs else []) + injected
        except ValueError as exc:
            raise EngineError("ref_invalid", str(exc)) from exc
        if not any(m["kind"] in ("image", "video") for m in media):
            raise EngineError("capability_unsupported",
                              "纯音频参考必须伴随至少一张图或一段视频参考（官方校验）")
        shapes = [_ref_latent_shape(m) for m in media if m["kind"] in ("image", "video")]
        audio_rows = [_ref_audio_rows(m) for m in media if _ref_audio_rows(m)]
        with timing.span(assets, "family.condition.ref_presentation"):
            # 相干性件的 FIRST_FRAME_NOTE 走 note_req（prompt 尾挂）；无注入时 note_req is req
            emb, tags, source = _ref_presentation(assets, note_req, media, device)
        with timing.span(assets, "family.condition.layout"):
            position_ids, token_tags, video_idx, audio_idx, text_idx, n_cond_v, n_cond_a = (
                _ref_layout(media, shapes, audio_rows, lt, lh, lw, num_audio, tags))
    else:
        with timing.span(assets, "family.condition.text_embeds"):
            emb, tags, source, _ = text_embeds(assets, req, device, anchors)
        with timing.span(assets, "family.condition.layout"):
            position_ids, token_tags, video_idx, audio_idx, text_idx, n_cond_v, n_cond_a = (
                MiniMaxH3PrepareLayoutStep.build_packed_sequence(
                    torch.as_tensor(tags, dtype=torch.long), lt, lh, lw, num_audio, PATCH,
                    AUDIO_PACK_CHANNELS, AUDIO_TAG, VIDEO_TAG, tuple(a for a, _ in anchors)))
    num_text = int(emb.shape[1])
    return {"embeds": emb, "embeds_source": source, "num_text": num_text,
            "grid": (lt, lh, lw), "num_audio": num_audio,
            "layout": {"position_ids": position_ids.float().to(device),
                       "token_tags": token_tags.to(device),
                       "video_indices": video_idx.to(device),
                       "audio_indices": audio_idx.to(device),
                       "text_indices": text_idx.to(device)},
            "video_indices": video_idx, "audio_indices": audio_idx,
            "n_cond_v": int(n_cond_v), "n_cond_a": int(n_cond_a),
            "anchors": tuple(a for a, _ in anchors),             "ref_specs": ref_specs,
            "ref_media": media if (ref_specs or injected) else [],
            "keyframe_noise": float(req.keyframe_noise),
            "layout_kwargs": None}


# ---------------- 首尾帧锚点（G3 门：几何 -> VAE 编码 -> 0.999 锚点噪声 -> 前置行） ----------------

def anchor_raw_pixels(path, height, width, anchor):
    """锚点图 -> 目标画布 -> 原始像素 [0,1] [1,3,1,H,W]（Qwen3VL 视觉塔自行归一化）。

    首帧 = 等比拉伸填满；尾帧 = 等比放大后中心裁剪。官方 `MiniMaxH3FL2VATextEncoderStep` 把锚点图
    交给 `Qwen3VLProcessor.image_processor`，其归一化是 `(px/255 - 0.5)/0.5`。
    """
    p = Path(path)
    if not p.is_file():
        raise EngineError("anchor_not_found", f"锚点图像不存在：{p}")
    with Image.open(p) as im:
        img = im.convert("RGB")
    iw, ih = img.size
    if iw <= 0 or ih <= 0:
        raise EngineError("anchor_invalid", f"锚点图像尺寸非法：{iw}x{ih}（{p.name}）")
    if anchor == "first":
        out = img.resize((width, height), Image.LANCZOS)
    elif anchor == "last":
        scale = max(width / iw, height / ih)
        sw, sh = max(width, int(round(iw * scale))), max(height, int(round(ih * scale)))
        img = img.resize((sw, sh), Image.LANCZOS)
        x0, y0 = (sw - width) // 2, (sh - height) // 2
        out = img.crop((x0, y0, x0 + width, y0 + height))
    else:
        raise EngineError("anchor_invalid", f"锚点位置只支持 first/last，收到 {anchor!r}")
    arr = torch.from_numpy(np.asarray(out, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return arr.unsqueeze(0).unsqueeze(2)


def anchor_pixels(path, height, width, anchor):
    """锚点图 -> 目标画布 -> [1,3,1,H,W]，值域是 video VAE 的输入约定（ImageNet 归一化的 [0,1] 像素）。

    官方 `encode_vae_condition` 吃的就是 `(px/255 - pixel_mean) / pixel_std`；用 `x*2-1` 编码会让
    锚点潜变量落在训练分布外，锚点不生效。注意这条归一化只属于 video VAE，
    Qwen3VL 视觉塔用的是 0.5/0.5（见 `anchor_raw_pixels`）。
    """
    arr = anchor_raw_pixels(path, height, width, anchor)  # 已是 [1,3,1,H,W]
    mean = torch.tensor(PIXEL_MEAN).view(1, 3, 1, 1, 1)
    std = torch.tensor(PIXEL_STD).view(1, 3, 1, 1, 1)
    return (arr - mean) / std


def _ensure_asset(assets, role):
    """读角色资产：空（被 host_ram 闸整卸逐出）→ 经核心 ensure 缝（`assets[ENSURE_OPTION]`）重读；
    仍空 → None（调用方显式报，不静默回落）。条件阶段的 VAE 在 DiT 装载期可能被让卡逐出，
    锚点 / 参考行在采样期才消费 —— 不经这条缝就拿到 None 显式 `model_required`。"""
    value = assets.get(role)
    if value is not None:
        return value
    ensure = assets.get(ENSURE_OPTION)
    if callable(ensure):
        value = ensure(role)
    return value


def anchor_condition_rows(assets, req, cond, gen, device, dtype):
    """锚点 -> 视频条件潜变量行（官方链：seed 42 编码 -> 归一化 -> 0.999 锚点噪声 -> patchify）。

    返回 [n_cond_v, 24*1*2*2] 的扁平行（`patchify_video_latents` 的出口就是 2-D 行表），
    行序 = 请求顺序（first 在前、last 在后）。`gen` 是请求 generator，锚点噪声必须在目标噪声
    **之前**抽完：官方 `PrepareConditionLatentsStep` 排在 `PrepareLatentsStep` 前面，
    抽取顺序是 generator 复现的一部分。
    """
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        patchify_video_latents,
    )

    vae = _ensure_asset(assets, "video_vae")
    if vae is None:
        raise EngineError("model_required", "首尾帧锚点需要 video_vae（请求 models.video_vae）")
    rows = []
    # 官方 `encode_vae_condition` 的像素输入是 fp32（uint8 -> float32/255），VAE 内部再对齐权重 dtype。
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    # prepare 期 VAE 落宿主（同 ref_condition_rows 的设备错配回归）：升卡编码后落回。
    from neolab.quant.mount import module_to_cpu, module_to_device
    module_to_device(vae, device)
    try:
        for anchor in cond["anchors"]:
            path = req.first_frame if anchor == "first" else req.last_frame
            px = anchor_pixels(path, req.height, req.width, anchor).to(device=device, dtype=torch.float32)
            with torch.no_grad():
                # 官方：锚点编码的采样 generator 固定 seed 42，与请求 seed 无关
                enc_gen = torch.Generator(device="cpu").manual_seed(ANCHOR_ENCODE_SEED)
                lat = vae.encode(px).latent_dist.sample(generator=enc_gen)
            # 官方顺序是**先舍入到 float16、再归一化**（`posterior.sample -> to(float16).float().cpu()
            # -> (lat - latents_mean)/latents_std`）。先归一化再舍入会多带 ~11 位尾数，与参照不一致。
            lat = lat.to(torch.float16).float().cpu()
            lat = (lat - mean) / std
            noise = torch.randn(lat.shape, generator=gen)
            t = float(cond["keyframe_noise"])
            # 官方 scale_noise：x_t = t*x0 + (1-t)*noise（t 是 noise_aug 档位，不是 schedule 条目）。
            # 官方 `randn_tensor(..., dtype=torch.float32)` + fp32 condition，条件行全程 fp32。
            lat = lat * t + noise * (1.0 - t)
            rows.append(patchify_video_latents(lat.to(device=device, dtype=torch.float32), PATCH))
    finally:
        module_to_cpu(vae)
    return torch.cat(rows, dim=0)



# ---------------- 双流起点与每步前向（G3/G4 门） ----------------

def ref_condition_rows(assets, media, gen, device, dtype):
    """参考的视觉条件行：图/视频 -> video VAE（seed42）-> fp16 舍入 -> 归一化 -> 0.999 噪声。

    图与视频同一份 `encode_vae_condition` 链；像素先做 ImageNet 归一化（与锚点/官方一致），
    视频是 `17n+5` 帧的一整段编码（VAE 的 temporal chunk 出 `5n+2` latent）。`gen` 只为
    0.999 噪声消费，抽取顺序（按 media 顺序、先视觉后目标）是请求复现的一部分。
    """
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        patchify_video_latents,
    )

    vae = _ensure_asset(assets, "video_vae")
    if vae is None:
        raise EngineError("model_required", "全参考需要 video_vae（请求 models.video_vae）")
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    px_mean = torch.tensor(PIXEL_MEAN).view(1, 3, 1, 1, 1)
    px_std = torch.tensor(PIXEL_STD).view(1, 3, 1, 1, 1)
    t = float(MINIMAXH3.video_sampling["keyframe_noise"])
    rows = []
    # prepare 期 VAE 已被 offload_after_condition 落宿主（驻留重构的潜在回归，libref e2e
    # 实测抓回：像素上卡 / 权重在宿主 = 设备错配）：编码前升卡、编码后落回（驻留账不变，
    # 解码阶段 get_assets 会再升回）。
    from neolab.quant.mount import module_to_cpu, module_to_device
    module_to_device(vae, device)
    try:
        for item in media:
            if item["kind"] == "image":
                px = (item["pixels"] - px_mean) / px_std
            elif item["kind"] == "video":
                px = torch.from_numpy(item["frames"]).permute(3, 0, 1, 2)[None].float() / 255.0
                px = (px - px_mean) / px_std
            else:
                continue
            px = px.to(device=device, dtype=torch.float32)
            with torch.no_grad():
                lat = vae.encode(px).latent_dist.sample(
                    generator=torch.Generator(device="cpu").manual_seed(ANCHOR_ENCODE_SEED))
            lat = lat.to(torch.float16).float().cpu()
            lat = (lat - mean) / std
            noise = torch.randn(lat.shape, generator=gen)
            lat = lat * t + noise * (1.0 - t)
            rows.append(patchify_video_latents(lat.to(device=device, dtype=torch.float32), PATCH))
    finally:
        module_to_cpu(vae)
    return torch.cat(rows, dim=0)


def ref_audio_rows(assets, media, device, dtype):
    """参考音轨 -> 音频条件行（audio VAE 的 `posterior.mode()`，不采样；t=1.0 干净行）。

    立体声两声道是 batch 的两项（channel-major），归一化后 reshape 成 `[latents*2, 32]`，
    与官方 `audio_condition_latents` 同形。音频行不进请求 generator（mode 无随机性）。
    """
    avae = _ensure_asset(assets, "audio_vae")
    if avae is None:
        raise EngineError("model_required", "参考音轨需要 audio_vae（请求 models.audio_vae）")
    mean = torch.tensor(avae.config.latents_mean).view(1, 1, -1)
    std = torch.tensor(avae.config.latents_std).view(1, 1, -1)
    rows = []
    # prepare 期音频 VAE 同样落宿主（同 ref_condition_rows 的设备错配回归）：升卡编码后落回。
    from neolab.quant.mount import module_to_cpu, module_to_device
    module_to_device(avae, device)
    try:
        for item in media:
            waveform = item.get("audio")
            if waveform is None:
                continue
            with torch.no_grad():
                posterior = avae.encode(waveform.to(device)[:, None], return_dict=False)[0]
            lat = posterior.mode().float().cpu().transpose(1, 2)
            lat = (lat - mean) / std
            rows.append(lat.reshape(-1, AUDIO_CHANNELS))
            want = _ref_audio_rows(item)
            if rows[-1].shape[0] != want:
                raise EngineError(
                    "ref_audio_invalid",
                    f"参考音轨行数与布局不符：编码 {rows[-1].shape[0]}，布局 {want}"
                    f"（waveform={tuple(waveform.shape)}）")
    finally:
        module_to_cpu(avae)
    return torch.cat(rows, dim=0) if rows else None


def _is_record_id(raw):
    """continue_from 是记录 id（64-hex 内容寻址）还是成片 mp4 路径。"""
    return len(raw) == 64 and all(c in "0123456789abcdef" for c in raw)


def _resolve_continuation(assets, req, cond, device):
    """load + 校验 continuation 记录，算链时钟接力（plan §10.4 Phase 2 item 2）。

    源解析（D4）：64-hex = 记录 id 原样；否则 = 成片 mp4 路径（算媒体包哈希得 id）。
    无记录 = 显式拒（外部视频续接暂不支持：尾帧兜底已撤——纯尾帧重编码的衔接性
    不足，待参考视频生成方案；只续链上记录）。

    记录路校验（任一不符 = 显式失败）：
      · 记录存在且读得过（`continuation_missing`，store fail-closed）；
      · 几何：同画布（lh,lw）/ 同 fps / 同 overlap 窗口常量 / ticks 放得进本段
        （v1 单画布，D2；`geometry_mismatch`）；
      · 身份：DiT 内容指纹 + quant 档 + 家族 id + 引擎版本——与 §9 Phase 2 不可变件
        同一骨架（`checkpoint_changed`：产 prefix 的权重已不是现在装的这副）；
      · 链：segment+1；frame_origin = 记录 origin + 记录段长 − overlap（接力公式），
        audio_origin = round(frame_origin×40/fps)（与核心 store 的时钟自洽校验同式）。
    返回 ctx：存尾前缀行表（patchify / channel-major，在卡）+ overlap 几何 + packed
    位置（hook 钉时钟用）+ 链（写侧记录携带）。
    """
    from neolab.core import continuation
    from neolab.core.manifest import ENGINE_VERSION
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents

    raw = str(req.continue_from).strip()
    if _is_record_id(raw):
        record_id = raw
        record = continuation.load_record(record_id)
        if record is None:
            raise EngineError("continuation_missing",
                              f"continuation 记录不存在或校验未过（fail-closed）：{record_id}"
                              f"（外部视频续接暂不支持：尾帧兜底已撤，只续链上记录）")
    else:
        path = Path(raw)
        if not path.is_file():
            raise EngineError("continuation_missing", f"continuation 源不存在：{path}")
        record_id = media_package_id(path)
        record = continuation.load_record(record_id)
        if record is None:
            raise EngineError("continuation_missing",
                              f"continuation 源没有链记录：外部视频续接暂不支持"
                              f"（尾帧兜底已撤——衔接性不足，待参考视频生成方案）：{path}")
    geom, chain = record["metadata"]["geometry"], record["metadata"]["chain"]
    ident = record["metadata"]["identity"]
    lt, lh, lw = (int(g) for g in cond["grid"])
    ticks = int(geom.get("audio_overlap_ticks", -1))
    if ([int(g) for g in (geom.get("grid") or [])[1:]] != [lh, lw]
            or int(geom.get("fps", -1)) != int(req.fps)
            or int(geom.get("overlap_latent_frames", -1)) != CONTINUATION_OVERLAP_LATENT_FRAMES
            or int(geom.get("audio_ticks_per_second", -1)) != AUDIO_TICKS_PER_SECOND
            or not 0 < ticks <= int(cond["num_audio"])):
        raise EngineError("geometry_mismatch",
                          f"continuation 记录几何与请求不符：记录 grid={geom.get('grid')} "
                          f"@{geom.get('fps')}fps ticks={geom.get('audio_overlap_ticks')}，"
                          f"请求 grid={list(cond['grid'])} @{req.fps}fps "
                          f"num_audio={cond['num_audio']}（v1 单画布，overlap 窗口常量须一致）")
    fingerprint = assets.get("dit_fingerprint")
    rec_dit = ident.get("dit") or {}
    if (not fingerprint or rec_dit.get("fingerprint") != fingerprint
            or ident.get("quant") != str(req.quant or "")
            or ident.get("family") != MINIMAXH3.id
            or ident.get("engine") != ENGINE_VERSION):
        raise EngineError("checkpoint_changed",
                          "continuation 记录身份与当前会话不符（DiT 内容指纹 / quant 档 / "
                          "家族 / 引擎版本任一）——产前缀的权重已不是现在装载的这副，显式拒")
    segment = int(chain["segment"]) + 1
    frame_origin = (int(chain["frame_origin"]) + int(geom["frames"])
                    - CONTINUATION_OVERLAP_FRAMES)
    audio_origin = int(round(frame_origin * AUDIO_TICKS_PER_SECOND / float(req.fps)))
    n_v, n_a = int(cond["n_cond_v"]), int(cond["n_cond_a"])
    num_audio = int(cond["num_audio"])
    rows_per_frame = (lh // PATCH[1]) * (lw // PATCH[2])
    overlap_rows = CONTINUATION_OVERLAP_LATENT_FRAMES * rows_per_frame
    video_rows = patchify_video_latents(
        record["tensors"]["video_hi"].float().to(device), PATCH)
    audio_rows = (record["tensors"]["audio"].float()
                  .permute(0, 2, 1).to(device))            # (2, ticks, 32)
    layout = cond["layout"]
    ai = layout["audio_indices"]
    return {"record_id": record_id, "source": "record",
            "video_rows": video_rows, "audio_rows": audio_rows,
            "overlap_rows": overlap_rows, "trim_audio_ticks": ticks,
            "trim_frames": CONTINUATION_OVERLAP_FRAMES,
            "n_cond_v": n_v, "n_cond_a": n_a,
            "video_packed": layout["video_indices"][n_v:n_v + overlap_rows],
            "audio_packed": torch.cat([ai[n_a:n_a + ticks],
                                        ai[n_a + num_audio:n_a + num_audio + ticks]]),
            "chain": {"segment": segment, "frame_origin": frame_origin,
                      "audio_origin": audio_origin},
            "dit_fingerprint": fingerprint}


def prepare_streams(assets, req, cond, device, dtype):
    """双流起点：视频行 [n_video_rows, 24*1*2*2] + 音频行 [n_audio_rows, 32]，条件行前置。

    流表示 = `patchify_video_latents` 的出口（2-D 行表），与模型入参 `hidden_states` 同形，
    采样期零 reshape。噪声与已验口径同源：同一个 CPU generator，先锚点条件行，再视频
    [1,24,T,lh,lw]，再音频 [1,32,2,T]（`render_h3.py` 的 parity 腿是无锚点时的后两抽）。
    条件行前置在流头部，采样期由 `predict_streams` 把这几行的速度场置零，
    核心按 sigma 表推进时对它们加 0 —— 与官方"每步丢弃条件行预测"逐位同效。
    """
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        patchify_video_latents,
    )

    lt, lh, lw = cond["grid"]
    gen = torch.Generator(device="cpu").manual_seed(req.seed)
    # continuation（plan §10.4 Phase 2）：load+校验记录、装前缀钉扎 hook（失活时 hook
    # 纯放行——非 continuation 路逐位不变）；非 continuation 发失活上一发残留状态
    # （会话复用零残留）。fail-fast：放在锚点/参考编码之前，拒得早。
    cont = None
    model = assets.get("dit")
    if str(getattr(req, "continue_from", "") or "").strip():
        cont = _resolve_continuation(assets, req, cond, device)
        if model is None:
            raise EngineError("model_required", "continuation 前缀钉扎需要 DiT（hook 挂载点）")
        state = attach_continuation_hook(model)
        state["payload"] = {"n_cond_v": cont["n_cond_v"], "n_cond_a": cont["n_cond_a"],
                            "overlap_rows": cont["overlap_rows"],
                            "audio_ticks": cont["trim_audio_ticks"],
                            "num_audio": int(cond["num_audio"]),
                            "video_rows": cont["video_rows"], "audio_rows": cont["audio_rows"],
                            "video_packed": cont["video_packed"],
                            "audio_packed": cont["audio_packed"]}
        state["active"] = True
    elif model is not None:
        state = model.__dict__.get(CONTINUATION_ATTR)
        if state is not None:
            state["active"] = False
    ref_audio = None
    if cond.get("ref_media"):
        with timing.span(assets, "family.prepare.ref_condition_rows"):
            cond_rows = ref_condition_rows(assets, cond["ref_media"], gen, device, dtype)
        with timing.span(assets, "family.prepare.ref_audio_rows"):
            ref_audio = ref_audio_rows(assets, cond["ref_media"], device, dtype)
    elif cond["anchors"]:
        with timing.span(assets, "family.prepare.anchor_rows"):
            cond_rows = anchor_condition_rows(assets, req, cond, gen, device, dtype)
    else:
        cond_rows = None
    video = patchify_video_latents(
        torch.randn(1, VIDEO_CHANNELS, lt, lh, lw, generator=gen), PATCH).to(device)
    audio = torch.randn(1, AUDIO_CHANNELS, 2, cond["num_audio"], generator=gen)
    audio = audio.permute(0, 2, 3, 1).reshape(-1, AUDIO_CHANNELS).to(device)
    if cond_rows is not None:
        video = torch.cat([cond_rows, video], dim=0)
    if cond["n_cond_a"]:
        prefix = (ref_audio.to(device) if ref_audio is not None
                  else torch.zeros(cond["n_cond_a"], AUDIO_CHANNELS, device=device))
        audio = torch.cat([prefix, audio], dim=0)
    meta = {"grid": cond["grid"], "num_audio": cond["num_audio"],
            "n_cond_v": cond["n_cond_v"], "n_cond_a": cond["n_cond_a"],
            "anchors": list(cond["anchors"]), "refs": list(cond.get("refs") or ()),
            "keyframe_noise": cond["keyframe_noise"],
            "video_rows": int(video.shape[0]), "audio_rows": int(audio.shape[0])}
    if cont is not None:
        # 解码侧凭它做 finish 写回（overlap 行 xs 值随 Euler 漂移，hook 只改模型入参）
        # 与 trim（段输出 = 纯新帧，D5）；写侧记录凭 chain 接力落账。行表很小（~MB 级），
        # 随 meta 走既有约定（save_latents 序列化它无碍）。
        meta["continuation"] = {"record_id": cont["record_id"],
                                "source": cont["source"],
                                "trim_frames": cont["trim_frames"],
                                "trim_audio_ticks": cont["trim_audio_ticks"],
                                "chain": cont["chain"],
                                "overlap_rows": cont["overlap_rows"],
                                "video_rows": cont["video_rows"],
                                "audio_rows": cont["audio_rows"]}
    # 家族内部约定（R1 安全）：meta dict 挂进 cond 同一对象引用——`predict_streams`
    # 把 DWD 末步 features 挂 `cond["_dwd_meta"]["_dwd_features"]`，`decode_video`
    # 从同一对象（res["meta"]）pop（核心不感知）；顺带清上一发的 refiner 暂存
    # （会话复用：这一发不是 DWD = 不得残留，D6 零残留纪律）
    cond["_dwd_meta"] = meta
    clear_stale_dwd_refiner(assets)    # DWD refiner 残留清理（存放约定住 minimaxh3_adapter.py）
    vdn_publish(assets, cond)    # VDN-H3：没挂 vdn_stage = no-op（规则住 minimaxh3_vdn.py）
    return {"streams": [video, audio], "meta": meta}


def predict_streams(assets, xs, step, sigmas, cond, req, device, dtype):
    """一步联合前向：行时间步 -> 模型 -> 速度场取负（官方 x0 = x + (1-t)·v，t = 1-σ）。

    行时间步口径（`MiniMaxH3SetTimestepsStep.build_row_timesteps`）：
      视频目标行 = 1 - σ_v；视频条件行 = max(σ_v, keyframe_noise)；音频目标行 = 1 - σ_a；
      音频条件行 = 1.0（官方把锚点的音频条件钉在"干净端"）。
    条件行的速度场置零 = 官方"条件行不进 scheduler 更新"的等价实现（锚点值逐步恒定）。
    """
    model = assets.get("dit")
    if model is None:
        raise EngineError("model_required", "采样阶段 DiT 未装载")
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        MiniMaxH3SetTimestepsStep,
    )

    sv, sa = float(sigmas[0]), float(sigmas[1])
    # 条件行时间步 = max(1 - σ_v, keyframe_noise)（官方 `timestep` 是 t 约定，首步 1-12 = -11，
    # 所以锚点行恒被钉在 0.999）。传 max(σ_v, ...) 会把锚点行报成 t=12，模型按最大噪声读它。
    unique_ts, ts_indices = MiniMaxH3SetTimestepsStep.build_row_timesteps(
        cond["video_indices"], cond["audio_indices"], cond["n_cond_v"], cond["n_cond_a"],
        cond["num_text"], 1.0 - sv, 1.0 - sa,
        max(1.0 - sv, cond["keyframe_noise"]), 1.0)
    if cond.get("layout_kwargs") is None:
        fwd = set(inspect.signature(model.forward).parameters)
        cond["layout_kwargs"] = {k: v for k, v in cond["layout"].items() if k in fwd}
    # 参照的 streams 是 fp32（`randn_tensor(..., dtype=torch.float32)`），forward 用
    # `get_parameter_dtype(proj_in)` 把激活对齐到 patch 投影的 fp32 参数，投影输出再 cast
    # 到 packed 序列的 bf16。这里直接 `.to(dtype)` 会在进模型前就把 streams 压成 bf16，
    # 参照的 fp32 patchify 输入这一步就丢了。
    # attn 档派发（pi-H3 sage/sol）：sage(pip 路径) -> diffusers sage 后端上下文；
    # sage(comfy_kitchen 路径)/sol/flex -> 不进上下文（sol 的稀疏处理器与 int8 处理器
    # 都已在装载期换上，这里只定未换块的稠密后端）。NEOLAB_MINIMAX_ATTN 可强制指定
    # （测试位）；不可用的档显式拒，不静默回退。
    backend = _resolve_attn_backend(str(getattr(req, "attn", "")) or default_attn_for(MINIMAXH3))
    # sol sink：条件前缀行 = packed 序列连续头部（text + 锚点/参考行；家族内部约定
    # num_text + n_cond_v + n_cond_a），逐发给 sol 处理器算 sink_blocks/sink_q；
    # 非 sol 模型不挂（sol_sink 退出恢复原值，会话复用零残留）。
    sol_rows = None
    if getattr(model, "_neolab_attn", None) == "sol":
        sol_rows = int(cond["num_text"]) + int(cond["n_cond_v"]) + int(cond["n_cond_a"])
    with contextlib.ExitStack() as stack:
        if backend:
            from diffusers.models.attention_dispatch import attention_backend
            stack.enter_context(attention_backend(backend))
        if sol_rows is not None:
            stack.enter_context(sol_sink(sol_rows))
        vp, ap = model(
            hidden_states=xs[0][None].to(device, torch.float32),
            audio_hidden_states=xs[1][None].to(device, torch.float32),
            encoder_hidden_states=cond["embeds"].to(device, dtype),
            timestep=unique_ts.to(device),
            timestep_indices=ts_indices.to(device),
            return_dict=False,
            **cond["layout_kwargs"])
    vp, ap = vp[0], ap[0]
    n_v, n_a = cond["n_cond_v"], cond["n_cond_a"]
    if n_v:
        vp = vp.clone()
        vp[:n_v] = 0.0
    if n_a:
        ap = ap.clone()
        ap[:n_a] = 0.0
    # DWD（末步，计划 T3.2）：捕获钩子已存 norm_out 入参元组（D3）——换算 features
    # 挂 meta（res["meta"] 同对象，decode_video 从它 pop），随即清捕获存储（扣着
    # hidden_states 引用 ~0.4 GiB 不值）；features 留卡到解码（预算：驻留 ~0.4 GiB）。
    # 口径 = 参照 LakonLab loop-denoiser :98/:126-129 + DWD 解码步 :166：
    # dwd_norm_out(全 packed 序列) -> index_select(video_indices) -> 切条件行。
    if step == int(req.steps) - 1 and hasattr(model, "dwd_norm_out"):
        from neolab.parts.h3.adapter import DWD_CAPTURE_ATTR

        capture = model.__dict__.get(DWD_CAPTURE_ATTR) or {}
        inputs = capture.get("inputs")
        meta = cond.get("_dwd_meta")
        if inputs is None or meta is None:
            raise EngineError(
                "dwd_capture_missing",
                "DWD adapter 活跃但末步捕获位 / meta 载体缺失——钩子未挂或已被清，"
                "显式拒（不静默降级）")
        with torch.no_grad():
            hidden_states, temb, timestep_indices = inputs
            feats = model.dwd_norm_out(hidden_states, temb, timestep_indices)
            feats = feats.index_select(1, cond["layout"]["video_indices"])
            meta["_dwd_features"] = feats[:, n_v:].detach()
        capture.pop("inputs", None)
    return [-vp, -ap]


def refine_streams(assets, res, req, v, device, dtype, runner=None):
    """two-pass 精修钩子（capabilities.two_pass）：机制住 parts/h3/two_pass.py。

    首遍流（res["x"]）-> 2x latent 上采样 -> 重噪 -> N 步精修 @目标画布 -> 换流 +
    就地换 res["meta"]（目标画布 meta，解码侧读它）。ref 腿钉扎条件行复用首遍前缀。
    """
    from neolab.parts.h3.two_pass import refine_streams as _refine
    return _refine(assets, res, req, MINIMAXH3, v, device, dtype, runner=runner)



# ---------------- 解码（G3 门：切条件行 -> unpatchify -> 上采样/TAE -> 像素 + 波形） ----------------

def decode_video(assets, xs, req, device, dtype, meta=None):
    """解码：切掉条件行 -> unpatchify -> （latent 上采样）-> 视频 VAE / taeh3 -> 像素 + 波形。

    DWD 变体（pi-H3 1.5 像素精修，计划 D3/D6/D7）：features（末步捕获，predict_streams
    挂 meta 同对象）+ refiner（release_adapters 暂存进 assets——采样阶段 finally 先卸
    adapter，pipeline.py:199）→ Sol 精修解码 → affine RGB codec → [0,1] frames；
    跳过 video VAE / upscale / tae；audio VAE 路径不动。

    返回 {"frames": (3,T,H,W) 值域 [0,1], "waveform": (2,n), "fps", "sample_rate", "meta"}。
    """
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
        audio_latent_num_frames,
    )
    # 2026-12-25 真机账（队列里一成一败交替的 decode_failed）：条件腿的钩子把 VAE
    # 落回宿主（module_to_cpu），解码腿假设它在卡上 —— 输入在卡上、权重在宿主 =
    # RuntimeError 设备不一致。解码前把要用到的件统一升卡（与条件腿对称）。
    from neolab.quant.mount import module_to_device

    # DWD 载体的 pop 必须在**原 meta 对象**上做（res["meta"] 同对象）：核心 latents
    # 存档会序列化它（video.py:186），张量不得入；refiner 从 assets pop 即弃（零残留，
    # 存放约定住 minimaxh3_adapter.py）
    dwd_features = meta.pop("_dwd_features", None) if meta is not None else None
    dwd_refiner = take_dwd_refiner(assets)
    meta = dict(meta or {})
    lt, lh, lw = meta.get("grid") or MINIMAXH3.latent.video_grid(req.frames, req.height, req.width)
    n_cond_v = int(meta.get("n_cond_v", 0))
    n_cond_a = int(meta.get("n_cond_a", 0))
    num_audio = int(meta.get("num_audio") or audio_latent_num_frames(int(req.frames), float(req.fps)))
    cont = meta.get("continuation")
    if cont is not None:
        # finish 写回（D5）：overlap 行的流值随 Euler 漂移（hook 只改模型入参、不碰流），
        # 解码前把存尾前缀写回——进 VAE/DWD 的是干净上下文。音频 channel-major
        # [2, T, 32]：两声道的 overlap ticks 不连续，逐声道写回。
        n_ov = int(cont["overlap_rows"])
        ticks = int(cont["trim_audio_ticks"])
        ar = cont["audio_rows"]                          # (2, ticks, 32)
        xs[0][n_cond_v:n_cond_v + n_ov] = cont["video_rows"]
        xs[1][n_cond_a:n_cond_a + ticks] = ar[0]
        xs[1][n_cond_a + num_audio:n_cond_a + num_audio + ticks] = ar[1]
    video_rows = xs[0][n_cond_v:]                        # [lt*lh/2*lw/2, 24]
    audio_rows = xs[1][n_cond_a:]                        # [num_audio*2, 32]
    out_meta = {"latent_frames": int(lt),
                "video_rows": int(video_rows.shape[0]), "audio_rows": int(audio_rows.shape[0]),
                "n_cond_v": n_cond_v, "n_cond_a": n_cond_a, "upscaled": False, "tae": bool(req.tae)}
    if dwd_features is not None or dwd_refiner is not None:
        # ---- DWD 像素精修解码（替代 video VAE；upscale/tae 已被 validate_request 按 D7 拒） ----
        if dwd_features is None or dwd_refiner is None:
            raise EngineError(
                "dwd_incomplete",
                "DWD 解码半缺（features 或 refiner 其一不在）——显式拒，不静默回退 VAE 解码")
        if float(req.upscale) > 0 or bool(req.tae):
            raise EngineError(
                "request_invalid",
                "DWD 与 upscale/tae 不兼容（validate_request 应已按 D7 拒）——内部不一致，显式拒")
        from neolab.parts.h3.dwd import (RGB_AFFINE_MEAN, RGB_AFFINE_STD,
                                         forward_dwd_pixels, rgb_color_decode)
        token_grid = (lt, lh // 2, lw // 2)
        t0 = time.perf_counter()
        with timing.span(assets, "family.decode.dwd"), torch.no_grad():
            dwd_refiner.to(device)                       # D6：解码分支才上卡
            px = forward_dwd_pixels(dwd_refiner, dwd_features, token_grid)   # (B, 3, F, H, W)
            frames = rgb_color_decode(px.float())       # affine codec → clamp[-1,1] → [0,1]
        if tuple(int(s) for s in px.shape[2:]) != (int(req.frames), int(req.height), int(req.width)):
            raise EngineError(
                "dwd_geometry_mismatch",
                f"DWD 解码几何 {tuple(px.shape)} != 请求 ({req.frames}, {req.height}, "
                f"{req.width})——几何闭环破，显式拒")
        out_meta["dwd"] = {"seconds": round(time.perf_counter() - t0, 3),
                           "token_grid": [int(g) for g in token_grid],
                           "features_shape": list(dwd_features.shape),
                           "pixels_shape": list(px.shape),
                           "rgb_mean": list(RGB_AFFINE_MEAN), "rgb_std": list(RGB_AFFINE_STD)}
    else:
        rows = video_rows.reshape(1, lt, lh // 2, lw // 2, VIDEO_CHANNELS, 1, 2, 2)
        latents = rows.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, VIDEO_CHANNELS, lt, lh, lw)
        out_meta["latent_shape"] = list(latents.shape)
        if float(req.upscale) > 0:
            up = assets.get("upscaler")
            if up is None:
                raise EngineError("model_required", "upscale>0 需要 upscaler（请求 models.upscaler）")
            module_to_device(up, device)
            mean, std = assets["upscaler_stats"]
            size = (lt, int(round(lh * float(req.upscale))), int(round(lw * float(req.upscale))))
            with timing.span(assets, "family.decode.upscale"), torch.no_grad():
                latents = up(latents.to(device, torch.float16), size, mean, std)
            out_meta["upscaled"] = True
            out_meta["latent_shape"] = list(latents.shape)
        if req.tae:
            tae = assets.get("tae")
            if tae is None:
                raise EngineError("model_required", "tae=True 需要 TAE（请求 models.tae）")
            module_to_device(tae, device)
            with timing.span(assets, "family.decode.tae"), torch.no_grad():
                frames = tae_decode(tae, latents.to(device, torch.float16))
            frames = frames.float().clamp(0, 1)
        else:
            vae = assets.get("video_vae")
            if vae is None:
                raise EngineError("model_required", "解码需要 video_vae（请求 models.video_vae）")
            module_to_device(vae, device)
            mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
            std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
            with (timing.span(assets, "family.decode.video_vae"),
                  torch.no_grad(), torch.autocast("cuda", dtype=torch.float16)):
                px = vae.decode(latents.to(device, torch.float16) * std + mean, return_dict=False)[0]
            frames = (px.float()
                      * torch.tensor(PIXEL_STD, device=device).view(1, -1, 1, 1, 1)
                      + torch.tensor(PIXEL_MEAN, device=device).view(1, -1, 1, 1, 1)).clamp(0, 1)
    avae = assets.get("audio_vae")
    if avae is None:
        raise EngineError("model_required", "音轨解码需要 audio_vae（请求 models.audio_vae）")
    module_to_device(avae, device)
    a_mean = torch.tensor(avae.config.latents_mean, device=device).view(1, -1, 1)
    a_std = torch.tensor(avae.config.latents_std, device=device).view(1, -1, 1)
    with timing.span(assets, "family.decode.audio_vae"), torch.no_grad():
        waveform = avae.decode(audio_rows.reshape(2, num_audio, AUDIO_CHANNELS).permute(0, 2, 1)
                               * a_std + a_mean, return_dict=False)[0].float().permute(1, 0, 2)[0]
    sample_rate = int(getattr(avae.config, "sampling_rate", AUDIO_SAMPLE_RATE_DEFAULT))
    out_meta["vae_sampling_rate"] = sample_rate
    out_frames, out_waveform = frames[0], waveform
    if cont is not None:
        # 段输出 = 纯新帧（D5）：裁掉 overlap 窗口（22 像素帧 / ticks 对应样本）；
        # 全片拼接是调用方 / Studio 呈现层的职责。
        tf = int(cont["trim_frames"])
        ta = int(round(ticks * sample_rate / AUDIO_TICKS_PER_SECOND))
        out_frames = out_frames[:, tf:]
        out_waveform = out_waveform[:, ta:]
        # hide-tail（Phase 4 相干性件）：采样按生成帧数走，输出只取保留区 ——
        # 丢尾（生成 - 保留）帧 / 对应样本；非 hide-tail 发 drop = 0，原样。
        kept = int(req.frames) - tf
        drop = int(out_frames.shape[1]) - kept
        if drop > 0:
            out_frames = out_frames[:, :kept]
            keep_samples = int(round(kept * sample_rate / float(req.fps)))
            if keep_samples < out_waveform.shape[1]:
                out_waveform = out_waveform[:, :keep_samples]
        out_meta["continuation"] = {"record_id": cont.get("record_id"),
                                    "source": cont.get("source"),
                                    "chain": cont.get("chain"),
                                    "trim_frames": tf, "trim_audio_samples": ta,
                                    "kept_frames": kept if drop > 0 else None}
    return {"frames": out_frames, "waveform": out_waveform, "fps": int(req.fps),
            "sample_rate": sample_rate, "meta": out_meta}


def _continuation_prev(req, mp4_path):
    """链上一段指针（Phase 4 全片回溯用）：{record_id, mp4}；断链 / 无源 = None。

    continue_from 路径形：mp4 路径原样；记录 id 形：上一段 mp4 路径 = 当前成片目录 /
    上一段记录的 source_id（各段同写一个产物根）。两者都拿不到 = None（全片拼接跳过
    本发：回溯断了宁可不拼，不错拼）。
    """
    from neolab.core import continuation
    from neolab.media.refs import media_package_id
    raw = str(getattr(req, "continue_from", "") or "").strip()
    if not raw:
        return None
    if len(raw) == 64 and all(c in "0123456789abcdef" for c in raw):
        record = continuation.load_record(raw)
        if record is None:
            return None
        cand = Path(mp4_path).parent / str((record.get("metadata") or {}).get("source_id") or "")
        if not cand.is_file() or str(cand) == str(mp4_path):
            return None
        return {"record_id": raw, "mp4": str(cand)}
    path = Path(raw)
    if not path.is_file() or str(path.resolve()) == str(Path(mp4_path).resolve()):
        return None
    return {"record_id": media_package_id(path), "mp4": str(path)}


def save_continuation(assets, req, res, mp4_path, session_info):
    """写侧钩子（plan §10.4 Phase 1 item 2）：视频作业成功后存尾部 continuation 记录。

    尾 = 视频目标行最后 7 潜帧（unpatchify 回 (1,24,7,lh,lw)；模型空间 = 归一化潜变量，
    与流行同口径，Phase 2 钉扎直接可用）+ overlap 音频 ticks（channel-major 行表 ->
    (2,32,ticks)，FreeVideo 同布局）。条件行（锚点/参考前缀）不进记录。内容寻址 id =
    成片媒体包哈希（改名/移动/remux 保 id，重编码失效）。身份骨架与 §9 Phase 2 不可变件
    同源：DiT as-loaded 身份块（`session.info["model_identities"]`）+ quant 档 + 家族 id +
    引擎版本。失败由核心兜住（warning + metrics 落账），不砸作业。
    """
    from neolab.core import continuation
    from neolab.core.manifest import ENGINE_VERSION
    from neolab.media.refs import media_package_id

    meta = res.get("meta") or {}
    grid = meta.get("grid")
    if not grid:
        raise EngineError("continuation_invalid", "continuation 记录缺潜变量网格（meta.grid）")
    lt, lh, lw = (int(g) for g in grid)
    n_cond_v = int(meta.get("n_cond_v", 0))
    n_cond_a = int(meta.get("n_cond_a", 0))
    num_audio = int(meta["num_audio"])
    rows_per_frame = (lh // PATCH[1]) * (lw // PATCH[2])
    tail_rows = CONTINUATION_OVERLAP_LATENT_FRAMES * rows_per_frame
    video_target = res["x"][0][n_cond_v:]
    if int(video_target.shape[0]) < tail_rows:
        raise EngineError(
            "continuation_invalid",
            f"视频目标行 {int(video_target.shape[0])} 不足 overlap 窗口 {tail_rows}")
    # hide-tail 发的目标行含被丢的尾 —— 记录尾只取**保留区**最后 7 潜帧
    # （保留区 = req.frames 帧 = video_grid(req.frames) 个潜帧）。
    kept_lt = MINIMAXH3.latent.video_grid(int(req.frames), int(req.height), int(req.width))[0]
    kept_rows = max(tail_rows, min(kept_lt * rows_per_frame, int(video_target.shape[0])))
    rows = (video_target[kept_rows - tail_rows:kept_rows].detach().float().cpu()
            .reshape(1, CONTINUATION_OVERLAP_LATENT_FRAMES, lh // PATCH[1], lw // PATCH[2],
                     VIDEO_CHANNELS, PATCH[0], PATCH[1], PATCH[2]))
    video_hi = rows.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(
        1, VIDEO_CHANNELS, CONTINUATION_OVERLAP_LATENT_FRAMES * PATCH[0], lh, lw)
    audio_target = (res["x"][1][n_cond_a:].detach().float().cpu()
                    .reshape(2, num_audio, AUDIO_CHANNELS))
    ticks = min(int(round(CONTINUATION_OVERLAP_FRAMES * AUDIO_TICKS_PER_SECOND
                          / float(req.fps))), num_audio)
    # 同上：音频尾取保留区最后 ticks（保留区 ticks = round(frames×40/fps)；非 hide-tail
    # 发 num_audio 就等于它，口径不变）
    kept_ticks = max(ticks, min(int(round(int(req.frames) * AUDIO_TICKS_PER_SECOND
                                          / float(req.fps))), num_audio))
    audio = audio_target[:, kept_ticks - ticks:kept_ticks, :].permute(0, 2, 1).contiguous()
    identity = {
        "dit": (session_info or {}).get("model_identities", {}).get("dit"),
        "quant": str(req.quant or ""),
        "family": MINIMAXH3.id,
        "engine": ENGINE_VERSION,
    }
    record_id = media_package_id(mp4_path)
    # 链上一段指针（Phase 4 全片回溯用）：{record_id, mp4}；回溯断了全片跳过本发。
    prev = _continuation_prev(req, mp4_path)
    # 相干性件（Phase 4）：全片首帧 + 开场人声 —— continuation 发从上一段记录接力，
    # segment 1 从自身成片取；捕获失败 = None（增强件：缺了 = 不注入，不砸作业）。
    ff_b64 = voice_b64 = None
    if prev:
        pre = continuation.load_record(str(prev.get("record_id") or "")) or {}
        pm = pre.get("metadata") or {}
        ff_b64 = pm.get("first_frame_png")
        voice_b64 = pm.get("voice_wav_b64")
    else:
        try:
            ff_b64 = _first_frame_png_b64(mp4_path)
            voice_b64 = _voice_wav_b64(mp4_path)
        except Exception as exc:  # noqa: BLE001 - 增强件落账不砸作业
            assets["coherence_capture_error"] = f"{type(exc).__name__}: {exc}"
    # 链接力（plan §10.4 Phase 2）：continuation 发的记录携带接力后的链时钟
    # （prepare_streams 算好的 segment/frame_origin/audio_origin）；独立作业 = 新链段 1。
    # source 落账（Phase 3）：本发的上下文来自记录还是 tail 兜底——记录是缓存副产物，
    # 但"这条链的上一段是不是兜底来的"必须可查，不当静默事。
    cont_meta = (res.get("meta") or {}).get("continuation") or {}
    chain = dict(cont_meta.get("chain") or {"segment": 1, "frame_origin": 0,
                                             "audio_origin": 0})
    source = str(cont_meta.get("source") or "none")
    path = continuation.save_record(record_id, {"video_hi": video_hi, "audio": audio}, {
        "geometry": {"frames": int(req.frames), "fps": int(req.fps),
                     "height": int(req.height), "width": int(req.width),
                     "grid": [lt, lh, lw], "latent_channels": VIDEO_CHANNELS,
                     "audio_channels": AUDIO_CHANNELS,
                     "overlap_frames": CONTINUATION_OVERLAP_FRAMES,
                     "overlap_latent_frames": CONTINUATION_OVERLAP_LATENT_FRAMES,
                     "audio_ticks_per_second": int(AUDIO_TICKS_PER_SECOND),
                     "audio_overlap_ticks": ticks},
        "chain": chain,
        "identity": identity,
        "tensor_shapes": {"video_hi": list(video_hi.shape), "audio": list(audio.shape)},
        "source_id": Path(mp4_path).name,
        "source": source,
        "prev": prev,
        "first_frame_png": ff_b64,
        "voice_wav_b64": voice_b64,
        "hide_tail": ({"generated_frames": int(req.frames) + HIDE_TAIL_FRAMES,
                       "kept_frames": int(req.frames)}
                      if bool(getattr(req, "hide_tail", False)) and prev else None),
    })
    # 链全片（Phase 4 便利产物）：按链序单趟重编码拼成 <stem>.chain.mp4。失败只落账
    # （返回值 chain_error，核心兜住记 warning），不砸作业 —— 段产物才是正主。
    chain_full, chain_error = None, None
    # 批量故事板：只有最后一镜拼整链全片（中间镜 _chain_full=False，避免 O(N²) 重编码；
    # 单发请求没有这个内部位，默认 True，行为不变）。
    if prev and getattr(req, "_chain_full", True):
        try:
            from neolab.core import concat as concat_mod
            order = continuation.chain_mp4s(str(getattr(req, "continue_from", "") or ""), mp4_path)
            if len(order) > 1:
                out_mp4 = Path(mp4_path).with_suffix(".chain.mp4")
                concat_mod.concat_mp4s(order, out_mp4)
                chain_full = {"mp4": str(out_mp4), "name": out_mp4.name, "segments": len(order)}
        except Exception as exc:  # noqa: BLE001 - 便利产物：失败落账不砸作业
            chain_error = f"{type(exc).__name__}: {exc}"
    return {"id": record_id, "path": str(path),
            "video_hi": list(video_hi.shape), "audio": list(audio.shape),
            "chain_full": chain_full, "chain_error": chain_error}



def apply_loras(assets, req, device, dtype):
    """LoRA 注入（P2 生命周期）：采样前挂前向旁路，采样后由核心调 `release_loras` 还原。

    引擎路径只认 attach（前向旁路：基座 GEMM 逐位不变，低秩支路 bf16 相加）。
    **不认 bake**：bake 永久改权重，与会话缓存复用天然冲突（一发 bake 的权重会留给下一发
    `lora=[]` 的请求），bake 留在 `parts/h3/lora.py` 给离线脚本用。
    """
    model = assets.get("dit")
    specs = list(req.lora or [])
    empty = {"stats": {"targets": 0, "baked": 0, "bypass": 0, "unmapped": [], "forms": {},
                       "entries": []},
             "state": []}
    if not model or not specs:
        return empty
    state, entries = [], []
    bypass, overrides, unmapped = 0, 0, []
    for spec in specs:
        path = str(spec.get("path") if isinstance(spec, dict) else spec)
        scale = float(spec.get("strength", 1.0)) if isinstance(spec, dict) else 1.0
        if not Path(path).is_file():
            # 缺件显式 model_not_found（取件链拿得到可执行的码），不让裸 FileNotFoundError
            # 在采样段炸出来 —— 出厂配对件缺位与用户点名缺位同一条出口。
            raise EngineError("model_not_found",
                              f"lora 角色下找不到 '{path}'",
                              details={"role": "lora", "name": Path(path).name})
        patched, overridden, unm = apply_lora(model, path, scale=scale, device=device, state=state)
        bypass += patched
        overrides += overridden
        unmapped += unm
        entries.append({"file": Path(path).name, "scale": scale, "targets": patched,
                        "overrides": overridden})
    return {"stats": {"targets": bypass + overrides, "baked": 0, "bypass": bypass,
                      "unmapped": unmapped, "entries": entries},
            "state": state}


def release_loras(assets, state, device, dtype):
    """卸前向旁路钩子 + 还原被覆盖的整权重（会话复用：下一发请求回到基座权重）。"""
    model = assets.get("dit")
    if not model:
        return 0
    return release_lora(model, (state or {}).get("state", []))


# pi-H3 蒸馏 adapter 的挂载/卸载钩子与 DWD refiner 存放住 `minimaxh3_adapter.py`
# （插件专属代码分离）——家族文件只把它们声明进 FamilySpec.plugins 表（import 接线，
# 见文件头）。VDN-H3 stage-dmd 补丁的挂载/卸载/发布钩子住 `minimaxh3_vdn.py`，同理
# 只接线。


def te_detect(shapes):
    """TE 家族签名（H3 = Qwen3-VL-32B 截断 50 层 conditioner）：hidden 5120 档的截断解剖。

    判据在 `parts/h3/te.py:te_signature(shapes)`：50 层截断 + 无 final norm（conditioning 就是
    第 50 层未归一化 hidden）+ hidden/ffn = 5120/25600。4B/8B 档与完整 64 层 32B 都不命中。
    """
    return h3_te_signature(shapes)


def vae_detect(shapes):
    """VAE 家族签名（H3 双 VAE：视频 24 潜通道 transformer 解码器 / 音频 32 潜通道声码器）。

    判据在 `parts/h3/vae.py:vae_signature(shapes)`；两个角色（video_vae / audio_vae）同一钩子 ——
    解剖互斥，一发文件只会命中其中一支。
    """
    return h3_vae_signature(shapes)


def vae_kind(shapes):
    """H3 VAE 的形状 kind："video"（24 潜通道 transformer 解码器）/ "audio"（32 潜通道声码器）/ ""。

    同一组判据写成两条分支，`vae_signature` 只问 yes/no，`vae_kind` 要能说出这发是哪一种 ——
    选择器看视频/音频两格的候选就靠这一枚字段，文件名区分 = hint 不是事实。
    """
    return h3_vae_kind(shapes)


MINIMAXH3 = register(FamilySpec(
    id="minimax_h3",
    display="MiniMaxH3（双流 t2va + 首尾帧锚点，Qwen3-VL-32B TE + 视频/音频 VAE）",
    media="video",
    # 出厂 DiT = fl2va pruned（19.5GB，12GB 卡可吃；pi-H3 adapter / DWD 配对本就要求 pruned）：
    # t2va 走无参考腿、首尾帧锚点都吃它；全量 fl2va（31.7GB）显存门槛高，作备选不默认；
    # 全参考（ref2va）是另一条训练目标的腿，UI 切到全参考模式时按变体过滤另选一发，
    # CLI 要 ref2va 显式给 models.dit（参考 + fl2va 权重 = 内核显式拒，不静默换）。
    roles=(RoleSpec("dit", True, "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                    ("int8_convrot", "fp8_scaled", "nvfp4", "int4_convrot", "w4a8_int8", "w6a8_int8")),
           RoleSpec("te", True, "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                    ("int8_convrot", "nvfp4", "int4_convrot")),
           RoleSpec("video_vae", True, VIDEO_VAE_FILE, ()),
           RoleSpec("audio_vae", True, "minimax_h3_audio_vae_fp32.safetensors", ()),
            RoleSpec("tae", False, "taeh3.safetensors", ()),
            RoleSpec("upscaler", False, "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors", ()),
             RoleSpec("lora", False, "", ()),
             # pi-H3 蒸馏 adapter（LoRA + 整权重覆盖，配对校验在 validate_request）
             RoleSpec("adapter", False, "", ()),
             # VDN-H3 stage-dmd 运行时补丁（目录角色：官方发布目录原样，
             # 配对校验在 validate_request，挂载/释放在 apply_vdn/release_vdn）
             RoleSpec("vdn_stage", False, "", ())),
    latent=LatentSpec(latent_channels=VIDEO_CHANNELS, spatial_down=16, patch=2, align=32,
                      temporal_down=5, frames_chunk=17, frames_base=5),
    sampling=SamplingSpec(shift=12.0, kernels=("euler", "er_sde"),
                          schedulers=("simple", "pi_flow", "beta"),
                          sigmas=lambda steps, tokens, shift: simple_sigmas(steps, shift),
                          # pi-Flow 少步格（pi-H3 adapter 的蒸馏口径）：raw 均匀 + 末步收缩 +
                          # shift；音频表沿用核心 time_shift_sigma(12→3) 链（与参照档逐位同）
                          # beta 格 = VDN-H3 8 步契约（ComfyUI beta_scheduler 同源，纯实现
                          # ppf 金标钉 scipy 值）；er_sde kernel 同属 VDN 契约面——两者都
                          # 只在带 vdn_stage 时成立（validate_request 执法，裸用显式拒）
                           sigmas_by_scheduler={"pi_flow": lambda steps, tokens, shift: pi_flow_sigmas(steps, shift),
                                                "beta": lambda steps, tokens, shift: beta_sigmas(steps, shift)},
                           # 步数白名单透出（manifest `sampling.steps_by_scheduler`）：执法权威在
                           # validate_request（adapter 只收 {2,4}、VDN 只收 {8}），前端据此预收
                           # 步数格与调度器选项
                           steps_by_scheduler={"pi_flow": list(PI_FLOW_STEPS),
                                               "beta": list(VDN_STEPS)},
                            cfg_min=1.0, cfg_max=1.0,
                             # 出厂 8 步 = 少步档（2026-12-17 用户决策）：常规权重 8 步欠步（画面
                             # 与提示词对不上，schema 出厂档口径），须配 LoRA —— 出厂配对 = pika
                             # fl2va（spike 实证 8 步 + pika ≈ 20 步质量，且配本族默认 dit fl2va
                             # pruned）。引擎请求契约默认仍 20 步（schema.py:144）；这一格只管 UI
                             # 出厂档。**无硬性执法**：steps≤8 无 LoRA 不拒（欠步是质量问题、用户
                             # 自选），UI 照 default_lora 预填 pika；引擎对不带 lora 的请求也照这一格
                             # 自动挂（schema._apply_default_lora；加速档 pi_flow/beta 不挂）。
                             # krea2/z_image 是 turbo 档，无 LoRA 仍 8 步，default_lora 空串。
                             default_steps=8,
                             # 出厂配对 LoRA 落名 = 上游发布名（*_comfy_bf16）：取件链的落点
                             # = 源路径 basename（model_hub targetFor），引擎照同一名找才接得上。
                             # 旧机器的 v1 本地名走清单 alt_files（同一发 release，缺口扫描认它）。
                             default_lora="loras/MMH3/pika_h3_flex_fl2va_comfy_bf16.safetensors"),
    video_sampling={"shift_video": 12.0, "shift_audio": 3.0, "fps": 24,
                    # 帧网格 = 出厂视频 VAE 的 encode/decode 几何（`clip_length=17`, `tokens_chunk_size=5`,
                    # `token_drop=3`）：17n+5 像素帧 <-> 5n+2 latent 帧。n=0（latent 2）在 `_decode`
                    # 里得到 0 个 chunk，所以下沿是 n=1（22 帧）。
                    "frames_min": 22, "frames_max": 362, "frames_rule": "17n+5",
                    "keyframe_noise": 0.999, "anchor_encode_seed": ANCHOR_ENCODE_SEED,
                     "audio_channels": AUDIO_CHANNELS, "audio_rows_per_frame": 2,
                     "audio_latents_per_second": AUDIO_TICKS_PER_SECOND,
                     "sample_rate": AUDIO_SAMPLE_RATE_DEFAULT,
                     "duration_seconds": "0.92s..15.08s @24fps",
                     # two-pass 精修（plan .kilo/plans/1797589013243 §2）：spike 已验口径
                     # （two-pass-ab.md §0/§9）：首遍目标/2 画布 8 步 -> 2x latent 上采样 ->
                     # 重噪 sigma0=0.9035 -> 3 步精修；restart seed = seed+1（CPU generator，
                     # 先视频后音频两发）。路线执法住 check_two_pass_route。
                      "two_pass": {"upscale_factor": 2, "refine_steps": 3,
                                   "refine_sigmas": [0.9035, 0.7, 0.4, 0.0],
                                   "restart_seed_offset": 1, "first_pass_steps": 8}},
    capabilities=Capabilities(t2i=False, video=True, audio=True, t2va=True,
                              keyframe_anchors=True, references=True, ref_images=True, ref_videos=True, ref_audios=True,
                              negative_cfg=False,
                               lora=True, tae_preview=True, latent_upscale=True,
                               continuation=True,
                               two_pass=True,
                              distill_adapter=True,
                              vdn=True,
                              plato_keys=True,
                              edit_multi_ref=False),
    quant_formats=("int8", "int4", "w4a8", "w6a8", "nvfp4", "bf16"),   # 请求档：码档 = 码直挂 GEMM；bf16 = plain 件档（有码件请求它显式拒）
    # attn 档词表（按优先级序，缺省取首个可用档 = default_attn_for）：flex = 原生最优
    # （默认；SDPA 同旧路，2026-12-12 长序列 768x1024/1344 实测干净）/ flex_fused = 融合
    # 处理器（显式请求才走；comfy_kitchen rms_rope_split_half_，长序列尚未验收）/ sage =
    # INT8 稠密 SDPA（pip sageattention 可选增强，缺席走 comfy_kitchen int8_attention；
    # 长序列当前有数值回退，显式选才走）/ sol = comfy_kitchen sol_attn 块稀疏。两档都只
    # 依赖 comfy-kitchen（钉版硬依赖）：manifest 只透出当前环境可用的档（attn_probe 便宜
    # 探测过滤）；显式请求不可用的档 = attn_unsupported（validate_request + load_assets
    # 两道执法），不静默回退。
    attn_modes=("flex", "flex_fused", "sage", "sol"),
    attn_probe=_attn_mode_available,
    # TeaCache 步间缓存（可移植 sampler 封装，机制在 core/sampler.py）：H3 是 20 步视频家族，
    # 跳步收益最大。阈值为**起点档、需开窗标定**——metrics.cache_skipped 是判跳多/跳少的依据；
    # 双流（视频+音频）门控取两流残差的最大值（音频也稳才跳 = 保守、护语音）。
    step_cache_modes=("off", "tea"),
    step_cache_default_threshold=0.1,
    budget_peak_mib=16000,
    # 足迹感知驻留快路（2026-12-10 标定，模型见 `_h3_stream_margin`）：DiT 参与核心降档
    # 决策——margin 钩子按请求足迹（latent_t × patch 格）估采样瞬态，est + margin <= 可用
    # 显存才驻卡，否则 block_stream（原 hook 逐块搬运 + pinned DMA）。此前否决驻留的实测
    # （814 s/发 thrashing）当时 VAE 常驻集 5.5 GiB 还在卡上；现在 offload_after_condition
    # 采样期已离卡、unload_dit_before_decode 解码期腾空，驻留需求 = 权重 + 足迹线性瞬态
    # + 头寸，按足迹门禁（证据 reports/perf/）。
    stream_roles=("dit",),
    stream_margin_mib=_h3_stream_margin,
    # advisory 形状感知（与流式余量同一瞬态模型）：预估 = 档基准 + tokens×斜率×安全系数
    budget_transient_mib=_h3_transient_mib,
    # 2026-12-25 真机账改判：te_unload_after_condition=False 让 TE 采样期整副占卡，
    # DiT 预算被挤到 partial_stream(23/52) —— ~150 s/步、几秒成片十分钟起步。改编完落
    # CPU pinned（te_residency "cpu"）：采样期只留 DiT，K 回整驻；pinned 影子跨发不重读
    # 磁盘（下一发升回，与 krea2 同序）。流式档下 keep_role 不搬张量的旧口径随本改作废。
    te_unload_after_condition=True,
    te_residency="cpu",
    unload_dit_before_decode=True,
    dit_residency="cpu",
    # 条件先装（TE→编码→VAE 离卡→再装 DiT）：驻留档 DiT 整副上卡时不能与条件集同驻
    # （19.5 + 5.5 > 卡），流式档下顺序无显存差异。
    condition_before_dit=True,
    offload_after_condition=("video_vae", "audio_vae"),
    condition_roles=("te", "video_vae"),
    sampling_roles=("dit",),
    decode_roles=("video_vae", "audio_vae"),
    video_condition_roles=("te", "video_vae", "audio_vae"),
    video_sampling_roles=("dit",),
    video_decode_roles=("video_vae", "audio_vae", "tae", "upscaler"),
    # 角色开关与参考编码角色由家族声明（P3）：出片侧的 TAE 预览 / latent 升档是请求级开关，
    # 本家族无参考图编码路径（edit_multi_ref=False），参考角色集为空
    decode_role_flags={"tae": "tae", "upscaler": "upscale"},
    ref_condition_roles=(),
    detect=detect,
    cfg_from_header=cfg_from_header,
    load_assets=load_assets,
    condition=condition,
    condition_role_filter=condition_role_filter,
    prepare_latent=None,
    predict=None,
    decode=None,
    prepare_streams=prepare_streams,
    predict_streams=predict_streams,
    decode_video=decode_video,
    refine_streams=refine_streams,
    save_continuation=save_continuation,
    apply_loras=apply_loras,
    release_loras=release_loras,
    # 请求面插件表（阶段机按声明迭代：check 经 validate_plugins 装载前 → 声明序 apply
    # → 采样 → finally 逆序 release）。声明序 = 校验序：vdn_stage 在前——与 adapter
    # 互斥，两者都给时先报 VDN 的配对错（与历史错误优先级一致）；两者互斥，
    # apply/release 次序不可观测。
    plugins=(
        PluginSpec(role="vdn_stage", check=check_request_surface, apply=apply_vdn,
                   release=release_vdn, stats_empty=vdn_stats_empty),
        PluginSpec(role="adapter", check=check_adapter_request, apply=apply_adapters,
                   release=release_adapters, stats_empty=adapter_stats_empty),
    ),
    validate_request=validate_request,
    lora_detect=lora_signature,
    adapter_detect=adapter_signature,
    adapter_variant=h3_adapter_variant,
    te_detect=te_detect,
    vae_detect=vae_detect,
    vae_kind=vae_kind,
))

