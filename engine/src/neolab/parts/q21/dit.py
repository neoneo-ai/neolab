"""Qwen-Image 2.1 DiT 装载（M5a-a2b）：int8 直挂常驻，7.26GB 检查装进 24G 卡。

事实基线（reports/images/keymap.md 第 1 节、reports/images/shapes.md）：权重键与 diffusers
QwenImage21Transformer2DModel 同表，唯一结构变换是 img_mlp.gate_up[2*ffn,h] 一拆二
（gate_layer=前半行、proj=后半行；行序由 a3 与 ComfyUI 同权重前向数值对账确认）。

int8 路数与 M3 的 H3 完全一致：comfy_kitchen QuantizedTensor 直挂 Linear.weight
（非 Parameter），F.linear 走 int8 核；plain 张量（norm/bias/零偏置层）注入 Parameter。
块级流式（上卡算、算完回 CPU）供 a3 的显存调度复用。

Token 口径（diffusers QwenImage21Pipeline，2.1 潜变量不 patchify）：
  1 token = 16x16 像素 = 64 通道；joint 序列 = 文本 token + 目标图 token；
  img_mask 覆盖 VLM 序列并追加「每 2x2 目标潜变量一个槽」，每槽展开成 4 个图像 token。
"""
import torch
from pathlib import Path

from neolab.parts.q21.keymap import GATE_UP, is_sidecar, map_dit_keys
from neolab.quant.mount import (attach_qt, build_empty, move_qt_weights,
                                put_param, qt_from, resident_bytes)
from neolab.quant.header import read_header
from neolab.quant.dequant import iter_entries

DIT_FILES = {
    "int8": r"F:\models\diffusion_models\QwenImage2.1\qwen_image_2.1_int8_convrot.safetensors",
    "bf16": r"F:\models\diffusion_models\QwenImage2.1\qwen_image_2.1_bf16.safetensors",
}
IMG_TOKENS_PER_SLOT = 4  # 1 个 VLM 图像槽 = 2x2 目标潜变量 token（diffusers _IMG_TOKENS_PER_SLOT）


def build_q21_dit(device="cpu", dtype=torch.bfloat16, param_device="meta", **cfg):
    """meta 构图 + 只实体化参数（默认 config 与权重 header 完全一致，见 reports/images/shapes.md）。

    `param_device="meta"`（默认）= 骨架不实体化，参数由 `put_param`/`attach_qt` 逐张量
    落地：7B 的 bf16 骨架整块落卡是 14 GiB 装载瞬态（≈ 2x 常驻），逐张量落地后瞬态
    只剩单张量。buffer 不受 param_device 影响，始终落在 `device` 上并保留 `__init__`
    真值（`time_text_embed.freqs` 是 `__init__` 算出来的非持久 buffer）。
    """
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel

    return build_empty(lambda: QwenImage21Transformer2DModel(**cfg), device=device,
                       dtype=dtype, param_device=param_device)


def load_q21_dit(path, device="cpu", dtype=torch.bfloat16, strict=True, quant="int8"):
    """装载 2.1 DiT，返回 (model, 统计)。

    `quant` 是**请求档**（家族 `quant_formats` 声明、`req.quant` 传进来，不是文件名嗅探）：
      int8 = int8 码直挂量化域（GPU 走 int8 GEMM），fp8 码反量化注入；
      bf16 = 连 int8 码一起反量化成 bf16 前向（常驻变大，GEMM 走 bf16 核）。

    骨架走 meta（`build_q21_dit` 默认），逐张量落地：装载瞬态 = 单张量。
    旧口径把 7B 的 bf16 骨架整块实体化在卡上（14 GiB）再被量化码逐张量替换，
    峰值 ≈ 2x 常驻——那才是 reports/engine-core/families-api.md §4 的装载瞬态，与反量化无关
    （int8 档全程不反量化）。
    """
    dequant_int8 = str(quant) == "bf16"
    is_gguf = str(path).lower().endswith(".gguf")
    if is_gguf:
        # GGUF 容器没有 safetensors header：张量表就是键数（quant/gguf.py）
        from neolab.quant.gguf import gguf_shapes
        weight_keys = len(gguf_shapes(path))
    else:
        header = read_header(path)
        weight_keys = sum(1 for k in header
                          if k != "__metadata__" and not is_sidecar(k))
    model = build_q21_dit(device=device, dtype=dtype)
    params = dict(model.named_parameters())
    injected, dropped, unexpected, quantized = set(), [], [], 0
    on_gpu = torch.device(device).type != "cpu"

    def to_dev(x):
        """逐张量直接落卡：CPU 侧只留 mmap 瞬时缓冲（低内存机器可载 7.26GB int8）。"""
        return x.to(device) if on_gpu else x

    # strip_prefix=True：ComfyUI repack 的 `model.diffusion_model.` 前缀在这里归一
    # （真机 `Qwen21-rayQwen21_v1_int8_convrot.safetensors` 全键带前缀，不剥就整副 missing）。
    # device：GGUF 的 Q8_0 重量化（Hadamard 旋转）在卡上算才快，safetensors 路忽略这一项。
    for entry in iter_entries(path, dtype, dequant_int8=dequant_int8,
                              strip_prefix=True, device=device):
        kind, key = entry[0], entry[1]
        targets = [t for _, t in map_dit_keys([key])]
        if not targets:
            dropped.append(key)
            continue
        is_qt = kind == "int8"
        if is_qt:
            _, _, tensor, scale, convrot, group = entry
            if convrot and not group:
                raise ValueError(f"{key}: convrot 缺 group size")
        else:
            tensor, scale, convrot, group = entry[2], None, False, 0

        if key.endswith(GATE_UP):
            if len(targets) != 2:
                raise KeyError(f"{key} 应拆成 2 个目标，实得 {targets}")
            half = tensor.shape[0] // 2
            rows = (tensor.narrow(0, 0, half), tensor.narrow(0, half, half))
            if is_qt and scale is not None and scale.numel() == tensor.shape[0]:
                scales = (scale.narrow(0, 0, half), scale.narrow(0, half, half))
            else:
                scales = (scale, scale)
            for part, sc, target in zip(rows, scales, targets):
                if target not in params:
                    unexpected.append([key, target])
                    continue
                if is_qt:
                    attach_qt(model, target, to_dev(qt_from(part, sc, dtype, convrot, group)))
                    quantized += 1
                else:
                    put_param(model, target, to_dev(part))
                injected.add(target)
        else:
            if len(targets) != 1:
                raise KeyError(f"{key} 应 1:1 映射，实得 {targets}")
            target = targets[0]
            if target not in params:
                unexpected.append([key, target])
                continue
            if is_qt:
                attach_qt(model, target, to_dev(qt_from(tensor, scale, dtype, convrot, group)))
                quantized += 1
            else:
                put_param(model, target, to_dev(tensor))
            injected.add(target)

    missing = sorted(set(params) - injected)
    if strict and (missing or unexpected):
        raise KeyError(f"DiT 装载不严格：missing={missing[:4]} unexpected={unexpected[:4]}")
    model.eval()
    stats = {"weight_keys": weight_keys, "filled": len(injected), "quantized": quantized,
             "plain": len(injected) - quantized, "missing": missing,
             "unexpected": unexpected, "dropped": dropped, "quant": str(quant),
             # 装载期重量化的事实（不是直挂）：UI 要说「装载期重量化」，不能说 Q8 直挂
             "requant": "gguf_q8->int8_convrot" if is_gguf and quantized else "",
             "file_bytes": Path(path).stat().st_size,
             "resident_bytes": resident_bytes(model)}
    return model, stats


def attach_dit_streaming(model, device="cuda", buffer_device="cpu", blocks_only=True,
                         verbose=False):
    """块级流式：块算前上卡、算完回 buffer（QuantizedTensor 不是 Parameter，.to() 搬不动）。

    与 M3 的 attach_qt_streaming 同构，块表按 2.1 DiT 的实际层级写死。
    blocks_only=True 时只流式 transformer_blocks（入口/出口小块留在 device 上，
    避免 pos_embed 等 CPU 模块与 GPU 激活跨设备相加）；常驻从整模型降到「当前块 + 激活」。
    """
    groups = list(model.transformer_blocks) if blocks_only else [
        model.img_in, model.txt_in, model.time_text_embed, model.modulation,
        *model.transformer_blocks, model.norm_out]
    per = {}
    for group in groups:
        qts = [(m, m.__dict__["weight"]) for m in group.modules()
               if m.__dict__.get("weight") is not None
               and type(m.__dict__["weight"]).__name__ == "QuantizedTensor"]
        per[id(group)] = qts

    def pre(mod, inputs):
        mod.to(device)
        for m, qt in per[id(mod)]:
            m.weight = qt.to(device)

    def post(mod, inputs, output):
        mod.to(buffer_device)
        for m, qt in per[id(mod)]:
            m.weight = qt
        return output

    handles = []
    for group in groups:
        handles.append(group.register_forward_pre_hook(pre))
        handles.append(group.register_forward_hook(post))
    if verbose:
        print(f"[dit-stream] hooks on {len(groups)} blocks -> {device}")
    return handles


def pack_latents(latent5):
    """[B,C,1,h,w] -> [B, h*w, C] token 序列（2.1 不 patchify：1 token = 1 潜变量格 = C 通道）。"""
    b, c, t, h, w = latent5.shape
    if t != 1:
        raise ValueError(f"图像路径要求 T=1，收到 T={t}")
    return latent5.reshape(b, c, h * w).transpose(1, 2).contiguous()


def unpack_latents(tokens, latent_h, latent_w):
    """pack_latents 的逆：[B, h*w, C] -> [B, C, 1, h, w]。"""
    b, n, c = tokens.shape
    if n != latent_h * latent_w:
        raise ValueError(f"token 数 {n} != {latent_h}x{latent_w}")
    return tokens.transpose(1, 2).reshape(b, c, 1, latent_h, latent_w).contiguous()


def append_target_slots(img_mask, latent_tokens, tokens_per_slot=IMG_TOKENS_PER_SLOT):
    """VLM 侧 img_mask 追加目标图槽：每 tokens_per_slot 个目标 token 一个 True 槽。"""
    if latent_tokens % tokens_per_slot:
        raise ValueError(f"目标 token 数 {latent_tokens} 不能被 {tokens_per_slot} 整除")
    slots = latent_tokens // tokens_per_slot
    tail = torch.ones(img_mask.shape[0], slots, dtype=torch.bool, device=img_mask.device)
    return torch.cat([img_mask.to(torch.bool), tail], dim=1)


def text_only_mask(text_len, device="cpu"):
    """纯文生图（无参考图）的 img_mask：全 False，长度 = 文本 pad token 数。"""
    return torch.zeros(1, text_len, dtype=torch.bool, device=device)


def zero_timestep_mask(latent_tokens, device="cpu"):
    """零 temb 调制表（diffusers zero_cond_t=False）：目标序列全 0 timestep。"""
    return torch.zeros(1, latent_tokens, dtype=torch.float32, device=device)