"""Qwen3-VL 条件器装载（M5a-a2b）：transformers 原生 Qwen3VLForConditionalGeneration。

结构参数全部从 safetensors header 推导（与 scripts/m5_shapes.py 的模板校验同源），
不硬编码模型规格。键映射 neolab.keymap_image.map_te_key：model.* -> model.language_model.*，
visual 塔与 lm_head 透传；te_4b 无 lm_head.weight（纯编码不需要），装载侧显式允许缺失。

量化路数与 M3/M5-DiT 一致：int8_convrot 直挂 comfy_kitchen QuantizedTensor，
plain 张量注入 Parameter；fp8_scaled 文件在 iter_entries 里反量化成 bf16。

编码口径与 diffusers QwenImage21Pipeline 完全一致（`reports/images/vae-te-parity.md`；
原引的 `reports/M5_dit_te.md` 是历史件，已不在库）：
  raw 模板串（system 前缀 + user prompt，不经 apply_chat_template）；
  丢 system 前缀 token；取 final RMSNorm **之前**的最后一层输出
  （transformers 5.x 的 output_hidden_states[-1] 已含 norm，用 post-hook 返回 args[0] 抵消 norm）。
"""
import re
import math
from pathlib import Path

import torch

from neolab.parts.q21.keymap import is_sidecar, map_te_key
from neolab.quant.mount import attach_qt, build_empty, put_param, qt_from, resident_bytes
from neolab.quant.header import read_header
from neolab.quant.dequant import iter_entries

TE_FILES = {
    "8b": r"F:\models\text_encoders\qwen3vl_8b_int8_convrot.safetensors",
    "4b": r"F:\models\text_encoders\qwen3vl_4b_fp8_scaled.safetensors",
}
SYS_PROMPT = "Comprehend and analyze the provided prompt."
PROMPT_TEMPLATE_T2I = f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n<|im_start|>user\n{{}}<|im_end|>\n<|im_start|>assistant\n"
# 参考图条件模板（pipeline 的 prompt_template_ti2i 逐字照抄）。多张图时调用方把 <image1> 段复制成 <image1> <image2> ...
PROMPT_TEMPLATE_TI2I = (f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
                        f"<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|>{{}}<|im_end|>\n"
                        f"<|im_start|>assistant\n")

def te_cfg(shapes):
    """从 header 推 Qwen3-VL 结构参数（层数/hidden/GQA/视觉塔）；与 scripts/m5_shapes.py 校验同源。"""
    lay = [int(m.group(1)) for k in shapes if (m := re.search(r"model\.layers\.(\d+)\.", k))]
    vis = [int(m.group(1)) for k in shapes if (m := re.search(r"model\.visual\.blocks\.(\d+)\.", k))]
    deep = sorted({int(m.group(1)) for k in shapes
                   if (m := re.search(r"model\.visual\.deepstack_merger_list\.(\d+)\.", k))})
    head = shapes["model.layers.0.self_attn.q_norm.weight"][0]
    return {
        "vocab_size": shapes["model.embed_tokens.weight"][0],
        "hidden_size": shapes["model.norm.weight"][0],
        "num_hidden_layers": max(lay) + 1,
        "num_attention_heads": shapes["model.layers.0.self_attn.q_proj.weight"][0] // head,
        "num_key_value_heads": shapes["model.layers.0.self_attn.k_proj.weight"][0] // head,
        "head_dim": head,
        "intermediate_size": shapes["model.layers.0.mlp.gate_proj.weight"][0],
        "vision_depth": max(vis) + 1,
        "vision_hidden": shapes["model.visual.blocks.0.norm1.weight"][0],
        "vision_intermediate": shapes["model.visual.blocks.0.mlp.linear_fc1.weight"][0],
        "vision_out_hidden": shapes["model.visual.merger.linear_fc2.weight"][0],
        "vision_num_position_embeddings": shapes["model.visual.pos_embed.weight"][0],
        "vision_patch_size": shapes["model.visual.patch_embed.proj.weight"][3],
        "vision_temporal_patch_size": shapes["model.visual.patch_embed.proj.weight"][2],
        "vision_in_channels": shapes["model.visual.patch_embed.proj.weight"][1],
        "deepstack_count": len(deep),
        "has_lm_head": "lm_head.weight" in shapes,
    }


# 两档 TE 的骨架常数（本机 header 实测：4b hidden 2560/ffn 9728、8b hidden 4096/ffn 12288，
# 都是 36 层、32 头 x 128、vocab 151936，且都带 `model.visual.*` 视觉塔与 final norm）。
TE_SIZES = {"4b": (2560, 9728, 36), "8b": (4096, 12288, 36)}


def te_signature(shapes, size):
    """这发 TE header 是不是 Qwen3-VL `size` 档的解剖（家族判族口径 = **装载兼容**，不判出处）。

    正标记（全部按形状，不按文件名）：
      `model.embed_tokens`(151936, hidden) + q_proj(4096, hidden) + ffn(ffn, hidden)
      + `model.norm.weight`(hidden) + `model.visual.patch_embed.proj.weight`（视觉塔在）
      + 恰好 `layers` 层（第 n-1 层在、第 n 层不在）。
    负标记（本机实测）：
      纯文本 Qwen3-4B/8B（`qwen_3_4b`/`qwen_3_8b_fp8mixed`）**没有视觉塔**，与 VL 文本塔同形状 ——
      没有视觉塔就不装（`te_cfg` 要 `model.visual.blocks.0.*`）；
      `model.language_model.*` 前缀（transformers v5 布局）不是 `map_te_key` 认的键；
      4B 与 8B 靠 hidden/ffn 档位互斥（2560/9728 vs 4096/12288）。
    """
    hidden, ffn, layers = TE_SIZES[size]
    return (shapes.get("model.embed_tokens.weight") == (151936, hidden)
            and shapes.get("model.layers.0.self_attn.q_proj.weight") == (4096, hidden)
            and shapes.get("model.layers.0.mlp.gate_proj.weight") == (ffn, hidden)
            and shapes.get("model.norm.weight") == (hidden,)
            and "model.visual.patch_embed.proj.weight" in shapes
            and f"model.layers.{layers - 1}.self_attn.q_proj.weight" in shapes
            and f"model.layers.{layers}.self_attn.q_proj.weight" not in shapes)


def build_te_template(shapes, device="cpu", dtype=torch.bfloat16):
    """按 header 推出的维度建 Qwen3-VL 骨架（transformers 侧模板，meta 构图只实体化参数）。

    子 config 传 dict：transformers 4.57 的 Qwen3VLConfig 只认 dict/None，传 PretrainedConfig
    实例会被丢掉（config 上没有 vision_config，模型构造直接 AttributeError）。5.x 同样接受 dict。
    """
    import transformers
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

    c = te_cfg(shapes)
    text = dict(
        vocab_size=c["vocab_size"], hidden_size=c["hidden_size"],
        intermediate_size=c["intermediate_size"], num_hidden_layers=c["num_hidden_layers"],
        num_attention_heads=c["num_attention_heads"], num_key_value_heads=c["num_key_value_heads"],
        head_dim=c["head_dim"],
    )
    if int(transformers.__version__.split(".")[0]) < 5:
        # transformers 4.57 的 Qwen3VLTextRotaryEmbedding 直接读 config.rope_scaling，None 就
        # AttributeError。参数照抄官方 Qwen3-VL（mrope_section 三段之和 = head_dim/2）。
        # 5.x 走 rope_parameters 的默认值，与官方一致，不能在这里覆盖（覆盖会改 TE 读数）。
        text["rope_scaling"] = {"rope_type": "default", "mrope_section": [24, 20, 20]}
    vision = dict(
        depth=c["vision_depth"], hidden_size=c["vision_hidden"],
        intermediate_size=c["vision_intermediate"], out_hidden_size=c["vision_out_hidden"],
        num_position_embeddings=c["vision_num_position_embeddings"],
        patch_size=c["vision_patch_size"], temporal_patch_size=c["vision_temporal_patch_size"],
        in_channels=c["vision_in_channels"], spatial_merge_size=2,
        deepstack_visual_indexes=[5, 11, 17][: c["deepstack_count"]],
    )
    cfg = Qwen3VLConfig(text_config=text, vision_config=vision)
    # 骨架走 meta（全引擎装载口径，`quant/mount.py:build_empty`）：bf16 骨架整块实体化
    # = 8B 档 ~15 GiB 装载瞬态，与 int8 直挂码共存顶穿显存（实测 DiT 驻留时峰值 30.7 GiB
    # 超卡 → WDDM 溢页，condition_load 31 s）；逐张量落地后瞬态只剩单张量。
    model = build_empty(lambda: Qwen3VLForConditionalGeneration(cfg), device=device, dtype=dtype,
                        param_device="meta")
    return model, c
def te_header_shapes(path):
    """header 里的权重键 -> 形状（去掉 __metadata__ 与量化附属键）。"""
    header = read_header(path)
    return {k: tuple(v["shape"]) for k, v in header.items()
            if k != "__metadata__" and not is_sidecar(k)}


def count_fp8_keys(path):
    """fp8_scaled 基键计数：ComfyUI 的 fp8 检查基键 dtype 不是 F8_E4M3，格式写在 .comfy_quant 里。"""
    import json

    from safetensors import safe_open

    from neolab.quant.header import parse_quant, quant_keys

    header = read_header(path)
    hits = set()
    with safe_open(path, framework="pt") as fh:
        for key in header:
            if key == "__metadata__" or is_sidecar(key):
                continue
            quant_key, _ = quant_keys(header, key)
            if quant_key is None:
                continue
            meta = json.loads(bytes(fh.get_tensor(quant_key).tolist()).decode("utf-8"))
            fmt, _, _ = parse_quant(meta)
            base_dtype = header[key].get("dtype")
            # 与 quant_bridge.dequant_group 同口径：fp8 家族（格式串或 F8 dtype）都算反量化键
            if fmt.startswith("fp8") or "float8" in fmt or base_dtype in ("F8_E4M3", "F8_E5M2"):
                hits.add(key)
    return hits


def load_qwen3vl_te(path, device="cpu", dtype=torch.bfloat16,
                    allow_missing_lm_head=True, strict=True):
    """装载 Qwen3-VL TE，返回 (model, derived, 统计)。int8 直挂量化域，fp8/plain 注入 Parameter。

    lm_head.weight 允许缺失（te_4b 检查没有它，编码只走 model.model，不需要 logits 头）。
    """
    shapes = te_header_shapes(path)
    fp8_targets = {map_te_key(k) for k in count_fp8_keys(path)}
    model, derived = build_te_template(shapes, device=device, dtype=dtype)
    params = dict(model.named_parameters())
    injected, unexpected, dropped, quantized = set(), [], [], 0
    on_gpu = torch.device(device).type != "cpu"

    def to_dev(x):
        """逐张量直接落卡（低内存机器载 8B int8 / 4B fp8 时 CPU 只留瞬时缓冲）。"""
        return x.to(device) if on_gpu else x

    for entry in iter_entries(path, dtype):
        kind, key = entry[0], entry[1]
        target = map_te_key(key)
        if target is None:
            if not is_sidecar(key):
                dropped.append(key)
            continue
        if target not in params:
            unexpected.append([key, target])
            continue
        if kind == "int8":
            _, _, tensor, scale, convrot, group = entry
            if convrot and not group:
                raise ValueError(f"{key}: convrot 缺 group size")
            attach_qt(model, target, to_dev(qt_from(tensor, scale, dtype, convrot, group)))
            quantized += 1
        else:
            put_param(model, target, to_dev(entry[2]))
        injected.add(target)

    missing = sorted(set(params) - injected)
    lm_ok = allow_missing_lm_head and missing == ["lm_head.weight"]
    if strict and (unexpected or (missing and not lm_ok)):
        raise KeyError(f"TE 装载不严格：missing={missing[:4]} unexpected={unexpected[:4]}")
    model.eval()
    stats = {"filled": len(injected), "quantized": quantized,
             "dequantized_fp8": len(fp8_targets & injected),
             "plain": len(injected) - quantized - len(fp8_targets & injected),
             "missing": missing, "unexpected": unexpected, "dropped": dropped,
             "template_keys": len(params), "has_lm_head": "lm_head.weight" in injected,
             "file_bytes": Path(path).stat().st_size,
             "resident_bytes": resident_bytes(model)}
    return model, derived, stats


def attach_te_streaming(model, device="cuda", buffer_device="cpu", verbose=False):
    """逐层流式（视觉塔整块 + 每个 decoder 层 + final norm）。与 M3 的 H3 流式同构。

    基座 = `quant/streaming.py:attach_streamed_groups`（Parameter / buffer / 直挂
    QuantizedTensor 的统一搬运）。`embed_tokens` **不在**流式组里：每发前向的
    input_ids 在卡上，查表必须同卡——流式档下由 `attach_qwen3vl_streaming` 把它
    常驻上卡。`rotary_emb` 不用搬：forward 内 `inv_freq.to(x.device)` 自适应。
    """
    from neolab.quant.streaming import attach_streamed_groups

    lm = model.model.language_model
    handles = attach_streamed_groups([model.model.visual, *lm.layers, lm.norm],
                                     device=device, buffer_device=buffer_device)
    if verbose:
        print(f"[te-stream] hooks on {len(handles) // 2} groups -> {device}")
    return handles


def attach_qwen3vl_streaming(model, device="cuda", buffer_device="cpu"):
    """流式档一站式安置（Qwen-Image 2.1 / Krea2 的 Qwen3VL 条件塔）：
    `embed_tokens` 常驻上卡（查表热路径，fp 域），其余交给 `attach_te_streaming`。

    embed 通常不在量化直挂集里（plain fp）；万一有直挂码也一并搬（`module.to()`
    搬不动 QuantizedTensor）。lm_head 不参与编码（编码只走 model.model），留宿主。
    """
    from neolab.quant.mount import move_qt_weights

    embed = model.model.language_model.embed_tokens
    embed.to(device)
    move_qt_weights(embed, device)
    return attach_te_streaming(model, device=device, buffer_device=buffer_device)


def system_prefix_len(tokenizer):
    """pipeline 丢弃的 system 前缀长度 = 模板里 system 段单独编码的 token 数。"""
    sys_txt = f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
    return len(tokenizer(sys_txt, add_special_tokens=False)["input_ids"])


@torch.no_grad()
def encode_te(model, tokenizer, prompt, device="cuda", dtype=torch.bfloat16,
              drop_system=True, pixel_values=None, image_grid_thw=None,
              input_ids=None, mm_token_type_ids=None):
    """文生图条件编码（口径 = QwenImage21Pipeline._get_qwen3_prompt_embeds）。

    返回 {"hidden": [1,S',4096], "img_mask": [1,S'] bool, "input_ids": [S'], "deepstack": [...]}。
    编码只走 model.model（不算 logits），因此 te_4b 缺 lm_head 也能跑。
    带参考图时传 input_ids（processor 已把 <|image_pad|> 展开成 grid 个 token）与 mm_token_type_ids
    （M-RoPE 要用，image=1），模板由调用方给 processor。
    """
    if input_ids is None:
        text = PROMPT_TEMPLATE_T2I.format(prompt)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not ids:
            ids = tokenizer(" ", add_special_tokens=False)["input_ids"]
    else:
        ids = list(input_ids)
    input_ids = torch.tensor([ids], device=device)
    attention_mask = torch.ones_like(input_ids)

    # 口径与 diffusers QwenImage21Pipeline 一致：用 **post-hook 返回 args[0]** 让 final RMSNorm 原样返回。
    # transformers 5.x 把 hidden_states[-1] 与 last_hidden_state 绑定（已含 norm），pre-hook 返回
    # inputs[0] 只是重写输入 = 空操作，取到的是归一化输出（实测 rms 3.24 vs 13.11，条件弱 4 倍）。
    norm = model.model.language_model.norm
    hook = norm.register_forward_hook(lambda m, args, output: args[0])
    try:
        out = model.model(input_ids=input_ids, attention_mask=attention_mask,
                          pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                          mm_token_type_ids=mm_token_type_ids,
                          output_hidden_states=True)
    finally:
        hook.remove()
    hidden = out.hidden_states[-1]

    if drop_system:
        n = system_prefix_len(tokenizer)
        hidden = hidden[:, n:]
        ids = ids[n:]
    pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    img_mask = torch.tensor([[t == pad_id for t in ids]], dtype=torch.bool,
                            device=hidden.device)
    deepstack = list(getattr(out, "deepstack_features", []) or [])
    return {"hidden": hidden.to(dtype), "img_mask": img_mask, "input_ids": ids,
            "deepstack": [d.to(dtype) for d in deepstack]}


def ref_size(source, resolution=1024):
    """参考图归一边长 (width, height)：面积 resolution^2、边长 32 对齐。
    口径 = pipeline 的 calculate_dimensions(output_resolution^2, w/h)。"""
    ratio = source.width / source.height
    width = math.sqrt(resolution * resolution * ratio)
    height = width / ratio
    return int(round(width / 32) * 32), int(round(height / 32) * 32)


def build_processor(tokenizer, derived):
    """现场装配 Qwen3VLProcessor。TE 的 safetensors 目录里没有 preprocessor_config.json，
    from_pretrained 装不上，这里按官方 Qwen3-VL 图像处理器显式给参数：
    patch/temporal/merge 从权重 header 推导（8B 是 16/2/2），mean/std 0.5（Qwen3-VL 用 [-1,1] 归一，
    与 Qwen2.5-VL 的 CLIP 归一不同，ComfyUI qwen3vl.py 同源）；min/max pixels 用 ComfyUI
    `process_qwen2vl_images` 的默认（3136 / 12845056）。这两个值必须够大：参考图先按
    `ref_size` 缩到 32 对齐的 resolution^2 面积，视觉格必须等于 VAE 潜变量格
    （grid_h*grid_w = latent_h*latent_w/4），否则范本 transformer 的
    `build_token_metadata` 会报 img_shapes 与 img_mask 对不上。

    构造器要求三件齐（video_processor 缺或 None 都被拒），引擎图像路虽不用它，仍按官方
    口径带上 `Qwen3VLVideoProcessor()`。transformers 5.26 兼容见下面的 `_Processor`。
    """
    from transformers import Qwen2VLImageProcessor, Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    class _Processor(Qwen3VLProcessor):
        """无 torchvision 环境（本仓依赖清单从不含它）把 `VideoProcessorMixin` 的顶层导出
        门控成 dummy，`ProcessorMixin.__init__` 对必填 video_processor 的类型检查解析不到
        期望类名——落到扫 dummy `VIDEO_PROCESSOR_MAPPING` 的 `_extra_content` 直接
        AttributeError（整族装载卡死，t2i 与参考图都过不去）。注意检查读的是
        `processing_utils` 直连 import 的模块对象（`direct_transformers_import`），回填
        顶层惰性模块无效。这里只在**解析失败**（AttributeError/ValueError）时跳过该项
        检查；解析得通的环境照常检查，真正的类型错配（TypeError）照抛。构造件与旧版逐一
        对应，引擎图像路径不用 video_processor，数值路径零改动。"""

        def check_argument_for_proper_class(self, argument_name, argument):
            if argument_name == "video_processor":
                try:
                    return super().check_argument_for_proper_class(argument_name, argument)
                except (AttributeError, ValueError):
                    return type(argument)
            return super().check_argument_for_proper_class(argument_name, argument)

    img = Qwen2VLImageProcessor(
        patch_size=derived["vision_patch_size"],
        temporal_patch_size=derived["vision_temporal_patch_size"],
        merge_size=2,
        min_pixels=3136,
        max_pixels=12845056,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    return _Processor(image_processor=img, tokenizer=tokenizer,
                      video_processor=Qwen3VLVideoProcessor())


@torch.no_grad()
def encode_te_image(model, tokenizer, processor, prompt, images, device="cuda",
                    dtype=torch.bfloat16, neg=None):
    """参考图条件编码（口径 = pipeline._get_qwen_prompt_embeds 的 image 分支）。

    images 是已按 ref_size 缩放过的 PIL（LANCZOS，与 pipeline 的 image_processor.resize 同函数）。
    RGBA 在视觉这一路压到白底（范本注释：检查点是这么训练的），VAE 那一路仍读 4 通道由调用方处理。
    processor 负责把模板里的一个 <|image_pad|> 展开成 grid_h*grid_w/4 个 token 并给出
    pixel_values / image_grid_thw / mm_token_type_ids。
    返回 encode_te 的结果外加 "grids"（每张图的 [t, h, w] patch 格）。
    """
    from PIL import Image

    vision = []
    for img in images:
        if img.mode == "RGBA":
            white = Image.new("RGB", img.size, (255, 255, 255))
            white.paste(img, mask=img.getchannel("A"))
            vision.append(white)
        else:
            vision.append(img)
    block = "<image1><|vision_start|><|image_pad|><|vision_end|>"
    refs = " ".join(f"<image{i + 1}><|vision_start|><|image_pad|><|vision_end|>"
                    for i in range(len(vision)))
    template = PROMPT_TEMPLATE_TI2I.replace(block, refs)
    inp = processor(text=[template.format(prompt)], images=vision, padding=True,
                    padding_side="left", return_tensors="pt")
    r = encode_te(model, tokenizer, prompt, device=device, dtype=dtype,
                  input_ids=inp["input_ids"][0].tolist(),
                  pixel_values=inp["pixel_values"].to(device),
                  image_grid_thw=inp["image_grid_thw"].to(device),
                  mm_token_type_ids=inp["mm_token_type_ids"].to(device))
    out = dict(r, grids=inp["image_grid_thw"].tolist())
    if neg is not None:
        # 正负同节点两路：负 prompt 配同一组参考图，负分支的 pad 位掩码单独给
        # （范本 do_true_cfg 就是拿 negative_prompt 再跑一次 encode_prompt）。
        neg_inp = processor(text=[template.format(neg)], images=vision, padding=True,
                            padding_side="left", return_tensors="pt")
        nr = encode_te(model, tokenizer, neg, device=device, dtype=dtype,
                       input_ids=neg_inp["input_ids"][0].tolist(),
                       pixel_values=neg_inp["pixel_values"].to(device),
                       image_grid_thw=neg_inp["image_grid_thw"].to(device),
                       mm_token_type_ids=neg_inp["mm_token_type_ids"].to(device))
        out["neg_hidden"], out["neg_img_mask"] = nr["hidden"], nr["img_mask"]
    return out


# ---------------- Krea2（4B TE 的 12-tap 条件，M5b-b2） ----------------

KREA2_TAP_LAYERS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]  # hidden_states[k]，无偏移
KREA2_SYS_PROMPT = ("Describe the image by detailing the color, shape, size, texture, quantity, "
                    "text, spatial relationships of the objects and background:")
# Krea2 用 no-think 模板，system 句与 Qwen-Image 不同（照抄参照 krea2.py）
KREA2_TEMPLATE = (f"<|im_start|>system\n{KREA2_SYS_PROMPT}<|im_end|>\n"
                  f"<|im_start|>user\n{{}}<|im_end|>\n<|im_start|>assistant\n")


def krea2_prefix_drop(tokenizer):
    """Krea2 丢 system + user 开场前缀：drop 长度 = 第二个 im_start 下标 + 3（"user"、换行、内容起点）。
    口径 = `Krea2TEModel.encode_token_weights`（token 151644 计数到 2 后 +3）。"""
    ids = tokenizer(KREA2_TEMPLATE.format("x"), add_special_tokens=False)["input_ids"]
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    return [i for i, t in enumerate(ids) if t == im_start][1] + 3


@torch.no_grad()
def encode_krea2(model, tokenizer, prompt, device="cuda", dtype=torch.bfloat16,
                taps=KREA2_TAP_LAYERS, drop=None):
    """12 层 tap 条件编码（口径 = `comfy/text_encoders/krea2.py`，只读公式）。

    返回 {"context": [1, seq', 12*2560], "seq_len": seq', "prefix_drop": n, "taps": [...]}.
    tap 取的是各层**归一化之前**的输出（transformers 的 hidden_states[k]），
    所以这里不需要 encode_te 的 norm post-hook；12 层轴展进特征轴，DiT 的 txtfusion 再拆回来。
    """
    ids = tokenizer(KREA2_TEMPLATE.format(prompt), add_special_tokens=False)["input_ids"]
    input_ids = torch.tensor([ids], device=device)
    out = model.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                      output_hidden_states=True)
    stack = torch.stack([out.hidden_states[k] for k in taps], dim=1)  # (1, 12, S, 2560)
    n = krea2_prefix_drop(tokenizer) if drop is None else drop
    stack = stack[:, :, n:]
    b, l, seq, h = stack.shape
    ctx = stack.permute(0, 2, 1, 3).reshape(b, seq, l * h)
    return {"context": ctx.to(dtype), "seq_len": int(seq), "prefix_drop": int(n),
            "taps": list(taps)}
