"""H3 条件器的视觉塔：fl2va 锚点 / ref2va 参考的 vision block（M7）。

口径来源 = `diffusers/modular_pipelines/minimax_h3/encoders.py`：
  presentation = `"<Picture i>: "` 标签 + `<|vision_start|><|image_pad|>*n<|vision_end|>` + prompt；
  vision block 在 MiniMax-H3 侧打 `video_tag`(0)（`text_token_tags`），在 Qwen 内部 mm_token_type 打
  `1`(image)（驱动 mrope 布局，两者不是一回事）；
  conditioning 出口与纯文本腿完全相同：第 50 层未归一化 hidden。

权重键映射：`visual.*` -> `model.visual.*`，`model.*` -> `model.language_model.*`。
`deepstack_visual_indexes` / `num_heads` 从键名反解不出（merger 列表只暴露条数、qkv 是 q|k|v 合并权重），
取 Qwen3-VL-32B 官方 config。文件无 `model.norm.weight`（靠 hook 取层输出），无 lm_head。
"""

import torch

from neolab.quant.mount import attach_qt, build_empty, put_param, qt_from
from neolab.parts.h3.te import TE_PATH, TEXT_CONFIG, te_meta
from neolab.quant.header import read_header
from neolab.quant.dequant import dequant_int8_weight, iter_entries

# 官方 Qwen3-VL-32B vision_config 里反解不出的两项
DEEPSTACK_INDEXES = (8, 16, 24)
VISION_HEADS = 16
# Qwen3VL image/video processor 的像素约定（IMAGENET_STANDARD）
# Qwen3VL image processor 的归一化常量：官方 Qwen3-VL-32B preprocessor_config 是
# image_mean = image_std = [0.5,0.5,0.5]（IMAGENET_STANDARD）。不是 CLIP 的 0.485/0.229
# （那是 Qwen2VL 的常量）：用 CLIP 常量会让视觉塔输入尺度约 2.2 倍、中心偏移，锚点视觉特征失真。
VISION_MEAN = (0.5, 0.5, 0.5)
VISION_STD = (0.5, 0.5, 0.5)
VISION_START, IMAGE_PAD, VISION_END = "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"
VIDEO_PAD = "<|video_pad|>"
# tokenizer 里的特殊 token id（Qwen2 BPE，与官方 config 逐项一致）
TOKEN_IDS = {"<|vision_start|>": 151652, "<|vision_end|>": 151653,
            "<|image_pad|>": 151655, "<|video_pad|>": 151656}
# 参考图短边：官方 checkpoint 用 2048（`reference_image_short_edge`）。24G 卡上 2048 的
# VAE 单帧编码 + 4k vision tokens/图会把条件阶段顶到卡外，引擎的验收档先钉 512（32 对齐、
# LANCZOS，与官方同一条 resize 链）。这是显式口径：M8 报告记录该偏离，可用参数覆盖。
REF_IMAGE_SHORT_EDGE = 512


def reference_pixels(path, short_edge=REF_IMAGE_SHORT_EDGE, multiple=32):
    """参考图 -> 短边 `short_edge`、边长为 `multiple` 倍数 -> 原始像素 [1,3,1,H,W]（[0,1] fp32）。

    官方 `MiniMaxH3Ref2VASetupStep` 的几何：宽高比 1:4..4:1，`scale = short_edge / min(w, h)`，
    两轴各自 round 到 `multiple`，PIL `resize(..., LANCZOS)`（`VaeImageProcessor` 默认
    `resample="lanczos"`）。参考图**不绑定目标画布**，视觉塔与 VAE 用同一份像素。
    """
    from pathlib import Path

    import numpy as np
    from PIL import Image

    p = Path(path)
    if not p.is_file():
        raise ValueError(f"ref_image_not_found: 参考图不存在：{p}")
    with Image.open(p) as im:
        img = im.convert("RGB")
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"ref_image_invalid: 参考图尺寸非法：{w}x{h}（{p.name}）")
    if w > 4 * h or h > 4 * w:
        raise ValueError(f"ref_image_invalid: 参考图宽高比越出 1:4..4:1：{w}x{h}（{p.name}）")
    scale = float(short_edge) / min(w, h)
    th = max(multiple, int(round(h * scale / multiple)) * multiple)
    tw = max(multiple, int(round(w * scale / multiple)) * multiple)
    if (tw, th) != (w, h):
        img = img.resize((tw, th), Image.LANCZOS)
    arr = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return arr.unsqueeze(0).unsqueeze(2)




def vision_cfg_from_header(shapes):
    """从 safetensors header 的 `visual.*` 形状反解 vision_config。

    `patch_embed.proj.weight` 是 conv3d `[out, in, temporal, patch, patch]`；merger 的 fc1 入参维
    = `hidden * spatial_merge_size**2`，开方得 merge。`num_heads` 只能取官方值（qkv 键是合并权重）。
    deepstack 段数从 header 反解（`deepstack_merger_list` 条数）；段索引只有 3 段实测口径
    (8,16,24)（32B target 与 8B donor 同 topology、tela 的 header fallback 同值），
    其它段数 = 无实测口径，显式拒不猜。
    """
    v = {k: tuple(s) for k, s in shapes.items() if k.startswith("visual.")}
    depth = max(int(k.split(".")[2]) for k in v if k.startswith("visual.blocks.")) + 1
    hidden = v["visual.blocks.0.norm1.weight"][0]
    ds_count = len({int(k.split(".")[2]) for k in v
                    if k.startswith("visual.deepstack_merger_list.")})
    if ds_count != len(DEEPSTACK_INDEXES):
        raise ValueError(
            f"vision deepstack 拓扑不认识：merger {ds_count} 段 != 实测口径 {len(DEEPSTACK_INDEXES)} 段"
            f"（depth={depth}；索引表只有 32B/8B 的 depth-27 拓扑实测值）")
    return dict(
        depth=depth,
        hidden_size=hidden,
        intermediate_size=v["visual.blocks.0.mlp.linear_fc1.weight"][0],
        out_hidden_size=v["visual.merger.linear_fc2.weight"][0],
        num_position_embeddings=v["visual.pos_embed.weight"][0],
        patch_size=v["visual.patch_embed.proj.weight"][3],
        temporal_patch_size=v["visual.patch_embed.proj.weight"][2],
        in_channels=v["visual.patch_embed.proj.weight"][1],
        spatial_merge_size=int(round((v["visual.merger.linear_fc1.weight"][1] / hidden) ** 0.5)),
        deepstack_visual_indexes=list(DEEPSTACK_INDEXES),
        num_heads=VISION_HEADS,
    )


def vision_cfg_from_path(path=TE_PATH):
    """读 header 反解 vision_config（装载阶段存进 assets，condition 阶段 patchify 用）。
    缺路径显式拒（零件不自带盘符缺省，R6）。"""
    if not path:
        raise FileNotFoundError("TE path not given: pass it explicitly or set env NEO_TE")
    header = read_header(path)
    return vision_cfg_from_header({k: v["shape"] for k, v in header.items()
                                   if k != "__metadata__" and "shape" in v})


def donor_vision_cfg(path):
    """donor 整模文件（视觉键带 `model.` 前缀）的 header 反解 vision_config。

    target 32B 文件的视觉键是裸 `visual.*`（ComfyUI 命名），donor 整模转换件是
    `model.visual.*` —— 剥前缀复用同一条反解。无 `model.visual.*` = 不是整模文件，显式拒。
    """
    header = read_header(path)
    shapes = {}
    for k, v in header.items():
        if k == "__metadata__" or not k.startswith("model.visual.") or "shape" not in v:
            continue
        shapes[k[len("model."):]] = v["shape"]        # model.visual.X -> visual.X
    if not shapes:
        raise ValueError(f"donor 件无 model.visual.* 键（不是整模文件，装不了视觉塔）：{path}")
    return vision_cfg_from_header(shapes)


def te_full_config(path=TE_PATH):
    """全条件器 config：50 层 text（截断）+ 反解出的 vision + mrope section。缺路径显式拒。"""
    from transformers.models.qwen3_vl.configuration_qwen3_vl import (
        Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig)

    if not path:
        raise FileNotFoundError("TE path not given: pass it explicitly or set env NEO_TE")
    header = read_header(path)
    shapes = {k: v["shape"] for k, v in header.items() if k != "__metadata__" and "shape" in v}
    text_cfg = dict(TEXT_CONFIG,
                    num_hidden_layers=int(te_meta(path)["num_hidden_layers"]),
                    rope_scaling={"rope_type": "default", "mrope_interleaved": True,
                                  "mrope_section": [24, 20, 20]})
    cfg = Qwen3VLConfig(text_config=Qwen3VLTextConfig(**text_cfg),
                        vision_config=Qwen3VLVisionConfig(**vision_cfg_from_header(shapes)))
    cfg.image_token_id = TOKEN_IDS[IMAGE_PAD]
    cfg.video_token_id = TOKEN_IDS["<|video_pad|>"]
    cfg.vision_start_token_id = TOKEN_IDS[VISION_START]
    cfg.vision_end_token_id = TOKEN_IDS[VISION_END]
    return cfg


def donor_full_config(path, rope_theta=5_000_000.0, rms_norm_eps=1e-5):
    """donor 全条件器 config：text（header 反解）+ vision（`model.visual.*` 反解）+ mrope。

    mrope_section [24,20,20] 钉死 head_dim=128（和 64 = head_dim/2，与 32B target 的
    `te_full_config` 同源）；donor head_dim != 128 = 显式拒（section 反解不出、不猜）。
    rope_theta / rms_norm_eps header 给不出，落家族默认（标定工具 `--rope-theta` 是校核入口）。
    """
    from neolab.parts.h3.te import donor_config_from_header
    from transformers.models.qwen3_vl.configuration_qwen3_vl import (
        Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig)

    header = read_header(path)
    shapes = {k: tuple(v["shape"]) for k, v in header.items()
              if k != "__metadata__" and "shape" in v}
    text_dict = donor_config_from_header(shapes, rope_theta=rope_theta, rms_norm_eps=rms_norm_eps)
    if text_dict["head_dim"] != 128:
        raise ValueError(f"donor head_dim={text_dict['head_dim']} != 128："
                         f"mrope_section [24,20,20] 钉死 head_dim=128，显式拒")
    text_cfg = dict(text_dict,
                    rope_scaling={"rope_type": "default", "mrope_interleaved": True,
                                  "mrope_section": [24, 20, 20]})
    cfg = Qwen3VLConfig(text_config=Qwen3VLTextConfig(**text_cfg),
                        vision_config=Qwen3VLVisionConfig(**donor_vision_cfg(path)))
    cfg.image_token_id = TOKEN_IDS[IMAGE_PAD]
    cfg.video_token_id = TOKEN_IDS[VIDEO_PAD]
    cfg.vision_start_token_id = TOKEN_IDS[VISION_START]
    cfg.vision_end_token_id = TOKEN_IDS[VISION_END]
    return cfg


# 查表路要 fp 域权重（int8 核只吃矩阵乘）：落在这上的 int8 码反量化落地，不直挂。
# 与 `parts/z_image/te.py`、`parts/moss/qwen35.py` 的 `_NO_QT_TARGETS` 同一口径。
# QT 挂在 embed_tokens 上还会撞第二条：`encode_presentation` 用 `lm.embed_tokens.to(device)`
# 搬它，而 `module.to()` 搬不动 QuantizedTensor（非 Parameter）—— 实测 index 在 cuda:0、
# 权重在 cpu 显式炸。
_NO_QT_TARGETS = ("embed_tokens.weight",)


def load_te_full(path=TE_PATH, device="cpu", dtype=torch.bfloat16, quant="int8"):
    """装配 visual + 50 层 language_model。lm_head 直接删：文件无该权重，
    MiniMax-H3 只读 hidden_states[50]，永远不走 vocab 投影（省 1.5GB 常驻）。

    `quant` 是装载档，返回 `(model, stats)`：**只认 `"int8"`** —— 文本塔的 Linear 保 int8 码
    直挂（`attach_qt`），**骨架走 meta 不实体化**，常驻 ~24 GiB，装载是磁盘读主导。
    码制事实由 `iter_entries` 按 header 执法，不嗅探文件名。
    量化的目的是省尺寸，能直挂就不展开：bf16 档（全量反量化常驻 ~48 GiB、实测装载 172 s）
    已删 —— 尺寸翻倍只为把前向从 int8 GEMM 换成 bf16。
    视觉塔与全部 norm / embedding 在检查点里本来就是 fp（实测 552 条 fp / 350 条 int8），
    照常按 dtype 落地；一条 int8 码都没接到 = 文件不是这一档，显式失败。
    """
    from pathlib import Path

    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

    quant = str(quant or "int8").lower()
    if quant != "int8":
        raise ValueError(f"TE 装载档只认 int8（有码就直挂，不因请求档反量化），收到 {quant!r}")
    model = build_empty(lambda: Qwen3VLForConditionalGeneration(te_full_config(path)),
                        device=device, dtype=dtype, param_device="meta")
    del model.lm_head
    model_keys = set(model.state_dict())
    seen, codes = set(), 0
    for entry in iter_entries(path, dtype, keep_nvfp4=False, keep_int4=False):
        kind, key = entry[0], entry[1]
        if key.startswith("visual."):
            target = "model." + key
        elif key.startswith("model."):
            target = "model.language_model." + key[len("model."):]
        else:
            continue  # lm_head / mtp.* 与 MiniMax-H3 的条件出口无关
        if target not in model_keys:
            raise KeyError(f"te key {key} -> {target} not in Qwen3VL full model")
        if kind == "fp":
            put_param(model, target, entry[2], dtype=dtype)
        elif kind == "int8":
            _, _, qdata, scale, convrot, group = entry
            if target.endswith(_NO_QT_TARGETS):
                put_param(model, target,
                          dequant_int8_weight(qdata, scale, convrot, group, dtype, key),
                          dtype=dtype)
            else:
                attach_qt(model, target, qt_from(qdata, scale, dtype, convrot, group))
                codes += 1
        else:
            raise KeyError(f"TE 检查点出现未接的量化条目 {kind}：{key}"
                           f"（本装载器只接 int8 码与 fp 张量，换码制要显式支持）")
        seen.add(target)
    missing = sorted(model_keys - seen - {"model.language_model.norm.weight"})
    if missing:
        raise KeyError(f"TE(full): {len(missing)} params not filled, e.g. {missing[:4]}")
    if not codes:
        raise KeyError(f"TE(full): {Path(str(path)).name} 里一条 int8 码都没接到"
                       f"（{len(seen)} 条全是 fp）—— 这份文件不是 int8 档，显式拒绝")
    norm = model.get_submodule("model.language_model.norm")
    with torch.no_grad():
        # 文件无 final norm：conditioning 取 norm 之前的层输出，占位值不进数值路径。
        # meta 骨架上它是未实体化参数（`fill_` 在 meta 上静默无效），必须走 put_param 落地。
        put_param(model, "model.language_model.norm.weight",
                  torch.ones(tuple(norm.weight.shape), dtype=dtype, device="cpu"))
    model.eval()
    return model, {"quant": quant, "int8_weights": codes, "params": len(seen)}


def load_donor_full(path, device="cpu", dtype=torch.bfloat16, rope_theta=5_000_000.0):
    """装配 donor 整模（visual + language_model），供视觉支标定 / 后续生产 donor 路。

    donor 件本来就是 int8_convrot —— 码在文件里，装载就是**保码直挂**（`attach_qt`）、
    骨架走 meta 不实体化、非量化项照常按 dtype 落地。**不反量化**：量化的目的就是省尺寸，
    反量化把省下的尺寸又花回去，只为把前向从 int8 GEMM 换成 bf16 —— 那是数值档的差别，
    装载档补不了。装载因此是磁盘读主导，没有逐张量 CPU 反量化的工时。

    donor 文件键布局（8B int8_convrot 实测 1258 键）：`model.visual.*` / `model.layers.*` /
    `model.embed_tokens.*` / `model.norm.weight` / `lm_head.*`，无 mtp / expert。映射：
    `model.visual.*` 原样（Qwen3VLModel.visual 同名），其余 `model.*` ->
    `model.language_model.*`；lm_head 跳过（H3 条件只读 hidden，不走 vocab 投影）。
    骨架走 meta、put_param 逐张量落地（与 load_te_full 同一套路，免整副骨架实体化的装载
    瞬态）。缺参显式拒（rotary/inv_freq 是计算出来的 buffer，不算缺）。返回 (model, stats)：
    num_layers / d_source 供钩子层数与投影维数校核。
    """
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

    from pathlib import Path

    cfg = donor_full_config(path, rope_theta=rope_theta)
    model = build_empty(lambda: Qwen3VLForConditionalGeneration(cfg),
                        device=device, dtype=dtype, param_device="meta")
    del model.lm_head
    model_keys = set(model.state_dict())
    seen = set()
    codes = 0
    for entry in iter_entries(path, dtype, keep_nvfp4=False, keep_int4=False):
        kind, key = entry[0], entry[1]
        if key.startswith("model.visual."):
            target = key
        elif key.startswith("model."):
            target = "model.language_model." + key[len("model."):]
        else:
            continue  # lm_head.* 与 MiniMax-H3 的条件出口无关
        if target not in model_keys:
            raise KeyError(f"donor key {key} -> {target} not in Qwen3VL full model")
        if kind == "fp":
            put_param(model, target, entry[2], dtype=dtype)
        elif kind == "int8":
            _, _, qdata, scale, convrot, group = entry
            if target.endswith(_NO_QT_TARGETS):
                put_param(model, target,
                          dequant_int8_weight(qdata, scale, convrot, group, dtype, key),
                          dtype=dtype)
            else:
                attach_qt(model, target, qt_from(qdata, scale, dtype, convrot, group))
                codes += 1
        else:
            raise KeyError(f"donor 检查点出现未接的量化条目 {kind}：{key}"
                           f"（本装载器只接 int8 码与 fp 张量，换码制要显式支持）")
        seen.add(target)
    missing = sorted(k for k in (model_keys - seen)
                     if "rotary" not in k and "inv_freq" not in k)
    if missing:
        raise KeyError(f"donor(full): {len(missing)} params not filled, e.g. {missing[:4]}")
    if not codes:
        raise KeyError(f"donor(full): {Path(str(path)).name} 里一条 int8 码都没接到"
                       f"（{len(seen)} 条全是 fp）—— donor 条件路要码直挂，这份文件不是 int8 档")
    model.eval()
    return model, {"num_layers": int(cfg.text_config.num_hidden_layers),
                   "d_source": int(cfg.text_config.hidden_size),
                   "params": len(seen), "quant": "int8", "int8_weights": codes}


def check_vision_geometry(cfg_left, cfg_right, left="target", right="donor"):
    """行对齐前提校验：两塔 patchify 几何必须全同（patch / temporal / in_ch / merge）。

    几何不同 = 视觉块 token 数不同 = donor/target 的 hidden 行对不齐，标定即无效；
    调用方（标定工具）在收数前执法，不合显式拒。
    """
    for field in ("patch_size", "temporal_patch_size", "in_channels", "spatial_merge_size"):
        if cfg_left[field] != cfg_right[field]:
            raise ValueError(
                f"视觉几何不合：{left}.{field}={cfg_left[field]} != {right}.{field}={cfg_right[field]}"
                f"（行对齐前提不成立，显式拒标定）")


def attach_te_streaming(model, device="cuda", buffer_device="cpu"):
    """视觉塔整块 + 文本逐层上卡前向，算完回 CPU（与纯文本腿同一套 hook 口径）。

    int8 档的 Linear.weight 是 QuantizedTensor（非 Parameter），`module.to()` 搬不动它 ——
    与 DiT 的 `attach_qt_streaming`（`parts/h3/dit.py`）同一套显式搬运口径：上卡时逐条
    `qt.to(device)`，回 CPU 时重新指回宿主那份（卡上副本交给分配器回收）。
    """
    from comfy_kitchen.tensor.base import QuantizedTensor

    groups = [model.model.visual, *model.model.language_model.layers]
    per_group = {}
    for group in groups:
        per_group[id(group)] = [(m, m.__dict__["weight"]) for m in group.modules()
                                if isinstance(m.__dict__.get("weight"), QuantizedTensor)]

    def pre(mod, inputs):
        mod.to(device)
        for m, qt in per_group[id(mod)]:
            m.weight = qt.to(device)

    def post(mod, inputs, output):
        mod.to(buffer_device)
        for m, qt in per_group[id(mod)]:
            m.weight = qt

    handles = []
    for group in groups:
        handles.append(group.register_forward_pre_hook(pre))
        handles.append(group.register_forward_hook(post))
    return handles


def patchify_image(pixels, vision_cfg):
    """原始像素 [0,1] [1,3,T,H,W] -> pixel_values + grid_thw。

    归一化用官方 Qwen3VL image processor 的 `(p - 0.5)/0.5`（`IMAGENET_STANDARD`），不是 CLIP 的
    0.485/0.229（那是 Qwen2VL 的常量）。先转成 Qwen 的 `[1,T,C,H,W]`，再按 `temporal_patch_size`
    重复末帧补帧（Qwen3VL processor 的 patchify 同款）。展平顺序 =
    `(t, h//m, w//m, m_h, m_w, c, tp, p, p)`，与官方 `patchify` 的
    `patches.permute(0,2,5,3,6,1,4,7)` 逐位对齐。
    2-D 行表 [total_patches, in*tp*p*p]：多图靠 cat 行表 + grid_thw 逐图切分，与 processor 出口同形。
    image token 数 = `t*h*w / m**2`，与锚点条件行数（`rows_per_frame`）天然相等。
    """
    p, tp, m, c = (vision_cfg["patch_size"], vision_cfg["temporal_patch_size"],
                   vision_cfg["spatial_merge_size"], vision_cfg["in_channels"])
    px = pixels.permute(0, 2, 1, 3, 4)  # [1,T,C,H,W]
    mean = torch.tensor(VISION_MEAN, dtype=px.dtype).view(1, 1, 3, 1, 1)
    std = torch.tensor(VISION_STD, dtype=px.dtype).view(1, 1, 3, 1, 1)
    px = (px - mean) / std
    if pad := -px.shape[1] % tp:
        px = torch.cat([px, px[:, -1:].expand(-1, pad, -1, -1, -1)], dim=1)
    grid_t, grid_h, grid_w = px.shape[1] // tp, px.shape[3] // p, px.shape[4] // p
    patches = px.view(1, grid_t, tp, c, grid_h // m, m, p, grid_w // m, m, p)
    patches = patches.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    flat = patches.reshape(grid_t * grid_h * grid_w, c * tp * p * p)
    return flat, [grid_t, grid_h, grid_w]


def build_presentation(tokenizer, prompt, grids, merge_size, text_tag=1, video_tag=0):
    """fl2va presentation：`"<Picture i>: "` + vision block + prompt -> (token_ids, token_tags)。

    官方逐条口径（`MiniMaxH3FL2VATextEncoderStep`）：无 chat 模板、无特殊 token；标签是文本 tag，
    vision block（含 vision_start/end）整段打 video_tag。`grids` 是逐锚点的 `[t,h,w]`，packed 顺序。
    """
    ids, tags = [], []
    for index, (gt, gh, gw) in enumerate(grids):
        num_image_tokens = gt * gh * gw // merge_size**2
        label_ids = tokenizer(f"<Picture {index + 1}>: ", add_special_tokens=False)["input_ids"]
        vision_ids = ([tokenizer.convert_tokens_to_ids(VISION_START)]
                      + [tokenizer.convert_tokens_to_ids(IMAGE_PAD)] * num_image_tokens
                      + [tokenizer.convert_tokens_to_ids(VISION_END)])
        ids += label_ids + vision_ids
        tags += [text_tag] * len(label_ids) + [video_tag] * len(vision_ids)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids += prompt_ids
    tags += [text_tag] * len(prompt_ids)
    return ids, tags


def build_ref_presentation(tokenizer, prompt, segments, merge_size, text_tag=1, video_tag=0):
    """ref2va presentation：按 packed 顺序逐参考加标签 + 视觉块，最后 prompt 原文。

    `segments` 是有序参考段：
      - `{"kind": "image", "tokens": n, "has_audio": False}`
      - `{"kind": "video", "blocks": [(timestamp, n), ...], "has_audio": bool}`
      - `{"kind": "audio", "has_audio": True}`（纯标签，波形不进条件器）
    编号按模态各自计数；带音轨的参考先出 `"<Audio j>: "`，再出 `"<Video k>: "`（官方行序）。
    视觉块 = `<|vision_start|>` + pad×n + `<|vision_end|>`，整段打 video_tag。
    """
    pad = {"image": IMAGE_PAD, "video": VIDEO_PAD, "audio": None}

    def text(value):
        ids = tokenizer(value, add_special_tokens=False)["input_ids"]
        return ids, [text_tag] * len(ids)

    def vision(kind, num_tokens):
        pad_token = pad[kind]
        ids = ([tokenizer.convert_tokens_to_ids(VISION_START)]
               + [tokenizer.convert_tokens_to_ids(pad_token)] * num_tokens
               + [tokenizer.convert_tokens_to_ids(VISION_END)])
        return ids, [video_tag] * len(ids)

    token_ids, token_tags = [], []

    def emit(segment):
        token_ids.extend(segment[0])
        token_tags.extend(segment[1])

    counts = {"image": 0, "video": 0, "audio": 0}
    for segment in segments:
        kind = segment["kind"]
        if segment.get("has_audio"):
            counts["audio"] += 1
            emit(text(f"<Audio {counts['audio']}>: "))
        if kind == "image":
            counts["image"] += 1
            emit(text(f"<Picture {counts['image']}>: "))
            emit(vision("image", int(segment["tokens"])))
        elif kind == "video":
            counts["video"] += 1
            emit(text(f"<Video {counts['video']}>: "))
            for timestamp, num_tokens in segment["blocks"]:
                emit(text(f"<{timestamp:.1f} seconds>"))
                emit(vision("video", int(num_tokens)))
        elif kind != "audio":
            raise ValueError(f"reference kind must be image/video/audio, got {kind!r}")
    emit(text(prompt))
    return token_ids, token_tags


@torch.no_grad()
def encode_presentation(model, tokenizer, token_ids, pixel_values, grid_thw, layer, device, dtype,
                        pixel_values_videos=None, video_grid_thw=None):
    """presentation -> (1,N,5120) 第 layer 层未归一化 hidden。

    `pixel_values` = [total_patches, in*tp*p*p]，`grid_thw` = [num_images, 3]（与 processor 出口同形）；
    参考视频的块走 `pixel_values_videos` / `video_grid_thw`（Qwen3VL video processor 的同名出口）。
    Qwen 内部的 `mm_token_type_ids`（0 text / 1 image / 2 video）在这里现算，只驱动 mrope 布局，
    与 MiniMax-H3 的 `token_tags` 无关。
    """
    lm = model.model.language_model
    ids_t = torch.tensor([token_ids], dtype=torch.long, device=device)
    mm = torch.zeros_like(ids_t)
    mm[ids_t == tokenizer.convert_tokens_to_ids(IMAGE_PAD)] = 1
    mm[ids_t == tokenizer.convert_tokens_to_ids(VIDEO_PAD)] = 2
    lm.embed_tokens.to(device)
    lm.rotary_emb.to(device)
    lm.norm.to(device)
    captured = {}

    def grab(mod, inputs, output):
        captured["h"] = output

    handle = lm.layers[layer - 1].register_forward_hook(grab)
    vision_kwargs = {}
    if pixel_values is not None:
        vision_kwargs.update(pixel_values=pixel_values.to(device, dtype),
                             image_grid_thw=grid_thw.to(device, dtype=torch.long))
    if pixel_values_videos is not None:
        vision_kwargs.update(pixel_values_videos=pixel_values_videos.to(device, dtype),
                             video_grid_thw=video_grid_thw.to(device, dtype=torch.long))
    try:
        model.model(
            input_ids=ids_t,
            attention_mask=torch.ones_like(ids_t),
            mm_token_type_ids=mm,
            use_cache=False,
            **vision_kwargs,
        )
    finally:
        handle.remove()
    lm.embed_tokens.to("cpu")
    return captured["h"]
