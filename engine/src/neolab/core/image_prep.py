"""扩图补白（M9）：`ImagePadForOutpaint(feathering=0)` + `ImageScaleToTotalPixels(steps=32)`。

口径来源 = 源端 ComfyUI 节点本体：
  `nodes.py:2033 ImagePadForOutpaint` —— 补白填 **0.5 中灰**（`torch.ones(...)*0.5`，[0,1] 值域），
  不是黑；`feathering=0` 时 mask 在原始区为 0、补白区为 1，图像本体就是纯中灰（无羽化混合）。
  `comfy_extras/nodes_post_processing.py:249 ImageScaleToTotalPixels` —— 总像素按
  `megapixels * 1024 * 1024`（注意是 1024²，不是 1e6），边长 `round(x * scale / steps) * steps`。
扩图的调用口径（调用方侧备图，引擎不感知模式）：补白后的底图作为
**第 1 张参考图**进条件编码的 image_1 槽，目标画布走空潜变量，
再挂扩图 LoRA —— 没有 mask 条件、没有 VAE 潜变量条件。
所以本模块只是这条纯图像准备链（pad -> scale），产出交给现成的多参考编辑腿。
具体 preset 目录与 LoRA 文件是**调用方组合**（模式不是引擎概念，见 docs/architecture.md §5）。
"""
from pathlib import Path

from PIL import Image

OUTPAINT_FILL = 128          # 0.5 中灰（[0,1] 值域的 0.5 在 uint8 上是 127.5 -> 128）
PIXEL_STEPS = 32             # 源端 resolution_steps=32：边长落到 32 的倍数（VAE 8× + patch 2 对齐）


def scale_to_total_pixels(img, megapixels, steps=PIXEL_STEPS):
    """`ImageScaleToTotalPixels(lanczos, resolution_steps=steps)` 的 PIL 复刻。

    总像素 = `megapixels * 1024 * 1024`；边长 = `round(x * scale / steps) * steps`（源端逐式）。
    """
    w, h = img.size
    scale = (float(megapixels) * 1024 * 1024 / (w * h)) ** 0.5
    nw = max(steps, int(round(w * scale / steps)) * steps)
    nh = max(steps, int(round(h * scale / steps)) * steps)
    if (nw, nh) == (w, h):
        return img
    return img.resize((nw, nh), Image.LANCZOS)


def pad_for_outpaint(img, left, top, right, bottom, fill=OUTPAINT_FILL):
    """`ImagePadForOutpaint(feathering=0)` 的 PIL 复刻：补白区填中灰，无羽化。"""
    left, top, right, bottom = (max(0, int(v)) for v in (left, top, right, bottom))
    if not (left or top or right or bottom):
        return img
    w, h = img.size
    mode = img.convert("RGB").mode
    out = Image.new(mode, (w + left + right, h + top + bottom), (fill,) * 3)
    out.paste(img.convert("RGB"), (left, top))
    return out


def outpaint_canvas(src, pads, target_mp, ref_mp=0.0, steps=PIXEL_STEPS):
    """底图 -> (补白 -> 目标总像素) 的扩图参考图。

    `pads = (left, top, right, bottom)`（像素，源端 ImagePadForOutpaint 的同名参数）。
    `ref_mp > 0` 时先按 `ref_mp` 缩到参考档（源端 preset 的 `OUTPAINT_REF_MP` 腿：先缩底图
    再补白），再补白，最后按 `target_mp` 缩到目标画布（`TARGET_MP` 腿）。
    返回 {"image": PIL, "width", "height", "pads", "src_size"} —— 宽高就是引擎请求该用的画布。
    """
    l, t, r, b = pads
    img = Image.open(src).convert("RGB") if isinstance(src, (str, Path)) else src.convert("RGB")
    src_size = img.size
    if ref_mp and float(ref_mp) > 0:
        img = scale_to_total_pixels(img, float(ref_mp), steps)
    img = pad_for_outpaint(img, l, t, r, b)
    if target_mp and float(target_mp) > 0:
        img = scale_to_total_pixels(img, float(target_mp), steps)
    return {"image": img, "width": img.size[0], "height": img.size[1],
            "pads": [int(l), int(t), int(r), int(b)],
            "src_size": list(src_size), "steps": int(steps)}


__all__ = ["OUTPAINT_FILL", "PIXEL_STEPS", "outpaint_canvas", "pad_for_outpaint",
           "scale_to_total_pixels"]
