"""生图家族键映射（M5a）：Qwen-Image 2.1 DiT / Qwen 两套 VAE / Qwen3-VL TE / Fun-ControlNet。

纯函数：只改键名与做张量切分，不建图、不搬权重。量化附属键
（.comfy_quant / .weight_scale）不进映射表，由 neolab.quant_bridge 处理。

键形事实来自 reports/images/keymap.md（a1）与 reports/images/shapes.md（a2）：
  - DiT 与 QwenImage21Transformer2DModel 同表，只有 img_mlp.gate_up 一拆二（前=gate_layer，后=proj）；
    控制网的 control_blocks.N.img_mlp.gate_up 用同一条规则。
  - VAE 权重侧是上游 HF 命名族，两套同族但层级不同：
      vae_qwen（Qwen-Image 1.0，5D 因果卷积）：encoder.downsamples.N 是**扁平**索引，
        与 diffusers encoder.down_blocks.N 逐号对齐；decoder.upsamples.N 是 4 槽一组
        （3 x resnet + 1 x upsample），对应 decoder.up_blocks.N//4 . resnets.N%4。
      vae_q21（2.1，4D 卷积 + 时序 1）：encoder.downsamples.L.downsamples.M 嵌套，
        对应 encoder.down_blocks.L . resnets.M / downsampler。
    权重侧的根层 conv1/conv2 就是 diffusers 的 quant_conv/post_quant_conv。
  - TE 权重侧是裸 Qwen3-VL 语言塔（model.*），transformers 里挂在 model.language_model.*；
    visual 塔与 lm_head 原样透传。
"""
import re

from neolab.quant.sidecar import QUANT_SIDECAR, is_sidecar   # 判定住在 quant/，此处透传


def collapse(key):
    """数字下标段折叠成 N，用于键集级别比对（逐段替换，不吞点）。"""
    return ".".join("N" if tok.isdigit() else tok for tok in key.split("."))


# ---------------- DiT（Qwen-Image 2.1）+ 控制网共用的 MLP 融合 ----------------

GATE_UP = ".img_mlp.gate_up.weight"
# 融合权重行序 = [gate; up]，所以前半给 gate_layer（SiLU 门），后半给 proj。
# a3 用 ComfyUI 同权重前向对账确认：半区交换后 block0 MLP cos 从 0.7998 变 0.99982。
GATE_UP_TARGETS = (".img_mlp.gate_layer.weight", ".img_mlp.proj.weight")  # diffusers SwiGLU 两半


def split_gate_up(weight):
    """融合 [gate; up] -> (gate_layer, proj)。

    diffusers QwenImage21SwiGLUFeedForward: forward = out(silu(gate_layer(x)) * proj(x))。
    行序不能靠 diffusers 自己的 to_fused() 推：那是融合/拆开两形态的自洽约定，
    与权重文件无关；文件行序由 ComfyUI 前向数值对账确认。
    """
    half = weight.shape[0] // 2
    return weight.narrow(0, 0, half), weight.narrow(0, half, half)


def map_dit_keys(keys):
    """Q21 检查键 -> QwenImage21Transformer2DModel 键（透传 + gate_up 拆二）。"""
    pairs = []
    for key in keys:
        if is_sidecar(key):
            continue
        if key.endswith(GATE_UP):
            root = key[: -len(GATE_UP)]
            pairs.extend((key, root + suffix) for suffix in GATE_UP_TARGETS)
            continue
        pairs.append((key, key))
    return pairs


# ---------------- TE（Qwen3-VL） ----------------

TE_TEXT_PREFIX = "model.language_model."


def map_te_key(key):
    """裸 Qwen3-VL 权重键 -> transformers Qwen3VLForConditionalGeneration 键。

    model.* -> model.language_model.*；model.visual.*、lm_head.* 原样（transformers 同名）。
    te_4b 无 lm_head.weight：装载侧显式判可缺失（编码不需要 lm_head）。
    """
    if is_sidecar(key) or key.startswith("__metadata__"):
        return None
    if key.startswith("model.visual.") or key.startswith("lm_head."):
        return key
    if key.startswith("model."):
        return TE_TEXT_PREFIX + key[len("model."):]
    return key


def map_te_keys(keys):
    return [(k, map_te_key(k)) for k in keys if not is_sidecar(k) and k != "__metadata__"]


# ---------------- Fun-ControlNet（自研类，a4） ----------------

def map_controlnet_key(key):
    """控制网权重键 -> 自研类键（1:1 透传，自研类按权重命名建模）。

    与 diffusers QwenImageControlNetModel 不同物种（reports/images/keymap.md 第 3 节），
    不改名；gate_up 拆分沿用 map_dit_keys。
    """
    if is_sidecar(key) or key.startswith("__metadata__"):
        return None
    return key



# ---------------- VAE（两套 Qwen VAE 同族命名） ----------------

_ROOT_CONV = {"conv1": "quant_conv", "conv2": "post_quant_conv"}

# 权重侧 ResidualBlock 是 Sequential 下标（0=norm1, 2=conv1, 3=norm2, 6=conv2）
_RESIDUAL = {
    "residual.0.gamma": "norm1.gamma",
    "residual.2.weight": "conv1.weight",
    "residual.2.bias": "conv1.bias",
    "residual.3.gamma": "norm2.gamma",
    "residual.6.weight": "conv2.weight",
    "residual.6.bias": "conv2.bias",
    "shortcut.weight": "conv_shortcut.weight",
    "shortcut.bias": "conv_shortcut.bias",
}

# middle 序列两侧一致：[resnet, attention, resnet]；下标随实现可变，按键集结构判定
_MIDDLE_ATTN_TAILS = ("norm.gamma", "to_qkv.weight", "to_qkv.bias", "proj.weight", "proj.bias")

# 上游个别实现给 LayerNorm 加仿射 weight/bias（diffusers 图是 gamma-only）：这类键显式判
# None，装载侧校验 weight≈1 / bias≈0 后丢弃。本地两套权重里没有这类键（规则是防御性的）。
VAE_EXTRA_TAILS = ("residual.0.weight", "residual.0.bias", "head.0.weight")

# 两侧同名透传的采样层尾键
_PASSTHROUGH = ("resample.1.weight", "resample.1.bias", "time_conv.weight", "time_conv.bias")

_HEAD = {
    ("0", "gamma"): "norm_out.gamma",
    ("0", "bias"): "norm_out.bias",
    ("2", "weight"): "conv_out.weight",
    ("2", "bias"): "conv_out.bias",
}


def _middle_attn(keys, side):
    """middle 序列里的 attention 块下标（有 to_qkv / norm.gamma 的那些）。"""
    pref = f"{side}.middle."
    return sorted({int(k.split(".")[2]) for k in keys
                   if k.startswith(pref) and (".to_qkv." in k or k.endswith(".norm.gamma"))})


def map_vae_key(key, keys=None):
    """上游 Qwen VAE 键 -> diffusers AutoencoderKLQwenImage / AutoencoderKLQwenImage21 键；None = 无对应。

    keys：同一侧的完整键集，用于判定 middle 序列里哪些下标是 attention 块（缺省按 [resnet, attn, resnet]）。
    """
    if is_sidecar(key) or key.startswith("__metadata__"):
        return None

    m = re.fullmatch(r"(conv1|conv2)\.(weight|bias)", key)
    if m:
        return f"{_ROOT_CONV[m.group(1)]}.{m.group(2)}"

    m = re.fullmatch(r"(encoder|decoder)\.conv1\.(weight|bias)", key)
    if m:
        return f"{m.group(1)}.conv_in.{m.group(2)}"

    m = re.fullmatch(r"(encoder|decoder)\.head\.(\d+)\.(weight|bias|gamma)", key)
    if m:
        tail = _HEAD.get((m.group(2), m.group(3)))
        return None if tail is None else f"{m.group(1)}.{tail}"

    m = re.fullmatch(r"(encoder|decoder)\.middle\.(\d+)\.(.+)", key)
    if m:
        side, idx, tail = m.group(1), int(m.group(2)), m.group(3)
        attn = _middle_attn(keys, side) if keys else [1]
        if tail in _MIDDLE_ATTN_TAILS:
            return f"{side}.mid_block.attentions.{attn.index(idx)}.{tail}" if idx in attn else None
        before = sum(1 for j in attn if j < idx)
        renamed = _RESIDUAL.get(tail)
        if renamed is None:
            return None
        return f"{side}.mid_block.resnets.{idx - before}.{renamed}"

    # 2.1：嵌套两级 -> down_blocks.L . resnets.M / downsampler / upsampler
    m = re.fullmatch(r"(encoder|decoder)\.(?:down|up)samples\.(\d+)\.(?:down|up)samples\.(\d+)\.(.+)", key)
    if m:
        side, L, M, tail = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        blocks = "down_blocks" if side == "encoder" else "up_blocks"
        renamed = _RESIDUAL.get(tail)
        if renamed is not None:
            return f"{side}.{blocks}.{L}.resnets.{M}.{renamed}"
        if tail.startswith(("resample.", "time_conv.")):
            sample = "downsampler" if side == "encoder" else "upsampler"
            return f"{side}.{blocks}.{L}.{sample}.{tail}"
        return None

    # 1.0 编码器：扁平索引与 down_blocks 逐号对齐
    m = re.fullmatch(r"encoder\.downsamples\.(\d+)\.(.+)", key)
    if m:
        tail = _RESIDUAL.get(m.group(2))
        if tail is None:
            if m.group(2) not in _PASSTHROUGH:
                return None
            tail = m.group(2)
        return f"encoder.down_blocks.{int(m.group(1))}.{tail}"

    # 1.0 解码器：4 槽一组（3 x resnet + 1 x upsample）
    m = re.fullmatch(r"decoder\.upsamples\.(\d+)\.(.+)", key)
    if m:
        n, raw = int(m.group(1)), m.group(2)
        tail = _RESIDUAL.get(raw)
        if tail is None:
            if raw not in _PASSTHROUGH:
                return None
            tail = raw
        block, slot = n // 4, n % 4
        if slot == 3:
            if tail.startswith(("resample.", "time_conv.")):
                return f"decoder.up_blocks.{block}.upsamplers.0.{tail}"
            return None
        return f"decoder.up_blocks.{block}.resnets.{slot}.{tail}"

    return None


def map_vae_keys(keys):
    return [(k, map_vae_key(k, keys)) for k in keys if not is_sidecar(k) and k != "__metadata__"]


def fit_shape(tensor, target):
    """权重侧 5D（时序 1 的因果 conv3d）-> 2.1 模板 4D 的形状归一。

    2.1 VAE 权重从视频版打包：时序维恒为 1，diffusers 的 2.1 类用 2D 卷积。
    只做安全的 5->4 squeeze（dim2 == 1），其它形状差异交给装载侧逐参数仲裁。
    """
    target = tuple(target)
    if tensor.dim() == len(target) + 1 and tensor.shape[2] == 1:
        tensor = tensor.squeeze(2)
    if tuple(tensor.shape) == target:
        return tensor
    raise ValueError(f"shape {tuple(tensor.shape)} not loadable into {target}")


__all__ = [
    "GATE_UP",
    "VAE_EXTRA_TAILS",
    "collapse",
    "fit_shape",
    "is_sidecar",
    "map_controlnet_key",
    "map_dit_keys",
    "map_te_key",
    "map_te_keys",
    "map_vae_key",
    "map_vae_keys",
    "split_gate_up",
]

