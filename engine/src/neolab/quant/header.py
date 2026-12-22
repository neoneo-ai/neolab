"""safetensors header 读取（全库唯一一份）：长度前缀 + JSON + 数据基址 + 量化元数据。

此前有两份实现（`quant_bridge.read_header` 与 `inspect_files.read_header`），S1 合并到这里：
  read_header(path)     -> {权重键: {dtype, shape, data_offsets}}   装载侧
  read_header_ex(path)  -> (header, metadata, base)                 解剖侧（header 已去 __metadata__）

**纯 stdlib**（json + struct）：dtype 名 -> torch dtype 的映射表在 `quant/dequant.py`，
解剖工具（`tools/inspect_files.py`）因此不需要 torch。
"""
import json
import struct

from neolab.quant.sidecar import QUANT_SIDECAR, is_sidecar


def header_len(path):
    with open(path, "rb") as fh:
        return struct.unpack("<Q", fh.read(8))[0]


def read_header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n))


def read_header_ex(path):
    """解剖侧口径：header 去掉 __metadata__，附带 metadata 与数据基址（张量偏移基准）。"""
    header = read_header(path)
    metadata = header.pop("__metadata__", {})
    return header, metadata, 8 + header_len(path)


def data_base(path):
    """张量 data_offsets 的字节基准 = 8 字节长度前缀 + header 长度。"""
    return 8 + header_len(path)


def entry_span(entry):
    """官方 safetensors 写 data_off；老写者（ComfyUI/transformers 导出链）写 data_offsets。"""
    span = entry.get("data_off") or entry.get("data_offsets")
    if not span:
        return None
    return span[0], span[1]


def quant_keys(header, key):
    """附属键有两种命名：<key>.comfy_quant 与 <prefix>.comfy_quant（key 去掉 .weight）。
    本地 ComfyUI 检查全部是后者。返回 (quant_key, scale_key) 或 (None, None)。"""
    if key + ".comfy_quant" in header:
        return key + ".comfy_quant", key + ".weight_scale"
    if key.endswith(".weight"):
        base = key[:-len(".weight")]
        if base + ".comfy_quant" in header:
            return base + ".comfy_quant", base + ".weight_scale"
    return None, None


def parse_quant(quant):
    """comfy_quant JSON -> (format, convrot, group)。

    本地文件的 schema：{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}；
    兼容旧式 {"format": "int8", "grid": [-1], "convrot": {"group": 256}}。
    """
    fmt = quant.get("format", "int8")
    conv = quant.get("convrot", False)
    group = quant.get("convrot_groupsize", 0)
    if isinstance(conv, dict):
        group = conv.get("group", group)
        conv = True
    return fmt, bool(conv), int(group or 0)


# ---------------- ComfyUI repack 形态：键名前缀归一 + header 量化形态 ----------------
# ComfyUI 生态的 repack 把整副权重键挂在 `model.diffusion_model.` 前缀下（`UNETLoader` 的
# 标准命名）。家族签名与装载层按裸键建模，前缀一剥就是同一张骨架：真机 Krea2 目录 17 发
# 前缀 repack 剥前缀后与已验裸键文件逐键相等（键集双向差集为空、形状零处不一致）。
MODEL_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")


def strip_model_prefix(keys):
    """整副键带同一个已知前缀时剥掉它，返回 (键列表, 前缀)；混合前缀不剥（防半新半旧误判）。"""
    keys = list(keys)
    if not keys:
        return keys, ""
    for prefix in MODEL_PREFIXES:
        if all(k.startswith(prefix) for k in keys):
            return [k[len(prefix):] for k in keys], prefix
    return keys, ""


def strip_prefix_key(key, prefix):
    """单键剥前缀（与 `strip_model_prefix` 同一条前缀，装载侧逐键用）。"""
    return key[len(prefix):] if prefix and key.startswith(prefix) else key


# ---------------- LoRA 键形归一（家族 LoRA 签名的共用底座） ----------------
# LoRA 文件的键 = `<基模权重键> + LoRA 尾巴`。尾巴有四档低秩对（diffusers / qwen 默认档 /
# ComfyUI 原生 / 原生 default 档），另有 LyCORIS-LoKr 的 `lokr_w1/w2`、LoCon 的 `A/B`、
# 全秩 `diff` 与标量 `alpha`（alpha 键 = `<基模键>.weight.alpha`，剥完还要剥 `.weight`）。
# 家族签名只吃归一后的尾巴，前缀与档位在这一点收敛。
LORA_TAIL_SUFFIXES = (".lora_A.default.weight", ".lora_B.default.weight",
                      ".lora_A.weight", ".lora_B.weight",
                      ".lora_down.default.weight", ".lora_up.default.weight",
                      ".lora_down.weight", ".lora_up.weight",
                      ".lokr_w1", ".lokr_w2", ".lokr_w1_a", ".lokr_w2_a",
                      ".A", ".B", ".diff", ".alpha")
# 文本塔/编码器侧尾巴（kohya 与 diffusion-pipe 爱顺带训的那一支）：家族签名不看它们。
LORA_SIDE_PATHS = ("lora_te", "text_encoder", "vision_model", "embed_tokens",
                   "text_embedder", "pooler", "text_projection")


def collapse_key(key):
    """数字段折叠成 N（键集级别比对：逐段替换，不吞点）。"""
    return ".".join("N" if tok.isdigit() else tok for tok in key.split("."))


def lora_tails(keys):
    """LoRA 键集合 -> 归一尾巴集合（家族 LoRA 签名的输入）。

    三步归一：逐键剥 ComfyUI repack 前缀（`MODEL_PREFIXES` 同一张表）→ 剥 LoRA 尾巴
    （`LORA_TAIL_SUFFIXES`：低秩对四档 + LoKr/LoCon/全秩/alpha）→ 数字段折成 N。
      `diffusion_model.transformer_blocks.0.attn.to_out.0.lora_A.weight`
          -> `transformer_blocks.N.attn.to_out.N`
      `transformer.blocks.0.attn.wq.lora_B.weight`
          -> `blocks.N.attn.wq`
      `lora_unet_blocks_0_attn_qkv_proj.lora_down.weight`
          -> `lora_unet_blocks_N_attn_qkv_proj`
      `diffusion_model.blocks.0.attn.gate.weight.alpha`
          -> `blocks.N.attn.gate`
    非 LoRA 键（整权重、量化附属键）不进集合。
    """
    keys = [k for k in keys if k != "__metadata__" and not is_sidecar(k)]
    _, prefix = strip_model_prefix(keys)
    tails = set()
    for key in keys:
        k = strip_prefix_key(key, prefix)
        suffix = next((s for s in LORA_TAIL_SUFFIXES if k.endswith(s)), None)
        if suffix is None:
            continue
        k = k[: -len(suffix)]
        if k.endswith(".weight"):
            k = k[: -len(".weight")]        # alpha 键 = `<基模键>.weight.alpha`
        tails.add(collapse_key(k))
    return tails


def lora_dit_tails(keys):
    """LoRA 键 -> **DiT 侧**尾巴（文本塔/编码器侧的附属尾巴不进家族签名）。

    kohya 与 diffusion-pipe 的 LoRA 常把 TE 侧一起训进同一个文件（`lora_te1_*`、
    `text_encoders.transformer.model.layers.N.*`、`embed_tokens`）。这些尾巴是"顺带训的文本塔"，
    不是"这发 LoRA 属于哪个 DiT 家族"的证据：拿它们当负标记，会把带 TE 侧的 H3 LoRA
    判成无家（本机实测 12 发 kohya H3 LoRA 因此落空），把 LLM 的 LoRA 判成 H3。
    签名只看 DiT 侧尾巴；整发只剩 TE 侧尾巴 = 零命中（引擎的 LoRA 注入只作用于 DiT）。
    """
    return {t for t in lora_tails(keys) if not any(p in t for p in LORA_SIDE_PATHS)}


def lora_tail_marks(tail):
    """尾巴 -> 家族签名可比对的标记集合（整串 + 末 1/2/3 段的点号形与下划线平铺形）。

    家族签名按**末段精确匹配**判家族，不用子串：`img_mlp.gate_up`（Q21 融合 MLP）含子串
    `mlp.gate`（Krea2 的 MLP 标记）—— 子串匹配会让 Q21 的 LoRA 命中 Krea2 签名。
    kohya 平铺档（`lora_unet_blocks_N_attn_qkv_proj`）没有点号分段，末段只能在下划线形里取，
    所以点号形与下划线形都给到末三段（`attn_qkv_proj` 是末三段，不是末两段）。
    """
    segs = tail.split(".")
    flat = tail.replace(".", "_").split("_")
    marks = {tail}
    for n in (1, 2, 3):
        marks |= {".".join(segs[-n:]), "_".join(flat[-n:])}
    return marks


def read_json_tensor(path, header, key):
    """safetensors 里装 JSON 的 U8 张量（`.comfy_quant`）：直读字节，不碰 torch。"""
    info = header[key]
    start, end = entry_span(info)
    with open(path, "rb") as fh:
        fh.seek(data_base(path) + start)
        return json.loads(fh.read(end - start).decode("utf-8", "replace"))


def quant_layers_meta(header):
    """ComfyUI 官方 fp8_scaled / nvfp4 的层表：`__metadata__._quantization_metadata.layers`。"""
    raw = header.get("__metadata__", {}).get("_quantization_metadata")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return data.get("layers", {}) if isinstance(data, dict) else {}


def layer_spec(header, key, layers=None):
    """层表按**裸基键**记账（`blocks.0.attn.out_proj`），repack 前缀要先剥掉再查。

    真机 `MiniMaxH3/NSW/10Eros_Max_h3_fl2va_pruned_int8_convrot.safetensors` 是
    `model.diffusion_model.` 前缀 + 层表 int8_tensorwise（无逐键 `.comfy_quant`）：
    按带前缀的基键查层表必然落空，落空处默认 fp8 → int8 码被当 fp8 反量化 = 静默错值。
    """
    layers = quant_layers_meta(header) if layers is None else layers
    base = key.removesuffix(".weight")
    spec = layers.get(base)
    if spec is None:
        for prefix in MODEL_PREFIXES:
            if base.startswith(prefix):
                spec = layers.get(base[len(prefix):])
                if spec is not None:
                    break
    return spec if isinstance(spec, dict) else {}


def _quant_spec(path, header, key, layers=None):
    quant_key, _ = quant_keys(header, key)
    if quant_key is not None:
        try:
            return read_json_tensor(path, header, quant_key)
        except (OSError, ValueError, KeyError):
            return {}
    return layer_spec(header, key, layers)


def grouped_weight_info(header, key, spec=None):
    base = key.removesuffix(".weight")
    rel_key = base + ".weight_s_rel"
    if rel_key not in header:
        return None
    if spec is None:
        spec = layer_spec(header, key)
    group_size = int(spec.get("group_size", 16) or 16)
    info = header[key]
    rel = header[rel_key]
    if len(info["shape"]) != 2 or len(rel["shape"]) != 2:
        raise ValueError(f"grouped weight must be 2D: {key}")
    rows, cols = info["shape"]
    groups = rel["shape"][1]
    logical_k = groups * group_size
    if logical_k <= 0 or (cols * 8) % logical_k:
        raise ValueError(f"invalid grouped row geometry: {key}")
    bits = (cols * 8) // logical_k
    if bits not in (4, 6) or logical_k * bits != cols * 8:
        raise ValueError(f"invalid grouped row geometry: {key}")
    declared = spec.get("format", "")
    if declared == "w6a8_int8" and bits != 6:
        raise ValueError(f"w6a8 metadata does not match packed row: {key}")
    if declared == "asym_w4a8_int8" and bits != 4:
        raise ValueError(f"w4a8 metadata does not match packed row: {key}")
    form = "w6a8_int8" if bits == 6 else "w4a8_int8"
    return {"form": form, "shape": (rows, logical_k), "group_size": group_size, "bits": bits}


def int4_packed_keys(path, header):
    out = {}
    layers = quant_layers_meta(header)
    for key, info in header.items():
        if key == "__metadata__" or is_sidecar(key):
            continue
        if ".weight" not in key:
            continue
        base = key.removesuffix(".weight")
        if base + ".weight_s_rel" in header:
            out[key] = grouped_weight_info(header, key, _quant_spec(path, header, key, layers))
            continue
        if info.get("dtype") not in ("I8", "U8"):
            continue
        quant_key, _scale_key = quant_keys(header, key)
        if quant_key is None:
            continue
        try:
            fmt, _conv, _group = parse_quant(read_json_tensor(path, header, quant_key))
        except (OSError, ValueError, KeyError):
            continue
        if fmt == "convrot_w4a4":
            out[key] = {"form": "convrot_w4a4",
                        "shape": (info["shape"][0], info["shape"][1] * 2)}
    return out



def nvfp4_full_precision_layers(header):
    """层表里 `full_precision_matrix_mult` 为真的基键：ComfyUI 把这些层反量化成 fp 前向。"""
    return {base for base, spec in quant_layers_meta(header).items()
            if isinstance(spec, dict) and spec.get("full_precision_matrix_mult")}


def is_nvfp4_entry(header, key):
    """这组键是 nvfp4 码吗：权重是打包 U8 **且**带逐张量全局 scale（`.weight_scale_2`）。

    两个条件都要：只看 `weight_scale_2` 会把「plain 权重 + 残留 scale」误判成 fp4 码，
    反量化直接撞在 dtype 检查上（comfy_kitchen 的 `dequantize_nvfp4` 只吃 uint8）。
    """
    info = header.get(key, {})
    base = key.removesuffix(".weight")
    return info.get("dtype") == "U8" and base + ".weight_scale_2" in header


def logical_weight_shape(header, key, packed=None):
    """header 声明的形状 -> 逻辑形状。

    nvfp4 的权重张量在文件里是**打包存储**（两个 E2M1 挤一个 byte，`[rows, cols/2]` 的 U8），
    grouped 码（`convrot_w4a4` / `asym_w4a8_int8` / `w6a8_int8`）也按各自位宽还原：
    骨架与 `QuantizedTensor.shape` 要的是逻辑 `[rows, cols]`，不还原就会把骨架建窄一半
    （`krea2_cfg` 从 `tmlp.0.weight[1]` 这类键取宽度）。int8/fp8 码不打包，原样返回。

    `packed` 是 `int4_packed_keys(path, header)` 的打包信息表（打包判定要读 `.comfy_quant`，
    逐键读一次太贵，调用侧一次算好传进来）。
    """
    info = header[key]
    shape = list(info["shape"])
    base = key.removesuffix(".weight")
    if info.get("dtype") == "U8" and base + ".weight_scale_2" in header:
        shape[-1] *= 2
    elif isinstance(packed, dict) and key in packed:
        packed_info = packed[key]
        if packed_info.get("form") in ("w4a8_int8", "w6a8_int8"):
            return tuple(packed_info["shape"])
        shape[-1] *= 2
    elif packed and key in packed:
        shape[-1] *= 2
    return tuple(shape)


# header 形态 -> 请求档（`req.quant`）。plain = 无量化码，只有反量化档（bf16）跑得动。
# gguf_q8 = GGUF 的 Q8_0 码：装载期重量化成 int8_convrot 直挂（见 `quant/gguf.py`），
# 归 int8 档；gguf_fp = 纯 16 bit 直存，只有反量化档。
FORM_QUANT = {"nvfp4": "nvfp4", "int8_convrot": "int8", "int8_tensorwise": "int8",
              "fp8_scaled": "fp8", "fp8": "fp8", "gguf_q8": "int8", "gguf_fp": "",
              "convrot_w4a4": "int4", "w4a8_int8": "int4", "w6a8_int8": "int4",
              "mixed_w4a8_w6a8": "", "quantfunc": "", "plain": ""}
# convrot_w4a4 / w4a8_int8 / w6a8_int8 = int4 旧总档（comfy_kitchen 的 grouped 核，sm_80 起）。
# quantfunc = ComfyUI-QuantFunc 的运行时码制（qweight + proj_up/proj_down + smooth_factor）：
# 本引擎没有那个运行时，装载侧显式拒绝，形态侧只保证"看得见、不静默"。


def detect_quant_forms(path):
    """量化形态集合从 header 判，不看文件名。"""
    if str(path).lower().endswith(".gguf"):
        from neolab.quant.gguf import gguf_quant_form
        form = gguf_quant_form(path)
        return {form} if form else set()
    header = read_header(path)
    layers = quant_layers_meta(header)
    if "quantfunc_model_id" in header.get("__metadata__", {}):
        return {"quantfunc"}
    forms = set()
    for key, info in header.items():
        if key == "__metadata__" or key.endswith(QUANT_SIDECAR):
            continue
        base = key.removesuffix(".weight")
        if base + ".weight_s_rel" in header:
            packed_info = grouped_weight_info(header, key, _quant_spec(path, header, key, layers))
            forms.add(packed_info["form"])
            continue
        if is_nvfp4_entry(header, key):
            forms.add("nvfp4")
            continue
        quant_key, _scale_key = quant_keys(header, key)
        if quant_key is not None:
            try:
                fmt, convrot, _ = parse_quant(read_json_tensor(path, header, quant_key))
            except (OSError, ValueError, KeyError):
                fmt, convrot = "", False
            if fmt.startswith("nvfp4"):
                forms.add("nvfp4")
            elif fmt.startswith("int8"):
                forms.add("int8_convrot" if convrot else "int8_tensorwise")
            elif fmt == "convrot_w4a4":
                forms.add("convrot_w4a4")
            elif fmt:
                forms.add(fmt)
            continue
        if base + ".weight_scale" in header:
            spec = layer_spec(header, key, layers)
            fmt = spec.get("format", "fp8_scaled")
            if fmt.startswith("int8"):
                forms.add("int8_convrot" if spec.get("convrot") else "int8_tensorwise")
            elif fmt == "convrot_w4a4":
                forms.add("convrot_w4a4")
            else:
                forms.add("fp8_scaled" if fmt in ("fp8_scaled", "float8_e4m3fn") else fmt)
            continue
        if info.get("dtype") == "F8_E4M3":
            forms.add("fp8")
    return forms


def quant_form_from_forms(forms):
    if not forms:
        return "plain"
    gguf = forms & {"gguf_q8", "gguf_fp"}
    if gguf:
        return next(iter(gguf))
    if "quantfunc" in forms:
        return "quantfunc"
    if "w4a8_int8" in forms and "w6a8_int8" in forms:
        return "mixed_w4a8_w6a8"
    int8_forms = {"int8_convrot", "int8_tensorwise"}
    if "w6a8_int8" in forms and forms & int8_forms:
        return "w6a8_int8"
    if "w4a8_int8" in forms and forms & int8_forms:
        return "w4a8_int8"
    for form in ("nvfp4", "int8_convrot", "int8_tensorwise", "convrot_w4a4", "w4a8_int8", "w6a8_int8"):
        if form in forms:
            return form
    for form in ("fp8_scaled", "fp8"):
        if form in forms:
            return form
    return "plain"


def detect_quant_form(path):
    """量化形态从 header 判，不看文件名：文件名会骗人。"""
    return quant_form_from_forms(detect_quant_forms(path))
