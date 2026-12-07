"""H3 文本条件器：Qwen3-VL-32B 截断 50 层（本地 ComfyUI H3 TE 权重，int8_convrot）。

口径与 ComfyUI `comfy/text_encoders/minimax.py` 一致：
- presentation（t2va）= prompt 原文，无 chat 模板、无特殊 token；
- conditioning = 第 50 层未归一化 hidden（检查文件没有 final norm）；
- token tags 全 1（文本模态）。
纯文本路径不载 `visual.*`（视觉塔只服务 ref2va 的图像/视频块）。
"""

import gc
import json
import os

import torch

from neolab.quant.mount import build_empty, set_param
from neolab.quant.header import read_header
from neolab.quant.dequant import iter_weights

TE_PATH = os.environ.get(
    "NEO_TE", r"F:\models\text_encoders\qwen3vl_32b_minimax_h3_int8_convrot.safetensors")

# H3 的 tokenizer 就是 Qwen2 BPE（ComfyUI minimax.py 同源），任取一份本地副本即可
TOKENIZER_CANDIDATES = (
    os.environ.get("NEO_TE_TOKENIZER"),
    r"D:\Work\comfy-clean\ComfyUI\comfy\text_encoders\qwen25_tokenizer",
    r"D:\Work\comfy-workspace\ComfyUI\comfy\text_encoders\qwen25_tokenizer",
    r"D:\Work\projects\NeoStudio-Minimal-1.6.0\ComfyUI\comfy\text_encoders\qwen25_tokenizer",
)

# Qwen3-VL-32B text 配置（与文件形状逐项对齐：q 8192=64*128、kv 1024=8*128、ffn 25600）
TEXT_CONFIG = dict(
    vocab_size=151936, hidden_size=5120, num_hidden_layers=50,
    num_attention_heads=64, num_key_value_heads=8, head_dim=128,
    intermediate_size=25600, rope_theta=5_000_000.0, rms_norm_eps=1e-5,
    tie_word_embeddings=False,
)


def te_meta(path=TE_PATH):
    return json.loads(read_header(path)["__metadata__"]["minimax_h3_te"])


def te_signature(shapes):
    """这发 TE header 是不是 H3 conditioner（Qwen3-VL-32B 截断 50 层）的解剖。

    正标记（本机 header 实测）：`model.embed_tokens`(151936, 5120) + q_proj(8192, 5120)
    + ffn(25600, 5120) + 恰好 50 层（第 49 层在、第 50 层不在）。
    负标记：**没有 `model.norm.weight`**（conditioning = 第 50 层未归一化 hidden，文件没有 final
    norm —— 见模块 docstring）；4B/8B 档（hidden 2560/4096）与完整 64 层 Qwen3-VL-32B（>50 层、
    带 final norm）都不命中。
    """
    return (shapes.get("model.embed_tokens.weight") == (151936, 5120)
            and shapes.get("model.layers.0.self_attn.q_proj.weight") == (8192, 5120)
            and shapes.get("model.layers.0.mlp.gate_proj.weight") == (25600, 5120)
            and "model.layers.49.self_attn.q_proj.weight" in shapes
            and "model.layers.50.self_attn.q_proj.weight" not in shapes
            and "model.norm.weight" not in shapes)


def load_tokenizer(path=None):
    from transformers import AutoTokenizer

    for cand in (path,) + TOKENIZER_CANDIDATES if path else TOKENIZER_CANDIDATES:
        if cand and os.path.exists(os.path.join(cand, "vocab.json")):
            return AutoTokenizer.from_pretrained(cand, trust_remote_code=False)
    raise FileNotFoundError(
        "Qwen2 tokenizer not found; set NEO_TE_TOKENIZER to a dir with vocab.json/merges.txt")


def load_text_encoder(path=TE_PATH, device="cpu", dtype=torch.bfloat16):
    """装配 50 层 conditioner（CPU 常驻 bf16），返回 (model, dtype)。"""
    from transformers import Qwen3VLTextConfig, Qwen3VLTextModel


    cfg = dict(TEXT_CONFIG, num_hidden_layers=int(te_meta(path)["num_hidden_layers"]))
    model = build_empty(lambda: Qwen3VLTextModel(Qwen3VLTextConfig(**cfg)),
                        device=device, dtype=dtype)

    model_keys = set(model.state_dict())
    seen = set()
    for key, tensor in iter_weights(path, out_dtype=dtype):
        if not key.startswith("model."):
            continue  # visual.* / lm_head 与 t2va 纯文本无关
        target = key[len("model."):]
        if target not in model_keys:
            raise KeyError(f"te key {key} -> {target} not in Qwen3VLTextModel")
        set_param(model, target, tensor)
        seen.add(target)
    missing = sorted(model_keys - seen - {"norm.weight"})  # 文件无 final norm，靠 hook 取层输出
    if missing:
        raise KeyError(f"TE: {len(missing)} params not filled, e.g. {missing[:4]}")
    with torch.no_grad():
        model.norm.weight.data.fill_(1.0)  # 占位；conditioning 取 norm 之前的层输出
    model.eval()
    return model, dtype


def attach_layer_streaming(model, device="cuda", buffer_device="cpu"):
    """逐层上卡前向，算完回 CPU：50 层 bf16 单层 ~1GB，与整模 50GB 解耦。"""

    def pre(mod, inputs):
        mod.to(device)

    def post(mod, inputs, output):
        mod.to(buffer_device)

    handles = []
    for layer in model.layers:
        handles.append(layer.register_forward_pre_hook(pre))
        handles.append(layer.register_forward_hook(post))
    return handles


@torch.no_grad()
def encode_prompt(model, tokenizer, prompt, device="cuda"):
    """prompt 原文 → (1, N, 5120) 第 50 层未归一化 hidden + token ids。"""
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if not ids:
        ids = [151643]

    model.embed_tokens.to(device)
    model.rotary_emb.to(device)
    model.norm.to(device)  # 输出丢弃，但 forward 仍会执行，需同设备
    captured = {}

    def grab(mod, inputs, output):
        captured["h"] = output

    handle = model.layers[-1].register_forward_hook(grab)
    try:
        model(
            input_ids=torch.tensor([ids], dtype=torch.long, device=device),
            attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=device),
            use_cache=False,
        )
    finally:
        handle.remove()
    model.embed_tokens.to("cpu")
    return captured["h"], ids


def free_text_encoder(model):
    """释放 50GB 条件器，给 DiT 腾内存。"""
    del model
    gc.collect()
    torch.cuda.empty_cache()
