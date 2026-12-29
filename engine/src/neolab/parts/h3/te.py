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

# TE 权重路径：零件层不自带盘符缺省（R6）。生产链家族经 registry 解析后显式传路径；
# env `NEO_TE` 是独立跑工具（标定脚本一类）的覆盖口径。缺件显式拒，不猜盘符。
TE_PATH = os.environ.get("NEO_TE") or None

# H3 的 tokenizer 就是 Qwen2 BPE（ComfyUI minimax.py 同源），任取一份本地副本即可：
# 目录走 env/config（`NEO_TE_TOKENIZER`），不再写死机器本地盘符路径。
TOKENIZER_CANDIDATES = tuple(
    cand for cand in (os.environ.get("NEO_TE_TOKENIZER"),) if cand)


def _require_path(path, hint):
    """缺件显式拒（不静默降级）：path 为空 = 调用方没给、env 也没覆盖。"""
    if not path:
        raise FileNotFoundError(hint)
    return path

# Qwen3-VL-32B text 配置（与文件形状逐项对齐：q 8192=64*128、kv 1024=8*128、ffn 25600）
TEXT_CONFIG = dict(
    vocab_size=151936, hidden_size=5120, num_hidden_layers=50,
    num_attention_heads=64, num_key_value_heads=8, head_dim=128,
    intermediate_size=25600, rope_theta=5_000_000.0, rms_norm_eps=1e-5,
    tie_word_embeddings=False,
)


def te_meta(path=TE_PATH):
    path = _require_path(path, "TE path not given: pass it explicitly or set env NEO_TE")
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

    path = _require_path(path, "TE path not given: pass it explicitly or set env NEO_TE")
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


def donor_config_from_header(shapes, rope_theta=5_000_000.0, rms_norm_eps=1e-5):
    """从 header 形状反解 Qwen3-VL donor 配置（动态编码器定尺寸，借 tela 的口径）。

    header 给不出的（rope_theta / rms_norm_eps：ComfyUI safetensors 不带 config）落家族默认，
    GPU 标定时须对 donor 原 config.json 校一校 —— 错了影响 donor 表征质量，但标定与施加
    用同一发 donor、同一份配置，投影映射自洽（保真度由 donor 容量定，不由 rope_theta 绝对值定）。

    判据全走形状（键名尾巴会变、形状不变）：embed_tokens[vocab, hidden]、q_proj[q_out, hidden]
    （q_out = heads*head_dim）、q_norm[head_dim]、k_proj[kv_out, hidden]、gate_proj[ffn, hidden]、
    层数 = 最大 `model.layers.N.` 的 N+1。缺任一件 = 不是 Qwen3-VL 文本塔，显式拒。
    """
    embed = shapes.get("model.embed_tokens.weight")
    if not embed or len(embed) != 2:
        raise ValueError("donor header 无 model.embed_tokens.weight[vocab, hidden]（不是 Qwen3-VL 文本塔）")
    vocab_size, hidden_size = int(embed[0]), int(embed[1])
    layer_ids = [int(k.split(".")[2]) for k in shapes if k.startswith("model.layers.")]
    if not layer_ids:
        raise ValueError("donor header 无 model.layers.*（不是 Qwen3-VL 文本塔）")
    num_layers = max(layer_ids) + 1
    q = shapes.get("model.layers.0.self_attn.q_proj.weight")
    k = shapes.get("model.layers.0.self_attn.k_proj.weight")
    q_norm = shapes.get("model.layers.0.self_attn.q_norm.weight")
    gate = shapes.get("model.layers.0.mlp.gate_proj.weight")
    if not (q and k and q_norm and gate):
        raise ValueError("donor header 缺 layer-0 的 q_proj/k_proj/q_norm/gate_proj 形状（反解不出配置）")
    head_dim = int(q_norm[0])
    num_attention_heads = int(q[0]) // head_dim
    num_key_value_heads = int(k[0]) // head_dim
    intermediate_size = int(gate[0])
    return dict(
        vocab_size=vocab_size, hidden_size=hidden_size, num_hidden_layers=num_layers,
        num_attention_heads=num_attention_heads, num_key_value_heads=num_key_value_heads,
        head_dim=head_dim, intermediate_size=intermediate_size,
        rope_theta=rope_theta, rms_norm_eps=rms_norm_eps, tie_word_embeddings=False,
    )


def load_donor_encoder(path, device="cpu", dtype=torch.bfloat16, rope_theta=5_000_000.0):
    """装载小号 Qwen3-VL donor 条件器（配置从 header 反解，权重经 iter_weights 反量化落地）。

    返回 (model, dtype, d_source)；d_source = donor hidden 维（plato 投影的输入维，
    4B=2560 / 8B=4096）。donor 有真 `model.norm`（与 32B 截断版不同），conditioning 仍取
    末层未归一化 hidden（与 `encode_prompt` 钩子同源）。量化 donor（int8/fp8）由 iter_weights
    反量化到 dtype；缺参显式拒（不静默半装）。
    """
    from transformers import Qwen3VLTextConfig, Qwen3VLTextModel

    header = read_header(path)
    shapes = {k: tuple(v["shape"]) for k, v in header.items() if k != "__metadata__"}
    cfg = donor_config_from_header(shapes, rope_theta=rope_theta)
    model = build_empty(lambda: Qwen3VLTextModel(Qwen3VLTextConfig(**cfg)),
                        device=device, dtype=dtype)

    model_keys = set(model.state_dict())
    seen = set()
    for key, tensor in iter_weights(path, out_dtype=dtype):
        if not key.startswith("model."):
            continue  # lm_head / mtp.* 与纯文本 conditioning 无关
        target = key[len("model."):]
        if target.startswith("visual."):
            continue  # donor 文件是整模（model.visual.*）；Plato 文本支只用文本塔，视觉塔与 conditioning 无关
        if target not in model_keys:
            raise KeyError(f"donor key {key} -> {target} not in Qwen3VLTextModel")
        set_param(model, target, tensor)
        seen.add(target)
    # 缺参显式拒；rotary/inv_freq 是计算出来的 buffer（盘上无、不进数值路径），不算缺
    missing = sorted(k for k in (model_keys - seen)
                     if "rotary" not in k and "inv_freq" not in k)
    if missing:
        raise KeyError(f"donor: {len(missing)} params not filled, e.g. {missing[:4]}")
    model.eval()
    return model, dtype, cfg["hidden_size"]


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
def encode_prompt(model, tokenizer, prompt, device="cuda", plato_key=None):
    """prompt 原文 → (1, N, D) 末层未归一化 hidden + token ids。

    无 plato_key = 32B target 路（D=5120，第 50 层 hidden）。带 plato_key（路径或已载 dict）=
    donor 路：捕获 donor 末层 hidden 后经 `plato.apply_plato_key` 投进 5120-d 目标空间（D=5120）。
    两条路共用同一钩子（`model.layers[-1]` 输出 = 末层、final-norm 前的未归一化 hidden），口径一致。
    """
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
    hidden = captured["h"]
    if plato_key is not None:
        hidden = _apply_plato(hidden, plato_key)
    return hidden, ids


def _apply_plato(hidden, plato_key):
    """plato_key = 路径（str）或已载 dict -> donor hidden 投进 target 条件空间。

    同资产（parts/h3）内 import，不跨零件（R7）；惰性 import 避免给 te 加重的顶层依赖。
    """
    from neolab.parts.h3.plato import apply_plato_key, load_plato_key

    if isinstance(plato_key, str):
        plato_key = load_plato_key(plato_key)
    return apply_plato_key(hidden, plato_key)


def free_text_encoder(model):
    """释放 50GB 条件器，给 DiT 腾内存。"""
    del model
    gc.collect()
    torch.cuda.empty_cache()
