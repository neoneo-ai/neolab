"""M10b 探针：transformers 原生 Qwen3.5 文本塔的参图 / 前向口径 / int8 直挂可行性。

要钉的四件事（M10b 的 TE 装载器全建立在这四条上）：
  1. `Qwen3_5TextModel` 的参图键名 —— 本机 TE 件是 `model.language_model.*`（transformers v5 布局），
     装载器要一张"文件键 -> TextModel 参名"的映射，键名必须实测而不是猜。
  2. `output_hidden_states` 在 5.x 的 `**TransformersKwargs` 里，取到的最后一层含不含 final norm。
  3. int8 直挂（comfy_kitchen `QuantizedTensor` 挂进 `Qwen3_5TextModel` 的 Linear）在 CPU 上跑不跑得通
     —— 线性注意力那 24 层全是 `F.linear`，撞不上就是整条 TE 直挂路不存在。
  4. `full_attention_interval -> layer_types` 的自动派生，以及 `layer_types` 与本机 header
     实测层型（full 在 3,7,...,31）逐位对账。
"""
import inspect
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from neolab.quant.mount import attach_qt, build_empty, qt_from


def tiny_cfg():
    """小骨架（CPU 秒级）：结构常数按官方口径同形，只是尺寸缩到 4 层。

    head_dim 16 + partial 0.25 -> rotary 4 -> mrope_section 三段之和 = rotary/2 = 2。
    """
    return Qwen3_5TextConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        full_attention_interval=4, attn_output_gate=True, attention_bias=False,
        linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_num_key_heads=2,
        linear_num_value_heads=2, linear_value_head_dim=8,
        rms_norm_eps=1e-6, tie_word_embeddings=False, use_cache=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                         "partial_rotary_factor": 0.25, "mrope_interleaved": True,
                         "mrope_section": [1, 1, 0]},
    )


def main():
    cfg = tiny_cfg()
    print("layer_types", cfg.layer_types)
    print("rotary_dim", getattr(cfg, "rotary_dim", None),
          "head_dim", cfg.head_dim)

    model = Qwen3_5TextModel(cfg).to(torch.bfloat16).eval()
    names = [n for n, _ in model.named_parameters()]
    print("n_params", len(names))
    print("embed", [n for n in names if "embed" in n])
    print("L0", sorted(n for n in names if n.startswith("layers.0.")))
    print("L3", sorted(n for n in names if n.startswith("layers.3.")))
    print("tail", sorted(n for n in names if not n.startswith("layers.")))

    ids = torch.tensor([[3, 11, 7, 5, 9]])
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                    output_hidden_states=True)
    hs = out.hidden_states
    print("n_hidden", len(hs), "last_shape", tuple(hs[-1].shape))
    print("last_rms", float(hs[-1].float().pow(2).mean().sqrt()))
    print("pre_norm_last_layer_rms", float(hs[-2].float().pow(2).mean().sqrt()))
    print("norm_weight_rms", float(model.norm.weight.float().pow(2).mean().sqrt()))

    # 3) int8 直挂：把 layers.3 的全部 Linear 换成 comfy_kitchen 的 int8 码，CPU 前向跑通
    ints = torch.eye(32, dtype=torch.bfloat16)
    w = torch.zeros(32, 32)
    w[:, :16] = ints[:, :16]
    q = (w.float() * 16).round().clamp(-127, 127).to(torch.int8)
    scale = torch.full((32,), 1.0 / 16)
    qt = qt_from(q, scale, torch.bfloat16, convrot=False, group=0)
    attach_qt(model, "layers.3.self_attn.o_proj.weight", qt)
    with torch.no_grad():
        out_q = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                      output_hidden_states=True)
    d = (out_q.last_hidden_state.float() - hs[-1].float()).abs().max()
    print("int8_mount_ok finite", bool(torch.isfinite(out_q.last_hidden_state).all()),
          "max_delta_vs_plain", float(d))

    # meta 骨架构造（装载器要的那条路：build_empty + param_device="meta"）
    sk = build_empty(lambda: Qwen3_5TextModel(tiny_cfg()), param_device="meta")
    sk_names = [n for n, _ in sk.named_parameters()]
    print("meta_skeleton_params", len(sk_names),
          "same_keyset", sorted(sk_names) == sorted(names))
    print("fsig", str(inspect.signature(Qwen3_5TextModel.forward))[:200])


if __name__ == "__main__":
    main()
