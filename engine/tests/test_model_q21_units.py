r"""Qwen-Image 2.1 DiT 装载对账单测（Q1 前缀归一 / Q2 注意力附属键 / 请求档执法）。

口径全部来自装载器本身：`iter_entries(strip_prefix=True)` 产出的键经 `map_dit_keys`
（gate_up 一拆二）后必须与 diffusers 骨架的参数键集**逐键相等**（missing=0、unexpected=0）。
真机 8 发文件 + 1 发 GGUF 一发都不许漏（`F:/models/diffusion_models/QwenImage2.1`）。
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.core import registry                                           # noqa: E402
from neolab.parts.q21.keymap import is_sidecar, map_dit_keys  # noqa: E402
from neolab.quant.header import (FORM_QUANT, detect_quant_form,  # noqa: E402
                                 read_header, strip_model_prefix, strip_prefix_key)

Q21_DIR = registry.MODEL_ROOT / "diffusion_models" / "QwenImage2.1"       # 模型根派生
PREFIXED = Q21_DIR / "Qwen21-rayQwen21_v1_int8_convrot.safetensors"
ATTENTION_SIDECAR = Q21_DIR / "qwen_image_2.1_turbo_int8_convrot.safetensors"
PLAIN = Q21_DIR / "qwen_image_2.1_bf16.safetensors"
NATIVE_INT8 = Q21_DIR / "qwen_image_2.1_int8_convrot.safetensors"
GGUF = Q21_DIR / "qwen-image-2.1-Q8_0.gguf"


def dit_param_keys():
    """diffusers 骨架的参数键集（meta 构图，不落显存）。"""
    try:
        from neolab.parts.q21.dit import build_q21_dit
    except ImportError as exc:                       # diffusers 不在位
        pytest.skip(f"需要 diffusers 模板：{exc}")
    return {k for k, _ in build_q21_dit(device="meta", dtype=torch.bfloat16).named_parameters()}


def loader_targets(path):
    """装载器口径的产出目标键集：sidecar 过滤 + 前缀归一 + gate_up 拆二。"""
    if str(path).lower().endswith(".gguf"):
        from neolab.quant.gguf import gguf_shapes
        keys = list(gguf_shapes(path))
    else:
        header = read_header(path)
        keys = [k for k in header if k != "__metadata__" and not is_sidecar(k)]
    _, prefix = strip_model_prefix(keys)
    out = set()
    for k in keys:
        for _, target in map_dit_keys([strip_prefix_key(k, prefix)]):
            out.add(target)
    return out, prefix


def test_comfy_attention_config_is_sidecar():
    """`.comfy_attention.config` 是 ComfyUI 注意力节点的层配置，不是权重键。"""
    from neolab.quant.sidecar import QUANT_SIDECAR

    assert ".comfy_attention.config" in QUANT_SIDECAR
    assert is_sidecar("transformer_blocks.0.attn.comfy_attention.config")
    assert not is_sidecar("transformer_blocks.0.attn.to_q.weight")
    if not ATTENTION_SIDECAR.exists():
        pytest.skip(f"权重文件不在本机：{ATTENTION_SIDECAR}")
    header = read_header(ATTENTION_SIDECAR)
    side = [k for k in header if k.endswith(".comfy_attention.config")]
    assert side, "真机这发就是靠这一条附属键踩响的"
    assert all(is_sidecar(k) for k in side)


def test_prefixed_repack_needs_strip_prefix():
    """Q1：整副 `model.diffusion_model.` 前缀的 repack，装载侧必须剥前缀才装得满。"""
    if not PREFIXED.exists():
        pytest.skip(f"权重文件不在本机：{PREFIXED}")
    header = read_header(PREFIXED)
    keys = [k for k in header if k != "__metadata__" and not is_sidecar(k)]
    _, prefix = strip_model_prefix(keys)
    assert prefix == "model.diffusion_model."
    params = dit_param_keys()
    bare, _ = loader_targets(PREFIXED)
    assert bare <= params and not (params - bare)
    unstripped = set()
    for k in keys:
        for _, target in map_dit_keys([k]):
            unstripped.add(target)
    assert len(params - unstripped) == len(params)     # 不剥 = 整副 missing


def test_all_q21_dits_reconcile_with_template():
    """Q1/Q2/G5 总判据：目录里每发 DiT（含 GGUF）与骨架逐键相等，0 missing / 0 unexpected。"""
    if not Q21_DIR.is_dir():
        pytest.skip(f"模型目录不在本机：{Q21_DIR}")
    files = sorted(list(Q21_DIR.glob("*.safetensors")) + list(Q21_DIR.glob("*.gguf")))
    assert files, f"目录里没有权重：{Q21_DIR}"
    params = dit_param_keys()
    for path in files:
        targets, _ = loader_targets(path)
        missing, unexpected = params - targets, targets - params
        assert not missing, f"{path.name} missing={sorted(missing)[:4]}"
        assert not unexpected, f"{path.name} unexpected={sorted(unexpected)[:4]}"


def test_request_quant_is_enforced_on_header_form():
    """请求档执法：plain 文件要 int8 必须显式失败；int8_convrot 与 GGUF 过。"""
    from neolab.core import registry
    from neolab.families.qwen21 import QWEN21
    from neolab.errors import EngineError

    den = QWEN21.roles[0]
    assert FORM_QUANT["plain"] == ""
    if PLAIN.exists():
        with pytest.raises(EngineError, match="quant_file_mismatch"):
            registry.check_role_quant(den, PLAIN, "int8")
        registry.check_role_quant(den, PLAIN, "bf16")          # 反量化档恒成立
    if NATIVE_INT8.exists():
        registry.check_role_quant(den, NATIVE_INT8, "int8")
    if GGUF.exists():
        assert registry.quant_form_of(GGUF, cache=False) == "gguf_q8"
        registry.check_role_quant(den, GGUF, "int8")           # 重量化后就是 int8 码


def test_gguf_is_a_dit_not_an_llm():
    """G2/G3：GGUF 在 diffusion_models 下按 DiT 解析，家族签名认成 qwen21。"""
    if not GGUF.exists():
        pytest.skip(f"权重文件不在本机：{GGUF}")
    from neolab.core import registry

    assert registry.resolve_model("dit", GGUF.name) == GGUF
    assert registry.family_of(GGUF, cache=False) == "qwen21"
    assert detect_quant_form(GGUF) == "gguf_q8"


def test_build_processor_assembles_without_torchvision():
    """transformers 5.26 在无 torchvision 环境把 `VideoProcessorMixin` 顶层导出门控成 dummy，
    `ProcessorMixin` 对必填 video_processor 的类型检查落到扫 dummy `VIDEO_PROCESSOR_MAPPING`
    = AttributeError（整族装载卡死，t2i 与参考图都过不去）。回归钉：build_processor 回填真类，
    装配成功，图像路产出齐且自洽（图像 token 数 = grid.prod() // merge²，格 = 边长/patch）。"""
    from PIL import Image

    from neolab.parts.h3.te import load_tokenizer
    from neolab.parts.qwen3vl.te import PROMPT_TEMPLATE_TI2I, build_processor

    try:
        tok = load_tokenizer()
    except FileNotFoundError as exc:
        pytest.skip(f"tokenizer 不在本机：{exc}")
    proc = build_processor(tok, {"vision_patch_size": 16, "vision_temporal_patch_size": 2})
    assert proc.image_processor is not None
    assert proc.video_processor is not None

    img = Image.new("RGB", (512, 512), (180, 40, 40))
    out = proc(text=[PROMPT_TEMPLATE_TI2I.format("a red cube")], images=[img],
               padding=True, padding_side="left", return_tensors="pt")
    grid = out["image_grid_thw"][0]
    assert [int(t) for t in grid] == [1, 32, 32]              # 512 / patch16 = 每边 32
    n_tokens = int((out["mm_token_type_ids"][0] == 1).sum())
    assert n_tokens == int(grid.prod()) // 4                  # merge² = 4
    assert torch.isfinite(out["pixel_values"]).all()


if __name__ == "__main__":
    import tempfile

    print("run with pytest:", Path(__file__).name)
