"""int8 直挂单测：_qt_from 的 QuantizedTensor 与反量化参考一致（CPU 路径）。"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.quant.mount import qt_from  # noqa: E402


def test_qt_from_matches_dequant():
    from comfy_kitchen.backends.eager.quantization import (
        dequantize_int8_convrot_weight, quantize_int8_convrot_weight)

    w = torch.randn(64, 128)
    q, scale = quantize_int8_convrot_weight(w, 64, stochastic_rounding=0)
    qt = qt_from(q, scale, torch.float32, convrot=True, group=64)

    x = torch.randn(3, 128)
    y_qt = torch.nn.functional.linear(x, qt)
    ref = torch.nn.functional.linear(x, dequantize_int8_convrot_weight(q, scale, 64))
    cos = torch.nn.functional.cosine_similarity(
        y_qt.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.9999, cos
    assert y_qt.shape == (3, 64)


if __name__ == "__main__":
    test_qt_from_matches_dequant()
    print("int8 inject test passed")
