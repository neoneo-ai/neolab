"""quant_bridge 单测：合成 safetensors 覆盖 plain / int8 convrot / int8 tensorwise / fp8_scaled。"""

import json
import struct
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.quant.dequant import DTYPES, iter_entries, iter_weights  # noqa: E402  # noqa: E402

DTYPE_SIZE = {torch.int8: 1, torch.uint8: 1, torch.float8_e4m3fn: 1,
              torch.float16: 2, torch.bfloat16: 2, torch.float32: 4}


def write_safetensors(path, tensors, metadata=None):
    header, off, blobs = (metadata and {"__metadata__": metadata} or {}), 0, []
    for k, t in tensors.items():
        # 0 维张量（nvfp4 的 `.weight_scale_2` 就是标量）也要能落字节：view 要 1 维
        raw = t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        header[k] = {"dtype": [kk for kk, vv in DTYPES.items() if vv == t.dtype][0],
                     "shape": list(t.shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    hb = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(b"".join(blobs))


def test_roundtrip(tmp_path):
    from comfy_kitchen.backends.eager.quantization import (
        quantize_int8_convrot_weight, quantize_int8_tensorwise,
    )

    w = torch.randn(8, 4)  # convrot group 4（power-of-4 强制）
    q1, s1 = quantize_int8_convrot_weight(w, 4, stochastic_rounding=0)
    w2 = torch.randn(3, 5)
    q2, s2 = quantize_int8_tensorwise(w2, None, stochastic_rounding=0)
    w8 = torch.randn(2, 2).clamp(-2, 2).to(torch.float8_e4m3fn)

    def qjson(obj):
        return torch.tensor(list(json.dumps(obj).encode()), dtype=torch.uint8)

    tensors = {
        "a": q1.reshape(w.shape),
        "a.comfy_quant": qjson({"format": "int8", "grid": [-1], "convrot": {"group": 4}}),
        "a.weight_scale": s1.reshape(-1),
        "b": q2.reshape(w2.shape),
        "b.comfy_quant": qjson({"format": "int8", "grid": [-1]}),
        "b.weight_scale": s2.reshape(-1),
        "c": w8,
        "c.comfy_quant": qjson({"format": "fp8_scaled"}),
        "c.weight_scale": torch.tensor([0.25]),
        "d": torch.ones(4, dtype=torch.float16),
        # 本地 ComfyUI 检查的命名：附属键挂在去掉 .weight 的 prefix 上
        "e.weight": q2.reshape(w2.shape),
        "e.comfy_quant": qjson({"format": "int8_tensorwise", "grid": [-1]}),
        "e.weight_scale": s2.reshape(-1),
        # 本地 schema 的 convrot 写法 + prefix 附属键
        "f.weight": q1.reshape(w.shape),
        "f.comfy_quant": qjson({"format": "int8_tensorwise", "convrot": True,
                                "convrot_groupsize": 4}),
        "f.weight_scale": s1.reshape(-1),
    }
    path = tmp_path / "mix.safetensors"
    write_safetensors(path, tensors)

    out = dict(iter_weights(path, out_dtype=torch.float32))
    assert set(out) == {"a", "b", "c", "d", "e.weight", "f.weight"}
    assert out["a"].shape == w.shape
    err = (out["a"] - w).abs().max().item()
    assert err < 0.2, f"convrot 往返误差过大: {err}"
    err2 = (out["b"] - w2).abs().max().item()
    assert err2 < 0.2, f"tensorwise 往返误差过大: {err2}"
    err3 = (out["e.weight"] - w2).abs().max().item()
    assert err3 < 0.2, f"prefix 命名附属键未命中: {err3}"
    err4 = (out["f.weight"] - w).abs().max().item()
    assert err4 < 0.2, f"本地 convrot schema 反量化误差过大: {err4}"
    assert out["d"].dtype == torch.float32 and out["d"][0] == 1.0
    assert out["c"].shape == (2, 2) and torch.isfinite(out["c"]).all()


def test_iter_entries_kinds(tmp_path):
    """码制分派：int8 保留/反量化、fp8 保留/反量化、plain 四路都要有产出。

    守的是 P3 重构踩过的坑：`elif keep_fp8` 被误塞进 `if fmt.startswith("int8")` 之后，
    带 `.comfy_quant` 的 fp8_scaled 键一条都不产出——装载器只看到 `missing=全部参数`，
    要靠 strict 才炸得出来（krea2 的 TE 就是 fp8_scaled）。
    """
    from comfy_kitchen.backends.eager.quantization import quantize_int8_convrot_weight

    w = torch.randn(8, 4)
    q, s = quantize_int8_convrot_weight(w, 4, stochastic_rounding=0)
    w8 = (torch.randn(2, 2) * 0.5).to(torch.float8_e4m3fn)

    def qjson(obj):
        return torch.tensor(list(json.dumps(obj).encode()), dtype=torch.uint8)

    tensors = {
        "i.weight": q.reshape(w.shape),
        "i.comfy_quant": qjson({"format": "int8", "grid": [-1], "convrot": {"group": 4}}),
        "i.weight_scale": s.reshape(-1),
        "f.weight": w8,
        "f.comfy_quant": qjson({"format": "fp8_scaled"}),
        "f.weight_scale": torch.tensor([0.25]),
        "p.weight": torch.ones(4, dtype=torch.float16),
    }
    path = tmp_path / "kinds.safetensors"
    write_safetensors(path, tensors)

    kept = {e[1]: e for e in iter_entries(path, torch.float32)}
    assert set(kept) == {"i.weight", "f.weight", "p.weight"}
    assert kept["i.weight"][0] == "int8" and kept["i.weight"][4:] == (True, 4)  # convrot/group
    assert kept["f.weight"][0] == "fp"                      # fp8 默认反量化
    assert torch.allclose(kept["f.weight"][2], w8.float() * 0.25)
    assert kept["p.weight"][0] == "fp"

    fp8_kept = {e[1]: e for e in iter_entries(path, torch.float32, keep_fp8=True)}
    assert fp8_kept["f.weight"][0] == "fp8"
    assert fp8_kept["i.weight"][0] == "int8"                # int8 不受 keep_fp8 影响

    deq = {e[1]: e for e in iter_entries(path, torch.float32, dequant_int8=True)}
    assert deq["i.weight"][0] == "fp"
    assert (deq["i.weight"][2] - w).abs().max().item() < 0.2
    assert deq["f.weight"][0] == "fp"                       # fp8 仍反量化产出



# ---------------- nvfp4 码制：附属键 / 条目分派 / 前缀归一 / 形态判定 ----------------


def _nvfp4_tensors(rows=128, cols=64, base="n"):
    """合成 nvfp4 组：E2M1 码（0x2 = 1.0，打包成 `[rows, cols/2]` 的 U8）+ 逐 16 格 fp8
    block scale + 逐张量全局 scale（真机形状口径：`[6144,3072]`/`[6144,384]`/标量）。"""
    return {f"{base}.weight": torch.full((rows, cols // 2), 0x22, dtype=torch.uint8),
            f"{base}.weight_scale": torch.ones(rows, cols // 16).to(torch.float8_e4m3fn),
            f"{base}.weight_scale_2": torch.tensor(2.0)}


def test_weight_scale_2_is_sidecar(tmp_path):
    """nvfp4 的全局 scale 是量化附属键：不能进权重键集（否则 strict 装载多出一条 unexpected）。"""
    from neolab.quant.sidecar import QUANT_SIDECAR, is_sidecar

    assert ".weight_scale_2" in QUANT_SIDECAR
    assert is_sidecar("blocks.0.attn.wq.weight_scale_2")
    assert is_sidecar("blocks.0.attn.wq.weight_scale")
    assert is_sidecar("blocks.0.attn.wq.comfy_quant")
    assert not is_sidecar("blocks.0.attn.wq.weight")

    tensors = {"a.weight": torch.zeros(2, 4, dtype=torch.bfloat16),
               "a.weight_scale_2": torch.tensor(1.0),
               "b.weight": torch.ones(2, dtype=torch.bfloat16)}
    path = tmp_path / "sidecar.safetensors"
    write_safetensors(path, tensors)
    assert set(dict(iter_weights(path, out_dtype=torch.float32))) == {"a.weight", "b.weight"}
    assert set(e[1] for e in iter_entries(path, torch.float32)) == {"a.weight", "b.weight"}


def test_iter_entries_nvfp4(tmp_path):
    """nvfp4 条目：keep_nvfp4 直挂产出 (码, block scale, 全局 scale)；默认档反量化成逻辑形状。"""
    from neolab.quant.mount import nvfp4_supported

    tensors = _nvfp4_tensors()
    tensors["p.weight"] = torch.ones(4, dtype=torch.bfloat16)
    path = tmp_path / "nvfp4.safetensors"
    write_safetensors(path, tensors)

    kept = {e[1]: e for e in iter_entries(path, torch.bfloat16, keep_nvfp4=True)}
    assert set(kept) == {"n.weight", "p.weight"}
    kind, key, qdata, block, glob = kept["n.weight"]
    assert kind == "nvfp4" and qdata.dtype == torch.uint8
    assert tuple(qdata.shape) == (128, 32) and tuple(block.shape) == (128, 4)
    assert float(glob.reshape(-1)[0]) == 2.0

    if not (torch.cuda.is_available() and nvfp4_supported()):
        return                      # 反量化要 fp4 核（Blackwell）：核不在位就只守条目口径
    deq = {e[1]: e for e in iter_entries(path, torch.bfloat16)}
    assert deq["n.weight"][0] == "fp"
    assert tuple(deq["n.weight"][2].shape) == (128, 64)          # 打包形状还原成逻辑形状
    assert torch.allclose(deq["n.weight"][2].float(), torch.full((128, 64), 2.0), atol=1e-6)


def test_nvfp4_full_precision_layer_is_dequantized(tmp_path):
    """层表 `full_precision_matrix_mult` 为真的层不直挂：ComfyUI 把这些层反量化成 fp 前向。"""
    import pytest

    from neolab.quant.mount import nvfp4_supported

    if not (torch.cuda.is_available() and nvfp4_supported()):
        pytest.skip("nvfp4 反量化需要 Blackwell fp4 核")
    tensors = _nvfp4_tensors()
    tensors.update(_nvfp4_tensors(base="m"))
    tensors["m.weight_scale_2"] = torch.tensor(1.0)
    meta = {"_quantization_metadata": json.dumps({"layers": {
        "n": {"format": "nvfp4", "full_precision_matrix_mult": True},
        "m": {"format": "nvfp4", "full_precision_matrix_mult": False}}})}
    path = tmp_path / "nvfp4_layers.safetensors"
    write_safetensors(path, tensors, metadata=meta)

    kinds = {e[1]: e[0] for e in iter_entries(path, torch.bfloat16, keep_nvfp4=True)}
    assert kinds == {"n.weight": "fp", "m.weight": "nvfp4"}


def test_strip_model_prefix():
    """前缀归一只在整副同前缀时动手：混合前缀（半新半旧）保持原键名。"""
    from neolab.quant.header import strip_model_prefix, strip_prefix_key

    keys = ["model.diffusion_model.a.weight", "model.diffusion_model.blocks.0.w.weight"]
    out, prefix = strip_model_prefix(keys)
    assert out == ["a.weight", "blocks.0.w.weight"] and prefix == "model.diffusion_model."
    assert strip_prefix_key(keys[0], prefix) == "a.weight"

    mixed = ["model.diffusion_model.a.weight", "b.weight"]
    assert strip_model_prefix(mixed) == (mixed, "")
    bare = ["a.weight", "blocks.0.attn.wq.weight"]
    assert strip_model_prefix(bare) == (bare, "")
    assert strip_model_prefix([]) == ([], "")
    for pre in ("diffusion_model.", "transformer."):
        out2, pre2 = strip_model_prefix([pre + "a.weight", pre + "b.0.weight"])
        assert pre2 == pre and out2 == ["a.weight", "b.0.weight"]


def test_iter_entries_strip_prefix(tmp_path):
    """装载侧 strip_prefix=True：产出裸键（骨架按裸键建模），默认不剥（TE 侧吃原键形）。"""
    tensors = {"model.diffusion_model.p.weight": torch.ones(4, dtype=torch.bfloat16),
               "model.diffusion_model.n.weight": torch.full((128, 32), 0x22, dtype=torch.uint8),
               "model.diffusion_model.n.weight_scale_2": torch.tensor(1.0),
               "model.diffusion_model.n.weight_scale":
                   torch.ones(128, 4).to(torch.float8_e4m3fn)}
    path = tmp_path / "packed.safetensors"
    write_safetensors(path, tensors)
    packed = {"model.diffusion_model.p.weight", "model.diffusion_model.n.weight"}

    assert set(e[1] for e in iter_entries(path, torch.bfloat16, keep_nvfp4=True)) == packed
    assert set(e[1] for e in iter_entries(path, torch.bfloat16, keep_nvfp4=True,
                                          strip_prefix=True)) == {"p.weight", "n.weight"}


def test_iter_weights_strip_prefix(tmp_path):
    """真 FP 权重路同一条前缀规则：plain 件也要能剥 repack 前缀（H3 DiT 装载用）。"""
    from neolab.quant.dequant import iter_weights

    a = torch.ones(2, 3, dtype=torch.bfloat16)
    b = torch.zeros(1, dtype=torch.bfloat16)
    path = tmp_path / "packed_plain.safetensors"
    write_safetensors(path, {"model.diffusion_model.a.weight": a,
                             "model.diffusion_model.b.weight": b})
    raw = dict(iter_weights(path))
    assert set(raw) == {"model.diffusion_model.a.weight", "model.diffusion_model.b.weight"}
    assert torch.equal(raw["model.diffusion_model.a.weight"], a)
    bare = dict(iter_weights(path, strip_prefix=True))
    assert set(bare) == {"a.weight", "b.weight"}
    assert torch.equal(bare["a.weight"], a) and torch.equal(bare["b.weight"], b)


def test_iter_entries_early_break_stops_reader(monkeypatch, tmp_path):
    """调用方提前 break（生成器 close）：reader 线程必须干净退场——不挂主线程、不留线程。"""
    import threading

    import neolab.quant.dequant as dq

    # 流控封顶调小：小文件 reader 线程一瞬间就读完，测不到 stop 路径；
    # 16 组 × 8 字节 + 64 字节封顶，主线程消费第一组时 reader 必卡在 reserve 上。
    monkeypatch.setattr(dq, "_READER_LIMIT", 64)
    tensors = {f"w{i}.weight": torch.ones(4, dtype=torch.bfloat16) for i in range(16)}
    path = tmp_path / "early.safetensors"
    write_safetensors(path, tensors)

    gen = dq.iter_entries(path, torch.float32)
    assert next(gen)[1] == "w0.weight"
    gen.close()                        # 模拟 break：GeneratorExit -> finally stop + join
    assert not [t for t in threading.enumerate() if t.name == "neolab-quant-reader"]


def test_iter_entries_truncated_file_raises(tmp_path):
    """截断文件：reader 线程短读显式抛 OSError，主线程侧原样重抛（不静默降级）。"""
    import neolab.quant.dequant as dq

    tensors = {f"w{i}.weight": torch.ones(4096, dtype=torch.bfloat16) for i in range(8)}
    path = tmp_path / "trunc.safetensors"
    write_safetensors(path, tensors)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])       # 拦腰截断：前几组完整，后面必短读

    with pytest.raises(OSError):
        list(dq.iter_entries(path, torch.float32))


@pytest.mark.heavy
def test_nvfp4_w4a4_activation_quant_path():
    """W4A4 快路：激活侧现量化成 fp4 进核（钉在 aten.mm/addmm），不再逐次反量化权重。

    钉五件事：装完后 `F.linear(plain, nvfp4 权重)` 真走我们的 handler（计数）、输出与反量化
    参考同量级（激活多一层 fp4 噪声，容差比直挂那一条放宽）、比兜底快、边界（bias / 3D 激活 /
    全零激活 / 码在 CPU 上）都不出 NaN。
    handler 是进程级全局表里的条目，判据自己装自己拆（finally 还原），不污染同一次会话里
    那条「直挂 == 反量化参考」的对账判据。
    """
    import time

    import pytest
    import torch.nn.functional as F

    import neolab.quant.mount as mount
    from comfy_kitchen.tensor import base as ckbase
    from comfy_kitchen.tensor.base import QuantizedTensor
    from comfy_kitchen.tensor.nvfp4 import TensorCoreNVFP4Layout
    from neolab.quant.mount import nvfp4_supported

    if not (torch.cuda.is_available() and nvfp4_supported()):
        pytest.skip("W4A4 快路需要 Blackwell fp4 核")

    torch.manual_seed(0)
    M, K, N = 2048, 6144, 6144
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    bias = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.02
    qdata, params = TensorCoreNVFP4Layout.quantize(w, "recalculate")
    qt = QuantizedTensor(qdata, "TensorCoreNVFP4Layout", params)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    ref = F.linear(x.float(), w.float()).to(torch.bfloat16)
    refb = F.linear(x.float(), w.float(), bias.float()).to(torch.bfloat16)

    def rel(out, want):
        return (out.float() - want.float()).abs().max().item() / want.float().abs().max().item()

    def timed(fn, reps=5):
        fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            out = fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps, out

    ops = (torch.ops.aten.mm.default, torch.ops.aten.addmm.default,
           torch.ops.aten.linear.default)
    prev = {op: ckbase._LAYOUT_DISPATCH_TABLE[op].get(TensorCoreNVFP4Layout) for op in ops}
    calls = []
    try:
        # 兜底口径必须在装快路**之前**测：装完之后 F.linear 走的是同一条快路，
        # 两条测同一路径就成了纯计时噪声（这一发曾经因此 flaky）。
        slow, out0 = timed(lambda: F.linear(x, qt))

        assert mount.enable_nvfp4_activation_quant() is True
        assert mount.nvfp4_activation_quant_enabled() is True
        for op in ops:
            assert ckbase._LAYOUT_DISPATCH_TABLE[op][TensorCoreNVFP4Layout].__name__.endswith("_w4a4")
        orig = ckbase._LAYOUT_DISPATCH_TABLE[torch.ops.aten.mm.default][TensorCoreNVFP4Layout]
        ckbase._LAYOUT_DISPATCH_TABLE[torch.ops.aten.mm.default][TensorCoreNVFP4Layout] = (
            lambda qt_, args, kwargs: calls.append(1) or orig(qt_, args, kwargs))

        fast, out1 = timed(lambda: F.linear(x, qt))
        assert calls, "F.linear(plain, nvfp4 权重) 没走 aten.mm 上的 handler"
        assert tuple(out1.shape) == (M, N)
        assert torch.isfinite(out1).all()
        assert rel(out0, ref) < 0.15, f"直挂兜底偏离反量化参考 {rel(out0, ref)}"
        assert rel(out1, ref) < 0.25, f"W4A4 偏离反量化参考 {rel(out1, ref)}"
        assert fast < slow, f"W4A4 没比反量化兜底快：{fast * 1e3:.2f} vs {slow * 1e3:.2f} ms"

        outb = F.linear(x, qt, bias)
        assert torch.isfinite(outb).all() and rel(outb, refb) < 0.25

        out3 = F.linear(torch.randn(2, 8, K, device="cuda", dtype=torch.bfloat16), qt)
        assert tuple(out3.shape) == (2, 8, N) and torch.isfinite(out3).all()

        outz = F.linear(torch.zeros(4, K, device="cuda", dtype=torch.bfloat16), qt)
        assert torch.isfinite(outz).all() and float(outz.float().abs().max()) == 0.0

        outc = F.linear(torch.randn(4, K, dtype=torch.bfloat16), qt.to("cpu"))
        assert torch.isfinite(outc).all()
    finally:
        for op, fn in prev.items():
            table = ckbase._LAYOUT_DISPATCH_TABLE.get(op, {})
            if fn is None:
                table.pop(TensorCoreNVFP4Layout, None)   # 装之前没有：真删掉，不漏给后续判据
            else:
                table[TensorCoreNVFP4Layout] = fn
        mount._NVFP4_W4A4 = False


def test_detect_quant_form(tmp_path):

    """形态判定表：int8_convrot / int8_tensorwise / fp8_scaled / fp8 / nvfp4 / plain 全从 header 来。"""
    from neolab.quant.header import FORM_QUANT, detect_quant_form

    def qjson(obj):
        return torch.tensor(list(json.dumps(obj).encode()), dtype=torch.uint8)

    cases = {
        "int8_convrot": {"i.weight": torch.zeros(8, 4, dtype=torch.int8),
                         "i.comfy_quant": qjson({"format": "int8_tensorwise", "convrot": True,
                                                 "convrot_groupsize": 256}),
                         "i.weight_scale": torch.ones(8)},
        "int8_tensorwise": {"i.weight": torch.zeros(8, 4, dtype=torch.int8),
                            "i.comfy_quant": qjson({"format": "int8_tensorwise", "grid": [-1]}),
                            "i.weight_scale": torch.ones(8)},
        "fp8_scaled": {"f.weight": torch.zeros(4, 4).to(torch.float8_e4m3fn),
                       "f.weight_scale": torch.ones(1)},
        "fp8": {"f.weight": torch.zeros(4, 4).to(torch.float8_e4m3fn)},
        "nvfp4": _nvfp4_tensors(),
        "plain": {"p.weight": torch.ones(4, dtype=torch.bfloat16)},
    }
    for want, tensors in cases.items():
        path = tmp_path / f"{want}.safetensors"
        write_safetensors(path, tensors)
        assert detect_quant_form(path) == want, want

    assert FORM_QUANT["nvfp4"] == "nvfp4"
    assert FORM_QUANT["int8_convrot"] == FORM_QUANT["int8_tensorwise"] == "int8"
    assert FORM_QUANT["fp8_scaled"] == FORM_QUANT["fp8"] == "fp8"
    assert FORM_QUANT["plain"] == ""          # plain 只配反量化档（bf16）


if __name__ == "__main__":
    import tempfile
    from pathlib import Path as _Path

    with tempfile.TemporaryDirectory() as tmp:
        test_roundtrip(_Path(tmp))
    print("quant_bridge tests passed")
