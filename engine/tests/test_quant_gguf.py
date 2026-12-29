r"""GGUF 容器单测：合成容器覆盖解析 / 反量化 / 装载期重量化 / 显式拒绝。

合成侧按**真机口径**写（`F:\models\diffusion_models\QwenImage2.1\qwen-image-2.1-Q8_0.gguf`
实测）：类型号用写者的非标准号（Q8_0=8、16 bit=30）、张量表按 offset **逆序**写、
每个张量数据起点按 alignment 对齐（跨度含填充）。解析侧必须自己按 offset 排序、
按跨度认布局、按尺寸读数据 —— 这三条都是真机踩出来的口径。
"""
import struct
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.core import registry                                           # noqa: E402
from neolab.quant.gguf import (  # noqa: E402
    dequant_gguf, gguf_entry_policy, gguf_quant_form, iter_gguf_entries, read_gguf_index,
)

# 重件：容器侧全程在真机 GGUF 上跑（297 张量索引 + 装载期重量化 + cuda 侧对账），
# 显存/内存余量不足时由 `tests/conftest.py` 的 RAM window 闸摘出默认队列。
pytestmark = [pytest.mark.heavy]

GGML_TYPE_Q8_0 = 8      # 真机写者声明的 Q8_0 号（标准枚举里是 Q2_K —— 号不可信）
GGML_TYPE_BF16 = 30     # 真机写者声明的 16 bit 号（标准枚举里是 Q4_0_4_8）
REAL_GGUF = registry.MODEL_ROOT / "diffusion_models" / "QwenImage2.1" / \
    "qwen-image-2.1-Q8_0.gguf"                                            # 模型根派生


def q8_0_bytes(w):
    """fp 权重 -> ggml Q8_0 字节：逐 32 一块，2B fp16 scale 在前 + 32B int8 在后。"""
    blocks = w.reshape(-1).float().reshape(-1, 32)
    scale = (blocks.abs().amax(dim=1) / 127.0).clamp(min=1e-30)
    qs = torch.round(blocks / scale[:, None]).to(torch.int8)
    joined = torch.cat([scale.to(torch.float16).view(torch.uint8).reshape(-1, 2),
                        qs.view(torch.uint8).reshape(-1, 32)], dim=1)
    return joined.reshape(-1).numpy().tobytes()


def write_gguf(path, items, alignment=32, kv=None):
    """合成 GGUF v3：items = [(name, torch形状, "q8_0"|"bf16", 权重)]，张量表逆序写。"""
    kv = kv or {}
    blobs, infos, off = [], [], 0
    for name, shape, kind, t in items:
        if kind == "q8_0":
            raw = q8_0_bytes(t)
        else:
            t = t.to(torch.bfloat16)      # 16 bit 源就是 2 B/参数，不许留 fp32 字节
            raw = t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        infos.append((name, shape, kind, off))
        blobs.append(raw)
        off = (off + len(raw) + alignment - 1) // alignment * alignment
    infos = list(reversed(infos))          # 解析侧必须自己按 offset 排序
    hdr = bytearray()

    def u32(v):
        hdr.extend(struct.pack("<I", v))

    def u64(v):
        hdr.extend(struct.pack("<Q", v))

    def s(v):
        b = v.encode()
        u64(len(b))
        hdr.extend(b)

    hdr.extend(b"GGUF")
    u32(3)
    u64(len(infos))
    u64(len(kv))
    for key, val in kv.items():
        s(key)
        u32(4)
        u32(val)                          # U32 标量（general.alignment 就是这一型）
    for name, shape, kind, o in infos:
        s(name)
        u32(len(shape))
        for d in reversed(shape):
            u64(d)                        # ggml 序：ne[0] 是最快变维
        u32(GGML_TYPE_Q8_0 if kind == "q8_0" else GGML_TYPE_BF16)
        u64(o)
    pad = (-len(hdr)) % alignment
    with open(path, "wb") as f:
        f.write(bytes(hdr))
        f.write(b"\x00" * pad)
        for blobs_raw in blobs:
            f.write(blobs_raw)
            f.write(b"\x00" * ((-len(blobs_raw)) % alignment))   # 下一张量起点对齐
    return path


def _synth(tmp_path):
    """三种形态一发凑齐：可重量化（K=256）、1-D norm（Q8_0）、K 不整除（bf16 源）。"""
    torch.manual_seed(0)
    w = torch.randn(64, 256) * 0.02
    n = torch.rand(128) + 0.5
    p = torch.randn(4096, 64) * 0.05
    path = tmp_path / "synth.gguf"
    write_gguf(path, [("w.weight", (64, 256), "q8_0", w),
                      ("n.weight", (128,), "q8_0", n),
                      ("p.weight", (4096, 64), "bf16", p)])
    return path, {"w.weight": w, "n.weight": n, "p.weight": p}


def test_parse_sorts_by_offset_and_sizes_layout(tmp_path):
    """张量表逆序写也要按 offset 排好；跨度含对齐填充，尺寸必须小于跨度。"""
    path, _ = _synth(tmp_path)
    infos, base = read_gguf_index(path)
    order = [t.name for t in infos]
    assert order == ["n.weight", "p.weight", "w.weight"] or order == sorted(
        order, key=lambda n: [t.offset for t in infos if t.name == n][0])
    by = {t.name: t for t in infos}
    assert by["w.weight"].layout == "q8_0" and by["w.weight"].size == 64 * 256 // 32 * 34
    assert by["n.weight"].layout == "q8_0" and by["n.weight"].size == 128 // 32 * 34
    assert by["p.weight"].layout == "bf16" and by["p.weight"].size == 4096 * 64 * 2
    assert all(t.span - t.size < 32 for t in infos)
    assert gguf_quant_form(path) == "gguf_q8"


def test_dequant_roundtrip(tmp_path):
    """Q8_0 往返在量化误差内；16 bit 源逐位相等（不经过任何量化）。"""
    path, want = _synth(tmp_path)
    infos, base = read_gguf_index(path)
    with open(path, "rb") as fh:
        for name in ("w.weight", "n.weight"):
            t = [t for t in infos if t.name == name][0]
            got = dequant_gguf(fh, base, t, torch.float32)
            assert tuple(got.shape) == tuple(want[name].shape)
            err = (got - want[name]).abs().max().item()
            assert err < 0.01, f"{name} 往返误差 {err}"
        t = [t for t in infos if t.name == "p.weight"][0]
        got = dequant_gguf(fh, base, t, torch.bfloat16)
        assert torch.equal(got, want["p.weight"].to(torch.bfloat16))



def test_iter_entries_requant_mounts_like_native_int8(tmp_path):
    """装载期重量化的产物必须与原生 int8_convrot 同构：直挂输出对账反量化参考。"""
    import torch.nn.functional as F

    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
    from neolab.quant.mount import qt_from

    path, want = _synth(tmp_path)
    entries = {e[1]: e for e in iter_gguf_entries(path, torch.bfloat16)}
    assert set(entries) == set(want)
    assert entries["w.weight"][0] == "int8" and entries["w.weight"][4:] == (True, 256)
    assert entries["n.weight"][0] == "fp"      # 1-D norm 不直挂
    assert entries["p.weight"][0] == "fp"      # K=64 不整除 256 + 16 bit 源

    _, _, qdata, scale, convrot, group = entries["w.weight"]
    assert qdata.dtype == torch.int8 and tuple(qdata.shape) == (64, 256)
    assert tuple(scale.shape) == (64, 1) and scale.dtype == torch.float32
    qt = qt_from(qdata, scale, torch.bfloat16, convrot, group)
    x = torch.randn(8, 256, dtype=torch.bfloat16)
    out = F.linear(x, qt)
    ref = F.linear(x, dequantize_int8_convrot_weight(qdata, scale, group).to(torch.bfloat16))
    cos = F.cosine_similarity(out.flatten().float(), ref.flatten().float(), dim=0).item()
    assert cos > 0.9999, cos
    assert tuple(out.shape) == (8, 64)


def test_iter_entries_dequant_int8_flag(tmp_path):
    """请求档 bf16（dequant_int8=True）：Q8_0 也反量化成 fp，不产出 int8 条目。"""
    path, want = _synth(tmp_path)
    entries = {e[1]: e for e in iter_gguf_entries(path, torch.bfloat16, dequant_int8=True)}
    assert all(e[0] == "fp" for e in entries.values())
    err = (entries["w.weight"][2].float() - want["w.weight"]).abs().max().item()
    assert err < 0.01, err


def test_unsupported_layout_fails_explicitly(tmp_path):
    """跨度对不上任何已知布局（含填充容差）= 显式报错，不猜码制。"""
    alignment = 32
    hdr = bytearray(b"GGUF") + struct.pack("<I", 3) + struct.pack("<Q", 1) + struct.pack("<Q", 0)
    name = b"bad.weight"
    hdr += struct.pack("<Q", len(name)) + name
    hdr += struct.pack("<I", 2) + struct.pack("<Q", 2) + struct.pack("<Q", 2)
    hdr += struct.pack("<I", 10) + struct.pack("<Q", 0)      # 声明 K-quant 号
    with open(tmp_path / "bad.gguf", "wb") as f:
        f.write(bytes(hdr) + b"\x00" * ((-len(hdr)) % alignment))
        f.write(b"\x11" * 100)                               # 4 参数给 100 B：谁都对不上
    with pytest.raises(ValueError, match="不支持"):
        read_gguf_index(tmp_path / "bad.gguf")


def test_not_gguf_fails_and_kv_survives(tmp_path):
    """非 GGUF 容器显式报错；带 KV 的容器要能读 general.alignment 并继续解析张量表。"""
    (tmp_path / "plain.bin").write_bytes(b"nope" + b"\x00" * 64)
    with pytest.raises(ValueError, match="不是 GGUF"):
        read_gguf_index(tmp_path / "plain.bin")
    path, _ = _synth(tmp_path)
    infos, base = read_gguf_index(path)
    assert len(infos) == 3 and base % 32 == 0


def test_quant_form_maps_to_int8_request():
    """形态 -> 请求档：gguf_q8 归 int8 档（重量化后就是 int8 码直挂），gguf_fp 只配反量化档。"""
    from neolab.quant.header import FORM_QUANT

    assert FORM_QUANT["gguf_q8"] == "int8"
    assert FORM_QUANT["gguf_fp"] == ""


def test_role_is_the_directory_not_the_extension():
    """`.gguf` 是容器不是角色：diffusion_models 下的 gguf 是 DiT，llm 目录下的才记 gguf。"""
    from neolab.quant.model_index import classify

    assert classify("diffusion_models", "qwen-image-2.1-Q8_0.gguf") == "dit"
    assert classify("llm", "qwen2.5-7b-instruct.gguf") == "gguf"
    assert classify("text_encoders", "qwen3vl.gguf") == "te"
    assert classify("loras", "x.gguf") == "lora"


def test_real_gguf_container_meta():
    """真机容器：297 张量 = 293 Q8_0 + 4 bf16，形态 gguf_q8，家族 qwen21，重量化 229/直通 68。"""
    if not REAL_GGUF.exists():
        pytest.skip(f"权重文件不在本机：{REAL_GGUF}")
    from neolab.core import registry

    infos, base = read_gguf_index(REAL_GGUF)
    assert len(infos) == 297
    layouts = {}
    for t in infos:
        layouts[t.layout] = layouts.get(t.layout, 0) + 1
    assert layouts == {"q8_0": 293, "bf16": 4}
    assert registry.quant_form_of(REAL_GGUF, cache=False) == "gguf_q8"
    assert registry.family_of(REAL_GGUF, cache=False) == "qwen21"
    assert len(registry.header_shapes(REAL_GGUF)) == 297
    policy = {}
    for t in infos:
        policy[gguf_entry_policy(t)] = policy.get(gguf_entry_policy(t), 0) + 1
    assert policy == {"int8": 229, "fp": 68}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="int8 直挂需要 GPU")
def test_real_gguf_load_requants_to_int8(tmp_path):
    """真机装载（int8 档）：297 键严格装满，229 条重量化成 int8 直挂，68 条 fp 直通。"""
    import time

    from neolab.parts.q21.dit import load_q21_dit

    if not REAL_GGUF.exists():
        pytest.skip(f"权重文件不在本机：{REAL_GGUF}")
    t0 = time.perf_counter()
    model, stats = load_q21_dit(REAL_GGUF, device="cuda", dtype=torch.bfloat16,
                                strict=True, quant="int8")
    load_s = time.perf_counter() - t0
    try:
        assert stats["missing"] == [] and stats["unexpected"] == []
        assert stats["filled"] == stats["weight_keys"] == 297
        assert stats["quantized"] == 229 and stats["plain"] == 68
        assert stats["requant"] == "gguf_q8->int8_convrot"
        assert stats["resident_bytes"] < 8 * 1024**3, stats["resident_bytes"]
        assert load_s < 120, f"装载期重量化过慢：{load_s:.1f} s"
        qt = model.transformer_blocks[0].attn.to_q.__dict__["weight"]
        assert type(qt).__name__ == "QuantizedTensor"
        assert tuple(qt.shape) == (4096, 4096)
        assert str(qt.device) == "cuda:0"
    finally:
        del model
        torch.cuda.empty_cache()
