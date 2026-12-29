r"""MiniMaxH3 DiT 装载单测（int4 / w4a8 / 层表 int8 / quantfunc 码制执法）。

口径全部来自 header 事实，不看文件名：真机 `F:/models/diffusion_models/MiniMaxH3`
实测有五种码制（int8_convrot / convrot_w4a4 / asym_w4a8_int8 / nvfp4 混合 / quantfunc），
其中三条是本轮补的路，一条是显式拒绝：

  convrot_w4a4      —— 打包 int4（`[rows, cols/2]` 的 I8）+ 逐行 scale：旧口径判成 plain，
                       反量化直接撞在 dtype 上（硬崩）。
  asym_w4a8_int8    —— 打包 int4 + 逐组相对 scale + 逐行 scale + 16 级码表：旧口径判成 fp8，
                       反量化走 fp8 公式 = 静默错值。
  层表 int8（前缀）  —— `_quantization_metadata.layers` 按裸基键记账，repack 前缀让层表查询
                       落空 → 旧口径按 fp8 公式反量化 int8 码 = 静默错值（真机 10Eros 一发）。
  quantfunc         —— ComfyUI-QuantFunc 运行时容器：本引擎没有那套运行时，显式拒绝，
                       不许静默读成 bf16 垃圾。
"""
import json
import struct
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.core import registry                                          # noqa: E402
from neolab.quant import dequant as dq                                     # noqa: E402
from neolab.quant.header import (FORM_QUANT, detect_quant_form, int4_packed_keys,  # noqa: E402
                                 layer_spec, logical_weight_shape, read_header)
from neolab.quant.sidecar import QUANT_SIDECAR, is_sidecar                # noqa: E402

H3_DIR = registry.MODEL_ROOT / "diffusion_models" / "MiniMaxH3"           # 模型根派生
INT4_CONVROT = H3_DIR / "int4" / "MiniMax_H3_FL2VA_pruned_int4_convrot.safetensors"
W4A8_MIXED = H3_DIR / "int4" / "minimax_h3_fl2va_pruned_w4a8_mixed.safetensors"
LAYERTABLE_INT8 = H3_DIR / "NSW" / "10Eros_Max_h3_fl2va_pruned_int8_convrot.safetensors"
ROWWISE_INT8 = H3_DIR / "NSW" / "10Eros_Max_h3_TURBO-hybrid_beta5_int8.safetensors"
NVFP4_MIXED = H3_DIR / "NVFP4" / "minimax_h3_fl2va_pruned_nvfp4_convrot_int8.safetensors"
QUANTFUNC = H3_DIR / "turbo" / "minimax_h3_ref2va_8steps_quantfunc_int4_r128.safetensors"
FASTH3 = H3_DIR / "turbo" / "fasth3_omniref_8step_pruned_int8_convrot.safetensors"
INT8_REF = H3_DIR / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"


def write_safetensors(path, tensors, metadata=None):
    """最小 safetensors 写者（8 字节长度前缀 + JSON header + 数据段）：与读侧同一条口径。"""
    offset, header = 0, {}
    for key, tensor in tensors.items():
        tensor = tensor.contiguous()
        nbytes = tensor.numel() * tensor.element_size()
        code = {torch.int8: "I8", torch.uint8: "U8", torch.float32: "F32",
                torch.bfloat16: "BF16", torch.float8_e4m3fn: "F8_E4M3"}[tensor.dtype]
        header[key] = {"dtype": code, "shape": list(tensor.shape),
                       "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    if metadata:
        header["__metadata__"] = metadata
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        for key in tensors:
            # numpy 不认 bf16/fp8：按字节面写（与读侧 `torch.frombuffer(dtype=...)` 对称）
            fh.write(tensors[key].contiguous().view(torch.uint8).numpy().tobytes())
    return path


def json_tensor(text):
    """safetensors 里装 JSON 的 U8 张量（`.comfy_quant` 的存储形态）。"""
    return torch.tensor(list(json.dumps(text).encode()), dtype=torch.uint8)


# ---------------- 形态判定 ----------------

def test_int4_forms_are_first_class(tmp_path):
    """convrot_w4a4 / w4a8_int8 是独立形态：不许塌成 plain（塌了就没人拒绝、也没人反量化）。"""
    w4 = torch.full((4, 4), 3, dtype=torch.int8)
    tensors = {"w.weight": w4,
               "w.weight_scale": torch.full((4,), 0.5, dtype=torch.float32),
               "w.comfy_quant": json_tensor({"format": "convrot_w4a4",
                                             "convrot_groupsize": 256})}
    p = write_safetensors(tmp_path / "w4a4.safetensors", tensors)
    assert detect_quant_form(p) == "convrot_w4a4"
    assert FORM_QUANT[detect_quant_form(p)] == "int4"

    w8 = {"v.weight": w4,
          "v.weight_s_rel": torch.full((4, 2), 0.5, dtype=torch.float32),
          "v.weight_s_channel": torch.full((4,), 0.5, dtype=torch.float32),
          "v.weight_codebook": torch.linspace(-1, 1, 16, dtype=torch.float32)}
    p8 = write_safetensors(tmp_path / "w4a8.safetensors", w8,
                           metadata={"_quantization_metadata": json.dumps(
                               {"layers": {"v": {"format": "asym_w4a8_int8", "group_size": 4,
                                                 "convrot": True, "convrot_groupsize": 256}}})})
    assert detect_quant_form(p8) == "w4a8_int8"
    assert FORM_QUANT[detect_quant_form(p8)] == "int4"


def test_quantfunc_form_is_visible(tmp_path):
    """quantfunc 容器要判得出形态（`__metadata__.quantfunc_model_id`），不许塌成 plain。"""
    tensors = {"w.qweight": torch.zeros(4, 4, dtype=torch.int8),
               "w.proj_up": torch.zeros(4, 2, dtype=torch.int8)}
    p = write_safetensors(tmp_path / "qf.safetensors", tensors,
                          metadata={"quantfunc_model_id": "abc", "quantfunc_metadata_kv": "1"})
    assert detect_quant_form(p) == "quantfunc"
    assert FORM_QUANT["quantfunc"] == ""          # 无直挂档：只有显式拒绝这一条路


def test_layer_table_int8_is_prefix_aware(tmp_path):
    """层表按裸基键记账：带 `model.diffusion_model.` 前缀的 repack 必须查得到（真机 10Eros）。"""
    tensors = {"model.diffusion_model.blocks.0.attn.out_proj.weight":
               torch.zeros(4, 4, dtype=torch.int8),
               "model.diffusion_model.blocks.0.attn.out_proj.weight_scale":
                   torch.full((4, 1), 0.5, dtype=torch.float32)}
    meta = {"_quantization_metadata": json.dumps({"layers": {
        "blocks.0.attn.out_proj": {"format": "int8_tensorwise", "convrot": True,
                                   "convrot_groupsize": 256}}})}
    p = write_safetensors(tmp_path / "prefixed.safetensors", tensors, metadata=meta)
    header = read_header(p)
    key = "model.diffusion_model.blocks.0.attn.out_proj.weight"
    spec = layer_spec(header, key)
    assert spec.get("format") == "int8_tensorwise", "前缀没剥 → 层表查询落空 = 旧 bug"
    assert detect_quant_form(p) == "int8_convrot"


def test_w4a8_sidecars_are_not_weights():
    """w4a8 的三条附属键（s_rel/s_channel/codebook）不是权重键：strict 装载会撞 unexpected。"""
    for suffix in (".weight_s_rel", ".weight_s_channel", ".weight_codebook"):
        assert suffix in QUANT_SIDECAR
        assert is_sidecar("blocks.0.attn.out_proj" + suffix)
    assert not is_sidecar("blocks.0.attn.out_proj.weight")


def test_int4_packed_shape_restored(tmp_path):
    """打包 int4 的行宽是逻辑宽度的一半：骨架按逻辑形状建模。"""
    tensors = {"w.weight": torch.zeros(4, 8, dtype=torch.int8),
               "w.weight_scale": torch.full((4,), 0.5, dtype=torch.float32),
               "w.comfy_quant": json_tensor({"format": "convrot_w4a4",
                                             "convrot_groupsize": 256})}
    p = write_safetensors(tmp_path / "packed.safetensors", tensors)
    header = read_header(p)
    packed = int4_packed_keys(p, header)
    assert "w.weight" in packed
    assert logical_weight_shape(header, "w.weight", packed) == (4, 16)
    assert logical_weight_shape(header, "w.weight") == (4, 8)   # 不传 packed 时不改口径


# ---------------- 反量化与直挂 ----------------

def test_w4a4_dequant_and_mount_parity(tmp_path):
    """convrot_w4a4：反量化档与直挂档的权重逐位同源，直挂前向走 comfy_kitchen 的 int4 核。"""
    torch.manual_seed(0)
    w = torch.randint(-8, 8, (8, 64), dtype=torch.int8)
    scale = torch.rand(8, dtype=torch.float32) * 0.1 + 0.01
    tensors = {"w.weight": w, "w.weight_scale": scale,
               "w.comfy_quant": json_tensor({"format": "convrot_w4a4",
                                             "convrot_groupsize": 64})}
    p = write_safetensors(tmp_path / "w4.safetensors", tensors)

    entries = list(dq.iter_entries(p, torch.float32))
    assert [e[0] for e in entries] == ["fp"]
    deq = entries[0][2]
    assert deq.shape == (8, 128)

    kept = [e for e in dq.iter_entries(p, torch.float32, keep_int4=True) if e[0] == "w4a4"][0]
    from neolab.quant.mount import qt_w4a4_from
    qt = qt_w4a4_from(kept[2], kept[3], torch.float32, kept[4])
    assert tuple(qt.shape) == (8, 128)
    assert torch.allclose(qt.dequantize(), deq, atol=1e-5)


def test_w4a8_dequant_and_mount_parity(tmp_path):
    """asym_w4a8_int8：反量化档与直挂档同源（码表 + 逐组 scale + 逐行 scale）。"""
    torch.manual_seed(0)
    w = torch.randint(0, 16, (8, 16), dtype=torch.int8)
    tensors = {"w.weight": w,
               "w.weight_s_rel": torch.rand(8, 2, dtype=torch.float32) * 0.1 + 0.01,
               "w.weight_s_channel": torch.rand(8, dtype=torch.float32) * 0.1 + 0.01,
               "w.weight_codebook": torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)}
    meta = {"_quantization_metadata": json.dumps({"layers": {
        "w": {"format": "asym_w4a8_int8", "group_size": 16, "convrot": True,
              "convrot_groupsize": 16}}})}
    p = write_safetensors(tmp_path / "w4a8.safetensors", tensors, metadata=meta)

    deq = [e for e in dq.iter_entries(p, torch.float32) if e[1] == "w.weight"][0][2]
    assert deq.shape == (8, 32)
    kept = [e for e in dq.iter_entries(p, torch.float32, keep_int4=True) if e[0] == "w4a8"][0]
    from neolab.quant.mount import qt_w4a8_from
    qt = qt_w4a8_from(kept[2], kept[3], kept[4], kept[5], kept[6], torch.float32,
                      kept[7], kept[8])
    assert tuple(qt.shape) == (8, 32)
    assert torch.allclose(qt.dequantize(), deq, atol=1e-5)


def test_w6a8_mixed_dequant_and_mount_parity(tmp_path):
    from comfy_kitchen.tensor.w4a8_int8 import quantize_w4a8_int8_weight
    from neolab.core import registry
    from neolab.errors import EngineError
    from neolab.families import FAMILIES
    from neolab.quant.mount import qt_w4a8_from

    torch.manual_seed(0)
    weight = torch.randn(8, 32, dtype=torch.bfloat16)
    qdata, s_rel, s_channel, correction, codebook = quantize_w4a8_int8_weight(
        weight, group_size=16, convrot_groupsize=16, bits=6)
    tensors = {"w.weight": qdata,
               "w.weight_s_rel": s_rel,
               "w.weight_s_channel": s_channel,
               "w.comfy_quant": json_tensor({"format": "w6a8_int8", "group_size": 16,
                                             "convrot": True, "convrot_groupsize": 16}),
               "t.weight": torch.full((4, 4), 3, dtype=torch.int8),
               "t.weight_scale": torch.ones(4, 1, dtype=torch.float32),
               "t.comfy_quant": json_tensor({"format": "int8_tensorwise", "convrot": True,
                                             "convrot_groupsize": 256})}
    p = write_safetensors(tmp_path / "w6a8.safetensors", tensors)
    assert detect_quant_form(p) == "w6a8_int8"
    assert registry.quant_forms_of(p) == ("int8_convrot", "w6a8_int8")
    assert FORM_QUANT[detect_quant_form(p)] == "int4"
    packed = int4_packed_keys(p, read_header(p))
    assert logical_weight_shape(read_header(p), "w.weight", packed) == (8, 32)

    entries = list(dq.iter_entries(p, torch.float32, keep_int4=True))
    assert entries[0][0] == "w6a8"
    kept = entries[0]
    qt = qt_w4a8_from(kept[2], kept[3], kept[4], kept[5], kept[6], torch.float32,
                      kept[7], kept[8])
    assert tuple(qt.shape) == (8, 32)
    deq = [e for e in dq.iter_entries(p, torch.float32) if e[1] == "w.weight"][0][2]
    assert torch.allclose(qt.dequantize(), deq, atol=1e-5)

    role = {r.role: r for r in FAMILIES["minimax_h3"].roles}["dit"]
    registry.check_role_quant(role, p, "w6a8")
    registry.check_role_quant(role, p, "int4")
    with pytest.raises(EngineError):
        registry.check_role_quant(role, p, "w4a8")
    with pytest.raises(EngineError):
        registry.check_role_quant(role, p, "int8")


def test_layer_table_int8_dequant_uses_int8_path(tmp_path):
    """层表 int8（无逐键 comfy_quant）必须走 int8 反量化：旧口径按 fp8 标量公式 = 静默错值。"""
    w = torch.tensor([[1, 2, 3, 4], [-1, -2, -3, -4], [1, 1, 1, 1], [2, 2, 2, 2]],
                     dtype=torch.int8)
    scale = torch.full((4, 1), 0.5, dtype=torch.float32)
    tensors = {"blocks.0.attn.out_proj.weight": w, "blocks.0.attn.out_proj.weight_scale": scale}
    meta = {"_quantization_metadata": json.dumps({"layers": {
        "blocks.0.attn.out_proj": {"format": "int8_tensorwise", "convrot": False}}})}
    p = write_safetensors(tmp_path / "layertable.safetensors", tensors, metadata=meta)

    out = [e for e in dq.iter_entries(p, torch.float32, dequant_int8=True)
           if e[1].endswith("weight")][0][2]
    assert torch.allclose(out, w.float() * 0.5, atol=1e-6)
    entry = [e for e in dq.iter_entries(p, torch.float32) if e[0] == "int8"][0]
    assert entry[4] is False and entry[5] == 0

    # 无层表、纯 dtype 事实（I8 + 逐行 scale）也要走 int8 路，不许落 fp8 公式
    tensors2 = {"blocks.1.attn.out_proj.weight": w,
                "blocks.1.attn.out_proj.weight_scale": scale}
    p2 = write_safetensors(tmp_path / "bare_int8.safetensors", tensors2)
    out2 = [e for e in dq.iter_entries(p2, torch.float32, dequant_int8=True)
            if e[1].endswith("weight")][0][2]
    assert torch.allclose(out2, w.float() * 0.5, atol=1e-6)


def test_fp_entries_get_row_permutations(tmp_path):
    """fp 条目与量化条目走同一套行重排：fc1 半行交换（ComfyUI [gate; up] ->
    diffusers SwiGLU [main; gate]）、qkv 连续三分。int8 直挂的 fp 早分支曾丢 fc1
    交换（源 1f390bb）：token_refiner 文本流被搅乱，出片与提示词无关。"""
    from neolab.parts.h3.dit import _inject_quant

    fc1 = torch.arange(32, dtype=torch.float32).reshape(8, 4).to(torch.bfloat16)
    qkv = (torch.arange(36, dtype=torch.float32).reshape(9, 4) + 100).to(torch.bfloat16)
    p = write_safetensors(tmp_path / "plain.safetensors", {
        "token_refiner.blocks.0.mlp.fc1.weight": fc1,
        "token_refiner.blocks.0.attn.qkv_proj.weight": qkv,
    })

    model = torch.nn.Module()
    model.token_refiner = torch.nn.Module()
    model.token_refiner.refiner_blocks = torch.nn.ModuleList([torch.nn.Module()])
    blk = model.token_refiner.refiner_blocks[0]
    blk.ff = torch.nn.Module()
    blk.ff.net = torch.nn.ModuleList([torch.nn.Module()])
    blk.ff.net[0].proj = torch.nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)
    blk.attn = torch.nn.Module()
    blk.attn.to_q = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
    blk.attn.to_k = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
    blk.attn.to_v = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)

    injected, pruned = _inject_quant(model, p, torch.bfloat16)
    assert pruned == [] and len(injected) == 4
    w = blk.ff.net[0].proj.weight.data
    assert torch.equal(w[:4], fc1[4:])
    assert torch.equal(w[4:], fc1[:4])
    assert torch.equal(blk.attn.to_q.weight.data, qkv[:3])
    assert torch.equal(blk.attn.to_k.weight.data, qkv[3:6])
    assert torch.equal(blk.attn.to_v.weight.data, qkv[6:9])


def test_quantfunc_rejected_explicitly(tmp_path):
    """quantfunc 容器：装载侧显式抛，不许静默产出 bf16 垃圾。"""
    tensors = {"blocks.0.attn.out_proj.qweight": torch.zeros(4, 4, dtype=torch.int8),
               "blocks.0.attn.out_proj.proj_up": torch.zeros(4, 2, dtype=torch.int8),
               "blocks.0.attn.out_proj.smooth_factor": torch.zeros(4, dtype=torch.bfloat16)}
    p = write_safetensors(tmp_path / "qf.safetensors", tensors,
                          metadata={"quantfunc_model_id": "abc"})
    with pytest.raises(ValueError, match="quantfunc"):
        list(dq.iter_weights(p))
    with pytest.raises(ValueError, match="quantfunc"):
        list(dq.iter_entries(p))


# ---------------- 真机对账 ----------------

REAL_FORMS = sorted([
    ("int4/MiniMax_H3_FL2VA_pruned_int4_convrot.safetensors", "convrot_w4a4"),
    ("int4/minimax_h3_fl2va_pruned_w4a8_mixed.safetensors", "w4a8_int8"),
    ("NSW/10Eros_Max_h3_fl2va_pruned_int8_convrot.safetensors", "int8_convrot"),
    ("NSW/10Eros_Max_h3_TURBO-hybrid_beta5_int8.safetensors", "int8_convrot"),
    ("NVFP4/minimax_h3_fl2va_pruned_nvfp4_convrot_int8.safetensors", "nvfp4"),
    ("turbo/minimax_h3_ref2va_8steps_quantfunc_int4_r128.safetensors", "quantfunc"),
])


@pytest.mark.parametrize("rel,form", REAL_FORMS)
def test_real_files_classify_by_header(rel, form):
    """真机六发的形态判定（文件名会骗人：`..._int8_convrot` 实为层表 int8 前缀 repack）。"""
    p = H3_DIR / rel.replace("/", "\\")
    if not p.is_file():
        pytest.skip(f"权重文件不在本机：{p}")
    assert detect_quant_form(p) == form


@pytest.mark.heavy   # 三发真件全量反量化对拍（int4/w4a8/int8），CPU 与内存大户
def test_real_int4_dequant_matches_int8_sibling():
    """int4 / w4a8 反量化与同族 int8 权重对拍：码制解码正确性的真机证据。"""
    if not (INT4_CONVROT.is_file() and W4A8_MIXED.is_file() and INT8_REF.is_file()):
        pytest.skip("需要 MiniMaxH3 真机文件")
    key = "blocks.0.attn.out_proj.weight"

    def dequanted(path):
        for entry in dq.iter_entries(path, torch.float32, dequant_int8=True):
            if entry[1] == key:
                return entry[2]
        raise AssertionError(f"{path.name}: 没有 {key}")

    ref = dequanted(INT8_REF)
    for path in (INT4_CONVROT, W4A8_MIXED):
        got = dequanted(path)
        assert got.shape == ref.shape, (path.name, got.shape, ref.shape)
        relerr = float((got - ref).norm() / ref.norm())
        assert relerr < 0.30, f"{path.name} 与 int8 基线偏离 {relerr:.3f}"


def test_real_quantfunc_rejected():
    if not QUANTFUNC.is_file():
        pytest.skip(f"权重文件不在本机：{QUANTFUNC}")
    with pytest.raises(ValueError, match="quantfunc"):
        list(dq.iter_weights(QUANTFUNC))


@pytest.mark.heavy   # 真件 int4 全权重直挂（打包行宽还原），CPU 与内存大户
def test_real_int4_mount_shapes():
    """真机 int4 直挂：QuantizedTensor 的逻辑形状 = 骨架形状（打包行宽还原）。"""
    if not (INT4_CONVROT.is_file() and W4A8_MIXED.is_file()):
        pytest.skip("需要 MiniMaxH3 真机文件")
    from neolab.quant.mount import qt_w4a4_from, qt_w4a8_from
    key = "blocks.0.attn.out_proj.weight"
    cases = [(INT4_CONVROT, lambda e: qt_w4a4_from(e[2], e[3], torch.float32, e[4])),
             (W4A8_MIXED, lambda e: qt_w4a8_from(e[2], e[3], e[4], e[5], e[6],
                                                 torch.float32, e[7], e[8]))]
    for path, maker in cases:
        entry = [e for e in dq.iter_entries(path, torch.float32, keep_int4=True)
                 if e[1] == key][0]
        qt = maker(entry)
        assert tuple(qt.shape) == (5376, 7168), (path.name, tuple(qt.shape))


def loader_unmapped_keys(path):
    """装载侧口径的「骨架无家可归」键集（sidecar 过滤 + 前缀归一 + keymap 落空）。"""
    from neolab.parts.h3.keymap import map_keys
    from neolab.quant.header import read_header, strip_model_prefix, strip_prefix_key

    header = read_header(path)
    keys = [k for k in header if k != "__metadata__" and not is_sidecar(k)]
    _, prefix = strip_model_prefix(keys)
    out = []
    for k in keys:
        bare = strip_prefix_key(k, prefix)
        if [t for _, t in map_keys([bare])] == [None]:
            out.append(bare)
    return out


def test_architecture_variant_is_rejected():
    """fasth3_omniref 每块多一条 `attn.to_gate_compress`：骨架没有这一支 = 显式拒绝。

    旧口径把落空的键塞进 `pruned_seen` 就没人管了 —— 装得上、跑得动，跑的却是缺一整支的模型。
    剪枝版的 `adaln_t_table`（时间嵌入 MLP 换成 rank-8 查表，前向走 `blocks.*.adaln_proj`）
    是已验口径，走白名单放行。
    """
    from neolab.families.minimaxh3 import PRUNED_ALLOWED, unmapped_variant_keys

    assert PRUNED_ALLOWED == {"adaln_t_table"}
    assert unmapped_variant_keys(["adaln_t_table"]) == []
    assert unmapped_variant_keys(["adaln_t_table", "blocks.0.attn.to_gate_compress.weight"]) == \
        ["blocks.0.attn.to_gate_compress.weight"]
    if not (FASTH3.is_file() and INT8_REF.is_file()):
        pytest.skip("需要 MiniMaxH3 真机文件")
    assert unmapped_variant_keys(loader_unmapped_keys(INT8_REF)) == []
    extra = unmapped_variant_keys(loader_unmapped_keys(FASTH3))
    assert len(extra) == 50 and all("to_gate_compress" in k for k in extra), extra[:3]


def test_real_family_gate():
    """家族闸门：int4 文件走 int4 档、int8 文件走 int8 档、int4 文件不许混进 int8 档。"""
    if not H3_DIR.is_dir():
        pytest.skip(f"模型目录不在本机：{H3_DIR}")
    from neolab.core import registry
    from neolab.families import FAMILIES
    from neolab.errors import EngineError

    role = {r.role: r for r in FAMILIES["minimax_h3"].roles}["dit"]
    assert "int4_convrot" in role.quant_ok and "w4a8_int8" in role.quant_ok
    assert "int4" in FAMILIES["minimax_h3"].quant_formats
    assert "w4a8" in FAMILIES["minimax_h3"].quant_formats
    assert "w6a8" in FAMILIES["minimax_h3"].quant_formats
    cases = [(INT4_CONVROT, "int4", True), (W4A8_MIXED, "int4", True),
             (W4A8_MIXED, "w4a8", True), (W4A8_MIXED, "w6a8", False),
             (INT8_REF, "int8", True), (INT4_CONVROT, "int8", False),
             (W4A8_MIXED, "int8", False)]
    for path, quant, ok in cases:
        if not path.is_file():
            continue
        if ok:
            registry.check_role_quant(role, path, quant)
        else:
            with pytest.raises(EngineError):
                registry.check_role_quant(role, path, quant)


def test_h3_stream_margin_footprint_model():
    """足迹感知余量：te 角色 / 缺形状回退默认余量（None）；dit 余量随 token 数单调；
    bench 足迹余量保证 24G 卡驻留门禁成立（est + margin <= usable），而 37k token 的大足迹
    必须超出门禁（2026-12-11 回归：斜率曾按步后 allocated 标定，1000 倍低估 → 大足迹误驻留、
    WDDM 溢页）。"""
    from neolab.families.minimaxh3 import (_DIT_NEVER_RESIDENT_MIB,
                                           _DIT_RESIDENT_HEADROOM_MIB,
                                           _h3_sampling_tokens, _h3_stream_margin)

    assert _h3_stream_margin("te", {"width": 480, "height": 256, "frames": 56}) is None
    assert _h3_stream_margin("dit", {}) is None
    assert _h3_sampling_tokens(56, 256, 480) == 17 * 120
    assert _h3_sampling_tokens(124, 544, 960) == 37 * 510
    bench = _h3_stream_margin("dit", {"width": 480, "height": 256, "frames": 56})
    mid = _h3_stream_margin("dit", {"width": 672, "height": 352, "frames": 73})
    big = _h3_stream_margin("dit", {"width": 960, "height": 544, "frames": 124})
    full = _h3_stream_margin("dit", {"width": 768, "height": 1344, "frames": 124})
    assert bench >= _DIT_RESIDENT_HEADROOM_MIB
    assert bench < mid < big < full
    # 外推保护：越实测足迹 4 倍 cap = 显式流式（margin 永不可满足）
    assert _h3_stream_margin("dit", {"width": 3840, "height": 2160,
                                     "frames": 362}) == _DIT_NEVER_RESIDENT_MIB
    # 干净 24G 卡（可用 22,839）只放行小足迹驻留（头寸 2,048 + reserved 高水位复标定的瞬态
    # 斜率 224 MiB/ktoken）；37k token 采样池实测 8.93 GiB，驻留必然溢页 → 必须流式
    assert bench + 19_998 <= 22_839
    assert big + 19_998 > 22_839
    assert full + 19_998 > 22_839
    assert bench + 19_998 <= 46_000


def test_h3_transient_mib_advisory_hook():
    """advisory 形状感知瞬态项（`FamilySpec.budget_transient_mib` 钩子）：与流式余量
    同一线性模型（margin = 头寸 + 瞬态）；缺形状 → None（核心回退 0）；**无越界哨兵**
    ——advisory 永是提醒不是门槛，越界只抬预估（哨兵归流式余量钩子）。"""
    from neolab.families.minimaxh3 import (_DIT_RESIDENT_HEADROOM_MIB,
                                           _h3_stream_margin, _h3_transient_mib)

    assert _h3_transient_mib({}) is None
    assert _h3_transient_mib({"width": 480, "height": 256}) is None    # 缺 frames
    bench_opts = {"width": 480, "height": 256, "frames": 56}
    mid_opts = {"width": 672, "height": 352, "frames": 73}
    t_bench, t_mid = _h3_transient_mib(bench_opts), _h3_transient_mib(mid_opts)
    assert 0 <= t_bench < t_mid                                        # 随 token 数单调
    # 与流式余量钩子共用同一真源：cap 内的 margin = 头寸 + 瞬态
    assert _h3_stream_margin("dit", bench_opts) == _DIT_RESIDENT_HEADROOM_MIB + t_bench
    # 越界形状：流式余量给哨兵，advisory 瞬态项仍是有限预估（线性外推，只影响提醒值）
    over = {"width": 3840, "height": 2160, "frames": 362}
    assert _h3_transient_mib(over) is not None and _h3_transient_mib(over) > t_mid


def test_h3_spec_declares_transient_hook():
    """h3 家族声明把瞬态模型接进 advisory（预估 = 档基准 + tokens×斜率×安全系数）。"""
    from neolab.families.minimaxh3 import MINIMAXH3, _h3_transient_mib

    assert MINIMAXH3.budget_transient_mib is _h3_transient_mib


def test_h3_qt_streaming_partial_residency_budget():
    """partial residency 控制器：按字节预算选常驻前缀；offload/promote 只动常驻子集；
    rebalance 先降后升（形状变了 K 跟着变，不重建会话）。"""
    import torch
    from torch import nn

    from neolab.parts.h3.dit import attach_qt_streaming

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1 << 18, dtype=torch.float32))   # 1 MiB

    holder = nn.Module()
    holder.transformer_blocks = nn.ModuleList([_Block() for _ in range(5)])
    holder.token_refiner = _Block()
    holder.norm_out = _Block()
    ctl = attach_qt_streaming(holder, device="cpu", buffer_device="cpu")
    assert ctl.total_blocks == 7
    assert ctl.rebalance(3) == 3 and ctl.resident_blocks == 3
    freed, pinned = ctl.offload()
    assert freed == 3 * (1 << 20)
    ctl.promote()
    assert ctl.rebalance(0) == 0
    assert ctl.rebalance(99) == 7
    ctl.remove()
    assert ctl.handles == []
