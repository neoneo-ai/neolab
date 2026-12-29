r"""MiniMaxH3 pruned 骨架单测（AdaLN rank-8 查表档，`parts/h3/pruned.py`）。

覆盖四层：
  1. 判定与读表：`is_pruned_header` / `read_pruned_table`（合成 safetensors + 真件 skip 门）；
  2. 子模块替换：`make_pruned` 在小骨架上的类型/形状/dtype；
  3. 公式黄金值：查表 lerp、无 silu 调制、norm_out（shift-then-scale 顺序）——
     期望值在测试里独立手算，防公式转录错（尤其：pruned 档**无 silu**）；
  4. 小骨架全前向冒烟：pruned 模块挂进 diffusers 0.42.1 标准 forward
     （time_proj 恒等 + 查表 + adaln_indices 寻址 + norm_out）接线正确；
  5. 真件全量装载（heavy）：`load_transformer(quant="int8", verify=True)` 无 missing、
     `pruned_seen == ["adaln_t_table"]`、查表 fp32、adaln [96768, 8]。
"""
import json
import struct
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.core import registry                                     # noqa: E402
from neolab.parts.h3.pruned import (PrunedAdaLayerNormModulation,      # noqa: E402
                                    PrunedAdaLayerNormOut, PrunedIdentity, PrunedTimeEmbedder,
                                    is_pruned_header, make_pruned, read_pruned_table)

H3_DIR = registry.MODEL_ROOT / "diffusion_models" / "MiniMaxH3"     # 模型根派生
PRUNED_INT8 = H3_DIR / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
STANDARD_INT8 = H3_DIR / "minimax_h3_fl2va_int8_convrot.safetensors"
PREFIXED_PRUNED = H3_DIR / "turbo" / "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors"

# 小骨架：rope 几何与真件同构（head_dim=128 + rope_freq_dim=16），其余缩到最小
SMALL_CONFIG = dict(num_attention_heads=2, attention_head_dim=128, hidden_size=64,
                    num_layers=2, num_refiner_layers=1, ffn_dim=128, text_dim=32,
                    freq_dim=16, time_embed_hidden_dim=64, time_embed_dim=32)


def write_f32_safetensors(path, tensors):
    """最小 safetensors 写者（F32 only，与 units 测试同一条读侧口径）。"""
    offset, header = 0, {}
    for key, tensor in tensors.items():
        tensor = tensor.contiguous()
        nbytes = tensor.numel() * tensor.element_size()
        header[key] = {"dtype": "F32", "shape": list(tensor.shape),
                       "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        for tensor in tensors.values():
            fh.write(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return path


def small_pruned_model(table=None):
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
    model = MiniMaxH3Transformer3DModel(**SMALL_CONFIG)
    if table is not None:
        make_pruned(model, table)
    return model


# ---------------- 1. 判定与读表 ----------------

def test_is_pruned_header_shapes():
    pruned = {"adaln_t_table": {"shape": [1025, 8]},
              "blocks.0.adaln_proj.linear.weight": {"shape": [96768, 8]}}
    assert is_pruned_header(pruned) is True
    # 标准档：无表 + Linear(2688, ·)
    assert is_pruned_header({"blocks.0.adaln_proj.linear.weight":
                             {"shape": [96768, 2688]}}) is False
    # 有表但 adaln 仍是标准入维 =  hybrid/坏件：不认（装载侧会显式炸，不在判定层兜底）
    assert is_pruned_header({"adaln_t_table": {"shape": [1025, 8]},
                             "blocks.0.adaln_proj.linear.weight": {"shape": [96768, 2688]}}) is False
    # 表秩与 adaln 入维不一致
    assert is_pruned_header({"adaln_t_table": {"shape": [1025, 8]},
                             "blocks.0.adaln_proj.linear.weight": {"shape": [96768, 16]}}) is False
    # 表不二维 / 无块 adaln
    assert is_pruned_header({"adaln_t_table": {"shape": [1025]}}) is False
    assert is_pruned_header({"adaln_t_table": {"shape": [1025, 8]}}) is False


def test_read_pruned_table_synthetic(tmp_path):
    table = torch.arange(1025 * 8, dtype=torch.float32).reshape(1025, 8) / 100.0
    path = write_f32_safetensors(tmp_path / "t.safetensors",
                                 {"adaln_t_table": table, "blocks.0.norm1.weight":
                                  torch.ones(4, dtype=torch.float32)})
    got = read_pruned_table(path)
    assert got is not None and got.dtype == torch.float32
    assert got.shape == (1025, 8)
    assert torch.equal(got, table)
    # 标准档（无表键）= None
    plain = write_f32_safetensors(tmp_path / "p.safetensors",
                                  {"blocks.0.norm1.weight": torch.ones(4)})
    assert read_pruned_table(plain) is None


def test_lora_reserve_mib_counts_files_and_fallback(tmp_path):
    from neolab.families.minimaxh3 import lora_reserve_mib

    assert lora_reserve_mib([]) == 0
    p = tmp_path / "lora.safetensors"
    p.write_bytes(b"0" * (2 * 1024 * 1024 + 1))
    assert lora_reserve_mib([{"path": str(p)}]) == 3 + 512
    assert lora_reserve_mib([{"path": str(tmp_path / "missing.safetensors")}]) == 1024 + 512


def test_read_pruned_table_prefixed_repack(tmp_path):
    """ComfyUI repack 的整副 `model.diffusion_model.` 前缀：判定与读表都先归一。"""
    table = torch.arange(1025 * 8, dtype=torch.float32).reshape(1025, 8) / 100.0
    path = write_f32_safetensors(tmp_path / "packed.safetensors",
                                 {"model.diffusion_model.adaln_t_table": table,
                                  "model.diffusion_model.blocks.0.adaln_proj.linear.weight":
                                  torch.ones(4, 8, dtype=torch.float32)})
    from neolab.quant.header import read_header
    assert is_pruned_header(read_header(path)) is True
    got = read_pruned_table(path)
    assert got is not None and got.shape == (1025, 8)
    assert torch.equal(got, table)


@pytest.mark.disk
def test_real_prefixed_pruned_header_and_table():
    """真机 Singularity repack：前缀归一后与裸键 pruned 件同一解剖（932 键逐键等）。"""
    if not PREFIXED_PRUNED.is_file():
        pytest.skip(f"真件不在本机：{PREFIXED_PRUNED.name}")
    from neolab.quant.header import read_header, strip_model_prefix, strip_prefix_key
    from neolab.quant.sidecar import is_sidecar

    header = read_header(PREFIXED_PRUNED)
    keys = [k for k in header if k != "__metadata__" and not is_sidecar(k)]
    _, prefix = strip_model_prefix(keys)
    assert prefix == "model.diffusion_model."
    assert is_pruned_header(header) is True
    table = read_pruned_table(PREFIXED_PRUNED)
    assert table is not None and table.shape == (1025, 8)
    if PRUNED_INT8.is_file():
        bare = {strip_prefix_key(k, prefix) for k in keys}
        ref = {k for k in read_header(PRUNED_INT8)
               if k != "__metadata__" and not is_sidecar(k)}
        assert bare == ref


@pytest.mark.disk
def test_real_pruned_header_and_table():
    if not PRUNED_INT8.is_file():
        pytest.skip(f"真件不在本机：{PRUNED_INT8.name}")
    from neolab.quant.header import read_header
    header = read_header(PRUNED_INT8)
    assert is_pruned_header(header) is True
    table = read_pruned_table(PRUNED_INT8)
    assert table is not None and table.shape == (1025, 8)
    assert table.dtype == torch.float32 and bool(torch.isfinite(table).all())
    if STANDARD_INT8.is_file():
        assert is_pruned_header(read_header(STANDARD_INT8)) is False
        assert read_pruned_table(STANDARD_INT8) is None


# ---------------- 2. make_pruned 替换 ----------------

def test_make_pruned_swaps_small_model():
    table = torch.randn(1025, 8)
    model = small_pruned_model(table)
    assert isinstance(model.time_proj, PrunedIdentity)
    assert isinstance(model.time_embedder, PrunedTimeEmbedder)
    assert model.time_embedder.table.dtype == torch.float32
    assert model.time_embedder.table.shape == (1025, 8)
    for block in model.transformer_blocks:
        assert isinstance(block.adaln_proj, PrunedAdaLayerNormModulation)
        assert block.adaln_proj.linear.weight.shape == (6 * 64 * 3, 8)
        assert block.adaln_proj.linear.bias.shape == (6 * 64 * 3,)
    assert isinstance(model.norm_out, PrunedAdaLayerNormOut)
    assert model.norm_out.linear.weight.shape == (2 * 64, 8)
    # 其余子模块原封不动（proj_in/token_refiner/attn 等两侧同名同形）
    assert model.proj_in.weight.shape == (64, 24 * 1 * 2 * 2)
    assert len(model.token_refiner.refiner_blocks) == 1


def test_make_pruned_dtype_follows_skeleton():
    model = small_pruned_model()
    model.to(torch.bfloat16)
    make_pruned(model, torch.randn(1025, 8))
    assert model.transformer_blocks[0].adaln_proj.linear.weight.dtype == torch.bfloat16
    assert model.norm_out.linear.weight.dtype == torch.bfloat16
    # 查表恒 fp32（不跟骨架 dtype——参照档口径：lerp 在 fp32 里算）
    assert model.time_embedder.table.dtype == torch.float32


# ---------------- 3. 公式黄金值 ----------------

def test_pruned_time_embedder_lerp_golden():
    table = torch.tensor([[0.0, 1.0], [1.0, 2.0], [3.0, 0.0]])
    emb = PrunedTimeEmbedder(table)
    # steps = 2：t=0 -> row0；t=0.25 -> lerp(row0,row1,0.5)；t=0.5 -> row1；
    # t=1 -> row2；越界 clamp 到 [0,1]
    got = emb(torch.tensor([0.0, 0.25, 0.5, 1.0, -0.5, 1.5]))
    want = torch.tensor([[0.0, 1.0], [0.5, 1.5], [1.0, 2.0], [3.0, 0.0],
                         [0.0, 1.0], [3.0, 0.0]])
    assert torch.allclose(got, want, atol=1e-6)
    assert got.dtype == torch.float32


def test_pruned_adaln_modulation_golden():
    torch.manual_seed(0)
    rank, hidden = 2, 2
    out_features = 6 * hidden * 3          # MINIMAX_H3_MODALITY_NUM = 3
    mod = PrunedAdaLayerNormModulation(rank, hidden)
    with torch.no_grad():
        mod.linear.weight.copy_(
            torch.arange(out_features * rank, dtype=torch.float32).reshape(out_features, rank) * 0.01 + 0.1)
        mod.linear.bias.copy_(torch.arange(out_features, dtype=torch.float32) * 0.05 - 0.3)
    temb = torch.tensor([[0.5, -0.5]])          # 1 个唯一时间步 -> 3 个 modality 行
    out = mod(temb)
    # 独立手算：linear（**无 silu**）-> view(-1, 6*hidden) -> chunk(6)
    lin = temb @ mod.linear.weight.t() + mod.linear.bias     # [1, out_features]
    rows = lin.view(-1, 6 * hidden)                            # [3, 12]
    for i, part in enumerate(out):
        assert part.shape == (3, hidden)
        assert torch.allclose(part, rows.chunk(6, dim=-1)[i], atol=1e-6)
    # 无 silu 断言：silu(temb) != temb 时结果必须不同（防转录错把 silu 带回来）
    lin_silu = torch.nn.functional.silu(temb) @ mod.linear.weight.t() + mod.linear.bias
    assert not torch.allclose(lin, lin_silu, atol=1e-3)


def test_pruned_adaln_modulation_casts_to_linear_dtype():
    mod = PrunedAdaLayerNormModulation(8, 16).to(torch.bfloat16)
    out = mod(torch.randn(3, 8))                # fp32 输入
    assert out[0].dtype == torch.bfloat16       # linear 入口 cast（temb 精度不进 bf16 权重矩阵乘）


def test_pruned_adaln_out_golden():
    torch.manual_seed(1)
    rank, hidden = 2, 2
    out_mod = PrunedAdaLayerNormOut(rank, hidden, eps=1e-5)
    with torch.no_grad():
        out_mod.linear.weight.copy_(torch.tensor([[0.3, -0.2], [0.1, 0.4],
                                                  [-0.5, 0.2], [0.0, 0.7]]))
        out_mod.linear.bias.copy_(torch.tensor([0.1, -0.1, 0.2, 0.3]))
        out_mod.norm.weight.copy_(torch.ones(hidden))
    hidden_in = torch.tensor([[[0.6, -0.4], [1.2, 0.3], [-0.9, 0.1], [0.5, 0.5]]])
    temb = torch.tensor([[0.4, -0.3], [-0.2, 0.6]])            # 2 个唯一时间步
    idx = torch.tensor([0, 1, 0, 1])
    got = out_mod(hidden_in, temb, idx)
    # 独立手算：shift-then-scale 顺序（与标准 MiniMaxH3AdaLayerNormOut 同序）
    lin = temb @ out_mod.linear.weight.t() + out_mod.linear.bias   # [2, 4]
    shift, scale = lin.chunk(2, dim=-1)                            # [2, 2] each
    rms = hidden_in.pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()
    want = hidden_in / rms * (1.0 + scale[idx]) + shift[idx]
    assert torch.allclose(got, want, atol=1e-5)


# ---------------- 4. 小骨架全前向冒烟 ----------------

def test_small_pruned_forward_smoke():
    torch.manual_seed(2)
    model = small_pruned_model(torch.randn(1025, 8))
    model.eval()
    # 手工 packed 序列：text 3 行 + video 8 行（lt=2, lh=lw=4 -> 2*2*2）+ audio 4 行（num_audio=2）
    n_t, n_v, n_a = 3, 8, 4
    seq = n_t + n_v + n_a
    text_idx = torch.arange(n_t)
    video_idx = torch.arange(n_t, n_t + n_v)
    audio_idx = torch.arange(n_t + n_v, seq)
    token_tags = torch.cat([torch.ones(n_t, dtype=torch.long),
                            torch.zeros(n_v, dtype=torch.long),
                            torch.full((n_a,), 2, dtype=torch.long)])
    timestep_indices = torch.cat([torch.zeros(n_t, dtype=torch.long),
                                  torch.zeros(n_v, dtype=torch.long),
                                  torch.ones(n_a, dtype=torch.long)])
    position = torch.zeros(seq, 3)
    position[video_idx] = torch.stack([torch.arange(n_v) // 4,
                                       (torch.arange(n_v) // 2) % 2,
                                       torch.arange(n_v) % 2], dim=-1).float()
    position[audio_idx] = torch.stack([torch.zeros(n_a), torch.zeros(n_a),
                                       torch.arange(n_a).float()], dim=-1)
    with torch.no_grad():
        video_out, audio_out = model(
            hidden_states=torch.randn(1, n_v, 24 * 4),        # [1, rows, in_channels*patch]
            audio_hidden_states=torch.randn(1, n_a, 32),
            encoder_hidden_states=torch.randn(1, n_t, 32),   # text_dim=32
            timestep=torch.tensor([0.7, 0.3]),                # 2 个唯一时间步（t 域 [0,1]）
            timestep_indices=timestep_indices,
            token_tags=token_tags,
            position_ids=position,
            video_indices=video_idx,
            audio_indices=audio_idx,
            text_indices=text_idx,
            return_dict=False)
    assert video_out.shape == (1, n_v, 24 * 4)
    assert audio_out.shape == (1, n_a, 32)
    assert torch.isfinite(video_out).all() and torch.isfinite(audio_out).all()


# ---------------- 5. 真件全量装载（heavy） ----------------

@pytest.mark.heavy
@pytest.mark.disk
def test_real_pruned_full_load_int8():
    if not PRUNED_INT8.is_file():
        pytest.skip(f"真件不在本机：{PRUNED_INT8.name}")
    from neolab.parts.h3.dit import load_transformer
    from neolab.families.minimaxh3 import unmapped_variant_keys

    model, injected, missing, pruned_seen = load_transformer(
        str(PRUNED_INT8), device="cpu", quant="int8", verify=True)
    assert missing == [], f"pruned 件装载缺参数：{missing[:6]}"
    assert pruned_seen == ["adaln_t_table"], pruned_seen
    # 表被消费且留 fp32（主循环跳过的那发键另有归宿）
    assert unmapped_variant_keys(pruned_seen) == []
    assert isinstance(model.time_embedder, PrunedTimeEmbedder)
    assert model.time_embedder.table.dtype == torch.float32
    assert model.time_embedder.table.shape == (1025, 8)
    adaln = model.transformer_blocks[0].adaln_proj
    assert isinstance(adaln, PrunedAdaLayerNormModulation)
    assert adaln.linear.weight.shape == (96768, 8)
    assert isinstance(model.norm_out, PrunedAdaLayerNormOut)
    assert model.norm_out.linear.weight.shape == (10752, 8)
    assert len(injected) > 500


@pytest.mark.heavy
@pytest.mark.disk
def test_real_prefixed_pruned_full_load_int8():
    """repack 前缀件走同一条装载路：剥前缀后与裸键 pruned 件同骨架、可整副注入。"""
    if not PREFIXED_PRUNED.is_file():
        pytest.skip(f"真件不在本机：{PREFIXED_PRUNED.name}")
    from neolab.parts.h3.dit import load_transformer
    from neolab.families.minimaxh3 import unmapped_variant_keys

    model, injected, missing, pruned_seen = load_transformer(
        str(PREFIXED_PRUNED), device="cpu", quant="int8", verify=True)
    assert missing == [], f"prefixed pruned 件装载缺参数：{missing[:6]}"
    assert pruned_seen == ["adaln_t_table"], pruned_seen
    assert unmapped_variant_keys(pruned_seen) == []
    assert isinstance(model.time_embedder, PrunedTimeEmbedder)
    assert model.time_embedder.table.shape == (1025, 8)