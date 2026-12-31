"""Krea2 自研 DiT 的纯函数单测（M5b-b1/b2）。

键集来自 reports/keys_m5.json 的 `krea2_dit`（真实 header 直读，折叠键 .N.），断言口径：
自研骨架的参数键集必须**恰好**等于权重键集（1:1，无改名、无拆分），且从 header 推出的
结构参数与 reports/images/keymap.md 第 3 节一致。数值侧只测能脱离权重验证的口径：
RMSNorm 的零中心 (1+scale)、ffn 取整规则、6 段调制顺序、sinusoid 时间嵌入、3 轴 RoPE、
12-tap txtfusion 的轴流向、simple scheduler 的 sigma 表。
"""
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.core import registry                                          # noqa: E402
from neolab.parts.q21.keymap import collapse  # noqa: E402
from neolab.parts.krea2.dit import (  # noqa: E402
    Krea2DiT, DoubleSharedModulation, RMSNorm, SwiGLU, TextFusionTransformer,
    qt_fp8_from, apply_rope, krea2_cfg, rope, simple_sigmas, timestep_embedding,
)

REPORT = Path(__file__).resolve().parent.parent / "reports" / "keys_m5.json"


def header_shapes():
    # 证据件缺件 = 判不了，跳过（spike 目录已不入库，再生器 scripts/spike/m5_keys.py 随之离线）。
    if not REPORT.is_file():
        pytest.skip(f"keymap fixture 不在本机：{REPORT}")
    path = Path(json.loads(REPORT.read_text(encoding="utf-8"))["files"]["krea2_dit"]["path"])
    if not path.exists():
        pytest.skip(f"权重文件不在本机：{path}")
    from neolab.quant.header import read_header
    from neolab.parts.q21.keymap import is_sidecar
    header = read_header(path)
    return {k: tuple(header[k]["shape"]) for k in header
            if k != "__metadata__" and not is_sidecar(k)}


def small_cfg(**over):
    """与全尺寸骨架键名一致的小配置（features = heads * head_dim = 2*128）。"""
    cfg = dict(layers=2, features=256, patch=2, channels=16, heads=2, kvheads=1, tdim=256,
              txtdim=256, txtheads=2, txtlayers=12, multiplier=4, theta=1000)
    cfg.update(over)
    return cfg


def test_krea2_cfg_from_header():
    c = krea2_cfg(header_shapes())
    assert c["layers"] == 28 and c["features"] == 6144 and c["channels"] == 16
    assert c["heads"] == 48 and c["kvheads"] == 12 and c["tdim"] == 256
    assert c["txtdim"] == 2560 and c["txtlayers"] == 12 and c["multiplier"] == 4


def test_skeleton_keys_match_weight_keys():
    """小骨架的折叠键集必须与真实 header 的折叠键集完全相同（1:1 建模的覆盖判据）。"""
    model = Krea2DiT(small_cfg(), device="meta", dtype=torch.bfloat16)
    mine = {collapse(k) for k in dict(model.named_parameters())}
    theirs = {collapse(k) for k in header_shapes()}
    assert mine == theirs, f"missing={sorted(theirs - mine)} extra={sorted(mine - theirs)}"


def test_swiglu_ffn_rounding_to_128():
    assert SwiGLU(6144, 4).gate.weight.shape == (16384, 6144)
    assert SwiGLU(2560, 4).gate.weight.shape == (6912, 2560)  # int(2*2560/3)*4 上取整到 128


def test_rmsnorm_zero_centered_scale():
    """scale 是零中心存储：scale=0 等于纯 RMS 归一，scale=1 等于权重 2 的归一。"""
    x = torch.randn(2, 8) * 3.0
    m = RMSNorm(8, dtype=torch.float32)
    m.scale.data.zero_()
    out0 = m(x)
    ref = torch.nn.functional.rms_norm(x, (8,), weight=torch.ones(8), eps=1e-5)
    assert torch.allclose(out0, ref, atol=1e-5)
    m.scale.data.fill_(1.0)
    out1 = m(x)
    assert torch.allclose(out1, 2.0 * ref, atol=1e-4)


def test_double_shared_modulation_chunk_order():
    dim = 4
    m = DoubleSharedModulation(dim, dtype=torch.float32)
    m.lin.data.copy_(torch.arange(6 * dim, dtype=torch.float32))
    vec = torch.zeros(1, 6 * dim)
    parts = m(vec)
    assert len(parts) == 6 and all(p.shape == (1, dim) for p in parts)
    for i, p in enumerate(parts):
        assert torch.allclose(p, m.lin[i * dim:(i + 1) * dim].reshape(1, dim))


def test_simple_sigmas_matches_comfyui_simple_scheduler():
    s = simple_sigmas(8, 1.0)
    assert s[0] == 1.0 and s[-1] == 0.0 and len(s) == 9
    assert all(a > b for a, b in zip(s, s[1:]))
    assert s[1] == 0.875 and s[7] == 0.125  # 1000 点表按 125 步采样
    s3 = simple_sigmas(4, 3.0)
    assert s3[0] == 1.0 and s3[-1] == 0.0 and s3[1] < 1.0
    # shift 3 的 sigma 表在同样 t 上被压高：sigma = 3t/(1+2t)
    assert abs(s3[1] - 3 * (3 / 4) / (1 + 2 * (3 / 4))) < 1e-9


def test_rope_axes_and_norm_preserving():
    headdim = 128
    axes = [headdim - 12 * (headdim // 16), 6 * (headdim // 16), 6 * (headdim // 16)]
    assert axes == [32, 48, 48] and sum(axes) == headdim
    ids = torch.arange(18).reshape(3, 2, 3).float()  # (b, n, 3)
    freqs = torch.cat([rope(ids[..., i], axes[i], 1000) for i in range(3)], dim=-3).unsqueeze(1)
    assert freqs.shape == (3, 1, 2, 64, 2, 2)
    q = torch.randn(3, 4, 2, 128, dtype=torch.float32)
    qr = apply_rope(q, q, freqs)[0]
    assert torch.allclose(qr.norm(dim=-1), q.norm(dim=-1), atol=1e-4)  # 2x2 块是旋转


def test_timestep_embedding_time_factor():
    """模型侧收到 sigma，time_factor=1000 乘回 1000：cos/sin 自变量 = 1000*sigma。"""
    emb = timestep_embedding(torch.tensor([0.0]), 256)
    assert emb.shape == (1, 256) and abs(float(emb[0, 0]) - 1.0) < 1e-6
    emb1 = timestep_embedding(torch.tensor([1.0]), 256)
    assert abs(float(emb1[0, 0]) - math.cos(1000.0)) < 1e-3


def test_txtfusion_taps_are_the_sequence_axis():
    """12 个 tap 先当序列做注意力，projector 在 tap 轴做 12->1，refiner 才吃 token 序列。"""
    tf = TextFusionTransformer(12, 256, 2, 4, dtype=torch.bfloat16)
    x = torch.randn(2, 5, 12, 256, dtype=torch.bfloat16)
    out = tf(x)
    assert out.shape == (2, 5, 256)
    proj = tf.projector.weight  # (1, 12)：作用在 tap 轴
    assert proj.shape == (1, 12)


def test_process_img_token_and_position_layout():
    """[B,16,4,6] -> 6 个 token（2x2 格 x 16ch x patch4）+ (index,h,w) 三轴位置。"""
    model = Krea2DiT(small_cfg(), device="meta", dtype=torch.bfloat16)
    x = torch.zeros(1, 16, 4, 6)
    img, ids, h, w = model.process_img(x, index=1)
    assert (h, w) == (2, 3) and img.shape == (1, 6, 64)
    assert ids.shape == (1, 6, 3)
    assert torch.all(ids[0, :, 0] == 1)
    assert [tuple(p.tolist()) for p in ids[0]] == [
        (1, 0, 0), (1, 0, 1), (1, 0, 2), (1, 1, 0), (1, 1, 1), (1, 1, 2)]


class _Identity(nn.Module):
    def forward(self, x, **kw):
        return x


class _LastOut(nn.Module):
    def __init__(self, n_out):
        super().__init__()
        self.n_out = n_out

    def forward(self, y, t):
        return torch.empty(1, y.shape[1], self.n_out, device="meta")


class _ToFeatures(nn.Module):
    """形状约定桩：[B,n,d] -> [B,n,features]，让 meta 前向能过 cat。"""

    def __init__(self, features):
        super().__init__()
        self.features = features

    def forward(self, x, mask=None):
        return torch.empty(1, x.shape[1], self.features, device="meta")


class _SpyBlock(nn.Module):
    """记录 block 入参并原样返回 combined：meta 前向里读出 tvec 行数/token 数/切点，不跑数值。"""

    def __init__(self, seen):
        super().__init__()
        self.seen = seen

    def forward(self, combined, tvec, freqs, zero_index):
        self.seen.update(tvec_rows=tvec.shape[0], tokens=combined.shape[1],
                         zero_index=zero_index)
        return combined


def _spy_forward(monkeypatch, model):
    seen = {}
    features = model.last.linear.in_features
    monkeypatch.setattr(model, "blocks",
                        nn.ModuleList([_SpyBlock(seen) for _ in model.blocks]))
    # txtfusion 与 first 各自把入参投到 features 维，meta 前向里的 cat 才有同一宽度
    monkeypatch.setattr(model, "txtfusion", _ToFeatures(features))
    monkeypatch.setattr(model, "first", _ToFeatures(features))
    for name in ("txtmlp", "pe_embedder"):
        monkeypatch.setattr(model, name, _Identity())
    monkeypatch.setattr(model, "last", _LastOut(model.last.linear.out_features))
    return seen


def test_reference_tokens_get_the_zero_timestep_rows(monkeypatch):
    """b3 契约：参考 token 接在目标图 token 之后，用 t=0 的调制行（tvec 2*bs 行），
    切点 = 文本长 + 目标图 token 数。meta 前向只验形状与参数流。"""
    model = Krea2DiT(small_cfg(), device="meta", dtype=torch.bfloat16)
    seen = _spy_forward(monkeypatch, model)
    x = torch.empty(1, 16, 4, 6, device="meta")
    ref = torch.empty(1, 16, 4, 6, device="meta")
    ctx = torch.empty(1, 3, small_cfg()["txtlayers"] * small_cfg()["txtdim"],
                      device="meta")
    out = model(x, torch.empty(1, device="meta"), ctx, ref_latents=[ref],
                ref_method="index_timestep_zero")
    assert tuple(out.shape) == (1, 16, 4, 6)
    assert seen["tokens"] == 3 + 6 + 6  # 文本 + 目标图 6 token + 参考图 6 token
    assert seen["tvec_rows"] == 2  # 前 bs 行当前 sigma，后 bs 行 t=0
    assert seen["zero_index"] == 3 + 6  # 文本在前，切点跟着后移


def test_no_reference_forward_is_unchanged(monkeypatch):
    """不带参考时参考腿必须完全空转：1 行 tvec、无参考 token、无切点。"""
    model = Krea2DiT(small_cfg(), device="meta", dtype=torch.bfloat16)
    seen = _spy_forward(monkeypatch, model)
    x = torch.empty(1, 16, 4, 6, device="meta")
    ctx = torch.empty(1, 3, small_cfg()["txtlayers"] * small_cfg()["txtdim"],
                      device="meta")
    out = model(x, torch.empty(1, device="meta"), ctx)
    assert tuple(out.shape) == (1, 16, 4, 6)
    assert seen["tokens"] == 3 + 6
    assert seen["tvec_rows"] == 1 and seen["zero_index"] is None


def test_rope_freqs_cache_is_bitwise_and_keyed_by_shape():
    """RoPE 频率表缓存契约（纯 CPU，不需权重文件）：同结构键命中复用 -> 输出逐位同非缓存；
    不同文本长 = 不同键（不串味）。缓存是纯 memoization，freqs 同值 -> 前向逐位不变。"""
    cfg = small_cfg()
    model = Krea2DiT(cfg, device="cpu", dtype=torch.float32)
    # `RMSNorm.scale` / `mod.lin` / `last.modulation.lin` 是 torch.empty 初值（生产装载必整体
    # 覆盖，骨架不为它们付初始化钱）；无权重单测拿到的是未初始化内存——垃圾值随分配器状态
    # 变（实测：独立进程恰为零页、pytest 下可为全 NaN，而 torch.equal 对 NaN 恒 False）。
    # 显式置零 = 恒等调制，确定性不靠运气；freqs 缓存契约（只依赖形状）不受影响。
    for name, p in model.named_parameters():
        if name.endswith(".scale") or name.endswith(".lin"):
            p.data.zero_()
    x = torch.randn(1, 16, 4, 6)
    t = torch.tensor([0.5])
    ctx5 = torch.randn(1, 5, cfg["txtlayers"] * cfg["txtdim"])
    with torch.no_grad():
        out1 = model(x, t, ctx5)          # 首算：缓存 miss
        out2 = model(x, t, ctx5)          # 二算：同键命中
    assert torch.equal(out1, out2), "缓存命中必须逐位同非缓存路径"
    assert len(model._freqs_cache) == 1, "同键只一条缓存"
    ctx7 = torch.randn(1, 7, cfg["txtlayers"] * cfg["txtdim"])
    with torch.no_grad():
        out3 = model(x, t, ctx7)          # 文本长 5->7：新键
    assert len(model._freqs_cache) == 2, "不同文本长是新键，不复用旧 freqs"
    assert out3.shape == out1.shape
    # 参考网格变化也进键（同 token 数不同 h/w 不串味）
    model._freqs_cache.clear()
    x2 = torch.randn(1, 16, 6, 4)        # h=3,w=2（与上面 h=2,w=3 同 token 数 6，不同网格）
    with torch.no_grad():
        model(x2, t, ctx5)
        model(x, t, ctx5)
    assert len(model._freqs_cache) == 2, "图像网格 (h,w) 不同 = 不同键"


def test_fp8_quantized_tensor_keeps_scale_and_orig_dtype():
    """b4 契约：fp8 权重留在量化域，`.weight_scale` 挂在量化参数里，dequant 目标 dtype 是 bf16。"""
    q = torch.zeros(8, 8, dtype=torch.float8_e4m3fn)
    t = qt_fp8_from(q, torch.tensor([2.0]), torch.bfloat16)
    assert t._qdata.dtype == torch.float8_e4m3fn and tuple(t._qdata.shape) == (8, 8)
    assert t.dtype == torch.bfloat16  # 量化张量按 orig_dtype 报 dtype，权重不展开
    assert t._layout_cls == "TensorCoreFP8Layout"
    params = t._params
    assert float(params.scale) == 2.0 and params.orig_dtype == torch.bfloat16
    assert tuple(params.orig_shape) == (8, 8)



# ---------------- ComfyUI repack 形态与 nvfp4 直挂（装载层侧） ----------------
KREA2_PACKED = registry.MODEL_ROOT / "diffusion_models" / "Krea2" / \
    "redcraft2KREA2RedMix_2Krea2Edition.safetensors"                  # 模型根派生
KREA2_NVFP4 = registry.MODEL_ROOT / "diffusion_models" / "Krea2" / \
    "NVFP4" / "krea2_turbo_nvfp4.safetensors"                         # 模型根派生


def test_krea2_header_shapes_prefix_normalized():
    """repack 的整副前缀在装载层也剥掉：骨架键名与裸键文件逐键等（装载层不认前缀）。"""
    from neolab.parts.krea2.dit import krea2_header_prefix, krea2_header_shapes

    if not KREA2_PACKED.exists():
        pytest.skip(f"权重文件不在本机：{KREA2_PACKED}")
    assert krea2_header_prefix(KREA2_PACKED) == "model.diffusion_model."
    assert krea2_header_shapes(KREA2_PACKED) == header_shapes()


def test_krea2_nvfp4_shapes_are_logical_and_cfg_matches():
    """nvfp4 的打包形状（`[rows, cols/2]` U8）还原成逻辑形状：cfg 反解与裸键文件逐字相同。"""
    from neolab.parts.krea2.dit import krea2_header_shapes

    if not KREA2_NVFP4.exists():
        pytest.skip(f"权重文件不在本机：{KREA2_NVFP4}")
    shapes = krea2_header_shapes(KREA2_NVFP4)
    assert shapes["blocks.0.attn.wq.weight"] == (6144, 6144)
    assert shapes["blocks.0.mlp.gate.weight"] == (16384, 6144)
    assert krea2_cfg(shapes) == krea2_cfg(header_shapes())


def test_nvfp4_quantized_tensor_shape_and_scales():
    """直挂契约：`QuantizedTensor.shape` 是逻辑形状，全局 scale 与 block scale 都在量化参数里。"""
    from neolab.quant.mount import qt_nvfp4_from

    q = torch.full((8, 4), 0x22, dtype=torch.uint8)          # E2M1 码：0x2 = 1.0，两两打包
    t = qt_nvfp4_from(q, torch.ones(8, 2).to(torch.float8_e4m3fn), torch.tensor(2.0),
                      torch.bfloat16)
    assert tuple(t.shape) == (8, 8)
    assert t._layout_cls == "TensorCoreNVFP4Layout"
    assert t.dtype == torch.bfloat16
    assert float(t._params.scale) == 2.0
    assert tuple(t._params.block_scale.shape) == (8, 2)


@pytest.mark.heavy
@pytest.mark.skipif(not torch.cuda.is_available(), reason="nvfp4 直挂需要 GPU")
def test_nvfp4_direct_mount_matches_dequantized_reference():
    """真机 nvfp4 直挂：430 键严格装满 + fp4 核输出对账同权重反量化参考。"""
    import torch.nn.functional as F

    from neolab.parts.krea2.dit import load_krea2_dit
    from neolab.quant.dequant import iter_entries
    from neolab.quant.mount import nvfp4_supported

    if not KREA2_NVFP4.exists():
        pytest.skip(f"权重文件不在本机：{KREA2_NVFP4}")
    if not nvfp4_supported():
        pytest.skip("nvfp4 核需要 Blackwell（sm_100+）")
    model, cfg, stats = load_krea2_dit(KREA2_NVFP4, device="cuda", dtype=torch.bfloat16,
                                       keep_nvfp4=True)
    try:
        assert stats["missing"] == [] and stats["unexpected"] == []
        assert stats["filled"] == stats["template_keys"] == 430
        assert stats["nvfp4"] > 100                          # 矩阵乘层走 fp4 直挂
        assert stats["prefix"] == ""
        qt = model.blocks[0].attn.wq.__dict__["weight"]
        assert tuple(qt.shape) == (6144, 6144)
        x = torch.randn(4, qt.shape[1], device="cuda", dtype=torch.bfloat16)
        ref = {e[1]: e[2] for e in iter_entries(KREA2_NVFP4, torch.bfloat16)}
        out = F.linear(x, qt)
        out_ref = F.linear(x, ref["blocks.0.attn.wq.weight"].to("cuda"))
        assert torch.isfinite(out).all()
        rel = (out.float() - out_ref.float()).abs().max().item() / \
            out_ref.float().abs().max().item()
        assert rel < 0.01, f"fp4 直挂偏离反量化参考 {rel}"
    finally:
        del model
        torch.cuda.empty_cache()

