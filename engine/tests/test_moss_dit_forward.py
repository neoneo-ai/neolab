"""MOSS DiT 前向的数值对账（M10 第二刀·第二层）：与参照公式的**独立转写**逐段比。

参照 = `reports/spike/upstream/ldm_moss_image_model.py`（本机只读源件：不 import、不入库）。
本测试**不依赖那份文件存在** —— 公式按参照行号在下面 `_ref_*` 里独立转写一遍，走裸张量路径
（`state_dict()` + 矩阵乘），与引擎的模块路径两两对账：两条线任何一边改动破口都会露。
逐位口径写清楚：fp32 紧容差（同一 SDPA kernel、同一运算顺序）；bf16 记容差并写出来源。

参照行号对照：`situ` `:15-17`、flux 时间嵌入 `:11`、调制 `:20-53`、split-half RoPE `:56-59`、
注意力 `:62-82`、主干层 `:140-155`、文本塔 `:100-121`、四轴坐标 `:174-196`、主路 `:220-274`。
"""
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "spike"))

try:
    import m10_probe_families as probe  # noqa: E402  模型库根的单一来源
except ModuleNotFoundError:
    # spike 目录不入库（.gitignore `engine/scripts/spike/`）—— 探针件不在本机 = 判不了。
    pytest.skip("scripts/spike 探针件不在本机", allow_module_level=True)

from neolab.errors import EngineError  # noqa: E402
from neolab.parts.krea2 import dit as krea2_dit  # noqa: E402
from neolab.parts.moss import dit  # noqa: E402

EPS = 1e-6
MOSS_DIR = probe.ROOT / "diffusion_models" / "MOSS"


def _need(path, label):
    if not path.is_file():
        pytest.skip(f"{label} 不在本机：{path}")
    return path


def _arch(dim=64, heads=2, ffn=128, layers=2, fused=True, text_blocks=2, text_dim=32):
    head_dim = dim // heads
    return {"dim": dim, "ffn_dim": ffn, "heads": heads, "head_dim": head_dim,
            "layers": layers, "fused_qkv": fused, "qkv_width": 3 * dim, "up_gate_width": 2 * ffn,
            "text_dim": text_dim, "text_blocks": text_blocks, "time_in": 256,
            "latent_in": 128, "unpatch_out": 128, "latent_channels": 32, "patch": 2,
            "mod_tokens": 6, "head_mod_tokens": 2, "eps": EPS}


def _model(arch, dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    return dit.MossDiT(arch, dtype=dtype).eval()


# ---- 参照转写：裸张量路径（不碰引擎的模块 forward）----

def _lin(x, w, b=None):
    out = x.to(w.dtype) @ w.t()
    return out + b if b is not None else out


def _rms(x, weight, eps=EPS):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def _ref_situ(hidden, gate):            # 参照 :15-17
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def _ref_time_emb(t, dim):              # 参照 :11（flux layers 口径：t*1000、[cos | sin]）
    tf = 1000.0 * t.float()
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    args = tf[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _ref_rope(pos, dim, theta):         # 参照 :192 的 flux rope（频率 arange(0, dim, 2) / dim）
    scale = torch.arange(0, dim, 2, dtype=torch.float64) / dim
    omega = 1.0 / (theta ** scale)
    out = torch.einsum("...n,d->...nd", pos.to(torch.float32), omega)
    stacked = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    return stacked.reshape(*stacked.shape[:-1], 2, 2).to(torch.float32)


def _ref_ids(h, w, text_len, device="cpu"):     # 参照 :174-184（T2I 主路，无参图）
    ids = torch.zeros(1, h * w + text_len, 4, device=device, dtype=torch.float32)
    ids[0, :h * w, 1] = text_len
    ids[0, :h * w, 2] = (torch.arange(h, dtype=torch.float32) - (h - 1) / 2).repeat_interleave(w)
    ids[0, :h * w, 3] = (torch.arange(w, dtype=torch.float32) - (w - 1) / 2).repeat(h)
    ids[0, h * w:, 1] = torch.arange(text_len, dtype=torch.float32)
    return ids


def _ref_pe(ids, axes, device="cpu"):           # 参照 :192-196
    pe = torch.cat([_ref_rope(ids[..., i], d, 10000.0) for i, d in enumerate(axes)], dim=-3)
    return pe.unsqueeze(1).transpose(1, 2).contiguous().to(device)


def _ref_rope_rot(q, k, pe):            # 参照 :56-59 的等价代数形：跨半对 (j, j+half)，旋转 -theta
    def one(x):
        half = x.shape[-1] // 2
        a, b = x[..., :half].float(), x[..., half:].float()
        cos, sin = pe[..., 0, 0].float(), pe[..., 1, 0].float()      # pe 的 2x2 = [[c,-s],[s,c]]
        assert torch.allclose(pe[..., 0, 1].float(), -sin, atol=1e-6)
        assert torch.allclose(pe[..., 1, 1].float(), cos, atol=1e-6)
        return torch.cat([cos * a - sin * b, sin * a + cos * b], dim=-1).to(x.dtype)
    return one(q), one(k)


def _ref_attn(q, k, v, qw, kw, pe, heads):      # 参照 :62-82（norm 在前、RoPE 在后、无 mask）
    b, n, _ = q.shape
    q = q.view(b, n, heads, -1)
    k = k.view(b, n, heads, -1)
    q, k = _ref_rope_rot(_rms(q, qw), _rms(k, kw), pe)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.view(b, n, heads, -1).transpose(1, 2)
    out = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())
    return out.transpose(1, 2).reshape(b, n, heads * q.shape[-1])


def _ref_forward(model, x, timestep, context):
    """整条主路的独立转写（参照 :220-274）：只用 `state_dict()` 的张量 + 裸算子。"""
    sd = model.state_dict()
    arch = model.arch
    heads = int(arch["heads"])
    h, w = int(x.shape[-2]), int(x.shape[-1])
    hw, text_len = h * w, int(context.shape[1])
    axes = [int(arch["head_dim"]) // 4] * 4
    pe = _ref_pe(_ref_ids(h, w, text_len, device=x.device), axes, device=x.device)
    vec = _lin(_ref_time_emb(timestep, int(arch["time_in"])).to(x.dtype),
               sd["time_embedding.0.weight"], sd["time_embedding.0.bias"])
    vec = _lin(F.silu(vec), sd["time_embedding.2.weight"], sd["time_embedding.2.bias"])
    mod = _lin(vec, sd["shared_block_modulation.weight"], sd["shared_block_modulation.bias"])
    mod = mod.unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
    head = _lin(vec, sd["video_head_modulation.weight"], sd["video_head_modulation.bias"])
    head_shift, head_scale = head.unflatten(-1, (2, -1)).unsqueeze(2).unbind(1)

    txt = _lin(context, sd["text_embedder.proj.weight"], sd["text_embedder.proj.bias"])
    for i in range(int(arch["text_blocks"])):
        p = f"text_embedder.blocks.{i}."
        q, k, v = _lin(_rms(txt, sd[p + "norm1.weight"]), sd[p + "qkv.weight"],
                       sd[p + "qkv.bias"]).chunk(3, dim=-1)
        attn = _ref_attn(q, k, v, sd[p + "q_norm.weight"], sd[p + "k_norm.weight"],
                         pe[:, hw:hw + text_len], heads)
        txt = txt + _lin(attn, sd[p + "proj.weight"], sd[p + "proj.bias"])
        y = _rms(txt, sd[p + "norm2.weight"])
        up = _lin(y, sd[p + "ffn_up.weight"], sd[p + "ffn_up.bias"])
        gate = _lin(y, sd[p + "ffn_gate.weight"], sd[p + "ffn_gate.bias"])
        txt = txt + _lin(_ref_situ(up, gate), sd[p + "ffn_down.weight"], sd[p + "ffn_down.bias"])

    img = _lin(x.flatten(2).transpose(1, 2), sd["video_embedder.weight"], sd["video_embedder.bias"])
    x = torch.cat([img, txt], dim=1)
    for i in range(int(arch["layers"])):
        p = f"layers.{i}."
        y = _rms(x, sd[p + "norm1.weight"]) * (1 + mod[1]) + mod[0]
        if arch["fused_qkv"]:
            q, k, v = _lin(y, sd[p + "proj.qkv.weight"]).chunk(3, dim=-1)
        else:
            q = _lin(y, sd[p + "proj.q.weight"])
            k = _lin(y, sd[p + "proj.k.weight"])
            v = _lin(y, sd[p + "proj.v.weight"])
        attn = _ref_attn(q, k, v, sd[p + "q_norm.weight"], sd[p + "k_norm.weight"], pe, heads)
        x = x + _lin(attn, sd[p + "proj.o.weight"]) * mod[2]
        y = _rms(x, sd[p + "norm2.weight"]) * (1 + mod[4]) + mod[3]
        up, gate = _lin(y, sd[p + "proj.ffn_up_gate.weight"]).chunk(2, dim=-1)
        x = x + _lin(_ref_situ(up, gate), sd[p + "proj.ffn_down.weight"]) * mod[5]
    head_in = _rms(x[:, :hw], sd["final_norm_video.weight"]) * (1 + head_scale) + head_shift
    out = _lin(head_in, sd["final_linear_video.weight"])
    return out.transpose(1, 2).reshape(int(x.shape[0]), int(arch["latent_in"]), h, w)



# ---- 逐段对账 ----

def test_situ_is_the_soft_capped_gated_formula():
    h = torch.linspace(-30, 60, 91, dtype=torch.float64).reshape(-1, 1)
    g = torch.linspace(-60, 30, 91, dtype=torch.float64).reshape(-1, 1)
    got = dit.situ(h, g)
    ref = (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (25.0 * torch.tanh(h / 25.0))
    assert torch.equal(got, ref)
    assert torch.equal(dit.situ(torch.zeros(1, 1), torch.zeros(1, 1)), torch.zeros(1, 1))
    assert got.abs().max().item() < 100.0        # 软封顶：两半各自被 tanh 夹在 4 与 25


def test_timestep_embedding_matches_flux_and_krea2_convention():
    t = torch.tensor([0.0, 0.5, 1.0])
    got = dit.timestep_embedding(t, 256)
    assert got.shape == (3, 256)
    assert torch.equal(got, krea2_dit.timestep_embedding(t, 256))      # 家族之间同一条口径
    assert torch.allclose(got[0, :128], torch.ones(128), atol=1e-6)    # t=0 -> cos 半段全 1
    assert torch.allclose(got[0, 128:], torch.zeros(128), atol=1e-6)   #          sin 半段全 0
    assert torch.allclose(dit.timestep_embedding(torch.tensor([0.25]), 256),
                          dit.timestep_embedding(torch.tensor([0.25]), 256, time_factor=1000.0),
                          atol=1e-6)


def test_rope_ids_coordinate_facts():
    ids = dit.rope_ids(2, 3, 4, f_offset=0.0, ref_shapes=((1, 2),))
    assert ids.shape == (1, 2 * 3 + 4 + 2, 4)
    img = ids[0, :6]
    assert torch.equal(img[:, 1], torch.full((6,), 4.0))                            # 整幅共用 f = text_len
    assert torch.equal(img[:, 2], torch.tensor([-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]))  # h 居中 -> repeat_interleave(w)
    assert torch.equal(img[:, 3], torch.tensor([-1.0, 0.0, 1.0, -1.0, 0.0, 1.0]))   # w 居中 -> repeat(h)
    assert torch.equal(img[:, 0], torch.zeros(6))                                   # 生成段 r = 0
    txt = ids[0, 6:10]
    assert torch.equal(txt[:, 1], torch.arange(4, dtype=torch.float32))             # 文本 f = 0..text_len-1
    assert torch.equal(txt[:, 2:], torch.zeros(4, 2))
    ref = ids[0, 10:]
    assert torch.equal(ref[:, 0], torch.ones(2))                                    # 参图 i=0 -> r = 1
    assert torch.equal(ref[:, 1], torch.zeros(2))                                   # 参图停在 f = 0
    assert torch.equal(ref[:, 2], torch.zeros(2))
    assert torch.equal(ref[:, 3], torch.tensor([-0.5, 0.5]))                        # 参图列居中


def test_rope_pe_axis_widths_and_identity_at_origin():
    axes = [32] * 4
    pe = dit.rope_pe(dit.rope_ids(1, 1, 2), axes)
    assert pe.shape == (1, 3, 1, sum(a // 2 for a in axes), 2, 2)
    assert sum(a // 2 for a in axes) == 128 // 2                  # 四轴合起来凑满 head_dim/2
    pe0 = dit.rope_pe(torch.zeros(1, 1, 4), axes)
    assert torch.allclose(pe0[..., 0, 0], torch.ones(1, 1, 1, 64), atol=1e-6)
    assert torch.allclose(pe0[..., 0, 1], torch.zeros(1, 1, 1, 64), atol=1e-6)
    # 轴缩放写进 theta = 10000 * s^(-d/(d-2))：s = 0 把该轴压平（cos = 1、sin = 0）
    pe_flat = dit.rope_pe(torch.ones(1, 1, 4) * 200.0, axes, scales=(1.0, 1.0, 2.0, 1.0))
    pe_base = dit.rope_pe(torch.ones(1, 1, 4) * 200.0, axes)
    axis_w = axes[2] // 2

    def block(pe, axis):                       # 轴 i 占配对维的 [i*axis_w, (i+1)*axis_w)
        return pe[..., axis * axis_w:(axis + 1) * axis_w, :, :]

    assert not torch.allclose(block(pe_flat, 2), block(pe_base, 2), atol=1e-4)   # 缩放轴 theta 变了
    for axis in (0, 1, 3):
        assert torch.equal(block(pe_flat, axis), block(pe_base, axis))           # 其余轴逐位不动


def test_rope_split_half_pairs_across_halves_and_preserves_norm():
    head_dim = 128
    ids = dit.rope_ids(2, 2, 3)                                   # n = 4 图像 + 3 文本
    pe = dit.rope_pe(ids, [32] * 4)
    x = torch.randn(1, ids.shape[1], 2, head_dim, dtype=torch.float32)
    got = dit.rope_split_half(x, pe)
    assert got.shape == x.shape
    half = head_dim // 2
    cos, sin = pe[..., 0, 0], pe[..., 1, 0]
    expect = torch.cat([cos * x[..., :half] - sin * x[..., half:],
                        sin * x[..., :half] + cos * x[..., half:]], dim=-1)
    assert torch.allclose(got, expect, atol=1e-6, rtol=1e-5)       # 跨半对 (j, j+half)、旋转 -theta

    def adjacent_pair(x_):        # 相邻对 (2j, 2j+1) 的另一种口径：必须与跨半对不等
        a, b = x_[..., 0::2].float(), x_[..., 1::2].float()
        rot = torch.cat([cos * a - sin * b, sin * a + cos * b], dim=-1)
        return rot.reshape(x_.shape).to(x_.dtype)
    assert not torch.allclose(got, adjacent_pair(x), atol=1e-3)
    assert torch.allclose(got.norm(dim=-1), x.norm(dim=-1), atol=1e-4, rtol=1e-4)   # 旋转保范
    origin = dit.rope_split_half(x, dit.rope_pe(torch.zeros(1, ids.shape[1], 4), [32] * 4))
    assert torch.equal(origin, x)                                    # 原点恒等



def test_forward_matches_reference_transcription_fused_qkv():
    model = _model(_arch())
    x = torch.randn(1, 128, 2, 2)
    t = torch.tensor([0.7])
    ctx = torch.randn(1, 5, 32)
    got, ref = model(x, t, ctx), _ref_forward(model, x, t, ctx)
    assert got.shape == (1, 128, 2, 2)
    diff = (got - ref).abs().max().item()
    assert diff < 2e-5, f"fp32 前向与参照转写最大差 {diff}"


def test_forward_matches_reference_transcription_split_qkv():
    """拆开档（`proj.q/k/v` 三件）走的是参照 `:146` 那一条分支，段序同为 q|k|v。"""
    model = _model(_arch(fused=False))
    assert model.layers[0].fused_qkv is False
    x, t, ctx = torch.randn(1, 128, 2, 2), torch.tensor([0.3]), torch.randn(1, 5, 32)
    got, ref = model(x, t, ctx), _ref_forward(model, x, t, ctx)
    assert (got - ref).abs().max().item() < 2e-5


@pytest.mark.heavy
def test_forward_bf16_within_documented_tolerance():
    """bf16 档记容差：RMSNorm 与 RoPE 内部走 fp32、残差累加走 bf16，
    尾数 8 位 x 42 层累加 -> 与 fp32 参照转写的差记 2e-2 档（写下来，不藏着）。"""
    arch = _arch()
    m32 = _model(arch)
    m16 = dit.MossDiT(arch, dtype=torch.bfloat16).eval()
    m16.load_state_dict({k: v.to(torch.bfloat16) for k, v in m32.state_dict().items()})
    x = torch.randn(1, 128, 2, 2, dtype=torch.bfloat16)
    t = torch.tensor([0.7], dtype=torch.bfloat16)
    ctx = torch.randn(1, 5, 32, dtype=torch.bfloat16)
    out = m16(x, t, ctx)
    ref = _ref_forward(m32, x.float(), t.float(), ctx.float())
    assert out.shape == (1, 128, 2, 2) and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    assert torch.allclose(out.float(), ref, atol=2e-2, rtol=2e-2)


def test_zero_modulation_gates_mean_residual_passthrough():
    """六段门控 = `x + y * gate`（参照 :45-53 的 addcmul 语义）：mod 全零 -> 主干层逐位透传。"""
    model = _model(_arch())
    for lin in (model.shared_block_modulation, model.video_head_modulation):
        lin.weight.data.zero_()
        lin.bias.data.zero_()
    captured = {}
    model.final_norm_video.register_forward_hook(lambda m, i, o: captured.update(head_in=i[0].clone()))
    model.text_embedder.register_forward_hook(lambda m, i, o: captured.update(txt=o.clone()))
    model.layers[0].register_forward_hook(lambda m, i, o: captured.update(b0=i[0].clone()))
    x, t, ctx = torch.randn(1, 128, 2, 2), torch.tensor([0.7]), torch.randn(1, 5, 32)
    out = model(x, t, ctx)
    sd = model.state_dict()
    tokens0 = _lin(x.flatten(2).transpose(1, 2), sd["video_embedder.weight"], sd["video_embedder.bias"])
    head_in = captured["head_in"]
    assert head_in.shape == (1, 4, 64)                       # 出口只吃图像段（参照 :273）
    assert torch.equal(head_in, tokens0)                     # 穿过层逐位不变 = 门控为 0
    assert torch.equal(captured["b0"][:, 4:], captured["txt"])   # 联合序列里文本段在图像段之后
    expect = _lin(_rms(head_in, sd["final_norm_video.weight"]), sd["final_linear_video.weight"])
    assert (out - expect.transpose(1, 2).reshape(1, 128, 2, 2)).abs().max().item() < 1e-6


def test_six_modulation_slots_all_take_effect_and_do_not_collide():
    """六段槽位逐段推离零：每一段都改输出，且六段互不重合（`unflatten(-1, (6, -1))` 的段界）。"""
    arch = _arch()
    x, t, ctx = torch.randn(1, 128, 2, 2), torch.tensor([0.7]), torch.randn(1, 5, 32)
    outs = [_model(arch)(x, t, ctx)]
    for slot in range(6):
        model = _model(arch)
        with torch.no_grad():
            model.shared_block_modulation.weight[slot * 64:(slot + 1) * 64].fill_(0.25)
        outs.append(model(x, t, ctx))
    for i in range(1, 7):
        assert not torch.allclose(outs[0], outs[i], atol=1e-4), f"第 {i} 段推离零后输出没变"
    for i in range(1, 7):
        for j in range(i + 1, 7):
            assert not torch.allclose(outs[i], outs[j], atol=1e-4), f"槽位 {i}/{j} 落进同一段"


def test_head_modulation_segments_are_shift_then_scale():
    """出口 2 段（参照 :238 与 :273）：段 0 = shift（norm 之后加）、段 1 = scale（`1 + scale` 乘子）。"""
    model = _model(_arch())
    model.shared_block_modulation.weight.data.zero_()
    model.shared_block_modulation.bias.data.zero_()
    x, t, ctx = torch.randn(1, 128, 2, 2), torch.tensor([0.7]), torch.randn(1, 5, 32)
    captured = {}
    model.final_norm_video.register_forward_hook(lambda m, i, o: captured.update(head_in=i[0].clone()))
    model(x, t, ctx)
    sd = model.state_dict()
    normed = _rms(captured["head_in"][:, :4], sd["final_norm_video.weight"])
    cases = ((0, lambda n: _lin(n + 0.5, sd["final_linear_video.weight"])),
             (1, lambda n: _lin(n * 1.5, sd["final_linear_video.weight"])))
    for seg, expect_fn in cases:
        with torch.no_grad():
            model.video_head_modulation.weight.zero_()
            model.video_head_modulation.bias.zero_()
            model.video_head_modulation.bias[seg * 64:(seg + 1) * 64].fill_(0.5)   # 常数档走 bias
        got = model(x, t, ctx)
        expect = expect_fn(normed).transpose(1, 2).reshape(1, 128, 2, 2)
        assert (got - expect).abs().max().item() < 1e-6, f"出口段 {seg} 不是 {('shift', 'scale')[seg]}"



def test_joint_sequence_is_image_first_text_second():
    """联合序列格（参照 :253）：`cat([图像段, 文本段])`，层共享同一条 pe，出口只取图像段。"""
    model = _model(_arch())
    captured = {}
    model.final_norm_video.register_forward_hook(lambda m, i, o: captured.update(head_in=i[0].clone()))
    model.text_embedder.register_forward_hook(lambda m, i, o: captured.update(txt=o.clone()))
    model.layers[0].register_forward_hook(lambda m, i, o: captured.update(b0=i[0].clone(),
                                                                          pe=i[2].clone()))
    x, t, ctx = torch.randn(1, 128, 2, 2), torch.tensor([0.7]), torch.randn(1, 5, 32)
    model(x, t, ctx)
    assert captured["b0"].shape == (1, 4 + 5, 64)
    assert captured["head_in"].shape == (1, 4, 64)              # 出口只取图像段
    assert torch.equal(captured["b0"][:, 4:], captured["txt"])   # 文本段落进图像段之后
    assert captured["pe"].shape[1] == 9                          # pe 覆盖整条联合序列


def test_forward_real_width_shape_determinism_and_sensitivity():
    """本机真宽度档（3072 / 8192 / 24 头 / 头宽 128）：形状、逐位可复现、对潜变量与文本都敏感。"""
    arch = _arch(dim=3072, heads=24, ffn=8192, layers=2, text_dim=4096)
    model = _model(arch, dtype=torch.bfloat16)
    x = torch.randn(1, 128, 2, 2, dtype=torch.bfloat16)
    ctx = torch.randn(1, 6, 4096, dtype=torch.bfloat16)
    t = torch.tensor([1.0], dtype=torch.bfloat16)
    out = model(x, t, ctx)
    assert out.shape == (1, 128, 2, 2)
    assert torch.isfinite(out).all()
    assert torch.equal(out, model(x, t, ctx))                       # CPU 档逐位可复现
    assert not torch.equal(out, model(x, t, ctx + 0.01)), "换 prompt 输出不变"
    assert not torch.equal(out, model(x + 0.01, t, ctx)), "换潜变量输出不变"


def test_forward_rejects_unimplemented_faces():
    """参图 / 注意力偏置 / rope_options / 钩子面：显式 `component_not_ready`，不静默吞。"""
    model = _model(_arch())
    x, t, ctx = torch.randn(1, 128, 2, 2), torch.tensor([0.7]), torch.randn(1, 5, 32)
    for kwargs in ({"ref_latents": [torch.randn(1, 128, 1, 2)]},
                   {"ref_kv": torch.randn(1, 2, 2, 1, 2, 64)},
                   {"context_attention_bias": torch.randn(1, 1, 5)}):
        with pytest.raises(EngineError) as ei:
            model(x, t, ctx, **kwargs)
        assert ei.value.code == "component_not_ready"
        assert kwargs.keys() <= set(ei.value.details["unsupported"])
    for options in ({"rope_options": {"scale_x": 1.5}}, {"patches_replace": {"dit": {}}}):
        with pytest.raises(EngineError) as ei:
            model(x, t, ctx, transformer_options=options)
        assert ei.value.code == "component_not_ready"
        assert ei.value.details["blocked"] == list(options.keys())


def test_patchify_unpatchify_grid_and_channel_order():
    x = torch.arange(1 * 2 * 4 * 6, dtype=torch.float32).reshape(1, 2, 4, 6)
    p = dit.patchify(x, 2)
    assert p.shape == (1, 8, 2, 3)
    # 通道序 = c*patch^2 + ph*patch + pw（ComfyUI model_base 的 `b c (h ph) (w pw) -> b (c ph pw) h w`）
    for c in range(2):
        for ph in range(2):
            for pw in range(2):
                assert torch.equal(p[0, c * 4 + ph * 2 + pw], x[0, c, ph:4:2, pw:6:2])
    assert torch.equal(dit.unpatchify(p, 2), x)


@pytest.mark.gpu
@pytest.mark.disk
def test_forward_int8_parity_on_gpu():
    """量化域前向（GPU 刀）：真 int8 件直挂前向 vs 同件 bf16 反量化前向 —— 判"方向不落偏"。

    本机实测（`pornmasterMoss_v1`，`tmp/_quant_parity_probe.py`，ctx=16/64/256、hw=4/8/16、多 seed）：
    cosine = 0.963–0.998、输出 absmax 同量级（4.0–5.1）、rel-max = 0.09–0.33。
    rel-max 不进判据：输出大量近零元，逐元相对值被放大器吃掉（42 层残差流 + 随机条件），
    它只作为记账数字打印。采样链 + 融合核的 parity 是另一条 blocker
    （`moss_forward_sampling_chain_parity`；上游模型类本身的逐位同见
    `tests/test_moss_ref_runner_parity.py`）。
    """
    path = str(_need(MOSS_DIR / "pornmasterMoss_v1.safetensors", "MOSS int8 真件"))
    q_model, _q, q_stats = dit.load_moss_dit(path, device="cuda", dtype=torch.bfloat16, quant="int8")
    b_model, _b, b_stats = dit.load_moss_dit(path, device="cuda", dtype=torch.bfloat16, quant="bf16")
    assert q_stats["quantized"] == 168
    assert b_stats["quantized"] == 0 and b_stats["plain"] == 378
    torch.manual_seed(0)
    x = torch.randn(1, 128, 8, 8, device="cuda", dtype=torch.bfloat16)
    ctx = torch.randn(1, 64, 4096, device="cuda", dtype=torch.bfloat16)
    t = torch.tensor([1.0], device="cuda", dtype=torch.bfloat16)
    out_q, out_b = q_model(x, t, ctx), b_model(x, t, ctx)
    assert out_q.shape == out_b.shape == (1, 128, 8, 8)
    assert torch.isfinite(out_q).all() and torch.isfinite(out_b).all()
    cos = F.cosine_similarity(out_q.flatten().float(), out_b.flatten().float(), dim=0).item()
    rel = ((out_q - out_b).abs() / (out_b.abs().max() + 1e-6)).max().item()
    assert cos >= 0.95, f"int8 直挂与 bf16 反量化前向 cosine {cos:.6f} < 0.95"
    print(f"moss int8 直挂 vs bf16 反量化 GPU 前向：cos={cos:.6f} rel={rel:.6f}")


__all__ = ["_arch", "_model", "_ref_forward"]

