"""VDN-H3 数学件对账（插件 tests/test_vdn_math.py 移植，R1.3 / 决策 D7）。

对 vendor 子集（vdn_h3/branch.py + vdn_h3/window.py，逐字节）跑朴素参考实现：
窗口 softmax oracle（grouped vs 逐帧 SDPA）、delta-rule 扫描 vs 逐步递推、
闭式分解、transient/retained 缓冲对账、gather vs 朴素桥接、扫描库复用不变量。

不移植（计划 N2 / r0-survey §1.3）：compiled-parity（fast_kernels 的 torch.compile
路径，neolab 永不启用）、adapter fold（插件 convert_adapter 是 ComfyUI 融合格式转换，
neolab 的 diffusers 原生映射对账在 test_h3_vdn_stage.py）。
"""
import math

import pytest

from neolab.parts.h3.vdn_vendor import ensure_vendor_on_path

ensure_vendor_on_path()

import torch  # noqa: E402
from vdn_h3 import branch as B  # noqa: E402
from vdn_h3.window import (full_coverage, window_bounds,  # noqa: E402
                           window_softmax_grouped, _kv_scratch)


def window_softmax_reference(query, key, value, video_start, video_end, num_frames,
                             tokens_per_frame, bounds, scale, anchor_frames):
    """每帧一次 SDPA + dense globals——官方正确性 oracle（插件测试原样移植）。"""
    H = query.shape[1]
    out = torch.empty_like(query)
    idx = torch.cat([torch.arange(video_start), torch.arange(video_end, query.shape[0])])

    def sdpa(q, k, v):
        a = torch.nn.functional.scaled_dot_product_attention(
            q.permute(1, 0, 2).unsqueeze(0), k.permute(1, 0, 2).unsqueeze(0),
            v.permute(1, 0, 2).unsqueeze(0), scale=scale)
        return a.squeeze(0).permute(1, 0, 2)

    out[idx] = sdpa(query[idx], key, value)
    for f in range(num_frames):
        lo = max(bounds[f][0], 0)
        hi = min(bounds[f][1], num_frames - 1)
        if anchor_frames in ("rows", "both") and f in (0, num_frames - 1):
            lo, hi = 0, num_frames - 1
        extra = [x for x in ((0, num_frames - 1)
                             if anchor_frames in ("columns", "both") else ())
                 if not lo <= x <= hi]
        a = video_start + f * tokens_per_frame
        b = a + tokens_per_frame
        rows = [idx] + [torch.arange(video_start + fr * tokens_per_frame,
                                     video_start + (fr + 1) * tokens_per_frame)
                        for fr in range(lo, hi + 1)] \
            + [torch.arange(video_start + fr * tokens_per_frame,
                            video_start + (fr + 1) * tokens_per_frame) for fr in extra]
        k_rows = torch.cat([key[r] for r in rows])
        v_rows = torch.cat([value[r] for r in rows])
        out[a:b] = sdpa(query[a:b], k_rows, v_rows)
    return out


def test_window_softmax():
    torch.manual_seed(0)
    F_, S, H, D = 23, 7, 3, 16
    video_rows = F_ * S
    text_rows = 11
    audio_rows = 5
    total = text_rows + video_rows + audio_rows
    video_start, video_end = text_rows, text_rows + video_rows
    q = torch.randn(total, H, D)
    k = torch.randn(total, H, D)
    v = torch.randn(total, H, D)
    scale = D ** -0.5

    for chunk, radius, anchors in ((0, 3, "none"), (5, 1, "both"), (5, 1, "none"),
                                   (5, 1, "rows"), (5, 1, "columns"), (4, 2, "both")):
        bounds = window_bounds(F_, radius, chunk)
        got = window_softmax_grouped(q, k, v, video_start, video_end, F_, S, bounds,
                                     scale, anchor_frames=anchors)
        want = window_softmax_reference(q, k, v, video_start, video_end, F_, S,
                                        bounds, scale, anchors)
        err = (got - want).abs().max().item()
        assert err < 2e-3, f"chunk={chunk} r={radius} anchors={anchors}: {err}"

    bounds = window_bounds(6, 1, 5)
    assert full_coverage(bounds, 6), "F<=2*chunk+… 必须全cover"
    bounds = window_bounds(23, 1, 5)
    assert not full_coverage(bounds, 23)


def test_delta_scan():
    torch.manual_seed(1)
    F_, H, D = 17, 4, 32
    alpha = torch.rand(F_, H, D) * 0.5 + 0.5
    a_raw = torch.randn(F_, H, D, D) * 0.05
    a_raw = 0.5 * (a_raw + a_raw.transpose(-1, -2))
    b_raw = torch.randn(F_, H, D, D) * 0.3
    text = torch.randn(H, D, D) * 0.2

    S = 48
    for name, backend in (("vdn_solve", B.VdnDelta(None)),
                          ("sana_scaled", B.SanaDelta(S)),
                          ("vdn_scaled", B.VdnScaledDelta(S))):
        with torch.no_grad():
            trans, inj = backend.factor_apply(alpha, a_raw, b_raw)
            fwd_ref, rev_ref = [], [None] * F_
            st = text.clone()
            for f in range(F_):
                st = st @ trans[f] + inj[f]
                fwd_ref.append(st.clone())
            st = text.clone()
            for f in range(F_ - 1, -1, -1):
                st = st @ trans[f] + inj[f]
                rev_ref[f] = st.clone()
            fwd_ref = torch.stack(fwd_ref)
            rev_ref = torch.stack(rev_ref)
            fwd, rev = B.run_scans(backend, alpha, a_raw, b_raw, text_state=text)
            assert (fwd - fwd_ref).abs().max() < 1e-4, name
            assert (rev - rev_ref).abs().max() < 1e-4, name

    # vdn_solve 闭式 (I+A)^-1
    a32 = a_raw.float()
    eye = torch.eye(D).expand_as(a32)
    inv = torch.linalg.inv(a32 + eye)
    trans_want = alpha.unsqueeze(-1) * inv
    inj_want = b_raw.float() @ inv
    backend = B.VdnDelta(None)
    trans, inj = backend.factor_apply(alpha, a_raw, b_raw)
    assert (trans.float() - trans_want).abs().max() < 1e-4
    assert (inj - inj_want).abs().max().item() < 1e-4

    # vdn_scaled 闭式：缩放统计上的精确解 (I + A/S)^-1，B 预缩 c = 1/sqrt(S)
    inv = torch.linalg.inv(a32 / S + eye)
    trans, inj = B.VdnScaledDelta(S).factor_apply(alpha, a_raw, b_raw)
    assert (trans.float() - alpha.unsqueeze(-1) * inv).abs().max() < 1e-4
    assert (inj - (b_raw.float() / math.sqrt(S)) @ inv).abs().max().item() < 1e-4


def test_scan_bank_reuse():
    """复用库不变量（插件 test_scan_compiled_parity 的 eager 半边）：同输入第二次
    eager 调用改写共享库、值必须逐位一致。compiled 半边 = fast_kernels，不移植（N2）。"""
    torch.manual_seed(7)
    F_, H, D = 11, 3, 16
    alpha = torch.rand(F_, H, D) * 0.5 + 0.5
    a_raw = torch.randn(F_, H, D, D) * 0.05
    a_raw = 0.5 * (a_raw + a_raw.transpose(-1, -2))
    b_raw = torch.randn(F_, H, D, D) * 0.3
    text = torch.randn(H, D, D) * 0.2
    backend = B.VdnDelta(None)
    with torch.no_grad():
        for ts in (None, text):
            e_fwd, e_rev = B.run_scans(backend, alpha, a_raw, b_raw, text_state=ts)
            e_fwd, e_rev = e_fwd.clone(), e_rev.clone()      # 库被复用，先快照
            r_fwd, r_rev = B.run_scans(backend, alpha, a_raw, b_raw, text_state=ts)
            assert torch.equal(r_fwd, e_fwd) and torch.equal(r_rev, e_rev), \
                "复用库改变了结果"


def test_transient_buffer_parity():
    """transient 模式（retain_buffers=False，VRAM 压力路）与 retained 值一致，
    且 transient 调用不留缓存条目（插件测试移植）。"""
    torch.manual_seed(8)
    F_, H, D = 9, 3, 16
    alpha = torch.rand(F_, H, D) * 0.5 + 0.5
    a_raw = torch.randn(F_, H, D, D) * 0.05
    a_raw = 0.5 * (a_raw + a_raw.transpose(-1, -2))
    b_raw = torch.randn(F_, H, D, D) * 0.3
    backend = B.VdnDelta(None)
    banks_before = len(B._SCAN_BANKS)
    scratch_before = len(B._DELTA_SCRATCH)
    with torch.no_grad():
        r_fwd, r_rev = B.run_scans(backend, alpha, a_raw, b_raw, retain=True)
        r_fwd, r_rev = r_fwd.clone(), r_rev.clone()
        t_fwd, t_rev = B.run_scans(backend, alpha, a_raw, b_raw, retain=False)
        assert torch.equal(t_fwd, r_fwd) and torch.equal(t_rev, r_rev), \
            "transient 扫描与 retained 不一致"
        trans, inj_r = backend.factor_apply(alpha, a_raw, b_raw, retain=True)
        _, inj_t = backend.factor_apply(alpha, a_raw, b_raw, retain=False)
        assert torch.equal(inj_t, inj_r), "transient delta 解不一致"
    assert len(B._SCAN_BANKS) == banks_before + 1, "retained 调用应缓存库"
    assert len(B._DELTA_SCRATCH) == scratch_before + 1, "retained 调用应缓存 scratch"
    k1, v1 = _kv_scratch(64, 2, 8, torch.device("cpu"), torch.bfloat16, retain=True)
    k2, v2 = _kv_scratch(64, 2, 8, torch.device("cpu"), torch.bfloat16, retain=False)
    assert k1.data_ptr() != k2.data_ptr(), "transient scratch 必须是新分配（非缓存）"


def test_gather():
    torch.manual_seed(2)
    F_, H, D = 13, 2, 8
    prefix = torch.randn(F_, H, D, D)
    suffix = torch.randn(F_, H, D, D)
    alpha = torch.rand(F_, H, D) * 0.9 + 0.1
    bounds = window_bounds(F_, 1, 5)
    text = torch.randn(H, D, D)

    got = B.gather_linear_state(prefix, suffix, alpha, bounds, bridge="alpha",
                                text_state=text)
    # 逐帧朴素重构；alpha 按 KEY 通道，衰减项沿末轴广播（[H,1,D] 对 [H,dv,dk]）
    log_prefix = torch.cat([torch.zeros(1, H, D), alpha.clamp_min(1e-12).log().cumsum(0)])
    for t in range(F_):
        lo, hi = max(bounds[t][0], 0), min(bounds[t][1], F_ - 1)
        if lo - 1 >= 0:
            want_l = prefix[lo - 1] * torch.exp(log_prefix[t + 1] - log_prefix[lo]).unsqueeze(1)
        else:
            want_l = text * torch.exp(log_prefix[t + 1] - log_prefix[0]).unsqueeze(1)
        if hi + 1 <= F_ - 1:
            want_r = suffix[hi + 1] * torch.exp(log_prefix[hi + 1] - log_prefix[t]).unsqueeze(1)
        else:
            want_r = text * torch.exp(log_prefix[F_] - log_prefix[t]).unsqueeze(1)
        want = (want_l + want_r).to(got.dtype)
        err = (got[t] - want).abs().max().item()
        assert err < 1e-4, f"frame {t}: {err}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
