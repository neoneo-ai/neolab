"""`er_sde` kernel 的对账（M10 采样链）：引擎 stepper vs 上游 `sample_er_sde` 的**逐行转写**。

上游只读源件不在本机库里（`comfy/k_diffusion/sampling.py` 属 ComfyUI 安装），所以这里按行号
（`comfy/k_diffusion/sampling.py:1592-1656`）把 flow 分支转写一遍，喂**同一个解析速度场**，
两边的唯一差异只能是实现：同 seed 下要求**逐位同**（`torch.equal`）。

flow 分支三条化简（转写里显式写死，防止将来"顺手优化"破口径）：
`sigma_to_half_log_snr(σ) = -log σ` -> `er_lambda = σ`；`alpha_t = σ_t/λ_t = 1`；`r_alpha = 1`。
"""
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neolab.engine.sampler import (  # noqa: E402
    ER_SDE_INTEGRATION_POINTS,
    make_er_sde_stepper,
    sample,
    simple_sigmas,
)


def _v_fn(x, sigma):
    """解析速度场（确定性、逐元素、无参数）：对两边完全一致。

    σ 先按 fp32 取整再进 `sin`：引擎侧传 python float（fp64 值），上游转写喂的是 fp32 张量，
    不取整就会在标量运算里差 1e-9 —— 那是**测试口径**的差，不是实现的差。
    """
    s = float(torch.as_tensor(sigma, dtype=torch.float32))
    return torch.tanh(x) * 0.5 - x * 0.05 + math.sin(s * 3.0) * 0.1


def _ref_sample_er_sde(x, sigmas, seed=None, s_noise=1.0, max_stage=3):
    """`comfy/k_diffusion/sampling.py:sample_er_sde` 的 flow 分支逐行转写（denoised = x - σ v）。"""
    gen = None
    if seed is not None:
        gen = torch.Generator(device=x.device)
        gen.manual_seed(int(seed) + (1 if x.device.type == "cpu" else 0))
    sig = torch.as_tensor(sigmas, dtype=torch.float32, device=x.device)
    num = float(ER_SDE_INTEGRATION_POINTS)
    idx = torch.arange(0, num, dtype=torch.float32, device=x.device)

    def scaler(t):
        return t * ((t ** 0.3).exp() + 10.0)

    lambdas = sig  # flow：er_lambda = σ
    old_denoised = None
    old_denoised_d = None
    for i in range(len(sig) - 1):
        denoised = x - sig[i] * _v_fn(x, float(sig[i]))
        stage_used = min(max_stage, i + 1)
        if sig[i + 1] == 0:
            x = denoised
        else:
            lam_s, lam_t = lambdas[i], lambdas[i + 1]
            r = scaler(lam_t) / scaler(lam_s)
            x = r * x + (1 - r) * denoised
            if stage_used >= 2:
                dt = lam_t - lam_s
                step = -dt / num
                pos = lam_t + idx * step
                scaled = scaler(pos)
                s = torch.sum(1 / scaled) * step
                denoised_d = (denoised - old_denoised) / (lam_s - lambdas[i - 1])
                x = x + (dt + s * scaler(lam_t)) * denoised_d
                if stage_used >= 3:
                    s_u = torch.sum((pos - lam_s) / scaled) * step
                    denoised_u = (denoised_d - old_denoised_d) / ((lam_s - lambdas[i - 2]) / 2)
                    x = x + ((dt ** 2) / 2 + s_u * scaler(lam_t)) * denoised_u
                old_denoised_d = denoised_d
            if s_noise > 0:
                noise = torch.randn(x.size(), dtype=x.dtype, layout=x.layout,
                                    device=x.device, generator=gen)
                x = x + noise * s_noise * (lam_t ** 2 - lam_s ** 2 * r ** 2).sqrt().nan_to_num(nan=0.0)
        old_denoised = denoised
    return x


def _x0(seed=0):
    torch.manual_seed(seed)
    return torch.randn(1, 4, 3, 3, dtype=torch.float32)


def test_er_sde_bitwise_matches_upstream_transcription():
    """同 seed、同 sigma 表、同速度场：引擎 stepper 与上游转写逐位同（25 步真口径）。"""
    sigmas = simple_sigmas(25, 5.0)
    x = _x0()
    got = sample(lambda xx, s: _v_fn(xx, s), x.clone(), sigmas, "er_sde", seed=1234)["x"]
    want = _ref_sample_er_sde(x.clone(), sigmas, seed=1234)
    assert torch.equal(got, want), (got - want).abs().max().item()


def test_er_sde_bitwise_without_noise_and_with_stage_cap():
    """`s_noise=0`（确定性档）与 `max_stage=1/2` 两条分支也逐位同。"""
    sigmas = simple_sigmas(8, 5.0)
    x = _x0(1)
    for stage in (1, 2, 3):
        step = make_er_sde_stepper(seed=7, s_noise=0.0, max_stage=stage)
        got = x.clone()
        for i in range(len(sigmas) - 1):
            got = step(got, _v_fn(got, sigmas[i]), sigmas[i], sigmas[i + 1])
        want = _ref_sample_er_sde(x.clone(), sigmas, seed=7, s_noise=0.0, max_stage=stage)
        assert torch.equal(got, want), stage


def test_er_sde_seed_is_reproducible_and_matters():
    """同一 seed 逐位复现；换 seed 必须变（随机项真的进来了）。"""
    sigmas = simple_sigmas(10, 5.0)
    x = _x0(2)
    a = sample(lambda xx, s: _v_fn(xx, s), x.clone(), sigmas, "er_sde", seed=99)["x"]
    b = sample(lambda xx, s: _v_fn(xx, s), x.clone(), sigmas, "er_sde", seed=99)["x"]
    c = sample(lambda xx, s: _v_fn(xx, s), x.clone(), sigmas, "er_sde", seed=100)["x"]
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_er_sde_final_sigma_lands_on_denoised():
    """`σ_next == 0` 直接落 x0（上游同一条早停）：两步表 [0.5, 0] 的输出 = x - 0.5·v。"""
    x = _x0(3)
    step = make_er_sde_stepper(seed=0)
    out = step(x.clone(), _v_fn(x, 0.5), 0.5, 0.0)
    assert torch.equal(out, x - 0.5 * _v_fn(x, 0.5))


def test_er_sde_steppers_do_not_share_state():
    """两个 stepper 各自独立（跨流不串状态）：交错调用与各自单独调用结果一致。"""
    sigmas = simple_sigmas(6, 5.0)
    x = _x0(4)
    s1, s2 = make_er_sde_stepper(seed=5), make_er_sde_stepper(seed=6)
    a1, a2 = x.clone(), x.clone()
    for i in range(len(sigmas) - 1):
        a1 = s1(a1, _v_fn(a1, sigmas[i]), sigmas[i], sigmas[i + 1])
        a2 = s2(a2, _v_fn(a2, sigmas[i]), sigmas[i], sigmas[i + 1])
    b1 = sample(lambda xx, s: _v_fn(xx, s), x.clone(), sigmas, "er_sde", seed=5)["x"]
    b2 = sample(lambda xx, s: _v_fn(xx, s), x.clone(), sigmas, "er_sde", seed=6)["x"]
    assert torch.equal(a1, b1) and torch.equal(a2, b2)
