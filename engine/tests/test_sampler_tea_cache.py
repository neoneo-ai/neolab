"""TeaCache 步间缓存的口径守卫（A1）：关 = 逐位同既往，开 = 跳步有据。

三条硬口径：
  1 off（threshold=None 或 <=0）的数值路径与"每步都算"逐位同 —— cache_skipped=0，
    x/trajectory 与手动 Euler 全步循环逐位等（关着时零额外显存、零额外同步、零数值变化）。
  2 开（threshold>0）时：首步（i=0）与末步（i=nsteps-1，落 x0）恒算；中间步按
    输入侧相邻潜变量相对 L1 距离累积门控跳步，命中复用上一速度场。
  3 阈值单调性：残差尺度不变时，阈值越高跳步越多（accum 越难越阈）。

残差度量是输入侧潜变量距离（前向前可算、零额外前向），不是论文级调制输入门控 ——
这是可移植近似（用户选定路线），阈值需开窗标定，metrics.cache_skipped 是判据。
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.core.sampler import (
    euler_step,
    sample,
    sample_streams,
    simple_sigmas,
)


def _v_fn(x, sigma):
    return torch.tanh(x) * 0.5 - x * 0.05 + sigma * 0.01


def _manual_full_compute(x0, sigmas, fn):
    """参照：每步都算的手动 Euler 循环（= 缓存关时的既往行为）。"""
    cur = x0.clone()
    for i in range(len(sigmas) - 1):
        v = fn(cur, sigmas[i])
        cur = euler_step(cur, v, sigmas[i], sigmas[i + 1])
    return cur


def test_off_is_bitwise_identical_to_full_compute():
    """关（None 与 0 两种写法）= 每步都算 = 手动参照循环，逐位同；cache_skipped=0。"""
    torch.manual_seed(0)
    x0 = torch.randn(1, 4, 5, 5, dtype=torch.float32)
    sigmas = simple_sigmas(8, 5.0)
    fn = lambda x, s: _v_fn(x, s)

    res_none = sample(fn, x0.clone(), sigmas, "euler", seed=3, step_cache_threshold=None)
    res_zero = sample(fn, x0.clone(), sigmas, "euler", seed=3, step_cache_threshold=0)
    ref = _manual_full_compute(x0, sigmas, fn)

    assert torch.equal(res_none["x"], ref)
    assert torch.equal(res_zero["x"], ref)
    assert res_none["trajectory"] == res_zero["trajectory"]
    assert res_none["cache_skipped"] == 0
    assert res_none["cache_threshold"] is None


def test_tea_high_threshold_skips_middle_steps():
    """小残差（速度近零 => 潜变量几乎不动）+ 大阈值 => 中间步被跳；首末步恒算。"""
    torch.manual_seed(1)
    x0 = torch.randn(1, 4, 5, 5, dtype=torch.float32)
    sigmas = simple_sigmas(10, 5.0)
    nsteps = len(sigmas) - 1
    calls = []

    def fn(x, s):
        calls.append(x.clone())
        return x * 1e-4          # 近零速度：潜变量每步只挪 ~1e-4，残差极小

    res = sample(fn, x0.clone(), sigmas, "euler", seed=5, step_cache_threshold=1.0)
    # 首步与末步恒算 => 调用数 <= nsteps；中间步被跳 => 调用数 < nsteps
    assert res["cache_skipped"] > 0
    assert len(calls) == nsteps - res["cache_skipped"]
    # 首步必算（calls[0] 存在），末步必算（最后一次调用是 i=nsteps-1 的输入）
    assert len(calls) >= 2


def test_tea_threshold_monotonicity():
    """残差尺度不变时：阈值越高跳步越多（accum 越难越阈）。"""
    torch.manual_seed(2)
    x0 = torch.randn(1, 4, 5, 5, dtype=torch.float32)
    sigmas = simple_sigmas(10, 5.0)
    fn = lambda x, s: x * 1e-4

    low = sample(fn, x0.clone(), sigmas, "euler", seed=7, step_cache_threshold=1e-6)
    high = sample(fn, x0.clone(), sigmas, "euler", seed=7, step_cache_threshold=1.0)
    assert low["cache_skipped"] <= high["cache_skipped"]
    # 极低阈值：每步残差都越阈 => 中间步全算 => 0 跳
    assert low["cache_skipped"] == 0


def test_first_and_last_step_always_computed():
    """即使阈值极大（本想全跳），首步与末步也必须算 —— 数 step_fn 调用。"""
    torch.manual_seed(3)
    x0 = torch.randn(1, 3, 4, 4, dtype=torch.float32)
    sigmas = simple_sigmas(6, 5.0)
    nsteps = len(sigmas) - 1
    seen_steps = []

    def fn(x, s):
        return x * 1e-6

    def counting_step_fn(i, sig, xs):
        seen_steps.append(i)
        return [fn(xs[0], sig[0])]

    res = sample_streams(counting_step_fn, [x0.clone()], [sigmas], "euler",
                         step_cache_threshold=1e9)
    assert 0 in seen_steps                      # 首步恒算
    assert (nsteps - 1) in seen_steps           # 末步恒算
    assert res["cache_skipped"] == nsteps - 2   # 中间步全跳（残差近零 + 阈值极大）
    assert res["cache_threshold"] == 1e9


def test_multi_stream_joint_skip():
    """双流（视频+音频）：跳步是联合的（一次 step_fn 返回两条速度场），两流各自复用。"""
    torch.manual_seed(4)
    video = torch.randn(1, 4, 3, 3, dtype=torch.float32)
    audio = torch.randn(1, 4, 3, 3, dtype=torch.float32) * 2
    sigmas = simple_sigmas(8, 5.0)
    nsteps = len(sigmas) - 1
    calls = []

    def step_fn(i, sig, xs):
        calls.append(i)
        return [x * 1e-4 for x in xs]           # 两流都近零速度

    res = sample_streams(step_fn, [video.clone(), audio.clone()], [sigmas, sigmas],
                         "euler", seed=11, step_cache_threshold=1.0)
    assert res["cache_skipped"] > 0
    assert len(calls) == nsteps - res["cache_skipped"]
    assert 0 in calls and (nsteps - 1) in calls
    # 两流形状保持
    assert [list(t.shape) for t in res["x"]] == [list(video.shape), list(audio.shape)]


def test_cache_changes_numerics_when_skipping():
    """开着跳步时数值与全步算不同（这是速度的代价，预期行为）—— 用强 x 依赖速度制造残差。"""
    torch.manual_seed(5)
    x0 = torch.randn(1, 4, 6, 6, dtype=torch.float32)
    sigmas = simple_sigmas(12, 5.0)
    fn = lambda x, s: _v_fn(x, s)               # 强 x 依赖：残差不近零

    off = sample(fn, x0.clone(), sigmas, "euler", seed=13, step_cache_threshold=None)
    on = sample(fn, x0.clone(), sigmas, "euler", seed=13, step_cache_threshold=0.05)
    # 阈值 0.05 对强依赖速度会跳一些步 => 数值分叉（不逐位等）
    assert on["cache_skipped"] > 0
    assert not torch.equal(off["x"], on["x"])
    # 但轨迹长度不变（每步仍记一格）
    assert len(on["trajectory"]) == len(off["trajectory"]) == len(sigmas) - 1