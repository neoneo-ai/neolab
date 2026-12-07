"""轨迹标量的口径守卫（M21）：设备侧累积 + 收尾一次搬回，必须与既往逐步 `float()` 逐位同。

`_stream_stats` 从"每步三次 GPU→CPU 同步"（9 步 = 27 次，每次都在等前面排队的 kernel）改成
"设备侧累积、`_stats_flush` 一次搬回"。换来的必须是**零数值变化**：
同一条 fp32 归约、同一条 fp32→Python float 换算、同一档 6 位圆整。多流行状（每步 N 格）也不变。
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.engine.sampler import (
    euler_step,
    sample,
    sample_streams,
    simple_sigmas,
)


def _v_fn(x, sigma):
    return torch.tanh(x) * 0.5 - x * 0.05 + sigma * 0.01


def _ref_cell(x, v):
    """既往口径逐式：每步就地 `float()`（三次同步）算出的三条圆整值。

    轨迹的口径是**步后**的 x 与该步的速度场（`sample_streams` 在推进之后记标量），
    参照逐式必须同一条时序，否则比的是"步前 vs 步后"，不是新旧实现。
    """
    return [round(float(x.detach().float().mean()), 6),
            round(float(x.detach().float().square().mean().sqrt()), 6),
            round(float(v.detach().float().square().mean().sqrt()), 6)]


def test_single_stream_trajectory_equals_the_inline_formula():
    seen = []

    def fn(x, s):
        v = _v_fn(x, s)
        seen.append(v)
        return v

    torch.manual_seed(0)
    x = torch.randn(1, 4, 5, 5, dtype=torch.float32)
    sigmas = simple_sigmas(6, 5.0)
    res = sample(fn, x, sigmas, "euler", seed=3)
    assert len(res["trajectory"]) == len(sigmas) - 1
    ref, cur = [], x.clone()
    for i, v in enumerate(seen):
        cur = euler_step(cur, v, sigmas[i], sigmas[i + 1])
        ref.append(_ref_cell(cur, v))
    assert res["trajectory"] == ref


def test_multi_stream_rows_keep_per_stream_shape():
    """多流（视频双流）：每步一格一条流，值与逐式逐位同。"""
    seen = []
    sigmas = simple_sigmas(4, 3.0)

    def step_fn(i, sig, xs):
        vs = [_v_fn(x, sig[0]) for x in xs]
        seen.append(vs)
        return vs

    torch.manual_seed(1)
    video = torch.randn(1, 4, 3, 3, dtype=torch.float32)
    audio = torch.randn(1, 4, 3, 3, dtype=torch.float32) * 2
    res = sample_streams(step_fn, [video, audio], [sigmas, sigmas], "euler", seed=11)
    assert [len(row) for row in res["trajectory"]] == [2] * (len(sigmas) - 1)
    cur = [video.clone(), audio.clone()]
    want = []
    for i, vs in enumerate(seen):
        row = []
        for j, v in enumerate(vs):
            cur[j] = euler_step(cur[j], v, sigmas[i], sigmas[i + 1])
            row.append(_ref_cell(cur[j], v))
        want.append(row)
    assert res["trajectory"] == want



def test_determinism_off_keeps_trajectory_identical():
    """自检开关只多跑一次首步前向，不改轨迹：开与关的轨迹逐位同（默认关是纯政策改动）。"""
    torch.manual_seed(2)
    x = torch.randn(1, 3, 4, 4, dtype=torch.float32)
    sigmas = simple_sigmas(5, 5.0)
    fn = lambda xx, s: _v_fn(xx, s)
    off = sample(fn, x.clone(), sigmas, "euler", seed=7, check_determinism=False)
    on = sample(fn, x.clone(), sigmas, "euler", seed=7, check_determinism=True)
    assert off["trajectory"] == on["trajectory"]
    assert torch.equal(off["x"], on["x"])
    assert off["first_step_bitwise"] is None and on["first_step_bitwise"] is True
