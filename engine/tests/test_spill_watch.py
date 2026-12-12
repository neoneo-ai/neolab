"""WDDM 溢页看门狗的口径守卫：组合判据（步时尖峰 × 内存侧证据）触发 `vram_spill`。

四条硬口径：
  1 常规跑（步时平稳 + 内存平稳）不触发——看门狗默认关，开着也不误报。
  2 溢页模式（步时 > K×基线 且 驱动空闲==0 / WS 跳增）触发 `vram_spill`，details 带账。
  3 单信号不触发：只有步时尖峰而内存平稳 = 系统瞬时负载；只有内存异常而步时平稳 = 不动判据。
  4 warmup 期（前几步）只记账不判——首步 kernel 预热慢不算溢页。
另守：`sample` / `sample_streams` 把 `step_hook` 逐步透传（每步一次，非每流一次）；
`spill_hook` 工厂按 `NEO_SPILL_WATCH` 门控（默认关 = None = 零行为变化）。

读数端注入合成账（`reader`），无 GPU 也能复现溢页；`read_vram_state` 只做形状 smoke。
"""
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.core.sampler import sample, sample_streams, simple_sigmas
from neolab.core.spill_watch import (
    SpillWatchdog,
    read_vram_state,
    spill_hook,
    spill_watch_enabled,
)
from neolab.errors import EngineError


def _scripted_reader(states):
    """按调用序返回合成内存账；用尽后重复末条。每步 observe 调一次 reader。"""
    it = iter(states)
    last = dict(states[-1])

    def reader():
        try:
            return dict(next(it))
        except StopIteration:
            return dict(last)
    return reader


def _state(free_mib=1000, ws=500, pf=0):
    return {"free_mib": free_mib, "ws": ws, "pf": pf}


def _run(wd, dts):
    """逐步喂 (i, dt)，返回是否触发（捕获 EngineError）。"""
    tripped = None
    for i, dt in enumerate(dts):
        try:
            wd.observe(i, dt)
        except EngineError as e:
            tripped = e
            break
    return tripped


def test_normal_run_does_not_trip():
    """步时平稳 + 内存平稳 => 全程不触发。"""
    wd = SpillWatchdog(warmup=2, step_time_k=2.0,
                       reader=_scripted_reader([_state()] * 6))
    err = _run(wd, [1.0] * 6)
    assert err is None
    assert wd.tripped is False


def test_spill_with_driver_free_zero_trips():
    """步时尖峰 + 驱动空闲==0 => 触发 vram_spill，details 带步/基线/空闲。"""
    states = [_state(free_mib=1000)] * 4 + [_state(free_mib=0)]
    wd = SpillWatchdog(warmup=2, step_time_k=2.0, reader=_scripted_reader(states))
    err = _run(wd, [1.0, 1.0, 1.0, 1.0, 5.0])
    assert err is not None
    assert err.code == "vram_spill"
    assert wd.tripped is True
    assert err.details["step"] == 4
    assert err.details["free_mib"] == 0
    assert "driver_free=0" in err.details["evidence"]
    assert err.details["baseline_seconds"] == 1.0


def test_ws_jump_trips_without_free_zero():
    """驱动空闲仍充足但工作集跳增 > 阈值 => 触发（WS 是比步时更干净的溢页信号）。"""
    states = [_state(free_mib=1000, ws=500)] * 4 + [_state(free_mib=1000, ws=2000)]
    wd = SpillWatchdog(warmup=2, step_time_k=2.0, ws_jump_mib=512,
                       reader=_scripted_reader(states))
    err = _run(wd, [1.0, 1.0, 1.0, 1.0, 5.0])
    assert err is not None
    assert err.code == "vram_spill"
    assert err.details["ws_delta_mib"] == 1500
    assert any(ev.startswith("ws_jump=") for ev in err.details["evidence"])


def test_step_spike_without_memory_evidence_does_not_trip():
    """步时尖峰但内存全平稳 = 系统瞬时负载，组合判据不触发。"""
    wd = SpillWatchdog(warmup=2, step_time_k=2.0,
                       reader=_scripted_reader([_state()] * 5))
    err = _run(wd, [1.0, 1.0, 1.0, 1.0, 5.0])
    assert err is None
    assert wd.tripped is False


def test_memory_anomaly_without_step_spike_does_not_trip():
    """内存异常（free==0）但步时平稳 => 步时判据先拦下，不触发。"""
    states = [_state(free_mib=1000)] * 4 + [_state(free_mib=0)]
    wd = SpillWatchdog(warmup=2, step_time_k=2.0, reader=_scripted_reader(states))
    err = _run(wd, [1.0, 1.0, 1.0, 1.0, 1.0])
    assert err is None
    assert wd.tripped is False


def test_warmup_steps_do_not_trip():
    """warmup 期首步再慢（且带 free==0 证据）也只记账不判。"""
    states = [_state(free_mib=0), _state(free_mib=1000), _state(free_mib=1000)]
    wd = SpillWatchdog(warmup=2, step_time_k=2.0, reader=_scripted_reader(states))
    err = _run(wd, [20.0, 1.0, 1.0])
    assert err is None
    assert wd.tripped is False


def test_pf_jump_trips():
    """缺页计数跳增 > 阈值（步时尖峰伴随）=> 触发。"""
    states = [_state(pf=0)] * 4 + [_state(pf=500000)]
    wd = SpillWatchdog(warmup=2, step_time_k=2.0, pf_jump=100000,
                       reader=_scripted_reader(states))
    err = _run(wd, [1.0, 1.0, 1.0, 1.0, 5.0])
    assert err is not None
    assert err.code == "vram_spill"
    assert err.details["pf_delta"] == 500000
    assert any(ev.startswith("pf_jump=") for ev in err.details["evidence"])


def test_sample_passes_step_hook_through():
    """单流 `sample`：step_hook 每步回调一次（i 递增、dt>0），数值路径不变。"""
    torch.manual_seed(0)
    x0 = torch.randn(1, 4, 4, 4, dtype=torch.float32)
    sigmas = simple_sigmas(4, 3.0)
    nsteps = len(sigmas) - 1
    calls = []

    def hook(i, dt):
        calls.append((i, dt))

    res = sample(lambda x, s: torch.tanh(x) * 0.5, x0.clone(), sigmas, "euler",
                 seed=3, step_hook=hook)
    assert [i for i, _ in calls] == list(range(nsteps))
    assert all(dt > 0 for _, dt in calls)
    assert len(res["step_seconds"]) == nsteps


def test_sample_streams_hook_called_once_per_step():
    """多流 `sample_streams`：hook 每步一次（非每流一次），i 递增。"""
    torch.manual_seed(1)
    video = torch.randn(1, 4, 3, 3, dtype=torch.float32)
    audio = torch.randn(1, 4, 3, 3, dtype=torch.float32)
    sigmas = simple_sigmas(3, 3.0)
    nsteps = len(sigmas) - 1
    calls = []

    def step_fn(i, sig, xs):
        return [x * 1e-4 for x in xs]

    sample_streams(step_fn, [video, audio], [sigmas, sigmas], "euler", seed=5,
                   step_hook=lambda i, dt: calls.append(i))
    assert calls == list(range(nsteps))


def test_spill_hook_env_gating():
    """工厂门控：NEO_SPILL_WATCH 未设/假值 = None（零行为变化）；真值 = 可调用。"""
    key = "NEO_SPILL_WATCH"
    old = os.environ.get(key)
    try:
        os.environ.pop(key, None)
        assert spill_watch_enabled() is False
        assert spill_hook() is None
        os.environ[key] = "1"
        assert spill_watch_enabled() is True
        assert callable(spill_hook(device="cpu"))
        os.environ[key] = "0"
        assert spill_watch_enabled() is False
        assert spill_hook() is None
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def test_spill_hook_forwards_thresholds():
    """工厂把 kwargs 转发 SpillWatchdog（reader 注入 => 无 GPU 可测触发）。"""
    states = [_state(free_mib=0)] * 3
    hook = spill_hook(enabled=True, warmup=0, step_time_k=2.0,
                      reader=_scripted_reader(states))
    assert callable(hook)
    with pytest.raises(EngineError) as ei:
        hook(0, 1.0)
        hook(1, 1.0)
        hook(2, 9.0)
    assert ei.value.code == "vram_spill"


def test_read_vram_state_shape():
    """默认读数端 smoke：返回三键 dict，值 None 或 int（无 GPU 断言）。"""
    st = read_vram_state()
    assert set(st) == {"free_mib", "ws", "pf"}
    for v in st.values():
        assert v is None or isinstance(v, int)
    # 非 cuda device：显存账显式 None（cpu 守卫），不崩。
    st_cpu = read_vram_state(device="cpu")
    assert st_cpu["free_mib"] is None