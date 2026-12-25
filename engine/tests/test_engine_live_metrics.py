"""运行中部分账测：作业跑动期间快照即带部分账（监控页即时读数，不等上一发跑完）。

钉四件事：
1. 采样器的 denoise 进度第四位带本步墙钟（一步完成即给出）；
2. `StageRunner` 复用调用侧预置的 collector（api 为运行中部分账注入一本）；
3. `_publish_live` 拷 stage_seconds / spans / 驻留账 / 峰值；无账的桩会话不炸不编数；
4. 接线：出图/出片两条路都注入 collector 与进度回调，进度回调逐拍追加逐步账。
"""
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import api as api_mod
from neolab.core import timing as timing_mod
from neolab.core.jobs import Job
from neolab.core.pipeline import StageRunner
from neolab.core.sampler import sample


def test_denoise_progress_carries_per_step_seconds():
    """一步完成即给出本步墙钟：denoise 逐拍第四位是正数（监控页的逐步账吃这一拍）。"""
    seen = []

    def progress(stage, step, total, seconds=None):
        seen.append((stage, step, total, seconds))

    sigmas = [1.0, 0.7, 0.4, 0.0]
    sample(lambda x, s: x * 0.5, torch.zeros(4), sigmas, "euler", progress=progress)
    denoise = [row for row in seen if row[0] == "denoise"]
    assert len(denoise) == len(sigmas) - 1
    assert all(row[3] is not None and row[3] >= 0 for row in denoise), \
        "本步墙钟必须随 denoise 拍给出"


def test_stage_runner_reuses_injected_timing():
    """调用侧预置 collector（api 注入）= 复用同一本；没预置 = 自建一本（既往行为）。"""
    injected = timing_mod.Timing()
    req = types.SimpleNamespace(lora=[])
    spec = types.SimpleNamespace(id="f", media="image", plugins=())
    runner = StageRunner(req, spec, types.SimpleNamespace(info={}), {"dit": "d"},
                         options={timing_mod.TIMING_OPTION: injected})
    assert runner.timing is injected
    plain = StageRunner(req, spec, types.SimpleNamespace(info={}), {"dit": "d"})
    assert isinstance(plain.timing, timing_mod.Timing) and plain.timing is not injected


class LedgerSession:
    """会话替身：只带运行中部分账要拷的那几本（零 GPU）。"""

    def __init__(self):
        self.info = {"peak_bytes": 123, "load_counts": {"dit": 2}, "promote_counts": {},
                     "residency": {"te": "cpu"}, "resident_bytes": {"dit": 6}}

    def stage_seconds(self):
        return {"dit_load": 1.5}


def test_publish_live_copies_live_ledger():
    api = api_mod.EngineAPI(device="cpu", session=LedgerSession())
    job = Job(id="j", request={})
    timing = timing_mod.Timing()
    timing.add_span("load.dit_load", 1.5)
    api._publish_live(job, timing)
    m = job.metrics
    assert m["stage_seconds"] == {"dit_load": 1.5}
    assert m["spans"] == [{"name": "load.dit_load", "seconds": 1.5}]
    assert m["peak_bytes"] == 123
    assert m["load_counts"] == {"dit": 2}
    assert m["residency"] == {"te": "cpu"}
    assert m["resident_bytes"] == {"dit": 6}


def test_publish_live_without_session_ledger_does_not_fabricate():
    """桩会话没有账：不炸、不编（空表照拷，spans 缺席不补）。"""
    api = api_mod.EngineAPI(device="cpu", session=types.SimpleNamespace())
    job = Job(id="j", request={})
    api._publish_live(job, None)
    assert job.metrics["stage_seconds"] == {}
    assert "spans" not in job.metrics


def test_progress_cb_appends_step_seconds_and_publishes():
    """进度回调：每步墙钟逐拍追加 + 均值同步累计 + 部分账随拍拷进快照。"""
    api = api_mod.EngineAPI(device="cpu", session=LedgerSession())
    job = Job(id="j", request={})
    cb = api._progress_cb(job, timing_mod.Timing())
    cb("denoise", 1, 8, 0.5)
    cb("denoise", 2, 8, 0.7)
    assert job.metrics["step_seconds"] == [0.5, 0.7]
    assert abs(job.metrics["mean_step_seconds"] - 0.6) < 1e-9
    assert job.metrics["stage_seconds"] == {"dit_load": 1.5}
    assert job.stage == "denoise" and job.step == 2


def test_live_publish_wired_into_both_media_paths():
    """接线护栏：出图/出片/批量出片三条执行体都注入 collector 与进度回调；采样器逐拍带墙钟。

    批量出片整批走 BatchRunner（timing/进度批级注入一次）——计数随执行体形态走，
    改 wiring 必同步改这条。
    """
    api_src = (ROOT / "src" / "neolab" / "core" / "api.py").read_text(encoding="utf-8")
    assert api_src.count("timing_mod.TIMING_OPTION: timing") == 3
    assert api_src.count("self._progress_cb(job, timing)") == 3
    assert "self._progress_cb(job)" in api_src          # 预装载也走同一条进度回调
    sampler_src = (ROOT / "src" / "neolab" / "core" / "sampler.py").read_text(encoding="utf-8")
    assert 'progress("denoise", i + 1, nsteps, dt)' in sampler_src