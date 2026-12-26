"""批量视频 continuation 记录判据：continue_from 生成拒、逐镜记录接力、
只有最后一镜拼链全片、失败断链不砸整批。
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.core.batch import BatchRunner
from neolab.core.schema import BatchVideoRequest, VideoRequest
from neolab.families.base import EngineError


def test_batch_video_rejects_continue_from_generation():
    with pytest.raises(EngineError) as exc:
        BatchVideoRequest.from_dict({"prompts": ["a"], "continue_from": "abc"})
    assert exc.value.code == "capability_unsupported"


def _runner_with_hook(hook):
    runner = BatchRunner.__new__(BatchRunner)
    runner.spec = SimpleNamespace(save_continuation=hook)
    runner.assets = {}
    runner.session = SimpleNamespace(info={})
    runner.shots = [VideoRequest(prompt=p, frames=22, fps=24, width=480, height=256, seed=i)
                    for i, p in enumerate(("a", "b", "c"))]
    return runner


def test_record_continuation_links_prev_and_only_last_chain_full():
    def hook(assets, req, res, mp4, info):
        chain_full = None
        if getattr(req, "_chain_full", True):
            chain_full = {"mp4": f"chain-{req.prompt}.mp4", "segments": 3}
        return {"id": f"rec-{req.prompt}",
                "metadata": {"geometry": {"fps": 24, "audio_ticks_per_second": 400}},
                "chain_full": chain_full}

    runner = _runner_with_hook(hook)
    last = None
    for i, shot in enumerate(runner.shots):
        r = {"res": {"meta": {}}}
        last, chain = runner._record_continuation(shot, r, f"{shot.prompt}.mp4", i, last)
        if i == 0:
            assert chain is None and shot._chain_full is False
            assert shot.continue_from == ""
        elif i == 1:
            assert shot.continue_from == "rec-a" and chain is None
            chain_meta = r["res"]["meta"]["continuation"]["chain"]
            assert chain_meta["segment"] == 2 and chain_meta["frame_origin"] == 22
            assert chain_meta["audio_origin"] == round(22 * 400 / 24)
        else:
            assert shot.continue_from == "rec-b" and shot._chain_full is True
            assert chain == "chain-c.mp4"
            chain_meta = r["res"]["meta"]["continuation"]["chain"]
            assert chain_meta["segment"] == 3 and chain_meta["frame_origin"] == 44
        assert r["continuation_record"]["id"] == f"rec-{shot.prompt}"
    assert last["id"] == "rec-c"


def test_record_continuation_failure_keeps_last_record():
    def hook(assets, req, res, mp4, info):
        if req.prompt == "b":
            raise RuntimeError("disk full")
        return {"id": f"rec-{req.prompt}",
                "metadata": {"geometry": {"fps": 24, "audio_ticks_per_second": 400}},
                "chain_full": None}

    runner = _runner_with_hook(hook)
    last = None
    r0 = {"res": {"meta": {}}}
    last, _ = runner._record_continuation(runner.shots[0], r0, "a.mp4", 0, last)
    assert last["id"] == "rec-a"
    r1 = {"res": {"meta": {}}}
    last2, chain = runner._record_continuation(runner.shots[1], r1, "b.mp4", 1, last)
    assert last2["id"] == "rec-a" and chain is None
    assert "RuntimeError" in r1["continuation_record_error"]
    assert runner.shots[1].continue_from == "rec-a"


def test_record_continuation_loads_geometry_from_store(monkeypatch):
    """save_continuation 返回字典不带 metadata：从记录 store 回读 geometry 再算音频时钟。"""
    from neolab.core import continuation

    def hook(assets, req, res, mp4, info):
        return {"id": f"rec-{req.prompt}", "chain_full": None}

    runner = _runner_with_hook(hook)
    monkeypatch.setattr(continuation, "load_record",
                        lambda rid: {"metadata": {"geometry": {"fps": 24,
                                                                 "audio_ticks_per_second": 400}}})
    last = None
    r0 = {"res": {"meta": {}}}
    last, _ = runner._record_continuation(runner.shots[0], r0, "a.mp4", 0, last)
    r1 = {"res": {"meta": {}}}
    runner._record_continuation(runner.shots[1], r1, "b.mp4", 1, last)
    chain_meta = r1["res"]["meta"]["continuation"]["chain"]
    assert chain_meta["segment"] == 2 and chain_meta["frame_origin"] == 22
    assert chain_meta["audio_origin"] == round(22 * 400 / 24)
