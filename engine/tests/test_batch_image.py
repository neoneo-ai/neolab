"""图像批判据：BatchImageRequest 校验、逐镜请求展开、API 接线、BatchRunner 图像采样/解码。"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import api as api_mod
from neolab.core import batch as batch_mod
from neolab.core.api import EngineAPI, image_shot_request
from neolab.core.batch import BatchRunner
from neolab.core.jobs import Job
from neolab.core.schema import BatchImageRequest, GenerateRequest
from neolab.families.base import EngineError


def _batch(prompts, seeds=None, refs=None, steps=8):
    d = {"prompts": prompts, "steps": steps, "width": 4, "height": 4, "quant": "int8"}
    if seeds is not None:
        d["seeds"] = seeds
    if refs is not None:
        d["refs"] = refs
    return d


def test_batch_image_request_parses_prompts_seeds_refs():
    req = BatchImageRequest.from_dict(_batch(["a", "b"], seeds=[1, 2], refs=[["r1"], ["r2"]]))
    assert req.prompts == ["a", "b"] and req.seeds == [1, 2]
    assert req.refs == [["r1"], ["r2"]]
    shared = BatchImageRequest.from_dict(_batch(["a"], refs=["r1", "r2"]))
    assert shared.refs == ["r1", "r2"]


@pytest.mark.parametrize("payload, code", [
    (_batch([]), "request_invalid"),
    ({"prompt": "x", "prompts": ["a"]}, "request_invalid"),
    ({"prompts": ["a"], "seeds": [1, 2]}, "request_invalid"),
    ({"prompts": ["a"], "refs": [["r1"], ["r2"]]}, "request_invalid"),
    ({"prompts": ["a"], "unknown": 1}, "request_field_unknown"),
    ({"prompts": [str(i) for i in range(9)]}, "batch_prompts_overflow"),
])
def test_batch_image_request_rejects_bad_shapes(payload, code):
    with pytest.raises(EngineError) as exc:
        BatchImageRequest.from_dict(payload)
    assert exc.value.code == code


def testimage_shot_request_expands_per_shot_fields():
    batch = BatchImageRequest.from_dict(_batch(["a", "b"], seeds=[1, 2], refs=[["r1"], ["r2"]]))
    s0 = image_shot_request(batch, 0)
    s1 = image_shot_request(batch, 1)
    assert (s0.prompt, s0.seed, s0.refs) == ("a", 1, ["r1"])
    assert (s1.prompt, s1.seed, s1.refs) == ("b", 2, ["r2"])
    shared = BatchImageRequest.from_dict(_batch(["a", "b"], refs=["r1", "r2"]))
    assert image_shot_request(shared, 0).refs == ["r1", "r2"]
    assert image_shot_request(shared, 1).refs == ["r1", "r2"]


def test_submit_and_run_batch_image_wiring(monkeypatch, tmp_path):
    created = []

    class FakeRunner:
        def __init__(self, batch, spec, session, paths, shots, **kwargs):
            self.batch = batch
            created.append(batch)

        def run(self, cancel=None):
            prompts = list(self.batch.prompts)
            return {"artifacts": [f"png-{p}" for p in prompts],
                    "metrics": {"batch": True, "family": "fake", "media": "image",
                                "count": len(prompts), "succeeded": len(prompts), "failed": 0,
                                "shots": [{"png": f"png-{p}"} for p in prompts],
                                "peak_bytes": 100, "settle_seconds": 0.5}}

    monkeypatch.setattr(api_mod, "BatchRunner", FakeRunner)
    monkeypatch.setattr(api_mod.registry, "resolve_request",
                        lambda req: (SimpleNamespace(id="fake", media="image"), {"dit": "x"}))
    monkeypatch.setattr(api_mod, "validate", lambda req, spec: {"shift": 0.0})

    class FakeStore:
        def submit(self, req, kind="image"):
            return SimpleNamespace(snapshot=lambda: {"kind": kind, "request": req.to_dict()})

        def is_cancelled(self, job_id):
            return False

    api = EngineAPI(device="cpu", out_root=tmp_path, store=FakeStore())
    snap = api.submit_batch_image(_batch(["a", "b"]))
    assert snap["kind"] == "batch_image"
    assert snap["request"]["prompts"] == ["a", "b"]

    batch = BatchImageRequest.from_dict(_batch(["a", "b"]))
    job = Job(id="job-image-batch", request=batch.to_dict(), steps=16, family="fake",
              kind="batch_image", status="running", started=time.time())
    perf = SimpleNamespace(done=lambda *a, **k: None, fail=lambda *a, **k: None)
    api._perf_log = lambda job: perf
    api._progress_cb = lambda job, timing=None: None
    api._log_timing = lambda job, metrics: None
    out = api._run_batch_job(job)
    assert out["artifacts"] == ["png-a", "png-b"]
    assert out["metrics"]["media"] == "image" and out["metrics"]["count"] == 2
    assert [b.prompts for b in created] == [["a", "b"]]


def test_batch_runner_image_sample_and_decode(tmp_path, monkeypatch):
    monkeypatch.setattr(batch_mod, "validate",
                        lambda req, spec: {"shift": 0.0, "step_cache_threshold": 0.0})
    monkeypatch.setattr(batch_mod, "step_trace", lambda session: [])
    monkeypatch.setattr(batch_mod, "spill_hook", lambda device: None)
    monkeypatch.setattr(batch_mod, "sample",
                        lambda *a, **k: {"x": torch.zeros(1, 4, 2, 2), "trajectory": [],
                                         "step_seconds": [0.1], "mean_step_seconds": 0.1})

    spec = SimpleNamespace(
        id="fake",
        media="image",
        prepare_latent=lambda assets, req, cond, device, dtype: torch.zeros(1, 4, 2, 2),
        sampling=SimpleNamespace(sigmas=lambda steps, tokens, shift: [1.0, 0.0]),
        latent=SimpleNamespace(tokens=lambda h, w: 4),
        predict=lambda assets, xx, s, cond, req, device, dtype: xx,
        decode=lambda assets, x, req, device, dtype: torch.linspace(-1, 1, 12).reshape(1, 3, 2, 2),
    )
    session = SimpleNamespace(run_guarded=lambda fn, stage, family: fn(),
                              snapshot=lambda stage: None, info={"peak_bytes": 0},
                              status=lambda: {}, residency_log=[],
                              device="cpu", dtype=torch.bfloat16)
    runner = BatchRunner.__new__(BatchRunner)
    runner.spec = spec
    runner.session = session
    runner.assets = {}
    runner.progress = None
    runner.out_root = tmp_path
    runner.shots = [GenerateRequest(prompt="a", width=4, height=4, steps=2, seed=1),
                    GenerateRequest(prompt="b", width=4, height=4, steps=2, seed=2)]

    results = runner._sample_images([{"c": 1}, {"c": 2}])
    assert len(results) == 2 and all("sigmas" in r for r in results)
    artifacts = runner._decode_images(results, [], cancel=None)
    assert len(artifacts) == 2
    assert all(Path(p).is_file() for p in artifacts)
    assert results[0]["image"]["flat"] is False
    assert results[0]["png"] == artifacts[0]


def test_run_backfills_settle_seconds_after_settle():
    """BatchRunner.run 的 metrics.settle_seconds 在 finally 回填，不为 0；与 session 账同值。"""
    class FakeSession:
        def __init__(self):
            self.info = {"peak_bytes": 0}
            self.residency_log = []

        def start_job(self):
            pass

        def settle(self):
            time.sleep(0.02)

        def status(self):
            return {}

    runner = BatchRunner.__new__(BatchRunner)
    runner.session = FakeSession()
    runner.spec = SimpleNamespace(media="image")
    runner.perf = None
    runner.condition_batch = lambda: []
    runner.sample_batch = lambda conds, cancel=None: []
    runner.decode_batch = lambda results, cancel=None: []
    runner._collect_metrics = lambda results, artifacts: {
        "settle_seconds": runner.session.info.get("settle_seconds", 0)}
    out = runner.run()
    assert out["metrics"]["settle_seconds"] >= 0.015
    assert runner.session.info["settle_seconds"] == out["metrics"]["settle_seconds"]
