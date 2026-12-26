"""分组批判据：groups Payload 校验、适配器字段、dry_run 视图、聚合执行。
分组批 = 一作业承载多组完整批量视频请求，按会话缓存键自然分组执行。
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import api as api_mod
from neolab.core.api import EngineAPI, GroupedBatchRequest, group_payloads, is_groups_payload
from neolab.core.jobs import Job
from neolab.core.schema import BatchVideoRequest
from neolab.families.base import EngineError


def _group(prompts, steps=8, frames=22, seed=123):
    return {"prompts": prompts, "steps": steps, "frames": frames,
            "width": 480, "height": 256, "seed": seed, "quant": "int8"}


def testgroup_payloads_parses_and_adapter_fields():
    payload = {"groups": [_group(["a", "b"], steps=8), _group(["c"], steps=4)]}
    assert is_groups_payload(payload)
    reqs = group_payloads(payload)
    assert [r.prompts for r in reqs] == [["a", "b"], ["c"]]
    grouped = GroupedBatchRequest(reqs)
    assert grouped.family == "mixed"
    assert grouped.steps == 8 * 2 + 4 * 1
    assert grouped.to_dict()["groups"][0]["prompts"] == ["a", "b"]


@pytest.mark.parametrize("payload, code", [
    ({"groups": []}, "request_invalid"),
    ({"groups": "x"}, "request_invalid"),
    ({"groups": [1]}, "request_invalid"),
    ({"groups": [_group(["a"]), "x"]}, "request_invalid"),
    ({"groups": [_group(["a"])], "prompt": "x"}, "request_field_unknown"),
    ({"groups": [{"groups": [_group(["a"])]}]}, "request_field_unknown"),
])
def testgroup_payloads_rejects_bad_shapes(payload, code):
    with pytest.raises(EngineError) as exc:
        group_payloads(payload)
    assert exc.value.code == code


def test_submit_batch_video_groups_enqueues_grouped_request(monkeypatch):
    req = BatchVideoRequest.from_dict(_group(["a"]))
    monkeypatch.setattr(api_mod, "_resolve_group_requests",
                        lambda payload: [(req, SimpleNamespace(id="fake"), {"te": "x"}, {})])
    captured = {}

    class FakeStore:
        def submit(self, req, kind="image"):
            captured["req"] = req
            captured["kind"] = kind
            return SimpleNamespace(snapshot=lambda: {"kind": kind, "request": req.to_dict()})

    api = EngineAPI(device="cpu", store=FakeStore())
    snap = api.submit_batch_video({"groups": [_group(["a"])]})
    assert captured["kind"] == "batch_video"
    assert isinstance(captured["req"], GroupedBatchRequest)
    assert snap["request"]["groups"][0]["prompts"] == ["a"]


def test_dry_run_groups_returns_per_group_views(monkeypatch):
    req = BatchVideoRequest.from_dict(_group(["a"]))
    v = {"anchors": [], "keyframe_noise": 0.0, "refs": [], "fps": 24,
         "shift_audio": 3.0, "decoded_frames": 22, "grid": [1], "tokens": 1, "shift": 12.0}
    monkeypatch.setattr(api_mod, "_resolve_group_requests",
                        lambda payload: [(req, SimpleNamespace(id="fake", media="video"),
                                          {"te": "x"}, v)])
    api = EngineAPI(device="cpu")
    out = api.dry_run({"groups": [_group(["a"])]}, kind="batch_video")
    assert out["family"] == "mixed" and out["kind"] == "batch_video"
    assert len(out["groups"]) == 1 and out["groups"][0]["family"] == "fake"
    assert out["request"]["groups"][0]["prompts"] == ["a"]


def test_run_grouped_batch_job_aggregates(monkeypatch, tmp_path):
    created = []

    class FakeRunner:
        def __init__(self, batch, spec, session, paths, shots, **kwargs):
            self.batch = batch
            created.append(batch)

        def run(self, cancel=None):
            prompts = list(self.batch.prompts)
            return {"artifacts": [f"artifact-{p}" for p in prompts],
                    "metrics": {"count": len(prompts), "succeeded": len(prompts), "failed": 0,
                                "peak_bytes": 100, "settle_seconds": 0.5}}

    monkeypatch.setattr(api_mod, "BatchRunner", FakeRunner)
    monkeypatch.setattr(api_mod.registry, "resolve_video_request",
                        lambda req: (SimpleNamespace(id="fake"), {"te": "x"}))
    monkeypatch.setattr(api_mod, "validate_video", lambda req, spec: {})

    store = SimpleNamespace(is_cancelled=lambda job_id: False)
    api = EngineAPI(device="cpu", out_root=tmp_path, store=store)
    api._log_timing = lambda job, metrics: None

    g1 = BatchVideoRequest.from_dict(_group(["a", "b"], steps=8))
    g2 = BatchVideoRequest.from_dict(_group(["c"], steps=4, seed=456))
    job = Job(id="job-groups", request={"groups": [g1.to_dict(), g2.to_dict()]},
              steps=20, family="mixed", kind="batch_video", status="running",
              started=time.time())
    perf = SimpleNamespace(done=lambda *a, **k: None, fail=lambda *a, **k: None)
    out = api._run_grouped_batch_job(job, progress=None, cancel=lambda: False,
                                     timing=None, perf=perf)
    assert out["artifacts"] == ["artifact-a", "artifact-b", "artifact-c"]
    m = out["metrics"]
    assert (m["count"], m["succeeded"], m["failed"]) == (3, 3, 0)
    assert m["family"] == "mixed" and m["batch"] is True
    assert [g["family"] for g in m["groups"]] == ["fake", "fake"]
    assert m["peak_bytes"] == 100 and m["settle_seconds"] == 1.0
    assert [b.prompts for b in created] == [["a", "b"], ["c"]]
