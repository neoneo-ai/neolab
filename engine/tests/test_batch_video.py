"""批量视频契约验收：BatchVideoRequest 进出、prompts 闸、prompt/prompts 互斥、seeds 对齐。

口径：一作业承载 N 发（prompts[] 1..8），共享参数全批一致（进会话缓存键），
prompts[] 为唯一逐发变化位。这些测试不碰 GPU（CPU 侧只跑契约校验与队列）。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neolab.core.schema import BATCH_SHOTS_MAX, BatchVideoRequest, VideoRequest
from neolab.families.base import EngineError


def test_batch_request_round_trip():
    r = BatchVideoRequest.from_dict({"prompts": ["a", "b"], "family": "stub",
                                    "width": 480, "height": 256})
    assert r.prompts == ["a", "b"]
    assert r.prompt == ""
    assert r.seeds == []
    assert r.family == "stub" and r.width == 480 and r.height == 256
    d = r.to_dict()
    assert BatchVideoRequest.from_dict(d) == r
    assert set(d) >= {"prompts", "seeds", "prompt", "family", "width", "height",
                      "models", "quant", "attn", "lora"}


def test_batch_inherits_video_fields():
    r = BatchVideoRequest.from_dict({"prompts": ["x"], "first_frame": "f.png",
                                    "last_frame": "l.png", "continue_from": "e" * 64,
                                    "chain_id": "cxyz"})
    assert r.first_frame == "f.png" and r.last_frame == "l.png"
    assert r.continue_from == "e" * 64 and r.chain_id == "cxyz"


def test_empty_prompts_rejected():
    with pytest.raises(EngineError) as exc:
        BatchVideoRequest.from_dict({"prompts": []})
    assert exc.value.code == "request_invalid"
    with pytest.raises(EngineError) as exc:
        BatchVideoRequest.from_dict({"prompts": ["", "  "]})
    assert exc.value.code == "request_invalid"


def test_prompts_overflow_rejected():
    with pytest.raises(EngineError) as exc:
        BatchVideoRequest.from_dict({"prompts": [f"p{i}" for i in range(BATCH_SHOTS_MAX + 1)]})
    assert exc.value.code == "batch_prompts_overflow"


def test_prompt_and_prompts_mutually_exclusive():
    with pytest.raises(EngineError) as exc:
        BatchVideoRequest.from_dict({"prompt": "x", "prompts": ["a", "b"]})
    assert exc.value.code == "request_invalid"


def test_seeds_length_must_match_prompts():
    with pytest.raises(EngineError) as exc:
        BatchVideoRequest.from_dict({"prompts": ["a", "b"], "seeds": [1]})
    assert exc.value.code == "request_invalid"
    r = BatchVideoRequest.from_dict({"prompts": ["a", "b"], "seeds": [1, 2]})
    assert r.seeds == [1, 2]


def test_unknown_field_rejected():
    with pytest.raises(EngineError) as exc:
        BatchVideoRequest.from_dict({"prompts": ["a"], "foo": 1})
    assert exc.value.code == "request_field_unknown"


def test_prompts_whitespace_trimmed():
    r = BatchVideoRequest.from_dict({"prompts": ["  a  ", " b "]})
    assert r.prompts == ["a", "b"]


def test_batch_request_is_video_request_shaped():
    r = BatchVideoRequest.from_dict({"prompts": ["a"]})
    assert isinstance(r, VideoRequest)
    assert r.steps == VideoRequest(prompt="x").steps


def test_per_shot_anchors():
    r = BatchVideoRequest.from_dict({
        "prompts": ["a", "b", "c"],
        "first_frames": ["f1.png", "f2.png", "f3.png"],
        "last_frames": ["", "l2.png", ""],
    })
    assert r.first_frames == ["f1.png", "f2.png", "f3.png"]
    assert r.last_frames == ["", "l2.png", ""]


def test_per_shot_anchor_length_must_match():
    with pytest.raises(EngineError) as exc:
        BatchVideoRequest.from_dict({"prompts": ["a", "b"], "first_frames": ["f1.png"]})
    assert exc.value.code == "request_invalid"
    with pytest.raises(EngineError) as exc:
        BatchVideoRequest.from_dict({"prompts": ["a", "b"], "last_frames": ["l1.png", "l2.png", "l3.png"]})
    assert exc.value.code == "request_invalid"


def test_shared_anchor_fallback():
    r = BatchVideoRequest.from_dict({"prompts": ["a", "b"], "first_frame": "shared.png"})
    assert r.first_frames == []
    assert r.first_frame == "shared.png"


def test_shot_request_uses_per_shot_anchors():
    from neolab.core.api import _shot_request
    batch = BatchVideoRequest.from_dict({
        "prompts": ["a", "b"],
        "first_frames": ["f1.png", "f2.png"],
        "last_frames": ["", "l2.png"],
    })
    shot0, shot1 = _shot_request(batch, 0), _shot_request(batch, 1)
    assert shot0.first_frame == "f1.png" and shot0.last_frame == ""
    assert shot1.first_frame == "f2.png" and shot1.last_frame == "l2.png"


def test_shot_request_falls_back_to_shared_anchor():
    from neolab.core.api import _shot_request
    batch = BatchVideoRequest.from_dict({"prompts": ["a", "b"], "first_frame": "shared.png"})
    shot0 = _shot_request(batch, 0)
    assert shot0.first_frame == "shared.png"


def test_per_shot_refs_nested():
    r = BatchVideoRequest.from_dict({
        "prompts": ["a", "b", "c"],
        "ref_images": [["r1.png"], ["r2.png", "r3.png"], []],
        "ref_videos": [[], [], ["v1.mp4"]],
    })
    assert r.ref_images == [["r1.png"], ["r2.png", "r3.png"], []]
    assert r.ref_videos == [[], [], ["v1.mp4"]]


def test_per_shot_ref_group_length_must_match():
    with pytest.raises(EngineError) as exc:
        BatchVideoRequest.from_dict({"prompts": ["a", "b"], "ref_images": [["r1.png"]]})
    assert exc.value.code == "request_invalid"


def test_shared_refs_flat_unchanged():
    r = BatchVideoRequest.from_dict({"prompts": ["a", "b"], "ref_images": ["r1.png", "r2.png"]})
    assert r.ref_images == ["r1.png", "r2.png"]


def test_shot_request_uses_per_shot_refs():
    from neolab.core.api import _shot_request
    batch = BatchVideoRequest.from_dict({
        "prompts": ["a", "b"],
        "ref_images": [["r1.png"], ["r2.png", "r3.png"]],
    })
    shot0, shot1 = _shot_request(batch, 0), _shot_request(batch, 1)
    assert shot0.ref_images == ["r1.png"]
    assert shot1.ref_images == ["r2.png", "r3.png"]


def test_shot_request_shared_refs_passthrough():
    from neolab.core.api import _shot_request
    batch = BatchVideoRequest.from_dict({"prompts": ["a", "b"], "ref_images": ["r1.png"]})
    shot0 = _shot_request(batch, 0)
    assert shot0.ref_images == ["r1.png"]


def test_validate_video_nested_refs_per_group_limits():
    """逐发嵌套参考：上限逐组查——4 发各 1 段参考视频（每组 ≤3）放行；
    某组 4 段超上限显式拒（旧口径会拿发数 4 顶替上限 3 误拒）。"""
    from neolab.families import MINIMAXH3
    from neolab.core.schema import validate_video
    ok = BatchVideoRequest.from_dict({"prompts": ["a", "b", "c", "d"],
                                     "ref_videos": [["v1"], ["v2"], ["v3"], ["v4"]]})
    assert validate_video(ok, MINIMAXH3) is not None
    bad = BatchVideoRequest.from_dict({"prompts": ["a", "b"],
                                      "ref_videos": [["v1", "v2", "v3", "v4"], ["v1"]]})
    with pytest.raises(EngineError) as exc:
        validate_video(bad, MINIMAXH3)
    assert exc.value.code == "refs_limit"