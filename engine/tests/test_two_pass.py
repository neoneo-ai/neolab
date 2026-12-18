"""two-pass 精修 CPU 验收（plan .kilo/plans/1797589013243 Phase 2）。

路线执法（check_two_pass_route）收/拒矩阵 + 能力位门（validate_video）+ 钩子接线 +
manifest 透出。GPU 数值门（首遍 parity / 确定性 / 参考生效）住 harness two_pass_smoke.py。
"""
import pytest

from neolab.core.manifest import manifest
from neolab.core.schema import VideoRequest, validate_video
from neolab.errors import EngineError
from neolab.families.krea2 import KREA2
from neolab.families.minimaxh3 import MINIMAXH3, check_two_pass_route


def _v(req):
    return validate_video(req, MINIMAXH3)


def test_route_accept_target_canvas():
    req = VideoRequest.from_dict({"prompt": "x", "width": 1344, "height": 768,
                                  "frames": 39, "steps": 8, "two_pass": True})
    v = _v(req)
    assert v["grid"] == (12, 48, 84)          # 目标画布 grid（首遍减半住 family 侧）
    check_two_pass_route(req, v)             # 不抛 = 收


@pytest.mark.parametrize("kw,code", [
    ({"width": 1300}, "request_invalid"),     # 目标画布 %64 对齐
    ({"height": 700}, "request_invalid"),
    ({"scheduler": "pi_flow"}, "request_invalid"),
    ({"steps": 20}, "request_invalid"),       # 首遍步数固定 8
    ({"ref_videos": ["a.mp4"]}, "capability_unsupported"),
    ({"ref_audios": ["a.wav"]}, "capability_unsupported"),
    ({"continue_from": "0" * 64}, "capability_unsupported"),
])
def test_route_reject_matrix(kw, code):
    payload = {"prompt": "x", "width": 1344, "height": 768, "frames": 39,
               "steps": 8, "two_pass": True}
    payload.update(kw)
    req = VideoRequest.from_dict(payload)
    with pytest.raises(EngineError) as exc:
        check_two_pass_route(req, {})
    assert exc.value.code == code


def test_capability_gate_other_family():
    req = VideoRequest.from_dict({"prompt": "x", "width": 480, "height": 256,
                                  "frames": 22, "steps": 8, "two_pass": True})
    with pytest.raises(EngineError) as exc:
        validate_video(req, KREA2)
    assert exc.value.code == "capability_unsupported"


def test_refine_hook_wiring():
    assert callable(MINIMAXH3.refine_streams)
    assert KREA2.refine_streams is None       # 未声明家族 = 无钩子（核心按能力位拒请求）


def test_manifest_exposes_two_pass():
    m = manifest()
    fam = m["families"]["minimax_h3"]
    assert fam["capabilities"]["two_pass"] is True
    assert "two_pass" in fam["video_sampling"]
    assert m["capabilities"]["minimax_h3"]["two_pass"] is True
    assert "two_pass" in m["video_request_fields"]
