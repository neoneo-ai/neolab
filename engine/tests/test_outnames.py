"""产物命名判据（outnames + schema.out_name，2026-12-23）：默认名带时间戳、显式名优先、
撞名递增、显式名只收纯文件名——同名不再覆盖。

背景：缺省 seed=0 时同 seed 同几何 = 同名，实测五发视频落进同一个 mp4 只剩最后一发。
纯函数判据（tmp_path 注入），零 GPU、零真实系统读。
"""
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pytest

from neolab.core.outnames import artifact_path, artifact_stamp, unique_artifact_path
from neolab.core.schema import GenerateRequest, VideoRequest, check_out_name
from neolab.families.base import EngineError


def test_stamp_format_local_time():
    # 秒精度、无冒号（Windows 文件名不收冒号）
    assert artifact_stamp(datetime(2026, 12, 23, 16, 19, 29)) == "20261223-161929"
    assert artifact_stamp(datetime(2026, 1, 2, 3, 4, 5)) == "20260102-030405"


def test_stamp_defaults_to_now():
    # 缺省取当前本地时间（格式同口径）
    assert len(artifact_stamp()) == len("20261223-161929")


def test_free_name_returned_unchanged(tmp_path):
    p = tmp_path / "engine_x_832x480x124_0_20261223-161929.mp4"
    assert unique_artifact_path(p) == p


def test_taken_name_increments_before_suffix(tmp_path):
    p = tmp_path / "engine_x_832x480x124_0_20261223-161929.mp4"
    p.write_bytes(b"x")
    assert unique_artifact_path(p).name == "engine_x_832x480x124_0_20261223-161929_2.mp4"
    (tmp_path / "engine_x_832x480x124_0_20261223-161929_2.mp4").write_bytes(b"x")
    assert unique_artifact_path(p).name == "engine_x_832x480x124_0_20261223-161929_3.mp4"


def test_png_suffix_preserved(tmp_path):
    p = tmp_path / "a.png"
    p.write_bytes(b"x")
    got = unique_artifact_path(p)
    assert got.name == "a_2.png"
    assert got.suffix == ".png"


# ---------------- 显式 out_name（用户口径：文件名可由参数指定，缺省走默认名） ----------------
def test_artifact_path_default_when_out_name_empty(tmp_path):
    default = "engine_x_832x480x124_0_20261223-161929.mp4"
    assert artifact_path(tmp_path, "", default).name == default
    assert artifact_path(tmp_path, None, default).name == default
    assert artifact_path(tmp_path, "   ", default).name == default


def test_artifact_path_explicit_name(tmp_path):
    default = "engine_x_832x480x124_0_20261223-161929.mp4"
    # 带扩展名原样用
    assert artifact_path(tmp_path, "my clip.mp4", default).name == "my clip.mp4"
    # 缺扩展名 → 补默认名的扩展名
    assert artifact_path(tmp_path, "my_clip", default).name == "my_clip.mp4"
    # 落在产物根下（平铺，不带路径语义）
    assert artifact_path(tmp_path, "my_clip.mp4", default).parent == Path(tmp_path)


def test_artifact_path_explicit_taken_increments(tmp_path):
    default = "engine_x_832x480x124_0_20261223-161929.mp4"
    (tmp_path / "my_clip.mp4").write_bytes(b"x")
    assert artifact_path(tmp_path, "my_clip", default).name == "my_clip_2.mp4"


def test_check_out_name_rejects_paths(tmp_path):
    req = GenerateRequest(prompt="p")
    req.out_name = "my_clip.mp4"
    check_out_name(req)                      # 纯文件名不抬
    for bad in ["a/b.mp4", "a\\b.mp4", "C:x.mp4", "..", ".", "/abs.mp4", "sub\\x"]:
        req_bad = GenerateRequest(prompt="p")
        req_bad.out_name = bad
        with pytest.raises(EngineError) as ei:
            check_out_name(req_bad)
        assert ei.value.code == "request_invalid"


def test_out_name_is_request_field_both_kinds():
    # 两个契约都认 out_name（from_dict 未知字段显式拒的对面：这里是已知字段）
    img = GenerateRequest.from_dict({"prompt": "p", "out_name": "a.png"})
    assert img.out_name == "a.png"
    vid = VideoRequest.from_dict({"prompt": "p", "out_name": "b.mp4"})
    assert vid.out_name == "b.mp4"
    assert img.to_dict()["out_name"] == "a.png"     # 出处内嵌随请求走（--from 重放保名）