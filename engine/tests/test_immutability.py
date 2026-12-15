"""运行期不可变校验（`quant/immutability.py`，plan §9 Phase 2 item 2）的 Tier A 测试。

零 GPU、零真实模型：合成 safetensors（8 字节长度前缀 + JSON header + 数据区）验身份/指纹；
进程级校验缓存每例 `reset_registry` 隔离；session 接入用合成路径验捕获 + 重载漂移显式失败。
"""
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pytest

from neolab.errors import EngineError
from neolab.quant.immutability import (IDENTITY_FIELDS, STRONG_FIELDS, CheckpointChanged,
                                       capture_or_verify, content_fingerprint, file_identity,
                                       reset_registry, verify_identity)


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


_HEADER = json.dumps({"w": {"dtype": "I8", "shape": [4], "data_offsets": [0, 4]}}).encode()


def _fake_st(path, data=b"\x00" * 4096, header=_HEADER):
    Path(path).write_bytes(struct.pack("<Q", len(header)) + header + data)
    return Path(path)


# ---------------- 身份 / 指纹 ----------------
def test_file_identity_shape_and_fields(tmp_path):
    p = _fake_st(tmp_path / "m.safetensors")
    ident = file_identity(p)
    assert len(ident) == len(IDENTITY_FIELDS) == 5
    assert all(isinstance(v, int) for v in ident)
    st = p.stat()
    assert ident == tuple(getattr(st, n) for n in IDENTITY_FIELDS)


def test_content_fingerprint_deterministic_and_sha256_sized(tmp_path):
    p = _fake_st(tmp_path / "m.safetensors")
    fp1 = content_fingerprint(p)
    assert fp1 == content_fingerprint(p)
    assert len(fp1) == 64                       # sha256 hex
    assert int(fp1, 16) >= 0                    # 是 hex


def test_fingerprint_detects_data_change(tmp_path):
    p = _fake_st(tmp_path / "m.safetensors")
    fp1 = content_fingerprint(p)
    _fake_st(p, data=b"\x01" * 4096)            # 同 header、异数据
    assert content_fingerprint(p) != fp1


def test_fingerprint_detects_header_change(tmp_path):
    p = _fake_st(tmp_path / "m.safetensors")
    fp1 = content_fingerprint(p)
    other = json.dumps({"z": {"dtype": "F16", "shape": [8], "data_offsets": [0, 8]}}).encode()
    _fake_st(p, header=other)
    assert content_fingerprint(p) != fp1


def test_non_safetensors_fingerprint_raises(tmp_path):
    p = tmp_path / "m.bin"
    p.write_bytes(b"\xff" * 100)                # 坏 header（长度前缀爆表）
    with pytest.raises(ValueError):
        content_fingerprint(p)


# ---------------- verify_identity：强/弱字段语义 ----------------
def test_verify_unchanged_passes(tmp_path):
    p = _fake_st(tmp_path / "m.safetensors")
    ident, fp = file_identity(p), content_fingerprint(p)
    assert verify_identity(p, ident, fp) is None


def test_verify_strong_field_change_raises(tmp_path):
    p = _fake_st(tmp_path / "m.safetensors")
    ident, fp = file_identity(p), content_fingerprint(p)
    bad = list(ident)
    bad[2] = ident[2] + 1                       # st_size（强字段）变
    with pytest.raises(CheckpointChanged) as ei:
        verify_identity(p, tuple(bad), fp)
    assert "st_size" in ei.value.changed_fields
    assert ei.value.content_mismatch is False


def test_verify_ctime_only_change_matching_fingerprint_passes(tmp_path):
    """仅弱字段（ctime）漂 + 内容指纹相符 = 元数据漂移，放行。"""
    p = _fake_st(tmp_path / "m.safetensors")
    ident, fp = file_identity(p), content_fingerprint(p)
    weak = list(ident)
    weak[4] = ident[4] + 1                      # st_ctime_ns（弱字段）变
    assert verify_identity(p, tuple(weak), fp) is None


def test_verify_ctime_only_change_wrong_fingerprint_raises(tmp_path):
    """仅弱字段漂 + 内容指纹不符 = 权重真被改写，失败（content_mismatch）。"""
    p = _fake_st(tmp_path / "m.safetensors")
    ident = file_identity(p)
    weak = list(ident)
    weak[4] = ident[4] + 1
    with pytest.raises(CheckpointChanged) as ei:
        verify_identity(p, tuple(weak), "deadbeef" * 8)
    assert ei.value.content_mismatch is True


def test_verify_no_fingerprint_baseline_ctime_only_passes(tmp_path):
    """无内容基线（非 safetensors，指纹 None）+ 仅弱字段漂 = 无法验内容，放行（只验强身份）。"""
    p = tmp_path / "m.bin"
    p.write_bytes(b"\x00" * 100)
    ident = file_identity(p)
    weak = list(ident)
    weak[4] = ident[4] + 1
    assert verify_identity(p, tuple(weak), None) is None


# ---------------- capture_or_verify：首次捕获、重载校验 ----------------
def test_capture_first_then_verify_unchanged(tmp_path):
    p = _fake_st(tmp_path / "m.safetensors")
    ident, fp = capture_or_verify(p)
    assert len(ident) == 5 and fp is not None
    ident2, fp2 = capture_or_verify(p)          # 重载、文件未动
    assert ident2 == ident and fp2 == fp


def test_capture_detects_file_replaced(tmp_path):
    p = _fake_st(tmp_path / "m.safetensors")
    capture_or_verify(p)
    p.write_bytes(b"\x01" * 8192)               # 被换/被写（size 变 = 强字段漂）
    with pytest.raises(CheckpointChanged):
        capture_or_verify(p)


def test_capture_non_safetensors_identity_only(tmp_path):
    p = tmp_path / "m.bin"
    p.write_bytes(b"\x00" * 100)
    ident, fp = capture_or_verify(p)
    assert len(ident) == 5 and fp is None       # 只验强身份
    ident2, fp2 = capture_or_verify(p)          # 重载仍放行
    assert ident2 == ident and fp2 is None


# ---------------- session 接入：_capture_identities ----------------
def _session():
    from neolab.core.session import EngineSession
    s = EngineSession(device="cpu")
    s.info = {}
    s.perf = None
    return s


def test_session_capture_records_identities(tmp_path):
    s = _session()
    p = _fake_st(tmp_path / "dit.safetensors")
    s._capture_identities({"dit": p, "te": None}, ("dit", "te"))
    rec = s.info["model_identities"]["dit"]
    assert len(rec["identity"]) == 5 and rec["fingerprint"] is not None
    assert "te" not in s.info["model_identities"]      # 无路径的角色跳过


def test_session_capture_raises_checkpoint_changed_on_reload(tmp_path):
    s = _session()
    p = _fake_st(tmp_path / "dit.safetensors")
    s._capture_identities({"dit": p}, ("dit",))        # 首次装载：捕获
    p.write_bytes(b"\x02" * 9999)                      # 同进程内文件被换
    with pytest.raises(EngineError) as ei:
        s._capture_identities({"dit": p}, ("dit",))    # 重载：校验漂移
    assert ei.value.code == "checkpoint_changed"
    assert ei.value.details["role"] == "dit"
    assert ei.value.details["changed_fields"]         # 落了漂移字段