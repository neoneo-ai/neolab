"""宿主 RAM 进决策（`session._host_ram_check`，plan §9 Phase 2 / D4）的 Tier A 测试。

零 GPU、零真实系统读：monkeypatch `_host_ram_snapshot` 注入合成宿主读数，复现 D4 两级语义
（硬底 `host_ram_insufficient` 显式失败 / 紧 advisory 只落账）与 `stream_decisions` 判据落账。
"""
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pytest

from neolab.core.session import HOST_FLOOR_MIN_MIB, HOST_FLOOR_PCT, EngineSession
from neolab.errors import EngineError

GIB = 1024  # MiB


def _session(phys, total=96 * GIB, commit=None, role="dit", mode="block_stream",
             snapshot=None):
    s = EngineSession(device="cpu")
    s.info = {"stream_decisions": {role: {"mode": mode}}}
    s.perf = None
    if snapshot is not None:
        s._host_ram_snapshot = lambda: snapshot
    else:
        s._host_ram_snapshot = lambda: {
            "physical_free_mib": phys,
            "commit_free_mib": commit if commit is not None else phys,
            "total_physical_mib": total}
    return s


# ---------------- D4 硬底：pageable 也放不下 = 显式失败 ----------------
def test_hard_floor_raises_host_ram_insufficient():
    # 可用 10 GiB < 模型 20 GiB → pageable 放不下 → 显式失败（不静默 OOM）
    s = _session(phys=10 * GIB)
    with pytest.raises(EngineError) as ei:
        s._host_ram_check(20 * GIB, "dit", enforce=True)
    assert ei.value.code == "host_ram_insufficient"
    assert ei.value.details["role"] == "dit"
    assert ei.value.details["physical_free_mib"] == 10 * GIB
    assert ei.value.details["est_mib"] == 20 * GIB


def test_enforce_false_preview_does_not_raise():
    """plan 预览（enforce=False）：硬底也不抬错，只回 fail 判读。"""
    s = _session(phys=10 * GIB)
    out = s._host_ram_check(20 * GIB, "dit", enforce=False)
    assert out["fail"] is True
    assert out["physical_free_mib"] == 10 * GIB


# ---------------- advisory：放得下但挤系统余量 = 只落账不拒 ----------------
def test_tight_is_advisory_not_raise():
    # 可用 22 GiB ≥ 模型 20 GiB（放得下），但 headroom 2 GiB < 底线 5%×96G≈4.8 GiB → 紧
    s = _session(phys=22 * GIB, total=96 * GIB)
    out = s._host_ram_check(20 * GIB, "dit", enforce=True)   # 不抬
    assert out["fail"] is False and out["tight"] is True
    rec = s.info["stream_decisions"]["dit"]
    assert rec["host_tight"] is True and rec["host_fail"] is False


def test_roomy_host_is_quiet():
    s = _session(phys=40 * GIB, total=96 * GIB)
    out = s._host_ram_check(20 * GIB, "dit", enforce=True)
    assert out["fail"] is False and out["tight"] is False
    assert s.info["stream_decisions"]["dit"]["host_tight"] is False


# ---------------- 底线口径：max(4 GiB, 5%×总量) ----------------
def test_floor_uses_pct_of_total_when_large():
    # 总量 200 GiB → 5% = 10 GiB > 固定 4 GiB；headroom 落在两者之间即判紧
    s = _session(phys=28 * GIB, total=200 * GIB)   # est 20 GiB → headroom 8 GiB < 10 GiB 底线
    out = s._host_ram_check(20 * GIB, "dit", enforce=True)
    assert out["tight"] is True
    assert s.info["stream_decisions"]["dit"]["host_floor_mib"] == int(HOST_FLOOR_PCT * 200 * GIB)


def test_floor_min_when_total_unknown():
    s = _session(phys=22 * GIB, total=0)           # 总量读不到 → 底线退固定 4 GiB
    # headroom = 22-20 = 2 GiB < 4 GiB → 紧
    out = s._host_ram_check(20 * GIB, "dit", enforce=True)
    assert out["tight"] is True
    assert s.info["stream_decisions"]["dit"]["host_floor_mib"] == HOST_FLOOR_MIN_MIB


# ---------------- 读数缺失 = 不阻断（同 pin 口径：不猜、不误拒） ----------------
def test_snapshot_unreadable_skips_check():
    s = _session(phys=None, snapshot={"physical_free_mib": None, "commit_free_mib": None,
                                      "total_physical_mib": None})
    assert s._host_ram_check(20 * GIB, "dit", enforce=True) is None


def test_host_ram_snapshot_swallows_read_failure(monkeypatch):
    """`_host_ram_snapshot` 内部吞读数失败 = 返 None（不抛、不阻断决策）。"""
    def boom():
        raise OSError("no host stats")
    monkeypatch.setattr("neolab.core.vram_telemetry.read_pin_limits", boom)
    s = EngineSession(device="cpu")
    assert s._host_ram_snapshot() is None
    # 快照 None → check 放行（不阻断）
    s.info = {"stream_decisions": {"dit": {}}}
    s.perf = None
    assert s._host_ram_check(20 * GIB, "dit", enforce=True) is None


def test_est_unknown_skips_check():
    s = _session(phys=40 * GIB)
    assert s._host_ram_check(None, "dit", enforce=True) is None   # 体积读不到 = 不阻断


# ---------------- 判据落账（stream_decisions 同构） ----------------
def test_check_records_host_inputs_into_stream_decisions():
    s = _session(phys=30 * GIB, total=96 * GIB)
    s._host_ram_check(20 * GIB, "dit", enforce=True)
    rec = s.info["stream_decisions"]["dit"]
    assert rec["host_physical_free_mib"] == 30 * GIB
    assert rec["host_headroom_mib"] == 10 * GIB
    assert rec["host_floor_mib"] == int(HOST_FLOOR_PCT * 96 * GIB)
    assert "host_tight" in rec and "host_fail" in rec


def test_check_without_decision_entry_does_not_crash():
    """角色不在 stream_decisions（如 est-failed 档）= 判据无处落，但准入照常。"""
    s = EngineSession(device="cpu")
    s.info = {"stream_decisions": {}}
    s.perf = None
    s._host_ram_snapshot = lambda: {"physical_free_mib": 10 * GIB, "commit_free_mib": 10 * GIB,
                                    "total_physical_mib": 96 * GIB}
    with pytest.raises(EngineError):
        s._host_ram_check(20 * GIB, "dit", enforce=True)


def test_perf_line_on_tight():
    s = _session(phys=22 * GIB, total=96 * GIB)   # headroom 2 GiB < floor ~4.8 GiB → 紧
    strats = []
    s.perf = types.SimpleNamespace(strategy=lambda name, **kw: strats.append((name, kw)))
    s._host_ram_check(20 * GIB, "dit", enforce=True)
    lines = [kw for n, kw in strats if n == "host_ram"]
    assert len(lines) == 1
    assert lines[0]["tight"] is True and "fail" not in lines[0]


def test_no_perf_line_when_roomy():
    s = _session(phys=40 * GIB, total=96 * GIB)   # headroom 20 GiB ≫ floor → 不紧不fail
    strats = []
    s.perf = types.SimpleNamespace(strategy=lambda name, **kw: strats.append((name, kw)))
    s._host_ram_check(20 * GIB, "dit", enforce=True)
    assert not [1 for n, _ in strats if n == "host_ram"]

# ---------------- D4 闸：让卡复测（yield-then-recheck） ----------------
def test_gate_yields_resident_then_raises_when_still_short():
    """硬底判失败 + 会话有驻留角色 → 先让卡再复测；仍不足才显式失败。"""
    s = _session(phys=10 * GIB)
    s.info["residency"] = {"dit": {"mode": "vram"}}
    released: list = []
    s.yield_release = lambda reason, **kw: released.append(reason) or {}
    with pytest.raises(EngineError) as ei:
        s._host_ram_gate(20 * GIB, "dit")
    assert ei.value.code == "host_ram_insufficient"
    assert released == ["host_ram_gate"]


def test_gate_passes_after_yield_frees_ram():
    """让卡后宿主内存回够 → 闸放行（不显式失败）。"""
    s = _session(phys=10 * GIB)
    s.info["residency"] = {"dit": {"mode": "vram"}}
    reads = {"n": 0}

    def _snap():
        reads["n"] += 1
        free = 10 * GIB if reads["n"] == 1 else 30 * GIB
        return {"physical_free_mib": free, "commit_free_mib": free,
                "total_physical_mib": 96 * GIB}

    s._host_ram_snapshot = _snap
    released: list = []
    s.yield_release = lambda reason, **kw: released.append(reason) or {}
    s._host_ram_gate(20 * GIB, "dit")  # 不抬错
    assert released == ["host_ram_gate"]


def test_gate_no_resident_does_not_yield():
    """无驻留角色不让卡白等（直接显式失败）。"""
    s = _session(phys=10 * GIB)
    released: list = []
    s.yield_release = lambda reason, **kw: released.append(reason) or {}
    with pytest.raises(EngineError):
        s._host_ram_gate(20 * GIB, "dit")
    assert released == []
