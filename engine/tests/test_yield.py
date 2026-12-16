"""闲置让卡（serve 弹性）判据 —— Tier A 纯逻辑，无 GPU。

借 FreeVideo §4 的三条纪律逐条钉住（plan §4.7 落点）：
  · 无读数不持有 —— 读不到卡 = 立即让（gpu_unreadable）；
  · baseline 在持有开始时刻取 —— 判据吃 baseline/当前差，缺读数不猜；
  · 让完必实测 —— 平台（3 s 停止上涨）= recovered True；封顶（20 s）或读不到 =
    recovered False，按最新读数落账，永不虚构。
判据顺序 = 严重度（FreeVideo §4.3）：gpu_unreadable > idle > other_program_gpu > host_memory_low。
"""
import time
from types import SimpleNamespace

import pytest

from neolab.core.api import EngineAPI, yield_knob_float
from neolab.core.session import EngineSession, YIELD_LEDGER_CAP, yield_trigger
from neolab.families.base import EngineError


@pytest.fixture(autouse=True)
def _clean_yield_env(monkeypatch):
    """旋钮只走参数、不再读 env：这里把可能串味的旧 env 全清（回归护栏 —— 若哪天
    又去读 env，缺省值仍由测试掌控）。"""
    for name in ("NEO_YIELD", "NEO_YIELD_IDLE_S", "NEO_YIELD_OTHER_MIB", "NEO_YIELD_POLL_S"):
        monkeypatch.delenv(name, raising=False)


# ---------------- yield_trigger 纯判据 ----------------

CALM = dict(readable=True, idle_seconds=1.0, idle_limit_s=300.0,
            baseline_free_mib=10_000, current_free_mib=10_000,
            other_growth_mib=512, host_available_mib=50_000, host_floor_mib=4_096)


def test_trigger_calm_holds():
    assert yield_trigger(**CALM) is None


def test_trigger_unreadable_holds_nothing():
    # 无读数不持有：读不到就放，且优先于一切其他判据
    assert yield_trigger(**{**CALM, "readable": False}) == "gpu_unreadable"
    assert yield_trigger(**{**CALM, "readable": False, "idle_seconds": 9_999}) == "gpu_unreadable"


def test_trigger_idle_fires_at_limit_and_off_below_zero():
    assert yield_trigger(**{**CALM, "idle_seconds": 300.0}) == "idle"
    assert yield_trigger(**{**CALM, "idle_seconds": 301.0}) == "idle"
    assert yield_trigger(**{**CALM, "idle_seconds": 299.9}) is None
    # idle_limit_s <= 0 = 不看闲置（FreeVideo keeps_idle 式：只按压力让）
    assert yield_trigger(**{**CALM, "idle_limit_s": 0, "idle_seconds": 99_999}) is None


def test_trigger_other_growth_fires_at_threshold():
    # baseline 在持有开始时刻取；卡上的下降 = 别家拿走的（闲置引擎不分配）
    assert yield_trigger(**{**CALM, "current_free_mib": 9_488}) == "other_program_gpu"   # 差 512
    assert yield_trigger(**{**CALM, "current_free_mib": 9_489}) is None                 # 差 511
    # 读数缺失 = 该条不判，不猜不误让
    assert yield_trigger(**{**CALM, "baseline_free_mib": None}) is None
    assert yield_trigger(**{**CALM, "current_free_mib": None}) is None


def test_trigger_host_memory_low_fires_below_floor():
    assert yield_trigger(**{**CALM, "host_available_mib": 4_095}) == "host_memory_low"
    assert yield_trigger(**{**CALM, "host_available_mib": None}) is None  # 读不到不判


def test_trigger_order_is_severity():
    # 同时命中多条：unreadable > idle > other_program_gpu > host_memory_low
    assert yield_trigger(**{**CALM, "readable": False, "idle_seconds": 999}) == "gpu_unreadable"
    assert yield_trigger(**{**CALM, "idle_seconds": 999, "current_free_mib": 1_000,
                          "host_available_mib": 0}) == "idle"
    assert yield_trigger(**{**CALM, "idle_limit_s": 0, "current_free_mib": 1_000,
                          "host_available_mib": 0}) == "other_program_gpu"


# ---------------- EngineSession.yield_release（阶梯 + 让完必实测） ----------------

def _fake_clock():
    """假钟：sleep 推进时间，monotonic 读假钟 —— 判据无真等待。"""
    box = {"t": 0.0}
    return (lambda: box["t"]), (lambda s: box.__setitem__("t", box["t"] + s))


def test_yield_release_ladder_and_measurement():
    s = EngineSession(device="cpu")
    s.free_vram_mib = lambda: 1_000                      # 让卡前读数（实例影子）
    s.info = {"residency": {"te": "vram"}}
    calls = []

    def fake_keep(role, want):
        calls.append((role, want))
        return "off", 2 ** 30, False
    s.keep_role = fake_keep
    monotonic, sleep = _fake_clock()
    entry = s.yield_release("idle", sleep=sleep, monotonic=monotonic,
                            free_reader=lambda: 12_345)  # 让完平台在 12_345
    assert calls == [("te", "off")]                      # 阶梯第一步：驻留角色先落 off
    assert entry["reason"] == "idle"
    assert entry["recovered"] is True                    # 读数停止上涨 3 s = 平台
    assert entry["free_mib_after"] == 12_345
    assert entry["freed_mib"] == 12_345 - 1_000
    assert entry["demoted"]["te"]["mode"] == "off"
    assert s.info == {}                                  # 阶梯第二步：全放（unload）
    assert s.yield_ledger[-1] is entry


def test_yield_release_cap_without_plateau_is_not_recovered():
    s = EngineSession(device="cpu")
    s.free_vram_mib = lambda: 1_000
    monotonic, sleep = _fake_clock()
    counter = {"n": 0}

    def rising_reader():
        counter["n"] += 1
        return 1_000 + counter["n"] * 100                # 一直涨（别家扣着 / 还在放）
    entry = s.yield_release("idle", sleep=sleep, monotonic=monotonic, free_reader=rising_reader)
    assert entry["recovered"] is False                   # 20 s 封顶 = 按最新读数落账，不虚构
    assert entry["free_mib_after"] == 1_000 + counter["n"] * 100


def test_yield_release_unreadable_after_release_is_not_recovered():
    s = EngineSession(device="cpu")
    s.free_vram_mib = lambda: 1_000
    monotonic, sleep = _fake_clock()

    def bad_reader():
        raise RuntimeError("driver gone")
    entry = s.yield_release("gpu_unreadable", sleep=sleep, monotonic=monotonic,
                            free_reader=bad_reader)
    assert entry["recovered"] is False
    assert entry["free_mib_after"] is None


def test_yield_release_ledger_capped():
    s = EngineSession(device="cpu")
    s.free_vram_mib = lambda: 1_000
    s.yield_ledger.extend({"at": i, "reason": "old"} for i in range(YIELD_LEDGER_CAP + 5))
    monotonic, sleep = _fake_clock()
    entry = s.yield_release("idle", sleep=sleep, monotonic=monotonic, free_reader=lambda: 5_000)
    assert len(s.yield_ledger) == YIELD_LEDGER_CAP
    assert s.yield_ledger[-1] is entry                   # 保留最近 N 条（FreeVideo 同数）


def test_yield_state_survives_unload_and_feeds_status():
    s = EngineSession(device="cpu")
    s.free_vram_mib = lambda: 1_000
    monotonic, sleep = _fake_clock()
    s.yield_release("idle", sleep=sleep, monotonic=monotonic, free_reader=lambda: 9_000)
    s.unload()                                           # unload 清 info —— 让卡账不清
    assert s.yield_state()["count"] == 1
    assert s.yield_state()["last"]["reason"] == "idle"
    assert s.status()["yield"]["count"] == 1             # health 透出同一本账


# ---------------- EngineAPI 观察循环（假 store / 假 session） ----------------

def _wait(predicate, timeout=2.0, step=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def _make_api(session_info=None, free=10_000, jobs=None, cuda=True, host=None):
    store = SimpleNamespace(jobs=dict(jobs or {}))
    released = []
    session = SimpleNamespace(
        device="cuda" if cuda else "cpu",
        info=dict(session_info or {}),
        yield_ledger=[],
        cuda=lambda: cuda,
        free_vram_mib=lambda: free,
        _host_ram_snapshot=lambda: host,
        status=lambda: {"yield": {"count": len(session.yield_ledger)}},
        yield_release=lambda reason: released.append(reason) or {"reason": reason},
    )
    api = EngineAPI(device="cuda", session=session, store=store)  # type: ignore[arg-type]
    return api, store, session, released


def test_watch_idle_yields_after_hold(monkeypatch):
    api, _, session, released = _make_api(session_info={"resident_bytes": {"te": 1}})
    thread = api.start_yield_watch(idle_limit_s=0.05, poll_s=0.01)
    try:
        assert thread is not None and thread.is_alive()
        assert _wait(lambda: released), f"idle yield not fired: {released}"
        assert released == ["idle"]
    finally:
        api.stop_yield_watch()


def test_watch_defers_while_job_active(monkeypatch):
    job = SimpleNamespace(status="running")
    api, store, session, released = _make_api(session_info={"resident_bytes": {"te": 1}},
                                              jobs={"j1": job})
    api.start_yield_watch(idle_limit_s=0.05, poll_s=0.01)
    try:
        time.sleep(0.15)
        assert released == []                            # 作业在飞：不让卡
        job.status = "succeeded"                         # 排空 → 持有开始 → 闲置让卡
        assert _wait(lambda: released)
        assert released == ["idle"]
    finally:
        api.stop_yield_watch()


def test_watch_other_program_growth_yields(monkeypatch):
    free_box = {"v": 10_000}
    api, _, session, released = _make_api(session_info={"resident_bytes": {"te": 1}})
    session.free_vram_mib = lambda: free_box["v"]
    api.start_yield_watch(idle_limit_s=3_600, poll_s=0.01)   # 闲置很远，只有压力能让
    try:
        time.sleep(0.05)                                   # 让持有开始（baseline=10_000）
        free_box["v"] = 9_000                              # 别家拿了 1 GiB
        assert _wait(lambda: released)
        assert released == ["other_program_gpu"]
    finally:
        api.stop_yield_watch()


def test_watch_unreadable_card_yields_immediately(monkeypatch):
    api, _, session, released = _make_api(session_info={"resident_bytes": {"te": 1}})
    session.free_vram_mib = lambda: (_ for _ in ()).throw(RuntimeError("driver gone"))
    api.start_yield_watch(idle_limit_s=3_600, poll_s=0.01)
    try:
        assert _wait(lambda: released)
        assert released == ["gpu_unreadable"]              # 无读数不持有
    finally:
        api.stop_yield_watch()


def test_watch_host_memory_low_yields(monkeypatch):
    api, _, session, released = _make_api(
        session_info={"resident_bytes": {"te": 1}},
        host={"physical_free_mib": 2_000, "total_physical_mib": 96_000})
    api.start_yield_watch(idle_limit_s=3_600, poll_s=0.01)
    try:
        assert _wait(lambda: released)
        assert released == ["host_memory_low"]             # 底线 max(4096, 5%×96G)=4800 > 2000
    finally:
        api.stop_yield_watch()


def test_watch_no_residency_no_yield(monkeypatch):
    api, _, session, released = _make_api(session_info={})  # 没驻留：没卡可让
    api.start_yield_watch(idle_limit_s=0.05, poll_s=0.01)
    try:
        time.sleep(0.15)
        assert released == []
    finally:
        api.stop_yield_watch()


def test_watch_disabled_and_invalid_knobs():
    api, _, _, _ = _make_api(session_info={"resident_bytes": {"te": 1}})
    assert api.start_yield_watch(enabled=False) is None     # 显式关（`--yield off`）
    with pytest.raises(EngineError) as exc:
        api.start_yield_watch(idle_limit_s="abc")
    assert exc.value.code == "yield_knob_invalid"           # 非法旋钮显式失败，不静默
    with pytest.raises(EngineError):
        api.start_yield_watch(idle_limit_s=-1.0)
    with pytest.raises(EngineError):
        api.start_yield_watch(poll_s=0.0)
    assert api.start_yield_watch(idle_limit_s=30.0) is not None
    api.stop_yield_watch()


def test_watch_non_cuda_device_does_not_start(monkeypatch):
    api, _, _, _ = _make_api(session_info={"resident_bytes": {"te": 1}}, cuda=False)
    assert api.start_yield_watch() is None                  # 卡上没有可让的东西就不起


def test_yield_knobs_default_and_override():
    assert yield_knob_float(None, "idle_limit_s", 300.0) == 300.0      # 不给 = 缺省
    assert yield_knob_float(30.0, "idle_limit_s", 300.0) == 30.0       # 显式参数赢
    assert yield_knob_float("0", "idle_limit_s", 300.0) == 0.0         # 0 = 不看闲置（合法）
    with pytest.raises(EngineError):
        yield_knob_float("abc", "idle_limit_s", 300.0)


def test_health_exposes_yield_watch_knobs():
    """health 的 `yield_watch` = 当前生效口径（没起观察 = null）—— 参数生效没生效从这里读。"""
    api, _, _, _ = _make_api(session_info={"resident_bytes": {"te": 1}})
    assert api.health()["yield_watch"] is None                       # 还没起
    api.start_yield_watch(idle_limit_s=42.0, other_growth_mib=99.0, poll_s=0.5)
    try:
        knobs = api.health()["yield_watch"]
        assert knobs == {"idle_limit_s": 42.0, "other_growth_mib": 99.0, "poll_s": 0.5}
        api.start_yield_watch(enabled=False)                          # 关 = 不改口径也不起线程
        assert api.health()["yield_watch"]["idle_limit_s"] == 42.0
    finally:
        api.stop_yield_watch()


def test_health_exposes_yield_ledger():
    s = EngineSession(device="cpu")
    s.yield_ledger.append({"at": 1.0, "reason": "idle", "recovered": True})
    api = EngineAPI(device="cuda", session=s, store=SimpleNamespace(jobs={}))
    health = api.health()
    assert health["session"]["yield"]["count"] == 1
    assert health["session"]["yield"]["last"]["reason"] == "idle"