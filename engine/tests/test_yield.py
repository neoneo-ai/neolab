"""闲置让卡（serve 弹性）判据 —— Tier A 纯逻辑，无 GPU。

借 FreeVideo §4 的三条纪律逐条钉住（plan §4.7 落点）：
  · 无读数不持有 —— 读不到卡 = 立即让（gpu_unreadable）；
  · baseline 在持有开始时刻取 —— 判据吃 baseline/当前差，缺读数不猜；
  · 让完必实测 —— 平台（3 s 停止上涨）= recovered True；封顶（20 s）或读不到 =
    recovered False，按最新读数落账，永不虚构。
判据顺序 = 严重度（FreeVideo §4.3）：gpu_unreadable > idle > other_program_gpu > ram_low。
"""
import time
from types import SimpleNamespace

import pytest

from neolab.core.api import (EngineAPI, DEFAULT_YIELD_IDLE_S, DEFAULT_YIELD_OTHER_MIB,
                             DEFAULT_YIELD_POLL_S, yield_knob_float)
from neolab.core.session import EngineSession, YIELD_LEDGER_CAP, yield_trigger
from neolab.families.base import EngineError


def test_idle_default_is_interactive_scale():
    """闲置缺省是**实测收下来的**，不是随手给的数（2026-12-16）。

    实测：引擎闲置持有时同机 LLM 掉到 3.97 tok/s（TTFT 14.4 s），让卡后回到
    61.56 tok/s（TTFT 0.33 s），空会话基线 94.69 tok/s —— 争的是**宿主内存**。
    300 s 等于「让卡之前先饿三分钟」，故收成 60 s；要更积极/保守由 `--yield-idle-s` 定。
    钉住这个数：改它要连证据一起改（别悄悄漂回 300）。
    """
    assert DEFAULT_YIELD_IDLE_S == 60.0
    assert DEFAULT_YIELD_POLL_S == 1.0
    assert DEFAULT_YIELD_OTHER_MIB > 0


@pytest.fixture(autouse=True)
def _clean_yield_env(monkeypatch):
    """旋钮只走参数、不再读 env：这里把可能串味的旧 env 全清（回归护栏 —— 若哪天
    又去读 env，缺省值仍由测试掌控）。"""
    for name in ("NEO_YIELD", "NEO_YIELD_IDLE_S", "NEO_YIELD_OTHER_MIB", "NEO_YIELD_POLL_S"):
        monkeypatch.delenv(name, raising=False)


# ---------------- yield_trigger 纯判据 ----------------

CALM = dict(readable=True, idle_seconds=1.0, idle_limit_s=300.0,
            baseline_free_mib=10_000, current_free_mib=10_000,
            other_growth_mib=512, ram_available_mib=50_000, ram_floor_mib=4_096)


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


def test_trigger_ram_low_fires_below_floor():
    assert yield_trigger(**{**CALM, "ram_available_mib": 4_095}) == "ram_low"
    assert yield_trigger(**{**CALM, "ram_available_mib": None}) is None  # 读不到不判


def test_trigger_order_is_severity():
    # 同时命中多条：unreadable > idle > other_program_gpu > ram_low
    assert yield_trigger(**{**CALM, "readable": False, "idle_seconds": 999}) == "gpu_unreadable"
    assert yield_trigger(**{**CALM, "idle_seconds": 999, "current_free_mib": 1_000,
                          "ram_available_mib": 0}) == "idle"
    assert yield_trigger(**{**CALM, "idle_limit_s": 0, "current_free_mib": 1_000,
                          "ram_available_mib": 0}) == "other_program_gpu"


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
                            vram_reader=lambda: 12_345)  # 让完平台在 12_345
    assert calls == [("te", "off")]                      # 阶梯第一步：驻留角色先落 off
    assert entry["reason"] == "idle"
    assert entry["vram_recovered"] is True                    # 读数停止上涨 3 s = 平台
    assert entry["vram_free_mib_after"] == 12_345
    assert entry["vram_freed_mib"] == 12_345 - 1_000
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
    entry = s.yield_release("idle", sleep=sleep, monotonic=monotonic, vram_reader=rising_reader)
    assert entry["vram_recovered"] is False                   # 20 s 封顶 = 按最新读数落账，不虚构
    assert entry["vram_free_mib_after"] == 1_000 + counter["n"] * 100


def test_yield_release_unreadable_after_release_is_not_recovered():
    s = EngineSession(device="cpu")
    s.free_vram_mib = lambda: 1_000
    monotonic, sleep = _fake_clock()

    def bad_reader():
        raise RuntimeError("driver gone")
    entry = s.yield_release("gpu_unreadable", sleep=sleep, monotonic=monotonic,
                            vram_reader=bad_reader)
    assert entry["vram_recovered"] is False
    assert entry["vram_free_mib_after"] is None


def test_yield_release_ledger_capped():
    s = EngineSession(device="cpu")
    s.free_vram_mib = lambda: 1_000
    s.yield_ledger.extend({"at": i, "reason": "old"} for i in range(YIELD_LEDGER_CAP + 5))
    monotonic, sleep = _fake_clock()
    entry = s.yield_release("idle", sleep=sleep, monotonic=monotonic, vram_reader=lambda: 5_000)
    assert len(s.yield_ledger) == YIELD_LEDGER_CAP
    assert s.yield_ledger[-1] is entry                   # 保留最近 N 条（FreeVideo 同数）


# ---------------- 两轴同测（显存 + 宿主内存） ----------------
# 实测（2026-12-16）：同机争用卡在**宿主内存**上 —— 显存空着 21 GiB 而 LLM 仍 3.97 tok/s，
# 让卡后回到 61.56。所以让卡账两轴都记，且**只还一轴不假装两轴都好**。

def test_yield_release_records_both_axes_when_both_recover():
    s = EngineSession(device="cpu")
    s.free_vram_mib = lambda: 1_000                      # 让卡前显存读数
    s.info = {"residency": {"te": "vram"}}
    monotonic, sleep = _fake_clock()
    ram_calls = {"n": 0}

    def ram_reader():
        ram_calls["n"] += 1
        # 第一次 = 让卡前读数（19_300），之后 = 让完读数（20_000）平台
        return 19_300 if ram_calls["n"] == 1 else 20_000

    entry = s.yield_release("idle", sleep=sleep, monotonic=monotonic,
                            vram_reader=lambda: 5_000,   # 显存平台在 5_000
                            ram_reader=ram_reader)
    assert entry["vram_recovered"] is True
    assert entry["ram_recovered"] is True
    assert entry["vram_free_mib_after"] == 5_000
    assert entry["vram_freed_mib"] == 4_000                   # 显存轴：后 − 前
    assert entry["ram_free_mib_after"] == 20_000
    assert entry["ram_freed_mib"] == 700                # 内存轴：后 − 前（同一读者口径）
    assert entry["seconds"] < 20.0                      # 两轴都平台 → 提前收口，不空等到封顶


def test_yield_release_one_axis_stuck_is_recorded_per_axis():
    """显存还回来了、内存还在涨 —— 两轴各记各的，不互相冒充。"""
    s = EngineSession(device="cpu")
    s.free_vram_mib = lambda: 1_000
    monotonic, sleep = _fake_clock()
    counter = {"n": 0}

    def rising_ram():
        counter["n"] += 1
        return 20_000 + counter["n"] * 100               # 内存一直涨（别家还在放）

    entry = s.yield_release("idle", sleep=sleep, monotonic=monotonic,
                            vram_reader=lambda: 5_000, ram_reader=rising_ram)
    assert entry["vram_recovered"] is True                    # 显存平台 = 真
    assert entry["ram_recovered"] is False              # 内存没平台 = 如实 False
    assert entry["vram_free_mib_after"] == 5_000
    assert entry["ram_free_mib_after"] == 20_000 + counter["n"] * 100
    assert entry["seconds"] >= 20.0                      # 两轴都平台才收口 → 跑到封顶


def test_yield_release_ram_unreadable_does_not_block_vram_axis():
    """内存读数炸了不拦显存轴（两轴独立，读不到各自如实记）。"""
    s = EngineSession(device="cpu")
    s.free_vram_mib = lambda: 1_000
    monotonic, sleep = _fake_clock()

    def bad_ram():
        raise RuntimeError("no ram readings")

    entry = s.yield_release("idle", sleep=sleep, monotonic=monotonic,
                            vram_reader=lambda: 5_000, ram_reader=bad_ram)
    assert entry["vram_recovered"] is True
    assert entry["ram_recovered"] is False
    assert entry["ram_free_mib_after"] is None
    assert entry["ram_freed_mib"] is None


def test_yield_release_ram_default_reader_is_used_when_not_injected():
    """不注入 host_reader = 走真宿主读数（缺省口径），账里必有内存轴字段。"""
    s = EngineSession(device="cpu")
    s.free_vram_mib = lambda: 1_000
    s._host_ram_snapshot = lambda: {"physical_free_mib": 30_000, "total_physical_mib": 96_000}
    monotonic, sleep = _fake_clock()
    entry = s.yield_release("idle", sleep=sleep, monotonic=monotonic, vram_reader=lambda: 5_000)
    assert "ram_recovered" in entry and "ram_free_mib_after" in entry
    assert entry["ram_free_mib_after"] == 30_000


def test_trigger_matrix_covers_both_capacity_axes():
    """显存轴与内存轴的组合矩阵：任一轴紧都让，两轴都缺读数时按严重度序落一条。"""
    base = dict(readable=True, idle_seconds=1.0, idle_limit_s=0,      # 关闲置：只按压力让
                baseline_free_mib=10_000, current_free_mib=10_000,
                other_growth_mib=512, ram_available_mib=20_000, ram_floor_mib=4_792)
    assert yield_trigger(**base) is None                                # 两轴都松
    assert yield_trigger(**{**base, "current_free_mib": 9_000}) == "other_program_gpu"   # 只显存紧
    assert yield_trigger(**{**base, "ram_available_mib": 4_000}) == "ram_low"   # 只内存紧
    both = {**base, "current_free_mib": 9_000, "ram_available_mib": 4_000}
    assert yield_trigger(**both) == "other_program_gpu"                 # 两轴都紧：显存轴先判（严重度序）
    assert yield_trigger(**{**base, "current_free_mib": None,
                           "ram_available_mib": 4_000}) == "ram_low"            # 显存缺读数不挡内存轴
    assert yield_trigger(**{**base, "current_free_mib": 9_000,
                           "ram_available_mib": None}) == "other_program_gpu"            # 内存缺读数不挡显存轴


def test_yield_state_survives_unload_and_feeds_status():
    s = EngineSession(device="cpu")
    s.free_vram_mib = lambda: 1_000
    monotonic, sleep = _fake_clock()
    s.yield_release("idle", sleep=sleep, monotonic=monotonic, vram_reader=lambda: 9_000)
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


def test_watch_ram_low_yields(monkeypatch):
    api, _, session, released = _make_api(
        session_info={"resident_bytes": {"te": 1}},
        host={"physical_free_mib": 2_000, "total_physical_mib": 96_000})
    api.start_yield_watch(idle_limit_s=3_600, poll_s=0.01)
    try:
        assert _wait(lambda: released)
        assert released == ["ram_low"]             # 底线 max(4096, 5%×96G)=4800 > 2000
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