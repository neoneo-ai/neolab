"""逐窗口显存遥测（`core/vram_telemetry.py`）的离线测试：零 GPU、零网络。

口径与 `test_spill_watch.py` 同构：读数端注入合成账（`reader` / `wddm_factory`），
无 GPU 也能复现窗口模式；真实读口（`host_memory_mib` / `default_sample`）只做形状
smoke。遥测的四条纪律逐条执法：只遥测零政策、读失败进 errors 不砸作业、默认关、
账本写失败只 warn。
"""
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pytest

from neolab.core.vram_telemetry import (INTERVAL_SECONDS, TELEMETRY_ENV, WindowTelemetry,
                                        append_window, host_memory_mib, telemetry_enabled,
                                        telemetry_hook, telemetry_path)


def _sampler(reader=None, wddm_factory=None):
    return WindowTelemetry(interval=0.01, device="cpu", reader=reader, wddm_factory=wddm_factory)


def test_enabled_gate_is_env_default_off(monkeypatch):
    """默认关（`NEO_SPILL_WATCH` 同口径）：未设 = 不接遥测；真值才开。"""
    monkeypatch.delenv(TELEMETRY_ENV, raising=False)
    assert telemetry_enabled() is False
    assert telemetry_hook(device="cpu") is None          # 关着 = 零行为变化
    for truthy in ("1", "true", "YES", "on"):
        monkeypatch.setenv(TELEMETRY_ENV, truthy)
        assert telemetry_enabled() is True
    monkeypatch.setenv(TELEMETRY_ENV, "0")
    assert telemetry_enabled() is False
    assert telemetry_hook(device="cpu") is None


def test_window_aggregates_peaks_and_lows():
    """逐窗口峰/谷/首见值：空闲 min+max 两本、用量 max、commit/物理 min、total 首见。"""
    readings = [
        {"free_mib": 1000, "total_mib": 24427, "allocated_mib": 100, "reserved_mib": 200,
         "ws_mib": 500, "commit_available_mib": 40000, "physical_available_mib": 10000, "pf": 10},
        {"free_mib": 800, "total_mib": 24427, "allocated_mib": 300, "reserved_mib": 150,
         "ws_mib": 900, "commit_available_mib": 39000, "physical_available_mib": 9000, "pf": 60},
        {"free_mib": 1200, "total_mib": 24427, "allocated_mib": 200, "reserved_mib": 250,
         "ws_mib": 700, "commit_available_mib": 41000, "physical_available_mib": 11000, "pf": 90},
    ]
    t = _sampler(reader=lambda: readings.pop(0))
    while readings:
        t.poll()
    report = t.close()
    assert report["samples"] == 3
    assert report["driver"] == {"free_mib_min": 800, "free_mib_max": 1200, "total_mib": 24427}
    assert report["allocator"]["sampled_allocated_mib_peak"] == 300
    assert report["allocator"]["sampled_reserved_mib_peak"] == 250
    assert report["process"]["ws_mib_peak"] == 900
    assert report["host"] == {"commit_available_mib_min": 39000,
                              "physical_available_mib_min": 9000}
    assert report["wddm"]["status"] == "not-applicable"  # 没注 wddm_factory = 不采
    assert report["errors"] == []


def test_page_fault_delta_comes_from_baseline():
    """缺页差 = 末读数 − 开窗基线（溢页标定的宿主侧证据）。"""
    seq = [{"free_mib": 100, "pf": 500}, {"free_mib": 90, "pf": 900}, {"free_mib": 80, "pf": 1500}]
    t = _sampler(reader=lambda: seq.pop(0))
    t._baseline_pf = 500                                 # start() 的基线语义（线程路径不起）
    t.poll(); t.poll(); t.poll()
    assert t.close()["process"]["page_fault_delta"] == 1000


class _FakeWddm:
    """合成 WDDM 读口：逐次 sample() 按剧本走，记录 close()。"""

    def __init__(self, samples):
        self.samples = list(samples)
        self.identity = {"cuda_device": 0, "node": 0, "adapter_luid": "fake"}
        self.closed = False

    def sample(self):
        return self.samples.pop(0)

    def close(self):
        self.closed = True


def _seg(budget, usage):
    return {"local": {"budget_mib": budget, "usage_mib": usage},
            "nonlocal": {"budget_mib": budget * 3, "usage_mib": usage // 2}}


def test_wddm_segments_track_peak_budget_changes_and_overrun():
    """WDDM 逐段账：peak 用量、预算 min/max/变化数、超预算采样数（借 L7 的核心账）。"""
    fake = _FakeWddm([_seg(20000, 1000), _seg(18000, 19000), _seg(18000, 19500)])
    t = _sampler(reader=lambda: {"free_mib": 100})
    t._wddm = fake
    t._wddm_status = "observing"
    t.poll(); t.poll(); t.poll()
    report = t.close()
    local = report["wddm"]["segments"]["local"]
    assert local["peak_usage_mib"] == 19500
    assert (local["min_budget_mib"], local["max_budget_mib"]) == (18000, 20000)
    assert local["budget_changes"] == 1
    assert local["over_budget_samples"] == 2            # 后两发 usage > budget
    assert local["last_usage_mib"] == 19500 and local["last_budget_mib"] == 18000
    assert report["wddm"]["segments"]["nonlocal"]["peak_usage_mib"] == 9750
    assert report["wddm"]["identity"] == {}             # 没走 start() 就没 identity（缺省空账）
    assert fake.closed is True                          # close() 收口 WDDM 读口
    assert report["errors"] == []


def test_close_leaks_wddm_handle_when_thread_stuck():
    """收口时采样线程还卡着（join 超时）= 不 Release WDDM 读口：卡死线程可能正在
    COM 查询里，Release = use-after-free 砸整进程（宁可漏一窗的句柄）。"""
    import threading
    import time

    release = threading.Event()
    calls = {"n": 0}

    def stuck():
        calls["n"] += 1
        if calls["n"] > 1:          # start() 的同步首笔放行，之后卡死（模拟驱动挂起）
            release.wait(30)
        return {"free_mib": 1}

    fake = _FakeWddm([_seg(100, 1)])
    t = WindowTelemetry(interval=0.01, device="cpu", reader=stuck, wddm_factory=None)
    t._wddm = fake
    t._wddm_status = "observing"
    t.start()                        # 线程起来就卡进 stuck()

    deadline = time.monotonic() + 5
    while calls["n"] < 2 and time.monotonic() < deadline:
        time.sleep(0.01)             # 等线程真进第二笔读数（卡死态），排除启动竞态
    assert calls["n"] >= 2
    report = t.close()               # join 2s 超时 → 线程仍活 → 读口不 Release
    try:
        assert fake.closed is False
        assert any("未停" in e for e in report["errors"])
        assert report["samples"] == 1            # 只有 start() 的同步首笔
    finally:
        release.set()
        t._thread.join(timeout=5)
        assert not t._thread.is_alive()


def test_read_failures_land_in_errors_and_never_raise():
    """读失败 = errors 记账（封顶 8 条、同文去重），窗口照常收口 —— 遥测永不砸作业。"""
    state = {"n": 0}

    def bad():
        state["n"] += 1
        raise RuntimeError(f"boom {state['n']}")        # 每次不同文：验封顶不去重炸屏

    t = _sampler(reader=bad, wddm_factory=None)
    for _ in range(12):
        t.poll()
    report = t.close()
    assert report["samples"] == 0
    assert len(report["errors"]) == 8                   # 封顶 8 条
    assert report["errors"][0] == "RuntimeError: boom 1"

    def same():
        raise RuntimeError("same")

    t2 = _sampler(reader=same)                          # 同文失败只记一条（去重）
    for _ in range(5):
        t2.poll()
    assert t2.close()["errors"] == ["RuntimeError: same"]


def test_wddm_sample_failure_degrades_without_touching_driver_ledger():
    """WDDM 读口坏 = 该路进 errors，显存/宿主账照常（一路坏不拖全窗）。"""
    class _Bad:
        def sample(self):
            raise OSError("dxgi gone")
        def close(self):
            pass

    t = _sampler(reader=lambda: {"free_mib": 500})
    t._wddm = _Bad()
    t._wddm_status = "observing"
    t.poll()
    report = t.close()
    assert report["driver"]["free_mib_min"] == 500
    assert report["wddm"]["segments"] == {}
    assert any("dxgi gone" in e for e in report["errors"])


def test_invalid_wddm_readings_rejected():
    """非法 WDDM 读数（负数 / local 预算 0）= errors 拒收，不落假账。"""
    fake = _FakeWddm([{"local": {"budget_mib": 0, "usage_mib": 0},
                       "nonlocal": {"budget_mib": 1, "usage_mib": 1}}])
    t = _sampler(reader=lambda: {"free_mib": 1})
    t._wddm = fake
    t.poll()
    report = t.close()
    assert report["wddm"]["segments"] == {}
    assert any("local" in e for e in report["errors"])


def test_append_window_ledger_and_write_failure(tmp_path):
    """账本：一发一行可 json 读；写不进去返回 None 绝不抛（账不是产物）。"""
    job = types.SimpleNamespace(id="j1", kind="image", family="fam")
    out = tmp_path / "out"
    path = append_window(out, job, {"samples": 3}, status="succeeded")
    assert path is not None and path == out / "telemetry.jsonl"
    append_window(out, job, {"samples": 4}, status="failed")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["job"] == "j1" and rows[0]["status"] == "succeeded"
    assert rows[1]["status"] == "failed" and rows[1]["family"] == "fam"

    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    assert append_window(blocker, job, {"samples": 1}) is None     # 父路径是文件 = 写不进


def test_telemetry_path_env_override(monkeypatch, tmp_path):
    """`NEO_TELEMETRY_LOG` 显式给就吃它（`NEO_TIMING_LOG` 同口径）。"""
    assert telemetry_path(tmp_path) == tmp_path / "telemetry.jsonl"
    override = tmp_path / "custom.jsonl"
    monkeypatch.setenv("NEO_TELEMETRY_LOG", str(override))
    assert telemetry_path(tmp_path) == override


def test_real_readers_shape_smoke():
    """真实读口只做形状 smoke（与 `read_vram_state` 的 smoke 同口径）：读不到 = 缺键，不抛。"""
    host = host_memory_mib()
    assert isinstance(host, dict)
    for key in ("commit_available_mib", "physical_available_mib"):
        assert key not in host or isinstance(host[key], int)
    from neolab.core.vram_telemetry import default_sample
    s = default_sample("cpu")                      # cpu = 无显存账可读，宿主账尽力而为
    assert "free_mib" not in s
    assert isinstance(s, dict)
    assert WindowTelemetry().interval == INTERVAL_SECONDS


def test_run_tracked_wraps_job_with_window(monkeypatch, tmp_path):
    """`api._run_job` 的遥测窗口接线：报告进 metrics + 账本一行；失败也收口（status=failed）。"""
    monkeypatch.setenv(TELEMETRY_ENV, "1")
    from neolab.core.api import EngineAPI
    api = EngineAPI(device="cpu", out_root=tmp_path / "out")
    job = types.SimpleNamespace(id="jw", kind="image", family="fam")
    ledger = tmp_path / "out" / "telemetry.jsonl"

    monkeypatch.setattr(api, "_dispatch_job",
                        lambda j: {"artifacts": [], "metrics": {"family": "fam"}})
    out = api._run_job(job)
    assert "vram_telemetry" in out["metrics"]
    rows = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["job"] == "jw" and rows[-1]["status"] == "succeeded"
    assert rows[-1]["family"] == "fam"

    def boom(j):
        raise RuntimeError("作业炸了")

    monkeypatch.setattr(api, "_dispatch_job", boom)
    with pytest.raises(RuntimeError):
        api._run_job(job)
    rows = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["status"] == "failed"          # 失败也落账：标定数据恰恰在失败时最需要

    from neolab.errors import EngineError

    def cancelled(j):
        raise EngineError("job_cancelled", "第 3 步被取消")

    monkeypatch.setattr(api, "_dispatch_job", cancelled)
    with pytest.raises(EngineError):
        api._run_job(job)
    rows = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["status"] == "cancelled"       # 取消单独记：账本词表与 JobStore 权威账对齐


def test_run_tracked_is_transparent_when_disabled(monkeypatch, tmp_path):
    """默认关（env 未设）= 零行为变化：metrics 不添键、账本不落。"""
    monkeypatch.delenv(TELEMETRY_ENV, raising=False)
    from neolab.core.api import EngineAPI
    api = EngineAPI(device="cpu", out_root=tmp_path / "out")
    job = types.SimpleNamespace(id="j2", kind="image", family="fam")
    monkeypatch.setattr(api, "_dispatch_job",
                        lambda j: {"artifacts": [], "metrics": {"family": "fam"}})
    out = api._run_job(job)
    assert "vram_telemetry" not in out["metrics"]
    assert not (tmp_path / "out" / "telemetry.jsonl").exists()


def test_augment_telemetry_residency_adds_counters(tmp_path):
    """item 3：档命中 + pin 记账写进 L7 窗口（角色中立扫 `*_pin_accounting`，不写死 dit/te）。"""
    from neolab.core.api import EngineAPI
    api = EngineAPI(device="cpu", out_root=tmp_path / "out")
    api.session.info = {
        "stream_decisions": {"dit": {"mode": "block_stream", "source": "auto"}},
        "dit_pin_accounting": {"pinned_bytes": 100, "degraded_blocks": 0, "bound_limit": None},
        "te_pin_accounting": {"pinned_bytes": 5, "degraded_blocks": 1, "bound_limit": "commit"},
    }
    report = {"samples": 1}
    api._augment_telemetry_residency(report)
    assert report["stream_decisions"]["dit"]["mode"] == "block_stream"
    assert report["pin_accounting"] == {
        "dit": {"pinned_bytes": 100, "degraded_blocks": 0, "bound_limit": None},
        "te": {"pinned_bytes": 5, "degraded_blocks": 1, "bound_limit": "commit"}}


def test_augment_telemetry_residency_empty_is_quiet(tmp_path):
    """session.info 空 = 窗口不添驻留键（零行为变化）。"""
    from neolab.core.api import EngineAPI
    api = EngineAPI(device="cpu", out_root=tmp_path / "out")
    api.session.info = {}
    report = {"samples": 1}
    api._augment_telemetry_residency(report)
    assert "stream_decisions" not in report and "pin_accounting" not in report
    assert report == {"samples": 1}


def test_augment_telemetry_residency_never_raises(tmp_path):
    """增补失败（session.info 读取炸）不砸作业/账本——尽力而为纪律。"""
    from neolab.core.api import EngineAPI
    api = EngineAPI(device="cpu", out_root=tmp_path / "out")

    class _Boom:
        @property
        def info(self):
            raise RuntimeError("info gone")
    api.session = _Boom()
    report = {"samples": 1}
    api._augment_telemetry_residency(report)      # 不抛
    assert report == {"samples": 1}