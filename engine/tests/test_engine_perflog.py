"""计时日志（`core/perflog.py` + `timing.Timing(perf=...)`）的离线测试：零 GPU、零权重。

四条口径都测到：
  · 行协议：`[neolab]` 前缀、阶段名 / seconds / t= 相对秒；stdout 永不落日志；
  · 开关：`NEO_PERF_LOG=0` = 一行不发；
  · 镜像：`Timing(perf=...)` 每记一段 span 同步落一行（账本与 stderr 同一本账）；
    没有 collector / 没有 perf 时是空操作（家族被测试直接调用一行不用改）；
  · 策略/资源行：`strategy=` 决策行（判据的数随行走、None 键跳过）与 `resources`
    占用行（全零账不落）；会话侧（流式档判定 / 驻留落地 / 快照资源行）挂 `perf` 即落。
"""
import io

import pytest

from neolab.core import timing
from neolab.core.perflog import PerfLog, enabled
from neolab.core.session import EngineSession


@pytest.fixture
def stream():
    return io.StringIO()


def test_stage_line_protocol(stream):
    log = PerfLog(job_id="abc123", stream=stream)
    log.stage("load.dit_load", 1.5)
    line = stream.getvalue()
    assert line.startswith("[neolab] ")
    assert "job=abc123" in line
    assert "stage=load.dit_load" in line
    assert "seconds=1.5" in line
    assert line.endswith("\n")


def test_disabled_env_writes_nothing(stream, monkeypatch):
    monkeypatch.setenv("NEO_PERF_LOG", "0")
    assert enabled() is False
    log = PerfLog(job_id="abc123", stream=stream)
    log.stage("sampling", 2.0)
    log.mark("job.start", queue=0.1)
    log.done(3.0)
    log.fail("image_flat", "出图平坦")
    assert stream.getvalue() == ""


def test_fail_and_done_lines(stream):
    log = PerfLog(job_id="j1", stream=stream)
    log.done(12.3, family="stub", steps=9)
    log.fail("decode_failed", "解码炸了")
    lines = stream.getvalue().splitlines()
    assert "stage=job.done" in lines[0] and "seconds=12.3" in lines[0]
    assert "family=stub" in lines[0] and "steps=9" in lines[0]
    assert "stage=job.failed" in lines[1] and "code=decode_failed" in lines[1]


def test_timing_mirrors_spans_to_perf(stream):
    log = PerfLog(job_id="j2", stream=stream)
    t = timing.Timing(perf=log)
    with t.span("condition"):
        pass
    with t.span("sampling"):
        pass
    assert [s["name"] for s in t.spans] == ["condition", "sampling"]
    lines = stream.getvalue().splitlines()
    assert len(lines) == 2
    assert "stage=condition" in lines[0] and "seconds=" in lines[0]
    assert "stage=sampling" in lines[1]


def test_timing_without_perf_is_silent(stream):
    t = timing.Timing()
    with t.span("decode"):
        pass
    assert len(t.spans) == 1          # 账照记


def test_span_without_collector_is_noop():
    with timing.span({}, "whatever"):   # options 里没有 collector：穿过，不抛
        pass
    with timing.span(None, "whatever"):
        pass


def test_family_span_via_assets_collector(stream):
    """家族经 `timing.span(assets, name)` 打内部段：assets 挂了 collector 就落行。"""
    log = PerfLog(job_id="j3", stream=stream)
    t = timing.Timing(perf=log)
    assets = {timing.TIMING_OPTION: t}
    with timing.span(assets, "family.load.te"):
        pass
    assert "stage=family.load.te" in stream.getvalue()
    assert t.spans[0]["name"] == "family.load.te"


def test_write_failure_does_not_raise(stream):
    class Broken(io.StringIO):
        def write(self, *args):
            raise OSError("流坏了")
    log = PerfLog(job_id="j4", stream=Broken())
    log.stage("sampling", 1.0)        # 不抛；后续行静默
    log.done(2.0)


def test_peak_mib_never_raises(stream):
    log = PerfLog(job_id="j5", stream=stream, device="cuda")
    log.stage("sampling", 1.0)        # device 读不到峰值也落行
    assert "stage=sampling" in stream.getvalue()


def test_strategy_line_protocol(stream):
    log = PerfLog(job_id="s1", stream=stream)
    log.strategy("load_mode", role="dit", mode="block_stream", source="auto",
                 est_mib=12000, margin_mib=3072, usable_mib=9000)
    line = stream.getvalue()
    assert line.startswith("[neolab] ")
    assert "job=s1" in line
    assert "strategy=load_mode" in line
    assert "role=dit" in line and "mode=block_stream" in line
    assert "seconds=" not in line              # 策略行不带墙钟
    assert line.endswith("\n")


def test_strategy_line_skips_none_fields(stream):
    log = PerfLog(job_id="s2", stream=stream)
    log.strategy("load_mode", role="te", mode="resident", source="no-cuda",
                 est_mib=None, usable_mib=None)
    line = stream.getvalue()
    assert "source=no-cuda" in line
    assert "est_mib" not in line and "usable_mib" not in line   # 判据缺席 ≠ 判据为 0


def test_resources_line_protocol(stream):
    log = PerfLog(job_id="r1", stream=stream)
    rec = {"stage": "condition", "allocated": 8 * 1024**2, "reserved": 10 * 1024**2,
           "free": 2 * 1024**2, "t": 1.0}
    info = {"cpu_resident_bytes": 100 * 1024**2, "host_shadow_bytes": {"te": 5 * 1024**2}}
    log.resources("condition", rec, info)
    line = stream.getvalue()
    assert "stage=condition resources" in line
    assert "alloc_mib=8.0" in line and "reserved_mib=10.0" in line and "free_mib=2.0" in line
    assert "cpu_resident_mib=100.0" in line and "host_shadow_mib=5.0" in line


def test_resources_line_skips_zero_account(stream):
    log = PerfLog(job_id="r2", stream=stream)
    rec = {"stage": "x", "allocated": 0, "reserved": 0, "free": 0, "t": 0.0}
    log.resources("x", rec, {})
    assert stream.getvalue() == ""             # 无卡且无宿主驻留：零账不落行


def test_session_stream_decision_line(stream):
    """流式档判定：无卡会话落 resident（流式对无卡会话无意义），策略行带判据来源。"""
    session = EngineSession(device="cpu")
    session.perf = PerfLog(job_id="s3", stream=stream)
    mode = session._decide_stream_mode("dit", "does/not/exist", "int8")
    assert mode == "resident"
    line = stream.getvalue()
    assert "strategy=load_mode" in line and "role=dit" in line and "source=no-cuda" in line
    assert session.info["stream_decisions"]["dit"]["mode"] == "resident"


def test_session_residency_strategy_line(stream):
    """驻留落地：流式档角色 want=vram 按既有降级链落 cpu（布局即复用状态），策略行带 want/mode。"""
    session = EngineSession(device="cpu")
    session.perf = PerfLog(job_id="s4", stream=stream)
    session.assets = {"te": object()}
    session.info["streamed"] = {"te": True}
    mode, freed, pinned = session.keep_role("te", "vram")
    assert (mode, freed, pinned) == ("cpu", 0, False)
    line = stream.getvalue()
    assert "strategy=residency" in line
    assert "role=te" in line and "want=vram" in line and "mode=cpu" in line
    assert "freed_gib=0.0" in line


def test_session_snapshot_resources_line(stream):
    """快照边界：挂 perf 时同边界落资源行；全零账（无卡且无宿主驻留）不落。"""
    session = EngineSession(device="cpu")
    session.perf = PerfLog(job_id="r3", stream=stream)
    session.info["cpu_resident_bytes"] = 64 * 1024**2
    rec = session.snapshot("condition")
    assert rec["stage"] == "condition" and rec["allocated"] == 0
    line = stream.getvalue()
    assert "stage=condition resources" in line and "cpu_resident_mib=64.0" in line

    quiet = EngineSession(device="cpu")
    quiet.perf = PerfLog(job_id="r4", stream=stream)
    quiet.snapshot("x")
    assert stream.getvalue().count("\n") == 1   # 零账那一发不落行
