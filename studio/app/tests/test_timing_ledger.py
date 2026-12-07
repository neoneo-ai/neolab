"""计时账本读侧的判据：回填历史作业行的那几格（采样秒/步 / 装载 / 峰值）。

钉四件事：
1. 一行一作业、按 job 建索引；坏行跳过、不在的一律 None（不编数）；
2. 「装载」= `dit_load + condition_load + decode_load`；只有 `spans` 的老行退回 `load.*` 之和；
3. 缓存吃 `(mtime, size)`：账本追加一行就换一份，没动就不重读；
4. `/studio/tasks` 的行结构：有账就带 `metrics`，没账就不带这个键。
"""
import json

from neostudio import task_center, timing_ledger


def _record(job, **over):
    base = {"job": job, "kind": "image", "family": "z_image", "wall_seconds": 42.4,
            "mean_step_seconds": 0.383, "peak_bytes": 20557530112,
            "stage_seconds": {"dit_load": 17.756, "condition_load": 16.541,
                              "condition": 1.99, "sampling": 0.091, "decode": 0.286},
            "spans": []}
    base.update(over)
    return base


def test_metrics_for_reads_the_ledger_and_fills_the_load_total(tmp_path, monkeypatch):
    """有账就给采样秒/步、装载三段之和、峰值；没这一发给 None。"""
    ledger = tmp_path / "timings.jsonl"
    ledger.write_text(json.dumps(_record("job-1")) + "\n", encoding="utf-8")
    monkeypatch.setenv("NEO_TIMING_LOG", str(ledger))
    timing_ledger.reset_cache()
    data = timing_ledger.metrics_for("job-1")
    assert data["mean_step_seconds"] == 0.383
    assert data["peak_bytes"] == 20557530112
    assert data["load_seconds"] == round(17.756 + 16.541, 3), "装载 = 三段之和"
    assert data["wall_seconds"] == 42.4
    assert data["stage_seconds"]["sampling"] == 0.091
    assert timing_ledger.metrics_for("job-other") is None
    assert timing_ledger.metrics_for("") is None


def test_metrics_for_falls_back_to_spans_and_skips_broken_lines(tmp_path, monkeypatch):
    """老行没有 `stage_seconds`：装载从 `spans` 的 `load.*` 求和；坏行跳过不炸。"""
    ledger = tmp_path / "timings.jsonl"
    rows = [
        json.dumps(_record("job-old", stage_seconds={},
                           spans=[{"name": "load.dit_load", "seconds": 6.0},
                                  {"name": "load.condition_load", "seconds": 2.5},
                                  {"name": "sampling", "seconds": 3.0}])),
        "{not json",
        json.dumps(_record("job-2")),
    ]
    ledger.write_text("\n".join(rows) + "\n", encoding="utf-8")
    monkeypatch.setenv("NEO_TIMING_LOG", str(ledger))
    timing_ledger.reset_cache()
    assert timing_ledger.metrics_for("job-old")["load_seconds"] == 8.5
    assert timing_ledger.metrics_for("job-2")["load_seconds"] == 34.297
    assert timing_ledger.metrics_for("job-old")["stage_seconds"] == {}


def test_cache_follows_the_file_and_missing_ledger_is_empty(tmp_path, monkeypatch):
    """缓存吃 (mtime, size)：追加一行就换一份；账本不在给空索引（None），读侧不炸。"""
    missing = tmp_path / "nope.jsonl"
    monkeypatch.setenv("NEO_TIMING_LOG", str(missing))
    timing_ledger.reset_cache()
    assert timing_ledger.metrics_for("job-1") is None

    ledger = tmp_path / "timings.jsonl"
    ledger.write_text(json.dumps(_record("job-1")) + "\n", encoding="utf-8")
    monkeypatch.setenv("NEO_TIMING_LOG", str(ledger))
    timing_ledger.reset_cache()
    assert timing_ledger.metrics_for("job-1") is not None
    assert timing_ledger.metrics_for("job-2") is None

    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_record("job-2")) + "\n")
    assert timing_ledger.metrics_for("job-2") is not None, "追加后索引要换一份"


def test_ledger_negative_fields_are_dropped(tmp_path, monkeypatch):
    """负值 / 非数不冒充读数：那几格该是 None，而不是 0。"""
    ledger = tmp_path / "timings.jsonl"
    ledger.write_text(json.dumps(_record("job-1", mean_step_seconds=-1, peak_bytes="x",
                                         wall_seconds=None)) + "\n", encoding="utf-8")
    monkeypatch.setenv("NEO_TIMING_LOG", str(ledger))
    timing_ledger.reset_cache()
    data = timing_ledger.metrics_for("job-1")
    assert data["mean_step_seconds"] is None
    assert data["peak_bytes"] is None
    assert data["wall_seconds"] is None


def test_phases_put_decoder_load_under_decode(tmp_path, monkeypatch):
    """四段口径：解码件的装载算「解码」；「装载」只留 DiT + 条件件。"""
    stages = {"dit_load": 1.0, "condition_load": 2.0, "decode_load": 0.5, "decode": 4.0}
    spans = [{"name": "load.dit_load", "seconds": 1.0},
             {"name": "load.condition_load", "seconds": 2.0},
             {"name": "load.decode_load", "seconds": 0.5},
             {"name": "decode", "seconds": 4.0}]
    from_spans = timing_ledger.phases(stages, spans)
    assert from_spans["load"] == 3.0
    assert from_spans["decode"] == 4.5
    from_stages = timing_ledger.phases(stages, None)
    assert from_stages["load"] == 3.0
    assert from_stages["decode"] == 4.5
    assert from_stages["condition"] is None and from_stages["sampling"] is None
    # 老账本兼容：改名前的阶段名（denoiser_load）两条路都不漏——老行不空
    legacy_stages = timing_ledger.phases({"denoiser_load": 5.0, "condition_load": 2.0}, None)
    assert legacy_stages["load"] == 7.0
    legacy_spans = timing_ledger.phases({}, [{"name": "load.denoiser_load", "seconds": 5.0},
                                              {"name": "load.condition_load", "seconds": 2.0}])
    assert legacy_spans["load"] == 7.0


def test_task_rows_carry_metrics_only_when_the_ledger_has_them(monkeypatch):
    """`/studio/tasks` 的行：账本里有这一发才多一个 `metrics` 键；没有就保持原样。"""
    rows = [{"job_id": "job-1", "status": "succeeded"},
            {"job_id": "job-gone", "status": "succeeded"}]

    class _Cursor:
        def fetchall(self):
            return rows

    class _Conn:
        def execute(self, *args, **kwargs):
            return _Cursor()

        def close(self):
            pass

    monkeypatch.setattr(task_center, "_connect", lambda: _Conn())
    monkeypatch.setattr(task_center, "_row_dict", lambda row: dict(row))
    monkeypatch.setattr(task_center, "_annotate_missing", lambda items: items)
    monkeypatch.setattr(timing_ledger, "metrics_for",
                        lambda job: {"mean_step_seconds": 0.383} if job == "job-1" else None)
    out = task_center.list_tasks(limit=2)
    assert out[0]["metrics"]["mean_step_seconds"] == 0.383
    assert "metrics" not in out[1]
