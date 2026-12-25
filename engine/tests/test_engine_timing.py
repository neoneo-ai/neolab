"""计时账单测：阶段 span 的累加语义 + 计时日志的追加与失败口径。

钉四件事：
1. `Timing.span` 按发内顺序记账，异常也记（再把异常照常抛出，计时不能吞失败）；
2. 模块级 `span(options, name)` 在**没有 collector** 时是空操作（家族/阶段被直接调用不受影响）；
3. `timings.jsonl` 一行一作业、追加写、`NEO_TIMING_LOG` 可改落点；
4. **写不进去不砸作业**（返回 None），账本里不出现提示词 / 参考图路径 / LoRA 文件名。
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from neolab.core import timing as timing_mod
from neolab.core import timing_log


def _job(**over):
    base = {"id": "job-1", "kind": "image", "started": 1000.0,
            "request": {"width": 832, "height": 1216, "steps": 9, "seed": 7,
                        "quant": "int8", "prompt": "一段不该进账本的提示词",
                        "refs": ["F:/refs/cat.png"],
                        "lora": [{"path": "F:/lora/style.safetensors", "strength": 1.0}]}}
    base.update(over)
    return SimpleNamespace(**base)


def test_span_records_in_order_and_keeps_parent_stage_names():
    """阶段 span：名字原样、顺序就是流水线顺序、秒数是正数。"""
    budget = timing_mod.Timing()
    with budget.span("load.dit_load"):
        pass
    with budget.span("condition"):
        pass
    assert [item["name"] for item in budget.spans] == ["load.dit_load", "condition"]
    assert all(item["seconds"] >= 0 for item in budget.spans)
    assert budget.as_dict() == {"spans": budget.spans}


def test_span_records_the_elapsed_time_even_when_the_stage_raises():
    """失败的那一段也要记账（分析要看得见「卡在哪一段」），异常照常抛给上层。"""
    budget = timing_mod.Timing()
    with pytest.raises(RuntimeError), budget.span("sampling"):
        raise RuntimeError("boom")
    assert [item["name"] for item in budget.spans] == ["sampling"]


def test_module_span_is_a_no_op_without_a_collector():
    """模块级 span：没有 collector 就穿过；有 collector 照记（家族/阶段共用的那一发）。"""
    with timing_mod.span(None, "te"):          # 不抛、不记
        pass
    with timing_mod.span({"quant": "int8"}, "te"):
        pass

    budget = timing_mod.Timing()
    with timing_mod.span({timing_mod.TIMING_OPTION: budget}, "load.te"):
        pass
    assert [item["name"] for item in budget.spans] == ["load.te"]


def test_timing_module_is_pure_stdlib():
    """计时账不拖 GPU 库：`timing.py` 只 import 标准库（引擎 smoke 起得快靠这条）。"""
    source = Path(timing_mod.__file__).read_text(encoding="utf-8")
    imports = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert imports == ["import time", "from contextlib import contextmanager"], imports


def test_timing_log_appends_one_line_per_job(tmp_path):
    """追加账本：两发两行，字段齐、请求形状只抄分析用的那几格。"""
    metrics = {"family": "z_image", "condition_seconds": 0.31, "mean_step_seconds": 0.37,
               "step_seconds": [0.4, 0.37], "settle_seconds": 0.05,
               "stage_seconds": {"dit_load": 6.05, "decode": 1.1},
               "spans": [{"name": "load.dit_load", "seconds": 6.05}],
               "peak_bytes": 13981, "load_counts": {"dit": 1},
               "promote_counts": {}, "session": {"resident_bytes": {"dit": 6100000000}}}
    first = timing_log.append_job_timing(tmp_path, _job(), metrics)
    second = timing_log.append_job_timing(tmp_path, _job(id="job-2"), metrics)
    assert first == second == tmp_path / "timings.jsonl"
    lines = first.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    record = json.loads(lines[0])
    assert record["job"] == "job-1" and record["kind"] == "image"
    assert record["family"] == "z_image"
    assert record["stage_seconds"]["dit_load"] == 6.05
    assert record["spans"][0]["name"] == "load.dit_load"
    assert record["resident_bytes"] == {"dit": 6100000000}
    assert record["request"] == {"width": 832, "height": 1216, "steps": 9, "seed": 7,
                                 "quant": "int8", "family": "z_image", "kind": "image"}


def test_timing_log_keeps_prompts_and_paths_out_of_the_ledger(tmp_path):
    """账本要能整份贴出来：提示词正文 / 参考图路径 / LoRA 文件名一律不进。"""
    path = timing_log.append_job_timing(tmp_path, _job(), {"family": "z_image"})
    text = path.read_text(encoding="utf-8")
    assert "不该进账本" not in text
    assert "cat.png" not in text
    assert "style.safetensors" not in text


def test_timing_log_projects_residency_log_file_bytes_and_unwraps_status_shape(tmp_path):
    """驻留回填三件：residency_log 原样落账、file_bytes 投影；batch 的 metrics["session"]
    是 status()（info 嵌在 "loaded" 下）—— 解成与 image/video 平铺 info 同一形状，
    回填账本才不缺 batch 行。"""
    log = [{"t": 1.2, "event": "load", "role": "dit", "gib": 6.0, "mode": "resident"},
           {"t": 3.4, "event": "promote", "role": "dit", "pinned": True}]
    info = {"resident_bytes": {"dit": 6 * 1024 ** 3}, "file_bytes": {"dit": 5 * 1024 ** 3},
            "residency": {"te": "cpu"}, "dit_load_mode": "resident"}
    # 平铺形状（image/video：session = session.info）
    timing_log.append_job_timing(tmp_path, _job(),
                                 {"family": "h3", "residency_log": log, "session": info})
    # status() 形状（batch/CLI：session = status()，info 嵌 "loaded"）
    timing_log.append_job_timing(tmp_path, _job(id="job-2"),
                                 {"family": "h3", "residency_log": log,
                                  "session": {"device": "cuda:0", "loaded": info}})
    lines = (tmp_path / "timings.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line in lines:
        record = json.loads(line)
        assert record["residency_log"] == log
        assert record["resident_bytes"] == {"dit": 6 * 1024 ** 3}
        assert record["file_bytes"] == {"dit": 5 * 1024 ** 3}
        assert record["residency"] == {"te": "cpu"}
        assert record["load_modes"] == {"dit": "resident"}


def test_timing_log_honours_the_override_and_never_breaks_a_job(tmp_path, monkeypatch):
    """`NEO_TIMING_LOG` 改落点；落点写不进去（父级是文件）返回 None，不抛。"""
    override = tmp_path / "logs" / "custom.jsonl"
    monkeypatch.setenv("NEO_TIMING_LOG", str(override))
    assert timing_log.append_job_timing(tmp_path, _job(), {"family": "krea2"}) == override
    assert override.read_text(encoding="utf-8").count("\n") == 1

    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("NEO_TIMING_LOG", str(blocker / "timings.jsonl"))
    assert timing_log.append_job_timing(tmp_path, _job(), {"family": "krea2"}) is None


def test_engine_side_guards_are_wired():
    """接线护栏：media 核心带 `spans`、api 里真的落了账、阶段机打了 span。"""
    root = Path(__file__).resolve().parents[1] / "src" / "neolab" / "core"
    image_src = (root / "image.py").read_text(encoding="utf-8")
    video_src = (root / "video.py").read_text(encoding="utf-8")
    api_src = (root / "api.py").read_text(encoding="utf-8")
    pipeline_src = (root / "pipeline.py").read_text(encoding="utf-8")
    assert '"spans": [dict(item) for item in runner.timing.spans]' in image_src
    assert '"spans": [dict(item) for item in runner.timing.spans]' in video_src
    assert api_src.count('self._log_timing(job, out["metrics"])') == 2, "出图/出片两条路都要落账"
    assert 'self.timing.span(f"load.{stage}")' in pipeline_src
    assert 'self.timing.span("sampling")' in pipeline_src
    assert 'self.timing.span("decode")' in pipeline_src


def test_collector_key_stays_out_of_the_request_schema():
    """collector 那把键是引擎内部账：名字与 schema 的请求字段不撞（撞了就是请求被污染）。"""
    assert timing_mod.TIMING_OPTION.startswith("_")
    schema_src = Path(__file__).resolve().parents[1] / "src" / "neolab" / "core" / "schema.py"
    assert timing_mod.TIMING_OPTION not in schema_src.read_text(encoding="utf-8")
