"""引擎计时账本（`<out_root>/timings.jsonl`）的读侧：给历史作业行回填按段耗时。

为什么要它：`/studio/tasks` 的历史行只存状态与产物，`metrics` 不落库 —— 监控页的
「近期作业」表里，历史那几行的「采样秒/步 / 装载 / 峰值显存」只能靠引擎那本追加账回填。

口径：
1. 账本是引擎追加写的、一行一作业（`timing_log.append_job_timing`），这里**只读**；
2. 按 `(mtime, size)` 缓存整份索引（几十发几百行，读一次很便宜；写侧一追加就失效）；
3. 账本不在 / 行坏 / 老行没有该字段：一律不填 —— 历史行宁可空着，不编数；
4. 「装载」= `dit_load + condition_load + decode_load` 三段之和（账本里没有 `stage_seconds`
   的老行才退回 `spans` 里 `load.*` 的和）—— 这三段正是"不在采样里"的大头。
"""
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# 四段的阶段名（引擎出图/出片同一套）：解码件的装载算「解码」那一段，
# 「装载」只留 DiT 与条件件 —— 否则「装载」被解码件撑大、「解码」只剩零头。
# 旧账本兼容：denoiser_load（改名前的阶段名）也计进「装载」段，老行不空。
LOAD_STAGES = ("dit_load", "denoiser_load", "condition_load")
DECODE_STAGES = ("decode_load", "decode")

_CACHE = {"key": None, "rows": {}}


def ledger_path() -> Path:
    """账本落点：`NEO_TIMING_LOG` 显式给就吃它，否则 `<数据根>/output/timings.jsonl`。"""
    override = os.environ.get("NEO_TIMING_LOG")
    if override:
        return Path(override)
    from neostudio import paths

    return paths.out_root() / "timings.jsonl"


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def _load_seconds(stages: dict, spans) -> float | None:
    """「装载」= DiT + 条件件两段的装载（解码件归到「解码」）；老行退回 `spans` 的 `load.*`。"""
    total = _span_total(spans, lambda name: name.startswith("load.") and name != "load.decode_load")
    if total is not None:
        return total
    return _stage_total(stages, lambda key: key in LOAD_STAGES)


def phases(stages: dict, spans) -> dict:
    """四段墙钟：装载 / 条件编码 / 采样 / 解码。

    `spans` 优先（阶段机在边界上打的，采样段是整段 `sampling`）；老行退回 `stage_seconds`：
    采样 = `sampling` + 逐 `stepN` 刻度之和（引擎的 `step0` 里含首步预热，别漏）；
    解码 = `decode_load` + `decode`（装解码件也是解码这一段的时间）。
    """
    condition = _span_total(spans, lambda name: name == "condition")
    if condition is None:
        condition = _stage_total(stages, lambda key: key == "condition")
    sampling = _span_total(spans, lambda name: name == "sampling")
    if sampling is None:
        sampling = _stage_total(stages, lambda key: key == "sampling" or key.startswith("step"))
    decode = _span_total(spans, lambda name: name == "decode" or name == "load.decode_load")
    if decode is None:
        decode = _stage_total(stages, lambda key: key in DECODE_STAGES)
    return {"load": _load_seconds(stages, spans), "condition": condition,
            "sampling": sampling, "decode": decode}


def _load(path: Path) -> dict:
    """整份账本 → `{job_id: record}`；文件不在 / 读不出来给空表（并记一条 debug）。"""
    try:
        stat = path.stat()
    except OSError:
        return {}
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if _CACHE["key"] == key:
        return _CACHE["rows"]
    rows: dict = {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                job = str(record.get("job") or "") if isinstance(record, dict) else ""
                if job:
                    rows[job] = record
    except OSError as exc:
        logger.debug("计时账本读不出来（%s）：%s", path, exc)
        return {}
    _CACHE["key"], _CACHE["rows"] = key, rows
    return rows


def _span_total(spans, predicate) -> float | None:
    """把 `spans` 里名字满足条件的段加起来；一段都没有给 None。"""
    total, seen = 0.0, False
    for item in spans if isinstance(spans, list) else []:
        if isinstance(item, dict) and predicate(str(item.get("name", ""))):
            value = _number(item.get("seconds"))
            if value is not None:
                total += value
                seen = True
    return round(total, 3) if seen else None


def _stage_total(stages: dict, predicate) -> float | None:
    """老行没有 `spans` 时按 `stage_seconds` 的键求和。"""
    total, seen = 0.0, False
    for key, value in stages.items():
        if predicate(str(key)) and value is not None:
            total += value
            seen = True
    return round(total, 3) if seen else None


def metrics_for(job_id) -> dict | None:
    """这一发的计时摘要（历史行用）；账本里没这一发给 None。"""
    record = _load(ledger_path()).get(str(job_id or ""))
    if not isinstance(record, dict):
        return None
    stages = record.get("stage_seconds") if isinstance(record.get("stage_seconds"), dict) else {}
    clean = {str(key): _number(value) for key, value in stages.items()}
    clean = {key: value for key, value in clean.items() if value is not None}
    return {
        "mean_step_seconds": _number(record.get("mean_step_seconds")),
        "peak_bytes": _number(record.get("peak_bytes")),
        "load_seconds": _load_seconds(clean, record.get("spans")),
        "phases": phases(clean, record.get("spans")),
        "wall_seconds": _number(record.get("wall_seconds")),
        "stage_seconds": clean,
    }


def reset_cache() -> None:
    """清索引缓存（判据用：改完账本文件不必等进程重启）。"""
    _CACHE["key"], _CACHE["rows"] = None, {}
