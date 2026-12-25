"""作业计时账：一行一作业，追加到 `<out_root>/timings.jsonl`（`NEO_TIMING_LOG` 可覆盖）。

为什么要它：`stage_seconds` / `spans` 只在响应 JSON 与 stderr 里易失 —— 几十发之后要横向比
「换代后 decode 到底快没快」就没有着落。这一份是**追加账本**：`jq` / pandas 直接读。

三条口径：
1. **不改数值路径**：只抄 metrics 里已有的计数段，不重算、不采样；
2. **不记提示词正文**：完整 request 内嵌在产物元数据里（provenance）—— 账本要小、要能整份贴出来；
3. **写失败不砸作业**：日志是账不是产物 —— 写不进去落一条 warning，作业照常成功。
"""
import json
import logging
import os
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# 请求形状只抄这几格（提示词正文、参考图路径、LoRA 文件名一律不进账本）
SHAPE_KEYS = ("width", "height", "steps", "seed", "quant", "attn", "sampler", "scheduler",
              "frames", "fps", "upscale", "tae", "audio")


def timing_path(out_root):
    """账本落点：`NEO_TIMING_LOG` 显式给就吃它，否则 `<out_root>/timings.jsonl`。"""
    override = os.environ.get("NEO_TIMING_LOG")
    return Path(override) if override else Path(out_root) / "timings.jsonl"


def _request_shape(job, metrics):
    request = getattr(job, "request", None) or {}
    shape = {key: request[key] for key in SHAPE_KEYS if key in request}
    shape["family"] = metrics.get("family", "")
    shape["kind"] = getattr(job, "kind", "")
    return shape


def _residency_projection(session):
    """驻留位置投影（监控页吃）：落档 + 每角色流式/partial 档与 K/N。
    角色名不写字面量（R1）：键名形态 `<role>_load_mode` / `<role>_resident_blocks` 反解。"""
    load_modes = {key[: -len("_load_mode")]: value
                  for key, value in session.items()
                  if key.endswith("_load_mode") and isinstance(value, str)}
    blocks = {}
    for key, value in session.items():
        if not key.endswith("_resident_blocks") or not isinstance(value, int):
            continue
        role = key[: -len("_resident_blocks")]
        total = session.get(f"{role}_total_blocks")
        if isinstance(total, int):
            blocks[role] = [value, total]
    return {"residency": session.get("residency") or {},
            "load_modes": load_modes, "blocks": blocks}


def append_job_timing(out_root, job, metrics):
    """把这一发的计时账追加一行；返回落点，写不进去返回 None（绝不抛）。"""
    path = timing_path(out_root)
    started = getattr(job, "started", None)
    session = metrics.get("session") if isinstance(metrics.get("session"), dict) else {}
    # metrics["session"] 两种形状：image/video 是 session.info（平铺），batch/CLI 是
    # status()（info 嵌在 "loaded" 下）—— 解成同一形状再投影，回填账本才不缺 batch 行。
    if isinstance(session.get("loaded"), dict):
        session = session["loaded"]
    record = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "job": getattr(job, "id", ""),
        "kind": getattr(job, "kind", ""),
        "family": metrics.get("family", ""),
        "wall_seconds": round(time.time() - float(started), 3) if started else None,
        "condition_seconds": metrics.get("condition_seconds"),
        "mean_step_seconds": metrics.get("mean_step_seconds"),
        "step_seconds": metrics.get("step_seconds", []),
        "settle_seconds": metrics.get("settle_seconds"),
        "stage_seconds": metrics.get("stage_seconds", {}),
        "spans": metrics.get("spans", []),
        "peak_bytes": metrics.get("peak_bytes"),
        "load_counts": metrics.get("load_counts", {}),
        "promote_counts": metrics.get("promote_counts", {}),
        "residency_log": metrics.get("residency_log", []),
        "resident_bytes": session.get("resident_bytes", {}),
        "file_bytes": session.get("file_bytes", {}),
        **_residency_projection(session),
        "request": _request_shape(job, metrics),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError as exc:
        logger.warning("计时日志写不进去（%s）：%s", path, exc)
        return None
    return path
