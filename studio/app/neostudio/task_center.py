"""任务中心的持久历史：引擎队列是进程内存的，重启即空 —— 历史落这一份 SQLite。

口径逐字照参考端 `studio/task_center.py`（MAX_TASKS / TTL 裁剪 / 进行中优先 / 重启收失败态）：
1. 引擎侧不带回调 —— `neo-engine-lab/src/neolab/engine/jobs.py` 的 `JobStore` 是一个进程内
   dict，`progress()` 没有钩子。落库点全在 Neo-Studio 这一层：提交时落一条、
   `GET /engine/jobs` 读侧逐条落、SSE 收尾落终态。**读侧落库 = 引擎契约与引擎仓库都不动。**
2. 只留 `MAX_TASKS` 条：终态过 `TTL_SECONDS` 裁掉，进行中（queued/running）一律不砍。
3. 服务重启把上次没收尾的 queued/running 收成 failed —— 面板里不挂一条永远跑不完的进度。
4. 写库失败只 warn：历史是锦上添花，绝不把生成请求带崩（参考端同口径）。

与参考端的差异（由目标端契约决定，不是随手改）：
- 参考端记 ComfyUI 的 `prompt_id`，目标端记引擎的 `job_id`；
- 参考端把 ComfyUI 的 `payload.prompt` 收成标签，目标端把引擎请求体整份留下（面板的行注与
  「吃的提示词」都从它读），标签仍是提示词前 `_LABEL_CHARS` 字；
- 参考端产物取自 ComfyUI history 的 images，目标端取自引擎 `artifacts` —— 那里面**混着
  sidecar `.json`**（`api.py:103 / :117` 每条产物后面都跟着一个），只留媒体扩展名，
  sidecar 既不进历史也不进计数；
- 页 id 由提交时前端带（`?page=image` 查询参数）：引擎请求体不吃额外字段
  （`schema.py:63` 未知字段直接 `request_field_unknown`），页落点只能走这一条。
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import PurePosixPath

from aiohttp import web

from neostudio import paths, timing_ledger

logger = logging.getLogger(__name__)

MAX_TASKS = 200          # 历史上限：超了从最旧的终态砍
LIST_LIMIT = 48          # 面板一次拉走的条数
TTL_SECONDS = 7 * 24 * 60 * 60   # 终态保留 7 天
STALE_MESSAGE = "服务重启，任务状态已中断"
ACTIVE_STATUSES = ("queued", "running")
_LABEL_CHARS = 40
# 页 id 兜底表（与前端路由同名）：前端提交带的 page 优先，这里只认家族。
TASK_PAGES = {"image": "image", "video": "video"}
# 媒体扩展名白名单：与前端 lib/media-kind.ts 同一套。sidecar `.json` 不算产物。
MEDIA_EXTS = frozenset({
    "png", "jpg", "jpeg", "gif", "webp", "avif", "bmp", "svg",
    "mp4", "webm", "mov", "m4v", "mkv", "avi",
    "mp3", "wav", "ogg", "m4a", "aac", "flac",
})
# 内存里留多久写放大缓存 / 页落点：只保最近这些条（面板轮询是 2s 一发，用不到更多）。
_CACHE_KEEP = 500

_SCHEMA = """
CREATE TABLE IF NOT EXISTS studio_tasks (
    job_id         TEXT PRIMARY KEY,
    kind           TEXT NOT NULL DEFAULT '',
    family         TEXT NOT NULL DEFAULT '',
    status         TEXT NOT NULL DEFAULT '',
    stage          TEXT NOT NULL DEFAULT '',
    step           INTEGER NOT NULL DEFAULT 0,
    steps          INTEGER NOT NULL DEFAULT 0,
    label          TEXT NOT NULL DEFAULT '',
    page           TEXT NOT NULL DEFAULT '',
    request_json   TEXT NOT NULL DEFAULT '',
    artifacts_json TEXT NOT NULL DEFAULT '[]',
    count          INTEGER NOT NULL DEFAULT 0,
    code           TEXT NOT NULL DEFAULT '',
    error          TEXT NOT NULL DEFAULT '',
    created        REAL NOT NULL DEFAULT 0,
    updated        REAL NOT NULL DEFAULT 0,
    started        REAL,
    finished       REAL
);
CREATE INDEX IF NOT EXISTS idx_studio_tasks_created ON studio_tasks(created DESC);
CREATE INDEX IF NOT EXISTS idx_studio_tasks_status ON studio_tasks(status);
"""

# 写放大控制：面板展开时每 2s 轮一次 /engine/jobs，状态没变就不写库（参考端 _PUSH_STATE 同职责）。
_SIGNATURES: dict[str, str] = {}
# 提交时前端带的页 id 只在内存里活着（引擎契约不吃额外字段），读侧落库时按 job_id 认回来。
_PAGES: dict[str, str] = {}


def media_artifacts(names) -> list:
    """只留媒体产物，并归一到产物根内的相对名：引擎的 artifacts 是 `[png, sidecar.json]`
    这样一对（api.py:103），而且名字是**绝对路径**（`api.py` 直接交回 `Path` 串）。

    历史行要把名字交给前端拼素材坐标（`output/<相对名>`），绝对路径进那条坐标后端一句
    `path_forbidden`（`files.py:57`）—— 落库这一发就只留末段文件名，产物固定平铺落产物根。
    """
    out = []
    for name in (names or []):
        text = str(name)
        dot = text.rfind(".")
        ext = text[dot + 1:].lower() if dot >= 0 else ""
        if ext in MEDIA_EXTS:
            out.append(PurePosixPath(text.replace("\\", "/")).name or text)
    return out


def task_label(prompt) -> str:
    """行注：提示词前 `_LABEL_CHARS` 字（参考端 `_label` 同口径）。"""
    return str(prompt or "").strip()[:_LABEL_CHARS]


def _signature(snap: dict) -> str:
    """一条快照里「值得落库的那部分」：状态/阶段/步/产物数/错误，动一个才写。"""
    return "|".join([
        str(snap.get("status") or ""),
        str(snap.get("stage") or ""),
        str(snap.get("step")),
        str(snap.get("steps")),
        str(len(media_artifacts(snap.get("artifacts")))),
        str(snap.get("code") or ""),
        str(snap.get("error") or ""),
    ])


def _cache_bump(cache: dict, key: str, value: str) -> None:
    cache[key] = value
    while len(cache) > _CACHE_KEEP:
        cache.pop(next(iter(cache)))


def _epoch(value) -> float | None:
    """引擎的 started / finished 是 epoch 秒，没开始 / 没收尾就是 None：原样留着，不拿 0 装。"""
    try:
        stamp = float(value)
    except (TypeError, ValueError):
        return None
    return stamp if stamp > 0 else None


def _connect() -> sqlite3.Connection:
    path = paths.tasks_db()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    return conn


def _prune(conn: sqlite3.Connection, now: float) -> None:
    """裁剪：终态过 TTL 的删掉；还超 `MAX_TASKS` 就从最旧的终态砍（进行中的不砍）。"""
    placeholders = ",".join("?" * len(ACTIVE_STATUSES))
    conn.execute(
        f"DELETE FROM studio_tasks WHERE status NOT IN ({placeholders}) AND updated < ?",
        (*ACTIVE_STATUSES, now - TTL_SECONDS),
    )
    total = conn.execute("SELECT COUNT(*) FROM studio_tasks").fetchone()[0]
    overflow = total - MAX_TASKS
    if overflow <= 0:
        return
    rows = conn.execute(
        f"SELECT job_id FROM studio_tasks WHERE status NOT IN ({placeholders}) "
        "ORDER BY created ASC LIMIT ?",
        (*ACTIVE_STATUSES, overflow),
    ).fetchall()
    for row in rows:
        conn.execute("DELETE FROM studio_tasks WHERE job_id = ?", (row["job_id"],))

_UPSERT = """
INSERT INTO studio_tasks (
    job_id, kind, family, status, stage, step, steps, label, page,
    request_json, artifacts_json, count, code, error, created, updated, started, finished
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(job_id) DO UPDATE SET
    kind=excluded.kind, family=excluded.family, status=excluded.status,
    stage=excluded.stage, step=excluded.step, steps=excluded.steps,
    label=excluded.label, page=excluded.page,
    request_json=excluded.request_json, artifacts_json=excluded.artifacts_json,
    count=excluded.count, code=excluded.code, error=excluded.error,
    updated=excluded.updated, started=excluded.started, finished=excluded.finished
"""


def record_snapshot(snap: dict, page: str = "") -> None:
    """落一条作业快照（upsert + 裁剪）；写库失败只 warn，绝不把生成请求带崩。

    `page` 是提交时前端带的页落点（`?page=image`）：记下来给这条作业，之后读侧轮询
    也按同一页落 —— 前端切去别的页了，面板上「到该页」仍然回它自己的页。
    """
    job_id = str((snap or {}).get("id") or "").strip()
    if not job_id:
        return
    signature = _signature(snap)
    if _SIGNATURES.get(job_id) == signature:
        return                      # 面板每 2s 轮一发，状态没动就不写库
    kind = str(snap.get("kind") or "")
    request = snap.get("request") if isinstance(snap.get("request"), dict) else {}
    artifacts = media_artifacts(snap.get("artifacts"))
    given = str(page or "").strip()
    if given:
        _cache_bump(_PAGES, job_id, given)
    resolved_page = _PAGES.get(job_id) or TASK_PAGES.get(kind, "")
    try:
        conn = _connect()
        try:
            conn.execute(_UPSERT, (
                job_id, kind, str(snap.get("family") or ""),
                str(snap.get("status") or ""), str(snap.get("stage") or ""),
                int(snap.get("step") or 0), int(snap.get("steps") or 0),
                task_label(request.get("prompt")), resolved_page,
                json.dumps(request, ensure_ascii=False),
                json.dumps(artifacts, ensure_ascii=False), len(artifacts),
                str(snap.get("code") or ""), str(snap.get("error") or ""),
                float(snap.get("created") or 0.0), time.time(),
                _epoch(snap.get("started")), _epoch(snap.get("finished")),
            ))
            _prune(conn, time.time())
            conn.commit()
        finally:
            conn.close()
        _cache_bump(_SIGNATURES, job_id, signature)
    except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
        logger.warning("任务历史写库失败（不影响生成）：%s", exc)


def _row_dict(row: sqlite3.Row) -> dict:
    """库里的行 -> 前端要的形状：两份 JSON 拆回对象，键名去掉 `_json` 后缀。"""
    out = dict(row)
    for key, fallback in (("request_json", {}), ("artifacts_json", [])):
        raw = out.pop(key, "")
        try:
            out[key[:-5]] = json.loads(raw) if raw else fallback
        except (json.JSONDecodeError, TypeError):
            out[key[:-5]] = fallback
    return out


def _artifact_exists(name) -> bool:
    """这一发的成片还在不在磁盘上：历史行只记名字，文件被「删掉这张」删掉了行还在。"""
    try:
        leaf = PurePosixPath(str(name).replace("\\", "/")).name
        return bool(leaf) and (paths.out_root() / leaf).is_file()
    except OSError:
        return False


def _annotate_missing(rows: list) -> list:
    """给每条历史行补一枚 `missing`：产物非空且一条都不在产物根里 = 成片已不在。

    面板据此收起缩略图与「看图」（摆一张永远读不出来的碎图比空着更糟），改口说「产物已不在」。
    逐行一次 stat：面板一次最多读 `LIST_LIMIT` 条，这点开销换的是不再拿碎图糊人。
    """
    for row in rows:
        arts = row.get("artifacts") or []
        row["missing"] = bool(arts) and not any(_artifact_exists(n) for n in arts)
    return rows


def list_tasks(limit: int = LIST_LIMIT) -> list:
    """历史清单：进行中的排前面，其余按提交时间新在前（参考端同一条 ORDER BY）。"""
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = LIST_LIMIT
    limit = max(1, min(limit, MAX_TASKS))
    try:
        conn = _connect()
        try:
            placeholders = ",".join("?" * len(ACTIVE_STATUSES))
            rows = conn.execute(
                "SELECT * FROM studio_tasks "
                f"ORDER BY CASE WHEN status IN ({placeholders}) THEN 0 ELSE 1 END, created DESC "
                "LIMIT ?",
                (*ACTIVE_STATUSES, limit),
            ).fetchall()
        finally:
            conn.close()
    except (sqlite3.Error, OSError) as exc:
        logger.warning("任务历史读库失败：%s", exc)
        return []
    rows = _annotate_missing([_row_dict(row) for row in rows])
    # 计时摘要（采样秒/步 / 装载 / 峰值）从引擎那本追加账回填：历史行不落 metrics，
    # 没有这一发就整块不给 —— 表格里那几格保持 `—`，不编数。
    for row in rows:
        metrics = timing_ledger.metrics_for(row.get("job_id"))
        if metrics:
            row["metrics"] = metrics
    return rows


def mark_stale_active(message: str = STALE_MESSAGE) -> int:
    """服务刚起来：上次留下的 queued/running 全收进 failed —— 它们早随旧进程没了。"""
    try:
        conn = _connect()
        try:
            placeholders = ",".join("?" * len(ACTIVE_STATUSES))
            cur = conn.execute(
                "UPDATE studio_tasks SET status = 'failed', code = 'stale_task', error = ?, "
                "updated = ? WHERE status IN (" + placeholders + ")",
                (message, time.time(), *ACTIVE_STATUSES),
            )
            conn.commit()
            changed = cur.rowcount
        finally:
            conn.close()
    except (sqlite3.Error, OSError) as exc:
        logger.warning("任务历史收陈旧态失败：%s", exc)
        return 0
    if changed:
        logger.info("任务中心：%s 条陈旧作业已标记失败", changed)
    return changed


def reset_write_cache() -> None:
    """清内存里的写放大缓存与页落点：测试换数据根后用这一条，别拿上一轮的签名跳过写库。"""
    _SIGNATURES.clear()
    _PAGES.clear()


def _json(payload, status=200):
    return web.json_response(payload, status=status)


routes = web.RouteTableDef()


@routes.get("/studio/tasks")
async def tasks(request):
    """任务历史清单：面板展开时读一次（收起不轮询）。`limit` 越上限钳到 `MAX_TASKS`。"""
    try:
        limit = int(request.query.get("limit", str(LIST_LIMIT)))
    except ValueError:
        limit = LIST_LIMIT
    limit = max(1, min(limit, MAX_TASKS))
    return _json({"rows": list_tasks(limit), "limit": limit})


