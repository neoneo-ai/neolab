"""作业进度流（M1 第 3 项）：GET /engine/jobs/{id}/events（SSE）。

引擎侧只有轮询口；出片是分钟级响应，轮询口径做不到「步间进度 + 取消即时生效」。
这里按快照增量推事件，终态后服务端主动收流 —— 引擎契约不动。
"""
import asyncio
import json
import time

from aiohttp import web

from neostudio.keys import engine_api_of
from neostudio import task_center

TERMINAL = {"succeeded", "failed", "cancelled"}

POLL_SECONDS = 0.25
MAX_SECONDS = 1800.0


def _snapshot_fields(snap: dict) -> dict:
    """投一份作业快照给 `progress` 事件。

    `artifacts` 必须在：终态那一拍本函数先投出 `progress`、随后才发 `final`
    （`job_events` 里 78-86 那一串），而页面（出图 / 出片）认的是**第一个终态事件**——
    这里漏掉产物，页面就只能拿着一份没有产物的快照收口，结果区落成「已完成 · 0 张」+ 空舞台
    （2026-12-04 实机踩到：库与面板里有图，页面上什么都没有）。
    产物只在终态出现（引擎 `jobs.py:346`），非终态这一键根本不在快照里，载荷不因此变大。
    """
    fields = {
        "id": snap.get("id"),
        "status": snap.get("status"),
        "stage": snap.get("stage"),
        "step": snap.get("step"),
        "steps": snap.get("steps"),
        "kind": snap.get("kind"),
        "family": snap.get("family"),
        "metrics": snap.get("metrics"),
    }
    artifacts = snap.get("artifacts")
    if artifacts:
        fields["artifacts"] = list(artifacts)
    return fields


async def job_events(request: web.Request, poll: float = POLL_SECONDS,
                     max_seconds: float = MAX_SECONDS) -> web.StreamResponse:
    api = engine_api_of(request.app)

    job_id = request.match_info["job_id"]
    try:
        first = api.job(job_id)
    except Exception as exc:
        code = getattr(exc, "code", "internal")
        status = 404 if code == "job_not_found" else 400
        return web.json_response(
            {"error": {"code": code, "message": getattr(exc, "message", str(exc))}},
            status=status,
        )

    resp = web.StreamResponse(headers={
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-store",
        "X-Accel-Buffering": "no",
    })
    await resp.prepare(request)

    async def send(event: str, payload) -> bool:
        body = f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        try:
            await resp.write(body.encode("utf-8"))
            return True
        except (ConnectionResetError, ConnectionError):
            return False

    if not await send("progress", _snapshot_fields(first)):
        return resp

    last = _snapshot_fields(first)
    started = time.time()
    while True:
        await asyncio.sleep(poll)
        try:
            snap = api.job(job_id)
        except Exception as exc:
            await send("final", {"id": job_id, "status": "failed",
                                 "code": getattr(exc, "code", "internal")})
            break
        fields = _snapshot_fields(snap)
        if fields != last:
            if not await send("progress", fields):
                return resp
            last = fields
        if snap.get("status") in TERMINAL:
            # 终态必落库：面板没开时，这一发 SSE 是历史里唯一的终态来源
            # （读侧轮询 `/engine/jobs` 可能已经收工，引擎那份作业也会随进程走掉）。
            task_center.record_snapshot(snap)
            await send("final", snap)
            break
        if time.time() - started > max_seconds:
            await send("timeout", {"id": job_id})
            break
    try:
        await resp.write_eof()
    except (ConnectionResetError, ConnectionError):
        pass
    return resp
