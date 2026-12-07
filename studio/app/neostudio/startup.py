"""启动进度面：GET /studio/startup/status（JSON 快照）+ GET /studio/startup/progress（SSE）。

窗口先出、引擎后台装 —— 启动页与顶栏那句「引擎启动中 · 装载引擎模块」只能出自
`engine_link.EngineHandle` 这一份真值（装配线程逐段计时）。前端不攒第二份进度表。
SSE 收流条件 = 装配终态（ready / failed）；引擎就绪后这条流自己关，页上转常规轮询。
"""
import asyncio
import json
import time

from aiohttp import web

from neostudio.keys import API_KEY, ENGINE_KEY, HOST_KEY, PORT_KEY

POLL_SECONDS = 0.2
MAX_SECONDS = 900.0
TERMINAL = ("ready", "failed")


def status_payload(app) -> dict:
    """启动状态快照：没有装配句柄（自检直建的 app）时按「引擎在不在」兜底，不报假进度。"""
    handle = app.get(ENGINE_KEY)
    if handle is None:
        return {"state": "ready" if app.get(API_KEY) is not None else "failed",
                "engine_ready": app.get(API_KEY) is not None,
                "elapsed_ms": 0, "stage": "", "stages": [], "engine_unavailable": None}
    payload = handle.progress()
    payload["listen"] = f"http://{app.get(HOST_KEY)}:{app.get(PORT_KEY)}/"
    return payload



def _signature(payload: dict) -> tuple:
    """变化判据：态 + 段数 + 失败明细（装配逐段推进就靠这三位的变动推流）。"""
    return (payload["state"], len(payload["stages"]),
            (payload["engine_unavailable"] or {}).get("code", ""))


routes = web.RouteTableDef()


@routes.get("/studio/startup/status")
async def startup_status(request: web.Request) -> web.Response:
    return web.json_response(status_payload(request.app))


@routes.get("/studio/startup/progress")
async def startup_progress(request: web.Request) -> web.StreamResponse:
    resp = web.StreamResponse(headers={
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-store",
        "X-Accel-Buffering": "no",
    })
    await resp.prepare(request)

    async def send(event: str, payload: dict) -> bool:
        body = f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        try:
            await resp.write(body.encode("utf-8"))
            return True
        except (ConnectionResetError, ConnectionError):
            return False

    last = status_payload(request.app)
    if not await send("progress", last):
        return resp
    if last["state"] in TERMINAL:
        await send("final", last)
    else:
        started = time.monotonic()
        while True:
            await asyncio.sleep(POLL_SECONDS)
            payload = status_payload(request.app)
            if _signature(payload) != _signature(last):
                if not await send("progress", payload):
                    return resp
                last = payload
            if payload["state"] in TERMINAL:
                await send("final", payload)
                break
            if time.monotonic() - started > MAX_SECONDS:
                await send("timeout", {"state": payload["state"]})
                break
    try:
        await resp.write_eof()
    except (ConnectionResetError, ConnectionError):
        pass
    return resp
