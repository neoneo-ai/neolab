"""HTTP 服务（M6-P1）：aiohttp。计划口径 = `api.py` 进程内门面 + `server.py` GPU 服务。

契约路由（`docs/engine_api.md`）：
  GET  /engine/health /engine/manifest /engine/models
  GET  /engine/jobs /engine/jobs/{job_id}
  POST /engine/image/generate（入队 202）/engine/video/generate（M7，入队 202）
       /engine/jobs/{job_id}/cancel /engine/session/load（预装载，202）/engine/session/unload

`EngineError.code` 映射：`job_not_found` -> 404，其余 -> 400。不静默降级。
"""
import json

from aiohttp import web

from neolab.engine.families.base import EngineError


def _json(payload, status=200):
    return web.json_response(payload, status=status)


def _err(exc):
    status = 404 if exc.code == "job_not_found" else 400
    body = {"code": exc.code, "message": exc.message}
    if getattr(exc, "details", None):
        body["details"] = exc.details   # 结构化补充（显存账 / 文件档不吻合等），机器读
    return _json({"error": body}, status)


def create_app(api):
    app = web.Application()
    app["api"] = api
    routes = web.RouteTableDef()

    @routes.get("/engine/health")
    async def health(request):
        return _json(request.app["api"].health())

    @routes.get("/engine/manifest")
    async def manifest_route(request):
        return _json(request.app["api"].manifest())

    @routes.get("/engine/models")
    async def models(request):
        return _json({"models": request.app["api"].models()})

    @routes.post("/engine/image/generate")
    async def generate_route(request):
        try:
            payload = await request.json()
            return _json(request.app["api"].submit(payload), 202)
        except json.JSONDecodeError as e:
            return _json({"error": {"code": "request_invalid", "message": str(e)}}, 400)
        except EngineError as e:
            return _err(e)

    @routes.post("/engine/video/generate")
    async def generate_video_route(request):
        """视频作业入队（M7）：202 + 作业快照；能力位/参数不足 = 400 显式 code。"""
        try:
            payload = await request.json()
            return _json(request.app["api"].submit_video(payload), 202)
        except json.JSONDecodeError as e:
            return _json({"error": {"code": "request_invalid", "message": str(e)}}, 400)
        except EngineError as e:
            return _err(e)

    @routes.get("/engine/jobs")
    async def jobs(request):
        return _json({"jobs": request.app["api"].jobs()})

    @routes.get("/engine/jobs/{job_id}")
    async def job_route(request):
        try:
            return _json(request.app["api"].job(request.match_info["job_id"]))
        except EngineError as e:
            return _err(e)

    @routes.post("/engine/jobs/{job_id}/cancel")
    async def cancel_route(request):
        try:
            return _json(request.app["api"].cancel(request.match_info["job_id"]))
        except EngineError as e:
            return _err(e)

    @routes.post("/engine/session/load")
    async def preload(request):
        """预装载（常驻会话预热）：202 + 作业快照（`kind="preload"`，与生成同一条串行队列）。
        解析/预算执法在入队前：缺件与显存不够 = 400 显式 code，不进队列不装载。"""
        try:
            payload = await request.json()
            return _json(request.app["api"].submit_preload(payload), 202)
        except json.JSONDecodeError as e:
            return _json({"error": {"code": "request_invalid", "message": str(e)}}, 400)
        except EngineError as e:
            return _err(e)

    @routes.post("/engine/session/unload")
    async def unload(request):
        return _json(request.app["api"].unload())

    app.add_routes(routes)
    return app


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="neolab-server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None,
                   help="产物目录；缺省 = 环境变量 NEO_OUT_ROOT，再缺省 reports/engine")
    a = p.parse_args(argv)
    from neolab.engine.api import DEFAULT_OUT_ROOT, EngineAPI
    web.run_app(create_app(EngineAPI(device=a.device, out_root=a.out or DEFAULT_OUT_ROOT)),
                host=a.host, port=a.port)


if __name__ == "__main__":
    main()
