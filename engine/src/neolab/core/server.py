"""HTTP 服务（M6-P1）：aiohttp。计划口径 = `api.py` 进程内门面 + `server.py` GPU 服务。

契约路由（`docs/engine_api.md`）：
  GET  /engine/health /engine/manifest /engine/models
  GET  /engine/jobs /engine/jobs/{job_id}
  POST /engine/image/generate（入队 202）/engine/video/generate（M7，入队 202）
       /engine/jobs/{job_id}/cancel /engine/session/load（预装载，202）/engine/session/unload
  POST /engine/dry-run?kind=image|video（解析+校验，不入队不占显存）

`EngineError.code` 映射：`job_not_found` -> 404，其余 -> 400。不静默降级。
"""
import json
import sys
import time

from aiohttp import web

from neolab.families.base import EngineError
from neolab.core.perflog import PREFIX, enabled


def _json(payload, status=200):
    return web.json_response(payload, status=status)


def _err(exc):
    status = 404 if exc.code == "job_not_found" else 400
    body = {"code": exc.code, "message": exc.message}
    if getattr(exc, "details", None):
        body["details"] = exc.details   # 结构化补充（显存账 / 文件档不吻合等），机器读
    return _json({"error": body}, status)


@web.middleware
async def access_log(request, handler):
    """每请求一行收尾日志（basalt `done_line` 同构）：方法 / 路径 / 状态 / 毫秒。

    `/engine/health` 是高频探测（桌面端轮询），不进日志；带错误码的失败响应把 code 一并落行。
    """
    if request.path == "/engine/health":
        return await handler(request)
    t0 = time.perf_counter()
    status, code = 200, None
    try:
        resp = await handler(request)
        status = resp.status
        return resp
    except web.HTTPException as exc:
        status = exc.status
        raise
    except EngineError as exc:
        status, code = 400, exc.code
        raise
    finally:
        if enabled():
            ms = round((time.perf_counter() - t0) * 1000, 1)
            code_part = f" code={code}" if code else ""
            line = (f"{PREFIX} http {request.method} {request.path} "
                    f"status={status}{code_part} {ms}ms\n")
            try:
                sys.stderr.write(line)
                sys.stderr.flush()
            except Exception:
                pass


def create_app(api):
    app = web.Application(middlewares=[access_log])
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

    @routes.post("/engine/image/batch")
    async def image_batch_route(request):
        """图像批作业入队：一作业承载 N 发（prompts[] 1..8），202 + 作业快照
        （`kind="batch_image"`，与出图同一条串行队列）。共享参数全批一致，
        逐发只有 prompts[] / seeds[] / refs 组；能力位/参数不足 = 400 显式 code。"""
        try:
            payload = await request.json()
            return _json(request.app["api"].submit_batch_image(payload), 202)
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

    @routes.post("/engine/video/batch")
    async def batch_video_route(request):
        """批量视频作业入队：一作业承载 N 发（prompts[] 1..8），202 + 作业快照
        （`kind="batch_video"`，与出图/出片同一条串行队列）。共享参数全批一致
        （进会话缓存键），prompts[] 为唯一逐发变化位；能力位/参数不足 = 400 显式 code。"""
        try:
            payload = await request.json()
            return _json(request.app["api"].submit_batch_video(payload), 202)
        except json.JSONDecodeError as e:
            return _json({"error": {"code": "request_invalid", "message": str(e)}}, 400)
        except EngineError as e:
            return _err(e)

    @routes.post("/engine/dry-run")
    async def dry_run_route(request):
        """入队前解析 + 校验（**不入队、不占显存、不读卡**）：与 submit / submit_video 共用同一条
        解析链（from_dict → resolve_* → validate*），拒绝码与逐字消息一致。烧显存前先判「家族 /
        能力位 / 码制 / 采样配对 / 素材面过不过」；kind 走查询位（image / video）。"""
        try:
            payload = await request.json()
            kind = request.query.get("kind", "image")
            if kind not in ("image", "video", "batch_image", "batch_video"):
                return _json({"error": {"code": "request_invalid",
                                        "message": f"dry-run kind 只认 image / video / batch_image / batch_video：{kind}"}}, 400)
            return _json(request.app["api"].dry_run(payload, kind))
        except json.JSONDecodeError as e:
            return _json({"error": {"code": "request_invalid", "message": str(e)}}, 400)
        except EngineError as e:
            return _err(e)

    @routes.get("/engine/jobs")
    async def jobs(request):
        return _json({"jobs": request.app["api"].jobs()})

    @routes.get("/engine/continuation/record")
    async def continuation_record_route(request):
        """成片名 → 续接记录 id（Web 恢复卡预解析「续接此段」）：没记录 = null，
        名字越界 = 400 显式 code；引擎重启不影响（记录在盘上不在内存里）。"""
        name = request.query.get("name", "")
        try:
            return _json(request.app["api"].continuation_record_for(name))
        except EngineError as e:
            return _err(e)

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
    # Windows 管道默认 gbk、UTF-8 终端/Kilo 按 UTF-8 解码 → 中文日志乱码；重配 std 流为 UTF-8
    # （控制台宽字符路径不受影响）。经 `neolab serve`（cli.main）进来时已重配过，此处幂等兜底独立入口。
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    import argparse
    p = argparse.ArgumentParser(prog="neolab-server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None,
                   help="output directory; default = env NEO_OUT_ROOT, then reports/engine")
    p.add_argument("--yield", dest="yield_mode", choices=("on", "off"), default="on",
                   help="card yielding while idle or when another program needs the card: "
                        "on = yield (default); off = keep the weights resident and never give the card back")
    p.add_argument("--yield-idle-s", dest="yield_idle_s", type=float, default=None, metavar="N",
                   help="yield after this many idle seconds (default 60; 0 = yield only under pressure)")
    p.add_argument("--yield-other-mib", dest="yield_other_mib", type=float, default=None,
                   metavar="N", help="yield once another program has taken this many MiB on the card (default 512)")
    p.add_argument("--yield-poll-s", dest="yield_poll_s", type=float, default=None, metavar="N",
                   help="card-yield watch poll interval in seconds (default 1.0)")
    a = p.parse_args(argv)
    from neolab.core.api import DEFAULT_OUT_ROOT, EngineAPI
    api = EngineAPI(device=a.device, out_root=a.out or DEFAULT_OUT_ROOT)
    app = create_app(api)
    # serve 弹性（闲置/压力让卡，FreeVideo §4 同形）：起观察线程，关停口挂 on_shutdown。
    # 旋钮全走参数（`--yield on|off` / `--yield-*`），不开 env；非法值显式失败
    # （`yield_knob_invalid`）= 服务不起来（退出码 2），不静默按缺省跑。
    try:
        watch = api.start_yield_watch(enabled=(a.yield_mode != "off"), idle_limit_s=a.yield_idle_s,
                                      other_growth_mib=a.yield_other_mib,
                                      poll_s=a.yield_poll_s)
    except EngineError as exc:
        sys.stderr.write(f"{PREFIX} serve refusing to start: {exc.code}: {exc.message}\n")
        sys.stderr.flush()
        raise SystemExit(2) from None
    app.on_shutdown.append(api.stop_yield_watch)
    if enabled():
        sys.stderr.write(f"{PREFIX} serve listening http://{a.host}:{a.port} "
                         f"device={a.device} out_root={a.out or DEFAULT_OUT_ROOT} "
                         f"yield_watch={'on' if watch is not None else 'off'}\n")
        sys.stderr.flush()
    web.run_app(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
