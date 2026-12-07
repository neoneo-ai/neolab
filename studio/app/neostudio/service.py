"""aiohttp 装配：/engine/*（引擎契约）+ /studio/*（应用层）+ 静态托管前端。

三条口径：
1. 引擎契约路由与 neo-engine-lab/docs/engine_api.md 逐字对齐，错误码原样透传。
2. 引擎装不起来 = 503 + engine_unavailable，绝不答假的 ok。
3. 静态响应带 no-store（旧 JS 被缓存端出来会与新模块拼成 ES 模块图后链接错误、整页只剩顶栏）。
"""
import asyncio
import html
import json
import mimetypes
from pathlib import Path

from aiohttp import web

from neostudio import __version__, engine_link, files, handoff, library, pairing, paths
from neostudio import settings, startup, stream, task_center, uploads
from neostudio import caps, canvas, cloud, home_layout, llm, media, model_families, model_hub
from neostudio import prompts, prompt_mirror
from neostudio import recipes, skills, sysinfo
from neostudio import pose
from neostudio.keys import (API_KEY, BOOT_CFG_KEY, DIST_KEY, ENGINE_KEY, HOST_KEY, PAIR_KEY, PORT_KEY,
                            TOKEN_KEY, UNAVAILABLE_KEY, engine_api_of)




LOOPBACK = {"127.0.0.1", "::1", "localhost"}
API_PATHS = ("/engine/", "/studio/")
# 请求体上限：画布拖放素材是 48MB（canvas.MAX_UPLOAD_BYTES），上传素材是 64MB
# （uploads.MAX_BYTES）。aiohttp 默认 1MB 会让 transport 先截断，接口层永远看不到真实原因。
MAX_BODY_BYTES = 64 * 1024 * 1024




def _json(payload, status=200):
    return web.json_response(payload, status=status)


def _err(code, message, status=400):
    return _json({"error": {"code": code, "message": message}}, status)


def _engine_error(exc):
    """引擎显式错误 -> HTTP：job_not_found 走 404，其余 400（与引擎 server.py 同口径）。"""
    code = getattr(exc, "code", "internal")
    message = getattr(exc, "message", str(exc))
    return _err(code, message, 404 if code == "job_not_found" else 400)


ENGINE_STARTING_CODE = "engine_starting"


def _active_api(app):
    """引擎 api 的唯一读法（口径见 keys.engine_api_of）：句柄优先，装配完成那一刻自动认新货。"""
    return engine_api_of(app)


def _engine_gate(app):
    """引擎口子的三种答案：就绪 = None；装配中 = 503 engine_starting；装配失败 = 503 + 明细。

    「启动中」与「已停止」是两件事，code 分开：4 秒的装配窗口不该被前端糊成「引擎已停止」，
    装配真失败时也不给「启动中」的假希望（明细原样上屏）。
    """
    if _active_api(app) is not None:
        return None
    handle = app.get(ENGINE_KEY)
    if handle is not None and handle.starting:
        return _err(ENGINE_STARTING_CODE, f"引擎启动中 · {handle.progress()['stage']}", 503)
    info = ((handle.unavailable if handle is not None else None)
            or app.get(UNAVAILABLE_KEY)
            or {"code": "engine_unavailable", "message": "引擎未初始化"})
    return _err(info["code"], info["message"], 503)



# 配对落地页配色与结构取自原桌面端 studio/web/studio/pair.html（手机浏览器直开，不依赖前端构建）。
# 参考端把「过期 / 无效 / 没用过」并成一条提示，我们保留错误码原样上屏 —— 排障时要看得见码。
PAIR_PAGE_STYLE = (
    ":root{color-scheme:dark}*{box-sizing:border-box}"
    "body{margin:0;min-height:100vh;display:flex;flex-direction:column;"
    "font-family:system-ui,-apple-system,'PingFang SC','Microsoft YaHei',sans-serif;"
    "background:#0b0d12;color:#e8ecf4;"
    "padding:26px 20px calc(26px + env(safe-area-inset-bottom))}"
    "h1{font-size:21px;margin:0 0 6px}"
    ".sub{color:#9fb0c8;font-size:14px;line-height:1.6;margin:0 0 22px}"
    ".card{border:1px solid #22283a;border-radius:14px;background:#12151f;padding:18px}"
    ".state{font-size:15px;line-height:1.7}"
    ".state b{display:block;font-size:17px;margin-bottom:6px}"
    ".ok b{color:#7ee2a8}.bad b{color:#ff9a8a}"
    "code{display:inline-block;margin-top:8px;padding:2px 8px;border-radius:6px;"
    "background:#1a1e28;border:1px solid #2a3040;color:#ff9a8a;font-size:12px;"
    "font-family:ui-monospace,Consolas,monospace;word-break:break-all}"
    ".enter{display:block;margin-top:18px;padding:14px 18px;border-radius:12px;"
    "background:#2b6ef2;color:#fff;text-align:center;text-decoration:none;font-size:17px}"
    ".link{margin-top:16px;font-size:12px;color:#7d8aa5;word-break:break-all}"
)


def _pair_page(code: str, message: str, status: int, target: str = "") -> web.Response:
    """配对落地页（手机浏览器直接打开，不依赖前端构建）：
    成功给「进入 Neo Studio」入口并 1 秒内跳带握手 token 的地址；
    失败把错误码原样写在页面上，不粉饰成「配对失败」。"""
    ok = code == "pair_ok"
    head = "配对成功" if ok else "二维码已过期或链接无效"
    jump = ""
    if target:
        safe = html.escape(target, quote=True)
        jump = (f'<a class="enter" href="{safe}">进入 Neo Studio</a>'
                f'<meta http-equiv="refresh" content="1;url={safe}">'
                f"<script>location.replace({json.dumps(target)});</script>")
    page = (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
        f"<title>连接 Neo Studio</title><style>{PAIR_PAGE_STYLE}</style></head><body>"
        "<h1>连接 Neo Studio</h1>"
        '<p class="sub">手机与电脑需连同一个 WiFi。</p>'
        '<div class="card">'
        f'<div class="state {"ok" if ok else "bad"}"><b>{head}</b>'
        f"{html.escape(message)}<br><code>{html.escape(code)}</code></div>"
        f"{jump}"
        '<div class="link">配对链接即凭据，过期或用过之后需要回电脑重新出码。</div>'
        "</div></body></html>"
    )
    return web.Response(text=page, status=status, content_type="text/html",
                        headers={"Cache-Control": "no-store"})




def auth_middleware(token: str):
    """非回环对端必须带 token；回环放行（本机浏览器直连）。桌面端口不是谁都能打的转发器。"""

    @web.middleware
    async def middleware(request: web.Request, handler):
        peer = request.remote or ""
        if peer not in LOOPBACK and request.path.startswith(API_PATHS):
            # <img src> / EventSource 发不出请求头，产物直链与进度流走查询参数。
            given = request.headers.get("X-Neo-Token", "") or request.query.get("neo_token", "")
            if given != token:
                return _err("token_required", "该端口需要桌面握手 token", 403)
        return await handler(request)


    return middleware


async def _serve_static(request: web.Request) -> web.StreamResponse:
    dist: Path = request.app[DIST_KEY]
    raw = request.match_info.get("path", "") or ""
    rel = raw.lstrip("/") or "index.html"
    target = (dist / rel).resolve()
    root = dist.resolve()
    # 路径穿越（.. / 绝对路径）一律拒；只允许 dist 内的文件。
    if root not in target.parents and target != root:
        return _err("path_forbidden", "静态资源路径越界", 403)
    if not dist.is_dir():
        return _err("web_dist_missing",
                    f"前端未构建：{dist}（npm --prefix web run build）", 503)
    if target.is_dir() or not target.is_file():
        # SPA 回退：无扩展名的路径交回 index.html，由前端路由接管。
        index = dist / "index.html"
        if not index.is_file() or "." in Path(rel).name:
            return _err("not_found", f"资源不存在：/{rel}", 404)
        target = index
    ctype, _ = mimetypes.guess_type(str(target))
    resp = web.FileResponse(target)
    if ctype:
        resp.headers["Content-Type"] = ctype
    resp.headers["Cache-Control"] = "no-store"
    return resp


def caps_payload(app) -> dict:
    """能力闸门：引擎 manifest 就绪时逐家族照抄能力位，未就绪时给显式空表。

    前端只读这一张表（`/studio/caps` 与 `/studio/info` 的 `caps` 同源），各页不各自判断。
    `llm_ready` = 本机这一档发得出去吗（`llm.is_ready()`，不发网络请求）：要密钥的档看密钥在不在，
    本机 / 局域网档（LM Studio、Ollama、自建档）只看端点填没填 —— 没就位就是没这一发：
    提示词增强 / 图片反推 / 画布三条 LLM 链全部不出控件。
    """
    api = _active_api(app)
    manifest = None
    if api is not None:
        try:
            manifest = api.manifest()
        except Exception:
            manifest = None
    return caps.build(manifest, llm_ready=llm.is_ready())


def build_app(handle: engine_link.EngineHandle, token: str | None = None,
              dist: Path | None = None) -> web.Application:
    token = token or handoff.new_token()
    dist = dist or paths.web_dist()
    app = web.Application(middlewares=[auth_middleware(token)], client_max_size=MAX_BODY_BYTES)
    app[API_KEY] = handle.api
    app[UNAVAILABLE_KEY] = handle.unavailable
    app[ENGINE_KEY] = handle          # 后台装配时读侧靠这一份认新货 + 出启动进度
    app[TOKEN_KEY] = token
    app[DIST_KEY] = dist
    app[HOST_KEY] = "127.0.0.1"
    app[PORT_KEY] = 0
    app[PAIR_KEY] = pairing.PairingStore()

    # 开机第一件事：把上次没收尾的 queued/running 收进 failed —— 它们早随旧进程没了，
    # 面板里不该挂着一条永远跑不完的进度（参考端 studio/task_center.py:123 同口径）。
    async def _stale_tasks_on_startup(_app):
        task_center.mark_stale_active()

    app.on_startup.append(_stale_tasks_on_startup)


    routes = web.RouteTableDef()

    def guard():
        """引擎口子的统一闸门：装配中 503 engine_starting，装配失败 503 + 明细，就绪放行。"""
        return _engine_gate(app)

    @routes.get("/engine/health")
    async def health(request):
        blocked = guard()
        return blocked if blocked else _json(_active_api(request.app).health())

    @routes.get("/engine/manifest")
    async def manifest(request):
        blocked = guard()
        return blocked if blocked else _json(_active_api(request.app).manifest())

    @routes.get("/engine/models")
    async def models(request):
        blocked = guard()
        return blocked if blocked else _json({"models": _active_api(request.app).models()})

    @routes.post("/engine/image/generate")
    async def generate(request):
        blocked = guard()
        if blocked:
            return blocked
        try:
            snap = _active_api(request.app).submit(await request.json())
        except Exception as exc:
            return _engine_error(exc)
        # 落一条历史（`?page=` 是前端带的页落点，引擎请求体不吃额外字段 —— schema.py:63 未知字段直接拒）
        task_center.record_snapshot(snap, request.query.get("page", ""))
        return _json(snap, 202)

    @routes.post("/engine/video/generate")
    async def generate_video(request):
        blocked = guard()
        if blocked:
            return blocked
        try:
            snap = _active_api(request.app).submit_video(await request.json())
        except Exception as exc:
            return _engine_error(exc)
        task_center.record_snapshot(snap, request.query.get("page", ""))
        return _json(snap, 202)

    @routes.get("/engine/jobs")
    async def jobs(request):
        blocked = guard()
        if blocked:
            return blocked
        snaps = _active_api(request.app).jobs()
        # 读侧落库：引擎的 JobStore 是进程内存的、不带回调（jobs.py:41），面板每 2s 轮这一发
        # 就是历史唯一的写入时机（task_center 按状态签名去重，状态没动不写库）。
        for snap in snaps:
            task_center.record_snapshot(snap)
        return _json({"jobs": snaps})

    @routes.get("/engine/jobs/{job_id}")
    async def job(request):
        blocked = guard()
        if blocked:
            return blocked
        try:
            snap = _active_api(request.app).job(request.match_info["job_id"])
        except Exception as exc:
            return _engine_error(exc)
        task_center.record_snapshot(snap)
        return _json(snap)

    @routes.post("/engine/jobs/{job_id}/cancel")
    async def cancel(request):
        blocked = guard()
        if blocked:
            return blocked
        try:
            return _json(_active_api(request.app).cancel(request.match_info["job_id"]))
        except Exception as exc:
            return _engine_error(exc)

    @routes.post("/engine/session/load")
    async def preload(request):
        blocked = guard()
        if blocked:
            return blocked
        try:
            snap = _active_api(request.app).submit_preload(await request.json())
        except Exception as exc:
            return _engine_error(exc)
        # 预装载作业也落历史：向导的就绪探测与监控页吃同一张作业表（kind="preload"）
        task_center.record_snapshot(snap, request.query.get("page", ""))
        return _json(snap, 202)

    @routes.post("/engine/session/unload")
    async def unload(request):
        blocked = guard()
        return blocked if blocked else _json(_active_api(request.app).unload())

    async def _file_response(root: Path, name: str, label: str) -> web.StreamResponse:
        """根目录内出文件：越界 403、不存在 404，口径与产物根一致。"""
        try:
            target = files.resolve_in(root, name, label)
            ctype = files.media_type(target)
        except files.FileError as exc:
            status = {"file_not_found": 404, "path_forbidden": 403}.get(exc.code, 400)
            return _err(exc.code, exc.message, status)
        resp = web.FileResponse(target)
        resp.headers["Content-Type"] = ctype
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @routes.get("/engine/files/{name}")
    async def artifact(request):
        blocked = guard()
        if blocked:
            return blocked
        return await _file_response(paths.out_root(), request.match_info["name"], "产物")

    @routes.get("/engine/inputs/{name}")
    async def input_file(request):
        """输入目录素材直链：素材方块挑图与缩略图都走这一条（出文件不依赖引擎就绪）。"""
        return await _file_response(paths.input_root(), request.match_info["name"], "输入素材")

    @routes.post("/engine/uploads")
    async def upload(request):
        reader = await request.multipart()
        if reader is None:
            return _err("upload_body_invalid", "需要 multipart 请求体", 400)
        filename, data = "", b""
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "file":
                filename = part.filename or ""
                data = await part.read(decode=False)
                break
        if not filename:
            return _err("upload_file_missing", "multipart 里没有 file 字段", 400)
        try:
            saved = uploads.save_upload(paths.uploads_root(), filename, data,
                                        library.next_upload_seq())
        except uploads.UploadError as exc:
            return _err(exc.code, exc.message, 400)
        # M9b：交回与 /studio/media/take 逐位一致的素材行（id + 直链 + 尺寸 + path）。
        # 上传一份和从素材库挑一份，前端从此读同一种响应；path 保留，引擎 refs 吃这条。
        return _json(media.asset_row("input", Path(saved["path"]), media._token(request)), 201)

    @routes.get("/engine/jobs/{job_id}/events")
    async def events(request):
        blocked = guard()
        return blocked if blocked else await stream.job_events(request)

    @routes.get("/studio/settings")
    async def get_settings(request):
        return _json(settings.current(request.app.get(BOOT_CFG_KEY)))

    @routes.post("/studio/settings")
    async def put_settings(request):
        try:
            settings.update(await request.json())
        except settings.SettingError as exc:
            return _err(exc.code, exc.message, 400)
        return _json({"settings": settings.current(request.app.get(BOOT_CFG_KEY))})

    @routes.get("/studio/outputs")
    async def get_outputs(request):
        limit = int(request.query.get("limit", "60"))
        return _json({
            "out_root": str(paths.out_root()),
            "outputs": library.outputs(limit),
            "uploads_root": str(paths.uploads_root()),
            "uploads": library.inputs(limit),
        })

    @routes.get("/studio/inputs")
    async def get_inputs(request):
        """输入目录清单 + 数据目录与回落说明：素材方块「从输入目录挑」用这一条。"""
        return _json({
            "input_root": str(paths.input_root()),
            "data_dir": str(paths.data_dir()),
            "note": paths.data_dir_note(),
            "inputs": library.inputs(int(request.query.get("limit", "60"))),
        })

    @routes.get("/studio/pair")
    async def pair(request):
        """配对面板数据：出码基址 + 长期直链 + 网卡顺序（局域网没开就明说）。"""
        host = request.app[HOST_KEY]
        port = request.app[PORT_KEY]
        token = request.app[TOKEN_KEY]
        lan_ips = pairing.lan_candidates() if host != "127.0.0.1" else []
        lan_ip = lan_ips[0] if lan_ips else ""
        base = lan_ip or "127.0.0.1"
        return _json({
            "listen": "lan" if host != "127.0.0.1" else "loopback",
            "lan_ip": lan_ip,
            "lan_ips": lan_ips,
            "loopback_url": f"http://127.0.0.1:{port}/",
            "pair_base": f"http://{base}:{port}/pair",
            "direct_url": f"http://{base}:{port}/?neo_token={token}",
            "ttl": request.app[PAIR_KEY].ttl,
            "note": ("同一局域网的设备扫码即可 · 令牌 5 分钟过期、用过即作废" if lan_ip
                     else "局域网监听未开启：只有本机能访问"),
        })

    @routes.post("/studio/pair/token")
    async def pair_token(request):
        """出一枚一次性配对令牌（二维码内容）。局域网没开 = 显式拒绝，不退回 127.0.0.1 的假码。"""
        host = request.app[HOST_KEY]
        port = request.app[PORT_KEY]
        if host == "127.0.0.1":
            return _err("pair_listen_disabled",
                        "局域网监听未开启：设置里把监听切成全部网卡并保存后重开服务", 409)
        lan_ip = pairing.primary_lan_ip()
        if not lan_ip:
            return _err("pair_no_lan_ip", "找不到可出码的局域网地址（本机没有私网 IPv4）", 409)
        issued = request.app[PAIR_KEY].issue()
        issued["lan_ip"] = lan_ip
        issued["pair_url"] = f"http://{lan_ip}:{port}/pair?token={issued['pair_token']}"
        return _json(issued, 201)

    @routes.get("/pair")
    async def pair_redeem(request):
        """手机侧扫码落地页：验中一次性令牌才交出长期握手 token（这条路径本身公开）。"""
        try:
            request.app[PAIR_KEY].redeem(request.query.get("token", ""))
        except pairing.PairingError as exc:
            return _pair_page(exc.code, exc.message, 403)
        host_ip = (request.host or "").split(":")[0] or "127.0.0.1"
        target = f"http://{host_ip}:{request.app[PORT_KEY]}/?neo_token={request.app[TOKEN_KEY]}"
        return _pair_page("pair_ok", "配对成功，正在进入", 200, target)


    @routes.get("/studio/caps")
    async def caps_route(request):
        """能力闸门单独一条：前端启动时先取这张表，再决定各页出不出控件。"""
        return _json(caps_payload(request.app))

    @routes.get("/studio/memory")
    async def memory(request):
        """顶栏「队列」的「内存」那一格：浏览器直连拿不到实时内存，读数只能出自服务进程。
        读不出给 None —— 前端那一格跟着收起，不拿旧值装新读数。"""
        return _json(sysinfo.memory_payload())

    @routes.get("/studio/telemetry")
    async def telemetry(request):
        """监控页（M22）的逐卡遥测：NVML 优先，装不上落 `nvidia-smi`，两条都没有 = unavailable。

        读数放线程里跑：NVML 是同步驱动调用，smi 那一路最长 2s 子进程 —— 直接 await 会把
        SSE 进度流与其它请求一起卡住。内存/显存那四枚与 /studio/memory 同一口径。
        """
        return _json(await asyncio.to_thread(sysinfo.telemetry_payload))

    @routes.get("/studio/version")
    async def version_route(request):
        """壳与启动页的就绪判据专用一条：服务 bind 完就答，绝不等引擎装配。

        键名与 /studio/info 同源（app 含「neo-studio」）—— 桌面壳 startup_progress 与启动页都只认
        这一发。刻意做轻：不碰引擎、不跑 git、不读配置，端口一就绪它就得能答。
        """
        return _json({"app": "neo-studio", "version": __version__})

    @routes.get("/studio/info")
    async def info(request):
        # 引擎那三位与 /studio/startup/status 同源：前端只有一份真值可读
        progress = startup.status_payload(request.app)
        return _json({
            "app": "neo-studio",
            "version": __version__,
            "engine_repo": str(paths.engine_lab_root()),
            "engine_version": engine_link.engine_version(),
            "model_root": str(paths.model_root()),
            "install_root": str(paths.install_root()),
            "data_dir": str(paths.data_dir()),
            "input_root": str(paths.input_root()),
            "out_root": str(paths.out_root()),
            "uploads_root": str(paths.uploads_root()),
            "logs_dir": str(paths.logs_dir()),
            "configs_dir": str(paths.configs_dir()),
            "gallery_dir": str(paths.gallery_dir()),
            "prompts_dir": str(paths.prompts_dir()),
            "skills_dir": str(paths.skills_dir()),
            "recipes_dir": str(paths.recipes_dir()),
            "canvas_dir": str(paths.canvas_dir()),
            "cloud_dir": str(paths.cloud_dir()),
            "cloud": cloud.status_payload(),
            "anchor_dir": str(paths.anchor_dir()),
            "note": paths.data_dir_note(),
            # 前端（设置页「关于」）按 data_dir_note 读这一份：与 /studio/settings 同名字，note 是旧名，留着不拆桥。
            "data_dir_note": paths.data_dir_note(),
            "engine_ready": progress["engine_ready"],
            "engine_unavailable": progress["engine_unavailable"],
            "engine_state": progress["state"],
            "engine_stage": progress["stage"],
            "caps": caps_payload(request.app),
        })

    app.add_routes(routes)
    # 启动进度面（/studio/startup/status + /progress）：窗口先出、引擎后台装的可见性出口。
    app.add_routes(startup.routes)
    # 迁移模块的路由（/studio/home/layout、/studio/canvas/*、/studio/media/*、/studio/prompts/*、
    # /studio/prompts/mirror、/studio/recipes/*、/studio/cloud/*、/studio/skills/*、/studio/llm/*、
    # /studio/pose/*、/studio/models/*）：全是纯文件读写与远程调用，不依赖引擎就绪（LLM 那一发的闸门是
    # 「有没有密钥」，不是引擎；模型库的目录设置同理——引擎没起来也要能把目录规则配完）。
    # 取件 hub 的进度落点也在数据根（`.part` 进模型根目标目录），全程不依赖引擎就绪。
    for module in (home_layout, canvas, media, prompts, prompt_mirror, recipes, cloud, skills,
                   llm, pose, model_families, model_hub, task_center):
        app.add_routes(module.routes)
    # 姿势包静态伺服（/pose-dist/*、/models/*）挂在兜底之前：这两级前缀落在兜底里会拿到前端 SPA。
    app.add_routes(pose.static_routes)
    # 静态兜底放最后：/engine/* 与 /studio/* 先匹配，其余落前端。
    app.add_routes([web.get("/", _serve_static), web.get("/{path:.*}", _serve_static)])
    return app


def main(argv=None) -> int:
    """桌面端口（app/desktop.py）拉起的入口：`python -m neostudio.service --host … --port …`。

    参数落回环境变量，真正的循环交给 launcher —— 就绪行 `NEO_READY {json}` 由 launcher 打，
    握手 token 与系统采纳的真实端口只在那一行给（desktop.py 逐行读 stdout 等这一行）。
    """
    import argparse
    import os

    p = argparse.ArgumentParser(prog="neostudio.service")
    p.add_argument("--host", default=os.environ.get("NEO_STUDIO_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int,
                   default=int(os.environ.get("NEO_STUDIO_PORT") or paths.DEFAULT_PORT))
    p.add_argument("--data-dir", default=os.environ.get("NEO_STUDIO_DATA", ""))
    a = p.parse_args(argv)
    os.environ["NEO_STUDIO_HOST"] = a.host
    os.environ["NEO_STUDIO_PORT"] = str(a.port)
    if a.data_dir:
        os.environ["NEO_STUDIO_DATA"] = a.data_dir
    # 延迟导入：launcher 模块级 import 本模块，互相在顶层引会成环
    from neostudio import launcher
    launcher.main(["--host", a.host, "--port", str(a.port)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


