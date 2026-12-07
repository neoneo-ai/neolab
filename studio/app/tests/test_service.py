"""服务层单测：引擎契约透传、未就绪显式 503、token 鉴权、静态托管 no-store。

零额外依赖：自建 aiohttp 测试服（127.0.0.1:0 随机端口）+ aiohttp 客户端，
不引 pytest-aiohttp / pytest-asyncio。
"""
import asyncio
import json

import aiohttp
from aiohttp import web

from neostudio import engine_link, handoff, keys, paths, service, sysinfo
from neostudio.engine_link import EngineHandle

TOKEN = "a" * 64


class EngineErr(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


class FakeAPI:
    def __init__(self):
        self.unloaded = False
        self.preloads = []

    def health(self):
        return {"ok": True, "device": "cpu", "cuda": False, "vram_free_mib": 0,
                "session": {}, "families": ["sd3.5", "wan2.2"]}

    def manifest(self):
        return {"version": "fake", "families": {}}

    def models(self):
        return [{"name": "m", "role": "base", "engine_family": "sd3.5",
                 "quant": "fp8", "size_gb": 1.0}]

    def submit(self, payload):
        return {"id": "j1", "status": "queued", "kind": "image"}

    def submit_video(self, payload):
        return {"id": "j2", "status": "queued", "kind": "video"}

    def jobs(self):
        return [{"id": "j1", "status": "succeeded", "artifacts": ["a.png"]}]

    def job(self, job_id):
        if job_id == "nope":
            raise EngineErr("job_not_found", f"作业不存在：{job_id}")
        return {"id": job_id, "status": "succeeded"}

    def cancel(self, job_id):
        return {"id": job_id, "status": "cancelled"}

    def unload(self):
        self.unloaded = True
        return {"unloaded": True}

    def submit_preload(self, payload):
        self.preloads.append(payload)
        return {"id": "p1", "status": "queued", "kind": "preload", "family": payload.get("family")}


def _app(api=None, unavailable=None, dist=None):
    return service.build_app(EngineHandle(api=api, unavailable=unavailable),
                             token=TOKEN, dist=dist)


async def _with_server(app, body):
    """起随机端口测试服 → 跑 body(session, base) → 收服。"""
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    try:
        async with aiohttp.ClientSession() as session:
            await body(session, f"http://127.0.0.1:{port}")
    finally:
        await runner.cleanup()


def _run(app, body):
    asyncio.run(_with_server(app, body))


def test_health_passthrough():
    async def body(s, base):
        async with s.get(f"{base}/engine/health") as r:
            assert r.status == 200
            data = await r.json()
            assert data["ok"] is True
            assert data["families"] == ["sd3.5", "wan2.2"]

    _run(_app(api=FakeAPI()), body)


def test_engine_error_code_passthrough():
    """引擎显式错误码原样上屏：job_not_found -> 404 + 同码。"""
    async def body(s, base):
        async with s.get(f"{base}/engine/jobs/nope") as r:
            assert r.status == 404
            data = await r.json()
            assert data["error"]["code"] == "job_not_found"

    _run(_app(api=FakeAPI()), body)


def test_submit_returns_202():
    async def body(s, base):
        async with s.post(f"{base}/engine/image/generate", json={"prompt": "x"}) as r:
            assert r.status == 202
            assert (await r.json())["id"] == "j1"

    _run(_app(api=FakeAPI()), body)


def test_video_submit_returns_202():
    async def body(s, base):
        async with s.post(f"{base}/engine/video/generate",
                          json={"prompt": "x", "frames": 22}) as r:
            assert r.status == 202
            assert (await r.json())["id"] == "j2"

    _run(_app(api=FakeAPI()), body)


def test_session_load_preload_proxy():
    """预装载代理（向导第 5 步）：202 + 作业快照，payload 原样透给引擎 api。"""
    api = FakeAPI()

    async def body(s, base):
        async with s.post(f"{base}/engine/session/load",
                          json={"family": "z_image", "models": {}}) as r:
            assert r.status == 202
            data = await r.json()
            assert data["id"] == "p1" and data["kind"] == "preload"
        assert api.preloads == [{"family": "z_image", "models": {}}]

    _run(_app(api=api), body)


def test_unavailable_engine_is_explicit_503():
    """引擎装不起来：显式 503 + 明细，绝不答假的 ok。"""
    detail = {"code": "engine_import_failed",
              "message": "ModuleNotFoundError: No module named 'torch'"}

    async def body(s, base):
        async with s.get(f"{base}/engine/health") as r:
            assert r.status == 503
            data = await r.json()
            assert data["error"]["code"] == "engine_import_failed"
            assert "torch" in data["error"]["message"]

    _run(_app(unavailable=detail), body)


def test_studio_info_reports_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))

    async def body(s, base):
        async with s.get(f"{base}/studio/info") as r:
            assert r.status == 200
            data = await r.json()
            assert data["app"] == "neo-studio"
            assert data["engine_ready"] is True
            assert data["data_dir"] == str(tmp_path)

    _run(_app(api=FakeAPI()), body)


# 前端 engine.ts 的 StudioInfo 声明的字段：后端少给一枚，设置页「关于」就永远少一行
# （前端读成空串就跳过那一行，不报错——这种缺项只有对着读才能发现）。
STUDIO_INFO_KEYS = [
    "app", "version", "engine_repo", "engine_version", "model_root", "install_root",
    "data_dir", "data_dir_note", "input_root", "out_root", "uploads_root", "logs_dir",
    "configs_dir", "gallery_dir", "prompts_dir", "skills_dir", "recipes_dir",
    "canvas_dir", "cloud_dir", "anchor_dir", "engine_ready", "engine_unavailable",
]


def test_studio_info_covers_every_field_the_ui_reads(tmp_path, monkeypatch):
    """设置页「关于」逐行读的就是这一张表：字段名对不上，那一行不会出现在界面上。"""
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))

    async def body(s, base):
        async with s.get(f"{base}/studio/info") as r:
            data = await r.json()
            missing = [k for k in STUDIO_INFO_KEYS if k not in data]
            assert missing == [], f"前端要读的字段后端没给：{missing}"
            assert data["data_dir_note"] == data["note"], "新名与旧名同源：改名不拆桥"
            assert data["engine_unavailable"] is None
            assert data["version"], "版本号空着，关于那一行就只剩产品名"

    _run(_app(api=FakeAPI()), body)


def test_studio_memory_reports_ram_vram_or_explicit_none():
    """顶栏「队列」的读数条：读得出就是正整数 MiB，读不出给 null（前端那一格跟着收起）。

    显存两枚是 NVML 驱动级口径（sysinfo.py 第 2 条）：这台机器没有 NVML 也读不出，
    键必须在、值是 null —— 面板不能拿 `undefined` 当 0 使。
    """
    async def body(s, base):
        async with s.get(f"{base}/studio/memory") as r:
            assert r.status == 200
            data = await r.json()
            assert set(data) == {"ram_used_mb", "ram_total_mb", "vram_used_mb", "vram_total_mb"}
            if sysinfo.memory_pair() is None:
                assert data["ram_used_mb"] is None and data["ram_total_mb"] is None
            else:
                assert data["ram_total_mb"] > 0
                assert 0 <= data["ram_used_mb"] <= data["ram_total_mb"]
            if sysinfo.vram_pair() is None:
                assert data["vram_used_mb"] is None and data["vram_total_mb"] is None
            else:
                assert data["vram_total_mb"] > 0
                assert 0 <= data["vram_used_mb"] <= data["vram_total_mb"]

    _run(_app(api=FakeAPI()), body)


def test_static_no_store_and_spa_fallback(tmp_path):
    (tmp_path / "index.html").write_text("<!doctype html><title>ns</title>", encoding="utf-8")
    (tmp_path / "app.js").write_text("console.log(1)", encoding="utf-8")

    async def body(s, base):
        async with s.get(f"{base}/app.js") as r:
            assert r.status == 200
            assert r.headers["Cache-Control"] == "no-store"
        async with s.get(f"{base}/tasks") as r:  # SPA 路由无扩展名 -> index.html
            assert r.status == 200
            assert "ns" in await r.text()

    _run(_app(api=FakeAPI(), dist=tmp_path), body)


def test_static_missing_dist_is_explicit(tmp_path):
    """前端没构建：显式 web_dist_missing，不白屏装样子。"""
    empty = tmp_path / "nope"

    async def body(s, base):
        async with s.get(f"{base}/") as r:
            assert r.status == 503
            data = await r.json()
            assert data["error"]["code"] == "web_dist_missing"

    _run(_app(api=FakeAPI(), dist=empty), body)


def test_static_path_traversal_rejected(tmp_path):
    (tmp_path / "index.html").write_text("<!doctype html>", encoding="utf-8")

    async def body(s, base):
        async with s.get(f"{base}/..%2f..%2fwin.ini") as r:
            assert r.status in (403, 404)

    _run(_app(api=FakeAPI(), dist=tmp_path), body)


def test_token_middleware_blocks_non_loopback():
    """非回环对端必须带 token；回环放行（本机浏览器直连）。"""
    mw = service.auth_middleware(TOKEN)

    class Req:
        path = "/engine/health"
        remote = "10.0.0.5"

        def __init__(self, headers, query=None):
            self.headers = headers
            self.query = query or {}

    async def handler(request):
        return web.json_response({"ok": True})

    async def body():
        blocked = await mw(Req({}), handler)
        assert blocked.status == 403
        assert json.loads(blocked.body)["error"]["code"] == "token_required"
        ok = await mw(Req({"X-Neo-Token": TOKEN}), handler)
        assert ok.status == 200
        # <img src> / EventSource 发不出请求头：查询参数是合法通道。
        ok_qs = await mw(Req({}, {"neo_token": TOKEN}), handler)
        assert ok_qs.status == 200
        bad_qs = await mw(Req({}, {"neo_token": "wrong"}), handler)
        assert bad_qs.status == 403

    asyncio.run(body())



# ============ 窗口先出、引擎后台装：装配中的显式口径（engine_starting / 启动进度面） ============

STARTING_DETAIL = {"code": "engine_import_failed", "message": "ModuleNotFoundError: No module named 'torch'"}


def _starting_handle():
    return engine_link.EngineHandle(state=engine_link.STATE_STARTING)


def test_engine_starting_is_not_engine_stopped():
    """装配中：503 + engine_starting + 阶段话。装失败才是 engine_import_failed —— 两件事不能混。"""
    async def body(s, base):
        async with s.get(f"{base}/engine/health") as r:
            assert r.status == 503
            data = await r.json()
            assert data["error"]["code"] == "engine_starting"
            assert "引擎启动中" in data["error"]["message"]

    _run(_app_starting(), body)


def _app_starting():
    """装配中的服务：build_app 吃 starting 态句柄（端口与接口先出，引擎还没装完）。"""
    return service.build_app(_starting_handle(), token=TOKEN)


def test_startup_status_reports_stages_and_publishes_api():
    """启动进度面：装配中出 stage 明细；后台装配完成后 /engine/* 与状态同时转 ready（同一份 api）。"""
    handle = _starting_handle()
    handle.stage("torch", "引擎依赖就绪（torch 2.9）")
    handle.stage("api", "引擎模块就绪")
    app = service.build_app(handle, token=TOKEN)

    async def body(s, base):
        async with s.get(f"{base}/studio/startup/status") as r:
            assert r.status == 200
            data = await r.json()
            assert data["state"] == "starting"
            assert data["engine_ready"] is False
            assert data["stage"] == "引擎模块就绪"
            assert [x["text"] for x in data["stages"]] == ["引擎依赖就绪（torch 2.9）", "引擎模块就绪"]
        async with s.get(f"{base}/engine/health") as r:
            assert r.status == 503   # 还没装完
        # 装配线程的落点：整份交 api + 落态（这里手动模拟那一发）
        handle.api, handle.state = FakeAPI(), engine_link.STATE_READY
        async with s.get(f"{base}/engine/health") as r:
            assert r.status == 200   # 就绪那一刻起，同一份口直接通
        async with s.get(f"{base}/studio/startup/status") as r:
            data = await r.json()
            assert data["state"] == "ready" and data["engine_ready"] is True
        async with s.get(f"{base}/studio/info") as r:
            data = await r.json()
            assert data["engine_state"] == "ready" and data["engine_ready"] is True

    _run(app, body)


def test_startup_progress_sse_closes_on_terminal():
    """进度流：终态（ready / failed）必发 final 收流 —— 启动页不能对着一条不关的流干等。"""
    for state, expect_final in ((engine_link.STATE_READY, True), (engine_link.STATE_FAILED, True)):
        handle = engine_link.EngineHandle(
            api=FakeAPI() if state == engine_link.STATE_READY else None,
            unavailable=None if state == engine_link.STATE_READY else STARTING_DETAIL,
            state=state)
        app = service.build_app(handle, token=TOKEN)

        async def body(s, base, h=handle):
            async with s.get(f"{base}/studio/startup/progress") as r:
                assert r.status == 200
                events = []
                async for raw in r.content.iter_any():
                    events.append(raw.decode("utf-8"))
                    if "event: final" in raw.decode("utf-8"):
                        break
                joined = "".join(events)
                assert "event: progress" in joined
                assert ("event: final" in joined) == expect_final
                assert h.progress()["state"] == state

        _run(app, body)


def test_start_build_reports_failure_off_the_bind_path():
    """后台装配：立刻交回 starting 态（端口不等引擎），失败明细在装配线程里落齐。"""
    import os
    import time

    os.environ["NEO_ENGINE_LAB"] = r"D:\__no_such_neo_engine_lab__"
    try:
        handle = engine_link.start_build(device="cuda")
        assert handle.state == engine_link.STATE_STARTING
        assert handle.api is None
        deadline = time.monotonic() + 20
        while handle.state == engine_link.STATE_STARTING and time.monotonic() < deadline:
            time.sleep(0.05)
        assert handle.state == engine_link.STATE_FAILED
        assert handle.unavailable["code"] == "engine_repo_missing"
        assert handle.progress()["stages"], "装配段没记下来，启动页就无阶段可报"
    finally:
        os.environ.pop("NEO_ENGINE_LAB", None)


def _startup_app(tmp_path, handle):
    """带引擎句柄的 app：启动进度面与 /engine/* 读的是同一份句柄（build_app 直接挂上）。"""
    return service.build_app(handle, token=TOKEN, dist=tmp_path)


def _get(path, tmp_path, handle):
    async def run():
        app = _startup_app(tmp_path, handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        try:
            async with aiohttp.ClientSession() as session:
                return await _drain(path, session, port)
        finally:
            await runner.cleanup()

    async def _drain(path, session, port):
        async with session.get(f"http://127.0.0.1:{port}{path}") as resp:
            body = await resp.text()
            return resp.status, body

    return asyncio.run(run())


def test_startup_version_answers_without_engine(tmp_path):
    """/studio/version 是壳的「服务接上没」判据：引擎还在后台装（甚至装挂了）它也得答得出 neo-studio。"""
    status, body = _get("/studio/version", tmp_path, EngineHandle())
    assert status == 200
    payload = json.loads(body)
    assert "neo-studio" in payload["app"]
    assert payload["version"]


def test_startup_state_starts_not_failed(tmp_path):
    """没装完 = starting，不是 failed。"""
    handle = EngineHandle()
    handle.stage("deps", "正在装载引擎依赖（torch）")
    status, body = _get("/studio/startup/status", tmp_path, handle)
    assert status == 200
    payload = json.loads(body)
    assert payload["state"] == engine_link.STATE_STARTING
    assert payload["engine_ready"] is False
    assert payload["stages"], "启动页要按真实阶段画进度，装配段要记下来"
    assert payload["stage"] == payload["stages"][-1]["text"]


def test_startup_status_follows_the_handle(tmp_path):
    """句柄就绪 → 进度面立刻就绪；装配失败 → 摆出真实 code，不写假成功。"""
    ok = EngineHandle(api=FakeAPI())
    _, body = _get("/studio/startup/status", tmp_path, ok)
    payload = json.loads(body)
    assert payload["state"] == "ready" and payload["engine_ready"] is True

    broken = EngineHandle(unavailable={"code": "engine_import_failed", "message": "缺 torch"})
    _, body = _get("/studio/startup/status", tmp_path, broken)
    payload = json.loads(body)
    assert payload["state"] == "failed"
    assert payload["engine_unavailable"]["code"] == "engine_import_failed"
    # 同一条口径喂给 /engine/health：装配中就是 503 engine_starting，不是「引擎未启动」
    status, body = _get("/engine/health", tmp_path, EngineHandle())
    assert status == 503
    assert json.loads(body)["error"]["code"] == "engine_starting"


def test_startup_progress_stream_closes_when_terminal(tmp_path):
    """SSE 到终态要收流，不能吊着启动页永远转。"""
    app = _startup_app(tmp_path, EngineHandle(api=FakeAPI()))
    status, body = _get("/studio/startup/progress", tmp_path, app[keys.ENGINE_KEY])
    assert status == 200
    events = [line[len("data: "):] for line in body.splitlines() if line.startswith("data: ")]
    assert events, "进度流一发自签都要有"
    assert json.loads(events[-1])["state"] == "ready"


def test_ready_line_is_machine_readable(tmp_path, capsys):
    """`NEO_READY {json}` 是 app/desktop.py 唯一认的握手行：host/port/token 只在这行给。"""
    from neostudio import launcher

    handle = EngineHandle()
    app = _startup_app(tmp_path, handle)
    launcher.emit_ready(app, "127.0.0.1", 8765, "loopback", 8765, 7, handle)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("NEO_READY ")]
    assert len(lines) == 1
    payload = json.loads(lines[0][len("NEO_READY "):])
    assert payload["host"] == "127.0.0.1" and payload["port"] == 8765
    assert payload["token"] == app[keys.TOKEN_KEY]
    assert payload["generation"] == 7
    assert payload["engine_state"] == "starting", "端口就绪时引擎多半还在后台装，照实说"


def test_handoff_and_ready_line_land_after_bind(tmp_path, monkeypatch):
    """握手与就绪行是 on_startup 里出的：那时端口已 bind，壳接上就能直接打接口。

    就绪判定不等引擎装配 —— 引擎此刻多半还在后台装（这一发把引擎仓库指到不存在的路径，
    装配线程立刻失败，端口与握手照样端出来）。
    """
    from neostudio import launcher

    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    monkeypatch.setenv("NEO_ENGINE_LAB", str(tmp_path / "no-engine-lab"))
    paths.reset_path_cache()
    captured = {}

    def fake_run_app(app, **kwargs):
        captured["app"] = app
        captured["kwargs"] = kwargs

    monkeypatch.setattr(launcher.web, "run_app", fake_run_app)
    launcher.main(["--port", "0"])
    app = captured["app"]
    port = int(captured["kwargs"]["port"])

    hooks = [h for h in app.on_startup if getattr(h, "__name__", "") == "_handoff_on_startup"]
    assert hooks, "握手没挂在 on_startup 上 —— 端口 bind 之前壳就会扑空"
    asyncio.run(hooks[0](app))

    payload = handoff.read_handoff()
    assert payload["port"] == port, "握手里的端口必须是实际监听的那个"
    assert payload["token"] == app[keys.TOKEN_KEY]
    assert payload["generation"] >= 1

