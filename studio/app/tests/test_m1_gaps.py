"""M1 新增件单测：产物文件服务 / 参考上传 / 设置读写 / 素材库清单。"""
import asyncio
import json

import aiohttp
from aiohttp import web

from neostudio import files, library, paths, service, settings, uploads

from neostudio.engine_link import EngineHandle

TOKEN = "a" * 64


# ---------- 产物文件服务 ----------

def test_resolve_artifact_ok(tmp_path):
    (tmp_path / "a.png").write_bytes(b"\x89PNG")
    target = files.resolve_artifact(tmp_path, "a.png")
    assert target.name == "a.png"
    assert files.media_type(target) == "image/png"


def test_resolve_artifact_rejects_traversal(tmp_path):
    for name in ("../secret.png", "sub/../../x.png", "/Windows/win.ini",
                 "C:/Windows/win.ini", "//nas/share/x.png"):
        try:
            files.resolve_artifact(tmp_path, name)
        except files.FileError as exc:
            assert exc.code == "path_forbidden", name
        else:
            raise AssertionError(f"越界路径未被拒：{name}")


def test_resolve_artifact_missing_is_explicit(tmp_path):
    try:
        files.resolve_artifact(tmp_path, "nope.png")
    except files.FileError as exc:
        assert exc.code == "file_not_found"


def test_media_type_unsupported_is_explicit(tmp_path):
    p = tmp_path / "x.exe"
    p.write_bytes(b"MZ")
    try:
        files.media_type(p)
    except files.FileError as exc:
        assert exc.code == "file_type_unsupported"


# ---------- 参考上传 ----------

def test_sanitize_name_strips_path(tmp_path):
    assert uploads.sanitize_name("C:\\Users\\tester\\Pictures\\a b.png") == "a_b.png"
    assert uploads.sanitize_name("../../etc/passwd.png") == "passwd.png"


def test_sanitize_name_rejects_unknown_type(tmp_path):
    try:
        uploads.sanitize_name("evil.exe")
    except uploads.UploadError as exc:
        assert exc.code == "upload_type_unsupported"


def test_save_upload_lands_in_uploads_root(tmp_path):
    saved = uploads.save_upload(tmp_path, "ref.png", b"\x89PNGdata", 3)
    assert saved["name"] == "0003-ref.png"
    assert saved["kind"] == "image"
    assert saved["size"] == 8
    assert (tmp_path / "0003-ref.png").read_bytes() == b"\x89PNGdata"
    assert saved["path"].endswith("0003-ref.png")


def test_save_upload_empty_and_oversize(tmp_path):
    try:
        uploads.save_upload(tmp_path, "a.png", b"", 1)
    except uploads.UploadError as exc:
        assert exc.code == "upload_empty"
    try:
        uploads.save_upload(tmp_path, "a.png", b"x" * (uploads.MAX_BYTES + 1), 1)
    except uploads.UploadError as exc:
        assert exc.code == "upload_too_large"


def test_upload_seq_no_overwrite(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    assert library.next_upload_seq() == 1
    uploads.save_upload(paths.uploads_root(), "a.png", b"1", library.next_upload_seq())
    assert library.next_upload_seq() == 2
    uploads.save_upload(paths.uploads_root(), "a.png", b"2", library.next_upload_seq())
    names = sorted(p.name for p in paths.uploads_root().iterdir())
    assert names == ["0001-a.png", "0002-a.png"], "同名不覆盖"


# ---------- 设置读写 ----------

def test_settings_update_merges_and_validates(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    settings.update({"port": 8766, "theme": "light"})
    settings.update({"theme": "dark"})
    cur = settings.current()
    assert cur["port"] == 8766 and cur["theme"] == "dark"
    assert cur["model_root"] == str(paths.model_root())
    # 「跟随系统」是选择，不是生效深浅：设置里存的就是 auto 本身
    settings.update({"theme": "auto"})
    assert settings.current()["theme"] == "auto"


def test_settings_rejects_unknown_field(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    try:
        settings.update({"evil": 1})
    except settings.SettingError as exc:
        assert exc.code == "settings_field_unknown"


def test_settings_rejects_bad_values(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    for patch, code in (({"port": 80}, "settings_port_invalid"),
                        ({"port": "abc"}, "settings_port_invalid"),
                        ({"listen": "world"}, "settings_listen_invalid"),
                        ({"theme": "neon"}, "settings_theme_invalid"),
                        ({"language": "fr"}, "settings_language_invalid"),
                        ({"frameless": "false"}, "settings_frameless_invalid")):
        try:
            settings.update(patch)
        except settings.SettingError as exc:
            assert exc.code == code, patch
        else:
            raise AssertionError(f"未通过校验：{patch}")


def test_settings_listen_modes(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    settings.update({"listen": "lan"})
    assert settings.current()["listen"] == "lan"


def test_settings_frameless_roundtrip(tmp_path, monkeypatch):
    """无边框开关：缺键 = 无边框（桌面壳建窗口径），只认布尔，落盘后 current 读回同一份。"""
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    assert settings.current()["frameless"] is True, "缺键默认无边框"
    settings.update({"frameless": False})
    assert settings.current()["frameless"] is False
    assert paths.load_config()["frameless"] is False
    settings.update({"frameless": True})
    assert settings.current()["frameless"] is True
    assert "frameless" in settings.current()["editable"]


# ---------- 素材库清单 ----------

def test_library_lists_outputs_newest_first(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    out = paths.out_root()
    out.mkdir(parents=True, exist_ok=True)
    (out / "old.png").write_bytes(b"1")
    (out / "new.png").write_bytes(b"22")
    (out / "skip.exe").write_bytes(b"3")
    items = library.outputs()
    assert [i["name"] for i in items] == ["new.png", "old.png"]
    assert items[0]["size"] == 2


# ---------- HTTP 层：M1 新路由 ----------

class ScriptedAPI:
    """按调用次数依次吐出作业快照，用来验 SSE 的增量与终态收流。"""

    def __init__(self, snapshots):
        self.snapshots = snapshots
        self.calls = 0

    def job(self, job_id):
        snap = self.snapshots[min(self.calls, len(self.snapshots) - 1)]
        self.calls += 1
        return dict(snap, id=job_id)


def _app(api=None, unavailable=None, dist=None):
    return service.build_app(EngineHandle(api=api, unavailable=unavailable),
                             token=TOKEN, dist=dist)


async def _with_server(app, body):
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


def test_files_route_streams_artifact(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    out = paths.out_root()
    out.mkdir(parents=True, exist_ok=True)
    (out / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")

    async def body(s, base):
        async with s.get(f"{base}/engine/files/shot.png") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "image/png"
            assert r.headers["Cache-Control"] == "no-store"
            assert (await r.read()).startswith(b"\x89PNG")

    _run(_app(api=ScriptedAPI([])), body)


def test_files_route_missing_and_traversal(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    paths.out_root().mkdir(parents=True, exist_ok=True)

    async def body(s, base):
        async with s.get(f"{base}/engine/files/nope.png") as r:
            assert r.status == 404
            assert (await r.json())["error"]["code"] == "file_not_found"
        async with s.get(f"{base}/engine/files/..%2f..%2fwin.ini") as r:
            assert r.status == 403
            assert (await r.json())["error"]["code"] == "path_forbidden"

    _run(_app(api=ScriptedAPI([])), body)


def test_uploads_route_lands_and_returns_path(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))

    async def body(s, base):
        form = aiohttp.FormData()
        form.add_field("file", b"\x89PNGrefdata", filename="ref.png",
                       content_type="image/png")
        async with s.post(f"{base}/engine/uploads", data=form) as r:
            assert r.status == 201
            data = await r.json()
            assert data["kind"] == "image"
            assert data["name"] == "0001-ref.png"
            from pathlib import Path
            assert Path(data["path"]).is_file()

    _run(_app(api=ScriptedAPI([])), body)


def test_uploads_route_rejects_bad_type(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))

    async def body(s, base):
        form = aiohttp.FormData()
        form.add_field("file", b"MZ", filename="evil.exe")
        async with s.post(f"{base}/engine/uploads", data=form) as r:
            assert r.status == 400
            assert (await r.json())["error"]["code"] == "upload_type_unsupported"

    _run(_app(api=ScriptedAPI([])), body)


def test_sse_emits_progress_then_final():
    snaps = [
        {"status": "queued", "stage": "queued", "step": 0, "steps": 8, "kind": "video",
         "family": "minimax_h3", "metrics": {}},
        {"status": "running", "stage": "denoise", "step": 1, "steps": 8, "kind": "video",
         "family": "minimax_h3", "metrics": {"s": 1}},
        {"status": "running", "stage": "denoise", "step": 2, "steps": 8, "kind": "video",
         "family": "minimax_h3", "metrics": {"s": 2}},
        {"status": "succeeded", "stage": "done", "step": 8, "steps": 8, "kind": "video",
         "family": "minimax_h3", "metrics": {"s": 8}, "artifacts": ["v.mp4"]},
    ]

    async def body(s, base):
        async with s.get(f"{base}/engine/jobs/j9/events") as r:
            assert r.status == 200
            assert r.headers["Content-Type"].startswith("text/event-stream")
            text = await r.text()
        events = [line for line in text.splitlines() if line.startswith("event: ")]
        assert events.count("event: progress") >= 3, events
        assert events[-1] == "event: final", "终态后服务端主动收流"
        datas = [line for line in text.splitlines() if line.startswith("data: ")]
        last = json.loads(datas[-1][len("data: "):])
        assert last["status"] == "succeeded"
        assert last["artifacts"] == ["v.mp4"]

    _run(_app(api=ScriptedAPI(snaps)), body)


def test_sse_unknown_job_is_http_error_not_stream():
    class NoJob:
        def job(self, job_id):
            exc = Exception("作业不存在")
            exc.code = "job_not_found"
            exc.message = f"作业不存在：{job_id}"
            raise exc

    async def body(s, base):
        async with s.get(f"{base}/engine/jobs/nope/events") as r:
            assert r.status == 404
            assert (await r.json())["error"]["code"] == "job_not_found"

    _run(_app(api=NoJob()), body)


def test_pair_route_reports_listen(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))

    async def body(s, base):
        async with s.get(f"{base}/studio/pair") as r:
            assert r.status == 200
            data = await r.json()
            # 默认回环档：给不出局域网 IP，配对链接退化成回环地址。
            assert data["listen"] == "loopback"
            assert data["lan_ip"] == ""
            assert data["loopback_url"].startswith("http://127.0.0.1:")
            assert "neo_token=" in data["direct_url"]
            assert data["pair_base"].endswith("/pair")
            assert data["lan_ips"] == []

    _run(_app(api=ScriptedAPI([])), body)


def test_settings_route_get_and_post(tmp_path, monkeypatch):

    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))

    async def body(s, base):
        async with s.get(f"{base}/studio/settings") as r:
            assert r.status == 200
            data = await r.json()
            assert data["port"] == 8765
        async with s.post(f"{base}/studio/settings", json={"theme": "light"}) as r:
            assert r.status == 200
            assert (await r.json())["settings"]["theme"] == "light"
        async with s.post(f"{base}/studio/settings", json={"evil": 1}) as r:
            assert r.status == 400
            assert (await r.json())["error"]["code"] == "settings_field_unknown"

    _run(_app(api=ScriptedAPI([])), body)


