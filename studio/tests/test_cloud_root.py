"""M9c 云端素材根判据：索引按需缓存、`rev` 失效、离线回落、单文件原子下载、取用进输入根。

口径与 tests/test_studio_api.py 一致：自建 aiohttp 测试服 + aiohttp 客户端。
云端那一侧用**假 OSS 服**顶替（同一份索引形状、同一套 URL 拼法），判据不碰公网：
真云端的连通性由 scripts/smoke_m9.py 的实机冒烟负责，这里只钉契约。
"""
import asyncio
import io
import json
from pathlib import Path

import aiohttp
from aiohttp import web

from neostudio import cloud, paths, service
from neostudio.engine_link import EngineHandle

TOKEN = "b" * 64
DEAD_BASE = "http://127.0.0.1:1/neo/presets"   # 一眼就拒的端口：离线场景


def _data(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    paths.reset_path_cache()
    paths.ensure_dirs()
    cloud.reset_cloud_state()
    return tmp_path


def _png_bytes(width=8, height=8) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), (10, 120, 200)).save(buf, "PNG")
    return buf.getvalue()


def _jpeg_bytes(width=6, height=6) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), (200, 30, 10)).save(buf, "JPEG")
    return buf.getvalue()


class FakeOss:
    """假云端：主索引 / 目录索引 / 原文件 / 缩略图，全部按 v2 索引形状摆好。"""

    def __init__(self):
        self.main = {"version": 2, "generated_at": "2026-11-20T00:00:00Z", "directories": {}}
        self.dirs = {}
        self.files = {}
        self.app = web.Application()
        self.app.router.add_get("/neo/presets/{rest:.*}", self._handle)

    def add_dir(self, name, rev, items, tags=None):
        self.main["directories"][name] = {
            "count": len(items), "index": f"{name}/index.json", "rev": rev,
            "covers": [{"filename": items[0]["filename"],
                        "thumbnail": items[0].get("thumbnail", "")}] if items else [],
            "tags": tags or ["prompts"],
        }
        self.dirs[name] = {"version": 2, "name": name, "generated_at": rev, "items": items}

    def add_item(self, name, filename, txt="正文", mtime=100.0, kind="image"):
        thumb = f"thumbnails/{name}/{Path(filename).stem}.jpg"
        item = {"filename": filename, "type": kind, "size": 1234, "mtime": mtime,
                "txt_content": txt, "thumbnail": thumb}
        self.files[f"{name}/{filename}"] = _png_bytes()
        self.files[thumb] = _jpeg_bytes()
        return item

    async def _handle(self, request):
        rest = request.match_info["rest"]
        if rest == "index.json":
            return web.json_response(self.main)
        if rest.endswith("/index.json"):
            name = rest[: -len("/index.json")]
            if name in self.dirs:
                return web.json_response(self.dirs[name])
            return web.json_response({"error": "no such dir"}, status=404)
        blob = self.files.get(rest)
        if blob is None:
            return web.json_response({"error": "no such key"}, status=404)
        return web.Response(body=blob, content_type="image/jpeg" if rest.startswith("thumbnails/") else "image/png")


async def _serve_oss(oss):
    runner = web.AppRunner(oss.app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, runner.addresses[0][1]


def _oss_config(base):
    """把云端地址指进假服：`data/configs/oss_presets.json` 逐键覆盖随包默认值。"""
    cfg = paths.configs_dir()
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "oss_presets.json").write_text(json.dumps({
        "enabled": True, "index_url": f"{base}/index.json", "base_url": base,
        "sync_interval_hours": 24}), encoding="utf-8")


def _app():
    return service.build_app(EngineHandle(api=None, unavailable={"code": "engine_unavailable",
                                                                 "message": "测试：引擎未启动"}),
                             token=TOKEN, dist=None)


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


# ---------------------------------------------------------------------------
# 状态与清单
# ---------------------------------------------------------------------------


def test_cloud_status_then_root_dirs(tmp_path, monkeypatch):
    """进页面先读状态（不打云端）；根那一层是目录卡，封面直链走素材端点。"""
    _data(tmp_path, monkeypatch)
    oss = FakeOss()
    oss.add_dir("A", "2026-10-17T07:47:18Z",
                [oss.add_item("A", "a.png", mtime=100.0),
                 oss.add_item("A", "b.png", mtime=200.0)], tags=["prompts"])

    async def body(s, base):
        runner, port = await _serve_oss(oss)
        _oss_config(f"http://127.0.0.1:{port}/neo/presets")
        try:
            async with s.get(f"{base}/studio/cloud/status") as r:
                st = await r.json()
            assert st["success"] and st["enabled"] is True
            assert st["index_cached"] is False and st["dirs"] == 0

            async with s.get(f"{base}/studio/media/list?id=cloud") as r:
                assert r.status == 200
                data = await r.json()
            row = data["dirs"][0]
            assert row["id"] == "cloud/A" and row["name"] == "A" and row["kind"] == "dir"
            assert row["count"] == 2 and row["tags"] == ["prompts"]
            assert row["cover"] == "cloud/A/a.png"
            assert "mode=thumb" in row["cover_url"] and "root=cloud" in row["cover_url"]
            assert "neo_token=" in row["cover_url"]
            assert row["cached"] is False
            assert data["items"] == [] and data["total"] == 0

            async with s.get(f"{base}/studio/media/roots") as r:
                rows = {item["id"]: item for item in (await r.json())["roots"]}
            assert rows["cloud"]["label"] == "云端素材" and rows["cloud"]["exists"] is True

            async with s.get(f"{base}/studio/cloud/status") as r:
                st = await r.json()
            assert st["index_cached"] is True and st["dirs"] == 1 and st["items_total"] == 2
        finally:
            await runner.cleanup()

    _run(_app(), body)


def test_cloud_dir_list_paging_kind_and_urls(tmp_path, monkeypatch):
    """目录那一层：条目按 mtime 倒序、分页给 truncated，直链由后端拼好（含 token）。"""
    _data(tmp_path, monkeypatch)
    oss = FakeOss()
    oss.add_dir("A", "r1", [oss.add_item("A", "old.png", mtime=100.0),
                            oss.add_item("A", "new.png", mtime=300.0),
                            oss.add_item("A", "clip.mp4", mtime=200.0, kind="video")])

    async def body(s, base):
        runner, port = await _serve_oss(oss)
        _oss_config(f"http://127.0.0.1:{port}/neo/presets")
        try:
            async with s.get(f"{base}/studio/media/list?id=cloud/A&limit=2&offset=0") as r:
                assert r.status == 200
                data = await r.json()
            assert data["id"] == "cloud/A" and data["root"] == "cloud"
            assert data["total"] == 3 and data["truncated"] is True
            assert [i["basename"] for i in data["items"]] == ["new.png", "clip.mp4"]
            first = data["items"][0]
            assert first["id"] == "cloud/A/new.png" and first["kind"] == "image"
            assert first["thumb_ok"] is True and first["cached"] is False
            assert "mode=thumb" in first["url"] and "neo_token=" in first["url"]
            assert "mode=file" in first["src"]
            assert data["items"][1]["kind"] == "video"
            # 视频行的卡面两条（M9j）：`thumb_ok` 照旧只认图片，静封面走发布侧那张缩略图
            # （`mode=thumb` 那条口按需取），预览位要发布侧压过（索引带 `preview`）才给址
            assert data["items"][1]["thumb_ok"] is False
            assert "mode=thumb" in data["items"][1]["url"]
            assert data["items"][1]["preview_url"] == ""

            async with s.get(f"{base}/studio/media/list?id=cloud/A&kind=video") as r:
                data = await r.json()
            assert [i["basename"] for i in data["items"]] == ["clip.mp4"]

            async with s.get(f"{base}/studio/media/list?id=cloud/NOPE") as r:
                assert r.status == 404
                assert (await r.json())["code"] == "cloud_dir_unknown"
        finally:
            await runner.cleanup()

    _run(_app(), body)


def test_cloud_refresh_and_tree(tmp_path, monkeypatch):
    """refresh 强制重取主索引；云端树只有一层目录（由主索引给）。"""
    _data(tmp_path, monkeypatch)
    oss = FakeOss()
    oss.add_dir("A", "r1", [oss.add_item("A", "a.png")])
    oss.add_dir("B", "r2", [oss.add_item("B", "b.png")])

    async def body(s, base):
        runner, port = await _serve_oss(oss)
        _oss_config(f"http://127.0.0.1:{port}/neo/presets")
        try:
            async with s.post(f"{base}/studio/cloud/refresh", json={}) as r:
                assert r.status == 200
                data = await r.json()
            assert data["success"] and data["dirs"] == 2 and data["index_cached"] is True

            async with s.get(f"{base}/studio/media/tree?id=cloud") as r:
                tree = await r.json()
            assert tree["id"] == "cloud"
            assert [d["id"] for d in tree["dirs"]] == ["cloud/A", "cloud/B"]
        finally:
            await runner.cleanup()

    _run(_app(), body)


# ---------------------------------------------------------------------------
# 取文件：缩略图 / 原文件 / 正文 / 取用 / 只读
# ---------------------------------------------------------------------------


def test_cloud_thumb_and_file_download_atomically(tmp_path, monkeypatch):
    """缩略图与原文件各自按需下载：落 `.thumb/` 与 `cloud/<目录>/`，不留 `.tmp`。"""
    _data(tmp_path, monkeypatch)
    oss = FakeOss()
    oss.add_dir("A", "r1", [oss.add_item("A", "a.png")])

    async def body(s, base):
        runner, port = await _serve_oss(oss)
        _oss_config(f"http://127.0.0.1:{port}/neo/presets")
        try:
            async with s.get(f"{base}/studio/media/asset?id=cloud/A/a.png&mode=thumb") as r:
                assert r.status == 200
                assert r.headers["Content-Type"] == "image/jpeg"
                blob = await r.read()
            thumbs = list((paths.cloud_dir() / ".thumb").glob("*.jpg"))
            assert len(thumbs) == 1 and thumbs[0].read_bytes() == blob

            async with s.get(f"{base}/studio/media/asset?id=cloud/A/a.png&mode=file") as r:
                assert r.status == 200
                blob = await r.read()
            cached = paths.cloud_dir() / "A" / "a.png"
            assert cached.is_file() and cached.read_bytes() == blob
            assert not list(paths.cloud_dir().rglob("*.tmp"))
            assert cloud.cached_file("A", "a.png") == cached
        finally:
            await runner.cleanup()

    _run(_app(), body)


def test_cloud_text_comes_from_index_without_download(tmp_path, monkeypatch):
    """正文吃目录索引里的旁车预览：不下载原文件就能拿到（提示词库读侧靠这一条）。"""
    _data(tmp_path, monkeypatch)
    oss = FakeOss()
    oss.add_dir("A", "r1", [oss.add_item("A", "a.png", txt="标题：甲\n提示词：一句话")])

    async def body(s, base):
        runner, port = await _serve_oss(oss)
        _oss_config(f"http://127.0.0.1:{port}/neo/presets")
        try:
            async with s.get(f"{base}/studio/media/asset?id=cloud/A/a.png&mode=text") as r:
                assert r.status == 200
                data = await r.json()
            assert data["id"] == "cloud/A/a.png"
            assert data["text"] == "标题：甲\n提示词：一句话"
            assert cloud.cached_file("A", "a.png") is None   # 没为正文下载原文件
        finally:
            await runner.cleanup()

    _run(_app(), body)


def test_cloud_take_copies_into_input_root(tmp_path, monkeypatch):
    """云端取用：下载 → 复制进输入根 → 交回与本地取用逐位一致的那一行（201）。"""
    _data(tmp_path, monkeypatch)
    oss = FakeOss()
    oss.add_dir("A", "r1", [oss.add_item("A", "a.png")])

    async def body(s, base):
        runner, port = await _serve_oss(oss)
        _oss_config(f"http://127.0.0.1:{port}/neo/presets")
        try:
            async with s.post(f"{base}/studio/media/take", json={"id": "cloud/A/a.png"}) as r:
                assert r.status == 201
                data = await r.json()
            assert data["id"].startswith("input/") and data["kind"] == "image"
            dest = Path(data["path"])
            assert dest.is_file() and dest.parent == paths.input_root()
            assert "mode=file" in data["src"] and "neo_token=" in data["src"]
            assert (paths.cloud_dir() / "A" / "a.png").is_file()   # 取用不删缓存
        finally:
            await runner.cleanup()

    _run(_app(), body)


def test_cloud_root_is_readonly_and_bad_ids_rejected(tmp_path, monkeypatch):
    """云端是只读根：删除显式拒绝；层数不对的云端坐标显式拒绝。"""
    _data(tmp_path, monkeypatch)
    oss = FakeOss()
    oss.add_dir("A", "r1", [oss.add_item("A", "a.png")])

    async def body(s, base):
        runner, port = await _serve_oss(oss)
        _oss_config(f"http://127.0.0.1:{port}/neo/presets")
        try:
            async with s.post(f"{base}/studio/media/delete", json={"id": "cloud/A/a.png"}) as r:
                assert r.status == 403
                assert (await r.json())["code"] == "media_root_readonly"
            for bad in ("cloud", "cloud/A", "nope/a.png"):
                async with s.get(f"{base}/studio/media/asset?id={bad}&mode=file") as r:
                    assert r.status == 400
                    assert (await r.json())["code"] == "media_id_invalid"
        finally:
            await runner.cleanup()

    _run(_app(), body)


# ---------------------------------------------------------------------------
# 失效与离线
# ---------------------------------------------------------------------------


def test_cloud_dir_index_refetches_when_rev_changes(tmp_path, monkeypatch):
    """`rev` 是目录索引的唯一失效依据：主索引里 rev 变了才重取那一层。"""
    _data(tmp_path, monkeypatch)
    oss = FakeOss()
    oss.add_dir("A", "r1", [oss.add_item("A", "a.png", mtime=1.0)])

    async def body(s, base):
        runner, port = await _serve_oss(oss)
        _oss_config(f"http://127.0.0.1:{port}/neo/presets")
        try:
            async with s.get(f"{base}/studio/media/list?id=cloud/A") as r:
                assert (await r.json())["total"] == 1
            cached = cloud.dir_index_path("A")
            assert cached.is_file()
            assert json.loads(cached.read_text(encoding="utf-8"))["rev"] == "r1"

            # 云端重发这一层（rev 变了、条目多两条）：清进程内新鲜度模拟新会话
            oss.add_dir("A", "r2", [oss.add_item("A", "a.png", mtime=1.0),
                                    oss.add_item("A", "b.png", mtime=2.0),
                                    oss.add_item("A", "c.png", mtime=3.0)])
            cloud.reset_cloud_state()
            async with s.get(f"{base}/studio/media/list?id=cloud/A") as r:
                data = await r.json()
            assert data["total"] == 3
            assert json.loads(cached.read_text(encoding="utf-8"))["rev"] == "r2"
        finally:
            await runner.cleanup()

    _run(_app(), body)


def test_cloud_offline_falls_back_to_cache(tmp_path, monkeypatch):
    """云端不可达：主索引与目录索引都回落本地缓存，清单照读（离线不是错误）。"""
    _data(tmp_path, monkeypatch)
    oss = FakeOss()
    oss.add_dir("A", "r1", [oss.add_item("A", "a.png"), oss.add_item("A", "b.png")])

    async def body(s, base):
        runner, port = await _serve_oss(oss)
        _oss_config(f"http://127.0.0.1:{port}/neo/presets")
        try:
            async with s.get(f"{base}/studio/media/list?id=cloud/A") as r:
                assert (await r.json())["total"] == 2
        finally:
            await runner.cleanup()

        # 云端没了（配置指向必拒端口）+ 进程内新鲜度清空：读侧照旧，来源是缓存
        cloud.reset_cloud_state()
        _oss_config(DEAD_BASE)
        async with s.get(f"{base}/studio/media/list?id=cloud/A") as r:
            assert r.status == 200
            assert (await r.json())["total"] == 2
        async with s.get(f"{base}/studio/media/list?id=cloud") as r:
            assert r.status == 200
            assert (await r.json())["dirs"][0]["id"] == "cloud/A"
        async with s.get(f"{base}/studio/cloud/status") as r:
            assert (await r.json())["index_cached"] is True

    _run(_app(), body)


def test_cloud_offline_without_cache_is_explicit(tmp_path, monkeypatch):
    """从没同步过又连不上云端：清单显式 `cloud_offline`（503），取文件显式 `cloud_download_failed`（502）。"""
    _data(tmp_path, monkeypatch)
    _oss_config(DEAD_BASE)

    async def body(s, base):
        async with s.get(f"{base}/studio/media/list?id=cloud") as r:
            assert r.status == 503
            assert (await r.json())["code"] == "cloud_offline"
        async with s.get(f"{base}/studio/media/asset?id=cloud/A/a.png&mode=file") as r:
            assert r.status == 502
            assert (await r.json())["code"] == "cloud_download_failed"

    _run(_app(), body)
