"""M9j 视频卡面判据：首帧封面、预览小片、直链下发、缺 ffmpeg 时的显式回落。

钉住的事：
1. 视频行的两条卡面由**后端**拼好下发：`url` 静封面、`preview_url` 预览小片。
   前端不判扩展名、不拼址 —— token 只有服务端知道。
2. 预览只认视频：图片/文本走 `preview` 是显式拒绝，不静默给一张缩略图。
3. 缓存键含 mtime 与体积：文件换了内容就是新键；同一发编码只压一次。
4. 没有 ffmpeg 就显式 404 + 直链给空串：卡片落回 M9j 之前的样子，不比今天更差。
5. 云端行的预览是发布侧压好的那一片（按需下载），本机行才是现压的；
   云端没压过（索引不带 `preview`）就不铺预览位，不给前端留一发注定 404 的请求。
6. `.previews/` 与 `.covers/` 是隐藏目录：不进清单、不进计数。
"""
import asyncio
import json
import subprocess

import aiohttp
from aiohttp import web

from neostudio import caps, cloud, fsutil, media, paths, preview, service
from neostudio.engine_link import EngineHandle

TOKEN = "b" * 64


def _data(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    paths.reset_path_cache()
    paths.ensure_dirs()
    cloud.reset_cloud_state()
    media._CLOUD_KIND_CACHE.clear()
    return tmp_path


def _png(path, size=(24, 16)):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (10, 120, 200)).save(path, "PNG")


def _mp4(path, seconds: float = 1.0):
    """一发真视频：ffmpeg 现合成一段纯色片（本机 ffmpeg 是 imageio-ffmpeg 自带那份）。"""
    exe = preview.ffmpeg_exe()
    assert exe, "本机没有 ffmpeg：这一组判据跑不了"
    path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", f"color=c=red:s=64x48:d={seconds}", "-pix_fmt", "yuv420p",
         "-c:v", "libx264", str(path)],
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0 and path.is_file(), proc.stderr[-400:]
    return path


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


def _cloud_index(name: str = "A", items: list | None = None) -> str:
    """把云端主索引与目录索引落到本地缓存，返回 rev（与真云端同步来的落点逐位一致）。"""
    items = items if items is not None else [
        {"filename": "clip.mp4", "type": "video", "mtime": 1_700_000_002, "size": 900,
         "thumbnail": "thumbnails/A/clip.jpg", "preview": "previews/A/clip.mp4"},
        {"filename": "bare.mp4", "type": "video", "mtime": 1_700_000_003, "size": 700,
         "thumbnail": "thumbnails/A/bare.jpg"},
    ]
    rev = "2026-01-01T00:00:00Z"
    fsutil.write_json_atomic(cloud.dir_index_path(name), {"name": name, "rev": rev, "items": items})
    fsutil.write_json_atomic(cloud.index_cache_path(), {
        "directories": {name: {"count": len(items), "index": f"{name}/index.json", "rev": rev}}})
    return rev


def test_preview_and_cover_are_generated_for_local_video(tmp_path, monkeypatch):
    """一条本机视频 → 首帧 JPEG 与 480p 静音小片都出得了，且落进隐藏缓存目录。"""
    _data(tmp_path, monkeypatch)
    clip = _mp4(paths.gallery_dir() / "clip.mp4")

    cover = preview.make_cover("gallery", clip, "clip.mp4")
    assert cover.is_file() and cover.stat().st_size > 0
    assert cover.parent == preview.cover_dir() and preview.COVER_DIRNAME.startswith(".")

    film = preview.make_preview("gallery", clip, "clip.mp4")
    assert film.is_file() and film.stat().st_size > 0
    assert film.parent == preview.preview_dir()
    assert preview.PREVIEW_DIRNAME.startswith(".")

    # 缓存命中：同一发不重压（键含 mtime 与体积）
    assert preview.make_preview("gallery", clip, "clip.mp4") == film
    stamp = film.stat().st_mtime_ns
    assert preview.make_preview("gallery", clip, "clip.mp4").stat().st_mtime_ns == stamp

    # 文件换了内容就是新键：缓存不会把旧片端给新内容
    clip.write_bytes(clip.read_bytes() + b"\x00" * 4096)
    assert preview.make_preview("gallery", clip, "clip.mp4") != film


def test_preview_endpoint_serves_mp4_and_cover_jpeg(tmp_path, monkeypatch):
    """`mode=preview` 出 video/mp4、`mode=cover` 出 image/jpeg；非视频显式拒绝。"""
    _data(tmp_path, monkeypatch)
    _mp4(paths.gallery_dir() / "clip.mp4")
    _png(paths.gallery_dir() / "still.png", (30, 40))

    async def body(s, base):
        async with s.get(f"{base}/studio/media/asset?id=gallery/clip.mp4&mode=preview") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "video/mp4"
            assert len(await r.read()) > 0
        async with s.get(f"{base}/studio/media/asset?id=gallery/clip.mp4&mode=cover") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "image/jpeg"
        # 图片没有首帧可截：显式拒绝，不静默给一张缩略图
        async with s.get(f"{base}/studio/media/asset?id=gallery/still.png&mode=preview") as r:
            assert r.status == 400 and (await r.json())["code"] == "media_preview_type_unsupported"
        async with s.get(f"{base}/studio/media/asset?id=gallery/still.png&mode=cover") as r:
            assert r.status == 400 and (await r.json())["code"] == "media_preview_type_unsupported"
        # mode 必填、不给猜的机会：新两条也在 MODES 里
        async with s.get(f"{base}/studio/media/asset?id=gallery/clip.mp4&mode=nope") as r:
            assert r.status == 400 and (await r.json())["code"] == "media_mode_required"

    _run(_app(), body)


def test_preview_urls_are_backend_built(tmp_path, monkeypatch):
    """清单与归类视图的视频行带 `preview_url` 与静封面 `url`；图片行不受影响。"""
    _data(tmp_path, monkeypatch)
    _mp4(paths.gallery_dir() / "clip.mp4")
    _png(paths.gallery_dir() / "still.png", (30, 40))

    page = media.list_dir(paths.gallery_dir(), "gallery", "", 100, 0)
    media._with_urls(page, TOKEN)
    rows = {item["name"]: item for item in page["items"]}
    video = rows["clip.mp4"]
    assert video["kind"] == "video"
    assert "mode=preview" in video["preview_url"]
    assert "id=gallery%2Fclip.mp4" in video["preview_url"]   # 坐标照旧 url 编码，前端不拼址
    assert "mode=cover" in video["url"]
    assert "neo_token=" in video["preview_url"]          # 直链一律带握手 token
    image = rows["still.png"]
    assert "preview_url" not in image
    assert "mode=thumb" in image["url"]

    counts, items, _scanned = media.kind_scan("material", "video")
    assert counts["video"] == 1 and items[0]["id"] == "gallery/clip.mp4"
    assert "mode=preview" in items[0]["preview_url"]

    row = media.asset_row("gallery", paths.gallery_dir() / "clip.mp4", TOKEN)
    assert "mode=preview" in row["preview_url"] and "mode=cover" in row["url"]


def test_preview_urls_empty_without_ffmpeg(tmp_path, monkeypatch):
    """没有 ffmpeg：两条直链给空串、端点显式 404 —— 卡片落回 M9j 之前，不留坏请求。"""
    _data(tmp_path, monkeypatch)
    _mp4(paths.gallery_dir() / "clip.mp4")
    monkeypatch.setattr(preview, "ffmpeg_exe", lambda: "")
    assert preview.ffmpeg_available() is False

    page = media.list_dir(paths.gallery_dir(), "gallery", "", 100, 0)
    media._with_urls(page, TOKEN)
    video = next(item for item in page["items"] if item["name"] == "clip.mp4")
    assert video["preview_url"] == "" and video["url"] == ""

    async def body(s, base):
        async with s.get(f"{base}/studio/media/asset?id=gallery/clip.mp4&mode=preview") as r:
            assert r.status == 404 and (await r.json())["code"] == "preview_unavailable"
        async with s.get(f"{base}/studio/media/asset?id=gallery/clip.mp4&mode=cover") as r:
            assert r.status == 404 and (await r.json())["code"] == "preview_unavailable"

    _run(_app(), body)


def test_caps_reports_ffmpeg_leg(tmp_path, monkeypatch):
    """能力表把 ffmpeg 这条腿报给前端：有就 True，没有就 False（前端据此不铺预览位）。"""
    _data(tmp_path, monkeypatch)
    assert caps.build({"families": {}}, llm_ready=False)["features"]["ffmpeg"] is True
    monkeypatch.setattr(preview, "ffmpeg_exe", lambda: "")
    payload = caps.build({"families": {}}, llm_ready=False)
    assert payload["features"]["ffmpeg"] is False
    assert any("ffmpeg" in note for note in payload["notes"])


def test_cloud_preview_url_follows_index(tmp_path, monkeypatch):
    """云端行只给压过预览的那一条铺预览位；没压过的落静封面。"""
    _data(tmp_path, monkeypatch)
    _cloud_index("A")

    counts, items, _scanned = media.kind_scan("material", "video")
    rows = {item["id"]: item for item in items}
    assert counts["video"] == 2
    assert "mode=preview" in rows["cloud/A/clip.mp4"]["preview_url"]
    assert rows["cloud/A/bare.mp4"]["preview_url"] == ""
    # 云端行的静封面走发布侧那张缩略图（mode=thumb），不吃本机 ffmpeg
    assert "mode=thumb" in rows["cloud/A/clip.mp4"]["url"]


def test_cloud_preview_serves_cached_file_with_local_flag(tmp_path, monkeypatch):
    """`local=1` 只吃已缓存的预览：命中出 mp4，没缓存显式说未缓存，绝不偷偷联网。"""
    _data(tmp_path, monkeypatch)
    rev = _cloud_index("A", [
        {"filename": "clip.mp4", "type": "video", "mtime": 1_700_000_002, "size": 900,
         "thumbnail": "thumbnails/A/clip.jpg", "preview": "previews/A/clip.mp4"},
        {"filename": "bare.mp4", "type": "video", "mtime": 1_700_000_003, "size": 700,
         "thumbnail": "thumbnails/A/bare.jpg"},
        {"filename": "film.mp4", "type": "video", "mtime": 1_700_000_004, "size": 800,
         "thumbnail": "thumbnails/A/film.jpg", "preview": "previews/A/film.mp4"},
    ])
    cached = cloud.preview_path("previews/A/clip.mp4", rev)
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(b"\x00" * 512)
    (paths.configs_dir() / "oss_presets.json").write_text(
        json.dumps({"enabled": False}), encoding="utf-8")
    cloud.reset_cloud_state()

    async def body(s, base):
        async with s.get(f"{base}/studio/media/asset?id=cloud/A/clip.mp4&mode=preview&local=1") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "video/mp4"
        async with s.get(f"{base}/studio/media/asset?id=cloud/A/bare.mp4&mode=preview&local=1") as r:
            assert r.status == 404 and (await r.json())["code"] == "media_cloud_not_cached"
        # 云端行的静封面走 mode=thumb：mode=cover 是本机那条口，云端显式拒绝
        async with s.get(f"{base}/studio/media/asset?id=cloud/A/clip.mp4&mode=cover&local=1") as r:
            assert r.status == 400 and (await r.json())["code"] == "media_cover_mode_unsupported"
        # 已缓存的预览不联网就出得来：`local=1` 与「云端为准」那条口在这一发是同一份盘上的片
        async with s.get(f"{base}/studio/media/asset?id=cloud/A/clip.mp4&mode=preview") as r:
            assert r.status == 200
        # 没缓存过的那一条走「云端为准」：云端关了就显式失败，不静默回落
        async with s.get(f"{base}/studio/media/asset?id=cloud/A/film.mp4&mode=preview") as r:
            assert r.status == 503 and (await r.json())["code"] == "cloud_disabled"

    _run(_app(), body)


def test_cloud_preview_without_artifact_is_explicit(tmp_path, monkeypatch):
    """发布侧没压预览：`mode=preview` 显式说没有，让调用方改走 mode=file。"""
    _data(tmp_path, monkeypatch)
    _cloud_index("A")
    (paths.configs_dir() / "oss_presets.json").write_text(
        json.dumps({"enabled": False}), encoding="utf-8")
    cloud.reset_cloud_state()

    async def body(s, base):
        async with s.get(f"{base}/studio/media/asset?id=cloud/A/bare.mp4&mode=preview") as r:
            assert r.status == 404 and (await r.json())["code"] == "media_preview_unavailable"

    _run(_app(), body)


def test_preview_cache_dirs_are_not_assets(tmp_path, monkeypatch):
    """`.previews/` 与 `.covers/` 是缓存不是素材：不进清单、不进计数。"""
    _data(tmp_path, monkeypatch)
    clip = _mp4(paths.gallery_dir() / "clip.mp4")
    preview.make_preview("gallery", clip, "clip.mp4")
    preview.make_cover("gallery", clip, "clip.mp4")

    page = media.list_dir(paths.gallery_dir(), "gallery", "", 100, 0)
    assert [item["name"] for item in page["items"]] == ["clip.mp4"]
    assert media.dir_stats(paths.gallery_dir(), paths.gallery_dir(), "gallery")["count"] == 1
    _counts, items, _scanned = media.kind_scan("material", "")
    assert all(".previews" not in item["id"] and ".covers" not in item["id"] for item in items)

