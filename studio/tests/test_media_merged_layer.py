"""M9f 合并根层判据：素材库根层把「云端那一层」逐条铺成卡，输入素材卡紧随其后。

口径与 tests/test_studio_api.py 一致：自建 aiohttp 测试服 + aiohttp 客户端；
云端那一侧只喂本地缓存那份主索引（不碰公网），判据不联网。

钉住的事：
1. 合并只发生在 `gallery` 根层这一层 —— 进子目录、进 input、进 cloud 都不再铺卡。
2. 卡的形状与目录卡逐位一致（id / name / kind=dir / count / cover_url / tags），
   前端 enterDir 吃 id 首段换根，取文件与取用全走现有寻址。
3. 云端卡只读本地缓存那份主索引：离线进根层不卡住，`cached` 照实在写。
4. `total` 是文件数，卡不计进去 —— 前端的接页游标全靠它。
5. 云端不铺「云端素材」那一张总卡：它点进去看到的还是根层这一批目录，原地绕圈。
"""
import asyncio
import json

import aiohttp
from aiohttp import web

from neostudio import cloud, paths, service
from neostudio.engine_link import EngineHandle

TOKEN = "b" * 64


def _data(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    paths.reset_path_cache()
    paths.ensure_dirs()
    cloud.reset_cloud_state()
    return tmp_path


def _png(path, size=(24, 16)):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (10, 120, 200)).save(path, "PNG")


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


def test_material_root_cards_land_in_gallery_root(tmp_path, monkeypatch):
    """素材库根层：没缓存过云端就只剩输入卡 + 本地目录卡；total 不掺卡数。"""
    _data(tmp_path, monkeypatch)
    gallery = paths.gallery_dir()
    _png(gallery / "sub" / "inner.png", (40, 80))
    _png(gallery / "wide.png", (200, 100))
    _png(paths.input_root() / "from_canvas.png", (20, 30))

    async def body(s, base):
        async with s.get(f"{base}/studio/media/list?id=gallery") as r:
            data = await r.json()
        cards = data["dirs"]
        # 主索引从没缓存过：云端一张卡都不铺（不联网、不猜），根层只剩输入卡与本地目录卡
        assert [c["id"] for c in cards] == ["input", "gallery/sub"]
        assert cards[0]["name"] == "输入素材" and cards[0]["read_only"] is False
        assert cards[0]["source"] == "local" and cards[0]["count"] == 1
        assert cards[0]["cover"] == "input/from_canvas.png"
        assert "mode=thumb" in cards[0]["cover_url"] and "neo_token=" in cards[0]["cover_url"]
        # 本地目录卡排在跨根卡之后，形状不变
        assert data["virtual"] == 1
        assert data["total"] == 1                       # 文件数（wide.png），不掺卡数
        assert [i["id"] for i in data["items"]] == ["gallery/wide.png"]

        # 直链要真取得到：那张输入卡的封面就是喂给 <img src> 的
        async with s.get(f"{base}{cards[0]['cover_url']}") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "image/jpeg"

        # 合并只发生在根层：进子目录不再铺卡
        async with s.get(f"{base}/studio/media/list?id=gallery/sub") as r:
            sub = await r.json()
        assert sub["dirs"] == [] and "virtual" not in sub
        # 输入根自己那一层也不铺卡（它已经是根，不是卡）
        async with s.get(f"{base}/studio/media/list?id=input") as r:
            own = await r.json()
        assert own["dirs"] == [] and "virtual" not in own
        assert own["items"][0]["id"] == "input/from_canvas.png"

    _run(_app(), body)


def test_material_root_expands_cloud_dirs(tmp_path, monkeypatch):
    """云端根的第一层逐条铺进素材库根层：只读缓存那份主索引，卡点进去就是那一层。"""
    _data(tmp_path, monkeypatch)
    gallery = paths.gallery_dir()
    _png(gallery / "sub" / "inner.png", (40, 80))
    # 关掉云端根：这一发只判「卡铺得对不对」，云端目录卡点进去那一发不能碰公网
    (paths.configs_dir() / "oss_presets.json").write_text(
        json.dumps({"enabled": False}), encoding="utf-8")

    async def body(s, base):
        async with s.get(f"{base}/studio/media/list?id=gallery") as r:
            data = await r.json()
        # 没主索引缓存：云端零张卡，跨根卡只剩输入那一张；本地目录卡照旧在它后面（virtual 只数跨根卡）
        assert [c["id"] for c in data["dirs"]] == ["input", "gallery/sub"]
        assert data["virtual"] == 1

        index = {"version": 2, "generated_at": "2026-11-20T00:00:00Z",
                 "directories": {
                     "A": {"count": 2, "index": "A/index.json", "rev": "2026-11-20T00:00:00Z",
                           "covers": [{"filename": "a.png",
                                        "thumbnail": "thumbnails/A/a.jpg"}],
                           "tags": ["prompts"]},
                     "B": {"count": 7, "index": "B/index.json", "rev": "2026-11-19T00:00:00Z",
                           "covers": [{"filename": "b.png",
                                        "thumbnail": "thumbnails/B/b.jpg"}],
                           "tags": ["character-sheet"]}}}
        cloud.index_cache_path().write_text(json.dumps(index), encoding="utf-8")
        cloud.reset_cloud_state()

        async with s.get(f"{base}/studio/media/list?id=gallery") as r:
            data = await r.json()
        cards = data["dirs"]
        # 云端那一层逐条在最前（源端口径：云端在前），输入卡紧随其后，本地目录卡照旧
        assert [c["id"] for c in cards] == ["cloud/A", "cloud/B", "input", "gallery/sub"]
        first = cards[0]
        assert first["name"] == "A" and first["count"] == 2
        assert first["read_only"] is True and first["source"] == "oss"
        assert first["cached"] is False                       # 目录索引没落盘，卡上照实在写
        assert first["tags"] == ["prompts"]
        assert "root=cloud" in first["cover_url"] and "thumb=" in first["cover_url"]
        assert cards[1]["id"] == "cloud/B" and cards[1]["count"] == 7
        assert cards[2]["id"] == "input" and cards[2]["read_only"] is False
        assert cards[3]["id"] == "gallery/sub"
        assert data["virtual"] == 3
        assert data["total"] == 0                             # 素材库根层没有散文件

        # 云端目录卡的 id 就是那一层的坐标：首段换根，现有寻址全接得住
        async with s.get(f"{base}/studio/media/list?id=cloud/A") as r:
            layer = await r.json()
        assert r.status == 503 and layer["code"] == "cloud_disabled"

    _run(_app(), body)


def test_material_root_cards_are_readonly_for_cloud(tmp_path, monkeypatch):
    """只读闸认的是坐标：云端根里的条目不给删，输入根里的照删。"""
    _data(tmp_path, monkeypatch)
    _png(paths.input_root() / "mine.png", (20, 30))
    cached = cloud.dir_cache_dir("A") / "sky.png"
    cached.parent.mkdir(parents=True, exist_ok=True)
    _png(cached, (20, 30))

    async def body(s, base):
        async with s.post(f"{base}/studio/media/delete", json={"id": "cloud/A/sky.png"}) as r:
            assert r.status == 403
            assert (await r.json())["code"] == "media_root_readonly"
        assert cached.is_file()
        async with s.post(f"{base}/studio/media/delete", json={"id": "input/mine.png"}) as r:
            assert r.status == 200
        assert not (paths.input_root() / "mine.png").exists()

    _run(_app(), body)
