"""M9f 全库归类视图判据：`/studio/media/kind` 是「看的一面」，不是本页过滤。

钉住的事：
1. `kind` 空只回计数、不给条目；给了 `kind` 连条目一起回（计数与条目同一次扫描，口径必须一致）。
2. 聚合的是整个 tab 的根：素材 = gallery + input + 云端索引 + 自定义目录；产物 = output ——
   与当前在哪一层无关。
3. 云端条目走**已落盘的目录索引**（M9h）：不联网、不下载，直链走「云端为准」那两条
   （缩略图按需取云端生成的那份、原文件按需下载）—— 盘上 `.thumb/` 与取用过的残骸不是素材。
4. 旁车与缓存不进计数（M9h）：见 `test_media_sidecar.py` 那一组。
5. 条目复用现有坐标（`gallery/<rel>` / `input/<rel>` / `cloud/<目录>/<文件>`）——
   缩略图、灯箱、取用、删除一行都不新增。
"""
import asyncio
import json

import aiohttp
from aiohttp import web

from neostudio import cloud, fsutil, media, paths, service
from neostudio.engine_link import EngineHandle

TOKEN = "b" * 64


def _data(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    paths.reset_path_cache()
    paths.ensure_dirs()
    cloud.reset_cloud_state()
    media._CLOUD_KIND_CACHE.clear()      # 归类视图的索引解析缓存：判据之间不互相吃
    return tmp_path


def _png(path, size=(24, 16)):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (10, 120, 200)).save(path, "PNG")


def _cloud_index(name: str = "A", items: list | None = None) -> None:
    """把云端主索引与目录索引落到本地缓存：归类视图的云端条目由索引给（M9h）。

    落点与真云端同步来的逐位一致（`cloud/_index.json` + `cloud/<目录>/index.json`）——
    判据不联网，吃的就是离线时盘上那两份。
    """
    items = items if items is not None else [
        {"filename": "sky.png", "type": "image", "mtime": 1_700_000_000, "size": 120,
         "thumbnail": "thumbnails/A/sky.jpg"},
        {"filename": "note.txt", "type": "text", "mtime": 1_700_000_001, "size": 30},
    ]
    rev = "2026-01-01T00:00:00Z"
    fsutil.write_json_atomic(cloud.dir_index_path(name), {"name": name, "rev": rev, "items": items})
    fsutil.write_json_atomic(cloud.index_cache_path(), {
        "directories": {name: {"count": len(items), "index": f"{name}/index.json", "rev": rev}}})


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


def _seed():
    """三棵根各摆一点：素材库（图 + 文）、输入（图）、产物（图）、云端索引（图 + 文本条目）。"""
    gallery = paths.gallery_dir()
    _png(gallery / "sub" / "inner.png", (40, 80))
    (gallery / "note.txt").write_text("一段文字", encoding="utf-8")
    _png(paths.input_root() / "from_canvas.png", (20, 30))
    _png(paths.out_root() / "clip.png", (20, 30))
    _png(cloud.dir_cache_dir("A") / "sky.png", (20, 30))   # 被取用过的原文件缓存
    _cloud_index()


def _cloud_off():
    """关掉云端根：判据要验的是「离线也不联网」，不能靠真云端给什么状态码。"""
    (paths.configs_dir() / "oss_presets.json").write_text(
        json.dumps({"enabled": False}), encoding="utf-8")
    cloud.reset_cloud_state()


def test_kind_counts_only_when_kind_empty(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)
    _seed()

    async def body(s, base):
        async with s.get(f"{base}/studio/media/kind?tab=material") as r:
            data = await r.json()
        assert data["success"] and data["kind"] == ""
        assert data["items"] == [] and data["total"] == 0
        # 素材 tab = gallery(sub/inner.png + note.txt) + input(from_canvas.png) + 云端索引(sky.png)
        # 索引里那条 `note.txt`（type=text）不进素材：云端根只认媒体（M9h）
        assert data["counts"] == {"image": 3, "video": 0, "audio": 0, "text": 1}
        async with s.get(f"{base}/studio/media/kind?tab=output") as r:
            out = await r.json()
        assert out["counts"] == {"image": 1, "video": 0, "audio": 0, "text": 0}

        async with s.get(f"{base}/studio/media/kind?tab=nope") as r:
            assert r.status == 400 and (await r.json())["code"] == "media_tab_invalid"
        async with s.get(f"{base}/studio/media/kind?tab=material&kind=character") as r:
            assert r.status == 400 and (await r.json())["code"] == "media_kind_invalid"

    _run(_app(), body)


def test_kind_items_aggregate_whole_tab(tmp_path, monkeypatch):
    """条目跨根、跨目录一起铺，按修改时间倒序；云端条目由已落盘的索引给（M9h）。"""
    _data(tmp_path, monkeypatch)
    _seed()

    async def body(s, base):
        async with s.get(f"{base}/studio/media/kind?tab=material&kind=image") as r:
            data = await r.json()
        ids = [item["id"] for item in data["items"]]
        assert sorted(ids) == sorted(["gallery/sub/inner.png", "input/from_canvas.png", "cloud/A/sky.png"])
        assert data["total"] == 3 and data["truncated"] is False and data["capped"] is False
        assert data["counts"]["image"] == len(data["items"])      # 计数与条目同一次扫描
        stamps = [item["modified"] for item in data["items"]]
        assert stamps == sorted(stamps, reverse=True)
        cloud_row = next(item for item in data["items"] if item["id"].startswith("cloud/"))
        # 云端条目走「云端为准」那两条直链：缩略图按需取云端生成的那份，原文件按需下载
        assert "local=" not in cloud_row["url"] and "local=" not in cloud_row["src"]
        assert cloud_row["name"] == "A/sky.png" and cloud_row["kind"] == "image"
        assert cloud_row["cached"] is True                        # 盘上那份缓存只标状态
        local_row = next(item for item in data["items"] if item["id"] == "gallery/sub/inner.png")
        assert "local=" not in local_row["url"]
        assert local_row["name"] == "sub/inner.png"               # 坐标照旧，前端不新增寻址

        # 归类视图的条目直接进现有取文件口：本机那条不联网
        async with s.get(f"{base}{local_row['url']}") as r:
            assert r.status == 200

        # 产物 tab 只看产物根：素材库的东西不掺进来
        async with s.get(f"{base}/studio/media/kind?tab=output&kind=image") as r:
            out = await r.json()
        assert [item["id"] for item in out["items"]] == ["output/clip.png"]

    _run(_app(), body)


def test_kind_local_flag_never_hits_network(tmp_path, monkeypatch):
    """`local=1` 只吃缓存：没缓存显式说未缓存，绝不偷偷联网。"""
    _data(tmp_path, monkeypatch)
    _seed()
    _cloud_off()

    async def body(s, base):
        async with s.get(f"{base}/studio/media/asset?id=cloud/A/sky.png&mode=thumb&local=1&w=64") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "image/jpeg"
        async with s.get(f"{base}/studio/media/asset?id=cloud/A/sky.png&mode=file&local=1") as r:
            assert r.status == 200
        async with s.get(f"{base}/studio/media/asset?id=cloud/A/ghost.png&mode=thumb&local=1") as r:
            assert r.status == 404 and (await r.json())["code"] == "media_cloud_not_cached"
        # 不带 local=1 的云端条目照旧走「云端为准」那条口：云端关了就显式失败，不静默回落
        async with s.get(f"{base}/studio/media/asset?id=cloud/A/sky.png&mode=thumb") as r:
            assert r.status == 503 and (await r.json())["code"] == "cloud_disabled"

    _run(_app(), body)


def test_kind_caps_at_backend_limit(tmp_path, monkeypatch):
    """超过上限只铺前 N 条并写明 capped：页脚要告诉用户「后面还有」。"""
    _data(tmp_path, monkeypatch)
    monkeypatch.setattr(media, "KIND_MAX_ITEMS", 2)
    gallery = paths.gallery_dir()
    for i in range(4):
        _png(gallery / f"p{i}.png", (20, 30))

    async def body(s, base):
        async with s.get(f"{base}/studio/media/kind?tab=material&kind=image&limit=1") as r:
            data = await r.json()
        assert data["total"] == 2 and len(data["items"]) == 1
        assert data["capped"] is True and data["truncated"] is True
        assert data["counts"]["image"] == 4          # 计数数的是全库命中，不是铺出来的那几条

    _run(_app(), body)


def test_kind_walk_skips_hidden_and_counts_depth(tmp_path, monkeypatch):
    """缩略图缓存（`.thumbs`）不是素材；深层目录照收（深度封顶 4 层）。"""
    _data(tmp_path, monkeypatch)
    gallery = paths.gallery_dir()
    _png(gallery / ".thumbs" / "cached.png", (20, 30))
    _png(gallery / "a" / "b" / "c" / "deep.png", (20, 30))

    async def body(s, base):
        async with s.get(f"{base}/studio/media/kind?tab=material") as r:
            counts = (await r.json())["counts"]
        assert counts["image"] == 1
        async with s.get(f"{base}/studio/media/kind?tab=material&kind=image") as r:
            ids = [item["id"] for item in (await r.json())["items"]]
        assert ids == ["gallery/a/b/c/deep.png"]
        assert ".thumbs" not in json.dumps(ids)

    _run(_app(), body)
