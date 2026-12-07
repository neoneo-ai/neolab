"""M9g 自定义目录判据：用户挂进来的目录是一条真根，不是一份预览。

口径与 tests/test_media_merged_layer.py 一致：自建 aiohttp 测试服 + aiohttp 客户端，
判据不联网。自定义根的形状是 `d-<10 hex>/<相对名>` —— 首段仍是根名，取文件 / 取用 /
删除 / 越界闸全走 M9b 那套现有寻址，这一发不新增一行取文件的代码。

钉住的事：
1. 挂入校验：空 / 相对路径 / 不存在 / 不是目录 / 与固定根重复，全显式 400（源端同话术）。
2. 挂进来就能浏览：根层铺卡、进根出清单、缩略图与原文件直链真取得到、能取用、能删。
3. 摘掉只摘配置：盘上的文件一个都不动；旧坐标显式报错，不给静默空页。
4. 归类视图（chip 计数）含自定义根，摘掉就不含 —— 数的是盘上真有的东西。
5. 越界与陌生 id 一律显式拒：`..` / 盘符 / 没挂过的 `d-…`。
"""
import asyncio

import aiohttp
from aiohttp import web

from neostudio import cloud, media_dirs, paths, service
from neostudio.engine_link import EngineHandle

TOKEN = "b" * 64


def _data(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    paths.reset_path_cache()
    paths.ensure_dirs()
    cloud.reset_cloud_state()
    media_dirs.reset_custom_dirs_cache()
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


async def _get(s, url):
    async with s.get(url) as r:
        return r.status, await r.json()


async def _post(s, url, payload):
    async with s.post(url, json=payload) as r:
        return r.status, await r.json()


def test_custom_dir_add_and_browse(tmp_path, monkeypatch):
    """挂一条目录：根层出卡、进根出清单、直链真取得到、能取用、能删（只删文件）。"""
    _data(tmp_path, monkeypatch)
    gallery = paths.gallery_dir()
    _png(gallery / "sub" / "inner.png", (40, 80))
    _png(gallery / "wide.png", (200, 100))
    ext = tmp_path / "refs"
    _png(ext / "a.png", (120, 60))
    _png(ext / "sub" / "deep.png", (30, 90))

    async def body(s, base):
        st, added = await _post(s, f"{base}/studio/media/dirs", {"action": "add", "path": str(ext)})
        assert st == 200 and added["added"] is True
        rid = added["dir"]["id"]
        assert rid.startswith("d-") and added["dir"]["label"] == ext.name

        st, roots = await _get(s, f"{base}/studio/media/roots")
        mine = [row for row in roots["roots"] if row["id"] == rid]
        assert len(mine) == 1 and mine[0]["custom"] is True and mine[0]["exists"] is True
        assert mine[0]["path"] == str(ext)

        # 根层卡：云端没缓存过 → 输入卡 → 自定义卡 → 本地目录卡
        st, data = await _get(s, f"{base}/studio/media/list?id=gallery")
        assert [c["id"] for c in data["dirs"]] == ["input", rid, "gallery/sub"]
        card = data["dirs"][1]
        assert card["source"] == "custom" and card["read_only"] is False
        assert card["count"] == 2 and card["kind"] == "dir"
        assert data["virtual"] == 2
        assert data["total"] == 1                                   # 文件数不掺卡数

        # 进这一条根：清单、树、直链
        st, own = await _get(s, f"{base}/studio/media/list?id={rid}")
        assert st == 200 and own["root"] == rid and own["id"] == rid
        assert own["dirs"][0]["id"] == f"{rid}/sub"
        assert [i["id"] for i in own["items"]] == [f"{rid}/a.png"]
        assert own["items"][0]["w"] == 120 and own["items"][0]["h"] == 60
        async with s.get(f"{base}{own['items'][0]['url']}") as r:
            assert r.status == 200 and r.headers["Content-Type"] == "image/jpeg"
        async with s.get(f"{base}{own['items'][0]['src']}") as r:
            assert r.status == 200 and r.headers["Content-Type"] == "image/png"
        st, tree = await _get(s, f"{base}/studio/media/tree?id={rid}")
        assert tree["dirs"][0]["id"] == f"{rid}/sub"

        # 取用：复制进输入根，交回引擎能直接吃的那一行
        st, took = await _post(s, f"{base}/studio/media/take", {"id": f"{rid}/a.png"})
        assert st == 201 and took["id"].startswith("input/")

        # 删除：只删文件，目录留着（源端同口径）
        st, out = await _post(s, f"{base}/studio/media/delete", {"id": f"{rid}/sub/deep.png"})
        assert st == 200 and out["success"] is True
        assert not (ext / "sub" / "deep.png").exists() and (ext / "sub").is_dir()

    _run(_app(), body)


def test_custom_dir_add_validation(tmp_path, monkeypatch):
    """挂入校验：空 / 相对 / 不存在 / 不是目录 / 与固定根重复 / 陌生 action，全显式拒。"""
    _data(tmp_path, monkeypatch)
    a_file = tmp_path / "afile.png"
    a_file.write_bytes(b"not an image")
    ext = tmp_path / "ext"
    ext.mkdir()

    async def body(s, base):
        url = f"{base}/studio/media/dirs"
        st, data = await _post(s, url, {"action": "add", "path": ""})
        assert st == 400 and "路径为空" in data["error"]
        st, data = await _post(s, url, {"action": "add", "path": "refs/relative"})
        assert st == 400 and data["code"] == "media_dir_add_failed" and "绝对路径" in data["error"]
        st, data = await _post(s, url, {"action": "add", "path": str(tmp_path / "nope")})
        assert st == 400 and "目录不存在" in data["error"]
        st, data = await _post(s, url, {"action": "add", "path": str(a_file)})
        assert st == 400 and "不是目录" in data["error"]
        # 固定根不用重复挂（源端「与系统目录重复就丢掉」，这里把话说明白）
        for getter in (paths.gallery_dir, paths.out_root, paths.input_root, paths.cloud_dir):
            st, data = await _post(s, url, {"action": "add", "path": str(getter())})
            assert st == 400 and "固定根" in data["error"]
        st, data = await _post(s, url, {"action": "reorder", "path": str(ext)})
        assert st == 400 and data["code"] == "media_dir_action_invalid"
        st, data = await _post(s, url, {"action": "remove", "path": str(tmp_path / "nope")})
        assert st == 404 and data["code"] == "media_dir_remove_failed"

        # 幂等：同一条目录重复挂不报错，也不写第二份账（尾斜杠归一同一键）
        st, first = await _post(s, url, {"action": "add", "path": str(ext)})
        st, second = await _post(s, url, {"action": "add", "path": str(ext) + "\\"})
        assert second["added"] is True and second["dir"]["id"] == first["dir"]["id"]
        st, listing = await _get(s, f"{base}/studio/media/dirs")
        assert len(listing["dirs"]) == 1 and listing["max"] == media_dirs.DIRS_MAX

    _run(_app(), body)


def test_custom_dir_remove_kills_its_coordinates(tmp_path, monkeypatch):
    """摘掉一条目录：只摘配置，盘上的文件一个不动；旧坐标显式报错，不给静默空页。"""
    _data(tmp_path, monkeypatch)
    ext = tmp_path / "refs"
    _png(ext / "a.png", (60, 60))

    async def body(s, base):
        st, added = await _post(s, f"{base}/studio/media/dirs", {"action": "add", "path": str(ext)})
        rid = added["dir"]["id"]
        st, data = await _get(s, f"{base}/studio/media/list?id=gallery")
        assert rid in [c["id"] for c in data["dirs"]]

        st, out = await _post(s, f"{base}/studio/media/dirs", {"action": "remove", "path": str(ext)})
        assert st == 200 and out["removed"] == rid
        assert (ext / "a.png").is_file()                       # 不碰磁盘
        st, listing = await _get(s, f"{base}/studio/media/dirs")
        assert listing["dirs"] == []

        # 根层不再铺这张卡
        st, data = await _get(s, f"{base}/studio/media/list?id=gallery")
        assert rid not in [c["id"] for c in data["dirs"]]

        # 旧坐标：显式说这条根没了（404），不给一张空页
        for path in (f"/studio/media/list?id={rid}",
                     f"/studio/media/tree?id={rid}",
                     f"/studio/media/asset?id={rid}/a.png&mode=file"):
            st, data = await _get(s, f"{base}{path}")
            assert st == 404 and data["code"] == "media_root_unknown", path
        st, data = await _post(s, f"{base}/studio/media/delete", {"id": f"{rid}/a.png"})
        assert st == 404 and data["code"] == "media_root_unknown"
        assert (ext / "a.png").is_file()                       # 摘掉不等于删文件

        # 重新挂同一条 → 同一个 id：收藏与直链不失效
        st, again = await _post(s, f"{base}/studio/media/dirs", {"action": "add", "path": str(ext)})
        assert again["dir"]["id"] == rid

    _run(_app(), body)


def test_custom_dir_counts_in_kind_view(tmp_path, monkeypatch):
    """归类视图含自定义根（计数与条目同一次扫描）；摘掉就不含 —— 数的是盘上真有的东西。"""
    _data(tmp_path, monkeypatch)
    _png(paths.gallery_dir() / "g.png", (40, 40))
    ext = tmp_path / "refs"
    _png(ext / "deep" / "c.png", (40, 40))
    (ext / "note.txt").write_text("正文", encoding="utf-8")

    async def body(s, base):
        st, added = await _post(s, f"{base}/studio/media/dirs", {"action": "add", "path": str(ext)})
        rid = added["dir"]["id"]
        st, counts = await _get(s, f"{base}/studio/media/kind?tab=material")
        assert counts["counts"]["image"] == 2 and counts["counts"]["text"] == 1
        st, page = await _get(s, f"{base}/studio/media/kind?tab=material&kind=image")
        assert page["total"] == 2
        assert sorted(i["id"] for i in page["items"]) == sorted(["gallery/g.png", f"{rid}/deep/c.png"])
        assert all(i["url"] and "neo_token=" in i["url"] for i in page["items"])

        st, out = await _post(s, f"{base}/studio/media/dirs", {"action": "remove", "path": rid})
        assert st == 200
        st, counts = await _get(s, f"{base}/studio/media/kind?tab=material")
        assert counts["counts"]["image"] == 1 and counts["counts"]["text"] == 0
        # 产物 tab 不受自定义根影响
        st, out_counts = await _get(s, f"{base}/studio/media/kind?tab=output")
        assert out_counts["counts"]["image"] == 0

    _run(_app(), body)


def test_custom_dir_coordinates_are_gated(tmp_path, monkeypatch):
    """越界与陌生 id 全显式拒：`..` / 盘符 / 没挂过的 `d-…` 都不给静默成功。"""
    _data(tmp_path, monkeypatch)
    ext = tmp_path / "refs"
    _png(ext / "a.png", (30, 30))
    _png(ext / "sub" / "d.png", (20, 20))
    secret = tmp_path / "secret.png"
    _png(secret, (10, 10))

    async def body(s, base):
        st, added = await _post(s, f"{base}/studio/media/dirs", {"action": "add", "path": str(ext)})
        rid = added["dir"]["id"]
        # 出根：`..` 在 parse_id 那一层就挡掉
        st, data = await _get(s, f"{base}/studio/media/asset?id={rid}/../secret.png&mode=file")
        assert st == 400 and data["code"] == "media_id_invalid"
        # 绝对路径当相对名：文件层越界闸拒（403）
        st, data = await _get(s, f"{base}/studio/media/asset?id={rid}/{secret.as_posix()}&mode=file")
        assert st == 403 and data["code"] == "path_forbidden"
        # 形状对、没挂过的短 id：显式说这条根没了，不猜
        st, data = await _get(s, f"{base}/studio/media/list?id=d-0000000000")
        assert st == 404 and data["code"] == "media_root_unknown"
        st, data = await _get(s, f"{base}/studio/media/asset?id=d-0000000000/a.png&mode=file")
        assert st == 404 and data["code"] == "media_root_unknown"
        # 目录坐标当文件用
        st, data = await _get(s, f"{base}/studio/media/asset?id={rid}/sub&mode=file")
        assert st == 400 and data["code"] == "media_id_invalid"

    _run(_app(), body)


def test_dir_key_and_id_are_stable(tmp_path, monkeypatch):
    """归一键与短 id：同一条目录永远同一键、同一 id；UNC 不调 `resolve()`。"""
    _data(tmp_path, monkeypatch)
    (tmp_path / "refs").mkdir()
    upper = media_dirs.dir_key(str(tmp_path / "REFS"))
    lower = media_dirs.dir_key(str(tmp_path / "refs"))
    assert upper == lower and media_dirs.dir_id(upper) == media_dirs.dir_id(lower)
    assert media_dirs.dir_id(upper).startswith("d-") and len(media_dirs.dir_id(upper)) == 12
    # UNC：只做小写字符串。对它调 `resolve()` 会在共享掉线时把异常抛进事件循环（源端踩过）
    assert media_dirs.dir_key(r"\\NAS\share\Refs") == r"\\nas\share\refs"
    assert media_dirs.is_custom_id("d-abc123") and not media_dirs.is_custom_id("gallery")
    assert media_dirs.custom_dir("gallery") is None and media_dirs.custom_dir("d-abc123") is None
    # 配置被手改坏（缺落点 / 重复条目）：不炸、不写第二份账
    paths.save_config({"media_dirs": [{"id": "d-bad", "path": "", "label": ""},
                                      {"path": str(tmp_path / "refs")},
                                      {"path": str(tmp_path / "refs")}]})
    media_dirs.reset_custom_dirs_cache()
    rows = media_dirs.custom_dirs()
    assert len(rows) == 1
    assert rows[0]["id"] == media_dirs.dir_id(media_dirs.dir_key(str(tmp_path / "refs")))
    assert rows[0]["exists"] is True and media_dirs.custom_dir(rows[0]["id"]) is not None




