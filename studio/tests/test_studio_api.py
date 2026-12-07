"""M6 迁移层逐路由判据：/studio/home/layout · /studio/canvas/* · /studio/media/* ·
/studio/prompts/* · /studio/recipes/* · /studio/caps。

口径与 app/tests/test_service.py 一致：自建 aiohttp 测试服（127.0.0.1:0）+ aiohttp 客户端，
不引 pytest-aiohttp / pytest-asyncio。

判据对着 docs/migration-plan.md 第 5 节 M6 那一条：越权拒绝 / 路径穿越 / 缺文件回落 /
单条删除 / BOM 文件可读 / NaN 视口钳回 / 越上限截断。
"""
import asyncio
import json
from pathlib import Path

import aiohttp
from aiohttp import web

from neostudio import caps, paths, service
from neostudio.engine_link import EngineHandle

TOKEN = "b" * 64

MANIFEST = {
    "version": "1.1",
    "families": {
        "qwen21": {"display": "Qwen Image 2.1", "media": "image",
                   "capabilities": {"t2i": True, "edit_multi_ref": True, "negative_cfg": True,
                                    "lora": False, "outpaint": False, "mask_edit": False,
                                    "controlnet": False, "video": False}},
        "minimaxh3": {"display": "MiniMax H3", "media": "video",
                      "capabilities": {"video": True, "t2va": True, "keyframe_anchors": True,
                                       "references": True, "ref_images": True, "lora": True}},
    },
    "ref_limits": {"images": 9, "videos": 3, "audios": 3},
    "nodes_unsupported": ["LoraLoader", "LoraLoaderModelOnly"],
}


class FakeAPI:
    def manifest(self):
        return json.loads(json.dumps(MANIFEST))


def _data(tmp_path, monkeypatch):
    """把数据根钉进 tmp_path：迁移层全部读写都落在临时目录里。

    模型根一并钉进 tmp：能力表的 LoRA 探测（M14）读的是 `<模型根>/loras/` 的磁盘，
    跟着开发机的真实模型根走，同一发判据在有的机器上 True、有的机器上 False。"""
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    monkeypatch.setenv("NEO_MODEL_ROOT", str(tmp_path / "models"))
    paths.reset_path_cache()
    paths.ensure_dirs()
    return tmp_path


def _app(api=None):
    return service.build_app(EngineHandle(api=api, unavailable=None if api else
                                          {"code": "engine_unavailable", "message": "测试：引擎未启动"}),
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
# 首页版式
# ---------------------------------------------------------------------------

def test_home_layout_missing_file_is_blank(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.get(f"{base}/studio/home/layout") as r:
            assert r.status == 200
            data = await r.json()
            assert data["cols"] == 0
            assert data["custom"] == []
            assert data["hero"] == {}

    _run(_app(api=FakeAPI()), body)


def test_home_layout_save_normalizes_and_reset(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        payload = {"cols": 9, "hidden": ["ok", "ok", "../bad", "a" * 200],
                   "custom": [{"id": "c1", "title": "卡", "target": "url",
                               "url": "javascript:alert(1)"},
                              {"id": "c2", "title": "", "target": "url", "url": "https://a.b"},
                              {"id": "c3", "title": "跳编辑页", "target": "edit"}],
                   "order": {"main": ["a", "b"], "no id": ["x"]},
                   "sections": [f"s{i}" for i in range(40)],
                   "unknown_key": 1}
        async with s.post(f"{base}/studio/home/layout", json=payload) as r:
            assert r.status == 200
            layout = (await r.json())["layout"]
            assert layout["cols"] == 0                      # 越界列数钳回 0
            assert layout["hidden"] == ["ok"]               # 去重 + 形态不合格的丢掉
            assert len(layout["sections"]) == 20            # 板块上限
            assert list(layout["order"].keys()) == ["main"]  # 带空格的板块名不收
            assert [c["id"] for c in layout["custom"]] == ["c1", "c3"]
            assert layout["custom"][0]["url"] == ""          # js: scheme 不落进文件
            # c3 = target=edit 没钉模式 id：照存不丢（旧版式 doctrine —— 静默删用户排好的格子是
            # 最难查的一类坑）；点开落编辑页默认档（前端 cardShapeForTarget/cardLanding 同口径）。
            # 弹窗的保存门（cardFormIssue）才管"新卡必须挑一发模式"，读门不管。
            assert "preset" not in layout["custom"][1]       # 没钉预设就不凭空造一格
            assert not any(c["id"] == "c2" for c in layout["custom"]), "空标题不收"
            assert "unknown_key" not in layout
        async with s.get(f"{base}/studio/home/layout") as r:
            assert (await r.json())["custom"][0]["id"] == "c1"
        async with s.post(f"{base}/studio/home/layout/reset") as r:
            assert r.status == 200
            assert (await r.json())["layout"]["custom"] == []
        assert not (paths.configs_dir() / "home_layout.json").exists()

    _run(_app(api=FakeAPI()), body)


def test_home_layout_bom_file_still_reads(tmp_path, monkeypatch):
    """BOM 容错：PowerShell 重定向写的文件带 BOM，严格 utf-8 读会让首页落回默认版式。"""
    _data(tmp_path, monkeypatch)
    (paths.configs_dir() / "home_layout.json").write_text(
        "\ufeff" + json.dumps({"cols": 3, "hero": {"title": "标题"}}), encoding="utf-8")

    async def body(s, base):
        async with s.get(f"{base}/studio/home/layout") as r:
            data = await r.json()
            assert data["cols"] == 3
            assert data["hero"]["title"] == "标题"

    _run(_app(api=FakeAPI()), body)


def test_home_layout_broken_file_falls_back(tmp_path, monkeypatch):
    """坏文件不空屏：读不出来就按默认卡片渲染。"""
    _data(tmp_path, monkeypatch)
    (paths.configs_dir() / "home_layout.json").write_text("{not json", encoding="utf-8")



# ---------------------------------------------------------------------------
# 画布
# ---------------------------------------------------------------------------

def test_canvas_save_list_read_roundtrip(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        payload = {"title": "我的画布",
                   "nodes": [{"id": "n1", "type": "gen", "title": "生成",
                              "position": {"x": 12, "y": 34}, "width": 300, "height": 200,
                              "metadata": {"prompt": "hi"}}],
                   "connections": [{"id": "c1", "fromNodeId": "n1", "toNodeId": "n2"},
                                   {"id": "c2", "fromNodeId": "n1", "toNodeId": "n1"}],
                   "viewport": {"x": 1, "y": 2, "k": 1.5},
                   "background_mode": "lines"}
        async with s.post(f"{base}/studio/canvas/project", json=payload) as r:
            assert r.status == 200
            pid = (await r.json())["id"]
            assert pid.startswith("canvas-")
        async with s.get(f"{base}/studio/canvas/list") as r:
            rows = (await r.json())["projects"]
            assert [e["id"] for e in rows] == [pid]
        async with s.get(f"{base}/studio/canvas/project?id={pid}") as r:
            project = (await r.json())["project"]
            assert project["title"] == "我的画布"
            assert project["background_mode"] == "lines"
            # 端点不在了的连线与自己连自己的连线都不落盘。
            assert project["connections"] == []
            assert project["nodes"][0]["metadata"] == {"prompt": "hi"}
        async with s.post(f"{base}/studio/canvas/rename",
                          json={"id": pid, "title": "改名"}) as r:
            assert r.status == 200
        async with s.get(f"{base}/studio/canvas/list") as r:
            assert (await r.json())["projects"][0]["title"] == "改名"
        async with s.post(f"{base}/studio/canvas/delete", json={"id": pid}) as r:
            assert r.status == 200
        async with s.get(f"{base}/studio/canvas/list") as r:
            assert (await r.json())["projects"] == []
        async with s.get(f"{base}/studio/canvas/project?id={pid}") as r:
            assert r.status == 404

    _run(_app(api=FakeAPI()), body)


def test_canvas_viewport_nan_and_limits(tmp_path, monkeypatch):
    """NaN 视口钳回默认、缩放越界钳进区间、节点与连线越上限截断。"""
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        payload = {"id": "c_clean", "title": "钳制",
                   "viewport": {"x": float("nan"), "y": "abc", "k": 99},
                   "background_mode": "nope",
                   "nodes": [{"id": f"n{i}"} for i in range(500)],
                   "connections": [{"id": f"c{i}", "fromNodeId": "n0", "toNodeId": "n1"}
                                   for i in range(900)]}
        async with s.post(f"{base}/studio/canvas/project", json=payload) as r:
            assert r.status == 200
        async with s.get(f"{base}/studio/canvas/project?id=c_clean") as r:
            project = (await r.json())["project"]
            assert project["viewport"] == {"x": 0.0, "y": 0.0, "k": 5.0}
            assert project["background_mode"] == "dots"
            assert len(project["nodes"]) == 400
            assert len(project["connections"]) == 800

    _run(_app(api=FakeAPI()), body)


def test_canvas_id_traversal_rejected(tmp_path, monkeypatch):
    """id 直接拼进文件名：穿越段与非法形状在入口就挡掉。"""
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        for bad in ("../../evil", "a/b", ".."):
            async with s.get(f"{base}/studio/canvas/project?id={bad}") as r:
                assert r.status == 400
                assert (await r.json())["code"] == "canvas_id_invalid"
        async with s.post(f"{base}/studio/canvas/delete", json={"id": "../x"}) as r:
            assert r.status == 400
        async with s.post(f"{base}/studio/canvas/project", json={"id": "a/b"}) as r:
            assert r.status == 400

    _run(_app(api=FakeAPI()), body)


def test_canvas_index_is_rebuildable_cache(tmp_path, monkeypatch):
    """index.json 是可删的缓存：删掉只从画布文件重建列表。"""
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.post(f"{base}/studio/canvas/project",
                          json={"id": "c_keep", "title": "留着"}) as r:
            assert r.status == 200
        (paths.canvas_dir() / "index.json").unlink()
        async with s.get(f"{base}/studio/canvas/list") as r:
            rows = (await r.json())["projects"]
            assert [e["id"] for e in rows] == ["c_keep"]
            assert rows[0]["title"] == "留着"

    _run(_app(api=FakeAPI()), body)


def test_canvas_upload_lands_in_input_root(tmp_path, monkeypatch):
    """拖进画布的素材落进输入目录：同名追加序号，不收白名单外扩展名。"""
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.post(f"{base}/studio/canvas/upload?name=drop.png",
                          data=b"\x89PNG\r\n\x1a\nfake") as r:
            assert r.status == 201
            first = (await r.json())["filename"]
            assert first == "drop.png"
        async with s.post(f"{base}/studio/canvas/upload?name=drop.png",
                          data=b"\x89PNG\r\n\x1a\nsecond") as r:
            assert (await r.json())["filename"] == "drop_1.png"
        async with s.post(f"{base}/studio/canvas/upload?name=evil.exe",
                          data=b"MZ") as r:
            assert r.status == 400
            assert (await r.json())["code"] == "canvas_drop_type_unsupported"
        async with s.post(f"{base}/studio/canvas/upload?name=empty.png") as r:
            assert r.status == 400
        assert (paths.input_root() / "drop.png").is_file()
        assert not (paths.input_root() / "evil.exe").exists()

    _run(_app(api=FakeAPI()), body)

    async def body(s, base):
        async with s.get(f"{base}/studio/home/layout") as r:
            assert r.status == 200
            assert (await r.json())["cols"] == 0

    _run(_app(api=FakeAPI()), body)



# ---------------------------------------------------------------------------
# 素材库
# ---------------------------------------------------------------------------

def _write_png(path, size=(24, 16)):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (10, 120, 200)).save(path, "PNG")


def test_media_roots_and_list(tmp_path, monkeypatch):
    """四棵根 + 一层清单：目录带封面与计数，文件带 id / 像素 / 直链，目录名不带尾斜杠。"""
    _data(tmp_path, monkeypatch)
    gallery = paths.gallery_dir()
    _write_png(gallery / "sub" / "inner.png", (40, 80))
    _write_png(gallery / "wide.png", (200, 100))
    (gallery / "note.txt").write_text("正文", encoding="utf-8")
    (gallery / ".hidden").mkdir(parents=True, exist_ok=True)
    _write_png(gallery / ".hidden" / "x.png")

    async def body(s, base):
        async with s.get(f"{base}/studio/media/roots") as r:
            ids = [row["id"] for row in (await r.json())["roots"]]
            assert ids == ["gallery", "output", "input", "cloud"]
        async with s.get(f"{base}/studio/media/tree?id=gallery&depth=2") as r:
            tree = await r.json()
            assert tree["id"] == "gallery" and tree["name"] == "gallery"
            assert [d["id"] for d in tree["dirs"]] == ["gallery/sub"]   # 隐藏目录不进树
            assert tree["dirs"][0]["name"] == "sub"                     # 不给名字加尾斜杠
        async with s.get(f"{base}/studio/media/tree?id=gallery/sub/deep") as r:
            assert r.status == 404
            assert (await r.json())["code"] == "dir_not_found"

        async with s.get(f"{base}/studio/media/list?id=gallery") as r:
            data = await r.json()
        assert data["id"] == "gallery" and data["root"] == "gallery"
        # 目录项的 id 直接当下一层坐标用 —— 旧形状给名字加尾斜杠，传下去就是 dir_not_found
        # M9f 合并根层：跨根卡铺在本地目录卡之前。没配云端时云端那批卡一张不铺（主索引缓存
        # 不在，根层不能凭空铺一张点进去是空页的卡）；云端那一批逐条铺开的形状由
        # tests/test_media_merged_layer.py 钉（它自己种一份索引缓存）。
        assert [c["id"] for c in data["dirs"][:2]] == ["input", "gallery/sub"]
        row = data["dirs"][1]
        assert row["id"] == "gallery/sub" and row["name"] == "sub"
        assert row["count"] == 1 and row["modified"] > 0
        assert row["cover"] == "gallery/sub/inner.png"
        assert "mode=thumb" in row["cover_url"] and "neo_token=" in row["cover_url"]
        assert [i["name"] for i in data["items"]] == ["note.txt", "wide.png"]
        txt = data["items"][0]
        assert txt["id"] == "gallery/note.txt" and txt["kind"] == "text"
        # 出不了缩略图的：url 给空串，前端据此走 src —— 不再自己判扩展名
        assert txt["thumb_ok"] is False and txt["url"] == ""
        assert "mode=file" in txt["src"] and "neo_token=" in txt["src"]
        img = data["items"][1]
        assert img["kind"] == "image" and img["thumb_ok"] is True
        assert (img["w"], img["h"]) == (200, 100)
        assert "mode=thumb" in img["url"]
        assert ".hidden" not in json.dumps(data)          # 隐藏目录不进清单

        # 后端拼的直链要真取得到：拿去喂 <img src> 就是这一条
        async with s.get(f"{base}{img['url']}") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "image/jpeg"

        async with s.get(f"{base}/studio/media/list?id=gallery/sub") as r:
            data = await r.json()
        assert data["id"] == "gallery/sub"
        assert data["items"][0]["id"] == "gallery/sub/inner.png"
        assert data["items"][0]["name"] == "sub/inner.png"
        async with s.get(f"{base}/studio/media/list?id=gallery&kind=video") as r:
            assert (await r.json())["items"] == []
        async with s.get(f"{base}/studio/media/list?id=gallery&kind=image&limit=1") as r:
            data = await r.json()
            assert data["total"] == 1 and len(data["items"]) == 1
        async with s.get(f"{base}/studio/media/list?id=gallery/nope") as r:
            assert r.status == 404
            assert (await r.json())["code"] == "dir_not_found"
        async with s.get(f"{base}/studio/media/list?id=nope") as r:
            assert r.status == 400
            assert (await r.json())["code"] == "media_id_invalid"

    _run(_app(api=FakeAPI()), body)


def test_media_asset_modes(tmp_path, monkeypatch):
    """取文件只有一条口：mode 必填，thumb 出图、file 出原文件、text 出正文。"""
    _data(tmp_path, monkeypatch)
    gallery = paths.gallery_dir()
    _write_png(gallery / "a.png", (200, 120))
    (gallery / "note.txt").write_text("正文", encoding="utf-8")
    (gallery / "icon.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>",
                                      encoding="utf-8")
    (gallery / "anim.gif").write_bytes(b"GIF89a" + b"\x00" * 20)
    (gallery / "clip.mp4").write_bytes(b"\x00" * 16)
    (gallery / "big.txt").write_text("x" * (300 * 1024), encoding="utf-8")

    async def body(s, base):
        # mode 不给就是显式错误：不留「默认是啥」的猜
        async with s.get(f"{base}/studio/media/asset?id=gallery/a.png") as r:
            assert r.status == 400
            assert (await r.json())["code"] == "media_mode_required"

        async with s.get(f"{base}/studio/media/asset?id=gallery/a.png&mode=thumb&w=64") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "image/jpeg"
            assert r.headers["Cache-Control"] == "no-store"
            blob = await r.read()
        assert blob[:2] == b"\xff\xd8"
        # 缓存键含 mtime 与体积：第二次直接命中缓存文件
        assert len(list((gallery / ".thumbs").glob("*.jpg"))) == 1

        async with s.get(f"{base}/studio/media/asset?id=gallery/a.png&mode=file") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "image/png"
        async with s.get(f"{base}/studio/media/asset?id=gallery/note.txt&mode=text") as r:
            data = await r.json()
            assert data["id"] == "gallery/note.txt" and data["text"] == "正文"
        async with s.get(f"{base}/studio/media/asset?id=gallery/big.txt&mode=text") as r:
            assert r.status == 413

        # svg 是图（浏览器显示得了）但 Pillow 读不动：thumb 显式拒，file 必须发得出类型
        async with s.get(f"{base}/studio/media/asset?id=gallery/icon.svg&mode=thumb") as r:
            assert r.status == 404
            assert (await r.json())["code"] == "media_thumb_unavailable"
        async with s.get(f"{base}/studio/media/asset?id=gallery/icon.svg&mode=file") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "image/svg+xml"
        # gif / mp4 的直链类型发不出来 = 非回环对端上的破图（白名单在 files.py 补齐）
        async with s.get(f"{base}/studio/media/asset?id=gallery/anim.gif&mode=file") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "image/gif"
        async with s.get(f"{base}/studio/media/asset?id=gallery/clip.mp4&mode=thumb") as r:
            assert r.status == 404
        async with s.get(f"{base}/studio/media/asset?id=gallery/clip.mp4&mode=file") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "video/mp4"

    _run(_app(api=FakeAPI()), body)


def test_media_asset_guards(tmp_path, monkeypatch):
    """id 形状 / 路径穿越 / 越界 / 不存在：全部显式拒绝，不静默截断。"""
    _data(tmp_path, monkeypatch)
    _write_png(paths.gallery_dir() / "a.png")
    outside = tmp_path / "outside.png"
    _write_png(outside)

    async def body(s, base):
        # 首段不是根名的一律挡在入口：绝对路径 / 盘符 / 空 / 目录坐标
        for bad in ("", "nope", "/abs/path.png", "C:\\Windows\\win.ini", "gallery",
                    "output"):
            async with s.get(f"{base}/studio/media/asset?id={bad}&mode=file") as r:
                assert r.status == 400, bad
                assert (await r.json())["code"] == "media_id_invalid", bad
        # `..` 在 parse_id 就拒，不给它走到文件层
        async with s.get(f"{base}/studio/media/asset?id=gallery/../../outside.png"
                         f"&mode=file") as r:
            assert r.status == 400
            assert (await r.json())["code"] == "media_id_invalid"
        async with s.get(f"{base}/studio/media/asset?id=gallery/missing.png&mode=file") as r:
            assert r.status == 404
            assert (await r.json())["code"] == "file_not_found"
        async with s.get(f"{base}/studio/media/asset?id=gallery/a.png&mode=nope") as r:
            assert r.status == 400
            assert (await r.json())["code"] == "media_mode_required"
        # 删除越界：根外文件一根手指都不碰
        async with s.post(f"{base}/studio/media/delete",
                          json={"id": "gallery/../../outside.png"}) as r:
            assert r.status == 400
        assert outside.is_file()

    _run(_app(api=FakeAPI()), body)


def test_media_delete_and_take(tmp_path, monkeypatch):
    """删除只有单条且只删文件；take 交回与 /engine/uploads 同形的素材行。"""
    _data(tmp_path, monkeypatch)
    _write_png(paths.gallery_dir() / "sub" / "a.png")
    _write_png(paths.gallery_dir() / "sub" / "b.png")
    (paths.gallery_dir() / "note.md").write_text("# 标题", encoding="utf-8")

    async def body(s, base):
        async with s.post(f"{base}/studio/media/take", json={"id": "gallery/sub/a.png"}) as r:
            assert r.status == 201
            data = await r.json()
        assert data["id"].startswith("input/") and data["kind"] == "image"
        assert data["thumb_ok"] is True and (data["w"], data["h"]) == (24, 16)
        dest = Path(data["path"])
        assert dest.is_file() and dest.parent == paths.input_root()
        assert "mode=thumb" in data["url"] and "neo_token=" in data["url"]
        assert "mode=file" in data["src"]
        assert (paths.gallery_dir() / "sub" / "a.png").is_file()   # take 是复制，原件留着
        async with s.get(f"{base}{data['src']}") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "image/png"
        async with s.post(f"{base}/studio/media/take", json={"id": "gallery/sub/a.png"}) as r:
            assert (await r.json())["name"] == "a_1.png"           # 同名不覆盖
        # 引擎不收的类别：显式拒绝，不落成一条引擎吃不了的引用
        async with s.post(f"{base}/studio/media/take", json={"id": "gallery/note.md"}) as r:
            assert r.status == 400
            assert (await r.json())["code"] == "media_copy_type_unsupported"

        async with s.post(f"{base}/studio/media/delete", json={"id": "gallery/sub/a.png"}) as r:
            assert r.status == 200
            assert (await r.json())["id"] == "gallery/sub/a.png"
        assert not (paths.gallery_dir() / "sub" / "a.png").exists()
        assert (paths.gallery_dir() / "sub" / "b.png").is_file()
        assert (paths.gallery_dir() / "sub").is_dir()              # 目录留着
        async with s.post(f"{base}/studio/media/delete", json={"id": "gallery/sub"}) as r:
            assert r.status == 400
        async with s.post(f"{base}/studio/media/delete",
                          json={"id": "gallery/missing.png"}) as r:
            assert r.status == 404

    _run(_app(api=FakeAPI()), body)


def test_uploads_returns_asset_row(tmp_path, monkeypatch):
    """上传交回完整素材行：id + 直链 + 尺寸 + path（path 保留，引擎 refs 吃这条）。"""
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        form = aiohttp.FormData()
        form.add_field("file", b"a" * 64, filename="shot.png", content_type="image/png")
        async with s.post(f"{base}/engine/uploads", data=form) as r:
            assert r.status == 201
            data = await r.json()
        assert data["id"] == f"input/{data['name']}"
        assert Path(data["path"]).is_file()
        assert data["kind"] == "image"
        assert "mode=file" in data["src"] and "neo_token=" in data["src"]
        async with s.get(f"{base}{data['src']}") as r:
            assert r.status == 200
        # 上传落点就是 input 根：素材库 list?id=input 立刻看得到
        async with s.get(f"{base}/studio/media/list?id=input") as r:
            names = [row["name"] for row in (await r.json())["items"]]
        assert data["name"] in names

    _run(_app(api=FakeAPI()), body)



# ---------------------------------------------------------------------------
# 提示词库
# ---------------------------------------------------------------------------

def _seed_prompts(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "武士.txt").write_text("第一条\n\n第二条", encoding="utf-8")
    (root / "人物").mkdir(parents=True, exist_ok=True)
    (root / "人物" / "武士.txt").write_text("子目录的一条", encoding="utf-8")
    (root / "_readme.txt").write_text("随包说明", encoding="utf-8")
    (root / "tags.json").write_text(json.dumps({"武士": ["人物", "剑道"]}), encoding="utf-8")


def test_prompts_list_load_lines_random(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)
    _seed_prompts(paths.prompts_dir())

    async def body(s, base):
        async with s.post(f"{base}/studio/prompts/list", json={}) as r:
            rows = (await r.json())["prompts"]
            names = [row["name"] for row in rows]
            assert names == ["武士", "人物/武士"]      # 随包说明不入池
            assert rows[0]["tags"] == ["人物", "剑道"]
        async with s.post(f"{base}/studio/prompts/load", json={"name": "武士"}) as r:
            assert (await r.json())["text"] == "第一条\n\n第二条"
        async with s.post(f"{base}/studio/prompts/load", json={"name": "nope"}) as r:
            assert r.status == 404
        async with s.post(f"{base}/studio/prompts/previews",
                          json={"names": ["武士", "人物/武士"]}) as r:
            previews = (await r.json())["previews"]
            assert previews["武士"] == "第一条 第二条"
        async with s.post(f"{base}/studio/prompts/lines",
                          json={"name": "武士", "query": "第二条"}) as r:
            data = await r.json()
            assert data["total"] == 1 and data["texts"] == ["第二条"]
        async with s.post(f"{base}/studio/prompts/random", json={"count": 5}) as r:
            assert len((await r.json())["texts"]) == 2      # 池子不足全量返回
        async with s.get(f"{base}/studio/prompts/cover?name=武士") as r:
            assert r.status == 404
            assert (await r.json())["code"] == "prompts_cover_missing"

    _run(_app(api=FakeAPI()), body)


def test_prompts_traversal_rejected(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)
    _seed_prompts(paths.prompts_dir())
    (tmp_path / "evil.txt").write_text("越界", encoding="utf-8")

    async def body(s, base):
        async with s.post(f"{base}/studio/prompts/load", json={"name": "../../evil"}) as r:
            assert r.status == 404
        async with s.get(f"{base}/studio/prompts/cover?name=../../evil") as r:
            assert r.status in (403, 404)
        assert not (paths.prompts_dir() / "evil.txt").exists()

    _run(_app(api=FakeAPI()), body)


def test_prompts_set_cover_and_delete(tmp_path, monkeypatch):
    """写侧两条（M9f）：设封面落 sidecar + 带 w/h 的指针，删一条连封面与标签索引键一起收。

    只认 custom 池：presets 是云端镜像与随包预设的代码目录，界面不铺那颗钮，后端同一处也挡。
    """
    _data(tmp_path, monkeypatch)
    _seed_prompts(paths.prompts_dir())
    presets = paths.prompts_dir() / "presets"
    presets.mkdir(parents=True, exist_ok=True)
    (presets / "出厂.txt").write_text("出厂预设", encoding="utf-8")
    _write_png(paths.input_root() / "shot.png", (900, 300))

    async def body(s, base):
        # ---- 设封面：坐标吃 `<根名>/<相对路径>`，与素材库 take 交回的 id 同一形 ----
        async with s.post(f"{base}/studio/prompts/set_cover",
                          json={"name": "武士", "filename": "shot.png", "subfolder": "input"}) as r:
            assert r.status == 201
            data = await r.json()
        assert data["cover"] == "武士.jpg" and data["cover_v"] > 0
        assert data["source"] == "custom" and data["cover_source"] == "input/shot.png"
        cover = paths.prompts_dir() / "custom" / "武士.jpg"
        assert cover.is_file()
        # 512px 长边：卡片落位就定高，指针里的 w/h 就是瀑布流那一档高度的依据（900x300 → 512x171）
        assert (data["w"], data["h"]) == (512, 171)
        assert data["w"] <= 512 and data["h"] <= 512
        pointer = json.loads((paths.prompts_dir() / "custom" / "武士.cover.json")
                             .read_text(encoding="utf-8"))
        assert pointer == {"filename": "shot.png", "subfolder": "input",
                           "kind": "image", "w": 512, "h": 171}
        async with s.get(f"{base}/studio/prompts/cover?name=武士") as r:
            assert r.status == 200
            assert "max-age=0" in r.headers.get("Cache-Control", "")
        # 列表回填：卡片图位认 cover，排序认 _mtime，指针带 w/h
        async with s.post(f"{base}/studio/prompts/list", json={}) as r:
            row = next(x for x in (await r.json())["prompts"] if x["name"] == "武士")
        assert row["cover"] == "武士.jpg" and row["cover_v"] > 0
        assert row["_mtime"] == row["modified"]
        assert row["cover_media"]["kind"] == "image" and row["cover_media"]["w"] == 512

        # ---- 只读闸：presets 池两条都挡，换个入口照样改不动出厂预设 ----
        async with s.post(f"{base}/studio/prompts/set_cover",
                          json={"name": "presets/出厂", "filename": "shot.png",
                                "subfolder": "input"}) as r:
            assert r.status == 403 and (await r.json())["code"] == "prompts_readonly_pool"
        async with s.post(f"{base}/studio/prompts/delete", json={"name": "presets/出厂"}) as r:
            assert r.status == 403 and (await r.json())["code"] == "prompts_readonly_pool"
        assert (presets / "出厂.txt").is_file()

        # ---- 封面要一张图片：本端没有视频抽帧那条口（源端 video_thumb 在迁移表里是砍掉的） ----
        (paths.input_root() / "clip.mp4").write_bytes(b"\x00" * 32)
        async with s.post(f"{base}/studio/prompts/set_cover",
                          json={"name": "武士", "filename": "clip.mp4", "subfolder": "input"}) as r:
            assert r.status == 400 and (await r.json())["code"] == "prompts_cover_type_unsupported"

        # ---- 坐标与文件各说各的：认不出 / 不在盘 / 条目不在 ----
        async with s.post(f"{base}/studio/prompts/set_cover",
                          json={"name": "武士", "filename": "x.png", "subfolder": "nope"}) as r:
            assert r.status == 400 and (await r.json())["code"] == "prompts_cover_source_missing"
        async with s.post(f"{base}/studio/prompts/set_cover",
                          json={"name": "武士", "filename": "gone.png", "subfolder": "input"}) as r:
            assert r.status == 404 and (await r.json())["code"] == "prompts_cover_source_missing"
        async with s.post(f"{base}/studio/prompts/set_cover",
                          json={"name": "没有这一条", "filename": "shot.png",
                                "subfolder": "input"}) as r:
            assert r.status == 404 and (await r.json())["code"] == "prompts_not_found"
        async with s.post(f"{base}/studio/prompts/set_cover",
                          json={"name": "武士", "filename": "../evil.png",
                                "subfolder": "input"}) as r:
            assert r.status == 400

        # ---- 删除：正文 + sidecar + 指针 + 标签索引键一起收 ----
        async with s.post(f"{base}/studio/prompts/delete", json={"name": "武士"}) as r:
            data = await r.json()
        assert data["success"] and data["source"] == "custom"
        assert set(data["removed"]) == {"txt", "cover", "pointer", "tag"}
        custom = paths.prompts_dir() / "custom"
        assert not (custom / "武士.txt").exists()
        assert not cover.exists()
        assert not (custom / "武士.cover.json").exists()
        assert "武士" not in json.loads((custom / "_tags_index.json")
                                       .read_text(encoding="utf-8"))
        # 子目录那条与它的标签键一个字不动
        async with s.post(f"{base}/studio/prompts/list", json={}) as r:
            names = [x["name"] for x in (await r.json())["prompts"]]
        assert names == ["人物/武士", "出厂"]

        async with s.post(f"{base}/studio/prompts/delete", json={"name": "没有这一条"}) as r:
            assert r.status == 404 and (await r.json())["code"] == "prompts_not_found"
        async with s.post(f"{base}/studio/prompts/delete", json={"name": "../../evil"}) as r:
            assert r.status == 404

    _run(_app(api=FakeAPI()), body)


# ---------------------------------------------------------------------------
# 配方
# ---------------------------------------------------------------------------

def _seed_recipe(name="预设片"):
    """造一份预设配方：两段、首帧图、身份参考、多路参考。"""
    root = paths.recipes_presets_dir() / name
    (root / "assets").mkdir(parents=True, exist_ok=True)
    _write_png(root / "assets" / "f1.png", (64, 48))
    _write_png(root / "assets" / "id1.png", (48, 48))
    meta = {"type": "video_director", "title": "预设片",
            "shared": {"mode": "mixed", "model": "minimaxh3", "fps": 24},
            "hero": "f1.png",
            "identity_images": ["id1.png"],
            "segments": [{"prompt": "第一段", "duration_sec": 5, "first_frame": "f1.png",
                          "refs": {"images": ["f1.png"], "videos": ["nope.mp4"]}},
                         {"prompt": "", "duration_sec": 99999, "mode": "nope"}]}
    (root / "recipe.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


def test_recipes_list_load_and_preset_is_readonly(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)
    _seed_recipe()

    async def body(s, base):
        async with s.post(f"{base}/studio/recipes/list", json={}) as r:
            rows = (await r.json())["recipes"]
            assert [row["name"] for row in rows] == ["预设片"]
            assert rows[0]["source"] == "presets" and rows[0]["segments"] == 2
            assert rows[0]["cover"] == "f1.png"
        async with s.post(f"{base}/studio/recipes/load", json={"name": "预设片"}) as r:
            data = await r.json()
            assert data["source"] == "presets"
            assert [a["file"] for a in data["assets"]] == ["f1.png", "id1.png"]
        # 预设只读：改与删都显式拒绝，不静默写进 presets/。
        async with s.post(f"{base}/studio/recipes/set_hero",
                          json={"name": "预设片", "file": "id1.png"}) as r:
            assert r.status == 400
            assert "只读" in (await r.json())["error"]
        async with s.post(f"{base}/studio/recipes/delete", json={"name": "预设片"}) as r:
            assert r.status == 409
            assert (await r.json())["code"] == "recipes_readonly"
        async with s.post(f"{base}/studio/recipes/copy", json={"name": "预设片"}) as r:
            assert r.status == 201
            copied = (await r.json())["name"]
        assert (paths.recipes_custom_dir() / copied / "recipe.json").is_file()
        async with s.post(f"{base}/studio/recipes/delete", json={"name": copied}) as r:
            assert r.status == 200
        assert not (paths.recipes_custom_dir() / copied).exists()

    _run(_app(api=FakeAPI()), body)


def test_recipes_save_normalizes(tmp_path, monkeypatch):
    """保存只收形状合格的：越界时长钳进区间、非法模式清空、参考面上限截断、穿越名丢掉。"""
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        payload = {"name": "我的片", "title": "  我的片  ", "type": "video_director",
                   "shared": {"mode": "nope", "fps": 9999, "seed": 7},
                   "segments": [{"prompt": "x" * 9000, "duration_sec": 99999, "mode": "wild",
                                 "first_frame": "../evil.png",
                                 "refs": {"images": [f"i{i}.png" for i in range(20)],
                                          "audios": ["a.mp3"]}} for _ in range(80)]}
        async with s.post(f"{base}/studio/recipes/save", json=payload) as r:
            assert r.status == 200
            recipe = (await r.json())["recipe"]
        assert recipe["title"] == "我的片"
        assert recipe["shared"]["mode"] == "mixed" and recipe["shared"]["fps"] == 120
        assert len(recipe["segments"]) == 64
        seg = recipe["segments"][0]
        assert seg["duration_sec"] == 3600 and seg["mode"] == ""
        assert "first_frame" not in seg
        assert len(seg["refs"]["images"]) == 9 and seg["refs"]["audios"] == ["a.mp3"]
        assert len(seg["prompt"]) == 4000
        async with s.post(f"{base}/studio/recipes/save", json={"name": "../evil"}) as r:
            assert r.status == 400

    _run(_app(api=FakeAPI()), body)


    _run(_app(api=FakeAPI()), body)



def test_recipes_director_spec_resolves_into_input(tmp_path, monkeypatch):
    """导演 spec：首帧 / 身份参考复制进 input/ 并交回 input 相对名；缺文件给 None。"""
    _data(tmp_path, monkeypatch)
    _seed_recipe()

    async def body(s, base):
        async with s.post(f"{base}/studio/recipes/director_spec", json={"name": "预设片"}) as r:
            assert r.status == 200
            spec = (await r.json())["spec"]
        first = spec["segments"][0]
        assert first["ref_input"] == "f1.png"
        assert (paths.input_root() / "f1.png").is_file()
        assert first["refs"] == {"images": ["f1.png"]}     # 不存在的视频参考解析不出来
        assert spec["segments"][1]["ref_input"] is None
        assert spec["identity_images"] == ["id1.png"]
        assert spec["segments"][1]["duration_sec"] == 3600  # 载入时同样钳制
        async with s.post(f"{base}/studio/recipes/director_spec", json={"name": "不存在"}) as r:
            assert r.status == 400
        async with s.get(f"{base}/studio/recipes/asset?name=预设片&file=f1.png") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "image/png"
        async with s.get(f"{base}/studio/recipes/asset?name=预设片&file=../../x.png") as r:
            assert r.status == 404
        async with s.get(f"{base}/studio/recipes/thumbnail?name=预设片&file=f1.png") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "image/jpeg"
            await r.read()

    _run(_app(api=FakeAPI()), body)


def test_recipes_results_and_duration(tmp_path, monkeypatch):
    """段产物回填去重 + 段时长边界。"""
    _data(tmp_path, monkeypatch)
    _seed_recipe()

    async def body(s, base):
        async with s.post(f"{base}/studio/recipes/copy",
                          json={"name": "预设片", "new_name": "我的片"}) as r:
            assert r.status == 201
        async with s.post(f"{base}/studio/recipes/add_results",
                          json={"name": "我的片", "index": 0,
                                "results": [{"name": "a.mp4"}, {"name": "a.mp4"},
                                            {"name": "../evil"}, "b.mp4"]}) as r:
            assert (await r.json())["results"] == 2
        async with s.post(f"{base}/studio/recipes/set_segment_duration",
                          json={"name": "我的片", "index": 0, "duration_sec": 12}) as r:
            assert (await r.json())["duration_sec"] == 12
        async with s.post(f"{base}/studio/recipes/set_segment_duration",
                          json={"name": "我的片", "index": 9, "duration_sec": 12}) as r:
            assert r.status == 400
        async with s.post(f"{base}/studio/recipes/director_spec", json={"name": "我的片"}) as r:
            spec = (await r.json())["spec"]
        assert spec["segments"][0]["results"] == ["a.mp4", "b.mp4"]
        assert spec["segments"][0]["duration_sec"] == 12

    _run(_app(api=FakeAPI()), body)


# ---------------------------------------------------------------------------
# 能力闸门
# ---------------------------------------------------------------------------

def test_caps_reports_engine_capability_bits(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.get(f"{base}/studio/caps") as r:
            assert r.status == 200
            data = await r.json()
        assert data["engine_ready"] is True
        assert data["image_families"]["qwen21"]["caps"]["edit_multi_ref"] is True
        assert data["image_families"]["qwen21"]["caps"]["lora"] is False
        assert data["video_families"]["minimaxh3"]["caps"]["keyframe_anchors"] is True
        assert data["ref_limits"] == {"images": 9, "videos": 3, "audios": 3}
        assert data["frames_grid"] == "17n+5"
        assert data["features"]["outpaint"] is False and data["features"]["llm"] is False
        assert any("LoRA" in note for note in data["notes"])       # 不可用功能写明原因
        assert any("SAM3" in note for note in data["notes"])
        # M14 的 LoRA 表：三发各一条，模型根是空的（_data 钉进 tmp）就全部不在、不给绝对路径
        assert data["version"] == caps.CAPS_VERSION
        assert set(data["loras"]) == {"outpaint", "head_swap", "body_swap"}
        assert all(v["available"] is False and v["abs_path"] == "" for v in data["loras"].values())
        assert any("qwen-image-2.1-outpaint-v2.safetensors" in n for n in data["notes"]), "缺哪颗要点名"
        async with s.get(f"{base}/studio/info") as r:
            info = await r.json()
        assert info["caps"]["engine_ready"] is True
        assert info["canvas_dir"] == str(paths.canvas_dir())
        assert info["gallery_dir"] == str(paths.gallery_dir())

    _run(_app(api=FakeAPI()), body)


def test_caps_is_explicit_when_engine_missing(tmp_path, monkeypatch):
    """引擎没起来：能力表显式空表，前端据此整页自述不可用，不给只会报错的按钮。"""
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.get(f"{base}/studio/caps") as r:
            data = await r.json()
        assert data["engine_ready"] is False
        assert data["image_families"] == {} and data["video_families"] == {}
        assert data["notes"]
        # 文件层路由不依赖引擎就绪：素材库与配方照读照写。
        async with s.post(f"{base}/studio/recipes/list", json={}) as r:
            assert r.status == 200
        async with s.get(f"{base}/studio/media/roots") as r:
            assert r.status == 200

    _run(_app(), body)


def test_frames_grid_mapping():
    """时长 → 帧数只认 17n+5 网格：越格给 None，导演页据此显式拒绝。"""
    from neostudio import caps

    assert caps.frames_for_seconds(22 / 24) == 22
    assert caps.frames_for_seconds(39 / 24) == 39
    assert caps.frames_for_seconds(1.0) is None
    assert caps.seconds_for_frames(22) == round(22 / 24, 3)
    assert caps.seconds_for_frames(23) is None
