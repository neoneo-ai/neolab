"""M9f 云端提示词镜像判据：带 `prompts` 标签的云端目录 → `presets/` 池的 .txt + 封面 + 标签。

云端那一侧用假 OSS 服顶替（与 tests/test_cloud_root.py 同一份形状），判据不碰公网。

钉住的事：
1. 只动带 `prompts` 标签的目录，且只写 `presets/` —— 出厂池、`collections/` 与用户的 `custom/` 不碰。
2. 幂等：同一条云端条目第二次镜像不重写（配对先比标题前缀，比不拢再比正文前缀）。
3. 云端删掉的条从池子里收掉；**目录索引没刷到主索引当前 `rev` 时不删**（一次断网清掉整池是最糟的）。
4. 封面落成 `<条>.jpg`（512px 长边）+ `<条>.cover.json` 指针，指针记的是云端那条成片的来路。
"""
import asyncio
import io
import json
from pathlib import Path

import aiohttp
from aiohttp import web

from neostudio import cloud, paths, prompt_mirror, prompts, service
from neostudio.engine_link import EngineHandle

TOKEN = "b" * 64


def _data(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    paths.reset_path_cache()
    paths.ensure_dirs()
    cloud.reset_cloud_state()
    return tmp_path


def _jpeg_bytes(width=6, height=6) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (200, 30, 10)).save(buf, "JPEG")
    return buf.getvalue()


def _png_bytes(width=8, height=8) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (10, 120, 200)).save(buf, "PNG")
    return buf.getvalue()


class FakeOss:
    """假云端：主索引 / 目录索引 / 原文件 / 旁车 .txt / 缩略图，全部按 v2 索引形状摆好。"""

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
            "tags": tags if tags is not None else ["prompts"],
        }
        self.dirs[name] = {"version": 2, "name": name, "generated_at": rev, "items": items}

    def add_prompt(self, name, filename, title, body, tags="人物, 雨", kind="image", mtime=100.0):
        """一条云端提示词：媒体文件 + 旁车 .txt（发布器那套 `标题：/提示词：/标签：` 形状）。"""
        thumb = f"thumbnails/{name}/{Path(filename).stem}.jpg"
        sidecar = f"标题：{title}\n提示词：{body}\n标签：{tags}\n来源：prompts.chat"
        self.files[f"{name}/{filename}"] = _png_bytes()
        self.files[f"{name}/{Path(filename).stem}.txt"] = sidecar.encode("utf-8")
        self.files[thumb] = _jpeg_bytes()
        return {"filename": filename, "type": kind, "size": 1234, "mtime": mtime,
                "txt_content": sidecar, "thumbnail": thumb}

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
        if rest.endswith(".txt"):
            return web.Response(body=blob, content_type="text/plain")
        return web.Response(body=blob,
                            content_type="image/jpeg" if rest.startswith("thumbnails/") else "image/png")


async def _serve_oss(oss):
    runner = web.AppRunner(oss.app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, runner.addresses[0][1]


def _oss_config(base):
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


def _pool():
    return prompts.pool_dir("presets")


def test_mirror_lands_in_presets_pool_with_cover_and_tags(tmp_path, monkeypatch):
    """刷新一次：图像条进 `presets/<目录>/`、视频条进 `presets/video/<目录>/`，带封面与标签索引。"""
    _data(tmp_path, monkeypatch)
    oss = FakeOss()
    oss.add_dir("couple", "2026-11-20T00:00:00Z", [
        oss.add_prompt("couple", "05_地铁通勤.png", "地铁通勤", "一对情侣在地铁里对视", kind="image"),
        oss.add_prompt("couple", "06_雨夜街头.png", "雨夜街头", "镜头跟拍两人走过雨夜街头",
                       kind="video"),
    ])

    async def body(s, base):
        runner, port = await _serve_oss(oss)
        _oss_config(f"http://127.0.0.1:{port}/neo/presets")
        try:
            async with s.post(f"{base}/studio/cloud/refresh", json={}) as r:
                data = await r.json()
            mirror = data["mirror"]
            assert data["success"] and mirror["directories"] == 1
            assert mirror["added"] == 2 and mirror["removed"] == 0 and mirror["covers"] == 2
            assert mirror["offline"] == []

            image_txt = _pool() / "couple" / "地铁通勤.txt"
            video_txt = _pool() / "video" / "couple" / "雨夜街头.txt"
            assert image_txt.is_file() and image_txt.read_text(encoding="utf-8").strip() == "一对情侣在地铁里对视"
            assert video_txt.is_file()
            # 尾部 `标签：` `来源：` 是发布器记的来路，不进正文（进了会一起贴进生成面板）
            assert "来源" not in image_txt.read_text(encoding="utf-8")

            cover = image_txt.with_suffix(".jpg")
            assert cover.is_file()
            pointer = json.loads(image_txt.with_suffix(".cover.json").read_text(encoding="utf-8"))
            assert pointer["subfolder"] == "cloud/couple" and pointer["kind"] == "image"
            assert pointer["filename"] == "05_地铁通勤.png"
            assert json.loads(video_txt.with_suffix(".cover.json").read_text(encoding="utf-8"))["kind"] == "video"

            index = json.loads(prompts.tags_file("presets").read_text(encoding="utf-8"))
            assert index["couple/地铁通勤"] == ["人物", "雨"]
            assert index["video/couple/雨夜街头"] == ["人物", "雨"]

            async with s.post(f"{base}/studio/prompts/list", json={}) as r:
                rows = {row["name"]: row for row in (await r.json())["prompts"]}
            row = rows["couple/地铁通勤"]
            assert row["source"] == "presets" and row["has_cover"] is True
            video_row = rows["video/couple/雨夜街头"]
            assert video_row["cover_media"]["kind"] == "video"
            assert "local=1" in video_row["cover_media"]["src"]   # 卡片自动播只吃本机缓存那份
            # 镜像只把 512px 封面落到正文旁边，原文件没落盘：指针要说清这一发（cached=False），
            # 前端照着它退回 sidecar 那张 —— 灯箱铺那条取不到的直链就是一张破图
            assert row["cover_media"]["cached"] is False
            assert video_row["cover_media"]["cached"] is False
        finally:
            await runner.cleanup()

    _run(_app(), body)


def test_mirror_is_idempotent(tmp_path, monkeypatch):
    """同一条云端条目第二次镜像不重写：配对先比标题前缀，比不拢再比正文前缀。"""
    _data(tmp_path, monkeypatch)
    oss = FakeOss()
    oss.add_dir("A", "2026-11-20T00:00:00Z",
                [oss.add_prompt("A", "01_武士.png", "武士 特写", "一位武士站在雨中")])

    async def body(s, base):
        runner, port = await _serve_oss(oss)
        _oss_config(f"http://127.0.0.1:{port}/neo/presets")
        try:
            async with s.post(f"{base}/studio/prompts/mirror", json={}) as r:
                first = await r.json()
            target = _pool() / "A" / "武士 特写.txt"
            assert first["added"] == 1 and target.is_file()
            stamp = target.stat().st_mtime_ns
            async with s.post(f"{base}/studio/prompts/mirror", json={}) as r:
                second = await r.json()
            assert second["added"] == 0 and second["removed"] == 0
            assert second["mirrored"] == 1          # 这一发确实看过了云端，只是没重写
            assert target.stat().st_mtime_ns == stamp
            assert sorted(p.name for p in (_pool() / "A").glob("*.txt")) == ["武士 特写.txt"]
        finally:
            await runner.cleanup()

    _run(_app(), body)


def test_mirror_prunes_when_cloud_drops_item(tmp_path, monkeypatch):
    """云端删掉的条一并从池子里收掉（正文 + 封面 + 指针 + 标签键一起走）。"""
    _data(tmp_path, monkeypatch)
    oss = FakeOss()
    items = [oss.add_prompt("A", "01_甲.png", "甲", "第一条正文"),
             oss.add_prompt("A", "02_乙.png", "乙", "第二条正文")]
    oss.add_dir("A", "2026-11-20T00:00:00Z", items)

    async def body(s, base):
        runner, port = await _serve_oss(oss)
        _oss_config(f"http://127.0.0.1:{port}/neo/presets")
        try:
            async with s.post(f"{base}/studio/prompts/mirror", json={}) as r:
                assert (await r.json())["added"] == 2
            gone = _pool() / "A" / "乙.txt"
            assert gone.is_file() and gone.with_suffix(".jpg").is_file()

            # 云端删掉「乙」并把目录 rev 换新：下一发要把这一条从池子里收掉
            oss.add_dir("A", "2026-11-21T00:00:00Z", [items[0]])
            cloud.reset_cloud_state()
            async with s.post(f"{base}/studio/prompts/mirror", json={}) as r:
                data = await r.json()
            assert data["removed"] == 1 and data["added"] == 0
            assert not gone.exists() and not gone.with_suffix(".jpg").exists()
            assert not gone.with_suffix(".cover.json").exists()
            index = json.loads(prompts.tags_file("presets").read_text(encoding="utf-8"))
            assert "A/乙" not in index and "A/甲" in index
        finally:
            await runner.cleanup()

    _run(_app(), body)


def test_mirror_does_not_prune_on_stale_dir_index(tmp_path, monkeypatch):
    """目录索引没刷到主索引当前 `rev`（断网回落）时不删：一次断网清掉整池是最糟的结果。"""
    _data(tmp_path, monkeypatch)
    oss = FakeOss()
    items = [oss.add_prompt("A", "01_甲.png", "甲", "第一条正文"),
             oss.add_prompt("A", "02_乙.png", "乙", "第二条正文")]
    oss.add_dir("A", "2026-11-20T00:00:00Z", items)

    async def body(s, base):
        runner, port = await _serve_oss(oss)
        _oss_config(f"http://127.0.0.1:{port}/neo/presets")
        try:
            async with s.post(f"{base}/studio/prompts/mirror", json={}) as r:
                assert (await r.json())["added"] == 2
            kept = [_pool() / "A" / "甲.txt", _pool() / "A" / "乙.txt"]
            assert all(p.is_file() for p in kept)

            # 主索引换新并删掉「乙」，目录索引这一发取不到（断网）：手上只有旧那一叠
            oss.add_dir("A", "2026-11-21T00:00:00Z", [items[0]])
            del oss.dirs["A"]
            cloud.reset_cloud_state()
            async with s.post(f"{base}/studio/prompts/mirror", json={}) as r:
                data = await r.json()
            assert data["removed"] == 0 and data["added"] == 0
            assert data["offline"] == ["A"]
            assert all(p.is_file() for p in kept)
        finally:
            await runner.cleanup()

    _run(_app(), body)


def test_mirror_only_touches_prompt_tagged_dirs_and_never_custom(tmp_path, monkeypatch):
    """只动带 `prompts` 标签的目录，且只写 presets/：用户的 custom 池同名也不碰。"""
    _data(tmp_path, monkeypatch)
    oss = FakeOss()
    oss.add_dir("Sheet", "2026-11-20T00:00:00Z",
                [oss.add_prompt("Sheet", "01_立绘.png", "立绘", "一张角色立绘")],
                tags=["character-sheet"])
    oss.add_dir("A", "2026-11-20T00:00:00Z", [oss.add_prompt("A", "01_甲.png", "甲", "镜像来的正文")])
    custom = prompts.pool_dir("custom")
    mine = custom / "甲.txt"
    mine.write_text("我自己写的正文，镜像不许动", encoding="utf-8")

    async def body(s, base):
        runner, port = await _serve_oss(oss)
        _oss_config(f"http://127.0.0.1:{port}/neo/presets")
        try:
            async with s.post(f"{base}/studio/prompts/mirror", json={}) as r:
                data = await r.json()
            assert data["directories"] == 1 and data["added"] == 1
            assert (_pool() / "A" / "甲.txt").read_text(encoding="utf-8").strip() == "镜像来的正文"
            assert not (_pool() / "Sheet").exists()          # 没有 prompts 标签：不镜像
            assert mine.is_file() and mine.read_text(encoding="utf-8").strip() == "我自己写的正文，镜像不许动"
        finally:
            await runner.cleanup()

    _run(_app(), body)


def test_mirrored_prompt_is_readonly(tmp_path, monkeypatch):
    """云端预设删不动：镜像落点是只读池，设封面与删除都显式 403，条目与封面照旧在盘上。

    只读不只是「界面上没铺那两颗钮」：镜像每轮把云端还在的条目补回来，本地删了下一轮就回来，
    这一池从设计上就不给删。后端同一处挡，换个入口（直连接口）照样改不动，且显式报错不静默改盘。
    """
    _data(tmp_path, monkeypatch)
    oss = FakeOss()
    oss.add_dir("couple", "2026-11-20T00:00:00Z", [
        oss.add_prompt("couple", "05_地铁通勤.png", "地铁通勤", "一对情侣在地铁里对视"),
    ])

    async def body(s, base):
        runner, port = await _serve_oss(oss)
        _oss_config(f"http://127.0.0.1:{port}/neo/presets")
        try:
            async with s.post(f"{base}/studio/prompts/mirror", json={}) as r:
                assert (await r.json())["added"] == 1
            txt = _pool() / "couple" / "地铁通勤.txt"
            cover = txt.with_suffix(".jpg")
            assert txt.is_file() and cover.is_file()

            for path, payload in (
                ("/studio/prompts/set_cover", {"name": "couple/地铁通勤", "filename": "x.png",
                                               "subfolder": "input"}),
                ("/studio/prompts/delete", {"name": "couple/地铁通勤"}),
            ):
                async with s.post(f"{base}{path}", json=payload) as r:
                    assert r.status == 403, path
                    assert (await r.json())["code"] == "prompts_readonly_pool", path

            # 显式报错，不静默改盘：条目与封面还在，列表照旧认这一条是预设池
            assert txt.is_file() and cover.is_file()
            async with s.post(f"{base}/studio/prompts/list", json={}) as r:
                rows = {row["name"]: row for row in (await r.json())["prompts"]}
            assert rows["couple/地铁通勤"]["source"] == "presets"

            # 这一池的条目只由镜像收：云端还在就不删，用户侧没有「删云端预设」这一发
            async with s.post(f"{base}/studio/prompts/mirror", json={}) as r:
                assert (await r.json())["removed"] == 0
            assert txt.is_file()
        finally:
            await runner.cleanup()

    _run(_app(), body)

