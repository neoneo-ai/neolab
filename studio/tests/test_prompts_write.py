"""M11 提示词库写侧（存）逐路由判据：/studio/prompts/save 与它和删 / 设封口的衔接。

判据对着 M11 的口径：只认 custom 池（预设池只读）、同名追加 `-1` / `-2` 不覆盖、
名字直接拼进落盘路径所以段里的 `..` 与盘符在入口挡掉、正文封顶。
形状与 tests/test_studio_api.py 一致：自建 aiohttp 测试服 + 客户端。
"""
import asyncio
import base64
from pathlib import Path

import aiohttp
from aiohttp import web

from neostudio import paths, prompts, service
from neostudio.engine_link import EngineHandle

TOKEN = "b" * 64
PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


class FakeAPI:
    def manifest(self):
        return {"version": "1.1", "families": {}, "ref_limits": {}}


def _data(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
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
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    port = runner.addresses[0][1]
    try:
        async with aiohttp.ClientSession() as session:
            await body(session, f"http://127.0.0.1:{port}")
    finally:
        await runner.cleanup()


def _run(app, body):
    asyncio.run(_with_server(app, body))


def test_prompts_save_lands_in_custom_pool_and_reads_back(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.post(f"{base}/studio/prompts/save",
                          json={"name": "人物/武士", "text": "雨中武士，霓虹街景"}) as r:
            assert r.status == 201
            data = await r.json()
            assert data["name"] == "人物/武士"
            assert data["source"] == "custom"
            assert data["renamed"] is False
            assert data["kind"] == "image"
        target = prompts.pool_dir("custom") / "人物" / "武士.txt"
        assert target.is_file()
        assert target.read_text(encoding="utf-8") == "雨中武士，霓虹街景"
        async with s.post(f"{base}/studio/prompts/load", json={"name": "人物/武士"}) as r:
            got = await r.json()
            assert got["text"] == "雨中武士，霓虹街景"
            assert got["source"] == "custom"
        async with s.post(f"{base}/studio/prompts/list", json={}) as r:
            rows = (await r.json())["prompts"]
        assert [row for row in rows if row["name"] == "人物/武士"]

    _run(_app(api=FakeAPI()), body)


def test_prompts_save_video_source_lands_in_video_pool(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.post(f"{base}/studio/prompts/save",
                          json={"name": "couple/地铁", "text": "镜头跟随两人走进地铁，运镜缓慢",
                                "source": "video"}) as r:
            data = await r.json()
            assert data["name"] == "video/couple/地铁"
            assert data["kind"] == "video"
        assert (prompts.pool_dir("custom") / "video" / "couple" / "地铁.txt").is_file()
        # 已经带 video/ 前缀的名字不再叠第二层
        async with s.post(f"{base}/studio/prompts/save",
                          json={"name": "video/直接一条", "text": "一段镜头", "source": "video"}) as r:
            assert (await r.json())["name"] == "video/直接一条"


def test_prompts_save_duplicate_name_appends_suffix_and_keeps_original(tmp_path, monkeypatch):
    """同名追加 `-1` / `-2`：把当前这条存成新条目是高频动作，覆盖就是把用户那份抹掉。"""
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        for expect in ("武士", "武士-1", "武士-2"):
            async with s.post(f"{base}/studio/prompts/save",
                              json={"name": "武士", "text": f"第 {expect} 条"}) as r:
                data = await r.json()
                assert data["name"] == expect
                assert data["renamed"] is (expect != "武士")
        custom = prompts.pool_dir("custom")
        assert (custom / "武士.txt").read_text(encoding="utf-8") == "第 武士 条"
        assert (custom / "武士-1.txt").is_file() and (custom / "武士-2.txt").is_file()
        assert not (custom / "武士-3.txt").exists()

    _run(_app(api=FakeAPI()), body)


def test_prompts_save_rejects_empty_text_and_presets_pool(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.post(f"{base}/studio/prompts/save", json={"name": "x", "text": "  "}) as r:
            assert r.status == 400
            assert (await r.json())["code"] == "prompts_text_empty"
        async with s.post(f"{base}/studio/prompts/save",
                          json={"name": "x", "text": "字" * (prompts.PROMPT_TEXT_MAX + 1)}) as r:
            assert r.status == 413
            assert (await r.json())["code"] == "prompts_text_too_large"
        async with s.post(f"{base}/studio/prompts/save",
                          json={"name": "x", "text": "正文", "source": "presets"}) as r:
            assert r.status == 400
            assert (await r.json())["code"] == "prompts_source_invalid"
        async with s.post(f"{base}/studio/prompts/save", json={"name": "   ", "text": "正文"}) as r:
            assert (await r.json())["code"] == "prompts_name_missing"

    _run(_app(api=FakeAPI()), body)


def test_prompts_save_name_gate_blocks_traversal_and_drive_letters(tmp_path, monkeypatch):
    """名字直接拼进落盘路径：`..` 与盘符段在入口挡掉，落点永远在 custom 根里。"""
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.post(f"{base}/studio/prompts/save",
                          json={"name": "../逃逸", "text": "正文"}) as r:
            name = (await r.json())["name"]
        assert name == "逃逸"
        async with s.post(f"{base}/studio/prompts/save",
                          json={"name": "C:/Windows/evil", "text": "正文"}) as r:
            name2 = (await r.json())["name"]
        assert name2 == "Windows/evil"
        custom = prompts.pool_dir("custom").resolve()
        for rel in (name, name2):
            assert custom in (custom / rel).resolve().parents
        assert not (custom.parent / "逃逸.txt").exists()

    _run(_app(api=FakeAPI()), body)


def test_prompts_save_then_cover_then_delete_cleans_every_sidecar(tmp_path, monkeypatch):
    """存 → 设封面 → 删：一条写侧全流程走通，删要把正文 / 封面 / 指针 / 标签键一起收。"""
    _data(tmp_path, monkeypatch)
    (paths.input_root() / "shot.png").write_bytes(PNG_1PX)

    async def body(s, base):
        async with s.post(f"{base}/studio/prompts/save",
                          json={"name": "全流程", "text": "雨中武士"}) as r:
            assert r.status == 201
        async with s.post(f"{base}/studio/prompts/set_cover",
                          json={"name": "全流程", "filename": "shot.png", "subfolder": "input"}) as r:
            assert r.status == 201
        entry = prompts.resolve_prompt_file("全流程")
        assert entry is not None and entry.is_file()
        assert entry.with_suffix(".jpg").is_file()
        assert entry.with_suffix(".jpg").with_suffix(".cover.json").is_file()
        async with s.post(f"{base}/studio/prompts/delete", json={"name": "全流程"}) as r:
            removed = (await r.json())["removed"]
        assert "txt" in removed and "cover" in removed and "pointer" in removed
        assert not entry.exists() and not entry.with_suffix(".jpg").exists()

    _run(_app(api=FakeAPI()), body)


def test_prompts_save_runs_the_flat_migration_first(tmp_path, monkeypatch):
    """写侧照读侧先跑两步迁移：旧平铺还躺在根层时，存进去的落点要与列表看到的一致。"""
    root = _data(tmp_path, monkeypatch)
    (root / "prompts" / "旧平铺.txt").write_text("旧的一条", encoding="utf-8")

    async def body(s, base):
        async with s.post(f"{base}/studio/prompts/save",
                          json={"name": "新的一条", "text": "新的正文"}) as r:
            assert r.status == 201
        custom = prompts.pool_dir("custom")
        assert (custom / "旧平铺.txt").is_file()
        assert (custom / "新的一条.txt").is_file()
        assert not (root / "prompts" / "旧平铺.txt").exists()

    _run(_app(api=FakeAPI()), body)


    _run(_app(api=FakeAPI()), body)
