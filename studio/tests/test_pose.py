"""M13 3D 姿势层逐路由判据：/pose-dist/* · /models/* · /studio/pose/{status,scenes,scene,scene/delete,export_*}。

判据对着四条口径：
1. 两级落点（数据根优先、随包副本兜底）—— 装没装、来自哪一级要在 status 里说清；
2. 静态伺服是越界闸 + 类型表 + 缓存策略三件事：`..` 一律 403，.wasm/.glb 类型不修就是页面白屏，
   带 hash 的产物长缓存、入口页每次问一次并注入宿主样式；
3. 姿势存档 = 一份 JSON 一个文件，名字直接当文件名（Windows 禁字符在入口挡），原子写；
4. 导出落进素材库根的 Pose/ 目录，认 PNG/JPEG/WEBP 的魔数，一次图组封顶 12 张，重名只追加序号。
形状与 tests/test_skills.py 一致：自建 aiohttp 测试服 + 客户端。
"""
import asyncio
import base64
import hashlib
import json
import re
from pathlib import Path

import aiohttp
from aiohttp import web

from neostudio import caps, paths, pose, service
from neostudio.engine_link import EngineHandle

TOKEN = "p" * 64
PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 64).decode()
JPEG = base64.b64encode(b"\xff\xd8" + b"1" * 64).decode()


class FakeAPI:
    def manifest(self):
        return {"version": "1.1", "families": {}, "ref_limits": {}}


def _data(tmp_path, monkeypatch, packaged=True):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    # 随包副本是包内资产：判据里指到临时目录，不然扫到的是真随仓库带的 pose/dist
    monkeypatch.setenv("NEO_STUDIO_PACKAGED_POSE", str(tmp_path / "pkg" / "pose" / "dist") if packaged else "")
    paths.reset_path_cache()
    paths.ensure_dirs()
    return tmp_path


def _make_dist(root: Path, *, wasm: bool = False) -> Path:
    """一份最小姿势包产物：入口页 + 带 hash 的产物 + 一具素体（可选一份 wasm 解码器）。"""
    dist = root / "pose" / "dist"
    (dist / "assets").mkdir(parents=True, exist_ok=True)
    (dist / "models").mkdir(parents=True, exist_ok=True)
    (dist / "index.html").write_text(
        "<!doctype html><html><head><title>pose</title></head><body><div id=app></div></body></html>",
        encoding="utf-8")
    (dist / "assets" / "index-ABCD.js").write_text("console.log(1)", encoding="utf-8")
    (dist / "models" / "bodyMale.glb").write_bytes(b"glTF\x02\x00\x00\x00")
    if wasm:
        (dist / "assets" / "draco_decoder.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
    return dist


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


def test_status_says_not_installed_with_hint(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.get(f"{base}/studio/pose/status") as r:
            assert r.status == 200
            data = await r.json()
        assert data["installed"] is False
        assert data["dist_source"] == ""
        assert data["models_present"] is False
        assert "sync_pose_dist" in data["hint"]
        # 桥的能力位与名单：hostUi=True 是「宿主自带控件面板，姿势页收起自己的 demo 控件」——
        # 这一页的界面就是两条透明工具条那套面板，与参考端 studio/pose.py 的 BRIDGE_CAPS 逐字同名
        assert data["caps"]["hostUi"] is True
        assert data["caps"]["pose"] is True
        assert data["caps"]["photo3d"] is False and data["caps"]["mesh"] is False
        assert data["caps"]["pano"] is False and data["caps"]["lib_write"] is False
        assert "pose:save-scene" in data["bridge"]["messages"]
        assert "pose:open-scene" in data["bridge"]["messages"]

    _run(_app(), body)


def test_status_reports_data_root_first(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)
    _make_dist(tmp_path)

    async def body(s, base):
        async with s.get(f"{base}/studio/pose/status") as r:
            data = await r.json()
        assert data["installed"] is True
        assert data["dist_source"] == "data"
        assert data["models_present"] is True
        assert data["hint"] == ""

    _run(_app(), body)


def test_status_falls_back_to_packaged_copy(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)
    pkg = tmp_path / "pkg" / "pose" / "dist"
    pkg.mkdir(parents=True)
    (pkg / "index.html").write_text("<html><head></head><body></body></html>", encoding="utf-8")
    (pkg / "models").mkdir()
    (pkg / "models" / "bodyFemale.glb").write_bytes(b"glTF\x02\x00\x00\x00")

    async def body(s, base):
        async with s.get(f"{base}/studio/pose/status") as r:
            data = await r.json()
        assert data["installed"] is True
        assert data["dist_source"] == "package"
        assert data["models_present"] is True

    _run(_app(), body)


def test_caps_pose_3d_tracks_the_package(tmp_path, monkeypatch):
    """能力闸门：姿势包在不在就是 pose_3d 那一枚，缺包时 notes 里要有一句人话。"""
    _data(tmp_path, monkeypatch)
    manifest = {"version": "1.1",
                "families": {"qwen21": {"display": "Qwen 2.1", "media": "image",
                                        "capabilities": {"t2i": True, "edit_multi_ref": True}}},
                "ref_limits": {}}
    built = caps.build(manifest, llm_ready=True)
    assert built["features"]["pose_3d"] is False
    assert any("姿势包" in note for note in built["notes"])

    _make_dist(tmp_path)
    built = caps.build(manifest, llm_ready=True)
    assert built["features"]["pose_3d"] is True
    assert not any("姿势包" in note for note in built["notes"])


def test_dist_serves_entry_page_with_host_css_and_cache(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)
    _make_dist(tmp_path, wasm=True)

    async def body(s, base):
        # 入口页：注入宿主样式 + 每次问一次（no-cache）
        async with s.get(f"{base}/pose-dist/index.html") as r:
            assert r.status == 200
            assert r.headers["Content-Type"].startswith("text/html")
            assert r.headers["Cache-Control"] == "no-cache"
            page = await r.text()
        assert "neo-pose-host-css" in page
        # 前缀为空时默认就是入口页（iframe 只写 /pose-dist/ 也要能开）
        async with s.get(f"{base}/pose-dist/") as r:
            assert r.status == 200
            assert "neo-pose-host-css" in await r.text()
        # 带 hash 的产物：长缓存 immutable
        async with s.get(f"{base}/pose-dist/assets/index-ABCD.js") as r:
            assert r.status == 200
            assert r.headers["Content-Type"].startswith("text/javascript")
            assert "immutable" in r.headers["Cache-Control"]
        # wasm：类型不修就是 Chrome 拒绝执行，three.js 的解码器直接白屏
        async with s.get(f"{base}/pose-dist/assets/draco_decoder.wasm") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "application/wasm"
        # 产物里写死的绝对路径 /models/…
        async with s.get(f"{base}/models/bodyMale.glb") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "model/gltf-binary"
        # 缺件是显式 404，不是一片空白页
        async with s.get(f"{base}/pose-dist/nope.js") as r:
            assert r.status == 404
        # 不伺服的类型（.exe）在类型闸上挡掉
        (tmp_path / "pose" / "dist" / "evil.exe").write_bytes(b"MZ")
        async with s.get(f"{base}/pose-dist/evil.exe") as r:
            assert r.status == 415

    _run(_app(), body)


def test_static_path_traversal_is_forbidden(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)
    _make_dist(tmp_path)
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")

    async def body(s, base):
        for url in [f"{base}/pose-dist/../secret.txt", f"{base}/pose-dist/..%2Fsecret.txt",
                    f"{base}/models/../secret.txt"]:
            async with s.get(url) as r:
                assert r.status in (403, 404), url
                if r.status == 403:
                    data = await r.json()
                    assert data["code"] == "path_forbidden"

    _run(_app(), body)


def test_missing_package_serves_explicit_503(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.get(f"{base}/pose-dist/index.html") as r:
            assert r.status == 503
            data = await r.json()
        assert data["code"] == "pose_dist_missing"

    _run(_app(), body)


def test_pose_routes_do_not_need_the_engine(tmp_path, monkeypatch):
    """姿势页的读侧不依赖引擎就绪：引擎缺席时状态与伺服照样答得出。"""
    _data(tmp_path, monkeypatch)
    _make_dist(tmp_path)

    async def body(s, base):
        async with s.get(f"{base}/studio/pose/status") as r:
            assert r.status == 200
            assert (await r.json())["installed"] is True
        # 兜底路由不吃这两级前缀：拿到的是姿势包，不是前端 SPA
        async with s.get(f"{base}/pose-dist/index.html") as r:
            assert "neo-pose-host-css" in await r.text()

    _run(_app(), body)


def test_scene_save_load_roundtrip(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        payload = {"name": "坐姿 参考", "scene": {"format": "3dpose.scene/1", "members": [{"rig": "m"}]}}
        async with s.post(f"{base}/studio/pose/scene", json=payload) as r:
            assert r.status == 200
            data = await r.json()
        assert data["success"] is True
        saved = Path(data["path"])
        assert saved.is_file() and saved.parent == paths.pose_scenes_dir()
        # 原子写：不留 .tmp 半成品
        assert not list(paths.pose_scenes_dir().glob("*.tmp"))

        async with s.get(f"{base}/studio/pose/scenes") as r:
            data = await r.json()
        assert [x["name"] for x in data["scenes"]] == ["坐姿 参考"]

        async with s.get(f"{base}/studio/pose/scene?name=坐姿 参考") as r:
            assert r.status == 200
            data = await r.json()
        assert data["scene"]["members"][0]["rig"] == "m"

        # 同名再存是覆盖（姿势名就是文件名，不追加序号）
        async with s.post(f"{base}/studio/pose/scene", json={"name": "坐姿 参考", "scene": {"v": 2}}) as r:
            assert r.status == 200
        async with s.get(f"{base}/studio/pose/scenes") as r:
            data = await r.json()
        assert len(data["scenes"]) == 1

    _run(_app(), body)


def test_scene_name_gate_and_missing_scene(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        for bad in ["", "   ", "a/b", "a\\b", 'a:b', "a<b", "a|b", "a?b", "..", "name..", "x" * 65]:
            async with s.post(f"{base}/studio/pose/scene", json={"name": bad, "scene": {"v": 1}}) as r:
                assert r.status == 400, bad
                assert (await r.json())["code"] == "pose_bad_request"
            async with s.get(f"{base}/studio/pose/scene?name={bad}") as r:
                assert r.status == 400, bad

        # 场景不是一份对象：姿势页没交回内容，409 说清楚
        async with s.post(f"{base}/studio/pose/scene", json={"name": "ok", "scene": [1, 2]}) as r:
            assert r.status == 409
            assert (await r.json())["code"] == "pose_scene_invalid"

        async with s.get(f"{base}/studio/pose/scene?name=没有这一份") as r:
            assert r.status == 404
            assert (await r.json())["code"] == "pose_scene_not_found"

    _run(_app(), body)


def test_scene_delete_removes_the_file(tmp_path, monkeypatch):
    """「删除本机姿势文件」要真把盘上那份收掉。

    页面一度是把 `_delete: true` 混进场景对象再存一次 —— 后端不认这个键，整场原样重写，
    行从列表里掉了、文件还在，刷新就回来。删除单独一条路由。
    """
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.post(f"{base}/studio/pose/scene",
                          json={"name": "要删的那份", "scene": {"v": 1}}) as r:
            assert r.status == 200
            path = Path((await r.json())["path"])
        assert path.is_file()

        async with s.post(f"{base}/studio/pose/scene/delete", json={"name": "要删的那份"}) as r:
            assert r.status == 200
            data = await r.json()
        assert data["success"] is True and data["deleted"] is True
        assert not path.exists()

        async with s.get(f"{base}/studio/pose/scenes") as r:
            data = await r.json()
        assert data["scenes"] == []

        # 删一份不在的：404 说清楚，不静默成功
        async with s.post(f"{base}/studio/pose/scene/delete", json={"name": "没有这一份"}) as r:
            assert r.status == 404
            assert (await r.json())["code"] == "pose_scene_not_found"

        # 名字过同一道字符闸
        async with s.post(f"{base}/studio/pose/scene/delete", json={"name": "a/b"}) as r:
            assert r.status == 400

    _run(_app(), body)


def test_export_image_lands_in_gallery_pose(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.post(f"{base}/studio/pose/export_image", json={"data": PNG, "name": "pose_shot"}) as r:
            assert r.status == 200
            data = await r.json()
        assert data["filename"] == "pose_shot.png"
        assert data["subfolder"] == "Pose"
        # 素材库坐标：送进编辑页吃这一条（mediaTake 认 gallery/<相对名>）
        assert data["id"] == "gallery/Pose/pose_shot.png"
        assert (paths.gallery_dir() / "Pose" / "pose_shot.png").is_file()

        # 重名只追加序号，不覆盖已有文件
        async with s.post(f"{base}/studio/pose/export_image", json={"data": PNG, "name": "pose_shot"}) as r:
            data = await r.json()
        assert data["filename"] == "pose_shot_1.png"

        # 坏 base64 / 非图片字节 / 空图：都在解码这一层挡掉，素材库不落脚本与二进制
        for bad in ["", "not-base64-@@@", "aGVsbG8=", base64.b64encode(b"MZ\x90\x00").decode()]:
            async with s.post(f"{base}/studio/pose/export_image", json={"data": bad}) as r:
                assert r.status == 413, bad
                assert (await r.json())["code"] == "pose_image_invalid"

        # data URI 前缀吃不吃都行
        async with s.post(f"{base}/studio/pose/export_image",
                          json={"data": "data:image/png;base64," + PNG, "name": "shot"}) as r:
            assert r.status == 200

    _run(_app(), body)


def test_export_set_writes_in_request_order(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        files = [{"name": "pose_depth", "data": PNG}, {"name": "pose_skeleton", "data": JPEG}]
        async with s.post(f"{base}/studio/pose/export_set", json={"files": files}) as r:
            assert r.status == 200
            data = await r.json()
        # 落盘顺序 = 请求顺序：前端「送进编辑页」按同下标取那张控制图
        assert data["saved"] == ["pose_depth.png", "pose_skeleton.jpg"]
        assert data["count"] == 2
        assert data["subfolder"] == "Pose"
        assert (paths.gallery_dir() / "Pose" / "pose_skeleton.jpg").is_file()

        async with s.post(f"{base}/studio/pose/export_set", json={"files": []}) as r:
            assert r.status == 400

        too_many = [{"name": f"p{i}", "data": PNG} for i in range(13)]
        async with s.post(f"{base}/studio/pose/export_set", json={"files": too_many}) as r:
            assert r.status == 413
            assert (await r.json())["code"] == "pose_set_too_many"

        # 整批先验完再写：坏的一张在写盘前就挡掉，Pose 目录不留半批
        before = sorted(p.name for p in (paths.gallery_dir() / "Pose").iterdir())
        async with s.post(f"{base}/studio/pose/export_set",
                          json={"files": [{"name": "ok", "data": PNG}, {"name": "bad", "data": "MZ"}]}) as r:
            assert r.status == 413
        after = sorted(p.name for p in (paths.gallery_dir() / "Pose").iterdir())
        assert after == before

    _run(_app(), body)
# —— 随包副本（pose/dist）自身的判据 ——
# 装出去的机器没有 <数据根>/pose/dist，随包副本就是「开箱能跑」那一级。
# 它一旦落后于姿势仓库产物，应用会直接露出姿势包自己的演示工具条（2026-11-27 翻过车），
# 所以副本必须自洽、可复现、带宿主闸口 —— 三条都在这里钉住。
REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGED = REPO_ROOT / "pose" / "dist"


def test_packaged_copy_is_reproducible_and_self_consistent():
    """MANIFEST 的 sha256 逐文件对得上，且不漏文件、不多列；生成器脚本本身要在仓库里。

    半新半旧（入口页换了、assets 没换）是随包副本最容易烂成这样的形态：
    页面引用一个包里不存在的 hash，装出去直接白屏。
    """
    assert (REPO_ROOT / "tools" / "build_pose_package.ps1").is_file(), \
        "MANIFEST 点名的生成器不在仓库里 —— 副本无法刷新，必然烂掉"
    mf = json.loads((PACKAGED / "MANIFEST.json").read_text(encoding="utf-8"))
    assert mf["generator"] == "tools/build_pose_package.ps1"
    listed = {f["path"]: f for f in mf["files"]}
    on_disk = {p.relative_to(PACKAGED).as_posix() for p in PACKAGED.rglob("*") if p.is_file()}
    on_disk.discard("MANIFEST.json")  # 清单描述载荷，不自述
    assert on_disk == set(listed), f"清单与磁盘不符：缺 {on_disk - set(listed)} 多 {set(listed) - on_disk}"
    for rel, meta in listed.items():
        p = PACKAGED / rel
        assert p.stat().st_size == meta["bytes"], f"{rel} 字节数对不上"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == meta["sha256"], f"{rel} 内容对不上"
    assert mf["total_bytes"] == sum(f["bytes"] for f in mf["files"])


def test_packaged_copy_ships_host_ui_gates():
    """副本入口页必须带宿主模式闸口，且引用的资源都在包里。

    闸口有两道：早于模块脚本的那段 inline（宿主里给 <html> 打 data-host-ui）
    与产物 CSS 里的 html[data-host-ui] 隐藏规则。缺前者 = 装出去露姿势包工具条。
    """
    html = (PACKAGED / "index.html").read_text(encoding="utf-8")
    assert "data-host-ui" in html, "副本入口页没有宿主模式闸口 —— 装出去会露姿势包自己的工具条"
    assert "window.parent !== window" in html, "闸口不是「被嵌进宿主里才收」这一条"
    refs = re.findall(r"\./assets/[A-Za-z0-9._-]+", html)
    assert refs, "入口页没有引用任何产物资源"
    for ref in refs:
        assert (PACKAGED / ref[2:].replace("/", "/")).is_file(), f"入口页引用了包里不存在的 {ref}"
    # 许可文本随包分发
    assert (PACKAGED / "LICENSE").is_file() and (PACKAGED / "THIRD-PARTY.md").is_file()
    # 开箱能跑的最小资产：两个标准素体 + 内置道具注册表
    for rel in ("models/bodyMale.glb", "models/bodyFemale.glb", "models/props/index.json"):
        assert (PACKAGED / rel).is_file(), f"副本缺 {rel} —— 开箱跑不起来"


