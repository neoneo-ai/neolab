"""数据目录单测：一个目录装下一切（input/output/logs/configs/run）、设置覆盖、回落、旧设置继承。

口径：默认 `<安装目录>/data`；便携 exe 放哪个盘数据就跟哪个盘；装进只读位置才回落 %APPDATA%；
设置里显式指定的目录优先且不静默换地方；迁移 = 挪一个目录，旧设置首次启动继承过来。
"""
import asyncio
import json
from pathlib import Path

import aiohttp
from aiohttp import web

from neostudio import paths, service, settings
from neostudio.engine_link import EngineHandle

TOKEN = "a" * 64


# ---------- 解析顺序：环境变量 > 锚点指针 > 安装目录默认 > 回落 ----------

def test_data_dir_holds_everything(tmp_path, monkeypatch):
    monkeypatch.delenv("NEO_STUDIO_DATA", raising=False)
    data = tmp_path / "install" / "data"
    assert paths.data_dir() == data
    assert paths.input_root() == data / "input"
    assert paths.out_root() == data / "output"
    assert paths.logs_dir() == data / "logs"
    assert paths.configs_dir() == data / "configs"
    assert paths.run_dir() == data / "run"
    assert paths.handoff_path().parent == paths.run_dir(), "握手文件也在数据目录里"
    assert paths.geometry_path().parent == data, "窗口几何跟着数据目录走"
    assert paths.uploads_root() == paths.input_root(), "上传落点 = 输入目录"
    assert paths.data_dir_note() == "", "默认目录可写就不该有回落说明"


def test_ensure_dirs_creates_the_whole_layout(tmp_path, monkeypatch):
    monkeypatch.delenv("NEO_STUDIO_DATA", raising=False)
    paths.ensure_dirs()
    for p in (paths.configs_dir(), paths.logs_dir(), paths.run_dir(),
              paths.input_root(), paths.out_root()):
        assert p.is_dir(), p


def test_config_data_dir_takes_effect_and_moves_config(tmp_path, monkeypatch):
    """设置里换数据目录：配置跟着搬，锚点记下指针，重启后认新目录。"""
    monkeypatch.delenv("NEO_STUDIO_DATA", raising=False)
    moved = tmp_path / "moved"
    settings.update({"data_dir": str(moved), "theme": "light"})
    assert paths.data_dir() == moved
    cfg = paths.config_path()
    assert cfg == moved / "configs" / "studio_config.json"
    assert cfg.is_file() and json.loads(cfg.read_text(encoding="utf-8"))["theme"] == "light"
    pointer = json.loads(paths.pointer_path().read_text(encoding="utf-8"))
    assert pointer["data_dir"] == str(moved), "锚点只存指针"
    paths.reset_path_cache()
    assert paths.data_dir() == moved, "指针生效：不依赖环境变量"
    settings.update({"data_dir": ""})
    assert paths.data_dir() == tmp_path / "install" / "data", "留空 = 回到安装目录默认"


def test_env_beats_pointer_and_default(tmp_path, monkeypatch):
    monkeypatch.delenv("NEO_STUDIO_DATA", raising=False)
    settings.update({"data_dir": str(tmp_path / "moved")})
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path / "env-data"))
    assert paths.data_dir() == tmp_path / "env-data"


def test_unwritable_install_dir_falls_back_with_note(tmp_path, monkeypatch):
    """装进不可写位置（示例里是不存在的 Q: 盘）：数据目录回落锚点并登记原因。"""
    monkeypatch.delenv("NEO_STUDIO_DATA", raising=False)
    monkeypatch.setenv("NEO_STUDIO_INSTALL_DIR", r"Q:\neo-studio-nope")
    assert paths.data_dir() == paths.anchor_dir() / "data"
    assert paths.out_root() == paths.anchor_dir() / "data" / "output"
    assert "回落" in paths.data_dir_note() and "Q:" in paths.data_dir_note()


def test_legacy_settings_inherited_once(tmp_path, monkeypatch):
    """旧版设置（锚点里的端口/主题）首次启动继承到新数据目录，不丢配置。

    旧键位 `out_root` / `input_root` 已被 `data_dir` 取代：继承时丢掉，不留死键。
    """
    monkeypatch.delenv("NEO_STUDIO_DATA", raising=False)
    paths._write_json(paths.pointer_path(), {
        "port": 8790,
        "theme": "light",
        "out_root": str(paths.anchor_dir() / "outputs"),
        "input_root": str(paths.anchor_dir() / "uploads"),
    })
    cfg = paths.load_config()
    assert cfg["port"] == 8790 and cfg["theme"] == "light"
    assert "out_root" not in cfg and "input_root" not in cfg, "旧键位不继承"
    assert paths.config_path().is_file(), "继承要落到新数据目录"
    saved = json.loads(paths.config_path().read_text(encoding="utf-8"))
    assert saved["port"] == 8790 and "out_root" not in saved


def test_settings_dir_validation(tmp_path, monkeypatch):
    """显式指定的目录：相对路径与建不出来的目录当场拒，不静默换地方。"""
    for bad, code in (("relative/dir", "settings_path_not_absolute"),
                      (r"Q:\neo-studio-nope", "settings_path_unwritable")):
        try:
            settings.update({"data_dir": bad})
        except settings.SettingError as exc:
            assert exc.code == code, bad
        else:
            raise AssertionError(f"非法目录未被拒：{bad}")
    assert str(paths.load_config().get("data_dir") or "") == "", "被拒的写入不落盘"


def test_settings_current_reports_dirs_and_notes(tmp_path, monkeypatch):
    monkeypatch.delenv("NEO_STUDIO_DATA", raising=False)
    monkeypatch.setenv("NEO_STUDIO_INSTALL_DIR", r"Q:\neo-studio-nope")
    cur = settings.current()
    assert cur["install_root"] == r"Q:\neo-studio-nope"
    assert cur["data_dir"] == str(paths.anchor_dir() / "data")
    assert "回落" in cur["data_dir_note"]
    assert cur["input_root"].endswith("input") and cur["out_root"].endswith("output")
    assert cur["logs_dir"].endswith("logs") and cur["configs_dir"].endswith("configs")
    assert "data_dir" in cur["editable"]


# ---------- 输入根文件服务 ----------

def _app():
    return service.build_app(EngineHandle(api=None, unavailable=None), token=TOKEN, dist=None)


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


def test_inputs_route_lists_and_serves(tmp_path, monkeypatch):
    monkeypatch.delenv("NEO_STUDIO_DATA", raising=False)
    inp = paths.input_root()
    inp.mkdir(parents=True, exist_ok=True)
    (inp / "0001-ref.png").write_bytes(b"\x89PNGrefdata")

    async def body(s, base):
        async with s.get(f"{base}/studio/inputs") as r:
            assert r.status == 200
            data = await r.json()
            assert data["input_root"] == str(inp)
            assert data["data_dir"] == str(tmp_path / "install" / "data")
            assert [it["name"] for it in data["inputs"]] == ["0001-ref.png"]
        async with s.get(f"{base}/engine/inputs/0001-ref.png") as r:
            assert r.status == 200
            assert r.headers["Content-Type"] == "image/png"
            assert (await r.read()) == b"\x89PNGrefdata"
        async with s.get(f"{base}/engine/inputs/..%2f..%2fwin.ini") as r:
            assert r.status == 403
            assert (await r.json())["error"]["code"] == "path_forbidden"
        async with s.get(f"{base}/engine/inputs/C%3a%5cWindows%5cwin.ini") as r:
            assert r.status == 403
        async with s.get(f"{base}/engine/inputs/nope.png") as r:
            assert r.status == 404
            assert (await r.json())["error"]["code"] == "file_not_found"

    _run(_app(), body)


def test_uploads_land_in_input_root(tmp_path, monkeypatch):
    monkeypatch.delenv("NEO_STUDIO_DATA", raising=False)

    async def body(s, base):
        form = aiohttp.FormData()
        form.add_field("file", b"\x89PNGrefdata", filename="ref.png",
                       content_type="image/png")
        async with s.post(f"{base}/engine/uploads", data=form) as r:
            assert r.status == 201
            data = await r.json()
        saved = Path(data["path"])
        assert saved.parent == paths.input_root(), "上传落数据目录里的 input"
        assert saved.is_file()
        async with s.get(f"{base}/studio/inputs") as r:
            listed = await r.json()
            assert [it["name"] for it in listed["inputs"]] == [data["name"]]

    _run(_app(), body)


def test_studio_info_reports_data_dir_layout(tmp_path, monkeypatch):
    monkeypatch.delenv("NEO_STUDIO_DATA", raising=False)

    async def body(s, base):
        async with s.get(f"{base}/studio/info") as r:
            data = await r.json()
            data_dir = tmp_path / "install" / "data"
            assert data["install_root"] == str(tmp_path / "install")
            assert data["data_dir"] == str(data_dir)
            assert data["out_root"] == str(data_dir / "output")
            assert data["input_root"] == str(data_dir / "input")
            assert data["logs_dir"] == str(data_dir / "logs")
            assert data["note"] == ""

    _run(_app(), body)
