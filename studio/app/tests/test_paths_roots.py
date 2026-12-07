"""根设置生效链单测：模型根 / 引擎仓库根 / 解释器都要「填了就用」，并说清是谁让它生效的。

口径：解析顺序 **环境变量 > 设置键 > 探测（随包 engine/ → 安装目录同级 neo-engine-lab）> 本机默认**；
`source` 一路带到设置页（从 0 起步的机器必须看得见「这一格是默认兜底」）。
"""
from pathlib import Path

from neostudio import engine_link, paths, settings


def _expect_setting_error(patch: dict, code: str) -> None:
    try:
        settings.update(patch)
    except settings.SettingError as exc:
        assert exc.code == code, f"{patch} 期望 {code}，实得 {exc.code}"
    else:
        raise AssertionError(f"非法值未被拒：{patch}")


# ---------- 模型根 ----------

def test_model_root_rejects_paths_that_cannot_be_used(tmp_path, monkeypatch):
    """模型根校验口径：绝对路径 + 建得出来写得动，两条都不满足就当场拒，不静默吞。

    - 相对路径 → `settings_path_not_absolute`（解析链拿它没法比根）；
    - 父级是文件 / 只读位置 / 不存在的盘 → `settings_path_unwritable`（paths.writable() 顺手
      mkdir，建不出就是真建不出）。
    能建的目录因此是「当场建出来并生效」——设置页不许把这一格写成静默回落。
    """
    monkeypatch.setattr(paths, "configs_dir", lambda: tmp_path / "cfg")
    _expect_setting_error({"model_root": "relative/models"}, "settings_path_not_absolute")
    blocker = tmp_path / "blocker.txt"
    blocker.write_text("not a directory", encoding="utf-8")
    _expect_setting_error({"model_root": str(blocker / "models")}, "settings_path_unwritable")
    created = tmp_path / "weights"
    settings.update({"model_root": str(created)})
    assert created.is_dir()
    assert paths.model_root() == created


def test_model_root_default_and_source(tmp_path, monkeypatch):
    monkeypatch.delenv("NEO_MODEL_ROOT", raising=False)
    assert paths.model_root() == paths.DEFAULT_MODEL_ROOT
    assert paths.model_root_source() == "default"


def test_model_root_config_takes_effect(tmp_path, monkeypatch):
    """设置里填的模型根要真的生效（旧写法只读环境变量，这一格一直是装饰）。"""
    monkeypatch.delenv("NEO_MODEL_ROOT", raising=False)
    root = tmp_path / "weights"
    settings.update({"model_root": str(root)})
    assert paths.model_root() == root, "填了就吃"
    assert paths.model_root_source() == "config"
    paths.reset_path_cache()
    assert paths.model_root() == root, "重解析后仍认这一格"
    settings.update({"model_root": ""})
    assert paths.model_root() == paths.DEFAULT_MODEL_ROOT, "留空 = 回到默认"
    assert paths.model_root_source() == "default"


def test_model_root_env_beats_config(tmp_path, monkeypatch):
    settings.update({"model_root": str(tmp_path / "weights")})
    monkeypatch.setenv("NEO_MODEL_ROOT", str(tmp_path / "env-weights"))
    assert paths.model_root() == tmp_path / "env-weights"
    assert paths.model_root_source() == "env"


# ---------- 引擎仓库根 ----------

def test_engine_lab_packaged_beats_sibling(tmp_path, monkeypatch):
    """随包形态（`<安装目录>/engine`）优先于安装目录同级兄弟（开发形态）。"""
    monkeypatch.delenv("NEO_ENGINE_LAB", raising=False)
    (tmp_path / "install" / "engine").mkdir(parents=True, exist_ok=True)
    (tmp_path / "neo-engine-lab").mkdir(parents=True, exist_ok=True)
    assert paths.engine_lab_root() == tmp_path / "install" / "engine"
    assert paths.engine_lab_source() == "packaged"


def test_engine_lab_sibling_probe(tmp_path, monkeypatch):
    """开发形态：安装目录同级有 neo-engine-lab 就认它，不再钉死 F: 盘那条默认。"""
    monkeypatch.delenv("NEO_ENGINE_LAB", raising=False)
    (tmp_path / "neo-engine-lab").mkdir(parents=True, exist_ok=True)
    assert paths.engine_lab_root() == tmp_path / "neo-engine-lab"
    assert paths.engine_lab_source() == "probe"


def test_engine_lab_config_and_env_beat_probe(tmp_path, monkeypatch):
    monkeypatch.delenv("NEO_ENGINE_LAB", raising=False)
    lab = tmp_path / "pinned-lab"
    (lab / "src" / "neolab").mkdir(parents=True, exist_ok=True)
    (tmp_path / "neo-engine-lab").mkdir(parents=True, exist_ok=True)
    settings.update({"engine_repo": str(lab)})
    assert paths.engine_lab_root() == lab
    assert paths.engine_lab_source() == "config"
    monkeypatch.setenv("NEO_ENGINE_LAB", str(tmp_path / "env-lab"))
    assert paths.engine_lab_root() == tmp_path / "env-lab"
    assert paths.engine_lab_source() == "env"


def test_engine_lab_default_when_nothing_found(tmp_path, monkeypatch):
    monkeypatch.delenv("NEO_ENGINE_LAB", raising=False)
    assert paths.engine_lab_root() == paths.DEFAULT_ENGINE_LAB
    assert paths.engine_lab_source() == "default"


def test_engine_src_root_follows_lab(tmp_path, monkeypatch):
    """engine_src_root = `<仓库根>/src`：engine_link 的 sys.path 与启动页都吃这一发。"""
    monkeypatch.delenv("NEO_ENGINE_LAB", raising=False)
    lab = tmp_path / "neo-engine-lab"
    (lab / "src" / "neolab").mkdir(parents=True, exist_ok=True)
    assert paths.engine_src_root() == lab / "src"
    assert engine_link._engine_src() == str(lab / "src")


# ---------- 缓存根与生效环境变量 ----------

def test_cache_dir_follows_data_dir(tmp_path, monkeypatch):
    moved = tmp_path / "moved-data"
    settings.update({"data_dir": str(moved)})
    assert paths.cache_dir() == moved / "cache"
    assert paths.family_cache_path() == moved / "cache" / paths.FAMILY_CACHE_NAME


def test_apply_engine_env_lands_effective_roots(tmp_path, monkeypatch):
    """引擎 registry 是 import 期读 env 的：生效根必须在装配之前落进环境变量。"""
    monkeypatch.delenv("NEO_MODEL_ROOT", raising=False)
    root = tmp_path / "weights"
    settings.update({"model_root": str(root)})
    paths.reset_path_cache()
    effective = paths.apply_engine_env()
    assert effective["model_root"] == str(root)
    assert effective["engine_cache"] == str(paths.family_cache_path())
    assert paths.family_cache_path().parent.is_dir(), "缓存目录先建好，引擎写签名缓存不会扑空"
    assert paths.model_root_source() == "config", "我们替用户写进环境变量，来源不许翻成「环境变量钉的」"
    monkeypatch.delenv("NEO_MODEL_ROOT", raising=False)


# ---------- 设置页校验与生效来源 ----------

def test_settings_rejects_unusable_roots(tmp_path, monkeypatch):
    monkeypatch.delenv("NEO_MODEL_ROOT", raising=False)
    _expect_setting_error({"model_root": "relative/weights"}, "settings_path_not_absolute")
    _expect_setting_error({"model_root": r"Q:\no-such-drive"}, "settings_path_unwritable")
    empty_lab = tmp_path / "empty-lab"
    empty_lab.mkdir()
    _expect_setting_error({"engine_repo": str(empty_lab)}, "settings_engine_repo_invalid")
    _expect_setting_error({"python": str(tmp_path / "not-python.exe")}, "settings_python_missing")
    cfg = paths.load_config()
    assert not cfg.get("model_root") and not cfg.get("engine_repo"), "被拒的写入不落盘"


def test_settings_accepts_real_roots(tmp_path, monkeypatch):
    monkeypatch.delenv("NEO_MODEL_ROOT", raising=False)
    lab = tmp_path / "lab"
    (lab / "src" / "neolab").mkdir(parents=True, exist_ok=True)
    py = tmp_path / "python.exe"
    py.write_bytes(b"\x00")
    out = settings.update({"model_root": str(tmp_path / "weights"),
                           "engine_repo": str(lab), "python": str(py)})
    assert out["engine_repo"] == str(lab) and out["python"] == str(py)
    cur = settings.current()
    assert cur["model_root"] == str(tmp_path / "weights")
    assert cur["engine_repo"] == str(lab) and cur["engine_repo_source"] == "config"
    assert cur["model_root_source"] == "config"
    assert cur["engine_src"] == str(lab / "src")
    assert cur["engine_src_ready"] is True


def test_settings_reports_restart_required(tmp_path, monkeypatch):
    """改完根只说「要重启」：与启动快照比对，不假装当场生效。"""
    monkeypatch.delenv("NEO_MODEL_ROOT", raising=False)
    boot = settings.boot_snapshot(paths.load_config())
    assert settings.current(boot)["restart_required"] == []
    settings.update({"model_root": str(tmp_path / "weights")})
    cur = settings.current(boot)
    assert cur["restart_required"] == ["model_root"], cur["restart_required"]
    assert "engine_repo" not in cur["restart_required"], "没改的不报"


def test_engine_link_failure_carries_remedy(tmp_path, monkeypatch):
    """装配失败交回的明细要有「下一步做什么」：启动页红项不能只有一句异常文本。"""
    monkeypatch.delenv("NEO_ENGINE_LAB", raising=False)
    monkeypatch.setenv("NEO_ENGINE_LAB", str(tmp_path / "nope-lab"))
    handle = engine_link.EngineHandle()
    engine_link._build_into(handle, "cuda")
    info = handle.unavailable
    assert info["code"] == "engine_repo_missing"
    assert "设置" in info["remedy"] and "重启" in info["remedy"]
    assert str(tmp_path / "nope-lab") in info["message"]


# ---------- 路由级：设置页吃的那一份 ----------

def _run(app, body):
    import asyncio

    from aiohttp import web

    async def _with_server(app, body):
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        try:
            import aiohttp

            async with aiohttp.ClientSession() as session:
                await body(session, f"http://127.0.0.1:{port}")
        finally:
            await runner.cleanup()

    asyncio.run(_with_server(app, body))


def test_settings_route_reports_sources_and_restart(tmp_path, monkeypatch):
    """`/studio/settings` 那份要带来源与「要重启」清单：前端只照这一份贴，不自己猜。"""
    monkeypatch.delenv("NEO_MODEL_ROOT", raising=False)
    monkeypatch.delenv("NEO_ENGINE_LAB", raising=False)
    from neostudio import service
    from neostudio.keys import BOOT_CFG_KEY

    app = service.build_app(engine_link.EngineHandle(api=None, unavailable=None),
                            token="a" * 64, dist=None)
    app[BOOT_CFG_KEY] = settings.boot_snapshot(paths.load_config())   # 与 launcher 同一发

    async def body(s, base):
        async with s.get(f"{base}/studio/settings") as r:
            assert r.status == 200
            data = await r.json()
            assert data["model_root_source"] == "default" and data["engine_repo_source"] == "default"
            assert data["restart_required"] == []
            assert data["engine_src"].endswith("src")
        async with s.post(f"{base}/studio/settings",
                          json={"model_root": str(tmp_path / "weights")}) as r:
            assert r.status == 200
            data = await r.json()
            assert data["settings"]["restart_required"] == ["model_root"], data["settings"]
            # 解析链当场认新格（paths 每次重解析）；引擎侧的根是 import 期定的，重启之前扫的仍是老根
            assert data["settings"]["model_root"] == str(tmp_path / "weights")
        async with s.post(f"{base}/studio/settings", json={"engine_repo": str(tmp_path)}) as r:
            assert r.status == 400
            assert (await r.json())["error"]["code"] == "settings_engine_repo_invalid"

    _run(app, body)