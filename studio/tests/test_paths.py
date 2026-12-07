"""路径配置化与握手文件：环境变量覆盖、配置合并落盘、generation 递增。"""
import json
from pathlib import Path

from neostudio import handoff, paths


def test_env_overrides_paths(tmp_path, monkeypatch):
    """环境变量覆盖：数据根一条旋钮，输出 / 握手都从数据根派生（commit 2e44f3c 口径）。"""
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NEO_MODEL_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("NEO_ENGINE_LAB", str(tmp_path / "lab"))
    paths.reset_path_cache()
    assert paths.data_dir() == tmp_path / "data"
    assert paths.model_root() == tmp_path / "models"
    assert paths.out_root() == tmp_path / "data" / "output"
    assert paths.input_root() == tmp_path / "data" / "input"
    assert paths.engine_lab_root() == tmp_path / "lab"
    assert paths.handoff_path() == tmp_path / "data" / "run" / "desktop_handoff.json"


def test_business_data_roots_under_data_dir(tmp_path, monkeypatch):
    """迁移用的五个业务根全部落在数据根里，ensure_dirs 一次建齐。"""
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path / "data"))
    paths.reset_path_cache()
    paths.ensure_dirs()
    for getter in (paths.gallery_dir, paths.prompts_dir, paths.skills_dir,
                   paths.recipes_dir, paths.recipes_custom_dir, paths.recipes_presets_dir,
                   paths.canvas_dir):
        root = getter()
        assert root.is_dir()
        assert tmp_path / "data" in root.parents
    # 数据根隔离：迁移只搬代码口径，源端资产不出现在新端。
    assert paths.recipes_custom_dir() != paths.recipes_presets_dir()


def test_defaults_match_engine_status_quo(tmp_path, monkeypatch):
    """不设环境变量时与引擎现状逐位一致（engine_gaps.md 第 4 项判据）。"""
    for key in ("NEO_STUDIO_DATA", "NEO_MODEL_ROOT", "NEO_ENGINE_LAB"):
        monkeypatch.delenv(key, raising=False)
    # 安装目录、锚点、数据根全钉进 tmp：这条判据测的是「默认值解析」，不许读真机状态——
    # 真机设置恰好钉着与默认同值的 engine_repo 时断言靠巧合相等，默认值一换（或 CI 新克隆）就假红。
    monkeypatch.setenv("NEO_STUDIO_INSTALL_DIR", str(tmp_path / "install"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path / "data"))
    paths.reset_path_cache()
    assert paths.model_root() == paths.DEFAULT_MODEL_ROOT
    assert paths.engine_lab_root() == paths.DEFAULT_ENGINE_LAB
    assert paths.DEFAULT_PORT == 8765


def test_config_merge_does_not_clobber(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    paths.save_config({"port": 8765, "theme": "dark"})
    paths.save_config({"theme": "light"})
    cfg = paths.load_config()
    assert cfg == {"port": 8765, "theme": "light"}


def test_config_none_values_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    paths.save_config({"port": 8765})
    paths.save_config({"port": None})
    assert paths.load_config()["port"] == 8765


def test_handoff_schema_and_generation(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    token = handoff.new_token()
    first = handoff.write_handoff(port=8766, requested_port=8765, token=token, app_pid=111)
    assert first["schema_version"] == 1
    assert first["kind"] == "tauri"
    assert first["port"] == 8766 and first["requested_port"] == 8765
    assert first["generation"] == 1
    assert first["token"] == token
    assert len(first["token_sha256"]) == 64
    second = handoff.write_handoff(port=8765, requested_port=8765, token=token, app_pid=111)
    assert second["generation"] == 2, "每轮启动 generation 递增，壳认新不认旧"
    on_disk = json.loads(paths.handoff_path().read_text(encoding="utf-8"))
    assert on_disk["generation"] == 2
    assert handoff.read_handoff()["port"] == 8765


def test_handoff_missing_reads_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    assert handoff.read_handoff() == {}


def test_token_is_64_hex():
    token = handoff.new_token()
    assert len(token) == 64
    assert all(c in "0123456789abcdef" for c in token)



def test_scratch_root_is_pinned_off_the_system_temp_drive(tmp_path, tmp_path_factory):
    """探针体量大的测试不许挤系统盘：临时根钉在工程盘，且不落进仓库里。

    钉法在根 conftest 的 `_pin_tmp_root()`。本机 C: 只剩 10 GB 时，`test_model_families.py` 那批
    60 MB 探针把系统 temp 挤爆，整轮跑出 `OSError: [Errno 28] No space left on device` ——
    代码一行没动、下一轮又全绿的红最费人，所以钉住并留下这条判据。
    工程盘与系统 temp 同盘时（CI 常见）conftest 不钉，此时两条盘符一致，同样通过。
    """
    base = Path(tmp_path_factory.getbasetemp())
    project = Path(__file__).resolve().parent.parent
    assert base.drive == project.drive, \
        f"临时根 {base} 不在工程盘 {project.drive}：60 MB 级探针会挤爆系统盘"
    assert base != project and project not in base.parents, "临时根不许落进仓库里（pytest 每次整目录清）"

