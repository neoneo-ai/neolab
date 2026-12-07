"""测试夹具：安装目录与迁移锚点都钉到 tmp —— 跑测不碰仓库、不碰真实 %APPDATA%。

数据根（`NEO_STUDIO_DATA`）**不在这里钉**：根 conftest 的夹具负责「每条测试前清干净、测试后还原」，
这里钉了会让「设置里的 data_dir 要生效」那一类判据被环境变量顶掉。
"""
import pytest

from neostudio import paths


@pytest.fixture(autouse=True)
def pinned_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_INSTALL_DIR", str(tmp_path / "install"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))   # 锚点也进 tmp：指针/旧数据不外泄
    paths.reset_path_cache()
    yield tmp_path / "install"
    paths.reset_path_cache()
