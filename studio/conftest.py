"""测试根配置：把 app/ 加进 sys.path（neostudio 包不装进 site-packages 也能测）。

另设一条**根状态隔离**夹具：`paths._RESOLVED` 是模块级缓存，`service.build_app()` 里的
`apply_engine_env()` 又会把生效根真的写进环境变量 —— 两者都会跨文件泄漏，同一进程里后来的
`app/tests/test_paths_roots.py` 只删自己 patch 的那几枚，就会读到上一发留的根
（`pytest -q` 的 testpaths 顺序固定，所以这条是稳定红的）。每条测试前后各做一遍快照还原。

还钉一条**临时根**：见 `_pin_tmp_root()` 的理由（探针体量大的测试挤爆系统盘 = 环境红，不是代码红）。
"""
import os
import sys
import tempfile
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

_ROOT_ENV_KEYS = ("NEO_STUDIO_DATA", "NEO_MODEL_ROOT", "NEO_ENGINE_LAB", "NEO_ENGINE_CACHE",
                  "NEO_OUT_ROOT", "NEO_INPUT_ROOT")


def _pin_tmp_root() -> None:
    """把 `tmp_path` / `tmp_path_factory` 的父目录钉到工程盘（pytest 认 `PYTEST_DEBUG_TEMPROOT`）。

    为什么钉：探针体量大的那批（`test_model_families.py` 每条写 60 MB 真文件过体量下限）全落在
    系统 temp；本机 C: 只剩 10 GB 时整轮跑出 `OSError: [Errno 28] No space left on device` ——
    红的是环境，代码一行没动，下一轮又全绿。这种红最费人。

    边界：盘符不写死（钉到工程所在盘的 `\\tmp\\pytest-tmp`）；跑的人显式给了 `--basetemp` 或已设
    `PYTEST_DEBUG_TEMPROOT` 就不抢；工程盘与系统 temp 同盘（CI 常见）时不钉——钉了就把临时文件
    写进仓库盘里没准备的位置，且没有收益；非 Windows 上 `.drive` 两边都是空串，同上一条不钉。
    父目录必须自己建好：pytest 建 `pytest-of-<user>` 用的是 `mkdir(parents=False)`，父目录不在就是
    整轮 `FileNotFoundError` 铺满屏幕（第一版就踩了）；建不动（只读盘、网络盘）同样不钉。
    """
    if any(arg.startswith("--basetemp") for arg in sys.argv[1:]):
        return
    if os.environ.get("PYTEST_DEBUG_TEMPROOT"):
        return
    project = Path(__file__).resolve().parent
    sys_temp = Path(os.environ.get("TEMP") or os.environ.get("TMP") or tempfile.gettempdir()).resolve()
    scratch = Path(os.environ.get("NEO_PYTEST_TMP") or (project.drive + os.sep + "tmp" + os.sep + "pytest-tmp"))
    if not scratch.drive or scratch.drive == sys_temp.drive:
        return
    try:
        scratch.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    os.environ["PYTEST_DEBUG_TEMPROOT"] = str(scratch)


_pin_tmp_root()


@pytest.fixture(autouse=True)
def _fresh_path_state():
    """每条测试：开始前把生效根的环境变量清干净（测试要自己 setenv 才吃得到），结束后还原快照。

    只清不钉：钉住某一枚就会顶掉「设置里填的要生效」那一类判据（环境变量在生效链里排第一）。
    """
    from neostudio import paths

    saved = {key: os.environ.get(key) for key in _ROOT_ENV_KEYS}
    for key in _ROOT_ENV_KEYS:
        os.environ.pop(key, None)
    paths.reset_path_cache()
    yield
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    paths.reset_path_cache()
