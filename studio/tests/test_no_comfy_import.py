import sys

from neostudio import launcher, service  # noqa: F401

FORBIDDEN = ("comfy", "comfy_extras", "folder_paths", "nodes", "server", "custom_nodes")


def test_no_comfy_runtime_import():
    """隔离硬约束：应用服务层不得 import ComfyUI 运行时（照引擎 tests/test_no_comfy_import.py 口径）。"""
    mods = {m.split(".")[0] for m in sys.modules}
    hit = sorted(m for m in mods if m in FORBIDDEN)
    assert not hit, f"应用服务层引入了 ComfyUI 运行时：{hit}"


def test_no_comfy_in_source():
    """源码层扫一遍：app/neostudio 下不出现 ComfyUI 运行时符号。"""
    from pathlib import Path

    root = Path(service.__file__).resolve().parent
    offenders = []
    for py in root.glob("*.py"):
        text = py.read_text(encoding="utf-8")
        for token in ("import comfy", "from comfy", "folder_paths", "custom_nodes", "import server"):
            if token in text:
                offenders.append(f"{py.name}: {token}")
    assert not offenders, f"源码出现 ComfyUI 依赖：{offenders}"
