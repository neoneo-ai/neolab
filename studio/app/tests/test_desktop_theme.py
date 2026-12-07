"""桌面壳的深浅落值（M11 改版：设置里存的是选择 auto/light/dark，窗口底色吃落好的真深浅）。

`_window_flags` 是建窗之前那一读：auto 交给系统（`_system_theme` 吃注册表），light/dark 照选，
认不出的一律落深色 —— 把 "auto" 原样交给壳，标题栏与边框色就落回默认色（闪白）。
"""
import desktop


def test_window_flags_auto_吃系统那一读(monkeypatch):
    monkeypatch.setattr(desktop, "_system_theme", lambda: "light")
    assert desktop._window_flags({"theme": "auto", "frameless": True}) == (True, "light")
    monkeypatch.setattr(desktop, "_system_theme", lambda: "dark")
    assert desktop._window_flags({"theme": "auto"}) == (True, "dark")


def test_window_flags_选死的深浅照选(monkeypatch):
    monkeypatch.setattr(desktop, "_system_theme", lambda: "light")
    assert desktop._window_flags({"theme": "dark"}) == (True, "dark")
    assert desktop._window_flags({"theme": "light"}) == (True, "light")


def test_window_flags_缺键与脏值落深色(monkeypatch):
    monkeypatch.setattr(desktop, "_system_theme", lambda: "light")
    assert desktop._window_flags({}) == (True, "dark")
    assert desktop._window_flags({"theme": "neon"}) == (True, "dark"), "脏值不闪白"
    assert desktop._window_flags({"theme": "light", "frameless": False}) == (False, "light")


def test_system_theme_只出深浅两档():
    # 非 Windows / 注册表读不到都落深色：这里只钉「绝不外泄第三种值」
    assert desktop._system_theme() in ("dark", "light")


def test_tauri_args_带的是落好的深浅(monkeypatch):
    monkeypatch.setattr(desktop, "_system_theme", lambda: "light")
    args = desktop._tauri_args({"theme": "auto"})
    assert args[args.index("--theme") + 1] == "light"
    assert desktop._tauri_args({"theme": "dark"})[
        desktop._tauri_args({"theme": "dark"}).index("--theme") + 1] == "dark"
