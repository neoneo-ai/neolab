"""模型根缺省口径（可移植模型根，2026-12-29 立）：`resolve_model_root` 的单元判据 + 子进程探针。

口径（`core/registry.py`）：
  · 覆盖链 = 显式 `--model-root`（`set_model_root`）> env `NEO_MODEL_ROOT` > 派生缺省；
  · env 非空 = 用户显式指向：原样用、**不 mkdir**（指到别的库，不替他建目录）；
  · 派生缺省 = `<仓库根>/models`（marker 上溯找含 `.git` 的祖先，不写死层数）+ 自动建；
  · marker 找不到 = 打包 / wheel 形态：回落进程 CWD（文档化缺省，不猜盘符）。
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from neolab.core import registry  # noqa: E402


def _repo_root() -> Path:
    """测试侧的仓库根：从 src 上溯找含 `.git` 的祖先（与引擎派生同口径，不写死层数）。"""
    p = SRC.resolve()
    for cand in (p, *p.parents):
        if (cand / ".git").exists():
            return cand
    raise AssertionError(f"找不到仓库根（.git marker）：{SRC}")


# ---------------- 单元判据：resolve_model_root ----------------

def test_env_wins_and_does_not_create_dir(tmp_path):
    """env 非空 = 显式指向：原样用，不 mkdir（用户指到别的库，不替他建目录）。"""
    target = tmp_path / "elsewhere"
    got = registry.resolve_model_root(env=str(target))
    assert got == target
    assert not target.exists(), "env 指定的根不该被代建"


def test_env_whitespace_counts_unset(tmp_path):
    """env 空白 = 没指：落派生缺省（不拿空串当路径）。"""
    got = registry.resolve_model_root(env="   ", base=tmp_path)
    assert got == tmp_path / "models"
    assert got.is_dir()


def test_base_derives_default_and_creates(tmp_path):
    """派生缺省 = `base/models` + 自动建（新机器开箱即用）。"""
    got = registry.resolve_model_root(env="", base=tmp_path)
    assert got == tmp_path / "models"
    assert got.is_dir(), "派生缺省应自动建目录"


def test_base_default_is_idempotent(tmp_path):
    """重复解析同一次落点（exist_ok，不炸不重影）。"""
    first = registry.resolve_model_root(env="", base=tmp_path)
    second = registry.resolve_model_root(env="", base=tmp_path)
    assert first == second


def test_marker_walk_finds_repo_root():
    """marker 上溯：从本文件上找含 `.git` 的祖先 = 仓库根（不写死层数）。"""
    root = registry._find_repo_root()
    assert root is not None, "引擎源码应在仓库里跑（找不到 marker = 打包形态）"
    assert (root / ".git").exists()
    assert Path(registry.__file__).resolve().is_relative_to(root)


def test_marker_not_found_returns_none(tmp_path):
    """打包 / wheel 形态：tmp 下无 `.git` 祖先 = None（调用侧落文档化缺省）。"""
    assert registry._find_repo_root(tmp_path) is None


def test_fallback_without_marker_uses_cwd(tmp_path, monkeypatch):
    """marker 找不到 = 回落进程 CWD（`<cwd>/models`，自动建）；不猜盘符。"""
    monkeypatch.setattr(registry, "_find_repo_root", lambda start=None: None)
    monkeypatch.chdir(tmp_path)
    got = registry.resolve_model_root(env="")
    assert got == tmp_path / "models"
    assert got.is_dir()


def test_set_model_root_overrides_and_marks_source(tmp_path):
    """显式 `--model-root` 落点：根与出处一起换（消费侧调用期读、即刻生效）。"""
    original_root = registry.MODEL_ROOT
    original_source = registry.MODEL_ROOT_SOURCE
    try:
        target = tmp_path / "explicit"
        registry.set_model_root(target)
        assert registry.MODEL_ROOT == target
        assert registry.MODEL_ROOT_SOURCE == "param"
        assert registry.model_root_source() == "param"
    finally:
        registry.MODEL_ROOT = original_root
        registry.MODEL_ROOT_SOURCE = original_source


# ---------------- 子进程探针：缺省根 = <仓库根>/models（strip NEO_MODEL_ROOT） ----------------
# 照 tests/test_startup_import_budget.py 的 PROBE 口径：独立进程、剥掉模型根 env、cwd 与仓库无关。

PROBE = (
    "import json, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from neolab.core import registry\n"
    "print(json.dumps({'model_root': str(registry.MODEL_ROOT),"
    " 'source': registry.MODEL_ROOT_SOURCE}))\n"
)


def test_probe_default_root_is_repo_models_and_created(tmp_path):
    """不设 env = 派生缺省 `<仓库根>/models`，目录自动建，出处报 default。"""
    env = {k: v for k, v in os.environ.items()
           if k not in ("NEO_ENGINE_CACHE", "NEO_MODEL_ROOT")}
    out = subprocess.run([sys.executable, "-c", PROBE, str(SRC)],
                         capture_output=True, text=True, env=env, cwd=str(tmp_path))
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout.strip().splitlines()[-1])
    expected = _repo_root() / "models"
    assert got["model_root"] == str(expected), got["model_root"]
    assert expected.is_dir(), f"派生缺省应自动建目录：{expected}"
    assert got["source"] == "default", got["source"]