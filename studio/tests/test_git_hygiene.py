"""凭证文件不许进仓库 —— `.gitignore` 那一条的守卫判据。

为什么钉在这里：数据根可被 `NEO_STUDIO_DATA` / 锚点指针钉到**任意位置**（`paths._resolve_data_dir`），
包括仓库里任何一层。钉进仓库时，`configs/model_hub.json`（HF / ModelScope Token）与
`configs/llm_config.json`（api_key）就是躺在仓库里的未跟踪文件 —— 一次 `git add -A` 的事。
`.gitignore` 里「目录名 + 文件名」两头兜住是这道防线，判据把防线钉住：规则被人删掉/改窄 = 判据红。

盘上那一份是明文（随数据根目录权限走），这一条管的是**连文件都不许进仓库**。
git 不可用（无二进制 / 不在 git 目录里）时整条跳过：钉的是本仓库的规则，不是 git 的功能。
"""
import shutil
import subprocess
from pathlib import Path

import pytest
from neostudio import model_hub, paths

REPO = Path(__file__).resolve().parents[1]
# 会被写进数据根 `configs/` 的凭证文件（名字与 model_hub.CONFIG_NAME / llm.CONFIG_NAME 对齐）
CREDENTIAL_FILES = ("model_hub.json", "llm_config.json")
# 数据根被钉到仓库里各层时的代表形态：dev 默认（data/）、仓库根直放、便携目录、深层目录
CANDIDATE_PATHS = (
    "configs/model_hub.json",
    "configs/llm_config.json",
    "data/configs/model_hub.json",
    "data/configs/llm_config.json",
    "packaging/win/configs/model_hub.json",
    "run/data/configs/llm_config.json",
    ".env",
    ".env.local",
    "app/neostudio/llm.local.json",
)


def _git(*args):
    if shutil.which("git") is None:
        return None
    return subprocess.run(["git", *args], cwd=str(REPO), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def _ignored(paths_to_check):
    """`git check-ignore -v` 的答复：被挡的路径 → 规则出处（`source:行:模式`）。"""
    res = _git("check-ignore", "-v", "--", *paths_to_check)
    if res is None:
        return None
    table = {}
    for line in res.stdout.splitlines():
        rule, _, path = line.partition("\t")
        table[path.replace("\\", "/")] = rule
    return table


def test_credential_paths_are_ignored_wherever_the_data_root_is_pinned():
    res = _git("rev-parse", "--git-dir")
    if res is None or res.returncode != 0:
        pytest.skip("本机没有 git 二进制 / 不在 git 仓库里")
    table = _ignored(list(CANDIDATE_PATHS))
    leaked = sorted(p for p in CANDIDATE_PATHS if p not in (table or {}))
    assert not leaked, (
        "这些路径会把 Token / api_key 明文带进仓库，`git check-ignore` 说它们没被挡："
        f"{leaked}（补 `.gitignore` 的 configs/ 与显式点名那几条）")


def test_tracked_files_never_include_credential_files():
    res = _git("rev-parse", "--git-dir")
    if res is None or res.returncode != 0:
        pytest.skip("本机没有 git 二进制 / 不在 git 仓库里")
    listing = _git("ls-files", "-z")
    names = [n.replace("\\", "/") for n in (listing.stdout or "").split("\0") if n]
    bad = [n for n in names
           if Path(n).name in CREDENTIAL_FILES
           or "configs/" in n
           or Path(n).name == ".env"
           or Path(n).name.startswith(".env.")]
    assert not bad, f"仓库里跟踪着凭证文件：{bad[:5]}"


def test_runtime_settings_file_is_not_committable(monkeypatch):
    """本机实际解析出来的那份设置文件：在仓库里就必须被挡，在仓库外本来就不进 git。"""
    res = _git("rev-parse", "--git-dir")
    if res is None or res.returncode != 0:
        pytest.skip("本机没有 git 二进制 / 不在 git 仓库里")
    monkeypatch.delenv("NEO_STUDIO_DATA", raising=False)
    paths.reset_path_cache()
    try:
        target = model_hub.settings_path().resolve()
    finally:
        paths.reset_path_cache()
    try:
        rel = str(target.relative_to(REPO)).replace("\\", "/")
    except ValueError:
        return   # 数据根在仓库外（%APPDATA% 回落 / 用户迁到别的盘）：本来就不在仓库里
    table = _ignored([rel]) or {}
    assert rel in table, f"数据根被钉在仓库里（{rel}）而这份文件不被 `.gitignore` 挡"