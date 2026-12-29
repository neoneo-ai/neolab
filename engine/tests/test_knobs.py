"""旋钮目录的执法：一处看全不能是假的（Tier A，无 GPU）。

三条钉住：
  · **完整性**：`src/neolab/**` 里读的每个环境变量都在 `core/knobs.py` 目录里
    （新增旋钮不登记 = 红）—— 目录漏一项，「统一的地方」就开始说谎；
  · **快照口径**：每项带 env/param/default/meaning/where/scope + 当前值与是否设了；
    模式名（`NEOLAB_*_HOT_PATH`）按 fnmatch 覆盖，核心不必写家族名（R1）；
  · **漂移看得见**：环境里出现了目录没登记的项 → `unregistered_env` 列出，不静默忽略。
"""
import re
from pathlib import Path

from neolab.core.cli import build_parser
from neolab.core.knobs import CATALOG, Knob, snapshot

SRC = Path(__file__).resolve().parents[1] / "src" / "neolab"
ENV_LITERAL = re.compile(r'"((?:NEO|NEOLAB)_[A-Z0-9_]+)"|\'((?:NEO|NEOLAB)_[A-Z0-9_]+)\'')


def _catalog_names():
    return {entry.env for entry in CATALOG if entry.env}


def test_catalog_has_no_duplicates():
    names = [entry.env for entry in CATALOG if entry.env]
    assert len(names) == len(set(names))


def test_every_entry_documents_where_and_meaning():
    for entry in CATALOG:
        assert entry.meaning, entry
        assert entry.where, entry
        assert entry.scope in ("engine", "serve", "harness", "scripts", "credential"), entry


def test_engine_env_reads_are_all_catalogued():
    """R-knob：核心与零件读的环境变量必须在目录里（家族名不进核心，故模式名也算覆盖）。"""
    missing = set()
    for path in SRC.rglob("*.py"):
        for match in ENV_LITERAL.finditer(path.read_text(encoding="utf-8")):
            name = match.group(1) or match.group(2)
            if name in _catalog_names():
                continue
            if any(entry.env and "*" in entry.env and _matches(name, entry.env)
                   for entry in CATALOG):
                continue
            missing.add(name)
    assert not missing, f"env knobs read in src but missing from core/knobs.py: {sorted(missing)}"


def _matches(name, pattern):
    from fnmatch import fnmatchcase
    return fnmatchcase(name, pattern)


def test_snapshot_reports_defaults_and_current_values():
    snap = snapshot(env={"NEO_MODEL_ROOT": r"G:\models", "NEO_PERF_LOG": "0"})
    by_name = {row["env"]: row for row in snap["knobs"] if row["env"]}
    assert by_name["NEO_MODEL_ROOT"]["env_value"] == r"G:\models"
    assert by_name["NEO_MODEL_ROOT"]["set"] is True
    assert by_name["NEO_MODEL_ROOT"]["default"].startswith("<repo root>/models")
    assert by_name["NEO_MODEL_ROOT"]["param"] == "--model-root"
    assert by_name["NEO_PERF_LOG"]["set"] is True
    unset = [row for row in snap["knobs"] if row["env"] and row["env"].startswith("NEO_TIMING")]
    assert unset and unset[0]["set"] is False and unset[0]["env_value"] is None


def test_snapshot_scope_filter_and_pattern_knobs():
    snap = snapshot(env={"NEOLAB_ZIMAGE_HOT_PATH": "0", "NEOLAB_MINIMAX_ATTN": "sage"}, scope="engine")
    assert all(row["scope"] == "engine" for row in snap["knobs"])
    hot = [row for row in snap["knobs"] if row["env"] == "NEOLAB_*_HOT_PATH"][0]
    assert hot["env_value"] == {"NEOLAB_ZIMAGE_HOT_PATH": "0"}
    assert snap["unregistered_env"] == []


def test_unregistered_env_is_listed_not_swallowed():
    snap = snapshot(env={"NEO_BRAND_NEW_KNOB": "1", "NEO_MODEL_ROOT": r"F:\models"})
    assert snap["unregistered_env"] == ["NEO_BRAND_NEW_KNOB"]


def test_serve_yield_knobs_are_params_not_env():
    """让卡旋钮只有参数面（无 env）—— 收进参数面之后不许再长回环境变量。"""
    params = {entry.param for entry in CATALOG if entry.scope == "serve"}
    assert params == {"--yield", "--yield-idle-s", "--yield-other-mib", "--yield-poll-s"}
    for entry in CATALOG:
        if entry.scope == "serve":
            assert entry.env == "", entry


# ---- 规范（2026-12-16 立，根 AGENTS.md「新旋钮默认走参数」）----
# 新旋钮默认开参数面，不再默认开环境变量；例外只有凭据类（`*_TOKEN`：不该明文进参数面）。
# 存量 env 不主动改 —— 碰到哪块逻辑就把那块转成参数，同时把这一枚从基线里删掉（棘轮只降不升）。
ENV_ONLY_BASELINE = frozenset({
    "NEO_ENGINE_CACHE", "NEO_CONTINUATION_ROOT", "NEO_ENGINE_LAB",
    "NEO_STUDIO_DATA", "NEO_COMFY_ROOT", "NEO_*_STREAM", "NEO_*_RESIDENT_BUDGET_MIB",
    "NEO_STREAM_PREFETCH", "NEO_STREAM_PREFETCH_LOOKAHEAD", "NEO_DEBUG_VRAM",
    "NEO_SPILL_WATCH", "NEO_TIMING_LOG", "NEO_PERF_LOG", "NEO_VRAM_TELEMETRY",
    "NEO_TELEMETRY_LOG", "PYTORCH_CUDA_ALLOC_CONF", "NEO_NO_ACQUIRE",
    "NEO_TE_TOKENIZER", "NEOLAB_*_HOT_PATH", "NEOLAB_*_ATTN", "NEO_GPU_MIN_FREE_MB",
    "NEO_RAM_MIN_FREE_MB", "NEO_GPU_WINDOW", "NEO_RUN_HEAVY", "NEO_TEST_THREADS",
})


def _is_credential(entry):
    return entry.env.endswith("_TOKEN")


def test_new_knobs_are_parameters_not_env():
    """规范执法：目录里的 env-only 项不得超出基线（新增一枚 env-only = 红）。

    凭据类（`*_TOKEN`）豁免 —— 那类本就不该明文进参数面。
    """
    env_only = {e.env for e in CATALOG
                if e.env and not e.param and not _is_credential(e)}
    added = env_only - ENV_ONLY_BASELINE
    assert not added, f"new env-only knobs (should have a parameter): {sorted(added)}"


def test_credential_knobs_may_stay_env_only():
    """豁免是**显式**的：`*_TOKEN` 允许只有 env 面（明文参数面会把它抄进 shell 历史与日志）。"""
    credentials = {e.env for e in CATALOG if _is_credential(e)}
    assert credentials == {"HF_TOKEN", "MODELSCOPE_TOKEN"}
    for entry in CATALOG:
        if _is_credential(entry):
            assert entry.scope == "credential", entry


def test_cli_help_is_ascii_english():
    """控制台输出一律英文 ASCII（Windows 代码页在管道下把中文变乱码）—— 帮助面逐条钉。"""
    parser = build_parser()
    assert all(ord(ch) < 128 for ch in (parser.description or "") + (parser.epilog or ""))
    _check_actions(parser)


def _check_actions(parser):
    for action in parser._actions:
        text = action.help or ""
        assert all(ord(ch) < 128 for ch in text), f"non-ASCII help: {action.dest}: {text!r}"
    for action in parser._actions:
        choices = getattr(action, "choices", None)
        if isinstance(choices, dict):
            for sub in choices.values():
                if hasattr(sub, "_actions"):
                    _check_actions(sub)


def test_knob_dataclass_defaults_are_empty_strings():
    entry = Knob(param="--x")
    assert entry.env == "" and entry.default == "" and entry.meaning == ""