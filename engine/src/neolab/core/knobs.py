"""Engine knob catalogue: environment variables and CLI parameters in one place.

Knobs used to be scattered across a dozen modules that each called `os.environ.get`
(root paths, diagnostics, test gates, service elasticity), so finding one number meant
grepping the whole tree. This module does **not** change the read sites; it is the
catalogue and the snapshot: which knobs exist, what their defaults are, and what the
current value is. `neolab knobs` prints the snapshot, so "look at everything" is one
command instead of a code search.

Family- and part-owned knobs are catalogued under **pattern names**
(`NEOLAB_*_HOT_PATH` and friends): the core must not name families (R1), yet the
catalogue has to show them — cataloguing only the core half would make the
"one place" a lie.

Convention (2026-12-16, root `AGENTS.md`): **new knobs get a parameter, not an
environment variable.** Env vars are scattered across modules, invisible to callers
and uncarryable across processes; a parameter has at least one place that can read
it all (this catalogue plus `neolab knobs`). The only exception is **credentials**
(`*_TOKEN` and friends, which should not sit in a plaintext parameter surface).
Existing env vars are not converted on their own — convert the block you are already
touching, then drop that name from the env-only baseline in `tests/test_knobs.py`.

Enforcement: `tests/test_knobs.py` scans `src/neolab/**` for env literals; anything
missing from the catalogue turns the test red (ratchet), and a new env-only knob
turns the convention test red.
"""
import os
from dataclasses import dataclass
from fnmatch import fnmatchcase


@dataclass(frozen=True)
class Knob:
    env: str = ""            # env var name (may be a pattern; empty = parameter only)
    param: str = ""          # CLI parameter name (empty = no parameter surface)
    default: str = ""        # default value, human readable (empty = unset)
    meaning: str = ""        # what it does
    where: str = ""          # read site (module:symbol)
    scope: str = "engine"    # engine | serve | harness | scripts | credential


CATALOG = (
    # ---- root paths (read once at import; changing them needs a restart) ----
    Knob("NEO_MODEL_ROOT", param="--model-root",
         default="<repo root>/models (derived from the repo-root marker, auto-created)",
         meaning="model root (scan and resolve root; priority: --model-root > env > derived default)",
         where="core/registry.py:resolve_model_root"),
    Knob("NEO_ENGINE_CACHE", default="reports/engine_model_families.json",
         meaning="family signature cache location", where="core/registry.py:FAMILY_CACHE"),
    Knob("NEO_OUT_ROOT", param="--out", default="reports/engine",
         meaning="output root (an explicit --out overrides it)",
         where="core/api.py:DEFAULT_OUT_ROOT"),
    Knob("NEO_CONTINUATION_ROOT", meaning="continuation clip library root",
         where="core/continuation.py"),
    Knob("NEO_ENGINE_LAB", meaning="engine subtree root (contains src/neolab)",
         where="scripts/harness", scope="scripts"),
    Knob("NEO_STUDIO_DATA", meaning="Studio data root (passed through by scripts)",
         where="scripts/harness", scope="scripts"),
    Knob("NEO_COMFY_ROOT", meaning="ComfyUI root (provider benchmark script)",
         where="scripts/perf/provider_ab.py", scope="scripts"),

    # ---- VRAM and residency (decision side; not request fields) ----
    Knob("NEO_VRAM_SIM_MIB", param="--sim-vram-mib", default="unset",
         meaning="simulate total VRAM in MiB (small-card comparison; the explicit param beats env)",
         where="core/session.py"),
    Knob("NEO_*_STREAM", default="unset",
         meaning="stream tier for that role (role names come from the family declaration)",
         where="core/session.py"),
    Knob("NEO_*_RESIDENT_BUDGET_MIB", default="unset", meaning="residency budget in MiB for that role",
         where="core/session.py"),
    Knob("NEO_STREAM_PREFETCH", default="0", meaning="stream prefetch (1 = on)",
         where="quant/streaming.py"),
    Knob("NEO_STREAM_PREFETCH_LOOKAHEAD", default="unset", meaning="prefetch lookahead window",
         where="parts"),
    Knob("NEO_DEBUG_VRAM", default="0", meaning="VRAM debug lines", where="parts"),
    Knob("NEO_SPILL_WATCH", default="0", meaning="spill watch", where="core/spill_watch.py"),

    # ---- ledgers and diagnostics (no restart needed; read per call) ----
    Knob("NEO_TIMING_LOG", default="unset", meaning="timing ledger location",
         where="core/timing_log.py"),
    Knob("NEO_PERF_LOG", default="1", meaning="live stderr timing log (0 = off)",
         where="core/perflog.py"),
    Knob("NEO_VRAM_TELEMETRY", default="0", meaning="per-window VRAM telemetry (1 = on)",
         where="core/vram_telemetry.py"),
    Knob("NEO_TELEMETRY_LOG", default="unset", meaning="telemetry ledger location",
         where="core/vram_telemetry.py"),
    Knob("PYTORCH_CUDA_ALLOC_CONF", default="expandable_segments:True",
         meaning="torch allocator config (setdefault at import)", where="core/__init__.py"),

    # ---- fetching ----
    Knob("NEO_HF_ENDPOINT", param="--hf-endpoint", default="huggingface.co",
         meaning="HF endpoint / mirror (an explicit --hf-endpoint overrides it)",
         where="core/acquire.py"),
    Knob("NEO_NO_ACQUIRE", default="0", meaning="no fetching: report missing assets without downloading",
         where="core/acquire.py"),
    Knob("HF_TOKEN", param="--token", default="unset",
         meaning="fetch token (never echoed into output)",
         where="core/acquire.py", scope="credential"),
    Knob("MODELSCOPE_TOKEN", param="--token", default="unset",
         meaning="fetch token (never echoed into output)",
         where="core/acquire.py", scope="credential"),

    # ---- family / part owned (pattern names, so the core names no family) ----
    Knob("NEOLAB_*_HOT_PATH", default="1", meaning="family hot-path switch (0 = off)",
         where="families/parts"),
    Knob("NEOLAB_*_ATTN", default="unset", meaning="forced family attention tier", where="families"),
    Knob("NEO_TE", param="--te", default="unset",
         meaning="text encoder override (part-level fallback for standalone tooling; "
                 "the request-level surface is --te / models.te, resolved via the registry)",
         where="parts"),
    Knob("NEO_TE_TOKENIZER", default="unset",
         meaning="tokenizer directory override (condition-tower tokenizer dir shared by the "
                 "families that need one; machine provisioning setting, no CLI surface: "
                 "not a request field)",
         where="parts"),

    # ---- service elasticity (`neolab serve`; parameters only, no env) ----
    Knob(param="--yield", default="on",
         meaning="card yielding while idle or when another program needs the card "
                 "(on = yield; off = keep the weights resident)",
         where="core/server.py", scope="serve"),
    Knob(param="--yield-idle-s", default="60",
         meaning="yield after this many idle seconds (0 = yield only under pressure)",
         where="core/server.py", scope="serve"),
    Knob(param="--yield-other-mib", default="512",
         meaning="yield once another program has taken this many MiB on the card",
         where="core/server.py", scope="serve"),
    Knob(param="--yield-poll-s", default="1.0", meaning="card-yield watch poll interval in seconds",
         where="core/server.py", scope="serve"),

    # ---- test and window gates (harness side) ----
    Knob("NEO_GPU_MIN_FREE_MB", default="12000",
         meaning="GPU test gate threshold (below it the test is skipped)",
         where="tests/conftest.py", scope="harness"),
    Knob("NEO_RAM_MIN_FREE_MB", default="20000", meaning="RAM test gate threshold",
         where="tests/conftest.py", scope="harness"),
    Knob("NEO_GPU_WINDOW", default="0", meaning="force the GPU window open (1 = open, 0 = closed)",
         where="tests/conftest.py", scope="harness"),
    Knob("NEO_RUN_HEAVY", default="0", meaning="force the heavy lane to run",
         where="tests/conftest.py", scope="harness"),
    Knob("NEO_TEST_THREADS", default="cores//4", meaning="test thread cap",
         where="tests/conftest.py", scope="harness"),
)

_ENV_PREFIXES = ("NEO_", "NEOLAB_")


def _is_pattern(name):
    return "*" in name


def _env_value(entry, env):
    """Current env value for this knob: single name = value or None; pattern = {name: value}."""
    if not entry.env:
        return None
    if _is_pattern(entry.env):
        return {name: env[name] for name in env if fnmatchcase(name, entry.env)} or None
    return env.get(entry.env)


def _env_matches(entry, env):
    """Env names this catalogue entry covers (pattern entries = the matching ones)."""
    if not entry.env:
        return frozenset()
    if _is_pattern(entry.env):
        return frozenset(n for n in env if fnmatchcase(n, entry.env))
    return frozenset([entry.env])


def _registered(name, known):
    return any(name in group for group in known)


def snapshot(env=None, scope=None):
    """Knob snapshot: the full catalogue, each entry's current env value, and anything
    set in the environment that the catalogue does not know about (drift stays visible).

    `scope` returns only that group (`engine` / `serve` / `harness` / `scripts` /
    `credential`); omit it for the full table. A non-empty `unregistered_env` means a
    knob is missing from the catalogue and should be registered (never silently ignored).
    """
    env = os.environ if env is None else env
    rows = []
    for entry in CATALOG:
        if scope and entry.scope != scope:
            continue
        value = _env_value(entry, env)
        rows.append({"env": entry.env or None, "param": entry.param or None,
                     "scope": entry.scope, "default": entry.default,
                     "meaning": entry.meaning, "where": entry.where,
                     "env_value": value, "set": value is not None})
    known = {_env_matches(e, env) for e in CATALOG}
    unregistered = sorted(name for name in env
                          if name.startswith(_ENV_PREFIXES) and not _registered(name, known))
    return {"knobs": rows, "unregistered_env": unregistered}