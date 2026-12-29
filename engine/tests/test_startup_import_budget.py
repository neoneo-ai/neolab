"""启动期 import 预算与根落点单测（桌面壳「窗口先出」那条口径的锚点）。

两条口径：
  · 引擎门面 `neolab.core.api` 的**导入期不许拖官方 `diffusers.modular_pipelines.minimax_h3.*`**：
    `-X importtime` 本机实测这条累计 3.77s（modular_pipeline 2.87s + modeling_utils / quantizers
    1.43s + transformers 0.63s），挂在模块顶部就让桌面壳的窗口与握手多等 3.7s。官方件只在
    `condition` / `prepare_streams` / `predict_streams` / `decode_video` 真要用的那一发才取
    （`families/minimaxh3.py` 的函数内惰性 import）。
  · 签名缓存根与产物根认环境变量：`NEO_ENGINE_CACHE` / `NEO_OUT_ROOT`；**不设时逐位保持现状**
    （`reports/engine_model_families.json` / `reports/engine`）—— 引擎独立跑与桌面端跑同一份代码。

为什么走子进程：`sys.modules` 是进程级共享的，同一次 pytest 里 `test_m3_parity.py` 必须真 import
官方件（那是 parity 判据）。在主进程断言「官方件不在 sys.modules」会被收集顺序坑；子进程才是
干净的「启动期那一眼」。
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
OFFICIAL = ("diffusers.modular_pipelines.minimax_h3.before_denoise",
            "diffusers.modular_pipelines.minimax_h3.modular_pipeline")
# 官方件在 minimaxh3 的模块级不许留名（留名 = 顶部 import 又回来了）
OFFICIAL_NAMES = ("patchify_video_latents", "MiniMaxH3PrepareLayoutStep",
                  "MiniMaxH3SetTimestepsStep", "audio_latent_num_frames")
DEFAULT_FAMILY_CACHE = "reports/engine_model_families.json"
DEFAULT_OUT_ROOT = "reports/engine"
# 导入预算：本机实测 1.7s（惰性 import 落地后），旧口径（官方件挂顶部）5.5s。
# 门槛取 8s —— 只拦「把重件 import 挂回模块顶部」这一种退化，不拿绝对值卡慢机器。
API_IMPORT_BUDGET_MS = 8000

PROBE = '''"""干净解释器里的那一眼：import 引擎门面时都什么进了 sys.modules、根落在哪。"""
import json, os, sys, time

sys.path.insert(0, os.environ["NEO_PROBE_SRC"])
t0 = time.perf_counter()
import neolab.core.api as api
api_import_ms = int((time.perf_counter() - t0) * 1000)

preloaded = {m: (m in sys.modules) for m in json.loads(os.environ["NEO_PROBE_OFFICIAL"])}
diffusers_preloaded = "diffusers" in sys.modules

from neolab.core import registry
from neolab.families import minimaxh3

module_level_official = [n for n in json.loads(os.environ["NEO_PROBE_NAMES"])
                         if hasattr(minimaxh3, n)]

t1 = time.perf_counter()
from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents  # noqa: F401
late_import_ms = int((time.perf_counter() - t1) * 1000)
after = {m: (m in sys.modules) for m in json.loads(os.environ["NEO_PROBE_OFFICIAL"])}

print(json.dumps({
    "api_import_ms": api_import_ms,
    "late_import_ms": late_import_ms,
    "preloaded": preloaded,
    "preloaded_after_late": after,
    "diffusers_preloaded": diffusers_preloaded,
    "module_level_official": module_level_official,
    "family_cache": str(registry.FAMILY_CACHE),
    "out_root": str(api.DEFAULT_OUT_ROOT),
    "model_root": str(registry.MODEL_ROOT),
}))
'''


def _probe(tmp_path: Path, **extra_env) -> dict:
    """在干净解释器里跑一遍启动期（cwd = tmp_path：相对落点当场可判）。"""
    script = tmp_path / "startup_probe.py"
    script.write_text(PROBE, encoding="utf-8")
    env = {k: v for k, v in os.environ.items()
           if k not in ("NEO_ENGINE_CACHE", "NEO_OUT_ROOT", "NEO_MODEL_ROOT")}
    env.update({
        "NEO_PROBE_SRC": str(SRC),
        "NEO_PROBE_OFFICIAL": json.dumps(list(OFFICIAL)),
        "NEO_PROBE_NAMES": json.dumps(list(OFFICIAL_NAMES)),
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    env.update({k: str(v) for k, v in extra_env.items()})
    res = subprocess.run([sys.executable, str(script)], cwd=str(tmp_path), env=env,
                         capture_output=True, text=True, timeout=300)
    if res.returncode != 0:
        pytest.fail(f"启动探针跑不起来（rc={res.returncode}）：{res.stderr[-1200:]}")
    return json.loads(res.stdout.strip().splitlines()[-1])


def test_api_import_leaves_official_modular_out(tmp_path):
    """引擎门面导入期：官方 modular 件与 diffusers 都不许进 sys.modules，模块级不留官方名。"""
    got = _probe(tmp_path)
    assert not any(got["preloaded"].values()), (
        f"官方 modular 件又被拖进导入期了：{got['preloaded']}（要惰性 import 到用它的函数里）")
    assert got["diffusers_preloaded"] is False, "diffusers 整体也不该在引擎门面导入期起来"
    assert got["module_level_official"] == [], (
        f"minimaxh3 模块级又挂着官方名：{got['module_level_official']}")
    assert all(got["preloaded_after_late"].values()), (
        f"函数内那一发惰性 import 没把官方件取到：{got['preloaded_after_late']}")
    assert got["api_import_ms"] < API_IMPORT_BUDGET_MS, (
        f"引擎门面导入 {got['api_import_ms']}ms 超预算 {API_IMPORT_BUDGET_MS}ms"
        f"（官方件晚取那一条实测 {got['late_import_ms']}ms）")


def _repo_root() -> Path:
    """测试侧的仓库根：从 src 上溯找含 `.git` 的祖先（与引擎派生同口径，不写死层数）。"""
    p = SRC.resolve()
    for cand in (p, *p.parents):
        if (cand / ".git").exists():
            return cand
    raise AssertionError(f"找不到仓库根（.git marker）：{SRC}")


def test_default_roots_unchanged_without_env(tmp_path):
    """不设环境变量 = 现状逐位一致：缓存落 CWD 那份相对路径、产物根照 reports/engine。"""
    got = _probe(tmp_path)
    assert Path(got["family_cache"]) == Path(DEFAULT_FAMILY_CACHE), got["family_cache"]
    assert (tmp_path / DEFAULT_FAMILY_CACHE).parent == tmp_path / "reports", "相对落点跟进程 CWD"
    assert Path(got["out_root"]) == Path(DEFAULT_OUT_ROOT), got["out_root"]


def test_model_root_default_is_derived_repo_models(tmp_path):
    """模型根缺省 = 派生 `<仓库根>/models`（marker 上溯，不特判盘符），且目录自动建。"""
    got = _probe(tmp_path)
    expected = _repo_root() / "models"
    assert Path(got["model_root"]) == expected, got["model_root"]
    assert expected.is_dir(), f"派生缺省应自动建目录：{expected}"


def test_roots_follow_env(tmp_path):
    """桌面端那条链：`NEO_ENGINE_CACHE` / `NEO_OUT_ROOT` 在 import 期定落点（换数据目录 = 跟着走）。"""
    cache = tmp_path / "cache" / "engine_model_families.json"
    out = tmp_path / "output"
    got = _probe(tmp_path, NEO_ENGINE_CACHE=cache, NEO_OUT_ROOT=out)
    assert got["family_cache"] == str(cache), got["family_cache"]
    assert got["out_root"] == str(out), got["out_root"]
