"""启动期账本：桌面壳「窗口先出」那条链上，引擎侧到底付了多少 import 税。

跑法（同一台机器、同一份解释器、同一份模型根，只换引擎源码那一份；两条探针**分进程**跑，
同进程里 import 过一遍 `build` 就是缓存命中，量不出装配那一段）：

    python scripts\\harness\\startup_account.py --probe import --label 惰性后
    python scripts\\harness\\startup_account.py --probe build  --label 惰性后
    python scripts\\harness\\startup_account.py --probe import --label 惰性前 --src D:\\tmp\\before-wt\\src
    python scripts\\harness\\startup_account.py --probe build  --label 惰性前 --src D:\\tmp\\before-wt\\src

`--src` 走 `NEO_ENGINE_LAB` 落进 engine_link（`paths.engine_lab_root()` 读同一枚环境变量），
对照基线用 `git worktree add D:\\tmp\\before-wt --detach HEAD` 取改动前那一份源码。

量什么：
  · `import` 探针：`import neolab.engine.api` 那一眼的耗时 + 官方
    `diffusers.modular_pipelines.minimax_h3.*` 进没进 `sys.modules` + 模块级还挂着几个官方名
    + 函数内那一发晚取的真实价
  · `build` 探针：`engine_link.build()` 全程（引擎 import + EngineAPI 初始化，逐段落进
    `handle.stages`）+ 首份 `/engine/models` 扫盘 + 生效根明账

判据（常驻）在 `tests/test_startup_import_budget.py`；本件只出账，不判及格线。
数据根钉进 `D:\\tmp\\startup-account-data`，不碰开发机的真实数据根。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDIO_APP = ROOT.parent / "Neo-Studio" / "app"
OFFICIAL = ("diffusers.modular_pipelines.minimax_h3.before_denoise",
            "diffusers.modular_pipelines.minimax_h3.modular_pipeline")
NAMES = ("patchify_video_latents", "MiniMaxH3PrepareLayoutStep",
         "MiniMaxH3SetTimestepsStep", "audio_latent_num_frames")


def _module_level_official() -> list:
    """`minimaxh3` 模块级还挂着官方名吗（挂着 = 官方件又在 import 期被拖起来）。"""
    mod = sys.modules.get("neolab.engine.families.minimaxh3")
    return [] if mod is None else [n for n in NAMES if hasattr(mod, n)]


ap = argparse.ArgumentParser()
ap.add_argument("--src", default=str(ROOT / "src"), help="引擎 src 目录（要含 neolab/）")
ap.add_argument("--label", default="当前")
ap.add_argument("--data", default=r"D:\tmp\startup-account-data")
ap.add_argument("--models", default=r"F:\models")
ap.add_argument("--probe", choices=("import", "build"), default="import",
                help="import = 量 `import neolab.engine.api` 那一眼；build = 量 engine_link.build 全程"
                     "（两条必须分进程跑，同进程里 import 过一遍 build 就是缓存命中）")
a = ap.parse_args()

src = Path(a.src).resolve()
if not (src / "neolab").is_dir():
    sys.exit(f"引擎 src 不对：{src}")
os.environ["NEO_ENGINE_LAB"] = str(src.parent)
os.environ["NEO_STUDIO_DATA"] = a.data
os.environ["NEO_MODEL_ROOT"] = a.models
os.environ["NEO_OUT_ROOT"] = str(Path(a.data) / "output")
os.environ["NEO_ENGINE_CACHE"] = str(Path(a.data) / "cache" / "engine_model_families.json")
Path(a.data, "cache").mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(src))
sys.path.insert(0, str(STUDIO_APP))

print(f"label={a.label} probe={a.probe} src={src}")

if a.probe == "import":
    t0 = time.perf_counter()
    import neolab.engine.api as api_mod  # noqa: E402

    payload = {
        "label": a.label,
        "probe": "import",
        "api_import_ms": int((time.perf_counter() - t0) * 1000),
        "official_preloaded_at_api_import": {m: (m in sys.modules) for m in OFFICIAL},
        "diffusers_preloaded_at_api_import": "diffusers" in sys.modules,
        "minimaxh3_loaded_at_api_import": "neolab.engine.families.minimaxh3" in sys.modules,
    }
    from neolab.engine.families import minimaxh3  # noqa: E402

    payload["module_level_official_names"] = [n for n in NAMES if hasattr(minimaxh3, n)]
    t1 = time.perf_counter()
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents  # noqa: E402,F401

    payload["late_official_import_ms"] = int((time.perf_counter() - t1) * 1000)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
else:
    from neostudio import engine_link, paths  # noqa: E402

    roots = paths.apply_engine_env()
    t2 = time.perf_counter()
    handle = engine_link.build(device="cuda")
    t3 = time.perf_counter()
    rows = handle.api.models() if handle.ready else []
    print(json.dumps({
        "label": a.label,
        "probe": "build",
        "engine_link_build_ms": int((t3 - t2) * 1000),
        "engine_state": handle.state,
        "engine_unavailable_reason": handle.unavailable,
        "engine_stages_ms": {s["phase"]: s["ms"] for s in handle.stages},
        "api_models_ms": int((time.perf_counter() - t3) * 1000),
        "engine_model_count": len(rows),
        "official_preloaded_after_build": {m: (m in sys.modules) for m in OFFICIAL},
        "module_level_official_names": _module_level_official(),
        "engine_roots": roots,
    }, ensure_ascii=False, indent=2))
