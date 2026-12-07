"""`python -m neolab.engine ...` 的入口（与 console script `neolab` 共用 `cli.main`）。

口径：命令行不是第二套引擎 —— 它只装配参数、选传输、轮询作业、落一份 JSON 与退出码，
生成逻辑照旧走 `EngineAPI` 门面 / `/engine/*` 契约路由（见 `docs/engine_api.md`）。
"""
import sys

from neolab.engine.cli import main

if __name__ == "__main__":
    sys.exit(main())
