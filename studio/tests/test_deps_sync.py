"""依赖同步判据：constraints/gpu-deps.txt ↔ engine[gpu] ↔ studio[engine] 三处逐项一致。

守卫本体在仓库根 `scripts/check_deps_sync.py`（直接跑 = 退出码判据）；这里只把它挂进
Studio pytest —— 三份清单任何一处漂了这条就红，消息里带差异明细。
"""
import subprocess
import sys
from pathlib import Path

MONOREPO = Path(__file__).resolve().parents[2]
CHECKER = MONOREPO / "scripts" / "check_deps_sync.py"


def test_deps_sync_green():
    assert CHECKER.is_file(), f"缺同步守卫脚本：{CHECKER}"
    proc = subprocess.run([sys.executable, str(CHECKER)],
                          capture_output=True, text=True, cwd=MONOREPO, timeout=60)
    assert proc.returncode == 0, f"依赖清单漂移：\n{proc.stdout}\n{proc.stderr}"