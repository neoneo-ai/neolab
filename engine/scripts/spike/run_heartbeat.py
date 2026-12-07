"""心跳渲染入口（src 未 pip 安装，补 sys.path 后跑 render_h3.main）。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from neolab.parts.h3.sigmas import main  # noqa: E402

main()