"""comfyui_vdn_h3 vendor 子集的惰性挂载（R1.1 / 决策 D1）。

纪律：**模块导入期不碰 sys.path**——引擎门面导入预算（test_startup_import_budget）不许
vendor 树在 import 期起来；首次真用 VDN（attach/校验/单测）时才挂。挂载后
`import vdn_h3.branch` / `import vdn_h3.window` 可用（包名在 neolab 环境唯一：
ComfyUI 检出与本树不同进程，无碰撞面；append 不插队，零遮蔽）。

vendor 树：engine/vendor/comfyui_vdn_h3/（Apache-2.0；逐字节对账见其 VENDOR.md）。
"""
import sys
from pathlib import Path

# engine/src/neolab/parts/h3/vdn_vendor.py -> parents[4] = engine/
_VENDOR_ROOT = Path(__file__).resolve().parents[4] / "vendor" / "comfyui_vdn_h3"


def vendor_root() -> Path:
    """vendor 树根（不存在 = 装配错误，显式报——不静默当"没装 vendor"）。"""
    if not (_VENDOR_ROOT / "vdn_h3" / "branch.py").is_file():
        raise FileNotFoundError(
            f"vendor 子集缺件：{_VENDOR_ROOT / 'vdn_h3' / 'branch.py'} 不存在"
            f"（engine/vendor/comfyui_vdn_h3 应随仓 checkout）")
    return _VENDOR_ROOT


def ensure_vendor_on_path() -> Path:
    """把 vendor 树根挂上 sys.path（幂等；append 不遮蔽既有名）。返回树根。"""
    root = vendor_root()
    s = str(root)
    if s not in sys.path:
        sys.path.append(s)
    return root


def import_vdn_modules():
    """挂载并取回 (branch, window) 两个 vendor 模块（调用期才 import）。"""
    ensure_vendor_on_path()
    import vdn_h3.branch as branch
    import vdn_h3.window as window
    return branch, window
