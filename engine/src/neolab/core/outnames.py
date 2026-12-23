"""产物命名：时间戳 + 撞名递增（2026-12-23）。

同 seed 同几何 = 同名：调用方不掷种子（引擎缺省 seed=0）时，不同提示词的几发会
互相静默覆盖——实测 2026-12-23 五发视频落进同一个 mp4，只剩最后一发，中途出处
内嵌还撞过 WinError 5（文件被占着锁）。两层口径：
  · 时间戳（用户定案）：名字带 `YYYYMMDD-HHMMSS`（本地时间、秒精度）——同参数
    不同发也各占其名，覆盖这件事从口径上消失；
  · 撞名兜底：同一秒内两发仍撞名时扩展名前递增 `_2`、`_3` …——永不覆盖别人产物。
实际落盘路径进 metrics（显式，不静默）。latents sidecar 不加时间戳：perf 脚本按
稳定名 glob（reports/perf/*），加了就破那些口径。
"""
from datetime import datetime
from pathlib import Path


def artifact_stamp(now=None):
    """时间戳段：`YYYYMMDD-HHMMSS`（本地时间；Windows 文件名不收冒号）。"""
    return (now if now is not None else datetime.now()).strftime("%Y%m%d-%H%M%S")


def unique_artifact_path(path):
    """名字被占 → 扩展名前递增 `_2`、`_3` …（同秒撞名兜底）；没占原样交回。"""
    path = Path(path)
    if not path.exists():
        return path
    n = 2
    while True:
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
        if not candidate.exists():
            return candidate
        n += 1


def artifact_path(out_root, out_name, default_name):
    """产物落盘路径：显式 `out_name`（纯文件名，schema.check_out_name 执法）优先——
    缺扩展名时补默认名的扩展名；空 = 默认名。两形都过撞名递增（永不覆盖）。"""
    default = Path(default_name)
    name = str(out_name or "").strip()
    if name == "":
        return unique_artifact_path(Path(out_root) / default)
    given = Path(name)
    if given.suffix == "":
        given = given.with_suffix(default.suffix)
    return unique_artifact_path(Path(out_root) / given)