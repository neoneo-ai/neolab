"""测试资源门禁（GPU window / RAM window）：余量不够的件在收集期就摘出去。

机器口径（`.clinerules/env.md` 的 GPU window）：本机常驻大模型时显存只剩 2GB 上下、物理内存
余量 5GB 上下。这时跑 `gpu` 件是撞显存 OOM，跑重量级 CPU 装载件是抢内存把整台机器压死
（实测：全量套件与常驻 LLM 同跑，机器卡死到只能重启）。所以门禁的口径不是"让测试快一点"，
是把吃资源的那批件摘出默认队列，并把**为什么摘**打成明账。

三条闸：
  · `gpu` 件：显存余量 < `NEO_GPU_MIN_FREE_MB`（默认 12000）一律 skip；
    `NEO_GPU_WINDOW=1` 强制开门（人为确认 window 可用时用），`=0` 强制关门。
  · `heavy` 件（真件权重装载/大前向级别，见 `pytest.ini` 的 marker 说明）：物理内存余量 <
    `NEO_RAM_MIN_FREE_MB`（默认 20000）一律 skip；`NEO_RUN_HEAVY=1` 强制跑。
  · torch 的 CPU 线程数在任何测试件 import torch 之前按核数压顶（默认 `max(4, cores//4)`，
    `NEO_TEST_THREADS` 可覆盖）——全核并发是这台机器卡死的直接来源之一，conftest 先于测试件
    被导入，环境变量设得上（`torch.set_num_threads` 兜住"torch 已被上游拉起"的路径）。

闸门吃的是**实测余量**：探测失败（无 nvidia-smi、非 Windows）按"未知"处理 = 对应件 skip
（宁缺不撞），明账里写清是探测失败还是余量不足。
"""
import os
import subprocess
import sys
from dataclasses import dataclass

import pytest

# —— 线程压顶必须在任何测试件 import torch 之前落好（conftest 的导入时机就是这一点）
_CAP = None


def _thread_cap():
    global _CAP
    if _CAP is not None:
        return _CAP
    raw = os.environ.get("NEO_TEST_THREADS", "").strip()
    if raw.isdigit():
        _CAP = max(1, int(raw))
        return _CAP
    _CAP = max(4, (os.cpu_count() or 8) // 4)
    return _CAP


for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, str(_thread_cap()))
if "torch" in sys.modules:  # 上游已经把 torch 拉起来了，环境变量那条路已经晚了
    try:
        sys.modules["torch"].set_num_threads(_thread_cap())
    except Exception:
        pass


@dataclass
class _Probe:
    vram_free_mb: object = None      # None = 探不到
    ram_free_mb: object = None
    vram_note: str = ""
    ram_note: str = ""


_PROBE = None


def _probe():
    global _PROBE
    if _PROBE is not None:
        return _PROBE          # 一次进程一次探测：跑测试中途的余量抖动不改判
    out = _Probe()
    try:
        res = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15)
        vals = [int(line.strip()) for line in res.stdout.splitlines() if line.strip().isdigit()]
        if res.returncode == 0 and vals:
            out.vram_free_mb = min(vals)   # 多卡取最空那张 —— 最紧的那张决定 window 开不开
            out.vram_note = f"nvidia-smi measured {min(vals)}MB free ({len(vals)} GPUs)"
        else:
            out.vram_note = f"vram probe: no valid output (rc={res.returncode})"
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        out.vram_note = f"vram probe failed: {type(exc).__name__}: {exc}"
    try:
        import ctypes

        class _MSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        stat = _MSEX()
        stat.dwLength = ctypes.sizeof(_MSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            out.ram_free_mb = int(stat.ullAvailPhys // 1024 ** 2)
            out.ram_note = (f"GlobalMemoryStatusEx measured {out.ram_free_mb}MB free / "
                            f"{int(stat.ullTotalPhys // 1024 ** 2)}MB total")
        else:
            out.ram_note = "GlobalMemoryStatusEx call failed"
    except (OSError, AttributeError, ImportError) as exc:
        out.ram_note = f"ram probe failed: {type(exc).__name__}: {exc}"
    _PROBE = out
    return out

def _env_int(name, default):
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw.isdigit() else default


def _flag(name):
    """三态开关：未设 = 看实测余量；1/true = 强制开门；0/false = 强制关门。"""
    raw = os.environ.get(name, "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return None


def gpu_window_open(probe=None):
    """GPU window：显存余量够不够跑 `gpu` 件（默认门槛 12000MB，多卡看最空那张）。"""
    forced = _flag("NEO_GPU_WINDOW")
    if forced is not None:
        return forced
    probe = probe or _probe()
    if probe.vram_free_mb is None:
        return False                      # 探不到就不跑显存件：撞 OOM 的代价是整台机器
    return probe.vram_free_mb >= _env_int("NEO_GPU_MIN_FREE_MB", 12000)


def ram_window_open(probe=None):
    """RAM window：物理内存余量够不够跑 `heavy` 件（默认门槛 20000MB）。"""
    if _flag("NEO_RUN_HEAVY") is True:
        return True
    probe = probe or _probe()
    if probe.ram_free_mb is None:
        return False
    return probe.ram_free_mb >= _env_int("NEO_RAM_MIN_FREE_MB", 20000)


def _rank(item):
    """轻件先跑、重件排队尾：中途停掉也先拿到轻件结论。"""
    marks = {m.name for m in item.iter_markers()}
    if "gpu" in marks:
        return 3
    if "heavy" in marks:
        return 2
    if "disk" in marks:
        return 1
    return 0


_GATE = {}


def _gate_lines():
    probe = _probe()
    gpu_go, gated_gpu = _GATE.get("gpu", (gpu_window_open(probe), 0))
    ram_go, gated_heavy = _GATE.get("heavy", (ram_window_open(probe), 0))
    return [
        "resource gate | vram %s -> GPU window %s (threshold %sMB, gated %s)"
        % (probe.vram_note, "GO" if gpu_go else "NO-GO",
           _env_int("NEO_GPU_MIN_FREE_MB", 12000), gated_gpu),
        "resource gate | ram %s -> RAM window %s (threshold %sMB, gated %s)"
        % (probe.ram_note, "GO" if ram_go else "NO-GO",
           _env_int("NEO_RAM_MIN_FREE_MB", 20000), gated_heavy),
        "resource gate | CPU threads capped at %s tests (OMP/MKL/OPENBLAS/NUMEXPR/VECLIB, "
        "override with NEO_TEST_THREADS)" % _thread_cap(),
    ]


def pytest_collection_modifyitems(session, config, items):
    """收集期的闸：`gpu` 看显存 window、`heavy` 看内存 window，摘掉的都留下明账理由。"""
    probe = _probe()
    gpu_go, ram_go = gpu_window_open(probe), ram_window_open(probe)
    gated_gpu = gated_heavy = 0
    for item in items:
        marks = {m.name for m in item.iter_markers()}
        if "gpu" in marks and not gpu_go:
            gated_gpu += 1
            item.add_marker(pytest.mark.skip(
                reason=f"GPU window NO-GO: {probe.vram_note}, threshold "
                       f"{_env_int('NEO_GPU_MIN_FREE_MB', 12000)}MB"
                       f" (NEO_GPU_WINDOW=1 to force open)"))
        if "heavy" in marks and not ram_go:
            gated_heavy += 1
            item.add_marker(pytest.mark.skip(
                reason=f"RAM window NO-GO: {probe.ram_note}, threshold "
                       f"{_env_int('NEO_RAM_MIN_FREE_MB', 20000)}MB"
                       f" (NEO_RUN_HEAVY=1 to force run)"))
    _GATE["gpu"] = (gpu_go, gated_gpu)
    _GATE["heavy"] = (ram_go, gated_heavy)
    items.sort(key=_rank)     # 稳定排序：同级保持文件内原顺序


def pytest_report_header(config):
    return _gate_lines()


def pytest_sessionfinish(session, exitstatus):
    # `-q` 会把 report header 压掉，收尾再打一遍：门禁明账不能只在 verbose 里看得见
    print("\n" + "\n".join(_gate_lines()))


