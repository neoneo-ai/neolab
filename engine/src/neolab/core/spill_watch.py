"""WDDM 溢页看门狗：采样期"步时尖峰 + 显存/宿主内存异常"的组合判据检测。

背景（2026-12-12 实测，reports/perf/ 当日引擎 vs ComfyUI 出片对照报告 §5，filler 证伪与
reserve-vram 代理方法论）：
Windows/WDDM 下外部显存压力不会优雅降档——驱动把驻卡页出到系统 RAM，下一步 GEMM
再摸这些页时走 PCIe 回搬 → 步时翻数倍。`torch.cuda.mem_get_info` 在此刻仍报"空闲
充足"（进程本地视图看不到被出的页），所以只盯显存余量防不住这条。

判据（须同时满足，避免单信号误报）：
  1. 当前步时 > step_time_k × 此前各步步时中位数（基线 = 已观测的全部前序步；
     中位数对首步预热等离群值稳健）；前 `warmup` 步只记账不判（首步 kernel 预热 /
     首 GEMM 通常慢）。
  2. 至少一条内存侧证据：
     · 驱动空闲显存 == 0（池已穷，页只能往外走）；
     · 进程工作集（WS）跳增 > ws_jump_mib（pinned 宿主缓冲是装载期一次性分配，
       采样中段 GiB 级突变基本只可能是溢页）；
     · 缺页计数跳增 > pf_jump。
触发即显式 raise `vram_spill`（仓库纪律：不静默降级），details 带全量内存账与步时账
供机器读诊断。

默认关：`NEO_SPILL_WATCH=1` 才接线（见 `spill_hook`），常规跑零行为变化；用于
"更紧 margin 24G DiT 驻留"这类高风险实验的 fail-fast 保护。读数端不引 psutil
（仓库口径：不为一个内存读数引依赖，studio/sysinfo.py 同政策），WS/缺页走 ctypes。
"""
import os
import statistics
import sys

import torch

from neolab.errors import EngineError

_SPILL_WATCH_ENV = "NEO_SPILL_WATCH"
_TRUE = ("1", "true", "yes", "on")


def spill_watch_enabled():
    """读开关（默认关）：`NEO_SPILL_WATCH` 为真值才接看门狗。"""
    return os.environ.get(_SPILL_WATCH_ENV, "").strip().lower() in _TRUE


def process_memory_counters():
    """尽力而为的进程内存账（Windows）：(working_set_bytes, page_fault_count)。

    非 Windows / API 失败 / 权限不足一律 (None, None)——看门狗退化为"驱动空闲 + 步时"
    两信号判据，绝不因读不到而崩。`vram_telemetry` 的窗口账也吃这份读数（WS 峰值与
    缺页差是溢页标定的宿主侧证据），故公开（R4：跨模块不 import 下划线私有名）。
    """
    if sys.platform != "win32":
        return None, None
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.windll.psapi
        # argtypes 必须显式给：不给时 64 位进程句柄按默认 int 转换直接 OverflowError，
        # 被下面的尽力而为 except 吞成 (None, None) —— WS/缺页两路证据静默全丢（本机实测）。
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,
                                               ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                                               wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(),
                                        ctypes.byref(pmc), pmc.cb)
        if not ok:
            return None, None
        return int(pmc.WorkingSetSize), int(pmc.PageFaultCount)
    except Exception:  # noqa: BLE001 - 尽力而为的进程内存账（Windows API/权限/DLL 任何一环失败都不挡看门狗），读不到落 (None, None)
        return None, None


def read_vram_state(device=None):
    """一次实时内存读数：{"free_mib", "ws", "pf"}（None = 读不到）。

    `free_mib` 取**原始** `torch.cuda.mem_get_info`（物理真值），不走 NEO_VRAM_SIM_MIB
    钳制——看门狗看的是真物理，不是模拟决策。device 为 cuda 串或 None（当前卡）才读；
    非 cuda（cpu）= 无显存账可读，free_mib 落 None。
    """
    state = {"free_mib": None, "ws": None, "pf": None}
    try:
        if torch.cuda.is_available() and (device is None or str(device).startswith("cuda")):
            free_b, _total = torch.cuda.mem_get_info(device)
            state["free_mib"] = int(free_b // (1024 * 1024))
    except Exception:  # noqa: BLE001 S110 - 尽力而为读数：显存账取不到留 None，不挡采样主路（看门狗退化为 WS/缺页 + 步时判据）
        pass
    ws, pf = process_memory_counters()
    state["ws"] = None if ws is None else int(ws // (1024 * 1024))
    state["pf"] = pf
    return state


class SpillWatchdog:
    """WDDM 溢页看门狗（判据见模块 docstring）。`observe(i, step_seconds)` 每步回调一次，
    组合判据触发即 raise `vram_spill`。

    `reader` 是可注入的内存读数 callable () -> {"free_mib", "ws", "pf"}（默认
    `read_vram_state`）；测试注入合成账，无 GPU 也能复现溢页模式。`tripped` 记录是否
    触发过（落账 / 测试用）。
    """

    def __init__(self, device=None, step_time_k=2.0, warmup=2, ws_jump_mib=512, pf_jump=100000,
                 reader=None):
        self.device = device
        self.step_time_k = float(step_time_k)
        self.warmup = int(warmup)
        self.ws_jump_mib = float(ws_jump_mib)
        self.pf_jump = int(pf_jump)
        self._reader = reader or read_vram_state
        self._times = []          # 全部步的步时账（含 warmup 步）
        self._last_ws = None      # 上一步工作集（MiB）
        self._last_pf = None      # 上一步累计缺页数
        self.tripped = False

    def observe(self, i, step_seconds):
        dt = float(step_seconds)
        self._times.append(dt)
        state = self._reader()
        free_mib = state.get("free_mib")
        ws = state.get("ws")
        pf = state.get("pf")
        ws_delta = None if (ws is None or self._last_ws is None) else ws - self._last_ws
        pf_delta = None if (pf is None or self._last_pf is None) else pf - self._last_pf
        self._last_ws, self._last_pf = ws, pf

        # warmup 期：只记账，不判触发（首几步 kernel 预热 / 首 GEMM 通常慢）。
        if i < self.warmup:
            return
        # 基线 = 此前全部步时中位数（当前可疑步不入基线）。
        if len(self._times) < 2:
            return
        baseline = statistics.median(self._times[:-1])
        if dt <= self.step_time_k * baseline:
            return
        # 步时尖峰：查内存侧证据（无证据 = 系统瞬时负载，不触发）。
        evidence = []
        if free_mib is not None and free_mib <= 0:
            evidence.append("driver_free=0")
        if ws_delta is not None and ws_delta > self.ws_jump_mib:
            evidence.append(f"ws_jump={ws_delta}MiB")
        if pf_delta is not None and pf_delta > self.pf_jump:
            evidence.append(f"pf_jump={pf_delta}")
        if not evidence:
            return
        self.tripped = True
        raise EngineError(
            "vram_spill",
            f"第 {i + 1} 步检出显存溢页：步时 {dt:.2f}s > {self.step_time_k}×基线 "
            f"{baseline:.2f}s，证据：{'；'.join(evidence)}",
            {"step": i, "step_seconds": round(dt, 3), "baseline_seconds": round(baseline, 3),
             "step_time_k": self.step_time_k, "free_mib": free_mib, "ws_mib": ws,
             "ws_delta_mib": ws_delta, "pf_delta": pf_delta, "evidence": evidence})


def spill_hook(device=None, enabled=None, **thresholds):
    """工厂：返回逐步回调 `observe`，关着返回 None（零行为变化）。

    `enabled` 不给 = 读 `NEO_SPILL_WATCH`（默认关）。其余 kwargs 转发 `SpillWatchdog`
    （step_time_k / warmup / ws_jump_mib / pf_jump / reader）。
    """
    if enabled is None:
        enabled = spill_watch_enabled()
    if not enabled:
        return None
    return SpillWatchdog(device=device, **thresholds).observe