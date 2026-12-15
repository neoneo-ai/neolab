"""逐窗口显存/宿主内存遥测（纯遥测、零政策）：标定 STREAM_MARGIN_MIB 等常量的前提数据。

借 FreeVideo `sampling_memory.py` 的模式（Apache-2.0，借鉴清单见调研计划 §2.1-1），
按本仓风格自实现。为什么存在：`session.py` 的 `STREAM_MARGIN_MIB` 与 partial K 预算
的初值都自书「待实测标定」—— 逐窗口峰值（驱动空闲/分配器、WDDM local/nonlocal 预算
与用量、宿主 commit/物理可用、进程工作集与缺页差）就是那些常量的标定、Tier C 基线
与 doctor 的前提数据。

四条口径：
  1. **只遥测、零政策**：只记读数，不改任何决策（不拦、不降档、不碰分配）；任何一路
     读数失败都进 `errors`（封顶 8 条、去重），绝不砸作业 —— 遥测是账不是产物；
  2. **物理真值**：显存读数取**原始** `torch.cuda.mem_get_info`（与 `spill_watch` 同
     口径），不走 `NEO_VRAM_SIM_MIB` 钳制 —— 模拟旋钮是决策端的，遥测记真实物理；
  3. **后台线程只读**：采样线程（默认 0.5 s）只做只读查询（驱动计数 / DXGI COM /
     Win32 API），永不碰分配与同步；线程起不来或停不住都降级记账，窗口账不受影响；
  4. **默认关**：`NEO_VRAM_TELEMETRY=1` 才接线（与 `NEO_SPILL_WATCH` 同口径），常规
     跑零行为变化；开着时报告进作业 metrics（`vram_telemetry`）+ 追加一行
     `<out_root>/telemetry.jsonl` 账本（`NEO_TELEMETRY_LOG` 可覆盖，写失败只 warn）。

WDDM local/nonlocal 预算读数（DXGI `QueryVideoMemoryInfo`）仅 Windows：vtable 槽位与
ABI 按 Windows SDK（参考实现 FreeVideo `windows_gpu_memory.py`，Apache-2.0）；非
Windows / 适配口读不到 = `wddm.status="unavailable"`，其余账照常。非 local 用量本身
不是溢页证据（驱动记账口径），与 FreeVideo 同一条 scope 声明。
"""
import ctypes
import json
import logging
import os
import sys
import threading
import time
import uuid
from pathlib import Path

import torch

from neolab.core.spill_watch import process_memory_counters

logger = logging.getLogger(__name__)

TELEMETRY_ENV = "NEO_VRAM_TELEMETRY"
_TRUE = ("1", "true", "yes", "on")
INTERVAL_SECONDS = 0.5
_MAX_ERRORS = 8


def telemetry_enabled():
    """读开关（默认关）：`NEO_VRAM_TELEMETRY` 为真值才接遥测窗口。"""
    return os.environ.get(TELEMETRY_ENV, "").strip().lower() in _TRUE


# ---------------- 宿主内存（Windows GlobalMemoryStatusEx；非 Windows = 空账） ----------------
class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def _global_status():
    """GlobalMemoryStatusEx 一次读数（仅 Windows）。返回 stat 对象或 None（非 Windows / API 失败）。
    `host_memory_mib`（遥测）与 `read_pin_limits`（pin 预算）共用这一次读口。"""
    if sys.platform != "win32":
        return None
    try:
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        return stat
    except Exception:  # noqa: BLE001 - 尽力而为读数：任何一环失败都不挡调用方主路
        return None


def host_memory_mib():
    """系统 commit / 物理可用（MiB）。非 Windows / API 失败 = {}（尽力而为，不崩）。"""
    stat = _global_status()
    if stat is None:
        return {}
    return {"commit_available_mib": int(stat.ullAvailPageFile // 2**20),
            "physical_available_mib": int(stat.ullAvailPhys // 2**20)}


# ---------------- WDDM 预算（DXGI，仅 Windows；本 CUDA 进程所在适配口） ----------------
class _CtGuid(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16), ("Data4", ctypes.c_ubyte * 8)]

    @classmethod
    def parse(cls, value):
        return cls.from_buffer_copy(uuid.UUID(value).bytes_le)


class _CtLuid(ctypes.Structure):
    _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]


class _CtVideoMemory(ctypes.Structure):
    # DXGI_VIDEO_MEMORY_INFO：budget / usage / 预留对（字节）
    _fields_ = [("Budget", ctypes.c_uint64), ("Usage", ctypes.c_uint64),
                ("AvailableReservation", ctypes.c_uint64), ("Reservation", ctypes.c_uint64)]


def _com_method(pointer, slot, result, *argtypes):
    """COM vtable 调用（槽位按 Windows SDK IDXGIFactory4 / IDXGIAdapter3）。"""
    table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(result, ctypes.c_void_p, *argtypes)(table[slot])


class WddmMemory:
    """本 CUDA 进程的 WDDM 预算/用量（local / nonlocal 段，按 LUID 匹配 DXGI 适配口）。

    **不需要当前 CUDA 上下文**：设备序号走 `torch.cuda.current_device()`（驱动初始化即可，
    `cuDeviceGetLuid` 吃序号），DXGI 查询是纯 COM 只读。调用方仍须先 `torch.cuda.init()`
    （主线程、窗口 `start()` 时构造）；`sample()` 供后台线程周期调用（永不碰分配）。
    非 Windows / 适配口找不到 = 构造抛 OSError（调用方降级 `status="unavailable"`，不砸作业）。
    """

    _FACTORY_IID = "1bc6ea02-ef36-464f-bf0c-21ca39e5168a"    # IDXGIFactory1
    _ADAPTER_IID = "645967a4-1392-4310-a798-8053ce3e93fd"    # IDXGIAdapter3

    def __init__(self):
        if sys.platform != "win32":
            raise OSError("WDDM 预算读数仅 Windows")
        self.adapter = ctypes.c_void_p()
        self.identity = {}
        system = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
        self._cuda = ctypes.WinDLL(os.path.join(system, "nvcuda.dll"))
        self._dxgi = ctypes.WinDLL(os.path.join(system, "dxgi.dll"))
        self._cuda.cuDeviceGetLuid.argtypes = [ctypes.POINTER(_CtLuid),
                                               ctypes.POINTER(ctypes.c_uint32), ctypes.c_int]
        self._cuda.cuDeviceGetLuid.restype = ctypes.c_int
        device = int(torch.cuda.current_device())
        luid, mask = _CtLuid(), ctypes.c_uint32()
        self._check(self._cuda.cuDeviceGetLuid(ctypes.byref(luid), ctypes.byref(mask), device),
                    "cuDeviceGetLuid")
        if not mask.value or mask.value & (mask.value - 1):
            raise OSError("CUDA 未识别出单一 WDDM 适配节点")
        self._node = mask.value.bit_length() - 1
        self.identity = {"cuda_device": device, "node": self._node,
                         "adapter_luid": "%08x:%08x" % (luid.HighPart & 0xFFFFFFFF,
                                                        luid.LowPart)}
        factory = ctypes.c_void_p()
        factory_iid = _CtGuid.parse(self._FACTORY_IID)
        adapter_iid = _CtGuid.parse(self._ADAPTER_IID)
        self._dxgi.CreateDXGIFactory1.argtypes = [ctypes.POINTER(_CtGuid),
                                                  ctypes.POINTER(ctypes.c_void_p)]
        self._dxgi.CreateDXGIFactory1.restype = ctypes.c_int32
        self._check(self._dxgi.CreateDXGIFactory1(ctypes.byref(factory_iid),
                                                  ctypes.byref(factory)), "CreateDXGIFactory1")
        try:
            enum = _com_method(factory, 26, ctypes.c_int32, _CtLuid,
                               ctypes.POINTER(_CtGuid), ctypes.POINTER(ctypes.c_void_p))
            self._check(enum(factory, luid, ctypes.byref(adapter_iid),
                             ctypes.byref(self.adapter)), "EnumAdapterByLuid")
        except BaseException:
            self.close()
            raise
        finally:
            if factory:
                _com_method(factory, 2, ctypes.c_uint32)(factory)
        if not self.adapter:
            raise OSError("DXGI 未返回匹配的适配口")

    @staticmethod
    def _check(code, operation):
        if code:
            raise OSError("%s 返回 0x%08x" % (operation, code & 0xFFFFFFFF))

    def sample(self):
        """{段名: {"budget_mib", "usage_mib"}}（段 = local / nonlocal，MiB）。"""
        if not self.adapter:
            raise OSError("DXGI 适配口已关闭")
        query = _com_method(self.adapter, 14, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int32,
                            ctypes.POINTER(_CtVideoMemory))
        out = {}
        for group, name in ((0, "local"), (1, "nonlocal")):
            info = _CtVideoMemory()
            self._check(query(self.adapter, self._node, group, ctypes.byref(info)),
                        "QueryVideoMemoryInfo/" + name)
            out[name] = {"budget_mib": int(info.Budget // 2**20),
                         "usage_mib": int(info.Usage // 2**20)}
        return out

    def close(self):
        if self.adapter:
            pointer, self.adapter = self.adapter, ctypes.c_void_p()
            _com_method(pointer, 2, ctypes.c_uint32)(pointer)


# ---------------- pin 预算三限额读数（quant/pin_budget 的注入读数端） ----------------
def read_pin_limits():
    """给 `quant.pin_budget.PinBudget` 的三限额原始读数（MiB）：物理空闲 / commit 空闲 /
    WDDM non-local 空闲（预算 − 用量）。某路读不到 = None（预算端跳过该路、不猜）。

    复用 `_global_status`（GlobalMemoryStatusEx）+ `WddmMemory`（DXGI）。WDDM non-local
    空闲 = budget − usage：页锁定的宿主内存被驱动记进这一段（Phase 0 实测本机预算 ≈ 74 GiB
    ≈ RAM×0.77，**高于** FreeVideo 的 RAM/2 假设——故取真实 DXGI 预算，RAM/2 只当兜底）。
    非 Windows → 三路全 None；无 CUDA / DXGI 读不到 → nonlocal None（物理/commit 照读）。
    `WddmMemory` 构造需驱动已初始化（装载期 rebalance 时 CUDA 已起）；逐发起点调一次，
    COM 构造成本可忽略。永不抛（读数缺失只是少一条限额，不砸装载）。
    """
    from neolab.quant.pin_budget import PinLimits

    phys = commit = total_phys = None
    stat = _global_status()
    if stat is not None:
        phys = int(stat.ullAvailPhys // 2**20)
        commit = int(stat.ullAvailPageFile // 2**20)
        total_phys = int(stat.ullTotalPhys // 2**20)

    nonlocal_free = None
    if sys.platform == "win32" and torch.cuda.is_available():
        wddm = None
        try:
            wddm = WddmMemory()
            seg = (wddm.sample() or {}).get("nonlocal") or {}
            budget, usage = seg.get("budget_mib"), seg.get("usage_mib")
            if isinstance(budget, int) and isinstance(usage, int):
                nonlocal_free = budget - usage
        except Exception:  # noqa: BLE001 - DXGI 读不到 = nonlocal 缺席，物理/commit 照用
            pass
        finally:
            if wddm is not None:
                try:
                    wddm.close()
                except Exception:  # noqa: BLE001 - 关读口失败不改已读的数
                    pass
    return PinLimits(physical_free_mib=phys, commit_free_mib=commit,
                     nonlocal_free_mib=nonlocal_free, total_physical_mib=total_phys)


# ---------------- 默认读数（物理真值，无模拟钳制） ----------------
def default_sample(device):
    """一次真卡读数：驱动空闲/总量 + 进程 allocated/reserved + WS/缺页 + 宿主 commit/物理。

    读不到哪路就缺哪路键（聚合端按缺键跳过）；`free_mib` 取原始 `mem_get_info`，
    不走 NEO_VRAM_SIM_MIB（口径 2）。
    """
    s = {}
    try:
        if torch.cuda.is_available() and (device is None or str(device).startswith("cuda")):
            free_b, total_b = torch.cuda.mem_get_info(device)
            s["free_mib"] = int(free_b // 2**20)
            s["total_mib"] = int(total_b // 2**20)
            s["allocated_mib"] = int(torch.cuda.memory_allocated(device) // 2**20)
            s["reserved_mib"] = int(torch.cuda.memory_reserved(device) // 2**20)
    except Exception:  # noqa: BLE001 - 尽力而为读数：显存账取不到不挡遥测主路
        pass
    ws, pf = process_memory_counters()
    if ws is not None:
        s["ws_mib"] = int(ws // 2**20)
    if pf is not None:
        s["pf"] = int(pf)
    s.update(host_memory_mib())
    return s


def _allocator_snapshot(device):
    """收口时的分配器账：峰值（自上次 reset 累计）+ 重试/OOM 计数（进程寿命口径）。"""
    try:
        if torch.cuda.is_available() and (device is None or str(device).startswith("cuda")):
            stats = torch.cuda.memory_stats(device)
            return {"peak_allocated_mib": int(torch.cuda.max_memory_allocated(device) // 2**20),
                    "peak_reserved_mib": int(torch.cuda.max_memory_reserved(device) // 2**20),
                    "alloc_retries": int(stats.get("num_alloc_retries", 0)),
                    "allocator_ooms": int(stats.get("num_ooms", 0))}
    except Exception:  # noqa: BLE001 - 尽力而为：账本取不到留空账
        pass
    return {}


# 逐键追踪口径：低值账（可用类）记 min，高值账（用量类）记 max，总量记首见值。
# 峰/谷都是标定要的：空闲 min = 最紧时刻，用量 max = 峰值时刻。空闲两本都记。
_TRACKED = {
    "free_mib": (("driver_free_mib_min", "min"), ("driver_free_mib_max", "max")),
    "total_mib": (("driver_total_mib", "first"),),
    "allocated_mib": (("allocator_allocated_mib_peak", "max"),),
    "reserved_mib": (("allocator_reserved_mib_peak", "max"),),
    "ws_mib": (("process_ws_mib_peak", "max"),),
    "commit_available_mib": (("host_commit_available_mib_min", "min"),),
    "physical_available_mib": (("host_physical_available_mib_min", "min"),),
}


class WindowTelemetry:
    """一个窗口的遥测采样：后台线程按 `interval` 累积峰/谷/计数差，`close()` 返回窗口账。

    `reader` / `wddm_factory` 可注入（测试走合成读数，无 GPU 也能复现窗口模式）；
    `wddm_factory=None` = 不采 WDDM（`status="not-applicable"`）。`poll()` 是公开接缝：
    测试可确定性驱动，后台线程走同一入口。
    """

    def __init__(self, interval=INTERVAL_SECONDS, device=None, reader=None, wddm_factory=None):
        self.interval = float(interval)
        self.device = device
        self._reader = reader or (lambda: default_sample(device))
        self._wddm_factory = wddm_factory
        # RLock：`_poll_wddm` 持锁期间会经 `_error` 再取锁（不可重入 = 死锁）
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None
        self._wddm = None
        self._wddm_status = "not-applicable" if wddm_factory is None else "unavailable"
        self._wddm_identity = {}
        self._errors = []
        self._t0 = None
        self._baseline_pf = None
        self._last_pf = None
        self._samples = 0
        self._acc = {}          # 窗口累积账（峰/谷/首见值）
        self._wddm_acc = {}     # 逐段累积（local / nonlocal）

    # ---- 生命周期 ----
    def start(self):
        """开窗：记缺页基线 + 首读数，构造 WDDM 读口（主线程、CUDA 已初始化），起采样线程。"""
        self._t0 = time.perf_counter()
        if self._wddm_factory is not None and (self.device is None
                                               or str(self.device).startswith("cuda")):
            try:
                if torch.cuda.is_available():
                    torch.cuda.init()      # 驱动初始化（cuDeviceGetLuid 的前置；不需要上下文）
                    self._wddm = self._wddm_factory()
                    self._wddm_identity = dict(getattr(self._wddm, "identity", None) or {})
                    self._wddm_status = "observing"
            except Exception as exc:  # noqa: BLE001 - WDDM 读不到只降级，不挡窗口
                self._wddm = None
                self._wddm_status = "unavailable"
                self._error(exc)
        _, pf = process_memory_counters()
        self._baseline_pf = pf
        self.poll()
        self._thread = threading.Thread(target=self._loop, name="neolab vram telemetry",
                                        daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        while not self._stop.wait(self.interval):
            self.poll()

    def close(self):
        """收口：停采样线程、关 WDDM 读口、返回窗口账（永不抛 —— 遥测不砸作业）。"""
        self._stop.set()
        alive = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            alive = self._thread.is_alive()
            if alive:
                self._error(RuntimeError("采样线程 2s 内未停（读数降级，窗口账已收口）"))
        if self._wddm is not None and not alive:
            # 线程真停了才 Release：卡死的线程可能正在 COM 查询里，Release = use-after-free
            # 砸整进程 —— 宁可把这一窗的读口句柄漏到进程退出，也不为遥测冒这个险。
            try:
                self._wddm.close()
            except Exception as exc:  # noqa: BLE001 - 关读口失败不改已采的账
                self._error(exc)
        window_seconds = round(time.perf_counter() - self._t0, 3) if self._t0 else 0.0
        return self._report(window_seconds)

    # ---- 采样与累积 ----
    def poll(self):
        """一次采样 + 累积（公开接缝：测试确定性驱动，后台线程走同一入口）。"""
        try:
            s = self._reader()
        except Exception as exc:  # noqa: BLE001 - 读失败进 errors，窗口继续
            self._error(exc)
            return
        with self._lock:
            self._samples += 1
            pf = s.get("pf")
            if isinstance(pf, int):
                self._last_pf = pf
            for key, slots in _TRACKED.items():
                if key not in s:
                    continue
                value = s[key]
                for acc_key, mode in slots:
                    if mode == "first":
                        self._acc.setdefault(acc_key, value)
                        continue
                    old = self._acc.get(acc_key)
                    self._acc[acc_key] = value if old is None \
                        else (min if mode == "min" else max)(old, value)
        self._poll_wddm()

    def _poll_wddm(self):
        if self._wddm is None:
            return
        try:
            value = self._wddm.sample()
        except Exception as exc:  # noqa: BLE001 - WDDM 读失败进 errors，其余账继续
            self._error(exc)
            return
        with self._lock:
            for name in ("local", "nonlocal"):
                seg = (value or {}).get(name) or {}
                budget, usage = seg.get("budget_mib"), seg.get("usage_mib")
                if not isinstance(budget, int) or not isinstance(usage, int) \
                        or budget < 0 or usage < 0:
                    self._error(ValueError(f"WDDM {name} 段读数不合法"))
                    return
                if name == "local" and budget == 0:
                    self._error(ValueError("WDDM 未报告可用的 local 显存预算"))
                    return
                acc = self._wddm_acc.setdefault(name, {"samples": 0})
                acc["samples"] += 1
                acc["peak_usage_mib"] = max(acc.get("peak_usage_mib", usage), usage)
                acc["last_usage_mib"] = usage
                acc["min_budget_mib"] = min(acc.get("min_budget_mib", budget), budget)
                acc["max_budget_mib"] = max(acc.get("max_budget_mib", budget), budget)
                acc["budget_changes"] = int(acc.get("budget_changes", 0)) \
                    + int(acc.get("last_budget_mib", budget) != budget)
                acc["last_budget_mib"] = budget
                acc["over_budget_samples"] = int(acc.get("over_budget_samples", 0)) \
                    + int(usage > budget)

    def _error(self, exc):
        with self._lock:
            if len(self._errors) < _MAX_ERRORS:
                text = f"{type(exc).__name__}: {exc}"
                if text not in self._errors:
                    self._errors.append(text)

    # ---- 窗口账 ----
    def _report(self, window_seconds):
        with self._lock:
            acc = dict(self._acc)
            wddm = {name: dict(seg) for name, seg in self._wddm_acc.items()}
            errors = list(self._errors)
            samples = self._samples
            last_pf = self._last_pf
        driver = {}
        for src, dst in (("driver_free_mib_min", "free_mib_min"),
                         ("driver_free_mib_max", "free_mib_max"),
                         ("driver_total_mib", "total_mib")):
            if acc.get(src) is not None:
                driver[dst] = acc.pop(src)
        allocator = {"sampled_allocated_mib_peak": acc.pop("allocator_allocated_mib_peak", None),
                     "sampled_reserved_mib_peak": acc.pop("allocator_reserved_mib_peak", None)}
        allocator.update(_allocator_snapshot(self.device))
        allocator = {k: v for k, v in allocator.items() if v is not None}
        host = {"commit_available_mib_min": acc.pop("host_commit_available_mib_min", None),
                "physical_available_mib_min": acc.pop("host_physical_available_mib_min", None)}
        host = {k: v for k, v in host.items() if v is not None}
        pf_delta = (last_pf - self._baseline_pf
                    if last_pf is not None and self._baseline_pf is not None else None)
        return {
            "window_seconds": window_seconds,
            "interval_seconds": self.interval,
            "samples": samples,
            "driver": driver,
            "allocator": allocator,
            "wddm": {"status": self._wddm_status, "identity": self._wddm_identity,
                     "segments": wddm},
            "host": host,
            "process": {"ws_mib_peak": acc.pop("process_ws_mib_peak", None),
                        "page_fault_delta": pf_delta},
            "scope": ("峰/谷 = 窗口内采样极值（0.5 s 级，非逐时刻真峰）；allocator 的 "
                      "peak_* 自上次 reset_peak_memory_stats 累计，重试/OOM 计数为进程寿命"
                      "口径；WDDM 用量是本进程驱动记账，非 local 用量本身不是溢页证据；"
                      "全部读数只遥测、零政策。"),
            "errors": errors,
        }


def telemetry_hook(device=None, enabled=None, interval=INTERVAL_SECONDS):
    """工厂：返回 `WindowTelemetry`，关着返回 None（零行为变化，与 `spill_hook` 同构）。

    `enabled` 不给 = 读 `NEO_VRAM_TELEMETRY`（默认关）。WDDM 读口用默认 `WddmMemory`
    （平台/驱动不满足时自动降级 unavailable）。
    """
    if enabled is None:
        enabled = telemetry_enabled()
    if not enabled:
        return None
    return WindowTelemetry(interval=interval, device=device, wddm_factory=WddmMemory)


# ---------------- 账本（跨发横向比对标定的载体） ----------------
def telemetry_path(out_root):
    """账本落点：`NEO_TELEMETRY_LOG` 显式给就吃它，否则 `<out_root>/telemetry.jsonl`。"""
    override = os.environ.get("NEO_TELEMETRY_LOG")
    return Path(override) if override else Path(out_root) / "telemetry.jsonl"


def append_window(out_root, job, report, status="succeeded"):
    """把这一发的窗口账追加一行到 `<out_root>/telemetry.jsonl`；写不进去返回 None（绝不抛）。"""
    record = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "job": getattr(job, "id", ""), "kind": getattr(job, "kind", "") or "",
              "family": getattr(job, "family", "") or "", "status": status, **report}
    path = telemetry_path(out_root)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError as exc:
        logger.warning("遥测账本写不进去（%s）：%s", path, exc)
        return None
    return path