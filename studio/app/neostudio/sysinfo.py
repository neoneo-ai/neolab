"""系统读数：顶栏「队列」面板顶部那一条读数（内存 + 显存）的数据源。

口径：
1. 只用标准库 + 一个 NVML 封装 —— 不为一个内存读数引 psutil；显存读数要驱动级就得吃 NVML
   （参考端 `studio/studio.py:330` 的 `/neo_studio/mem_stats` 正是 NVML）。
   Windows 内存走 kernel32 的 GlobalMemoryStatusEx，Linux 走 /proc/meminfo，其余平台报不出。
2. **显存优先 NVML（驱动级，含全部进程）**。torch 的 `cuda.mem_get_info` 只含本进程上下文，
   参考端实测在 Blackwell 上少报十几 GB（`studio.py:341` 那段说明），只能当兜底：
   且只在 torch 已被引擎进程加载时用它 —— 不为一个读数把 torch 拖起来。
3. 报不出就给 None，前端那一格跟着收起 —— 不编数、不拿旧值装新读数（源端 pywebview 里
   `navigator.deviceMemory` 只有设备总量，没有实时用量，所以读数只能出自服务进程）。
4. 单位 MiB 取整，与引擎 `vram_free_mib` 同一单位口径，面板里几格读起来是一套。
5. 逐卡遥测（监控页）走**两条同形的路**：NVML 绑定优先（一次 init 读全卡，零子进程），
   装不上 / 无驱动才落 `nvidia-smi --query-gpu=...`（与 Strata `device-probes.mjs` 同一组字段）。
   两条都没有 = `source="unavailable"` + 空卡表；**某张卡某个字段读不出只给该字段 None**，
   不把整张卡从页面上抹掉，也不拿 0 冒充「没有风扇」。
6. CPU 利用率是**差分口径**（Windows `GetSystemTimes` / Linux `/proc/stat`）：第一次没有基线
   给 None，两次采样太近（<0.2 s）交回上一拍的读数；读不出不拿 0 冒充「闲着」。
"""
from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
import sys
import threading
import time

logger = logging.getLogger(__name__)

MB = 1024 * 1024
KIB = 1024
PROC_MEMINFO = "/proc/meminfo"

# MEMORYSTATUSEX 的字段表在 Windows 分支里现建：ctypes.wintypes 在非 Windows 平台上 import 就抛，
# 模块级 import 会让 Linux 侧连模块都装不起来（本端服务在 Linux 也要起）。
_WIN_STRUCT: type | None = None


def _windows_struct() -> type:
    """MEMORYSTATUSEX 的类型：建一次留着（顺序与长度都是 API 硬要求，动一个就调用失败）。"""
    global _WIN_STRUCT
    if _WIN_STRUCT is None:
        from ctypes import wintypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", wintypes.ULARGE_INTEGER),
                ("ullAvailPhys", wintypes.ULARGE_INTEGER),
                ("ullTotalPageFile", wintypes.ULARGE_INTEGER),
                ("ullAvailPageFile", wintypes.ULARGE_INTEGER),
                ("ullTotalVirtual", wintypes.ULARGE_INTEGER),
                ("ullAvailVirtual", wintypes.ULARGE_INTEGER),
                ("ullAvailExtendedVirtual", wintypes.ULARGE_INTEGER),
            ]

        _WIN_STRUCT = _MemoryStatusEx
    return _WIN_STRUCT


def _windows_memory() -> tuple[int, int] | None:
    """(已用 MiB, 总量 MiB)；调用失败或总量读成 0 一律 None（读不出就说读不出）。"""
    try:
        stat = _windows_struct()()
        stat.dwLength = ctypes.sizeof(stat)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        total = int(stat.ullTotalPhys)
        avail = int(stat.ullAvailPhys)
    except (OSError, RuntimeError):
        # OSError：WinDLL/调用本身失败；RuntimeError：结构组不出来。都读不出，行不铺
        return None
    if total <= 0:
        return None
    return round((total - avail) / MB), round(total / MB)


def _linux_memory() -> tuple[int, int] | None:
    """(已用 MiB, 总量 MiB)：MemTotal / MemAvailable 缺一即 None（数值单位是 kB，换算在这里做）。"""
    try:
        with open(PROC_MEMINFO, "r", encoding="utf-8") as fh:
            fields = {}
            for line in fh:
                key, _, rest = line.partition(":")
                parts = rest.split()
                if parts and parts[0].isdigit():
                    fields[key.strip()] = int(parts[0])
    except OSError:
        return None
    total = fields.get("MemTotal")
    avail = fields.get("MemAvailable")
    if not total or avail is None:
        return None
    return round((total - avail) / KIB), round(total / KIB)


def memory_pair() -> tuple[int, int] | None:
    """当前平台的 (已用 MiB, 总量 MiB)；没有落点的平台返回 None。"""
    if sys.platform.startswith("win"):
        return _windows_memory()
    if sys.platform.startswith("linux"):
        return _linux_memory()
    return None


def _nvml_pair() -> tuple[int, int] | None:
    """NVML 驱动级显存 (已用 MiB, 总量 MiB)：多卡求和（与参考端 `nvml_pair` 同口径）。

    装不上 pynvml / 无驱动 / 初始化失败 / 读成 0 总量 —— 一律 None：这一格收起，不编数。
    """
    try:
        import warnings
        with warnings.catch_warnings():
            # pynvml 自带一句 FutureWarning（官方让换 nvidia-ml-py）：读数每 3s 一发，不进服务日志
            warnings.simplefilter("ignore")
            import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
        try:
            used = 0
            total = 0
            for index in range(int(pynvml.nvmlDeviceGetCount())):
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                # 字段名两代不一样：pynvml / nvidia-ml-py 交回 `total`，NVML C API 那个叫 `memory`
                # —— 认错名字是 AttributeError（pynvml 12.x 实测），两枚都认才不会被版本换掉
                device_total = getattr(info, "total", None)
                if device_total is None:
                    device_total = getattr(info, "memory", 0)
                used += int(info.used)
                total += int(device_total)
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:      # NVMLError 的基类是 Exception：无驱动 / 初始化失败都落这里
        logger.debug("NVML 显存读数不可用：%s", exc)
        return None
    if total <= 0:
        return None
    return round(used / MB), round(total / MB)


def _torch_pair() -> tuple[int, int] | None:
    """torch 兜底 (已用 MiB, 总量 MiB)：只认已被加载的 torch，且读数偏小（见模块 docstring 第 2 条）。"""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        free, total = torch.cuda.mem_get_info()
        free, total = int(free), int(total)
    except Exception:
        return None
    if total <= 0:
        return None
    return round((total - free) / MB), round(total / MB)


def vram_pair() -> tuple[int, int] | None:
    """显存 (已用 MiB, 总量 MiB)：NVML → `nvidia-smi` → torch，三级兜底，都读不出给 None。

    第二级是给「服务跑在没装 NVML 绑定的解释器里」准备的：引擎 venv 实测没有 `pynvml`
    （RUNTIME.md 里它本来就是引擎解释器），那种部署下驱动级口径只能从 `nvidia-smi` 拿，
    代价是一发子进程 —— 读数只在队列面板展开 / 监控页打开时才要。
    """
    return _nvml_pair() or _smi_pair() or _torch_pair()


def _int_of(value) -> int | None:
    """数字字段读成 int；`[N/A]` / 空 / 非数 / 负值一律 None（NVML 与 smi 两路共用同一把尺）。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")) or number < 0:
        return None
    return int(round(number))


def _mib_of(bytes_value) -> int | None:
    """字节 → MiB 取整（NVML 的显存字段是字节；smi 交回来的已经是 MiB）。"""
    try:
        value = float(bytes_value)
    except (TypeError, ValueError):
        return None
    return int(round(value / MB)) if value >= 0 else None


def _milliwatts(value) -> float | None:
    """毫瓦 → 瓦（一位小数）：NVML 的功耗字段是 mW，`nvidia-smi` 的已经是 W。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number / 1000.0, 1) if number >= 0 else None


def _watts(value) -> float | None:
    """瓦（一位小数）：`nvidia-smi` 那一路的量纲，`[N/A]` 给 None。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, 1) if number >= 0 else None


def _reading(**fields) -> dict:
    """逐卡读数的一张表：**键集固定**，缺的写 None 而不是缺键 —— 前端只认这一套形状。"""
    row = {"index": 0, "name": "", "mem_used_mb": None, "mem_total_mb": None,
           "util_pct": None, "mem_util_pct": None, "temp_c": None, "power_w": None,
           "power_limit_w": None, "fan_pct": None, "clock_mhz": None,
           "pcie_gen": None, "pcie_gen_max": None,
           "pcie_width": None, "pcie_width_max": None}
    row.update(fields)
    return row


def _nvml_field(nvml, attr: str, *args):
    """取一个 NVML 字段：绑定版本里没这个函数、或这张卡不支持，都给 None（同一个出口）。"""
    fn = getattr(nvml, attr, None)
    if fn is None:
        return None
    try:
        return fn(*args)
    except Exception:      # 该卡不支持这个字段 / 驱动报错：只丢这一个字段
        return None


def _nvml_device(nvml, handle, index: int) -> dict:
    """一张卡的读数：逐字段 try —— 老卡没有功耗 / 风扇是常态，不能让整张卡消失。"""
    name = _nvml_field(nvml, "nvmlDeviceGetName", handle)
    if isinstance(name, bytes):
        name = name.decode("utf-8", "replace")
    memory = _nvml_field(nvml, "nvmlDeviceGetMemoryInfo", handle)
    usage = _nvml_field(nvml, "nvmlDeviceGetUtilizationRates", handle)
    return _reading(
        index=int(index),
        name=str(name or ""),
        mem_used_mb=_mib_of(getattr(memory, "used", None)),
        mem_total_mb=_mib_of(getattr(memory, "total", None)),
        util_pct=_int_of(getattr(usage, "gpu", None)),
        mem_util_pct=_int_of(getattr(usage, "memory", None)),
        temp_c=_int_of(_nvml_field(nvml, "nvmlDeviceGetTemperature", handle, 0)),
        power_w=_milliwatts(_nvml_field(nvml, "nvmlDeviceGetPowerUsage", handle)),
        power_limit_w=_milliwatts(_nvml_field(nvml, "nvmlDeviceGetEnforcedPowerLimit", handle)),
        fan_pct=_int_of(_nvml_field(nvml, "nvmlDeviceGetFanSpeed", handle)),
        clock_mhz=_int_of(_nvml_field(nvml, "nvmlDeviceGetClockInfo", handle, 1)),
        pcie_gen=_int_of(_nvml_field(nvml, "nvmlDeviceGetCurrPcieLinkGeneration", handle)),
        pcie_gen_max=_int_of(_nvml_field(nvml, "nvmlDeviceGetMaxPcieLinkGeneration", handle)),
        pcie_width=_int_of(_nvml_field(nvml, "nvmlDeviceGetCurrPcieLinkWidth", handle)),
        pcie_width_max=_int_of(_nvml_field(nvml, "nvmlDeviceGetMaxPcieLinkWidth", handle)),
    )


def _nvml_readings() -> dict | None:
    """逐卡遥测（NVML）：绑定不在 / 无驱动 / init 失败给 None —— 交给 smi 那一路。"""
    try:
        import warnings
        with warnings.catch_warnings():
            # 装的是弃用包 `pynvml` 时它的 .pth 每次解释器启动都会喊一声；这一发只读数据
            warnings.simplefilter("ignore")
            import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
    except Exception as exc:      # NVMLError 的基类是 Exception：无驱动 / 初始化失败都落这里
        logger.debug("NVML 初始化失败（无驱动 / 没装驱动库）：%s", exc)
        return None
    try:
        count = int(pynvml.nvmlDeviceGetCount())
        devices = [_nvml_device(pynvml, pynvml.nvmlDeviceGetHandleByIndex(index), index)
                   for index in range(count)]
    except Exception as exc:
        logger.debug("NVML 逐卡读数失败：%s", exc)
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:      # 关不掉不影响这一发读数
            pass
    return {"source": "nvml", "devices": devices} if devices else None


# `nvidia-smi` 那一发的字段：与 Strata `device-probes.mjs:98` 同一组（少 uuid，多 index/name）
SMI_FIELDS = ("index,name,memory.used,memory.total,utilization.gpu,utilization.memory,"
              "temperature.gpu,power.draw,power.limit,fan.speed,clocks.current.graphics,"
              "pcie.link.gen.current,pcie.link.gen.max,"
              "pcie.link.width.current,pcie.link.width.max")
SMI_TIMEOUT_S = 2.0


def _smi_readings() -> dict | None:
    """逐卡遥测（`nvidia-smi` 子进程）：NVML 那一路读不出时才走。

    - `[N/A]` / 空字段按 None 收（`_int_of` / `_watts` 同一把尺），不拿 0 冒充读数；
    - 可执行文件不在 `PATH` 里 = 没读数：不去猜驱动的安装目录；
    - 超时 / 非零退出 = 没读数：stderr 前 200 字落 debug 日志，页面上只报 unavailable。
    """
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    try:
        done = subprocess.run(
            [executable, f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=SMI_TIMEOUT_S, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("nvidia-smi 读数失败：%s", exc)
        return None
    if done.returncode != 0:
        logger.debug("nvidia-smi 非零退出（%s）：%s", done.returncode,
                     (done.stderr or "").strip()[:200])
        return None
    devices = []
    for line in (done.stdout or "").splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) < 15:
            continue        # 行数不对（老驱动拒了字段）：这一行不凑数
        devices.append(_reading(
            index=_int_of(fields[0]) or 0,
            name=fields[1],
            mem_used_mb=_int_of(fields[2]),
            mem_total_mb=_int_of(fields[3]),
            util_pct=_int_of(fields[4]),
            mem_util_pct=_int_of(fields[5]),
            temp_c=_int_of(fields[6]),
            power_w=_watts(fields[7]),
            power_limit_w=_watts(fields[8]),
            fan_pct=_int_of(fields[9]),
            clock_mhz=_int_of(fields[10]),
            pcie_gen=_int_of(fields[11]),
            pcie_gen_max=_int_of(fields[12]),
            pcie_width=_int_of(fields[13]),
            pcie_width_max=_int_of(fields[14]),
        ))
    return {"source": "nvidia-smi", "devices": devices} if devices else None


def _smi_pair() -> tuple[int, int] | None:
    """`nvidia-smi` 那一路的显存 (已用, 总量)：多卡求和；有一张卡报不出就是算不出。"""
    found = _smi_readings()
    if not found:
        return None
    used = total = 0
    for device in found["devices"]:
        if device["mem_used_mb"] is None or device["mem_total_mb"] is None:
            return None
        used += device["mem_used_mb"]
        total += device["mem_total_mb"]
    return (used, total) if total > 0 else None


def gpu_readings() -> dict:
    """逐卡遥测的**唯一出口**：NVML → `nvidia-smi` → unavailable。

    `source` 是明账：页面上标着 `nvml` / `nvidia-smi` / `unavailable`，读数不对时先看它。
    """
    for reader in (_nvml_readings, _smi_readings):
        found = reader()
        if found and found.get("devices"):
            return found
    return {"source": "unavailable", "devices": []}


def telemetry_payload() -> dict:
    """`/studio/telemetry` 的响应体：逐卡读数 + 内存 / 显存两条汇总。

    显存那条与 `/studio/memory` 同一单位口径（MiB、含全部进程）；卡表里没有显存读数时
    只剩 torch 那一份兜底（不再回头打一遍 NVML / smi —— 那两条刚刚才读失败）。
    """
    found = gpu_readings()
    payload = {"source": found["source"], "gpus": found["devices"],
               "cpu_util_pct": None, "cpu_cores": None,
               "ram_used_mb": None, "ram_total_mb": None,
               "vram_used_mb": None, "vram_total_mb": None}
    cpu = cpu_sample()
    if cpu is not None:
        payload["cpu_util_pct"], payload["cpu_cores"] = cpu["util_pct"], cpu["cores"]
    pair = memory_pair()
    if pair is not None:
        payload["ram_used_mb"], payload["ram_total_mb"] = pair
    used = total = 0
    for device in found["devices"]:
        if device["mem_used_mb"] is None or device["mem_total_mb"] is None:
            used = total = 0
            break
        used += device["mem_used_mb"]
        total += device["mem_total_mb"]
    if total > 0:
        payload["vram_used_mb"], payload["vram_total_mb"] = used, total
    else:
        fallback = _torch_pair()
        if fallback is not None:
            payload["vram_used_mb"], payload["vram_total_mb"] = fallback
    return payload


# ---------------- CPU 利用率（差分口径） ----------------
# 1. Windows 走 kernel32 的 GetSystemTimes，Linux 走 /proc/stat 第一行 —— 都是**累计计数**，
#    利用率靠两次采样差分；第一次没有基线给 None（页面那一格先空一拍，下一拍就有）。
# 2. 两次采样太近（<0.2 s）差分噪声大：交回上一拍算出来的读数，且不推进基线。
# 3. 读不出就是 None：不拿 0 冒充「CPU 闲着」。
CPU_MIN_INTERVAL_S = 0.2
_CPU_LOCK = threading.Lock()
_CPU_LAST = None          # (times, monotonic, util_pct|None)
_WIN_FILETIME: type | None = None


def _windows_filetime() -> type:
    """FILETIME 的类型：建一次留着（两枚 32 位半字，拼回 64 位计数）。"""
    global _WIN_FILETIME
    if _WIN_FILETIME is None:
        class _FileTime(ctypes.Structure):
            _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]

        _WIN_FILETIME = _FileTime
    return _WIN_FILETIME


def _windows_cpu_times() -> tuple[int, int] | None:
    """(idle, total) 累计计数：GetSystemTimes 的 kernel 含 idle，所以 total = kernel + user。"""
    try:
        stamp = _windows_filetime()
        idle, kernel, user = stamp(), stamp(), stamp()
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel),
                                       ctypes.byref(user)):
            return None

        def value(item) -> int:
            return (int(item.high) << 32) | int(item.low)

        return value(idle), value(kernel) + value(user)
    except (OSError, RuntimeError):
        return None


def _linux_cpu_times() -> tuple[int, int] | None:
    """(idle+iowait, total)：/proc/stat 的 `cpu` 行；字段缺 / 非数给 None。"""
    try:
        with open("/proc/stat", "r", encoding="utf-8") as fh:
            line = fh.readline()
    except OSError:
        return None
    parts = line.split()
    if len(parts) < 5 or parts[0] != "cpu":
        return None
    try:
        values = [int(part) for part in parts[1:9]]
    except ValueError:
        return None
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return idle, sum(values)


def _cpu_times() -> tuple[int, int] | None:
    """当前平台的 (idle, total) 累计计数；没有落点的平台给 None。"""
    if sys.platform.startswith("win"):
        return _windows_cpu_times()
    if sys.platform.startswith("linux"):
        return _linux_cpu_times()
    return None


def cpu_util_between(prev: tuple[int, int] | None, cur: tuple[int, int] | None) -> float | None:
    """两次累计计数的利用率（0-100，一位小数）：缺基线 / 计数没涨给 None。"""
    if prev is None or cur is None:
        return None
    delta_idle = cur[0] - prev[0]
    delta_total = cur[1] - prev[1]
    if delta_total <= 0:
        return None
    util = (1.0 - delta_idle / delta_total) * 100.0
    return round(max(0.0, min(100.0, util)), 1)


def _cpu_payload(util: float | None) -> dict | None:
    if util is None:
        return None
    return {"util_pct": util, "cores": int(os.cpu_count() or 0)}


def cpu_sample(now: float | None = None, times: tuple[int, int] | None = None) -> dict | None:
    """CPU 一拍的读数 `{"util_pct", "cores"}`；第一次（没基线）或读不出给 None。

    `now` / `times` 只为判据注入（生产调用不传，走 `time.monotonic()` 与平台读数）。
    """
    global _CPU_LAST
    stamp = time.monotonic() if now is None else float(now)
    current = _cpu_times() if times is None else times
    if current is None:
        return None
    with _CPU_LOCK:
        last = _CPU_LAST
        if last is not None and stamp - last[1] < CPU_MIN_INTERVAL_S:
            return _cpu_payload(last[2])
        util = cpu_util_between(last[0] if last else None, current)
        _CPU_LAST = (current, stamp, util)
    return _cpu_payload(util)


def reset_cpu_state() -> None:
    """清采样基线（判据用：模块级状态不该跨用例串味）。"""
    global _CPU_LAST
    with _CPU_LOCK:
        _CPU_LAST = None


def memory_payload() -> dict:
    """`/studio/memory` 的响应体：读不出就给 None，让前端把那一格收起。"""
    pair = memory_pair()
    vram = vram_pair()
    payload = {"ram_used_mb": None, "ram_total_mb": None,
               "vram_used_mb": None, "vram_total_mb": None}
    if pair is not None:
        payload["ram_used_mb"], payload["ram_total_mb"] = pair
    if vram is not None:
        payload["vram_used_mb"], payload["vram_total_mb"] = vram
    return payload

