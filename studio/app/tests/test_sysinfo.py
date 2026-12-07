"""sysinfo 单测：内存读数这一条口在任意平台都要装得起来，读不出就是 None。

口径钉两件事：
1. 模块级不能 import ctypes.wintypes —— 那一发在非 Windows 平台直接抛，服务在 Linux 也要起；
2. 报不出给 None，不给 0、不给旧值 —— 前端那一格（顶栏「队列」的「内存」）跟着收起。
"""
import inspect
import re
import subprocess
import sys
import time

from neostudio import sysinfo


def test_module_does_not_import_wintypes_at_top_level():
    """wintypes 只能在 Windows 分支里现取：模块级 import 会让 Linux 侧连模块都装不起来。

    只看顶格的 import 行（分支里那一发是缩进的），注释里提到这个词不算。
    """
    imports = [line for line in inspect.getsource(sysinfo).splitlines()
               if re.match(r"^(?:from|import)\s", line)]
    assert not any("wintypes" in line for line in imports), "ctypes.wintypes 不能在模块顶层 import"
    assert any(line.startswith("import ctypes") for line in imports)


def test_memory_pair_is_a_pair_or_none():
    """Windows / Linux 读得出：已用 ≤ 总量且总量是正数；其余平台明说读不出。"""
    pair = sysinfo.memory_pair()
    if sys.platform.startswith(("win", "linux")):
        assert pair is not None, "本机读不出内存就是这条口断了"
        used, total = pair
        assert total > 1024, "总量连 1 GiB 都不到，就是没读到真值"
        assert 0 <= used <= total
    else:
        assert pair is None


def test_memory_payload_shape_matches_the_ui(monkeypatch):
    """响应体的字段名就是前端 StudioMemory 声明的那四枚（内存 + 显存）。

    读数用替身钉住：显存是实时变化的，拿两发真读数比相等，判据会随负载自己红。
    """
    monkeypatch.setattr(sysinfo, "memory_pair", lambda: (8192, 32768))
    monkeypatch.setattr(sysinfo, "vram_pair", lambda: (12288, 24576))
    data = sysinfo.memory_payload()
    assert set(data) == {"ram_used_mb", "ram_total_mb", "vram_used_mb", "vram_total_mb"}
    assert data == {"ram_used_mb": 8192, "ram_total_mb": 32768,
                    "vram_used_mb": 12288, "vram_total_mb": 24576}

    monkeypatch.setattr(sysinfo, "memory_pair", lambda: None)
    monkeypatch.setattr(sysinfo, "vram_pair", lambda: None)
    assert sysinfo.memory_payload() == {"ram_used_mb": None, "ram_total_mb": None,
                                        "vram_used_mb": None, "vram_total_mb": None}


def test_live_readout_shape_on_this_machine():
    """真读数：这台机器读得出显存（有 NVML），已用 ≤ 总量；读不出也不给 0 装。"""
    data = sysinfo.memory_payload()
    pair = sysinfo.vram_pair()
    if pair is None:
        assert data["vram_used_mb"] is None and data["vram_total_mb"] is None
    else:
        used, total = pair
        assert total > 1024 and 0 <= used <= total
        assert data["vram_total_mb"] == total


class _FakeMemInfo:
    """pynvml / nvidia-ml-py 交回的那一叠字段：总量叫 `total`（NVML C API 里那个叫 `memory`）。"""

    def __init__(self, used, total):
        self.used = used
        self.total = total


class _OldMemInfo:
    """只有 `memory` 那一代（NVML C API 的原名）：读数要认两代字段名。"""

    def __init__(self, used, memory):
        self.used = used
        self.memory = memory


class _FakeNvml:
    """NVML 替身：多卡求和是参考端 `cloud_upload.nvml_pair` 的口径。"""

    def __init__(self, devices, info_cls=_FakeMemInfo):
        self._devices = devices
        self._info_cls = info_cls
        self.shutdown_called = False

    def nvmlInit(self):
        return None

    def nvmlDeviceGetCount(self):
        return len(self._devices)

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetMemoryInfo(self, handle):
        used, total = self._devices[handle]
        return self._info_cls(used, total)

    def nvmlShutdown(self):
        self.shutdown_called = True


def test_vram_pair_sums_devices_in_mib(monkeypatch):
    """多卡求和、字节 → MiB 取整：面板那一格读的就是这一份。"""
    mib = 1024 * 1024
    fake = _FakeNvml([(2048 * mib, 24576 * mib), (1024 * mib, 8192 * mib)])
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    assert sysinfo._nvml_pair() == (3072, 32768)
    assert fake.shutdown_called, "读完要 nvmlShutdown，不占着驱动句柄"


def test_vram_pair_reads_both_total_field_names(monkeypatch):
    """字段名认两代：pynvml 12.x 交回 `total`，认 `memory` 的那一代会 AttributeError。"""
    mib = 1024 * 1024
    old = _FakeNvml([(2048 * mib, 24576 * mib)], info_cls=_OldMemInfo)
    monkeypatch.setitem(sys.modules, "pynvml", old)
    assert sysinfo._nvml_pair() == (2048, 24576), "只有 `memory` 那一代也要读得出"


def test_vram_pair_reads_none_when_nvml_fails(monkeypatch):
    """装不上 / 无驱动 / 初始化抛 / 读成 0 总量 —— 一律 None：那一格收起，不编数。"""
    monkeypatch.setitem(sys.modules, "pynvml", None)      # import pynvml 直接抛
    assert sysinfo._nvml_pair() is None

    class _Boom:
        def nvmlInit(self):
            raise RuntimeError("NVMLError: not initialized")

    monkeypatch.setitem(sys.modules, "pynvml", _Boom())
    assert sysinfo._nvml_pair() is None

    zero = _FakeNvml([(0, 0)])
    monkeypatch.setitem(sys.modules, "pynvml", zero)
    assert sysinfo._nvml_pair() is None, "总量读成 0 就是没读到真值"


def test_torch_pair_is_a_fallback_only_when_torch_is_loaded(monkeypatch):
    """torch 兜底只认已加载的 torch（不为读数把 torch 拖起来）；口径是 total - free。"""
    monkeypatch.setitem(sys.modules, "torch", None)
    assert sysinfo._torch_pair() is None

    mib = 1024 * 1024

    class _FakeCuda:
        @staticmethod
        def mem_get_info():
            return (6 * 1024 * mib, 24 * 1024 * mib)     # free, total

    class _FakeTorch:
        cuda = _FakeCuda()

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())
    assert sysinfo._torch_pair() == (24 * 1024 - 6 * 1024, 24 * 1024)

    class _NoCudaTorch:
        cuda = None

    monkeypatch.setitem(sys.modules, "torch", _NoCudaTorch())
    assert sysinfo._torch_pair() is None, "没有 CUDA 就是读不出"


def test_vram_pair_prefers_nvml_over_torch(monkeypatch):
    """NVML 优先：torch 只含本进程上下文，参考端实测在 Blackwell 上少报十几 GB（模块 docstring 第 2 条）。"""
    mib = 1024 * 1024
    monkeypatch.setitem(sys.modules, "pynvml", _FakeNvml([(2048 * mib, 24576 * mib)]))

    class _FakeCuda:
        @staticmethod
        def mem_get_info():
            return (23000 * mib, 24576 * mib)

    class _FakeTorch:
        cuda = _FakeCuda()

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())
    assert sysinfo.vram_pair() == (2048, 24576)



def test_reading_has_a_fixed_key_set():
    """逐卡读数的键集是契约：缺的必须是 None，不能缺键（前端只认这一套形状）。"""
    row = sysinfo._reading()
    assert set(row) == {
        "index", "name", "mem_used_mb", "mem_total_mb", "util_pct", "mem_util_pct",
        "temp_c", "power_w", "power_limit_w", "fan_pct", "clock_mhz",
        "pcie_gen", "pcie_gen_max", "pcie_width", "pcie_width_max",
    }
    assert row["index"] == 0 and row["name"] == ""
    assert all(row[key] is None for key in set(row) - {"index", "name"})


class _FakeUtilization:
    def __init__(self, gpu, memory):
        self.gpu = gpu
        self.memory = memory


class _FakeNvmlFull:
    """逐卡遥测要的那一组函数：风扇抛异常、没有 max-width 那一发 —— 都要读得出来。"""

    def __init__(self):
        self.shutdown_called = False

    def nvmlInit(self):
        return None

    def nvmlShutdown(self):
        self.shutdown_called = True

    def nvmlDeviceGetCount(self):
        return 1

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetName(self, handle):
        return "NVIDIA GeForce RTX 5090 D v2"

    def nvmlDeviceGetMemoryInfo(self, handle):
        mib = 1024 * 1024
        return _FakeMemInfo(2048 * mib, 24576 * mib)

    def nvmlDeviceGetUtilizationRates(self, handle):
        return _FakeUtilization(37, 12)

    def nvmlDeviceGetTemperature(self, handle, sensor):
        return 52

    def nvmlDeviceGetPowerUsage(self, handle):
        return 210500          # mW → 210.5 W

    def nvmlDeviceGetEnforcedPowerLimit(self, handle):
        return 575000          # mW → 575.0 W

    def nvmlDeviceGetFanSpeed(self, handle):
        raise RuntimeError("this card has no fan reading")

    def nvmlDeviceGetClockInfo(self, handle, which):
        return 2100

    def nvmlDeviceGetCurrPcieLinkGeneration(self, handle):
        return 5

    def nvmlDeviceGetMaxPcieLinkGeneration(self, handle):
        return 5

    def nvmlDeviceGetCurrPcieLinkWidth(self, handle):
        return 8

    # 刻意不给 nvmlDeviceGetMaxPcieLinkWidth：老绑定没这个函数


def test_nvml_readings_reads_fields_one_by_one(monkeypatch):
    """逐字段读：风扇抛异常只丢风扇那一格，缺函数（max width）只丢那一格。"""
    fake = _FakeNvmlFull()
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    found = sysinfo._nvml_readings()
    assert found is not None and found["source"] == "nvml"
    row = found["devices"][0]
    assert row["name"] == "NVIDIA GeForce RTX 5090 D v2"
    assert (row["mem_used_mb"], row["mem_total_mb"]) == (2048, 24576)
    assert (row["util_pct"], row["mem_util_pct"]) == (37, 12)
    assert row["temp_c"] == 52
    assert (row["power_w"], row["power_limit_w"]) == (210.5, 575.0)
    assert row["fan_pct"] is None, "该卡不报风扇：只丢这一格"
    assert row["clock_mhz"] == 2100
    assert (row["pcie_gen"], row["pcie_gen_max"], row["pcie_width"]) == (5, 5, 8)
    assert row["pcie_width_max"] is None, "绑定里没有这个函数：只丢这一格"
    assert fake.shutdown_called, "读完要 nvmlShutdown，不占着驱动句柄"


def test_nvml_readings_none_when_binding_missing(monkeypatch):
    """绑定不在 / init 抛：给 None，让 smi 那一路接上（不在这里假装有读数）。"""
    monkeypatch.setitem(sys.modules, "pynvml", None)
    assert sysinfo._nvml_readings() is None

    class _Boom:
        def nvmlInit(self):
            raise RuntimeError("NVMLError: driver not loaded")

    monkeypatch.setitem(sys.modules, "pynvml", _Boom())
    assert sysinfo._nvml_readings() is None


SMI_LINE = ("0, NVIDIA GeForce RTX 5090 D v2, 23600, 24455, 5, 7, 34, 26.4, 575.0, "
            "[N/A], 300, 5, 5, 8, 16")


def _fake_smi(monkeypatch, stdout, returncode=0, stderr="", which="nvidia-smi.exe"):
    """把 `nvidia-smi` 那一发换成一枚假子进程：只看解析与失败口径。"""
    calls = {}

    class _Done:
        pass

    done = _Done()
    done.stdout = stdout
    done.stderr = stderr
    done.returncode = returncode

    def fake_run(argv, **kwargs):
        calls["argv"] = argv
        calls["kwargs"] = kwargs
        return done

    monkeypatch.setattr(sysinfo.shutil, "which", lambda name: which)
    monkeypatch.setattr(sysinfo.subprocess, "run", fake_run)
    return calls


def test_smi_readings_parses_nvidia_smi_csv(monkeypatch):
    """`nvidia-smi` 那一路：逗号分隔、`[N/A]` 给 None、单位是 MiB 与 W。"""
    calls = _fake_smi(monkeypatch, SMI_LINE + "\n")
    found = sysinfo._smi_readings()
    assert found is not None and found["source"] == "nvidia-smi"
    row = found["devices"][0]
    assert row["index"] == 0 and row["name"].startswith("NVIDIA GeForce")
    assert (row["mem_used_mb"], row["mem_total_mb"]) == (23600, 24455)
    assert (row["util_pct"], row["mem_util_pct"]) == (5, 7)
    assert row["temp_c"] == 34
    assert (row["power_w"], row["power_limit_w"]) == (26.4, 575.0)
    assert row["fan_pct"] is None, "[N/A] 是没读数，不是 0"
    assert row["clock_mhz"] == 300
    assert (row["pcie_gen"], row["pcie_gen_max"]) == (5, 5)
    assert (row["pcie_width"], row["pcie_width_max"]) == (8, 16)
    assert "--query-gpu=" in calls["argv"][1]
    assert "noheader" in calls["argv"][2]
    assert calls["kwargs"]["timeout"] == sysinfo.SMI_TIMEOUT_S


def test_smi_readings_none_when_executable_or_process_fails(monkeypatch):
    """可执行文件不在 PATH / 非零退出 / 空输出 / 字段不够：一律没读数。"""
    _fake_smi(monkeypatch, SMI_LINE, which=None)
    assert sysinfo._smi_readings() is None, "PATH 里没有 nvidia-smi：不去猜安装目录"

    _fake_smi(monkeypatch, SMI_LINE, returncode=9, stderr="no devices")
    assert sysinfo._smi_readings() is None, "非零退出不当读数"

    _fake_smi(monkeypatch, "")
    assert sysinfo._smi_readings() is None, "空输出 = 没读数"

    _fake_smi(monkeypatch, "0, too, few, fields\n")
    assert sysinfo._smi_readings() is None, "字段数不够的行不凑数"


def test_smi_readings_none_when_subprocess_raises(monkeypatch):
    """超时 / 起不来：给 None，异常不外泄到路由。"""
    monkeypatch.setattr(sysinfo.shutil, "which", lambda name: "nvidia-smi.exe")

    def boom(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=2)

    monkeypatch.setattr(sysinfo.subprocess, "run", boom)
    assert sysinfo._smi_readings() is None


def test_linux_reader_needs_both_fields(tmp_path, monkeypatch):
    """半份数据不凑数：文件不在、字段缺一律 None；齐了才按 kB → MiB 换算。"""
    monkeypatch.setattr(sysinfo, "PROC_MEMINFO", str(tmp_path / "missing"))
    assert sysinfo._linux_memory() is None

    partial = tmp_path / "partial"
    partial.write_text("MemTotal:       16384 kB\n", encoding="utf-8")
    monkeypatch.setattr(sysinfo, "PROC_MEMINFO", str(partial))
    assert sysinfo._linux_memory() is None, "缺 MemAvailable 就是算不出已用"

    full = tmp_path / "full"
    full.write_text("MemTotal:       16384 kB\nMemAvailable:   8192 kB\nShmem:    12 kB\n",
                    encoding="utf-8")
    monkeypatch.setattr(sysinfo, "PROC_MEMINFO", str(full))
    assert sysinfo._linux_memory() == (8, 16), "kB → MiB 换算做在读取这一发"


def test_gpu_readings_falls_back_to_smi_then_unavailable(monkeypatch):
    """NVML 优先；NVML 读不出才走 smi；两条都没有 = unavailable + 空卡表。"""
    device = sysinfo._reading(index=0, name="card", mem_used_mb=1, mem_total_mb=2)
    monkeypatch.setattr(sysinfo, "_nvml_readings", lambda: None)
    monkeypatch.setattr(sysinfo, "_smi_readings",
                        lambda: {"source": "nvidia-smi", "devices": [device]})
    assert sysinfo.gpu_readings() == {"source": "nvidia-smi", "devices": [device]}

    monkeypatch.setattr(sysinfo, "_smi_readings", lambda: None)
    assert sysinfo.gpu_readings() == {"source": "unavailable", "devices": []}


def test_vram_pair_falls_back_to_smi_before_torch(monkeypatch):
    """三级兜底顺序：NVML → nvidia-smi → torch（smi 也是驱动级，比进程内 torch 可信）。"""
    monkeypatch.setattr(sysinfo, "_nvml_pair", lambda: None)
    monkeypatch.setattr(sysinfo, "_smi_pair", lambda: (100, 200))
    monkeypatch.setattr(sysinfo, "_torch_pair", lambda: (1, 2))
    assert sysinfo.vram_pair() == (100, 200)

    monkeypatch.setattr(sysinfo, "_smi_pair", lambda: None)
    assert sysinfo.vram_pair() == (1, 2)


def test_telemetry_payload_sums_devices_and_keeps_the_memory_contract(monkeypatch):
    """响应体形状：`source` + 逐卡表 + CPU + 内存/显存四枚（多卡求和，无卡时落 torch 兜底）。"""
    gpus = [sysinfo._reading(index=0, name="a", mem_used_mb=2048, mem_total_mb=24576),
            sysinfo._reading(index=1, name="b", mem_used_mb=1024, mem_total_mb=8192)]
    monkeypatch.setattr(sysinfo, "gpu_readings",
                        lambda: {"source": "nvml", "devices": gpus})
    monkeypatch.setattr(sysinfo, "memory_pair", lambda: (8192, 32768))
    monkeypatch.setattr(sysinfo, "cpu_sample", lambda: {"util_pct": 42.5, "cores": 16})
    data = sysinfo.telemetry_payload()
    assert set(data) == {"source", "gpus", "cpu_util_pct", "cpu_cores",
                         "ram_used_mb", "ram_total_mb", "vram_used_mb", "vram_total_mb"}
    assert data["source"] == "nvml" and len(data["gpus"]) == 2
    assert (data["cpu_util_pct"], data["cpu_cores"]) == (42.5, 16)
    assert (data["ram_used_mb"], data["ram_total_mb"]) == (8192, 32768)
    assert (data["vram_used_mb"], data["vram_total_mb"]) == (3072, 32768)

    # 卡表在但显存读不出：不编总数，落 torch 兜底
    blind = [sysinfo._reading(index=0, name="a")]
    monkeypatch.setattr(sysinfo, "gpu_readings", lambda: {"source": "nvml", "devices": blind})
    monkeypatch.setattr(sysinfo, "_torch_pair", lambda: (4096, 24576))
    data = sysinfo.telemetry_payload()
    assert (data["vram_used_mb"], data["vram_total_mb"]) == (4096, 24576)

    # 整条路不可用 + 没有 torch + CPU 读不出：各格全 None（前端整格收起）
    monkeypatch.setattr(sysinfo, "gpu_readings",
                        lambda: {"source": "unavailable", "devices": []})
    monkeypatch.setattr(sysinfo, "memory_pair", lambda: None)
    monkeypatch.setattr(sysinfo, "_torch_pair", lambda: None)
    monkeypatch.setattr(sysinfo, "cpu_sample", lambda: None)
    assert sysinfo.telemetry_payload() == {
        "source": "unavailable", "gpus": [], "cpu_util_pct": None, "cpu_cores": None,
        "ram_used_mb": None, "ram_total_mb": None,
        "vram_used_mb": None, "vram_total_mb": None,
    }


def test_cpu_util_between_is_a_pure_difference():
    """差分口径：1 − Δidle/Δtotal；缺基线 / 计数没涨给 None，越界夹回 0-100。"""
    assert sysinfo.cpu_util_between((100, 200), (120, 300)) == 80.0
    assert sysinfo.cpu_util_between((100, 200), (200, 300)) == 0.0
    assert sysinfo.cpu_util_between((0, 0), (0, 0)) is None
    assert sysinfo.cpu_util_between(None, (1, 2)) is None
    assert sysinfo.cpu_util_between((5, 10), (4, 9)) is None, "计数倒退 = 读坏了，不给负利用率"
    assert sysinfo.cpu_util_between((100, 100), (50, 200)) == 100.0, "越界夹回 100"


def test_cpu_sample_needs_a_baseline_and_caches_within_the_window(monkeypatch):
    """第一拍没基线给 None；第二拍起给读数；两拍太近交回上一拍的读数（不推进基线）。"""
    monkeypatch.setattr(sysinfo, "CPU_MIN_INTERVAL_S", 1.0)
    sysinfo.reset_cpu_state()
    assert sysinfo.cpu_sample(now=100.0, times=(1000, 2000)) is None
    first = sysinfo.cpu_sample(now=101.0, times=(1100, 2200))
    assert first is not None and first["util_pct"] == 50.0 and first["cores"] > 0
    again = sysinfo.cpu_sample(now=101.2, times=(1150, 2300))
    assert again == first, "窗口内交回上一拍，不拿噪声差分当真"
    later = sysinfo.cpu_sample(now=102.5, times=(1200, 2400))
    assert later is not None and later["util_pct"] == 50.0
    sysinfo.reset_cpu_state()


def test_cpu_sample_is_none_when_the_platform_has_no_reader(monkeypatch):
    """平台读不出（没有 GetSystemTimes / /proc/stat）：None，不拿 0 冒充闲着。"""
    sysinfo.reset_cpu_state()
    monkeypatch.setattr(sysinfo, "_cpu_times", lambda: None)
    assert sysinfo.cpu_sample() is None
    sysinfo.reset_cpu_state()


def test_live_cpu_readout_on_this_machine():
    """真读数：先建基线、下一拍给 0-100 的数（Windows / Linux 都走这条）。"""
    sysinfo.reset_cpu_state()
    if not sys.platform.startswith(("win", "linux")):
        assert sysinfo.cpu_sample() is None
        return
    assert sysinfo.cpu_sample() is None, "复位后第一拍没有基线"
    time.sleep(max(0.05, sysinfo.CPU_MIN_INTERVAL_S))
    live = sysinfo.cpu_sample()
    assert live is not None, "这台机器读不出 CPU 就是这条口断了"
    assert 0.0 <= live["util_pct"] <= 100.0
    assert live["cores"] > 0
