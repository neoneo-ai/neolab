"""pin 预算记账（`quant/pin_budget.py`，plan §9 Phase 1）的 Tier A 测试：零 GPU、零真实系统读。

口径与 `test_vram_telemetry.py` 同构：读数端注入合成 `PinLimits`（fake reader），无 GPU 也能
复现三限额准入；真实读口（`read_pin_limits`）只做形状 smoke（monkeypatch 掉 CUDA 路径保持
Tier A 无 GPU）。落账缝（`_sync_partial_info` 读 `ctl.pin_accounting()`）用合成控制器验证。

单位口径（易错点，钉死）：`PinLimits.*_free_mib` 与 `report()["available_mib"]` 是 **MiB**；
`admit(nbytes)` 与 `report()["pinned_bytes"]` 是 **字节**（与 torch nbytes / resident_bytes 同）。
"""
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.quant.pin_budget import LIMITS, PinBudget, PinLimits

GIB_MIB = 1024          # MiB per GiB —— PinLimits 字段 / available_mib 口径
GIB = 1024 ** 3         # bytes per GiB —— admit 参数 / pinned_bytes 口径


def _limits(phys=None, commit=None, nl=None, total=None):
    """MiB 读数（PinLimits 字段全是 MiB）。"""
    return PinLimits(physical_free_mib=phys, commit_free_mib=commit,
                     nonlocal_free_mib=nl, total_physical_mib=total)


# ---------------- 无限额（既往行为，零变化） ----------------
def test_no_reader_is_unlimited():
    b = PinBudget()                       # limits_reader=None
    b.refresh()
    assert b.admit(100 * GIB) is True     # 任意大都准入
    assert b.admit(1 << 40) is True
    assert b.pinned_bytes == (100 * GIB) + (1 << 40)
    assert b.degraded_blocks == 0 and b.bound_limit is None
    rep = b.report()
    assert rep["limits"] is None and rep["available_mib"] == {} and rep["binding"] is None


def test_unreadable_limits_do_not_guess():
    """三路全读不到（None）= 无限额：不猜、不误降级（降级是预算决策，不是读数缺失的借口）。"""
    b = PinBudget(limits_reader=lambda: _limits(None, None, None))
    b.refresh()
    assert b.admit(1 << 40) is True
    assert b.degraded_blocks == 0
    assert b.report()["binding"] is None


def test_reader_exception_degrades_to_unlimited():
    """读数端抛异常 = 无限额（不砸装载）：refresh 吞掉异常、admit 放行。"""
    def boom():
        raise OSError("dxgi gone")
    b = PinBudget(limits_reader=boom)
    b.refresh()                           # 不抛
    assert b.admit(1 << 30) is True
    assert b.report()["limits"] is None


# ---------------- 准入与绑定限额点名 ----------------
def test_generous_limits_admit_and_accumulate():
    b = PinBudget(limits_reader=lambda: _limits(
        phys=80 * GIB_MIB, commit=80 * GIB_MIB, nl=80 * GIB_MIB, total=96 * GIB_MIB))
    b.refresh()
    assert b.report()["binding"] is not None       # 三限额都读到了
    assert b.admit(20 * GIB) is True
    assert b.admit(20 * GIB) is True
    assert b.pinned_bytes == 40 * GIB
    assert b.degraded_blocks == 0 and b.bound_limit is None


def test_tightest_limit_binds_and_names():
    """物理最紧 → 绑定 physical；超它即降级并点名。"""
    # physical 底线 = max(4G, 5%×100G=5G) = 5G → available = 6G-5G = 1G（最紧）
    b = PinBudget(limits_reader=lambda: _limits(
        phys=6 * GIB_MIB, commit=500 * GIB_MIB, nl=500 * GIB_MIB, total=100 * GIB_MIB))
    b.refresh()
    assert b.report()["binding"] == "physical"
    assert b.report()["available_mib"]["physical"] == 1 * GIB_MIB
    assert b.admit(int(0.5 * GIB)) is True          # 0.5G <= 1G
    assert b.admit(int(2 * GIB)) is False           # 累计 2.5G > 1G → 降级
    assert b.degraded_blocks == 1
    assert b.bound_limit == "physical"


def test_commit_binds_when_physical_generous():
    """commit 最紧（物理/非局部充裕）→ 绑定 commit。"""
    # commit available = 5G - 4G = 1G；physical = 50G-5G=45G；nonlocal = 50G-1G=49G
    b = PinBudget(limits_reader=lambda: _limits(
        phys=50 * GIB_MIB, commit=5 * GIB_MIB, nl=50 * GIB_MIB, total=100 * GIB_MIB))
    b.refresh()
    assert b.report()["binding"] == "commit"
    assert b.admit(int(2 * GIB)) is False
    assert b.bound_limit == "commit"


def test_nonlocal_binds_and_uses_real_budget():
    """Phase 0 结论执法：nonlocal 限额吃**真实 DXGI 预算**（不是 RAM/2 写死）。
    预算 74G、已用 60G → 空闲 14G − 预留 1G = 13G 可用，成为绑定限额。"""
    b = PinBudget(limits_reader=lambda: _limits(
        phys=200 * GIB_MIB, commit=200 * GIB_MIB, nl=14 * GIB_MIB, total=200 * GIB_MIB))
    b.refresh()
    assert b.report()["binding"] == "nonlocal"
    assert b.report()["available_mib"]["nonlocal"] == 13 * GIB_MIB   # 14G - 1G 预留
    assert b.admit(int(12 * GIB)) is True
    assert b.admit(int(5 * GIB)) is False                        # 累计 17G > 13G
    assert b.bound_limit == "nonlocal"


# ---------------- 底线/预留口径 ----------------
def test_physical_margin_uses_pct_of_total():
    """physical 底线 = max(固定, 占比×总量)：总量大时占比赢。"""
    b = PinBudget(limits_reader=lambda: _limits(
        phys=10 * GIB_MIB, commit=500 * GIB_MIB, nl=500 * GIB_MIB, total=200 * GIB_MIB))
    b.refresh()
    # 占比底线 = 5%×200G = 10G > 固定 4G → available = 10G - 10G = 0
    assert b.report()["available_mib"]["physical"] == 0
    assert b.admit(1) is False                 # 0 余量 → 任何正字节都降级
    assert b.bound_limit == "physical"


def test_custom_margins_and_reserve():
    b = PinBudget(limits_reader=lambda: _limits(
        phys=10 * GIB_MIB, commit=10 * GIB_MIB, nl=10 * GIB_MIB, total=10 * GIB_MIB),
        physical_margin_mib=2048, commit_margin_mib=2048,
        nonlocal_reserve_mib=512, physical_margin_pct=0.0)
    b.refresh()
    avail = b.report()["available_mib"]
    assert avail["physical"] == 10 * GIB_MIB - 2048      # pct=0 → 固定底线 2G
    assert avail["commit"] == 10 * GIB_MIB - 2048
    assert avail["nonlocal"] == 10 * GIB_MIB - 512
    assert b.report()["binding"] in LIMITS


def test_refresh_picks_up_changed_limits():
    """每发起点 refresh：限额随别家进程浮动，取最新读数。"""
    state = {"tight": True}

    def reader():
        if state["tight"]:
            return _limits(phys=5 * GIB_MIB, commit=500 * GIB_MIB,
                           nl=500 * GIB_MIB, total=100 * GIB_MIB)
        return _limits(phys=80 * GIB_MIB, commit=500 * GIB_MIB,
                       nl=500 * GIB_MIB, total=100 * GIB_MIB)

    b = PinBudget(limits_reader=reader)
    b.refresh()
    assert b.admit(int(2 * GIB)) is False           # 紧：physical available=0（5G-5G）→ 降级
    state["tight"] = False
    b.pinned_bytes = 0                              # 新发起：账归零重来
    b.degraded_blocks = 0
    b.refresh()
    assert b.admit(int(2 * GIB)) is True            # 松：physical available=75G → 准入


def test_report_shape():
    b = PinBudget(limits_reader=lambda: _limits(
        phys=50 * GIB_MIB, commit=50 * GIB_MIB, nl=50 * GIB_MIB, total=100 * GIB_MIB))
    b.refresh()
    b.admit(GIB)
    rep = b.report()
    assert set(rep) == {"pinned_bytes", "degraded_blocks", "bound_limit",
                        "limits", "available_mib", "binding"}
    assert rep["pinned_bytes"] == GIB
    assert isinstance(rep["limits"], dict) and rep["limits"]["physical_free_mib"] == 50 * GIB_MIB


def test_pin_limits_as_dict_roundtrip():
    lim = _limits(phys=1, commit=2, nl=3, total=4)
    d = lim.as_dict()
    assert d == {"physical_free_mib": 1, "commit_free_mib": 2,
                 "nonlocal_free_mib": 3, "total_physical_mib": 4}


# ---------------- 真实读口 smoke（Tier A 无 GPU：monkeypatch 掉 CUDA 路径） ----------------
def test_read_pin_limits_shape_smoke(monkeypatch):
    import neolab.core.vram_telemetry as vt
    monkeypatch.setattr(vt.torch.cuda, "is_available", lambda: False)   # 不碰 WDDM/DXGI
    lim = vt.read_pin_limits()
    assert isinstance(lim, PinLimits)
    for v in (lim.physical_free_mib, lim.commit_free_mib, lim.nonlocal_free_mib):
        assert v is None or isinstance(v, int)
    # Windows 上 GlobalMemoryStatusEx 读得到物理/commit；非 Windows 全 None（都不抛）
    if sys.platform == "win32":
        assert isinstance(lim.physical_free_mib, int)
        assert isinstance(lim.commit_free_mib, int)
    assert lim.nonlocal_free_mib is None          # CUDA 被 patch 掉 = nonlocal 缺席


# ---------------- 落账缝：_sync_partial_info 读 ctl.pin_accounting() ----------------
class _FakePerf:
    def __init__(self):
        self.strategies = []

    def strategy(self, name, **kw):
        self.strategies.append((name, kw))


def _session():
    from neolab.core.session import EngineSession
    s = EngineSession(device="cpu")
    s.info = {}
    s.perf = None
    return s


def test_sync_partial_info_surfaces_pin_accounting():
    s = _session()
    ctl = types.SimpleNamespace(
        total_blocks=52, resident_blocks=50,
        pin_accounting=lambda: {"pinned_bytes": 4096, "degraded_blocks": 2,
                                "bound_limit": "commit", "limits": None,
                                "available_mib": {}, "binding": "commit"})
    s.assets = {"dit_partial": ctl}
    s._sync_partial_info(["dit"])
    assert s.info["dit_resident_blocks"] == 50
    assert s.info["dit_total_blocks"] == 52
    assert s.info["dit_load_mode"] == "partial_stream(50/52)"
    assert s.info["dit_pin_accounting"]["degraded_blocks"] == 2
    assert s.info["dit_pin_accounting"]["bound_limit"] == "commit"


def test_sync_partial_info_perf_line_on_degrade():
    s = _session()
    s.perf = _FakePerf()
    ctl = types.SimpleNamespace(
        total_blocks=52, resident_blocks=21,
        pin_accounting=lambda: {"pinned_bytes": 1, "degraded_blocks": 3,
                                "bound_limit": "nonlocal", "limits": None,
                                "available_mib": {}, "binding": "nonlocal"})
    s.assets = {"dit_partial": ctl}
    s._sync_partial_info(["dit"])
    pin_lines = [kw for name, kw in s.perf.strategies if name == "pin_budget"]
    assert len(pin_lines) == 1
    assert pin_lines[0]["degraded_blocks"] == 3 and pin_lines[0]["bound_limit"] == "nonlocal"
    assert pin_lines[0]["role"] == "dit"


def test_sync_partial_info_no_budget_means_no_pin_key():
    """没接预算（pin_accounting 返 None）= 不落 pin 键（缺席不是错误）。"""
    s = _session()
    ctl = types.SimpleNamespace(total_blocks=52, resident_blocks=52,
                                pin_accounting=lambda: None)
    s.assets = {"dit_partial": ctl}
    s._sync_partial_info(["dit"])
    assert "dit_pin_accounting" not in s.info
    assert s.info["dit_load_mode"] == "resident"


def test_sync_partial_info_ctl_without_method_is_skipped():
    """控制器没有 pin_accounting（旧契约/别的角色）= 跳过落账，不炸。"""
    s = _session()
    ctl = types.SimpleNamespace(total_blocks=8, resident_blocks=8)   # 无 pin_accounting
    s.assets = {"dit_partial": ctl}
    s._sync_partial_info(["dit"])
    assert s.info["dit_load_mode"] == "resident"
    assert "dit_pin_accounting" not in s.info