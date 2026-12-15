"""pin 预算记账（FreeVideo 借鉴研究 §9 Phase 1；决策 D4：超预算退 pageable，只慢不错）。

页锁定（pinned）宿主内存不是免费的：它同时压着三条独立限额，任何一条见底都该停手，
否则 Windows 上要么锁页失败退 pageable（既有优雅降级），要么把系统挤进溢页（静默变慢）。
FreeVideo `offload.py` 的 `pin_limit` 三限额记账借这个模式，按本仓风格自实现：

  physical  空闲物理内存 − 底线（系统与别家进程不能被挤出去；底线 = max(固定, 占比×总量)）
  commit    空闲提交内存（页文件）− 底线
  nonlocal  WDDM non-local 预算 − 用量 − 预留（页锁定的宿主内存被驱动记进这一段；
            Phase 0 实测本机预算 ≈ RAM×0.77 = 74 GiB，**高于** FreeVideo 的 RAM/2 假设——
            所以读数端应取真实 DXGI 预算，RAM/2 只当 DXGI 读不到时的兜底，见
            `core/vram_telemetry.read_pin_limits`）

**家族中立（R1）**：不写任何家族名。**无 I/O（R3）**：`quant/` 不得 import `neolab.core`，
所以三条限额的读数由上层（families 层，允许 import core）以 `limits_reader` 可调用体注入
——返回一个 `PinLimits` 快照；本模块只做准入判定与落账，永不碰内存分配、永不读系统。

准入语义（`admit(nbytes)`，逐块调用）：
  · `limits_reader=None` = 无限额（既往行为，恒 True，零变化）——没接预算的调用方不受影响；
  · 限额读不到（reader 抛异常 / 三路全 None）= 无限额（**不猜、不误降级**：读不到就不拦，
    与「不静默降级」不冲突——降级是预算驱动的显式决策，不是读数缺失的借口）；
  · 准入 = 累计 `pinned_bytes` + 本块 <= **绑定限额**（三条 available 的最小者）的余量；
    够 → 累计字节、返回 True（调用方 pin）；不够 → `degraded_blocks` +1、`bound_limit`
    点名最紧的那条、返回 False（调用方让该块留 pageable）。
"""

# 三条限额的名（报告顺序 = 此顺序；`bound_limit` 取值域）
LIMITS = ("physical", "commit", "nonlocal")


class PinLimits:
    """三限额的一次原始读数（MiB）。某路 `None` = 读不到（预算端跳过该路，不猜）。

    `total_physical_mib` 只用于算 physical 限额的比例底线（占比×总量）；可为 None
    （此时 physical 底线退回固定值）。读数端（`core/vram_telemetry.read_pin_limits`）
    负责填；本模块只消费。
    """

    __slots__ = ("physical_free_mib", "commit_free_mib", "nonlocal_free_mib",
                 "total_physical_mib")

    def __init__(self, physical_free_mib=None, commit_free_mib=None,
                 nonlocal_free_mib=None, total_physical_mib=None):
        self.physical_free_mib = physical_free_mib
        self.commit_free_mib = commit_free_mib
        self.nonlocal_free_mib = nonlocal_free_mib
        self.total_physical_mib = total_physical_mib

    def as_dict(self):
        return {"physical_free_mib": self.physical_free_mib,
                "commit_free_mib": self.commit_free_mib,
                "nonlocal_free_mib": self.nonlocal_free_mib,
                "total_physical_mib": self.total_physical_mib}


class PinBudget:
    """三限额 pin 记账 + 准入判定。逐块 `admit(nbytes)`；落账 `report()` 进 session.info/metrics。

    `limits_reader`：返回 `PinLimits` 的可调用体（families 层注入 `read_pin_limits`）。
    None = 无限额（既往行为）。三条底线的初值借 FreeVideo + Phase 0 标定（本机 pin 峰
    远未触及，底线只在共卡/小 RAM 机器上才会绑定）：
      · physical：`max(physical_margin_mib, physical_margin_pct × total_physical)`；
      · commit：固定 `commit_margin_mib`；
      · nonlocal：`nonlocal_free − nonlocal_reserve_mib`（读数端已扣 budget−usage）。
    `refresh()` 重读限额（每发起点 rebalance 调一次：限额随别家进程浮动，逐发取最新）；
    未 refresh 直接 admit = 懒读一次。准入只比绑定限额的余量（最小者够则三条都够）。
    """

    def __init__(self, limits_reader=None, physical_margin_mib=4096, commit_margin_mib=4096,
                 nonlocal_reserve_mib=1024, physical_margin_pct=0.05):
        self._reader = limits_reader
        self._physical_margin_mib = int(physical_margin_mib)
        self._commit_margin_mib = int(commit_margin_mib)
        self._nonlocal_reserve_mib = int(nonlocal_reserve_mib)
        self._physical_margin_pct = float(physical_margin_pct)
        self.pinned_bytes = 0          # 累计已准入（= 已 pin）字节
        self.degraded_blocks = 0       # 因超预算退 pageable 的块数（显式落账，不静默）
        self.bound_limit = None        # 最近一次拒绝时绑定（最紧）的限额名；None = 没拒过
        self._limits = None            # 最近一次 PinLimits 读数（report 用）
        self._available = {}           # 逐限额 available（MiB），refresh 时算
        self._binding = None           # 绑定限额名（available 最小者）

    # ---- 限额读取 ----
    def refresh(self):
        """重读三限额、算逐限额 available 与绑定限额。reader 缺席 / 抛异常 / 三路全空 = 无限额。"""
        if self._reader is None:
            self._limits, self._available, self._binding = None, {}, None
            return
        try:
            lim = self._reader()
        except Exception:                      # noqa: BLE001 - 读数失败 = 无限额，不砸装载
            lim = None
        self._limits = lim
        if lim is None:
            self._available, self._binding = {}, None
            return
        avail = {}
        if lim.physical_free_mib is not None:
            margin = self._physical_margin_mib
            if lim.total_physical_mib:
                margin = max(margin, int(self._physical_margin_pct * lim.total_physical_mib))
            avail["physical"] = lim.physical_free_mib - margin
        if lim.commit_free_mib is not None:
            avail["commit"] = lim.commit_free_mib - self._commit_margin_mib
        if lim.nonlocal_free_mib is not None:
            avail["nonlocal"] = lim.nonlocal_free_mib - self._nonlocal_reserve_mib
        self._available = {k: v for k, v in avail.items() if v is not None}
        self._binding = min(self._available, key=self._available.get) if self._available else None

    # ---- 准入 ----
    def admit(self, nbytes):
        """`nbytes`（**字节**，与 torch nbytes / resident_bytes 同口径）能否页锁定。
        无限额 / 读不到限额 = True（不猜、不误降级）。

        否则比绑定限额余量：够 → 累计 `pinned_bytes`、True；不够 → `degraded_blocks`+1、
        `bound_limit` 点名、False（调用方让该块留 pageable——只慢不错，D4）。
        准入通过恒累计 `pinned_bytes`（无限额模式也记，落账一致）。
        """
        nbytes = int(nbytes)
        if self._reader is None:
            self.pinned_bytes += nbytes
            return True
        if not self._available or self._binding is None:
            self.refresh()                    # 懒读一次（调用方没显式 refresh 时）
            if not self._available or self._binding is None:
                self.pinned_bytes += nbytes   # 仍读不到 = 无限额
                return True
        need_mib = (self.pinned_bytes + nbytes) / 2**20
        if need_mib <= self._available[self._binding]:
            self.pinned_bytes += nbytes
            return True
        self.degraded_blocks += 1
        self.bound_limit = self._binding
        return False

    # ---- 落账 ----
    def report(self):
        """session.info/metrics 的落账形（与 `stream_decisions` 同构）：pinned_bytes /
        degraded_blocks / bound_limit + 最近三限额读数 + 逐限额 available + 绑定名。"""
        return {
            "pinned_bytes": int(self.pinned_bytes),
            "degraded_blocks": int(self.degraded_blocks),
            "bound_limit": self.bound_limit,
            "limits": self._limits.as_dict() if self._limits is not None else None,
            "available_mib": dict(self._available),
            "binding": self._binding,
        }