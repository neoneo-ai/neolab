"""GPU 会话（M6-P1）：按 (家族, 模型路径集) 缓存已装载资产；显式卸载，动态显存调度。

显存账口径（动态感知版，与 ComfyUI 装载/逐出策略的对标见 reports/engine-core/comfyui-loading-comparison.md）：
家族声明的 `budget_peak_mib`/`budget_by_quant` 只是**预估提醒**（`budget_advisory`：预估 > 可用
时落 `session.info`，**不是门槛**——静态阈值看不见其他进程占用、分辨率驱动的激活需求与碎片
状态），执法交给运行时现实：`fragmentation_guard`（进程内缓存块超总可用 25% 就把段交还 OS，
ComfyUI `soft_empty_cache` 同口径）+ `run_guarded`（CUDA OOM = `vram_oom` 结构化诊断 + 完整
卸载，ComfyUI `unload_all_models` 同口径、不重试）+ 驻留自动降级（`keep_role`）。

M21（性能对标）补两条口径，都是"装载/驻留政策"，不改任何数值路径：
  · **逐阶段墙钟**：阶段快照带时间戳（`t`，相对会话起点），`stage_seconds()` 差分出每阶段秒数
    —— 出图的秒数账从此不靠推断（`reports/spike/zimage_t2i/*.json` 里 10 s 的非计算成本要能逐段落到名字上）；
  · **角色驻留**：条件塔编完按家族声明落地（`keep_role`）——留在卡上（`vram`）/ 落 CPU 常驻
    （`cpu`，pinned 上传）/ 直接卸（`off` = 旧行为）。余量不足自动降级，装载次数记进
    `load_counts`（"每发重读磁盘"这件事从此有证据，也有反证）。
池政策：`release_role` 不再 `empty_cache()`（每发重建 CUDA 段 = 采样期 reserved 涨到 2x、
free 归 0 的源头），改为**一发收尾**由 `settle()` 统一交还（`engine/image.py` 的 `finally`）。
"""
import gc
import os
import sys
import time

import torch

from neolab.families.base import EngineError
from neolab.quant.size import estimate_resident_bytes

# 驻留档（家族声明 `FamilySpec.te_residency` 的词表，会话按余量自动降级）
RESIDENCY_VRAM = "vram"
RESIDENCY_CPU = "cpu"
RESIDENCY_OFF = "off"
RESIDENCY_MODES = (RESIDENCY_VRAM, RESIDENCY_CPU, RESIDENCY_OFF)
# 留在卡上要给采样期留的余量（激活 + 峰值 + CUDA 段取整；实测 Windows 段取整 2~3.7x）
RESIDENCY_MARGIN_MIB = 1024

# 宿主内存紧阈值（MiB）：可用物理低于此，cpu 常驻降 off（2026-12-23 实测：Strata 工作集
# 不还 + CPU 常驻副本 → 宿主只剩 ~1.5 GiB，批量第二发踩溢页 step 翻倍、第三发直接
# vram_oom；换一次磁盘重读换头寸划算）。读不到 = 不判（同 D4 口径）。
HOST_CPU_PARK_MIN_MIB = 4096

# 块级流式装载档（`dit_load_mode` / `te_load_mode` 落 session.info → metrics）：
#   "resident"     = 整副驻卡（快路，常规显存够时的默认）；
#   "block_stream" = 块留宿主内存、前向逐块上卡/归还（显存不足时的自动降档，峰值≈单块+激活）。
# 降档是**显式落账**的（不静默）：实际走了哪档写进 info，与 `dit_residency` 的政策/落档分离同构。
STREAM_RESIDENT = "resident"
STREAM_BLOCK = "block_stream"
# 降档判据的余量（MiB）：估常驻 + 余量 > 可用显存 → 流式。余量覆盖激活（随分辨率变）+ 常驻小块
# （入口/出口/时间路）+ CUDA 段取整。**初值待实测标定**（reports 的流式验收要回填）：偏小→小卡仍
# OOM，偏大→中卡无谓降档变慢。判据偏保守（宁可早流式：流式只慢不 OOM，反之家 OOM）。
STREAM_MARGIN_MIB = 3072

# 宿主 RAM 准入（plan §9 Phase 2 / D4 两轴版，2026-12-23 修；底线借 FreeVideo
# host_margin = max(4 GiB, 5%×总量)）：模型装载期物化进宿主 RAM（pageable 副本 + pin）。
# 两轴两语义：
#   · 物理轴 = 慢 advisory，永不拒：可用物理 < 模型字节 = pageable 放不下 → OS 用页文件
#     兜底，溢页变慢但跑得通（物理空闲不是失败的理由，只落 paged 账）；
#     ≥ 模型字节但 < 模型字节 + 底线 = 紧（挤系统余量）→ 只落账。
#   · commit 轴 = 硬底（D4）：commit 空闲 < 模型字节 = 真放不下（连提交都不够）→
#     `host_ram_insufficient` 显式失败，不静默 OOM（pin 超预算退 pageable 是 Phase 1
#     的优雅降级；连 commit 都放不下才显式失败）。
HOST_FLOOR_MIN_MIB = 4096
HOST_FLOOR_PCT = 0.05

# 条件缓存上限（条）：家族声明 `condition_cache_key` 钩子才启用（z_image 实测命中省 ~0.77 s/发
# 的 TE 升回/编码/安置整段）。条目住宿主内存（MB 级），LRU 逐出最旧；换模型集 / 整卸即清空。
COND_CACHE_CAP = 4


def _sim_cap_int(value, source):
    """模拟显存容量值归一：int 直通、str 按整数 MiB 解析；非法值显式失败（与 env 同口径）。

    `source` 只进错误消息（`NEO_VRAM_SIM_MIB` / `--sim-vram-mib`）：两个来源共用同一套
    校验与失败口径，不造第二套词表。
    """
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise EngineError("residency_unsupported", f"{source}={value!r} 不是整数 MiB")
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except ValueError:
        raise EngineError("residency_unsupported", f"{source}={value!r} 不是整数 MiB") from None


# ---- 闲置让卡（serve 弹性，FreeVideo §4 同形；plan §4.7 落点） ----
# 让卡判据的常量（FreeVideo keep.py 同值借来，标定后可改）：
#   OTHER_GROWTH_MIB = 512  —— 别家在卡上拿走的字节阈值（闲置引擎不分配，卡上的增长归别家）。
#   PLATEAU_S / CAP_S = 3.0 / 20.0 —— 让完必实测（await_released_gpu 口径）：空闲读数
#   停止上涨 3 s（别家扣着）或 20 s 封顶即放弃、按最新读数落账，永不虚构。
#   LEDGER_CAP = 20 —— 让卡账保留最近 20 条（FreeVideo 同数）。
YIELD_OTHER_GROWTH_MIB = 512
YIELD_PLATEAU_S = 3.0
YIELD_CAP_S = 20.0
YIELD_LEDGER_CAP = 20
# 驻留流水账帽子：装载/升回/落档/卸除/流式决策/重夹/让卡逐条落账、跨 unload 存活，
# 保留最近 RESIDENCY_LOG_CAP 条（监控页「驻留流水」与事后分析的数据源）。
RESIDENCY_LOG_CAP = 100
# stderr 账前缀与 perflog.PREFIX 同形 —— session 不 import perflog（鸭子口径见 self.perf 注）。
_YIELD_LOG_PREFIX = "[neolab]"


def _safe_read(reader):
    """读数一次：抛异常 / 回 None / 回非数 = None（读不到不猜，与让卡三纪律同口径）。"""
    try:
        value = reader()
    except Exception:                          # noqa: BLE001 - 读数尽力而为，不拦让卡
        return None
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def yield_trigger(*, readable: bool, idle_seconds: float, idle_limit_s: float,
                  baseline_free_mib, current_free_mib, other_growth_mib: int,
                  ram_available_mib, ram_floor_mib: int):
    """闲置让卡判据（FreeVideo §4.3 同序，纯函数无 IO —— Tier A 可测）。

    两轴命名一律 **vram / ram**（2026-12-16）：显存轴叫 vram、内存轴叫 ram，
    不再混用 host / 「内存」/「显存」多套词 —— 混词是实测里最容易看错的地方。

    顺序 = 严重度，命中即让（返回原因词表）：
      gpu_unreadable   —— 读不到就放（**无读数不持有**，三纪律之一）；
      idle             —— 持有超时（`idle_limit_s <= 0` = 不看闲置，只按压力让，
                         FreeVideo keeps_idle 式）；
      other_program_gpu—— 别家拿走的**显存**增长 ≥ 阈值（baseline 在持有开始时刻取，
                         三纪律之二；闲置引擎不分配，所以卡上的下降是别家的）；
      ram_low          —— **内存**可用跌破底线（借 host_margin 口径）。
    全不命中 = 继续持有（None）。读数缺失（None）= 该条不判，不猜不误让。
    """
    if not readable:
        return "gpu_unreadable"
    if idle_limit_s > 0 and idle_seconds >= idle_limit_s:
        return "idle"
    if (baseline_free_mib is not None and current_free_mib is not None
            and baseline_free_mib - current_free_mib >= other_growth_mib):
        return "other_program_gpu"
    if ram_available_mib is not None and ram_available_mib < ram_floor_mib:
        return "ram_low"
    return None


class EngineSession:
    def __init__(self, device="cuda", dtype=torch.bfloat16, cache=True, sim_vram_mib=None):
        self.device, self.dtype, self.cache = device, dtype, cache
        # 显式模拟显存容量（CLI `--sim-vram-mib` 参数化）：优先级 = 显式参数 > env > 未设。
        # 构造期即归一（非法值与 env 同口径显式失败）；None = 跟随 env（既往行为逐位不变）。
        self.sim_vram_mib = None if sim_vram_mib is None else _sim_cap_int(sim_vram_mib,
                                                                            "--sim-vram-mib")
        self.assets = None
        self.key = None
        self.info = {}
        self.t0 = time.perf_counter()
        self.cond_cache = {}
        # 当前作业的 stderr 计时账（api 侧注入；None = 策略/资源行不落）。
        # 串行队列一发一账：作业开始覆盖、作业间不残留。鸭子类型，不 import perflog。
        self.perf = None
        # 让卡账（serve 弹性）：每条 {at, reason, demoted, seconds} + 两轴读数
        #   显存 vram_freed_mib / vram_free_mib_after / vram_recovered
        #   内存 ram_freed_mib / ram_free_mib_after / ram_recovered
        # 轴名一律 vram / ram（不混用 host 与「内存/显存」多套词）。
        # **跨 unload 存活**（unload 清 info，让卡账不清——「为什么放了卡」是事后要能对账的），
        # 保留最近 YIELD_LEDGER_CAP 条。
        self.yield_ledger: list = []
        # 驻留流水账：每条 {t, at, event, role?, ...}，t = 会话起算秒、at = 墙钟秒
        # （与让卡账同口径）。事件 = load（磁盘装载，带文件 GiB 与流式档）/ promote（升回）/
        # keep（落档）/ release（卸除）/ stream（流式档决策）/ rebalance（partial K/N 重夹）/
        # yield（让卡）。**跨 unload 存活**（与让卡账同纪律：挂 self 不挂 info），
        # 保留最近 RESIDENCY_LOG_CAP 条。
        self.residency_log: list = []


    def cuda(self):
        return self.device.startswith("cuda") and torch.cuda.is_available()

    # 验证用模拟旋钮（不进请求契约）：`NEO_VRAM_SIM_MIB` = 模拟总显存（MiB），
    # CLI 显式参数 `--sim-vram-mib` 同义且优先（优先级 = 显式参数 > env > 未设）。
    # 门禁 / advisory / 驻留降级 / 池交还的决策端全读下面三个钳制过的读数，24G 卡
    # 由此走 16G/12G 小卡的**决策路径**（降档判据、partial K、池交还阈值都按小卡算）。
    # 口径 = used 守恒：钳制后 free = cap − (真实 total − 真实 free)，下限 0——同一份
    # 占用放到小卡上的剩余，与小卡真机一致。**只模拟决策，不模拟物理**：分配仍落在
    # 真卡上（不产生小卡真机的 OOM / WDDM 溢页），用于"门禁会选哪档、那档多快"的对照。
    # 未设 / cap >= 真实 total = 不钳制。非法值显式失败，不静默忽略。
    def _sim_vram_cap_mib(self):
        if self.sim_vram_mib is not None:
            return self.sim_vram_mib            # 显式参数赢（构造期已归一）
        env = os.environ.get("NEO_VRAM_SIM_MIB")
        if env is None:
            return None
        return _sim_cap_int(env, "NEO_VRAM_SIM_MIB")

    def sim_vram_state(self):
        """模拟旋钮的有效状态（`neolab plan` / 诊断输出用）：`cap_mib` = 生效容量
        （None = 不钳制），`source` = param（显式参数）/ env（环境变量）/ unset（都没设）。
        env 非法值与探测端同口径显式失败（不静默当未设）。"""
        if self.sim_vram_mib is not None:
            return {"cap_mib": self.sim_vram_mib, "source": "param"}
        env = os.environ.get("NEO_VRAM_SIM_MIB")
        if env is None:
            return {"cap_mib": None, "source": "unset"}
        return {"cap_mib": _sim_cap_int(env, "NEO_VRAM_SIM_MIB"), "source": "env"}

    def _clamp_vram_mib(self, total_mib, free_mib):
        cap = self._sim_vram_cap_mib()
        if cap is None or cap >= total_mib:
            return total_mib, free_mib
        used = max(0, total_mib - free_mib)
        return cap, max(0, cap - used)

    def free_vram_mib(self):
        if not self.cuda():
            return 0
        free, total = torch.cuda.mem_get_info()
        return self._clamp_vram_mib(total // 2**20, free // 2**20)[1]

    def cache_key(self, spec, paths, options=None):
        """会话缓存键：装载产物由 (家族, device/dtype, 权重路径集, 请求档, LoRA) 共同决定。

        少一项就会跨请求复用错权重：`quant`/`attn` 改变装载出来的模型，`dtype` 改变所有常驻
        张量，LoRA 改变权重本身 —— 只按 (家族, 路径) 建键时，换了 quant/attn 的第二发请求
        会直接复用上一发装载好的模型（P2 修的正是这条）。`plato_key` 改变条件角色装的是
        哪座塔（donor 投影塔 vs 目标塔）—— 不进键则 plato 请求会复用上一发的目标塔资产
        （静默走错生产路，且 embeds 缓存身份对不上）。
        """
        opts = dict(options or {})
        lora = tuple(sorted(
            (str(s.get("path") if isinstance(s, dict) else s),
             float(s.get("strength", 1.0)) if isinstance(s, dict) else 1.0)
            for s in (opts.get("lora") or [])))
        return (spec.id, str(self.device), str(self.dtype),
                tuple(sorted((r, str(p)) for r, p in paths.items())),
                str(opts.get("quant", "")), str(opts.get("attn", "")), lora,
                str(opts.get("plato_key", "")))

    def cond_cache_get(self, key):
        """条件缓存读取（LRU：命中即移到队尾 = 最近使用）。返回缓存的条件 dict 或 None。

        键的正确性由家族钩子负责（`FamilySpec.condition_cache_key`）；会话只保管条目，
        不猜键形。张量在条目里住宿主内存（入缓存时由阶段机搬下去），命中后由阶段机升回。
        """
        if key not in self.cond_cache:
            return None
        entry = self.cond_cache.pop(key)
        self.cond_cache[key] = entry
        return entry

    def cond_cache_put(self, key, cond):
        """条件缓存写入（LRU 上限 `COND_CACHE_CAP`，超员逐出最旧一条）。"""
        self.cond_cache[key] = cond
        while len(self.cond_cache) > COND_CACHE_CAP:
            self.cond_cache.pop(next(iter(self.cond_cache)))

    def probe_vram(self):
        """实时显存账（动态感知口径的唯一真源）：驱动空闲 + 进程内缓存块 + allocated/reserved。

        缓存块 = reserved − allocated：本进程持有但没在用的 CUDA 段，进程内可复用 ——
        `empty_cache()` 能把它们交还 OS，所以对"这发放不放得下"而言与驱动空闲同权重
        （ComfyUI `get_free_memory` 同口径，`comfy/model_management.py`）。
        """
        if not self.cuda():
            return {"cuda": False, "driver_free_mib": 0, "cache_blocks_mib": 0, "usable_mib": 0,
                    "allocated_mib": 0, "reserved_mib": 0, "total_mib": 0}
        driver_free, total = torch.cuda.mem_get_info(self.device)
        allocated = torch.cuda.memory_allocated(self.device)
        reserved = torch.cuda.memory_reserved(self.device)
        mib = lambda v: int(v // 2**20)
        cache = mib(reserved - allocated)
        total_mib, free_mib = self._clamp_vram_mib(mib(total), mib(driver_free))
        return {"cuda": True, "driver_free_mib": free_mib, "total_mib": total_mib,
                "allocated_mib": mib(allocated), "reserved_mib": mib(reserved),
                "cache_blocks_mib": cache, "usable_mib": free_mib + cache}

    def budget_advisory(self, spec, options=None):
        """显存预算**预估提醒**（原 `check_budget` 门槛已降级：不是门槛，永不拒绝）。

        预估口径按档取：`budget_by_quant[quant]`（该档开窗实测峰），缺档回退
        `budget_peak_mib` 标量；家族钩子 `budget_transient_mib(options)` 再加**形状感知
        瞬态项**（激活随分辨率/帧数变，ComfyUI `estimate_memory` 同概念）：预估 = 档基准 +
        瞬态项，钩子缺席/None = 0（档基准自足）。钩子的形状输入走 options 的
        width/height/frames（出图/出片两侧核心都已注入；预装载路径无形状 = 0）。
        可用口径 = 驱动空闲 + 进程内缓存块（缓存块本进程可复用，ComfyUI `get_free_memory`
        同账）。预估 > 可用时落 `info["budget_advisory"]`，**每会话只落一次**：分阶段装载的
        中途时刻是"自家驻留峰值"，空闲天然低于预估，逐次比会误报（旧门槛只在首装执法的
        同款理由）。probe 每次刷新进 `info["budget_probe"]`。

        执法语义已移交运行期：显存不够不再是装载前拒绝，而是 CUDA OOM 由 `run_guarded`
        落诊断 + 完整卸载（`vram_oom`）。提醒给 Studio/向导做"这族这档大概率跑不动"的
        预判展示，不拦请求。
        """
        if not self.cuda():
            return None
        probe = self.probe_vram()
        self.info["budget_probe"] = probe
        opts = options or {}
        tier = str(opts.get("quant") or "")
        base = int((getattr(spec, "budget_by_quant", None) or {}).get(
            tier, spec.budget_peak_mib))
        transient = 0
        hook = getattr(spec, "budget_transient_mib", None)
        if callable(hook):
            declared = hook(opts)
            transient = int(declared) if declared else 0
        predicted = base + transient
        result = {"tier": tier, "predicted_peak_mib": predicted,
                  "base_peak_mib": base, "transient_mib": transient,
                  "shape": {k: opts[k] for k in ("width", "height", "frames") if k in opts},
                  "usable_mib": probe["usable_mib"], "driver_free_mib": probe["driver_free_mib"],
                  "over_mib": predicted - probe["usable_mib"]}
        if self.perf is not None:
            # 预估 vs 可用当场落一行（`over_mib` > 0 = 这族这档大概率跑不动的预判素材）
            self.perf.strategy("budget", tier=result["tier"],
                               predicted_mib=result["predicted_peak_mib"],
                               usable_mib=result["usable_mib"], over_mib=result["over_mib"])
        if not self.info.get("budget_advised"):
            self.info["budget_advised"] = True
            if result["over_mib"] > 0:
                self.info["budget_advisory"] = result
        return result

    def plan_decisions(self, spec, paths, options=None):
        """容量决策预览（`neolab plan` 的执法面）：跑装载期**同一套**决策函数，逐条给理由。

        与 `budget_advisory` 同口径：**只预测、不拦请求、不改政策**；不装载、不生成。
        决策函数与装载期同源（`budget_advisory` / `_decide_stream_mode` /
        `_residency_budget_mib` / `keep_role` 的余量判据），读数经模拟旋钮钳制
        （`sim_vram_state` 的 cap：显式参数 > env > 未设）。partial 的 K（常驻块数）
        由家族控制器在装载期定，这里只给核心侧的预算输入（`partial_budget_mib`）。
        """
        opts = dict(options or {})
        tier = str(opts.get("quant") or "int8")
        probe = self.probe_vram()
        out = {"sim": self.sim_vram_state(), "probe": probe,
               "margins": {"stream_default_mib": STREAM_MARGIN_MIB,
                           "residency_mib": RESIDENCY_MARGIN_MIB},
               "budget": self.budget_advisory(spec, opts)}
        out["roles"] = {}
        for role in getattr(spec, "stream_roles", ()):
            path = paths.get(role)
            if not path:
                continue
            margin = self._role_margin_mib(spec, opts, role)
            mode = self._decide_stream_mode(role, path, tier, margin)
            rec = self.info.get("stream_decisions", {}).get(role, {})
            est, usable = rec.get("est_mib"), rec.get("usable_mib")
            # 宿主 RAM 准入预览（enforce=False：只给 advisory/硬底判断，绝不抬错——plan 是预览）
            host = self._host_ram_check(est, role, enforce=False)
            entry = {"margin_mib": margin, "mode": mode, "source": rec.get("source"),
                     "est_resident_mib": est, "usable_mib": usable}
            if host:
                entry["host_ram"] = host
            if mode == STREAM_BLOCK:
                # 流式档的 partial 预算（K 的装载期输入；K 本身住家族控制器）
                entry["partial_budget_mib"] = self._residency_budget_mib(spec, options, role)
            if rec.get("source") == "auto":
                verdict = "<=" if mode == STREAM_RESIDENT else ">"
                entry["reason"] = (f"est {est} + margin {margin} {verdict} usable {usable}"
                                   f" -> {mode}")
            else:
                entry["reason"] = f"判据来源 {rec.get('source')}（非自动判定）-> {mode}"
            out["roles"][role] = entry
        out["residency"] = self._plan_residency(spec, paths, opts, probe)
        return out

    def _plan_residency(self, spec, paths, opts, probe):
        """keep_role 档预测：安置调用点与 `StageRunner` 同口径（角色名全住家族声明，R1）。

        want 档 = 请求位覆盖 > 家族声明（与 pipeline 的落档取值同序）；预测按冷启动
        安置判 —— `_keep_role_impl` 的余量门控只对"要搬张量"（CPU 升回）生效，首发
        驻卡是零分配档。`room_mib` / `need_mib` 是复用时升回档的参考账
        （room = 可用 − `RESIDENCY_MARGIN_MIB`，need = header 估算常驻）。
        """
        tier = str(opts.get("quant") or "int8")
        usable = probe.get("usable_mib") or 0
        room = max(0, usable - RESIDENCY_MARGIN_MIB) if self.cuda() else None
        plans = []
        if getattr(spec, "te_unload_after_condition", False):
            plans.append((getattr(spec, "release_role_after_condition", ""),
                          str(opts.get("residency")
                              or getattr(spec, "te_residency", "off") or "off")))
        for role in getattr(spec, "offload_after_condition", ()):
            plans.append((role, RESIDENCY_CPU))
        if getattr(spec, "unload_dit_before_decode", False):
            plans.append((getattr(spec, "release_role_before_decode", ""),
                          str(opts.get("dit_residency")
                              or getattr(spec, "dit_residency", "off") or "off")))
        out = {}
        for role, want in plans:
            if not role:
                continue
            need = None
            path = paths.get(role)
            if path:
                try:
                    need = estimate_resident_bytes(path, tier) // 2**20
                except (OSError, ValueError, KeyError, TypeError):
                    need = None        # 估不出（缺件/坏 header）：预测照给，need 留 None
            if want == RESIDENCY_VRAM:
                predicted, reason = RESIDENCY_VRAM, (
                    "首发驻卡零分配档；复用时余量不足自动降 cpu（room/need 为升回档参考账）")
            elif want == RESIDENCY_CPU:
                predicted, reason = RESIDENCY_CPU, "cpu 常驻（权重落不了 CPU 才整发回滚 off）"
            else:
                predicted, reason = RESIDENCY_OFF, "off = 当场卸（家族出厂政策）"
            out[role] = {"want": want, "predicted": predicted, "reason": reason,
                         "room_mib": room, "need_mib": need}
        return out

    def fragmentation_guard(self, note="", threshold=0.25):
        """阶段边界碎片守卫（ComfyUI `free_memory` → `soft_empty_cache` 同口径）。

        进程内缓存块（reserved − allocated）超过 `threshold` × 总可用（驱动空闲 + 缓存块）
        时 `empty_cache()` 把段交还 OS，之后按需重新 malloc。为什么需要：大模型卸载后池里
        留的是按旧权重形状切的大段，下一个模型要的是一批形状完全不同的段，池直接满足不了
        → `cudaFree`+`cudaMalloc` 慢路径且 reserved 顶过 allocated（不守卫的实测：TE 卸完
        装 DiT，reserved 峰 16692 vs allocated 13146 MiB，16G 卡必 OOM）。阈值门控与
        `trim_pool` 同理：清不是免费的（重建段有分配成本），碎片不到 25% 不清。返回是否真清了。
        """
        if not self.cuda():
            return False
        probe = self.probe_vram()
        total_free = probe["driver_free_mib"] + probe["cache_blocks_mib"]
        if total_free and probe["cache_blocks_mib"] > threshold * total_free:
            gc.collect()
            torch.cuda.empty_cache()
            self.info["fragment_guards"] = int(self.info.get("fragment_guards", 0)) + 1
            self.info.setdefault("fragment_guard_log", []).append({"note": note, **probe})
            if self.perf is not None:
                # 真触发才落行：阈值没到的边界不落（"没清池"的边界落行是噪音）
                self.perf.strategy("fragment_guard", note=note or None,
                                   cache_blocks_mib=probe["cache_blocks_mib"],
                                   usable_mib=probe["usable_mib"])
            return True
        return False

    def run_guarded(self, fn, context, **extra):
        """运行期显存兜底（ComfyUI `execution.py` 的 OOM 处理同口径：落账 + 完整卸载，**不重试**）。

        预门槛降级为预估提醒后，执法全在这里：CUDA OOM = probe + 显存账尾部落 `details` →
        完整 `unload()`（含清池，下一发拿干净卡）→ `vram_oom` 结构化失败。已结构化的
        `EngineError` 原样穿透；非 OOM 的 `RuntimeError` 原样穿透（把别的 CUDA 错当 OOM
        会吞掉真故障）。已知边缘：采样期 OOM 时 `StageRunner.sampling` 的 `finally` 卸 LoRA
        可能在已卸资产上二次抛错 —— 无 LoRA 的常规路径不受影响。
        """
        try:
            return fn()
        except EngineError:
            raise
        except RuntimeError as exc:
            oom = isinstance(exc, torch.cuda.OutOfMemoryError) \
                or "out of memory" in str(exc).lower()
            if not oom:
                raise
            details = {"context": context, "probe": self.probe_vram(),
                       "oom_message": str(exc)[:500], **extra}
            summary = self._memory_summary_tail()
            if summary:
                details["memory_summary_tail"] = summary
            self.unload()
            raise EngineError("vram_oom", f"显存耗尽（{context}）：{exc}", details=details) from exc

    def _memory_summary_tail(self, lines=30):
        """`torch.cuda.memory_summary` 尾部（OOM 诊断素材：逐段/逐块的分配分布）。

        尽力而为：账本本身取不到时不挡 OOM 主错路（details 里仍有 probe + oom_message）。
        """
        try:
            text = torch.cuda.memory_summary(self.device, abbreviated=True)
        except Exception:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    def _role_margin_mib(self, spec, options, role):
        """单角色的流式余量：家族钩子 `stream_margin_mib(role, options)` 声明值替换核心默认
        （`STREAM_MARGIN_MIB`）；钩子缺席/None = 核心默认。装载决策与 `plan_decisions` 预览
        共用这一份（判据单一真源，预览不与装载期漂移）。"""
        margin = STREAM_MARGIN_MIB
        hook = getattr(spec, "stream_margin_mib", None)
        if callable(hook):
            declared = hook(role, options or {})
            if declared is not None:
                margin = int(declared)
        return margin

    def _decide_stream_mode(self, role, path, tier, margin=STREAM_MARGIN_MIB):
        """单角色流式档判定（自动降档，家族中立）：常驻体积 + 余量 > 可用显存 → block_stream。

        `NEO_<ROLE>_STREAM`（如 NEO_DIT_STREAM / NEO_TE_STREAM）= 1 强制流式、0 强制驻卡，
        未设 = 自动（验证逐位对账与小卡模拟用，不进请求契约）。估不出体积（缺件/坏 header）
        或 CPU 会话 → 驻卡（旧行为，流式对无卡会话无意义）。判据偏保守：早流式只慢不 OOM。
        `margin` 由 `_streaming_options` 按家族钩子取（足迹感知的余量住家族声明）。
        """
        env = os.environ.get(f"NEO_{role.upper()}_STREAM")
        if env == "1":
            return self._record_stream_decision(role, STREAM_BLOCK, margin, source="env")
        if env == "0":
            return self._record_stream_decision(role, STREAM_RESIDENT, margin, source="env")
        if not self.cuda():
            return self._record_stream_decision(role, STREAM_RESIDENT, margin, source="no-cuda")
        try:
            est_mib = estimate_resident_bytes(path, tier) // (2 ** 20)
        except (OSError, ValueError, KeyError, TypeError):
            return self._record_stream_decision(role, STREAM_RESIDENT, margin, source="est-failed")
        usable_mib = self.probe_vram()["usable_mib"]
        mode = STREAM_BLOCK if est_mib + margin > usable_mib else STREAM_RESIDENT
        return self._record_stream_decision(role, mode, margin, source="auto",
                                            est_mib=est_mib, usable_mib=usable_mib)

    def _record_stream_decision(self, role, mode, margin=STREAM_MARGIN_MIB, source="auto",
                                est_mib=None, usable_mib=None):
        """流式档判定落账 + 策略行（`_decide_stream_mode` 的每个分支都从这里走）。

        账落 `info["stream_decisions"][role]`（与 `<role>_load_mode` 同构、metrics 可读）；
        策略行把**判据的数**带上：估常驻 `est_mib` + 余量 `margin_mib` vs 可用 `usable_mib`，
        以及判据来源 `source`（env 强制 / 自动 / 无卡 / 估不出）。返回 mode 本身。
        """
        self.info.setdefault("stream_decisions", {})[role] = {
            "mode": mode, "source": source, "margin_mib": margin,
            "est_mib": est_mib, "usable_mib": usable_mib}
        if self.perf is not None:
            self.perf.strategy("load_mode", role=role, mode=mode, source=source,
                               margin_mib=margin, est_mib=est_mib, usable_mib=usable_mib)
        return mode

    def _residency_budget_mib(self, spec, options, role):
        """流式角色的权重预算（partial residency 用）：可用显存 − 家族余量钩子。

        与 `_decide_stream_mode` 同一 margin 口径（钩子缺席回核心默认）：margin 已经含
        激活瞬态 + 头寸，所以预算只覆盖权重（root + 常驻块）。预算缺失/非 CUDA = 0
        （家族保守全流，旧行为）。

        `NEO_<ROLE>_RESIDENT_BUDGET_MIB`（如 NEO_DIT_RESIDENT_BUDGET_MIB）= 验证用强制
        预算（整数 MiB），覆盖自动计算值——与 `NEO_DIT_STREAM` 同一验证口径，不进请求
        契约；用于"门禁若放行 K 会怎样"的对照实验与逐位对账。非法值显式失败，不静默忽略。
        """
        if not self.cuda():
            return 0
        env = os.environ.get(f"NEO_{role.upper()}_RESIDENT_BUDGET_MIB")
        if env is not None:
            try:
                return max(0, int(env))
            except ValueError:
                raise EngineError(
                    "residency_unsupported",
                    f"NEO_{role.upper()}_RESIDENT_BUDGET_MIB={env!r} 不是整数 MiB")
        margin = self._role_margin_mib(spec, options, role)
        return max(0, self.probe_vram()["usable_mib"] - margin)

    def _host_ram_snapshot(self):
        """宿主内存读数（物理空闲 / commit 空闲 / 总物理，MiB）——复用 `read_pin_limits`
        （与 pin 预算同源；nonlocal 顺带读到但此处不用）。读不到 = None（不阻断，同 pin 口径：
        读数缺失不是拒绝的理由）。"""
        try:
            from neolab.core.vram_telemetry import read_pin_limits
            lim = read_pin_limits()
            return {"physical_free_mib": lim.physical_free_mib,
                    "commit_free_mib": lim.commit_free_mib,
                    "total_physical_mib": lim.total_physical_mib}
        except Exception:                      # noqa: BLE001 - 宿主读数尽力而为，读不到不拦
            return None

    def _host_ram_check(self, est_mib, role, enforce=False):
        """宿主 RAM 准入（plan §9 Phase 2 / D4 两轴版）：物理空闲 = 慢 advisory，commit 空闲 = 硬底。

        判据（`est_mib` = 该角色常驻字节，与流式判定同源 `estimate_resident_bytes`）：
          · 物理轴（advisory，永不拒）：可用物理 < est_mib = pageable 放不下 → OS 页文件
            兜底、溢页变慢但跑得通（2026-12-23 修：物理空闲不是失败的理由，只落 paged 账）；
            可用物理 ≥ est_mib 但 < est_mib + 底线 = 紧（挤系统余量，会溢页/变慢）→ 只落账。
          · commit 轴（硬底）：commit 空闲 < est_mib = 真放不下（连提交都不够）→
            `host_ram_insufficient` 显式失败（D4「不静默 OOM」；enforce=False 的预览路径
            不抬，只落账）。commit 读不到 = 硬底不判（不猜，同 pin 口径）。
        判据输入落 `stream_decisions[role]`（host_physical_free_mib / host_commit_free_mib /
        host_floor_mib / host_headroom_mib / host_tight / host_paged / host_fail），
        与流式判据同账（plan「判据与输入落 stream_decisions」）。
        """
        snap = self._host_ram_snapshot()
        if snap is None or snap.get("physical_free_mib") is None or est_mib is None:
            return None                          # 宿主/体积读不到 = 不阻断
        phys = int(snap["physical_free_mib"])
        commit = snap.get("commit_free_mib")
        commit = int(commit) if commit is not None else None
        total = int(snap.get("total_physical_mib") or 0)
        floor = max(HOST_FLOOR_MIN_MIB, int(HOST_FLOOR_PCT * total)) if total else HOST_FLOOR_MIN_MIB
        est_mib = int(est_mib)
        headroom = phys - est_mib
        paged = phys < est_mib                            # 物理短 → 页文件兜底（慢而不拒）
        tight = headroom < floor
        fail = commit is not None and commit < est_mib   # commit 尽 = 真放不下（硬底）
        rec = self.info.setdefault("stream_decisions", {}).get(role)
        if rec is not None:
            rec.update({"host_physical_free_mib": phys, "host_commit_free_mib": commit,
                        "host_floor_mib": floor, "host_headroom_mib": headroom,
                        "host_tight": tight, "host_paged": paged, "host_fail": fail})
        if fail:
            if self.perf is not None:
                self.perf.strategy("host_ram", role=role, physical_free_mib=phys,
                                   commit_free_mib=commit, est_mib=est_mib, floor_mib=floor,
                                   headroom_mib=headroom, fail=True)
            if enforce:
                raise EngineError(
                    "host_ram_insufficient",
                    f"宿主 commit 内存不足：{role} 装载需可提交 ~{est_mib} MiB，当前 commit 仅 "
                    f"{commit} MiB 空闲（物理空闲 {phys} MiB / 总 {total or '?'} MiB / "
                    f"底线 {floor} MiB）。D4 硬底：commit 尽 = 真放不下，不静默 OOM——"
                    f"先释放宿主内存（关大进程 / 等 Strata 还 RAM / 卸引擎常驻会话）。"
                    f"（物理空闲低只会溢页变慢，不再拦路。）",
                    details={"role": role, "est_mib": est_mib, "physical_free_mib": phys,
                             "commit_free_mib": commit, "total_physical_mib": total,
                             "floor_mib": floor})
            return {"fail": True, "paged": paged, "tight": tight,
                    "physical_free_mib": phys, "commit_free_mib": commit, "est_mib": est_mib}
        if (paged or tight) and self.perf is not None:
            # 物理短只溢页变慢、紧只挤系统余量——都不拒：落策略行给 Studio/向导预判
            self.perf.strategy("host_ram", role=role, physical_free_mib=phys,
                               commit_free_mib=commit, est_mib=est_mib, floor_mib=floor,
                               headroom_mib=headroom, paged=paged, tight=tight)
        return {"fail": False, "paged": paged, "tight": tight,
                "physical_free_mib": phys, "commit_free_mib": commit, "est_mib": est_mib}

    def _host_ram_gate(self, est_mib, role):
        """D4 硬底入口闸（预览判读 → 让卡复测 → commit 硬底显式失败）。

        两轴语义（2026-12-23）：物理短（paged）只溢页变慢、不拒——但会话有驻留角色时
        仍先让一次卡（阶梯落 off + 全放，两轴实测，reason=host_ram_gate 落让卡账）
        给本次装载腾余量，再复测落账；commit 尽（真放不下）→ 让卡复测仍不足才
        `host_ram_insufficient` 显式失败（不静默 OOM）。无驻留角色不让卡白等。
        """
        gate = self._host_ram_check(est_mib, role, enforce=False)
        if gate is None or not (gate.get("fail") or gate.get("paged")):
            return
        if list((self.info.get("residency") or {}).keys()):
            self.yield_release("host_ram_gate")
        self._host_ram_check(est_mib, role, enforce=True)

    def _streaming_options(self, spec, options, paths, missing):
        """装载前给本次要装的角色定流式档，返回带 `<role>_streaming` 位的新 options。

        只对本次 `missing`（真要装）∩ 家族声明的 `stream_roles`（可流式角色集，住家族声明——
        核心不写角色字面量）决策。落档写 `self.info["<role>_load_mode"]`（metrics 可读，与
        `dit_residency` 落账同构）。原 options 不改（cache_key 已用它算过，流式位不进缓存键）。

        流式档额外落 `<role>_resident_budget_mib`（可用 − 余量）：家族可据此做
        partial residency（常驻前缀 K/N，余块流式）；不消费该键的家族行为不变。
        """
        opts = dict(options or {})
        tier = str(opts.get("quant", "int8"))
        streamed = self.info.setdefault("streamed", {})
        for role in getattr(spec, "stream_roles", ()):
            if role not in missing or role not in paths:
                continue
            margin = self._role_margin_mib(spec, opts, role)
            mode = self._decide_stream_mode(role, paths[role], tier, margin)
            # 宿主 RAM 准入（Phase 2 / D4 两轴）：装载期物化要模型 pageable 副本住宿主。
            # 物理空闲低 = 页文件兜底溢页变慢（advisory 只落账）；commit 尽 = 真放不下 →
            # host_ram_insufficient 显式失败（不静默 OOM）；紧 = advisory 只落账。est 与流式
            # 判定同源（estimate_resident_bytes）；env/no-cuda 档 est 缺席时补算一次。
            est = (self.info.get("stream_decisions", {}).get(role) or {}).get("est_mib")
            if est is None:
                try:
                    est = estimate_resident_bytes(paths[role], tier) // (2 ** 20)
                except (OSError, ValueError, KeyError, TypeError):
                    est = None
            self._host_ram_gate(est, role)
            opts[f"{role}_streaming"] = mode == STREAM_BLOCK
            if mode == STREAM_BLOCK:
                opts[f"{role}_resident_budget_mib"] = self._residency_budget_mib(
                    spec, options, role)
            self.info[f"{role}_load_mode"] = mode
            # 流式档标记：驻留政策（keep_role / promote_roles）对它是另一套语义——
            # 块组本来就住宿主内存、hook 逐发搬运，整副搬卡/搬内存都是错的（见两处注释）。
            streamed[role] = mode == STREAM_BLOCK
            # 流式账：档位决策逐条落账（est = 常驻预估；block 档带预算）——事后分析
            # 「为什么这发是流式 / 为什么 K 是这个数」的数据源。
            budget = opts.get(f"{role}_resident_budget_mib")
            self._log_residency("stream", role=role, mode=mode, est_mib=est,
                                budget_mib=int(budget) if budget is not None else None)
        return opts

    def _capture_identities(self, paths, roles):
        """运行期不可变校验（plan §9 Phase 2 item 2）：装载期捕获文件身份 + 内容指纹
        （as-loaded 基线，补「models.json 有下载期 sha256 但无运行期校验」的空白）；同进程
        重载校验未漂移，漂移 = `checkpoint_changed` 显式失败（不静默混读新旧权重）。

        非 safetensors（gguf/pt/bin）= 指纹 None，只验强身份（dev/ino/size/mtime）。
        身份落 `session.info["model_identities"][role]`（as-loaded 记录，metrics 可读）。
        """
        from neolab.quant.immutability import CheckpointChanged, capture_or_verify
        identities = {}
        for role in roles or ():
            path = paths.get(role)
            if not path:
                continue
            try:
                identity, fingerprint = capture_or_verify(path)
            except CheckpointChanged as exc:
                raise EngineError(
                    "checkpoint_changed",
                    f"模型文件已被改动：{exc}",
                    details={"role": role, "path": str(path),
                             "changed_fields": exc.changed_fields,
                             "content_mismatch": exc.content_mismatch}) from exc
            except OSError:
                # 路径读不出（缺失/无权限）= 身份校验尽力而为，让装载路径自己报文件错
                # （不在此阻断；D4 的显式失败指「文件被改动」，不是「文件不在」）。
                continue
            identities[role] = {"identity": list(identity), "fingerprint": fingerprint}
        if identities:
            self.info.setdefault("model_identities", {}).update(identities)
        return identities

    def _sync_partial_info(self, roles):
        """partial residency 落账：`<role>_resident_blocks` + `<role>_load_mode`
        （全开 = resident，否则 partial_stream(K/N)）。控制器缺席 = 本族不走 partial。
        控制器若接了 pin 预算（`pin_accounting()`，plan §9 Phase 1），同缝落
        `<role>_pin_accounting`（pinned_bytes/degraded_blocks/bound_limit）+ 策略行。"""
        for role in roles or ():
            ctl = (self.assets or {}).get(f"{role}_partial")
            if ctl is None:
                continue
            total = int(getattr(ctl, "total_blocks", 0) or 0)
            k = int(getattr(ctl, "resident_blocks", 0) or 0)
            self.info[f"{role}_resident_blocks"] = k
            self.info[f"{role}_total_blocks"] = total
            self.info[f"{role}_load_mode"] = (
                "resident" if total and k >= total else f"partial_stream({k}/{total})")
            accounting = getattr(ctl, "pin_accounting", None)
            if callable(accounting):
                acct = accounting()
                if acct:
                    self.info[f"{role}_pin_accounting"] = acct
                    if self.perf is not None:
                        # 降级要能被读到：哪条限额在 bind、退了几块 pageable（D4 显式落账）
                        self.perf.strategy("pin_budget", role=role,
                                           pinned_bytes=acct.get("pinned_bytes"),
                                           degraded_blocks=acct.get("degraded_blocks"),
                                           bound_limit=acct.get("bound_limit"))

    def get_assets(self, spec, paths, options=None, roles=None, progress=None):
        """按角色分阶段装载：条件用 TE，编码完卸 TE，再装 DiT（24G 卡的显存账）。"""
        key = self.cache_key(spec, paths, options)
        if self.key != key:
            self.unload()
            self.key = key
            self.assets = {}
            self.info = self._fresh_info(spec, paths)

        want = tuple(roles) if roles else tuple(sorted(paths))
        # partial residency：每发起点按当前形状重夹常驻前缀（K 不跨足迹粘住）。
        # 升回也由 rebalance 的"先降后升"统一做；`promote_roles` 对 partial 角色让路。
        for role in want:
            ctl = self.assets.get(f"{role}_partial") if self.assets else None
            if ctl is not None:
                budget = self._residency_budget_mib(spec, options, role)
                k = ctl.rebalance(budget)
                self.info[f"{role}_resident_budget_mib"] = budget
                self.info.setdefault("residency", {})[role] = RESIDENCY_VRAM
                if self.perf is not None:
                    # 每发重夹的判据数（预算/常驻块）：partial 档"为什么是这个 K"当场可查
                    self.perf.strategy("partial_rebalance", role=role, budget_mib=budget,
                                       resident_blocks=k,
                                       total_blocks=int(getattr(ctl, "total_blocks", 0) or 0))
                self._log_residency("rebalance", role=role, budget_mib=budget,
                                    k=int(k), n=int(getattr(ctl, "total_blocks", 0) or 0))
        self.promote_roles(want)
        missing = tuple(r for r in want if self.assets.get(r) is None)
        if not missing:
            self._sync_partial_info(want)
            if want and self.perf is not None:
                # 会话复用命中：这发一个角色都没重读磁盘（暖会话提速的直接证据）
                self.perf.strategy("session_reuse", roles="+".join(want))
            return self.assets
        # 装载前按显存给 dit/te 定流式档（自动降档；NEO_<ROLE>_STREAM 可强制，验证口径）。
        # 落档写 info（<role>_load_mode），选项写进 opts 传给 load_assets；cache_key 用原 options
        # （流式位不进缓存键：档由装载时显存定，不是请求输入）。
        # 运行期不可变校验（Phase 2 item 2）：装载前捕获文件身份 + 内容指纹；同进程重载
        # 漂移 = checkpoint_changed 显式失败（不静默混读新旧权重）。
        self._capture_identities(paths, missing)
        opts = self._streaming_options(spec, options, paths, missing)
        if self.assets is None:
            # host_ram 闸装载中途让卡（yield_release -> unload）会把会话表全放：
            # 重建空表续装（roles 集不变；key 复位保证后续同参调用走复用命中）。
            self.assets = {}
            self.key = key
            self.info = self._fresh_info(spec, paths)
        self.budget_advisory(spec, opts)
        if self.cuda():
            torch.cuda.reset_peak_memory_stats(self.device)
        if progress is not None:
            progress("load", 0, 0)
        loaded = self.run_guarded(
            lambda: spec.load_assets(paths, device=self.device, dtype=self.dtype,
                                     options=opts, roles=missing),
            f"load:{'+'.join(missing)}", family=spec.id, roles=list(missing))
        counts = self.info.setdefault("load_counts", {})
        for r, v in loaded.items():
            if r == "stats":
                for role, st in v.items():
                    self.info["resident_bytes"][role] = st.get("resident_bytes", 0)
                    self.info["file_bytes"][role] = st.get("file_bytes", 0)
                    self.info["quantized"][role] = st.get("quantized", 0)
            else:
                self.assets[r] = v
                if r in want:      # 只数角色（`arch`/`tokenizer` 这类装载副产物不进装载账）
                    counts[r] = counts.get(r, 0) + 1
        # 流水账：本次真从磁盘读的角色（missing 全在 want 里），带文件 GiB 与流式档。
        for r in missing:
            self._log_residency(
                "load", role=r,
                gib=round(int(self.info.get("file_bytes", {}).get(r, 0)) / 1024**3, 1),
                mode=str(self.info.get(f"{r}_load_mode", "")))


        if self.cuda():
            self.info["peak_bytes"] = max(self.info.get("peak_bytes", 0),
                                           int(torch.cuda.max_memory_allocated(self.device)))
        self._sync_partial_info(want)
        return self.assets

    def start_job(self):
        """一发任务的起点：阶段时间轴归零（装载/驻留账**不**归零）。

        阶段差分只在同一发内成立：常驻会话连发多 job 时阶段名会重复出现，跨发差分会把
        前一发的耗时并进后一发（本机实测 warm 会话里 `dit_load` 累到 300 s 的假账）。
        `load_counts` / `promote_counts` / `residency` 保持跨发累积 —— 跨发复用（装载次数不涨、
        升回次数在涨）正是驻留政策兑现的证据，归零就把证据抹了。
        """
        self.t0 = time.perf_counter()
        if self.info:
            self.info["stages"] = []

    def snapshot(self, stage):
        """显存账 + 墙钟：逐阶段记录 allocated/reserved/free 与 `t`（相对会话起点，秒）。

        `t` 是逐阶段秒数的唯一来源：阶段快照都打在阶段**收尾**处，相邻两个 `t` 的差
        就是前一个阶段的墙钟（`stage_seconds()`）。出图的 13 s 里到底谁吃了 10 s，
        从此落在阶段名上，不再靠事后推断。
        挂了 `perf` 时同一边界再落一条资源行（显存/主存占用当场看得见）。
        """
        t = round(time.perf_counter() - self.t0, 3)
        if not self.cuda():
            rec = {"stage": stage, "allocated": 0, "reserved": 0, "free": 0, "t": t}
        else:
            a, r = torch.cuda.memory_allocated(self.device), torch.cuda.memory_reserved(self.device)
            free = torch.cuda.mem_get_info(self.device)[0]
            rec = {"stage": stage, "allocated": int(a), "reserved": int(r), "free": int(free), "t": t}
        self.info.setdefault("stages", []).append(rec)
        if self.perf is not None:
            self.perf.resources(stage, rec, self.info)
        return rec

    def stage_seconds(self):
        """逐阶段墙钟秒数（同名阶段累加，如出片的 `streams` / 采样期的 `stepN`）。

        只吃阶段快照里的 `t`；没有 `t` 的记录（旧 sidecar 形状）跳过，不猜。
        """
        out, prev = {}, 0.0
        for rec in self.info.get("stages", []):
            if not isinstance(rec, dict) or rec.get("t") is None:
                continue
            t = float(rec["t"])
            out[rec.get("stage", "?")] = round(out.get(rec.get("stage", "?"), 0.0) + max(0.0, t - prev), 3)
            prev = t
        return out

    def release_role(self, role, note=""):
        """显存政策：编码用完的角色（TE）/ 解码前的 DiT 当场卸，采样期只留 DiT 与 VAE。

        这里**不** `empty_cache()`：CUDA 段留给同一会话的下一阶段与下一发复用
        （每发重建段 = 采样期 `reserved` 2x、`free` 归 0 的源头，docs/z_image.md §5d）。
        交还操作系统由一发收尾的 `settle()` 统一做一次。

        角色的**宿主影子**（CPU 常驻的 pinned 缓冲）也在这里释放：落档转 "off" 之后那块页锁定
        内存不再有任何用途，留着就是白占 RAM（`quant/mount.py:drop_host_shadow`）。
        """
        if not self.assets or self.assets.get(role) is None:
            return 0
        partial = self.assets.get(f"{role}_partial")
        if partial is not None:
            # partial 控制器（含全部块的 hook handle）跟角色一起卸，否则 hook 闭包
            # 会让模型树在 release 后仍然存活（显存/宿主都收不回来）。
            partial.remove()
            self.assets.pop(f"{role}_partial", None)
        freed = int(self.info.get("resident_bytes", {}).get(role, 0))
        from neolab.quant.mount import drop_host_shadow

        dropped = drop_host_shadow(self.assets[role])
        if dropped:
            self.info["host_shadow_dropped_bytes"] = (
                int(self.info.get("host_shadow_dropped_bytes", 0)) + int(dropped))
        self.assets[role] = None
        self.info.get("residency", {}).pop(role, None)
        # 常驻账跟着角色走：卸掉之后这一格还留着装载时的数，就是假账 ——
        # 「TE 已释放」与「TE 仍占 25 GiB 宿主」同时进 metrics，读账的人无法判哪个真。
        # 释放前已把 `freed` 取走（上面），这里归零不改任何返回值。
        self.info.get("resident_bytes", {})[role] = 0
        gc.collect()
        self.info["released"] = self.info.get("released", []) + [role]
        self._log_residency("release", role=role, freed_gib=round(freed / 1024**3, 2))
        return freed

    def keep_role(self, role, want=RESIDENCY_VRAM):
        """条件角色的驻留落地（实现见 `_keep_role_impl`）：外加一条策略行 + 余量账新鲜化。

        策略行 `strategy=residency role=<角色> want=<想要档> mode=<实际落档> freed_gib=... pinned=...`：
        want 与 mode 不一致 = 本发真降级（余量不够/搬不动），此时行上另带降级证据
        `room_mib` / `need_mib`（与 info 里同值）。进入时先清掉本角色的旧余量账：
        info 跨发累积，上一发的降级证据不清，"这次为什么降档"就会读到陈旧数。
        """
        for bucket in ("residency_room_mib", "residency_need_mib"):
            entries = self.info.get(bucket)
            if isinstance(entries, dict) and role in entries:
                entries.pop(role)
        mode, freed, pinned = self._keep_role_impl(role, want)
        self._log_residency("keep", role=role, want=want, mode=mode,
                            freed_gib=round(freed / 2**30, 2), pinned=bool(pinned))
        if self.perf is not None:
            fields = {"role": role, "want": want, "mode": mode,
                      "freed_gib": round(freed / 2**30, 2), "pinned": bool(pinned)}
            room = self.info.get("residency_room_mib", {}).get(role)
            if mode != want and room is not None:
                fields["room_mib"] = room
                fields["need_mib"] = self.info.get("residency_need_mib", {}).get(role)
            self.perf.strategy("residency", **fields)
        return mode, freed, pinned

    def _keep_role_impl(self, role, want=RESIDENCY_VRAM):
        """留卡上 / 落 CPU 常驻 / 直接卸。返回 `(落档, 释放字节, pinned)`。

        自动降级（换时间都要付显存，付不起就退到下一档，绝不假装省了）：
          `vram` 要留出采样期余量（激活 + 峰值 + 段取整），不够退 `cpu`；
          `cpu` 要权重能落 CPU（量化件落不了就整发回滚），再退 `off` = 直接卸（旧行为）。

        **门控只对"要搬张量"的情况生效**：角色本来就在卡上时，`vram` 档是零分配动作
        （不装第二份），不该拿"空闲显存够不够再装一份"去判 —— 池里那些空闲段是我们自己的，
        不是别人的，拿它当"付不起"会把 bf16 档误降级（M21 批次 3 实测：11.5 GB 的 DiT
        本来就在卡上，却被判成"付不起"而每发白搬 1.22 s）。
        """
        if not self.assets or self.assets.get(role) is None:
            return RESIDENCY_OFF, 0, False
        from neolab.quant.mount import module_on_device

        residency = self.info.setdefault("residency", {})
        resident = int(self.info.get("resident_bytes", {}).get(role, 0))
        mode = want if want in RESIDENCY_MODES else RESIDENCY_OFF
        if mode == RESIDENCY_CPU and self._host_ram_critically_tight():
            # 宿主内存紧：CPU 常驻副本害大于利（溢页推 step、或直接 OOM）——降 off，
            # 换一次磁盘重读换头寸；策略行 want/mode 不一致即降级证据。
            mode = RESIDENCY_OFF
        partial = self.assets.get(f"{role}_partial")
        if partial is not None:
            # partial residency 角色（家族给的控制器）：常驻子集是显式对象，落档动作
            # 只搬这一档（流式块本来就在宿主；root 小块留卡上）——
            #   offload：解码前把常驻子集落 CPU 腾卡（返真搬走的字节，不报整副）；
            #   promote：下一发把常驻子集升回卡上（不碰流式块，整副升回 = 流式失去意义）。
            if mode == RESIDENCY_VRAM:
                partial.promote()
                residency[role] = RESIDENCY_VRAM
                return RESIDENCY_VRAM, 0, False
            if mode == RESIDENCY_CPU:
                freed, pinned = partial.offload()
                residency[role] = RESIDENCY_CPU
                self.info.setdefault("residency_pinned", {})[role] = bool(pinned)
                return RESIDENCY_CPU, int(freed), bool(pinned)
            return RESIDENCY_OFF, self.release_role(role), False
        if self.info.get("streamed", {}).get(role):
            # 流式档角色：块组住宿主内存 + hook 逐发搬运、常驻小块在卡上——这个布局
            # **就是**可复用状态，不跑 module_to_cpu / module_to_device：
            #   · 整副落 CPU 会把常驻小块（TE 的 embed_tokens / DiT 的入口出口）也搬下去，
            #     下一发前向的输入在卡上、查表/入口在主机 = 设备错位；
            #   · 整副升回卡上 = 块组全上卡，流式失去意义（显存不够才流的）。
            # "vram" 兑现不了（整副放不放得下正是流式的前提）→ 按既有降级链落 "cpu" 账
            # （块组确实住宿主内存、下一发不重读磁盘）；流式真相由 `<role>_load_mode` 落账。
            if mode == RESIDENCY_VRAM:
                mode = RESIDENCY_CPU
            if mode == RESIDENCY_CPU:
                residency[role] = RESIDENCY_CPU
                # freed 记 0 不记 `resident`：这一档没搬任何张量（布局本来就是可复用状态），
                # 报整副字节就是"假装省了显存"——本仓口径里那是假账。
                return RESIDENCY_CPU, 0, False
            return RESIDENCY_OFF, self.release_role(role), False
        on_device = self.cuda() and module_on_device(self.assets[role], self.device)
        if mode == RESIDENCY_VRAM and self.cuda() and not on_device:
            # 单位必须对齐：`room` 是 MiB，`resident_bytes` 是字节。早先这里拿 MiB 跟字节比，
            # 结果"永远付不起"——`vram` 档从来没生效过（批次 3 修，回归测试
            # `test_vram_residency_keeps_the_role_when_there_is_room`）。
            room_mib = self.free_vram_mib() - RESIDENCY_MARGIN_MIB
            resident_mib = int(resident // 2**20)
            if resident_mib > 0 and room_mib < resident_mib:
                # 降级要留证据：余量账（可用 - 采样余量）与需求账（常驻字节）都落 info
                self.info.setdefault("residency_room_mib", {})[role] = int(room_mib)
                self.info.setdefault("residency_need_mib", {})[role] = resident_mib
                mode = RESIDENCY_CPU
            else:
                # 余量够：把还在 CPU 的角色升回卡上（否则"落档说 vram、权重在 CPU"就是假账）
                self.promote_roles((role,))
                on_device = module_on_device(self.assets[role], self.device)
                if not on_device:
                    mode = RESIDENCY_CPU
        if mode == RESIDENCY_CPU:
            from neolab.quant.mount import host_shadow_bytes, module_to_cpu

            moved, pinned = module_to_cpu(self.assets[role])
            if moved:
                residency[role] = RESIDENCY_CPU
                self.info.setdefault("residency_pinned", {})[role] = bool(pinned)
                # CPU 侧成本要能被读到：pinned 影子缓冲的字节（连发复用同一块，不是每发新分配）
                self.info.setdefault("host_shadow_bytes", {})[role] = int(
                    host_shadow_bytes(self.assets[role]))
                gc.collect()

                self.info["cpu_resident_bytes"] = int(self.info.get("cpu_resident_bytes", 0)) + resident
                return RESIDENCY_CPU, resident, pinned
            mode = RESIDENCY_OFF
        if mode == RESIDENCY_VRAM:
            residency[role] = RESIDENCY_VRAM
            return RESIDENCY_VRAM, 0, False
        return RESIDENCY_OFF, self.release_role(role), False

    def promote_roles(self, roles):
        """CPU 常驻的角色在复用前升回卡上（非阻塞上传）：比从磁盘重读同一副权重快一个量级。"""
        residency = self.info.get("residency") or {}
        streamed = self.info.get("streamed") or {}
        for role in roles:
            if self.assets and self.assets.get(f"{role}_partial") is not None:
                # partial 角色：常驻子集的升降由 `get_assets` 的 rebalance 统一做
                # （先降后升，按当前形状重夹）；这里整副升回会把流式块也搬上卡。
                continue
            if streamed.get(role):
                # 流式档角色不升回：块组由 hook 逐发上卡/归还，常驻小块本就在卡上；
                # 整副升回 = 块组全上卡（流式失去意义 + 显存不够才流的，升回即 OOM 风险）。
                continue
            if residency.get(role) != RESIDENCY_CPU:
                continue
            model = self.assets.get(role) if self.assets else None
            if model is None:
                residency.pop(role, None)
                continue
            from neolab.quant.mount import module_to_device

            pinned = bool(self.info.get("residency_pinned", {}).get(role, True))

            try:
                module_to_device(model, self.device, non_blocking=pinned)
            except (RuntimeError, TypeError) as exc:
                raise EngineError("residency_promote_failed",
                                  f"{role} 的 CPU 常驻升回 {self.device} 失败：{exc}",
                                  details={"role": role, "device": self.device}) from exc
            if pinned and self.cuda():
                # 计时口径：pinned 上传是非阻塞的，不 sync 的话这段耗时会算到后面第一个同步点
                # （TE 编码 / 首步）头上，`dit_load` 就会报成 0.06 s 的假账。
                # 同一 CUDA 流上串行，sync 不改变墙钟，只把账落回 promote 自己的阶段窗口。
                torch.cuda.synchronize(self.device)
            residency[role] = RESIDENCY_VRAM
            counts = self.info.setdefault("promote_counts", {})
            counts[role] = counts.get(role, 0) + 1
            self._log_residency("promote", role=role, pinned=bool(pinned))
            if self.perf is not None:
                # 真升回才落行（流式档角色与本就驻卡的不进这条）：升回 = 这发没重读磁盘
                self.perf.strategy("promote", role=role, pinned=bool(pinned))

    def settle(self):
        """一发收尾：把缓存池交还操作系统（`release_role` 只清引用不清池，这里统一清一次）。

        一发内不 `empty_cache()`（池子给下一阶段/下一发复用），一发间必清（不然 Studio 的
        显存门禁看到的是引擎占着的空池，共享卡上下一发直接被门禁挡掉）。
        """
        gc.collect()
        if self.cuda():
            torch.cuda.empty_cache()

    def trim_pool(self, note="", fraction=0.75):
        """解码前交还缓存池（M21 批次 3 实测的必要例外，不是普适政策）。

        为什么要在一发**中间**清一次：DiT 装完/采样完，池里留的是一堆**按权重形状切的
        大段**；VAE 解码要的是一批形状完全不同的段。Windows 没有 `expandable_segments`，
        池吃到卡上 3/4 以上时（bf16 档 19.8/24 GB）碎片已经无法直接满足解码的分配，
        解码要么走 `cudaFree`+`cudaMalloc` 的慢路径、要么在分配器里反复重试 —— 真机实测
        **解码的同步等待从 0.14 s 涨到 4.8-5.7 s**（探针 `reports/perf/_decode_probe.py`，
        日志件已不在库：同一发在解码前 `empty_cache()` 后 `decode` 只要 0.139 s）。

        门控（`fraction`）：池没吃到 3/4 就不清 —— int8 档（峰值 13.7/24 GB）清了只是白付
        0.17 s 的重建段成本，实测不清也只要 0.03 s。清理只发生在"最后一个 GPU 阶段"的边界上，
        后面没有别的阶段等着复用池。返回是否真清了。
        """
        if not self.cuda():
            return False
        free, total = torch.cuda.mem_get_info()
        # 模拟旋钮同口径：池交还阈值按模拟卡容量算（peak 是真实字节，比较对象钳制）
        total = self._clamp_vram_mib(total // 2**20, free // 2**20)[0] * 2**20
        if total and int(self.info.get("peak_bytes", 0)) < fraction * total:
            return False
        gc.collect()
        torch.cuda.empty_cache()
        self.info["pool_trims"] = int(self.info.get("pool_trims", 0)) + 1
        if self.perf is not None:
            # 真触发才落行（池没吃到 fraction 的边界不落）：判据的数随行走
            self.perf.strategy("pool_trim", note=note or None, fraction=fraction,
                               peak_mib=round(int(self.info.get("peak_bytes", 0)) / 2**20, 1),
                               total_mib=round(total / 2**20, 1))
        return True

    def _fresh_info(self, spec, paths):
        """会话账初始表（key-miss 与 host_ram 闸让卡后重建共用同一形状）。"""
        return {"family": spec.id, "models": {r: str(p) for r, p in paths.items()},
                "resident_bytes": {}, "file_bytes": {}, "quantized": {}, "peak_bytes": 0,
                "load_counts": {}, "promote_counts": {}, "residency": {},
                "streamed": {}, "stream_decisions": {}, "stages": []}

    def unload(self):
        self.assets = None
        self.key = None
        self.info = {}
        self.cond_cache = {}
        gc.collect()
        if self.cuda():
            torch.cuda.empty_cache()

    def yield_release(self, reason: str, *, sleep=time.sleep, monotonic=time.monotonic,
                      vram_reader=None, ram_reader=None) -> dict:
        """一次闲置让卡（FreeVideo §4.4 同形：阶梯释放 + 让完必实测）。

        阶梯（plan §4.7）：先把驻留角色逐个落 `off`（逐角色记真搬走的字节），再
        `unload()` 全放 + 清池。**让完必实测**（三纪律之三，await_released_gpu 口径）：
        轮询空闲读数直到停止上涨 3 s（平台）或 20 s 封顶 —— 如实记（别家扣着 = False，
        按最新读数落账，永不虚构）。账进 `yield_ledger`（跨 unload 存活、上限 20 条）
        + 一行英文 ASCII stderr。

        **两轴同测，命名一律 `vram_*` / `ram_*`（2026-12-16）**：实测表明同机争用卡在
        **内存**上而不是显存 —— 显存空着 21 GiB 而 LLM 仍掉到 3.97 tok/s，让卡后回到
        61.56。所以两轴都记，且轴名就叫 `vram` / `ram`（不混用 host/内存/显存三套词）：
          · 显存轴 `vram_freed_mib` / `vram_free_mib_after` / `vram_recovered`
          · 内存轴 `ram_freed_mib` / `ram_free_mib_after` / `ram_recovered`
        **两轴都平台才算两轴都还回来了**（任一轴封顶 = 该轴如实记 False）；
        只还了一轴不假装两轴都好。

        `sleep` / `monotonic` / `vram_reader` / `ram_reader` 可注入（Tier A 无 GPU 判据；
        缺省走真钟真卡真内存读数）。返回账目条目（api 侧落 stderr / 测试断言用）。
        """
        vram_read = vram_reader if vram_reader is not None else self.free_vram_mib
        ram_read = ram_reader if ram_reader is not None else self._ram_free_mib
        t0 = monotonic()
        vram_before = _safe_read(lambda: self.free_vram_mib())
        ram_before = _safe_read(ram_read)
        # 阶梯第一步：驻留角色逐个落 off（角色名只从账本来 —— 核心不写角色字面量，R1）。
        demoted: dict = {}
        for role in list((self.info.get("residency") or {}).keys()):
            try:
                mode, freed, pinned = self.keep_role(role, RESIDENCY_OFF)
                demoted[role] = {"mode": mode, "freed_mib": int(freed // 2 ** 20),
                                 "pinned": bool(pinned)}
            except Exception as exc:           # noqa: BLE001 - 单角色落档失败不拦整发让卡
                demoted[role] = {"mode": "error", "error": str(exc)[:120]}
        # 阶梯第二步：全放 + 清池。
        self.unload()
        # 让完必实测：两轴各走平台（3 s 停止上涨）/ 封顶（20 s）；两轴都平台才收口。
        vram_last = None
        vram_rise = t0
        vram_recovered = False
        ram_last = None
        ram_rise = t0
        ram_recovered = False
        while monotonic() - t0 < YIELD_CAP_S:
            sleep(0.5)
            vram_cur = _safe_read(vram_read)
            ram_cur = _safe_read(ram_read)
            if ram_cur is not None:
                if ram_last is None or ram_cur > ram_last:
                    ram_last = ram_cur
                    ram_rise = monotonic()
                elif monotonic() - ram_rise >= YIELD_PLATEAU_S:
                    ram_recovered = True
            if vram_cur is None:
                break                          # 读不到不猜，按已读到的落账
            if vram_last is None or vram_cur > vram_last:
                vram_last = vram_cur
                vram_rise = monotonic()
            elif monotonic() - vram_rise >= YIELD_PLATEAU_S:
                vram_recovered = True
            if vram_recovered and ram_recovered:
                break                          # 两轴都平台才收口（任一轴还卡着就继续测到封顶）
        vram_freed_mib = None
        if vram_before is not None and vram_last is not None:
            vram_freed_mib = max(0, vram_last - vram_before)
        ram_freed_mib = None
        if ram_before is not None and ram_last is not None:
            ram_freed_mib = max(0, ram_last - ram_before)
        entry = {"at": time.time(), "reason": reason,
                 "demoted": demoted or None,
                 "vram_freed_mib": vram_freed_mib, "vram_free_mib_after": vram_last,
                 "vram_recovered": vram_recovered,
                 "ram_freed_mib": ram_freed_mib, "ram_free_mib_after": ram_last,
                 "ram_recovered": ram_recovered,
                 "seconds": round(monotonic() - t0, 1)}
        self.yield_ledger.append(entry)
        del self.yield_ledger[:-YIELD_LEDGER_CAP]
        # 流水账同步一条让卡（时间线上「为什么放了卡」与装载/升回可对账）；
        # 权威明细仍在 yield_ledger（两轴读数 + 平台实测），这里只带两轴释放量摘要。
        ram = entry.get("ram_freed_mib")
        vram = entry.get("vram_freed_mib")
        self._log_residency("yield", reason=reason,
                            ram_freed_gib=round(ram / 1024, 1) if ram is not None else None,
                            vram_freed_gib=round(vram / 1024, 1) if vram is not None else None)
        line = (f"{_YIELD_LOG_PREFIX} yield reason={reason} "
                f"vram_freed_mib={entry['vram_freed_mib']} "
                f"vram_recovered={str(entry['vram_recovered']).lower()} "
                f"vram_free_mib_after={entry['vram_free_mib_after']} "
                f"ram_freed_mib={entry['ram_freed_mib']} "
                f"ram_recovered={str(entry['ram_recovered']).lower()} "
                f"ram_free_mib_after={entry['ram_free_mib_after']} "
                f"seconds={entry['seconds']}\n")
        try:
            sys.stderr.write(line)
            sys.stderr.flush()
        except Exception:                      # noqa: BLE001 - 账在 ledger 里，stderr 尽力而为
            pass
        return entry

    def _host_ram_critically_tight(self):
        """宿主可用物理低于 HOST_CPU_PARK_MIN_MIB = cpu 常驻副本害大于利（判据纯读数；
        读不到 = False 不判，同 D4 口径）。"""
        ram = self._ram_free_mib()
        return ram is not None and ram < HOST_CPU_PARK_MIN_MIB

    def _ram_free_mib(self):
        """内存轴读数：可用物理 MiB。读不到 = None（不猜）。"""
        try:
            snap = self._host_ram_snapshot()
        except Exception:                      # noqa: BLE001 - 读数尽力而为
            return None
        if not snap or snap.get("physical_free_mib") is None:
            return None
        try:
            return int(snap["physical_free_mib"])
        except (TypeError, ValueError):
            return None

    def yield_state(self) -> dict:
        """让卡账摘要（health 透出用）：条数 + 最近一条原文。"""
        return {"count": len(self.yield_ledger),
                "last": self.yield_ledger[-1] if self.yield_ledger else None}

    def _log_residency(self, event, **fields):
        """驻留流水账一条：{t, at, event, ...} —— t = 会话起算秒（perf_counter 差），
        at = 墙钟秒（与让卡账同口径，页面摆绝对时间用）。
        挂 self 不挂 info（unload 清 info 不清它），帽子见 RESIDENCY_LOG_CAP。"""
        self.residency_log.append({"t": round(time.perf_counter() - self.t0, 1),
                                   "at": time.time(), "event": event, **fields})
        del self.residency_log[:-RESIDENCY_LOG_CAP]

    def status(self):
        return {"device": self.device, "dtype": str(self.dtype),
                "loaded": self.info or None, "vram_free_mib": self.free_vram_mib(),
                "yield": self.yield_state(),
                "residency_log": list(self.residency_log)}

