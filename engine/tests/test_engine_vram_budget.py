"""动态显存调度契约（预算降级 + 碎片守卫 + OOM 兜底，零 GPU）。

口径（动态感知版，与 ComfyUI 的对标见 reports/engine-core/comfyui-loading-comparison.md）：
  1 `budget_advisory` 永不拒绝：预估 > 可用只落提醒（`info["budget_advisory"]`，每会话一次）；
    预估按档取 `budget_by_quant[quant]`，缺档回退 `budget_peak_mib` 标量；
  2 可用账含进程内缓存块（reserved − allocated）—— 缓存块本进程可复用，与驱动空闲同权重
    （ComfyUI `get_free_memory` 同账）；
  3 碎片守卫：缓存块 > 阈值 × 总可用 → `empty_cache` 交还段；不到阈值不清（清不是免费的）；
  4 `run_guarded`：CUDA OOM = `vram_oom`（details：context/probe/账本尾部）+ 完整卸载；
    EngineError 与非 OOM RuntimeError 原样穿透；
  5 `get_assets` 的装载段被兜底包裹：OOM 不落半截会话。
全部 CPU 侧可跑：torch.cuda 的读数/清池/账本函数全走 monkeypatch 桩，不碰真卡。
"""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pytest  # noqa: E402
import torch  # noqa: E402

from neolab.families.base import EngineError  # noqa: E402
from neolab.core.session import EngineSession  # noqa: E402

GiB = 2 ** 30


@pytest.fixture
def card(monkeypatch):
    """一张桩卡：24G 总量，读数/清池/账本全走桩（empty_cache 次数进 state["empties"]）。"""
    state = {"free": 24 * GiB, "total": 24 * GiB, "allocated": 0, "reserved": 0, "empties": 0}
    monkeypatch.setattr(EngineSession, "cuda", lambda self: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info",
                        lambda device=None: (state["free"], state["total"]))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: state["allocated"])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: state["reserved"])
    monkeypatch.setattr(torch.cuda, "empty_cache",
                        lambda: state.__setitem__("empties", state["empties"] + 1))
    monkeypatch.setattr(torch.cuda, "memory_summary",
                        lambda device=None, abbreviated=False: "SEGMENT SUMMARY")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device=None: 0)
    return state


def fake_spec(budget=18000, by_quant=None, load=None):
    """家族声明替身：预算位 + 装载体（缺省 = 空装载账，不碰权重）。"""
    return SimpleNamespace(id="stubfam", budget_peak_mib=budget,
                           budget_by_quant=dict(by_quant or {}),
                           load_assets=load or (lambda paths, device=None, dtype=None,
                                                options=None, roles=None: {"stats": {}}))


# ---------------------------------------------------------------- 1 预估提醒
def test_advisory_never_rejects_but_warns(card):
    """预估（18G）> 可用（1G）：提醒落账但**不拒绝** —— 旧 vram_budget 门槛已退役。"""
    card["free"] = 1000 * 2**20                      # 精确 1000 MiB（over_mib 账好算）
    session = EngineSession(device="cuda")
    result = session.budget_advisory(fake_spec(budget=18000))
    assert result is not None                        # 不抛 = 不是门槛
    assert result["over_mib"] == 18000 - 1000
    assert session.info["budget_advisory"]["predicted_peak_mib"] == 18000
    assert session.info["budget_probe"]["driver_free_mib"] == 1000


def test_advisory_logged_once_per_session(card):
    """提醒每会话只落一次：作业中途是自家驻留峰值，空闲天然低于预估，逐次比会误报。"""
    card["free"] = 20 * GiB
    session = EngineSession(device="cuda")
    session.budget_advisory(fake_spec(budget=18000))
    assert "budget_advisory" not in session.info     # 预估 18G < 可用 20G：无提醒
    card["free"] = 1000 * 2**20                      # 作业中途：空闲跌破预估
    session.budget_advisory(fake_spec(budget=18000))
    assert "budget_advisory" not in session.info     # 也不补记（一次会话口径）
    assert session.info["budget_probe"]["driver_free_mib"] == 1000   # probe 每次刷新


def test_tier_prediction_and_usable_counts_cache_blocks(card):
    """按档预估取 budget_by_quant[quant]；可用账 = 驱动空闲 + 缓存块（ComfyUI 同账）。"""
    card["free"] = 2 * GiB
    card["reserved"] = 14 * GiB
    card["allocated"] = 4 * GiB                      # 缓存块 10G → 可用 12G
    session = EngineSession(device="cuda")
    result = session.budget_advisory(fake_spec(budget=18000, by_quant={"int8": 11000}),
                                     {"quant": "int8"})
    assert result["predicted_peak_mib"] == 11000     # 按档基准，不是标量 18G
    assert result["usable_mib"] == 2048 + 10240
    assert "budget_advisory" not in session.info     # 11G < 12G：够，无提醒
    # 缺档回退标量
    assert session.budget_advisory(fake_spec(budget=18000), {"quant": "bf16"})[
        "predicted_peak_mib"] == 18000


def test_cpu_session_advisory_and_guard_are_noop():
    """CPU 会话：提醒与守卫都是空操作（无卡可探、无池可清）。"""
    session = EngineSession(device="cpu")
    assert session.budget_advisory(fake_spec()) is None
    assert session.fragmentation_guard() is False


def test_advisory_transient_hook_shapes_prediction(card):
    """形状感知瞬态项（借 ComfyUI `estimate_memory` 的概念）：预估 = 档基准 + 钩子值，
    基准/瞬态/形状分键落账（Studio 读 metrics 展示）；over_mib 按合成预估算。"""
    card["free"] = 1000 * 2**20
    session = EngineSession(device="cuda")
    spec = fake_spec(budget=18000, by_quant={"int8": 15000})
    spec.budget_transient_mib = lambda opts: 2500
    result = session.budget_advisory(spec, {"quant": "int8", "width": 832, "height": 1216})
    assert result["predicted_peak_mib"] == 15000 + 2500
    assert result["base_peak_mib"] == 15000          # 按档基准（不是标量 18000）
    assert result["transient_mib"] == 2500
    assert result["shape"] == {"width": 832, "height": 1216}
    assert result["over_mib"] == 15000 + 2500 - 1000
    assert session.info["budget_advisory"]["predicted_peak_mib"] == 17500


def test_advisory_transient_hook_none_and_absent_fall_back_to_base(card):
    """钩子给 None（形状缺失）/ 家族没挂钩子 = 瞬态项 0：档基准自足，行为与既往逐条一致。"""
    card["free"] = 20 * GiB
    session = EngineSession(device="cuda")
    spec = fake_spec(budget=18000)
    spec.budget_transient_mib = lambda opts: None
    result = session.budget_advisory(spec, {"quant": "bf16"})
    assert result["predicted_peak_mib"] == 18000 and result["transient_mib"] == 0
    assert result["shape"] == {}                     # options 无形状键：不落 shape
    bare = EngineSession(device="cuda")
    assert bare.budget_advisory(fake_spec(budget=18000))["predicted_peak_mib"] == 18000


# ---------------------------------------------------------------- 2 碎片守卫
def test_fragmentation_guard_threshold(card):
    """缓存块 > 25% × 总可用 → 交还段（empty_cache）；不到阈值不清（清不是免费的）。"""
    session = EngineSession(device="cuda")
    card.update(free=6 * GiB, reserved=18 * GiB, allocated=8 * GiB)   # 缓存 10G / 可用 16G = 62.5%
    assert session.fragmentation_guard("pre_dit_load") is True
    assert card["empties"] == 1
    assert session.info["fragment_guards"] == 1
    assert session.info["fragment_guard_log"][0]["note"] == "pre_dit_load"
    # 不到阈值：不清
    card.update(free=18 * GiB, reserved=10 * GiB, allocated=8 * GiB)  # 缓存 2G / 可用 20G = 10%
    assert session.fragmentation_guard("again") is False
    assert card["empties"] == 1                    # 没有再清


# ---------------------------------------------------------------- 3 OOM 兜底
def test_oom_during_load_becomes_vram_oom(card):
    """装载段 CUDA OOM = vram_oom：probe + 账本尾部落 details，会话完整卸载（不落半截）。"""
    def boom(paths, device=None, dtype=None, options=None, roles=None):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    session = EngineSession(device="cuda")
    with pytest.raises(EngineError) as exc:
        session.get_assets(fake_spec(load=boom), {"te": "t.safetensors"}, roles=("te",))
    assert exc.value.code == "vram_oom"
    assert exc.value.details["context"] == "load:te"
    assert exc.value.details["family"] == "stubfam"
    assert exc.value.details["roles"] == ["te"]
    assert exc.value.details["probe"]["cuda"] is True
    assert "SEGMENT SUMMARY" in exc.value.details["memory_summary_tail"]
    assert session.assets is None and session.info == {}     # 完整卸载


def test_engine_error_and_non_oom_runtime_error_pass_through(card):
    """已结构化 EngineError 与非 OOM RuntimeError 原样穿透 —— 把别的 CUDA 错当 OOM 会吞真故障。"""
    def bad_load(paths, device=None, dtype=None, options=None, roles=None):
        raise RuntimeError("CUDA error: illegal memory access")

    session = EngineSession(device="cuda")
    with pytest.raises(RuntimeError) as exc:
        session.get_assets(fake_spec(load=bad_load), {"te": "t.safetensors"}, roles=("te",))
    assert not isinstance(exc.value, EngineError)
    assert "illegal memory access" in str(exc.value)

    def structured(paths, device=None, dtype=None, options=None, roles=None):
        raise EngineError("model_required", "缺件", details={"catalog": {}})

    with pytest.raises(EngineError) as exc2:
        session.get_assets(fake_spec(load=structured), {"te": "t.safetensors"}, roles=("te",))
    assert exc2.value.code == "model_required"


def test_run_guarded_passthrough(card):
    """正常返回值原样透传（兜底不是包装税）。"""
    session = EngineSession(device="cuda")
    assert session.run_guarded(lambda: {"ok": 1}, "ctx") == {"ok": 1}


# ---------------------------------------------------------------- 4 装载链路
def test_get_assets_lands_advisory_and_probe_in_info(card):
    """装载路径自动打提醒：probe 与（超额时）advisory 落 session.info → sidecar 可读。"""
    card["free"] = 1000 * 2**20
    session = EngineSession(device="cuda")
    session.get_assets(fake_spec(budget=18000), {"te": "t.safetensors"},
                       roles=("te",), options={"quant": "int8"})
    assert session.info["budget_advisory"]["over_mib"] == 17000
    assert session.info["budget_probe"]["cuda"] is True