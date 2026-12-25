"""M21 驻留 / 计时执法（fast lane）：装载次数、CPU 常驻、自动降级、池交还、逐阶段墙钟。

口径：驻留是**政策位**（权重住在哪一档），不进数值路径；兑现与否必须落在账上 ——
`load_counts`（这一发重读了几次磁盘）、`promote_counts`（CPU 常驻升回卡上几次）、
`residency`（落档）、`stage_seconds`（逐段墙钟）。吃真实显存的条目没有卡就显式 skip，不假绿。
"""
import sys
import time
import types
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.core.session import (
    RESIDENCY_CPU,
    RESIDENCY_LOG_CAP,
    RESIDENCY_OFF,
    RESIDENCY_VRAM,
    STREAM_MARGIN_MIB,
    EngineSession,
)

PATHS = {"dit": "d.safetensors", "te": "t.safetensors"}
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="驻留落地要真设备")


def _stub_spec(width=64):
    """最小家族替身：每个角色一副 tiny Linear（真张量，能真搬设备，驻留路径全程可跑）。"""

    def load_assets(paths, device="cuda", dtype=torch.float32, options=None, roles=None):
        assets, stats = {}, {}
        for role in roles:
            mod = nn.Module()
            mod.lin = nn.Linear(width, width, bias=False, dtype=torch.float32)
            assets[role] = mod.to(device)
            stats[role] = {"resident_bytes": sum(p.numel() * p.element_size()
                                                 for p in mod.parameters()),
                           "file_bytes": 0, "quantized": 0}
        assets["stats"] = stats
        return assets

    return types.SimpleNamespace(id="resfam", budget_peak_mib=1, load_assets=load_assets)


def _param_devices(session, role):
    return {str(p.device) for p in session.assets[role].parameters()}


def test_get_assets_counts_loads_and_reuses_without_reread():
    """会话缓存命中 = 零装载；`load_counts` 是"每发重读磁盘"这件事的唯一证据。"""
    session = EngineSession(device="cpu")
    spec = _stub_spec()
    assets = session.get_assets(spec, PATHS, roles=("te",))
    assert session.info["load_counts"] == {"te": 1}
    assert session.info["resident_bytes"]["te"] > 0
    again = session.get_assets(spec, PATHS, roles=("te",))
    assert again["te"] is assets["te"]
    assert session.info["load_counts"] == {"te": 1}
    session.get_assets(spec, PATHS, roles=("dit",))
    assert session.info["load_counts"] == {"te": 1, "dit": 1}


@needs_gpu
def test_release_role_keeps_the_pool_and_settle_returns_it_once(monkeypatch):
    """卸角色只清引用不清 CUDA 段（下一阶段/下一发复用）；一发收尾交还一次。"""
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty"))
    session = EngineSession(device="cuda")
    monkeypatch.setattr(EngineSession, "free_vram_mib", lambda self: 30000)
    session.get_assets(_stub_spec(), PATHS, roles=("te",))   # 新会话键 = 上一次会话的池交还
    calls.clear()                                            # 这一发之内的政策才是本条要执法的
    assert session.release_role("te") > 0
    assert calls == []

    session.settle()
    assert calls == ["empty"]
    session.unload()
    assert calls == ["empty", "empty"]


@needs_gpu
def test_cpu_residency_moves_params_out_and_promotes_them_back():
    """CPU 常驻的完整闭环：落 CPU → 角色对象留着 → 复用前升回卡上（升回 ≠ 重读磁盘）。"""
    session = EngineSession(device="cuda")
    session.get_assets(_stub_spec(), PATHS, roles=("te",))
    assert _param_devices(session, "te") == {"cuda:0"}
    mode, freed, pinned = session.keep_role("te", RESIDENCY_CPU)
    assert mode == RESIDENCY_CPU and freed > 0
    assert session.assets["te"] is not None
    assert _param_devices(session, "te") == {"cpu"}
    assert session.info["residency"]["te"] == RESIDENCY_CPU
    assert session.info["residency_pinned"]["te"] is pinned
    session.get_assets(_stub_spec(), PATHS, roles=("te",))
    assert _param_devices(session, "te") == {"cuda:0"}
    assert session.info["promote_counts"] == {"te": 1}
    assert session.info["load_counts"] == {"te": 1}


@needs_gpu
def test_vram_residency_demotes_to_cpu_when_there_is_no_room():
    """付不起显存就降级（绝不假装省了）：**要升回**才谈余量，vram 吃不下退 cpu。"""
    session = EngineSession(device="cuda")
    session.get_assets(_stub_spec(), PATHS, roles=("te",))
    assert session.keep_role("te", RESIDENCY_CPU)[0] == RESIDENCY_CPU   # 先落 CPU
    session.info["resident_bytes"]["te"] = 40 * 2**30       # 40 GiB：24G 卡付不起升回
    mode, freed, _ = session.keep_role("te", RESIDENCY_VRAM)
    assert mode == RESIDENCY_CPU and freed > 0
    assert session.info["residency"]["te"] == RESIDENCY_CPU
    assert session.info["residency_need_mib"]["te"] == 40 * 1024
    assert _param_devices(session, "te") == {"cpu"}          # 没有偷偷升回


@needs_gpu
def test_vram_residency_does_not_gate_an_already_resident_role(monkeypatch):
    """已经在卡上的角色留卡是**零分配**：卡上空一格都不能拿"付不起"去判（bf16 误降级的回归）。

    实测背景：bf16 档 11.5 GB 的 DiT 本来就在卡上，旧判据拿"空闲 < 常驻"把它每发判成
    付不起 → 白搬 1.22 s/发。门控只该对"要从 CPU 升回"的情况生效。
    """
    session = EngineSession(device="cuda")
    session.get_assets(_stub_spec(), PATHS, roles=("dit",))
    monkeypatch.setattr(EngineSession, "free_vram_mib", lambda self: 0)
    mode, freed, _ = session.keep_role("dit", RESIDENCY_VRAM)
    assert (mode, freed) == (RESIDENCY_VRAM, 0)
    assert "residency_room_mib" not in session.info
    assert _param_devices(session, "dit") == {"cuda:0"}


@needs_gpu
def test_vram_residency_keeps_the_role_when_there_is_room():
    """余量够就必须留在卡上：**单位对齐**的回归（MiB vs 字节比错过一次，vram 档从来没有生效过）。"""
    session = EngineSession(device="cuda")
    session.get_assets(_stub_spec(), PATHS, roles=("te",))
    mode, freed, _ = session.keep_role("te", RESIDENCY_VRAM)
    assert (mode, freed) == (RESIDENCY_VRAM, 0)
    assert session.info["residency"]["te"] == RESIDENCY_VRAM
    assert _param_devices(session, "te") == {"cuda:0"}       # 一个张量都没搬
    assert "residency_room_mib" not in session.info          # 没走到降级分支


def test_off_residency_is_the_legacy_release():
    """"off" = 既往政策（当场卸）：落档、卸载表、释放字节三条账都要在。"""
    session = EngineSession(device="cpu")
    session.get_assets(_stub_spec(), PATHS, roles=("te",))
    session.info["resident_bytes"]["te"] = 1234
    mode, freed, _ = session.keep_role("te", RESIDENCY_OFF)
    assert (mode, freed, session.assets["te"]) == (RESIDENCY_OFF, 1234, None)
    assert session.info["released"] == ["te"]
    assert "te" not in session.info["residency"]


# ------------------------------------------------- 块级流式档：决策落账 + 驻留政策交互
def test_streaming_options_decide_and_record(monkeypatch, tmp_path):
    """自动降档判据（家族中立）：估常驻 + 余量 > 可用 → block_stream，否则 resident；
    两档都落 `<role>_load_mode` 与 `streamed` 标记（metrics 的显式降档证据）。"""
    from safetensors.torch import save_file

    p = tmp_path / "m.safetensors"
    save_file({"w": torch.zeros(100)}, str(p))
    spec = types.SimpleNamespace(stream_roles=("dit",))

    tight = EngineSession(device="cpu")
    monkeypatch.setattr(tight, "cuda", lambda: True)
    monkeypatch.setattr(tight, "probe_vram", lambda: {"usable_mib": 100})
    opts = tight._streaming_options(spec, {"quant": "int8"}, {"dit": p}, ("dit",))
    assert opts["dit_streaming"] is True
    assert tight.info["dit_load_mode"] == "block_stream"
    assert tight.info["streamed"]["dit"] is True

    roomy = EngineSession(device="cpu")
    monkeypatch.setattr(roomy, "cuda", lambda: True)
    monkeypatch.setattr(roomy, "probe_vram", lambda: {"usable_mib": 100_000})
    opts2 = roomy._streaming_options(spec, {}, {"dit": p}, ("dit",))
    assert opts2["dit_streaming"] is False
    assert roomy.info["dit_load_mode"] == "resident"
    assert roomy.info["streamed"]["dit"] is False


def test_streaming_env_override_forces_mode(monkeypatch, tmp_path):
    """`NEO_<ROLE>_STREAM` 是验证口径的强制开关：1 = 强制流式（显存再足也流）。"""
    from safetensors.torch import save_file

    p = tmp_path / "m.safetensors"
    save_file({"w": torch.zeros(100)}, str(p))
    spec = types.SimpleNamespace(stream_roles=("dit",))
    session = EngineSession(device="cpu")
    monkeypatch.setattr(session, "cuda", lambda: True)
    monkeypatch.setattr(session, "probe_vram", lambda: {"usable_mib": 100_000})
    monkeypatch.setenv("NEO_DIT_STREAM", "1")
    opts = session._streaming_options(spec, {}, {"dit": p}, ("dit",))
    assert opts["dit_streaming"] is True and session.info["dit_load_mode"] == "block_stream"


def test_resident_budget_env_override(monkeypatch, tmp_path):
    """`NEO_<ROLE>_RESIDENT_BUDGET_MIB` = 验证用强制预算：覆盖自动值（可用 − margin），
    装载期与每发起点的 rebalance 同一口径；非法值显式失败（不静默忽略）。"""
    from safetensors.torch import save_file

    from neolab.core.session import STREAM_MARGIN_MIB
    from neolab.families.base import EngineError

    p = tmp_path / "m.safetensors"
    save_file({"w": torch.zeros(100)}, str(p))
    spec = types.SimpleNamespace(stream_roles=("dit",))
    session = EngineSession(device="cpu")
    monkeypatch.setattr(session, "cuda", lambda: True)
    monkeypatch.setattr(session, "probe_vram", lambda: {"usable_mib": 10_000})

    assert session._residency_budget_mib(spec, {}, "dit") == 10_000 - STREAM_MARGIN_MIB

    monkeypatch.setenv("NEO_DIT_RESIDENT_BUDGET_MIB", "4242")
    assert session._residency_budget_mib(spec, {}, "dit") == 4242
    # 装载期口径同值（流式档的 budget 键走同一函数）
    monkeypatch.setenv("NEO_DIT_STREAM", "1")
    opts = session._streaming_options(spec, {"quant": "int8"}, {"dit": p}, ("dit",))
    assert opts["dit_streaming"] is True and opts["dit_resident_budget_mib"] == 4242

    monkeypatch.setenv("NEO_DIT_RESIDENT_BUDGET_MIB", "-5")
    assert session._residency_budget_mib(spec, {}, "dit") == 0   # 负预算夹到 0（全流故障安全）

    monkeypatch.setenv("NEO_DIT_RESIDENT_BUDGET_MIB", "abc")
    with pytest.raises(EngineError):
        session._residency_budget_mib(spec, {}, "dit")


def test_vram_sim_cap_clamps_decision_readings(monkeypatch):
    """`NEO_VRAM_SIM_MIB` = 模拟总显存（验证旋钮）：决策端读数钳制、used 守恒
    （free = cap − used，下限 0）；>= 真实 total 或未设 = 不钳制；非法值显式失败。
    只模拟决策不模拟物理——分配仍落真卡，门禁/降档/池阈值按小卡算。"""
    from neolab.families.base import EngineError

    session = EngineSession(device="cuda")
    monkeypatch.setattr(session, "cuda", lambda: True)
    # 假卡：total 24427 MiB、free 22839（used 1588）；缓存块 = reserved − allocated = 200
    monkeypatch.setattr(torch.cuda, "mem_get_info",
                        lambda dev=None: (22839 * 2**20, 24427 * 2**20))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: 100 * 2**20)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: 300 * 2**20)

    probe = session.probe_vram()
    assert (probe["total_mib"], probe["driver_free_mib"], probe["usable_mib"]) == (
        24427, 22839, 22839 + 200)
    assert session.free_vram_mib() == 22839

    monkeypatch.setenv("NEO_VRAM_SIM_MIB", "16384")
    probe = session.probe_vram()
    # used 守恒：free = 16384 − 1588 = 14796；usable 跟着钳制值走
    assert (probe["total_mib"], probe["driver_free_mib"]) == (16384, 14796)
    assert probe["usable_mib"] == 14796 + 200
    assert session.free_vram_mib() == 14796

    monkeypatch.setenv("NEO_VRAM_SIM_MIB", "32768")     # >= 真实 total = 不钳制
    probe = session.probe_vram()
    assert (probe["total_mib"], probe["driver_free_mib"]) == (24427, 22839)

    monkeypatch.setenv("NEO_VRAM_SIM_MIB", "1000")      # used 超模拟容量 → free 夹 0
    probe = session.probe_vram()
    assert (probe["total_mib"], probe["driver_free_mib"]) == (1000, 0)

    monkeypatch.setenv("NEO_VRAM_SIM_MIB", "abc")
    with pytest.raises(EngineError):
        session.probe_vram()
    with pytest.raises(EngineError):
        session.free_vram_mib()


def test_stream_margin_hook_overrides_default_margin(monkeypatch, tmp_path):
    """足迹感知余量：家族钩子声明值替换核心默认余量，且钩子收到 options（足迹输入）；
    小余量驻卡 / 大余量流式 两向都按声明值判。"""
    from safetensors.torch import save_file

    p = tmp_path / "m.safetensors"
    save_file({"w": torch.zeros(100)}, str(p))
    seen = {}

    def margin(role, options):
        seen["role"] = role
        seen["options"] = options
        return 50_000 if int(options.get("frames") or 0) > 100 else 10

    spec = types.SimpleNamespace(stream_roles=("dit",), stream_margin_mib=margin)
    session = EngineSession(device="cpu")
    monkeypatch.setattr(session, "cuda", lambda: True)
    monkeypatch.setattr(session, "probe_vram", lambda: {"usable_mib": 10_000})

    tight = session._streaming_options(spec, {"frames": 200}, {"dit": p}, ("dit",))
    assert tight["dit_streaming"] is True
    assert session.info["dit_load_mode"] == "block_stream"

    roomy = session._streaming_options(spec, {"frames": 56}, {"dit": p}, ("dit",))
    assert roomy["dit_streaming"] is False
    assert session.info["dit_load_mode"] == "resident"
    assert seen["role"] == "dit" and seen["options"]["frames"] == 56


def test_stream_margin_hook_none_falls_back_to_default(monkeypatch, tmp_path):
    """钩子给 None / 家族没挂钩子 = 核心默认余量（旧判据逐条不变）。"""
    from safetensors.torch import save_file

    p = tmp_path / "m.safetensors"
    save_file({"w": torch.zeros(100)}, str(p))

    def decide(spec, usable):
        session = EngineSession(device="cpu")
        monkeypatch.setattr(session, "cuda", lambda: True)
        monkeypatch.setattr(session, "probe_vram", lambda: {"usable_mib": usable})
        return session._streaming_options(spec, {}, {"dit": p}, ("dit",))["dit_streaming"]

    none_hook = types.SimpleNamespace(stream_roles=("dit",),
                                      stream_margin_mib=lambda role, options: None)
    assert decide(none_hook, 2_500) is True          # 默认余量 3072：0+3072 > 2500
    assert decide(none_hook, 3_100) is False         # 0+3072 <= 3100
    bare = types.SimpleNamespace(stream_roles=("dit",))
    assert decide(bare, 2_500) is True and decide(bare, 3_100) is False


def test_streamed_role_keeps_layout_and_lands_cpu():
    """流式档角色的驻留政策：vram 兑现不了（整副放不放得下正是流式的前提）→ 落 cpu 账；
    不跑 module_to_cpu/module_to_device（布局本来就是可复用状态），freed 记 0 不记整副
    （没搬张量却报"省了显存"就是假账）；promote 跳过（整副升回 = 块组全上卡）。"""
    session = EngineSession(device="cpu")
    session.get_assets(_stub_spec(), PATHS, roles=("te",))
    session.info["streamed"]["te"] = True
    session.info["te_load_mode"] = "block_stream"
    session.info["resident_bytes"]["te"] = 6 * 2**30

    mode, freed, pinned = session.keep_role("te", RESIDENCY_VRAM)
    assert (mode, freed, pinned) == (RESIDENCY_CPU, 0, False)
    assert session.info["residency"]["te"] == RESIDENCY_CPU
    assert session.assets["te"] is not None                 # 角色留着（复用不重读磁盘）

    session.promote_roles(("te",))                          # 流式档：不升回
    assert session.info["residency"]["te"] == RESIDENCY_CPU
    assert not session.info.get("promote_counts")

    mode, freed, _ = session.keep_role("te", RESIDENCY_OFF)  # off 照常释放
    assert mode == RESIDENCY_OFF and freed == 6 * 2**30
    assert session.assets["te"] is None


def test_stage_seconds_comes_from_snapshot_timestamps():
    """逐阶段墙钟只吃快照时间戳：同名阶段累加，没有 `t` 的旧记录跳过不猜。

    第一条快照的差分局点是"会话起点"（`stage_seconds` 从 0 起算），所以第一格近 0 是口径，
    不是丢账 —— 阶段之间的耗时才是这条要执法的。
    """
    session = EngineSession(device="cpu")
    session.snapshot("dit_load")
    time.sleep(0.02)
    session.snapshot("condition")
    out = session.stage_seconds()
    assert set(out) == {"dit_load", "condition"}
    assert out["condition"] >= 0.015
    session.snapshot("decode")
    total = sum(session.stage_seconds().values())
    assert total >= out["condition"]                                  # 累加不吞前段
    session.info["stages"].append({"stage": "legacy"})                # 旧形状（无 t）
    assert "legacy" not in session.stage_seconds()



@needs_gpu
def test_start_job_zeroes_the_stage_clock_and_keeps_the_ledgers():
    """常驻会话连发：阶段墙钟按发归零，装载/升回/驻留三本账跨发累积（证据不能被抹）。

    本机实测过的假账：warm 会话连发时阶段名重复，跨发差分把前一发的耗时并进后一发
    （`dit_load` 累到 300 s）。归零只作用在时间轴上。
    """
    session = EngineSession(device="cpu")
    spec = _stub_spec()
    session.get_assets(spec, PATHS, roles=("te",))
    session.snapshot("dit_load")
    assert session.keep_role("te", RESIDENCY_CPU)[0] == RESIDENCY_CPU
    session.get_assets(spec, PATHS, roles=("te",))       # 复用 = 升回，不重读
    ledgers = (dict(session.info["load_counts"]), dict(session.info["promote_counts"]),
               dict(session.info["residency"]))
    assert session.info["promote_counts"] == {"te": 1}
    assert session.stage_seconds()["dit_load"] >= 0.0

    session.start_job()
    assert session.stage_seconds() == {}                       # 时间轴归零
    assert (session.info["load_counts"], session.info["promote_counts"],
            session.info["residency"]) == ledgers              # 三本账原样留着


def test_quantized_tensor_weights_survive_the_cpu_roundtrip():
    """驻留政策的硬前提：直挂量化张量能落 CPU 也能升回卡上（int8 码不落 CPU 就整发降级）。"""
    from neolab.quant import mount

    lin = nn.Module()
    lin.weight = mount.qt_from(torch.zeros(64, 32, dtype=torch.int8).cuda(),
                               torch.full((64,), 0.01).cuda(), torch.bfloat16)
    host = nn.Module()
    host.lin = lin
    moved, _ = mount.module_to_cpu(host)
    assert moved and str(lin.weight.device) == "cpu"
    assert sum(1 for p in host.parameters()) == 0            # 直挂权重不是 Parameter
    mount.module_to_device(host, "cuda")
    assert str(lin.weight.device) == "cuda:0"


# ------------------------------------------------- 批次 3：解码前 DiT 驻留 + pinned 宿主缓冲复用
@needs_gpu
def test_dit_cpu_residency_replaces_the_disk_reread():
    """批次 3 主判据：DiT 落 CPU 常驻后，下一发只付一次升回，`load_counts` **不涨**。

    这就是"每发重读 6.5 GiB"变成"每发搬一次 pinned 6.5 GiB"的那本账：`load_counts.dit`
    1→1（不重读）、`promote_counts.dit` 1（升回一次）。两者都是政策兑现的证据。
    """
    session = EngineSession(device="cuda")
    spec = _stub_spec(width=256)
    session.get_assets(spec, PATHS, roles=("dit",))
    assert session.info["load_counts"] == {"dit": 1}
    mode, freed, pinned = session.keep_role("dit", RESIDENCY_CPU)
    assert mode == RESIDENCY_CPU and freed > 0 and pinned
    assert _param_devices(session, "dit") == {"cpu"}

    session.get_assets(spec, PATHS, roles=("dit",))     # 下一发：复用 = 升回
    assert _param_devices(session, "dit") == {"cuda:0"}
    assert session.info["promote_counts"] == {"dit": 1}
    assert session.info["load_counts"] == {"dit": 1}    # 零重读
    assert session.info["host_shadow_bytes"]["dit"] > 0  # CPU 侧成本有账


@needs_gpu
def test_host_shadow_is_reused_across_demote_promote_cycles():
    """pinned 宿主缓冲跨发复用：第二次落 CPU 是原地覆盖，不是重新分配 + 重新页锁定。"""
    from neolab.quant import mount

    session = EngineSession(device="cuda")
    model = session.get_assets(_stub_spec(width=256), PATHS, roles=("dit",))["dit"]

    assert session.keep_role("dit", RESIDENCY_CPU)[0] == RESIDENCY_CPU
    shadow_bytes = mount.host_shadow_bytes(model)
    first = [p.data.data_ptr() for p in model.parameters()]   # 落 CPU 后参数就是影子缓冲本体
    assert shadow_bytes > 0 and first and all(first)

    session.get_assets(_stub_spec(width=256), PATHS, roles=("dit",))   # 升回卡上（影子留着）
    assert mount.host_shadow_bytes(model) == shadow_bytes
    assert session.keep_role("dit", RESIDENCY_CPU)[0] == RESIDENCY_CPU
    assert [p.data.data_ptr() for p in model.parameters()] == first          # 同一块内存
    assert mount.host_shadow_bytes(model) == shadow_bytes                   # 没有新分配


@needs_gpu
def test_release_role_drops_the_pinned_host_shadow():
    """落档转 "off" = 影子缓冲真的还回去：页锁定内存留着就是白占 RAM（连发前的 RAM 账）。"""
    from neolab.quant import mount

    session = EngineSession(device="cuda")
    model = session.get_assets(_stub_spec(width=256), PATHS, roles=("dit",))["dit"]
    session.keep_role("dit", RESIDENCY_CPU)
    shadow = mount.host_shadow_bytes(model)
    assert shadow > 0

    assert session.release_role("dit") > 0
    assert mount.host_shadow_bytes(model) == 0
    assert session.info["host_shadow_dropped_bytes"] >= shadow
    assert session.assets["dit"] is None


def test_partial_residency_moves_only_the_resident_subset():
    """partial 角色的落档/升回只走控制器（常驻子集），整副不动；释放时连 hook 一起卸。"""
    calls = []

    class _Ctl:
        total_blocks = 7
        resident_blocks = 3

        def rebalance(self, budget):
            calls.append(("rebalance", budget))
            return self.resident_blocks

        def offload(self):
            calls.append(("offload",))
            return 3 * 2**20, True

        def promote(self):
            calls.append(("promote",))

        def remove(self):
            calls.append(("remove",))

    session = EngineSession(device="cpu")
    session.assets = {"dit": nn.Linear(2, 2), "dit_partial": _Ctl()}
    session.info = {"resident_bytes": {"dit": 9 * 2**20}, "streamed": {}, "residency": {}}

    mode, freed, pinned = session.keep_role("dit", RESIDENCY_CPU)
    assert (mode, freed, pinned) == (RESIDENCY_CPU, 3 * 2**20, True)
    assert calls[-1] == ("offload",)

    mode, freed, pinned = session.keep_role("dit", RESIDENCY_VRAM)
    assert (mode, freed, pinned) == (RESIDENCY_VRAM, 0, False)
    assert calls[-1] == ("promote",)

    session.promote_roles(("dit",))          # partial 角色不让 promote_roles 整副升回
    session.release_role("dit")
    assert "dit_partial" not in session.assets
    assert calls[-1] == ("remove",)


# ------------------------------------------------- 模拟旋钮参数化（显式参数 > env > 未设）
def _stub_card(monkeypatch, free_mib=22839, total_mib=24427):
    """一张桩卡（决策端读数全走桩）：used = total − free，模拟钳制按 used 守恒算。"""
    session = EngineSession(device="cuda")
    monkeypatch.setattr(session, "cuda", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info",
                        lambda dev=None: (free_mib * 2**20, total_mib * 2**20))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: 0)
    return session


def test_sim_vram_param_wins_over_env(monkeypatch):
    """`--sim-vram-mib` 显式参数：优先级 = 显式参数 > env > 未设；未设 = env 行为逐位不变。"""
    from neolab.families.base import EngineError

    monkeypatch.setenv("NEO_VRAM_SIM_MIB", "8192")
    plain = _stub_card(monkeypatch)
    # 未给显式参数 = env 口径（used 守恒：free = 8192 − (24427 − 22839) = 6604）
    assert plain.probe_vram()["total_mib"] == 8192
    assert plain.free_vram_mib() == 6604
    assert plain.sim_vram_state() == {"cap_mib": 8192, "source": "env"}

    # 显式参数赢过 env：cap 16384 → free = 16384 − 1588 = 14796
    capped = EngineSession(device="cuda", sim_vram_mib="16384")
    monkeypatch.setattr(capped, "cuda", lambda: True)
    assert capped.probe_vram()["total_mib"] == 16384
    assert capped.free_vram_mib() == 14796
    assert capped.sim_vram_state() == {"cap_mib": 16384, "source": "param"}
    assert plain.probe_vram()["total_mib"] == 8192          # env 腿不受另一会话影响

    # 未设参数也未设 env = 不钳制（既往行为）
    monkeypatch.delenv("NEO_VRAM_SIM_MIB")
    bare = _stub_card(monkeypatch)
    assert bare.probe_vram()["total_mib"] == 24427
    assert bare.sim_vram_state() == {"cap_mib": None, "source": "unset"}


def test_sim_vram_param_invalid_fails_at_construction(monkeypatch):
    """非法显式参数 = 构造期即 `residency_unsupported` 显式失败（与 env 同口径、不静默）。"""
    from neolab.families.base import EngineError

    monkeypatch.setenv("NEO_VRAM_SIM_MIB", "8192")          # env 合法也救不了非法参数
    with pytest.raises(EngineError) as exc:
        EngineSession(device="cuda", sim_vram_mib="abc")
    assert exc.value.code == "residency_unsupported"
    with pytest.raises(EngineError):
        EngineSession(device="cuda", sim_vram_mib="12.5")
    # int 直通（调用侧已归一的形状）
    assert EngineSession(device="cuda", sim_vram_mib=16384).sim_vram_mib == 16384


def test_plan_decisions_reports_modes_budget_and_residency(monkeypatch, tmp_path):
    """`plan_decisions`（`neolab plan` 的执法面）：与装载期同一套决策函数、逐条带理由。

    紧卡（可用 100 MiB）：流式档判 block_stream + partial 预算 = 可用 − 余量（可为 0）；
    预算提醒给预估 vs 可用；驻留档预测按家族声明 + 请求位，余量/需求账随行。
    """
    from safetensors.torch import save_file

    p = tmp_path / "m.safetensors"
    save_file({"w": torch.zeros(1000)}, str(p))
    for knob in ("NEO_VRAM_SIM_MIB", "NEO_DIT_STREAM", "NEO_DIT_RESIDENT_BUDGET_MIB"):
        monkeypatch.delenv(knob, raising=False)
    spec = types.SimpleNamespace(
        id="planfam", budget_peak_mib=18000, budget_by_quant={},
        stream_roles=("dit",), stream_margin_mib=None,
        te_unload_after_condition=True, release_role_after_condition="dit",
        te_residency="vram", offload_after_condition=(),
        unload_dit_before_decode=False, release_role_before_decode="", dit_residency="off")
    monkeypatch.setattr(torch.cuda, "mem_get_info",
                        lambda dev=None: (100 * 2**20, 24427 * 2**20))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: 0)
    session = EngineSession(device="cuda")
    monkeypatch.setattr(session, "cuda", lambda: True)

    out = session.plan_decisions(spec, {"dit": p}, {"quant": "int8"})
    assert out["sim"] == {"cap_mib": None, "source": "unset"}
    assert out["probe"]["usable_mib"] == 100
    assert out["budget"]["predicted_peak_mib"] == 18000
    assert out["budget"]["over_mib"] == 18000 - 100          # 预估 > 可用：提醒素材
    dit = out["roles"]["dit"]
    assert dit["mode"] == "block_stream"                     # est(~0) + 3072 > 100
    assert dit["margin_mib"] == STREAM_MARGIN_MIB
    assert dit["partial_budget_mib"] == 0                    # max(0, 100 − 3072)
    assert "est" in dit["reason"] and "block_stream" in dit["reason"]
    te = out["residency"]["dit"]
    assert te["want"] == "vram" and te["predicted"] == "vram"
    assert te["room_mib"] == 0 and te["need_mib"] >= 0       # 余量/需求账随行（复升回参考）
    assert out["margins"]["stream_default_mib"] == STREAM_MARGIN_MIB


# ------------------------------------------------- 驻留流水账：逐条落账 + 跨 unload 存活 + 帽子
def test_residency_log_records_load_keep_release_with_session_relative_time():
    """流水账逐条落账：load（带 gib / mode）/ keep / release，t = 会话起算秒。
    监控页「驻留流水」与事后分析吃这份，事件字段必须齐。"""
    session = EngineSession(device="cpu")
    session.get_assets(_stub_spec(), PATHS, roles=("te",))
    load = session.residency_log[-1]
    assert (load["event"], load["role"]) == ("load", "te")
    assert "gib" in load and "mode" in load and load["t"] >= 0
    assert load["at"] > 0                       # 墙钟秒（与让卡账同口径，页面绝对时间用）
    session.keep_role("te", RESIDENCY_CPU)
    keep = session.residency_log[-1]
    assert keep["event"] == "keep" and keep["want"] == RESIDENCY_CPU
    session.release_role("te")
    release = session.residency_log[-1]
    assert release["event"] == "release" and "freed_gib" in release
    assert [row["event"] for row in session.residency_log] == ["load", "keep", "release"]
    assert session.status()["residency_log"] == session.residency_log


def test_residency_log_survives_unload_and_respects_the_cap():
    """跨发跨 unload 的证据（与让卡账同纪律：挂 self 不挂 info）：unload 清 info 不清流水账；
    超 RESIDENCY_LOG_CAP 截旧留新。"""
    session = EngineSession(device="cpu")
    session.get_assets(_stub_spec(), PATHS, roles=("te",))
    for i in range(RESIDENCY_LOG_CAP + 10):
        session._log_residency("promote", role="te", pinned=bool(i % 2))
    assert len(session.residency_log) == RESIDENCY_LOG_CAP
    assert session.residency_log[-1]["role"] == "te"          # 最新的在尾部
    session.unload()
    assert session.info == {}
    assert len(session.residency_log) == RESIDENCY_LOG_CAP
