"""P3 统一生命周期：出图与出片共用同一份阶段机（engine/pipeline.py）。

口径：
  1 阶段顺序与快照名是共享契约 —— 出图/出片的 metrics 必须能逐段对齐；
  2 LoRA 只在采样期生效，采样失败/取消/解码失败都必须卸（会话复用的前提）；
  3 TE 编完条件即卸、DiT 解码前卸 —— 卸载政策由阶段机保证，媒体侧不得自行卸；
  4 角色名是家族声明的契约键，核心侧零角色字面量。
"""
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.families import FAMILIES
from neolab.families.base import EngineError
from neolab.core.pipeline import (
    ENSURE_OPTION,
    StageRunner,
    lora_stats_empty,
    require_media_hooks,
)
from neolab.core.schema import GenerateRequest, VideoRequest

STAGE_NAMES = ["dit_load", "condition_load", "condition", "sampling", "decode_load",
               "decode"]
LORA_STAGE = "lora_apply"      # 仅带 LoRA 时出现（无 LoRA 不产生空阶段）
# 家族可以按名字查请求字段（解码角色开关）：字段集是请求契约，查空气必须失败
REQ_FIELDS = frozenset(GenerateRequest.__dataclass_fields__) | frozenset(
    VideoRequest.__dataclass_fields__)


class FakeSession:
    """最小会话替身：记录装载角色、阶段快照、卸载/驻留顺序与落档（CPU 上 snapshot 不落账，替身必须落）。"""

    def __init__(self, resident=None):
        self.device, self.dtype = "cpu", None
        self.info = {"stages": [], "resident_bytes": dict(resident or {}), "peak_bytes": 0,
                     "load_counts": {}, "promote_counts": {}, "residency": {}}
        self.assets = {}
        self.loaded = []
        self.released = []
        self.kept = []
        self.trims = []
        self.guards = []
        self.t0 = 0.0
        self.cond_cache = {}

    def cond_cache_get(self, key):
        """条件缓存读取替身（与 EngineSession 同口径：命中移到队尾）。"""
        if key not in self.cond_cache:
            return None
        entry = self.cond_cache.pop(key)
        self.cond_cache[key] = entry
        return entry

    def cond_cache_put(self, key, cond):
        """条件缓存写入替身（与 EngineSession 同口径：LRU 上限 4）。"""
        self.cond_cache[key] = cond
        while len(self.cond_cache) > 4:
            self.cond_cache.pop(next(iter(self.cond_cache)))

    def get_assets(self, spec, paths, options=None, roles=None, progress=None):
        want = tuple(roles) if roles else tuple(sorted(paths))
        self.loaded.append(want)
        for r in want:
            # 与 EngineSession 同口径：None / 缺位 = 重读（整卸逐出后 assets[role]=None 的那一发）；
            # 在场照留（setdefault 语义不变）。ensure 缝的重读靠这一条。
            if self.assets.get(r) is None:
                self.assets[r] = f"{r}-obj"
        return self.assets

    def snapshot(self, stage):
        self.info["stages"].append(stage)
        return {"stage": stage}

    def release_role(self, role, note=""):
        self.released.append(role)
        self.info["residency"].pop(role, None)
        return int(self.info["resident_bytes"].get(role, 0))

    def keep_role(self, role, want="off"):
        """驻留落档替身："off" 退给 `release_role`（出厂政策），其余档只记账 —— CPU 替身没有卡，搬张量无意义。"""
        self.kept.append((role, want))
        if want == "off":
            return "off", self.release_role(role), False
        self.info["residency"][role] = want
        return want, 0, want == "cpu"

    def trim_pool(self, note=""):
        """解码前交还缓存池（替身只记账：池政策要能被执法，不能悄悄不调）。"""
        self.trims.append(note)

    def fragmentation_guard(self, note="", threshold=0.25):
        """阶段边界碎片守卫替身：只记账（守卫位置要能被执法，不能悄悄不调）。"""
        self.guards.append(note)
        return False

    def run_guarded(self, fn, context, **extra):
        """运行期显存兜底替身：直通调用（兜底契约由 test_engine_vram_budget.py 专测）。"""
        return fn()



def make_spec(**over):
    base = {"id": "fakefam", "media": "image",
            "condition_roles": ("te", "vae"), "sampling_roles": ("dit",),
            "decode_roles": ("vae",),
            "video_condition_roles": ("te", "vae_video"), "video_sampling_roles": ("dit",),
            "video_decode_roles": ("vae_video", "vae_audio"),
            "ref_condition_roles": ("vae",), "decode_role_flags": {},
            "release_role_after_condition": "te", "release_role_before_decode": "dit",
            "te_unload_after_condition": True, "unload_dit_before_decode": True,
            "condition": lambda assets, req, dev, dt: {"embeds": 1},
            "apply_loras": None, "release_loras": None}

    base.update(over)
    return types.SimpleNamespace(**base)


def make_req(lora=None, **over):
    req = {"family": "fakefam", "lora": lora or [], "steps": 2, "sampler": "euler",
           "refs": None, "residency": "", "dit_residency": ""}

    req.update(over)
    return types.SimpleNamespace(**req)



PATHS = {"dit": "d.safetensors", "te": "t.safetensors", "vae": "v.safetensors"}


def run_skeleton(spec=None, session=None, req=None, run=None, decode=None, paths=None):
    """把阶段机跑满一遍，返回 (runner, session, 采样返回值)。"""
    spec, session, req = spec or make_spec(), session or FakeSession(), req or make_req()
    runner = StageRunner(req, spec, session, paths or PATHS)
    runner.load_dit()
    runner.condition(runner.condition_roles())
    res = runner.sampling(run or (lambda assets: {"x": 1, "peak_bytes": 11}))
    runner.decode(runner.decode_roles(), decode or (lambda assets: {"img": 1}))
    return runner, session, res



def test_fragmentation_guard_fires_only_for_te_first_families():
    """守卫位置 = TE 先行家族装 DiT 之前（TE 卸完 → DiT 全新 malloc 的边界，E1 实测）。

    DiT 先行家族不在这里触发（条件边界另有一道，下条测试专测）。
    守卫不是阶段：阶段名契约不变（dit_load 照旧只此一条）。
    """
    for flag, expect in ((True, 1), (False, 0)):
        session = FakeSession()
        spec = make_spec(condition_before_dit=flag)
        runner = StageRunner(make_req(), spec, session, PATHS)
        runner.load_dit()
        assert len(session.guards) == expect, f"condition_before_dit={flag}"
        assert session.info["stages"] == ["dit_load"]


def test_ensure_role_reloads_evicted_role():
    """ensure 缝（ENSURE_OPTION）：host_ram 闸整卸把 CPU 常驻角色逐出后，家族钩子经
    `assets[ENSURE_OPTION](role)` 按已解析路径重读（核心不写角色名 —— 家族递自己的角色名）。
    实测 8d515afe：显式带 models.video_vae 也救不回 —— 逐出发生在装载期、与请求明说与否无关；
    锚点 / 参考行在采样期才消费 VAE，那时已被逐出。重读走会话 get_assets（同 cache_key 复用命中）。"""
    session = FakeSession()
    runner = StageRunner(make_req(), make_spec(), session, PATHS)
    runner.load_dit()
    assert ENSURE_OPTION in runner.assets, "ensure 缝必须挂进 assets"
    assert runner.assets.get("vae") is None
    runner.assets["vae"] = None                       # 模拟被整卸逐出
    assert runner.assets[ENSURE_OPTION]("vae") == "vae-obj"
    assert ("vae",) in session.loaded, "重读经会话 get_assets"
    n = len(session.loaded)
    assert runner.assets[ENSURE_OPTION]("dit") == "dit-obj"
    assert len(session.loaded) == n, "在场角色 no-op，不重读"
    assert runner.assets[ENSURE_OPTION]("nonexistent") is None, "解析路径外的角色给 None"


def test_post_condition_guard_covers_the_sampling_boundary():
    """条件边界碎片守卫（q21 512² 步时回归修复，reports §7.4）：TE 安置完 → 采样开跑，
    池里留住 TE 大段，不 trim 则采样期 reserved 顶过物理显存走 WDDM 溢页（实测步时
    0.08→4.6 s/step、采样 reserved 31.5GB > 24.4GB）。调用点要能被执法：无论 TE 卸不卸，
    `condition()` 收尾必须调 `fragmentation_guard("post_condition")` —— 阈值触不触发是
    会话的事（子显存家族自闸），调用点不能悄悄不调。"""
    for flag in (True, False):
        session = FakeSession()
        spec = make_spec(te_unload_after_condition=flag)
        runner = StageRunner(make_req(), spec, session, PATHS)
        runner.condition(runner.condition_roles())
        assert session.guards == ["post_condition"], f"te_unload_after_condition={flag}"
        assert session.info["stages"] == ["condition_load", "condition"]


# ---------------------------------------------------------------- 1 共享骨架
def test_stage_skeleton_is_shared_by_image_and_video():
    """出图与出片必须走同一个阶段机：自己排阶段 = 第二份生命周期实现。"""
    for media in ("image.py", "video.py"):
        src = (ROOT / f"src/neolab/core/{media}").read_text(encoding="utf-8")
        assert "StageRunner" in src and "step_trace" in src
        for call in ("runner.load_dit(", "runner.condition(", "runner.sampling(",
                     "runner.decode("):
            assert call in src, f"{media} 缺 {call}"
        # 阶段快照/卸载/装载/LoRA 钩是阶段机的职责，媒体侧不得自己碰
        for banned in ('session.release_role(', 'session.get_assets(', 'spec.apply_loras',
                       'spec.release_loras', '"te"', '"vae"', '"dit"', '"video_vae"',
                       '"audio_vae"', '"upscaler"') + tuple(f'"{s}"' for s in STAGE_NAMES):
            assert banned not in src, f"{media} 越界：{banned}"
        # 媒体侧只允许一个自有阶段快照（出片采样内部的流分配账），且不得复用共享阶段名
        assert src.count("session.snapshot(") <= 1, f"{media} 越界：自创阶段快照"
        if src.count("session.snapshot(") == 1:
            assert 'session.snapshot("streams")' in src, f"{media} 越界：阶段快照名"


def test_stage_names_are_the_shared_contract():
    """快照名序列是出图/出片 metrics 对齐的依据，改名必须显式改契约。"""
    _, session, _ = run_skeleton()
    assert session.info["stages"] == STAGE_NAMES
    assert session.loaded[0] == ("dit",)          # DiT 先装（骨架实体化瞬态要在空卡上吸收）
    assert "te" in session.loaded[1] and "vae" not in session.loaded[1]


def test_both_media_cores_inject_shape_into_load_options():
    """出图/出片两侧都要把请求形状注入装载 options（足迹感知钩子的输入：流式余量 /
    预算 advisory 瞬态项；cache_key 白名单不吃它们）。一侧漏注入 = 钩子在那侧读不到
    形状，advisory/余量静默退档基准——注入是调用点契约，形状缺失时钩子回退是家族的事。"""
    for media, keys in (("image.py", ('"width"', '"height"')),
                        ("video.py", ('"width"', '"height"', '"frames"'))):
        src = (ROOT / f"src/neolab/core/{media}").read_text(encoding="utf-8")
        for key in keys:
            assert f"setdefault({key}" in src, f"{media} 未注入形状键 {key}"


def test_condition_before_dit_order_is_the_te_first_contract():
    """meta 骨架家族（condition_before_dit=True，如 krea2）走"条件先装"：TE 编码→卸 TE→
    再装 DiT，避免 DiT+TE 同驻顶高 allocated 峰值（krea2 实测 22G→目标 13G）。出图/出片核心
    按该标志切装载顺序；这里验证阶段机侧：以 TE-first 序驱动时，阶段名与加载序按契约表翻转。"""
    spec = make_spec(condition_before_dit=True)
    session = FakeSession()
    runner = StageRunner(make_req(), spec, session, PATHS)
    runner.condition(runner.condition_roles())    # 条件塔先装（空卡上）
    runner.load_dit()                        # DiT 在条件之后才装
    runner.sampling(lambda assets: {"x": 1, "peak_bytes": 11})
    runner.decode(runner.decode_roles(), lambda assets: {"img": 1})
    assert session.info["stages"] == ["condition_load", "condition", "dit_load",
                                      "sampling", "decode_load", "decode"]
    assert session.loaded[0] == ("te",)           # 条件角色先装，DiT 不再 first
    assert session.loaded[1] == ("dit",)     # DiT 在条件之后装载


@pytest.mark.heavy
def test_video_uses_the_same_stage_names():
    """出片侧的角色声明走 video_*，快照名与出图同表（同一份阶段机，不是第二份实现）。"""
    spec = make_spec(media="video")
    session = FakeSession()
    paths = {"dit": "d.safetensors", "te": "t.safetensors", "vae_video": "v.safetensors",
             "vae_audio": "a.safetensors"}
    runner = StageRunner(make_req(), spec, session, paths)
    runner.load_dit()
    runner.condition(runner.condition_roles())
    runner.sampling(lambda assets: {"x": 1, "peak_bytes": 3})
    runner.decode(runner.decode_roles(), lambda assets: {"frames": 1})
    assert session.info["stages"] == STAGE_NAMES
    assert session.loaded[0] == ("dit",)
    assert session.loaded[1] == ("te", "vae_video")   # 采样常驻角色不在条件阶段重复装
    assert session.loaded[-1] == ("vae_video", "vae_audio")


def test_decode_role_flags_gate_optional_roles():
    """解码角色开关由家族声明（role -> req 字段名）：开关关着就不装（显存账）。"""
    spec = make_spec(media="video", video_decode_roles=("vae_video", "vae_audio", "preview",
                                                        "upscaler"),
                     decode_role_flags={"preview": "tae", "upscaler": "upscale"})
    paths = {"dit": "d.safetensors", "vae_video": "v.safetensors",
             "vae_audio": "a.safetensors", "preview": "p.safetensors",
             "upscaler": "u.safetensors"}
    off = StageRunner(make_req(tae=False, upscale=0.0), spec, FakeSession(), paths)
    assert off.decode_roles() == ("vae_video", "vae_audio")
    on = StageRunner(make_req(tae=True, upscale=1.3), spec, FakeSession(), paths)
    assert on.decode_roles() == ("vae_video", "vae_audio", "preview", "upscaler")
    # 家族没声明开关的角色必装；路径里没有的角色不装（不猜）
    plain = make_spec(media="video", decode_role_flags={},
                      video_decode_roles=("vae_video", "vae_audio", "preview", "upscaler"))
    assert StageRunner(make_req(tae=False, upscale=0.0), plain, FakeSession(),
                       paths).decode_roles() == ("vae_video", "vae_audio", "preview", "upscaler")
    assert StageRunner(make_req(tae=False, upscale=0.0), plain, FakeSession(),
                       {"vae_video": "v", "vae_audio": "a"}).decode_roles() == \
        ("vae_video", "vae_audio")


def test_ref_condition_roles_gate_the_reference_encoder():
    """参考图编码角色只在请求带 refs 时装（无参考不装 VAE）；家族声明谁是参考角色。"""
    spec = make_spec()
    assert StageRunner(make_req(refs=None), spec, FakeSession(), PATHS).condition_roles() == \
        ("te",)
    assert StageRunner(make_req(refs=["a.png"]), spec, FakeSession(), PATHS).condition_roles() == \
        ("te", "vae")
    no_ref = make_spec(ref_condition_roles=())
    assert StageRunner(make_req(refs=["a.png"]), no_ref, FakeSession(),
                       PATHS).condition_roles() == ("te", "vae")


# ---------------------------------------------------------------- 2 LoRA 生命周期
def test_lora_apply_and_release_pair_around_sampling():
    calls = []
    spec = make_spec(apply_loras=lambda a, r, d, dt: calls.append("apply") or {"stats": {"t": 1}},
                     release_loras=lambda a, s, d, dt: calls.append("release"))
    req = make_req(lora=[{"path": "l.safetensors", "strength": 1.0}])
    runner, session, _ = run_skeleton(spec=spec, req=req)
    assert calls == ["apply", "release"]
    assert runner.lora_stats == {"t": 1}
    assert "lora_apply" in session.info["stages"]


def test_lora_release_is_guaranteed_when_sampling_fails():
    calls = []
    spec = make_spec(apply_loras=lambda a, r, d, dt: calls.append("apply") or {"stats": {}},
                     release_loras=lambda a, s, d, dt: calls.append("release"))
    req = make_req(lora=[{"path": "l.safetensors", "strength": 1.0}])

    def boom(assets):
        raise EngineError("cuda_oom", "显存爆了")

    with pytest.raises(EngineError) as exc:
        run_skeleton(spec=spec, req=req, run=boom)
    assert exc.value.code == "cuda_oom"
    assert calls == ["apply", "release"]              # 失败也必卸


def test_lora_release_is_guaranteed_when_decode_fails():
    calls = []
    spec = make_spec(apply_loras=lambda a, r, d, dt: calls.append("apply") or {"stats": {}},
                     release_loras=lambda a, s, d, dt: calls.append("release"))
    req = make_req(lora=[{"path": "l.safetensors", "strength": 1.0}])

    def boom(assets):
        raise EngineError("decode_failed", "解码炸了")

    with pytest.raises(EngineError):
        run_skeleton(spec=spec, req=req, decode=boom)
    assert calls == ["apply", "release"]


def test_no_lora_means_no_hooks_touched():
    calls = []
    spec = make_spec(apply_loras=lambda a, r, d, dt: calls.append("apply"),
                     release_loras=lambda a, s, d, dt: calls.append("release"))
    runner, session, _ = run_skeleton(spec=spec)
    assert calls == [] and "lora_apply" not in session.info["stages"]
    assert runner.lora_stats == lora_stats_empty()


# ---------------------------------------------------------------- 2b 请求面插件生命周期（通用槽）
ADAPTER_STAGE = "adapter_apply"    # 仅带角色路径时出现（与 lora_apply 同纪律）


def make_plugin(role, **over):
    """PluginSpec 最小替身（阶段机只读 role/apply/release/stats_empty）。"""
    base = {"role": role, "apply": None, "release": None, "check": None,
            "stats_empty": None}
    base.update(over)
    return types.SimpleNamespace(**base)


def test_plugin_apply_and_release_pair_around_sampling():
    calls = []
    spec = make_spec(plugins=(make_plugin(
        "adapter",
        apply=lambda a, p, d, dt: calls.append(("apply", p)) or
        {"stats": {"file": "a.safetensors", "lora": 3, "overrides": 2, "scale": 1.0}},
        release=lambda a, s, d, dt: calls.append("release"),
        stats_empty=lambda: {"file": "", "lora": 0, "overrides": 0, "scale": 1.0}),))
    paths = dict(PATHS, adapter="a.safetensors")
    runner, session, _ = run_skeleton(spec=spec, req=make_req(), paths=paths)
    assert calls == [("apply", "a.safetensors"), "release"]
    assert runner.plugin_stats["adapter"] == {"file": "a.safetensors", "lora": 3,
                                              "overrides": 2, "scale": 1.0}
    assert ADAPTER_STAGE in session.info["stages"]


def test_plugin_release_is_guaranteed_when_sampling_fails():
    calls = []
    spec = make_spec(plugins=(make_plugin(
        "adapter",
        apply=lambda a, p, d, dt: calls.append("apply") or {"stats": {}},
        release=lambda a, s, d, dt: calls.append("release")),))
    paths = dict(PATHS, adapter="a.safetensors")

    def boom(assets):
        raise EngineError("cuda_oom", "显存爆了")

    with pytest.raises(EngineError) as exc:
        run_skeleton(spec=spec, req=make_req(), run=boom, paths=paths)
    assert exc.value.code == "cuda_oom"
    assert calls == ["apply", "release"]              # 失败也必卸（会话复用前提）


def test_no_plugin_path_means_hooks_untouched():
    calls = []
    spec = make_spec(plugins=(make_plugin(
        "adapter",
        apply=lambda a, p, d, dt: calls.append("apply"),
        release=lambda a, s, d, dt: calls.append("release"),
        stats_empty=lambda: {"file": ""}),))
    runner, session, _ = run_skeleton(spec=spec)      # PATHS 无 adapter 键
    assert calls == [] and ADAPTER_STAGE not in session.info["stages"]
    assert runner.plugin_stats == {"adapter": {"file": ""}}


def test_plugin_without_stats_empty_defaults_to_empty_dict():
    """stats_empty 未声明 = 空 dict（阶段机不猜键形；有路径时 apply 的 stats 照落账）。"""
    spec = make_spec(plugins=(make_plugin("adapter",
                                          apply=lambda a, p, d, dt: {"stats": {"x": 1}}),))
    runner, _, _ = run_skeleton(spec=spec, req=make_req(),
                                paths=dict(PATHS, adapter="a.safetensors"))
    assert runner.plugin_stats == {"adapter": {"x": 1}}
    runner2, _, _ = run_skeleton(spec=spec)           # 无路径 = 空账页
    assert runner2.plugin_stats == {"adapter": {}}


def test_lora_and_plugin_release_in_reverse_apply_order():
    calls = []
    spec = make_spec(
        plugins=(make_plugin("adapter",
                             apply=lambda a, p, d, dt: calls.append("adapter_apply") or
                             {"stats": {}},
                             release=lambda a, s, d, dt: calls.append("adapter_release")),),
        apply_loras=lambda a, r, d, dt: calls.append("lora_apply") or {"stats": {}},
        release_loras=lambda a, s, d, dt: calls.append("lora_release"))
    req = make_req(lora=[{"path": "l.safetensors", "strength": 1.0}])
    paths = dict(PATHS, adapter="a.safetensors")
    run_skeleton(spec=spec, req=req, paths=paths)
    assert calls == ["lora_apply", "adapter_apply", "adapter_release", "lora_release"]


# ---------------------------------------------------------------- 3 卸载政策
def test_te_unloads_right_after_condition():
    session = FakeSession(resident={"te": 4096})
    runner, _, _ = run_skeleton(session=session)
    assert session.released[0] == "te"
    assert runner.te_freed == 4096


def test_te_unload_policy_is_per_family():
    spec = make_spec(te_unload_after_condition=False)
    session = FakeSession(resident={"te": 4096})
    runner, _, _ = run_skeleton(spec=spec, session=session)
    assert session.released == ["dit"] and runner.te_freed == 0   # TE 常驻（政策由家族声明）


def test_dit_unloads_before_decode_load():
    session = FakeSession()
    run_skeleton(session=session)
    stages = session.info["stages"]
    assert "dit" in session.released
    assert stages.index("sampling") < stages.index("decode_load")
    assert session.loaded[-1] == ("vae",)             # 解码期只装解码角色


def test_dit_unload_policy_is_per_family():
    spec = make_spec(unload_dit_before_decode=False)
    session = FakeSession()
    run_skeleton(spec=spec, session=session)
    assert "dit" not in session.released


def test_peak_bytes_accumulates_across_stages():
    session = FakeSession()
    session.info["peak_bytes"] = 100
    runner, _, _ = run_skeleton(session=session,
                                run=lambda assets: {"x": 1, "peak_bytes": 900})
    assert session.info["peak_bytes"] == 900
    assert runner.peak_bytes == 900


# ---------------------------------------------------------------- 4 角色契约
def test_families_declare_their_roles():
    """角色名是家族声明的契约键：每个家族必须给齐条件/采样/解码角色与卸载政策角色名。"""
    for spec in FAMILIES.values():
        assert spec.condition_roles and spec.sampling_roles and spec.decode_roles
        assert "dit" in spec.sampling_roles
        assert "te" in spec.condition_roles
        assert "te" not in spec.sampling_roles and "te" not in spec.decode_roles
        # 卸载政策的角色名必须是家族真实声明的角色（政策不能指向不存在的角色）
        assert spec.release_role_after_condition in spec.condition_roles
        assert spec.release_role_before_decode in spec.sampling_roles
        # 参考编码角色必须是条件角色的子集（阶段机只在条件阶段裁剪它）
        assert set(spec.ref_condition_roles) <= set(spec.condition_roles)
        # 开关字段必须是请求上真实存在的字段（核心按名字查 req，不能查空气）
        for role, flag in spec.decode_role_flags.items():
            assert role in spec.decode_roles + spec.video_decode_roles
            assert flag in REQ_FIELDS, f"{spec.id}: 解码开关 {role}->{flag} 不是请求字段"
        if spec.media == "video":
            assert "dit" in spec.video_sampling_roles
            assert "te" in spec.video_condition_roles
            assert set(spec.video_sampling_roles) & set(spec.video_condition_roles) == set()
            assert set(spec.video_decode_roles) <= {r.role for r in spec.roles}



def test_core_has_zero_role_literals():
    """角色名只准住在 families/ 与 registry 的角色目录表；执行核心出现字面量就是家族知识漏进核心。"""
    import re
    pattern = re.compile(r"[\"'](te|vae|vae_video|vae_audio|vae_text|video_vae|audio_vae"
                         r"|dit|tae|upscaler)[\"'](?!:|\s*:)")
    core = ["image.py", "video.py", "pipeline.py", "sampler.py", "session.py", "jobs.py",
            "schema.py", "server.py", "manifest.py"]
    for name in core:
        p = ROOT / "src/neolab/core" / name
        if not p.is_file():
            continue
        hits = pattern.findall(p.read_text(encoding="utf-8"))
        assert not hits, f"{name} 出现角色字面量：{sorted(set(hits))}"


def test_media_hooks_guard_names_the_missing_hook():
    spec = make_spec(media="video", prepare_streams=None, predict_streams=lambda *a: None,
                     decode_video=lambda *a, **k: None)
    with pytest.raises(EngineError) as exc:
        require_media_hooks(spec, "prepare_streams", "predict_streams", "decode_video")
    assert exc.value.code == "capability_unsupported"
    assert "prepare_streams" in str(exc.value)
    assert "predict_streams" not in str(exc.value)


def test_lora_without_family_hooks_is_reported_as_zero():
    """家族没给卸钩时统计必须显式为 0（不能把注入状态藏进会话）。"""
    spec = make_spec(apply_loras=None, release_loras=None)
    req = make_req(lora=[{"path": "l.safetensors", "strength": 1.0}])
    runner, _, _ = run_skeleton(spec=spec, req=req)
    assert runner.lora_stats == {"targets": 0, "baked": 0, "bypass": 0, "unmapped": [],
                                 "forms": {}, "entries": []}


# ---------------------------------------------------------------- 5 条件塔驻留（M21）
def test_residency_default_off_is_the_legacy_release():
    """出厂默认（家族没声明驻留）= 编完即卸，与既往逐条一致（政策改动不裸改默认）。"""
    session = FakeSession(resident={"te": 4096})
    runner, _, _ = run_skeleton(session=session)
    assert runner.te_residency == "off" and session.released[0] == "te"


def test_family_residency_keeps_the_role_and_lands_in_metrics():
    """家族声明驻留 = 条件塔不进卸载表，落档由阶段机记（metrics 吃 runner 的落档）。"""
    spec = make_spec(te_residency="cpu")
    session = FakeSession(resident={"te": 4096})
    runner, _, _ = run_skeleton(spec=spec, session=session)
    assert runner.te_residency == "cpu" and runner.te_freed == 0
    assert "te" not in session.released and session.kept[0] == ("te", "cpu")


def test_request_residency_overrides_the_family_declaration():
    """请求档是显式要求（空串才落家族默认）：A/B 量"常驻换时间"要靠这一位。"""
    spec = make_spec(te_residency="cpu")
    session = FakeSession(resident={"te": 4096})
    runner, _, _ = run_skeleton(spec=spec, session=session, req=make_req(residency="off"))
    assert runner.te_residency == "off" and session.released[0] == "te"

    session2 = FakeSession(resident={"te": 4096})
    runner2, _, _ = run_skeleton(spec=spec, session=session2, req=make_req(residency=""))
    assert runner2.te_residency == "cpu" and "te" not in session2.released


# ---------------------------------------------------------------- 6 解码前 DiT 驻留（M21 批次 3）
def test_dit_policy_default_off_is_the_legacy_release():
    """出厂默认（家族没声明落档）= 解码前当场卸，与既往逐条一致（政策改动不裸改默认）。"""
    session = FakeSession(resident={"dit": 8192})
    runner, _, _ = run_skeleton(session=session)
    assert runner.dit_residency == "off" and runner.dit_freed == 8192
    assert session.released[-1] == "dit"
    assert ("dit", "off") in session.kept


def test_family_dit_residency_moves_instead_of_dropping():
    """家族声明落档 = 解码前不卸，而是搬到那一档（账进 `dit_residency`，与条件塔对称）。"""
    spec = make_spec(dit_residency="cpu")
    session = FakeSession(resident={"dit": 8192})
    runner, _, _ = run_skeleton(spec=spec, session=session)
    assert runner.dit_residency == "cpu" and runner.dit_freed == 0
    assert ("dit", "cpu") in session.kept
    assert session.info["residency"]["dit"] == "cpu"
    # 2026-12-25 真机账（一成一败交替的 decode_failed）：解码角色解码前统一升回卡上 ——
    # 驻留政策把解码权重留在宿主时，解码输入在卡上、权重在宿主 = RuntimeError 设备不一致。
    assert ("vae", "vram") in session.kept


def test_request_dit_residency_overrides_the_family_declaration():
    """请求位覆盖家族声明（A/B 量"DiT 常驻换时间"要靠这一位）。"""
    spec = make_spec(dit_residency="cpu")
    session = FakeSession(resident={"dit": 8192})
    runner, _, _ = run_skeleton(spec=spec, session=session,
                                req=make_req(dit_residency="off"))
    assert runner.dit_residency == "off" and "dit" in session.released

    session2 = FakeSession(resident={"dit": 8192})
    runner2, _, _ = run_skeleton(spec=spec, session=session2, req=make_req(dit_residency="vram"))
    assert runner2.dit_residency == "vram" and session2.info["residency"]["dit"] == "vram"


def test_dit_policy_is_gated_by_the_family_flag():
    """家族没开 `unload_dit_before_decode` = 解码前不动 DiT（落档字段空转，不产生账）。"""
    spec = make_spec(unload_dit_before_decode=False, dit_residency="cpu")
    session = FakeSession(resident={"dit": 8192})
    runner, _, _ = run_skeleton(spec=spec, session=session)
    assert runner.dit_residency == "off" and runner.dit_freed == 0
    assert "dit" not in session.released
    assert [k for k in session.kept if k[0] == "dit"] == []


def test_decode_trims_the_pool_before_loading_decoders():
    """解码前必交还缓存池（批次 3 实测：bf16 档不清池，解码同步等待 0.14 → 4.8-5.7 s）。"""
    session = FakeSession()
    run_skeleton(session=session)
    assert session.trims == ["decode"]


# ---------------------------------------------------------------- 7 条件缓存（性能对标 2026-12-10）
def test_condition_cache_hit_skips_the_te_roundtrip():
    """命中 = 跳过条件角色整段：不重装载、不重编码、不重安置 TE；快照照落 `condition`。

    命中证据三件：装载账不涨（`loaded`）、编码不再跑（`calls`）、`cond_cache_hit` 落账。
    守卫调用点两条路都保留（阈值自闸是会话的事，调用契约不因缓存而变）。
    """
    calls = []
    spec = make_spec(condition_cache_key=lambda req, paths, options: f"k|{req.prompt}",
                     condition=lambda a, r, d, dt: calls.append("encode") or {"embeds": 1})
    session = FakeSession(resident={"te": 4096})
    first = StageRunner(make_req(prompt="p1"), spec, session, PATHS)
    c1 = first.condition(first.condition_roles())
    assert calls == ["encode"] and not first.cond_cache_hit
    assert session.loaded == [("te",)] and session.released == ["te"]
    second = StageRunner(make_req(prompt="p1"), spec, session, PATHS)
    c2 = second.condition(second.condition_roles())
    assert calls == ["encode"]                      # TE 编码没有重跑
    assert session.loaded == [("te",)]              # 条件角色没有重装
    assert session.released == ["te"]               # TE 安置没有重跑
    assert second.cond_cache_hit and c2 == c1
    # 阶段账按发归零（StageRunner 起跑清 stages）：命中发的阶段表里没有 condition_load
    assert session.info["stages"] == ["condition"]
    assert session.guards == ["post_condition", "post_condition"]


def test_condition_cache_key_change_is_a_miss():
    """键变（换 prompt）= 未命中：重编码并写入缓存；同键再发 = 命中。"""
    calls = []
    spec = make_spec(condition_cache_key=lambda req, paths, options: f"k|{req.prompt}",
                     condition=lambda a, r, d, dt: calls.append(r.prompt) or {"embeds": 1})
    session = FakeSession()
    for prompt in ("p1", "p2", "p1"):
        runner = StageRunner(make_req(prompt=prompt), spec, session, PATHS)
        runner.condition(runner.condition_roles())
    assert calls == ["p1", "p2"]                    # p1 缺、p2 缺、p1 中
    assert runner.cond_cache_hit


def test_cache_key_none_means_no_caching():
    """钩子给 None（如带 refs 的不覆盖面）= 本发不缓存：每发都走原路，缓存不落账。"""
    calls = []
    spec = make_spec(condition_cache_key=lambda req, paths, options: None,
                     condition=lambda a, r, d, dt: calls.append(1) or {"embeds": 1})
    session = FakeSession()
    for _ in range(2):
        runner = StageRunner(make_req(prompt="p1"), spec, session, PATHS)
        runner.condition(runner.condition_roles())
    assert calls == [1, 1] and session.cond_cache == {} and not runner.cond_cache_hit


def test_family_without_hook_never_touches_the_cache():
    """家族没声明钩子 = 零行为变化：缓存全程空、命中账恒 False（存量家族都走这条）。"""
    session = FakeSession()
    runner, _, _ = run_skeleton(session=session)
    assert session.cond_cache == {} and not runner.cond_cache_hit


def test_cond_cache_tensor_roundtrip_is_lossless():
    """缓存条目住宿主内存副本；还原后逐位等值（缓存不动数值路径 —— PNG 复现的前提）。"""
    import torch
    t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    spec = make_spec(condition_cache_key=lambda req, paths, options: "k",
                     condition=lambda a, r, d, dt: {"t": t, "n": 3})
    session = FakeSession()
    first = StageRunner(make_req(), spec, session, PATHS)
    first.condition(first.condition_roles())
    entry = session.cond_cache["k"]
    assert entry["t"].device.type == "cpu" and torch.equal(entry["t"], t) and entry["n"] == 3
    second = StageRunner(make_req(), spec, session, PATHS)
    c2 = second.condition(second.condition_roles())
    assert torch.equal(c2["t"], t) and c2["n"] == 3 and second.cond_cache_hit


def test_cond_cache_lru_and_unload_clear():
    """会话级条件缓存账：LRU 上限逐出最旧、命中移到队尾、整卸即清（换模型集不残留）。"""
    from neolab.core.session import COND_CACHE_CAP, EngineSession
    s = EngineSession(device="cpu")
    for i in range(COND_CACHE_CAP + 1):
        s.cond_cache_put(f"k{i}", {"v": i})
    assert s.cond_cache_get("k0") is None                       # 最旧被逐出
    assert s.cond_cache_get(f"k{COND_CACHE_CAP}") == {"v": COND_CACHE_CAP}
    assert s.cond_cache_get("k1") == {"v": 1}                   # 命中移到队尾
    s.cond_cache_put("kn", {"v": -1})                           # 超员逐出 k2（现最旧）
    assert s.cond_cache_get("k2") is None
    assert s.cond_cache_get("k1") == {"v": 1} and s.cond_cache_get("kn") == {"v": -1}
    s.unload()
    assert s.cond_cache == {}

