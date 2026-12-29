"""VDN-H3 R2 接线对账：beta 表金标 / registry 目录角色 / 配对校验矩阵 / pipeline 槽 /
prepare_streams 发布 / 真件 stage 走家族钩子 / stage 缓存戳失效。

金标来源 = ComfyUI 解释器实测（scipy 1.16.0 ppf + numpy linspace + float32 表），
2026-12-09 dump（r0-survey §4 D6）；纯实现（core/sampler.py beta_ppf/beta_sigmas）
必须逐位命中索引、表值与 float32 参照差 < 1e-6（float64/float32 圆整量级）。
"""
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from neolab.core import registry
from neolab.core.sampler import beta_ppf, beta_sigmas
from neolab.errors import EngineError

from h3_vdn_helpers import build_fake_stage, build_full_skeleton_meta, build_small_skeleton, \
    fake_cond

STAGE = registry.MODEL_ROOT / "vdn" / "stage-dmd-step-250"          # 模型根派生

# ---- ComfyUI 实测金标（scipy.stats.beta.ppf · rint(·×999)，shift=12 表）----
PPF8_GOLDEN = [1.0, 0.942843636377586, 0.824319621347305, 0.6706185042786161,
               0.5000000000000001, 0.3293814957213838, 0.17568037865269498,
               0.057156363622414066]
IDX8_GOLDEN = [999, 942, 823, 670, 500, 329, 176, 57]
COMFY_SIGMAS8_F32 = [1.0, 0.994988143, 0.982511938, 0.96074456, 0.923360467,
                     0.855291605, 0.720732927, 0.424908429, 0.0]
IDX50_GOLDEN = [999, 996, 990, 982, 972, 959, 946, 930, 913, 895, 876, 856, 835,
                812, 789, 765, 741, 715, 690, 663, 637, 610, 582, 555, 527, 500,
                472, 444, 417, 389, 362, 336, 309, 284, 258, 234, 210, 187, 164,
                143, 123, 104, 86, 69, 53, 40, 27, 17, 9, 3]


# ---------------------------------------------------------------- beta 表 --

def test_beta_ppf_matches_scipy_golden():
    ts_p = 1 - np.linspace(0, 1, 8, endpoint=False)
    for p, want in zip(ts_p, PPF8_GOLDEN):
        got = beta_ppf(float(p), 0.6, 0.6)
        assert abs(got - want) < 1e-12, (p, got, want)


def test_beta_ppf_symmetry_bounds_monotonic():
    assert beta_ppf(0.5, 0.6, 0.6) == 0.5          # 对称精确点（499.5 边界两边一致）
    assert beta_ppf(0.0, 0.6, 0.6) == 0.0 and beta_ppf(1.0, 0.6, 0.6) == 1.0
    for p in (0.1, 0.3, 0.45, 0.625, 0.75, 0.9):
        assert abs(beta_ppf(p, 0.6, 0.6) + beta_ppf(1 - p, 0.6, 0.6) - 1.0) < 1e-12
    prev = -1.0
    for k in range(1, 100):
        cur = beta_ppf(k / 100, 0.6, 0.6)
        assert cur > prev, k
        prev = cur


def test_beta_sigmas_steps8_golden():
    ts_p = 1 - np.linspace(0, 1, 8, endpoint=False)
    idx = [int(round(beta_ppf(float(p), 0.6, 0.6) * 999)) for p in ts_p]
    assert idx == IDX8_GOLDEN, idx
    got = beta_sigmas(8, 12.0)
    u = torch.arange(1, 1001, dtype=torch.float64) / 1000
    tab = 12.0 * u / (1.0 + 11.0 * u)               # 与 simple_sigmas 同一张 shift 表
    assert got == [float(tab[i]) for i in IDX8_GOLDEN] + [0.0]
    for a, b in zip(got, COMFY_SIGMAS8_F32):        # vs ComfyUI float32 实测表
        assert abs(a - b) < 1e-6


def test_beta_sigmas_steps50_golden():
    ts_p = 1 - np.linspace(0, 1, 50, endpoint=False)
    idx = [int(round(beta_ppf(float(p), 0.6, 0.6) * 999)) for p in ts_p]
    assert idx == IDX50_GOLDEN, idx
    got = beta_sigmas(50, 12.0)
    assert len(got) == 51 and got[0] == 1.0 and got[-1] == 0.0
    assert all(got[i] >= got[i + 1] for i in range(len(got) - 1))   # 单调不增


def test_beta_sigmas_edges():
    assert beta_sigmas(1, 12.0) == [1.0, 0.0]
    with pytest.raises(EngineError) as ei:
        beta_sigmas(0, 12.0)
    assert ei.value.code == "steps_invalid"


# ---------------------------------------------------------------- registry --

def test_vdn_stage_dir_role(tmp_path, monkeypatch):
    from neolab.core import registry
    from neolab.quant import model_index
    monkeypatch.setattr(registry, "MODEL_ROOT", tmp_path)
    stage = tmp_path / "vdn" / "stage-x"
    (stage / "linear_branch").mkdir(parents=True)
    (stage / "model_spec.json").write_text("{}", encoding="utf-8")
    assert registry.resolve_model("vdn_stage", "stage-x") == stage
    assert registry.resolve_model("vdn_stage", str(stage)) == stage
    f = stage / "linear_branch" / "model.safetensors"
    f.write_bytes(b"x")
    with pytest.raises(EngineError) as ei:      # 目录角色不收文件
        registry.resolve_model("vdn_stage", str(f))
    assert ei.value.code == "model_not_found"
    with pytest.raises(EngineError) as ei:
        registry.resolve_model("vdn_stage", "nope")
    assert ei.value.code == "model_not_found"
    # 扫描契约（cb26281 目录角色改版）：vdn/ 内部件不进清单（文件行选了也解析不到），
    # stage 目录在循环后按 vdn/ 直挂补成 vdn_stage 目录行（目录名即候选）
    assert model_index.classify("vdn", "model.safetensors") == "vdn"    # 未知目录回退目录名
    assert "vdn" not in registry.INDEX_ROLE                             # 文件行不再走 INDEX_ROLE 映射
    rows = registry._scan_models(
        tmp_path,
        [{"family": "vdn", "name": f.name, "path": str(f),
          "format_hint": "plain", "size_gb": 0.0}],
        detect=False)
    assert not any(r["name"] == f.name for r in rows)                   # 内部件不进清单
    assert [r["name"] for r in rows if r["role"] == "vdn_stage"] == ["stage-x"]


# ---------------------------------------------------------------- 配对校验矩阵 --

CFG_MIN = {"shift": 12.0, "anchors": (),
           "refs": {"ref_images": [], "ref_videos": [], "ref_audios": []}}


def _req(**over):
    base = {"models": {}, "lora": [], "sampler": "er_sde", "scheduler": "beta",
            "steps": 8, "shift": None}
    base.update(over)
    return types.SimpleNamespace(**base)


def _v(**over):
    base = dict(CFG_MIN)
    base.update(over)
    return base


@pytest.fixture
def pairing_env(tmp_path, monkeypatch):
    """假模型根：dit 三变体占位件 + 两套 stage 目录；header 事实全替身（零载权重）。"""
    from neolab.core import registry
    from neolab.parts.h3 import pruned as pruned_mod
    from neolab.quant import header as header_mod
    import neolab.families.minimaxh3 as mh3

    dm = tmp_path / "diffusion_models"
    dm.mkdir()
    for name in ("std-fl2va.safetensors", "pruned-fl2va.safetensors",
                 "ref2va.safetensors"):
        (dm / name).write_bytes(b"x")
    for stage_name, curve in (("stage-std", False), ("stage-pruned", True)):
        root = tmp_path / "vdn" / stage_name
        (root / "linear_branch").mkdir(parents=True)
        (root / "model_spec.json").write_text("{}", encoding="utf-8")
        (root / "linear_branch" / "model.safetensors").write_bytes(b"x")
        (root / "adapters" / "default").mkdir(parents=True)
        (root / "adapters" / ("turbo_pruned_curve_fl2va" if curve else "turbo")).mkdir()
    monkeypatch.setattr(registry, "MODEL_ROOT", tmp_path)
    monkeypatch.setattr(header_mod, "read_header",
                        lambda p: {"pruned": "pruned" in str(p)})
    monkeypatch.setattr(pruned_mod, "is_pruned_header", lambda h: bool(h.get("pruned")))
    monkeypatch.setattr(mh3, "variant_of",
                        lambda p: "ref2va" if "ref2va" in str(p) else "fl2va")
    return mh3


def test_vdn_pairing_matrix(pairing_env):
    mh3 = pairing_env
    std = {"dit": "std-fl2va.safetensors", "vdn_stage": "stage-std"}
    pruned = {"dit": "pruned-fl2va.safetensors", "vdn_stage": "stage-pruned"}
    mh3.validate_request(_req(models=std), _v())            # happy：标准 + turbo 件
    mh3.validate_request(_req(models=pruned), _v())         # happy：pruned + curve 件
    # 工件错配：pruned 基座配不到 curve 件 / 标准基座配不到 turbo 件
    with pytest.raises(EngineError) as ei:
        mh3.validate_request(_req(models={"dit": "pruned-fl2va.safetensors",
                                          "vdn_stage": "stage-std"}), _v())
    assert ei.value.code == "vdn_pairing_violation"
    assert "turbo_pruned_curve_fl2va" in ei.value.message
    with pytest.raises(EngineError) as ei:
        mh3.validate_request(_req(models={"dit": "std-fl2va.safetensors",
                                          "vdn_stage": "stage-pruned"}), _v())
    assert ei.value.code == "vdn_pairing_violation"
    assert "adapters/turbo" in ei.value.message


def test_vdn_pairing_mutual_exclusions(pairing_env):
    mh3 = pairing_env
    std = {"dit": "std-fl2va.safetensors", "vdn_stage": "stage-std"}
    with pytest.raises(EngineError) as ei:                  # 与 pi-H3 adapter 互斥
        mh3.validate_request(_req(models={**std, "adapter": "pi.safetensors"}), _v())
    assert ei.value.code == "vdn_pairing_violation" and "互斥" in ei.value.message
    with pytest.raises(EngineError) as ei:                  # 与 LoRA 互斥
        mh3.validate_request(_req(models=std, lora=[{"path": "l", "strength": 1.0}]), _v())
    assert ei.value.code == "vdn_pairing_violation" and "LoRA" in ei.value.message


def test_vdn_pairing_contract_window(pairing_env):
    mh3 = pairing_env
    std = {"dit": "std-fl2va.safetensors", "vdn_stage": "stage-std"}
    for over, frag in (({"sampler": "euler"}, "er_sde"),
                       ({"scheduler": "simple"}, "beta"),
                       ({"steps": 20}, "steps"),
                       ({"shift": 6.0}, "shift")):
        with pytest.raises(EngineError) as ei:
            mh3.validate_request(_req(models=std, **over), _v())
        assert ei.value.code == "vdn_pairing_violation", over
        assert frag in ei.value.message, over


def test_vdn_pairing_condition_surface(pairing_env):
    mh3 = pairing_env
    std = {"dit": "std-fl2va.safetensors", "vdn_stage": "stage-std"}
    with pytest.raises(EngineError) as ei:                  # 全参考
        mh3.validate_request(_req(models=std),
                             _v(refs={"ref_images": ["a.png"], "ref_videos": [],
                                      "ref_audios": []}))
    assert ei.value.code == "vdn_pairing_violation" and "全参考" in ei.value.message
    with pytest.raises(EngineError) as ei:                  # 首尾帧锚点
        mh3.validate_request(_req(models=std), _v(anchors=("first",)))
    assert ei.value.code == "vdn_pairing_violation" and "锚点" in ei.value.message
    with pytest.raises(EngineError) as ei:                  # ref2va 变体
        mh3.validate_request(
            _req(models={"dit": "ref2va.safetensors", "vdn_stage": "stage-std"}), _v())
    assert ei.value.code == "vdn_pairing_violation" and "ref2va" in ei.value.message


def test_bare_contract_surface_rejected(pairing_env):
    mh3 = pairing_env
    # 裸 er_sde/beta（无 vdn_stage）= 验收面外，显式拒（与 pi_flow 同纪律）
    with pytest.raises(EngineError) as ei:
        mh3.validate_request(_req(scheduler="simple"), _v())
    assert ei.value.code == "vdn_pairing_violation" and "er_sde" in ei.value.message
    with pytest.raises(EngineError) as ei:
        mh3.validate_request(_req(sampler="euler"), _v())
    assert ei.value.code == "vdn_pairing_violation" and "beta" in ei.value.message
    # 出厂面（euler + simple）不带 VDN 照常通过
    mh3.validate_request(_req(sampler="euler", scheduler="simple"), _v())
    # dit 解析失败不抢跑（resolve_models 稍后显式报）
    mh3.validate_request(_req(models={"vdn_stage": "stage-std"}), _v())


# ---------------------------------------------------------------- pipeline 槽 --

from test_engine_pipeline import PATHS, make_plugin, make_req, make_spec, run_skeleton  # noqa: E402
from neolab.families.base import EngineError  # noqa: E402
from neolab.families.minimaxh3_vdn import vdn_stats_empty  # noqa: E402


def test_vdn_apply_and_release_pair_around_sampling():
    calls = []
    spec = make_spec(plugins=(make_plugin(
        "vdn_stage",
        apply=lambda a, p, d, dt: calls.append(("apply", p)) or
        {"stats": {"stage": "s", "processors": 2}},
        release=lambda a, s, d, dt: calls.append("release"),
        stats_empty=vdn_stats_empty),))
    paths = dict(PATHS, vdn_stage="stage-x")
    runner, session, _ = run_skeleton(spec=spec, req=make_req(), paths=paths)
    assert calls == [("apply", "stage-x"), "release"]
    assert runner.plugin_stats["vdn_stage"] == {"stage": "s", "processors": 2}
    assert "vdn_stage_apply" in session.info["stages"]


def test_vdn_release_guaranteed_when_sampling_fails():
    calls = []
    spec = make_spec(plugins=(make_plugin(
        "vdn_stage",
        apply=lambda a, p, d, dt: calls.append("apply") or {"stats": {}},
        release=lambda a, s, d, dt: calls.append("release")),))
    paths = dict(PATHS, vdn_stage="stage-x")

    def boom(assets):
        raise EngineError("cuda_oom", "显存爆了")

    with pytest.raises(EngineError) as exc:
        run_skeleton(spec=spec, req=make_req(), run=boom, paths=paths)
    assert exc.value.code == "cuda_oom"
    assert calls == ["apply", "release"]              # 失败也必卸（会话复用前提）


def test_no_vdn_path_means_hooks_untouched():
    calls = []
    spec = make_spec(plugins=(make_plugin(
        "vdn_stage",
        apply=lambda a, p, d, dt: calls.append("apply"),
        release=lambda a, s, d, dt: calls.append("release"),
        stats_empty=vdn_stats_empty),))
    runner, session, _ = run_skeleton(spec=spec)      # PATHS 无 vdn_stage 键
    assert calls == [] and "vdn_stage_apply" not in session.info["stages"]
    assert runner.plugin_stats == {"vdn_stage": vdn_stats_empty()}


def test_plugin_release_order_reverse_of_apply():
    """多插件：声明序 = apply 序，finally 逆序卸（LoRA 在最外圈——条目面与角色面同纪律）。"""
    calls = []
    spec = make_spec(
        plugins=(make_plugin("vdn_stage",
                             apply=lambda a, p, d, dt: calls.append("vdn_apply") or
                             {"stats": {}},
                             release=lambda a, s, d, dt: calls.append("vdn_release")),
                 make_plugin("adapter",
                             apply=lambda a, p, d, dt: calls.append("adapter_apply") or
                             {"stats": {}},
                             release=lambda a, s, d, dt: calls.append("adapter_release"))),
        apply_loras=lambda a, r, d, dt: calls.append("lora_apply") or {"stats": {}},
        release_loras=lambda a, s, d, dt: calls.append("lora_release"))
    req = make_req(lora=[{"path": "l.safetensors", "strength": 1.0}])
    paths = dict(PATHS, adapter="a.safetensors", vdn_stage="stage-x")
    run_skeleton(spec=spec, req=req, paths=paths)
    assert calls == ["lora_apply", "vdn_apply", "adapter_apply",
                     "adapter_release", "vdn_release", "lora_release"]


# ---------------------------------------------------------------- prepare_streams 发布 --

def test_prepare_streams_publishes_vdn_layout():
    from neolab.families.minimaxh3 import prepare_streams
    from neolab.parts.h3.vdn import VDNState
    cfg = dict(enable_softmax_gate=True, anchor_frames="both", radius=1, chunk=5,
               delta_rule="vdn_solve", bridge="alpha", a_fp32=True,
               linear_head_dim=32, short_conv=("k", "v"), enable_text_state=True)
    state = VDNState(name="t", cfg=cfg, branches=[], num_heads=2, head_dim=32,
                     device="cpu", refs={})
    cond = fake_cond(13)
    assets = {"_vdn_state": state}
    out = prepare_streams(assets, types.SimpleNamespace(seed=7), cond, "cpu",
                          torch.float32)
    lay = state.layout
    assert lay is not None
    assert (lay.video_start, lay.video_end) == (8, 60)
    assert (lay.num_frames, lay.tokens_per_frame) == (13, 4)
    assert lay.full_cover is False and lay.seq_len == 60
    assert out["meta"]["video_rows"] == 52


def test_prepare_streams_without_vdn_is_untouched():
    from neolab.families.minimaxh3 import prepare_streams
    cond = fake_cond(13)
    out = prepare_streams({}, types.SimpleNamespace(seed=7), cond, "cpu",
                          torch.float32)
    assert out["meta"]["video_rows"] == 52              # 无 _vdn_state = 零接触


# ---------------------------------------------------------------- 真件 stage（disk 门）--

@pytest.mark.disk
@pytest.mark.skipif(not (STAGE / "model_spec.json").is_file(),
                    reason="盘上无 stage-dmd-step-250（模型根缺失）")
def test_real_stage_attach_release_via_family_hooks(monkeypatch):
    import neolab.parts.h3.vdn as vmod
    from neolab.families.minimaxh3_vdn import apply_vdn, release_vdn
    monkeypatch.setattr(vmod, "_ram_headroom_mb", lambda: None)   # 机器无关
    model = build_full_skeleton_meta()
    originals = [b.attn.processor for b in model.transformer_blocks]
    assets = {"dit": model}
    out = apply_vdn(assets, str(STAGE), "cpu", torch.bfloat16)
    try:
        stats = out["stats"]
        assert stats["stage"] == "stage-dmd-step-250"
        assert stats["branch_blocks"] == 50 and stats["processors"] == 50
        assert stats["adapters"] == {"default": 208, "turbo": 363}
        assert stats["merge_targets"] == 363             # default ⊆ turbo → 唯一模块数
        assert stats["pruned"] is False and stats["bias_deltas"] == 0
        assert stats["adapter_resident_bytes"] > 0
        assert assets["_vdn_state"] is out["state"]
        # 零权重改动：attach 期无 weight/bias 影子（merge 是逐访问的）
        assert all(m.__dict__.get("weight") is None for m in model.modules())
        assert all(m.__dict__.get("bias") is None for m in model.modules())
    finally:
        n = release_vdn(assets, out, "cpu", torch.bfloat16)
    assert n == 363
    assert "_vdn_state" not in assets
    assert all(b.attn.processor is orig
               for b, orig in zip(model.transformer_blocks, originals))


# ---------------------------------------------------------------- stage 缓存 --

def test_stage_cache_stamp_invalidation(tmp_path):
    import os

    import neolab.parts.h3.vdn as vmod
    model = build_small_skeleton()
    root = build_fake_stage(tmp_path, model)
    s1 = vmod.load_vdn_stage_cached(root, model)
    s2 = vmod.load_vdn_stage_cached(root, model)
    assert s1 is s2                                      # 戳不变 = 同一条目
    os.utime(root / "model_spec.json", ns=(1, 1))       # 件更新 = 戳变
    s3 = vmod.load_vdn_stage_cached(root, model)
    assert s3 is not s1 and s3["num_blocks"] == s1["num_blocks"]
