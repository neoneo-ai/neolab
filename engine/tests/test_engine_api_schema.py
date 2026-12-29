"""引擎请求契约验收（M6-P0）：请求进出、能力校验、显式失败码、作业队列、manifest。

计划口径：未知家族 / 不支持节点 / 不支持能力都必须显式失败，不静默降级。
这些测试不碰 GPU（CPU 侧的 `EngineAPI` 只跑校验与队列）。
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import api as api_mod
from neolab.core.api import EngineAPI
from neolab.families import KREA2, MINIMAXH3, QWEN21
from neolab.families.base import (
    FAMILIES,
    Capabilities,
    EngineError,
    FamilySpec,
    LatentSpec,
    RoleSpec,
    SamplingSpec,
    register,
)
from neolab.core.jobs import JobStore
from neolab.core.schema import (
    GenerateRequest,
    VideoRequest,
    validate,
    validate_video,
)


def req(**kw):
    base = {"prompt": "a red cube on a white table", "width": 576, "height": 576, "steps": 8,
            "seed": 0}

    base.update(kw)
    return GenerateRequest(**base)


def stub_family(cid="stubfamily", **caps):
    capabilities = Capabilities(t2i=True, edit_multi_ref=False, **caps)
    return register(FamilySpec(
        id=cid, display="stub", roles=(RoleSpec("dit", True, "stub.safetensors"),),
        latent=LatentSpec(16, 8, 2, 32),
        sampling=SamplingSpec(1.0, ("euler",), ("simple",),
                              lambda steps, tokens, shift: [1.0, 0.0]),
        capabilities=capabilities, quant_formats=("int8",), budget_peak_mib=1,
        detect=lambda k: False, cfg_from_header=lambda s: {},
        load_assets=lambda *a, **k: {}, condition=lambda *a, **k: {},
        prepare_latent=lambda *a, **k: {}, predict=lambda *a, **k: {},
        decode=lambda *a, **k: {}))


def test_request_round_trip():
    r = req(family="krea2")
    d = r.to_dict()
    assert GenerateRequest.from_dict(d) == r
    assert set(d) >= {"prompt", "family", "negative", "width", "height", "seed", "steps",
                      "cfg", "sampler", "scheduler", "shift", "models", "refs", "lora",
                      "attn", "check_determinism"}


def test_video_request_chain_fields_round_trip():
    r = VideoRequest(prompt="x", continue_from="e" * 64, chain_id="cxyz123")
    d = r.to_dict()
    assert VideoRequest.from_dict(d) == r
    assert d["chain_id"] == "cxyz123" and d["continue_from"] == "e" * 64
    # 空默认 = 常规作业（链字段在但不进语义）
    assert VideoRequest.from_dict({"prompt": "x"}).chain_id == ""


def test_unknown_field_and_empty_prompt():
    with pytest.raises(EngineError) as exc:
        GenerateRequest.from_dict({"prompt": "x", "foo": 1})
    assert exc.value.code == "request_field_unknown"
    with pytest.raises(EngineError) as exc:
        GenerateRequest.from_dict({"prompt": "  "})
    assert exc.value.code == "request_invalid"




def test_size_align_and_steps():
    for kw in ({"width": 1000, "height": 576}, {"width": 576, "height": 580}):
        with pytest.raises(EngineError) as exc:
            validate(req(**kw), KREA2)
        assert exc.value.code == "size_not_aligned"
    for steps in (0, 200):
        with pytest.raises(EngineError) as exc:
            validate(req(steps=steps), KREA2)
        assert exc.value.code == "request_invalid"


def test_cfg_range_is_family_declared():
    assert validate(req(cfg=1.0), KREA2)["shift"] == 1.0
    assert validate(req(cfg=4.0, negative="ugly"), QWEN21)["shift"] == 0.0
    for cfg, spec in ((2.0, KREA2), (20.0, QWEN21)):
        with pytest.raises(EngineError) as exc:
            validate(req(cfg=cfg, negative="ugly"), spec)
        assert exc.value.code == "cfg_out_of_range"


def test_negative_and_lora_need_capability():
    """能力位关着的家族收到 negative/lora = 显式失败，绝不静默丢。

    Krea2 只关负向提示（CFG 钉死 1.0）；LoRA 注入已验收，所以 LoRA 那一发用能力位关着的
    stub 家族执法 —— 能力位是唯一的门，家族名不是。
    """
    with pytest.raises(EngineError) as exc:
        validate(req(negative="blurry"), KREA2)
    assert exc.value.code == "capability_unsupported"

    stub = stub_family()                       # Capabilities 默认 lora=False
    try:
        with pytest.raises(EngineError) as exc:
            validate(req(lora=[{"path": "x.safetensors", "strength": 1.0}]), stub)
        assert exc.value.code == "capability_unsupported"
    finally:
        FAMILIES.pop("stubfamily")
    assert validate(req(lora=[{"path": "x.safetensors", "strength": 1.0}]),
                    KREA2)["lora"] == [{"path": "x.safetensors", "strength": 1.0}]


def test_refs_need_edit_capability():
    stub = stub_family()
    try:
        with pytest.raises(EngineError) as exc:
            validate(req(refs=["a.png"]), stub)
        assert exc.value.code == "capability_unsupported"
        # q21 的多参考编辑能力位为真，参考路径本身要显式
        with pytest.raises(EngineError) as exc:
            validate(req(refs=[""]), QWEN21)
        assert exc.value.code == "request_invalid"
    finally:
        FAMILIES.pop("stubfamily")


def test_sampler_scheduler_attn_are_declared():
    for sampler in ("er_sde", "dpm"):
        with pytest.raises(EngineError) as exc:
            validate(req(sampler=sampler), KREA2)
        assert exc.value.code == "sampler_unsupported"
    with pytest.raises(EngineError) as exc:
        validate(req(scheduler="beta"), QWEN21)
    assert exc.value.code == "scheduler_unsupported"
    with pytest.raises(EngineError) as exc:
        validate(req(attn="magic"), QWEN21)
    assert exc.value.code == "attn_unsupported"


# ---- M21 政策位（不改数值）：首步自检出厂关、条件塔驻留档是显式词表 ----
def test_determinism_check_is_off_by_default():
    """出厂关：既往默认开 = 每发为自检多跑一次首步前向（纯账面成本）。

    自证要显式开：`check_determinism=True` 由脚本/测试自己传（红线：关掉不改任何数值轨迹）。
    """
    assert GenerateRequest(prompt="x").check_determinism is False
    assert VideoRequest(prompt="x").check_determinism is False
    assert validate(req(check_determinism=True), KREA2)["req"].check_determinism is True


def test_residency_is_a_declared_policy_field():
    """驻留档词表在请求契约里：空串 = 家族默认，越表显式失败（不静默当"没写"）。"""
    assert validate(req(), KREA2)["req"].residency == ""
    for mode in ("off", "cpu", "vram"):
        assert validate(req(residency=mode), KREA2)["req"].residency == mode
    with pytest.raises(EngineError) as exc:
        validate(req(residency="sticky"), KREA2)
    assert exc.value.code == "residency_unsupported"


def test_dit_residency_shares_the_same_vocabulary():
    """解码前 DiT 的落档（批次 3）与条件塔同一套词表：空串 = 家族默认，越表显式失败。"""
    assert validate(req(), KREA2)["req"].dit_residency == ""
    for mode in ("off", "cpu", "vram"):
        assert validate(req(dit_residency=mode), KREA2)["req"].dit_residency == mode
    with pytest.raises(EngineError) as exc:
        validate(req(dit_residency="sticky"), KREA2)
    assert exc.value.code == "residency_unsupported"
    assert "dit_residency" in str(exc.value)



def test_manifest_is_the_capability_matrix():
    m = EngineAPI(device="cpu").manifest()
    # 1.2：manifest 每家多出一格 `default_quant`（出厂档 = 出厂件码制事实，家族侧算）——
    # 前端照这一格铺「DiT 档」，取 `quant_formats[0]` 的旧口径在 Z-Image 上必撞量化拒
    assert m["version"] == "1.2"
    assert set(m["families"]) == {"krea2", "minimax_h3", "moss", "qwen21", "z_image"}
    assert m["capabilities"]["qwen21"]["negative_cfg"] is True
    assert m["capabilities"]["krea2"]["negative_cfg"] is False
    # MOSS（M10）：识别面进表 → 图像三格 True；注入刀落地（第三刀）→ lora 位 True
    assert m["capabilities"]["moss"]["t2i"] is True
    assert m["capabilities"]["moss"]["img2img"] is True
    assert m["capabilities"]["moss"]["lora"] is True
    assert m["kernels"] == ["er_sde", "euler"]
    assert "CheckpointLoaderSimple" in m["nodes_unsupported"]
    assert "prompt" in m["request_fields"]
    assert m["families"]["krea2"]["latent"]["latent_channels"] == 16
    # 出厂步数（家族声明）：少步蒸馏档与常规家族的出厂档不是一回事，前端照这一格铺默认步数，
    # 写死在前端就是每个家族一张卡（Krea2 Turbo 实测 8 步，M5 b12 / M6 冒烟同一口径）
    assert m["families"]["krea2"]["sampling"]["default_steps"] == 8
    assert m["families"]["qwen21"]["sampling"]["default_steps"] == 25
    # MiniMaxH3 出厂 8 步 = 少步档（2026-12-17）：出厂配对 LoRA = pika fl2va（default_lora 随
    # manifest 透出，UI 预填；引擎对不带 lora 的请求也照它自动挂，见 schema._apply_default_lora）。
    # 常规权重无 LoRA 8 步欠步是质量问题、不硬拒。
    assert m["families"]["minimax_h3"]["sampling"]["default_steps"] == 8
    assert m["families"]["minimax_h3"]["sampling"]["default_lora"] == \
        "loras/MMH3/pika_h3_flex_fl2va_comfy_bf16.safetensors"
    assert all(spec["sampling"]["default_steps"] >= 1 for spec in m["families"].values())
    # 视频契约（M7）：媒体位、作业类型、参考面上限、视频请求字段都在 manifest 里
    assert m["media"] == {"krea2": "image", "minimax_h3": "video", "moss": "image",
                          "qwen21": "image", "z_image": "image"}
    assert m["job_kinds"] == ["image", "video"]
    assert m["ref_limits"] == {"ref_images": 9, "ref_videos": 3, "ref_audios": 3}
    assert {"first_frame", "last_frame", "ref_images", "ref_videos", "ref_audios",
            "frames", "fps", "keyframe_noise", "attn"} <= set(m["video_request_fields"])
    assert m["families"]["minimax_h3"]["video_sampling"]["shift_audio"] == 3.0
    # 帧网格与时长窗透出去，UI 侧照此生成候选值（越格值不列）
    vs = m["families"]["minimax_h3"]["video_sampling"]
    assert vs["frames_rule"] == "17n+5" and vs["frames_min"] == 22 and vs["frames_max"] == 362
    assert m["roles"]["video_vae"] and m["roles"]["audio_vae"] and m["roles"]["upscaler"]


def test_health_without_gpu():
    h = EngineAPI(device="cpu").health()
    assert h["ok"] and h["device"] == "cpu"
    assert h["families"] == ["krea2", "minimax_h3", "moss", "qwen21", "z_image"]
    assert h["session"]["loaded"] is None


@pytest.mark.disk    # 全库 list_models（扫盘 + 逐发 header 判定），吃 F: 盘 I/O
def test_models_listing_has_engine_family():
    entries = EngineAPI(device="cpu").models()
    by_name = {e["name"]: e for e in entries}
    k = by_name["krea2_turbo_int8_convrot.safetensors"]
    q = by_name["qwen_image_2.1_int8_convrot.safetensors"]
    te = by_name["qwen3vl_8b_int8_convrot.safetensors"]
    assert k["role"] == "dit" and k["engine_family"] == "krea2"
    assert q["role"] == "dit" and q["engine_family"] == "qwen21"
    # TE/VAE 条目走条件件形状签名（`te_family` / `vae_family`）：8B TE 是 2.1 的条件器
    assert te["role"] == "te" and te["engine_family"] == "qwen21"
    # VAE 条目带形状 kind（image / video / audio）—— 选择器看视频/音频两格的候选就靠它
    assert te["vae_kind"] == ""
    v = by_name["minimax_h3_video_vae_int8_convrot.safetensors"]
    a = by_name["minimax_h3_audio_vae_fp32.safetensors"]
    q21v = by_name["qwen_image_2.1_vae_bf16.safetensors"]
    assert v["role"] == "vae" and v["engine_family"] == "minimax_h3" and v["vae_kind"] == "video"
    assert a["role"] == "audio_vae" and a["engine_family"] == "minimax_h3" and a["vae_kind"] == "audio"
    assert q21v["role"] == "vae" and q21v["engine_family"] == "qwen21" and q21v["vae_kind"] == "image"


def test_job_store_is_serial_and_cancellable():
    done = []

    def runner(job):
        done.append(job.id)
        return {"artifacts": [], "metrics": {"n": job.steps}}

    store = JobStore(runner)
    a = store.submit(req())
    b = store.submit(req())
    store.cancel(b.id)
    for _ in range(200):
        if store.get(a.id).status == "succeeded" and store.get(b.id).status == "cancelled":
            break
        time.sleep(0.05)
    assert store.get(a.id).status == "succeeded"
    assert store.get(b.id).status == "cancelled"
    assert store.get(a.id).metrics["n"] == 8
    assert done == [a.id]  # 串行队列：只跑了 a，b 在队列里被取消
    with pytest.raises(EngineError) as exc:
        store.get("nope")
    assert exc.value.code == "job_not_found"


def test_submit_validates_before_queueing():
    api = EngineAPI(device="cpu", out_root="reports/engine")
    # `moss` 自 M10 起是已注册家族（preview），"未注册家族"这一格用引擎真没收的族名
    for payload, code in (({"prompt": "x", "family": "flux1"}, "family_unsupported"),
                          ({"prompt": "x", "family": "krea2", "cfg": 3.0}, "cfg_out_of_range"),
                          ({"prompt": "x", "family": "krea2", "width": 1000}, "size_not_aligned"),
                          ({"prompt": "", "family": "krea2"}, "request_invalid")):
        with pytest.raises(EngineError) as exc:
            api.submit(payload)
        assert exc.value.code == code
    assert api.jobs() == []  # 校验失败的请求不进队列
def test_family_must_match_weights():
    with pytest.raises(EngineError) as exc:
        validate(req(family="qwen21"), KREA2)
    assert exc.value.code == "family_unsupported"


# ---- 契约守卫（P0 立规 / P1 执法）----
# P0 时这三条以 xfail(strict=True) 登记为"已知红"：核心把 quant/attn 词表硬编码在
# schema.py，家族的 quant_formats 声明零消费，图像请求契约里连 quant 字段都没有。
# P1-a/P1-c 落地后摘掉标记 —— 它们现在是常驻契约测试：词表只准住在家族声明里。

def test_image_request_carries_family_declared_quant():
    """家族没声明的 quant 档显式失败（词表 = FamilySpec.quant_formats，核心不写词表）。"""
    for spec, bad in ((KREA2, "bf16"), (QWEN21, "fp8")):
        with pytest.raises(EngineError) as exc:
            validate(req(family=spec.id, quant=bad), spec)
        assert exc.value.code == "quant_unsupported"
    assert validate(req(family="krea2", quant="fp8"), KREA2)["quant"] == "fp8"


def test_video_quant_vocabulary_is_the_family_declaration():
    """核心放行的 quant 值必须出现在家族声明里（H3 声明 int8/bf16，与请求档同词表）。"""
    v = validate_video(VideoRequest(prompt="x", family="minimax_h3"), MINIMAXH3)
    assert v["req"].quant in MINIMAXH3.quant_formats


def test_attn_is_only_accepted_when_the_family_declares_it():
    """attn 词表住在家族 attn_modes 里：qwen21 消费 segmented，krea2 不消费就显式拒绝。"""
    assert validate(req(family="qwen21", negative="ugly", attn="segmented"),
                    QWEN21)["req"].attn == "segmented"
    with pytest.raises(EngineError) as exc:
        validate(req(family="krea2", attn="segmented"), KREA2)
    assert exc.value.code == "attn_unsupported"


def test_quant_file_format_is_enforced_per_role():
    """RoleSpec.quant_ok 真执法：int8 档配 fp8 文件 = quant_file_mismatch，不静默换路。"""
    from neolab.core import registry
    from neolab.core.registry import check_role_quant

    role = KREA2.role("dit")
    dit_dir = str(registry.MODEL_ROOT / "diffusion_models")
    check_role_quant(role, f"{dit_dir}\\krea2_turbo_int8_convrot.safetensors",
                      "int8")     # 档与文件格式吻合 -> 通过
    with pytest.raises(EngineError) as exc:
        check_role_quant(role, f"{dit_dir}\\krea2_turbo_fp8_scaled.safetensors",
                         "int8")
    assert exc.value.code == "quant_file_mismatch"
    # bf16 = 反量化路，任何码制都能跑，不设文件要求
    check_role_quant(role, f"{dit_dir}\\krea2_turbo_fp8_scaled.safetensors",
                      "bf16")


def _fake_video_view():
    return {"anchors": [], "keyframe_noise": 0.999, "refs": ["input/ref.jpg"], "fps": 24,
            "shift_audio": 0.0, "decoded_frames": 124, "grid": [8, 13], "tokens": 1,
            "shift": 12.0}


def test_dry_run_video_detail_is_the_video_account(monkeypatch):
    """dry_run kind=video：detail 是视频账（anchors / refs / fps，lora 取 req）。

    回归：`_resolved_view` 的视频分支被尾部分支 `v["lora"]` 覆写（视频视图无 lora = KeyError）——
    2026-12-26 真机账：ref2va 预检 HTTP 500（`KeyError: 'lora'`），实际生成 succeeded 而预检断。
    """
    monkeypatch.setattr(api_mod.registry, "resolve_video_request",
                        lambda req: (SimpleNamespace(id="fake", media="video"), {"te": "x"}))
    monkeypatch.setattr(api_mod, "validate_video", lambda req, spec: _fake_video_view())
    api = EngineAPI(device="cpu")
    out = api.dry_run({"prompt": "hi", "family": "minimax_h3", "width": 480, "height": 832,
                       "frames": 124, "fps": 24, "ref_images": ["input/ref.jpg"]}, kind="video")
    assert out["kind"] == "video" and out["media"] == "video"
    assert out["detail"]["anchors"] == []
    assert out["detail"]["refs"] == ["input/ref.jpg"]
    assert out["detail"]["lora"] == []
    assert out["detail"]["fps"] == 24


def test_dry_run_batch_image_detail_carries_prompts(monkeypatch):
    """dry_run kind=batch_image：解析 BatchImageRequest，detail 带 prompts / seeds。

    回归：`_resolve` 缺 batch_image 分支（落穿 GenerateRequest），
    且 `_resolved_view` 旧 batch_image 分支读作用域外 `payload` = NameError。
    """
    monkeypatch.setattr(api_mod.registry, "resolve_request",
                        lambda req: (SimpleNamespace(id="fake", media="image"), {"te": "x"}))
    monkeypatch.setattr(api_mod, "validate", lambda req, spec: {
        "req": req, "spec": spec, "shift": 1.0, "grid": [1], "tokens": 1, "lora": [],
        "quant": req.quant, "attn": req.attn, "step_cache_threshold": 0.0})
    api = EngineAPI(device="cpu")
    out = api.dry_run({"prompts": ["a", "b"], "seeds": [1, 2], "width": 512, "height": 512},
                      kind="batch_image")
    assert out["kind"] == "batch_image" and out["media"] == "image"
    assert out["detail"]["prompts"] == ["a", "b"]
    assert out["detail"]["seeds"] == [1, 2]
    assert out["detail"]["lora"] == []
