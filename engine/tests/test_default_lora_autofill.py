"""出厂档 LoRA 自动挂（API/CLI 与 UI 同口径）：请求不带 lora 时，引擎照家族
`sampling.default_lora` 挂出厂配对（模型根解析成绝对路径）；显式 lora 原样尊重、
引擎不叠；已加速的步数档（scheduler 落在家族 `steps_by_scheduler` 表里）不挂。

全部 CPU 侧：不装载权重、不碰 GPU。判据走公开面 `validate` / `validate_video`
（加速档一跳用桩家族声明 `steps_by_scheduler`，不依赖家族配对校验）。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import registry  # noqa: E402
from neolab.core.schema import (  # noqa: E402
    GenerateRequest,
    VideoRequest,
    validate,
    validate_video,
)
from neolab.families import KREA2, MINIMAXH3  # noqa: E402
from neolab.families.base import (  # noqa: E402
    Capabilities,
    EngineError,
    FamilySpec,
    LatentSpec,
    RoleSpec,
    SamplingSpec,
)

PIKA_REL = "loras/MMH3/pika_h3_flex_fl2va_comfy_bf16.safetensors"


def _vreq(**kw):
    base = dict(prompt="a cat walking on the beach", width=480, height=256, frames=22,
                family="minimax_h3")
    base.update(kw)
    return VideoRequest(**base)


def _stub_video(cid, *, default_lora="", schedulers=("simple",),
                steps_by_scheduler=None, **caps):
    """最小视频家族桩（不 register，免污染全局家族集）。

    `audio=True` 缺省让音频闸不误伤；`lora` 能力位走 caps（默认 False）。
    `steps_by_scheduler` 让加速档一跳可测：声明的 scheduler = 自带步数契约的档。
    """
    capabilities = Capabilities(t2i=False, video=True, audio=True, **caps)
    return FamilySpec(
        id=cid, display="stub", media="video",
        roles=(RoleSpec("dit", True, "stub.safetensors"),),
        latent=LatentSpec(16, 8, 2, 32),
        sampling=SamplingSpec(1.0, ("euler",), schedulers,
                              lambda steps, tokens, shift: [1.0, 0.0],
                              default_lora=default_lora,
                              steps_by_scheduler=steps_by_scheduler or {}),
        video_sampling={"frames_min": 1, "frames_max": 1000},
        capabilities=capabilities, quant_formats=("int8",), budget_peak_mib=1,
        detect=lambda k: False, cfg_from_header=lambda s: {},
        load_assets=lambda *a, **k: {}, condition=lambda *a, **k: {},
        prepare_latent=lambda *a, **k: {}, predict=lambda *a, **k: {},
        decode=lambda *a, **k: {})


def test_plain_video_request_gets_factory_lora():
    """H3 出厂档：不带 lora + 非加速档 = 引擎照 default_lora 挂 pika（绝对路径、强度 1.0）。"""
    req = _vreq()
    validate_video(req, MINIMAXH3)
    assert req.lora == [{"path": str(registry.MODEL_ROOT / PIKA_REL), "strength": 1.0}]
    # 挂上的 lora 进请求契约（快照/溯源读 req.lora）：往返无损
    assert VideoRequest.from_dict(req.to_dict()) == req


def test_explicit_lora_is_respected_not_stacked():
    """显式给了 lora 就原样尊重：引擎不叠出厂配对。"""
    req = _vreq(lora=[{"path": "E:/loras/my.safetensors", "strength": 0.8}])
    validate_video(req, MINIMAXH3)
    assert req.lora == [{"path": "E:/loras/my.safetensors", "strength": 0.8}]


def test_accelerated_scheduler_gets_no_lora():
    """已加速的步数档不挂出厂 LoRA：scheduler 落在家族 steps_by_scheduler 表里 =
    该调度自带步数契约（少步蒸馏档），蒸馏档自带配对，再叠出厂 LoRA 是口径外
    （用户口径：步数已加速则不能加）。桩家族声明 fast={4} 步契约，与 H3 的
    pi_flow/beta 同一条判据。"""
    fam = _stub_video("stubvid_fast", default_lora=PIKA_REL,
                      schedulers=("simple", "fast"), steps_by_scheduler={"fast": [4]})
    req = VideoRequest(prompt="x", family="stubvid_fast", scheduler="fast", steps=4)
    validate_video(req, fam)
    assert req.lora == []


def test_family_without_default_lora_is_untouched():
    """家族没声明 default_lora（turbo 档出厂即少步、无需配）= 不挂。"""
    req = GenerateRequest(prompt="x", family="krea2", width=576, height=576, steps=8)
    validate(req, KREA2)
    assert req.lora == []


def test_filled_lora_still_passes_the_capability_gate():
    """代挂的 lora 照走能力位闸：家族声明了 default_lora 但 lora 能力位关 = 显式拒，
    不静默降级（挂了却没能力注入 = 显式失败，不是悄悄丢掉）。"""
    fam = _stub_video("stubvid_lora_off", default_lora=PIKA_REL)   # lora 能力位默认 False
    with pytest.raises(EngineError) as exc:
        validate_video(VideoRequest(prompt="x", family="stubvid_lora_off"), fam)
    assert exc.value.code == "capability_unsupported"
    # 能力位开 = 代挂成立（与 H3 出厂档同一口径）
    fam2 = _stub_video("stubvid_lora_on", default_lora=PIKA_REL, lora=True)
    req = VideoRequest(prompt="x", family="stubvid_lora_on")
    validate_video(req, fam2)
    assert req.lora == [{"path": str(registry.MODEL_ROOT / PIKA_REL), "strength": 1.0}]