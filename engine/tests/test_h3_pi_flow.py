r"""pi-H3 蒸馏接线单测：pi_flow sigma 表黄金值 + 家族声明面 + 配对校验。

口径来源（逐位对拍参照，全部 Apache-2.0）：
  LakonLab `FlowEulerODEScheduler.set_timesteps`（raw linspace + endpoint 收缩 + shift + 补 0）；
  音频表 = 对视频表做 `time_shift_sigma(12→3)`（对同一条 raw 格单独 shift 的数学恒等）。
配对校验规则住家族 `validate_request`（核心只保证装载前调用）：pi_flow ⇔ adapter、
steps ∈ {2,4}、shift 出厂、基座 pruned（header 事实）、ref2va/refs 拒。
"""
import json
import struct
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.core.sampler import pi_flow_sigmas, time_shift_sigma     # noqa: E402
from neolab.core.schema import VideoRequest                          # noqa: E402
from neolab.errors import EngineError                                 # noqa: E402
from neolab.families import FAMILIES                                  # noqa: E402

SPEC = FAMILIES["minimax_h3"]


def write_f32_safetensors(path, tensors):
    """最小 safetensors 写者（F32 only，与 units/pruned/adapter 测试同一条读侧口径）。"""
    offset, header = 0, {}
    for key, tensor in tensors.items():
        tensor = tensor.contiguous()
        nbytes = tensor.numel() * tensor.element_size()
        header[key] = {"dtype": "F32", "shape": list(tensor.shape),
                       "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        for tensor in tensors.values():
            fh.write(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return path


# ---------------- sigma 表黄金值（手算分数对拍 LakonLab 公式） ----------------

def test_pi_flow_sigmas_golden_4step_shift12():
    # raw = linspace(1, 1/7, 4) = [1, 5/7, 3/7, 1/7]；σ' = 12σ/(1+11σ)
    got = pi_flow_sigmas(4, 12.0)
    want = [1.0, 30 / 31, 0.9, 2 / 3, 0.0]
    assert len(got) == 5
    for g, w in zip(got, want):
        assert abs(g - w) < 1e-12, (g, w)


def test_pi_flow_sigmas_golden_2step_shift12():
    # endpoint = 0.5/(2-0.5) = 1/3；raw = [1, 1/3]；σ' = 12σ/(1+11σ) -> [1, 6/7]
    got = pi_flow_sigmas(2, 12.0)
    want = [1.0, 6 / 7, 0.0]
    assert len(got) == 3
    for g, w in zip(got, want):
        assert abs(g - w) < 1e-12, (g, w)


def test_pi_flow_endpoint_formula():
    # endpoint = max_raw_t·final_scale/(n-1+final_scale)；末位非零 sigma 反推 raw 格
    for n in (2, 4, 8):
        got = pi_flow_sigmas(n, 1.0)          # shift=1：σ' = σ（恒等）
        assert abs(got[0] - 1.0) < 1e-12
        endpoint = 0.5 / (n - 1 + 0.5)
        assert abs(got[-2] - endpoint) < 1e-12, (n, got[-2], endpoint)
        assert got[-1] == 0.0
        assert len(got) == n + 1


def test_pi_flow_audio_chain_is_exact():
    """核心音频链（对视频表 time_shift_sigma(12→3)）= 对同一 raw 格单独 shift3（恒等）。"""
    for n in (2, 4):
        video = pi_flow_sigmas(n, 12.0)
        audio_direct = pi_flow_sigmas(n, 3.0)
        audio_chain = [time_shift_sigma(s, 12.0, 3.0) for s in video]
        for a, b in zip(audio_chain, audio_direct):
            assert abs(a - b) < 1e-12, (n, a, b)


def test_pi_flow_rejects_bad_steps():
    with pytest.raises(EngineError) as ei:
        pi_flow_sigmas(0, 12.0)
    assert ei.value.code == "steps_invalid"


# ---------------- 家族声明面 ----------------

def test_family_wiring():
    assert "pi_flow" in SPEC.sampling.schedulers
    assert "simple" in SPEC.sampling.schedulers
    # 家族挂的是三参包装（核心 video.py 按 (steps, tokens, shift) 分派）；
    # pi_flow 表形不依赖 tokens，产出表与核心 pi_flow_sigmas 逐位一致
    pi_flow_fn = SPEC.sampling.sigmas_by_scheduler.get("pi_flow")
    assert pi_flow_fn is not None
    assert pi_flow_fn(4, None, 12.0) == pi_flow_sigmas(4, 12.0)
    assert SPEC.capabilities.distill_adapter is True
    assert SPEC.capabilities.lora is True          # 两条注入面并存
    plugins = {p.role: p for p in SPEC.plugins}
    assert set(plugins) == {"adapter", "vdn_stage"}
    adapter_plugin = plugins["adapter"]
    assert adapter_plugin.check is not None and adapter_plugin.apply is not None
    assert adapter_plugin.release is not None and adapter_plugin.stats_empty is not None
    assert "adapter" in {r.role for r in SPEC.roles}
    adapter_role = next(r for r in SPEC.roles if r.role == "adapter")
    assert adapter_role.required is False and adapter_role.default == ""
    assert SPEC.validate_request is not None
    # manifest 透出（Studio/CLI 消费面）：调度词表、能力位、角色表
    d = SPEC.to_dict()
    assert "pi_flow" in d["sampling"]["schedulers"]
    assert d["capabilities"]["distill_adapter"] is True
    assert "adapter" in [r["role"] for r in d["roles"]]
    assert "plugins" not in d                      # 插件表不进 manifest（白名单外）


# ---------------- 配对校验（validate_request） ----------------

@pytest.fixture(scope="module")
def dit_files(tmp_path_factory):
    """合成 dit 检查点：pruned（表 + rank-8 adaln）/ 标准（无表）/ ref2va pruned。"""
    root = tmp_path_factory.mktemp("dit")
    pruned = write_f32_safetensors(root / "minimax_h3_fl2va_pruned_fake.safetensors", {
        "adaln_t_table": torch.zeros(1025, 8),
        "blocks.0.adaln_proj.linear.weight": torch.zeros(16, 8),
        "video_patch_proj.weight": torch.zeros(4, 4),
    })
    standard = write_f32_safetensors(root / "minimax_h3_fl2va_fake.safetensors", {
        "blocks.0.adaln_proj.linear.weight": torch.zeros(16, 2688),
        "video_patch_proj.weight": torch.zeros(4, 4),
    })
    ref2va = write_f32_safetensors(root / "minimax_h3_ref2va_pruned_fake.safetensors", {
        "adaln_t_table": torch.zeros(1025, 8),
        "blocks.0.adaln_proj.linear.weight": torch.zeros(16, 8),
        "video_patch_proj.weight": torch.zeros(4, 4),
    })
    return {"pruned": str(pruned), "standard": str(standard), "ref2va": str(ref2va)}


def make_req(dit, **over):
    base = {"prompt": "t", "steps": 4, "scheduler": "pi_flow",
            "models": {"adapter": "pi_h3_1_5_4step_adapter.safetensors", "dit": dit}}
    base.update(over)
    return VideoRequest(**base)


def test_validate_request_paired_passes(dit_files):
    SPEC.validate_request(make_req(dit_files["pruned"]), {"shift": 12.0})   # 不抛 = 过
    SPEC.validate_request(make_req(dit_files["pruned"], steps=2), {"shift": 12.0})
    SPEC.validate_request(make_req(dit_files["pruned"], shift=12.0), {"shift": 12.0})


def test_pi_flow_without_adapter_rejected(dit_files):
    req = make_req(dit_files["pruned"], models={"dit": dit_files["pruned"]})
    with pytest.raises(EngineError) as ei:
        SPEC.validate_request(req, {"shift": 12.0})
    assert ei.value.code == "request_invalid"
    assert "pi_flow" in ei.value.message


def test_adapter_without_pi_flow_rejected(dit_files):
    req = make_req(dit_files["pruned"], scheduler="simple")
    with pytest.raises(EngineError) as ei:
        SPEC.validate_request(req, {"shift": 12.0})
    assert ei.value.code == "request_invalid"


def test_adapter_steps_gate(dit_files):
    for bad in (1, 3, 8, 20):
        with pytest.raises(EngineError) as ei:
            SPEC.validate_request(make_req(dit_files["pruned"], steps=bad), {"shift": 12.0})
        assert ei.value.code == "request_invalid"
        assert "steps" in ei.value.message


def test_adapter_shift_override_rejected(dit_files):
    with pytest.raises(EngineError) as ei:
        SPEC.validate_request(make_req(dit_files["pruned"], shift=8.0), {"shift": 12.0})
    assert ei.value.code == "request_invalid"


def test_adapter_refs_rejected(dit_files):
    for field in ("ref_images", "ref_videos", "ref_audios"):
        req = make_req(dit_files["pruned"])
        setattr(req, field, ["something"])
        with pytest.raises(EngineError) as ei:
            SPEC.validate_request(req, {"shift": 12.0})
        assert ei.value.code == "request_invalid", field
        assert field in ei.value.message


def test_adapter_standard_dit_rejected(dit_files):
    with pytest.raises(EngineError) as ei:
        SPEC.validate_request(make_req(dit_files["standard"]), {"shift": 12.0})
    assert ei.value.code == "adapter_base_not_pruned"
    assert "pruned" in ei.value.message


def test_adapter_ref2va_dit_rejected(dit_files):
    with pytest.raises(EngineError) as ei:
        SPEC.validate_request(make_req(dit_files["ref2va"]), {"shift": 12.0})
    assert ei.value.code == "request_invalid"
    assert "ref2va" in ei.value.message


def test_no_adapter_requests_untouched(dit_files):
    """不带 adapter：pi_flow 拒（无基），simple 放行（出厂口径零回归）。"""
    plain = VideoRequest(prompt="t", steps=20, scheduler="simple",
                         models={"dit": dit_files["standard"]})
    SPEC.validate_request(plain, {"shift": 12.0})          # 不抛 = 过
    pi_only = VideoRequest(prompt="t", steps=4, scheduler="pi_flow",
                           models={"dit": dit_files["standard"]})
    with pytest.raises(EngineError):
        SPEC.validate_request(pi_only, {"shift": 12.0})


def test_missing_dit_file_defers_to_resolve(dit_files):
    """dit 解析失败不在校验层抢跑（resolve_models 稍后显式报 model_not_found）。"""
    req = make_req(str(Path(dit_files["pruned"]).parent / "no_such_file.safetensors"))
    SPEC.validate_request(req, {"shift": 12.0})            # 不抛 = 交给解析层