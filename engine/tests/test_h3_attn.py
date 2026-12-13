"""pi-H3 / MiniMaxH3 注意力后端（sage / sol）探测与拒绝路径单测（CPU，无需第三方包）。

口径：sage = INT8 稠密 SDPA 双核路径（pip `sageattention>=2.1.1` 可选增强 -> diffusers
原生 sage 后端；缺席 -> comfy_kitchen `int8_attention` 兜底核）；sol = comfy_kitchen
`sol_attn` 块稀疏（CUDA sm_80+，条件前缀行走 sink 精确通道）。两档都只依赖
comfy-kitchen（钉版硬依赖）：环境缺 = 该档不可用（manifest 不透出、请求显式
`attn_unsupported`），不静默回退 dense。

用例写成环境无关：依赖「装没装」的断言都先探测再分支，测试机有没有包都成立。
"""
import pytest

from neolab.core.schema import VideoRequest, validate_video
from neolab.errors import EngineError
from neolab.families import KREA2, MINIMAXH3
from neolab.parts.h3 import attn as h3_attn


# ---------- parts/h3/attn.py 探测 ----------

def test_sage_package_available_reason_names_package():
    ok, reason = h3_attn.sage_package_available()
    if not ok:
        assert "sageattention" in reason      # 不可用必点缺的包名（安装指引）
    # 可用时 reason 为空——不硬写环境状态


def test_sol_available_reason_names_kernel():
    ok, reason = h3_attn.sol_available()
    if not ok:
        assert "comfy_kitchen" in reason and "sol_attn" in reason


def test_fused_available_reason_names_kernel_or_cuda():
    ok, reason = h3_attn.fused_available()
    if not ok:
        assert "rms_rope_split_half_" in reason or "CUDA" in reason


def test_int8_attention_available_reason_names_kernel():
    ok, reason = h3_attn.int8_attention_available()
    if not ok:
        assert "comfy_kitchen" in reason


# ---------- 装载期施加：契约拒绝路径（CPU 可跑，不碰核） ----------

def test_apply_sol_attn_rejects_without_proper_model():
    # dummy 模型（无 transformer_blocks）：无论核可不可用都显式拒，永不静默放过
    with pytest.raises(EngineError) as ei:
        h3_attn.apply_sol_attn(object(), device="cuda")
    assert ei.value.code == "attn_unsupported"


def test_apply_int8_attn_rejects_without_proper_model():
    with pytest.raises(EngineError) as ei:
        h3_attn.apply_int8_attn(object(), device="cuda")
    assert ei.value.code == "attn_unsupported"


def test_apply_fused_attn_rejects_without_proper_model():
    with pytest.raises(EngineError) as ei:
        h3_attn.apply_fused_attn(object(), device="cuda")
    assert ei.value.code == "attn_unsupported"


def test_apply_sol_attn_rejects_cpu_compute_device():
    # 设备口径 = 计算设备：块级流式下参数驻留宿主是常态（前向逐块上卡），
    # 拒的是"核要在非 CUDA 设备上算"，不是"权重暂时不在卡上"。
    # dummy 模型过结构/几何检查（head_dim=128），停在设备检查上。
    import types
    attn0 = types.SimpleNamespace(to_q=None, norm_q=None, to_out=None, heads=1, head_dim=128)
    model = types.SimpleNamespace(transformer_blocks=[types.SimpleNamespace(attn=attn0)])
    with pytest.raises(EngineError) as ei:
        h3_attn.apply_sol_attn(model, device="cpu")
    assert ei.value.code == "attn_unsupported"
    assert ei.value.details["device"] == "cpu"


def test_sol_processor_rejects_masked_call():
    # 契约拒在核 import 之前：H3 打包单文档无 mask，带 mask = 显式拒（CPU 可跑）
    with pytest.raises(EngineError) as ei:
        h3_attn.MiniMaxHSolAttnProcessor()(None, None, None, attention_mask=object())
    assert ei.value.code == "attn_unsupported"


def test_int8_processor_rejects_masked_call():
    with pytest.raises(EngineError) as ei:
        h3_attn.MiniMaxHInt8AttnProcessor()(None, None, None, attention_mask=object())
    assert ei.value.code == "attn_unsupported"


# ---------- sol sink：前缀行 -> 块区间换算与上下文管理（纯 CPU） ----------

def test_sol_sink_blocks_math():
    assert h3_attn.sol_sink_blocks(0, 4096) == (None, None)     # 无条件行 = 无 sink
    assert h3_attn.sol_sink_blocks(-5, 4096) == (None, None)
    assert h3_attn.sol_sink_blocks(64, 4096) == ([0, 1], [0, 1])
    assert h3_attn.sol_sink_blocks(100, 4096) == ([0, 2], [0, 2])   # ceil(100/64)=2
    assert h3_attn.sol_sink_blocks(65, 65) == ([0, 2], [0, 2])      # ragged 尾块也占一块
    with pytest.raises(EngineError) as ei:
        h3_attn.sol_sink_blocks(5000, 4096)                      # 前缀超序列长度 = 布局记账错
    assert ei.value.code == "sol_sink_missing"


def test_sol_sink_context_sets_and_restores():
    prev = h3_attn._SOL_SINK_ROWS
    with h3_attn.sol_sink(128):
        assert h3_attn._SOL_SINK_ROWS == 128
        assert h3_attn._require_sol_sink(4096) == 128
    assert h3_attn._SOL_SINK_ROWS == prev                        # 退出恢复（会话复用零残留）
    with h3_attn.sol_sink(None):
        with pytest.raises(EngineError) as ei:                   # 没挂上下文 = 显式拒，不静默无 sink
            h3_attn._require_sol_sink(4096)
        assert ei.value.code == "sol_sink_missing"


# ---------- 家族声明：词表与透出分离 ----------

def test_minimax_h3_declares_sage_sol_vocabulary():
    # 静态词表（核心 schema 验收口径）：flex / flex_fused / sage / sol 四档都在
    assert set(MINIMAXH3.attn_modes) == {"flex", "flex_fused", "sage", "sol"}
    assert MINIMAXH3.attn_modes[0] == "flex"      # 优先级首档 = 原生 flex（sage 长序列数值回退）
    assert callable(MINIMAXH3.attn_probe)         # 透出过滤钩子在位


def test_to_dict_exposure_filtered_by_probe(monkeypatch):
    # 换掉探测为已知函数：to_dict 只透出探测放行的档（机制测试，环境无关）
    monkeypatch.setattr(MINIMAXH3, "attn_probe", lambda m: m in ("flex", "sol"))
    assert MINIMAXH3.to_dict()["attn_modes"] == ["flex", "sol"]
    # 无探测的家族：全量词表照旧透出（base.py 改动的回归位）
    assert KREA2.attn_probe is None
    assert KREA2.to_dict()["attn_modes"] == list(KREA2.attn_modes)


def test_exposure_matches_probe_in_current_env():
    # 当前环境透出清单 = 静态词表里过探测的档（同源，不硬写环境状态）
    exposed = MINIMAXH3.to_dict()["attn_modes"]
    expected = [m for m in MINIMAXH3.attn_modes if MINIMAXH3.attn_probe(m)]
    assert exposed == expected
    assert "flex" in exposed                      # flex 恒可用


# ---------- VideoRequest 带 attn 位 ----------

def test_video_request_carries_attn():
    assert VideoRequest(prompt="x").attn == ""               # 空 = 家族首个可用档（schema 校验前落值）
    assert VideoRequest.from_dict({"prompt": "x", "attn": "sage"}).attn == "sage"
    with pytest.raises(EngineError):
        VideoRequest.from_dict({"prompt": "x", "bogus": 1})  # 未知字段仍显式拒


# ---------- validate_video：词表拒 + 环境拒 ----------

def test_validate_video_rejects_unknown_attn():
    with pytest.raises(EngineError) as ei:
        validate_video(VideoRequest(prompt="x", family="minimax_h3", attn="bogus"), MINIMAXH3)
    assert ei.value.code == "attn_unsupported"


def test_validate_video_accepts_flex():
    v = validate_video(VideoRequest(prompt="x", family="minimax_h3", attn="flex"), MINIMAXH3)
    assert v["req"].attn == "flex"


def test_validate_video_defaults_empty_attn_to_first_available():
    # 空 attn = 家族首个可用档（H3 优先级序 flex → sage → sol；本机 flex 恒可用即落 flex）
    req = VideoRequest(prompt="x", family="minimax_h3")
    validate_video(req, MINIMAXH3)
    expected = next((m for m in MINIMAXH3.attn_modes if MINIMAXH3.attn_probe(m)),
                    MINIMAXH3.attn_modes[0])
    assert req.attn == expected
    assert req.attn in MINIMAXH3.attn_modes


def test_validate_video_rejects_unavailable_optional_attn():
    # flex_fused / sage / sol 在词表内，但环境不可用 = 家族 validate_request 一道显式拒
    # （装载前执法，不白装权重）；可用则照常过。门槛与执法同源：
    # flex_fused = comfy_kitchen rms_rope_split_half_ + CUDA；
    # sage = pip 权威探测 OR comfy_kitchen int8 核；sol = comfy_kitchen sol_attn 核。
    fused_ok, _ = h3_attn.fused_available()
    sage_ok = h3_attn.sage_backend_available()[0] or h3_attn.int8_attention_available()[0]
    sol_ok, _ = h3_attn.sol_available()
    for mode, ok in (("flex_fused", fused_ok), ("sage", sage_ok), ("sol", sol_ok)):
        req = VideoRequest(prompt="x", family="minimax_h3", attn=mode)
        if ok:
            assert validate_video(req, MINIMAXH3)["req"].attn == mode
        else:
            with pytest.raises(EngineError) as ei:
                validate_video(req, MINIMAXH3)
            assert ei.value.code == "attn_unsupported"