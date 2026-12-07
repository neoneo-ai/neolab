"""生命周期守卫（P2）：会话缓存键、显存预算提醒、LoRA 注入生命周期、错误结构化详情。

口径：会话复用不能跨请求残留任何东西（权重档、注意力实现、dtype、LoRA），
显存预算是预估提醒非门槛（执法 = 运行时碎片守卫 + vram_oom 兜底，契约在
test_engine_vram_budget.py），注入必须可还原，失败要带机器读的细节。
全部 CPU 侧可跑（显存账用 monkeypatch 桩卡）。
"""
import sys
import time
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neolab.engine.families import KREA2, MINIMAXH3  # noqa: E402
from neolab.engine.families.base import EngineError  # noqa: E402
from neolab.engine.jobs import JobStore  # noqa: E402
from neolab.engine.schema import GenerateRequest  # noqa: E402
from neolab.engine.session import EngineSession  # noqa: E402


def req(**kw):
    base = dict(prompt="a red cube", width=576, height=576, steps=4, seed=0, family="krea2")
    base.update(kw)
    return GenerateRequest(**base)


PATHS = {"dit": Path("F:/models/diffusion_models/krea2_turbo_int8_convrot.safetensors")}


def test_cache_key_separates_everything_the_load_depends_on():
    """换 dtype / quant / attn / LoRA 都必须换会话键（同键 = 复用上一发装载好的模型）。"""
    s = EngineSession(device="cpu")
    base = s.cache_key(KREA2, PATHS, {"quant": "int8", "attn": "flex"})
    assert s.cache_key(KREA2, PATHS, {"quant": "int8", "attn": "flex"}) == base
    assert s.cache_key(KREA2, PATHS, {"quant": "fp8", "attn": "flex"}) != base
    assert s.cache_key(KREA2, PATHS, {"quant": "int8", "attn": "segmented"}) != base
    assert s.cache_key(KREA2, PATHS, {"quant": "int8", "attn": "flex",
                                      "lora": [{"path": "a.safetensors", "strength": 1.0}]}) != base
    # LoRA 指纹与顺序无关（集合语义），与强度有关
    k1 = s.cache_key(KREA2, PATHS, {"lora": [{"path": "a.safetensors", "strength": 1.0},
                                             {"path": "b.safetensors", "strength": 0.5}]})
    k2 = s.cache_key(KREA2, PATHS, {"lora": [{"path": "b.safetensors", "strength": 0.5},
                                             {"path": "a.safetensors", "strength": 1.0}]})
    assert k1 == k2
    assert s.cache_key(KREA2, PATHS, {"lora": [{"path": "a.safetensors", "strength": 0.5},
                                               {"path": "b.safetensors", "strength": 0.5}]}) != k1
    assert EngineSession(device="cpu", dtype=torch.float16).cache_key(
        KREA2, PATHS, {}) != s.cache_key(KREA2, PATHS, {})


def test_vram_budget_is_advisory_not_a_gate(monkeypatch):
    """budget_peak_mib 只是预估提醒：空闲显存远低于预估也不拒绝（旧 `vram_budget` 门槛已退役）。

    执法移交运行时现实（碎片守卫 + `vram_oom` 兜底），完整契约见 test_engine_vram_budget.py。"""
    session = EngineSession(device="cuda")
    monkeypatch.setattr(EngineSession, "cuda", lambda self: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info",
                        lambda device=None: (1000 * 2**20, 24 * 2**30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
    result = session.budget_advisory(KREA2)        # 不抛 = 不是门槛
    assert result["predicted_peak_mib"] == KREA2.budget_peak_mib
    assert result["over_mib"] == KREA2.budget_peak_mib - 1000
    assert session.info["budget_advisory"]["predicted_peak_mib"] == KREA2.budget_peak_mib
    assert session.info["budget_probe"]["driver_free_mib"] == 1000
    assert "budget_checked" not in session.info    # 旧执法标志退役


def test_h3_lora_is_not_injected_at_load_time():
    """装载期注入 = LoRA 随会话缓存跨请求残留。注入只准发生在 apply_loras（P2 硬口径）。"""
    src = (ROOT / "src/neolab/engine/families/minimaxh3.py").read_text(encoding="utf-8")
    load_body = src.split("def load_assets")[1].split("\ndef ")[0]
    assert "apply_lora(" not in load_body and "bake_lora(" not in load_body
    assert callable(MINIMAXH3.apply_loras) and callable(MINIMAXH3.release_loras)
    # 引擎路径不认 bake（永久改权重与会话缓存冲突）；bake 只准住在零件/脚本里
    engine_src = "".join(p.read_text(encoding="utf-8")
                         for p in (ROOT / "src/neolab/engine").rglob("*.py"))
    assert "bake_lora" not in engine_src
    # LoRA 生命周期住在共享阶段机里（出图/出片共用）：媒体侧只准通过 StageRunner 走采样
    pipe = (ROOT / "src/neolab/engine/pipeline.py").read_text(encoding="utf-8")
    assert "spec.apply_loras" in pipe and "spec.release_loras" in pipe
    for media in ("image.py", "video.py"):
        src = (ROOT / f"src/neolab/engine/{media}").read_text(encoding="utf-8")
        assert "StageRunner" in src and "runner.sampling(" in src
        assert "spec.apply_loras" not in src and "spec.release_loras" not in src


def test_release_lora_restores_forward_branch():
    """前向旁路必须可还原：卸钩后逐位回到基座前向（会话复用的前提）。"""
    from neolab.parts.h3.lora import attach_branch, release_lora

    lin = nn.Linear(4, 4)
    base = lin.forward
    x = torch.randn(3, 4)
    expect = base(x)
    state = []
    attach_branch(lin, torch.eye(4), torch.eye(4), None, 1.0, "cpu", state)
    assert lin.forward is not base
    assert not torch.equal(lin.forward(x), expect)     # 旁路确实生效
    assert release_lora(lin, state) == 1
    assert lin.forward == base                     # 还原到基座前向（bound method 相等）
    assert torch.equal(lin.forward(x), expect)         # 逐位还原
    assert release_lora(lin, []) == 0                  # 空还原表是合法幂等


def test_engine_error_details_reaches_the_job_snapshot():
    """EngineError.details 随作业快照落盘：message 给人读，details 给机器读。"""
    def runner(job):
        raise EngineError("vram_oom", "显存不够", details={"context": "sampling",
                                                           "oom_message": "CUDA out of memory"})

    store = JobStore(runner)
    job = store.submit(req())
    snap = {}
    for _ in range(200):
        snap = store.get(job.id).snapshot()
        if snap["status"] in ("failed", "succeeded", "cancelled"):
            break
        time.sleep(0.05)
    assert snap["status"] == "failed" and snap["code"] == "vram_oom"
    assert snap["details"] == {"context": "sampling", "oom_message": "CUDA out of memory"}


def test_engine_error_details_is_optional_and_default_empty():
    exc = EngineError("request_invalid", "prompt 不能为空")
    assert exc.details == {}
    assert str(exc) == "[request_invalid] prompt 不能为空"