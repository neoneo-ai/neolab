"""LLM provider adapters 的 live 探测（gpu 件，默认 lane 排除）。

真件探测、不打桩：任一响应的本地 provider（strata:8080 / lmstudio:1234 / ollama:11434）
上跑 probe / capabilities / watch 形状断言 + 一次 unload/load 往返。显存 window NO-GO 时
conftest 自动 skip；provider 全不应时本件显式 skip（不静默通过）。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "harness"))

import llm_providers as lp


def _adapter():
    found = lp.detect_providers()
    if not found:
        pytest.skip("no local LLM provider responds "
                    "(strata:8080 / lmstudio:1234 / ollama:11434)")
    name, base = found[0]
    if name == "strata":
        key, _ = lp.find_api_key("", base)
        return lp.StrataProvider(base=base, api_key=key)
    if name == "lmstudio":
        return lp.LMStudioProvider(base=base)
    return lp.OllamaProvider(base=base)


@pytest.mark.gpu
def test_live_probe_and_capability_shapes():
    a = _adapter()
    p = a.probe()
    assert p["up"] is True and p["code"] == 200
    caps = a.capabilities()
    assert set(caps) >= {"unload", "load_proactive", "reserve", "watch", "note"}
    assert caps["reserve"] in ("supported", "unsupported", "unknown")
    w = a.watch()
    assert set(w) == {"state", "vram_free_mib", "on_card", "busy"}


@pytest.mark.gpu
def test_live_unload_load_roundtrip():
    a = _adapter()
    p = a.probe()
    if not p["up"]:
        pytest.skip(f"provider {a.name} not up: {p.get('error')}")
    res = a.unload()
    assert res["ok"] is True, res
    if a.load_proactive:
        back = a.load()
        assert back["ok"] is True, back
    else:
        assert a.auto_load_note, f"{a.name} must explain its auto-load"