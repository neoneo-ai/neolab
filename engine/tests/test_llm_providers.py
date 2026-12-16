"""LLM provider adapters（scripts/harness/llm_providers.py）与 gpu_window 弹性回落的 Tier A 测试。

零 GPU、零真实网络：monkeypatch http_json / runner / shutil.which / LAUNCH_DIR，钉住
适配器契约（probe/unload/load/reserve/reserve_release/capabilities/watch）、能力探测的
承重设计（未来引擎支持弹性 = 探测自动启用、零改码）、显式回落码（P1.4：elastic 在不支持
弹性的引擎上回落 unload，不 die 不静默）与 provider 解析（auto/none/ambiguous/unavailable）。
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "harness"))

import gpu_window
import llm_providers as lp


def _fake_http(routes):
    """routes: {path: (code, body)}；未命中的 path = 传输失败（0）。"""
    def fake(base, path, key="", body=None, timeout=30):
        p = path.split("?", 1)[0]
        if p in routes:
            code, resp = routes[p]
            return code, resp, {}
        return 0, {"error": {"message": "no route"}}, {}
    return fake


def _runner_by_command(handlers):
    """handlers: {subcommand: (rc, stdout, stderr)}；记录每次 argv 供断言。"""
    calls = []

    def run(argv, timeout=120):
        calls.append(argv)
        rc, out, err = handlers.get(argv[1], (0, "", ""))
        return SimpleNamespace(returncode=rc, stdout=out, stderr=err)
    return run, calls


def _no_key(monkeypatch):
    monkeypatch.delenv("STRATA_API_KEY", raising=False)
    monkeypatch.setattr(lp, "LAUNCH_DIR", Path("__no_such_dir__"))


# ---------------- Strata probe ----------------
def test_strata_probe_ok(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/metrics": (200, {"engine": {"vram_free_mib": 698, "expert_cache_mib": 12420,
                                     "vram_elastic": 0},
                           "live": {"state": "unloaded"}})}))
    p = lp.StrataProvider(base="http://127.0.0.1:8080").probe()
    assert p["up"] is True and p["code"] == 200 and p["auth_failed"] is False
    assert p["state"] == {"state": "unloaded", "vram_free_mib": 698,
                          "expert_cache_mib": 12420, "vram_elastic": 0}


def test_strata_probe_401_is_auth_failed(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({"/metrics": (401, {})}))
    p = lp.StrataProvider().probe()
    assert p["up"] is True and p["code"] == 401 and p["auth_failed"] is True
    assert p["error"] == "auth"


def test_strata_probe_transport_failure(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({}))
    p = lp.StrataProvider().probe()
    assert p["up"] is False and p["code"] == 0


# ---------------- Strata capabilities（承重设计：探测决定，不硬编码） ----------------
def test_capabilities_reserve_supported_when_engine_accepts(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/v1/vram": (200, {"status": "ok", "vram_free_mib": 20000})}))
    caps = lp.StrataProvider().capabilities()
    assert caps["reserve"] == "supported"
    assert caps["unload"] is True and caps["watch"] is True and caps["load_proactive"] is False


def test_capabilities_reserve_unsupported_on_400(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/v1/vram": (400, {"error": "VRAM needs an engine started with --vram-elastic (NVIDIA GPU, --serve)"})}))
    caps = lp.StrataProvider().capabilities()
    assert caps["reserve"] == "unsupported"
    assert "vram-elastic" in caps["note"]


def test_capabilities_reserve_unknown_when_not_loaded(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/v1/vram": (200, {"status": "not loaded"})}))
    caps = lp.StrataProvider().capabilities()
    assert caps["reserve"] == "unknown"


# ---------------- Strata reserve / reserve_release / unload / watch ----------------
def test_reserve_ok(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/v1/vram": (200, {"status": "ok", "vram_free_mib": 20000})}))
    res = lp.StrataProvider().reserve(20000)
    assert res["ok"] is True and res["status"] == "ok" and res["insufficient"] is False


def test_reserve_insufficient(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/v1/vram": (200, {"status": "ok", "vram_free_mib": 500})}))
    res = lp.StrataProvider().reserve(20000)
    assert res["ok"] is False and res["status"] == "insufficient" and res["insufficient"] is True


def test_reserve_deferred_when_not_loaded(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/v1/vram": (200, {"status": "not loaded"})}))
    res = lp.StrataProvider().reserve(20000)
    assert res["ok"] is True and res["status"] == "deferred"


def test_reserve_unsupported_on_400(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/v1/vram": (400, {"error": "no vr"})}))
    res = lp.StrataProvider().reserve(20000)
    assert res["ok"] is False and res["status"] == "unsupported"


def test_reserve_busy_on_409(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/v1/vram": (409, {"status": "busy"})}))
    res = lp.StrataProvider().reserve(20000)
    assert res["ok"] is False and res["status"] == "busy"


def test_reserve_release_ok_and_deferred(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/v1/vram": (200, {"status": "ok"})}))
    assert lp.StrataProvider().reserve_release()["ok"] is True
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/v1/vram": (200, {"status": "not loaded"})}))
    res = lp.StrataProvider().reserve_release()
    assert res["ok"] is True and res["status"] == "not loaded"


def test_reserve_release_unsupported_and_busy(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({"/v1/vram": (400, {"error": "no vr"})}))
    assert lp.StrataProvider().reserve_release()["status"] == "unsupported"
    monkeypatch.setattr(lp, "http_json", _fake_http({"/v1/vram": (409, {"status": "busy"})}))
    assert lp.StrataProvider().reserve_release()["status"] == "busy"


def test_unload_status_mapping(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({"/unload": (200, {"status": "unloaded"})}))
    assert lp.StrataProvider().unload()["ok"] is True
    monkeypatch.setattr(lp, "http_json", _fake_http({"/unload": (200, {"status": "not loaded"})}))
    assert lp.StrataProvider().unload()["ok"] is True
    monkeypatch.setattr(lp, "http_json", _fake_http({"/unload": (409, {"status": "busy"})}))
    res = lp.StrataProvider().unload()
    assert res["ok"] is False and res["status"] == "busy"


def test_watch_busy_states(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/metrics": (200, {"engine": {"vram_free_mib": 698}, "live": {"state": "generating"}})}))
    w = lp.StrataProvider().watch()
    assert w["busy"] is True and w["state"] == "generating"
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/metrics": (200, {"engine": {"vram_free_mib": 20000}, "live": {"state": "unloaded"}})}))
    w = lp.StrataProvider().watch()
    assert w["busy"] is False and w["on_card"] is False


# ---------------- find_api_key 优先级：cli > env > launch-json ----------------
def test_find_api_key_cli_wins(monkeypatch):
    monkeypatch.setenv("STRATA_API_KEY", "sk-env")
    assert lp.find_api_key("sk-cli", "http://127.0.0.1:8080") == ("sk-cli", "cli")


def test_find_api_key_env(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATA_API_KEY", "sk-env")
    monkeypatch.setattr(lp, "LAUNCH_DIR", tmp_path)
    (tmp_path / "x.json").write_text(json.dumps({"port": 8080, "api_key": "sk-launch"}),
                                     encoding="utf-8")
    assert lp.find_api_key("", "http://127.0.0.1:8080") == ("sk-env", "env")


def test_find_api_key_launch_json_port_match(monkeypatch, tmp_path):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "LAUNCH_DIR", tmp_path)
    (tmp_path / "ud.json").write_text(json.dumps({"port": 8080, "api_key": "sk-launch"}),
                                      encoding="utf-8")
    (tmp_path / "other.json").write_text(json.dumps({"port": 9090, "api_key": "sk-other"}),
                                         encoding="utf-8")
    assert lp.find_api_key("", "http://127.0.0.1:8080") == ("sk-launch", "launch-json")


def test_find_api_key_no_source(monkeypatch, tmp_path):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "LAUNCH_DIR", tmp_path)
    (tmp_path / "x.json").write_text(json.dumps({"port": 8080, "api_key": "not-sk"}),
                                     encoding="utf-8")
    assert lp.find_api_key("", "http://127.0.0.1:8080") == ("", "none")


# ---------------- detect_providers / resolve_provider ----------------
def test_detect_single_responder(monkeypatch):
    monkeypatch.setattr(lp, "http_json", _fake_http({"/metrics": (200, {})}))
    assert lp.detect_providers() == [("strata", lp.DEFAULT_STRATA)]


def test_detect_strata_401_counts(monkeypatch):
    monkeypatch.setattr(lp, "http_json", _fake_http({"/metrics": (401, {})}))
    assert lp.detect_providers() == [("strata", lp.DEFAULT_STRATA)]


def test_detect_ambiguous(monkeypatch):
    monkeypatch.setattr(lp, "http_json", _fake_http({"/metrics": (200, {}),
                                                    "/api/tags": (200, {})}))
    found = lp.detect_providers()
    assert [n for n, _ in found] == ["strata", "ollama"]


def test_detect_none(monkeypatch):
    monkeypatch.setattr(lp, "http_json", _fake_http({}))
    assert lp.detect_providers() == []


def test_resolve_none_and_bad_provider():
    assert lp.resolve_provider("none") is None
    with pytest.raises(lp.ProviderError) as ei:
        lp.resolve_provider("vllm")
    assert ei.value.code == "bad_provider"


def test_resolve_auto_unavailable(monkeypatch):
    monkeypatch.setattr(lp, "http_json", _fake_http({}))
    with pytest.raises(lp.ProviderError) as ei:
        lp.resolve_provider("auto")
    assert ei.value.code == lp.CODE_PROVIDER_UNAVAILABLE


def test_resolve_auto_ambiguous(monkeypatch):
    monkeypatch.setattr(lp, "http_json", _fake_http({"/metrics": (200, {}),
                                                    "/api/tags": (200, {})}))
    with pytest.raises(lp.ProviderError) as ei:
        lp.resolve_provider("auto")
    assert ei.value.code == lp.CODE_PROVIDER_AMBIGUOUS


def test_resolve_named_and_auto_pick(monkeypatch):
    a = lp.resolve_provider("strata", api_key="sk-x")
    assert isinstance(a, lp.StrataProvider) and a.base == lp.DEFAULT_STRATA
    monkeypatch.setattr(lp, "http_json", _fake_http({"/metrics": (200, {})}))
    assert isinstance(lp.resolve_provider("auto"), lp.StrataProvider)


# ---------------- LM Studio：控制面 = lms CLI；app-only（:1234 down）仍可点名协调 ----------------
def test_lmstudio_probe_app_only(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({}))
    monkeypatch.setattr(lp.shutil, "which",
                        lambda n: "C:/fake/lms.exe" if n == "lms" else None)
    run, _ = _runner_by_command({"ps": (0, "[]", "")})
    p = lp.LMStudioProvider(base=lp.DEFAULT_LMSTUDIO, runner=run).probe()
    assert p["up"] is True and p["code"] == 200
    assert p["state"] == {"server_up": False, "lms_available": True, "loaded": []}


def test_lmstudio_probe_server_up(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({"/v1/models": (200, {"data": []})}))
    monkeypatch.setattr(lp.shutil, "which",
                        lambda n: "C:/fake/lms.exe" if n == "lms" else None)
    run, _ = _runner_by_command({"ps": (0, '[{"identifier": "qwen3-8b"}]', "")})
    p = lp.LMStudioProvider(runner=run).probe()
    assert p["up"] is True and p["code"] == 200
    assert p["state"]["server_up"] is True and p["state"]["loaded"] == ["qwen3-8b"]


def test_lmstudio_unload_replays_recorded_models(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({"/v1/models": (200, {"data": []})}))
    monkeypatch.setattr(lp.shutil, "which",
                        lambda n: "C:/fake/lms.exe" if n == "lms" else None)
    run, calls = _runner_by_command({
        "ps": (0, '[{"identifier": "m1"}, {"identifier": "m2"}]', ""),
        "unload": (0, "", "")})
    a = lp.LMStudioProvider(runner=run)
    a.probe()
    res = a.unload()
    assert res["ok"] is True and res["status"] == "unloaded"
    assert [c[2] for c in calls if c[1] == "unload"] == ["m1", "m2"]
    assert all(c[0].endswith("lms.exe") for c in calls if c[1] == "unload")


def test_lmstudio_unload_partial_failure(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({"/v1/models": (200, {"data": []})}))
    monkeypatch.setattr(lp.shutil, "which",
                        lambda n: "C:/fake/lms.exe" if n == "lms" else None)
    unload_results = [(0, "", ""), (1, "", "boom")]
    calls = []

    def run(argv, timeout=120):
        calls.append(argv)
        if argv[1] == "ps":
            return SimpleNamespace(returncode=0,
                                   stdout='[{"identifier": "m1"}, {"identifier": "m2"}]',
                                   stderr="")
        rc, out, err = unload_results.pop(0)
        return SimpleNamespace(returncode=rc, stdout=out, stderr=err)
    a = lp.LMStudioProvider(runner=run)
    a.probe()                      # ps -> m1, m2
    res = a.unload()               # unload m1 ok, unload m2 rc=1
    assert res["ok"] is False and res["status"] == "partial"
    assert res["body"]["failures"][0]["stderr"] == "boom"


def test_lmstudio_unload_bulk_when_nothing_recorded(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({"/v1/models": (200, {"data": []})}))
    monkeypatch.setattr(lp.shutil, "which",
                        lambda n: "C:/fake/lms.exe" if n == "lms" else None)
    run, calls = _runner_by_command({"ps": (0, "[]", ""), "unload": (0, "No models to unload.", "")})
    a = lp.LMStudioProvider(runner=run)
    a.probe()
    res = a.unload()
    assert res["ok"] is True and res["status"] == "unloaded"
    assert ["unload", "--all"] in [c[1:] for c in calls]


def test_lmstudio_load_replays(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp, "http_json", _fake_http({"/v1/models": (200, {"data": []})}))
    monkeypatch.setattr(lp.shutil, "which",
                        lambda n: "C:/fake/lms.exe" if n == "lms" else None)
    run, calls = _runner_by_command({
        "ps": (0, '[{"identifier": "m1"}]', ""), "load": (0, "", "")})
    a = lp.LMStudioProvider(runner=run)
    a.probe()
    res = a.load()
    assert res["ok"] is True and res["status"] == "loaded"
    assert ["load", "m1"] in [c[1:] for c in calls]
    # nothing recorded -> 不猜、不装，显式标注
    run_empty, calls_empty = _runner_by_command({"ps": (0, "[]", ""), "load": (0, "", "")})
    a2 = lp.LMStudioProvider(runner=run_empty)
    a2.probe()
    res2 = a2.load()
    assert res2["ok"] is True and res2["status"] == "nothing_recorded"
    assert not [c for c in calls_empty if c[1] == "load"]


def test_lmstudio_capabilities(monkeypatch):
    _no_key(monkeypatch)
    monkeypatch.setattr(lp.shutil, "which",
                        lambda n: "C:/fake/lms.exe" if n == "lms" else None)
    caps = lp.LMStudioProvider().capabilities()
    assert caps["reserve"] == "unsupported" and caps["load_proactive"] is True
    assert caps["unload"] is True and caps["watch"] is True


# ---------------- Ollama：REST ps + ollama stop CLI ----------------
def test_ollama_probe_and_watch(monkeypatch):
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/api/tags": (200, {"models": []}),
        "/api/ps": (200, {"models": [{"name": "qwen3:8b"}]})}))
    a = lp.OllamaProvider()
    p = a.probe()
    assert p["up"] is True and p["code"] == 200
    w = a.watch()
    assert w["on_card"] is True and w["state"] == "loaded" and w["busy"] is False
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/api/tags": (200, {"models": []}),
        "/api/ps": (200, {"models": []})}))
    w = a.watch()
    assert w["on_card"] is False and w["state"] == "idle"


def test_ollama_unload_stops_loaded_models(monkeypatch):
    monkeypatch.setattr(lp.shutil, "which",
                        lambda n: "C:/fake/ollama.exe" if n == "ollama" else None)
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/api/ps": (200, {"models": [{"name": "m1"}]})}))
    run, calls = _runner_by_command({"stop": (0, "", "")})
    res = lp.OllamaProvider(runner=run).unload()
    assert res["ok"] is True and res["status"] == "unloaded"
    assert ["stop", "m1"] in [c[1:] for c in calls]
    # nothing loaded -> 显式 not loaded，不发 stop
    monkeypatch.setattr(lp, "http_json", _fake_http({
        "/api/ps": (200, {"models": []})}))
    run2, calls2 = _runner_by_command({"stop": (0, "", "")})
    res2 = lp.OllamaProvider(runner=run2).unload()
    assert res2["ok"] is True and res2["status"] == "not loaded"
    assert not [c for c in calls2 if c[1] == "stop"]


def test_ollama_load_is_auto_and_capabilities(monkeypatch):
    monkeypatch.setattr(lp.shutil, "which",
                        lambda n: "C:/fake/ollama.exe" if n == "ollama" else None)
    a = lp.OllamaProvider()
    res = a.load()
    assert res["ok"] is True and res["status"] == "auto_on_request"
    caps = a.capabilities()
    assert caps["reserve"] == "unsupported" and caps["load_proactive"] is False
    assert caps["unload"] is True and caps["watch"] is True


# ---------------- gpu_window：P1.4 弹性回落（显式码，不 die 不静默） ----------------
class _FakeAdapter:
    name = "strata"
    base = "http://127.0.0.1:8080"
    auto_load_note = "Strata auto-loads on session"
    load_proactive = False
    key_source = "env"

    def __init__(self, caps_reserve, reserve_result, release_result=None):
        self._caps_reserve = caps_reserve
        self._reserve_result = reserve_result
        self._release_result = release_result or {
            "ok": True, "status": "ok", "code": 200,
            "body": {"status": "ok", "expert_cache_mib": 12960, "vram_free_mib": 20000}}

    def probe(self):
        return {"up": True, "code": 200, "auth_failed": False, "error": "",
                "state": {"state": "unloaded", "vram_free_mib": 698,
                          "expert_cache_mib": 12420, "vram_elastic": 0}}

    def capabilities(self):
        return {"unload": True, "load_proactive": False, "reserve": self._caps_reserve,
                "watch": True, "note": ""}

    def reserve(self, mib):
        return self._reserve_result

    def reserve_release(self, timeout=330):
        return self._release_result

    def unload(self, wait_s=30, timeout=120):
        return {"ok": True, "status": "unloaded", "code": 200, "body": {}}

    def load(self, timeout=330):
        return {"ok": True, "status": "loaded", "code": 200, "body": {}, "note": ""}

    def watch(self):
        return {"state": "unloaded", "vram_free_mib": 20000, "on_card": False, "busy": False}


def _run_window(monkeypatch, tmp_path, adapter, argv):
    monkeypatch.setattr(gpu_window, "resolve_provider", lambda *a, **k: adapter)
    monkeypatch.setattr(gpu_window, "free_vram_mib", lambda: 20000)
    monkeypatch.setattr(gpu_window, "nvidia_smi_free_mib", lambda: 20000)
    monkeypatch.setattr(gpu_window, "nvidia_smi_total_mib", lambda: 24576)
    monkeypatch.setattr(gpu_window, "nvidia_smi_used_mib", lambda: 5000)
    monkeypatch.setattr(gpu_window, "ram_status_gb", lambda: {
        "avail_phys_gb": 30.0, "total_phys_gb": 96.0, "avail_pagefile_gb": 30.0,
        "committed_gb": 66.0, "load_percent": 30})
    monkeypatch.setattr(gpu_window, "top_ws_procs", lambda *a, **k: [])
    monkeypatch.setattr(gpu_window.subprocess, "run",
                        lambda cmd, **k: SimpleNamespace(returncode=0))
    monkeypatch.setattr(sys, "argv", ["gpu_window.py", "--report=" + str(tmp_path / "rep.json")] + argv)
    rc = gpu_window.main()
    return rc, json.loads((tmp_path / "rep.json").read_text(encoding="utf-8"))


def test_elastic_falls_back_to_unload_on_unsupported(monkeypatch, tmp_path):
    adapter = _FakeAdapter("unsupported", {
        "ok": False, "status": "unsupported", "code": 400,
        "body": {"error": "VRAM needs an engine started with --vram-elastic (NVIDIA GPU, --serve)"},
        "insufficient": False})
    rc, rep = _run_window(monkeypatch, tmp_path, adapter,
                          ["--mode=elastic", "--", "python", "-c", "pass"])
    assert rc == 0
    assert rep["mode_used"] == "unload"
    assert rep["reserve_fell_back"] == lp.CODE_RESERVE_UNSUPPORTED_FELL_BACK


def test_elastic_falls_back_on_insufficient(monkeypatch, tmp_path):
    adapter = _FakeAdapter("supported", {
        "ok": False, "status": "insufficient", "code": 200,
        "body": {"status": "ok", "vram_free_mib": 500}, "insufficient": True})
    rc, rep = _run_window(monkeypatch, tmp_path, adapter,
                          ["--mode=elastic", "--", "python", "-c", "pass"])
    assert rc == 0
    assert rep["mode_used"] == "unload"
    assert rep["reserve_fell_back"] == lp.CODE_RESERVE_INSUFFICIENT_FELL_BACK


def test_elastic_supported_keeps_elastic_and_restores(monkeypatch, tmp_path):
    """承重：未来引擎接受 /v1/vram -> 同一套代码走弹性全程，零改码。"""
    adapter = _FakeAdapter("supported", {
        "ok": True, "status": "ok", "code": 200,
        "body": {"status": "ok", "vram_free_mib": 20000, "expert_cache_mib": 1000,
                 "expert_cache_full_mib": 12960}, "insufficient": False})
    rc, rep = _run_window(monkeypatch, tmp_path, adapter,
                          ["--mode=elastic", "--", "python", "-c", "pass"])
    assert rc == 0
    assert rep["mode_used"] == "elastic"
    assert rep["reserve_call"]["result"] == "ok"
    assert rep["restore"]["mode"] == "elastic"
    assert rep["restore"]["cache_gate"] == "ok"


def test_provider_none_forces_off(monkeypatch, tmp_path):
    rc, rep = _run_window(monkeypatch, tmp_path, None,
                          ["--mode=auto", "--", "python", "-c", "pass"])
    assert rc == 0
    assert rep["provider_resolved"] == "none"
    assert rep["mode_used"] == "off"
    assert "provider=none" in rep["mode_note"]


def test_parse_args_provider_default_and_validation():
    opts, task = gpu_window.parse_args(["--", "python", "-c", "pass"])
    assert opts["provider"] == "auto" and task == ["python", "-c", "pass"]
    with pytest.raises(SystemExit):
        gpu_window.parse_args(["--provider=vllm", "--", "python", "-c", "pass"])
    with pytest.raises(SystemExit):
        gpu_window.parse_args(["--perf", "--mode=elastic", "--", "python", "-c", "pass"])