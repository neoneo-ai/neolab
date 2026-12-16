"""LLM provider adapters for the GPU window harness (scripts/harness layer, L0).

Provider names (strata / lmstudio / ollama) live here and in gpu_window.py only —
`scripts/` is R8-exempt, so engine core never sees a provider name.

Why this exists (plan 1797339889476): the local agent loop needs the image/video
engine and the resident LLM to share one GPU. `gpu_window.py` opens a VRAM window
(unload the LLM -> run -> restore). This module generalizes the "LLM side" of that
window behind one adapter contract, so the harness coordinates Strata, LM Studio or
Ollama without hardcoding any of them into the window logic.

Adapter contract (every provider implements all of these; results are plain dicts
so they go straight into the window report):

    probe()           -> {"up": bool, "code": int, "state": dict|None, "error": str}
    state()           -> dict            fresh state read ({} when unknown)
    unload()          -> {"ok": bool, "status": str, "code": int, "body": dict}
    load()            -> {"ok": bool, "status": str, "code": int, "body": dict, "note": str}
    reserve(mib)      -> {"ok": bool, "status": str, "code": int, "body": dict, "insufficient": bool}
    reserve_release() -> {"ok": bool, "status": str, "code": int, "body": dict}
    capabilities()    -> {"unload": bool, "load_proactive": bool, "reserve": str,
                         "watch": bool, "note": str}
    watch()           -> {"state": str|None, "vram_free_mib": int|None,
                         "on_card": bool, "busy": bool}

Capability detection is the load-bearing design:
  * `reserve()` on an engine whose VRAM command refuses returns status "unsupported"
    and the caller falls back to full unload with an explicit code
    (`reserve_unsupported_fell_back`) — never a silent degradation.
  * `capabilities()["reserve"]` is detected per provider, not hardcoded. Strata's
    elasticity is an OPT-IN launch parameter, not an engine limit: the engine refuses
    POST /v1/vram with 400 ("VRAM needs an engine started with --vram-elastic") when
    it was started without it -> detection reports "unsupported"; started with
    --vram-elastic the SAME engine answers 200 ok -> detection reports "supported"
    (measured 2026-12-16, engine 0.1.79). Zero code change in either direction
    (tests/test_llm_providers.py pins this property).

Explicit codes (repo rule: no silent degradation):
    provider_unavailable            the named/auto provider does not respond
    provider_ambiguous              auto: several providers respond; name one
    reserve_unsupported_fell_back   elastic asked; the engine's VRAM command
                                    refused (e.g. not started with --vram-elastic)
    reserve_insufficient_fell_back  elastic asked; the engine floor left less
                                    than the requested reserve

Control planes (measured 2026-12-15/16, don't re-probe):
  Strata    REST :8080 (/metrics /unload /load /v1/vram, Bearer key; key discovery
            cli > env STRATA_API_KEY > %LOCALAPPDATA%\\Strata\\launch\\*.json by
            port). `/v1/vram` semantics per Strata docs/VRAM_ELASTIC.md: reserve_mib
            = free VRAM left for other programs; null = back to the launch reserve;
            unloaded model -> 200 "not loaded" (deferred); engine started without
            --vram-elastic -> 400 (opt-in, not a limit). Elastic MEASURED
            2026-12-16 (engine 0.1.79, started with --vram-elastic): shrink to
            reserve 12000 -> 200 ok in 2.08 s (cache 12420 -> 1536 MiB, slots
            6235 -> 772); nvidia-smi used 23211 -> 12524 MiB (-10.7 GiB, stable
            through the window); restore (null) -> 200 ok in 2.57 s. Full
            unload/load round trip measured 32.4 s (6.0 + 26.4), so elastic is
            ~7x faster. Caveat (Strata engine/src/core/expert_cache.cpp:43-49):
            under WDDM cudaMemGetInfo answers for the CALLING process, so a
            cross-process torch read under-reports the release (+1.5 GiB vs the
            NVML whole-card -10.7 GiB); `STRATA_VRAM_FREE=device` opts the engine
            into NVML. For "what did the provider give back", NVML is the
            whole-card truth; the repo gate rule (torch.cuda.mem_get_info) still
            applies to the engine measuring its own allocations.
            Runtime resize is NOT a launch-time cap: the launch
            `--vram-reserve-mib` (engine deducts it before sizing the cache) is a
            separate lever — measured honored at 256K context, floor-bound at 1M.
  LM Studio REST :1234 is inference-only (/v1/models); the control plane is the
            `lms` CLI (load/unload/ps; `lms ps --json` lists loaded models;
            `lms unload --all` is non-interactive). No runtime VRAM resize API.
  Ollama    REST :11434 (/api/tags, /api/ps); unload is `ollama stop <model>`
            (CLI-only, no REST unload); load is automatic on request (keep_alive).
            No runtime VRAM resize.
"""
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

PROVIDERS = ("strata", "lmstudio", "ollama", "auto", "none")
DEFAULT_STRATA = "http://127.0.0.1:8080"
DEFAULT_LMSTUDIO = "http://127.0.0.1:1234"
DEFAULT_OLLAMA = "http://127.0.0.1:11434"
_DEFAULT_BASES = {"strata": DEFAULT_STRATA, "lmstudio": DEFAULT_LMSTUDIO,
                  "ollama": DEFAULT_OLLAMA}
# auto-detection: which path proves a provider is listening, and what counts as a response
_PROBE_PATHS = {"strata": "/metrics", "lmstudio": "/v1/models", "ollama": "/api/tags"}
_PROBE_TIMEOUT_S = 5.0

LAUNCH_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "Strata" / "launch"

CODE_PROVIDER_UNAVAILABLE = "provider_unavailable"
CODE_PROVIDER_AMBIGUOUS = "provider_ambiguous"
CODE_RESERVE_UNSUPPORTED_FELL_BACK = "reserve_unsupported_fell_back"
CODE_RESERVE_INSUFFICIENT_FELL_BACK = "reserve_insufficient_fell_back"


class ProviderError(Exception):
    """Explicit provider-resolution failure; `.code` is one of the CODE_* above."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def http_json(base, path, key, body=None, timeout=30):
    """Local control-port JSON read/write: body=None -> GET, dict -> POST.
    Deliberately sends no Origin header (Strata's _own_page treats no-Origin as
    non-browser and allows it). Returns (status, parsed_body, lowercased_headers);
    status 0 = transport failure (never raised)."""
    req = urllib.request.Request(base + path, method="POST" if body is not None else "GET")
    if body is not None:
        req.data = json.dumps(body).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("Authorization", "Bearer " + key)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            return r.status, (json.loads(raw) if raw.strip() else {}), {}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = {"raw": raw[:300]}
        return e.code, parsed, {k.lower(): v for k, v in e.headers.items()}
    except OSError as e:
        return 0, {"error": {"message": f"{type(e).__name__}: {e}"}}, {}


def find_api_key(cli_key, base):
    """Strata key priority: cli > env STRATA_API_KEY > Strata\\launch\\*.json whose
    port matches, api_key starting with "sk-". Returns (key, source)."""
    if cli_key:
        return cli_key, "cli"
    env = os.environ.get("STRATA_API_KEY")
    if env:
        return env, "env"
    if not LAUNCH_DIR.is_dir():
        return "", "none"
    port = base.rsplit(":", 1)[-1].split("/")[0]
    hits = []
    for p in sorted(LAUNCH_DIR.glob("*.json")):
        try:
            cfg = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(cfg, dict) or str(cfg.get("port", "")) != port:
            continue
        v = cfg.get("api_key")
        if isinstance(v, str) and v.startswith("sk-"):
            hits.append(v)
    return (hits[0], "launch-json") if hits else ("", "none")


def _default_runner(argv, timeout=120):
    """subprocess.run for the CLI-based control planes (lms / ollama)."""
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)


def _responds(name, code, body):
    """A provider counts as listening when: strata answers /metrics (200 or 401 =
    key required, still Strata); lmstudio/ollama answer their probe path with 200.
    A bare transport failure (0) never counts."""
    if code == 0:
        return False
    if name == "strata":
        return code in (200, 401)
    return code == 200


def detect_providers(bases=None):
    """Probe the known ports; return [(name, base), ...] that respond."""
    bases = dict(_DEFAULT_BASES if bases is None else bases)
    found = []
    for name in ("strata", "lmstudio", "ollama"):
        base = bases.get(name)
        if not base:
            continue
        code, body, _ = http_json(base, _PROBE_PATHS[name], "", timeout=_PROBE_TIMEOUT_S)
        if _responds(name, code, body):
            found.append((name, base))
    return found


def resolve_provider(name, bases=None, api_key=""):
    """Build the adapter for `name` ("strata"|"lmstudio"|"ollama"|"auto"|"none").
    "none" -> None (no LLM to coordinate). "auto" probes the known ports and picks
    the one that responds; several responding -> explicit ProviderError(ambiguous);
    none responding -> ProviderError(unavailable). Named provider is built without
    probing (the caller probes); an unusable name -> ProviderError(bad_provider)."""
    if name not in PROVIDERS:
        raise ProviderError("bad_provider", f"--provider accepts only {list(PROVIDERS)}")
    bases = dict(_DEFAULT_BASES if bases is None else bases)
    if name == "none":
        return None
    if name == "auto":
        found = detect_providers(bases)
        if not found:
            raise ProviderError(CODE_PROVIDER_UNAVAILABLE,
                                "no local LLM provider responds on "
                                "strata:8080 / lmstudio:1234 / ollama:11434 "
                                "(use --provider=none when there is no LLM to coordinate)")
        if len(found) > 1:
            raise ProviderError(CODE_PROVIDER_AMBIGUOUS,
                                "several LLM providers respond: "
                                + ", ".join(f"{n} ({b})" for n, b in found)
                                + " — name one with --provider=strata|lmstudio|ollama")
        name = found[0][0]
    base = bases.get(name) or _DEFAULT_BASES.get(name, DEFAULT_STRATA)
    if name == "strata":
        return StrataProvider(base=base, api_key=api_key)
    if name == "lmstudio":
        return LMStudioProvider(base=base)
    if name == "ollama":
        return OllamaProvider(base=base)
    raise ProviderError("bad_provider", f"unknown provider {name}")


class LLMProvider:
    """Adapter contract. Every provider implements probe/state/unload/load/
    reserve/reserve_release/capabilities/watch. Results are plain dicts (report-ready).
    `load_proactive`: True = restore must proactively reload the model; False = the
    provider loads on its own on the next request (then `auto_load_note` explains)."""

    name = ""
    auto_load_note = ""
    load_proactive = False

    def probe(self):
        raise NotImplementedError

    def state(self):
        raise NotImplementedError

    def unload(self, wait_s=30, timeout=120):
        raise NotImplementedError

    def load(self, timeout=600):
        raise NotImplementedError

    def reserve(self, reserve_mib):
        raise NotImplementedError

    def reserve_release(self):
        raise NotImplementedError

    def capabilities(self):
        raise NotImplementedError

    def watch(self):
        raise NotImplementedError


class StrataProvider(LLMProvider):
    """Strata/Basalt control port :8080 (/metrics /unload /load /v1/vram, Bearer key).

    The model auto-loads on session interaction after /unload (measured; matches
    gpu_window's unload-mode restore that records "no proactive load"). Runtime VRAM
    resize (/v1/vram) capability is DETECTED, not assumed: the engine refuses with
    400 when it was started without --vram-elastic (opt-in launch parameter, not a
    limit) -> reserve "unsupported"; started with it the same engine answers 200 ok
    -> reserve "supported" (measured 2026-12-16). Detection needs zero code change.
    """

    name = "strata"
    auto_load_note = "Strata auto-loads on session"
    load_proactive = False
    # live.state values that mean "the LLM is working / coming back" (hold-down绊线)
    _BUSY_STATES = ("reading", "generating", "queued", "loading", "starting")

    def __init__(self, base=DEFAULT_STRATA, api_key=""):
        self.base = base.rstrip("/")
        self._api_key = api_key
        self._key_source = ""
        self._caps = None

    @property
    def key_source(self):
        if not self._key_source:
            self._api_key, self._key_source = find_api_key(self._api_key, self.base)
        return self._key_source

    def _key(self):
        self.key_source
        return self._api_key

    def probe(self):
        code, body, _ = http_json(self.base, "/metrics", self._key(), timeout=30)
        if code == 200:
            eng = body.get("engine") or {}
            live = body.get("live") or {}
            return {"up": True, "code": code, "auth_failed": False, "error": "",
                    "state": {"state": live.get("state"),
                              "vram_free_mib": eng.get("vram_free_mib"),
                              "expert_cache_mib": eng.get("expert_cache_mib"),
                              "vram_elastic": eng.get("vram_elastic")}}
        if code == 401:
            return {"up": True, "code": code, "auth_failed": True, "error": "auth", "state": None}
        return {"up": code != 0, "code": code, "auth_failed": False,
                "error": str(body.get("error", body)) if body else "", "state": None}

    def state(self):
        p = self.probe()
        return p["state"] or {}

    def unload(self, wait_s=30, timeout=120):
        code, body, _ = http_json(self.base, f"/unload?wait={wait_s}", self._key(),
                                  {}, timeout=timeout)
        status = body.get("status") or ""
        ok = code == 200 and status in ("unloaded", "not loaded", "unsupported")
        return {"ok": ok, "status": status or ("busy" if code == 409 else ""),
                "code": code, "body": body}

    def load(self, timeout=330):
        code, body, _ = http_json(self.base, "/load", self._key(), {}, timeout=timeout)
        return {"ok": code == 200, "status": body.get("status") or "",
                "code": code, "body": body, "note": ""}

    def reserve(self, reserve_mib, timeout=330):
        code, body, _ = http_json(self.base, "/v1/vram", self._key(),
                                  {"reserve_mib": int(reserve_mib), "device": None},
                                  timeout=timeout)
        status = body.get("status") or ""
        free = body.get("vram_free_mib")
        if code == 200 and status == "ok":
            insufficient = free is not None and free < int(reserve_mib)
            return {"ok": not insufficient,
                    "status": "insufficient" if insufficient else "ok",
                    "code": code, "body": body, "insufficient": insufficient}
        if code == 200 and status == "not loaded":
            # deferred: the reserve is recorded and applied when the model loads
            return {"ok": True, "status": "deferred", "code": code, "body": body,
                    "insufficient": False}
        if code == 400:
            # engine's VRAM command refused (e.g. not started with --vram-elastic) or
            # bad request — explicit unsupported, never silent
            return {"ok": False, "status": "unsupported", "code": code, "body": body,
                    "insufficient": False}
        if code == 409 or status == "model_busy":
            return {"ok": False, "status": "busy", "code": code, "body": body,
                    "insufficient": False}
        return {"ok": False, "status": "error", "code": code, "body": body,
                "insufficient": False}

    def reserve_release(self, timeout=330):
        code, body, _ = http_json(self.base, "/v1/vram", self._key(),
                                  {"reserve_mib": None}, timeout=timeout)
        status = body.get("status") or ""
        if code == 200 and status in ("ok", "not loaded"):
            return {"ok": True, "status": status, "code": code, "body": body}
        if code == 400:
            return {"ok": False, "status": "unsupported", "code": code, "body": body}
        if code == 409 or status == "model_busy":
            return {"ok": False, "status": "busy", "code": code, "body": body}
        return {"ok": False, "status": "error", "code": code, "body": body}

    def capabilities(self, timeout=330):
        if self._caps is None:
            code, body, _ = http_json(self.base, "/v1/vram", self._key(),
                                      {"reserve_mib": None}, timeout=timeout)
            status = body.get("status") or ""
            if code == 200 and status == "ok":
                reserve, note = "supported", "engine accepts runtime VRAM resize"
            elif code == 200 and status == "not loaded":
                reserve = "unknown"
                note = "model not loaded: reserve deferred, resize not verifiable now"
            elif code == 400:
                reserve = "unsupported"
                note = "engine's VRAM command refused: " + str(body.get("error", body))[:200]
            else:
                reserve = "unknown"
                note = f"reserve probe failed: {code} {body}"
            self._caps = {"unload": True, "load_proactive": False, "reserve": reserve,
                          "watch": True, "note": note,
                          "reserve_probe": {"status": code, "body": body}}
        return self._caps

    def watch(self):
        code, body, _ = http_json(self.base, "/metrics", self._key(), timeout=15)
        eng = body.get("engine") or {}
        live = body.get("live") or {}
        state = live.get("state")
        return {"state": state, "vram_free_mib": eng.get("vram_free_mib"),
                "on_card": False, "busy": state in self._BUSY_STATES}


def _find_cli(name, fallback_rel):
    """CLI discovery: PATH first, then a per-user fallback under USERPROFILE/LOCALAPPDATA."""
    found = shutil.which(name)
    if found:
        return found
    root = os.environ.get("USERPROFILE") or os.environ.get("LOCALAPPDATA") or ""
    cand = Path(root) / fallback_rel
    return str(cand) if cand.exists() else None


class LMStudioProvider(LLMProvider):
    """LM Studio: REST :1234 is inference-only; the control plane is the `lms` CLI
    (load/unload/ps). `lms ps --json` lists loaded models; `lms unload --all` is
    non-interactive. No runtime VRAM resize API -> reserve unsupported. Restore is
    proactive (`load_proactive=True`): reload the models recorded as loaded at probe.
    """

    name = "lmstudio"
    auto_load_note = ""
    load_proactive = True

    def __init__(self, base=DEFAULT_LMSTUDIO, runner=None):
        self.base = base.rstrip("/")
        self._runner = runner or _default_runner
        self._loaded = []          # models recorded as loaded at probe (restore replay)
        self._caps = None

    def _lms(self):
        return _find_cli("lms", ".lmstudio/bin/lms.exe")

    def _ps(self):
        """Loaded models via `lms ps --json`. Returns (names, error)."""
        lms = self._lms()
        if not lms:
            return [], "lms CLI not found"
        try:
            out = self._runner([lms, "ps", "--json"], timeout=30)
        except (OSError, subprocess.SubprocessError) as e:
            return [], f"{type(e).__name__}: {e}"
        if out.returncode != 0:
            return [], (out.stderr or "").strip()[:200] or f"rc={out.returncode}"
        try:
            data = json.loads(out.stdout or "[]")
        except ValueError:
            return [], "unparsable lms ps output"
        models = []
        for m in data if isinstance(data, list) else []:
            if isinstance(m, dict):
                ident = m.get("identifier") or m.get("id") or m.get("name") or m.get("model")
                if ident:
                    models.append(str(ident))
            elif isinstance(m, str) and m:
                models.append(m)
        return models, ""

    def probe(self):
        code, body, _ = http_json(self.base, "/v1/models", "", timeout=15)
        models, err = self._ps()
        self._loaded = models
        if code == 200:
            return {"up": True, "code": 200, "auth_failed": False, "error": "",
                    "state": {"server_up": True, "lms_available": err == "",
                              "loaded": models}}
        if err == "":
            # Inference server not listening (:1234 down) but the app is running and the
            # lms CLI works: a named --provider=lmstudio can still coordinate via lms.
            # Auto-detection only probes :1234 (detect_providers), so an app-only
            # LM Studio is never auto-selected — avoids Strata+LM Studio ambiguity.
            return {"up": True, "code": 200, "auth_failed": False, "error": "",
                    "state": {"server_up": False, "lms_available": True,
                              "loaded": models}}
        return {"up": False, "code": code, "auth_failed": False,
                "error": err or f"/v1/models -> {code}",
                "state": {"server_up": False, "lms_available": False,
                          "loaded": models}}

    def state(self):
        models, err = self._ps()
        return {"loaded": models, "ps_error": err}

    def unload(self, wait_s=30, timeout=120):
        lms = self._lms()
        if not lms:
            return {"ok": False, "status": "cli_missing", "code": 0, "body": {}}
        models = list(self._loaded)
        if models:
            failures = []
            for m in models:
                try:
                    out = self._runner([lms, "unload", m], timeout=timeout)
                except (OSError, subprocess.SubprocessError) as e:
                    failures.append({"model": m, "rc": 1, "error": f"{type(e).__name__}: {e}"})
                    continue
                if out.returncode != 0:
                    failures.append({"model": m, "rc": out.returncode,
                                     "stderr": (out.stderr or "").strip()[:200]})
            if not failures:
                return {"ok": True, "status": "unloaded", "code": 0,
                        "body": {"models": models}}
            return {"ok": False, "status": "partial", "code": 1,
                    "body": {"models": models, "failures": failures}}
        # nothing recorded: bulk unload (non-interactive)
        try:
            out = self._runner([lms, "unload", "--all"], timeout=timeout)
        except (OSError, subprocess.SubprocessError) as e:
            return {"ok": False, "status": "error", "code": 0,
                    "body": {"error": f"{type(e).__name__}: {e}"}}
        return {"ok": out.returncode == 0,
                "status": "unloaded" if out.returncode == 0 else "error",
                "code": out.returncode,
                "body": {"stderr": (out.stderr or "").strip()[:200]}}

    def load(self, timeout=600):
        lms = self._lms()
        if not lms:
            return {"ok": False, "status": "cli_missing", "code": 0, "body": {}, "note": ""}
        models = list(self._loaded)
        if not models:
            return {"ok": True, "status": "nothing_recorded", "code": 0, "body": {},
                    "note": "no models were recorded as loaded before the window"}
        failures = []
        for m in models:
            try:
                out = self._runner([lms, "load", m], timeout=timeout)
            except (OSError, subprocess.SubprocessError) as e:
                failures.append({"model": m, "rc": 1, "error": f"{type(e).__name__}: {e}"})
                continue
            if out.returncode != 0:
                failures.append({"model": m, "rc": out.returncode,
                                 "stderr": (out.stderr or "").strip()[:200]})
        if not failures:
            return {"ok": True, "status": "loaded", "code": 0,
                    "body": {"models": models}, "note": ""}
        return {"ok": False, "status": "partial", "code": 1,
                "body": {"models": models, "failures": failures}, "note": ""}

    def reserve(self, reserve_mib):
        return {"ok": False, "status": "unsupported", "code": 0, "body": {},
                "insufficient": False}

    def reserve_release(self):
        return {"ok": False, "status": "unsupported", "code": 0, "body": {}}

    def capabilities(self):
        if self._caps is None:
            lms = self._lms()
            self._caps = {
                "unload": bool(lms), "load_proactive": bool(lms),
                "reserve": "unsupported", "watch": bool(lms),
                "note": ("control plane = lms CLI (load/unload/ps); REST :1234 is "
                         "inference-only; no runtime VRAM resize API" if lms else
                         "lms CLI not found (PATH or %USERPROFILE%\\.lmstudio\\bin)"),
            }
        return self._caps

    def watch(self):
        models, _ = self._ps()
        return {"state": "loaded" if models else "idle", "vram_free_mib": None,
                "on_card": bool(models), "busy": False}


class OllamaProvider(LLMProvider):
    """Ollama: REST :11434 (/api/tags, /api/ps); unload is `ollama stop <model>`
    (CLI-only, no REST unload endpoint); load is automatic on request (keep_alive)
    -> load_proactive=False. No runtime VRAM resize -> reserve unsupported."""

    name = "ollama"
    auto_load_note = "Ollama auto-loads on request"
    load_proactive = False

    def __init__(self, base=DEFAULT_OLLAMA, runner=None):
        self.base = base.rstrip("/")
        self._runner = runner or _default_runner
        self._caps = None

    def _ollama_cli(self):
        return _find_cli("ollama", "Programs/Ollama/ollama.exe")

    def probe(self):
        code, body, _ = http_json(self.base, "/api/tags", "", timeout=15)
        return {"up": code == 200, "code": code,
                "state": {"server_up": code == 200}, "error": ""}

    def _loaded(self):
        code, body, _ = http_json(self.base, "/api/ps", "", timeout=15)
        if code != 200:
            return [], code
        names = [m.get("name") for m in (body.get("models") or [])
                 if isinstance(m, dict) and m.get("name")]
        return names, code

    def state(self):
        names, code = self._loaded()
        return {"loaded": names, "code": code}

    def unload(self, wait_s=30, timeout=120):
        cli = self._ollama_cli()
        if not cli:
            return {"ok": False, "status": "cli_missing", "code": 0, "body": {}}
        names, _ = self._loaded()
        if not names:
            return {"ok": True, "status": "not loaded", "code": 0, "body": {}}
        failures = []
        for n in names:
            try:
                out = self._runner([cli, "stop", n], timeout=timeout)
            except (OSError, subprocess.SubprocessError) as e:
                failures.append({"model": n, "rc": 1, "error": f"{type(e).__name__}: {e}"})
                continue
            if out.returncode != 0:
                failures.append({"model": n, "rc": out.returncode,
                                 "stderr": (out.stderr or "").strip()[:200]})
        if not failures:
            return {"ok": True, "status": "unloaded", "code": 0, "body": {"models": names}}
        return {"ok": False, "status": "partial", "code": 1,
                "body": {"models": names, "failures": failures}}

    def load(self, timeout=60):
        return {"ok": True, "status": "auto_on_request", "code": 0, "body": {},
                "note": "Ollama loads on request (keep_alive); no proactive load"}

    def reserve(self, reserve_mib):
        return {"ok": False, "status": "unsupported", "code": 0, "body": {},
                "insufficient": False}

    def reserve_release(self):
        return {"ok": False, "status": "unsupported", "code": 0, "body": {}}

    def capabilities(self):
        if self._caps is None:
            cli = self._ollama_cli()
            self._caps = {
                "unload": bool(cli), "load_proactive": False,
                "reserve": "unsupported", "watch": True,
                "note": ("control plane = REST :11434 (probe/ps) + `ollama stop` CLI "
                         "(unload); no runtime VRAM resize" if cli else
                         "ollama CLI not found (PATH or %LOCALAPPDATA%\\Programs\\Ollama)"),
            }
        return self._caps

    def watch(self):
        names, _ = self._loaded()
        return {"state": "loaded" if names else "idle", "vram_free_mib": None,
                "on_card": bool(names), "busy": False}