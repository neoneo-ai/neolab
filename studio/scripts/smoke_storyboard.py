# -*- coding: utf-8 -*-
"""Storyboard chain real-process E2E: fake LLM endpoint + real host process.

Self-contained (no running server, no real model, no engine wait, no GPU):
  1. temp data dir (--data-dir for the host) -- zero pollution of user config;
  2. fake OpenAI-compatible LLM endpoint (threaded http.server, ephemeral port):
       - system prompt carries the shots marker -> canned shots JSON (or prose
         when the prose switch is on, for the explicit-reject leg);
       - otherwise (agent loop chat) -> scripted action queue
         (tool studio_storyboard_shots -> tool studio_canvas_save -> finish);
       - GET .../models or .../tags -> a model list (vision probe leg).
  3. spawn the host: node dist/host.js --port P --listen loopback --no-handoff
     --data-dir TMP (engine child boots in the background; the chain under test
     never touches it, taskkill /T reaps both).

Legs (same five as host tests/storyboard_e2e.test.ts, but across a real process
boundary -- HTTP + MCP over the wire, scripted brain over a real SSE stream):
  L1 non-stream route POST /studio/llm/storyboard: JSON -> shots normalized;
     prose -> explicit 400 llm_storyboard_invalid;
  L2 SSE route POST /studio/llm/stream task=storyboard_shots: frame accumulate
     -> identical to the non-stream leg;
  L3 canvas round trip: POST project -> GET readback (shots / shotsRaw /
     connection) + list recognizes it;
  L4 MCP: initialize handshake, tools/list = 54 tools, studio_storyboard_shots
     returns items; write gate open -> canvas_save -> project readback;
  L5 agent run full path: POST /studio/agent/run -> poll terminal -> succeeded;
     canvas has shots; session log sequence; audit rows for both tools.

Usage:
  python studio/scripts/smoke_storyboard.py [--keep] [--host-timeout N]

Exit code = number of failed checks (0 = all pass). Console output is English
ASCII only (repo rule: cp936 mangles CJK through pipes); this source file stays
UTF-8 without BOM (CJK lives in fixtures and request bodies, not in console).
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
HOST_JS = STUDIO / "host" / "dist" / "host.js"

# ---- fixtures (parity with host tests/storyboard_e2e.test.ts) ----
PROMPT = "一只猫走过站台"
SHOTS = [
    {"plot": "站台上，女孩回头。", "size": "中景", "camera": "缓推", "duration_sec": 5},
    {"plot": "她的眼睛特写。", "size": "特写", "camera": "手持", "duration_sec": 4},
]
SHOTS_JSON = json.dumps(SHOTS, ensure_ascii=False)
PROSE = "好的，以下是镜头表：站台上，女孩回头。她的眼睛特写。"
FAKE_MODEL = "fake-storyboard"
# Marker inside STORYBOARD_SHOTS_SYSTEM (host core/llm-tasks.ts): the fake
# endpoint uses it to tell the shots task apart from agent-loop chat.
SHOTS_MARKER = "拆成镜头表"
GOAL = "把「一只猫走过站台」拆成故事板落到新画布"
TERMINAL = {"succeeded", "failed", "cancelled", "budget_exceeded", "interrupted"}

# ---- fake LLM shared state ----
_state = {"mode": "shots", "agent_queue": [], "lock": threading.Lock()}


class FakeLLMHandler(BaseHTTPRequestHandler):
    """OpenAI-compatible fake: chat/completions (stream + non-stream) + models."""

    def log_message(self, *_args):  # silence per-request stderr
        pass

    def _json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.endswith("/models"):
            self._json({"data": [{"id": FAKE_MODEL, "object": "model"}]})
        elif self.path.endswith("/tags"):
            self._json({"models": [{"name": FAKE_MODEL}]})
        else:
            self._json({"data": []})

    def do_POST(self):
        length = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except Exception:
            body = {}
        system = "".join(
            str(m.get("content", ""))
            for m in body.get("messages", [])
            if isinstance(m, dict) and m.get("role") == "system"
        )
        if SHOTS_MARKER in system:
            content = PROSE if _state["mode"] == "prose" else SHOTS_JSON
        else:
            with _state["lock"]:
                content = (_state["agent_queue"].pop(0) if _state["agent_queue"]
                           else json.dumps({"action": "finish", "summary": "done"},
                                           ensure_ascii=False))
        if body.get("stream"):
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            third = max(1, len(content) // 3)
            for piece in (content[:third], content[third:2 * third], content[2 * third:]):
                frame = {"choices": [{"delta": {"content": piece}}]}
                self.wfile.write(("data: " + json.dumps(frame, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self._json({
                "choices": [{"message": {"content": content}}],
                "model": FAKE_MODEL,
                "usage": {"total_tokens": 42},
            })


def start_fake():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLLMHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    return server, f"http://127.0.0.1:{port}/v1"


# ---- HTTP helpers (local proxy env can route 127.0.0.1 through Clash: go direct) ----
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(base, method, path, payload=None, timeout=30):
    """JSON route call; returns (status, parsed body or raw text on non-JSON)."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(base + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with _opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            status = resp.status
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        status = exc.code
    try:
        return status, json.loads(raw)
    except Exception:
        return status, raw


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def node_exe():
    env = os.environ.get("NEO_STUDIO_NODE")
    if env:
        return env
    cand = STUDIO / "runtime" / "node.exe"
    return str(cand) if cand.is_file() else "node"


def sb_nodes():
    return [
        {"id": "n-text", "type": "text", "title": "想法",
         "position": {"x": 0, "y": 0}, "width": 320, "height": 240,
         "metadata": {"content": PROMPT}},
        {"id": "n-sb", "type": "storyboard", "title": "故事板",
         "position": {"x": 400, "y": 0}, "width": 360, "height": 480,
         "metadata": {"shots": SHOTS, "shotsRaw": SHOTS_JSON}},
    ]


def canvas_args(canvas_id, title):
    return {"id": canvas_id, "title": title, "nodes": sb_nodes(),
            "connections": [{"fromNodeId": "n-text", "toNodeId": "n-sb"}]}


# ---- MCP over Streamable HTTP (pure stdlib, same shape as smoke_agent.py) ----
class Mcp:
    def __init__(self, base):
        self.url = base + "/mcp"
        self.session = ""
        self.next_id = 1

    def rpc(self, method, params, notify=False):
        body = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notify:
            body["id"] = self.next_id
            self.next_id += 1
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        if self.session:
            headers["mcp-session-id"] = self.session
        req = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
        try:
            with _opener.open(req, timeout=60) as resp:
                raw = resp.read().decode("utf-8", "replace")
                status = resp.status
                sid = resp.headers.get("mcp-session-id", "")
                ctype = resp.headers.get("content-type", "")
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            status = exc.code
            sid = exc.headers.get("mcp-session-id", "") if exc.headers else ""
            ctype = exc.headers.get("content-type", "") if exc.headers else ""
        if sid:
            self.session = sid
        return status, self._parse(raw, ctype)

    @staticmethod
    def _parse(raw, ctype):
        if "text/event-stream" in ctype:
            for line in raw.splitlines():
                if line.startswith("data:"):
                    return json.loads(line[5:].strip())
            return None
        if not raw.strip():
            return None
        return json.loads(raw)

    def tool_payload(self, name, arguments):
        """tools/call -> (is_error, payload dict from structuredContent or text)."""
        _, resp = self.rpc("tools/call", {"name": name, "arguments": arguments})
        result = (resp or {}).get("result", {})
        payload = result.get("structuredContent")
        if payload is None:
            text = (result.get("content") or [{}])[0].get("text", "{}")
            try:
                payload = json.loads(text)
            except Exception:
                payload = {}
        return bool(result.get("isError")), payload


def accumulate_sse(text):
    """SSE body -> content accumulation (same rule as the web frame applier:
    meta frames skipped, unknown kind treated as content)."""
    acc = ""
    for line in text.split("\n"):
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            continue
        try:
            frame = json.loads(payload)
        except Exception:
            continue
        if frame.get("meta"):
            continue
        if (frame.get("kind") or "content") == "content":
            acc += str(frame.get("text", ""))
    return acc


def wait_until(fn, timeout, interval=1.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        got = fn()
        if got is not None:
            return got
        time.sleep(interval)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keep", action="store_true", help="keep the temp data dir (debug)")
    ap.add_argument("--host-timeout", type=int, default=120, help="host ready timeout (s)")
    ap.add_argument("--run-timeout", type=int, default=90, help="agent run timeout (s)")
    args = ap.parse_args()

    failures = 0
    host_log = []

    def note_ascii(text):
        return str(text).encode("ascii", "backslashreplace").decode("ascii")

    def check(name, ok, note=""):
        nonlocal failures
        if not ok:
            failures += 1
        line = "  [{}] {}".format("ok" if ok else "FAIL", name)
        if note:
            line += "  - " + note_ascii(note)
        print(line, flush=True)

    if not HOST_JS.is_file():
        print("FAIL host not built: {} missing (run npm --prefix host run build first)".format(HOST_JS))
        return 1

    # ---- fixtures on disk: temp data dir + llm_config pointing at the fake ----
    tmp = tempfile.mkdtemp(prefix="sb-smoke-")
    fake, fake_base = start_fake()
    print("[sb-smoke] data dir {}  fake LLM {}".format(tmp, fake_base), flush=True)
    configs = Path(tmp) / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    (configs / "llm_config.json").write_text(json.dumps({
        "provider": "deepseek", "base_url": fake_base,
        "api_key": "sk-smoke-0123456789", "model": FAKE_MODEL,
    }), encoding="utf-8")

    # ---- spawn the host ----
    port = free_port()
    base = "http://127.0.0.1:{}".format(port)
    proc = subprocess.Popen(
        [node_exe(), str(HOST_JS), "--port", str(port), "--listen", "loopback",
         "--no-handoff", "--data-dir", tmp],
        cwd=str(STUDIO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace")

    def drain():
        try:
            for line in proc.stdout:
                host_log.append(line.rstrip("\n"))
        except Exception:
            pass

    threading.Thread(target=drain, daemon=True).start()

    def stop_host():
        if proc.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               capture_output=True)
            else:
                proc.kill()
            try:
                proc.wait(timeout=15)
            except Exception:
                pass

    try:
        # ---- L0: host ready ----
        ready = wait_until(lambda: call(base, "GET", "/studio/info", timeout=5)[0] == 200 or None,
                           args.host_timeout, 1.0)
        check("L0 host ready (/studio/info)", ready is not None and proc.poll() is None)
        if ready is None:
            print("  host did not come up; last log lines:", flush=True)
            for line in host_log[-25:]:
                print("    " + note_ascii(line), flush=True)
            stop_host()
            fake.shutdown()
            if not args.keep:
                shutil.rmtree(tmp, ignore_errors=True)
            return failures + 1

        # ---- L1: non-stream route ----
        print("[L1] POST /studio/llm/storyboard", flush=True)
        st, body = call(base, "POST", "/studio/llm/storyboard", {"prompt": PROMPT})
        check("L1.1 JSON -> shots normalized",
              st == 200 and body.get("success") is True and body.get("shots") == SHOTS
              and body.get("raw") == SHOTS_JSON and body.get("model") == FAKE_MODEL,
              "status={} model={}".format(st, body.get("model") if isinstance(body, dict) else body))
        check("L1.2 usage passes through",
              isinstance(body, dict) and body.get("usage") == {"total_tokens": 42})
        _state["mode"] = "prose"
        st, body = call(base, "POST", "/studio/llm/storyboard", {"prompt": PROMPT})
        _state["mode"] = "shots"
        check("L1.3 prose -> explicit 400 llm_storyboard_invalid",
              st == 400 and isinstance(body, dict) and body.get("code") == "llm_storyboard_invalid",
              "status={} code={}".format(st, body.get("code") if isinstance(body, dict) else body))

        # ---- L2: SSE route (UI-leg feed) ----
        print("[L2] POST /studio/llm/stream task=storyboard_shots", flush=True)
        st, raw = call(base, "POST", "/studio/llm/stream",
                       {"task": "storyboard_shots", "prompt": PROMPT}, timeout=60)
        acc = accumulate_sse(raw if isinstance(raw, str) else "")
        check("L2.1 SSE frames accumulate to identical shots text",
              st == 200 and acc == SHOTS_JSON, "status={} acc_len={}".format(st, len(acc)))
        try:
            parsed = json.loads(acc)
            shape_ok = (isinstance(parsed, list) and len(parsed) == 2
                        and all(set(row) == {"plot", "size", "camera", "duration_sec"} for row in parsed))
        except Exception:
            shape_ok = False
        check("L2.2 accumulated text parses to the shots contract", shape_ok)

        # ---- L3: canvas round trip ----
        print("[L3] canvas project round trip", flush=True)
        st, body = call(base, "POST", "/studio/canvas/project",
                        canvas_args("canvas-smoke-route", "故事板 E2E"))
        check("L3.1 project save 200", st == 200 and isinstance(body, dict)
              and body.get("id") == "canvas-smoke-route", "status={}".format(st))
        st, body = call(base, "GET", "/studio/canvas/project?id=canvas-smoke-route")
        project = body.get("project", {}) if isinstance(body, dict) else {}
        meta = next((n.get("metadata") or {} for n in project.get("nodes", [])
                     if n.get("id") == "n-sb"), {})
        check("L3.2 readback: shots / shotsRaw / connection all on disk",
              st == 200 and meta.get("shots") == SHOTS and meta.get("shotsRaw") == SHOTS_JSON
              and len(project.get("connections", [])) == 1,
              "shots_ok={} conns={}".format(meta.get("shots") == SHOTS, len(project.get("connections", []))))
        st, body = call(base, "GET", "/studio/canvas/list")
        ids = [p.get("id") for p in (body.get("projects", []) if isinstance(body, dict) else [])]
        check("L3.3 list recognizes the canvas", "canvas-smoke-route" in ids)

        # ---- L4: MCP tools + write gate ----
        print("[L4] MCP tools + write gate", flush=True)
        mcp = Mcp(base)
        status, resp = mcp.rpc("initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "smoke-storyboard", "version": "0.0.0"},
        })
        check("L4.1 initialize handshake", status == 200 and mcp.session != "")
        mcp.rpc("notifications/initialized", {}, notify=True)
        _, resp = mcp.rpc("tools/list", {})
        names = sorted(t["name"] for t in (resp or {}).get("result", {}).get("tools", []))
        check("L4.2 tools/list = 54 tools incl. studio_storyboard_shots",
              len(names) == 54 and "studio_storyboard_shots" in names, "count={}".format(len(names)))
        err, payload = mcp.tool_payload("studio_storyboard_shots", {"prompt": PROMPT})
        check("L4.3 studio_storyboard_shots returns items",
              not err and payload.get("shots") == SHOTS and payload.get("model") == FAKE_MODEL,
              "isError={} shots_ok={}".format(err, payload.get("shots") == SHOTS))
        st, body = call(base, "POST", "/studio/settings", {"agent_writes": True})
        check("L4.4 write gate opens (200)", st == 200, "status={}".format(st))
        err, payload = mcp.tool_payload("studio_canvas_save", canvas_args("canvas-smoke-mcp", "MCP 故事板"))
        check("L4.5 canvas_save through the open gate", not err, "isError={}".format(err))
        st, body = call(base, "GET", "/studio/canvas/project?id=canvas-smoke-mcp")
        project = body.get("project", {}) if isinstance(body, dict) else {}
        meta = next((n.get("metadata") or {} for n in project.get("nodes", [])
                     if n.get("id") == "n-sb"), {})
        check("L4.6 MCP-saved canvas reads back with shots",
              st == 200 and meta.get("shots") == SHOTS)

        # ---- L5: agent session full path ----
        print("[L5] agent run full path", flush=True)
        with _state["lock"]:
            _state["agent_queue"] = [
                json.dumps({"action": "tool", "tool": "studio_storyboard_shots",
                            "args": {"prompt": PROMPT}}, ensure_ascii=False),
                json.dumps({"action": "tool", "tool": "studio_canvas_save",
                            "args": canvas_args("canvas-smoke-agent", "agent 故事板")},
                           ensure_ascii=False),
                json.dumps({"action": "finish", "summary": "故事板落画布"}, ensure_ascii=False),
            ]
        st, body = call(base, "POST", "/studio/agent/run", {"goal": GOAL})
        started = (isinstance(body, dict) and st == 201 and body.get("run_id"))
        check("L5.1 run started (201 + ids)", bool(started), "status={}".format(st))
        if not started:
            return failures
        session_id = body["session_id"]
        run_id = body["run_id"]
        # Route envelope: {run: record, steps: [...]}; poll until the run hits a terminal status.
        envelope = wait_until(
            lambda: (lambda r: r if isinstance(r, dict) and isinstance(r.get("run"), dict)
                     and r["run"].get("status") in TERMINAL else None)(
                call(base, "GET", "/studio/agent/runs/" + run_id, timeout=10)[1]),
            args.run_timeout, 0.5)
        record = (envelope or {}).get("run", {})
        check("L5.2 run reached terminal succeeded",
              record.get("status") == "succeeded",
              "status={} summary={}".format(record.get("status"), record.get("summary")))
        check("L5.3 finish summary carried through",
              record.get("summary") == "故事板落画布")
        calls = [s.get("text", "") for s in (envelope or {}).get("steps", [])
                 if isinstance(s, dict) and s.get("kind") == "tool_call"]
        check("L5.3b steps ledger carries both tool calls",
              any(t.startswith("studio_storyboard_shots") for t in calls)
              and any(t.startswith("studio_canvas_save") for t in calls),
              "calls={}".format([t[:60] for t in calls]))
        st, body = call(base, "GET", "/studio/canvas/project?id=canvas-smoke-agent")
        project = body.get("project", {}) if isinstance(body, dict) else {}
        meta = next((n.get("metadata") or {} for n in project.get("nodes", [])
                     if n.get("id") == "n-sb"), {})
        check("L5.4 agent-saved canvas has shots", st == 200 and meta.get("shots") == SHOTS)
        st, body = call(base, "GET", "/studio/agent/sessions/" + session_id)
        kinds = [e.get("kind") for e in (body.get("history", []) if isinstance(body, dict) else [])]
        check("L5.5 session log sequence",
              kinds == ["goal", "action", "tool_result", "action", "tool_result", "action"],
              "kinds={}".format(kinds))
        st, body = call(base, "GET", "/studio/agent/audit?limit=50")
        tools = [e.get("tool") for e in (body.get("entries", []) if isinstance(body, dict) else [])]
        check("L5.6 audit rows for both tools (MCP + loop share one audit)",
              "studio_storyboard_shots" in tools and "studio_canvas_save" in tools,
              "tools={}".format(tools))

        # ---- gate back down (cleanliness, temp dir makes it optional) ----
        st, _ = call(base, "POST", "/studio/settings", {"agent_writes": False})
        check("L5.7 write gate closes back (200)", st == 200, "status={}".format(st))

        print("== smoke exit code: {} (non-zero = failed checks) ==".format(failures), flush=True)
        return failures
    finally:
        stop_host()
        fake.shutdown()
        if args.keep:
            print("[sb-smoke] kept data dir: {}".format(tmp), flush=True)
        else:
            shutil.rmtree(tmp, ignore_errors=True)
        tail = host_log[-15:]
        if tail and failures:
            print("  host log tail:", flush=True)
            for line in tail:
                print("    " + note_ascii(line), flush=True)


if __name__ == "__main__":
    sys.exit(main())