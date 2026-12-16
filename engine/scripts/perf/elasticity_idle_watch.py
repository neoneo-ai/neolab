"""Does the idle yield actually fire and relieve the co-tenant? (post-change retest)

Runs ONE engine with the shipped defaults (idle limit now 60 s), runs a job, then polls
for a fixed window WITHOUT breaking on recovery, recording per second:

  engine  /engine/health -> vram_free_mib, session.yield (count / last.reason)
  host    GlobalMemoryStatusEx -> available GiB
  llm     chat completion -> tok/s

The point is to see whether the yield fires around the idle limit and whether host RAM
recovers with it -- host RAM is the binding resource in the measurements so far.

Usage:
  python scripts/perf/elasticity_idle_watch.py --window 120
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2]
PY = ENGINE.parent / ".venv" / "Scripts" / "python.exe"
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def host_avail_gib():
    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return round(status.ullAvailPhys / 1024 ** 3, 1)


def gj(url, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json"})
    with NO_PROXY.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def llm_probe(base, model, key, max_tokens=64):
    body = {"model": model, "stream": True, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": "Count from one to thirty."}]}
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {key}"})
    start = time.time()
    tokens = 0
    with NO_PROXY.open(req, timeout=300) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload in ("", "[DONE]"):
                continue
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            for choice in chunk.get("choices") or []:
                if (choice.get("delta") or {}).get("content"):
                    tokens += 1
    dt = time.time() - start
    return round(tokens / dt, 2) if dt else None


def main():
    parser = argparse.ArgumentParser(prog="elasticity-idle-watch")
    parser.add_argument("--port", type=int, default=8893)
    parser.add_argument("--llm-port", type=int, default=8080)
    parser.add_argument("--llm-model", default="qwen4-35b-a3b-ud-q4_k_xl")
    parser.add_argument("--window", type=float, default=120.0)
    parser.add_argument("--out", default=str(ENGINE / "reports" / "perf" / "elasticity_idle_watch.jsonl"))
    args = parser.parse_args()

    key = os.environ.get("STRATA_API_KEY", "")
    base = f"127.0.0.1:{args.port}"
    llm_base = f"http://127.0.0.1:{args.llm_port}"
    spec = {"prompt": "a paper boat drifting on a rainy windowsill",
            "family": "minimax_h3", "quant": "int8", "width": 480, "height": 256,
            "frames": 22, "fps": 24, "steps": 8, "seed": 11}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as sink:
        proc = subprocess.Popen([str(PY), "-m", "neolab.core", "serve", "--port", str(args.port)],
                                cwd=str(ENGINE), stdout=sink, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 180
            health = None
            while time.time() < deadline:
                try:
                    health = gj(f"http://{base}/engine/health", timeout=8)
                    if health.get("ok"):
                        break
                except Exception:
                    pass
                time.sleep(2)
            if not health:
                print("engine not ready", file=sys.stderr)
                return 2
            print(f"engine ready yield_watch={json.dumps(health.get('yield_watch'))}")

            job = gj(f"http://{base}/engine/video/generate", spec, timeout=60)
            job_id = job["id"]
            while True:
                snap = gj(f"http://{base}/engine/jobs/{job_id}", timeout=30)
                if snap["status"] in ("succeeded", "failed", "cancelled"):
                    break
                time.sleep(2)
            print(f"job {snap['status']}")

            start = time.time()
            while time.time() - start < args.window:
                try:
                    health = gj(f"http://{base}/engine/health", timeout=8)
                except Exception:
                    health = {}
                session = health.get("session") or {}
                yield_state = session.get("yield") or {}
                row = {"t": round(time.time() - start, 1),
                       "llm_tok_s": llm_probe(llm_base, args.llm_model, key),
                       "vram_free_mib": health.get("vram_free_mib"),
                       "host_avail_gib": host_avail_gib(),
                       "resident": bool(session.get("models")),
                       "yield_count": yield_state.get("count"),
                       "yield_reason": (yield_state.get("last") or {}).get("reason"),
                       "vram_freed_mib": (yield_state.get("last") or {}).get("vram_freed_mib"),
                       "ram_freed_mib": (yield_state.get("last") or {}).get("ram_freed_mib")}
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                sink.flush()
                print(f"t+{row['t']:6.1f}s llm={row['llm_tok_s']} host={row['host_avail_gib']}G "
                      f"vram_free={row['vram_free_mib']} resident={row['resident']} "
                      f"yield={row['yield_count']} reason={row['yield_reason']} "
                      f"vram_freed={row['vram_freed_mib']} ram_freed={row['ram_freed_mib']}")
                time.sleep(2)
            print(f"samples at {out_path}")
            return 0
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())