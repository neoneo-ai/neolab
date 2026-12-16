"""Re-test after the idle-default change: does the yield actually free the co-tenant?

Runs the SAME job against two engines and measures LLM throughput, host RAM and VRAM
around it:

  default   --yield-idle-s unset (engine default, now 60 s)
  off       --yield off (session stays resident, nothing yields)

For each: run a video job, then poll LLM tok/s + engine health + host RAM for a window,
and report the recovery time (first poll above a threshold) plus whether a yield fired.

Usage:
  python scripts/perf/elasticity_retest.py --llm-port 8080 --window 90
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


def llm_probe(base, model, key, max_tokens=96):
    body = {"model": model, "stream": True, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": "Count from one to sixty, one number per line."}]}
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


def run_phase(label, base, engine_args, spec, llm_base, model, key, window, sink):
    proc = subprocess.Popen([str(PY), "-m", "neolab.core", "serve", "--port", str(base[-4:]),
                             *engine_args], cwd=str(ENGINE), stdout=sink, stderr=subprocess.STDOUT)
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
            print(f"[{label}] engine not ready", file=sys.stderr)
            return None
        print(f"[{label}] yield_watch={json.dumps(health.get('yield_watch'))}")

        job = gj(f"http://{base}/engine/video/generate", spec, timeout=60)
        job_id = job["id"]
        while True:
            snap = gj(f"http://{base}/engine/jobs/{job_id}", timeout=30)
            if snap["status"] in ("succeeded", "failed", "cancelled"):
                break
            time.sleep(2)
        print(f"[{label}] job {snap['status']}")

        start = time.time()
        recovered = None
        rows = []
        while time.time() - start < window:
            try:
                health = gj(f"http://{base}/engine/health", timeout=8)
            except Exception:
                health = {}
            yield_state = (health.get("session") or {}).get("yield") or {}
            rate = llm_probe(llm_base, model, key)
            row = {"t": round(time.time() - start, 1), "llm_tok_s": rate,
                   "vram_free_mib": health.get("vram_free_mib"),
                   "host_avail_gib": host_avail_gib(),
                   "yield_count": yield_state.get("count"),
                   "yield_reason": (yield_state.get("last") or {}).get("reason")}
            rows.append(row)
            sink.write(json.dumps({"phase": label, **row}, ensure_ascii=False) + "\n")
            sink.flush()
            print(f"[{label}] t+{row['t']:5.1f}s llm={rate} vram_free={row['vram_free_mib']} "
                  f"host={row['host_avail_gib']}G yield={row['yield_count']} "
                  f"reason={row['yield_reason']}")
            if rate is not None and rate > 40 and recovered is None:
                recovered = row["t"]
                break
            time.sleep(2)
        return {"label": label, "recovered_s": recovered, "rows": rows,
                "yield_count": rows[-1]["yield_count"] if rows else None}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    parser = argparse.ArgumentParser(prog="elasticity-retest")
    parser.add_argument("--llm-port", type=int, default=8080)
    parser.add_argument("--llm-model", default="qwen4-35b-a3b-ud-q4_k_xl")
    parser.add_argument("--engine-port", type=int, default=8891)
    parser.add_argument("--window", type=float, default=90.0)
    parser.add_argument("--out", default=str(ENGINE / "reports" / "perf" / "elasticity_retest.jsonl"))
    args = parser.parse_args()

    key = os.environ.get("STRATA_API_KEY", "")
    llm_base = f"http://127.0.0.1:{args.llm_port}"
    spec = {"prompt": "a paper boat drifting on a rainy windowsill",
            "family": "minimax_h3", "quant": "int8", "width": 480, "height": 256,
            "frames": 22, "fps": 24, "steps": 8, "seed": 11}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with out_path.open("w", encoding="utf-8") as sink:
        for label, extra in (("default", []), ("off", ["--yield", "off"])):
            results.append(run_phase(label, f"127.0.0.1:{args.engine_port}", extra,
                                     spec, llm_base, args.llm_model, key, args.window, sink))
            time.sleep(5)

    print("\n[retest] summary")
    for row in results:
        if row is None:
            continue
        print(f"  {row['label']:<8s} recovered_s={row['recovered_s']} "
              f"final_yield_count={row['yield_count']}")
    print(f"[retest] samples at {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())