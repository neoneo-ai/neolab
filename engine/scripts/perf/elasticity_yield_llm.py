"""Does the engine's yield actually give the card back to the LLM? (elasticity e2e)

Drives one video job on a resident engine with a SHORT idle yield timeout, then measures
LLM throughput in three windows:

  hold    immediately after the job finished -- engine still resident, LLM should be slow
  after   after the idle yield has fired      -- engine gave the card back, LLM should recover
  free    with no engine session at all       -- upper bound

Sampling every second: engine /engine/health (vram_free_mib, session.yield), nvidia-smi,
LLM /health. Writes one JSONL and prints a summary (English ASCII).

Usage:
  python scripts/perf/elasticity_yield_llm.py --port 8899 --llm-port 8080 --idle-s 10
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2]
ROOT = ENGINE.parent
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(url, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json"})
    with NO_PROXY.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def engine_health(base):
    try:
        return http_json(f"{base}/engine/health", timeout=8)
    except Exception:
        return None


def llm_health(base):
    try:
        return http_json(f"{base}/health", timeout=8)
    except Exception:
        return None


def gpu_sample():
    query = "utilization.gpu,memory.used,clocks.sm,power.draw"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        line = out.stdout.strip().splitlines()
        if not line:
            return None
        util, mem, sm, power = [x.strip() for x in line[0].split(",")]
        return {"util": float(util), "mem_mib": float(mem), "sm_mhz": float(sm), "power_w": float(power)}
    except Exception:
        return None


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def host_sample():
    """宿主内存：这一轮的实测结论是「争的是宿主内存，不是显存」，所以必须同采。"""
    try:
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        gib = 1024 ** 3
        return {"total_gib": round(status.ullTotalPhys / gib, 1),
                "avail_gib": round(status.ullAvailPhys / gib, 1),
                "load_pct": status.dwMemoryLoad}
    except Exception:
        return None


def llm_probe(base, model, key, label, max_tokens=128):
    body = {"model": model, "stream": True, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": "Count from one to sixty, one number per line."}]}
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t0 = time.time()
    tokens = 0
    first = None
    with NO_PROXY.open(req, timeout=300) as resp:
        for raw in resp:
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
                    if first is None:
                        first = round(time.time() - t0, 3)
                    tokens += 1
    dt = time.time() - t0
    return {"label": label, "tokens": tokens, "wall_s": round(dt, 2),
            "ttft_s": first, "tok_s": round(tokens / dt, 2) if dt else None}


def run_video_job(base, spec, out_prefix):
    job = http_json(f"{base}/engine/video/generate", spec, timeout=60)
    job_id = job["id"]
    while True:
        snap = http_json(f"{base}/engine/jobs/{job_id}", timeout=30)
        if snap["status"] in ("succeeded", "failed", "cancelled"):
            return snap
        time.sleep(2.0)


class Sampler:
    def __init__(self, engine_base, llm_base, sink, label):
        self.engine_base, self.llm_base, self.sink, self.label = engine_base, llm_base, sink, label
        self.stop = threading.Event()
        self.thread = None

    def start(self):
        def loop():
            while not self.stop.is_set():
                row = {"t": round(time.time(), 3), "phase": self.label,
                       "engine": engine_health(self.engine_base),
                       "gpu": gpu_sample(), "host": host_sample(), "llm": llm_health(self.llm_base)}
                self.sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                self.sink.flush()
                time.sleep(1.0)
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop_sampler(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=5)


def main():
    parser = argparse.ArgumentParser(prog="elasticity-yield-llm")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--llm-port", type=int, default=8080)
    parser.add_argument("--llm-model", default="qwen4-35b-a3b-ud-q4_k_xl")
    parser.add_argument("--idle-s", type=float, default=10.0)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--frames", type=int, default=22)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--wait-s", type=float, default=25.0)
    parser.add_argument("--out", default=str(ENGINE / "reports" / "perf" / "elasticity_yield_llm.jsonl"))
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()

    key = os.environ.get("STRATA_API_KEY", "")
    engine_base = f"http://127.0.0.1:{args.port}"
    llm_base = f"http://127.0.0.1:{args.llm_port}"
    spec = {"prompt": "a paper boat drifting on a rainy windowsill",
            "family": "minimax_h3", "quant": "int8", "width": args.width, "height": args.height,
            "frames": args.frames, "fps": 24, "steps": args.steps, "seed": 11}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[e2e] engine={engine_base} llm={llm_base} idle_s={args.idle_s} wait_s={args.wait_s}")

    with out_path.open("w", encoding="utf-8") as sink:
        engine = subprocess.Popen(
            [str(VENV_PY), "-m", "neolab.core", "serve", "--port", str(args.port),
             "--yield-idle-s", str(args.idle_s)],
            cwd=str(ENGINE), stdout=sink, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 180
            ready = None
            while time.time() < deadline:
                ready = engine_health(engine_base)
                if ready and ready.get("ok"):
                    break
                time.sleep(2.0)
            if not (ready and ready.get("ok")):
                print("[e2e] engine not ready", file=sys.stderr)
                return 2
            print(f"[e2e] engine ready yield_watch={json.dumps(ready.get('yield_watch'))}")

            results = {}
            # 1) baseline: LLM alone, engine session empty
            results["llm_baseline"] = llm_probe(llm_base, args.llm_model, key, "llm_baseline")
            print(f"[e2e] llm_baseline {json.dumps(results['llm_baseline'])}")

            # 2) run a job so the engine session becomes resident
            snap = run_video_job(engine_base, spec, "e2e_yield_hold")
            metrics = snap.get("metrics") or {}
            print(f"[e2e] job status={snap.get('status')} mean_step={metrics.get('mean_step_seconds')} "
                  f"peak_bytes={metrics.get('peak_bytes')}")
            h = engine_health(engine_base) or {}
            print(f"[e2e] engine after job vram_free_mib={h.get('vram_free_mib')} "
                  f"yield={json.dumps((h.get('session') or {}).get('yield'))}")

            sampler = Sampler(engine_base, llm_base, sink, "hold")
            sampler.start()
            # 3) hold window: engine resident, LLM should be slow
            results["llm_hold"] = llm_probe(llm_base, args.llm_model, key, "llm_hold")
            h = engine_health(engine_base) or {}
            print(f"[e2e] llm_hold {json.dumps(results['llm_hold'])} vram_free_mib={h.get('vram_free_mib')}")

            # 4) wait for the idle yield, then measure again
            time.sleep(args.wait_s)
            h = engine_health(engine_base) or {}
            yield_state = (h.get("session") or {}).get("yield") or {}
            print(f"[e2e] after {args.wait_s}s vram_free_mib={h.get('vram_free_mib')} "
                  f"yield={json.dumps(yield_state)}")
            results["llm_after_yield"] = llm_probe(llm_base, args.llm_model, key, "llm_after_yield")
            print(f"[e2e] llm_after_yield {json.dumps(results['llm_after_yield'])}")

            sampler.stop_sampler()

            print("\n[e2e] summary (tok/s higher is better)")
            for name, row in results.items():
                print(f"  {name:<18s} {json.dumps(row, ensure_ascii=False)}")
            print(f"[e2e] samples written to {out_path}")
            if not args.keep:
                engine.terminate()
                try:
                    engine.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    engine.kill()
            return 0
        finally:
            if engine.poll() is None:
                engine.terminate()


if __name__ == "__main__":
    raise SystemExit(main())