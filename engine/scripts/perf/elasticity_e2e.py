"""Elasticity end-to-end: does the neolab engine and the LLM engine contend for the card?

Question this answers (2026-12-16): the studio host's `llm_window` seam and the engine's
idle/pressure yield were landed separately. This drives BOTH at once and measures whether
they interfere, whether the card is actually contended, and whether the yield really gives
the card back.

Phases (each runs the SAME video job so per-step cost is comparable):
  A  engine alone            -- baseline
  B  engine + LLM generating -- contention window
  C  engine alone again      -- control (drift check)

Every second the sampler records:
  engine  /engine/health  -> vram_free_mib, session.yield (count/last), resident roles
  gpu     nvidia-smi      -> utilization.gpu, memory.used, clocks.sm, power.draw, temperature
  llm     /health         -> loaded, max_context

Outputs: one JSONL of samples plus a summary table on stdout (English ASCII).

Usage:
  python scripts/perf/elasticity_e2e.py --port 8899 --llm-port 8080 --steps 20
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2]
ROOT = ENGINE.parent
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(url, body=None, timeout=30, method=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method or ("POST" if data else "GET"),
                                 headers={"Content-Type": "application/json"})
    with NO_PROXY.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def engine_health(base):
    try:
        return http_json(f"{base}/engine/health", timeout=8)
    except Exception:
        return None


def gpu_sample():
    query = "utilization.gpu,memory.used,clocks.sm,power.draw,temperature.gpu"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        line = out.stdout.strip().splitlines()
        if not line:
            return None
        util, mem, sm, power, temp = [x.strip() for x in line[0].split(",")]
        return {"util": float(util), "mem_mib": float(mem), "sm_mhz": float(sm),
                "power_w": float(power), "temp_c": float(temp)}
    except Exception:
        return None


def llm_health(base):
    try:
        return http_json(f"{base}/health", timeout=8)
    except Exception:
        return None


class LlmLoad:
    """Keeps the LLM engine busy so the card is genuinely contended (not just occupied)."""

    def __init__(self, base, model, api_key, prompt, max_tokens=192):
        self.base, self.model, self.key = base, model, api_key
        self.prompt, self.max_tokens = prompt, max_tokens
        self.stop = threading.Event()
        self.thread = None
        self.tokens = 0
        self.requests = 0
        self.errors = 0
        self.lock = threading.Lock()

    def _run_once(self):
        body = {"model": self.model, "stream": True, "max_tokens": self.max_tokens,
                "messages": [{"role": "user", "content": self.prompt}]}
        req = urllib.request.Request(f"{self.base}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.key}"})
        with NO_PROXY.open(req, timeout=600) as resp:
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
                        with self.lock:
                            self.tokens += 1

    def start(self):
        def loop():
            while not self.stop.is_set():
                try:
                    self._run_once()
                    with self.lock:
                        self.requests += 1
                except Exception:
                    with self.lock:
                        self.errors += 1
                    time.sleep(1.0)
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop_load(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=5)


def run_video_job(base, spec, out_prefix):
    body = {"prompt": spec["prompt"], "family": spec["family"], "quant": spec["quant"],
            "width": spec["width"], "height": spec["height"], "frames": spec["frames"],
            "fps": spec["fps"], "steps": spec["steps"], "seed": spec["seed"],
            "out_prefix": out_prefix, "attn": spec.get("attn", "")}
    job = http_json(f"{base}/engine/video/generate", body, timeout=60)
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
        self.rows = []

    def start(self):
        def loop():
            while not self.stop.is_set():
                row = {"t": round(time.time(), 3), "phase": self.label,
                       "engine": engine_health(self.engine_base),
                       "gpu": gpu_sample(), "llm": llm_health(self.llm_base)}
                self.rows.append(row)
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
    parser = argparse.ArgumentParser(prog="elasticity-e2e")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--llm-port", type=int, default=8080)
    parser.add_argument("--llm-model", default="qwen4-35b-a3b-ud-q4_k_xl")
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=22)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--yield-idle-s", type=float, default=300.0)
    parser.add_argument("--attn", default="")
    parser.add_argument("--out", default=str(ENGINE / "reports" / "perf" / "elasticity_e2e.jsonl"))
    parser.add_argument("--keep", action="store_true", help="leave the engine service running")
    args = parser.parse_args()

    api_key = os.environ.get("STRATA_API_KEY", "")
    engine_base = f"http://127.0.0.1:{args.port}"
    llm_base = f"http://127.0.0.1:{args.llm_port}"
    spec = {"prompt": "a paper boat drifting on a rainy windowsill, slow camera push in",
            "family": "minimax_h3", "quant": "int8", "width": args.width, "height": args.height,
            "frames": args.frames, "fps": 24, "steps": args.steps, "seed": 11, "attn": args.attn}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[e2e] engine port={args.port} llm port={args.llm_port} job={args.width}x{args.height}"
          f"x{args.frames}f/{args.steps}steps attn={args.attn or 'default'}")
    print(f"[e2e] yield knobs: --yield-idle-s {args.yield_idle_s}")

    with out_path.open("w", encoding="utf-8") as sink:
        engine = subprocess.Popen(
            [str(VENV_PY), "-m", "neolab.core", "serve", "--port", str(args.port),
             "--yield-idle-s", str(args.yield_idle_s)],
            cwd=str(ENGINE), stdout=sink, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 180
            while time.time() < deadline:
                health = engine_health(engine_base)
                if health and health.get("ok"):
                    print(f"[e2e] engine ready after {round(time.time() - (deadline - 180), 1)}s "
                          f"yield_watch={json.dumps(health.get('yield_watch'))}")
                    break
                time.sleep(2.0)
            else:
                print("[e2e] engine did not become ready", file=sys.stderr)
                return 2

            load = LlmLoad(llm_base, args.llm_model, api_key,
                           "Describe a rainy windowsill in detail, then write a short poem about it.")
            results = {}
            for label, with_llm in (("A_alone", False), ("B_llm", True), ("C_alone", False)):
                sampler = Sampler(engine_base, llm_base, sink, label)
                sampler.start()
                if with_llm:
                    load.start()
                t0 = time.time()
                snap = run_video_job(engine_base, spec, f"e2e_{label}")
                wall = round(time.time() - t0, 1)
                if with_llm:
                    load.stop_load()
                time.sleep(2.0)
                sampler.stop_sampler()
                metrics = snap.get("metrics") or {}
                results[label] = {
                    "status": snap.get("status"), "wall_s": wall,
                    "mean_step_s": metrics.get("mean_step_seconds"),
                    "tokens": metrics.get("tokens"), "peak_bytes": metrics.get("peak_bytes"),
                    "llm_tokens": load.tokens, "llm_requests": load.requests, "llm_errors": load.errors,
                }
                print(f"[e2e] {label}: status={snap.get('status')} wall={wall}s "
                      f"mean_step={metrics.get('mean_step_seconds')} tokens={metrics.get('tokens')} "
                      f"llm_tokens={load.tokens} llm_errors={load.errors}")

            print("\n[e2e] summary")
            for label, row in results.items():
                print(f"  {label:<10s} {json.dumps(row, ensure_ascii=False)}")

            yield_rows = [r for r in (engine_health(engine_base) or {}).get("session", {}).get("yield", {}).get("ledger", [])]
            print(f"[e2e] engine yield ledger entries: {len(yield_rows)}")
            if not args.keep:
                engine.terminate()
                try:
                    engine.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    engine.kill()
            print(f"[e2e] samples written to {out_path}")
            return 0
        finally:
            if engine.poll() is None:
                engine.terminate()


if __name__ == "__main__":
    raise SystemExit(main())