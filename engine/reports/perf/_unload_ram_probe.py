"""卸载后 host 内存到底还不还、要等多久（M21 取证）。

问题：`/unload` 只把显存还给卡；物理内存是 Strata 进程自己占的。
所以本探针做三件事：
  1. 记录卸载前 RAM 与最大进程 WorkingSet；
  2. POST /unload，计时，然后每 10 s 采一次 RAM（含 top WorkingSet），共 24 次；
  3. 结束时把 LLM 载回去（守"跑完必恢复"的窗口纪律）。
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "harness"))
sys.path.insert(0, str(ROOT / "src"))
import gpu_window as g  # noqa: E402

BASE = "http://127.0.0.1:8080"
key, src = g.find_api_key("", BASE)
print(f"key={src}", flush=True)
print("BEFORE", json.dumps({"ram": g.ram_status_gb(), "top": g.top_ws_procs(5)}), flush=True)
t0 = time.perf_counter()
code, out, _ = g.http_json(BASE, "/unload?wait=30", key, {}, timeout=180)
print(f"UNLOAD status={code} body={out} seconds={round(time.perf_counter() - t0, 2)}", flush=True)
print("TORCH_FREE_MIB", g.free_vram_mib(), flush=True)
for i in range(24):
    snap = {"t_s": round(time.perf_counter() - t0, 1), "ram": g.ram_status_gb(),
            "gpu_used_mib": g.nvidia_smi_used_mib(), "top": g.top_ws_procs(5)[:3]}
    print("SAMPLE", json.dumps(snap, ensure_ascii=False), flush=True)
    time.sleep(10)
t1 = time.perf_counter()
code2, out2, _ = g.http_json(BASE, "/load", key, {}, timeout=1200)
print(f"RESTORE status={code2} body={out2.get('status') or out2} seconds={round(time.perf_counter() - t1, 2)}",
      flush=True)
print("AFTER", json.dumps({"ram": g.ram_status_gb(), "top": g.top_ws_procs(5)[:3]}), flush=True)
