"""M10 UI 路端到端：走 Neo-Studio 服务（127.0.0.1:8765）的引擎契约口发一发 MOSS + LoRA。

口径 = UI 用的同一套路由（GET /engine/manifest 定能力、POST /engine/image/generate 发作业、
GET /engine/jobs/{id} 轮询）。8765 的 POST 要鉴权就退回自起一台引擎（8766，同源代码），
两条路的载荷逐字同 —— 这一发只验「UI 数据面能不能真出图」，性能数字不作判据。
"""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PAYLOAD = {
    "prompt": "a portrait of an elderly woman with silver hair, warm window light, shot on 85mm",
    "negative": "low quality, blurry",
    "family": "moss",
    "width": 1024, "height": 1024,
    "seed": 0, "steps": 25, "cfg": 2.5,
    "attn": "flex", "quant": "int8",
    "models": {},                      # 空 = 吃家族默认件（dit/TE/VAE 全默认）
    "lora": [{"path": r"F:\models\loras\MOSS\Moss-RealismEnhancer-V1.safetensors", "strength": 1.0}],
    "out_prefix": "m10_ui",
}
LAB = str(Path(__file__).resolve().parents[2])


def call(base, path, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, method="POST" if body is not None else "GET")
    req.add_header("content-type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw)
        except json.JSONDecodeError:
            return e.code, {"raw": raw[:400]}
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return 0, {"error": f"{type(e).__name__}: {e}"}


def spawn_fallback():
    base = "http://127.0.0.1:8766"
    import os
    env = dict(os.environ, PYTHONPATH=LAB + r"\src")
    proc = subprocess.Popen(
        [sys.executable, "-m", "neolab.engine.server", "--host=127.0.0.1", "--port=8766",
         "--device=cuda", "--out=reports/engine"],
        cwd=LAB, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(90):
        code, _ = call(base, "/engine/health", timeout=10)
        if code == 200:
            print(f"[ui] fallback engine up at {base} pid={proc.pid}", flush=True)
            return base, proc
        time.sleep(2)
    proc.terminate()
    raise SystemExit("[ui] fallback engine 起不来（8766）")


def main():
    base = "http://127.0.0.1:8765"
    proc = None
    code, man = call(base, "/engine/manifest", timeout=60)
    print(f"[ui] GET /engine/manifest -> {code}", flush=True)
    if code != 200:
        raise SystemExit(f"[ui] manifest 拿不到：{code} {man}")
    caps = (man.get("capabilities") or {}).get("moss") or {}
    print(f"[ui] capabilities.moss = lora={caps.get('lora')} t2i={caps.get('t2i')} "
          f"img2img={caps.get('img2img')} negative_cfg={caps.get('negative_cfg')}", flush=True)
    if not caps.get("lora"):
        raise SystemExit("[ui] capabilities.moss.lora 不为 True —— UI 不会出 LoRA 卡")

    code, job = call(base, "/engine/image/generate", PAYLOAD, timeout=120)
    print(f"[ui] POST /engine/image/generate -> {code} "
          f"{json.dumps(job, ensure_ascii=False)[:300]}", flush=True)
    if code == 401:
        base, proc = spawn_fallback()
        code, job = call(base, "/engine/image/generate", PAYLOAD, timeout=120)
        print(f"[ui] retry on {base} -> {code} {json.dumps(job, ensure_ascii=False)[:300]}", flush=True)
    if code not in (200, 202):
        raise SystemExit(f"[ui] 发作业失败 {code} {job}")

    jid = job.get("id") or job.get("job_id")
    t0, snap = time.time(), job
    while time.time() - t0 < 1500:
        code, snap = call(base, f"/engine/jobs/{jid}", timeout=30)
        status = (snap or {}).get("status")
        if status in ("done", "failed", "cancelled", "error"):
            break
        time.sleep(4)
    secs = round(time.time() - t0, 1)
    print(f"[ui] job {jid} status={status} after {secs}s", flush=True)
    met = (snap or {}).get("metrics") or {}
    lora = met.get("lora") or {}
    out = {
        "base": base, "job_id": jid, "status": status, "wall_seconds": secs,
        "png": met.get("png"), "png_bytes": met.get("png_bytes"),
        "mean_step_seconds": met.get("mean_step_seconds"),
        "first_step_bitwise": met.get("first_step_bitwise"),
        "peak_bytes": met.get("peak_bytes"),
        "lora_stats": {k: lora.get(k) for k in ("targets", "baked", "bypass", "forms", "unmapped")},
        "error": (snap or {}).get("error"),
    }
    print("[ui] RESULT " + json.dumps(out, ensure_ascii=False), flush=True)
    with open(LAB + r"\reports\M10_lora_ui.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    if proc is not None:
        proc.terminate()
    return 0 if status == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
