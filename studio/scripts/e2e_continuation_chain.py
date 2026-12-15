"""continuation 链端对端测试（页面同一条 HTTP 契约 → host 透传 → 引擎队列 → 潜变量钉扎）。

用法（必须在 GPU 窗口里跑；窗口会先卸 Strata 再跑、跑完恢复）：
  python engine/scripts/harness/gpu_window.py --dirty-above-mib=24400 -- python studio/scripts/e2e_continuation_chain.py --steps=8

请求走页面用的同一条契约（`engine.ts` submitVideo → `POST /engine/video/generate`、
收口 → `GET /engine/jobs/<id>`；回环直连不带 token），覆盖页面上几枚钮真正依赖的链路：
  · host 通用透传不吃 `continue_from`（吃了第二段就退化成常规作业，判据会红）；
  · 队列路径的作业快照带全量 metrics —— 结果卡 / 画布节点反查 `continuation_record.id`
    的唯一来源（`engine.job(id)` 就是这一发调用）；
  · 两段链：seg0 写记录 → seg1 带 `continue_from=<记录 id>` 钉扎（链时钟 segment 2 / origin 17）；
  · 成片帧数：seg0 = frames 全段、seg1 = frames − 22 纯新帧（trim 生效）。

判据（逐条硬校验，任何一条不过就红）：
  1 host 起稳（/studio/info 200）且引擎起稳（/engine/health 200）；
  2 seg0 成功且 metrics.continuation_record.id 落账；
  3 seg1 成功：decode_meta.continuation.source=record、chain={segment 2, frames-22, round(…)}、
    本段记录 id ≠ 上段；
  4 成片帧数 39 / 17（读 mp4 真解码数帧）；
  5 页面收口契约复核：再发一发 GET /engine/jobs/<seg1 id>，continuation_record.id 仍取得到。
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
HOST_JS = STUDIO / "host" / "dist" / "host.js"


def node_exe() -> str:
    env = os.environ.get("NEO_STUDIO_NODE")
    if env:
        return env
    cand = STUDIO / "runtime" / "node.exe"
    return str(cand) if cand.is_file() else "node"


def call(base, method, path, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(base + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return res.status, json.loads(res.read().decode())
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            return exc.code, json.loads(raw.decode())
        except Exception:
            return exc.code, raw.decode(errors="replace")
    except Exception as exc:
        return 0, str(exc)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_until(fn, timeout, interval=3.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        got = fn()
        if got is not None:
            return got
        time.sleep(interval)
    return None


def wait_job(base, job_id, timeout):
    def poll():
        st, snap = call(base, "GET", f"/engine/jobs/{job_id}", timeout=20)
        if st == 200 and isinstance(snap, dict) and snap.get("status") in ("succeeded", "failed", "cancelled"):
            return snap
        return None
    return wait_until(poll, timeout)


def mp4_frames(path) -> int:
    import av
    with av.open(str(path)) as container:
        return sum(1 for _ in container.decode(video=0))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--frames", type=int, default=39)
    ap.add_argument("--size", default="480x256")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--engine-timeout", type=int, default=420)
    ap.add_argument("--job-timeout", type=int, default=900)
    args = ap.parse_args()
    w, h = (int(x) for x in args.size.split("x"))
    if not HOST_JS.is_file():
        print(f"FAIL host not built: {HOST_JS} missing (run npm --prefix host run build first)")
        return 1
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    print(f"[e2e] starting host: node {HOST_JS.name} --port {port} --listen loopback", flush=True)
    proc = subprocess.Popen(
        [node_exe(), str(HOST_JS), "--port", str(port), "--listen", "loopback"],
        cwd=str(STUDIO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ok, fail = [], []

    def note_ascii(text) -> str:
        """日志纪律（AGENTS.md）：控制台输出 ASCII-only —— 引擎错误消息里的中文转义成
        \\uXXXX（原文在作业快照 JSON 里查），分隔符也不用非 ASCII。"""
        return str(text).encode("ascii", "backslashreplace").decode("ascii")

    def check(name, cond, note=""):
        (ok if cond else fail).append(name)
        note = note_ascii(note)
        print(f"  [{'ok' if cond else 'FAIL'}] {name}{(' - ' + note) if note else ''}", flush=True)

    try:
        host_up = wait_until(lambda: call(base, "GET", "/studio/info", timeout=5)[0] == 200 or None, 120, 2.0)
        check("host ready (/studio/info)", host_up is not None)
        if not host_up:
            return 1
        eng_up = wait_until(
            lambda: call(base, "GET", "/engine/health", timeout=10)[0] == 200 or None,
            args.engine_timeout, 3.0)
        check("engine ready (/engine/health)", eng_up is not None)
        if not eng_up:
            return 1

        payload = {
            "prompt": "a lone kayaker paddling across calm water at sunset, gentle ripples",
            "family": "minimax_h3", "width": w, "height": h, "frames": args.frames,
            "fps": 24, "steps": args.steps, "seed": args.seed, "quant": "int8",
            "audio": True,
        }
        # ---- seg0：常规作业（写记录）----
        # page 走查询串（网页同款口径）：from_dict 严格拒 body 里的未知字段
        # 队列路径受理 = 202（网页 call 同口径：200/201/202 都算提交成功，终态看轮询）
        st, snap0 = call(base, "POST", "/engine/video/generate?page=video",
                         {**payload, "out_prefix": "e2e_seg0"})
        check("seg0 submit", st in (200, 201, 202) and isinstance(snap0, dict) and bool(snap0.get("id")),
              f"status={st} {snap0 if not isinstance(snap0, dict) or snap0.get('code') else ''}")
        if not (isinstance(snap0, dict) and snap0.get("id")):
            return 1
        job0 = wait_job(base, snap0["id"], args.job_timeout)
        check("seg0 job succeeded", job0 is not None and job0.get("status") == "succeeded",
              str((job0 or {}).get("code")) + " " + str((job0 or {}).get("error")))
        if not (job0 and job0.get("status") == "succeeded"):
            return 1
        m0 = job0.get("metrics") or {}
        id0 = str(((m0.get("continuation_record") or {}).get("id")) or "")
        check("seg0 continuation record landed", bool(id0), id0[:16])
        if not id0:
            return 1
        art0 = (job0.get("artifacts") or [None])[0]
        f0 = mp4_frames(art0) if art0 and Path(art0).is_file() else -1
        check("seg0 mp4 frame count", f0 == args.frames, f"{f0} == {args.frames}")

        # ---- seg1：页面钮同款（continue_from = 记录 id）----
        st, snap1 = call(base, "POST", "/engine/video/generate?page=video",
                         {**payload, "out_prefix": "e2e_seg1", "continue_from": id0})
        check("seg1 submit", st in (200, 201, 202) and isinstance(snap1, dict) and bool(snap1.get("id")),
              f"status={st} {snap1 if not isinstance(snap1, dict) or snap1.get('code') else ''}")
        if not (isinstance(snap1, dict) and snap1.get("id")):
            return 1
        job1 = wait_job(base, snap1["id"], args.job_timeout)
        check("seg1 job succeeded", job1 is not None and job1.get("status") == "succeeded",
              str((job1 or {}).get("code")) + " " + str((job1 or {}).get("error")))
        if not (job1 and job1.get("status") == "succeeded"):
            return 1
        m1 = job1.get("metrics") or {}
        dec = (m1.get("decode_meta") or {}).get("continuation") or {}
        check("seg1 record path (source=record)", dec.get("source") == "record", str(dec.get("source")))
        want_chain = {"segment": 2, "frame_origin": args.frames - 22,
                      "audio_origin": int(round((args.frames - 22) * 40 / 24))}
        check("seg1 chain clock relay", dec.get("chain") == want_chain, json.dumps(dec.get("chain")))
        id1 = str(((m1.get("continuation_record") or {}).get("id")) or "")
        check("seg1 own record landed and != seg0", bool(id1) and id1 != id0, id1[:16])
        art1 = (job1.get("artifacts") or [None])[0]
        f1 = mp4_frames(art1) if art1 and Path(art1).is_file() else -1
        check("seg1 mp4 frame count (pure new frames)", f1 == args.frames - 22, f"{f1} == {args.frames - 22}")
        # 链全片：续接作业写侧按链序单趟重编码拼 <stem>.chain.mp4（39 + 17 = 56 帧）
        chain_mp4 = Path(art1).with_suffix(".chain.mp4") if art1 else None
        check("seg1 chain full video written", bool(chain_mp4 and chain_mp4.is_file()), str(chain_mp4))
        if chain_mp4 and chain_mp4.is_file():
            fc = mp4_frames(chain_mp4)
            check("seg1 chain full video frame count", fc == args.frames + (args.frames - 22),
                  f"{fc} == {args.frames + (args.frames - 22)}")
        rec1 = m1.get("continuation_record") or {}
        check("seg1 metrics carry chain_full", bool((rec1.get("chain_full") or {}).get("mp4")),
              str(rec1.get("chain_full")))
        check("seg1 artifacts include chain full",
              any(str(a).endswith(".chain.mp4") for a in (job1.get("artifacts") or [])),
              str(job1.get("artifacts")))
        # 记录查询路由（Web 恢复卡预解析「续接此段」凭它）：seg1 名 → 本段记录 id；
        # 链全片名 → null（它不是内容寻址段产物）
        seg1_name = Path(art1).name if art1 else ""
        chain_name = seg1_name.replace(".mp4", ".chain.mp4") if seg1_name else ""
        r1 = call(base, "GET", f"/engine/continuation/record?name={seg1_name}")
        check("record route: seg1 name -> own record id",
              r1[0] == 200 and isinstance(r1[1], dict) and r1[1].get("record_id") == id1,
              str(r1[1])[:120])
        r2 = call(base, "GET", f"/engine/continuation/record?name={chain_name}")
        check("record route: chain name -> null",
              r2[0] == 200 and isinstance(r2[1], dict) and r2[1].get("record_id") is None,
              str(r2[1])[:120])
        r3 = call(base, "GET", "/engine/continuation/record?name=../etc.mp4")
        check("record route: traversal rejected", r3[0] == 400, f"status={r3[0]}")

        # ---- 页面收口契约复核（画布 / 结果卡钮的反查链）----
        again = call(base, "GET", f"/engine/jobs/{snap1['id']}", timeout=20)
        check("final snapshot re-query returns continuation record id",
              again[0] == 200 and isinstance(again[1], dict)
              and str(((again[1].get("metrics") or {}).get("continuation_record") or {}).get("id")) == id1)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        print("[e2e] host stopped (engine child exits with the Job Object)", flush=True)

    print(f"\n[E2E] {'PASS' if not fail else 'FAIL'} ok={len(ok)} fail={fail}")
    return 0 if not fail else 1


if __name__ == "__main__":
    sys.exit(main())