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
  6 相干性件（ref2va 权重）：seg0 记录带首帧 PNG + 人声 WAV；seg1（continuation + hide_tail）
    成功、输出 frames−22 帧、记录接力同 b64、hide_tail 账 {generated frames+17, kept frames}。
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

# 记录 store 直读（相干性件校验：记录里的 first_frame_png / voice_wav_b64 / hide_tail 账）
ENGINE_SRC = Path(__file__).resolve().parents[2] / "engine" / "src"
if str(ENGINE_SRC) not in sys.path:
    sys.path.insert(0, str(ENGINE_SRC))
STUDIO_DATA = Path(__file__).resolve().parents[1] / "data"
# 引擎子进程的记录根由 host 按 NEO_ENGINE_CACHE 同级目录注入（<数据根>/cache/continuations）；
# e2e 进程必须同口径读，否则读默认根拿空记录（判据会假红）。
os.environ.setdefault("NEO_CONTINUATION_ROOT",
                      str(Path(__file__).resolve().parents[1] / "data" / "cache" / "continuations"))
from neolab.core import continuation as cont_store          # noqa: E402
from neolab.media.refs import media_package_id              # noqa: E402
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


def mean_abs_diff(pa, pb) -> float:
    """两 mp4 逐帧平均绝对差（0-255）：A/B 对照用（同种子确定性下 ≈0 = 无差异）。"""
    import av
    import numpy as np
    fa = [f.to_ndarray(format="rgb24") for f in av.open(str(pa)).decode(video=0)]
    fb = [f.to_ndarray(format="rgb24") for f in av.open(str(pb)).decode(video=0)]
    n = min(len(fa), len(fb))
    return float(np.mean([np.abs(a.astype(np.int32) - b.astype(np.int32)).mean()
                          for a, b in zip(fa[:n], fb[:n])]))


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

        # ---- Phase 3：相干性件（ref2va 权重：首帧参考 + 人声参考 + hide-tail + 接力） ----
        ref2 = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
        rid0 = ""
        jobb = None
        st, snapa = call(base, "POST", "/engine/video/generate?page=video",
                         {**payload, "models": {"dit": ref2}, "out_prefix": "e2e_ref0"})
        joba = wait_job(base, str((snapa or {}).get("id") or ""), args.job_timeout)
        check("coherence seg0 (ref2va) succeeded",
              joba is not None and joba.get("status") == "succeeded",
              str((joba or {}).get("code")) + " " + str((joba or {}).get("error")))
        arta = (joba or {}).get("artifacts") or [None]
        arta = arta[0] if arta else None
        if joba and joba.get("status") == "succeeded" and arta:
            rid0 = media_package_id(arta)
            rec0 = cont_store.load_record(rid0)
            md0 = (rec0 or {}).get("metadata") or {}
            check("coherence seg0 record carries first-frame + voice",
                  bool(md0.get("first_frame_png")) and bool(md0.get("voice_wav_b64")))
            st, snapb = call(base, "POST", "/engine/video/generate?page=video",
                             {**payload, "models": {"dit": ref2},
                              "continue_from": media_package_id(arta),
                              "hide_tail": True, "out_prefix": "e2e_ref1"})
            jobb = wait_job(base, str((snapb or {}).get("id") or ""), args.job_timeout)
            check("coherence seg1 (ref2va + hide_tail) succeeded",
                  jobb is not None and jobb.get("status") == "succeeded",
                  str((jobb or {}).get("code")) + " " + str((jobb or {}).get("error")))
            artb = (jobb or {}).get("artifacts") or [None]
            artb = artb[0] if artb else None
            if jobb and jobb.get("status") == "succeeded" and artb:
                fb = mp4_frames(artb)
                check("coherence seg1 output frames = frames-22",
                      fb == args.frames - 22, f"{fb} == {args.frames - 22}")
                recb = cont_store.load_record(media_package_id(artb))
                mdb = (recb or {}).get("metadata") or {}
                check("coherence seg1 relays first-frame + voice",
                      mdb.get("first_frame_png") == md0.get("first_frame_png")
                      and mdb.get("voice_wav_b64") == md0.get("voice_wav_b64"))
                check("coherence seg1 hide_tail ledger",
                      mdb.get("hide_tail") == {"generated_frames": args.frames + 17,
                                               "kept_frames": args.frames},
                      json.dumps(mdb.get("hide_tail")))

        # ---- Phase 4：用户指定素材库图参考（ref lane 与自动相干性参考组合） ----
        # 选真内容图（gallery 封面照片缩略，取最大者）：pose 一族是姿势 / 深度参考图，
        # 不当内容参考用（2026-12-15 用户指正）。
        lib_pool = sorted((p for p in (STUDIO_DATA / "gallery").rglob("*.jpg")),
                          key=lambda p: p.stat().st_size, reverse=True)
        lib_img = lib_pool[0] if lib_pool else None
        check("library image available", lib_img is not None, str(lib_img))
        if lib_img is not None and rid0:
            st, snapc = call(base, "POST", "/engine/video/generate?page=video",
                             {**payload, "models": {"dit": ref2},
                              "continue_from": rid0, "ref_images": [str(lib_img)],
                              "out_prefix": "e2e_libref"})
            jobc = wait_job(base, str((snapc or {}).get("id") or ""), args.job_timeout)
            check("libref job succeeded",
                  jobc is not None and jobc.get("status") == "succeeded",
                  str((jobc or {}).get("code")) + " " + str((jobc or {}).get("error")))
            if jobc and jobc.get("status") == "succeeded":
                ncv = int((((jobc.get("metrics") or {}).get("decode_meta") or {})
                           .get("n_cond_v") or 0))
                ncv_seg1 = int((((jobb or {}).get("metrics") or {}).get("decode_meta") or {})
                               .get("n_cond_v") or 0)
                # 条件行 = 用户库图 + 自动首帧：比 Phase 3 seg1（仅首帧）多一整块参考行
                check("libref ref lane carries library image (condition rows grew)",
                      ncv > ncv_seg1, f"n_cond_v={ncv} > seg1={ncv_seg1}")
                artc = (jobc.get("artifacts") or [None])[0]
                fc = mp4_frames(artc) if artc and Path(artc).is_file() else -1
                check("libref output frames = frames-22", fc == args.frames - 22,
                      f"{fc} == {args.frames - 22}")
                # A/B 对照：同种子同其余条件，只去掉用户库图 —— 条件化生效则两发产物
                # 必然不同（引擎同种子确定性：不用参考时逐位同）；diff ≈ 0 = 参考白注入。
                st, snapd = call(base, "POST", "/engine/video/generate?page=video",
                                 {**payload, "models": {"dit": ref2},
                                  "continue_from": rid0, "out_prefix": "e2e_libref_noref"})
                jobd = wait_job(base, str((snapd or {}).get("id") or ""), args.job_timeout)
                check("libref twin (no user ref) succeeded",
                      jobd is not None and jobd.get("status") == "succeeded",
                      str((jobd or {}).get("code")) + " " + str((jobd or {}).get("error")))
                artd = (jobd or {}).get("artifacts") or [None]
                artd = artd[0] if artd else None
                if jobd and jobd.get("status") == "succeeded" and artc and artd:
                    diff = mean_abs_diff(artc, artd)
                    check("user ref image changes output (A/B mean-diff)", diff > 2.0,
                          f"mean-diff={diff:.2f} (0 ~= ref injected for nothing)")

        # ---- Phase 5：可见相关性 —— 参考内容 = 提示词内容（风格 / 构图应肉眼可见） ----
        if lib_img is not None:
            st, snapm = call(base, "POST", "/engine/video/generate?page=video",
                             {**payload, "models": {"dit": ref2},
                              "prompt": ("an ornate art-nouveau poster of a woman carrying a "
                                         "basket of tea leaves in a tea field surrounded by "
                                         "camellia flowers"),
                              "ref_images": [str(lib_img)], "out_prefix": "e2e_refmatch"})
            jobm = wait_job(base, str((snapm or {}).get("id") or ""), args.job_timeout)
            check("refmatch job succeeded",
                  jobm is not None and jobm.get("status") == "succeeded",
                  str((jobm or {}).get("code")) + " " + str((jobm or {}).get("error")))
            artm = (jobm or {}).get("artifacts") or [None]
            artm = artm[0] if artm else None
            if artm:
                print(f"[e2e] refmatch output (compare with {lib_img.name}): {artm}", flush=True)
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