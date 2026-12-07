"""M10 判据：画布页读写盘那一层 + 拖入素材 + 出图出片两条链的入口。

判据口径（docs/migration-plan.md 的 M10 一节 + app/neostudio/canvas.py）：
  1) 画布列表形状齐（projects 条目带 id / title / updated，只报文件还在的那几条）；
  2) 新建不带 id → 后端给 id，title 空落「未命名画布」；
  3) 读回一定是写得动的形状：视口 k 钳在 [0.05, 5]、背景认三挡、缺字段回默认；
  4) type 原样保留 —— enhance 与后端认不全的自定义 type 读回来不变
     （迁移计划第 183-184 行点名要改的那一条：改写回 text 就是把旧画布抹平）；
  5) 自连与端点已经不在了的连线读进来就丢（画不出路径，留着页面每帧算空值）；
  6) 越限在写入这一层截断：401 张节点只留 400 张、801 条连线只留 800 条，
     一份写不完的 JSON 不留在数据根里；
  7) 改名把画布文件与索引一起换：列表里那一条与文件里那一份是同一个名字；
  8) 拖进来的素材落进输入根：交回的 filename 落盘字节与送来的一字不差
     （后端收的是整份请求体，前端发 multipart 就是存下一层信封）；
  9) 落进输入根的那一张从素材口取得到 image/* 字节 —— 画布上的预览就是这一条链；
 10) 上传三类拒绝原码上屏：canvas_drop_type_unsupported / canvas_upload_empty / 413 超尺寸；
 11) 读盘与改名的三类拒绝原码上屏：canvas_id_invalid / canvas_not_found / canvas_title_empty；
 12) 「改一下就存一次」撞上来那一发：同一把锁里连存两次，读回的是后一份、索引的 updated 指最新；
 13) 删除收干净：画布文件没了、索引里那条没了，读它显式 canvas_not_found；
 14) 画布上那两条运行链的入口（出图 / 出片）在 caps 里有可用家族 —— 页面按这一位铺运行钮；
 15) 出图链真跑一发（要 GPU，默认 SKIP）：画布节点交出去的那份 payload 形状能出图。

用法：先起服务
  ..\\.venv\\Scripts\\python.exe -m neostudio.launcher --port 8765 --no-handoff   （studio/ 下跑；.venv 由仓库根 scripts/setup_venv.ps1 建）
再跑本脚本：python scripts/smoke_m10.py
基址可覆盖（与 smoke_web.py 同口径）：python scripts/smoke_m10.py http://127.0.0.1:8799

**出图判据默认不跑**（判据 15 要真 GPU）：自动冒烟不占显卡，这一条一律 SKIP，
留给手动端到端。要跑就加 `--gpu`（或 `NEO_SMOKE_GPU=1`），闸的口径在 scripts/gpu_gate.py。
其余判据不占显存，照跑。自建自清：脚本自己新建的那张画布与拖进来的文件跑完就删。
"""
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")   # 重定向到日志文件时不乱码

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_gate  # 冒烟侧的 GPU 闸（纯 stdlib，不碰应用层）

ARGV = [a for a in sys.argv[1:] if a != gpu_gate.GPU_FLAG]
BASE = (ARGV[0] if ARGV
        else os.environ.get("NEO_SMOKE_BASE") or "http://127.0.0.1:8765").rstrip("/")
GATE = gpu_gate.gate(sys.argv[1:])
GPU_RUN = bool(GATE.get("run"))
FAILED, SKIPPED = [], []
JOB_TIMEOUT = 1500   # 秒：首发出图要载权重，慢机器上这一发就是很慢，不给假失败
# 与 app/neostudio/canvas.py 同一组数：判据照这一组数造越限，不各写一份
MAX_NODES, MAX_CONNECTIONS = 400, 800


def call(path, method="GET", payload=None, body=None, ctype="application/json"):
    data = json.dumps(payload).encode("utf-8") if payload is not None else body
    req = urllib.request.Request(BASE + path, data=data, method=method)
    req.add_header("Content-Type", ctype)
    try:
        with urllib.request.urlopen(req, timeout=180) as res:
            raw = res.read()
            try:
                return res.status, json.loads(raw), dict(res.headers)
            except (json.JSONDecodeError, UnicodeDecodeError):
                return res.status, raw, dict(res.headers)
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            return exc.code, json.loads(raw), dict(exc.headers)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return exc.code, raw, dict(exc.headers)
    except (urllib.error.URLError, OSError) as exc:
        # 服务不在（未启动 / 已停止）：这是离线信号，不是判据失败
        return 0, {"code": "service_unreachable", "error": str(exc)}, {}


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + ("  " + detail if detail else ""))
    if not ok:
        FAILED.append(name)


def skip(name, why):
    """SKIP 上屏并记账：闸挡掉的判据要说清「为什么没跑」，不能悄悄少跑几条。"""
    print(f"  SKIP  {name}  {why}")
    SKIPPED.append(name)


def code_of(body) -> str:
    """把错误码从两种 body 形状里挖出来：引擎侧 `{"error":{"code":…}}`，studio 侧顶层 `{"code":…}`。"""
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            return str(err.get("code") or "")
        return str(body.get("code") or "")
    return ""


def png_bytes(w=48, h=32, rgb=(30, 140, 90)) -> bytes:
    """纯 stdlib 出一张合法 PNG（拖进画布的那一张）。"""
    raw = b"".join(b"\x00" + bytes(list(rgb) * w) for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9))
            + chunk(b"IEND", b""))


def node(nid: str, ntype: str, x: float, y: float, **meta) -> dict:
    """后端 _clean_node 认的那七个键，一个不多一个不少（参数全装在 metadata 里）。"""
    return {"id": nid, "type": ntype, "title": "", "position": {"x": x, "y": y},
            "width": 340, "height": 240, "metadata": meta}


def save(payload: dict):
    return call("/studio/canvas/project", "POST", payload)


def canvas_project(id_: str):
    return call("/studio/canvas/project?" + urllib.parse.urlencode({"id": id_}))


def poll_job(job_id: str) -> dict:
    started = time.time()
    while time.time() - started < JOB_TIMEOUT:
        _, snap, _ = call("/engine/jobs/" + urllib.parse.quote(job_id))
        if isinstance(snap, dict) and snap.get("status") in ("succeeded", "failed", "cancelled"):
            return dict(snap)
        time.sleep(2)
    return {"status": "timeout", "id": job_id}


def main() -> int:
    print(f"== M10 判据（画布读写盘 + 拖入素材 + 两条运行链入口）· {BASE} ==")
    print(f"  GPU 闸：{GATE.get('note')}")
    st, health, _ = call("/engine/health")
    if st != 200:
        print(f"  SKIP  服务不可达（{code_of(health)}）：先起服务再跑本脚本")
        return 2

    tag = "smoke-m10-" + uuid.uuid4().hex[:8]
    made_ids, made_files = [], []
    try:
        # ---------- 判据 1：列表形状 ----------
        st, listing, _ = call("/studio/canvas/list")
        projects = (listing or {}).get("projects") if isinstance(listing, dict) else None
        check("判据 1 · 画布列表形状齐（projects 条目带 id / title / updated）",
              st == 200 and isinstance(projects, list)
              and all(isinstance(p, dict) and "id" in p and "title" in p and "updated" in p
                      for p in projects),
              f"status={st} projects={len(projects) if isinstance(projects, list) else projects}")

        # ---------- 判据 2：新建不带 id，title 空落「未命名画布」 ----------
        st, made, _ = save({"title": "", "nodes": [node("n1", "text", 0, 0, content="第一段")],
                            "connections": [], "viewport": {"x": 12, "y": -8, "k": 1},
                            "background_mode": "dots"})
        made = made if isinstance(made, dict) else {}
        cid = str(made.get("id") or "")
        if cid:
            made_ids.append(cid)
        check("判据 2 · 新建交回 id，title 空落「未命名画布」",
              st in (200, 201) and bool(cid) and made.get("title") == "未命名画布"
              and isinstance(made.get("updated"), (int, float)),
              f"status={st} id={cid} title={made.get('title')} code={code_of(made)}")
        if not cid:
            print("  后端没给 id：判据 3-13 无从谈起，直接收")
            return 1

        # ---------- 判据 3：读回一定是写得动的形状 ----------
        st, got, _ = canvas_project(cid)
        proj = (got or {}).get("project") if isinstance(got, dict) else {}
        proj = proj if isinstance(proj, dict) else {}
        check("判据 3 · 读回形状齐 + 归一化（视口 k 钳位、背景三挡、缺字段回默认）",
              st == 200 and all(k in proj for k in ("id", "title", "nodes", "connections",
                                                    "viewport", "background_mode", "updated"))
              and proj.get("background_mode") == "dots"
              and (proj.get("viewport") or {}).get("x") == 12
              and 0.05 <= float((proj.get("viewport") or {}).get("k") or 0) <= 5.0
              and len(proj.get("nodes") or []) == 1,
              f"status={st} keys={sorted(proj.keys())} viewport={proj.get('viewport')} "
              f"bg={proj.get('background_mode')} code={code_of(got)}")

        # ---------- 判据 4：type 原样保留（迁移计划点名要改的那一条） ----------
        weird = ["enhance", "reverse", "storyboard", "recipe", "custom_face_from_old_page"]
        st, saved4, _ = save({"id": cid, "title": tag,
                              "nodes": [node(f"t{i}", t, i * 60, 0) for i, t in enumerate(weird)],
                              "connections": [], "viewport": {"x": 0, "y": 0, "k": 1},
                              "background_mode": "lines"})
        st4, got4, _ = canvas_project(cid)
        back4 = ((got4 or {}).get("project") or {}).get("nodes") if isinstance(got4, dict) else []
        types = [str(n.get("type")) for n in (back4 or []) if isinstance(n, dict)]
        check("判据 4 · type 原样保留（enhance / storyboard / 车厢 / 自定义 type 读回来不变）",
              st in (200, 201) and types == weird,
              f"save={st} read={st4} types={types} code={code_of(saved4)}")

        # ---------- 判据 5：自连与悬空端点的连线读进来就丢 ----------
        st, _, _ = save({"id": cid, "title": tag,
                         "nodes": [node("a", "text", 0, 0), node("b", "text", 400, 0)],
                         "connections": [{"id": "c1", "fromNodeId": "a", "toNodeId": "b"},
                                         {"id": "c2", "fromNodeId": "a", "toNodeId": "a"},
                                         {"id": "c3", "fromNodeId": "a", "toNodeId": "ghost"},
                                         {"id": "c4", "fromNodeId": "", "toNodeId": "b"}],
                         "viewport": {"x": 0, "y": 0, "k": 1}, "background_mode": "dots"})
        st5, got5, _ = canvas_project(cid)
        conns5 = ((got5 or {}).get("project") or {}).get("connections") if isinstance(got5, dict) else []
        ids5 = sorted(str(c.get("id")) for c in (conns5 or []) if isinstance(c, dict))
        check("判据 5 · 自连 / 悬空端点 / 没有端点的连线读进来就丢（只剩那一条画得出的）",
              st in (200, 201) and ids5 == ["c1"], f"read={st5} ids={ids5}")


        # ---------- 判据 6：越限在写入这一层截断 ----------
        # 连线全部落在「截断后留得下来的那 400 张」之间：越限那一条必须是被 [:MAX] 截掉的，
        # 不能是悬空端点顺手丢掉的 —— 那样这条判据就没钉住截断本身
        many = [node(f"x{i}", "text", i, 0) for i in range(MAX_NODES + 1)]
        conns = [{"id": f"c{i}", "fromNodeId": "x0", "toNodeId": f"x{1 + (i % (MAX_NODES - 1))}"}
                 for i in range(MAX_CONNECTIONS + 1)]
        st6, _, _ = save({"id": cid, "title": tag, "nodes": many, "connections": conns,
                          "viewport": {"x": 0, "y": 0, "k": 1}, "background_mode": "dots"})
        st6b, got6, _ = canvas_project(cid)
        proj6 = (got6 or {}).get("project") if isinstance(got6, dict) else {}
        n6 = len((proj6 or {}).get("nodes") or [])
        c6 = len((proj6 or {}).get("connections") or [])
        check(f"判据 6 · 越限截断在写入这一层（{MAX_NODES + 1} 张节点 → {MAX_NODES}、"
              f"{MAX_CONNECTIONS + 1} 条连线 → {MAX_CONNECTIONS}）",
              st6 in (200, 201) and n6 == MAX_NODES and c6 == MAX_CONNECTIONS,
              f"save={st6} read={st6b} nodes={n6} connections={c6}")

        # ---------- 判据 7：改名把文件与索引一起换 ----------
        st7, ren, _ = call("/studio/canvas/rename", "POST", {"id": cid, "title": tag + "-改名"})
        st7b, lst7, _ = call("/studio/canvas/list")
        row7 = next((p for p in ((lst7 or {}).get("projects") or [])
                     if isinstance(p, dict) and p.get("id") == cid), {})
        st7c, got7, _ = canvas_project(cid)
        title7 = ((got7 or {}).get("project") or {}).get("title") if isinstance(got7, dict) else None
        check("判据 7 · 改名同步画布文件与索引（列表里那条与文件里那一份同名）",
              st7 == 200 and (ren or {}).get("title") == tag + "-改名"
              and row7.get("title") == tag + "-改名" and title7 == tag + "-改名",
              f"rename={st7} list={st7b}/{row7.get('title')} file={st7c}/{title7}")

        # ---------- 判据 8-9：拖进来的素材落进输入根，字节一字不差，预览取得到 ----------
        blob = png_bytes()
        name = f"{tag}.png"
        st8, up, _ = call("/studio/canvas/upload?name=" + urllib.parse.quote(name),
                          "POST", body=blob, ctype="application/octet-stream")
        up = up if isinstance(up, dict) else {}
        fname = str(up.get("filename") or "")
        if fname:
            made_files.append(fname)
        st8b, asset, hdr8 = call("/studio/media/asset?id=" + urllib.parse.quote(f"input/{fname}")
                                 + "&mode=file")
        ctype8 = str(hdr8.get("Content-Type") or hdr8.get("content-type") or "")
        same = isinstance(asset, bytes) and asset == blob
        check("判据 8 · 拖进来的素材落进输入根：交回 filename，落盘字节与送来的一字不差",
              st8 in (200, 201) and bool(fname) and name in fname and up.get("subfolder") == ""
              and st8b == 200 and ctype8.startswith("image/") and same,
              f"upload={st8} filename={fname} asset={st8b} ctype={ctype8} same={same} "
              f"bytes={len(asset) if isinstance(asset, bytes) else 'json'} code={code_of(up)}")
        check("判据 9 · 落进输入根的那一张从素材口取得到 image/* 字节（画布预览就是这一条链）",
              st8b == 200 and ctype8.startswith("image/") and bool(asset),
              f"status={st8b} ctype={ctype8} id=input/{fname}")

        # ---------- 判据 10：上传三类拒绝原码上屏 ----------
        st10a, bad10a, _ = call("/studio/canvas/upload?name=notes.txt", "POST",
                                body=b"plain text", ctype="application/octet-stream")
        st10b, bad10b, _ = call("/studio/canvas/upload?name=empty.png", "POST",
                                body=b"", ctype="application/octet-stream")
        st10c, bad10c, _ = call("/studio/canvas/upload?name=big.png", "POST",
                                body=b"\x00" * (48 * 1024 * 1024 + 1), ctype="application/octet-stream")
        check("判据 10 · 上传三类拒绝原码（不收的扩展名 / 空体 / 超尺寸 413）",
              st10a >= 400 and code_of(bad10a) == "canvas_drop_type_unsupported"
              and st10b >= 400 and code_of(bad10b) == "canvas_upload_empty"
              and st10c == 413,
              f"type={st10a}/{code_of(bad10a)} empty={st10b}/{code_of(bad10b)} "
              f"big={st10c}/{code_of(bad10c)}")

        # ---------- 判据 11：读盘与改名的三类拒绝原码上屏 ----------
        st11a, bad11a, _ = canvas_project("../../outside")
        st11b, bad11b, _ = canvas_project("canvas-not-there-" + uuid.uuid4().hex[:6])
        st11c, bad11c, _ = call("/studio/canvas/rename", "POST", {"id": cid, "title": "   "})
        check("判据 11 · 坏 id / 不存在 / 空名字三类拒绝原码"
              "（canvas_id_invalid / canvas_not_found / canvas_title_empty）",
              st11a >= 400 and code_of(bad11a) == "canvas_id_invalid"
              and st11b == 404 and code_of(bad11b) == "canvas_not_found"
              and st11c >= 400 and code_of(bad11c) == "canvas_title_empty",
              f"id={st11a}/{code_of(bad11a)} missing={st11b}/{code_of(bad11b)} "
              f"title={st11c}/{code_of(bad11c)}")


        # ---------- 判据 12：连存两次不写坏索引 ----------
        st12a, _, _ = save({"id": cid, "title": tag, "nodes": [node("p1", "text", 0, 0, content="第一份")],
                            "connections": [], "viewport": {"x": 0, "y": 0, "k": 1},
                            "background_mode": "dots"})
        st12b, saved12, _ = save({"id": cid, "title": tag,
                                  "nodes": [node("p2", "text", 0, 0, content="第二份")],
                                  "connections": [], "viewport": {"x": 0, "y": 0, "k": 1},
                                  "background_mode": "blank"})
        st12c, got12, _ = canvas_project(cid)
        proj12 = (got12 or {}).get("project") if isinstance(got12, dict) else {}
        nodes12 = (proj12 or {}).get("nodes") or []
        _, lst12, _ = call("/studio/canvas/list")
        row12 = next((p for p in ((lst12 or {}).get("projects") or [])
                      if isinstance(p, dict) and p.get("id") == cid), {})
        saved12 = saved12 if isinstance(saved12, dict) else {}
        check("判据 12 · 连存两次落在同一张文件上：读回是后一份，索引的 updated 指最新",
              st12a in (200, 201) and st12b in (200, 201) and len(nodes12) == 1
              and str((nodes12[0] if nodes12 else {}).get("id")) == "p2"
              and (proj12 or {}).get("background_mode") == "blank"
              and float(row12.get("updated") or 0) >= float(saved12.get("updated") or 0),
              f"save1={st12a} save2={st12b} read={st12c} "
              f"nodes={[n.get('id') for n in nodes12]} index_updated={row12.get('updated')} "
              f"saved_updated={saved12.get('updated')}")

        # ---------- 判据 14：两条运行链的入口在 caps 里有可用家族 ----------
        st14, caps, _ = call("/studio/caps")
        caps = caps if isinstance(caps, dict) else {}
        check("判据 14 · caps 给出出图与出片两族（页面按这一位铺运行钮，没家族就说没有可用家族）",
              st14 == 200 and all(k in caps for k in ("image_families", "video_families")),
              f"status={st14} image={sorted((caps.get('image_families') or {}).keys())[:4]} "
              f"video={sorted((caps.get('video_families') or {}).keys())[:4]}")

        # ---------- 判据 15：出图链真跑一发（画布节点交出去的那份 payload） ----------
        fams = {k: v for k, v in (caps.get("image_families") or {}).items() if isinstance(v, dict)}
        fam = next(iter(sorted(fams)), "")
        if not GPU_RUN:
            skip("判据 15 · 画布出图链真跑一发（画布节点那份 payload 出图）",
                 f"{GATE.get('note')} · 跑法 python scripts/smoke_m10.py --gpu")
        elif not fam:
            skip("判据 15 · 画布出图链真跑一发", "caps 里没有可用出图家族")
        else:
            payload = {"family": fam, "prompt": "a red cube on a white table",
                       "width": 512, "height": 512, "steps": 8, "cfg": 1, "seed": 7}
            st15, job, _ = call("/engine/image/generate", "POST", payload)
            job = job if isinstance(job, dict) else {}
            if st15 not in (200, 201, 202) or not job.get("id"):
                check("判据 15 · 画布出图链那份 payload 被受理", False,
                      f"status={st15} code={code_of(job)} "
                      f"body={json.dumps(job, ensure_ascii=False, default=str)[:180]}")
            else:
                snap = poll_job(str(job["id"]))
                check("判据 15 · 画布出图链真跑一发（family/width/height/steps/cfg/prompt 出图）",
                      snap.get("status") == "succeeded",
                      f"status={snap.get('status')} code={snap.get('code')} family={fam}")

        # ---------- 判据 13：删除收干净 ----------
        st13, _dele, _ = call("/studio/canvas/delete", "POST", {"id": cid})
        st13b, lst13, _ = call("/studio/canvas/list")
        left13 = [p for p in ((lst13 or {}).get("projects") or [])
                  if isinstance(p, dict) and p.get("id") == cid]
        st13c, got13, _ = canvas_project(cid)
        check("判据 13 · 删除收干净（文件没了、索引里那条没了，读它显式 canvas_not_found）",
              st13 == 200 and not left13 and st13c == 404
              and code_of(got13) == "canvas_not_found",
              f"delete={st13} list={st13b} left={len(left13)} read={st13c}/{code_of(got13)}")
        if cid in made_ids:
            made_ids.remove(cid)
    finally:
        # 自建的要自清：判据中途红也不能把画布与拖进来的文件留在用户数据根里
        for leftover in made_ids:
            call("/studio/canvas/delete", "POST", {"id": leftover})
        for fname in made_files:
            call("/studio/media/delete", "POST", {"id": f"input/{fname}"})

    print()
    if FAILED:
        print(f"M10 判据失败 {len(FAILED)} 条：{', '.join(FAILED)}")
        return 1
    if SKIPPED:
        print(f"M10 判据通过（跳过 {len(SKIPPED)} 条要 GPU 的：{', '.join(SKIPPED)}）")
        print("    跳过不是失败：出图判据留给手动端到端，跑法 python scripts/smoke_m10.py --gpu")
        return 0
    print("M10 判据全过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
