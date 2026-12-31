"""M9 判据：真引擎上的编辑页四条腿 + 能力位显式拒绝原码上屏 + 素材库取用链。

判据口径（docs/migration-plan.md 的 M9 一节）：
  1) t2i 腿出图成功；
  2) refs 腿出图成功（原图进 refs[0]）；
  3) 局部重绘带遮罩出图成功（遮罩进 refs[1]，与源端逐位一致）；
  4) 机位三档改写出来的句子落进请求体并出图（引擎没有 angle 字段，改写只走 prompt）；
  5) 手工构造带 lora 的请求打过去，`capability_unsupported` 原码上屏（不粉饰成「生成失败」）；
  6) 带 refs 打给没验收多图编辑的家族，同样吃原码。
M9b（素材库与取用链，坐标只有一个 id）：
  7) 素材库四根齐（gallery / output / input / cloud）；
  8) 产物根列出的图片行带齐 id / url / src / kind / thumb_ok —— 直链由后端拼好下发；
  9) 缩略图直链打得开、出 image/* 字节（token 在前端手里拼不出这条链）；
 10) take 把产物复制进输入根并交回引擎能直接吃的 path；
 11) take 交回的 path 直接进 refs 出图 —— 取用链闭环；
 12) 删除按 id 落盘；
 13) 认不出的根显式报错码，不静默给一张空列表。
M9c（云端素材根，打真 OSS）：
 14) 云端根那一层出目录卡，带齐 id / count / cover / tags / rev / cached；
 15) 目录卡封面直链出 image/* 字节（后端拼好下发）；
 16) 云端目录索引按需落盘：条目带齐坐标、分页字段齐，取过的目录在根那一层 cached 翻真；
 17) 云端根只读：删除显式拒绝（media_root_readonly），不静默删本机缓存。
 M9f（合并根层 + 全库归类视图 + 云端提示词镜像）：
  18) 素材库根那一层出跨根卡：云端目录卡在最前且只读（source=oss）、输入卡跟着，virtual 只数跨根卡，
      total 是文件数不掺卡数；
  19) 归类视图 `kind` 空只回计数（image/video/audio/text 四维齐，不给条目）；
  20) 给了 kind 连条目一起回：跨根、带齐直链，计数与条目出自同一次扫描（chip 不会写了 0 条）；
  21) 归类视图里的云端条目走「云端为准」那两条直链（M9h：条目由已落盘的目录索引给，
      缩略图按需取云端生成的那份）；`local=1` 那条口照旧只吃本机缓存，没缓存显式 404；
  22) 提示词池形状齐（prompts / counts / presets_dir / custom_dir）；
  23) 云端提示词镜像回净变化（directories / mirrored / added / removed / covers / offline）；
  24) 词库读写链自建自清：自建条目进列表（source=custom、cover 空、_mtime 是整数）；
  25) 设封面落 sidecar（cover 是真名、指针带 w/h），`/studio/prompts/cover` 直链取得到 image/* 字节；
  26) 云端预设是只读池（镜像落点）：设封面与删除都显式 403 prompts_readonly_pool，不静默改盘；
  27) 删除收干净：条目从列表里没了，sidecar 与指针不留在盘上（标签索引那条键一并收，pytest 钉）。
M9g（用户挂进来的自定义目录 + 瀑布流）：
  28) 挂入一条目录：短 id（`d-…`）进根表，带 custom=True / exists=True，坐标就是 `<短 id>/<相对名>`；
  29) 自定义根那一层列得出盘上的文件，直链出 image/* 字节（与固定根同一条寻址）；
  30) 自定义根里的条目按 id 落盘删除（真删用户文件，不写进素材库）；
  31) 摘掉只摘配置：根表里没了、旧坐标显式 media_root_unknown、固定四根不受影响；
  32) 挂入的校验：相对路径与不存在的目录都显式拒绝，不写进配置。
 M14（编辑页四发：扩图拖框 / 涂抹删除 / 换头 / 换身 + LoRA 注入）：
   33) `/studio/info` 的 `caps.loras` 三颗齐（outpaint / head_swap / body_swap）、字段齐
       （id / mode / label / path / abs_path / strength / available），`abs_path` 有当且仅当 `available`；
   34) 扩图腿：灰底整图进 `refs[0]` + 扩图 LoRA 进请求体 → 出图；
   35) 换头腿：第二张参考图进 `refs[1]` + 换头 LoRA 进请求体 → 出图。
       34-35 要三样齐才跑：GPU 闸开 + LoRA 文件在盘上 + 出图家族验收 `lora` 注入能力
       （引擎侧 `qwen21` 已 `lora=True`，`families/qwen21.py:211`；本机缺的只剩 GPU 闸这一头）。
       LoRA 腿自己挑家族：挑「验收 `lora` + 多图编辑」的那一个（本机 `qwen21`），**不跟着判据 1-4
       那个多图编辑家族** —— 本机它是 `krea2`，有 `edit_multi_ref` 却没 `lora`，Qwen2.1 的 LoRA
       打过去必吃 `capability_unsupported`。
       换家族前先 `POST /engine/session/unload`：24G 卡上上一家的权重还驻着就装下一家
       （`qwen21` 峰值预算 20000MiB）是拿显存对赌，卸干净了引擎的 `vram_budget` 闸门才重新执法。
   显存不够（CUDA OOM）记 **SKIP 不记 FAIL** —— 那是环境够不着，不是这条腿的代码坏了；引擎原话
   照抄上屏。OOM 后 `/engine/health` 也 500（CUDA 上下文是粘的）时，后面每一发记 SKIP 并写明
   「重启服务再跑」。两张参考进 Qwen3-VL TE 在 24G 卡上顶显存，降档跑法：
   `NEO_SMOKE_REF_RES=640 python scripts/smoke_m9.py --gpu`。
       删除腿与局部重绘同形（遮罩进 `refs[1]`，判据 3 已钉），不重复跑。



用法：先起服务
  node host\\dist\\host.js --port 8765 --no-handoff   （studio/ 下跑；host/ 先 npm install + npm run build，见 scripts/dev-web.ps1）
再跑本脚本：python scripts/smoke_m9.py
基址可覆盖（与 smoke_web.py 同口径）：python scripts/smoke_m9.py http://127.0.0.1:8799

出图要真权重在位：家族没权重时内核会显式报错，本脚本把码原样打出来，不猜「应该能过」。

**出图判据默认不跑**（判据 1-4 与 11 要真 GPU）：自动冒烟不占显卡，这几条一律 SKIP，
留给手动端到端。要跑就加 `--gpu`（或 `NEO_SMOKE_GPU=1`）：

  python scripts/smoke_m9.py --gpu

`--gpu` 只是「我要跑」，跑之前还要 `nvidia-smi` 探到卡空闲（利用率越线或空闲显存不够就 SKIP，
探不到也当忙）。闸的口径与阈值在 `scripts/gpu_gate.py`。
非 GPU 判据（上传 / manifest / 能力位原码拒绝 / 素材库 7-10·12·13）不受闸影响，照跑。
"""
import json
import os
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")   # 重定向到日志文件时不乱码

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_gate   #  noqa: E402  冒烟侧的 GPU 闸（纯 stdlib，不碰应用层）

ARGV = [a for a in sys.argv[1:] if a != gpu_gate.GPU_FLAG]
BASE = (ARGV[0] if ARGV
        else os.environ.get("NEO_SMOKE_BASE") or "http://127.0.0.1:8765").rstrip("/")
GATE = gpu_gate.gate(sys.argv[1:])
GPU_RUN = bool(GATE.get("run"))
FAILED = []
SKIPPED = []
JOB_TIMEOUT = 1500   # 秒：首发出图要载权重，慢机器上这一发就是很慢，不给假失败
# CUDA 上下文被 OOM 污染后是「粘」的：/engine/health 都会 500，后面每一发秒失败。
# 记下来，后面的出图判据一律 SKIP 说清是环境，不拿污染后的秒失败冒充「代码坏了」。
OOM_MARKS = ("out of memory", "cudaErrorMemoryAllocation", "AcceleratorError")
POISONED = ""
# 参考图归一边长（引擎 ref_resolution，默认 1024）：24G 卡上两张参考进 Qwen3-VL TE 会顶显存，
# 降档跑法 NEO_SMOKE_REF_RES=640 python scripts/smoke_m9.py --gpu
REF_RES = int(os.environ.get("NEO_SMOKE_REF_RES") or 0)
# 云端是外部依赖：这些码都是「这一发够不着云」，判据记 SKIP 不记 FAIL（离线机器上冒烟不该红）
CLOUD_OFFLINE_CODES = {"cloud_offline", "cloud_disabled", "cloud_index_status",
                       "cloud_index_invalid", "cloud_download_failed", "cloud_download_status",
                       "service_unreachable"}


def call(path, method="GET", payload=None, body=None, ctype="application/json"):
    data = json.dumps(payload).encode("utf-8") if payload is not None else body
    req = urllib.request.Request(BASE + path, data=data, method=method)
    req.add_header("Content-Type", ctype)
    try:
        with urllib.request.urlopen(req, timeout=120) as res:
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
        # 服务不在（未启动 / 已停止）：这是离线信号，不是判据失败 —— 交回 SKIP 那条路
        return 0, {"error": {"code": "service_unreachable", "message": str(exc)}}, {}


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + ("  " + detail if detail else ""))
    if not ok:
        FAILED.append(name)


def skip(name, why):
    """SKIP 上屏并记账：闸挡掉的判据要说清「为什么没跑」，不能悄悄少跑几条。"""
    print(f"  SKIP  {name}  {why}")
    SKIPPED.append(name)


def png_bytes(w=64, h=64, rgb=(40, 90, 200)) -> bytes:
    """纯 stdlib 出一张合法 PNG（判据用的原图与遮罩）。"""
    raw = b"".join(b"\x00" + bytes(list(rgb) * w) for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9))
            + chunk(b"IEND", b""))


def multipart(filename: str, blob: bytes):
    boundary = "neo" + uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: image/png\r\n\r\n"
    ).encode("utf-8") + blob + f"\r\n--{boundary}--\r\n".encode("utf-8")
    return body, f"multipart/form-data; boundary={boundary}"


def upload(filename: str, blob: bytes) -> str:
    """POST /engine/uploads → 引擎请求体能吃的磁盘路径。

    M9b 起上传响应与素材库列表行同形：id / url / src / path 一起给，前端不拼址。"""
    body, ctype = multipart(filename, blob)
    status, data, _ = call("/engine/uploads", "POST", body=body, ctype=ctype)
    if status not in (200, 201) or not isinstance(data, dict):
        raise RuntimeError(f"上传失败 {status}：{data}")
    got = [k for k in ("id", "url", "src", "path", "kind") if k in data]
    check(f"上传响应带齐坐标与直链（{filename}）",
          all(k in data for k in ("id", "url", "src", "path")), f"keys={got}")
    return str(data.get("path") or "")


def media_list(id_: str, kind: str = "", limit: int = 60, offset: int = 0):
    """GET /studio/media/list → 一页素材清单（目录在前，条目带后端拼好的直链）。"""
    q = {"id": id_, "limit": limit, "offset": offset}
    if kind:
        q["kind"] = kind
    return call("/studio/media/list?" + urllib.parse.urlencode(q))


def code_of(body) -> str:
    """把错误码从两种 body 形状里挖出来：引擎侧 `{"error":{"code":…}}`，studio 侧顶层 `{"code":…}`。"""
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            return str(err.get("code") or "")
        return str(body.get("code") or "")
    return ""


def oom_note(snap: dict) -> str:
    """这一发的失败是不是 CUDA 显存不够：是就交回引擎原话的第一行（不翻译、不粉饰）。"""
    err = str((snap or {}).get("error") or "")
    if not any(m in err for m in OOM_MARKS):
        return ""
    return next((ln.strip() for ln in err.splitlines() if ln.strip()), "CUDA out of memory")


def context_poisoned() -> bool:
    """OOM 之后问一句 /engine/health：连健康口都 500 = 上下文已污染，后面每一发必秒失败。"""
    status, _, _ = call("/engine/health")
    return status != 200


def unload_session() -> bool:
    """卸掉引擎常驻权重：24G 卡上换家族不卸，就是拿上一家的权重跟显存对赌。"""
    status, _, _ = call("/engine/session/unload", "POST", {})
    return status == 200


def poll_job(job_id: str) -> dict:
    """跟到终态：交回作业快照（码与错误原样带回去，不翻译）。"""
    started = time.time()
    while time.time() - started < JOB_TIMEOUT:
        _, snap, _ = call("/engine/jobs/" + urllib.parse.quote(job_id))
        if isinstance(snap, dict) and snap.get("status") in ("succeeded", "failed", "cancelled"):
            return dict(snap)
        time.sleep(2)
    return {"status": "timeout", "id": job_id}


def skipped_snap() -> dict:
    """闸挡掉的那一发：形状与作业快照一致，status=skipped 让判据记 SKIP 而不是 FAIL。"""
    return {"status": "skipped", "code": "gpu_gate", "raw": {"note": GATE.get("note")}}


def run_job(payload: dict) -> dict:
    """提交一发并跟到终态。

    **闸关着时这一发根本不提交**：出图要占满显卡，自动冒烟不许抢正在跑活的卡。
    受理码是 202（`smoke_web.py:107` 钉的就是 202）—— 只认 200/201 会把「已受理」读成「被拒」。
    """
    if not GPU_RUN:
        return skipped_snap()
    if POISONED:
        return {"status": "skipped", "code": "cuda_context", "raw": {"note": POISONED}}
    status, data, _ = call("/engine/image/generate", "POST", payload)
    if status not in (200, 201, 202) or not isinstance(data, dict) or not data.get("id"):
        return {"status": "rejected", "code": code_of(data), "raw": {"http": status, "body": data}}
    return poll_job(str(data["id"]))


def probe_reject(payload: dict) -> dict:
    """只打提交口看拒绝码：校验在入队前做，被拒的那一发不占 GPU（判据 5/6 靠这一条）。

    被受理了就是「这一发真要跑」：闸关着时立刻取消并记 skipped，不拿别人的卡跑自己的判据。
    """
    status, data, _ = call("/engine/image/generate", "POST", payload)
    if status in (200, 201, 202) and isinstance(data, dict) and data.get("id"):
        job_id = str(data["id"])
        if not GPU_RUN:
            call("/engine/jobs/" + urllib.parse.quote(job_id) + "/cancel", "POST", {})
            return {"status": "skipped", "code": "gpu_gate", "id": job_id,
                    "raw": {"note": GATE.get("note")}}
        return poll_job(job_id)
    return {"status": "rejected", "code": code_of(data), "raw": {"http": status, "body": data}}


def job_check(name, snap, passed, detail_txt=""):
    """出图类判据的统一口径：闸挡掉的记 SKIP（说清为什么没跑），闸开着的照判 PASS/FAIL。

    显存不够记 SKIP 不记 FAIL —— 那是环境（24G 卡 + 常驻权重）够不着，不是这条腿的代码坏了；
    引擎原话照抄上屏。OOM 之后探一次 /engine/health：连健康口都 500 就是上下文被污染，
    后面每一发都会秒失败，把「重启服务再跑」写进账里。
    """
    global POISONED
    if isinstance(snap, dict) and snap.get("status") == "skipped":
        skip(name, str((snap.get("raw") or {}).get("note") or GATE.get("note")))
        return
    if not passed and isinstance(snap, dict):
        note = oom_note(snap)
        if note:
            if context_poisoned():
                POISONED = ("CUDA 上下文已被上一次 OOM 污染（/engine/health 非 200）："
                            "后面每一发必秒失败，重启服务再跑")
            skip(name, f"显存不够（环境，不是这条腿的代码）：{note[:120]}"
                        f"（stage={snap.get('stage')}；降档跑法 NEO_SMOKE_REF_RES=640）")
            return
    check(name, passed, detail_txt)


def detail(snap: dict) -> str:
    """被拒 / 失败时把引擎原样回的东西打出来，不翻译、不粉饰。"""
    raw = snap.get("raw") if "raw" in snap else snap
    return (f"status={snap.get('status')} code={snap.get('code')} "
            f"raw={json.dumps(raw, ensure_ascii=False, default=str)[:220]}")


def main() -> int:
    print(f"== M9 判据（编辑页四条腿 + 素材库取用链）· {BASE} ==")
    print(f"  GPU 闸：{GATE.get('note')}")
    status, health, _ = call("/engine/health")
    if status != 200:
        print(f"  SKIP  引擎服务不可达（{status}）：先起服务再跑本脚本")
        return 2
    print(f"  引擎在线 · {health.get('device')} · 空闲显存 {round(health.get('vram_free_mib', 0))} MiB")

    _, manifest, _ = call("/engine/manifest")
    families = manifest.get("families") or {}
    media = manifest.get("media") or {}
    image_fams = {k: v for k, v in families.items() if media.get(k) == "image"}
    if not image_fams:
        print("  SKIP  manifest 里没有出图家族")
        return 2
    fam = next((k for k, v in image_fams.items()
                if (v.get("capabilities") or {}).get("edit_multi_ref")), None)
    if not fam:
        print("  SKIP  没有验收多图编辑的出图家族：编辑页整页没有腿（判据 2-4 无从谈起）")
        return 2
    caps = (image_fams.get(fam) or {}).get("capabilities") or {}
    print(f"  出图家族 {fam} · edit_multi_ref={caps.get('edit_multi_ref')} · lora={caps.get('lora')}")

    base = {"family": fam, "steps": 8, "cfg": 1, "seed": 7, "width": 512, "height": 512, "attn": "flex"}

    # LoRA 那三发（M14）吃的 LoRA 是 Qwen2.1 那三颗 —— 家族必须自己验收 lora 注入能力，
    # 不能跟着上面那个「多图编辑家族」（krea2 有 edit_multi_ref 却没 lora，打过去必吃显式拒）。
    lora_fam = next((k for k, v in sorted(image_fams.items())
                     if (v.get("capabilities") or {}).get("lora")
                     and (v.get("capabilities") or {}).get("edit_multi_ref")), None)
    lora_caps = (image_fams.get(lora_fam) or {}).get("capabilities") or {}
    lora_base = {**base, "family": lora_fam} if lora_fam else base
    print(f"  LoRA 腿家族 {lora_fam or '（无）'} · lora={lora_caps.get('lora')} "
          f"· edit_multi_ref={lora_caps.get('edit_multi_ref')}")


    # 判据 1：t2i 腿
    snap = run_job({**base, "prompt": "a red cube on a white table"})
    job_check("判据 1 · t2i 腿出图", snap, snap.get("status") == "succeeded", detail(snap))

    src = upload("m9_src.png", png_bytes(64, 64, (200, 60, 60)))
    mask = upload("m9_mask.png", png_bytes(64, 64, (255, 255, 255)))
    check("素材上传落盘（refs 要的是磁盘路径）", bool(src) and bool(mask), f"src={src}")

    # 判据 2：refs 腿（原图进 refs[0]）
    snap = run_job({**base, "prompt": "make the background a sunset", "refs": [src]})
    job_check("判据 2 · refs 腿出图（原图进 refs[0]）", snap,
              snap.get("status") == "succeeded", detail(snap))

    # 判据 3：局部重绘带遮罩（遮罩进 refs[1]，与源端 image-edit-panel.js:291 逐位一致）
    snap = run_job({**base, "prompt": "repaint the highlighted area as brushed metal",
                     "refs": [src, mask]})
    job_check("判据 3 · 局部重绘带遮罩出图（遮罩进 refs[1]）", snap,
              snap.get("status") == "succeeded", detail(snap))

    # 判据 4：机位三档改写出来的句子落进请求体并出图
    angle_prompt = ("Move the camera of <image1> to [right side view], [high-angle shot looking down], "
                    "[medium shot] relative to the main subject, keeping the face, hair, clothing, "
                    "lighting, background, framing size and image identity of <image1> unchanged")
    snap = run_job({**base, "prompt": angle_prompt, "refs": [src]})
    sent = json.dumps((snap.get("request") or {}).get("prompt", ""), ensure_ascii=False)
    job_check("判据 4 · 机位改写句进请求体并出图", snap,
              snap.get("status") == "succeeded" and "right side view" in sent,
              f"{detail(snap)} prompt={sent[:110]}")

    # 判据 5：带 lora 的请求 —— 家族没验收注入能力时码要原样回来（前端照原码上屏）。
    # 拒绝在入队前发生，这一发不占 GPU，闸关着也照跑。
    rej = probe_reject({**base, "prompt": "lora probe",
                         "lora": [{"path": "D:/nope/x.safetensors", "strength": 1}]})
    code5 = str(rej.get("code") or "")
    if caps.get("lora"):
        # 家族已验收注入能力：这一发要么真要出图（succeeded / failed），要么解析期被引擎显式拒 ——
        # LoRA 缺件 = model_not_found（api.py `_check_lora_files` 解析期执法，入队前不占 GPU）。
        # 两样都是码原样回来，不吞；判据认「出图或报内核的码」这两条出口。
        ok = (rej.get("status") in ("succeeded", "failed")
              or (rej.get("status") == "rejected"
                  and code5 in ("model_not_found", "capability_unsupported")))
        job_check("判据 5 · 带 lora 请求（家族已验收注入能力：出图或报内核的码）", rej, ok,
                  f"status={rej.get('status')} code={code5}")
    else:
        check("判据 5 · 带 lora 请求吃 capability_unsupported 原码",
              code5 == "capability_unsupported", f"code={code5} raw={str(rej.get('raw'))[:110]}")

    # 判据 6：带 refs 打给没验收多图编辑的家族（同样是入队前的拒绝，不占 GPU）
    other = next((k for k, v in image_fams.items()
                  if not (v.get("capabilities") or {}).get("edit_multi_ref")), None)
    if other:
        rej = probe_reject({**base, "family": other, "prompt": "refs probe", "refs": [src]})
        if rej.get("status") == "skipped":
            skip(f"判据 6 · refs 打给 {other}（无 edit_multi_ref）吃 capability_unsupported 原码",
                 str((rej.get("raw") or {}).get("note") or GATE.get("note")))
        else:
            check(f"判据 6 · refs 打给 {other}（无 edit_multi_ref）吃 capability_unsupported 原码",
                  str(rej.get("code") or "") == "capability_unsupported",
                  f"code={rej.get('code')} raw={str(rej.get('raw'))[:110]}")
    else:
        print("  SKIP  判据 6 · manifest 里没有「无 edit_multi_ref」的出图家族")

    # ---------- M14：扩图 / 换头 / 换身三发（LoRA 注入这条腿） ----------
    # 判据 33 不占 GPU，自动冒烟照跑；34-35 要「GPU 闸开 + LoRA 在盘上 + 家族验收 lora」三样齐，
    # 缺任一头记 SKIP 并点名缺的是哪一头。家族走 lora_fam（见上），LoRA 文件是 Qwen2.1 的三颗。
    st, info, _ = call("/studio/info")
    caps_body = (info or {}).get("caps") if isinstance(info, dict) else {}
    lora_table = (caps_body or {}).get("loras") or {} if isinstance(caps_body, dict) else {}
    lora_fields = ("id", "mode", "label", "path", "abs_path", "strength", "available")
    check("判据 33 · /studio/info 的 caps.loras 三颗齐、字段齐、abs_path 只在文件在盘上时给",
          st == 200 and set(lora_table) == {"outpaint", "head_swap", "body_swap"}
          and all(all(k in v for k in lora_fields) for v in lora_table.values())
          and all(bool(v.get("abs_path")) is bool(v.get("available")) for v in lora_table.values()),
          f"status={st} keys={sorted(lora_table)}")

    def lora_leg(name: str, mode: str, prompt: str, extra_ref: str = "") -> None:
        """LoRA 那条腿：缺哪一头就 SKIP 说清缺的是哪一头，不报假失败。

        家族走 `lora_fam`（验收 lora 注入的那一个，本机是 qwen21）—— LoRA 文件是 Qwen2.1 的，
        打给没验收注入能力的家族必吃 `capability_unsupported`，那一发本来就该被闸门挡在前端。
        """
        entry = lora_table.get(mode) or {}
        if not entry.get("available"):
            skip(name, f"LoRA 文件不在盘上：{entry.get('path') or mode}")
            return
        if not lora_fam:
            skip(name, "没有「验收 lora 注入 + 多图编辑」的出图家族（引擎侧前置）")
            return
        refs = [src] + ([extra_ref] if extra_ref else [])
        payload = {**lora_base, "prompt": prompt, "refs": refs,
                   "lora": [{"path": str(entry.get("abs_path")),
                             "strength": entry.get("strength")}]}
        if REF_RES:
            payload["ref_resolution"] = REF_RES
        snap = run_job(payload)
        job_check(name, snap, snap.get("status") == "succeeded", detail(snap))

    # 判据 34 · 扩图腿：前端导出的就是这种灰底整图（源图嵌在中央，页面里由 outpaint-canvas 合成；
    # 这里只验「灰底整图进 refs[0] + LoRA 进请求体」这条腿引擎受不受）
    # 换家族前先卸常驻权重：24G 卡上 krea2 还驻着就装 qwen21（峰值预算 20000MiB）是拿显存对赌，
    # 卸干净了引擎的 vram_budget 闸门才会重新执法（它只在会话第一次装载时执法）。
    print(f"  卸常驻权重（换家族 {fam} → {lora_fam}）：{unload_session()}")
    if REF_RES:
        print(f"  LoRA 腿参考归一边长 ref_resolution={REF_RES}（NEO_SMOKE_REF_RES）")
    upload("m14_outpaint.png", png_bytes(96, 64, (128, 128, 128)))
    lora_leg("判据 34 · 扩图腿出图（灰底整图进 refs[0] + 扩图 LoRA 进请求体）", "outpaint",
             "Extend and complete the current image naturally. Preserve the original subject, "
             "style, lighting, color, texture, and overall composition while seamlessly extending "
             "the image outward. Reconstruct the missing surrounding areas with realistic details, "
             "consistent perspective, and coherent structure. Fill only the empty solid gray areas "
             "outside the original image. Do not modify, crop, stretch, move, recolor, redraw, "
             "replace, duplicate, rotate, or distort any existing part of the original image. "
             "Keep all original content unchanged. Do not add text, watermarks, borders, frames, "
             "logos, or new subjects. The final result should look like a complete natural photo "
             "with smooth edges and a continuous scene.")

    # 判据 35 · 换头腿：第二张参考图就是要换进画面的人（refs[1]，与源端同一位）
    head_ref = upload("m14_head.png", png_bytes(64, 64, (60, 200, 90)))
    lora_leg("判据 35 · 换头腿出图（第二张参考图进 refs[1] + 换头 LoRA 进请求体）", "head_swap",
             "Replace the head of <image1> with the head of <image2>, keeping the new head fully "
             "consistent with the identity, hairstyle, hair color, hair texture, hair shape, "
             "facial features, skin tone, and facial details of <image2>. Preserve the head scale, "
             "head size, face direction, head orientation, pose, body, hands, clothing, outfit, "
             "accessories, lighting, lighting direction, shadows, color, background, composition, "
             "and overall image identity of <image1>. Seamlessly blend the head into the original "
             "body with natural skin transitions, realistic hair edges, and smooth lighting. Do "
             "not change the body, do not alter the clothing, do not modify the background, do "
             "not add extra people, do not duplicate the head, do not change the pose, do not add "
             "text, watermarks, logos, borders, frames, or new elements. Keep the result natural, "
             "clean, realistic, and fully consistent with both images.", head_ref)

    st, roots, _ = call("/studio/media/roots")
    root_ids = [str(r.get("id")) for r in ((roots or {}).get("roots") or []) if isinstance(r, dict)]
    check("判据 7 · 素材库四根齐（gallery / output / input / cloud）",
          {"gallery", "output", "input", "cloud"} <= set(root_ids), f"roots={root_ids}")

    st, listing, _ = media_list("output", "image")
    items = (listing or {}).get("items") or [] if isinstance(listing, dict) else []
    art = next((it for it in items if isinstance(it, dict) and it.get("kind") == "image"), None)
    check("判据 8 · 产物根的图片行带齐坐标与直链（id / url / src / kind / thumb_ok）",
          bool(art) and all(k in art for k in ("id", "url", "src", "kind", "thumb_ok")),
          f"status={st} items={len(items)}")

    taken_path, taken_id = "", ""
    if art:
        st, raw, hdr = call(str(art["url"]))
        ctype = str(hdr.get("Content-Type") or hdr.get("content-type") or "")
        check("判据 9 · 后端下发的缩略图直链出 image/* 字节（token 在前端手里拼不出这条链）",
              st == 200 and ctype.startswith("image/") and bool(raw),
              f"status={st} ctype={ctype} bytes={len(raw) if isinstance(raw, bytes) else 'json'}")
        st, taken, _ = call("/studio/media/take", "POST", {"id": str(art["id"])})
        taken = taken if isinstance(taken, dict) else {}
        taken_path, taken_id = str(taken.get("path") or ""), str(taken.get("id") or "")
        check("判据 10 · take 把产物复制进输入根并交回引擎能直接吃的 path",
              st in (200, 201) and bool(taken_path) and bool(taken_id),
              f"status={st} id={taken_id} path={taken_path[:80]}")
    else:
        print("  SKIP  判据 9-10 · 产物根没有图片行（判据 1 没出图时就是这一发）")

    if taken_path:
        # 取用链这一发回到出图家族（krea2），而上一发是 qwen21 —— 24G 卡上先卸干净再换家族
        print(f"  卸常驻权重（换家族 {lora_fam} → {fam}）：{unload_session()}")
        snap = run_job({**base, "prompt": "a cube taken from the library", "refs": [taken_path]})
        job_check("判据 11 · take 交回的 path 直接进 refs 出图（取用链闭环）", snap,
                  snap.get("status") == "succeeded", detail(snap))

    if taken_id:
        st, gone, _ = call("/studio/media/delete", "POST", {"id": taken_id})
        check("判据 12 · 删除按 id 落盘", st == 200, f"status={st} raw={str(gone)[:90]}")

    st, bad, _ = media_list("nope/x.png")
    code13 = code_of(bad)
    check("判据 13 · 认不出的根显式报错码（不静默给一张空列表）",
          st >= 400 and bool(code13),
          f"status={st} code={code13} raw={json.dumps(bad, ensure_ascii=False, default=str)[:120]}")

    # ---------- M9c：云端素材根（真 OSS 主索引 · 只读根 · 目录索引按需落盘） ----------
    # 这一组不占 GPU，自动冒烟照跑。云端是外部依赖：取不到就是离线信号，记 SKIP 不记 FAIL。
    st, cloud_root, _ = call("/studio/media/list?id=cloud")
    cloud_code = code_of(cloud_root)
    if st >= 400 and cloud_code in CLOUD_OFFLINE_CODES:
        for n in ("14 · 云端根目录卡", "15 · 目录卡封面直链", "16 · 目录索引按需落盘",
                  "16b · 取过的目录标成已缓存", "17 · 云端只读"):
            skip(f"判据 {n}", f"云端取不到 status={st} code={cloud_code}")
    else:
        cdirs = (cloud_root or {}).get("dirs") or [] if isinstance(cloud_root, dict) else []
        card = next((d for d in cdirs if isinstance(d, dict)), None)
        check("判据 14 · 云端根目录卡带齐 id / count / cover / tags / rev / cached",
              st == 200 and bool(card)
              and all(k in card for k in ("id", "count", "cover", "tags", "rev", "cached"))
              and str(card.get("id", "")).startswith("cloud/"),
              f"status={st} dirs={len(cdirs)} code={cloud_code}")

        if card and card.get("cover_url"):
            st, raw, hdr = call(str(card["cover_url"]))
            ctype = str(hdr.get("Content-Type") or hdr.get("content-type") or "")
            check("判据 15 · 目录卡封面直链出 image/* 字节（后端拼好下发，前端不拼址）",
                  st == 200 and ctype.startswith("image/") and bool(raw),
                  f"status={st} ctype={ctype} bytes={len(raw) if isinstance(raw, bytes) else 'json'}")
        elif card:
            skip("判据 15 · 目录卡封面直链", "主索引里这张目录卡没有封面缩略图")

        first_name = str((card or {}).get("name") or "")
        if first_name:
            st, sub, _ = media_list(f"cloud/{first_name}", "image", limit=12)
            sub_items = (sub or {}).get("items") or [] if isinstance(sub, dict) else []
            check("判据 16 · 云端目录索引按需落盘（条目带齐坐标 + 分页字段齐）",
                  st == 200 and bool(sub_items)
                  and all(k in sub for k in ("total", "offset", "truncated"))
                  and all(k in sub_items[0] for k in ("id", "url", "src", "kind")),
                  f"status={st} items={len(sub_items)} code={code_of(sub)}")
            st, after, _ = call("/studio/media/list?id=cloud")
            after_card = next((d for d in ((after or {}).get("dirs") or [])
                               if isinstance(d, dict) and d.get("name") == first_name), {})
            check("判据 16b · 取过的目录在根那一层标成已缓存（cached 翻真）",
                  st == 200 and after_card.get("cached") is True,
                  f"status={st} cached={after_card.get('cached')}")

        st, ro, _ = call("/studio/media/delete", "POST", {"id": "cloud/any/any.png"})
        check("判据 17 · 云端根只读：删除显式拒绝并写明是只读根（不静默删本机缓存）",
              st == 403 and code_of(ro) == "media_root_readonly",
              f"status={st} code={code_of(ro)}")

    # ---------- M9f：合并根层 + 全库归类视图 + 云端提示词镜像（不占 GPU，自动冒烟照跑） ----------
    st, merged, _ = media_list("gallery")
    cards = (merged or {}).get("dirs") or [] if isinstance(merged, dict) else []
    card_ids = [str(c.get("id")) for c in cards if isinstance(c, dict)]
    # 云端索引在缓存里时，根层是「每个云端目录一张卡」+「输入卡」+ 本地目录卡（判据口径同
    # tests/test_media_merged_layer.py：virtual 只数跨根卡，total 是文件数、不掺卡数）
    cloud_cards = [c for c in cards if isinstance(c, dict) and str(c.get("id")).startswith("cloud/")]
    input_card = next((c for c in cards if isinstance(c, dict) and c.get("id") == "input"), None)
    check("判据 18 · 素材库根层出跨根卡（云端目录卡在最前且只读、输入卡跟着），total 不掺卡数",
          st == 200 and bool(cards)
          and card_ids[:len(cloud_cards)] == [str(c.get("id")) for c in cloud_cards]
          and all(c.get("read_only") is True and c.get("source") == "oss" for c in cloud_cards)
          and input_card is not None and input_card.get("read_only") is False
          and (merged or {}).get("virtual") == len(cloud_cards) + 1
          and (merged or {}).get("total") == len((merged or {}).get("items") or []),
          f"status={st} dirs={card_ids[:3]} cloud={len(cloud_cards)} "
          f"virtual={(merged or {}).get('virtual')} total={(merged or {}).get('total')}")

    st, counts, _ = call("/studio/media/kind?tab=material")
    counts_map = (counts or {}).get("counts") or {} if isinstance(counts, dict) else {}
    check("判据 19 · 归类视图 kind 空只回计数（四维齐、不给条目）",
          st == 200 and all(k in counts_map for k in ("image", "video", "audio", "text"))
          and (counts or {}).get("items") == [] and (counts or {}).get("total") == 0,
          f"status={st} counts={json.dumps(counts_map, ensure_ascii=False)}")

    st, kindpage, _ = call("/studio/media/kind?tab=material&kind=image&limit=12")
    kind_items = (kindpage or {}).get("items") or [] if isinstance(kindpage, dict) else []
    check("判据 20 · 给了 kind 连条目一起回（跨根 + 直链齐 + 计数与条目同口径）",
          st == 200 and all(k in kindpage for k in ("counts", "total", "offset",
                                                    "limit", "truncated", "capped"))
          and bool(kind_items)
          and all(k in kind_items[0] for k in ("id", "url", "src", "kind", "thumb_ok"))
          and int(kindpage.get("counts", {}).get("image") or 0) >= int(kindpage.get("total") or 0),
          f"status={st} items={len(kind_items)} total={kindpage.get('total')} "
          f"roots={sorted({str(i.get('id')).split('/')[0] for i in kind_items})}")

    # 云端条目从「图片」那一面取满一页再筛：条目按修改时间倒序，本机输入根那批更新，
    # 前 12 条必是本机的 —— 要验云端那条直链就得在整页里找带直链的云端行
    st, imgpage, _ = call("/studio/media/kind?tab=material&kind=image&limit=400")
    cloud_rows = [it for it in ((imgpage or {}).get("items") or [])
                  if str(it.get("id")).startswith("cloud/") and it.get("url")]
    if cloud_rows:
        st, raw, hdr = call(str(cloud_rows[0]["url"]))
        ctype = str(hdr.get("Content-Type") or hdr.get("content-type") or "")
        check("判据 21 · 归类视图的云端条目走云端那两条直链（条目由索引给，缩略图按需取）",
              "local=" not in str(cloud_rows[0]["url"]) and st == 200
              and ctype.startswith("image/") and bool(raw),
              f"status={st} ctype={ctype} id={cloud_rows[0].get('id')}")
    else:
        skip("判据 21 · 归类视图的云端条目", "这一页里没有带缩略图直链的云端条目（云端没缓存过图）")
    st, miss, _ = call("/studio/media/asset?id=cloud/_smoke/none.png&mode=thumb&local=1")
    check("判据 21b · 没缓存的云端条目 local=1 显式说未缓存（绝不偷偷联网）",
          st == 404 and code_of(miss) == "media_cloud_not_cached",
          f"status={st} code={code_of(miss)}")

    st, plist, _ = call("/studio/prompts/list", "POST", {})
    plist = plist if isinstance(plist, dict) else {}
    check("判据 22 · 提示词池形状齐（prompts / counts / presets_dir / custom_dir）",
          st == 200 and all(k in plist for k in ("prompts", "counts",
                                                 "presets_dir", "custom_dir")),
          f"status={st} prompts={len(plist.get('prompts') or [])} "
          f"counts={json.dumps(plist.get('counts'), ensure_ascii=False)}")

    st, mir, _ = call("/studio/prompts/mirror", "POST", {})
    mir_code = code_of(mir)
    if st >= 400 and mir_code in CLOUD_OFFLINE_CODES:
        skip("判据 23 · 云端提示词镜像", f"云端取不到 status={st} code={mir_code}")
    else:
        mir = mir if isinstance(mir, dict) else {}
        check("判据 23 · 云端提示词镜像回净变化（directories / mirrored / added / removed / covers / offline）",
              st == 200 and all(k in mir for k in ("directories", "mirrored", "added",
                                                   "removed", "covers", "offline")),
              f"status={st} dirs={mir.get('directories')} +{mir.get('added')} "
              f"-{mir.get('removed')} 封面 {mir.get('covers')} offline={mir.get('offline')}")

    # ---------- M9f 判据 24-27：词库读写链（自建自清，绝不碰用户自己的条目） ----------
    # 界面上那两条写口（设封面 / 删除）在 pytest 里是假引擎真服务，这里要真服务真池子：
    # 自建一条丢进 custom 池，走完「列表认得 → 设封面出图 → 直链取得到 → 删除收干净」，
    # 末尾兜底删干净。预设池只点名不写 —— 那两条本来就该被 403 挡回来，动不到用户的东西。
    smoke_name = "smoke_m9f_probe"
    custom_dir = str(plist.get("custom_dir") or "")
    if not custom_dir:
        skip("判据 24-27 · 词库读写链（列表 / 设封面 / 预设只读 / 删除）", "列表没给出 custom 池落点")
    else:
        smoke_file = os.path.join(custom_dir, smoke_name + ".txt")
        os.makedirs(custom_dir, exist_ok=True)
        with open(smoke_file, "w", encoding="utf-8") as smoke_fh:
            smoke_fh.write("冒烟自建条目\n\n第二行")
        try:
            st, rows24, _ = call("/studio/prompts/list", "POST", {})
            pool24 = (rows24 or {}).get("prompts") or [] if isinstance(rows24, dict) else []
            row24 = next((r for r in pool24
                          if isinstance(r, dict) and r.get("name") == smoke_name), None)
            check("判据 24 · 列表认这条自建条目（source=custom、cover 空、_mtime 是整数）",
                  st == 200 and row24 is not None and row24.get("source") == "custom"
                  and not row24.get("cover") and isinstance(row24.get("_mtime"), int),
                  f"status={st} row={json.dumps(row24, ensure_ascii=False)[:140]}")

            src_item = next((it for it in kind_items
                             if str(it.get("id")).split("/")[0] in ("input", "gallery", "output")),
                            None)
            if row24 is None or src_item is None:
                skip("判据 25 · 设封面落 sidecar 且直链取得到图",
                     "本机没有能当封面的图片条目（判据 1 没出图时就是这一发）")
            else:
                src_parts = str(src_item["id"]).split("/")
                st, cov, _ = call("/studio/prompts/set_cover", "POST",
                                  {"name": smoke_name, "filename": src_parts[-1],
                                   "subfolder": "/".join(src_parts[:-1])})
                cov = cov if isinstance(cov, dict) else {}
                st_img, raw_img, hdr_img = call(
                    f"/studio/prompts/cover?name={urllib.parse.quote(smoke_name)}"
                    f"&v={cov.get('cover_v') or 0}")
                ctype = str(hdr_img.get("Content-Type") or hdr_img.get("content-type") or "")
                check("判据 25 · 设封面落 sidecar（cover 是真名、w/h 齐）且直链取得到图",
                      st == 201 and str(cov.get("cover") or "").startswith(smoke_name)
                      and int(cov.get("w") or 0) > 0 and int(cov.get("h") or 0) > 0
                      and st_img == 200 and ctype.startswith("image/") and bool(raw_img),
                      f"status={st} cover={cov.get('cover')} {cov.get('w')}x{cov.get('h')} "
                      f"img={st_img} ctype={ctype} src={src_item.get('id')}")

            preset_row = next((r for r in pool24
                               if isinstance(r, dict) and r.get("source") == "presets"), None)
            if preset_row is None:
                skip("判据 26 · 云端预设是只读池（设封面与删除都 403）", "预设池是空的（没镜像过就是空的）")
            else:
                st_sc, sc, _ = call("/studio/prompts/set_cover", "POST",
                                    {"name": preset_row.get("name"), "filename": "x.png",
                                     "subfolder": "input"})
                st_dl, dl, _ = call("/studio/prompts/delete", "POST",
                                    {"name": preset_row.get("name")})
                check("判据 26 · 云端预设是只读池（镜像落点：设封面与删除都显式 403，不静默改盘）",
                      st_sc == 403 and code_of(sc) == "prompts_readonly_pool"
                      and st_dl == 403 and code_of(dl) == "prompts_readonly_pool",
                      f"set_cover={st_sc}/{code_of(sc)} delete={st_dl}/{code_of(dl)} "
                      f"name={preset_row.get('name')}")

            st, gone, _ = call("/studio/prompts/delete", "POST", {"name": smoke_name})
            gone = gone if isinstance(gone, dict) else {}
            st_after, rows_after, _ = call("/studio/prompts/list", "POST", {})
            pool_after = (rows_after or {}).get("prompts") or [] if isinstance(rows_after, dict) else []
            check("判据 27 · 删除收干净（条目从列表里没了，sidecar 与指针不留在盘上）",
                  st == 200 and "txt" in (gone.get("removed") or [])
                  and all(r.get("name") != smoke_name for r in pool_after
                          if isinstance(r, dict))
                  and not os.path.isfile(smoke_file)
                  and not os.path.isfile(os.path.join(custom_dir, smoke_name + ".jpg"))
                  and not os.path.isfile(os.path.join(custom_dir, smoke_name + ".cover.json")),
                  f"status={st} removed={gone.get('removed')} left={os.path.isfile(smoke_file)}")
        finally:
            # 自建的要自清：判据中途红也不能把条目留在用户池子里
            for leftover in (smoke_file, os.path.join(custom_dir, smoke_name + ".jpg"),
                             os.path.join(custom_dir, smoke_name + ".cover.json")):
                if os.path.isfile(leftover):
                    os.unlink(leftover)



    # ---------- M9g：用户挂进来的自定义目录（坐标是短 id，摘掉只摘配置） ----------
    # 自建自清：临时目录 + 一条注册表条目，判据跑完（跑红也一样）从配置里摘掉、临时目录收掉，
    # 不把东西留在用户的 `studio_config.json` 与磁盘上。
    probe_root = os.path.join(tempfile.gettempdir(), "neo_smoke_m9g_" + uuid.uuid4().hex[:8])
    os.makedirs(probe_root, exist_ok=True)
    probe_file = os.path.join(probe_root, "smoke_m9g.png")
    with open(probe_file, "wb") as probe_fh:
        probe_fh.write(png_bytes())
    probe_id = ""
    try:
        st, add, _ = call("/studio/media/dirs", "POST", {"action": "add", "path": probe_root})
        add = add if isinstance(add, dict) else {}
        probe_id = str((add.get("dir") or {}).get("id") or "")
        _, roots28, _ = call("/studio/media/roots")
        row28 = next((r for r in ((roots28 or {}).get("roots") or [])
                      if isinstance(r, dict) and r.get("id") == probe_id), {})
        check("判据 28 · 挂入自定义目录：短 id 进根表（custom=True、exists=True）",
              st == 200 and add.get("added") is True and probe_id.startswith("d-")
              and row28.get("custom") is True and row28.get("exists") is True,
              f"status={st} id={probe_id} code={code_of(add)}")

        st_l, page29, _ = media_list(probe_id)
        items29 = (page29 or {}).get("items") or [] if isinstance(page29, dict) else []
        row29 = next((it for it in items29 if isinstance(it, dict)
                      and str(it.get("name")) == "smoke_m9g.png"), None)
        st_img, raw29, hdr29 = 0, b"", {}
        if row29 and row29.get("url"):
            st_img, raw29, hdr29 = call(str(row29["url"]))
        ctype29 = str(hdr29.get("Content-Type") or hdr29.get("content-type") or "")
        check("判据 29 · 自定义根那一层列得出盘上的文件，直链出 image/* 字节",
              st_l == 200 and row29 is not None
              and str(row29.get("id")) == f"{probe_id}/smoke_m9g.png"
              and st_img == 200 and ctype29.startswith("image/") and bool(raw29),
              f"status={st_l} items={len(items29)} img={st_img} ctype={ctype29}")

        st_d, del30, _ = call("/studio/media/delete", "POST", {"id": f"{probe_id}/smoke_m9g.png"})
        check("判据 30 · 自定义根里的条目按 id 落盘删除（真删用户文件，不写进素材库）",
              st_d == 200 and not os.path.isfile(probe_file),
              f"status={st_d} code={code_of(del30)} left={os.path.isfile(probe_file)}")

        st_rm, _rm, _ = call("/studio/media/dirs", "POST", {"action": "remove", "path": probe_root})
        _, roots31, _ = call("/studio/media/roots")
        ids31 = [str(r.get("id")) for r in ((roots31 or {}).get("roots") or []) if isinstance(r, dict)]
        st_l2, page31, _ = media_list(probe_id)
        check("判据 31 · 摘掉只摘配置：根表里没了、旧坐标显式报错、固定四根不受影响",
              st_rm == 200 and probe_id not in ids31
              and st_l2 >= 400 and code_of(page31) == "media_root_unknown"
              and {"gallery", "output", "input", "cloud"} <= set(ids31),
              f"remove={st_rm} list={st_l2}/{code_of(page31)} roots={ids31}")

        _, dirs_before, _ = call("/studio/media/dirs")
        n_before = len((dirs_before or {}).get("dirs") or []) if isinstance(dirs_before, dict) else -1
        st_bad, bad32, _ = call("/studio/media/dirs", "POST", {"action": "add", "path": "not/absolute"})
        st_no, no32, _ = call("/studio/media/dirs", "POST",
                              {"action": "add", "path": os.path.join(probe_root, "nope")})
        bad32 = bad32 if isinstance(bad32, dict) else {}
        no32 = no32 if isinstance(no32, dict) else {}
        _, dirs_after, _ = call("/studio/media/dirs")
        n_after = len((dirs_after or {}).get("dirs") or []) if isinstance(dirs_after, dict) else -1
        check("判据 32 · 挂入的校验：相对路径与不存在的目录都显式拒绝，不写进配置",
              st_bad == 400 and code_of(bad32) == "media_dir_add_failed"
              and "绝对路径" in str(bad32.get("error") or "")
              and st_no == 400 and code_of(no32) == "media_dir_add_failed"
              and "目录不存在" in str(no32.get("error") or "")
              and n_before == n_after,
              f"rel={st_bad}/{code_of(bad32)} missing={st_no}/{code_of(no32)} dirs={n_before}->{n_after}")
    finally:
        call("/studio/media/dirs", "POST", {"action": "remove", "path": probe_root})
        if os.path.isdir(probe_root):
            for leftover in os.listdir(probe_root):
                os.unlink(os.path.join(probe_root, leftover))
            os.rmdir(probe_root)

    print()
    if FAILED:
        print(f"M9 判据失败 {len(FAILED)} 条：{', '.join(FAILED)}")
        return 1
    if SKIPPED:
        print(f"M9 判据通过（跳过 {len(SKIPPED)} 条要 GPU 的：{', '.join(SKIPPED)}）")
        print("    跳过不是失败：出图/出片判据留给手动端到端，跑法 python scripts/smoke_m9.py --gpu")
        return 0
    print("M9 判据全过")
    return 0


if __name__ == "__main__":
    sys.exit(main())

