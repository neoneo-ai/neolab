"""Web 模式端到端冒烟：真引擎服务上打全部应用层路由。

用法：先起服务
  node host\\dist\\host.js --port 8765 --no-handoff   （studio/ 下跑；host/ 先 npm install + npm run build，见 scripts/dev-web.ps1）
再跑本脚本：python scripts/smoke_web.py
"""
import json
import os
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib

# 基址可覆盖：默认打桌面端常驻的 8765；带参数就能打一次性起的临时服务
# （迁移层冒烟要在干净数据根上跑，不污染桌面端的真实数据目录）。
BASE = (sys.argv[1] if len(sys.argv) > 1
        else os.environ.get("NEO_SMOKE_BASE") or "http://127.0.0.1:8765").rstrip("/")
FAILED = []


def call(path, method="GET", payload=None, body=None, ctype="application/json"):
    data = json.dumps(payload).encode("utf-8") if payload is not None else body
    req = urllib.request.Request(BASE + path, data=data, method=method)
    req.add_header("Content-Type", ctype)
    try:
        with urllib.request.urlopen(req, timeout=60) as res:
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


def code_of(body) -> str:
    """把错误码从两种 body 形状里挖出来：引擎侧 `{"error":{"code":…}}`，studio 侧顶层 `{"code":…}`。"""
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            return str(err.get("code") or "")
        return str(body.get("code") or "")
    return ""


def png_bytes() -> bytes:
    """纯 stdlib 出一张 4x4 的合法 PNG（冒烟用参考图）。"""
    w = h = 4
    raw = b"".join(b"\x00" + bytes([40, 90, 200] * w) for _ in range(h))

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


def main() -> int:
    print("== Web 模式端到端冒烟 ==")

    status, body, _ = call("/engine/health")
    if status == 0:
        # 服务不可达是离线信号，不是判据失败：干净退出，不给一屏 traceback
        print(f"  SKIP  服务不可达：{code_of(body)} {str(body)[:120]}")
        print("        先起服务再跑本脚本（node host\\dist\\host.js --port 8765 --no-handoff）")
        return 2
    check("GET /engine/health 200 + ok + cuda",
          status == 200 and body.get("ok") is True and body.get("cuda") is True,
          f"device={body.get('device')} vram={body.get('vram_free_mib')}MiB")

    status, body, _ = call("/engine/manifest")
    check("GET /engine/manifest 契约键齐",
          status == 200 and {"families", "capabilities", "request_fields",
                             "video_request_fields", "ref_limits"} <= set(body),
          f"families={list(body.get('families', {}))}")

    status, body, headers = call("/")
    # HTTP 头名大小写不敏感（RFC 9110）：Fastify 线上发小写，判据不能钉死 "Cache-Control" 的写法。
    cache_control = {k.lower(): v for k, v in headers.items()}.get("cache-control", "")
    check("GET / 静态首页 200 + no-store",
          status == 200 and cache_control == "no-store",
          f"bytes={len(body)}")

    status, body, _ = call("/startup.html")
    check("GET /startup.html 200（桌面启动页随前端一起构建）", status == 200)

    status, body, _ = call("/studio/info")
    check("GET /studio/info engine_ready",
          status == 200 and body.get("engine_ready") is True,
          f"engine={body.get('engine_version')} model_root={body.get('model_root')}")

    status, body, _ = call("/studio/settings")
    check("GET /studio/settings 默认档",
          status == 200 and body.get("listen") == "loopback",
          f"port={body.get('port')} theme={body.get('theme')}")

    status, body, _ = call("/studio/settings", "POST", {"theme": "light"})
    check("POST /studio/settings 合并落盘",
          status == 200 and body["settings"]["theme"] == "light")

    status, body, _ = call("/studio/settings", "POST", {"evil": 1})
    check("POST /studio/settings 未知键显式拒绝",
          status == 400 and body["error"]["code"] == "settings_field_unknown")

    status, body, _ = call("/studio/settings", "POST", {"theme": "dark"})
    check("POST /studio/settings 主题回写", body["settings"]["theme"] == "dark")

    status, body, _ = call("/studio/pair")
    # 配对链接（pair_base）是一次性令牌的入口，本身不带长期 token；长期握手 token 在直链上。
    check("GET /studio/pair 直链带令牌 + 出码基址可拼令牌",
          status == 200 and "neo_token=" in body.get("direct_url", "")
          and body.get("pair_base", "").endswith("/pair"),
          f"listen={body.get('listen')} pair_base={body.get('pair_base')}")

    blob, ctype = multipart("ref_smoke.png", png_bytes())
    status, body, _ = call("/engine/uploads", "POST", body=blob, ctype=ctype)
    check("POST /engine/uploads 201 + 落盘路径",
          status == 201 and body.get("kind") == "image",
          f"name={body.get('name')}")
    uploaded = body.get("name", "")

    status, body, _ = call("/studio/outputs")
    check("GET /studio/outputs 列到刚上传的素材",
          status == 200 and any(u["name"] == uploaded for u in body.get("uploads", [])),
          f"uploads={len(body.get('uploads', []))}")

    blob, ctype = multipart("evil.exe", b"MZ\x90\x00")
    status, body, _ = call("/engine/uploads", "POST", body=blob, ctype=ctype)
    check("POST /engine/uploads 非白名单类型显式拒绝",
          status == 400 and body["error"]["code"] == "upload_type_unsupported")

    status, body, _ = call("/engine/files/nope.png")
    check("GET /engine/files/{missing} 404 file_not_found",
          status == 404 and body["error"]["code"] == "file_not_found")

    status, body, _ = call("/engine/files/%2e%2e%2f%2e%2e%2fwin.ini")
    check("GET /engine/files 越界路径显式拒绝",
          status in (403, 404) and body["error"]["code"] in ("path_forbidden", "not_found"),
          f"code={body['error']['code']}")

    status, body, _ = call("/engine/jobs/nope/events")
    check("GET /engine/jobs/{unknown}/events 走 HTTP 错误不是流",
          status == 404 and body["error"]["code"] == "job_not_found")

    status, body, _ = call("/engine/image/generate", "POST", {"prompt": "x", "nope": 1})
    check("POST /engine/image/generate 未知字段显式拒绝",
          status == 400 and body["error"]["code"] == "request_field_unknown")

    status, body, _ = call("/engine/image/generate", "POST",
                           {"prompt": "x", "family": "minimax_h3"})
    check("POST /engine/image/generate 视频家族出图 = capability_unsupported",
          status == 400 and body["error"]["code"] == "capability_unsupported",
          f"msg={body['error']['message'][:36]}")

    # --- M6 迁移层：/studio/* 文件层路由（不依赖引擎就绪） ---
    status, body, _ = call("/studio/caps")
    check("GET /studio/caps 能力闸门带自述",
          status == 200 and body.get("engine_ready") is True
          and "qwen21" in body.get("image_families", {})
          and body.get("notes"),
          f"frames_grid={body.get('frames_grid')}")

    status, body, _ = call("/studio/home/layout")
    check("GET /studio/home/layout 缺文件回落空版式",
          status == 200 and body.get("cols") == 0 and body.get("custom") == [])
    status, body, _ = call("/studio/home/layout", "POST",
                           {"cols": 3, "custom": [{"id": "c1", "title": "卡", "target": "url",
                                                   "url": "javascript:alert(1)"}]})
    check("POST /studio/home/layout 归一化落盘",
          status == 200 and body["layout"]["cols"] == 3
          and body["layout"]["custom"][0]["url"] == "",
          f"custom={body['layout']['custom']}")
    status, body, _ = call("/studio/home/layout/reset", "POST", {})
    check("POST /studio/home/layout/reset 回默认版式",
          status == 200 and body["layout"]["custom"] == [])

    # --- 生成预设库（gen_presets.json，与首页卡预设两库并存）---
    status, body, _ = call("/studio/gen/presets")
    check("GET /studio/gen/presets 缺文件回空表",
          status == 200 and body.get("presets") == [])
    status, body, _ = call("/studio/gen/presets", "POST",
                            {"name": "冒烟预设", "page": "image", "seed": {"family": "qwen21", "steps": 8}})
    pid = body.get("preset", {}).get("id", "") if isinstance(body, dict) and status == 200 else ""
    check("POST /studio/gen/presets 落盘 + 回 id（slug + 时间戳）",
          status == 200 and pid.startswith("preset_"), f"id={pid}")
    status, body, _ = call("/studio/gen/presets", "POST",
                            {"name": "x", "page": "image", "seed": {"steps": 999}})
    check("POST /studio/gen/presets 越界 seed 显式拒绝（不夹逼）",
          status == 400 and body.get("code") == "preset_seed_invalid")
    status, body, _ = call(f"/studio/gen/presets/{pid}", "DELETE")
    check("DELETE /studio/gen/presets/{id} 单条删除", status == 200 and body.get("ok") is True)
    status, body, _ = call(f"/studio/gen/presets/{pid}", "DELETE")
    check("DELETE /studio/gen/presets/{missing} 404 显式码",
          status == 404 and body.get("code") == "preset_not_found")
    status, body, _ = call("/studio/models/fit?family=qwen21")
    check("GET /studio/models/fit 回 verdict 四态 + source 明账",
          status == 200 and body.get("verdict") in ("fits", "may_run_slower", "won't_fit", "unknown"),
          f"verdict={body.get('verdict')} source={body.get('source')}")

    status, body, _ = call("/studio/canvas/project", "POST",
                           {"title": "冒书画布", "nodes": [{"id": "n1", "type": "gen"}],
                            "viewport": {"x": 1, "y": 2, "k": 99}})
    canvas_id = body.get("id", "")
    check("POST /studio/canvas/project 新建 + 视口钳制",
          status == 200 and canvas_id.startswith("canvas-"), f"id={canvas_id}")
    status, body, _ = call(f"/studio/canvas/project?id={canvas_id}")
    check("GET /studio/canvas/project 读回钳制后的视口",
          status == 200 and body["project"]["viewport"]["k"] == 5.0,
          f"viewport={body['project']['viewport']}")
    status, body, _ = call("/studio/canvas/project?id=..%2fevil")
    check("GET /studio/canvas/project 非法 id 显式拒绝",
          status == 400 and body["code"] == "canvas_id_invalid")
    status, body, _ = call("/studio/canvas/delete", "POST", {"id": canvas_id})
    check("POST /studio/canvas/delete 单条删除", status == 200)

    status, body, _ = call("/studio/media/roots")
    roots = ([r.get("id") for r in (body.get("roots") or []) if isinstance(r, dict)]
             if status == 200 else [])
    check("GET /studio/media/roots 四棵根（gallery / output / input / cloud）",
          roots == ["gallery", "output", "input", "cloud"], f"roots={roots}")
    status, body, _ = call("/studio/media/list?id=input")
    items = (body.get("items") or []) if status == 200 else []
    row = next((i for i in items if isinstance(i, dict) and i.get("name") == uploaded), None)
    check("GET /studio/media/list?id=input 列到上传素材（行带齐 id / url / src / kind）",
          status == 200 and bool(row) and all(k in row for k in ("id", "url", "src", "kind")),
          f"status={status} items={len(items)}")
    if row:
        status, body, _ = call(f"/studio/media/asset?id={urllib.parse.quote(str(row['id']))}&mode=thumb")
        check("GET /studio/media/asset?mode=thumb 出 JPEG",
              status == 200 and isinstance(body, bytes) and body[:2] == b"\xff\xd8",
              f"status={status} bytes={len(body) if isinstance(body, bytes) else body}")
    status, body, _ = call(f"/studio/media/asset?id={urllib.parse.quote(str(row['id']))}" if row
                           else "/studio/media/asset?id=input/x.png")
    check("GET /studio/media/asset 不给 mode 显式拒绝（不给「默认是啥」留猜的机会）",
          status >= 400 and code_of(body) == "media_mode_required",
          f"status={status} code={code_of(body)}")
    status, body, _ = call("/studio/media/asset?id=%2e%2e%2f%2e%2e%2fwin.ini&mode=file")
    check("GET /studio/media/asset 越界 id 显式拒绝",
          status >= 400 and bool(code_of(body)),
          f"status={status} code={code_of(body)}")

    status, body, _ = call("/studio/recipes/list", "POST", {})
    check("POST /studio/recipes/list 通", status == 200 and "recipes" in body)
    status, body, _ = call("/studio/recipes/save", "POST",
                           {"name": "冒配方", "segments": [{"prompt": "x", "duration_sec": 99999}]})
    check("POST /studio/recipes/save 时长钳进边界",
          status == 200 and body["recipe"]["segments"][0]["duration_sec"] == 3600)
    status, body, _ = call("/studio/recipes/delete", "POST", {"name": "冒配方"})
    check("POST /studio/recipes/delete 通", status == 200)

    status, body, _ = call("/studio/prompts/list", "POST", {})
    check("POST /studio/prompts/list 通", status == 200 and "prompts" in body)
    status, body, _ = call("/studio/prompts/load", "POST", {"name": "../../evil"})
    check("POST /studio/prompts/load 穿越名显式拒绝",
          status == 404 and body["code"] == "prompts_not_found")

    print("\n结果：" + ("全部通过" if not FAILED else f"{len(FAILED)} 项失败 -> {FAILED}"))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())

