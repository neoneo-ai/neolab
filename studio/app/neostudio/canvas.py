"""画布后端：画布数据落 `data/canvas/`，服务只做文件读写。

一张画布一个 `<id>.json`，`index.json` 是**可删的缓存** —— 删掉只从文件重建（`_index_list`
会把索引没记上的画布文件补回列表）。一次保存写整份画布（节点 + 连线 + 视口 + 背景），
读侧容忍缺字段与未知键：页面与后端版本不同步时旧文件照样打得开。

移植自源端 `studio/canvas.py`（349 行）。形状、上限、锁口径逐条照搬。改动两处：
1. 读写走 `fsutil`（BOM 容错 + 原子写 + id 守门）。
2. `upload` 不再向 ComfyUI 的输入目录 API 要落点（隔离禁项，`docs/isolation.md`），改写进
   `paths.input_root()`，落盘名走 `fsutil.drop_name` + `unique_path`（同名追加序号）。

删除只有 UI 上那一条单条路由：`canvas/` 下全是用户铺的东西，没有整目录清的动作。
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from pathlib import Path

from aiohttp import web

from neostudio import fsutil, paths

logger = logging.getLogger(__name__)

# 一张画布的量级上限：画布页 MVP 没有 LOD 与虚拟化，超出去是页面自己画不动了，
# 后端在写入这一层挡掉，不让一份写不完的 JSON 留在数据根里。
MAX_NODES = 400
MAX_CONNECTIONS = 800
TITLE_MAX = 120
# 拖进画布的素材体积上限：与源端同一条（`canvas.py:41`）。aiohttp 侧的请求体上限在
# service.py 装配时按同值设，接口先到不会让 transport 先截断。
MAX_UPLOAD_BYTES = 48 * 1024 * 1024
STEM_MAX = 64
VIEWPORT_K_MIN, VIEWPORT_K_MAX = 0.05, 5.0
BACKGROUND_MODES = ("dots", "lines", "blank")
DEFAULT_BACKGROUND = "dots"

routes = web.RouteTableDef()
# 页面是「改一下就存一次」的写法，两次保存可能在同一轮网络请求里撞上来：
# 写入走 tmp + os.replace，画布文件与索引要在同一把锁里换完，否则索引里的 updated
# 会指着一份已经被后一轮覆盖掉的文件。
_canvas_lock = threading.Lock()


def _project_path(project_id: str) -> Path | None:
    pid = fsutil.safe_id(project_id)
    return paths.canvas_dir() / f"{pid}.json" if pid else None


def _index_path() -> Path:
    return paths.canvas_dir() / "index.json"


def _clean_node(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    nid = str(raw.get("id") or "").strip()
    if not nid:
        return None
    return {
        "id": nid[:64],
        # 类型原样存：后端认不全前端那几张面（gen / video / recipe），在这一层挡下来就是
        # 画布一重开、生成节点变成提示词节点；旧页面认不出的类型自己回落到正文面。
        "type": str(raw.get("type") or "text").strip()[:64] or "text",
        "title": str(raw.get("title") or "")[:TITLE_MAX],
        "position": {"x": fsutil.num((raw.get("position") or {}).get("x"), 0.0),
                     "y": fsutil.num((raw.get("position") or {}).get("y"), 0.0)},
        "width": max(1.0, fsutil.num(raw.get("width"), 340.0)),
        "height": max(1.0, fsutil.num(raw.get("height"), 240.0)),
        "metadata": raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {},
    }


def _clean_connection(raw, node_ids: set) -> dict | None:
    if not isinstance(raw, dict):
        return None
    src, dst = str(raw.get("fromNodeId") or ""), str(raw.get("toNodeId") or "")
    # 端点已经不在了的连线与自己连自己：画不出路径，留着页面每帧都要为它算一次空值。
    if not src or not dst or src == dst or src not in node_ids or dst not in node_ids:
        return None
    return {"id": str(raw.get("id") or f"conn-{src}-{dst}")[:64],
            "fromNodeId": src, "toNodeId": dst}


def _clean_project(payload: dict) -> dict:
    """页面交来的整份画布归一化：缺字段回默认值，未知键整份忽略。"""
    nodes = []
    for item in (payload.get("nodes") or [])[:MAX_NODES]:
        node = _clean_node(item)
        if node:
            nodes.append(node)
    node_ids = {node["id"] for node in nodes}
    connections = []
    for item in (payload.get("connections") or [])[:MAX_CONNECTIONS]:
        conn = _clean_connection(item, node_ids)
        if conn:
            connections.append(conn)
    viewport = payload.get("viewport") if isinstance(payload.get("viewport"), dict) else {}
    return {
        "nodes": nodes,
        "connections": connections,
        "viewport": {"x": fsutil.num(viewport.get("x"), 0.0),
                     "y": fsutil.num(viewport.get("y"), 0.0),
                     "k": fsutil.clamp(fsutil.num(viewport.get("k"), 1.0),
                                        VIEWPORT_K_MIN, VIEWPORT_K_MAX)},
        "background_mode": payload.get("background_mode")
                           if payload.get("background_mode") in BACKGROUND_MODES else DEFAULT_BACKGROUND,
    }



def _index_list() -> list:
    """索引条目 + 索引没记上的画布文件：index.json 是可删的缓存，删掉只从文件重建。"""
    entries, known = [], set()
    raw = fsutil.read_json(_index_path(), "canvas index")
    for item in (raw or {}).get("projects") or []:
        if not isinstance(item, dict):
            continue
        pid = fsutil.safe_id(item.get("id"))
        if not pid or pid in known:
            continue
        known.add(pid)
        entries.append({"id": pid, "title": str(item.get("title") or "")[:TITLE_MAX],
                        "updated": fsutil.num(item.get("updated"), 0.0)})
    directory = paths.canvas_dir()
    try:
        files = sorted(directory.glob("*.json")) if directory.is_dir() else []
    except OSError:
        files = []
    for path in files:
        pid = fsutil.safe_id(path.stem)
        if not pid or path.stem == "index" or pid in known:
            continue
        data = fsutil.read_json(path, "canvas")
        if not data:
            continue
        entries.append({"id": pid, "title": str(data.get("title") or pid)[:TITLE_MAX],
                        "updated": fsutil.num(data.get("updated"), 0.0)})
    entries.sort(key=lambda e: e["updated"], reverse=True)
    return entries


def _index_touch(entries, project_id: str, title: str, updated: float) -> list:
    """索引里这一条换新：索引被删过的画布从这条回到列表上。"""
    out = [e for e in entries if e["id"] != project_id]
    out.append({"id": project_id, "title": title, "updated": updated})
    out.sort(key=lambda e: e["updated"], reverse=True)
    return out


def _fail(text: str, status: int = 400, code: str = "canvas_bad_request") -> web.Response:
    return web.json_response({"success": False, "code": code, "error": text}, status=status)


@routes.get("/studio/canvas/list")
async def canvas_list(request):
    """画布列表：只报文件还在的那几条，文件没了的条目不往用户面前递。"""
    projects = [e for e in _index_list()
                if _project_path(e["id"]) and _project_path(e["id"]).exists()]
    return web.json_response({"success": True, "projects": projects})


@routes.get("/studio/canvas/project")
async def canvas_project(request):
    """读一张画布：缺视口与连线时回默认值，页面拿到的一定是写得动的形状。"""
    path = _project_path(request.rel_url.query.get("id", ""))
    if not path:
        return _fail("id 不合法", code="canvas_id_invalid")
    data = fsutil.read_json(path, "canvas")
    if not data:
        return _fail("画布不存在或已损坏", 404, "canvas_not_found")
    project = _clean_project(data)
    project["id"] = path.stem
    project["title"] = str(data.get("title") or path.stem)[:TITLE_MAX]
    project["updated"] = fsutil.num(data.get("updated"), 0.0)
    return web.json_response({"success": True, "project": project})


@routes.post("/studio/canvas/project")
async def canvas_save(request):
    """保存一张画布：没有 id 就是新建，回来的 id 页面拿去接着改。"""
    try:
        payload = await request.json()
    except Exception:
        return _fail("请求体不是 JSON", code="canvas_body_invalid")
    if not isinstance(payload, dict):
        return _fail("请求体不是对象", code="canvas_body_invalid")
    project_id = str(payload.get("id") or "").strip()
    title = str(payload.get("title") or "").strip()[:TITLE_MAX]
    with _canvas_lock:
        if not project_id:
            project_id = f"canvas-{int(time.time() * 1000):x}"   # 新建：时间戳就是 id
        path = _project_path(project_id)
        if not path:
            return _fail("id 不合法", code="canvas_id_invalid")
        if not title and path.exists():
            title = str((fsutil.read_json(path, "canvas") or {}).get("title") or "")[:TITLE_MAX]
        title = title or "未命名画布"
        updated = time.time()
        fsutil.write_json_atomic(path, {"id": project_id, "title": title, "updated": updated,
                                        **_clean_project(payload)})
        fsutil.write_json_atomic(_index_path(),
                                 {"version": 1,
                                  "projects": _index_touch(_index_list(), project_id, title, updated)})
    return web.json_response({"success": True, "id": project_id, "title": title, "updated": updated})


@routes.post("/studio/canvas/rename")
async def canvas_rename(request):
    """重命名：画布文件里的标题与索引里那一条一起换，列表与文件才是同一个名字。"""
    try:
        payload = await request.json()
    except Exception:
        return _fail("请求体不是 JSON", code="canvas_body_invalid")
    path = _project_path(str((payload or {}).get("id") or ""))
    title = str((payload or {}).get("title") or "").strip()[:TITLE_MAX]
    if not path:
        return _fail("id 不合法", code="canvas_id_invalid")
    if not title:
        return _fail("名字不能为空", code="canvas_title_empty")
    with _canvas_lock:
        data = fsutil.read_json(path, "canvas")
        if not data:
            return _fail("画布不存在", 404, "canvas_not_found")
        data["title"] = title
        data["updated"] = time.time()
        fsutil.write_json_atomic(path, data)
        fsutil.write_json_atomic(_index_path(),
                                 {"version": 1,
                                  "projects": _index_touch(_index_list(), path.stem, title, data["updated"])})
    return web.json_response({"success": True, "id": path.stem, "title": title})


@routes.post("/studio/canvas/delete")
async def canvas_delete(request):
    """删一张画布：UI 上一次只删当前这一张，canvas/ 下别人的画布一张都不碰。"""
    try:
        payload = await request.json()
    except Exception:
        return _fail("请求体不是 JSON", code="canvas_body_invalid")
    path = _project_path(str((payload or {}).get("id") or ""))
    if not path:
        return _fail("id 不合法", code="canvas_id_invalid")
    with _canvas_lock:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            return _fail(f"删除失败：{exc}", 500, "canvas_delete_failed")
        fsutil.write_json_atomic(_index_path(),
                                 {"version": 1,
                                  "projects": [e for e in _index_list() if e["id"] != path.stem]})
    return web.json_response({"success": True, "id": path.stem})


@routes.post("/studio/canvas/upload")
async def canvas_upload(request):
    """拖进画布的素材落进输入目录：一次请求一个文件，交回的是落盘后的文件名。

    写一份文件不跑队列、不吃显存 —— 引擎在不在跑与这一放无关。画布上的预览走
    `/engine/inputs/{name}`，节点存的就是这里交回的名字。
    """
    stem, ext = fsutil.drop_name(request.rel_url.query.get("name", ""), STEM_MAX)
    if not ext:
        return _fail("拖进来的文件名不合法，或画布不收这个扩展名",
                     code="canvas_drop_type_unsupported")
    if (request.content_length or 0) > MAX_UPLOAD_BYTES:
        return _fail(f"文件超过 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB", 413, "canvas_upload_too_large")
    body = await request.read()
    if not body:
        return _fail("请求体为空", code="canvas_upload_empty")
    dest = await asyncio.to_thread(fsutil.unique_path, paths.input_root(), stem, ext)
    await asyncio.to_thread(dest.write_bytes, body)
    return web.json_response({"success": True, "filename": dest.name,
                              "subfolder": "", "path": str(dest)}, status=201)

