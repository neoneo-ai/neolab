"""pose.py — 3D 姿势页后端（M13）：姿势包伺服 + 本机姿势存档 + 导出进素材库。

姿势页本体是 `3d-pose-art` 的 vite 产物（three.js SPA，Apache-2.0，两具 CC0 素体），
Neo-Studio 不复刻那份运行时，只做三件事：

1. **伺服**：`/pose-dist/*`、`/models/*` 与 `/pose-lib/*` 三级落点（姿势包：数据根那份全量产物
   优先，随包副本兜底；库：只有数据根那一级，全程只读）。
   产物是 `base: './'` 的相对 import，入口页必须挂在有目录深度的前缀下（`/pose-dist/index.html`），
   挂在根路径上它自己去拼 `assets/…` 就会打到前端 SPA 兜底那条路。
2. **本机姿势存档**：`data/pose/scenes/<姿势名>.json` —— 一份是一整场（素体 + 道具 + 相机），
   由姿势页经桥序列化交回。
3. **导出**：画布截图与 ControlNet 图组落进素材库根的 `Pose/` 目录，素材库直接浏览得到，
   控制图再经「送进编辑页」那条交接进姿势模式。

桥的契约（消息名 / 能力位）由 `/studio/pose/status` 下发，宿主、姿势页、后端测试三处同名 ——
名单在参考端 `studio/pose.py` 钉着，这里逐字同名，姿势包换了构建也不用改宿主。

不迁的两条腿（参考端有、这一版没有）：云端姿势库（pose_cloud）、照片→3D 的网格引擎。
两条都在姿势页自己那侧没有入口，宿主这边不出空控件。随包姿势库（pose-lib）已迁：
`/pose-lib/*` 只读伺服 `<数据根>/pose/lib`，「姿势库」弹窗的预设卡片就是它。
"""
from __future__ import annotations

import base64
import binascii
import json
import logging
import re
import time
from pathlib import Path

from aiohttp import web

from neostudio import files, fsutil, paths

logger = logging.getLogger(__name__)

# 前缀：姿势包挂在 /pose-dist，产物里写死的模型绝对路径挂在上一级（与参考端同名）。
# 库的前缀名与姿势仓库自己那条 `/pose-lib/` 同名：库条目的 preview 路径与 entry.path 原样拼地址。
DIST_PREFIX = "/pose-dist"
MODELS_PREFIX = "/models"
LIB_PREFIX = "/pose-lib"
API = "/studio/pose"
EXPORT_DIRNAME = "Pose"      # 素材库根里的一级目录名（前端坐标 Pose/<文件>）

MAX_SCENE_BYTES = 8 * 1024 * 1024      # 一份场景 JSON 的封顶
MAX_IMAGE_BYTES = 8 * 1024 * 1024      # 一张导出图的封顶
MAX_SET_FILES = 12                     # 一次图组的张数（与前端常量同值）
MAX_SET_BYTES = 48 * 1024 * 1024       # 一次图组的总体积
SCENES_LIMIT = 500                     # 状态里回报的本机存档条数上限

# 姿势名直接当落盘文件名：Windows 不吃冒号与尖括号，`..` 与斜杠在入口就挡掉。
SCENE_NAME_RE = re.compile(r"^[^<>:\"/\\|?*\x00-\x1f]{1,64}$")

# 桥的能力位（姿势页按这一张表决定哪套控件可用）：键位与参考端 `studio/pose.py` 的 BRIDGE_CAPS
# 逐字同名，hostUi 照参考端给 True —— 「宿主自带控件面板，页面收起自己的 demo 控件」：
# 两条透明工具条（姿势库 / 角色与外观 / 道具 ｜ 保存姿势 / 导出图组 / 画布状态）就是这一页的界面。
# photo3d / mesh / pano 是姿势仓库 dev/preview 才挂载的 Python sidecar，桌面端起不动（参考端同口径）。
BRIDGE_CAPS = {
    "pose": True,
    "timeline": True,
    "export": True,
    "scene": True,
    "photo3d": False,
    "mesh": False,
    "pano": False,
    "body_import": True,
    "lib_write": False,
    "hostUi": True,
}
BRIDGE_MESSAGES = (
    "pose:ready", "pose:state", "pose:theme", "pose:call",
    "pose:export-image", "pose:save-scene", "pose:open-scene",
)

# 产物里那批扩展名 aiohttp 的 mimetypes 认不全（.wasm 发成 application/octet-stream 时
# Chrome 拒绝执行，three.js 的 draco/basis 解码器就是 wasm）。
EXT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".wasm": "application/wasm",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".ktx2": "image/ktx2",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".bin": "application/octet-stream",
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}

# 宿主注入入口页的那一小片：页面在 iframe 里吃满整页，body 的滚动条与白底是宿主不要的。
HOST_PAGE_CSS = """
<style id="neo-pose-host-css">
  html, body { margin: 0; padding: 0; height: 100%; overflow: hidden; background: #10141c; }
  #app, #root, .app, .app-root { height: 100%; }
</style>
"""


def _fail(text: str, status: int = 400, code: str = "pose_bad_request") -> web.Response:
    return web.json_response({"success": False, "code": code, "error": text}, status=status)


def dist_root() -> Path | None:
    """当前生效的姿势包目录（两级落点里先命中的那份）。"""
    return paths.pose_dist_dir()


def dist_source(root: Path | None) -> str:
    """这一份产物来自哪一级：数据根（同步脚本灌的）/ 随包副本 / 没有。"""
    if root is None:
        return ""
    return "data" if root.resolve() == (paths.pose_dir() / "dist").resolve() else "package"


def is_installed() -> bool:
    """姿势包在不在（能力闸门 `caps.features.pose_3d` 的唯一判据，不发网络请求）。"""
    return dist_root() is not None


def models_present(root: Path | None) -> bool:
    """素体在不在：入口页在而 `models/` 空的安装，页面出画布但挂不出人。"""
    if root is None:
        return False
    models = root / "models"
    return models.is_dir() and any(models.glob("*.glb"))


def _serve_from(root: Path | None, prefix: str, raw: str, label: str) -> web.StreamResponse:
    """前缀内的一份文件：越界与缺件都是显式错误，绝不回一片空白页。"""
    if root is None:
        return _fail(
            f"姿势包未安装：{paths.pose_dir()} / {paths.packaged_pose_dir()} 两级的 index.html 都不在",
            503, "pose_dist_missing")
    try:
        target = files.resolve_in(root, raw, label)
    except files.FileError as exc:
        return _fail(exc.message, 403 if exc.code == "path_forbidden" else 404, exc.code)
    ctype = EXT_TYPES.get(target.suffix.lower())
    if ctype is None:
        return _fail(f"姿势包不伺服这一类文件：{target.suffix}", 415, "pose_type_unsupported")
    if target.name == "index.html":
        # 入口页注入宿主样式：产物自带的那套布局不动，只把 body 的滚动与白底收掉。
        try:
            page = target.read_text(encoding="utf-8")
        except OSError as exc:
            return _fail(f"入口页读不到：{exc}", 500, "pose_dist_unreadable")
        injected = page.replace("</head>", f"{HOST_PAGE_CSS}</head>", 1) if "</head>" in page else page
        resp = web.Response(text=injected, content_type="text/html", charset="utf-8")
        resp.headers["Cache-Control"] = "no-cache"
        return resp
    resp = web.FileResponse(target)
    resp.headers["Content-Type"] = ctype
    # 带 hash 的构建产物（assets/index-<hash>.js）永不变，长缓存；模型与入口页每次问一次。
    resp.headers["Cache-Control"] = (
        "public, max-age=31536000, immutable" if "assets/" in target.as_posix() else "no-cache")
    return resp


routes = web.RouteTableDef()
# 静态伺服单独一张表：service.py 把它挂在 `/` 兜底之前、`/studio/*` 之后（前缀撞上兜底就是 SPA 页面）。
static_routes = web.RouteTableDef()


@static_routes.get(f"{DIST_PREFIX}/{{path:.*}}")
async def serve_dist(request: web.Request) -> web.StreamResponse:
    raw = request.match_info.get("path", "").lstrip("/")
    return _serve_from(dist_root(), DIST_PREFIX, raw or "index.html", "姿势包文件")


@static_routes.get(f"{MODELS_PREFIX}/{{path:.*}}")
async def serve_models(request: web.Request) -> web.StreamResponse:
    """产物里写死的 `/models/…` 绝对路径：素体 GLB 与道具注册表都从这一级取。"""
    raw = request.match_info.get("path", "").lstrip("/")
    root = dist_root()
    return _serve_from((root / "models") if root is not None else None,
                       MODELS_PREFIX, raw, "姿势模型")


def lib_root() -> Path | None:
    """随包姿势库目录：`<数据根>/pose/lib` 里有 `index.json` 才算同步过（弹窗据此出同步指引）。"""
    root = paths.pose_lib_dir()
    return root if (root / "index.json").is_file() else None


def lib_entries() -> int:
    """库里的条数：读 `index.json` 的 `count`，读不成给 0（缺库与坏索引同一档）。"""
    root = lib_root()
    if root is None:
        return 0
    try:
        data = json.loads((root / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    count = data.get("count") if isinstance(data, dict) else None
    if isinstance(count, int) and count >= 0:
        return count
    entries = data.get("entries") if isinstance(data, dict) else None
    return len(entries) if isinstance(entries, list) else 0


@static_routes.get(f"{LIB_PREFIX}/{{path:.*}}")
async def serve_lib(request: web.Request) -> web.StreamResponse:
    """随包姿势库的只读伺服：库条目的场景 JSON 与预览图都从这一级取。

    未同步时整条前缀回 404 —— 弹窗先看 `/studio/pose/status` 的 `lib_installed` 出同步指引，
    不会把 404 当「库里没有姿势」显示成空浏览器。
    """
    root = lib_root()
    if root is None:
        return _fail(
            f"姿势库未同步：{paths.pose_lib_dir()} 里没有 index.json。"
            "跑 tools\\sync_pose_lib.ps1 -Source <3d-pose-art 仓库根>。",
            404, "pose_lib_missing")
    raw = request.match_info.get("path", "").lstrip("/")
    return _serve_from(root, LIB_PREFIX, raw or "index.json", "姿势库文件")



def _scene_names(limit: int = SCENES_LIMIT) -> list:
    """本机姿势存档的名字（按名排序）：只认 `.json`，`.tmp` 那种半成品不算一条。"""
    directory = paths.pose_scenes_dir()
    if not directory.is_dir():
        return []
    names = [p.stem for p in directory.glob("*.json") if p.is_file()]
    names.sort(key=lambda n: n.lower())
    return names[:limit]


def _clean_scene_name(raw) -> str:
    """姿势名 → 落盘名：Windows 禁字符、纯点号、首尾空白都在这一层挡掉（不给 500）。"""
    item = str(raw or "").strip()
    if not item or item.strip(".") != item:
        return ""
    return item if SCENE_NAME_RE.match(item) else ""


def _clean_export_label(raw) -> str:
    """导出标签 → 落盘名前缀：同一道字符闸（文件名直接拼进素材库）。"""
    item = str(raw or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    if not item or item.strip(".") != item:
        return "pose"
    return item if SCENE_NAME_RE.match(item) else "pose"


def _scene_path(name: str) -> Path:
    return paths.pose_scenes_dir() / f"{name}.json"


@routes.get(API + "/status")
async def pose_status(request: web.Request) -> web.Response:
    """姿势页开局的闸门：装没装、缺什么、桥怎么接，全在这一发里说清。"""
    root = dist_root()
    installed = root is not None
    hint = ""
    if not installed:
        hint = (f"未找到姿势包。随包副本应在 {paths.packaged_pose_dir()}；"
                f"要全量素体就在本机跑 tools\\sync_pose_dist.ps1 -Source <3d-pose-art 仓库根>，"
                f"产物落 {paths.pose_dir() / 'dist'}。")
    elif not models_present(root):
        hint = f"姿势包缺素体：{root / 'models'} 里没有 .glb。跑 tools\\sync_pose_dist.ps1 补齐。"
    return web.json_response({
        "success": True,
        "installed": installed,
        "dist_source": dist_source(root),
        "dist_dir": str(root or ""),
        "models_present": models_present(root),
        "caps": dict(BRIDGE_CAPS),
        "bridge": {"messages": list(BRIDGE_MESSAGES), "caps": dict(BRIDGE_CAPS)},
        "scenes": [{"name": n} for n in _scene_names()],
        # 随包姿势库（预设整场库）：未同步时 lib_entries 是 0，弹窗出同步指引而不是一个空浏览器。
        "lib_dir": str(paths.pose_lib_dir()),
        "lib_installed": lib_root() is not None,
        "lib_entries": lib_entries(),
        "export_dir": str(export_dir()),
        "hint": hint,
    })


@routes.get(API + "/scenes")
async def pose_scenes(request: web.Request) -> web.Response:
    return web.json_response({"success": True, "scenes": [{"name": n} for n in _scene_names()]})


@routes.get(API + "/scene")
async def pose_scene_get(request: web.Request) -> web.Response:
    name = _clean_scene_name(request.query.get("name", ""))
    if not name:
        return _fail("姿势名不合法（不能含 < > : \" / \\ | ? * 与点号收尾）")
    record = fsutil.read_json(_scene_path(name), "姿势存档")
    if not record:
        return _fail(f"没有这份姿势：{name}", 404, "pose_scene_not_found")
    scene = record.get("scene")
    if not isinstance(scene, dict):
        return _fail(f"这份姿势的内容不是一份场景对象：{name}", 409, "pose_scene_invalid")
    return web.json_response({"success": True, "name": name, "scene": scene})


@routes.post(API + "/scene")
async def pose_scene_save(request: web.Request) -> web.Response:
    """存一份姿势：原子写（`.tmp` + `os.replace`），页面是「改一下就存一次」的写法。"""
    try:
        body = await request.json()
    except Exception:
        return _fail("请求体不是 JSON")
    if not isinstance(body, dict):
        return _fail("请求体不是一份对象")
    name = _clean_scene_name(body.get("name", ""))
    if not name:
        return _fail("姿势名不合法（不能含 < > : \" / \\ | ? * 与点号收尾）")
    scene = body.get("scene")
    if not isinstance(scene, dict):
        return _fail("场景不是一份 JSON 对象：姿势页没交回内容", 409, "pose_scene_invalid")
    fsutil.write_json_atomic(_scene_path(name),
                             {"name": name, "saved_at": round(time.time(), 3), "scene": scene})
    path = _scene_path(name)
    if path.stat().st_size > MAX_SCENE_BYTES:
        path.unlink(missing_ok=True)
        return _fail(f"这份姿势超过 {MAX_SCENE_BYTES // 1024 // 1024} MB，没落盘",
                     413, "pose_scene_too_large")
    return web.json_response({"success": True, "name": name, "path": str(path)})


@routes.post(API + "/scene/delete")
async def pose_scene_delete(request: web.Request) -> web.Response:
    """删一份本机姿势：只吃 pose/scenes/ 里那一份 `.json`。

    页面「删除」这一发原本是把 `_delete: true` 混进场景对象再存一次，后端不认这个键，
    结果只是把整场原样重写一遍 —— 行从列表里掉了，文件还在盘上，刷新就回来。
    """
    try:
        body = await request.json()
    except Exception:
        return _fail("请求体不是 JSON")
    if not isinstance(body, dict):
        return _fail("请求体不是一份对象")
    name = _clean_scene_name(body.get("name", ""))
    if not name:
        return _fail("姿势名不合法（不能含 < > : \" / \\ | ? * 与点号收尾）")
    path = _scene_path(name)
    if not path.is_file():
        return _fail(f"没有这份姿势：{name}", 404, "pose_scene_not_found")
    path.unlink()
    return web.json_response({"success": True, "name": name, "deleted": True})


def export_dir() -> Path:
    """导出落点 = 素材库根里的 `Pose/` 一级：素材页直接浏览得到，坐标 `gallery/Pose/<文件>`。"""
    directory = paths.gallery_dir() / EXPORT_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _decode_image(raw) -> bytes | None:
    """一张导出图：data URI 前缀吃不吃都行，认 PNG / JPEG / WEBP 的魔数，其余给 None。

    魔数是这道闸的本体：姿势页交回的是 canvas 的 base64，别的字节流（脚本、二进制）
    落进素材库就是给浏览树埋一颗雷，所以在解码这一层就挡掉。
    """
    text = str(raw or "")
    if text.startswith("data:"):
        _, _, text = text.partition(",")
    try:
        blob = base64.b64decode(text, validate=False)
    except (binascii.Error, ValueError):
        return None
    if not blob or len(blob) > MAX_IMAGE_BYTES:
        return None
    if not (blob.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8"))
            or (blob[:4] == b"RIFF" and blob[8:12] == b"WEBP")):
        return None
    return blob


@routes.post(API + "/export_image")
async def pose_export_image(request: web.Request) -> web.Response:
    """画布截图 → 素材库的 Pose 目录：一张 PNG，重名只追加序号不覆盖。"""
    try:
        body = await request.json()
    except Exception:
        return _fail("请求体不是 JSON")
    if not isinstance(body, dict):
        return _fail("请求体不是一份对象")
    blob = _decode_image(body.get("data", ""))
    if blob is None:
        return _fail(f"导出图不合法：要 PNG / JPEG / WEBP 的 base64，单张上限 "
                     f"{MAX_IMAGE_BYTES // 1024 // 1024} MB", 413, "pose_image_invalid")
    dest = fsutil.unique_path(export_dir(), _clean_export_label(body.get("name", "")), ".png")
    dest.write_bytes(blob)
    return web.json_response({
        "success": True,
        "filename": dest.name,
        "subfolder": EXPORT_DIRNAME,
        "id": f"gallery/{EXPORT_DIRNAME}/{dest.name}",
        "path": str(dest),
        "size": len(blob),
    })


@routes.post(API + "/export_set")
async def pose_export_set(request: web.Request) -> web.Response:
    """ControlNet 图组 → 素材库的 Pose 目录：整批先验完再写，半批落盘不算成功。

    落盘顺序就是请求里文件的顺序 —— 前端「送进编辑页」按同下标取那张控制图，
    只有重名追加序号才会错位，所以这一层不排序、不去重（姿势页给的 name 已带格式名）。
    """
    try:
        body = await request.json()
    except Exception:
        return _fail("请求体不是 JSON")
    if not isinstance(body, dict):
        return _fail("请求体不是一份对象")
    files_in = body.get("files")
    if not isinstance(files_in, list) or not files_in:
        return _fail("图组是空的：姿势页没交回文件")
    if len(files_in) > MAX_SET_FILES:
        return _fail(f"一次最多导出 {MAX_SET_FILES} 张", 413, "pose_set_too_many")
    decoded: list = []
    total = 0
    for item in files_in:
        if not isinstance(item, dict):
            return _fail("图组里有一项不是对象", 409, "pose_set_invalid")
        blob = _decode_image(item.get("data", ""))
        if blob is None:
            return _fail("图组里有一张不是合法的 PNG / JPEG / WEBP", 413, "pose_image_invalid")
        total += len(blob)
        if total > MAX_SET_BYTES:
            return _fail(f"一次最多导出 {MAX_SET_BYTES // 1024 // 1024} MB",
                         413, "pose_set_too_large")
        ext = ".jpg" if blob.startswith(b"\xff\xd8") else (".webp" if blob[:4] == b"RIFF" else ".png")
        decoded.append((_clean_export_label(item.get("name", "")), ext, blob))
    saved = []
    for stem, ext, blob in decoded:
        dest = fsutil.unique_path(export_dir(), stem, ext)
        dest.write_bytes(blob)
        saved.append(dest.name)
    return web.json_response({
        "success": True,
        "count": len(saved),
        "saved": saved,
        "subfolder": EXPORT_DIRNAME,
        "dir": str(export_dir()),
    })
