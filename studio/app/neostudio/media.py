"""素材库：目录树 / 分页清单 / 单端点取文件 / 单条删除 / 取用为引擎素材。

浏览三棵固定根，加上用户自己挂进来的自定义根（M9g，`media_dirs.py`），M9b 起只认一个坐标 `id`：

| id 形状                | 落点              | 谁往里写            |
| ---------------------- | ----------------- | ------------------- |
| `gallery/<相对名>`     | `data/gallery/`   | 用户自己铺          |
| `output/<相对名>`      | `data/output/`    | 引擎出片            |
| `input/<相对名>`       | `data/input/`     | 上传与画布拖放      |
| `d-<10 hex>/<相对名>`  | 用户挂进来的目录   | 用户自己铺（M9g）    |

`id = "<根名>/<根内相对名>"`，首段就是根名。旧形状（`root` + `name` + `sub` 三个参数、
目录名带尾斜杠）在 M9b 一并废掉 —— 那三样凑在一起是「路径拼错 → 破图」的温床：
`sub` 要的是 `sub`，清单给的却是 `sub/`，传下去就是 `dir_not_found`。

读侧只有一条取文件的口：`GET /studio/media/asset?id=&mode=thumb|file|text&w=`。
`mode` 必填，不给「默认是啥」留猜的机会。

每条素材与每个目录都由后端下发**拼好的直链**（`url` / `src` / `cover_url`，含握手
token）：token 只有服务端知道（`service.py` 的 `TOKEN_KEY`），而 token 校验只作用于
非回环对端（`service.py:107`）—— 前端手拼直链在本机永远看不出问题，配对了才破图。

三条口径：
1. 根内相对名一律走 `files.resolve_in` —— 绝对路径 / 盘符 / `..` 全 403，不静默截断。
2. 删除只有单条路由，且只删文件不删目录：三棵根里都是用户铺的东西。
3. 隐藏目录（`.thumbs` 这类以 `.` 开头）不进树、不进清单、不当封面。
4. **产物根只认媒体**（`MEDIA_ONLY_ROOTS`）：引擎的生成参数旁车（`.json`）、提示词旁车（`.txt`）
   与计时账本（`timings.jsonl`）都不算产物 —— 产物页要看到的是成片，不是一排打不开的卡。

移植自源端 `studio/gallery.py`（180KB）的读侧骨架。砍掉不迁的：云盘 `cs_*`/`cg_*`、
OSS 导入、波形、视频缩略图、收藏、工作流投递、整目录清。缩略图用 Pillow 落
`data/gallery/.thumbs/` 缓存（键含 mtime 与体积，文件换了缓存自然失效）。
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import shutil
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

from aiohttp import web

from neostudio import cloud, files, fsutil, keys, media_dirs, paths, preview, uploads

logger = logging.getLogger(__name__)

ROOTS = {"gallery": paths.gallery_dir, "output": paths.out_root, "input": paths.input_root,
         "cloud": cloud.cloud_dir}
ROOT_LABELS = {"gallery": "素材库", "output": "产物", "input": "输入素材", "cloud": "云端素材"}

THUMB_SIZE = 320
THUMB_SIZE_MAX = 1024
# 82 → 88：卡面 400 CSS px、内容宽 388，Windows 150%~175% 缩放（devicePixelRatio 1.5~1.75）
# 要的是 ~580~680 设备像素。缩略图本来就比原图糊，JPEG 质量再往下压就看得见块 —— 体积换清晰度不值。
THUMB_QUALITY = 88
LIST_LIMIT_MAX = 500
TREE_DEPTH_MAX = 4
TEXT_BYTES_MAX = 256 * 1024

THUMB_DIRNAME = ".thumbs"
MODES = ("thumb", "file", "text", "preview", "cover")

# 素材 tab 的跨根虚拟目录卡（M9f 合并根）：一个 tab 看三样 —— 素材 / 输入 / 云端。
# 坐标照旧四棵根，合并只发生在「素材库根层」这一层：那两张卡点进去，前端把 root 换掉，
# 取文件 / 取用 / 删除全走现有寻址，一行取文件的代码都不新增。
VIRTUAL_DIR_IDS = ("cloud", "input")

# 全库归类视图（M9f 虚拟维度）：标签只是看的一面，文件不搬、目录不建。
# 计数与条目同一次扫描出来（口径必须一致：chip 上写 128、点进去 0 条是最糟的结果）；
# 云端只认已落盘缓存的文件（不联网、不下载），与「离线回落」同口径。
KIND_KEYS = ("image", "video", "audio", "text")
KIND_MAX_ITEMS = 400
KIND_WALK_DEPTH = 4
KIND_TAB_ROOTS = {"material": ("gallery", "input", "cloud"), "output": ("output",)}

routes = web.RouteTableDef()


def _fail(text: str, status: int = 400, code: str = "media_bad_request") -> web.Response:
    return web.json_response({"success": False, "code": code, "error": text}, status=status)


def parse_id(raw) -> tuple[str, str] | None:
    """`"gallery/sub/a.png"` → `("gallery", "sub/a.png")`；认不出给 None。

    首段必须是固定根之一，或是自定义根的短 id（`d-…`，M9g）。绝对路径 / 盘符 / `..` /
    空段全在这一层就挡掉，不给它走到文件层的机会 —— 文件层的越界拒绝是最后一道，不是唯一一道。

    只看形状，不查注册表：摘掉一条目录后旧坐标照样解析得出，由 `root_dir` 那一层显式说
    「这一条根没了」（`media_root_unknown`）—— 形状闸与存在闸各管各的，报错才指得清是哪一发。
    """
    item = str(raw or "").replace("\\", "/").strip("/")
    if not item:
        return None
    head, _, tail = item.partition("/")
    if head not in ROOTS and not media_dirs.is_custom_id(head):
        return None
    if tail.startswith("//") or ".." in tail.split("/"):
        return None
    return head, tail


def root_dir(root_id: str) -> Path | None:
    """根名 → 根目录，顺手建出来（空根是常态，不是错误）。不认识给 None。

    自定义根（`d-…`）不建目录：它挂进来时校验过存在，目录被用户删掉就是「这条根没了」，
    给 None 让调用方显式报错 —— 不给一张静默的空页。
    """
    getter = ROOTS.get(str(root_id or ""))
    if getter is None:
        return media_dirs.custom_dir(root_id)
    directory = getter()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def root_dir_strict(root_id: str) -> Path:
    """根名 → 根目录，没了就抛 `FileError`：调用点统一转成显式错误响应，不拿 None 去拼路径。"""
    directory = root_dir(root_id)
    if directory is None:
        raise files.FileError("media_root_unknown",
                              f"这一条根不认得（摘掉了，或目录已不在盘上）：{root_id}")
    return directory


def kind_of(ext: str) -> str:
    """浏览归类：口径在 fsutil.IMAGE_EXT（宽），与引擎可收（ENGINE_REF_EXT，窄）是两件事。"""
    if ext in fsutil.IMAGE_EXT:
        return "image"
    if ext in fsutil.VIDEO_EXT:
        return "video"
    if ext in fsutil.AUDIO_EXT:
        return "audio"
    if ext in {".txt", ".md"}:
        return "text"
    if ext == ".json":
        return "json"
    return "other"


def thumb_ok(ext: str) -> bool:
    """这一类出不出得了缩略图：只有 Pillow 读得动的图片出（svg/avif 不出，走原文件直链）。"""
    return ext in fsutil.THUMB_OK_EXT


@lru_cache(maxsize=512)
def _image_size(path_str: str, mtime_ns: int, size: int) -> tuple[int, int]:
    """图片像素：只读文件头，不解码全图。键含 mtime 与体积 —— 文件换了自然是新键。"""
    try:
        from PIL import Image
        with Image.open(path_str) as image:
            return int(image.width), int(image.height)
    except Exception:
        return 0, 0


def image_size(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
    except OSError:
        return 0, 0
    return _image_size(str(path), st.st_mtime_ns, st.st_size)


def asset_url(root_id: str, rel: str, mode: str, token: str = "",
              w: int = 0, local: bool = False) -> str:
    """拼一条素材直链（含握手 token）：token 只有服务端知道，前端从此不碰拼址。

    token 校验只作用于非回环对端（`service.py:107`），所以前端手拼直链在本机永远
    看不出问题 —— 手机配对之后才破图。直链一律由这里出。

    `local=1` 只对云端坐标有意义：取本机缓存的那一份（缩略图本地生成、原文件直接给），
    不联网。全库归类视图里的云端条目全靠它 —— chip 计数与铺出来的条目离线也必须一致。
    """
    query = f"id={quote(f'{root_id}/{rel}', safe='~')}&mode={mode}"
    if w:
        query += f"&w={int(w)}"
    if local:
        query += "&local=1"
    if token:
        query += f"&neo_token={quote(token, safe='')}"
    return f"/studio/media/asset?{query}"


def _entry(root: Path, path: Path, root_id: str) -> dict:
    """一条素材：id 是坐标，w/h/thumb_ok 是排版依据，直链由 handler 层补（要 token）。"""
    st = path.stat()
    ext = path.suffix.lower()
    rel = path.relative_to(root).as_posix()
    w, h = image_size(path) if thumb_ok(ext) else (0, 0)
    return {"id": f"{root_id}/{rel}", "name": rel, "basename": path.name,
            "kind": kind_of(ext), "ext": ext, "size": st.st_size,
            "modified": int(st.st_mtime), "w": w, "h": h,
            "thumb_ok": thumb_ok(ext)}


def _visible_dirs(directory: Path) -> list:
    try:
        return sorted(p for p in directory.iterdir()
                      if p.is_dir() and not p.name.startswith("."))
    except OSError:
        return []


def _visible_files(directory: Path) -> list:
    try:
        return sorted(p for p in directory.iterdir() if p.is_file())
    except OSError:
        return []


MEDIA_EXT_ALL = fsutil.IMAGE_EXT | fsutil.VIDEO_EXT | fsutil.AUDIO_EXT

# 只有媒体算素材的两棵根（整根一刀切，不走「同名旁车」那条口径）：
#   cloud  —— 缓存根：`.txt` 是提示词旁车、`.json` 是目录索引，都不是用户的素材；
#   output —— 产物根：引擎交回的是 `[成片, sidecar.json]` 这一对，`timings.jsonl` 是计时账本。
#              旁车与账本进清单只有一个下场 —— 铺一张永远打不开的卡（`.jsonl` 连 `TEXT_EXT`
#              都不认，落 `kind: "other"`，前端只能吃原文件直链 = 破图），目录卡的条数也跟着虚高。
# 清单、目录卡计数、归类 chip 三处共用 `asset_files`，口径只在这里定一次。
MEDIA_ONLY_ROOTS = frozenset({"cloud", "output"})


# 旁车后缀一族：生成参数（`.txt` / `.json`）与反推结果（`.rp.txt` / `.rp-lang`，M15）。
# 长后缀排在前面 —— `.rp.txt` 要在 `.txt` 之前被认掉，否则 `x.rp.txt` 的基名剩个 `x.rp`。
SIDECAR_SUFFIXES = (".rp.txt", ".rp-lang", ".txt", ".json")


def sidecar_base(name: str) -> str:
    """旁车名去掉旁车后缀剩下的那一段：`x.rp.txt` → `x`、`x.rp-lang` → `x`、`x.txt` → `x`。"""
    low = name.lower()
    for suffix in SIDECAR_SUFFIXES:
        if low.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _is_sidecar(path: Path, media_stems: set) -> bool:
    """这一份是不是某张媒体带的旁车：后缀是旁车一族，且基名在同目录里有同名媒体。

    `.rp-lang` 不在 `TEXT_EXT` 里（它是标记不是文本），单靠旧那条口径会被铺成一张素材卡 ——
    反推每写一次结果就多两张卡，素材库从此长出一排没人看得懂的东西。
    """
    suffix = path.suffix.lower()
    if suffix not in fsutil.TEXT_EXT and suffix not in SIDECAR_SUFFIXES:
        return False
    return path.stem in media_stems or sidecar_base(path.name) in media_stems



def asset_files(directory: Path, root_id: str = "") -> list:
    """这一层里算「一条素材」的文件：可见（不点开头）+ 不是旁车与缓存（M9h）。

    两条口径：
    - **只认媒体的根（`MEDIA_ONLY_ROOTS` = 云端 + 产物）** —— 整根一刀切：云端根的 `.txt` 是
      提示词旁车、`.json` 是目录索引（746 个旁车铺成 746 张文本卡，是缓存的尸体不是素材）；
      产物根的 `.json` 是引擎逐发的生成参数旁车、`timings.jsonl` 是计时账本 —— 铺进清单就是
      一排永远打不开的卡（`.jsonl` 连 `TEXT_EXT` 都不认，落 `kind: "other"`，前端只剩原文件
      直链可走 = 破图），目录卡的条数与归类计数跟着虚高；
    - **本机根（素材库 / 输入 / 自定义）** —— 文本文件在同目录里有同名的媒体文件（`x.txt`
      配 `x.png`）就是那张媒体带的旁车，跟着媒体走，不单独立一条。
      用户自己铺的纯文本（同目录没有同名媒体）照旧是素材。

    清单、目录卡计数、归类 chip 计数三处共用这一条：chip 上写 746 条文本、点进去铺 746 张
    空文本卡，是同一件事的两面 —— 口径只在这一处定，三处一起跟着走。
    """
    files = _visible_files(directory)
    if root_id in MEDIA_ONLY_ROOTS:
        return [p for p in files if p.suffix.lower() in MEDIA_EXT_ALL]
    media_stems = {p.stem for p in files if p.suffix.lower() in MEDIA_EXT_ALL}
    return [p for p in files if not _is_sidecar(p, media_stems)]


def _tree(directory: Path, root: Path, root_id: str, depth: int) -> dict:
    """目录树节点：`id` 就是下一层的坐标（旧形状在这里给名字加尾斜杠，M9b 起不给）。"""
    rel = directory.relative_to(root).as_posix() if directory != root else ""
    node = {"id": f"{root_id}/{rel}" if rel else root_id,
            "name": directory.name if rel else root_id,
            "dirs": []}
    if depth > 0:
        for sub in _visible_dirs(directory):
            node["dirs"].append(_tree(sub, root, root_id, depth - 1))
    return node


def dir_stats(root: Path, directory: Path, root_id: str) -> dict:
    """目录卡片的元数据：只扫这一层，不递归。

    封面口径（M9b 定稿）：**这一层里按修改时间倒序的第一张出得了缩略图的图片**。
    与清单排序同口径 —— 用户在清单里看到的第一张就是卡片封面，可复现、不跳。
    源端那套两/三张拼贴（MAX_COVER_IMAGES=2/3 + 自适应拼比例）不迁：一张就够。

    `cover_w` / `cover_h`（M9h）：封面自己的像素 —— 目录卡从此按封面的真实比例占位，
    不再钉死方形把竖图裁成方图。给不出像素的（封面读不出）给 0，前端按方形占位、
    图到位由 `load` 补写。计数走 `asset_files`：旁车不进目录卡的条数。
    """
    count, newest, cover = 0, 0, ""
    best = -1
    cover_path: Path | None = None
    for path in asset_files(directory, root_id):
        count += 1
        try:
            stamp = int(path.stat().st_mtime)
        except OSError:
            continue
        newest = max(newest, stamp)
        if stamp > best and thumb_ok(path.suffix.lower()):
            best = stamp
            cover = f"{root_id}/{path.relative_to(root).as_posix()}"
            cover_path = path
    w, h = image_size(cover_path) if cover_path is not None else (0, 0)
    return {"count": count, "modified": newest, "cover": cover, "cover_w": w, "cover_h": h}


def list_dir(root: Path, root_id: str, sub: str, limit: int, offset: int,
             kind: str = "") -> dict:
    """一层清单：目录在前、文件按修改时间倒序，分页返回。直链由 handler 层补（要 token）。"""
    base = root / str(sub or "").replace("\\", "/").strip("/")
    if base.resolve() != root.resolve() and root.resolve() not in base.resolve().parents:
        raise files.FileError("path_forbidden", "子目录路径越出根目录")
    if not base.is_dir():
        raise files.FileError("dir_not_found", f"目录不存在：{sub or root_id}")
    rel = base.relative_to(root).as_posix() if base != root else ""
    dirs = []
    for p in _visible_dirs(base):
        sub_rel = p.relative_to(root).as_posix()
        dirs.append({"id": f"{root_id}/{sub_rel}", "name": p.name, "kind": "dir",
                     **dir_stats(root, p, root_id)})
    items = []
    for path in asset_files(base, root_id):
        entry = _entry(root, path, root_id)
        if kind and entry["kind"] != kind:
            continue
        items.append(entry)
    items.sort(key=lambda e: e["modified"], reverse=True)
    limit = max(0, min(limit, LIST_LIMIT_MAX))
    offset = max(0, offset)
    return {"id": f"{root_id}/{rel}" if rel else root_id,
            "root": root_id, "path": str(base),
            "dirs": dirs, "total": len(items),
            "offset": offset, "limit": limit,
            "items": items[offset:offset + limit],
            "truncated": offset + limit < len(items)}


def thumb_dir() -> Path:
    """缩略图缓存根：藏在 gallery 根的 `.thumbs/` 里，浏览树与清单都不认它。"""
    directory = paths.gallery_dir() / THUMB_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _thumb_key(root_id: str, rel: str, st, size: int = THUMB_SIZE) -> str:
    """缓存键含 mtime、体积与**尺寸**：文件换了内容缓存自然失效，不需要清缓存路由。

    尺寸必须在键里：卡面缩略图按「列宽 × 屏幕放大比」现取（1.25 缩放要 576、1.75 要 680），
    键里没尺寸时先到先得 —— 队头那发 320 会把后面每一档都答成 320，前端要多大都没用。
    """
    raw = f"{root_id}/{rel}/{st.st_mtime_ns}/{st.st_size}/{int(size)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24] + ".jpg"


def make_thumb(root_id: str, target: Path, rel: str, size: int = THUMB_SIZE) -> Path:
    """Pillow 出缩略图并落缓存。

    Pillow 惰性导入：没装它的机器上素材库读侧照样跑得起来，只有缩略图这一条显式失败。
    """
    import os
    from PIL import Image, ImageOps

    st = target.stat()
    cache = thumb_dir() / _thumb_key(root_id, rel, st, size)
    if cache.is_file():
        return cache
    with Image.open(target) as image:
        try:
            # JPEG 的 DCT 降采样解码：1/2、1/4 边长解码，4K 原图出 512 卡面不用整幅展开
            image.draft("RGB", (size, size))
        except Exception:   # 非 JPEG（PNG / TIFF）没有这一发，照旧整幅解码
            pass
        image = ImageOps.exif_transpose(image)
        image.thumbnail((size, size))
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.name + ".tmp")
        image.save(tmp, "JPEG", quality=THUMB_QUALITY)
        os.replace(tmp, cache)
    return cache


def _token(request) -> str:
    """握手 token：只有服务端知道，直链一律在这里带上（前端不碰拼址）。"""
    return str(request.app.get(keys.TOKEN_KEY) or "")


def request_token(request) -> str:
    """给别的读侧模块（prompts / prompt_mirror）用的公开入口：直链一律由这一层出。"""
    return _token(request)


def _video_urls(row: dict, root_id: str, rel: str, token: str, local: bool = False) -> None:
    """视频行的两条卡面直链（M9j）：`url` 静封面、`preview_url` 480p 静音小片。

    两条都不给前端留猜的机会，也不给它留一发注定 404 的请求：

    - **云端行**：静封面是发布侧生成好的那张缩略图（`mode=thumb` 那条口按需取），预览是发布侧
      压好的那一片（`has_preview` 为假就是没压过 —— 卡片落静封面）。两条都不吃本机 ffmpeg。
    - **本机行**：两条全靠 ffmpeg 现压。探测不到就两条都空着，卡片落回 M9j 之前的样子
      （`preload=metadata` 播原片，浏览器自己截首帧）—— 与 `make_thumb` 对 Pillow 的口径一致。

    `local=True` 只对云端有意义：归类视图与词库页离线也要铺得出卡面，缺了就显式 404。
    """
    if row.get("kind") != "video":
        return
    if root_id == "cloud":
        row["url"] = asset_url("cloud", rel, "thumb", token, local=local)
        row["preview_url"] = (asset_url("cloud", rel, "preview", token, local=local)
                              if row.get("has_preview") else "")
        return
    ready = preview.ffmpeg_available()
    row["url"] = asset_url(root_id, rel, "cover", token) if ready else ""
    row["preview_url"] = asset_url(root_id, rel, "preview", token) if ready else ""


def _with_urls(payload: dict, token: str) -> dict:
    """给清单补直链：`url` 卡面静图（出不了图给空串）、`src` 原文件、`cover_url` 目录封面。

    前端拿到什么就用什么 —— 卡片 `thumb_ok` 为假就走 `src`，不再自己判扩展名。
    视频行另走 `_video_urls`：那一类的卡面不是「缩略图」，是首帧与预览小片两条。
    """
    for item in payload.get("items", []):
        parsed = parse_id(item["id"]) or ("", "")
        item["url"] = (asset_url(parsed[0], parsed[1], "thumb", token)
                       if item["thumb_ok"] else "")
        item["src"] = asset_url(parsed[0], parsed[1], "file", token)
        _video_urls(item, parsed[0], parsed[1], token)
    for row in payload.get("dirs", []):
        if row.get("cover_url"):
            # 跨根虚拟卡自带封面直链：云端封面只有云端相对路径，没有 `<root>/<rel>` 坐标，
            # 在这里重算会把现成的那条抹成空串。
            continue
        parsed = parse_id(row["cover"]) or ("", "")
        row["cover_url"] = (asset_url(parsed[0], parsed[1], "thumb", token)
                            if row["cover"] else "")
    return payload


# ---------- 云端根（cloud/…）：清单来自索引，文件按需下载，全部落 cloud.py 的缓存 ----------

def _split_cloud(rel: str) -> tuple[str, str]:
    """`cloud/<目录>/<文件名>` 的相对段 → (目录, 文件名)；层数不对给空（调用方显式拒绝）。"""
    head, _, tail = str(rel or "").partition("/")
    return (head, tail) if head and tail else ("", "")


def _jpeg(cached: Path) -> web.Response:
    resp = web.FileResponse(cached)
    resp.headers["Content-Type"] = "image/jpeg"
    resp.headers["Cache-Control"] = "no-store"
    return resp


def _serve(target: Path) -> web.Response:
    try:
        ctype = files.media_type(target)
    except files.FileError as exc:
        return _fail(exc.message, 400, exc.code)
    resp = web.FileResponse(target)
    resp.headers["Content-Type"] = ctype
    resp.headers["Cache-Control"] = "no-store"
    return resp


async def _cloud_list(request, rel: str, query) -> web.Response:
    """云端清单：根那一层是目录卡（主索引），目录那一层是条目（目录索引，按需取）。"""
    token = _token(request)
    try:
        limit = int(query.get("limit", "60"))
        offset = int(query.get("offset", "0"))
    except ValueError:
        return _fail("limit / offset 必须是整数", code="media_paging_invalid")
    try:
        if not rel:
            payload = cloud.root_dirs_payload(await cloud.main_index(), token)
            return web.json_response({"success": True, **payload})
        data = await cloud.dir_index(rel)
        payload = cloud.list_cloud(rel, data, limit, offset, query.get("kind", ""))
    except Exception as exc:
        return cloud.error_response(exc)
    return web.json_response({"success": True, **_with_urls(payload, token)})


async def _cloud_thumb(query) -> web.Response:
    """按云端缩略图路径出图（目录卡封面走这一条：它没有 `cloud/…` 坐标，只有云端相对路径）。"""
    try:
        cached = await cloud.ensure_thumb(str(query.get("thumb") or ""),
                                          str(query.get("rev") or ""))
    except Exception as exc:
        return cloud.error_response(exc)
    return _jpeg(cached)


def _cloud_item_cached(name: str, filename: str) -> tuple[dict | None, str]:
    """已落盘的目录索引里那一条（不联网）：给 (条目, rev)，索引没缓存过或没这一条给 (None, rev)。"""
    index = fsutil.read_json(cloud.dir_index_path(name), "cloud dir index") or {}
    rev = str(index.get("rev") or "")
    for item in cloud.items_of(index):
        if str(item.get("filename") or "") == filename:
            return item, rev
    return None, rev


async def _cloud_asset(rel: str, mode: str) -> web.Response:
    """云端素材取文件：`thumb` 取云端缩略图、`file` 下载原文件、`text` 直接吃索引里的正文。"""
    name, filename = _split_cloud(rel)
    if not name:
        return _fail("云端坐标要指到 cloud/<目录>/<文件名>", code="media_id_invalid")
    try:
        if mode == "text":
            data = await cloud.dir_index(name)
            return web.json_response({"success": True, "id": f"cloud/{rel}",
                                      "text": cloud.item_text_in(data, name, filename)})
        if mode == "thumb":
            data = await cloud.dir_index(name)
            item = next((i for i in cloud.items_of(data)
                         if str(i.get("filename") or "") == filename), None)
            if item is None:
                return _fail(f"云端目录索引里没有这一条：{rel}", 404, "cloud_item_unknown")
            thumb_rel = str(item.get("thumbnail") or "")
            if not thumb_rel:
                return _fail("这一条云端素材没有缩略图，改走 mode=file", 404,
                             "media_thumb_unavailable")
            return _jpeg(await cloud.ensure_thumb(thumb_rel, str(data.get("rev") or "")))
        if mode == "preview":
            # 预览小片是发布侧压好的那一片：按需下载，本机不重压（源端口径一致）。
            # 先读落盘的目录索引：索引在盘上就不联网 —— 一屏卡片各发一发索引请求是白送往返。
            item, rev = _cloud_item_cached(name, filename)
            if item is None:
                data = await cloud.dir_index(name)
                item = next((i for i in cloud.items_of(data)
                             if str(i.get("filename") or "") == filename), None)
                rev = str(data.get("rev") or "")
            if item is None:
                return _fail(f"云端目录索引里没有这一条：{rel}", 404, "cloud_item_unknown")
            preview_rel = str(item.get("preview") or "")
            if not preview_rel:
                return _fail("这一条云端素材没有预览小片（发布侧没压过），改走 mode=file", 404,
                             "media_preview_unavailable")
            return _serve(await cloud.ensure_preview(preview_rel, rev))
        if mode == "cover":
            return _fail("云端行的静封面走 mode=thumb（发布侧生成好的那张缩略图）", 400,
                         "media_cover_mode_unsupported")
        return _serve(await cloud.ensure_file(name, filename))
    except Exception as exc:
        return cloud.error_response(exc)


def _cloud_local(rel: str, mode: str, size: int = 0) -> web.Response:
    """云端素材取本机缓存的那一份：不联网、不下载（归类视图与离线回落吃这一条）。

    与 `_cloud_asset` 的分工：那条是「云端为准」（按需下载、缩略图取云端生成好的），
    这条是「缓存为准」（`data/cloud/` 里已有就出，没有就显式说未缓存，绝不偷偷联网）。
    """
    name, filename = _split_cloud(rel)
    if not name:
        return _fail("云端坐标要指到 cloud/<目录>/<文件名>", code="media_id_invalid")
    if mode == "preview":
        # 预览小片按云端相对路径缓存（不在 `cached_file` 那条口上）：它不是原文件 ——
        # 原文件没缓存不影响这一发出得出，卡片自动播播的就是这一发，不是原片
        item, rev = _cloud_item_cached(name, filename)
        preview_rel = str((item or {}).get("preview") or "")
        hit = cloud.cached_preview(preview_rel, rev) if preview_rel else None
        if hit is None:
            return _fail(f"这一条本机没缓存预览：{rel}（联网进它的目录看一眼就会落盘）",
                         404, "media_cloud_not_cached")
        return _serve(hit)
    if mode == "cover":
        return _fail("云端行的静封面走 mode=thumb（发布侧生成好的那张缩略图）", 400,
                     "media_cover_mode_unsupported")
    cached = cloud.cached_file(name, filename)
    if cached is None:
        return _fail(f"这一条本机没缓存：{rel}（联网进它的目录看一眼就会落盘）",
                     404, "media_cloud_not_cached")
    if mode == "text":
        ext = cached.suffix.lower()
        if ext not in fsutil.TEXT_EXT:
            return _fail("这一类素材不是文本", 400, "media_text_type_unsupported")
        return web.json_response({"success": True, "id": f"cloud/{rel}",
                                  "text": cached.read_text(encoding="utf-8", errors="replace")})
    if mode == "thumb":
        if not thumb_ok(cached.suffix.lower()):
            return _fail(f"这一类素材出不了缩略图：{cached.suffix or '(无扩展名)'}，改走 mode=file",
                         404, "media_thumb_unavailable")
        try:
            cached_thumb = make_thumb("cloud", cached, f"cloud/{rel}",
                                      max(32, min(size or THUMB_SIZE, THUMB_SIZE_MAX)))
        except Exception as exc:
            logger.warning("[media] cloud local thumb failed %s: %s", rel, exc)
            return _fail(f"缩略图生成失败：{type(exc).__name__}: {exc}", 500, "media_thumb_failed")
        return _jpeg(cached_thumb)
    return _serve(cached)


async def _cloud_take(request, rel: str) -> web.Response:
    """云端取用：下载原文件进缓存，再复制进输入根，交回与本地取用逐位一致的那一行。"""
    name, filename = _split_cloud(rel)
    if not name:
        return _fail("云端坐标要指到 cloud/<目录>/<文件名>", code="media_id_invalid")
    try:
        target = await cloud.ensure_file(name, filename)
    except Exception as exc:
        return cloud.error_response(exc)
    ext = target.suffix.lower()
    if ext not in uploads.ALLOWED_EXT:
        return _fail(f"引擎不收这一类素材：{ext or '(无扩展名)'}",
                     400, "media_copy_type_unsupported")
    stem, ext = fsutil.drop_name(target.name)
    dest = fsutil.unique_path(paths.input_root(), stem, ext)
    shutil.copyfile(target, dest)
    return web.json_response({"success": True, **asset_row("input", dest, _token(request))},
                             status=201)


def _resolve_id(raw):
    """id → (根名, 相对名, 真实文件)；认不出 / 越界 / 不存在都是显式错误响应，不静默。

    云端根（`cloud/…`）不走这一条：它的文件按需下载才落盘，由 `_cloud_*` 那几条自理。
    """
    parsed = parse_id(raw)
    if parsed is None:
        return "", "", None, _fail(
            f"id 形状不认识：{raw or '(空)'}（要 gallery/… | output/… | input/… | cloud/… | d-…/…）",
            code="media_id_invalid")
    root_id, rel = parsed
    if not rel:
        return root_id, "", None, _fail("这条 id 指的是目录，取文件要指到具体素材",
                                         code="media_id_invalid")
    try:
        root = root_dir_strict(root_id)
    except files.FileError as exc:
        # 自定义根被摘掉 / 目录被删：显式说这条根没了，不给「文件不存在」那种误导。
        return root_id, rel, None, _fail(exc.message, 404, exc.code)
    # 目录坐标当文件用：先探出来，不给「文件不存在」这种误导（resolve_in 只认文件）
    if (root / rel.replace("\\", "/").strip("/")).is_dir():
        return root_id, rel, None, _fail("这条 id 指的是目录，取文件要指到具体素材",
                                          code="media_id_invalid")
    try:
        return root_id, rel, files.resolve_in(root, rel, "素材"), None
    except files.FileError as exc:
        status = {"file_not_found": 404, "path_forbidden": 403}.get(exc.code, 400)
        return root_id, rel, None, _fail(exc.message, status, exc.code)


def asset_row(root_id: str, path: Path, token: str = "") -> dict:
    """一条素材的完整行：id + 坐标 + 尺寸 + 直链 + 磁盘路径。

    `/studio/media/take` 与 `/engine/uploads` 共用这一件 —— 挑现成的和上传本地的
    从此交回同一个形状，前端只有一套读法。
    """
    root = root_dir_strict(root_id)
    rel = fsutil.rel_inside(root, path)
    row = _entry(root, path, root_id)
    row["path"] = str(path)
    row["url"] = asset_url(root_id, rel, "thumb", token) if row["thumb_ok"] else ""
    row["src"] = asset_url(root_id, rel, "file", token)
    _video_urls(row, root_id, rel, token)
    return row


# ---------- 素材 tab（M9f）：合并根层 + 全库归类视图 ----------

def walk_files(directory: Path, depth: int, root_id: str = ""):
    """深度封顶铺出一棵树里算素材的文件。

    两条排除都在 `asset_files` 与这里：`.` 开头的目录整棵跳过（缩略图缓存不是素材），
    旁车与缓存文件不进（M9h —— 云端根那 746 个提示词旁车不该铺成 746 条）。
    """
    for path in asset_files(directory, root_id):
        yield path
    if depth <= 0:
        return
    for sub in _visible_dirs(directory):
        yield from walk_files(sub, depth - 1, root_id)


def tab_roots(tab: str) -> tuple:
    """一个 tab 扫哪些根：素材 tab 含自定义根（M9g）—— 挂进来就进归类计数与条目。

    摘掉的、目录不在的根由 `root_dir` 给 None，扫描那层跳过：chip 数的是盘上真有的东西。
    """
    base = tuple(KIND_TAB_ROOTS.get(tab, ()))
    return base + media_dirs.custom_ids() if tab == "material" else base


def root_stats(root_id: str) -> dict:
    """一棵根整棵树的目录卡口径：文件数、最近改动、封面（含封面自己的像素）。

    封面口径与 `dir_stats` 逐字一致（按修改时间倒序第一张出得了缩略图的图片）——
    跨根虚拟卡与本地目录卡并排铺在同一副网格里，两张卡的封面规则不能是两套。
    计数走 `walk_files(root, …, root_id)`：旁车与缓存不进这张卡的条数（M9h）。
    """
    root = root_dir(root_id)
    if root is None:
        # 自定义根被摘掉 / 目录被删：这张卡就是 0 条，不拿 None 去走树（扫描在事件循环里跑）。
        return {"count": 0, "modified": 0, "cover": "", "cover_w": 0, "cover_h": 0}
    count, newest, best = 0, 0, -1
    cover = ""
    cover_path: Path | None = None
    for path in walk_files(root, TREE_DEPTH_MAX, root_id):
        count += 1
        try:
            stamp = int(path.stat().st_mtime)
        except OSError:
            continue
        newest = max(newest, stamp)
        if stamp > best and thumb_ok(path.suffix.lower()):
            best = stamp
            cover = f"{root_id}/{fsutil.rel_inside(root, path)}"
            cover_path = path
    w, h = image_size(cover_path) if cover_path is not None else (0, 0)
    return {"count": count, "modified": newest, "cover": cover, "cover_w": w, "cover_h": h}


def _dir_card(root_id: str, label: str, tags: list, token: str, **extra) -> dict:
    """跨根虚拟目录卡：形状与 `list_dir` 的目录卡逐位一致，前端 enterDir 吃 id 首段换根。"""
    stats = root_stats(root_id)
    cover = stats["cover"]
    parsed = parse_id(cover) or ("", "")
    return {"id": root_id, "name": label, "kind": "dir", "count": stats["count"],
            "modified": stats["modified"], "cover": cover,
            "cover_w": stats["cover_w"], "cover_h": stats["cover_h"],
            "cover_url": (asset_url(parsed[0], parsed[1], "thumb", token) if cover else ""),
            "tags": tags, "read_only": False, "source": "local", "cached": True, **extra}


def cloud_dir_cards(token: str = "") -> list:
    """云端根的第一层逐条铺成卡（M9f 根层不空手：缓存过云端就要看得见内容）。

    只读本地缓存那份主索引（`main_index_cached`，不联网）—— 离线进素材库根层不能卡住，
    「这一层的目录索引落没落盘」照实在写在卡上（`cached`）。卡的形状与云端根自己那一层
    逐位一致（`cloud.root_dirs_payload`）：`id` 首段是 `cloud`，前端 `enterDir` 吃这一条换根，
    取文件 / 取用 / 删除 / 只读闸全走现有寻址，一行取文件的代码都不新增。
    """
    index = cloud.main_index_cached()
    if not index:
        return []
    cards = cloud.root_dirs_payload(index, token)["dirs"]
    for card in cards:
        card["read_only"] = True
        card["source"] = "oss"
    return cards


def custom_dir_cards(token: str = "") -> list:
    """自定义目录卡（M9g）：形状与 `_dir_card` 逐位一致，`id` 首段就是那条根的短 id。

    点进去前端换根，取文件 / 取用 / 删除全走现有寻址。目录不在盘上的不铺卡 ——
    铺一张点进去说「这条根没了」的卡，不如不铺（管理弹窗里照实写着它不在）。
    """
    return [_dir_card(row["id"], row["label"], ["自定义"], token, source="custom")
            for row in media_dirs.custom_dirs() if row["exists"]]


def material_root_cards(root_id: str, rel: str, token: str = "") -> list:
    """素材库根层的跨根目录卡：云端那一层的目录逐条在最前，输入素材卡紧随其后，
    自定义目录卡（M9g）排在它们之后、本地子目录卡之前。

    合并只发生在 `gallery` 根层这一层：卡点进去，前端把 root 换成 cloud / input / `d-…`。
    云端不铺「云端素材」那一张总卡 —— 它点进去看到的还是根层这一批目录，等于原地绕圈；
    云端的条数与「同步这一层」在顶栏那条状态条上，这一层的入口不用靠一张卡撑着。
    """
    if root_id != "gallery" or rel:
        return []
    return cloud_dir_cards(token) + [
        _dir_card("input", ROOT_LABELS["input"], ["本机", "引擎素材"], token)] + custom_dir_cards(token)



def _kind_row(root_id: str, payload, token: str = "") -> dict:
    """归类视图的一条：与清单里那一行逐位一致（坐标、直链、排版依据）。

    本机根的 `payload` 是文件路径；云端根（M9h）是 `cloud.item_row` 给的那一行 ——
    直链走云端那两条：缩略图按需取云端生成的那份、原文件按需下载（与进目录浏览同一条）。
    """
    if root_id == "cloud":
        row = dict(payload)
        rel = row["name"]
        row["url"] = asset_url("cloud", rel, "thumb", token) if row["thumb_ok"] else ""
        row["src"] = asset_url("cloud", rel, "file", token)
        _video_urls(row, "cloud", rel, token)
        return row
    return asset_row(root_id, payload, token)


_CLOUD_KIND_CACHE: dict = {}   # 目录名 → (索引缓存键, 行)：索引文件没变就不重解析


def cloud_kind_entries() -> list[dict]:
    """云端根进归类视图的条目：走**已落盘的目录索引**（不联网、不下载）。

    口径（M9h 改定）：云端根的素材是**索引里那批**，不是 `data/cloud/` 里落盘的那批 ——
    盘上 `.thumb/` 那 1059 张是缩略图缓存，`cloud/<目录>/` 里只有被取用过的原文件。
    按磁盘数出来的「图片 15」数的不是素材，是缓存的残骸：这台机器上云端 16 个目录 3087 条，
    索引已落盘的 9 个目录里是 1861 张图 + 85 段视频。
    索引没落盘的目录不计 —— 主索引条目只有 `count` 没有类型，分不出图与视频；
    chip 数的一直是「点进去铺得出来的那些」，计数与条目出自同一份数据。
    """
    index = cloud.main_index_cached()
    out: list[dict] = []
    for name in cloud.dirs_of(index):
        path = cloud.dir_index_path(name)
        if not path.is_file():
            continue
        try:
            st = path.stat()
        except OSError:
            continue
        key = f"{st.st_mtime_ns}:{st.st_size}"
        hit = _CLOUD_KIND_CACHE.get(name)
        if not hit or hit[0] != key:
            _CLOUD_KIND_CACHE[name] = (key, [row for row in
                                             (cloud.item_row(name, item)
                                              for item in cloud.items_of(
                                                  fsutil.read_json(path, "cloud dir index")))
                                             if row["kind"] in ("image", "video", "audio")])
        out.extend(_CLOUD_KIND_CACHE[name][1])
    return out


def kind_scan(tab: str, kind: str = "", token: str = "") -> tuple[dict, list, int]:
    """全库归类扫描：一次扫出「每个标签多少条」与「这一类的条目（按修改时间倒序）」。

    虚拟维度，不是本页过滤：文件不搬、目录不建，标签只是看的一面。计数与条目出自同一次
    扫描，口径必须一致 —— chip 上写 128、点进去 0 条是最糟的结果。计数数的是全库命中
    （四个维度一起数，chip 要用），条目只收 `kind` 那一类（`kind` 空 = 只回计数）。

    两棵根两条数据（M9h）：本机根扫盘（旁车与缓存不进，见 `asset_files`），云端根吃
    已落盘的目录索引（见 `cloud_kind_entries`）—— 云端那批素材本来就不在盘上。
    """
    counts = {key: 0 for key in KIND_KEYS}
    found: list = []
    for root_id in tab_roots(tab):
        if root_id == "cloud":
            for row in cloud_kind_entries():
                key = row["kind"]
                if key not in counts:
                    continue
                counts[key] += 1
                if kind and key != kind:
                    continue
                found.append((int(row["modified"] or 0), root_id, row))
            continue
        root = root_dir(root_id)
        if root is None:
            continue
        for path in walk_files(root, KIND_WALK_DEPTH, root_id):
            key = kind_of(path.suffix.lower())
            if key not in counts:
                continue
            try:
                stamp = int(path.stat().st_mtime)
            except OSError:
                continue
            counts[key] += 1
            if kind and key != kind:
                continue
            found.append((stamp, root_id, path))
    found.sort(key=lambda row: row[0], reverse=True)
    items = [_kind_row(root_id, payload, token)
             for _stamp, root_id, payload in found[:KIND_MAX_ITEMS]]
    return counts, items, len(found)


@routes.get("/studio/media/kind")
async def media_kind(request):
    """全库归类视图（虚拟维度）：`kind` 空只回计数，给了 `kind` 连条目一起回（分页）。

    与 `/studio/media/list?kind=` 的分别是「本页过滤」与「全库一面」：这一条聚合的是整个
    tab 的根（素材 = gallery + input + 云端索引 + 自定义目录；产物 = output），不是当前这一层目录。
    旁车与缓存不进计数（M9h）：`.txt` 提示词旁车、`.json` 索引缓存、缩略图缓存都不是素材。
    上限 `KIND_MAX_ITEMS`（源端同数），超出给 `capped`，前端在页脚写明「只铺前 400 条」。
    """
    query = request.rel_url.query
    tab = str(query.get("tab", "material"))
    if tab not in KIND_TAB_ROOTS:
        return _fail(f"tab 只认 {' / '.join(KIND_TAB_ROOTS)}", code="media_tab_invalid")
    kind = str(query.get("kind", ""))
    if kind and kind not in KIND_KEYS:
        return _fail(f"kind 只认 {' / '.join(KIND_KEYS)}", code="media_kind_invalid")
    try:
        limit = int(query.get("limit", "60"))
        offset = int(query.get("offset", "0"))
    except ValueError:
        return _fail("limit / offset 必须是整数", code="media_paging_invalid")
    counts, items, scanned = await asyncio.to_thread(kind_scan, tab, kind, _token(request))
    if not kind:
        return web.json_response({"success": True, "tab": tab, "kind": "", "counts": counts,
                                  "total": 0, "offset": 0, "limit": 0, "items": [],
                                  "truncated": False, "capped": False})
    limit = max(0, min(limit, LIST_LIMIT_MAX))
    offset = max(0, offset)
    return web.json_response({"success": True, "tab": tab, "kind": kind, "counts": counts,
                              "total": len(items), "offset": offset, "limit": limit,
                              "items": items[offset:offset + limit],
                              "truncated": offset + limit < len(items),
                              "capped": scanned > KIND_MAX_ITEMS})


@routes.get("/studio/media/roots")
async def media_roots(request):
    """固定四棵根 + 自定义根（M9g）的落点与在不在：设置页、素材库根选择器与目录管理都读这一条。

    云端根的「在」看的是主索引缓存 —— 缓存根目录总是建得出来，说它「在」没有信息量。
    自定义根带 `custom: true`：前端靠它把「管理目录」的账与固定根分开。
    """
    cloud_ready = bool(cloud.status_payload().get("index_cached"))
    return web.json_response({"success": True, "roots": [
        {"id": rid, "label": ROOT_LABELS[rid], "path": str(getter()),
         "exists": cloud_ready if rid == "cloud" else getter().is_dir()}
        for rid, getter in ROOTS.items()] + media_dirs.dirs_payload()})


@routes.get("/studio/media/dirs")
async def media_dirs_list(request):
    """自定义目录清单（M9g）：目录管理弹窗的账本，与 `/studio/media/roots` 里的自定义条目同源。"""
    return web.json_response({"success": True, "dirs": media_dirs.dirs_payload(),
                              "max": media_dirs.DIRS_MAX})


@routes.post("/studio/media/dirs")
async def media_dirs_mutate(request):
    """挂 / 摘一条自定义目录（M9g）：源端 `save_settings` 的 add / remove 两条，本仓库只迁这两条。

    源端还有 reorder / set_hidden / set_character —— 本仓库没有首页卡顺序表、没有隐藏列表、
    没有角色图目录，那三条无处生效，不迁空接口。
    摘掉只摘配置：目录里是用户自己的文件，删不删由用户在文件管理器里决定。
    """
    try:
        payload = await request.json()
    except Exception:
        return _fail("请求体不是 JSON", code="media_body_invalid")
    body = payload or {}
    action = str(body.get("action") or "").strip().lower()
    if action not in ("add", "remove"):
        return _fail(f"action 只认 add / remove：{action or '(空)'}", code="media_dir_action_invalid")
    raw = str(body.get("path") or "")
    if action == "add":
        entry, error = media_dirs.add_dir(raw)
        if error:
            return _fail(error, 400, "media_dir_add_failed")
        return web.json_response({"success": True, "dir": entry, "added": True,
                                  "dirs": media_dirs.dirs_payload()})
    removed, error = media_dirs.remove_dir(raw)
    if error:
        return _fail(error, 404, "media_dir_remove_failed")
    return web.json_response({"success": True, "removed": removed, "added": False,
                              "dirs": media_dirs.dirs_payload()})



@routes.get("/studio/media/tree")
async def media_tree(request):
    """目录树：只给目录，深度封顶（默认 2 层，最多 4 层）。id 认根，也认根内任一目录。"""
    parsed = parse_id(request.rel_url.query.get("id", "gallery"))
    if parsed is None:
        return _fail("id 形状不认识：要 gallery / output / input / d-… 打头",
                     code="media_id_invalid")
    root_id, rel = parsed
    if root_id == "cloud":
        # 云端只有一层目录，树由主索引给（本地缓存的目录树不是云端的形状）。
        try:
            index = await cloud.main_index()
        except Exception as exc:
            return cloud.error_response(exc)
        return web.json_response({"success": True, "path": str(cloud.cloud_dir()),
                                  "id": "cloud", "name": "cloud",
                                  "dirs": [{"id": f"cloud/{name}", "name": name, "dirs": []}
                                            for name in cloud.dirs_of(index)]})
    try:
        root = root_dir_strict(root_id)
    except files.FileError as exc:
        return _fail(exc.message, 404, exc.code)
    try:
        depth = int(request.rel_url.query.get("depth", "2"))
    except ValueError:
        return _fail("depth 必须是整数", code="media_depth_invalid")
    depth = max(0, min(depth, TREE_DEPTH_MAX))
    base = root / rel
    if not base.is_dir():
        return _fail(f"目录不存在：{request.rel_url.query.get('id', 'gallery')}",
                     404, "dir_not_found")
    return web.json_response({"success": True, "path": str(base),
                              **_tree(base, root, root_id, depth)})


@routes.get("/studio/media/list")
async def media_list(request):
    """一层清单：目录在前（带封面与计数）、文件按修改时间倒序，支持 kind 过滤与分页。

    目录项给 `id`（不带尾斜杠，直接拿去当下一层的坐标）、`count`、`cover`、`cover_url`；
    文件项给 `id`、`w`/`h`、`thumb_ok` 与两条直链 —— 前端不再判扩展名、不再拼址。
    """
    parsed = parse_id(request.rel_url.query.get("id", "gallery"))
    if parsed is None:
        return _fail("id 形状不认识：要 gallery/… | output/… | input/… | d-…/… 打头",
                     code="media_id_invalid")
    root_id, rel = parsed
    if root_id == "cloud":
        return await _cloud_list(request, rel, request.rel_url.query)
    try:
        root = root_dir_strict(root_id)
    except files.FileError as exc:
        return _fail(exc.message, 404, exc.code)
    query = request.rel_url.query
    try:
        limit = int(query.get("limit", "60"))
        offset = int(query.get("offset", "0"))
    except ValueError:
        return _fail("limit / offset 必须是整数", code="media_paging_invalid")
    token = _token(request)
    try:
        payload = list_dir(root, root_id, rel, limit, offset, query.get("kind", ""))
    except files.FileError as exc:
        status = {"dir_not_found": 404, "path_forbidden": 403}.get(exc.code, 400)
        return _fail(exc.message, status, exc.code)
    cards = material_root_cards(root_id, rel, token)
    if cards:
        # 合并根层（M9f）：云端 / 输入两张跨根卡铺在目录卡之前（源端口径：云端卡最前）。
        # 卡进 `dirs` 不进 `items` —— 它就是目录卡的形状，点进去前端换根；`total` 不动，
        # 它是文件数，前端的接页游标全靠它，掺进卡数就会多跑两趟空页。
        payload["dirs"] = cards + payload["dirs"]
        payload["virtual"] = len(cards)
    return web.json_response({"success": True, **_with_urls(payload, token)})



@routes.get("/studio/media/asset")
async def media_asset(request):
    """取一条素材的唯一入口：`mode` 必填（thumb / file / text），不给「默认是啥」留猜的机会。

    - `thumb` 出 JPEG 缩略图 —— 只有 `thumb_ok` 的图片出，其余显式拒绝并写明走 `file`；
    - `file`  出原文件 —— 灯箱原图、音频播放都吃这条；
    - `text`  出文本正文 —— 只认 txt/md/json，体积封顶；
    - `preview` 出 480p/10s 静音预览小片 —— 只认视频，本机现压或云端下载（M9j）；
    - `cover` 出视频首帧 JPEG —— 只认视频，云端行的静封面走 `thumb`（M9j）。
    """
    query = request.rel_url.query
    mode = str(query.get("mode", "") or "")
    if mode not in MODES:
        return _fail(f"mode 必填，只认 {' / '.join(MODES)}", code="media_mode_required")
    try:
        size = int(query.get("w", str(THUMB_SIZE)))
    except ValueError:
        size = THUMB_SIZE
    if str(query.get("root") or "") == "cloud" and query.get("thumb"):
        return await _cloud_thumb(query)
    cloud_parsed = parse_id(query.get("id", ""))
    if cloud_parsed and cloud_parsed[0] == "cloud":
        # local=1：只吃本机缓存那份（归类视图的云端条目、离线回落）。不联网，缺了就显式说。
        if str(query.get("local") or "") in ("1", "true", "yes"):
            return _cloud_local(cloud_parsed[1], mode, size)
        return await _cloud_asset(cloud_parsed[1], mode)
    root_id, rel, target, blocked = _resolve_id(query.get("id", ""))
    if blocked:
        return blocked
    ext = target.suffix.lower()
    if mode == "thumb":
        if not thumb_ok(ext):
            return _fail(f"这一类素材出不了缩略图：{ext or '(无扩展名)'}，改走 mode=file",
                         404, "media_thumb_unavailable")
        try:
            cached = await asyncio.to_thread(make_thumb, root_id, target, rel,
                                             max(32, min(size, THUMB_SIZE_MAX)))
        except Exception as exc:
            logger.warning("[media] thumbnail failed %s: %s", target.name, exc)
            return _fail(f"缩略图生成失败：{type(exc).__name__}: {exc}", 500,
                         "media_thumb_failed")
        resp = web.FileResponse(cached)
        resp.headers["Content-Type"] = "image/jpeg"
        resp.headers["Cache-Control"] = "no-store"
        return resp
    if mode == "text":
        if ext not in fsutil.TEXT_EXT:
            return _fail("这一类素材不是文本", 400, "media_text_type_unsupported")
        if target.stat().st_size > TEXT_BYTES_MAX:
            return _fail(f"文本超过 {TEXT_BYTES_MAX // 1024}KB 上限", 413,
                         "media_text_too_large")
        body = target.read_text(encoding="utf-8", errors="replace")
        return web.json_response({"success": True, "id": f"{root_id}/{rel}", "text": body})
    if mode in ("preview", "cover"):
        # 视频卡面两条（M9j）：`preview` 480p/10s 静音小片，`cover` 首帧 JPEG。编码是阻塞活，
        # 进线程池跑；同一发编码只让一个请求在飞（preview.generate），首屏并发不会排队压十遍。
        if ext not in fsutil.VIDEO_EXT:
            return _fail(f"预览与首帧封面只认视频：{ext or '(无扩展名)'}", 400,
                         "media_preview_type_unsupported")
        try:
            cached = await preview.generate(mode, root_id, target, rel)
        except preview.PreviewError as exc:
            logger.warning("[media] %s failed %s: %s", mode, target.name, exc)
            return _fail(exc.message, 404 if exc.code == "preview_unavailable" else 500, exc.code)
        resp = web.FileResponse(cached)
        resp.headers["Content-Type"] = "video/mp4" if mode == "preview" else "image/jpeg"
        resp.headers["Cache-Control"] = "no-store"
        return resp
    try:
        ctype = files.media_type(target)
    except files.FileError as exc:
        return _fail(exc.message, 400, exc.code)
    resp = web.FileResponse(target)
    resp.headers["Content-Type"] = ctype
    resp.headers["Cache-Control"] = "no-store"
    return resp


@routes.post("/studio/media/delete")
async def media_delete(request):
    """删一条素材：只删文件，目录留着 —— 三棵根里都是用户自己铺的层级。"""
    try:
        payload = await request.json()
    except Exception:
        return _fail("请求体不是 JSON", code="media_body_invalid")
    parsed = parse_id((payload or {}).get("id", ""))
    if parsed and parsed[0] == "cloud":
        return _fail("云端素材是只读根：本机缓存的那份不删（要腾空间就清缓存目录）",
                     403, "media_root_readonly")
    root_id, rel, target, blocked = _resolve_id((payload or {}).get("id", ""))
    if blocked:
        return blocked
    try:
        target.unlink()
    except OSError as exc:
        return _fail(f"删除失败：{exc}", 500, "media_delete_failed")
    return web.json_response({"success": True, "id": f"{root_id}/{rel}", "path": str(target)})


@routes.post("/studio/media/take")
async def media_take(request):
    """取用为引擎素材：复制进输入根，交回引擎能直接吃的 `path` 与全套直链。

    取代旧的 `copy_to_input`。返回形状与 `/engine/uploads` 逐位一致（`asset_row` 同一件）：
    从素材库挑现成的、和从本地上传一份，前端从此读同一种响应。
    """
    try:
        payload = await request.json()
    except Exception:
        return _fail("请求体不是 JSON", code="media_body_invalid")
    parsed = parse_id((payload or {}).get("id", ""))
    if parsed and parsed[0] == "cloud":
        return await _cloud_take(request, parsed[1])
    _root_id, _rel, target, blocked = _resolve_id((payload or {}).get("id", ""))
    if blocked:
        return blocked
    ext = target.suffix.lower()
    if ext not in uploads.ALLOWED_EXT:
        return _fail(f"引擎不收这一类素材：{ext or '(无扩展名)'}",
                     400, "media_copy_type_unsupported")
    stem, ext = fsutil.drop_name(target.name)
    dest = fsutil.unique_path(paths.input_root(), stem, ext)
    shutil.copyfile(target, dest)
    return web.json_response({"success": True, **asset_row("input", dest, _token(request))},
                             status=201)

