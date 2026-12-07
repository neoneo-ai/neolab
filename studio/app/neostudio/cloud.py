"""云端素材根（OSS 预设库）：索引按需缓存，文件按需单发下载，不是一次性全量同步。

坐标口径与素材库三棵根一致：`cloud/<目录>/<文件名>`。这一棵**不落全量**——
本地只有「看过的目录的索引」与「取用过的文件」，其余留在云端。

索引形状（v2，云端真值）：

    index.json          {version, generated_at, base_url,
                         directories: {<目录>: {count, index, rev, covers[], tags[]}}}
    <目录>/index.json   {version, name, generated_at,
                         items: [{filename, type, size, mtime, txt_content,
                                  thumbnail, preview?}]}

三条口径：
1. **`rev` 是目录索引的唯一失效依据**：主索引里每个目录带 `rev`，本地缓存的目录索引
   记下它，`rev` 变了才重取；没变就用缓存，不每次都打云端。
2. **离线回落**：云端不可达时一律回落到本地缓存（主索引与目录索引都是缓存文件）；
   连缓存都没有才显式报 `cloud_offline` —— 不空转，也不假装「暂无数据」。
3. **单文件原子下载**：`.tmp` + `os.replace`，半份文件不会留在缓存根里；
   缩略图落 `data/cloud/.thumb/`（隐藏目录，浏览树与清单都不认它）。

云端地址与源端 `studio/configs/oss_presets.json` 同一份值；`data/configs/oss_presets.json`
存在时逐键覆盖（换桶、关掉云端都改这一份，不改代码）。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from aiohttp import ClientError, web

from neostudio import files, fsutil, keys, paths

logger = logging.getLogger(__name__)

INDEX_FILENAME = "index.json"
INDEX_CACHE_NAME = "_index.json"
THUMB_DIRNAME = ".thumb"
PREVIEW_DIRNAME = ".preview"
TAG_PROMPTS = "prompts"
TAG_CHARACTER_SHEET = "character-sheet"
# 主索引里这两个名字是发布产物（缩略图 / 预览），不是一棵可导航的目录。
ARTIFACT_DIRS = ("thumbnails", "previews")

DEFAULT_CONFIG = {
    "enabled": True,
    "index_url": "https://mediai.oss-cn-hangzhou.aliyuncs.com/neo/presets/index.json",
    "base_url": "https://mediai.oss-cn-hangzhou.aliyuncs.com/neo/presets",
    "sync_interval_hours": 24,
}
INDEX_TIMEOUT = 30
FILE_TIMEOUT = 180
FILE_BYTES_MAX = 200 * 1024 * 1024
LIST_LIMIT_MAX = 500

routes = web.RouteTableDef()


class CloudError(Exception):
    """云端层的显式错误：code 原样进响应体，不粉饰成「云端不可用」。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def config() -> dict:
    """云端配置：随包默认值 + `data/configs/oss_presets.json` 逐键覆盖。"""
    merged = dict(DEFAULT_CONFIG)
    override = fsutil.read_json(paths.configs_dir() / "oss_presets.json", "oss") or {}
    for key in DEFAULT_CONFIG:
        if key in override:
            merged[key] = override[key]
    return merged


def _inside(root: Path, rel) -> Path:
    """root 内的相对路径（**不要求已存在**）：绝对路径 / 盘符 / `..` / 空段全在这一层挡掉。

    `files.resolve_in` 只认已存在的文件，云端坐标在落盘之前就要算出落点，用它必给
    `file_not_found` —— 这一条是「形状安全」，那一条是「落点真实」，两道门都要过。
    """
    clean = str(rel or "").replace("\\", "/").strip("/")
    parts = [p for p in clean.split("/") if p]
    if not parts or ":" in clean or any(p in (".", "..") for p in parts):
        raise CloudError("cloud_path_forbidden", f"云端坐标里的路径段不安全：{rel}")
    base = Path(os.path.normpath(str(root)))
    target = Path(os.path.normpath(str(base.joinpath(*parts))))
    if target != base and base not in target.parents:
        raise CloudError("cloud_path_forbidden", f"云端坐标越出缓存根：{rel}")
    return target


def cloud_dir() -> Path:
    """云端缓存根：目录索引、下载来的原文件与缩略图缓存全在这一个目录里。"""
    directory = paths.cloud_dir()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def index_cache_path() -> Path:
    return cloud_dir() / INDEX_CACHE_NAME


def thumb_cache_dir() -> Path:
    directory = cloud_dir() / THUMB_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def preview_cache_dir() -> Path:
    """云端预览小片的本地缓存根：发布侧压好的那份下载到这里，本机不重压。"""
    directory = cloud_dir() / PREVIEW_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def dir_cache_dir(name: str) -> Path:
    """一个云端目录的本地落点：索引与下载来的原文件都在这层（`cloud/<目录>/`）。"""
    base = _inside(cloud_dir(), name)
    base.mkdir(parents=True, exist_ok=True)
    return base


def dir_index_path(name: str) -> Path:
    return dir_cache_dir(name) / INDEX_FILENAME


# 进程内的主索引新鲜度：缓存文件是跨重启的底座，这一层只挡「同一会话里反复打云端」。
_STATE: dict = {"fetched_at": 0.0, "index": None}


def reset_cloud_state() -> None:
    """清进程内新鲜度（测试与强制刷新用）。"""
    _STATE["fetched_at"] = 0.0
    _STATE["index"] = None


def _base_url(cfg: dict) -> str:
    return str(cfg.get("base_url") or DEFAULT_CONFIG["base_url"]).rstrip("/")


def _url_for(cfg: dict, rel) -> str:
    """云端相对路径 → 可取地址：中文与空格按 OSS 的口径转义，目录分隔符留着。"""
    clean = str(rel or "").replace("\\", "/").lstrip("/")
    return f"{_base_url(cfg)}/{quote(clean, safe='/~')}"


async def _fetch_json(url: str) -> dict:
    import aiohttp

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=INDEX_TIMEOUT)) as session:
        async with session.get(url) as resp:
            if resp.status != 200:
                raise CloudError("cloud_index_status", f"云端索引返回 HTTP {resp.status}")
            body = await resp.read()
    data = json.loads(body.decode("utf-8"))
    if not isinstance(data, dict):
        raise CloudError("cloud_index_invalid", "云端索引顶层不是对象")
    return data


async def _fetch_file(url: str, dest: Path) -> Path:
    """单文件原子下载：`.tmp` 落全再 `os.replace`，半份文件不会留在缓存根里。"""
    import aiohttp

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    got = 0
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=FILE_TIMEOUT)) as session:
            async with session.get(url) as resp:
                if resp.status != 200:
                    raise CloudError("cloud_download_status", f"云端文件返回 HTTP {resp.status}")
                with open(tmp, "wb") as sink:
                    async for chunk in resp.content.iter_chunked(1 << 16):
                        got += len(chunk)
                        if got > FILE_BYTES_MAX:
                            raise CloudError("cloud_download_too_large",
                                             f"云端文件超过 {FILE_BYTES_MAX // (1024 * 1024)}MB 上限")
                        sink.write(chunk)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def main_index_cached() -> dict | None:
    """本地那份主索引：读不到给 None（离线且从没同步过）。"""
    return fsutil.read_json(index_cache_path(), "cloud index")


async def main_index(force: bool = False) -> dict:
    """主索引：新鲜期内存 → 打云端 → 云端挂了回落缓存 → 没缓存才显式报错。

    新鲜度只记在进程内（`sync_interval_hours`）：重启后第一发请求会打云端（主索引 9KB），
    打不动就用缓存那份，缓存也没有就是 `cloud_offline`。
    """
    cfg = config()
    if not cfg.get("enabled") or not cfg.get("index_url"):
        raise CloudError("cloud_disabled", "云端素材根未启用（configs/oss_presets.json）")
    window = fsutil.num(cfg.get("sync_interval_hours"), 24) * 3600.0
    if not force and _STATE["index"] and (time.time() - _STATE["fetched_at"]) < window:
        return _STATE["index"]
    try:
        index = await _fetch_json(str(cfg["index_url"]))
    except (ClientError, CloudError, OSError, ValueError) as exc:
        cached = main_index_cached()
        if not cached:
            raise CloudError("cloud_offline", f"云端索引取不到且本地无缓存：{exc}") from exc
        logger.warning("[cloud] index fetch failed, falling back to cache: %s", exc)
        _STATE["index"], _STATE["fetched_at"] = cached, time.time()
        return cached
    fsutil.write_json_atomic(index_cache_path(), index)
    _STATE["index"], _STATE["fetched_at"] = index, time.time()
    return index


def dir_entry(index: dict | None, name: str) -> dict:
    entry = ((index or {}).get("directories") or {}).get(name)
    return entry if isinstance(entry, dict) else {}


def dirs_of(index: dict | None) -> list:
    """主索引里的可导航目录名：排除 `_root`、内嵌索引条目与发布产物目录。"""
    out = []
    for name in ((index or {}).get("directories") or {}):
        item = str(name or "")
        if not item or item == "_root" or item.endswith("/index.json") or item in ARTIFACT_DIRS:
            continue
        out.append(item)
    return out


def dir_count(index: dict | None, name: str) -> int:
    """目录计数：v2 主索引声明 `count`，旧版索引数 `items`。"""
    entry = dir_entry(index, name)
    if "count" in entry:
        return int(fsutil.num(entry.get("count"), 0))
    return len(entry.get("items") or [])


def dir_tags(index: dict | None, name: str) -> list:
    raw = dir_entry(index, name).get("tags")
    if not isinstance(raw, list):
        return []
    out = []
    for tag in raw:
        low = str(tag or "").strip().lower()
        if low and low not in out:
            out.append(low)
    return out


def _rev_of(entry: dict) -> str:
    return str(entry.get("rev") or entry.get("generated_at") or "")


def _rev_stamp(rev: str) -> int:
    """`rev`（ISO 串）→ epoch 秒：认不出给 0（卡片不显示时间，不编一个）。"""
    text = str(rev or "").strip()
    if not text:
        return 0
    try:
        return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp())
    except ValueError:
        return 0


async def dir_index(name: str, force: bool = False) -> dict:
    """目录索引：缓存里那份的 `rev` 与主索引一致就用缓存，不一致才重取；取不到回落缓存。"""
    cfg = config()
    index = await main_index()
    entry = dir_entry(index, name)
    if not entry:
        raise CloudError("cloud_dir_unknown", f"云端没有这个目录：{name}")
    cached = fsutil.read_json(dir_index_path(name), "cloud dir index")
    rev = _rev_of(entry)
    if cached and not force and rev and str(cached.get("rev") or "") == rev:
        return cached
    target = str(entry.get("index") or f"{name}/{INDEX_FILENAME}")
    try:
        data = await _fetch_json(_url_for(cfg, target))
    except (ClientError, CloudError, OSError, ValueError) as exc:
        if not cached:
            raise CloudError("cloud_offline",
                             f"云端目录索引取不到且本地无缓存：{name}（{exc}）") from exc
        logger.warning("[cloud] dir index fetch failed for %s, falling back: %s", name, exc)
        return cached
    data["rev"] = rev
    data.setdefault("name", name)
    fsutil.write_json_atomic(dir_index_path(name), data)
    return data


def items_of(dir_data: dict | None) -> list:
    raw = (dir_data or {}).get("items")
    return [item for item in (raw if isinstance(raw, list) else []) if isinstance(item, dict)]


def kind_of(ext: str) -> str:
    """浏览归类：口径与素材库三棵根同一份（fsutil 那三张表）。"""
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


def thumb_ok_ext(ext: str) -> bool:
    return ext in fsutil.THUMB_OK_EXT


def item_kind(item: dict) -> str:
    """云端 `type` 优先；认不出按扩展名落回本地那套归类（两边归类本就同源）。"""
    declared = str(item.get("type") or "").strip().lower()
    if declared in ("image", "video", "audio", "text"):
        return declared
    return kind_of(Path(str(item.get("filename") or "")).suffix.lower())


def cached_file(name: str, filename: str) -> Path | None:
    """已缓存的原文件：没缓存或坐标不安全都给 None（不触发下载，读侧自己决定）。"""
    try:
        target = _inside(cloud_dir(), f"{name}/{filename}")
    except CloudError:
        return None
    return target if target.is_file() else None


def item_row(name: str, item: dict) -> dict:
    """目录索引里的一条 → 素材行（与本地根那条同形状，直链由 media 层补）。

    `w`/`h` 给 0：云端索引没有像素，前端按默认比例铺卡，取到本地后才有真值。
    """
    filename = str(item.get("filename") or "")
    ext = Path(filename).suffix.lower()
    return {"id": f"cloud/{name}/{filename}", "name": f"{name}/{filename}",
            "basename": filename, "kind": item_kind(item), "ext": ext,
            "size": int(fsutil.num(item.get("size"), 0)),
            "modified": int(fsutil.num(item.get("mtime"), 0)),
            "w": 0, "h": 0,
            "thumb_ok": thumb_ok_ext(ext),
            "has_text": bool(str(item.get("txt_content") or "")),
            # 发布侧压好预览的才铺预览位：没压的卡片落静封面，不给它留一发注定 404 的请求
            "has_preview": bool(str(item.get("preview") or "")),
            "cached": bool(cached_file(name, filename))}


def list_cloud(name: str, data: dict, limit: int, offset: int, kind: str = "") -> dict:
    """一层云端清单：云端只有一层目录，这一层没有子目录；条目按 mtime 倒序，分页。"""
    rows = [item_row(name, item) for item in items_of(data)]
    rows = [row for row in rows if row["basename"]]
    if kind:
        rows = [row for row in rows if row["kind"] == kind]
    rows.sort(key=lambda row: row["modified"], reverse=True)
    limit = max(0, min(limit, LIST_LIMIT_MAX))
    offset = max(0, offset)
    return {"id": f"cloud/{name}", "root": "cloud", "path": str(dir_cache_dir(name)),
            "dirs": [], "total": len(rows), "offset": offset, "limit": limit,
            "items": rows[offset:offset + limit],
            "truncated": offset + limit < len(rows)}


def thumb_path(thumb_rel: str, rev: str) -> Path:
    """缩略图缓存落点：键含云端缩略图路径与目录 `rev`，云端重发过的目录自然是新键。"""
    raw = f"{thumb_rel}|{rev}"
    return thumb_cache_dir() / (hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24] + ".jpg")


def thumb_url(thumb_rel: str, rev: str, token: str = "") -> str:
    """云端缩略图直链：走云端素材端点的 `mode=thumb` + `thumb=`，前端从此不碰云端地址。"""
    return f"/studio/media/asset?mode=thumb&root=cloud&thumb={quote(str(thumb_rel).replace(chr(92), '/'), safe='~')}" + \
           (f"&rev={quote(rev, safe='')}" if rev else "") + \
           (f"&neo_token={quote(token, safe='')}" if token else "")


def preview_path(preview_rel: str, rev: str) -> Path:
    """预览小片的缓存落点：键含云端预览路径与目录 `rev`，与 `thumb_path` 同一口径。"""
    raw = f"{preview_rel}|{rev}"
    return preview_cache_dir() / (hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24] + ".mp4")


def root_dirs_payload(index: dict, token: str = "") -> dict:
    """云端根那一层：目录卡（计数 / 封面 / 标签 / 本地缓存没缓存），根下没有散文件。"""
    dirs = []
    for name in dirs_of(index):
        entry = dir_entry(index, name)
        rev = _rev_of(entry)
        cover, cover_url = "", ""
        for item in (entry.get("covers") if isinstance(entry.get("covers"), list) else []):
            filename = str((item or {}).get("filename") or "")
            if not filename:
                continue
            cover = f"cloud/{name}/{filename}"
            thumb_rel = str((item or {}).get("thumbnail") or "")
            if thumb_rel:
                cover_url = thumb_url(thumb_rel, rev, token)
            break
        dirs.append({"id": f"cloud/{name}", "name": name, "kind": "dir",
                     "count": dir_count(index, name),
                     "modified": _rev_stamp(rev),
                     "cover": cover, "cover_url": cover_url,
                     "tags": dir_tags(index, name), "rev": rev,
                     "cached": dir_index_path(name).is_file()})
    return {"id": "cloud", "root": "cloud", "path": str(cloud_dir()),
            "dirs": dirs, "total": 0, "offset": 0, "limit": 0,
            "items": [], "truncated": False}


def find_item(name: str, filename: str) -> dict:
    """目录索引里的那一条（要 `thumbnail` / `preview` 这些云端相对路径时用）。"""
    cached = fsutil.read_json(dir_index_path(name), "cloud dir index") or {}
    for item in items_of(cached):
        if str(item.get("filename") or "") == filename:
            return item
    raise CloudError("cloud_item_unknown", f"云端目录索引里没有这一条：{name}/{filename}")


def item_text(name: str, filename: str) -> str:
    """那条的正文（发布侧存的旁车预览）：不下载原文件就能拿到，`mode=text` 吃这一条。"""
    return str(find_item(name, filename).get("txt_content") or "")


def item_text_in(data: dict, name: str, filename: str) -> str:
    """同上，但正文取自**手上那份目录索引**：调用方刚 `await dir_index()` 完就用这一条。"""
    for item in items_of(data):
        if str(item.get("filename") or "") == filename:
            return str(item.get("txt_content") or "")
    raise CloudError("cloud_item_unknown", f"云端目录索引里没有这一条：{name}/{filename}")


async def ensure_file(name: str, filename: str) -> Path:
    """把一份云端原文件取到本地缓存（已缓存直接给）；落点走 `resolve_in` 挡穿越。"""
    cfg = config()
    hit = cached_file(name, filename)
    if hit:
        return hit
    dest = _inside(cloud_dir(), f"{name}/{filename}")
    try:
        await _fetch_file(_url_for(cfg, f"{name}/{filename}"), dest)
    except (ClientError, CloudError, OSError, ValueError) as exc:
        raise CloudError("cloud_download_failed", f"云端文件下载失败：{exc}") from exc
    return dest


async def ensure_thumb(thumb_rel: str, rev: str = "") -> Path:
    """把一份云端缩略图取到本地缓存（已缓存直接给）。"""
    cfg = config()
    cache = thumb_path(thumb_rel, rev)
    if cache.is_file():
        return cache
    try:
        await _fetch_file(_url_for(cfg, thumb_rel), cache)
    except (ClientError, CloudError, OSError, ValueError) as exc:
        raise CloudError("cloud_download_failed", f"云端缩略图下载失败：{exc}") from exc
    return cache


def cached_preview(preview_rel: str, rev: str = "") -> Path | None:
    """已缓存的云端预览小片：没缓存给 None（不触发下载，读侧自己决定要不要联网）。"""
    cache = preview_path(preview_rel, rev)
    return cache if cache.is_file() else None


async def ensure_preview(preview_rel: str, rev: str = "") -> Path:
    """把一份云端预览小片取到本地缓存（已缓存直接给）。

    与 `ensure_thumb` 同一条口，只是产物是发布侧压好的 480p 静音片：卡片自动播吃这一发，
    比下载原片小一到两个数量级 —— 这是词库页与云端视频卡能自动播的全部依据。
    """
    cfg = config()
    cache = preview_path(preview_rel, rev)
    if cache.is_file():
        return cache
    # 云端关了就不联网：显式说未启用（与 `main_index` 同一口径），不拿默认 base_url 去撞公网
    if not cfg.get("enabled"):
        raise CloudError("cloud_disabled", "云端素材根未启用（configs/oss_presets.json）")
    try:
        await _fetch_file(_url_for(cfg, preview_rel), cache)
    except (ClientError, CloudError, OSError, ValueError) as exc:
        raise CloudError("cloud_download_failed", f"云端预览下载失败：{exc}") from exc
    return cache


def status_payload() -> dict:
    """云端根的状态：启没启用、缓存了没有、缓存了哪些目录与几份文件。不打云端。"""
    cfg = config()
    cached = main_index_cached()
    dirs = dirs_of(cached)
    cached_dirs = [name for name in dirs if dir_index_path(name).is_file()]
    files_cached = 0
    for name in cached_dirs:
        base = dir_cache_dir(name)
        files_cached += sum(1 for p in base.iterdir()
                            if p.is_file() and p.name != INDEX_FILENAME)
    return {"enabled": bool(cfg.get("enabled")),
            "index_url": str(cfg.get("index_url") or ""),
            "base_url": _base_url(cfg),
            "index_cached": bool(cached),
            "index_path": str(index_cache_path()),
            "generated_at": str((cached or {}).get("generated_at") or ""),
            "dirs": len(dirs),
            "dirs_cached": len(cached_dirs),
            "files_cached": files_cached,
            "items_total": sum(dir_count(cached, name) for name in dirs),
            "cache_dir": str(cloud_dir()),
            "sync_interval_hours": fsutil.num(cfg.get("sync_interval_hours"), 24)}


def _fail(text: str, status: int = 400, code: str = "cloud_bad_request") -> web.Response:
    return web.json_response({"success": False, "code": code, "error": text}, status=status)


def error_response(exc: Exception) -> web.Response:
    """云端/文件层错误 → 响应：状态码在这里定一次，调用方不再各自映射。"""
    if isinstance(exc, CloudError):
        status = {"cloud_dir_unknown": 404, "cloud_item_unknown": 404,
                  "cloud_offline": 503, "cloud_disabled": 503,
                  "cloud_path_forbidden": 403,
                  "cloud_download_failed": 502, "cloud_download_status": 502,
                  "cloud_download_too_large": 413,
                  "cloud_index_status": 502, "cloud_index_invalid": 502}.get(exc.code, 400)
        return _fail(exc.message, status, exc.code)
    if isinstance(exc, files.FileError):
        status = {"file_not_found": 404, "path_forbidden": 403}.get(exc.code, 400)
        return _fail(exc.message, status, exc.code)
    return _fail(f"云端素材读取失败：{type(exc).__name__}: {exc}", 500, "cloud_read_failed")


@routes.get("/studio/cloud/status")
async def cloud_status(request):
    """云端根状态：不打云端，只报本地缓存那一份（进页面就读这一条）。"""
    return web.json_response({"success": True, **status_payload()})


@routes.post("/studio/cloud/refresh")
async def cloud_refresh(request):
    """强制重取主索引（带 `dir` 时连那一层的目录索引一起重取），并镜像云端提示词目录。

    镜像挂在刷新之后：提示词库的卡片单位是 `presets/` 里的 .txt，只刷索引的话云端新发的条
    进不了池子、删掉的条还留在池子里。镜像坏了不把刷新判失败 —— 索引已经换新，素材页照常用。
    """
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    name = str((payload or {}).get("dir") or "").strip().strip("/")
    try:
        index = await main_index(force=True)
        if name:
            await dir_index(name, force=True)
    except Exception as exc:
        return error_response(exc)
    mirror: dict = {}
    try:
        from neostudio import prompt_mirror   # 局部导入：prompt_mirror 吃 cloud，顶层互相导入会绕死
        mirror = await prompt_mirror.sync_prompt_mirror(index)
    except Exception as exc:
        logger.warning("[cloud] 云端提示词镜像失败：%s", exc)
        mirror = {"error": f"{type(exc).__name__}: {exc}"}
    return web.json_response({"success": True, "dirs": len(dirs_of(index)),
                              "mirror": mirror, **status_payload()})
