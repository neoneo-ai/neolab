"""提示词库读侧（M9f 源端形状）：presets / custom 两池、标签索引、封面 sidecar、视频池、云端镜像。

词库形态（`data/prompts/`，与源端 `studio/prompt_names.py` 同口径，数据根隔离不继承源端资产）：

| 形态           | 落点                                        | 谁往里写                          |
| -------------- | ------------------------------------------- | --------------------------------- |
| 预设池（只读） | `presets/<目录>/<条>.txt`                   | 云端镜像 `prompt_mirror.py`       |
| 自定义池       | `custom/<条>.txt`、`custom/video/<条>.txt`  | 用户与迁移链                      |
| 标签索引       | `presets/_tags_index.json`、`custom/_tags_index.json` | 镜像与写侧        |
| 封面 sidecar   | `<条>.jpg` + `<条>.cover.json`              | 镜像（512px 长边）与写侧          |
| 分家标记       | `custom/_kind_split.json`                   | 旧平铺分家那一次                  |

三条口径：
1. 扫描名 = 池内相对名（`人物/武士`、`video/couple/地铁`）。首段 `video/` 是池子标记（视频池），
   这条规则后端只有这一处出处，前端只有 `web/src/lib/prompts-view.ts` 那一处。
2. 整篇正文不在列表里读：列表扫的是目录，摘要只按名字开那一页的文件。
3. 以 `_` 开头的文件是索引与记账，不是提示词。

旧平铺（M9e 之前躺在 `data/prompts/` 根层的 `.txt`）在第一次读取时自动搬进 `custom/`，
再按正文特征把明显是视频的搬进 `custom/video/`；判过的记进标记，不逐次重扫整池。

移植自源端 `studio/prompt_names.py` 的读侧。写侧在 M11 补齐：存（`save_prompt`）、删、设封面
三条都在这一份里，且只认 custom 池 —— 预设池是云端镜像的落点，界面上不铺那颗只会 403 的钮。
读侧全部走线程池：扫描是纯文件 IO，不能把事件循环堵住。
"""
from __future__ import annotations

import asyncio
import logging
import os
import random
import re
import shutil
import time
from pathlib import Path

from aiohttp import web

from neostudio import cloud, files, fsutil, media, paths

logger = logging.getLogger(__name__)

PREVIEW_CHARS = 220
PREVIEW_MAX_NAMES = 60
RANDOM_MAX = 16
LINES_LIMIT_MAX = 1000
COVER_SUFFIX = ".jpg"
COVER_EXTS = (".jpg", ".jpeg", ".png", ".webp")
COVER_SOURCE_SUFFIX = ".cover.json"
COVER_MAX_SIDE = 512
COVER_QUALITY = 85
TAGS_FILENAME = "_tags_index.json"
KIND_SPLIT_FILENAME = "_kind_split.json"
KIND_VIDEO = "video"
KIND_IMAGE = "image"
SOURCES = ("custom", "presets")

# 写侧（M11）：存一条提示词的封顶。名字最多 6 段、正文 20000 字 —— 一条 20000 字的提示词
# 落进引擎就是整条 prompt 进文本编码器，出图侧早就截掉了，存在盘上只是看着长。
PROMPT_TEXT_MAX = 20000
NAME_SEG_MAX = 60
NAME_SEGMENTS_MAX = 6
SAVE_SOURCES = ("custom", KIND_VIDEO)

routes = web.RouteTableDef()


def _fail(text: str, status: int = 400, code: str = "prompts_bad_request") -> web.Response:
    return web.json_response({"success": False, "code": code, "error": text}, status=status)


def prompts_root() -> Path:
    root = paths.prompts_dir()
    root.mkdir(parents=True, exist_ok=True)
    return root


def pool_dir(source: str) -> Path:
    """一个来源的池根：presets 是云端镜像的落点（只读），custom 是用户自己的。"""
    directory = prompts_root() / (source if source in SOURCES else "custom")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def tags_file(source: str) -> Path:
    """来源对应的标签索引：presets 与 custom 各一份（源端同形状，镜像只动 presets 那份）。"""
    return pool_dir(source) / TAGS_FILENAME


def load_tags_index(path: Path) -> dict:
    """一份标签索引：文件缺失或被外部编辑器写坏时当空表，不阻断条目扫描。"""
    raw = fsutil.read_json(path, "prompt tags")
    if not isinstance(raw, dict):
        return {}
    out = {}
    for name, value in raw.items():
        key = fsutil.text(name, 200).strip("/")
        tags = [fsutil.text(tag, 40) for tag in (value if isinstance(value, list) else [])]
        tags = [tag for tag in tags if tag]
        if key and tags:
            out[key] = tags
    return out


def save_tags_index(path: Path, index: dict) -> None:
    """标签索引原子写：`.tmp` 落全再换，半途断盘不会留下一份坏索引。"""
    fsutil.write_json_atomic(path, index)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""


def cover_of(txt_path: Path) -> Path | None:
    """正文旁边那张封面 sidecar：`<条>.jpg`（源端口径），旧形状的 png/webp 一并认。"""
    stem = txt_path.with_suffix("")
    for ext in COVER_EXTS:
        candidate = stem.with_suffix(ext)
        if candidate.is_file():
            return candidate
    return None


def cover_media_of(cover: Path, token: str = "") -> dict:
    """封面那条指针（`<条>.cover.json`）：视频池卡片自动播的就是它记的那条成片。

    指针记的是云端来路（`subfolder = cloud/<目录>` + `filename` + `kind`）。这里顺手把它
    翻成我们自己的直链（`local=1`，只吃本机缓存那份）—— 前端从此不认云端地址，也不联网。
    云端来路顺手带一枚 `cached`：镜像只把 512px 封面落到正文旁边，原文件常常没落盘，
    `local=1` 那条口对没缓存的坐标是显式 404（`media.py:_cloud_local`）—— 灯箱照着直链铺图
    就是一张破图。缓存与否只有在这一位说得清，前端照着它退回 sidecar 那张。
    """
    data = fsutil.read_json(cover.parent / f"{cover.stem}{COVER_SOURCE_SUFFIX}", "prompt cover source")
    if not isinstance(data, dict) or not data.get("filename"):
        return {}
    filename = str(data["filename"])
    subfolder = str(data.get("subfolder") or "").strip("/")
    media_row = {"filename": filename, "subfolder": subfolder,
                 "kind": data.get("kind") if data.get("kind") in ("image", "video") else "image"}
    width, height = data.get("w"), data.get("h")
    if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
        media_row["w"], media_row["h"] = width, height
    if subfolder.startswith("cloud/"):
        name = subfolder[6:]
        rel = f"{name}/{filename}"
        media_row["src"] = media.asset_url("cloud", rel, "file", token, local=True)
        media_row["url"] = media.asset_url("cloud", rel, "thumb", token, local=True)
        media_row["cached"] = cloud.cached_file(name, filename) is not None
        if media_row["kind"] == "video":
            # 卡片自动播吃发布侧压好的那一片（`previews/<目录>/<名>.mp4`，480p 静音）。
            # 这一条**不**走 `local=1`：词库页一屏十几张视频卡，逐张下载原片就是把首屏交给带宽 ——
            # 预览小片比原片小一到两个数量级，按需下载才铺得开。原片那条（`src`，灯箱本体）照旧
            # `local=1` + `cached`，本机没缓存就退回静封面。
            # 只认落盘的目录索引（不联网）：索引没缓存过就不发这一条，卡片落静封面，不留 404。
            try:
                has_preview = bool(str(cloud.find_item(name, filename).get("preview") or ""))
            except cloud.CloudError:
                has_preview = False
            if has_preview:
                media_row["preview_src"] = media.asset_url("cloud", rel, "preview", token)
    return media_row


def scan_prompts(source: str, token: str = "") -> list:
    """一个来源的全部条目：扫描名、标签、来源、体积与修改时间、封面与封面指针。

    标签索引按来源读一次交进扫描：每个 .txt 各开一遍同一份索引的话，一次列表就是上千次
    文件打开 —— 源端在 SMB 上踩过的坑，我们在本地同样不逐文件开。
    """
    base = pool_dir(source)
    tags = load_tags_index(tags_file(source))
    rows = []
    for path in base.rglob("*.txt"):
        rel = path.relative_to(base).as_posix()
        if path.name.startswith("_") or "/_" in rel:
            continue
        st = path.stat()
        row = {"name": rel[:-4], "source": source, "tags": tags.get(rel[:-4], []),
               "size": st.st_size, "modified": int(st.st_mtime), "_mtime": int(st.st_mtime),
               "has_cover": False, "cover_v": 0}
        cover = cover_of(path)
        if cover is not None:
            row["has_cover"] = True
            # cover 是 sidecar 的文件名（源端口径：有封面就是真名，空就是没有）。
            # 卡片图位与灯箱本体都认这一位，has_cover 留给旧调用方不炸。
            row["cover"] = cover.name
            row["cover_v"] = int(cover.stat().st_mtime)
            media_row = cover_media_of(cover, token)
            if media_row:
                row["cover_media"] = media_row
        rows.append(row)
    return rows


def attach_dir_covers(entries: list, token: str = "") -> None:
    """预设池里没封面 sidecar 的条目补上云端目录那张封面（只读本地缓存的主索引，不发网络请求）。

    镜像写过的条目自带 sidecar，卡片走 `has_cover`；镜像没跑过、或跑过时云端没给缩略图的条目
    从此也有图位 —— 随包预设池的卡片一直是文字位是源端的老问题，这一发就是补它。
    """
    index = cloud.main_index_cached()
    if not index:
        return
    by_pool = {}
    for name in cloud.dirs_of(index):
        if cloud.TAG_PROMPTS not in cloud.dir_tags(index, name):
            continue
        entry = cloud.dir_entry(index, name)
        rev = str(entry.get("rev") or entry.get("generated_at") or "")
        for item in (entry.get("covers") if isinstance(entry.get("covers"), list) else []):
            thumb_rel = str((item or {}).get("thumbnail") or "")
            if thumb_rel:
                by_pool[name.lower()] = (cloud.thumb_url(thumb_rel, rev, token), thumb_rel)
                break
    if not by_pool:
        return
    for row in entries:
        name = str(row.get("name") or "")
        if row.get("has_cover") or "/" in name:
            continue
        hit = by_pool.get(name.lower())
        if hit:
            url, thumb_rel = hit
            # filename 是这一位的门：前端认「有文件名才算有一张目录封面」，只给 URL 它读不出图位
            row["dir_cover"] = {"filename": thumb_rel.rsplit("/", 1)[-1],
                                "subfolder": f"cloud/{name}",
                                "cover_url": url}


def list_prompt_entries(token: str = "") -> list:
    """整份条目：custom 在前、presets 在后，组内按修改时间倒序（源端同序，@ 点名弹层同序）。"""
    groups = [scan_prompts("custom", token), scan_prompts("presets", token)]
    for group in groups:
        group.sort(key=lambda row: -row["modified"])
    combined = groups[0] + groups[1]
    attach_dir_covers(combined, token)
    return combined


def resolve_prompt_file(name: str) -> Path | None:
    """扫描名 → .txt 物理路径：`presets/` 前缀认预设池，其余 custom 优先、presets 兜底。

    越界判定走 `files.resolve_in`：绝对路径 / 盘符 / `..` 全在这一道挡掉，不静默截断。
    """
    raw = str(name or "").replace("\\", "/").strip("/")
    if not raw:
        return None
    if raw.startswith("presets/"):
        bases, raw = (pool_dir("presets"),), raw[len("presets/"):]
    else:
        bases = (pool_dir("custom"), pool_dir("presets"))
    for base in bases:
        try:
            return files.resolve_in(base, f"{raw}.txt", "提示词")
        except files.FileError:
            continue
    return None


def read_prompt_text(name: str) -> str | None:
    """按扫描名读整篇正文：选中那一发才打开文件。"""
    target = resolve_prompt_file(name)
    if target is None:
        return None
    return _read_text(target)


def prompt_preview_texts(names: list, token: str = "") -> dict:
    """一批提示词的卡片摘要：正文压成一行、截到 PREVIEW_CHARS。

    名字解析不到正文、正文是空的、文件开不动的都不落键 —— 卡片没有摘要位就落名字与标签，
    不给界面铺一句「读取失败」。
    """
    previews = {}
    for name in names:
        target = resolve_prompt_file(str(name or ""))
        if target is None:
            continue
        body = _read_text(target)
        line = " ".join(body.split())
        if not line:
            continue
        previews[str(name)] = line[:PREVIEW_CHARS] + ("…" if len(line) > PREVIEW_CHARS else "")
    return previews


def split_lines(text: str) -> list:
    """多行集合按空行分段：一段一条（源端 `collections/` 约定）。"""
    blocks, current = [], []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            if current:
                blocks.append(" ".join(current))
                current = []
            continue
        current.append(line)
    if current:
        blocks.append(" ".join(current))
    return [block for block in blocks if block]


def is_video_prompt(name: str) -> bool:
    """视频提示词 = 扫描名首段是 `video`（presets / custom 下的 video 目录，含其子目录）。"""
    return str(name or "").split("/")[0] == KIND_VIDEO


def pool_counts(rows: list) -> dict:
    """两池计数：图像 / 视频各多少条（顶栏那一行与池子 chip 都吃这一份）。"""
    video = sum(1 for row in rows if is_video_prompt(str(row.get("name") or "")))
    return {"image": len(rows) - video, "video": video}


# ---------- 旧平铺迁移（M9f）：根层 .txt → custom/，再按正文特征分家 ----------

# 视频提示词写的是「一段镜头里发生了什么」（运镜、首尾帧、时长、转场、配乐），图像提示词写的是
# 「一张图里有什么」。强标记是视频独有的说法记 1 分；弱标记（特写 / 画面这类构图词）在图像提示词
# 里也常出现，记半分。
_VIDEO_MARKERS = (
    "视频", "镜头", "运镜", "分镜", "首帧", "尾帧", "关键帧", "转场", "慢动作", "长镜头",
    "逐帧", "时长", "秒", "动画", "俯拍", "仰拍", "跟拍", "环绕", "景别", "出场",
    "入画", "走位", "节奏", "配乐", "音效", "对白", "影片", "片段", "一镜", "升格",
)
_WEAK_MARKERS = ("特写", "全景", "中景", "远景", "画面", "动态", "运动", "缓慢", "渐变", "音乐")
_EN_VIDEO_MARKERS = (
    "video", "footage", "clip", "timelapse", "slow motion", "tracking", "dolly", "pan",
    "tilt", "zoom", "sequence", "transition", "animation", "animated", "cinematic",
    "camera", "shot", "frames", "seconds", "scene", "film", "motion", "movement", "loop", "fade",
)
# 阈值照源端实测取 10：出厂视频预设多数在 12.5 分以上，一句话镜头脚本在 9 分以下，出厂图像预设
# （集合长文除外）在 4 分以下 —— 分家只做高置信移动，判错的代价在用户那边是一发能改的名字。
_VIDEO_KIND_SCORE = 10


def classify_prompt_kind(text: str) -> str:
    """按正文特征判一条提示词是视频还是图像：强标记记 1 分、构图词记 0.5 分，够阈值才算视频。"""
    low = (text or "").lower()
    score = sum((text or "").count(mark) for mark in _VIDEO_MARKERS)
    score += sum(len(re.findall(rf"\b{re.escape(mark)}\b", low)) for mark in _EN_VIDEO_MARKERS)
    score += 0.5 * sum((text or "").count(mark) for mark in _WEAK_MARKERS)
    return KIND_VIDEO if score >= _VIDEO_KIND_SCORE else KIND_IMAGE


def migrate_flat_prompts() -> list:
    """旧平铺搬进 `custom/`：M9e 之前 `data/prompts/` 根层直接躺着 .txt 与旧 `tags.json`。

    只动根层：`presets/` 与 `custom/` 是池子，`_` 开头的是索引与记账。旧索引的键就是扫描名，
    搬完原样落进 `custom/_tags_index.json`（扫描名不变，键就不用改）。根层没东西时不写盘。
    """
    root = prompts_root()
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return []
    flat = [p for p in entries
            if p.is_file() and p.suffix.lower() == ".txt" and not p.name.startswith("_")]
    trees = [p for p in entries if p.is_dir() and p.name not in SOURCES]
    if not flat and not trees:
        return []
    custom = pool_dir("custom")
    legacy_tags = load_tags_index(root / "tags.json")
    moved = []
    for path in flat:
        dest = custom / path.name
        if dest.exists():
            continue
        shutil.move(str(path), str(dest))
        moved.append(path.stem)
    for directory in trees:
        dest = custom / directory.name
        if dest.exists():
            continue
        shutil.move(str(directory), str(dest))
        moved.append(f"{directory.name}/")
    if not moved:
        return moved
    (root / "tags.json").unlink(missing_ok=True)
    if legacy_tags:
        save_tags_index(tags_file("custom"), legacy_tags)
    logger.info("[prompts] 旧平铺搬进 custom/：%d 项", len(moved))
    return moved


def kind_split_marker() -> Path:
    return pool_dir("custom") / KIND_SPLIT_FILENAME


def load_kind_split() -> dict:
    """读分家标记：文件缺失或被外部编辑器写坏时当「从没跑过」，全量判一遍。"""
    data = fsutil.read_json(kind_split_marker(), "prompt kind split")
    if not isinstance(data, dict):
        return {"done_at": 0.0, "moved": []}
    try:
        done_at = float(data.get("done_at", 0))
    except (TypeError, ValueError):
        done_at = 0.0
    moved = data.get("moved")
    return {"done_at": done_at, "moved": [str(m) for m in moved] if isinstance(moved, list) else []}


def rename_tags_keys(path: Path, renames: dict) -> None:
    """搬家后把标签索引的键改成新扫描名：索引不存在（下一次保存自会建）就没得改。"""
    if not renames:
        return
    index = load_tags_index(path)
    changed = [(old, new) for old, new in renames.items() if old in index]
    if not changed:
        return
    for old, new in changed:
        index[new] = index.pop(old)
    save_tags_index(path, index)


def migrate_custom_prompt_kinds() -> list:
    """旧平铺的自定义提示词分家：明显是视频的搬进 `custom/video/`，其余留在根层当图像。

    只扫 custom 根层 .txt（`video/` 与 `collections/` 的子树、`_` 前缀的索引与标记都不动），
    判过的记进 `_kind_split.json` 的 `done_at`，之后每次读取只判比它新的文件 —— 全量重扫就是
    每次读取逐个打开图像提示词。删掉这个标记等于重跑：搬走的不回到根层，留下的判法不变。
    """
    custom = pool_dir("custom")
    boundary = load_kind_split()["done_at"]
    moved, renames = [], {}
    try:
        entries = sorted(custom.iterdir())
    except OSError:
        return moved
    for path in entries:
        if not path.is_file() or path.suffix.lower() != ".txt" or path.name.startswith("_"):
            continue
        try:
            if int(path.stat().st_mtime) <= boundary:
                continue
        except OSError:
            continue
        if classify_prompt_kind(_read_text(path)) != KIND_VIDEO:
            continue
        video_dir = custom / KIND_VIDEO
        video_dir.mkdir(parents=True, exist_ok=True)
        dest = video_dir / path.name
        if dest.exists():
            continue
        shutil.move(str(path), str(dest))
        renames[path.stem] = f"{KIND_VIDEO}/{path.stem}"
        moved.append(f"{KIND_VIDEO}/{path.stem}")
    if not moved:
        return moved
    rename_tags_keys(tags_file("custom"), renames)
    # 标记只在这一趟真的搬了东西时写：每次读取多一发写盘没有意义
    fsutil.write_json_atomic(kind_split_marker(),
                             {"done_at": time.time(),
                              "moved": sorted(set(load_kind_split()["moved"]) | set(moved))})
    logger.info("[prompts] 自定义提示词分家进 video/：%d 条", len(moved))
    return moved


def migrate_prompts() -> dict:
    """读取前的两步迁移：旧平铺 → `custom/`，再按正文特征分家。返回各搬了多少。"""
    return {"flat_moved": len(migrate_flat_prompts()),
            "video_moved": len(migrate_custom_prompt_kinds())}


# ---------- 写侧（M9f）：设封面 / 删除 ----------
#
# 两条都只认 custom 池：`presets/` 是云端镜像与随包预设的代码目录，界面上不铺那颗只会 403 的
# 钮，后端同一处也挡 —— 界面挡一半、后端不挡，就是「换个入口照样改得动出厂预设」。

class PromptError(Exception):
    """写侧那一发的显式失败：状态与错误码由路由原样上屏，不静默截断。"""

    def __init__(self, message: str, status: int = 400, code: str = "prompts_bad_request"):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code


def pool_of_prompt(target: Path) -> str:
    """条目落在哪一池：`presets/` 在路径段里出现就是只读池。"""
    return "presets" if "presets" in target.parts else "custom"


def scan_key(name: str, source: str) -> str:
    """扫描名 → 标签索引里的键：索引按池存，键是池内相对名（`presets/foo` → `foo`）。"""
    prefix = f"{source}/"
    return name[len(prefix):] if name.startswith(prefix) else name


def cover_source_file(filename: str, subfolder: str) -> tuple:
    """素材库那一发（`filename` + `subfolder`，合起来是 `<根名>/<相对路径>`）→ 本机文件。

    坐标一律走 media 那四棵根（gallery / output / input / cloud）：设封面只吃本机在盘的那一份，
    云端根也一样 —— 拿不到就显式说，不在这发里联网。认不出 / 越界 / 不在盘各说各的。
    """
    rel = "/".join(p for p in (str(subfolder or "").strip("/"),
                               str(filename or "").strip("/")) if p)
    parsed = media.parse_id(rel)
    if parsed is None:
        raise PromptError(
            f"素材坐标认不出来：{rel or '(空)'}（要 gallery/… | output/… | input/… | cloud/…）",
            code="prompts_cover_source_missing")
    root_id, inside = parsed
    if not inside:
        raise PromptError("这条坐标指的是目录，设封面要指到具体素材",
                          code="prompts_cover_source_missing")
    try:
        return root_id, inside, files.resolve_in(media.root_dir(root_id), inside, "素材")
    except files.FileError as exc:
        raise PromptError(exc.message,
                          {"file_not_found": 404, "path_forbidden": 403}.get(exc.code, 400),
                          "prompts_cover_source_missing") from exc


def write_cover_sidecar(source: Path, cover: Path) -> tuple | None:
    """把一张素材落成正文旁边的封面 sidecar：512px 长边 JPEG，`.tmp` 写完再换。

    返回封面像素 `(w, h)` —— 卡片落位就定高，瀑布流不在画面到位之后整页重排。
    Pillow 读不动那张素材时给 None：不落半张图，原封面留着。
    """
    from PIL import Image, ImageOps

    tmp = cover.with_name(cover.name + ".tmp")
    try:
        with Image.open(source) as image:
            image = ImageOps.exif_transpose(image)
            image.thumbnail((COVER_MAX_SIDE, COVER_MAX_SIDE))
            if image.mode not in ("RGB", "L"):
                image = image.convert("RGB")
            image.save(tmp, "JPEG", quality=COVER_QUALITY)
        with Image.open(tmp) as done:
            size = (int(done.width), int(done.height))
    except Exception as exc:
        logger.warning("[prompts] 封面出图失败 %s：%s", source, exc)
        tmp.unlink(missing_ok=True)
        return None
    os.replace(tmp, cover)
    return size


def write_cover_pointer(cover: Path, filename: str, subfolder: str, kind: str,
                       size: tuple | None = None) -> None:
    """把封面的来路落在它旁边那条指针里：`<条>.cover.json`。

    指针说这张封面是那条视频截出来的，卡片就播它 —— 图像池的提示词也能有一张会动的封面。
    写坏了不影响封面本身：卡片落一张静封面，预览位空着。
    """
    row = {"filename": filename, "subfolder": subfolder, "kind": kind}
    if size and size[0] > 0 and size[1] > 0:
        row["w"], row["h"] = int(size[0]), int(size[1])
    fsutil.write_json_atomic(cover.parent / f"{cover.stem}{COVER_SOURCE_SUFFIX}", row)


def set_prompt_cover(name: str, filename: str, subfolder: str) -> dict:
    """把素材库那张产物钉成这条提示词的封面。成功返回条目要回填的那几位。"""
    entry = resolve_prompt_file(name)
    if entry is None:
        raise PromptError(f"提示词不存在：{name}", 404, "prompts_not_found")
    source = pool_of_prompt(entry)
    if source == "presets":
        raise PromptError("出厂预设是只读池，不能设封面", 403, "prompts_readonly_pool")
    root_id, rel, target = cover_source_file(filename, subfolder)
    ext = target.suffix.lower()
    if media.kind_of(ext) != KIND_IMAGE:
        raise PromptError(f"封面要一张图片，{ext or '(无扩展名)'} 出不了图",
                          400, "prompts_cover_type_unsupported")
    cover = entry.with_suffix(COVER_SUFFIX)
    size = write_cover_sidecar(target, cover)
    if not size:
        raise PromptError("那张素材读不动，出不了封面", 400, "prompts_cover_decode_failed")
    # 指针记的是完整坐标（`subfolder = "input"` + `filename = "shot.png"`，合起来是 `<根名>/<相对名>`）：
    # cover_media_of 就吃这一位翻直链，前端从此不认云端地址、也不联网
    coord = f"{root_id}/{rel}"
    write_cover_pointer(cover, target.name, coord.rsplit("/", 1)[0] if "/" in coord else "",
                        KIND_IMAGE, size)
    return {"name": name, "cover": cover.name, "cover_v": int(cover.stat().st_mtime),
            "w": size[0], "h": size[1], "source": source,
            "cover_source": coord}


def delete_prompt(name: str) -> dict:
    """删一条提示词与它旁边的封面 sidecar、指针，并把标签索引里那条键一起收。

    索引里留着那条键，筛子的标签计数就数到一张不存在的卡上（源端镜像同一口径）。
    """
    entry = resolve_prompt_file(name)
    if entry is None:
        raise PromptError(f"提示词不存在：{name}", 404, "prompts_not_found")
    source = pool_of_prompt(entry)
    if source == "presets":
        raise PromptError("出厂预设是只读池，不能删", 403, "prompts_readonly_pool")
    removed = ["txt"]
    entry.unlink(missing_ok=True)
    stem = entry.with_suffix("")
    for ext in COVER_EXTS:
        sidecar = stem.with_suffix(ext)
        if sidecar.is_file():
            sidecar.unlink()
            removed.append("cover")
    pointer = stem.with_suffix(COVER_SOURCE_SUFFIX)
    if pointer.is_file():
        pointer.unlink()
        removed.append("pointer")
    key = scan_key(name, source)
    index_path = tags_file(source)
    index = load_tags_index(index_path)
    if key in index:
        index.pop(key)
        save_tags_index(index_path, index)
        removed.append("tag")
    logger.info("[prompts] 删除 %s/%s：%s", source, key, "/".join(removed))
    return {"name": name, "source": source, "removed": removed}


def clean_prompt_name(raw) -> str:
    """扫描名归一（写侧）：只留「段 / 段」，段里的 `..`、盘符、反斜杠、前导 `_` 全在这一道挡掉。

    名字直接拼进落盘路径 —— 读侧有 `files.resolve_in` 兜底，写侧没有第二道闸，就在这里挡。
    """
    parts = []
    for seg in str(raw or "").replace("\\", "/").split("/"):
        item = fsutil.text(seg, NAME_SEG_MAX).strip().strip(".").strip("_")
        if not item or item == ".." or ":" in item:
            continue
        parts.append(item)
    return "/".join(parts[:NAME_SEGMENTS_MAX])


def save_prompt(name: str, text: str, source: str = "custom") -> dict:
    """存一条提示词进 custom 池：`source="video"` 落 `custom/video/`，同名只追加序号不覆盖。

    同名追加 `-1` / `-2`（源端口径）：把「当前这条提示词」存成一份新条目是高频动作（增强完存一份、
    反推完存一份），覆盖原条目就是把用户已有的那一份抹掉。
    """
    body = str(text or "").strip()
    if not body:
        raise PromptError("提示词正文是空的", 400, "prompts_text_empty")
    if len(body) > PROMPT_TEXT_MAX:
        raise PromptError(f"提示词正文超过 {PROMPT_TEXT_MAX} 字上限（当前 {len(body)} 字）",
                          413, "prompts_text_too_large")
    pool = "custom" if source in SAVE_SOURCES else ""
    if not pool:
        raise PromptError(f"来源只认 {' / '.join(SAVE_SOURCES)}（预设池只读）", 400, "prompts_source_invalid")
    rel = clean_prompt_name(name)
    if source == KIND_VIDEO and rel.split("/")[0] != KIND_VIDEO:
        rel = f"{KIND_VIDEO}/{rel}"
    if not rel:
        raise PromptError("name 不能为空（要一个提示词名）", 400, "prompts_name_missing")
    base = pool_dir(pool)
    try:
        fsutil.rel_inside(base, base / rel)   # 越界（.. / 绝对路径 / 盘符）在这一发显式拒绝
    except fsutil.FsError as exc:
        raise PromptError(exc.message, 403, "prompts_path_forbidden") from exc
    stem = base / rel
    target = stem.with_suffix(".txt")
    counter, renamed = 1, False
    while target.exists():
        target = stem.with_name(f"{stem.name}-{counter}.txt")
        counter += 1
        renamed = True
    tmp = target.with_name(target.name + ".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)   # 名字带子目录是常态（人物/武士）
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, target)
    saved = target.relative_to(base).as_posix()[:-4]
    logger.info("[prompts] 保存 %s/%s（%d 字%s）", pool, saved, len(body),
                f"，同名追加 -{counter - 1}" if renamed else "")
    return {"name": saved, "source": pool, "path": str(target), "size": len(body.encode("utf-8")),
            "renamed": renamed, "kind": KIND_VIDEO if is_video_prompt(saved) else KIND_IMAGE}


# ---------- 运行时随机池 ----------

def iter_random_candidates(kind: str = "") -> list:
    """运行时随机候选池：collections 文件按行拆成多条，普通条目整篇一条。

    `kind="image"` 只留图像池、`"video"` 只留视频池、空值不筛 —— 绘画页与视频页的「随机」各自
    只要自己那一池，混池那条留给 Prompt Agent 的运行时随机（源端口径）。
    """
    want = str(kind or "").strip().lower()
    pool = []
    for source in SOURCES:
        base = pool_dir(source)
        for path in base.rglob("*.txt"):
            rel = path.relative_to(base).as_posix()
            if path.name.startswith("_") or "/_" in rel:
                continue
            if rel.split("/")[0] == "collections":
                continue   # collections 子树交给下方按行展开，这里跳过避免整篇重复入池
            if want and is_video_prompt(rel) != (want == "video"):
                continue
            body = _read_text(path)
            if body:
                pool.append(body)
        for path in (base / "collections").rglob("*.txt"):
            rel = path.relative_to(base).as_posix()
            if path.name.startswith("_"):
                continue
            if want and is_video_prompt(rel) != (want == "video"):
                continue
            pool.extend(split_lines(_read_text(path)))
    # 去重（同一段提示词可能存于多个文件）：保序，保证批量抽样不重复
    return list(dict.fromkeys(p for p in pool if p.strip()))


def sample_runtime_prompts(count: int, kind: str = "") -> list:
    """从池子不重复抽取 count 条；池子不足时全量乱序返回。`kind` 筛池子，空值不筛。"""
    pool = iter_random_candidates(kind)
    if not pool:
        return []
    if len(pool) <= count:
        random.shuffle(pool)
        return pool
    return random.sample(pool, count)


# ---------- 路由 ----------

@routes.post("/studio/prompts/list")
async def prompts_list(request):
    """整份条目（扫描名 / 来源 / 标签 / 封面 / 体积 / 时间）+ 两池计数 + 三处落点。

    读取前先跑两步迁移：旧平铺与旧索引不会一直躺在根层当「界面看不见的条目」。
    直链一律由 media 层出（token 只有服务端知道，前端不碰拼址）。
    """
    token = media.request_token(request)
    await asyncio.to_thread(migrate_prompts)
    rows = await asyncio.to_thread(list_prompt_entries, token)
    return web.json_response({"success": True, "prompts": rows,
                              "counts": pool_counts(rows),
                              "prompts_dir": str(prompts_root()),
                              "presets_dir": str(pool_dir("presets")),
                              "custom_dir": str(pool_dir("custom"))})


@routes.post("/studio/prompts/previews")
async def prompts_previews(request):
    """卡片上的正文摘要：一次最多 PREVIEW_MAX_NAMES 条。"""
    try:
        data = await request.json()
    except Exception:
        return _fail("请求体不是 JSON", code="prompts_body_invalid")
    names = [str(n) for n in ((data or {}).get("names") or []) if str(n).strip()][:PREVIEW_MAX_NAMES]
    previews = await asyncio.to_thread(prompt_preview_texts, names)
    return web.json_response({"success": True, "previews": previews})


@routes.post("/studio/prompts/load")
async def prompts_load(request):
    """读一条提示词的整篇正文（带来源与落点：页面上那一枚「云端镜像 / 我的」标签就吃这一位）。"""
    try:
        data = await request.json()
    except Exception:
        return _fail("请求体不是 JSON", code="prompts_body_invalid")
    name = fsutil.text((data or {}).get("name") or "", 200).strip("/")
    if not name:
        return _fail("name 不能为空", code="prompts_name_missing")
    target = await asyncio.to_thread(resolve_prompt_file, name)
    if target is None:
        return _fail(f"提示词不存在：{name}", 404, "prompts_not_found")
    text = await asyncio.to_thread(read_prompt_text, name)
    return web.json_response({"success": True, "name": name, "text": text,
                              "source": "presets" if "presets" in target.parts else "custom",
                              "path": str(target)})


@routes.post("/studio/prompts/lines")
async def prompts_lines(request):
    """按页列出一份条目里的分段（空行分段），支持子串过滤。"""
    try:
        data = await request.json()
    except Exception:
        return _fail("请求体不是 JSON", code="prompts_body_invalid")
    data = data or {}
    name = fsutil.text(data.get("name") or "", 200).strip("/")
    if not name:
        return _fail("name 不能为空", code="prompts_name_missing")
    try:
        offset = max(int(data.get("offset", 0)), 0)
        limit = min(max(int(data.get("limit", 200)), 1), LINES_LIMIT_MAX)
    except (TypeError, ValueError):
        return _fail("offset / limit 必须是整数", code="prompts_paging_invalid")
    query = str(data.get("query") or "").strip().lower()
    text = await asyncio.to_thread(read_prompt_text, name)
    if text is None:
        return _fail(f"提示词不存在：{name}", 404, "prompts_not_found")
    blocks = split_lines(text)
    if query:
        blocks = [block for block in blocks if query in block.lower()]
    page = blocks[offset:offset + limit]
    return web.json_response({"success": True, "name": name, "total": len(blocks),
                              "offset": offset, "limit": limit, "texts": page})


@routes.post("/studio/prompts/random")
async def prompts_random(request):
    """骰子随机：从池子不重复抽取 count 条（`kind` 筛池子：image / video / 空 = 混池）。"""
    try:
        data = await request.json()
    except Exception:
        data = {}
    data = data or {}
    try:
        count = max(1, min(int(data.get("count", 1) or 1), RANDOM_MAX))
    except (TypeError, ValueError):
        count = 1
    kind = str(data.get("kind") or "").strip().lower()
    texts = await asyncio.to_thread(sample_runtime_prompts, count, kind)
    return web.json_response({"success": True, "texts": texts})


@routes.get("/studio/prompts/cover")
async def prompts_cover(request):
    """卡片封面：直接回 sidecar 的图。

    缓存口径照搬源端（`prompt_names.py:630-643`）：一年期 `immutable` 会把「服务重启窗口里
    那一次失败响应」钉死在 URL 上，浏览器连硬刷都不发请求，卡片便永久空白。
    `max-age=0, must-revalidate` 让每次进页面都带条件请求，文件没变回 304、变了就重新取图。
    """
    name = fsutil.text(request.rel_url.query.get("name", ""), 200).strip("/")
    if not name:
        return _fail("name 不能为空", code="prompts_name_missing")
    entry = await asyncio.to_thread(resolve_prompt_file, name)
    if entry is None:
        return _fail(f"提示词不存在：{name}", 404, "prompts_not_found")
    cover = await asyncio.to_thread(cover_of, entry)
    if cover is None:
        return _fail("这条提示词没有封面", 404, "prompts_cover_missing")
    return web.FileResponse(cover, headers={"Cache-Control": "public, max-age=0, must-revalidate"})


@routes.post("/studio/prompts/set_cover")
async def prompts_set_cover(request):
    """把素材库那张产物钉成这条提示词的封面（sidecar JPEG 512px 长边 + 带 w/h 的指针）。

    只认 custom 池：预设池是只读池，界面上不铺这颗钮，这一发也挡（403）。
    封面只在用户点名这一发才写 —— 列表扫描不生成图，扫一次池子就写一次盘是源端的老毛病。
    """
    try:
        data = await request.json()
    except Exception:
        return _fail("请求体不是 JSON", code="prompts_body_invalid")
    data = data or {}
    name = fsutil.text(data.get("name") or "", 200).strip("/")
    if not name:
        return _fail("name 不能为空", code="prompts_name_missing")
    # 写侧照读侧先跑两步迁移：旧平铺还躺在根层时它是「界面看不见的条目」，
    # 不设这一发，用户第一次打开词库之前那条改不动封面（列表那一发才迁移）
    await asyncio.to_thread(migrate_prompts)
    try:
        row = await asyncio.to_thread(set_prompt_cover, name,
                                      str(data.get("filename") or ""),
                                      str(data.get("subfolder") or ""))
    except PromptError as exc:
        return _fail(exc.message, exc.status, exc.code)
    return web.json_response({"success": True, **row}, status=201)


@routes.post("/studio/prompts/delete")
async def prompts_delete(request):
    """删一条提示词与它的封面（只认 custom 池，预设池 403）。

    界面上那一发要按两次才到这里：这一层不替界面留「确认」的状态，来了就删。
    """
    try:
        data = await request.json()
    except Exception:
        return _fail("请求体不是 JSON", code="prompts_body_invalid")
    name = fsutil.text((data or {}).get("name") or "", 200).strip("/")
    if not name:
        return _fail("name 不能为空", code="prompts_name_missing")
    await asyncio.to_thread(migrate_prompts)   # 同 set_cover：旧平铺先落进 custom/ 才删得动
    try:
        row = await asyncio.to_thread(delete_prompt, name)
    except PromptError as exc:
        return _fail(exc.message, exc.status, exc.code)
    return web.json_response({"success": True, **row})


@routes.post("/studio/prompts/save")
async def prompts_save(request):
    """存一条提示词进 custom 池（M11 写侧）：`source="video"` 落 `custom/video/`。

    同名追加 `-1` / `-2` 并交回真实名字（`renamed`）—— 前端把「存进去了」与「存成了哪一条」
    一起说清楚，不让用户以为覆盖了原来那条。
    """
    try:
        data = await request.json()
    except Exception:
        return _fail("请求体不是 JSON", code="prompts_body_invalid")
    data = data or {}
    name = fsutil.text(data.get("name") or "", 200).strip("/")
    text = str(data.get("text") or data.get("prompt") or "")
    source = str(data.get("source") or "custom").strip().lower()
    # 写侧照读侧先跑两步迁移：旧平铺还躺在根层时，custom/ 池的落点要与列表看到的一致
    await asyncio.to_thread(migrate_prompts)
    try:
        row = await asyncio.to_thread(save_prompt, name, text, source)
    except PromptError as exc:
        return _fail(exc.message, exc.status, exc.code)
    return web.json_response({"success": True, **row}, status=201)




