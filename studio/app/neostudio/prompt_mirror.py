"""云端提示词镜像（M9f）：带 `prompts` 标签的云端目录 → `presets/` 池的 .txt + 封面 + 标签索引。

为什么要有这一条：提示词库的卡片单位是 `presets/<目录>/<条>.txt`。云端只刷索引的话，云端新发的
条进不了池子、云端删掉的条还留在池子里 —— 用户在提示词库看到的就是「刷新了，数量没变，旧卡还在」。

三条口径：
1. **只动带 `prompts` 标签的那几处镜像目录** —— 出厂预设池、`collections/` 与用户的 `custom/` 池不碰。
2. **目录索引没刷到主索引当前 `rev`（断网、拉失败）时不删**：拿旧那一叠当依据删条目，一次断网清掉整池。
3. **幂等**：同一条云端条目第二次镜像不重写。配对先比标题前缀，比不拢再比正文前缀（索引里的
   `txt_content` 是旁车前 500 字，标题行可能被掐掉，只比标题时卡片会在刷新之间来回跳）。

正文来源：云端目录索引里那条的旁车全文（`<文件名去扩展>.txt`，按需下载，落云端缓存根）。
封面来源：那条的 `thumbnail`（云端生成好的那张），落成 `<条>.jpg`（512px 长边）+ `<条>.cover.json` 指针
—— 指针记的是云端那条成片的来路，视频池的卡片自动播的就是它。
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
from pathlib import Path

from aiohttp import web

from neostudio import cloud, fsutil, prompts

logger = logging.getLogger(__name__)

TAG_PROMPTS = cloud.TAG_PROMPTS
# 标题落进池子当名字的长度上限：与导入脚本的截法同一口径，两边名字对不上时镜像会重下一遍，
# 池子里同一条出现两张卡。
NAME_MAX = 50
# 文件系统不能要的字符、emoji 与变体选择符：与源端发布器那份 STRIP 一字不差。
_NAME_STRIP = re.compile(r'[\\/:*?"<>|\x00-\x1f\x7f️‍\U0001F000-\U0001FAFF]|[\u2600-\u27bf]')
# 比对键只留字母数字与汉字：标题与镜像名差在标点、空白与大小写上，这些位不参与认条。
_KEY_STRIP = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")
# 短过这个数的键谁都像谁（"Mine" 这种整名四个字母），不拿它认条，也不拿它删条。
KEY_MIN = 8
# 正文前缀比不拢才判同一条的下限：正文比这短的条只按标题认，前缀太短会贴到别的条上。
BODY_MIN = 120
TAG_MAX = 5
COVER_SUFFIX = ".jpg"
COVER_POINTER_SUFFIX = ".cover.json"
COVER_MAX_SIDE = 512
COVER_QUALITY = 85
TAIL_LABEL = re.compile(r"^(说明|标签|来源)：(.*)$")


def mirror_name(title: str) -> str:
    """云端标题 → 池子里那条提示词的名字：去非法字符、压空白，按词边界截短。"""
    base = re.sub(r"\s+", " ", _NAME_STRIP.sub("", str(title or ""))).strip(" .")
    if len(base) <= NAME_MAX:
        return base
    cut = base[:NAME_MAX]
    return (cut.rsplit(" ", 1)[0] if " " in cut else cut).rstrip(" .")


def mirror_key(text: str) -> str:
    """标题 / 池里的名字 → 比对键：小写，只留字母数字与汉字。"""
    return _KEY_STRIP.sub("", str(text or "").lower())


def mirror_is_same(local_name: str, title: str) -> bool:
    """池里那个名字与云端这条标题是不是同一条：镜像名是标题的前截，两边比前缀。

    池里那批镜像名是按标题前截落的（发布器换过截法、标点位置也变过），整名相等认不得它们；
    只比一头的话「云端删掉的条」与「名字被截短的同一句」分不开。前缀这一比要有下限：
    短名（"Mine" 这种四个字母的）谁都接得上前缀，整名相等没有歧义，相等就认。
    """
    left, right = mirror_key(local_name), mirror_key(title)
    if not left or not right:
        return False
    if left == right:
        return True
    short, long = (left, right) if len(left) <= len(right) else (right, left)
    return len(short) >= KEY_MIN and long.startswith(short)


def row_title(filename: str, txt_content: str = "") -> str:
    """目录索引那条条目的标题：旁车预览首行是 `标题：X`，旧索引没有这一行时取文件名。"""
    first = (str(txt_content or "").splitlines() or [""])[0].strip()
    if first.startswith("标题："):
        return first[len("标题："):].strip()
    return Path(str(filename)).stem


def sidecar_split(text: str) -> tuple[str, str, list]:
    """旁车全文 → (标题, 正文, 标签)：正文只取 `提示词：` 那一段。

    尾部 `说明：` `标签：` `来源：` 那几行是发布器记的来路，连正文一起进提示词框的话，
    「填入绘画页」会把它一起贴进生成面板。
    """
    lines = str(text or "").splitlines()
    title = ""
    if lines and lines[0].startswith("标题："):
        title = lines[0][len("标题："):].strip()
        lines = lines[1:]
    if lines and lines[0].startswith("提示词："):
        lines[0] = lines[0][len("提示词："):]
    tags: list = []
    while lines:
        hit = TAIL_LABEL.match(lines[-1].strip())
        if not hit:
            break
        if hit.group(1) == "标签":
            tags = [t.strip() for t in hit.group(2).split(",") if t.strip()] + tags
        lines.pop()
    while lines and not lines[-1].strip():
        lines.pop()
    return title, "\n".join(lines).strip(), tags[:TAG_MAX]


def body_key(content: str) -> str:
    """目录索引那条预览的正文键：预览是旁车正文的前一段，掐掉头尾记账行后仍是同一段的前缀。"""
    return mirror_key(sidecar_split(str(content))[1])


def local_body_key(txt_path: Path) -> str:
    """池里那条 .txt 的正文键；读不出来（编码坏了）给空，这一发只按标题认它。"""
    try:
        text = txt_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""
    return mirror_key(text)


def pair(local_name: str, local_key: str, title: str, preview_key: str) -> bool:
    """池里一个文件与云端一个条目是不是同一条：先比标题前缀，比不拢再比正文前缀。

    池里的名字取的是旁车标题的前截，索引里的标题取的是预览首行 —— 预览掐在 500 字里就没有
    `标题：` 那一行，只能退回文件名 stem，发布器换过截法的老名字更比不拢。只比标题时这些条
    每一发都判成「云端删掉的」剪掉、下一发又判成「缺的」补回，提示词库的卡就在刷新之间来回跳。
    发布器记的正文两边同源，比它才认得出来；正文短于 BODY_MIN 的条不拿前缀当依据。
    """
    if mirror_is_same(local_name, title):
        return True
    return bool(local_key) and len(preview_key) >= BODY_MIN and local_key.startswith(preview_key)


def pools(dir_name: str) -> tuple[Path, Path]:
    """一个云端提示词目录在池里的两处落点：图像条 `presets/<目录>/`，视频条 `presets/video/<目录>/`。

    池子类别就是目录位置（与 prompts.py 的 `video/` 约定同一份），云端条目的 `type` 决定它进哪一处。
    """
    base = prompts.pool_dir("presets")
    return base / dir_name, base / prompts.KIND_VIDEO / dir_name


def mirror_files(dir_name: str) -> list:
    """池里已落的镜像条目：两处池子里的 .txt（`_` 开头的是索引与记账文件，不是提示词）。"""
    found: list = []
    for pool in pools(dir_name):
        if pool.is_dir():
            found.extend(p for p in pool.glob("*.txt") if not p.name.startswith("_"))
    return found


def cover_path(txt_path: Path) -> Path:
    """正文旁边那张封面 sidecar：卡片只有图位与预览的入口都在它身上。"""
    return txt_path.with_name(txt_path.name[:-4] + COVER_SUFFIX)


def write_cover(src: Path, cover: Path) -> bool:
    """把云端那张缩略图落成正文旁边的封面：512px 长边，`.tmp` 写完再换，半途断网不留半张图。"""
    try:
        data = Path(src).read_bytes()
    except OSError:
        return False
    if not data:
        return False
    tmp = cover.with_name(cover.name + ".tmp")
    try:
        from PIL import Image, ImageOps
        with Image.open(src) as image:
            image = ImageOps.exif_transpose(image)
            image.thumbnail((COVER_MAX_SIDE, COVER_MAX_SIDE))
            if image.mode not in ("RGB", "L"):
                image = image.convert("RGB")
            image.save(tmp, "JPEG", quality=COVER_QUALITY)
    except Exception as exc:      # 没装 Pillow 或那张图读不动：原字节落盘，卡片照样有图位
        logger.debug("[prompt_mirror] 封面缩放失败（%s），落原字节", exc)
        tmp.write_bytes(data)
    os.replace(tmp, cover)
    return True


def write_cover_pointer(cover: Path, filename: str, dir_name: str, kind: str,
                        size: tuple[int, int] | None = None) -> None:
    """把封面的来路落在它旁边那条指针里：视频池的卡片自动播的就是这条成片。

    写指针只跟着封面那一发；写坏了不影响封面本身，卡片落一张静封面，预览位空着。
    `subfolder` 用的是我们自己的云端坐标（`cloud/<目录>`），前端从此不认云端地址。
    """
    row = {"filename": filename, "subfolder": f"cloud/{dir_name}", "kind": kind}
    if size and size[0] > 0 and size[1] > 0:
        row["w"], row["h"] = int(size[0]), int(size[1])
    fsutil.write_json_atomic(cover.with_name(cover.name[:-4] + COVER_POINTER_SUFFIX), row)


def tags_apply(updates: dict, drops: list) -> None:
    """标签索引按这一发镜像换新：补进来的条带云端那几枚标签，删掉的条连键一起收。

    键是扫描名（视频池那一份带 `video/` 前缀）。删掉的条留着键，筛子的标签计数就数到一张
    不存在的卡上。索引文件读坏了不写：这一发镜像只动它自己那批键。
    """
    if not updates and not drops:
        return
    path = prompts.tags_file("presets")
    index = prompts.load_tags_index(path)
    if path.is_file() and not isinstance(index, dict):
        return
    for key in drops:
        index.pop(key, None)
    for key, tags in updates.items():
        index[key] = tags
    fsutil.write_json_atomic(path, index)


def tagged_dirs(index: dict | None) -> list:
    """主索引里带 `prompts` 标签的目录：提示词池的镜像源，标签值由发布侧写进主索引。"""
    return [name for name in cloud.dirs_of(index) if TAG_PROMPTS in cloud.dir_tags(index, name)]


async def sync_prompt_mirror(index: dict | None = None) -> dict:
    """云端提示词目录 → 提示词池：缺的条补进池子，云端删掉的条一并从池子里收掉。

    返回 `{directories, mirrored, added, removed, covers, offline}`：`mirrored` 是这一发扫过的
    云端条目数（含已存在的），`added` / `removed` 才是池子的净变化 —— 页面上「镜像 +3 −1」
    吃的是后两位，`mirrored` 只用来证明这一发真的看过了云端。
    断网时目录索引回落到缓存那份：照旧扫（幂等，不会重写），但**不删**（`offline` 记着这几处）。
    """
    index = index or await cloud.main_index()
    dirs = tagged_dirs(index)
    result = {"directories": len(dirs), "mirrored": 0, "added": 0, "removed": 0,
              "covers": 0, "offline": []}
    if not dirs:
        return result

    updates: dict = {}
    drops: list = []
    for dir_name in dirs:
        entry = cloud.dir_entry(index, dir_name)
        rev = str(entry.get("rev") or entry.get("generated_at") or "")
        try:
            data = await cloud.dir_index(dir_name)
        except cloud.CloudError as exc:
            # 目录索引拿不到（断网且没缓存过）：这一处本轮不动，更不删。
            logger.warning("[prompt_mirror] 目录索引拿不到，跳过 %s：%s", dir_name, exc)
            result["offline"].append(dir_name)
            continue
        fresh = bool(rev) and str(data.get("rev") or "") == rev
        rows = [item for item in cloud.items_of(data) if str(item.get("filename") or "")]
        if not rows:
            continue
        result["mirrored"] += len(rows)
        titles = {str(item["filename"]): row_title(item["filename"], item.get("txt_content", ""))
                  for item in rows}
        previews = {str(item["filename"]): body_key(item.get("txt_content", "")) for item in rows}
        image_pool, video_pool = pools(dir_name)
        existing = [(path, local_body_key(path)) for path in mirror_files(dir_name)]
        taken = {mirror_key(path.name[:-4]) for path, _ in existing}
        missing = [item for item in rows
                   if not any(pair(path.name[:-4], key, titles[str(item["filename"])],
                                   previews[str(item["filename"])])
                              for path, key in existing)]
        for item in missing:
            filename = str(item["filename"])
            stem = Path(filename).stem
            try:
                sidecar = await cloud.ensure_file(dir_name, f"{stem}.txt")
            except cloud.CloudError as exc:
                logger.warning("[prompt_mirror] 旁车取不到 %s/%s.txt：%s", dir_name, stem, exc)
                continue
            try:
                text = sidecar.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            title, body, tags = sidecar_split(text)
            name = mirror_name(title or titles[filename])
            if not body or not name or mirror_key(name) in taken:
                continue
            is_video = str(item.get("type") or "") == "video"
            pool = video_pool if is_video else image_pool
            pool.mkdir(parents=True, exist_ok=True)
            target = pool / f"{name}.txt"
            tmp = target.with_name(target.name + ".tmp")
            tmp.write_text(body + "\n", encoding="utf-8")
            os.replace(tmp, target)
            taken.add(mirror_key(name))
            updates[f"{prompts.KIND_VIDEO + '/' if is_video else ''}{dir_name}/{name}"] = tags
            result["added"] += 1
            thumb_rel = str(item.get("thumbnail") or "")
            if thumb_rel:
                cover = cover_path(target)
                try:
                    thumb = await cloud.ensure_thumb(thumb_rel, rev)
                except cloud.CloudError as exc:
                    logger.warning("[prompt_mirror] 封面取不到 %s：%s", thumb_rel, exc)
                else:
                    if write_cover(thumb, cover):
                        result["covers"] += 1
                        write_cover_pointer(cover, filename, dir_name,
                                            "video" if is_video else "image")

        # 图位补齐：上一发只落了 .txt 的条目在这一发把图补上；正文对上多条就不动，宁缺不猜。
        for path, key in existing:
            cover = cover_path(path)
            if cover.is_file():
                continue
            hits = [item for item in rows
                    if pair(path.name[:-4], key, titles[str(item["filename"])],
                            previews[str(item["filename"])])]
            thumb_rel = str(hits[0].get("thumbnail") or "") if len(hits) == 1 else ""
            if not thumb_rel:
                continue
            try:
                thumb = await cloud.ensure_thumb(thumb_rel, rev)
            except cloud.CloudError:
                continue
            if write_cover(thumb, cover):
                result["covers"] += 1
                write_cover_pointer(cover, str(hits[0]["filename"]), dir_name,
                                    "video" if str(hits[0].get("type") or "") == "video" else "image")

        if not fresh:
            # 手上这份目录索引不是主索引当前那一版（断网回落）：拿它当依据删条目，一次断网清掉整池。
            logger.warning("[prompt_mirror] %s 的目录索引不是当前 rev，本轮不删", dir_name)
            if dir_name not in result["offline"]:
                result["offline"].append(dir_name)
            continue
        for path, key in existing:
            name = path.name[:-4]
            if any(pair(name, key, title, previews[filename])
                   for filename, title in titles.items()):
                continue
            try:
                path.unlink()
            except OSError:
                continue
            cover = cover_path(path)
            cover.unlink(missing_ok=True)
            cover.with_name(cover.name[:-4] + COVER_POINTER_SUFFIX).unlink(missing_ok=True)
            result["removed"] += 1
            drops.extend([f"{dir_name}/{name}", f"{prompts.KIND_VIDEO}/{dir_name}/{name}"])

    tags_apply(updates, drops)
    if result["added"] or result["removed"]:
        logger.info("[prompt_mirror] 镜像 %d 处目录：+%d −%d 封面 %d",
                    result["directories"], result["added"], result["removed"], result["covers"])
    return result


from aiohttp import web   # 路由层只在这一发要（镜像本身是纯逻辑，测试直接调 sync_prompt_mirror）

routes = web.RouteTableDef()


@routes.post("/studio/prompts/mirror")
async def prompts_mirror(request):
    """手动触发一次云端提示词镜像（云端刷新里已带这一发；这一条给导入脚本与排障用）。"""
    try:
        data = await sync_prompt_mirror()
    except Exception as exc:
        return cloud.error_response(exc)
    return web.json_response({"success": True, **data})
