"""文件层公共件：BOM 容错读、原子写、id 守门、媒体扩展名。

迁移自源端 `studio/canvas.py:61-77`、`studio/home_layout.py:104-107` 与 `studio/util.py`
的媒体白名单。三条口径：

1. **读用 `utf-8-sig`** —— PowerShell 重定向与手工保存写出的文件带 BOM，严格 `utf-8` 读会把
   它变成 `JSONDecodeError`，用户数据就此打不开（源端画布踩过这一条，`canvas.py:63-64` 注释）。
2. **写用 `tmp + os.replace`** —— 页面是「改一下就存一次」的写法，半份 JSON 留在数据根里
   就再也读不回来。
3. **落盘文件名由 id 守门** —— id 直接拼进文件名，路径穿越在入口就挡掉，不给 `..` 与斜杠机会。
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# 落盘 id 形态：首字符必须安全，长度封顶。画布 id、板块 id、卡片 id 共用这一形状。
ID_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")

# 三张表各司一职，口径只在这里定一次（M9b：前端不再自己判扩展名）：
#   IMAGE_EXT      浏览归类 —— 浏览器能当图显示的都算图（svg/avif 也算）
#   THUMB_OK_EXT   Pillow 出得了缩略图的那批 —— 决定素材卡走缩略图还是走原文件直链
#   ENGINE_REF_EXT 引擎 refs / 画布拖放收的那批 —— 落盘白名单，口径与 M9a 之前逐位一致
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff",
             ".avif", ".svg", ".ico"}
THUMB_OK_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".webm"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac"}
TEXT_EXT = {".txt", ".md", ".json"}
ENGINE_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
ENGINE_REF_EXT = ENGINE_IMAGE_EXT | VIDEO_EXT | AUDIO_EXT
ALL_MEDIA_EXTENSIONS = ENGINE_REF_EXT


class FsError(Exception):
    """文件层显式错误：code 原样进响应体，不粉饰成「操作失败」。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def read_json(path, label: str = "") -> dict | None:
    """读一份 JSON 对象：缺文件 / 坏文件 / 顶层不是对象一律回 None，调用方按「回落默认」处理。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("[fs] read failed %s%s: %s", label and label + " ", path, exc)
        return None
    return data if isinstance(data, dict) else None


def write_json_atomic(path, payload: dict) -> Path:
    """原子落盘：先写同目录 `.tmp` 再 `os.replace` 换过去，读侧永远拿到完整文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return path


def safe_id(raw, limit: int = 64) -> str:
    """落盘 id 守门：只认安全形状，认不出给空串（调用方 400，绝不拼进文件名）。"""
    item = str(raw or "").strip()
    if len(item) > limit or not ID_RE.match(item):
        return ""
    return item


def num(value, default: float) -> float:
    """数值容错：非数给默认值，NaN 给默认值（`out == out` 是 NaN 的判据）。"""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out == out else default


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def text(value, limit: int) -> str:
    """一行文案：换行压成空格，超长截断。"""
    return " ".join(str(value if value is not None else "").split())[:limit]


def ids(values, limit: int) -> list:
    """id 列表：只留形态合格的，去重并按上限截断。"""
    out = []
    for value in (values if isinstance(values, list) else []):
        item = safe_id(value)
        if item and item not in out:
            out.append(item)
        if len(out) >= limit:
            break
    return out


def media_ext(path) -> str:
    return Path(path).suffix.lower()


def is_media(path) -> bool:
    return media_ext(path) in ALL_MEDIA_EXTENSIONS


def drop_name(raw: str, limit: int = 64) -> tuple[str, str]:
    """浏览器交出的文件名 → (落盘名干, 扩展名)：只取最后一段，扩展名不在白名单里给空。

    文件名会直接拼进落盘名，Windows 不吃冒号与斜杠，路径段与穿越段一律换成下划线。
    """
    tail = str(raw or "").replace("\\", "/").rsplit("/", 1)[-1]
    stem, ext = os.path.splitext(tail)
    ext = ext.lower()
    if ext not in ALL_MEDIA_EXTENSIONS:
        return "", ""
    return re.sub(r"[^\w\-]+", "_", stem).strip("_")[:limit] or "drop", ext


def unique_path(directory: Path, stem: str, ext: str) -> Path:
    """同名只追加序号，不覆盖已有文件。"""
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / f"{stem}{ext}"
    counter = 1
    while dest.exists():
        dest = directory / f"{stem}_{counter}{ext}"
        counter += 1
    return dest


def rel_inside(root: Path, target: Path) -> str:
    """根内相对名（posix 风格，给前端拼直链用）；越界抛显式错误。"""
    base = root.resolve()
    resolved = Path(target).resolve()
    if base != resolved and base not in resolved.parents:
        raise FsError("path_forbidden", f"路径越出目录：{base}")
    return resolved.relative_to(base).as_posix()
