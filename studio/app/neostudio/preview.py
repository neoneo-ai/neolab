"""视频预览：首帧封面 + 480p 静音小片（M9j，源端口径）。

源端在 `studio/gallery.py` 里把这两样做成素材库的默认体验：卡片先铺首帧，进视口自动播
一小段静音片。这里照同一口径，只换两处实现：

1. **只用 ffmpeg 单进程，不碰 ffprobe。** 本机 `ffmpeg` 不在 PATH，可用的是 imageio-ffmpeg
   自带的那份二进制（它不打包 ffprobe）。时长与像素因此不是生成预览的必需输入 —— 卡片比例
   由前端 `loadedmetadata` 写真值（`web/src/lib/gallery-grid.ts:fitOnLoad`）。
2. **ffmpeg 是软依赖。** `pyproject.toml` 的核心依赖只有 aiohttp，Pillow 与 imageio-ffmpeg
   都不在依赖表里。这一条照 `media.make_thumb` 的 Pillow 口径：探测不到就显式失败，
   卡片落回今天的样子（静封面 / 浏览器自己截首帧），不报错、不破图。

缓存落在 gallery 根的 `.previews/` 与 `.covers/` 里（与缩略图的 `.thumbs/` 同一政策）：
键含 `root_id/rel/mtime_ns/size`，文件换了内容自然是新键 —— 不需要清缓存路由。
隐藏目录（`.` 开头）不进树、不进清单（`media.py` 三条口径之一）。

云端预设的预览不在这里生成：发布侧压好的 `previews/<目录>/<名>.mp4` 由 `cloud.py` 按需
下载（源端口径一致 —— 云端产物以云端为准，本机不重压）。
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from neostudio import paths

logger = logging.getLogger(__name__)

PREVIEW_DIRNAME = ".previews"
COVER_DIRNAME = ".covers"

# 源端口径：卡片吃 480p、10s、静音、循环。再大就是拿首屏带宽换看不出来的清晰度。
PREVIEW_WIDTH = 480
PREVIEW_SECONDS = 10
PREVIEW_CRF = 30
COVER_WIDTH = 512
COVER_QUALITY = "4"
GEN_TIMEOUT = 90


class PreviewError(Exception):
    """预览生成失败：`code` 是给前端的稳定口径，`message` 是给人看的那一句。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    """ffmpeg 在哪：PATH 上那份优先，没有就吃 imageio-ffmpeg 自带的那份二进制。

    认不到就给空串 —— 这一条被 `caps.build` 报成 `features.ffmpeg`，前端据此不铺预览位。
    缓存一次：探测要开子进程找 PATH，每次请求都跑一遍不值。
    """
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe() or "")
    except Exception as exc:  # 没装、装坏了、拿不到二进制路径，一律当没有
        logger.info("[preview] imageio-ffmpeg 不可用：%s", exc)
        return ""


def ffmpeg_available() -> bool:
    return bool(ffmpeg_exe())


def preview_dir() -> Path:
    """预览缓存根：藏在 gallery 根的 `.previews/`，浏览树与清单都不认它。"""
    directory = paths.gallery_dir() / PREVIEW_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def cover_dir() -> Path:
    """首帧封面缓存根：同上，落 `.covers/`。"""
    directory = paths.gallery_dir() / COVER_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def cache_key(root_id: str, rel: str, st, suffix: str) -> str:
    """缓存键含根、相对名、mtime 与体积：与 `media._thumb_key` 同一口径。"""
    raw = f"{root_id}/{rel}/{st.st_mtime_ns}/{st.st_size}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24] + suffix


def _run(extra: list, out: Path, label: str) -> Path:
    """跑一发 ffmpeg 落缓存：先写 `.tmp` 再 `os.replace`（照 `make_thumb` 的原子落盘）。

    半截文件被当缓存读走，卡片就是一辈子坏的那一张 —— 编码失败必须把 `.tmp` 收干净。
    """
    exe = ffmpeg_exe()
    if not exe:
        raise PreviewError("preview_unavailable", "本机没有 ffmpeg：预览与首帧封面做不了")
    # 临时名保留真后缀（`<键>.tmp.jpg`）：ffmpeg 按输出文件的扩展名猜封装格式，
    # 落在 `<键>.jpg.tmp` 上它认不出格式，直接 "Error opening output files: Invalid argument"。
    tmp = out.with_name(out.stem + ".tmp" + out.suffix)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-y", *extra, str(tmp)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=GEN_TIMEOUT,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        tmp.unlink(missing_ok=True)
        raise PreviewError("preview_timeout", f"{label}生成超时（{GEN_TIMEOUT}s）")
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise PreviewError("preview_failed", f"{label}生成失败：{exc}")
    if proc.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        tail = [line for line in (proc.stderr or "").splitlines() if line.strip()]
        raise PreviewError("preview_failed",
                           f"{label}生成失败：{(tail[-1] if tail else 'ffmpeg 未产出文件')}")
    os.replace(tmp, out)
    return out


def make_preview(root_id: str, target: Path, rel: str) -> Path:
    """一条视频 → 480p / 10s 静音小片（命中缓存直接给）。

    `-an` 是硬要求：卡片自动播只在静音下被浏览器放行，带音轨的整段会被拒。
    `+faststart` 把 moov 挪到文件头 —— 卡片边下边播，不等整片落完。
    """
    st = target.stat()
    cache = preview_dir() / cache_key(root_id, rel, st, ".mp4")
    if cache.is_file():
        return cache
    return _run(["-i", str(target), "-an",
                 "-vf", f"scale='min({PREVIEW_WIDTH},iw)':-2:flags=bicubic",
                 "-t", str(PREVIEW_SECONDS),
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", str(PREVIEW_CRF),
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart"], cache, "预览")


def make_cover(root_id: str, target: Path, rel: str) -> Path:
    """一条视频 → 首帧 JPEG（命中缓存直接给）：卡片 poster 与灯箱静图位吃这一张。"""
    st = target.stat()
    cache = cover_dir() / cache_key(root_id, rel, st, ".jpg")
    if cache.is_file():
        return cache
    return _run(["-i", str(target), "-frames:v", "1",
                 "-vf", f"scale='min({COVER_WIDTH},iw)':-2",
                 "-q:v", COVER_QUALITY], cache, "首帧封面")


# 首屏十几张卡同时进视口就会同时点同一发编码：同一把键只让一发在飞。
_LOCKS: dict = {}
_LOCKS_MAX = 512


def lock_for(key: str) -> asyncio.Lock:
    lock = _LOCKS.get(key)
    if lock is None:
        if len(_LOCKS) >= _LOCKS_MAX:
            # 长跑的进程不涨无顶：整表收掉 —— 这一发只挡「同一份文件同时点编码」，
            # 收表最坏是同一发编码排队两次，不会出坏产物（缓存键在盘上认账）
            _LOCKS.clear()
        lock = asyncio.Lock()
        _LOCKS[key] = lock
    return lock


async def generate(kind: str, root_id: str, target: Path, rel: str) -> Path:
    """异步口：编码是阻塞活，进线程池跑；同一发编码只让一个请求在飞，其余等同一份缓存。"""
    st = target.stat()
    key = cache_key(root_id, rel, st, ".mp4" if kind == "preview" else ".jpg")
    async with lock_for(key):
        if kind == "cover":
            return await asyncio.to_thread(make_cover, root_id, target, rel)
        return await asyncio.to_thread(make_preview, root_id, target, rel)
