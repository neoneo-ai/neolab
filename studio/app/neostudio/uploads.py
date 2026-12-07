"""参考素材上传（M1 第 2 项）：POST /engine/uploads → 落输入根 → 回 id + path + 直链。

引擎的 refs / first_frame / ref_images 只吃磁盘路径；用户在桌面端选的是本地文件。
这一层把上传落成路径，填进引擎请求体即可（引擎契约不动）。

M9b 口径归一：扩展名白名单不再本地定义一份，只认 fsutil.ENGINE_REF_EXT ——
浏览归类（fsutil.IMAGE_EXT，宽）与引擎可收（ENGINE_REF_EXT，窄）是两件事，
过去两边共用一份时，`.gif` 这类文件前端认成图、后端拒收，破图就是这么来的。
"""
import re
from pathlib import Path

from neostudio import fsutil

ALLOWED_EXT = fsutil.ENGINE_REF_EXT
MAX_BYTES = 64 * 1024 * 1024
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


class UploadError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def kind_of(ext: str) -> str:
    if ext in fsutil.ENGINE_IMAGE_EXT:
        return "image"
    if ext in fsutil.VIDEO_EXT:
        return "video"
    if ext in fsutil.AUDIO_EXT:
        return "audio"
    return "unknown"


def sanitize_name(filename: str) -> str:
    """只取 basename，并把不安全字符换成下划线 —— 上传名不参与路径构造。"""
    base = (filename or "").replace("\\", "/").split("/")[-1].strip()
    if not base:
        raise UploadError("upload_name_missing", "上传文件名为空")
    stem, _, ext = base.rpartition(".")
    ext = ("." + ext.lower()) if ext else ""
    stem = _UNSAFE.sub("_", stem)[:48] or "file"
    if ext not in ALLOWED_EXT:
        raise UploadError("upload_type_unsupported",
                          f"不支持的素材类型：{ext or '(无扩展名)'}")
    return f"{stem}{ext}"


def save_upload(uploads_root: Path, filename: str, data: bytes, seq: int) -> dict:
    if not data:
        raise UploadError("upload_empty", "上传内容为空")
    if len(data) > MAX_BYTES:
        raise UploadError("upload_too_large",
                          f"上传超过 {MAX_BYTES // (1024 * 1024)} MiB 上限")
    name = sanitize_name(filename)
    uploads_root.mkdir(parents=True, exist_ok=True)
    # 加序号前缀：同名不覆盖，产物名可预期。
    target = uploads_root / f"{seq:04d}-{name}"
    target.write_bytes(data)
    return {
        "path": str(target),
        "name": target.name,
        "size": len(data),
        "kind": kind_of(target.suffix.lower()),
    }
