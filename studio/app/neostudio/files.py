"""产物与输入素材文件服务：GET /engine/files/{name}（产物根）+ GET /engine/inputs/{name}（输入根）。

两根都只允许各自根目录内的相对名：绝对路径、盘符、`..` 一律拒。引擎侧只把产物落盘，
UI 要出图得有个能取文件的口 —— 这一层补上，不改引擎契约。
"""
from pathlib import Path

# 素材直链的类型表（M9b）：浏览侧认得到的扩展名，这里就要发得出对应的类型。
# 缺一项，mode=file 的直链就吃 file_type_unsupported —— 前端表现为破图/播不了，且只在
# 非回环对端上暴露（token 校验放行回环），本机自查看不见。
MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
    ".avif": "image/avif",
    ".svg": "image/svg+xml",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".ico": "image/vnd.microsoft.icon",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".json": "application/json",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
}


class FileError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def media_type(path: Path) -> str:
    ctype = MEDIA_TYPES.get(path.suffix.lower())
    if ctype is None:
        raise FileError("file_type_unsupported", f"不支持的产物类型：{path.suffix}")
    return ctype


def resolve_in(root: Path, name: str, label: str = "产物") -> Path:
    """把相对名解析成 root 内的真实文件；越界与不存在都是显式错误。

    产物根与输入根共用这一条：绝对路径 / 盘符 / UNC / `..` 一律 403，不静默截断。
    """
    if not name:
        raise FileError("file_name_missing", f"{label}名为空")
    raw = name.replace("\\", "/")
    # 绝对路径 / 盘符 / UNC 一律拒：文件名只允许相对名。
    if raw.startswith("/") or raw.startswith("//") or (len(raw) > 1 and raw[1] == ":"):
        raise FileError("path_forbidden", "文件名不允许是绝对路径")
    if ".." in raw.split("/"):
        raise FileError("path_forbidden", "文件名不允许包含 ..")
    base = root.resolve()
    target = (base / raw).resolve()
    if base != target and base not in target.parents:
        raise FileError("path_forbidden", f"{label}路径越出目录：{base}")
    if not target.is_file():
        raise FileError("file_not_found", f"{label}不存在：{name}")
    return target


def resolve_artifact(out_root: Path, name: str) -> Path:
    """产物名 -> out_root 内的真实文件（旧调用点）。"""
    return resolve_in(out_root, name, "产物")
