"""素材库列表（M3 任务中心 / 模型库的本地侧）：产物与上传素材的目录清单。"""
import time
from pathlib import Path

from neostudio import paths

ARTIFACT_EXT = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".json"}
UPLOAD_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".mp4", ".mov",
              ".webm", ".wav", ".mp3", ".m4a", ".flac"}


def _listing(root: Path, allowed: set, limit: int) -> list:
    if not root.is_dir():
        return []
    items = []
    for p in root.iterdir():
        if not p.is_file() or p.suffix.lower() not in allowed:
            continue
        st = p.stat()
        items.append({
            "name": p.name,
            "size": st.st_size,
            "modified": int(st.st_mtime),
            "ext": p.suffix.lower(),
        })
    items.sort(key=lambda x: x["modified"], reverse=True)
    return items[:max(0, limit)]


def outputs(limit: int = 60) -> list:
    return _listing(paths.out_root(), ARTIFACT_EXT, limit)


def inputs(limit: int = 60) -> list:
    """输入目录清单：上传落点 + 素材方块的挑选来源。"""
    return _listing(paths.input_root(), UPLOAD_EXT, limit)


def uploads(limit: int = 60) -> list:
    """旧名：上传清单 = 输入目录清单。"""
    return inputs(limit)


def next_upload_seq() -> int:
    """上传序号：按现有文件名的序号前缀顺延，同名不覆盖。"""
    root = paths.input_root()
    highest = 0
    if root.is_dir():
        for p in root.iterdir():
            head = p.name.split("-", 1)[0]
            if head.isdigit():
                highest = max(highest, int(head))
    return highest + 1


def fresh_dir_marker() -> float:
    return time.time()
