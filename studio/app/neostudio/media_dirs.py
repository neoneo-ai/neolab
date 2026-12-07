"""自定义素材目录（M9g）：用户自己挂进来的浏览根，坐标是短 id。

移植自源端 `studio/gallery.py` 的 `custom_directories`（`_get_user_custom_dirs` /
`_scan_user_custom_dirs` / `save_settings` 的 add / remove 两条）。源端把目录名当
`dir_name` 参数、相对路径另给一个 `path`；本仓库 M9b 起只认**一个坐标**
`id = "<根名>/<根内相对名>"`（`media.py:81` 的 `parse_id` 认首段是根名），所以这里给
每条自定义目录发一个短 id 当根名：

| 形状                          | 落点                       |
| ---------------------------- | -------------------------- |
| `d-<10 hex>/<根内相对名>`     | 用户挂进来的任一目录        |

首段仍是「根名」—— `parse_id`、`files.resolve_in` 的越界闸、前端 `splitAssetId` 全认
这一条，取文件 / 取用 / 删除 / 只读闸一行寻址代码都不新增。id 由路径归一键哈希得来：
摘掉再挂同一条目录 → 同一个 id，收藏与直链不失效。

三条口径：
1. 挂入时校验（绝对路径 / 存在 / 是目录 / 不与固定根重复），写盘只在通过之后。
2. 摘掉只摘配置，**不碰磁盘** —— 里面是用户自己的文件（源端同口径）。
3. 目录被用户删掉就是「这条根没了」：显式报错，不给一张静默的空页。

缓存以配置文件的 `(mtime_ns, size)` 为键（源端 `_settings_stamp` 同一手法）：素材页每
张卡、每条直链都要读这份表，不能每次开文件。`paths.save_config` 落盘后 stamp 自然变。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from neostudio import paths

ID_PREFIX = "d-"
ID_HEX_LEN = 10
DIRS_KEY = "media_dirs"
DIRS_MAX = 24

# 条目字段：id 是坐标首段，path 是用户给的落点原样，label 是给人看的名。
ROW_FIELDS = ("id", "path", "label")


def dir_key(raw) -> str:
    """路径归一键：UNC 只做小写字符串，本地路径 `resolve()` 后小写。

    照源端 `_dir_key`（`gallery.py:157`）：**不能对 UNC 调 `resolve()`** —— 共享掉线时
    它会抛到事件循环里，aiohttp 的 worker 直接退出、整站下线（源端注释写明踩过这一发）。
    """
    text = str(raw or "").strip().strip('"').strip("'")
    if not text:
        return ""
    if text.startswith(r"\\"):
        return text.rstrip("\\/").lower()
    try:
        return str(Path(text).expanduser().resolve()).lower()
    except OSError:
        return text.rstrip("\\/").lower()


def fixed_dir_keys() -> set:
    """四棵固定根的归一键：自定义目录挂到它们上面就是重复（源端「与系统目录重复就丢掉」）。"""
    return {dir_key(str(getter())) for getter in
            (paths.gallery_dir, paths.out_root, paths.input_root, paths.cloud_dir)}


def dir_id(key: str) -> str:
    """归一键 → 根名：同一条目录永远得同一个 id。"""
    return ID_PREFIX + hashlib.sha1(key.encode("utf-8")).hexdigest()[:ID_HEX_LEN]


def is_custom_id(root_id) -> bool:
    """这一看就是自定义根的坐标（不查注册表，纯形状）：前端与 `parse_id` 都靠它放行。"""
    return str(root_id or "").startswith(ID_PREFIX)


def _rows() -> list:
    """配置里的条目（不过滤存在与否）：写侧要拿它做增删的账。"""
    raw = paths.load_config().get(DIRS_KEY)
    rows = raw if isinstance(raw, list) else []
    out = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        path = str(row.get("path") or "").strip()
        key = dir_key(path)
        # 没落点的、归一后重复的、形状不对的一律不认：配置被手改坏也不给静默空根。
        if not key or key in seen:
            continue
        seen.add(key)
        out.append({"id": str(row.get("id") or "").strip() or dir_id(key),
                    "path": path, "key": key,
                    "label": str(row.get("label") or "").strip() or Path(path).name})
    return out


def _stamp() -> tuple:
    try:
        st = paths.config_path().stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return ()


_CACHE: dict = {}


def custom_dirs() -> list:
    """当前自定义根：`[{id, path, label, exists}]`，按标签排序（卡片顺序稳定）。

    `exists` 照实写：网络共享掉线、目录被删都要让前端看得见「这一条现在打不开」，
    而不是数出一个 0 条的根当正常。
    """
    stamp = _stamp()
    if _CACHE.get("stamp") == stamp and "rows" in _CACHE:
        return _CACHE["rows"]
    rows = [{"id": row["id"], "path": row["path"], "label": row["label"],
             "exists": Path(row["path"]).is_dir()} for row in _rows()]
    rows.sort(key=lambda r: (r["label"].lower(), r["id"]))
    _CACHE.clear()
    _CACHE["stamp"] = stamp
    _CACHE["rows"] = rows
    return rows


def custom_ids() -> tuple:
    return tuple(row["id"] for row in custom_dirs())


def custom_dir(root_id) -> Path | None:
    """自定义根 id → 目录。不认识 / 目录没了都给 None（调用方显式报错）。"""
    if not is_custom_id(root_id):
        return None
    for row in custom_dirs():
        if row["id"] == str(root_id):
            return Path(row["path"]) if row["exists"] else None
    return None


def _write(rows: list) -> None:
    paths.save_config({DIRS_KEY: [{field: row[field] for field in ROW_FIELDS} for row in rows]})


def add_dir(raw) -> tuple[dict, str]:
    """挂一条目录：`(条目, 错误)`。校验全在这一层，写盘只在通过之后（源端同分工）。"""
    text = str(raw or "").strip().strip('"').strip("'")
    if not text:
        return None, "目录路径为空"
    target = Path(text).expanduser()
    if not target.is_absolute():
        return None, f"目录路径要绝对路径：{text}"
    key = dir_key(text)
    if key in fixed_dir_keys():
        return None, f"这一条已经是固定根，不用重复挂：{target}"
    if not target.exists():
        return None, f"目录不存在：{target}"
    if not target.is_dir():
        return None, f"这一条不是目录：{target}"
    rows = _rows()
    for row in rows:
        if row["key"] == key:
            # 幂等：同一条目录重复挂不报错，也不写第二份账（源端「重复就丢掉」）。
            return {"id": row["id"], "path": row["path"], "label": row["label"], "exists": True}, ""
    if len(rows) >= DIRS_MAX:
        return None, f"自定义目录最多 {DIRS_MAX} 条（先摘掉不用的）"
    entry = {"id": dir_id(key), "path": str(target), "label": target.name or str(target)}
    _write([{field: row[field] for field in ROW_FIELDS} for row in rows] + [entry])
    return {**entry, "exists": True}, ""


def remove_dir(raw) -> tuple[str, str]:
    """摘一条目录：认 id 也认路径。只摘配置，不碰磁盘。返回 `(id, 错误)`。"""
    needle = str(raw or "").strip()
    if not needle:
        return "", "要摘的目录为空"
    rows = _rows()
    if is_custom_id(needle):
        hit = next((row for row in rows if row["id"] == needle), None)
        if hit is None:
            return "", f"没有这条自定义目录：{needle}"
        _write([row for row in rows if row["id"] != needle])
        return hit["id"], ""
    key = dir_key(needle)
    hit = next((row for row in rows if row["key"] == key), None)
    if hit is None:
        return "", f"没有这条自定义目录：{needle}"
    _write([row for row in rows if row["key"] != key])
    return hit["id"], ""


def dirs_payload() -> list:
    """给 `/studio/media/roots` 与目录管理弹窗的条目：带 `custom` 标记。"""
    return [{"id": row["id"], "label": row["label"], "path": row["path"],
             "exists": row["exists"], "custom": True} for row in custom_dirs()]


def reset_custom_dirs_cache() -> None:
    """清缓存：测试与「换了整份配置」的场合用（`cloud.reset_cloud_state` 同一分工）。"""
    _CACHE.clear()


