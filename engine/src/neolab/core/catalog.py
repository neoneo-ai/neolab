"""模型清单（唯一真源）：每一族要哪些文件、落模型根哪一级、缺了去哪取。

清单数据文件 = 本模块同目录的 `catalog/models.json`（v2，从 Neo-Studio 随包副本迁入）：
真源住引擎侧，桌面端经 `engine_link` 引导解析后读同一份，不再各存一份会漂移的副本。
清洗口径与 Studio 的 `model_catalog.py` 同源：
- 家族 id 必须与内核 `families.base.FAMILIES` 的键逐位一致（写歪一家 = 一整套永远对不上的缺口）；
- `category` 是模型根下的相对目录（不是 ComfyUI folder_paths），且落在该角色的
  `registry.ROLE_DIRS` 解析目录里（否则 `resolve_model` 永远找不到落盘件）；
- `path` 为空 = 只认到仓库（引擎专属重打包件 / 公开双源没有这一发），UI 落「整仓浏览」、
  CLI 落「无直链」，不编造文件直链；
- 坏条目跳过并登记 `warnings`；整份读不到显式报 `catalog_missing` / `catalog_unreadable`
  —— 缺口面板要说「清单不可用」，不能装没缺口。
引擎侧新增：source 条目可带可选 `sha256`（64 位小写十六进制）与 `size_bytes`（实测回填，
见 `tools/backfill_catalog_hashes.py`）；没有 hash = 校验退字节数，有 hash = 下载完成即校验。
条目可带可选 `recommended`（布尔，缺省 False）：推荐标识，UI 明账「这一族缺省档优先看它」；
只是标识，不改装载/校验口径。
`source` 兼容字符串（单源）与列表（同内容镜像合源）：合源条目共享 repo/path/sha256/
size_bytes/dest_name，装载时展开成逐源条目（清洗形与写两条逐字段一致）；镜像分叉 =
分写两条、各 pin 各的。

本模块保持纯 stdlib（不 import torch 链）：取件 CLI（`neolab download`）与
缺口扫描（`models --gaps`）只读文件名与目录，不碰模型权重。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parent / "catalog" / "models.json"
CATALOG_FILENAME = "models.json"
REQUIRED_KEYS = ("id", "family", "role", "kind", "category", "files", "sources")
GROUPS = ("core", "extra")
SOURCES = ("modelscope", "huggingface")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def catalog_path() -> Path:
    """随包只读清单的落点（引擎仓库内，随 `neolab.core` 包走）。"""
    return CATALOG_PATH


def _norm(value) -> str:
    return str(value or "").replace("\\", "/").strip().strip("/").lower()


def _text(value, limit: int = 200) -> str:
    return str(value or "").strip()[:limit]


def _path(value) -> str:
    return _text(value, 200).replace("\\", "/").strip().strip("/")


def _names(raw) -> list:
    out = []
    for value in (raw or []):
        name = _text(value, 200)
        if name and name not in out:
            out.append(name)
    return out


def _source_names(raw) -> list:
    """`source` 兼容两形：字符串 = 单源；列表 = 同内容镜像合源（装载时展开成逐源条目，
    清洗形与写两条逐字段一致；镜像分叉 = 分写两条、各 pin 各的）。非法名滤掉。"""
    if isinstance(raw, str):
        raw = [raw]
    out = []
    for value in (raw or []):
        name = _text(value, 24).lower()
        if name in SOURCES and name not in out:
            out.append(name)
    return out


def _sources(raw) -> list:
    out = []
    for entry in (raw or []):
        if not isinstance(entry, dict):
            continue
        names = _source_names(entry.get("source"))
        repo = _norm(entry.get("repo"))
        if not names or not repo:
            continue
        digest = _text(entry.get("sha256"), 64).lower()
        try:
            size_bytes = int(entry.get("size_bytes") or 0)
        except (TypeError, ValueError):
            size_bytes = 0
        raw_path = _path(entry.get("path"))
        norm_path = _norm(entry.get("path"))
        for source in names:
            src = {"source": source, "repo": repo, "path": norm_path,
                   "sha256": digest if _SHA256_RE.match(digest) else "",
                   "size_bytes": max(0, size_bytes),
                   "dest_name": _text(entry.get("dest_name"), 200)}
            if raw_path != norm_path:
                src["url_path"] = raw_path
            out.append(src)
    return out


def _clean_item(raw, index: int, warnings: list) -> dict | None:
    if not isinstance(raw, dict):
        warnings.append(f"第 {index} 条不是对象")
        return None
    ident = _text(raw.get("id"), 96) or f"#{index}"
    missing = [key for key in REQUIRED_KEYS if not raw.get(key)]
    if missing:
        warnings.append(f"{ident} 缺字段 {','.join(missing)}")
        return None
    files = _names(raw.get("files"))
    if not files:
        warnings.append(f"{ident} 没有文件名")
        return None
    group = _text(raw.get("group"), 12).lower()
    return {
        "id": _text(raw.get("id"), 96),
        "family": _norm(raw.get("family")),
        "role": _norm(raw.get("role")),
        "kind": _text(raw.get("kind"), 16).lower() or "aux",
        "group": group if group in GROUPS else "core",
        "required": bool(raw.get("required", True)),
        "category": _norm(raw.get("category")),
        "files": files,
        "alt_files": _names(raw.get("alt_files")),
        "size_gb": float(raw.get("size_gb") or 0),
        "vram_gb": float(raw.get("vram_gb") or 0),
        "note": _text(raw.get("note"), 300),
        # 推荐标识（2026-12-23 立）：清单里「这一族缺省档优先看它」的明账标记；
        # 只是标识 —— 不改装载/校验口径，缺省 False。
        "recommended": bool(raw.get("recommended", False)),
        "sources": _sources(raw.get("sources")),
    }


def load_catalog(path=None) -> dict:
    """读清单：坏条目跳过并登记 `warnings`；整份读不到显式报码（缺口面板要说「清单不可用」）。"""
    file = Path(str(path)) if path else catalog_path()
    if not file.is_file():
        return {"success": False, "code": "catalog_missing", "path": str(file), "version": 0,
                "items": [], "families": [], "warnings": []}
    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"success": False, "code": "catalog_unreadable", "path": str(file), "version": 0,
                "items": [], "families": [], "warnings": [f"{type(exc).__name__}: {exc}"]}
    warnings: list = []
    items: list = []
    seen: set = set()
    for index, entry in enumerate(raw.get("items") or [], start=1):
        item = _clean_item(entry, index, warnings)
        if item is None:
            continue
        if item["id"] in seen:
            warnings.append(f"{item['id']} 重复")
            continue
        seen.add(item["id"])
        items.append(item)
    return {"success": True, "code": "", "path": str(file),
            "version": int(raw.get("version") or 0), "items": items,
            "families": sorted({item["family"] for item in items}), "warnings": warnings}


def items_for(family: str, role: str = "", catalog: dict | None = None) -> list:
    """这一族（可按角色过滤）的清单条目；每条带 `repo_only` / `downloadable` 判据。

    `repo_only` = 没有任何文件直链（只认到仓库）：取件 CLI 对这类条目落「无直链」状态
    并给仓库指引，不编造 URL。
    """
    cat = catalog if catalog is not None else load_catalog()
    want = _norm(family)
    want_role = _norm(role)
    out = []
    for item in cat["items"]:
        if item["family"] != want:
            continue
        if want_role and item["role"] != want_role:
            continue
        entry = dict(item)
        entry["repo_only"] = all(not src["path"] for src in item["sources"])
        entry["downloadable"] = any(src["path"] for src in item["sources"])
        out.append(entry)
    return out


def known_families(catalog: dict | None = None) -> list:
    """清单里出现过的家族 id（排序去重）。"""
    cat = catalog if catalog is not None else load_catalog()
    return list(cat["families"])


def _row_rel_dir(row: dict, root: Path) -> str:
    """一行扫描结果相对模型根的目录（小写斜杠形）；不在模型根内 = 空串（不算命中）。"""
    raw = str(row.get("path") or "")
    if not raw:
        return ""
    try:
        rel = Path(raw).resolve().relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        return ""
    return rel.rsplit("/", 1)[0].lower() if "/" in rel else ""


def gaps(listing, catalog: dict | None = None, model_root=None) -> dict:
    """缺口扫描：逐条清单在本机文件列表里找文件（文件名 + 目录两条判据），按家族汇总。

    `listing` = `registry.list_models()` 那种行列表（`{name, path, ...}`；也吃
    `{"models": [...]}` 包一层的形状）。命中判据与 Studio 的 `match_item` 同口径：
    文件名对（正选或备选）+ 目录对；`engine_family_ready` 是这一家在家族表里有没有
    （数据判定，不读 header）—— 清单里有文件而内核不认这一家，缺口面板要说
    「内核不认这一家」，不能让用户去下载跑不起来的东西。
    """
    from neolab.core import registry          # 惰性：模型根常量只有扫描时才需要
    from neolab.families.base import FAMILIES
    cat = catalog if catalog is not None else load_catalog()
    rows = list((listing or {}).get("models") or []) if isinstance(listing, dict) \
        else list(listing or [])
    root = Path(model_root) if model_root else registry.MODEL_ROOT
    out_items = []
    for item in cat["items"]:
        names = {name.lower() for name in (item["files"] + item["alt_files"])}
        want_dir = item["category"]
        best = None
        for row in rows:
            name = str(row.get("name") or "").lower()
            if name not in names:
                continue
            if want_dir and _row_rel_dir(row, root) != want_dir:
                continue
            size = float(row.get("size_gb") or 0)
            cand = {"name": str(row.get("name") or ""),
                    "path": str(row.get("path") or ""),
                    "size_gb": size,
                    "matched": "exact" if name == item["files"][0].lower() else "alt",
                    "engine_family": str(row.get("engine_family") or "")}
            # 同一条目命中多发时取最大的一发：缺口面板说的是「本机在用的那一发」。
            if best is None or size > best["size_gb"]:
                best = cand
        entry = dict(item)
        entry["present"] = best is not None
        entry["found"] = best
        entry["engine_family_ready"] = item["family"] in FAMILIES
        out_items.append(entry)
    by_family: dict = {}
    for entry in out_items:
        by_family.setdefault(entry["family"], []).append(entry)
    families = []
    for family in sorted(by_family):
        entries = by_family[family]
        missing = [e for e in entries if not e["present"]]
        required_missing = [e for e in missing if e["required"]]
        families.append({
            "family": family,
            "total": len(entries),
            "missing": len(missing),
            "required_missing": len(required_missing),
            "missing_ids": [e["id"] for e in missing],
            "missing_gb": round(sum(float(e["size_gb"]) for e in missing), 2),
            "max_vram_gb": max([float(e["vram_gb"]) for e in entries] or [0]),
            "blocking": bool(required_missing),
            "engine_family_ready": any(e["engine_family_ready"] for e in entries),
        })
    missing_all = [e for e in out_items if not e["present"]]
    return {
        "success": bool(cat.get("success")),
        "code": cat.get("code") or "",
        "path": cat.get("path"),
        "version": cat.get("version"),
        "warnings": list(cat.get("warnings") or []),
        "model_root": str(root),
        "items": out_items,
        "families": families,
        "missing_total": len(missing_all),
        "required_missing": len([e for e in missing_all if e["required"]]),
        "missing_gb": round(sum(float(e["size_gb"]) for e in missing_all), 2),
        "family_of_item": {e["id"]: e["family"] for e in out_items},
    }


def hint_for(family: str, role: str = "", catalog: dict | None = None) -> dict:
    """注册表报错增强：这一族（可加角色）的取件指引。清单无条目 = 空 dict。

    registry 的 `model_not_found` / `model_required` 把这份 dict 挂进 `details.catalog`：
    错误信息不再只有「找不到文件」，还带「公开双源哪一发能顶 + 建议命令」——
    增强是尽力而为：清单坏了不能反过来炸掉报错本身（`load_catalog` 只返回不抛，
    这里再套一层防御是给「清单数据本身写炸」留余地）。
    """
    try:
        items = items_for(family, role, catalog)
    except Exception:                            # 防御：增强失败不影响原报错
        return {}
    if not items:
        return {}
    item = items[0]
    sources = []
    for src in item["sources"]:
        row = {"source": src["source"], "repo": src["repo"], "path": src["path"]}
        if "url_path" in src:
            row["url_path"] = src["url_path"]
        sources.append(row)
    suggested = ""
    if item["downloadable"]:
        suggested = f"neolab download {item['family']}"
        if role:
            suggested += f" --role {item['role']}"
    return {"catalog_id": item["id"], "family": item["family"], "role": item["role"],
            "files": item["files"], "alt_files": item["alt_files"],
            "category": item["category"], "sources": sources,
            "suggested_command": suggested, "note": item["note"]}