"""缺口清单：内核认得出的那几家要哪些文件、落在模型根哪一级、缺了去哪取。

数据真源在引擎侧（monorepo `engine/src/neolab/core/catalog/models.json`，v2）：`catalog_path()`
经 `paths.engine_src_root()` 解析（环境变量 > 设置键 > 随包探测 > 本机默认），Studio 不再
随包副本 —— 两份副本必然漂移（仓库 / 路径 / 校验和谁真谁旧）。引擎仓库不在位时
`load_catalog` 显式报 `catalog_missing`，缺口面板说「清单不可用」，不拿旧数据糊弄。

口径要点：
- **家族 id 吃内核**（`families:ids()` 那一形：`krea2` / `qwen21` / `z_image` / `moss` / `minimax_h3`），
  清单里写歪一家的 id 就是给一整套永远对不上的缺口。
- **目录是模型根下的相对目录**（`diffusion_models/Krea2`、`text_encoders`、`vae`…）。参考端那一份
  照 ComfyUI 的目录注册表，这里**不 import 它**：Neo-Studio 的落点由引擎出厂常量与本机
  既有文件决定，家族归家族、缺口归缺口。
- **双源**照参考端 `studio/model_hub.py`：同一 `repo`/`path` 在 ModelScope（`resolve/master`）与
  HuggingFace（`resolve/main`，端点可换镜像）各解析一次。`path` 为空 = 只知道仓库，落「整仓浏览」，
  不编造具体文件 URL。
- 命中判据吃**文件名 + 目录**两条，家族闸门吃 `family` 或 `engine_family` 任一对上 —— 2026-12-03
  手动规则层删除后两者同源（`family` 就是签名那份），这一条留着是为了「清单认的落点 + 引擎认这一家」
  两条都过。缺口面板讲的是「有没有能跑的件」，不是签名验收。
- **清洗与引擎 `neolab.core.catalog` 同源**：source 条目的 `sha256`（64 位小写十六进制，
  形状不对置空）与 `size_bytes` 照引擎口径透传 —— hub 的完整性判前只吃字节数，字段先随
  清单走，日后换校验不用再动 loader。`source` 兼容字符串（单源）与列表（同内容镜像合源）：
  合源条目共享 repo/path/校验字段，装载时照引擎同口径展开成逐源条目。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from neostudio import paths

CATALOG_FILENAME = "models.json"
REQUIRED_KEYS = ("id", "family", "role", "kind", "category", "files", "sources")
GROUPS = ("core", "extra")
SOURCES = ("modelscope", "huggingface")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def catalog_path() -> Path:
    """只读缺口清单 = 引擎侧随包件（真源）：`<引擎仓库>/src/neolab/core/catalog/models.json`。

    引擎仓库根按 环境变量 > 设置键 > 随包探测（`<安装目录>/engine`）> 本机默认 解析
    （`paths.engine_src_root()`，与 engine_link 引导同一份）。仓库不在位时返回这条解析
    路径（文件不存在 → `load_catalog` 显式报 `catalog_missing`）—— 不回落随包副本：
    副本会漂移，缺口面板宁可说「清单不可用」，也不给过期的仓库 / 路径 / 校验和。
    """
    return paths.engine_src_root() / "neolab" / "core" / "catalog" / CATALOG_FILENAME


def _norm(value) -> str:
    return str(value or "").replace("\\", "/").strip().strip("/").lower()


def _text(value, limit: int = 200) -> str:
    return str(value or "").strip()[:limit]


def _names(raw) -> list:
    out = []
    for value in (raw or []):
        name = _text(value, 200)
        if name and name not in out:
            out.append(name)
    return out


def _source_names(raw) -> list:
    """`source` 兼容两形：字符串 = 单源；列表 = 同内容镜像合源（照引擎 `catalog._source_names` 同口径）。"""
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
        # 校验字段照引擎 `catalog._sources` 同口径透传：sha256 形状不对置空，size_bytes 钳到非负
        digest = _text(entry.get("sha256"), 64).lower()
        try:
            size_bytes = int(entry.get("size_bytes") or 0)
        except (TypeError, ValueError):
            size_bytes = 0
        for source in names:
            out.append({"source": source, "repo": repo, "path": _norm(entry.get("path")),
                        "sha256": digest if _SHA256_RE.match(digest) else "",
                        "size_bytes": max(0, size_bytes),
                        # 照引擎 `catalog._sources` 同口径透传可选落位名（缺省空 = 远端 basename）
                        "dest_name": _text(entry.get("dest_name"), 200)})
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
        "sources": _sources(raw.get("sources")),
    }


def load_catalog(path=None) -> dict:
    """读引擎侧清单（`catalog_path()`）：坏条目跳过并登记 `warnings`；整份读不到显式报码 —— 缺口面板要说「清单不可用」，不能装没缺口。"""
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


def _row_engine_family(row: dict) -> str:
    """引擎签名那一枚家族名：`n/a` / `unsupported(...)` / `unknown (...)` 一律空串（与前端 lib 同口径）。"""
    value = _norm(row.get("engine_family"))
    if not value or value.startswith("unsupported") or value in ("n/a", "na", "unknown"):
        return ""
    return value.split("(", 1)[0].strip()


def match_item(item: dict, rows: list) -> dict | None:
    """这一条在本机清单里的那一发：文件名对（正选或备选）+ 目录对 + 家族闸门对。

    同一条目命中多发时取**最大的一发**：缺口面板要说的是「本机在用的那一发」，不是最先翻到的那发。
    """
    names = {name.lower() for name in (item["files"] + item["alt_files"])}
    category = _norm(item["category"])
    want = _norm(item["family"])
    best = None
    for row in rows:
        name = str(row.get("name") or "").lower()
        if name not in names:
            continue
        if category and _norm(row.get("dir")) != category:
            continue
        if want not in (_norm(row.get("family")), _row_engine_family(row)):
            continue
        cand = {"rel": str(row.get("rel") or "").replace("\\", "/"),   # 原样大小写：下载中心要按它落目标路径
                "path": str(row.get("path") or ""),
                "name": str(row.get("name") or ""), "size_gb": float(row.get("size_gb") or 0),
                "matched": "exact" if name == item["files"][0].lower() else "alt",
                "quant_form": _text(row.get("quant_form"), 24),
                "family_source": _text(row.get("family_source"), 24)}
        if best is None or cand["size_gb"] > best["size_gb"]:
            best = cand
    return best


def scan(listing: dict, catalog: dict | None = None) -> dict:
    """缺口扫描：逐条在本机清单里找文件，按家族汇总缺几项 / 缺多少 GB / 必需项缺不缺。

    `engine_family_ready` 是这一家在引擎家族表里有没有 —— 清单里有文件而内核不认这一家，
    缺口面板要说「内核不认这一家」，不能让用户去下载跑不起来的东西。
    """
    cat = catalog or load_catalog()
    rows = list((listing or {}).get("models") or [])
    engine_families = {str(f).lower() for f in ((listing or {}).get("engine_families") or [])}
    out_items = []
    for item in cat["items"]:
        found = match_item(item, rows)
        entry = dict(item)
        entry["present"] = found is not None
        entry["found"] = found
        entry["engine_family_ready"] = item["family"] in engine_families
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
        "model_root": (listing or {}).get("model_root") or "",
        "items": out_items,
        "families": families,
        "missing_total": len(missing_all),
        "required_missing": len([e for e in missing_all if e["required"]]),
        "missing_gb": round(sum(float(e["size_gb"]) for e in missing_all), 2),
        "family_of_item": {e["id"]: e["family"] for e in out_items},
    }
