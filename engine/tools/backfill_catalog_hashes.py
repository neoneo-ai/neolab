"""给清单回填 sha256 / size_bytes 的一次性维护脚本（HF tree API + ModelScope files API）。

用法：
  python tools/backfill_catalog_hashes.py [--dry-run] [--force]
      [--source both|modelscope|huggingface] [--hf-endpoint URL]

口径：
- 只填「有 path 且缺 sha256」的 source 条目（幂等可重跑）；已有 sha256 的不动（--force 重算）。
- `source` 兼容字符串与列表（同内容镜像合源）：合源条目逐源回填；两源远端 sha 分叉 =
  显式报出（一枚 sha256 pin 不住两发，需拆成两条条目），不静默覆盖。
- HF：GET {endpoint}/api/models/{repo}/tree/main/{父目录} -> entries[].lfs.sha256 + size
  （safetensors 都是 LFS 件；非 LFS 没有 lfs.sha256 -> 留空，校验退字节数）。
- ModelScope：GET {MS_BASE}/api/v1/models/{repo}/repo/files?Revision=master -> Data.Files[]
  按 Path 匹配取 Size / Sha256（字段名大小写防御；没有 sha 字段 -> 留空）。
- 回填目标 = `src/neolab/core/catalog/models.json`（唯一真源）；写回 = 临时文件 + 原子替换，
  `--dry-run` 只打对账报告不落盘。
- 纯 stdlib（urllib/json）；每发查询之间歇 0.3s，别把源站打疼。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ENGINE_SRC = Path(__file__).resolve().parents[1] / "src"
if str(ENGINE_SRC) not in sys.path:
    sys.path.insert(0, str(ENGINE_SRC))

from neolab.core import catalog as model_catalog   # noqa: E402  清单唯一真源在引擎侧

CATALOG_PATH = model_catalog.catalog_path()
MS_BASE = "https://modelscope.cn"
HF_DEFAULT_ENDPOINT = "https://huggingface.co"
USER_AGENT = "neolab-engine-catalog-backfill/0.1"
_SHA_HEXDIGITS = set("0123456789abcdef")


def http_json(url: str, timeout: float = 30.0):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _norm_sha(value) -> str:
    text = str(value or "").strip().lower()
    if len(text) == 64 and all(ch in _SHA_HEXDIGITS for ch in text):
        return text
    return ""


def _norm_int(value) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def ms_dir_index(repo: str, dirname: str) -> dict:
    """ModelScope 单层目录文件清单（`Root=` 参数直查父目录，不 BFS 全仓）-> {小写 path: {...}}。

    实测（2026-12-05）：条目带 `Path`（全路径）/ `Sha256`（真 sha256）/ `Size` / `Type=blob`。
    """
    url = f"{MS_BASE}/api/v1/models/{repo}/repo/files?Revision=master"
    if dirname:
        url += f"&Root={dirname}"
    data = http_json(url)
    files = ((data or {}).get("Data") or {}).get("Files") or []
    index: dict = {}
    for entry in files:
        if not isinstance(entry, dict):
            continue
        path = str(entry.get("Path") or entry.get("Name") or "").strip().strip("/")
        if not path:
            continue
        sha = ""
        for key in ("Sha256", "sha256", "Hash", "hash"):
            sha = _norm_sha(entry.get(key))
            if sha:
                break
        index[path.lower()] = {"size": _norm_int(entry.get("Size") or entry.get("size")),
                               "sha256": sha}
    return index


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="清单 sha256/size_bytes 回填（幂等）")
    ap.add_argument("--dry-run", action="store_true", help="只打对账报告，不写回")
    ap.add_argument("--force", action="store_true", help="已有 sha256 的条目也重算")
    ap.add_argument("--source", choices=("both", "modelscope", "huggingface"),
                    default="both", help="回填哪个源（缺省 both）")
    ap.add_argument("--hf-endpoint", dest="hf_endpoint",
                    default=os.environ.get("NEO_HF_ENDPOINT") or HF_DEFAULT_ENDPOINT)
    args = ap.parse_args(argv)

    if not CATALOG_PATH.is_file():
        print(f"清单不存在：{CATALOG_PATH}")
        return 2
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    ms_cache: dict = {}
    hf_cache: dict = {}
    filled: list = []
    missing: list = []
    skipped = 0

    for item in raw.get("items") or []:
        ident = str(item.get("id") or "?")
        for src in item.get("sources") or []:
            if not isinstance(src, dict):
                continue
            names = src.get("source")
            names = names if isinstance(names, list) else [names]
            for source in (str(n or "").lower() for n in names):
                if args.source != "both" and source != args.source:
                    continue
                path = str(src.get("path") or "").strip().strip("/")
                repo = str(src.get("repo") or "").strip().strip("/")
                if not path or not repo:
                    skipped += 1                      # 整仓条目：没有文件可校验
                    continue
                if _norm_sha(src.get("sha256")) and not args.force:
                    skipped += 1                      # 已有 hash：不动
                    continue
                try:
                    if source == "modelscope":
                        dirname = path.rsplit("/", 1)[0] if "/" in path else ""
                        key = (repo, dirname)
                        if key not in ms_cache:
                            ms_cache[key] = ms_dir_index(repo, dirname)
                        info = ms_cache[key].get(path.lower())
                    elif source == "huggingface":
                        dirname = path.rsplit("/", 1)[0] if "/" in path else ""
                        key = (repo, dirname)
                        if key not in hf_cache:
                            hf_cache[key] = hf_tree_index(args.hf_endpoint, repo, dirname)
                        info = hf_cache[key].get(path.lower())
                    else:
                        missing.append((ident, source, "未知源"))
                        continue
                except Exception as exc:
                    missing.append((ident, source, f"{type(exc).__name__}: {exc}"))
                    continue
                time.sleep(0.3)
                if not info:
                    missing.append((ident, source, f"仓库文件树里没找到 {path}"))
                    continue
                old_sha = _norm_sha(src.get("sha256"))
                if old_sha and info["sha256"] and old_sha != info["sha256"]:
                    # 合源条目镜像分叉：一枚 sha256 pin 不住两发，显式报出（需拆成两条各 pin）
                    missing.append((ident, source,
                                    f"合源条目 sha 分叉：条目 {old_sha[:16]}… vs 远端 "
                                    f"{info['sha256'][:16]}…，需拆成两条条目"))
                    continue
                src["sha256"] = old_sha or info["sha256"]
                src["size_bytes"] = _norm_int(src.get("size_bytes")) or info["size"]
                filled.append((ident, source, src["sha256"] or "(无 LFS sha)",
                               src["size_bytes"]))

    for ident, source, sha, size in filled:
        print(f"[fill]  {ident} ({source}): sha256={sha[:16]}… size={size}")
    for ident, source, why in missing:
        print(f"[MISS]  {ident} ({source}): {why}")
    print(f"合计：回填 {len(filled)}，查无 {len(missing)}，跳过 {skipped}（整仓/已有 hash）")

    if filled and not args.dry_run:
        tmp = CATALOG_PATH.with_name(CATALOG_PATH.name + ".tmp")
        tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, CATALOG_PATH)
        print(f"已写回：{CATALOG_PATH}")
    elif filled and args.dry_run:
        print("dry-run：未写回")
    return 0 if not missing else 1


def hf_tree_index(endpoint: str, repo: str, dirname: str) -> dict:
    """HF 仓库某一级目录的 tree API -> {小写 path: {"size", "sha256"}}（lfs.sha256 优先）。"""
    base = f"{endpoint.rstrip('/')}/api/models/{repo}/tree/main"
    url = f"{base}/{dirname}" if dirname else base
    entries = http_json(url)
    index: dict = {}
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or entry.get("type") != "file":
            continue
        path = str(entry.get("path") or "")
        lfs = entry.get("lfs") or {}
        # 实测：HF tree API 的 lfs 没有 sha256 字段；64 位十六进制的 lfs.oid 就是 sha256
        # （与 ModelScope 的 Sha256 逐位核对一致）；40 位十六进制（老 sha1 口径）不收。
        sha = _norm_sha(lfs.get("sha256")) or _norm_sha(lfs.get("oid"))
        size = _norm_int(lfs.get("size")) or _norm_int(entry.get("size"))
        index[path.lower()] = {"size": size, "sha256": sha}
    return index


if __name__ == "__main__":
    sys.exit(main())