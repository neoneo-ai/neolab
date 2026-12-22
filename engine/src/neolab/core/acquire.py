"""模型取件（清单驱动的本地下载）：断点续传 + 校验 + 落位，纯 stdlib（urllib/hashlib/shutil）。

取件只由显式命令触发（CLI `neolab download` / 直调 `fetch_family`），出图/出片
**永不**自动取件：服务机上默默拉几十 GB 是灾难；缺模型就该显式报错，报错带清单指引
（见 `registry.resolve_models` 的 `details.catalog`）。口径：
- 断点：`<name>.part` + `<name>.part.meta.json`（url/total/etag/done），续传前对 URL 与
  ETag，对不上 = 远端文件换了，清掉重下；完成后原子替换正式名，不留 `.done` 标记文件
  （完成 = 正式名存在且大小/hash 吻合）。
- 校验：source 条目带 `sha256` -> 完成即校验（不吻合 = `.part` 改名 `.bad` 保留现场、
  显式 `checksum_mismatch`，不静默删用户盘上的东西）；没有 hash -> 按 `size_bytes`/
  Content-Length 字节数对账。
- 磁盘：下载前 `shutil.disk_usage` 对账剩余空间（总大小已知才对账），不足 = `disk_full`，
  留 512MB 余量。
- 镜像不自动换：直连失败 = `download_source_unreachable` + 代理/镜像提示，换源是调用方的
  决定（`--source` / `NEO_HF_ENDPOINT` / 桌面端设置）。
- `NEO_NO_ACQUIRE=1` = 取件总开关关（`acquire_disabled`），与 `NEO_MODEL_ROOT` 同环境变量口径。
- 模型根吃 `registry.MODEL_ROOT` 唯一真源；落点必须在模型根内、且一级目录在该角色的
  `registry.ROLE_DIRS` 解析目录里（清单写错就显式 `catalog_invalid_dest`）。
- 超时口径 = socket 读超时兼任停滞检测：`sock_read` 秒收不到字节 = 连接死了，抛可重试错
  进下一轮续传（不再另设 stall 钟）。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from neolab.core import catalog as model_catalog
from neolab.core import registry
from neolab.errors import EngineError

PART_SUFFIX = ".part"
META_SUFFIX = ".part.meta.json"
BAD_SUFFIX = ".bad"
CHUNK_BYTES = 4 * 1024 * 1024
MAX_ATTEMPTS = 3
RETRY_BACKOFF_S = 5.0
SOCK_READ_S = 180.0             # 与 Studio hub 默认 sock_read 同口径
DISK_MARGIN_BYTES = 512 * 1024 * 1024
DEFAULT_HF_ENDPOINT = "https://huggingface.co"
MS_BASE = "https://modelscope.cn"
USER_AGENT = "neolab-engine-acquire/0.1"
# CLI 映射到退出码 5（传输层失败）的码；其余一律按被拒（退出码 2）处理
TRANSPORT_CODES = ("download_source_unreachable",)


@dataclass
class AcquireSettings:
    """取件设置：源 / HF 端点（可换镜像）/ token / socket 读超时 / 重试次数。"""
    source: str = "modelscope"
    hf_endpoint: str = DEFAULT_HF_ENDPOINT
    token: str = ""
    sock_read: float = SOCK_READ_S
    attempts: int = MAX_ATTEMPTS


def resolve_settings(source=None, hf_endpoint=None, token=None) -> AcquireSettings:
    """CLI/env -> 取件设置：显式参数 > env（NEO_HF_ENDPOINT / HF_TOKEN / MODELSCOPE_TOKEN）> 默认。"""
    src = str(source or "modelscope").strip().lower()
    if src not in model_catalog.SOURCES:
        raise EngineError("source_invalid",
                          f"取件源只接受 {list(model_catalog.SOURCES)}，收到 {source!r}")
    endpoint = (str(hf_endpoint or os.environ.get("NEO_HF_ENDPOINT") or "").strip()
                or DEFAULT_HF_ENDPOINT)
    tok = str(token or "").strip()
    if not tok:
        tok = str(os.environ.get("HF_TOKEN" if src == "huggingface" else "MODELSCOPE_TOKEN")
                  or "").strip()
    return AcquireSettings(source=src, hf_endpoint=clean_endpoint(endpoint), token=tok)


def clean_endpoint(endpoint: str) -> str:
    value = str(endpoint or "").strip().rstrip("/")
    return value or DEFAULT_HF_ENDPOINT


def source_url(source: str, repo: str, path: str,
               hf_endpoint: str = DEFAULT_HF_ENDPOINT) -> str:
    """双源直链：MS 走 resolve/master；HF 走 resolve/main（**不带** /models/ 前缀——
    2026-12 实测 huggingface.co/models/<repo>/resolve/... 一律 404，正确形态是
    <endpoint>/<repo>/resolve/main/<path>，repo 大小写不敏感）。端点可换镜像。"""
    repo = str(repo).strip().strip("/")
    path = str(path).strip().strip("/")
    if source == "modelscope":
        return f"{MS_BASE}/models/{repo}/resolve/master/{quote(path)}"
    return f"{clean_endpoint(hf_endpoint)}/{repo}/resolve/main/{quote(path)}"


def source_headers(settings: AcquireSettings) -> dict:
    headers = {"User-Agent": USER_AGENT}
    if settings.token:
        headers["Authorization"] = f"Bearer {settings.token}"
    return headers


def default_transport(url, headers, timeout, range_start=0, method="GET"):
    """urllib 传输层（测试接缝：`transport=` 传替身整层换掉）。

    返回带 `read()/status/headers/close` 的对象（上下文管理器可用）。`range_start>0` =
    Range 续传；`method="HEAD"` = 只探测不带体。代理跟系统环境变量走（urllib 默认认
    HTTP_PROXY/HTTPS_PROXY，与 Studio aiohttp `trust_env` 同口径）。
    """
    hdrs = dict(headers)
    if range_start > 0:
        hdrs["Range"] = f"bytes={range_start}-"
    req = Request(url, method=method, headers=hdrs)
    return urlopen(req, timeout=timeout)


def part_paths(dest: Path):
    """断点对：`<name>.part` + `<name>.part.meta.json`（meta 带 url/total/etag/done）。"""
    part = dest.with_name(dest.name + PART_SUFFIX)
    meta = dest.with_name(dest.name + PART_SUFFIX + META_SUFFIX)
    return part, meta


def _read_meta(meta_path: Path) -> dict:
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_meta(meta_path: Path, state: dict) -> None:
    """meta 走临时文件 + 原子替换：断电也只见旧或新，不见半份 JSON。"""
    tmp = meta_path.with_name(meta_path.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, meta_path)


def _clear_part(part: Path, meta: Path) -> None:
    for path in (part, meta):
        try:
            if path.is_file():
                path.unlink()
        except OSError:
            pass


class _Retryable(Exception):
    """可重试的中途失败（服务端断流、读超时）：`.part` 保留，外层循环进下一轮续传。"""


def sha256_file(path: Path, chunk: int = CHUNK_BYTES) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _check_disk(root: Path, needed: int) -> None:
    """磁盘对账：剩余空间不足 = `disk_full`（留 margin，别把盘顶满殃及别的写）。

    读不到剩余空间（盘符未挂载等）不拦路：让写本身说话（OSError 进重试链）。
    """
    if needed <= 0:
        return
    probe = Path(root)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        return
    if free < needed + DISK_MARGIN_BYTES:
        raise EngineError("disk_full",
                          f"磁盘剩余空间不足：需要约 {needed / 2**30:.2f}GB（含余量），"
                          f"只剩 {free / 2**30:.2f}GB（{probe}）",
                          details={"needed_bytes": needed, "free_bytes": free,
                                   "margin_bytes": DISK_MARGIN_BYTES, "root": str(probe)})


def _ensure_acquire_allowed() -> None:
    """取件总开关：`NEO_NO_ACQUIRE=1` = 不做任何网络取件（调用期读 env，测试可换）。"""
    if os.environ.get("NEO_NO_ACQUIRE", "").strip().lower() in ("1", "true", "yes", "on"):
        raise EngineError("acquire_disabled",
                          "取件开关已关（NEO_NO_ACQUIRE=1）：引擎不做网络取件；"
                          "需要取件请去掉该环境变量后重试")


def unreachable_hint(source: str) -> str:
    if source == "huggingface":
        return ("HF 端点直连失败：检查代理是否生效（urllib 认 HTTP_PROXY/HTTPS_PROXY 环境变量），"
                "或换镜像 --hf-endpoint https://hf-mirror.com；本模块不自动换源")
    return ("ModelScope 连不通：检查本机网络与代理后重试，"
            "或换 HF 源 --source huggingface / 镜像 --hf-endpoint")


def _response_total(headers, status: int, range_start: int) -> int:
    """GET 响应的总大小：206 用 Content-Range 的 total，200 用 Content-Length 全量。"""
    content_range = str(headers.get("Content-Range") or "")
    if "/" in content_range:
        tail = content_range.rsplit("/", 1)[1].strip()
        if tail.isdigit():
            return int(tail)
    try:
        length = int(headers.get("Content-Length") or 0)
    except (TypeError, ValueError):
        return 0
    if length <= 0:
        return 0
    return length if status == 200 else length + range_start


def _stream_to_part(url, part, meta_path, headers, settings, transport, done, total,
                    progress=None):
    """一轮流式写（Range 续传），返回 (done, total, etag)。

    中途断流/读超时/服务端提前收束 = `_Retryable`（外层循环进下一轮续传）；
    `.part` 原样保留，meta 每 5 秒落一次盘（崩溃最多丢 5 秒进度）。
    """
    etag = ""
    with transport(url, headers, settings.sock_read, done) as resp:
        status = int(getattr(resp, "status", 0) or 0)
        if done > 0 and status == 200:
            done = 0                       # Range 不被 honored（全量响应）：覆写重下
        etag = str(resp.headers.get("ETag") or "")
        remote_total = _response_total(resp.headers, status, done)
        if remote_total:
            total = remote_total
        if total and done > total:
            done = 0                      # 本地 part 比远端总长大：远端文件变了，重下
        with open(part, "ab" if done else "wb") as f:
            f.seek(done)
            last_tick = time.time()
            last_report = done
            while True:
                try:
                    block = resp.read(CHUNK_BYTES)
                except Exception as exc:  # 网络栈异常族杂（IncompleteRead 等），一律当可重试
                    raise _Retryable(f"read interrupted: {type(exc).__name__}: {exc}") from exc
                if not block:
                    break
                f.write(block)
                done += len(block)
                now = time.time()
                if now - last_tick >= 5.0:
                    f.flush()
                    _write_meta(meta_path, {"url": url, "total": total, "etag": etag,
                                            "done": done})
                    last_tick = now
                if progress is not None and now - last_report >= 1.0:
                    progress(done, total)
                    last_report = now
            f.flush()
    _write_meta(meta_path, {"url": url, "total": total, "etag": etag, "done": done})
    if total and done < total:
        raise _Retryable(f"stream ended early: {done}/{total} bytes")
    return done, total, etag


def download_file(url, dest, *, settings=None, transport=None, expected_total=0,
                  sha256="", progress=None):
    """单发取件：探测（大小/ETag）-> 磁盘对账 -> 断点续传 -> 校验 -> 原子落位。

    成功返回 `{status: downloaded|resumed, bytes, dest, sha256?}`；失败抛 EngineError：
    - 网络类（超时/断流/5xx/429）重试 `settings.attempts` 轮、退避 `RETRY_BACKOFF_S*attempt`，
      耗尽抛 `download_source_unreachable`（`.part` 保留，下次接着传）；
    - 4xx（除 408/429）= `http_error`（不重试；私有仓提示带 --token）；
    - sha256 不吻合 = `checksum_mismatch`（`.part` 改名 `.bad` 保留现场，不静默删）。
    大小与 hash 都未知时以「流自然收束」为完成判据（没有可对账的账）。
    """
    settings = settings or resolve_settings()
    transport = transport or default_transport
    dest = Path(dest)
    part, meta_path = part_paths(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = source_headers(settings)

    # 探测：总大小与 ETag（HEAD 失败不拦路 —— GET 响应里同样给得出）
    total, etag = 0, ""
    try:
        with transport(url, headers, settings.sock_read, 0, "HEAD") as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            etag = str(resp.headers.get("ETag") or "")
    except Exception:
        total, etag = 0, ""
    total = total or int(expected_total or 0)

    # 续传态：meta 的 URL 对不上 = 远端目标变了，清掉重下；对得上 = 从 part 实际大小接着传
    done = 0
    meta = _read_meta(meta_path)
    if meta and part.is_file():
        if meta.get("url") != url:
            _clear_part(part, meta_path)
        else:
            meta_etag = str(meta.get("etag") or "")
            if total and etag and meta_etag and meta_etag != etag:
                _clear_part(part, meta_path)      # ETag 变了：远端文件换了
            else:
                done = part.stat().st_size
                etag = etag or meta_etag
                total = total or int(meta.get("total") or 0)
    resumed_from = done

    if total and done < total:
        _check_disk(dest.parent, total - done)

    last_error = None
    for attempt in range(1, settings.attempts + 1):
        try:
            done, total, etag = _stream_to_part(url, part, meta_path, headers, settings,
                                                transport, done, total, progress)
            if total and done != total:
                raise _Retryable(f"byte count mismatch: {done}/{total}")
            break
        except EngineError:
            raise
        except HTTPError as exc:
            if exc.code not in (408, 429) and exc.code < 500:
                details = {"status": exc.code, "url": url, "dest": str(dest)}
                if exc.code in (401, 403):
                    details["hint"] = "私有仓或访问受限：带 --token（或 env HF_TOKEN / MODELSCOPE_TOKEN）"
                raise EngineError("http_error",
                                  f"源返回 HTTP {exc.code}，不重试：{dest.name}",
                                  details=details)
            last_error = exc
        except (OSError, URLError, _Retryable) as exc:
            last_error = exc
        try:
            _write_meta(meta_path, {"url": url, "total": total, "etag": etag,
                                    "done": part.stat().st_size if part.is_file() else 0})
        except OSError:
            pass
        if attempt < settings.attempts:
            time.sleep(RETRY_BACKOFF_S * attempt)
    else:
        raise EngineError(
            "download_source_unreachable",
            f"下载失败（{settings.attempts} 次尝试）：{dest.name}\n"
            f"最后错误：{type(last_error).__name__}: {last_error}\n"
            f"{unreachable_hint(settings.source)}",
            details={"url": url, "dest": str(dest), "attempts": settings.attempts,
                     "last_error": f"{type(last_error).__name__}: {last_error}",
                     "part": str(part) if part.is_file() else ""})

    # 校验：sha256 优先（有 pin 才校验）；字节数对账已在下载循环里做完
    digest = ""
    if sha256:
        digest = sha256_file(part)
        if digest.lower() != str(sha256).lower():
            bad = dest.with_name(dest.name + BAD_SUFFIX)
            os.replace(part, bad)
            try:
                meta_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise EngineError("checksum_mismatch",
                              f"sha256 校验失败：{dest.name}\n预期 {sha256}\n实际 {digest}\n"
                              f"坏文件保留为 {bad.name}（供人工比对），删除后重试",
                              details={"expected": sha256, "actual": digest,
                                       "bad": str(bad), "url": url})

    os.replace(part, dest)               # 原子落位：正式名出现 = 下载完成
    try:
        meta_path.unlink(missing_ok=True)
    except OSError:
        pass
    info = {"status": "resumed" if resumed_from > 0 else "downloaded",
            "bytes": done, "dest": str(dest), "resumed_from": resumed_from}
    if digest:
        info["sha256"] = digest
    if progress is not None:
        progress(done, total or done)
    return info


def _check_dest(dest: Path, root: Path, item: dict) -> None:
    """落点闸门：必须在模型根内、且一级目录在该角色的解析目录里（否则 `resolve_model` 找不到）。"""
    resolved_root = Path(root).resolve()
    resolved = Path(dest).resolve()
    try:
        rel = resolved.relative_to(resolved_root)
    except ValueError:
        raise EngineError("catalog_invalid_dest",
                          f"清单落点越出模型根（{resolved_root}）：{dest}",
                          details={"dest": str(dest), "root": str(resolved_root)})
    first = rel.parts[0].lower() if len(rel.parts) > 1 else ""
    allowed = {d.lower() for d in registry.ROLE_DIRS.get(item["role"], [])}
    if first not in allowed:
        raise EngineError("catalog_invalid_dest",
                          f"清单落点目录 {first!r} 不在角色 {item['role']!r} 的解析目录 "
                          f"{sorted(allowed)} 里：{dest}",
                          details={"category": item["category"], "role": item["role"],
                                   "dest": str(dest)})


def plan_family(family, role="", all_roles=False, settings=None, root=None,
                catalog=None) -> list:
    """清单 -> 取件计划（不触网、不写盘）：`--dry-run` 与下载前对账用。

    缺省只取必填条目（`--all` 连可选条目一起，`--role` 指定单一角色）。
    落点 = 模型根 / category / 源文件名（仓库名原样保留、不改名 —— 改名会让
    「这发文件在仓库里到底是哪一发」失去对账；与内核出厂名不同时出图显式传
    `--model 角色=<名>`，对账看条目的 `factory_file` 字段）。
    例外：source 条目可带可选 `dest_name`（HF 子目录里 basename 是通用的
    `diffusion_pytorch_model.safetensors`，同 category 多条目会撞名）——落位用它，
    对账不变（repo/path/sha256 都还在条目里）。
    """
    _ensure_acquire_allowed()
    settings = settings or resolve_settings()
    cat = catalog if catalog is not None else model_catalog.load_catalog()
    if not cat["success"]:
        raise EngineError("catalog_unavailable",
                          f"模型清单不可用（{cat['code']}）：{cat['path']}",
                          details={"code": cat["code"], "path": cat["path"],
                                   "warnings": list(cat["warnings"])})
    items = model_catalog.items_for(family, role=role, catalog=cat)
    if not items:
        raise EngineError("not_in_catalog",
                          f"清单里没有家族 {family!r}"
                          + (f"（角色 {role!r}）" if role else "")
                          + f"；清单里的家族：{', '.join(cat['families']) or '(空)'}",
                          details={"family": family, "role": role,
                                   "known_families": cat["families"]})
    if not all_roles and not role:
        items = [item for item in items if item["required"]]
    root = Path(root) if root else registry.MODEL_ROOT
    plan = []
    for item in items:
        src = next((s for s in item["sources"] if s["source"] == settings.source), None)
        source_path = (src.get("url_path") or src["path"]) if src else ""
        entry = {"id": item["id"], "family": item["family"], "role": item["role"],
                 "category": item["category"], "required": item["required"],
                 "source": settings.source,
                 "repo": src["repo"] if src else "",
                 "repo_path": source_path,
                 "sha256": src["sha256"] if src else "",
                 "size_bytes": src["size_bytes"] if src else 0}
        if src is None or not src["path"]:
            repos = "; ".join(f"{s['source']}:{s['repo']}"
                              for s in item["sources"]) or "(无来源声明)"
            entry.update({"status": "repo_only", "dest": "", "url": "", "name": "",
                          "factory_file": item["files"][0],
                          "guidance": f"这一发在公开源（{settings.source}）没有直链，"
                                      f"清单只认到仓库：{repos}；去桌面端下载中心整仓浏览，"
                                      "或从仓库取件后手动放进落点目录"})
            plan.append(entry)
            continue
        landed = src.get("dest_name") or Path(source_path).name
        entry.update({"status": "planned",
                      "name": landed,
                      "factory_file": item["files"][0],
                      "url": source_url(settings.source, src["repo"], source_path,
                                        settings.hf_endpoint),
                      "dest": str(root / item["category"] / landed)})
        _check_dest(Path(entry["dest"]), root, item)
        plan.append(entry)
    return plan


def run_plan(plan, *, settings=None, force=False, transport=None, progress=None) -> list:
    """执行取件计划：逐发下载缺失项（已存在 = 跳过，`--force` = 重下覆盖）。

    网络/校验失败即抛 EngineError（fail-fast：已下载的发是原子落位的，重跑断点续传）；
    整仓条目（`repo_only`）不是错，进 results 带指引。
    """
    _ensure_acquire_allowed()
    settings = settings or resolve_settings()
    transport = transport or default_transport
    results = []
    for entry in plan:
        if entry.get("status") == "repo_only":
            results.append(dict(entry))
            continue
        dest = Path(entry["dest"])
        if dest.is_file() and not force:
            results.append({**entry, "status": "exists", "bytes": dest.stat().st_size})
            continue
        info = download_file(entry["url"], dest, settings=settings, transport=transport,
                             expected_total=int(entry.get("size_bytes") or 0),
                             sha256=str(entry.get("sha256") or ""), progress=progress)
        results.append({**entry, **info})
    return results


def fetch_family(family, *, role="", all_roles=False, source=None, hf_endpoint=None,
                 token=None, root=None, force=False, transport=None, progress=None) -> list:
    """一站式取件：计划 + 执行（直调函数口径；CLI `download` 走同两步，中间可 --dry-run）。"""
    settings = resolve_settings(source, hf_endpoint, token)
    plan = plan_family(family, role=role, all_roles=all_roles, settings=settings, root=root)
    return run_plan(plan, settings=settings, force=force, transport=transport,
                    progress=progress)