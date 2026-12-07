"""模型取件 hub（P1）：缺口清单里的那几条，直接从双源拉进模型根。

口径要点（与参考端 `studio/model_hub.py` 的差别都写在下面，不照抄它的 ComfyUI 依赖）：

- **落点 = 模型根 + 清单目录**：参考端吃 ComfyUI 那份目录注册表，这里不引它
  （`test_no_comfy_import.py` 是硬约束）。缺口清单的 `category` 本来就是模型根下的相对目录
  （`diffusion_models/Krea2`、`text_encoders`、`vae`），落点由它定，越出模型根一律拒。
- **只取缺口清单声明过的仓库**：这条路由能把文件写进模型根，等于本机一个写盘口子。
  放开成「给什么 URL 下什么」，局域网配对页带着 token 打进来就是任意主机抓取 + 任意落盘。
  仓库必须在缺口清单里（真源在引擎侧，解析见 `model_catalog.catalog_path`）；整仓浏览条目
  （`path` 为空）挑中的文件要先在实时文件树里对得上才放行
  —— 我们不发明 URL，也不许别人替我们发明。
- **断点形状**：`<目标名>.part` + `<目标名>.part.meta.json`（记 source / repo / path / total / etag / done）。
  续传吃 `Range: bytes=<part 字节数>-`；断点与本次文件不一致（换源、换仓库路径、服务端 ETag 变了）
  就清掉旧断点重下，并在快照里说清 —— 让用户手工删 `.part` 是把工程问题推给他。
- **暂停留断点、取消清断点**：参考端只有一条 cancel（取消即留断点）。补齐面板要的是
  「先停这个、晚点接着下」和「这个不要了、别占盘」两个动作，所以拆成 pause / cancel。
- **单任务 + 队列**：一次一条（大文件并发拉是带宽互抢），后点的进队列，前一条落定自动接力。
- 完整性两道关：先**字节数**（`done == total` 才 `os.replace` 原子落位，半截的留在
  `.part` 里 —— 引擎扫盘按 safetensors header 读，模型根里出现半文件就是毒）；再**清单摘要**
  （source 条目带 `sha256` 就在落位前读回校验，不吻合 = `.part` 改名 `.bad` 保留现场 +
  显式 `checksum_mismatch`，与引擎 `acquire.download_file` 同口径；没有 hash 对账 `size_bytes`）。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import time
from pathlib import Path

import aiohttp
from aiohttp import web

from neostudio import fsutil, model_catalog, paths

logger = logging.getLogger(__name__)

MS_BASE = "https://modelscope.cn"
HF_DEFAULT_ENDPOINT = "https://huggingface.co"
USER_AGENT = "neo-studio"
# 国内网络默认解析不到 huggingface.co：报错要给「换镜像端点」这条出路，一行 gaierror 没人看得懂
HF_UNREACHABLE_HINT = "（HF 端点连不上：把「HF 端点」改成镜像站根地址，如 https://hf-mirror.com）"
MS_UNREACHABLE_HINT = "（ModelScope 连不通：检查本机网络与代理后重试，或改用 HF 端点）"
SETTINGS_FILENAME = "model_hub.json"
SOURCES = ("modelscope", "huggingface")
CHUNK_SIZE = 4 * 1024 * 1024
PART_SUFFIX = ".part"
META_SUFFIX = ".part.meta.json"
BAD_SUFFIX = ".bad"                     # 引擎 `acquire.BAD_SUFFIX` 同口径：坏件保留为 <名>.bad 供人工比对
DISK_MARGIN_BYTES = 512 * 1024 * 1024  # 引擎 `acquire.DISK_MARGIN_BYTES` 同值：磁盘对账留余量
FILE_CACHE_TTL = 600.0
MAX_QUEUE = 12
MAX_HISTORY = 24
MAX_REPO_FILES = 400

DEFAULT_SETTINGS = {
    "source": "modelscope",
    "hf_endpoint": HF_DEFAULT_ENDPOINT,
    "hf_token": "",
    "ms_token": "",
    "timeout_total": 3600,
    "sock_read": 180,
}

# 仓库里的模型文件扩展名：非这一批不进可下载清单（config.json / .md 不是权重）
MODEL_EXTENSIONS = {".safetensors", ".bin", ".pth", ".pt", ".ckpt", ".gguf", ".onnx", ".npz"}

# split_files/<category>/ 是 Comfy-Org repackaged 仓库的落盘约定；仓库根散放的那批按文件名关键词兜底
SPLIT_CATEGORY = {
    "checkpoints": "checkpoints",
    "diffusion_models": "diffusion_models",
    "transformer": "diffusion_models",
    "unet": "diffusion_models",
    "vae": "vae",
    "vae_encode": "vae",
    "vae_decode": "vae",
    "audio_vae": "audio_vae",
    "text_encoders": "text_encoders",
    "text_encoder": "text_encoders",
    "clip": "text_encoders",
    "clip_vision": "clip_vision",
    "loras": "loras",
    "lora": "loras",
    "controlnet": "controlnet",
    "model_patches": "model_patches",
    "upscale_models": "upscale_models",
    "latent_upscale_models": "upscale_models",
    "audio_encoders": "audio_encoders",
}
FILENAME_CATEGORY = (
    ("clip_vision", "clip_vision"),
    ("audio_vae", "audio_vae"),
    ("vae", "vae"),
    ("lora", "loras"),
    ("esrgan", "upscale_models"),
    ("upscale", "upscale_models"),
    ("upscaler", "upscale_models"),
    ("controlnet", "controlnet"),
    ("text_encoder", "text_encoders"),
    ("t5", "text_encoders"),
    ("qwen", "text_encoders"),
    ("gemma", "text_encoders"),
    ("llama", "text_encoders"),
)

_BAD_FILE_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED = {"con", "prn", "aux", "nul"}


class HubError(Exception):
    """取件层的显式错误：code 进响应体、status 进 HTTP 状态，不粉饰成「操作失败」。"""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


# ---------------------------------------------------------------------------
# 设置（`<数据根>/configs/model_hub.json`）
# ---------------------------------------------------------------------------

def settings_path() -> Path:
    return paths.configs_dir() / SETTINGS_FILENAME


def clean_endpoint(value) -> str:
    """镜像端点必须是 http(s) 绝对地址；非法值回落官方端点（拼进 URL 的碎片比空值更难查）。"""
    ep = str(value if value is not None else "").strip().rstrip("/")
    if ep.startswith(("https://", "http://")):
        return ep
    return HF_DEFAULT_ENDPOINT


def _coerce_settings(raw: dict) -> dict:
    settings = dict(DEFAULT_SETTINGS)
    settings.update({k: v for k, v in (raw or {}).items() if k in DEFAULT_SETTINGS})
    settings["source"] = settings["source"] if settings.get("source") in SOURCES else "modelscope"
    settings["hf_endpoint"] = clean_endpoint(settings["hf_endpoint"])
    for key in ("hf_token", "ms_token"):
        settings[key] = str(settings.get(key) or "").strip()
    for key in ("timeout_total", "sock_read"):
        try:
            settings[key] = max(10, int(settings[key]))
        except (TypeError, ValueError):
            settings[key] = DEFAULT_SETTINGS[key]
    return settings


def load_settings() -> dict:
    stored = fsutil.read_json(settings_path(), "hub settings")
    return _coerce_settings(stored if isinstance(stored, dict) else {})


SECRET_KEYS = ("hf_token", "ms_token")


def save_settings(patch: dict) -> dict:
    """合并落盘：只吃白名单键；Token 只写这一份本机设置文件，回前端一律抹值（`public_settings`）。

    留空保存 = 不改（merged 语义），清除要显式发空串。
    """
    merged = load_settings()
    merged.update({k: v for k, v in (patch or {}).items() if k in DEFAULT_SETTINGS})
    settings = _coerce_settings(merged)
    fsutil.write_json_atomic(settings_path(), settings)
    return settings


def public_settings(settings: dict) -> dict:
    """给前端的设置：Token 只回「填过没有」，绝不回值（值只在出网请求头里用，见 `source_headers`）。

    取件快照每 ~1s 轮一发、面板每轮重画 —— token 明文进页面就是进 devtools、进 console 历史、
    进任何读得到 DOM 的东西，而面板只需要知道这一格填过没有。留空保存不改（`save_settings` 的
    merged 语义），清除要显式发空串。
    """
    public = dict(settings)
    for key in SECRET_KEYS:
        public[f"{key}_set"] = bool(str(public.get(key) or "").strip())
        public[key] = ""
    return public


# ---------------------------------------------------------------------------
# 源 URL 与请求头
# ---------------------------------------------------------------------------

def hf_api_model_url(endpoint: str, repo: str) -> str:
    return f"{clean_endpoint(endpoint)}/api/models/{repo}"


def hf_resolve_url(endpoint: str, repo: str, path: str) -> str:
    return f"{clean_endpoint(endpoint)}/models/{repo}/resolve/main/{path}"


def ms_files_url(repo: str, root: str = "") -> str:
    url = f"{MS_BASE}/api/v1/models/{repo}/repo/files?Revision=master"
    return f"{url}&Root={root}" if root else url


def ms_resolve_url(repo: str, path: str) -> str:
    return f"{MS_BASE}/models/{repo}/resolve/master/{path}"


def resolve_url(source: str, repo: str, path: str, settings: dict) -> str:
    if source == "modelscope":
        return ms_resolve_url(repo, path)
    return hf_resolve_url(settings["hf_endpoint"], repo, path)


def source_headers(source: str, settings: dict) -> dict:
    headers = {"User-Agent": USER_AGENT}
    token = str((settings.get("ms_token") if source == "modelscope"
                 else settings.get("hf_token")) or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def unreachable_hint(source: str) -> str:
    if source == "huggingface":
        return HF_UNREACHABLE_HINT
    if source == "modelscope":
        return MS_UNREACHABLE_HINT
    return ""


def download_timeout(settings: dict) -> aiohttp.ClientTimeout:
    return aiohttp.ClientTimeout(total=settings["timeout_total"], sock_read=settings["sock_read"])


def new_session() -> aiohttp.ClientSession:
    """`trust_env=True`：系统代理在注册表 / 环境变量里，aiohttp 默认不认 —— HF 那一路直连必挂。"""
    return aiohttp.ClientSession(trust_env=True)


# ---------------------------------------------------------------------------
# 名称安全与落点
# ---------------------------------------------------------------------------

def sanitize_filename(raw) -> str:
    """仓库内文件名 → 安全 basename：去目录、去非法字符、拒 `..` 与 Windows 保留名。"""
    name = str(raw if raw is not None else "").replace("\\", "/").split("/")[-1].strip()
    name = _BAD_FILE_CHARS.sub("_", name).strip(" .")
    if not name or name == ".." or name.split(".")[0].lower() in _WINDOWS_RESERVED:
        return ""
    return name[:180]


def sanitize_rel_dir(raw) -> str:
    """模型根下的相对目录：丢掉 `.` / `..` 与非法段（目录规则写歪就会落到模型根外面）。"""
    raw = str(raw if raw is not None else "").replace("\\", "/").strip("/")
    parts = [p for p in raw.split("/") if p and p not in (".", "..") and not _BAD_FILE_CHARS.search(p)]
    return "/".join(parts)[:180]


def validate_repo(raw) -> str:
    repo = str(raw if raw is not None else "").strip().strip("/")
    parts = [p for p in repo.split("/") if p]
    if len(parts) < 2 or any(p == ".." or _BAD_FILE_CHARS.search(p) for p in parts):
        raise HubError("repo_invalid", f"非法仓库名：{repo}", 400)
    return "/".join(parts)


def validate_repo_path(raw) -> str:
    path = str(raw if raw is not None else "").replace("\\", "/").strip("/")
    parts = [p for p in path.split("/") if p]
    if not parts or any(p == ".." for p in parts):
        raise HubError("path_invalid", f"非法仓库内路径：{path}", 400)
    return "/".join(parts)


def infer_category(rel_path: str) -> str:
    norm = str(rel_path or "").replace("\\", "/")
    parts = norm.split("/")
    if len(parts) >= 2 and parts[0] == "split_files":
        mapped = SPLIT_CATEGORY.get(parts[1].lower(), "")
        if mapped:
            return mapped
    name = parts[-1].lower()
    if name.endswith(".gguf"):
        return "diffusion_models"
    for keyword, category in FILENAME_CATEGORY:
        if keyword in name:
            return category
    return "diffusion_models"


def is_model_file(rel_path: str) -> bool:
    return Path(str(rel_path or "").replace("\\", "/")).suffix.lower() in MODEL_EXTENSIONS


def target_for(category: str, filename: str) -> Path:
    """落点 = 模型根 / 清单目录 / 安全文件名；越出模型根显式拒（这条路由能写盘，边界写在入口）。"""
    root = paths.model_root()
    name = sanitize_filename(filename)
    if not name:
        raise HubError("name_invalid", f"非法落盘文件名：{filename}", 400)
    if Path(name).suffix.lower() not in MODEL_EXTENSIONS:
        raise HubError("name_invalid", f"不是模型文件（扩展名不在白名单）：{name}", 400)
    parts = [p for p in sanitize_rel_dir(category).split("/") if p]
    dest = root.joinpath(*parts) / name if parts else root / name
    try:
        fsutil.rel_inside(root, dest)
    except fsutil.FsError as exc:
        raise HubError(exc.code, f"落盘路径越出模型根：{dest}", 403) from exc
    return dest


def part_paths(dest: Path) -> tuple:
    part = dest.parent / (dest.name + PART_SUFFIX)
    return part, dest.parent / (dest.name + META_SUFFIX)


def read_resume_meta(meta_path: Path) -> dict:
    data = fsutil.read_json(meta_path, "resume meta")
    return data if isinstance(data, dict) else {}


def write_resume_meta(meta_path: Path, state: dict) -> None:
    fsutil.write_json_atomic(meta_path, {
        "source": str(state.get("source") or ""),
        "repo": str(state.get("repo") or ""),
        "path": str(state.get("path") or ""),
        "total": int(state.get("total") or 0),
        "etag": str(state.get("etag") or ""),
        "done": int(state.get("done") or 0),
    })


def clear_part(part: Path, meta: Path) -> None:
    for path in (part, meta):
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# 仓库放行（allowlist = 缺口清单，真源在引擎侧）
# ---------------------------------------------------------------------------

def catalog_index(catalog: dict | None = None) -> dict:
    """清单索引：`(仓库, 路径)` → 条目 id；`(来源, 仓库)` → 整仓浏览；仓库集合按来源分桶。"""
    cat = catalog if catalog is not None else model_catalog.load_catalog()
    declared: dict = {}
    browse: set = set()
    repos: dict = {}
    items: dict = {}
    for item in cat.get("items") or []:
        items[str(item.get("id"))] = item
        for src in item.get("sources") or []:
            source = str(src.get("source") or "")
            repo = str(src.get("repo") or "").strip().lower()
            path = str(src.get("path") or "").strip()
            if not repo or source not in SOURCES:
                continue
            repos.setdefault(source, set()).add(repo)
            if path:
                # 同一份 repack 文件在两个源各解析一次（参考端同口径）：放行按仓库 + 路径认，不绑来源
                declared[(repo, path.lower())] = str(item.get("id"))
            else:
                browse.add((source, repo))
    return {"declared": declared, "browse": browse, "repos": repos, "items": items}


def item_source(item: dict, wanted: str, settings: dict) -> str:
    """这一条走哪个源：用户点名的优先，其次设置里的默认源，再落清单里的第一条。"""
    available = [str(s.get("source")) for s in item.get("sources") or [] if s.get("source") in SOURCES]
    for cand in (wanted, settings.get("source")):
        if cand in available:
            return cand
    return available[0] if available else ""


def source_entry(item: dict, source: str) -> dict:
    for src in item.get("sources") or []:
        if str(src.get("source")) == source:
            return src
    return {}


def resolve_request(payload: dict, settings: dict, catalog: dict | None = None) -> dict:
    """把「点哪一条取件」翻成可执行的四元组；清单外的仓库 / 文件名 / 路径一律显式拒。

    `path` 只吃清单声明过的那一条；整仓浏览条目（清单里 `path` 为空）允许用户挑仓库里的
    文件，但要过实时文件树那一关（`ensure_path_allowed`）—— 放行判据不在请求体里。
    """
    index = catalog_index(catalog)
    item_id = str(payload.get("item_id") or "").strip()
    item = index["items"].get(item_id)
    if item is None:
        raise HubError("item_not_found", f"缺口清单里没有这一条：{item_id}", 404)
    source = item_source(item, str(payload.get("source") or "").strip(), settings)
    if source not in SOURCES:
        raise HubError("source_unknown", f"这一条没有可用的取件源：{item_id}", 400)
    wanted_source = str(payload.get("source") or "").strip()
    if wanted_source and wanted_source != source:
        options = "、".join(sorted(str(s.get("source")) for s in item.get("sources") or []))
        # 用户点了某一枚源就吃某一枚：静默换源在 HF 解析不到的机器上是「按了 ModelScope 却在拉 HF」
        raise HubError("source_unknown", f"这一条没有源 {wanted_source}（可用：{options}）", 400)
    entry = source_entry(item, source)
    repo = validate_repo(entry.get("repo"))
    declared_path = str(entry.get("path") or "").strip()
    picked = str(payload.get("path") or "").strip()
    if picked:
        path = validate_repo_path(picked)
        if declared_path and path.lower() != declared_path.lower():
            raise HubError("path_not_declared",
                           f"这一条清单认的是 {declared_path}，挑中的是 {path}", 400)
    else:
        if not declared_path:
            raise HubError("path_missing",
                           f"清单只认到仓库（{repo}）：先进仓库挑一个文件再取件", 400)
        path = validate_repo_path(declared_path)
    wanted = str(payload.get("filename") or "").strip() or path.replace("\\", "/").split("/")[-1]
    name = sanitize_filename(wanted)
    allowed = [n.lower() for n in (list(item.get("files") or []) + list(item.get("alt_files") or []))]
    if allowed and name.lower() not in allowed:
        # 落名必须是引擎认得的那个：名字写歪了，文件就躺在盘上而引擎看不见
        raise HubError("name_not_in_catalog",
                       f"落名 {name} 不在这一条的期望文件里（{'、'.join(item.get('files') or [])}）", 400)
    # 校验位（引擎清单同口径透传）：sha256/size_bytes 只在文件与清单声明路径吻合时才带 ——
    # 整仓浏览挑的是别的文件，清单摘要安不到它头上（宁可不校验，不可校验错）。
    verified = bool(declared_path) and path.lower() == declared_path.lower()
    return {
        "item_id": item_id,
        "source": source,
        "repo": repo,
        "path": path,
        "filename": name,
        "category": str(item.get("category") or "").strip(),
        "size_gb": float(item.get("size_gb") or 0),
        "sha256": str(entry.get("sha256") or "") if verified else "",
        "size_bytes": int(entry.get("size_bytes") or 0) if verified else 0,
        "browse_only": not declared_path,
    }


async def ensure_path_allowed(plan: dict, settings: dict, catalog: dict | None = None) -> None:
    """放行判据：仓库必须在清单里；路径要么清单声明过，要么在实时文件树里对得上。

    仓库名大小写按清单归一后的形态比（`model_catalog._norm` 会小写），拼 URL 仍用原样
    —— 仓库 id 是大小写敏感的，比对不能大小写敏感。
    """
    index = catalog_index(catalog)
    repo, source, path = plan["repo"], plan["source"], plan["path"]
    if repo.lower() not in index["repos"].get(source, set()):
        raise HubError("repo_not_allowed", f"仓库不在缺口清单里，不代为下载：{repo}", 403)
    if (repo.lower(), path.lower()) in index["declared"]:
        return
    files = await repo_files(source, repo, settings)
    if not any(str(f["path"]).lower() == path.lower() for f in files):
        raise HubError("path_not_in_repo", f"仓库树里没有这个文件：{repo}/{path}", 404)


# ---------------------------------------------------------------------------
# 实时文件树（整仓浏览条目挑文件用）
# ---------------------------------------------------------------------------

_file_cache: dict = {}


def normalize_hf_files(body) -> list:
    out = []
    for entry in (body or {}).get("siblings") or []:
        path = str((entry or {}).get("rfilename") or "").replace("\\", "/")
        if not path:
            continue
        size = int(((entry.get("lfs") or {}).get("size")) or entry.get("size") or 0)
        out.append({"path": path, "size": size})
    return out


def normalize_ms_files(entries, prefix: str = "") -> list:
    out = []
    for entry in entries or []:
        name = str((entry or {}).get("Name") or "").strip()
        if not name:
            continue
        path = f"{prefix}/{name}" if prefix else name
        if str((entry or {}).get("Type") or "").lower() == "blob":
            out.append({"path": path, "size": int((entry or {}).get("Size") or 0)})
    return out


async def _get_json(session, url: str, headers: dict, params=None, timeout: int = 30,
                    payload: dict | None = None, source: str = "") -> dict:
    try:
        async with session.request("POST" if payload is not None else "GET", url,
                                   params=params, json=payload, headers=headers,
                                   timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            if resp.status == 404:
                raise HubError("not_found", f"仓库在该源不存在{unreachable_hint(source)}", 404)
            if resp.status == 401:
                raise HubError("need_token", "该源需要有效 Token（受限仓库或未登录）", 401)
            if resp.status != 200:
                raise HubError("source_http", f"源返回 HTTP {resp.status}", 502)
            return await resp.json(content_type=None)
    except aiohttp.ClientError as exc:
        raise HubError("source_unreachable",
                       f"网络请求失败：{exc}{unreachable_hint(source)}", 502) from exc
    except (json.JSONDecodeError, TypeError, AttributeError) as exc:
        raise HubError("source_body", f"源返回的不是预期 JSON：{type(exc).__name__}", 502) from exc


async def repo_files(source: str, repo: str, settings: dict, refresh: bool = False) -> list:
    """仓库内的全部模型文件（ModelScope 逐层下探，上限 60 次请求）。"""
    key = (source, repo)
    cached = _file_cache.get(key)
    if cached and not refresh and time.time() - cached[0] < FILE_CACHE_TTL:
        return cached[1]
    collected: list = []
    async with new_session() as session:
        if source == "modelscope":
            headers = source_headers(source, settings)
            dirs, requests = [""], 0
            while dirs and requests < 60:
                root = dirs.pop(0)
                body = await _get_json(session, ms_files_url(repo, root), headers,
                                       timeout=30, source=source)
                requests += 1
                entries = ((body or {}).get("Data") or {}).get("Files") or []
                collected.extend(normalize_ms_files(entries, root))
                for entry in entries:
                    name = str((entry or {}).get("Name") or "").strip()
                    if str((entry or {}).get("Type") or "").lower() == "tree" and name:
                        dirs.append(f"{root}/{name}" if root else name)
        else:
            body = await _get_json(session, hf_api_model_url(settings["hf_endpoint"], repo),
                                   source_headers(source, settings), {"blobs": "true"},
                                   timeout=30, source=source)
            collected = normalize_hf_files(body)
    files = [f for f in collected if is_model_file(f["path"])]
    _file_cache[key] = (time.time(), files)
    return files


def enrich_repo_files(files: list, catalog: dict | None = None) -> list:
    """给文件树贴上下手信息：建议落点目录 + 清单里对应的条目 id（UI 标「清单要的就是这一发」）。"""
    declared = catalog_index(catalog)["declared"]
    out = []
    for entry in files:
        path = str(entry.get("path") or "")
        out.append({
            "path": path,
            "size": int(entry.get("size") or 0),
            "size_gb": round(int(entry.get("size") or 0) / 1024 ** 3, 3),
            "filename": path.replace("\\", "/").split("/")[-1],
            "category": infer_category(path),
            "item_id": declared.get((str(entry.get("repo") or "").lower(), path.lower()), ""),
        })
    out.sort(key=lambda e: e["path"])
    return out[:MAX_REPO_FILES]


# ---------------------------------------------------------------------------
# 下载（单任务 + 队列 + HTTP Range 断点续传）
# ---------------------------------------------------------------------------

_active: dict = None
_queue: list = []
_worker = None
_history: list = []

_PUBLIC_KEYS = ("item_id", "source", "repo", "path", "filename", "category", "dest_rel",
                "total", "done", "speed", "state", "error", "code", "note", "started", "updated")


def pct_of(done: int, total: int) -> float:
    return round(min(100.0, done / total * 100.0), 2) if total and total > 0 else 0.0


def eta_of(done: int, total: int, speed: float) -> float:
    """剩余秒数：速度是 0.5s 窗口里的瞬时值，算不出给 None（UI 上落「估算中」）。"""
    if speed and speed > 0.01 and total and total > done:
        return round((total - done) / speed, 1)
    return None


def public_state(st: dict) -> dict:
    """快照：内部旗标（pause / cancel / dest 绝对路径）不出网关，前端只看到该看的。"""
    if not st:
        return None
    out = {key: st.get(key) for key in _PUBLIC_KEYS}
    out["pct"] = pct_of(int(st.get("done") or 0), int(st.get("total") or 0))
    out["eta_s"] = eta_of(int(st.get("done") or 0), int(st.get("total") or 0), float(st.get("speed") or 0))
    return out


def snapshot() -> dict:
    return {
        "active": public_state(_active),
        "queue": [public_state(st) for st in _queue],
        "history": list(_history)[-MAX_HISTORY:],
    }


def reset_hub_state() -> None:
    """测试与热重启用：停 worker、清空内存态（盘上的 `.part` 不动 —— 断点本来就是可续的）。"""
    global _active, _worker
    if _worker is not None and not _worker.done():
        _worker.cancel()
    _active = None
    _worker = None
    _queue.clear()
    _history.clear()


def _new_state(plan: dict, dest: Path, rel: str) -> dict:
    now = time.time()
    return {
        "item_id": plan["item_id"], "source": plan["source"], "repo": plan["repo"],
        "path": plan["path"], "filename": plan["filename"], "category": plan["category"],
        "dest": str(dest), "dest_rel": rel,
        "total": 0, "done": 0, "speed": 0.0, "etag": "",
        "sha256": str(plan.get("sha256") or ""), "size_bytes": int(plan.get("size_bytes") or 0),
        "state": "queued", "error": "", "code": "", "note": "",
        "started": now, "updated": now, "pause": False, "cancel": False,
    }


def _finish(st: dict, state: str, code: str = "", error: str = "", note: str = "") -> None:
    st["state"] = state
    st["code"] = code
    st["error"] = error
    if note:
        st["note"] = note
    st["speed"] = 0.0
    st["updated"] = time.time()
    if state == "done":
        # 补齐落位 = 模型根里多了一发权重：点名作废 Studio 侧的清单缓存（引擎侧的指纹自己会变）。
        # 不作废就是"补完 2.1 GB 打开模型库还是那一发"—— 要等 TTL 到期才看得见。
        # 惰性 import：取件件不许牵动引擎件与家族件（`test_no_comfy_import.py` 同口径的隔离纪律）。
        try:
            from neostudio import model_families
            model_families.invalidate_listing()
        except Exception as exc:   # noqa: BLE001  作废失败不许把下载收掉：清单最迟 TTL 到期就重扫
            logger.warning("补齐落位后作废模型库清单缓存没成（下一发最迟等 TTL）：%s: %s",
                           type(exc).__name__, exc)


def _record(st: dict) -> None:
    """落定的一条进历史：补齐面板要说「已补 3 项」，重进页面还在。"""
    if st["state"] != "done":
        return
    _history.append({"item_id": st["item_id"], "rel": st["dest_rel"],
                     "size": int(st["total"] or 0), "at": st["updated"]})
    if len(_history) > MAX_HISTORY:
        del _history[:-MAX_HISTORY]


def resume_reason(meta: dict, st: dict, part_size: int) -> str:
    """断点元数据判定：源 / 仓库 / 路径三者全对得上才续，对不上就是别人的断点。"""
    if not meta:
        return "stale_part" if part_size else "fresh"
    if (str(meta.get("source") or "") != st["source"]
            or str(meta.get("repo") or "") != st["repo"]
            or str(meta.get("path") or "") != st["path"]):
        return "mismatch"
    total = int(meta.get("total") or 0)
    if total and part_size >= total:
        return "complete"
    return "resume"


async def start_download(payload: dict, settings: dict, catalog: dict | None = None) -> dict:
    """排一条取件：先过放行与落点两关，再进队列（队列上限 MAX_QUEUE 条）。"""
    global _active, _worker
    plan = resolve_request(payload, settings, catalog)
    dest = target_for(plan["category"], plan["filename"])
    await ensure_path_allowed(plan, settings, catalog)
    rel = fsutil.rel_inside(paths.model_root(), dest)
    st = _new_state(plan, dest, rel)
    if dest.exists():
        # 本机已有：不发网络、不落断点 —— 缺口扫描按文件名认它，重扫就归零
        st["total"] = st["done"] = dest.stat().st_size
        _finish(st, "done", note="本机已有这一发，未联网")
        _active = st
        _record(st)
        return snapshot()
    if len(_queue) >= MAX_QUEUE:
        raise HubError("queue_full", f"取件队列已满（{MAX_QUEUE} 条），先取消几条", 409)
    _queue.append(st)
    if _worker is None or _worker.done():
        # 没有进行中任务时当场认领：进度面板按了这一发就该看见这一条，不该空一秒
        _active = st
        _worker = asyncio.create_task(_worker_loop(settings))
    return snapshot()


async def start_batch(payload: dict, settings: dict, catalog: dict | None = None) -> dict:
    """批量取件（向导「一键补缺」）：先整批解析 + 放行，再一起入队 —— 任一条被拒整批不动。

    与单条 `start_download` 共用队列上限 / worker / 断点口径；批量级磁盘对账按各条
    `size_bytes` 总和先行（清单没给字节数的条目不进对账，下载期逐条再对）。
    """
    global _active, _worker
    item_ids: list = []
    for raw in payload.get("item_ids") or []:
        text = str(raw).strip()
        if text and text not in item_ids:
            item_ids.append(text)
    if not item_ids:
        raise HubError("batch_empty", "批量取件要带 item_ids（缺口清单的条目 id）", 400)
    source = str(payload.get("source") or "").strip()
    plans = []
    for item_id in item_ids:
        plan = resolve_request({"item_id": item_id, "source": source}, settings, catalog)
        await ensure_path_allowed(plan, settings, catalog)
        plans.append(plan)
    known_bytes = sum(int(p.get("size_bytes") or 0) for p in plans)
    if known_bytes:
        _check_disk(paths.model_root(), known_bytes)
    if len(_queue) + len(plans) > MAX_QUEUE:
        raise HubError("queue_full",
                       f"取件队列放不下这一批（{len(plans)} 条，上限 {MAX_QUEUE}），先取消几条", 409)
    first = None
    for plan in plans:
        dest = target_for(plan["category"], plan["filename"])
        st = _new_state(plan, dest, fsutil.rel_inside(paths.model_root(), dest))
        if dest.exists():
            # 本机已有：与单条同口径 —— 不联网、不落断点，重扫就归零
            st["total"] = st["done"] = dest.stat().st_size
            _finish(st, "done", note="本机已有这一发，未联网")
            _record(st)
            continue
        _queue.append(st)
        if first is None:
            first = st
    if _queue and (_worker is None or _worker.done()):
        if _active is None and first is not None:
            _active = first
        _worker = asyncio.create_task(_worker_loop(settings))
    return snapshot()


async def _worker_loop(settings: dict) -> None:
    """单任务循环：队列里的一条接一条（大文件并发拉是带宽互抢）。"""
    global _active, _worker
    try:
        while _queue:
            st = _queue.pop(0)
            _active = st
            st["state"] = "running"
            st["started"] = time.time()
            st["updated"] = time.time()
            await _run(st, settings)
            _record(st)
    finally:
        _worker = None


async def pause_active() -> bool:
    if _active is not None and _active.get("state") == "running":
        _active["pause"] = True
        return True
    return False


def cancel_active(discard_queue: bool = False) -> bool:
    """取消：清掉这一条的断点（与「暂停留断点」是两件事）。`queue=true` 连队列一起清。"""
    hit = False
    if _active is not None and _active.get("state") in ("running", "verifying"):
        _active["cancel"] = True
        hit = True
    if discard_queue:
        _queue.clear()
        hit = True
    return hit


def _resume_note(reason: str) -> str:
    if reason == "mismatch":
        return "旧断点与本次文件不一致（换源或换文件），已清掉重下"
    if reason == "stale_part":
        return "旧断点缺元数据，已清掉重下"
    return ""


def _sha256_of(path: Path) -> str:
    """分块 sha256（引擎 `acquire.sha256_file` 同口径：大块读、纯 stdlib）。"""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(8 * 1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _check_disk(root: Path, needed: int) -> None:
    """磁盘对账（引擎 `acquire._check_disk` 同口径）：剩余不足 = `disk_full`（留 margin）。

    读不到剩余空间（盘符未挂载等）不拦路：让写本身说话（OSError 进错误态）。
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
        raise HubError("disk_full",
                       f"磁盘剩余空间不足：需要约 {needed / 2**30:.2f}GB（含余量），"
                       f"只剩 {free / 2**30:.2f}GB（{probe}）", 409)


def _quarantine_bad(st: dict, part: Path, meta: Path) -> Path:
    """坏件保留现场：`.part` 改名 `.bad`（引擎 `acquire.BAD_SUFFIX` 同口径），元数据清掉。"""
    dest = Path(st["dest"])
    bad = dest.with_name(dest.name + BAD_SUFFIX)
    try:
        os.replace(part, bad)
    except OSError:
        bad = part                      # 改名失败就留着 .part（断点口径），错误态照样报
    meta.unlink(missing_ok=True)
    return bad


async def _verify_part(st: dict, part: Path, meta: Path) -> bool:
    """落位前校验（引擎 `acquire.download_file` 同口径）：sha256 优先，没 hash 对账字节数。

    不吻合 = `_quarantine_bad` 隔离 + 显式 `checksum_mismatch` / `size_mismatch`，
    不静默删用户盘上的东西。哈希在线程池里跑（12GB 级件 10-30s，不占住事件循环），
    期间这一发在面板显示「校验中」。取消标记在哈希期间按下也认（校验完即收）。
    """
    expected = str(st.get("sha256") or "")
    size_bytes = int(st.get("size_bytes") or 0)
    st["state"] = "verifying"
    st["updated"] = time.time()
    if expected:
        digest = await asyncio.to_thread(_sha256_of, part)
        if digest.lower() != expected.lower():
            bad = _quarantine_bad(st, part, meta)
            _finish(st, "error", "checksum_mismatch",
                    f"sha256 校验失败：{Path(st['dest']).name}\n预期 {expected}\n"
                    f"实际 {digest}\n坏文件保留为 {bad.name}（供人工比对），删除后重试")
            return False
    elif size_bytes:
        actual = part.stat().st_size
        if actual != size_bytes:
            bad = _quarantine_bad(st, part, meta)
            _finish(st, "error", "size_mismatch",
                    f"字节数对账失败：{Path(st['dest']).name}\n预期 {size_bytes}\n"
                    f"实际 {actual}\n坏文件保留为 {bad.name}（供人工比对），删除后重试")
            return False
    if st["cancel"]:
        clear_part(part, meta)
        _finish(st, "cancelled", note="已取消（断点已清）")
        return False
    st["state"] = "running"
    st["updated"] = time.time()
    return True


async def _run(st: dict, settings: dict) -> None:
    """一条取件跑到底；服务端换文件 / 断点越界这类可自愈的事给一次重来的机会。"""
    dest = Path(st["dest"])
    part, meta = part_paths(dest)
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _finish(st, "error", "dest_dir_failed", f"建目标目录失败：{exc}")
        return
    if dest.exists():
        st["total"] = st["done"] = dest.stat().st_size
        _finish(st, "done", note="本机已有这一发，未联网")
        return
    for attempt in (1, 2):
        if await _attempt(st, settings, dest, part, meta, attempt) != "retry":
            return


async def _attempt(st: dict, settings: dict, dest: Path, part: Path, meta: Path, attempt: int) -> str:
    part_size = part.stat().st_size if part.exists() else 0
    meta_data = read_resume_meta(meta)
    reason = resume_reason(meta_data, st, part_size)
    if reason in ("mismatch", "stale_part"):
        clear_part(part, meta)
        st["note"] = _resume_note(reason)
        part_size, meta_data = 0, {}
    if reason == "complete":
        if not await _verify_part(st, part, meta):
            return "done"
        os.replace(part, dest)
        meta.unlink(missing_ok=True)
        st["total"] = st["done"] = part_size
        _finish(st, "done", note="断点已完整，直接落位")
        return "done"

    start = part_size if reason == "resume" else 0
    headers = source_headers(st["source"], settings)
    if start:
        headers["Range"] = f"bytes={start}-"
    url = resolve_url(st["source"], st["repo"], st["path"], settings)
    st["done"] = start
    st["speed"] = 0.0
    tick, tick_bytes = time.time(), 0
    last_meta = time.time()
    keep_part_note = "断点已保留，可续传"
    try:
        # 会话与请求两层 with 不并一条（noqa: SIM117）：`resp` 要在流完之前一直活着，
        # 并把 401/403/404/416 这些状态码逐条摆明 —— 并成一条就得把判码挪进循环里，读起来更绕。
        async with new_session() as session:  # noqa: SIM117
            async with session.get(url, headers=headers, timeout=download_timeout(settings)) as resp:
                if resp.status == 401:
                    raise HubError("need_token", "该源需要有效 Token（受限仓库）", 401)
                if resp.status == 403:
                    raise HubError("source_forbidden", "该源拒绝访问（需登录 / 协议限制）", 403)
                if resp.status == 404:
                    raise HubError("not_found", f"文件在该源不存在{unreachable_hint(st['source'])}", 404)
                if resp.status == 416:
                    if attempt == 1:
                        clear_part(part, meta)
                        st["note"] = "断点位置超出文件大小，已清掉重下"
                        return "retry"
                    raise HubError("range_beyond_file", "断点位置超出文件大小（清掉断点重来仍越界）", 416)
                if resp.status in (429, 500, 502, 503, 504):
                    raise HubError("source_busy", f"源繁忙（HTTP {resp.status}）：稍后点续传", resp.status)
                if resp.status not in (200, 206):
                    raise HubError("source_http", f"源返回 HTTP {resp.status}", 502)
                resumed = resp.status == 206
                content_range = resp.headers.get("Content-Range") or ""
                total = int(content_range.rsplit("/", 1)[-1]) if "/" in content_range else 0
                if not total:
                    total = int(resp.headers.get("Content-Length") or 0) + (start if resumed else 0)
                etag = (resp.headers.get("ETag") or "").strip('"')
                old_etag = str(meta_data.get("etag") or "")
                if resumed and old_etag and etag and old_etag != etag:
                    clear_part(part, meta)
                    st["note"] = "服务端文件变了（ETag 变了），已清断点重下"
                    if attempt == 1:
                        return "retry"
                st["total"] = total
                st["etag"] = etag
                if not resumed:
                    st["done"] = 0
                # 磁盘对账（引擎 `acquire` 同口径：写前按缺口对账，留 margin）
                if total and st["done"] < total:
                    _check_disk(dest.parent, total - st["done"])
                write_resume_meta(meta, st)

                # `.part` 是单条追加写（4MB 一块），走同步 open 不进线程池（noqa: ASYNC230）：
                # 取件是一条一条跑的，写盘本来就串在流上，换 aiofiles 只会多一层回调。
                with open(part, "ab" if resumed else "wb") as fh:  # noqa: ASYNC230
                    async for chunk in resp.content.iter_chunked(CHUNK_SIZE):
                        if st["pause"]:
                            fh.flush()
                            write_resume_meta(meta, st)
                            _finish(st, "paused", note="已暂停（断点保留，可续传）")
                            break
                        if st["cancel"]:
                            fh.flush()
                            break
                        fh.write(chunk)
                        st["done"] += len(chunk)
                        st["updated"] = time.time()
                        tick_bytes += len(chunk)
                        elapsed = st["updated"] - tick
                        if elapsed >= 0.5:
                            st["speed"] = tick_bytes / elapsed
                            tick, tick_bytes = st["updated"], 0
                        if st["updated"] - last_meta >= 2.0:
                            write_resume_meta(meta, st)
                            last_meta = st["updated"]
                if st["state"] != "running":
                    return "done"      # 暂停在流里落定：断点与元数据都留在盘上
                if st["cancel"]:
                    # 句柄关掉才删得掉：Windows 上开着句柄 unlink 必失败（静默留下占盘垃圾）
                    clear_part(part, meta)
                    _finish(st, "cancelled", note="已取消（断点已清）")
                    return "done"
                if total and st["done"] != total:
                    raise HubError("incomplete", f"下载不完整（{st['done']}/{total}）", 502)
                if not await _verify_part(st, part, meta):
                    return "done"
                os.replace(part, dest)
                meta.unlink(missing_ok=True)
                st["total"] = total or st["done"]
                _finish(st, "done")
                return "done"
    except HubError as exc:
        _finish(st, "error", exc.code, exc.message,
                note=keep_part_note if part.exists() else "")
        return "done"
    except (aiohttp.ClientError, asyncio.IncompleteReadError, OSError) as exc:
        _finish(st, "error", "source_interrupt",
                f"下载中断：{exc}{unreachable_hint(st['source'])}",
                note=keep_part_note if part.exists() else "")
        return "done"
    except asyncio.CancelledError:
        _finish(st, "paused", note="已暂停（断点保留，可续传）")
        raise


# ---------------------------------------------------------------------------
# 路由 /studio/models/hub/*
# ---------------------------------------------------------------------------

routes = web.RouteTableDef()


def _fail(exc: Exception) -> web.Response:
    if isinstance(exc, HubError):
        return web.json_response({"success": False, "code": exc.code, "error": exc.message},
                                 status=exc.status)
    if isinstance(exc, fsutil.FsError):
        return web.json_response({"success": False, "code": exc.code, "error": exc.message}, status=403)
    return web.json_response({"success": False, "code": "hub_internal", "error": str(exc)}, status=500)


async def _body(request: web.Request) -> dict:
    raw = await request.text()
    try:
        data = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as exc:
        raise HubError("hub_body_invalid", f"请求体不是 JSON：{exc}", 400) from exc
    return data if isinstance(data, dict) else {}


@routes.get("/studio/models/hub/state")
async def hub_state(request: web.Request) -> web.Response:
    """取件快照 + 设置：补齐面板每 ~1s 轮这一发（引擎没就绪照样答 —— 取件不吃引擎）。

    设置走 `public_settings`：Token 只回填过没有，面板每轮重画，明文进页面就是进 devtools。
    """
    return web.json_response({"success": True, "model_root": str(paths.model_root()),
                              "settings": public_settings(load_settings()), "sources": list(SOURCES),
                              **snapshot()})


@routes.post("/studio/models/hub/settings")
async def hub_settings(request: web.Request) -> web.Response:
    try:
        body = await _body(request)
        saved = save_settings(body)
    except Exception as exc:  # noqa: BLE001 - 路由层兜底：异常一律过 _fail 翻成 code，不让它掀翻服务
        return _fail(exc)
    return web.json_response({"success": True, "settings": public_settings(saved)})


@routes.post("/studio/models/hub/start")
async def hub_start(request: web.Request) -> web.Response:
    try:
        body = await _body(request)
        state = await start_download(body, load_settings())
    except Exception as exc:  # noqa: BLE001 - 路由层兜底：异常过 _fail 翻成 code 上屏
        return _fail(exc)
    return web.json_response({"success": True, **state}, status=202)


@routes.post("/studio/models/hub/start_batch")
async def hub_start_batch(request: web.Request) -> web.Response:
    """批量取件（向导一键补缺）：整批解析 + 放行 + 磁盘对账都在入队前，任一条被拒整批不动。"""
    try:
        body = await _body(request)
        state = await start_batch(body, load_settings())
    except Exception as exc:  # noqa: BLE001 - 路由层兜底：异常过 _fail 翻成 code 上屏
        return _fail(exc)
    return web.json_response({"success": True, **state}, status=202)


@routes.post("/studio/models/hub/pause")
async def hub_pause(request: web.Request) -> web.Response:
    hit = await pause_active()
    return web.json_response({"success": True, "paused": hit, **snapshot()})


@routes.post("/studio/models/hub/cancel")
async def hub_cancel(request: web.Request) -> web.Response:
    try:
        body = await _body(request)
    except Exception as exc:  # noqa: BLE001 - 路由层兜底：异常过 _fail 翻成 code 上屏
        return _fail(exc)
    hit = cancel_active(bool(body.get("queue")))
    return web.json_response({"success": True, "cancelled": hit, **snapshot()})


@routes.post("/studio/models/hub/files")
async def hub_files(request: web.Request) -> web.Response:
    """整仓浏览条目的文件清单（只列缺口清单里的仓库）：挑一个文件，再点取件。"""
    try:
        body = await _body(request)
        settings = load_settings()
        source = str(body.get("source") or settings["source"])
        if source not in SOURCES:
            raise HubError("source_unknown", f"未知取件源：{source}", 400)
        repo = validate_repo(body.get("repo"))
        if repo.lower() not in catalog_index()["repos"].get(source, set()):
            raise HubError("repo_not_allowed", f"仓库不在缺口清单里，不代为列取：{repo}", 403)
        files = await repo_files(source, repo, settings, bool(body.get("refresh")))
    except Exception as exc:  # noqa: BLE001 - 路由层兜底：源侧异常过 _fail 翻成 code 上屏
        return _fail(exc)
    return web.json_response({"success": True, "source": source, "repo": repo,
                              "files": enrich_repo_files([dict(f, repo=repo) for f in files])})
