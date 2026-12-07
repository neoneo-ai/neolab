"""LLM 链（M11，源 `studio/llm.py` 移植）：远程 OpenAI 兼容接口 + 增强 / 反推 / 流式生成。

三条口径：
1. **只走远程。** 本机模型（GGUF / transformers）在源端是第二条腿，本仓库不迁 —— 引擎仓库里
   没有推理依赖，装一条本机腿就是给 `pyproject.toml` 加一份重依赖（迁移计划第 4 节：软依赖
   不进核心依赖表）。
2. **密钥只进不出。** 读侧一律交回掩码（`sk-…abcd` 那一形），写侧「空串 = 保留原值」——
   设置页把整份表单交回来时不会顺手把密钥抹成空。密钥只写本机
   `configs/llm_config.json`，不进响应、不进 git（`.gitignore` 挡住那份文件）。
3. **没密钥就是没这一发。** `caps.features.llm = False` 时前端不出按钮，后端这一发显式 409
   `llm_key_missing` —— 不给用户一个只会报错的按钮（源端 `AGENTS.md` 产品不变量）。

配置落 `data/configs/llm_config.json`（`paths.configs_dir()`）：随数据目录一起迁移。密钥躺在
安装目录里、换第二个盘就丢，是源端踩过的坑。

流式那一条是 SSE，帧格式与源端逐字一致（前端 `engine.ts` 的 `llmStream` 照这一份解析）：
`data: {"text": "…", "kind": "thinking|content"}` → `data: {"meta": {…}}` → `data: [DONE]`，
出错给 `data: [ERROR] 码 · 人话` —— SSE 的失败不是 HTTP 状态能表达的，错误码只能写在流里。
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

import aiohttp
from aiohttp import web

from neostudio import cloud, files, fsutil, media, paths, preview, skills

logger = logging.getLogger(__name__)

routes = web.RouteTableDef()

CONFIG_NAME = "llm_config.json"
DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"

TIMEOUT_DEFAULT = 120
TIMEOUT_MAX = 600
TEMPERATURE_MAX = 2.0
MAX_TOKENS_DEFAULT = 2048
MAX_TOKENS_MAX = 8192
PROMPT_CHARS_MAX = 8000
SYSTEM_CHARS_MAX = 12000
REPLY_CHARS_MAX = 4000
MODELS_LIMIT = 200

# 图片反推：长边压到 768 再交视觉模型 —— 原图 4K 交上去就是按像素计费的账单，视觉档也读不出更多。
IMAGE_LONG_EDGE = 768
VIDEO_FRAMES_DEFAULT = 8
VIDEO_FRAMES_MAX = 12
VIDEO_FRAME_INTERVAL = 6      # 每 6 秒取一帧（不探时长：源端「只用 ffmpeg，不碰 ffprobe」同口径）
VIDEO_FRAME_EDGE = 512

REASONING_EFFORTS = ("", "low", "medium", "high")

# 取模型列表这一发的超时：不吃配置里的 timeout —— 那一枚是给推理请求定的（冷加载一个大模型要几分钟，
# 参考端对 Ollama 用 5 分钟口径）。设置页挂在那里等五分钟不是「在取列表」，是「界面卡死」。
MODELS_TIMEOUT = 12

# 本机 / 局域网端点：LM Studio 与 Ollama 本来就不鉴权，取列表挡密钥等于把本地用户挡在门外
# （他们永远看不到可选模型，而这三条链最常用的一发就是本机模型）。
LOCAL_HOST_NAMES = {"localhost", "0.0.0.0", "::1", "host.docker.internal"}
PRIVATE_IPV4_RE = re.compile(r"^(?:10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.|169\.254\.|127\.)")

# 出厂供应商档：base_url 与模型名照各家公开文档写死，自定义档留空由用户填。
# 每档带参考端那四枚元数据（源端 studio/llm.py 的 provider 定义），前端照它铺表单：
#   show_api_key   —— 密钥格显不显（本机服务本来就不鉴权，摆一格空的是误导）
#   requires_api_key —— 云厂商留 key 必 401，保存时给一句醒目提示
#   model_mode     —— dropdown：模型名只能从端点列表选；hybrid：列表拉不通就回退手填
# 没有「视觉模型名」这一格（参考端同样没有）：现在的模型多是文本与视觉一体，反推直接吃
# 「模型名」。视觉能力由端点自己声明（见 `parse_service_models` 的 `vision`），只上报不校验。
PROVIDERS = [
    {"id": "deepseek", "label": "DeepSeek", "base_url": "https://api.deepseek.com/v1",
     "model": "deepseek-chat",
     "note": "没有视觉能力：图片与视频反推这一发出不了，增强与流式生成照常用",
     "show_api_key": True, "requires_api_key": True, "model_mode": "hybrid"},
    {"id": "openai", "label": "OpenAI", "base_url": "https://api.openai.com/v1",
     "model": "gpt-4o-mini", "note": "",
     "show_api_key": True, "requires_api_key": True, "model_mode": "hybrid"},
    {"id": "openrouter", "label": "OpenRouter", "base_url": "https://openrouter.ai/api/v1",
     "model": "deepseek/deepseek-chat", "note": "",
     "show_api_key": True, "requires_api_key": True, "model_mode": "hybrid"},
    {"id": "moonshot", "label": "Moonshot（Kimi）", "base_url": "https://api.moonshot.cn/v1",
     "model": "moonshot-v1-8k", "note": "",
     "show_api_key": True, "requires_api_key": True, "model_mode": "hybrid"},
    {"id": "siliconflow", "label": "SiliconFlow（硅基流动）", "base_url": "https://api.siliconflow.cn/v1",
     "model": "deepseek-ai/DeepSeek-V3", "note": "",
     "show_api_key": True, "requires_api_key": True, "model_mode": "hybrid"},
    # 本机两档单列（不塞进「自定义」的注里）：选一下就预填好端口，模型名由取列表那一发自动填上。
    # LM Studio 与 Ollama 本来就不鉴权 —— 这两档收起密钥格、闸门也不逼 key（`is_local_endpoint` 认 host）。
    {"id": "lmstudio", "label": "LM Studio（本机）", "base_url": "http://127.0.0.1:1234/v1",
     "model": "",
     "note": "本机 LM Studio：不用密钥，选这档就去取模型列表（服务没起会报「接口连不上」）",
     "show_api_key": False, "requires_api_key": False, "model_mode": "dropdown"},
    {"id": "ollama", "label": "Ollama（本机）", "base_url": "http://127.0.0.1:11434/v1",
     "model": "",
     "note": "本机 Ollama：不用密钥，模型名会自动取（没加载的模型首次请求由 Ollama 自己加载）",
     "show_api_key": False, "requires_api_key": False, "model_mode": "dropdown"},
    {"id": "custom", "label": "自定义（OpenAI 兼容）", "base_url": "", "model": "",
     "note": "任何 OpenAI 兼容端点都走这一档：vLLM / SGLang / 自建网关 / 局域网里别人的 LM Studio",
     "show_api_key": True, "requires_api_key": False, "model_mode": "hybrid"},
]
PROVIDER_IDS = [str(row["id"]) for row in PROVIDERS]

DEFAULTS = {
    "provider": "deepseek",
    "base_url": DEFAULT_BASE_URL,
    "api_key": "",
    "model": DEFAULT_MODEL,
    "temperature": 0.7,
    "max_tokens": MAX_TOKENS_DEFAULT,
    "thinking": False,
    "reasoning_effort": "",
    "timeout": TIMEOUT_DEFAULT,
    "proxy": "",
    "title": "",
}


class LlmError(Exception):
    """LLM 这一发的显式失败：`code` 原样上屏，`status` 由路由照抄。"""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def _fail(text: str, status: int = 400, code: str = "llm_bad_request") -> web.Response:
    return web.json_response({"success": False, "code": code, "error": text}, status=status)


def config_path() -> Path:
    return paths.configs_dir() / CONFIG_NAME


def mask_key(key: str) -> str:
    """密钥的显示形：只留头三位与尾四位。短密钥全掩掉 —— 四位都不给，不给猜的机会。"""
    item = str(key or "")
    if len(item) <= 8:
        return "•" * len(item)
    return f"{item[:3]}…{item[-4:]}"


def _clean_config(raw: dict) -> dict:
    """一份配置：白名单键逐条归一，越界夹进区间，认不出的键整份忽略（读侧不炸）。"""
    cfg = dict(DEFAULTS)
    for key, value in (raw or {}).items():
        if key in cfg:
            cfg[key] = value
    cfg["provider"] = str(cfg["provider"]) if cfg["provider"] in PROVIDER_IDS else DEFAULTS["provider"]
    cfg["base_url"] = str(cfg["base_url"] or "").strip().rstrip("/")
    cfg["api_key"] = str(cfg["api_key"] or "").strip()
    cfg["model"] = fsutil.text(cfg["model"], 120)
    cfg["proxy"] = str(cfg["proxy"] or "").strip()
    cfg["title"] = fsutil.text(cfg["title"], 60)
    cfg["temperature"] = fsutil.clamp(fsutil.num(cfg["temperature"], DEFAULTS["temperature"]), 0.0, TEMPERATURE_MAX)
    cfg["max_tokens"] = int(fsutil.clamp(int(fsutil.num(cfg["max_tokens"], MAX_TOKENS_DEFAULT)), 64, MAX_TOKENS_MAX))
    cfg["timeout"] = int(fsutil.clamp(int(fsutil.num(cfg["timeout"], TIMEOUT_DEFAULT)), 10, TIMEOUT_MAX))
    cfg["thinking"] = bool(cfg["thinking"])
    cfg["reasoning_effort"] = str(cfg["reasoning_effort"] or "")
    if cfg["reasoning_effort"] not in REASONING_EFFORTS:
        cfg["reasoning_effort"] = ""
    return cfg


def load_config() -> dict:
    """当前配置：文件缺失或被外部编辑器写坏时落出厂默认，不阻断页面。"""
    return _clean_config(fsutil.read_json(config_path(), "llm config") or {})


def public_config(cfg: dict | None = None) -> dict:
    """交回前端的配置：密钥换成掩码，另给一枚 `api_key_set` 让表单知道该不该留空。"""
    row = dict(cfg or load_config())
    key = row.pop("api_key", "")
    row["api_key_masked"] = mask_key(key)
    row["api_key_set"] = bool(key)
    row["providers"] = PROVIDERS
    row["limits"] = {"temperature_max": TEMPERATURE_MAX, "max_tokens_max": MAX_TOKENS_MAX,
                     "timeout_max": TIMEOUT_MAX, "prompt_chars": PROMPT_CHARS_MAX}
    return row


def save_config(patch: dict) -> dict:
    """写侧：白名单键逐条校验，空密钥 = 保留原值（表单整份交回时不会把密钥抹空）。"""
    if not isinstance(patch, dict):
        raise LlmError("llm_config_body_invalid", "配置请求体必须是对象")
    unknown = sorted(k for k in patch if k not in DEFAULTS)
    if unknown:
        # 与引擎「未知字段显式拒绝」同口径，不静默吞掉（settings.py 同一做法）。
        raise LlmError("llm_config_field_unknown", f"不支持的配置项：{', '.join(unknown)}")
    cfg = load_config()
    for key, value in patch.items():
        if value is None:
            continue
        if key == "api_key":
            text = str(value).strip()
            if text:
                cfg["api_key"] = text
            continue
        if key == "provider":
            if str(value) not in PROVIDER_IDS:
                raise LlmError("llm_config_provider_unknown",
                               f"供应商不认识：{value}（要 {' / '.join(PROVIDER_IDS)}）")
            cfg["provider"] = str(value)
        elif key == "base_url":
            text = str(value or "").strip().rstrip("/")
            if text and not text.startswith(("http://", "https://")):
                raise LlmError("llm_config_base_url_invalid",
                               f"接口地址要 http:// 或 https:// 打头：{text or '(空)'}")
            cfg["base_url"] = text
        elif key == "model":
            cfg[key] = fsutil.text(value, 120)
        elif key == "temperature":
            cfg["temperature"] = fsutil.clamp(fsutil.num(value, cfg["temperature"]), 0.0, TEMPERATURE_MAX)
        elif key == "max_tokens":
            cfg["max_tokens"] = int(fsutil.clamp(int(fsutil.num(value, cfg["max_tokens"])), 64, MAX_TOKENS_MAX))
        elif key == "timeout":
            cfg["timeout"] = int(fsutil.clamp(int(fsutil.num(value, cfg["timeout"])), 10, TIMEOUT_MAX))
        elif key == "thinking":
            cfg["thinking"] = bool(value)
        elif key == "reasoning_effort":
            text = str(value or "")
            if text not in REASONING_EFFORTS:
                raise LlmError("llm_config_reasoning_invalid",
                               f"推理强度只认 {' / '.join(REASONING_EFFORTS[1:])}（空 = 不传）")
            cfg["reasoning_effort"] = text
        elif key == "proxy":
            text = str(value or "").strip()
            if text and not text.startswith(("http://", "https://", "socks5://")):
                raise LlmError("llm_config_proxy_invalid",
                               f"代理要 http:// / https:// / socks5:// 打头：{text}")
            cfg["proxy"] = text
        elif key == "title":
            cfg["title"] = fsutil.text(value, 60)
        else:
            raise LlmError("llm_config_field_unhandled", f"配置项未实现校验：{key}")
    fsutil.write_json_atomic(config_path(), _clean_config(cfg))
    return load_config()


def has_key() -> bool:
    """当前配置里存没存密钥（`caps` 的老判据，纯读密钥位）。"""
    return bool(load_config()["api_key"])


def provider_spec(provider_id: str) -> dict:
    """供应商档的元数据（参考端 studio/llm.py 的 provider 定义）：认不出来的档按「要密钥」保守处理。"""
    for row in PROVIDERS:
        if str(row.get("id")) == str(provider_id or ""):
            return row
    return {}


def requires_api_key(cfg: dict) -> bool:
    """这一档要不要密钥：云厂商要；本机 / 局域网端点不要。

    参考端口径（源端 llm.py「自建/本地服务不要求 key」）：LM Studio 与 Ollama 本来就不鉴权，
    拿密钥挡闸门等于把本地用户永远挡在模型列表外面。
    """
    if not bool(provider_spec(cfg.get("provider")).get("requires_api_key", True)):
        return False
    return not is_local_endpoint(str(cfg.get("base_url") or ""))


def is_ready(cfg: dict | None = None) -> bool:
    """能力闸门（`caps.features.llm`）：这一档发得出去的最低条件 —— 不发网络请求。"""
    row = cfg if isinstance(cfg, dict) else load_config()
    if not str(row.get("base_url") or "").strip():
        return False
    if not requires_api_key(row):
        return True
    return bool(str(row.get("api_key") or "").strip())

# ---------- 远程调用：一条 chat/completions 口，非流式与流式共用同一份请求体 ----------

def _endpoint(cfg: dict, path: str) -> str:
    """接口地址 + 路径：用户把整条 `…/chat/completions` 贴进地址栏是常态，这里不再叠一遍。"""
    base = str(cfg.get("base_url") or "").strip().rstrip("/")
    if not base:
        raise LlmError("llm_base_url_missing",
                       "接口地址是空的：设置 → 模型（LLM）里填 OpenAI 兼容端点地址")
    if path.endswith("chat/completions") and base.endswith("chat/completions"):
        return base
    return f"{base}/{path}"


def _headers(cfg: dict) -> dict:
    return {"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"}


def _require_key(cfg: dict) -> None:
    """密钥闸门：只对「要密钥」的档生效（本机 / 局域网端点与自建档不收 key，参考端同口径）。"""
    if requires_api_key(cfg) and not str(cfg.get("api_key") or "").strip():
        raise LlmError("llm_key_missing",
                       "未配置 LLM 密钥：设置 → 模型（LLM）里填接口地址与密钥", 409)


def _payload(cfg: dict, messages: list, model: str, temperature, max_tokens,
             stream: bool, json_mode: bool) -> dict:
    """请求体：`thinking` 只在流式时开（源端口径 —— 非流式带上这一键 DeepSeek 直接拒）。"""
    body: dict = {"model": model, "messages": messages, "stream": stream}
    body["temperature"] = (cfg["temperature"] if temperature is None
                           else fsutil.clamp(fsutil.num(temperature, cfg["temperature"]), 0.0, TEMPERATURE_MAX))
    body["max_tokens"] = (cfg["max_tokens"] if max_tokens is None
                          else int(fsutil.clamp(int(fsutil.num(max_tokens, cfg["max_tokens"])), 64, MAX_TOKENS_MAX)))
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if cfg["reasoning_effort"]:
        body["reasoning_effort"] = cfg["reasoning_effort"]
    if stream and cfg["thinking"]:
        # DeepSeek 的公开口径：思考档只在流式下生效，非流式带上这一键就是 400。
        body["thinking"] = {"type": "enabled"}
    return body


def _session(cfg: dict) -> aiohttp.ClientSession:
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=cfg["timeout"]))


def _proxy(cfg: dict):
    return str(cfg.get("proxy") or "") or None


def _brief(raw: str) -> str:
    """响应体里那一句人话：压成一行、截到 400 字 —— 网关给的 HTML 错误页不摊到界面上。"""
    line = " ".join(str(raw or "").split())
    return line[:400] + ("…" if len(line) > 400 else "")


# 端点拒绝图片输入时的字样（各家写法不一）：只用来把英文原文翻成一句人话，不做能力判定。
IMAGE_REJECT_RE = re.compile(r"image|vision|multimodal|modalit|does not support|unsupported", re.IGNORECASE)


def _has_image_part(messages: list) -> bool:
    """这一发带了图吗：反推的进料是 `image_url` 分段 —— 端点回 4xx 时才知道该往哪一句人话上靠。"""
    for msg in messages if isinstance(messages, list) else []:
        content = (msg or {}).get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    return True
    return False


def _http_error(status: int, raw: str, has_images: bool = False) -> LlmError:
    """端点回了 4xx/5xx：状态码与响应体尾巴原样上屏。

    这一发带了图、端点又提到「不吃图」这类字样时补一句人话（换一发支持视觉的模型）——
    只补一句：不改错误码、不改状态码、更不拦请求，视觉能力没有统一标准，端点自己说出来的才算数。
    """
    text = f"接口返回 {status}：{_brief(raw)}"
    if has_images and IMAGE_REJECT_RE.search(str(raw or "")):
        text += "（这一发模型可能不吃图片输入：换一发支持视觉的模型）"
    return LlmError("llm_http_error", text, 502 if status >= 500 else 400)


def _text_of(data: dict) -> str:
    choices = data.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else {}
    msg = (first or {}).get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):     # 部分网关把 content 发成分段数组
        content = "".join(str((part or {}).get("text") if isinstance(part, dict) else part) for part in content)
    return str(content or "")


def _usage_of(data: dict) -> dict:
    usage = data.get("usage")
    return dict(usage) if isinstance(usage, dict) else {}


async def _request(cfg: dict, path: str, payload: dict | None = None, method: str = "POST",
                   has_images: bool = False) -> dict:
    """一发非流式请求：状态码与响应体尾巴原样进错误消息，不粉饰成「调用失败」。"""
    url = _endpoint(cfg, path)
    try:
        async with _session(cfg) as session:
            call = session.post if method == "POST" else session.get
            async with call(url, json=payload, headers=_headers(cfg), proxy=_proxy(cfg)) as resp:
                raw = await resp.text()
                if resp.status >= 400:
                    raise _http_error(resp.status, raw, has_images)
        return json.loads(raw)
    except LlmError:
        raise
    except aiohttp.ClientError as exc:
        raise LlmError("llm_unreachable", f"接口连不上：{type(exc).__name__}: {exc}", 502) from exc
    except TimeoutError as exc:
        raise LlmError("llm_timeout", f"接口超时（{cfg['timeout']}s）：{url}", 504) from exc
    except json.JSONDecodeError as exc:
        raise LlmError("llm_bad_json", f"接口返回的不是 JSON：{exc}") from exc





async def chat(cfg: dict, messages: list, model: str = "", temperature=None,
               max_tokens=None, json_mode: bool = False) -> dict:
    """一发非流式对话：交回 {text, model, usage}。"""
    _require_key(cfg)
    use = model or cfg["model"]
    if not use:
        raise LlmError("llm_model_missing", "模型名是空的：设置 → 模型（LLM）里填模型名")
    data = await _request(cfg, "chat/completions",
                          _payload(cfg, messages, use, temperature, max_tokens, False, json_mode),
                          has_images=_has_image_part(messages))
    return {"text": _text_of(data), "model": str(data.get("model") or use), "usage": _usage_of(data)}


def is_local_endpoint(base_url: str) -> bool:
    """端点是否指向本机 / 局域网服务（按 host 判，与 provider 名无关）。"""
    host = (urlparse(str(base_url or "")).hostname or "").strip().lower()
    if not host:
        return False
    if host in LOCAL_HOST_NAMES or host.endswith(".local"):
        return True
    return bool(PRIVATE_IPV4_RE.match(host))


def _service_root(base_url: str) -> str:
    """剥掉 /models、/v1、/api 尾巴得到服务根：把整条 `http://host:1234/v1/models` 贴进地址栏是常态。"""
    root = str(base_url or "").strip().rstrip("/")
    while True:
        for suffix in ("/models", "/v1", "/api"):
            if root.endswith(suffix):
                root = root[: -len(suffix)]
                break
        else:
            return root


def list_endpoints(base_url: str) -> list:
    """取模型列表要打的端点，按顺序试、首个有结果者胜（参考端 `local_list_endpoints` 同口径）：
    LM Studio 的 `/api/v1/models` 列出全部已下载模型（含 loaded_instances），Ollama 的 `/api/tags`
    列出已 pull 的模型；只看 OpenAI 兼容的 `/v1/models` 时，未加载的模型在部分服务上会缺失，
    前端就看不到可选模型。远程端点不探别人家的管理口，只打 OpenAI 兼容那一条。"""
    if not is_local_endpoint(base_url):
        return [("openai", _endpoint({"base_url": base_url}, "models"))]
    root = _service_root(base_url)
    return [
        ("lmstudio", f"{root}/api/v1/models"),
        ("ollama", f"{root}/api/tags"),
        ("openai", _endpoint({"base_url": base_url}, "models")),
    ]


def _declared_vision(row: dict) -> bool | None:
    """列表项里声明了的视觉能力：认两种常见写法，没声明交 `None`（未知，不是「不支持」）。

    `capabilities.vision`（LM Studio 与部分网关）/ `supported_input_modalities`（OpenAI 那一路）。
    没有统一标准，所以只透传、不猜模型名、不做校验 —— 猜错一次，用户就少了一发能用的模型。
    """
    caps = row.get("capabilities")
    if isinstance(caps, dict) and isinstance(caps.get("vision"), bool):
        return bool(caps["vision"])
    modalities = row.get("supported_input_modalities")
    if isinstance(modalities, list):
        return any(str(item).lower() == "image" for item in modalities)
    return None


def parse_service_models(kind: str, payload: dict, running: dict | None = None) -> list:
    """各服务的模型列表响应归一化成 `[{id, name, size?, vision?, loaded?}]`；端点没声明的键不带。

    `id` 是进请求体的那一发，`name` 给人看，`vision` 是端点自己声明的视觉能力（只上报不校验：
    没有统一标准，OpenAI 兼容端点不声明也照样可能吃图），`loaded` 让「已加载好的」排在前面
    （冷加载要等几分钟，先挑已加载的少等一轮）。"""
    out: list = []

    def entry(model_id: str, name: str = "", size: int = 0,
              vision: bool | None = None, loaded: bool | None = None) -> dict:
        item: dict = {"id": fsutil.text(model_id, 120), "name": fsutil.text(name or model_id, 120)}
        if size:
            item["size"] = int(size)
        if vision is not None:
            item["vision"] = bool(vision)
        if loaded is not None:
            item["loaded"] = bool(loaded)
        return item

    payload = payload if isinstance(payload, dict) else {}

    def rows(key: str) -> list:
        # 网关把 "data"/"models" 发成字符串或对象是常态：照字面迭代就出一堆单字模型名
        got = payload.get(key)
        return got if isinstance(got, list) else []

    seen: set = set()

    def push(row: dict) -> None:
        # 同名模型在部分网关的列表里出现两次：下拉里重复一项就是噪声
        if row["id"] and row["id"] not in seen:
            seen.add(row["id"])
            out.append(row)

    if kind == "ollama":
        loaded = set()
        running_rows = running.get("models") if isinstance(running, dict) else None
        for row in running_rows if isinstance(running_rows, list) else []:
            name = (row.get("name") or row.get("model") or "") if isinstance(row, dict) else str(row)
            if name:
                loaded.add(str(name))
        for row in rows("models"):
            name = (row.get("name") or row.get("model") or "") if isinstance(row, dict) else str(row)
            if not name:
                continue
            # 跑着的模型在 /api/ps 里；没加载的照样可选 —— 首次请求由 Ollama 自己加载
            push(entry(str(name), str(name), loaded=str(name) in loaded))
        return out

    if kind == "lmstudio":
        for row in rows("models"):
            if not isinstance(row, dict) or row.get("type") == "embedding":
                continue
            model_id = row.get("key") or row.get("id") or ""
            if not model_id:
                continue
            push(entry(str(model_id), str(row.get("display_name") or ""),
                       int(row.get("size_bytes") or 0), vision=_declared_vision(row),
                       loaded=bool(row.get("loaded_instances"))))
        return out

    # OpenAI 兼容 /v1/models：列表项就是服务端能服务的模型；带 loaded 字段的服务（Unsloth Studio）照实标注。
    # 视觉能力照实透传声明（`_declared_vision`）：不声明就是「未知」，不猜名字、不当闸门。
    for row in rows("data"):
        if not isinstance(row, dict):
            if row:
                push(entry(str(row)))
            continue
        model_id = row.get("id") or row.get("name") or ""
        if not model_id:
            continue
        loaded = row.get("loaded")
        push(entry(str(model_id), str(row.get("display_name") or ""),
                   vision=_declared_vision(row),
                   loaded=loaded if isinstance(loaded, bool) else None))
    return out


async def _get_json(url: str, cfg: dict, timeout: int = MODELS_TIMEOUT) -> dict:
    """一发 GET（取列表专用）：状态码与响应体尾巴原样进错误消息，不粉饰成「调用失败」。"""
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
            async with session.get(url, headers=_headers(cfg), proxy=_proxy(cfg)) as resp:
                raw = await resp.text()
                if resp.status >= 400:
                    raise LlmError("llm_http_error", f"接口返回 {resp.status}：{_brief(raw)}",
                                   502 if resp.status >= 500 else 400)
        return json.loads(raw)
    except LlmError:
        raise
    except aiohttp.ClientError as exc:
        raise LlmError("llm_unreachable", f"接口连不上：{type(exc).__name__}: {exc}", 502) from exc
    except TimeoutError as exc:
        raise LlmError("llm_timeout", f"接口超时（{timeout}s）：{url}", 504) from exc
    except json.JSONDecodeError as exc:
        raise LlmError("llm_bad_json", f"接口返回的不是 JSON：{exc}") from exc


async def list_models(cfg: dict, base_url: str = "") -> dict:
    """取模型清单：设置页「自动获取模型名」那一发（M15）。交回 `{models, source, endpoint}`。

    三条口径：
    1. **地址随请求走。** 表单里刚改过地址就能直接取，不必先保存 —— 「先保存再取列表」是让人
       试三次才知道通不通。
    2. **本机端点不吃密钥。** LM Studio / Ollama 不鉴权，按远程闸门挡密钥，本地用户永远看不到列表。
    3. **候选按顺序试、首个有结果者胜**（见 `list_endpoints`）；三条全空才报错，并把每一条为什么空
       逐条报出来 —— 「取不到」三个字给不出下一步。
    """
    base = str(base_url or cfg.get("base_url") or "").strip().rstrip("/")
    if not base:
        raise LlmError("llm_base_url_missing",
                       "接口地址是空的：设置 → 模型（LLM）里填接口地址")
    probe = dict(cfg)
    probe["base_url"] = base
    probe["timeout"] = MODELS_TIMEOUT
    if requires_api_key(probe):
        _require_key(probe)
    root = _service_root(base)
    failures: list = []
    for kind, url in list_endpoints(base):
        try:
            payload = await _get_json(url, probe)
        except LlmError as exc:
            failures.append(f"{kind} · {exc.message}")
            continue
        running = None
        if kind == "ollama":
            # 「已加载」是加分项不是必需项：/api/ps 打不通照样把列表交回去
            try:
                running = await _get_json(f"{root}/api/ps", probe)
            except LlmError:
                running = None
        rows = parse_service_models(kind, payload, running)
        if rows:
            return {"models": rows[:MODELS_LIMIT], "source": kind, "endpoint": url}
        failures.append(f"{kind} · 接口回了空列表")
    raise LlmError("llm_models_unreachable",
                   "取不到模型列表：" + " ｜ ".join(failures[:3]), 502)


async def stream_chat(cfg: dict, messages: list, model: str = "", temperature=None, max_tokens=None):
    """流式对话：逐段交回 `{kind, text}`，最后一条 `{kind: "meta", …}`。

    推理模型的 `reasoning_content` 走 `kind="thinking"`（源端口径）—— 前端把思考单独铺一行，
    不混进正文：正文才是能拿去出图的那一段。
    """
    _require_key(cfg)
    use = model or cfg["model"]
    if not use:
        raise LlmError("llm_model_missing", "模型名是空的：设置 → 模型（LLM）里填模型名")
    url = _endpoint(cfg, "chat/completions")
    payload = _payload(cfg, messages, use, temperature, max_tokens, True, False)
    usage: dict = {}
    used = use
    buf = ""
    try:
        async with _session(cfg) as session:
            async with session.post(url, json=payload, headers=_headers(cfg),
                                    proxy=_proxy(cfg)) as resp:
                if resp.status >= 400:
                    raw = await resp.text()
                    raise _http_error(resp.status, raw, _has_image_part(messages))
                async for chunk in resp.content.iter_any():
                    buf += chunk.decode("utf-8", "ignore")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        body = line[5:].strip()
                        if body == "[DONE]":
                            buf = ""
                            break
                        try:
                            data = json.loads(body)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(data.get("usage"), dict):
                            usage = dict(data["usage"])
                        if data.get("model"):
                            used = str(data["model"])
                        choices = data.get("choices")
                        delta = (choices[0].get("delta") if isinstance(choices, list) and choices else {}) or {}
                        if delta.get("reasoning_content"):
                            yield {"kind": "thinking", "text": str(delta["reasoning_content"])}
                        if delta.get("content"):
                            yield {"kind": "content", "text": str(delta["content"])}
    except LlmError:
        raise
    except aiohttp.ClientError as exc:
        raise LlmError("llm_unreachable", f"接口连不上：{type(exc).__name__}: {exc}", 502) from exc
    except TimeoutError as exc:
        raise LlmError("llm_timeout", f"接口超时（{cfg['timeout']}s）：{url}", 504) from exc
    yield {"kind": "meta", "model": used, "usage": usage}


# ---------- 视觉输入：图片与视频帧都换成 data URL（远程接口不吃本机路径） ----------

def image_data_url(target: Path) -> str:
    """一张图 → data URL：长边压到 768 的 JPEG。

    Pillow 读不动就显式失败 —— 给视觉模型一张坏图，它回的那句「图片无法识别」是排障最贵的线索。
    """
    import io
    from PIL import Image, ImageOps

    try:
        with Image.open(target) as image:
            image = ImageOps.exif_transpose(image)
            image.thumbnail((IMAGE_LONG_EDGE, IMAGE_LONG_EDGE))
            if image.mode not in ("RGB", "L"):
                image = image.convert("RGB")
            raw = io.BytesIO()
            image.save(raw, "JPEG", quality=88)
    except Exception as exc:
        raise LlmError("llm_image_decode_failed", f"这张图读不动：{type(exc).__name__}: {exc}") from exc
    return "data:image/jpeg;base64," + base64.b64encode(raw.getvalue()).decode("ascii")


def _split_jpegs(raw: bytes) -> list:
    """image2pipe 吐出来的那一串字节按 JPEG 结束标记（FFD9）切成一帧一帧。"""
    out, start, at = [], 0, 0
    while at < len(raw):
        end = raw.find(b"\xff\xd9", at)
        if end < 0:
            break
        frame = raw[start:end + 2]
        if len(frame) > 200:
            out.append(frame)
        at = start = end + 2
    return out


def video_frame_bytes(target: Path, count: int = VIDEO_FRAMES_DEFAULT) -> list:
    """一段视频 → 若干帧 JPEG 字节：每 6 秒取一帧，从片头开始。

    不探时长（`preview.py` 的口径：本机可用的是 imageio-ffmpeg 那份二进制，它不打包 ffprobe）——
    短片就少取几帧，比猜一个时长准。
    """
    exe = preview.ffmpeg_exe()
    if not exe:
        raise LlmError("llm_ffmpeg_missing",
                       "本机没有 ffmpeg：视频反推做不了（图片反推不受影响）", 409)
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-i", str(target), "-an",
           "-vf", f"fps=1/{VIDEO_FRAME_INTERVAL},scale='min({VIDEO_FRAME_EDGE},iw)':-2",
           "-frames:v", str(int(count)), "-f", "image2pipe", "-vcodec", "mjpeg",
           "-q:v", "5", "pipe:1"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=preview.GEN_TIMEOUT,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise LlmError("llm_timeout", f"取帧超时（{preview.GEN_TIMEOUT}s）", 504)
    except OSError as exc:
        raise LlmError("llm_ffmpeg_failed", f"取帧失败：{exc}")
    if proc.returncode != 0:
        tail = " ".join((proc.stderr or b"").decode("utf-8", "ignore").split())
        raise LlmError("llm_ffmpeg_failed", f"取帧失败：{(tail[-240:] if tail else 'ffmpeg 未产出帧')}")
    return _split_jpegs(proc.stdout)


def resolve_media(id_raw: str = "", filename: str = "", subfolder: str = "") -> Path:
    """素材坐标 → 本机文件：`id` 优先，源端形状（filename + subfolder）兜底。

    云端只认本机缓存的那一份（`cloud.cached_file`）—— 反推这一发不联网，与词库封面同口径。
    """
    rel = "/".join(p for p in (str(subfolder or "").strip("/"), str(filename or "").strip("/")) if p)
    raw = str(id_raw or "").strip() or rel
    parsed = media.parse_id(raw)
    if parsed is None:
        raise LlmError("llm_media_id_invalid",
                       f"素材坐标认不出来：{raw or '(空)'}"
                       "（要 input/… | output/… | gallery/… | cloud/… | d-…/…）")
    root_id, inside = parsed
    if not inside:
        raise LlmError("llm_media_id_invalid", "这条坐标指的是目录，反推要指到具体素材")
    if root_id == "cloud":
        name, _, fname = inside.partition("/")
        cached = cloud.cached_file(name, fname)
        if cached is None:
            raise LlmError("llm_media_not_cached",
                           f"这一条本机没缓存：{raw}（联网进它的目录看一眼就会落盘）", 404)
        return cached
    try:
        return files.resolve_in(media.root_dir_strict(root_id), inside, "素材")
    except files.FileError as exc:
        raise LlmError(exc.code, exc.message,
                       {"file_not_found": 404, "path_forbidden": 403}.get(exc.code, 400)) from exc


# ---------- 提示词模板：出厂四条，技能正文叠在系统位上（skills.py 的 body） ----------

ENHANCE_SYSTEM = """你是 AI 绘画提示词工程师。把用户的想法写成一段能直接出图的提示词。
要求：
1. 只输出提示词正文，不要标题、编号、解释、前后缀。
2. 中文为主，关键风格词可以带英文。
3. 按「主体 → 外貌与服装 → 场景与背景 → 光线与氛围 → 构图与镜头 → 风格与画质」组织成一段。
4. 不写「一幅」「描绘」这类指令词，不写负面词。
5. 长度 60-220 字。"""

REVERSE_SYSTEM = """你是提示词反推专家。看图说出能复现这张图的提示词。
要求：
1. 只输出提示词正文，一段，不分点、不加标题。
2. 依次覆盖：主体与动作 → 外貌与服装 → 场景 → 光线 → 构图与视角 → 风格与媒介 → 画质词。
3. 只写看得见的，不猜画外信息。
4. 长度 60-220 字，中文为主。"""

VIDEO_REVERSE_SYSTEM = """你是视频提示词反推专家。按顺序看完这几帧，写一段能复现这段视频的提示词。
要求：只输出正文，一段，依次覆盖主体与动作、镜头运动、场景与光线、节奏与氛围；
只写看得见的，长度 60-220 字。"""

STORYBOARD_SYSTEM = """你是分镜脚本作者。把用户的想法写成一段一段的镜头脚本。
要求：
1. 每段 2-4 句，写清「画面里发生什么」与「镜头怎么走」。
2. 每两段之间空一行；段首不写编号、不写标题；结尾不写总结。
3. 只写镜头内容，不写拍摄说明。"""

TASK_SYSTEMS = {
    "enhance": ENHANCE_SYSTEM,
    "reverse": REVERSE_SYSTEM,
    "reverse_video": VIDEO_REVERSE_SYSTEM,
    "storyboard": STORYBOARD_SYSTEM,
    "chat": "",
}


def build_messages(prompt: str, system: str = "", images: list | None = None) -> list:
    """拼 messages：系统位（出厂模板 + 技能正文）+ 用户位（正文 + 视觉分段）。

    没有图时用户位是纯字符串 —— 兼容端点对字符串与数组的接受度不一，无图就不换形状。
    """
    messages: list = []
    head = str(system or "").strip()
    if head:
        messages.append({"role": "system", "content": head[:SYSTEM_CHARS_MAX]})
    text = str(prompt or "")
    if not images:
        messages.append({"role": "user", "content": text})
        return messages
    content: list = [{"type": "text", "text": text}]
    for url in images:
        content.append({"type": "image_url", "image_url": {"url": url}})
    messages.append({"role": "user", "content": content})
    return messages


def system_for(task: str, skill: str = "", extra: str = "") -> str:
    """系统位：任务模板 + 技能正文 + 调用方临时给的那一段（画布节点上的自定义要求）。"""
    parts = [TASK_SYSTEMS.get(task, ""), skills.system_prompt(skill) if skill else "", str(extra or "")]
    return "\n\n".join(p.strip() for p in parts if p and p.strip())


# ---------- SSE：帧格式与源端逐字一致（见模块开头） ----------

def sse_open() -> web.StreamResponse:
    return web.StreamResponse(status=200, headers={
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",     # 反代不缓冲：缓冲住就是「按了没反应」
        "Connection": "keep-alive",
    })


async def sse_send(resp: web.StreamResponse, payload) -> None:
    await resp.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))


async def sse_error(resp: web.StreamResponse, exc: LlmError) -> None:
    await resp.write(f"data: [ERROR] {exc.code} · {exc.message}\n\n".encode("utf-8"))


async def sse_done(resp: web.StreamResponse) -> None:
    await resp.write(b"data: [DONE]\n\n")


# ---------- 路由 ----------

async def _body(request) -> dict:
    try:
        data = await request.json()
    except Exception:
        raise LlmError("llm_body_invalid", "请求体不是 JSON")
    return data if isinstance(data, dict) else {}


def _prompt_of(body: dict) -> str:
    text = str(body.get("prompt") or body.get("text") or "")
    if not text.strip():
        raise LlmError("llm_prompt_missing", "prompt 不能为空")
    return text.strip()[:PROMPT_CHARS_MAX]


def _media_of(body: dict) -> Path:
    return resolve_media(str(body.get("id") or ""), str(body.get("filename") or ""),
                         str(body.get("subfolder") or ""))


@routes.get("/studio/llm/config")
async def llm_config_get(request):
    """配置读侧：密钥只以掩码出现（`api_key_masked`），前端永远拿不到明文。"""
    return web.json_response({"success": True, **public_config()})


@routes.post("/studio/llm/config")
async def llm_config_post(request):
    try:
        body = await _body(request)
        cfg = await asyncio.to_thread(save_config, body)
    except LlmError as exc:
        return _fail(exc.message, exc.status, exc.code)
    return web.json_response({"success": True, "config": public_config(cfg)})


@routes.post("/studio/llm/test")
async def llm_test(request):
    """测通一发：一发最短对话，把延迟与接口回的模型名交回界面（网关回的常与填的不一致）。"""
    try:
        body = await _body(request)
        cfg = load_config()
        _require_key(cfg)
        started = time.perf_counter()
        out = await chat(cfg, build_messages(str(body.get("prompt") or "ping"),
                                             "只回一句中文：收到。"),
                         model=str(body.get("model") or ""), max_tokens=64)
    except LlmError as exc:
        return _fail(exc.message, exc.status, exc.code)
    return web.json_response({
        "success": True, "model": out["model"], "reply": out["text"][:REPLY_CHARS_MAX],
        "usage": out["usage"], "latency_ms": int((time.perf_counter() - started) * 1000)})


@routes.post("/studio/llm/models")
async def llm_models(request):
    """取回模型列表：设置页「自动获取模型名」那一发（M15）—— 铺成模型名下拉，空着的那格自动填上。

    `base_url` 随请求走（表单里改过地址就能取，不必先保存）；`api_key` 只吃这一发，不落盘、不回显。
    本机端点（LM Studio / Ollama）不吃密钥 —— 它们本来就不鉴权。"""
    try:
        body = await _body(request)
        cfg = load_config()
        key = str(body.get("api_key") or "").strip()
        if key:
            cfg["api_key"] = key
        out = await list_models(cfg, str(body.get("base_url") or ""))
    except LlmError as exc:
        return _fail(exc.message, exc.status, exc.code)
    return web.json_response({"success": True, **out})


@routes.post("/studio/llm/enhance")
async def llm_enhance(request):
    """提示词增强：一发非流式，交回能直接进提示词框的那一段。"""
    try:
        body = await _body(request)
        cfg = load_config()
        out = await chat(cfg, build_messages(
            _prompt_of(body),
            system_for("enhance", str(body.get("skill") or ""), str(body.get("system") or ""))),
            model=str(body.get("model") or ""))
    except LlmError as exc:
        return _fail(exc.message, exc.status, exc.code)
    return web.json_response({"success": True, "text": out["text"][:REPLY_CHARS_MAX],
                              "model": out["model"], "usage": out["usage"]})


# ---------- 反推（图片 / 视频）：语言档、旁车落盘、前端抽好的帧 ----------
# 反推结果写进素材同目录的旁车，下次同一发直接吃缓存 —— 参考端口径（studio/llm.py 的
# `_reverse_cache_hit`）。图片落 `.txt`（图片没有别的旁车在抢这个名字）；视频落 `.rp.txt`：
# 视频同名 `.txt` 是「视频再来一发」读进去的生效参数旁车，反推结果落进去等于一发把用户
# 填好的生成参数覆盖掉。语言标记 `.rp-lang` 与旁车同落：标记对不上就重跑，不端旧结果。
REVERSE_LANGS = ("zh", "en")
REVERSE_SIDECAR_SUFFIX = ".rp-lang"
REVERSE_MAX_FRAMES = 12

# 语言指令：骨架（TASK_SYSTEMS）只管「反推要输出什么」，这一条管「用哪种语言输出」。
# 参考端为此备了两套完整系统提示词（中文版不被 skill.md 的英文质量词带跑）—— 目标端的
# 骨架与技能正文是用户可编辑的，把语言单拆成一句追加，换技能不改语言、换语言不改技能。
REVERSE_LANG_NOTES = {
    "reverse": {
        "zh": "输出用中文写这条提示词，附带中文质量词（杰作、最佳画质、高分辨率、细节丰富、8k）。",
        "en": "Write the prompt in English, with English quality tags (masterpiece, best quality, "
              "high resolution, highly detailed, 8k).",
    },
    "reverse_video": {
        "zh": "输出用中文写这条提示词，附带中文视频质量词（电影感、运镜流畅、细节丰富、高画质、稳定画面）。",
        "en": "Write the prompt in English, with English video quality tags (cinematic, smooth "
              "camera movement, highly detailed, high quality, stable footage).",
    },
}


def normalize_reverse_lang(raw) -> str:
    """反推语言档：认 zh / en，认不出落中文（参考端同一条兜底）。"""
    text = str(raw or "").strip().lower()
    return text if text in REVERSE_LANGS else REVERSE_LANGS[0]


def reverse_system(task: str, language: str, extra: str = "") -> str:
    """系统位 = 任务骨架 + 技能正文 + 语言指令。"""
    base = system_for(task, "", extra)
    note = REVERSE_LANG_NOTES[task][normalize_reverse_lang(language)]
    return f"{base}\n{note}".strip()


def reverse_sidecars(target: Path) -> tuple:
    """旁车两条路径：图片 `.txt` / 视频 `.rp.txt`，加语言标记 `.rp-lang`。"""
    suffix = ".rp.txt" if media.kind_of(target.suffix.lower()) == "video" else ".txt"
    return target.with_suffix(suffix), target.with_suffix(REVERSE_SIDECAR_SUFFIX)


def reverse_lang_marker(language: str, signature=None) -> str:
    """标记 = 语言（+ 视频那一发的帧数）：帧数换了就是换了一次采样，旧结果不再对得上。"""
    return language if signature is None else f"{language}|{int(signature)}"


def reverse_cache_hit(target: Path, language: str, signature=None) -> str:
    """旁车在、标记对得上就交回缓存文本；对不上交回空串（要重跑）。"""
    txt_path, lang_path = reverse_sidecars(target)
    if not txt_path.exists():
        return ""
    cached = txt_path.read_text(encoding="utf-8", errors="replace").strip()
    if not cached:
        return ""
    if not lang_path.exists():
        return ""
    marker = lang_path.read_text(encoding="utf-8", errors="replace").strip()
    return cached if marker == reverse_lang_marker(language, signature) else ""


def reverse_save(target: Path, text: str, language: str, signature=None) -> str:
    """旁车与标记一起落，交回旁车文件名（页面上写「已写进 xxx.txt」）。"""
    txt_path, lang_path = reverse_sidecars(target)
    txt_path.write_text(text, encoding="utf-8")
    lang_path.write_text(reverse_lang_marker(language, signature), encoding="utf-8")
    return txt_path.name


def reverse_frame_stamp(sec) -> str:
    """秒 → mm:ss.mmm：与前端抽帧轨道同一套标签，模型看到的时刻就是用户看到的时刻。"""
    ms = int(round(float(sec) * 1000))
    return f"{ms // 60000:02d}:{(ms // 1000) % 60:02d}.{ms % 1000:03d}"


def decode_reverse_frames(raw) -> list:
    """前端抽好的帧 `[{t, data}]` → [(秒, JPEG 字节)]。`data` 收裸 base64，也收 data URI 前缀。

    帧一律重压到长边 768 的 JPEG：浏览器 canvas 出的是 PNG，12 帧原样喂过去是 4MB 的请求体。
    解不动的帧跳过（一条坏 data URI 不该把整发反推打死）。
    """
    import io

    from PIL import Image

    rows: list = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        data = str(item.get("data") or "")
        if not data:
            continue
        payload = data.split(",", 1)[1] if data.startswith("data:") else data
        try:
            blob = base64.b64decode(payload)
            with Image.open(io.BytesIO(blob)) as image:
                image.thumbnail((IMAGE_LONG_EDGE, IMAGE_LONG_EDGE))
                if image.mode not in ("RGB", "L"):
                    image = image.convert("RGB")
                out = io.BytesIO()
                image.save(out, "JPEG", quality=88)
        except Exception:
            continue
        rows.append((float(fsutil.num(item.get("t"), 0.0)), out.getvalue()))
        if len(rows) >= REVERSE_MAX_FRAMES:
            break
    return rows


def reverse_video_user_text(times: list, language: str, duration: float = 0.0) -> str:
    """正文：逐帧时间戳写进去 —— 模型知道每一帧发生在片中的哪一段，才说得出运镜与节奏。"""
    stamps = [reverse_frame_stamp(t) for t in times]
    if normalize_reverse_lang(language) == "en":
        labels = ", ".join(f"frame {i + 1} at {stamps[i]}" for i in range(len(stamps)))
        text = (f"Here are {len(stamps)} frames from one video, in chronological order: {labels}. "
                "Reconstruct them into a single prompt that could generate this video.")
        if duration:
            text += f" The full video is {reverse_frame_stamp(duration)} long."
        return text
    labels = "、".join(f"帧{i + 1}@{stamps[i]}" for i in range(len(stamps)))
    text = (f"这是同一条视频按时间顺序抽出的 {len(stamps)} 帧：{labels}。"
            "把这些帧还原成一条能生成这条视频的提示词。")
    if duration:
        text += f" 整片时长 {reverse_frame_stamp(duration)}。"
    return text


REVERSE_TASKS = ("reverse", "reverse_video")


def _reverse_model_of(body: dict, cfg: dict, label: str) -> str:
    """反推吃哪一发模型：请求体点名优先，没点名落配置档的「模型名」。

    没有单独的「视觉模型名」这一发：现在的模型多是文本与视觉一体（参考端同样只有一发模型名）。
    模型吃不吃图由端点自己说了算 —— 这里只挡「模型名是空的」这一件确定该挡的事，
    不校验视觉能力（没有统一标准，OpenAI 兼容端点不声明也照样可能支持）。
    """
    model = str(body.get("model") or cfg["model"])
    if not model:
        raise LlmError("llm_model_missing",
                       f"{label}反推要模型名：设置 → 模型（LLM）里填模型名", 409)
    return model


async def _reverse_inputs(task: str, body: dict, language: str) -> tuple:
    """反推一发的进料：`(素材, 视觉分段, 正文, 帧数签名)` —— 流式与非流式两条共用。

    图片吃 `id` 指的那张图；视频优先吃前端抽好的帧（`frames: [{t, data}]`，时间戳进正文，
    没有时间标签的多张图在模型眼里互不相关，写不出运镜与先后），没给帧才退回本机 ffmpeg
    均分取帧。签名进 `.rp-lang` 标记：帧数换了就是换了一次采样，旧结果不再命中。

    参考端还有一条「原生引擎的视觉编码器只吃第一帧」的闸门：目标端只走 OpenAI 兼容 HTTP
    （PROVIDERS 里没有原生那一档），那条限制在这里没有对应的形态，不搬。
    """
    target = _media_of(body)
    kind = media.kind_of(target.suffix.lower())
    if task == "reverse":
        if kind != "image":
            raise LlmError("llm_media_type_unsupported",
                           f"图片反推只认图片：{target.suffix or '(无扩展名)'}（视频走视频反推）")
        images = [await asyncio.to_thread(image_data_url, target)]
        prompt = str(body.get("prompt") or "").strip()[:PROMPT_CHARS_MAX] or "反推这张图的提示词。"
        return target, images, prompt, None
    if kind != "video":
        raise LlmError("llm_media_type_unsupported",
                       f"视频反推只认视频：{target.suffix or '(无扩展名)'}")
    raw = body.get("frames")
    picked = decode_reverse_frames(raw) if isinstance(raw, list) else []
    if isinstance(raw, list) and not picked:
        raise LlmError("llm_reverse_frames_missing",
                       "没有收到能用的帧：先在页上抽帧（解不动的帧会被跳过）")
    if picked:
        window = body.get("range") if isinstance(body.get("range"), dict) else {}
        prompt = reverse_video_user_text([t for t, _ in picked], language,
                                         float(fsutil.num(window.get("duration"), 0.0)))
        blobs = [b for _, b in picked]
    else:
        count = int(fsutil.clamp(int(fsutil.num(raw, VIDEO_FRAMES_DEFAULT)),
                                 1, min(VIDEO_FRAMES_MAX, REVERSE_MAX_FRAMES)))
        blobs = await asyncio.to_thread(video_frame_bytes, target, count)
        if not blobs:
            raise LlmError("llm_ffmpeg_failed", "这段视频取不出帧（片长太短或编码不支持）")
        prompt = str(body.get("prompt") or "").strip()[:PROMPT_CHARS_MAX] or "反推这段视频的提示词。"
    images = ["data:image/jpeg;base64," + base64.b64encode(row).decode("ascii") for row in blobs]
    return target, images, prompt, len(images)



@routes.post("/studio/llm/reverse")
async def llm_reverse(request):
    """图片反推（非流式）：编辑页那颗「反推」吃这一条 —— 它要的是整段正文。

    逐 token 上屏走 `/studio/llm/stream`（`task: "reverse"`）。两条同一套进料、同一份旁车落点：
    结果写进图片同目录的 `.txt`，旁车已存在且语言档对得上时直接吃缓存，不再烧一次调用。
    """
    try:
        body = await _body(request)
        language = normalize_reverse_lang(body.get("language"))
        cfg = load_config()
        _require_key(cfg)
        vision = _reverse_model_of(body, cfg, "图片")
        target, images, prompt, signature = await _reverse_inputs("reverse", body, language)
        cached = await asyncio.to_thread(reverse_cache_hit, target, language, signature)
        if cached:
            return web.json_response({"success": True, "text": cached[:REPLY_CHARS_MAX],
                                      "model": "", "usage": {}, "image": target.name,
                                      "language": language, "cached": True,
                                      "txt_file": reverse_sidecars(target)[0].name})
        out = await chat(cfg, build_messages(prompt,
                                            reverse_system("reverse", language,
                                                          str(body.get("system") or "")), images),
                         model=vision)
        text = out["text"].strip()[:REPLY_CHARS_MAX]
        if not text:
            raise LlmError("llm_empty_reply", "模型没有给出提示词（空回复）")
        txt_file = await asyncio.to_thread(reverse_save, target, text, language, signature)
    except LlmError as exc:
        return _fail(exc.message, exc.status, exc.code)
    return web.json_response({"success": True, "text": text,
                              "model": out["model"], "usage": out["usage"],
                              "image": target.name, "language": language,
                              "cached": False, "txt_file": txt_file})


@routes.post("/studio/llm/reverse-video")
async def llm_reverse_video(request):
    """视频反推（非流式）：生视频页那颗「反推」吃这一条 —— 它要的是整段正文。

    进料见 `_reverse_inputs`（优先吃前端抽好的帧，没给帧才 ffmpeg 均分取帧），落点见 `reverse_save`：
    结果写进视频同名的 `.rp.txt` —— 同名 `.txt` 是「视频再来一发」读进去的生效参数旁车，
    反推结果落进去等于一发把用户填好的生成参数覆盖掉。缓存按「语言 + 帧数」失效。
    """
    try:
        body = await _body(request)
        language = normalize_reverse_lang(body.get("language"))
        cfg = load_config()
        _require_key(cfg)
        vision = _reverse_model_of(body, cfg, "视频")
        target, images, prompt, signature = await _reverse_inputs("reverse_video", body, language)
        frames = int(signature or 0)
        cached = await asyncio.to_thread(reverse_cache_hit, target, language, frames)
        if cached:
            return web.json_response({"success": True, "text": cached[:REPLY_CHARS_MAX],
                                      "model": "", "usage": {}, "video": target.name,
                                      "frames": frames, "language": language, "cached": True,
                                      "txt_file": reverse_sidecars(target)[0].name})
        out = await chat(cfg, build_messages(prompt,
                                            reverse_system("reverse_video", language,
                                                          str(body.get("system") or "")), images),
                         model=vision)
        text = out["text"].strip()[:REPLY_CHARS_MAX]
        if not text:
            raise LlmError("llm_empty_reply", "模型没有给出提示词（空回复）")
        txt_file = await asyncio.to_thread(reverse_save, target, text, language, frames)
    except LlmError as exc:
        return _fail(exc.message, exc.status, exc.code)
    return web.json_response({"success": True, "text": text,
                              "model": out["model"], "usage": out["usage"],
                              "video": target.name, "frames": frames,
                              "language": language, "cached": False, "txt_file": txt_file})


@routes.post("/studio/llm/stream")
async def llm_stream(request):
    """流式生成（SSE）：任务模板 + 技能正文进系统位，逐段交回思考与正文。

    请求体在开流之前解析完 —— 参数错了给的是 HTTP 400 与错误码，不是「一条空流」。
    反推两条任务（`reverse` / `reverse_video`）是这一条在逐 token 上屏：进料见 `_reverse_inputs`
    （图片认 `id`，视频认 `frames`），正文收完把提示词写进素材同目录的旁车，
    收尾那条 meta 报出旁车文件名。
    """
    try:
        body = await _body(request)
        task = str(body.get("task") or "chat")
        if task not in TASK_SYSTEMS:
            raise LlmError("llm_task_unknown",
                           f"任务不认识：{task}（要 {' / '.join(sorted(TASK_SYSTEMS))}）")
        language = normalize_reverse_lang(body.get("language"))
        cfg = load_config()
        _require_key(cfg)
        extra = str(body.get("system") or "")
        if task in REVERSE_TASKS:
            vision = _reverse_model_of(body, cfg, "图片" if task == "reverse" else "视频")
            target, images, prompt, signature = await _reverse_inputs(task, body, language)
            system = reverse_system(task, language, extra)
            model = str(body.get("model") or vision)
        else:
            target, signature, images = None, None, []
            prompt = _prompt_of(body)
            system = system_for(task, str(body.get("skill") or ""), extra)
            model = str(body.get("model") or "")
        messages = build_messages(prompt, system, images)
        temperature = body.get("temperature")
        max_tokens = body.get("max_tokens")
    except LlmError as exc:
        return _fail(exc.message, exc.status, exc.code)

    resp = sse_open()
    await resp.prepare(request)
    collected = ""
    try:
        async for row in stream_chat(cfg, messages, model=model,
                                     temperature=temperature, max_tokens=max_tokens):
            if row.get("kind") == "meta":
                await sse_send(resp, {"meta": {"model": row.get("model"), "usage": row.get("usage")}})
                continue
            kind = str(row.get("kind", "content"))
            text = str(row.get("text", ""))
            if kind != "thinking":
                collected += text
            await sse_send(resp, {"text": text, "kind": kind})
        if target is not None:
            # 反推两条收在旁车上。空正文不落盘 —— 落下去就是一张空 .txt，
            # 下次反推命中缓存，端给用户的是一段没有字的「提示词」。
            if not collected.strip():
                await sse_error(resp, LlmError("llm_empty_reply", "模型没有给出提示词（空回复）"))
            else:
                name = await asyncio.to_thread(reverse_save, target, collected.strip(),
                                               language, signature)
                await sse_send(resp, {"meta": {"txt_file": name, "language": language}})
    except LlmError as exc:
        await sse_error(resp, exc)
    except (ConnectionResetError, aiohttp.ClientOSError):
        return resp      # 前端收窗：这一发是客户端先断的，不再往流里写
    await sse_done(resp)
    return resp


