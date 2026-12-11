"""首页版式：卡片顺序与显隐、板块顺序、自建卡、标题区文案、网格列数。

只读写 `data/configs/home_layout.json`。版式存数据根而不是浏览器 localStorage：桌面窗口、
手机页与浏览器是三份互看不见的本机存储，偏好落在文件上才是「我排好的首页」，三端打开
同一份数据根就长一个样。

这里只守形状与规模：哪张卡真实存在、跳到哪一屏归前端注册表（`web/src/registry.ts`）。
后端认不出一张已删的卡，前端认不出来就落回默认页 —— 卡表只有前端那一份。

自建卡可以自带一枚**参数预设**（`target: "preset"` + `preset` 那一份）：点开就是
`#/<页>?preset=<卡 id>`，生成页把这一发钉回参数面板（家族 / DiT 档 / LoRA / 尺寸 / 采样）。
预设是**首页卡片的一份配置**，不是一枚应用：没有 apps/ 目录、没有清单、没有第二处真值，
前端点开时从版式里现读（`web/src/lib/home-preset.ts`）。

移植自源端 `studio/home_layout.py`。改动三处：根换成 `paths.configs_dir()`；读写走
`fsutil`（BOM 容错 + 原子写）；自建卡 `target` 白名单收窄成目标端接得住的几种 —— 源端的
`"edit"` 是「编辑页某发模式」深链，目标端编辑页在 M9 才落地，先不收这个值。
"""
from __future__ import annotations

import logging

from aiohttp import web

from neostudio import fsutil, paths

logger = logging.getLogger(__name__)

# 空版式 = 首页按前端注册表的默认卡片与默认文案渲染：文件缺失、文件坏掉、
# 前端读到一半认不出的键，全都落回这里，首页不空屏。
DEFAULT_LAYOUT = {
    "sections": [],          # 板块顺序；空 = 注册表默认顺序
    "hidden_sections": [],   # 收起来的板块
    "order": {},             # 板块 → 该板块卡片 id 顺序（整板块写入）
    "hidden": [],            # 隐藏的卡片 id
    "custom": [],            # 自建卡：{id,section,title,sub,icon,target,value,url}
    "cols": 0,               # 网格列数；0 = 跟随窗口档位
    "hero": {},              # 标题区：{title,accent,suffix,sub,cta,off,cta_off}
}

_HERO_KEYS = ("title", "accent", "suffix", "sub", "cta")
_MAX_SECTIONS = 20
_MAX_CARDS = 60
_MAX_CUSTOM = 20
_MAX_TITLE = 40
_MAX_SUB = 80   # 与前端 PRESET_SUB_MAX 同值：卡面要说得出一枚钉住的 DiT 模型名（60 字收不下）
_MAX_ICON = 24
_MAX_VALUE = 120
_MAX_URL = 500
_COLS = (0, 2, 3, 4, 5)   # 0 = 跟随窗口档位；手机上与窄窗口里网格自己收到单列

# 自建卡的跳转类型：前端 openHomeCard 按同一份清单落地，多给一种就是前端接不住的一条死路。
# 添加卡片弹窗能配的三种 = url / preset / edit（与前端 FORM_TARGETS 逐字一致）；
# "page" 留给「跳到某一页」的内置预设卡，"edit" 是编辑页的一发模式（值 = lib/edit-modes.ts 的
# 模式 id，深链 #/edit?mode=），"preset" 是自带参数预设的自建卡（值 = 落点的生成页）。
# "recipe" / "skill" 是源端那两类落点：目标端没有导演页、技能页没有选中链，弹窗不再产出，
# 但旧版式里存着的卡要能存回来——从这一张表里删掉就等于一次保存把用户排好的卡丢掉。
# "app" 是 M18 那一版（A 档应用清单）留下的旧落点：界面不再产出，旧版式里的卡照存照读，
# 前端点开落回首页并说一句「这一枚是旧版的应用卡」——静默丢卡与静默点了没反应都算坑。
CUSTOM_TARGETS = ("url", "recipe", "skill", "page", "app", "preset", "edit")

# ---------------- 参数预设的形状门（自建卡的 preset 那一份）----------------
# 落点页只认生成那两页：预设要落在一副吃得下它的参数面板上（前端的 composer.genParamChips），别处没有这一副。
GEN_PAGES = ("image", "video")
GEN_PROMPT_MAX = 2000      # 预填的提示词是一段话，不是一行（fsutil.text 会折行压平，这一段不吃它）
GEN_LORA_MAX = 8
GEN_MODELS_MAX = 8
GEN_LORA_STRENGTH = (0.0, 2.0)
GEN_ROLE_MAX = 32
GEN_PATH_MAX = 300
# 参数键白名单与前端 `GenParamSeed`（web/src/lib/gen-params.ts）逐字一致：多收一键就是往请求体里
# 塞一颗内核不认的键。范围照引擎契约（engine/docs/engine_api.md）给，超界的预设发出去必失败。
GEN_TEXT_KEYS = ("family", "sampler", "scheduler", "attn", "quant", "negative", "plato_key", "step_cache")
GEN_TEXT_MAX = {"negative": 800, "family": 64, "sampler": 32, "scheduler": 32, "attn": 16,
                "quant": 16, "plato_key": GEN_PATH_MAX, "step_cache": 8}
GEN_NUM_KEYS = {
    "width": (64, 2048, 0), "height": (64, 2048, 0),
    "steps": (1, 100, 0), "cfg": (0.0, 30.0, 2), "seed": (-1, 9000000000000000, 0),
    "shift": (0.0, 20.0, 3), "fps": (1, 64, 0), "frames": (5, 999, 0),
    "duration": (1, 60, 0), "upscale": (1, 4, 0), "keyframe_noise": (0.0, 2.0, 3),
    "step_cache_threshold": (0.0, 10.0, 3),
}
GEN_BOOL_KEYS = ("tae", "audio")
# DiT 档：逐字照前端 QUANT_LABEL（web/src/lib/gen-params.ts）。认不出的一律不收，不静默落成一档。
GEN_QUANTS = ("int8", "fp8", "nvfp4", "bf16")

routes = web.RouteTableDef()


def _layout_file():
    return paths.configs_dir() / "home_layout.json"


@routes.get("/studio/home/layout")
async def layout_route(request: web.Request) -> web.Response:
    return web.json_response(get_layout())


@routes.post("/studio/home/layout")
async def save_layout_route(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"success": False, "code": "layout_body_invalid",
                                  "error": "版式数据读不出来"}, status=400)
    if not isinstance(body, dict):
        return web.json_response({"success": False, "code": "layout_body_invalid",
                                  "error": "版式数据不是一个对象"}, status=400)
    return web.json_response({"success": True, "layout": save_layout(body)})


@routes.post("/studio/home/layout/reset")
async def reset_layout_route(request: web.Request) -> web.Response:
    return web.json_response({"success": True, "layout": reset_layout()})


def get_layout() -> dict:
    """读首页版式：文件缺失或读坏了都回空版式，首页照默认卡片渲染。"""
    stored = fsutil.read_json(_layout_file(), "home layout")
    if stored is None:
        return _blank()
    return normalize_layout(stored)


def save_layout(patch: dict) -> dict:
    """整份版式校验后原子落盘，返回存下来的那一份。"""
    layout = normalize_layout(patch)
    fsutil.write_json_atomic(_layout_file(), layout)
    return layout


def reset_layout() -> dict:
    """删掉版式文件：首页回到注册表的默认版式。"""
    try:
        _layout_file().unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("home layout reset failed: %s", exc)
    return _blank()


def normalize_layout(patch: dict) -> dict:
    """形状与规模守门：认不出的键丢掉，越界的值钳回边界内。"""
    patch = patch if isinstance(patch, dict) else {}
    layout = _blank()
    layout["sections"] = fsutil.ids(patch.get("sections"), _MAX_SECTIONS)
    layout["hidden_sections"] = fsutil.ids(patch.get("hidden_sections"), _MAX_SECTIONS)
    order = patch.get("order")
    if isinstance(order, dict):
        for key, value in list(order.items())[:_MAX_SECTIONS]:
            section = str(key or "")
            ids = fsutil.ids(value if isinstance(value, list) else [], _MAX_CARDS)
            if ids and fsutil.safe_id(section):
                layout["order"][section] = ids
    layout["hidden"] = fsutil.ids(patch.get("hidden"), _MAX_CARDS)
    layout["custom"] = _custom_cards(patch.get("custom"))
    layout["cols"] = _cols(patch.get("cols"))
    layout["hero"] = _hero(patch.get("hero") if isinstance(patch.get("hero"), dict) else {})
    return layout


def _blank() -> dict:
    return {key: ({} if isinstance(val, dict) else list(val) if isinstance(val, list) else val)
            for key, val in DEFAULT_LAYOUT.items()}


def _url(value) -> str:
    """外链只认 http / https：js: 与 data: 这类 scheme 不落进文件（前端开外链同一口径）。"""
    text = str(value if value is not None else "").strip()[:_MAX_URL]
    return text if text.lower().startswith(("http://", "https://")) else ""


def _multiline(value, limit: int) -> str:
    """预填提示词那一段：只剥首尾空白、截长度，**不折行压平**（与 fsutil.text 唯一的分别）。"""
    return str(value if value is not None else "").strip()[:limit]


def _gen_seed(raw) -> tuple:
    """参数预设那一份（形状 = 前端 GenParamSeed）→ (清洗后的 seed, 问题)。

    空预设不收：一张「只是开生成页」的卡不配占一格首页，出图页的出厂档就是它的样子。
    超范围的值显式报问题，不夹逼——预设是用户钉的那一发，静默改数等于按一个他没选过的参数出图。
    这里只认形状与范围，**不判本机跑不跑得起这一发**（哪一家庭在不在盘上是 caps.py 的事，
    由生成页在落地那一刻说人话）：卡是用户的配置，后端没有资格替他把卡收走。
    """
    src = raw if isinstance(raw, dict) else {}
    seed = {}
    for key in GEN_TEXT_KEYS:
        if key not in src:
            continue
        value = fsutil.text(src.get(key), GEN_TEXT_MAX.get(key, 64))
        if not value:
            continue
        if key == "quant" and value not in GEN_QUANTS:
            return None, f"DiT 档认不出：{value}（只认 {' / '.join(GEN_QUANTS)}）"
        seed[key] = value
    for key, bounds in GEN_NUM_KEYS.items():
        if key not in src:
            continue
        low, high, digits = bounds
        value = fsutil.num(src.get(key), low - 1)
        if value < low or value > high:
            return None, f"{key} 不在能用的范围（{low}~{high}）"
        seed[key] = int(value) if digits == 0 else round(value, digits)
    for key in GEN_BOOL_KEYS:
        if key in src:
            seed[key] = bool(src.get(key))

    raw_models = src.get("models")
    if isinstance(raw_models, dict):
        if len(raw_models) > GEN_MODELS_MAX:
            return None, f"角色权重最多 {GEN_MODELS_MAX} 格"
        models = {}
        for role, name in raw_models.items():
            role_key = fsutil.text(role, GEN_ROLE_MAX)
            file_name = fsutil.text(name, GEN_PATH_MAX)
            if role_key and file_name:
                models[role_key] = file_name
        if models:
            seed["models"] = models

    raw_loras = src.get("loras")
    if isinstance(raw_loras, list):
        if len(raw_loras) > GEN_LORA_MAX:
            return None, f"LoRA 最多 {GEN_LORA_MAX} 颗"
        loras = []
        for item in raw_loras:
            entry = item if isinstance(item, dict) else {}
            path = fsutil.text(entry.get("path"), GEN_PATH_MAX)
            if not path:
                continue
            strength = fsutil.clamp(fsutil.num(entry.get("strength"), 1),
                                    GEN_LORA_STRENGTH[0], GEN_LORA_STRENGTH[1])
            loras.append({"path": path, "strength": round(strength, 3)})
        if loras:
            seed["loras"] = loras
    elif raw_loras is not None:
        return None, "LoRA 要是一颗一颗的 {path, strength}"

    if not seed:
        return None, "参数预设是空的：至少给一颗家族、一枚权重或一颗 LoRA"
    return seed, ""


def _preset(raw) -> tuple:
    """自建卡的参数预设 → (收下的预设, 问题)。

    收不下就交回 (None, 问题)：**卡照留，预设照丢**——静默删掉用户排好的格子是最难查的一类坑，
    调用方把问题写进日志，卡照样上首页（点开就是那张生成页的出厂档）。
    """
    src = raw if isinstance(raw, dict) else {}
    page = str(src.get("page") or "").strip()
    if page not in GEN_PAGES:
        return None, f"落点页认不出：{page or '(空)'}（只认 {' / '.join(GEN_PAGES)}）"
    seed, note = _gen_seed(src.get("seed"))
    if seed is None:
        return None, note
    return {"page": page, "seed": seed,
            "prompt": _multiline(src.get("prompt"), GEN_PROMPT_MAX)}, ""


def _cols(value) -> int:
    try:
        cols = int(value)
    except (TypeError, ValueError):
        return 0
    return cols if cols in _COLS else 0


def _hero(patch: dict) -> dict:
    hero = {}
    for key in _HERO_KEYS:
        line = fsutil.text(patch.get(key), _MAX_SUB if key == "sub" else _MAX_TITLE)
        if line:
            hero[key] = line
    for key in ("off", "cta_off"):
        if key in patch:
            hero[key] = bool(patch[key])
    return hero


def _custom_cards(values) -> list:
    """自建卡三件齐全才留：id 形态合格、标题非空、跳转类型在清单内。

    section 与 value 只认形态：板块名与目标页是前端注册表里的名字，前端删了板块或改了页名，
    这一张卡落回默认板块与默认页 —— 不能让一份旧版式把首页拖成认不出来的一块。
    `target == "preset"` 的卡再过一道预设门（_preset）：预设收不下时卡照留，问题写进日志。
    `target == "edit"` 的卡照过同一道预设门：编辑模式卡上钉的是「开这一发用哪一家 DiT」，
    形状与预设卡同一份（page 认 image/video、seed 只认契约里的那些键），不养第二道门。
    """
    out = []
    for item in (values if isinstance(values, list) else []):
        if not isinstance(item, dict):
            continue
        card_id = fsutil.safe_id(item.get("id"))
        section = fsutil.safe_id(item.get("section"))
        title = fsutil.text(item.get("title"), _MAX_TITLE)
        target = str(item.get("target") or "")
        if not card_id or not title or target not in CUSTOM_TARGETS:
            continue
        if len(out) >= _MAX_CUSTOM:
            break
        card = {
            "id": card_id,
            "section": section,
            "title": title,
            "sub": fsutil.text(item.get("sub"), _MAX_SUB),
            "icon": fsutil.text(item.get("icon"), _MAX_ICON),
            "target": target,
            "value": fsutil.text(item.get("value"), _MAX_VALUE),
            "url": _url(item.get("url")),
        }
        if target in ("preset", "edit"):
            preset, note = _preset(item.get("preset"))
            if preset:
                card["preset"] = preset
            elif note:
                logger.warning("首页卡「%s」的参数预设没收下：%s", title, note)
        out.append(card)
    return out

