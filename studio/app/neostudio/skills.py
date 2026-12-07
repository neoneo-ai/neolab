"""技能（M11，源端 `studio/skills/` 那一份）：一段提示词正文 + 一套默认生成参数。

技能是什么：`skill.md` 的正文进 LLM 的系统位（`llm.py:system_for`），`config.json` 是这条技能
自带的默认参数（家族 / 尺寸 / 步数 / CFG / 张数 / 时长）。源端还有「技能卡 + 首页入口 + 技能
弹窗」三处消费点，本仓库 M11 只接 LLM 系统位与画布链这两处 —— 首页卡顺序表在 `home_layout.py`，
技能卡进首页要等 M12。

两池（与提示词库同一口径，`prompts.py` 的 presets/custom）：

| 池       | 落点                                        | 谁能写               |
| -------- | ----------------------------------------- | -------------------- |
| 预设池   | `<安装目录>/skills/presets/<id>/skill.md`  | 随包出厂，只读       |
| 自定义池 | `data/skills/custom/<id>/skill.md` + `config.json` | 用户（界面这一发） |

三条口径：
1. **预设只读。** 界面上不铺那颗只会 403 的钮，后端同一处也挡 —— 界面挡一半、后端不挡，
   就是「换个入口照样改得动预设技能」。
2. **id 就是落盘文件名。** 一律走 `fsutil.safe_id` 那道门，认不出给显式拒绝，不给 `..` 机会。
3. **正文长度封顶。** 技能正文整份进系统位，20000 字封顶 —— 一条技能把上下文吃满是源端踩过
   的坑（系统位与用户位挤在同一条 `max_tokens` 预算里）。

预设技能两条口径（M11 续：搬源端 15 条增强技能）：

- **元数据在 `skill.md` 的 frontmatter 里**，照源端 `studio/skill.py:130 split_frontmatter`：
  `cn_name / tags / inputs / description / max_tokens / result_key / category …`。目标端不引
  PyYAML（`pyproject.toml` 只有 aiohttp），自带一份只吃「标量 + 块列表 + 一层嵌套」这一子集的
  解析器；**正文永远按原始 Markdown 返回**，绝不按 YAML 解析 —— 正文里出现 `---` 与冒号是常态。
  `system_prompt` 交回的是**剥掉 frontmatter 的正文**：整篇喂进系统位就是把一坨 YAML 当提示词发出去。
- **预设池是随包资产，不落数据根**：`data/` 整目录进 `.gitignore`，预设技能落那里等于不随包走、
  换机器就没了。presets 读 `paths.packaged_skills_presets_dir()`（dev = 仓库根 `skills/presets/`），
  custom 读数据根 —— 与源端 `studio/skills/` 同一形态。
- **分类键名逐字照源端**（`studio/web/skill/skill-core.js: CATEGORY_LABELS`）：`image_enhance /
  video_enhance / vision / image_gen / custom / video_gen / task`，加源端 presets 里实际存在、
  源端 UI 却没给标签的 `audio_gen`。预设池没写 category 落 `image_enhance`（源端 `skill.py:959` 同口径）。
  本引擎零 ComfyUI、没有模板执行层，`image_gen / video_gen / audio_gen` 三类预设一条都没有，
  键名留在表里，日后真搬模板不改口径。
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import time
from pathlib import Path

from aiohttp import web

from neostudio import fsutil, paths

logger = logging.getLogger(__name__)

routes = web.RouteTableDef()

SKILL_FILE = "skill.md"
CONFIG_FILE = "config.json"
SOURCES = ("presets", "custom")
MAX_SKILLS = 200
TITLE_MAX = 60
DESC_MAX = 200
BODY_MAX = 20000
DEFAULT_KEYS = ("family", "width", "height", "steps", "cfg", "count", "duration", "fps", "seed")
NUM_LIMITS = {"width": (64, 4096), "height": (64, 4096), "steps": (1, 100), "cfg": (0.0, 20.0),
              "count": (1, 12), "duration": (1, 60), "fps": (1, 60), "seed": (-1, 2 ** 31 - 1)}

# 分类表：键名与顺序逐字照源端 `studio/web/skill/skill-core.js: CATEGORY_LABELS`（数据契约），
# 标签走前端 i18n。源端把 task 藏起来藏的是 ComfyUI 内部任务；目标端随包带的就是增强与翻译类，
# task 要露。audio_gen 是源端 presets 里真在用、源端 UI 却没给标签的那一类，这里补进表里。
CATEGORIES = (
    "image_enhance", "video_enhance", "vision", "image_gen", "custom",
    "video_gen", "task", "audio_gen",
)
# 本引擎零 ComfyUI、没有模板执行层：这三类跑不动，预设池一条都没有，不进技能下拉。
GEN_CATEGORIES = ("image_gen", "video_gen", "audio_gen")
# 预设池没写 category 的落点（源端 skill.py:959 同口径：presets 缺省 image_enhance）。
CATEGORY_FALLBACK = "image_enhance"
CATEGORY_MAX = 24
TAG_MAX, TAG_COUNT = 24, 12
INPUT_MAX, INPUT_COUNT = 16, 8
KEY_MAX = 32
MAX_TOKENS_META = 200000
# frontmatter 只扫前这么多行：解析器不是给整篇文档用的，正文再长也不该拖慢列表那一发。
META_SCAN_LINES = 400

# frontmatter 的三份形状：键名（允许连字符与大写 —— 预设里的 `Krea2_subject` 就是大写打头）、
# 块列表的一项（`- 增强`）、整数（`max_tokens: 16384`）。
_KEY_RE = re.compile(r"^([A-Za-z0-9_][A-Za-z0-9_-]*):(.*)$")
_LIST_ITEM_RE = re.compile(r"^-\s*(.*)$")
_INT_RE = re.compile(r"^-?\d+$")


class SkillError(Exception):
    """技能这一发的显式失败：状态与错误码由路由原样上屏，不粉饰成「操作失败」。"""

    def __init__(self, message: str, status: int = 400, code: str = "skills_bad_request"):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code


def _fail(text: str, status: int = 400, code: str = "skills_bad_request") -> web.Response:
    return web.json_response({"success": False, "code": code, "error": text}, status=status)


def skills_root() -> Path:
    """数据侧技能根：自定义池落这里（预设池是随包资产，见 pool_dir）。"""
    root = paths.skills_dir()
    root.mkdir(parents=True, exist_ok=True)
    return root


def pool_dir(source: str) -> Path:
    """两池的根：presets = 包内资产（只读），custom = 数据根（可写）。

    预设技能不落数据根 —— `data/` 整目录进 `.gitignore`，落那里等于不随包走、换机器就没了。
    """
    directory = (paths.packaged_skills_presets_dir() if source == "presets"
                 else paths.skills_dir() / (source if source in SOURCES else "custom"))
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def skill_dir(skill_id: str, source: str) -> Path:
    clean = fsutil.safe_id(skill_id)
    if not clean:
        raise SkillError(f"技能 id 形状不认识：{skill_id or '(空)'}", 400, "skills_id_invalid")
    return pool_dir(source) / clean


def _write_text_atomic(path: Path, text: str) -> None:
    """正文原子落盘：`.tmp` 写完再换（`fsutil.write_json_atomic` 同一口径，这份是 markdown）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _clean_defaults(raw) -> dict:
    """默认参数：白名单键逐条夹进区间，认不出的键整份忽略（读侧不炸）。"""
    out: dict = {}
    for key, value in (raw if isinstance(raw, dict) else {}).items():
        if key == "family":
            family = fsutil.text(value, 60)
            if family:
                out["family"] = family
            continue
        if key not in DEFAULT_KEYS:
            continue
        low, high = NUM_LIMITS[key]
        number = fsutil.num(value, 0)
        if key == "seed" and number == -1:
            out["seed"] = -1
            continue
        if number >= low:
            out[key] = round(fsutil.clamp(number, low, high), 3) if key == "cfg" \
                else int(fsutil.clamp(number, low, high))
    return out


def _unquote(raw: str) -> str:
    """去掉成对的引号：YAML 单引号串里 `''` 是一个 `'`，双引号串里 `\"` 是一个 `"`。"""
    item = str(raw or "")
    if len(item) >= 2 and item[0] == item[-1] and item[0] in ("'", '"'):
        inner = item[1:-1]
        return inner.replace("''", "'") if item[0] == "'" else inner.replace('\\"', '"')
    return item


def _scalar(raw: str):
    """frontmatter 的一个值：标量 / 流式列表（`[image, text]`）/ 整数 / 布尔。认不出的当字符串。"""
    item = str(raw or "").strip()
    if item == "[]":
        return []
    if item.startswith("[") and item.endswith("]"):
        return [_scalar(part) for part in item[1:-1].split(",") if str(part).strip()]
    if item[:1] in ("'", '"'):
        return _unquote(item)
    if _INT_RE.match(item):
        return int(item)
    if item in ("true", "false"):
        return item == "true"
    return item


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _peek_block(lines: list, start: int, depth: int):
    """键后挂的那一层是什么：`(缩进, 是不是列表)`；没有就 None。

    块列表可以与键同缩进 —— 预设技能就是这么写的（`tags:` 下一行顶格的 `- 增强`），
    只认「更深」会把每一条的 tags 读成空串。
    """
    for index in range(start, len(lines)):
        stripped = lines[index].strip()
        if not stripped or stripped.startswith("#"):
            continue
        pad = _indent(lines[index])
        if _LIST_ITEM_RE.match(stripped) and pad >= depth:
            return pad, True
        return (pad, False) if pad > depth else None
    return None


def _parse_list(lines: list, start: int, depth: int) -> tuple[list, int]:
    out: list = []
    index = start
    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped or stripped.startswith("#"):
            index += 1
            continue
        item = _LIST_ITEM_RE.match(stripped)
        if _indent(lines[index]) != depth or not item:
            break          # 列表到这一行就结束：后面是同层的下一个键
        value = _scalar(item.group(1))
        if value not in ("", None):
            out.append(value)
        index += 1
    return out, index


def _parse_map(lines: list, start: int, depth: int) -> tuple[dict, int]:
    """缩进块 → dict：`key: 标量`、`key:` 挂一层（块列表 / 嵌套映射）。认不出的行跳过，不炸。"""
    out: dict = {}
    index = start
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            index += 1
            continue
        pad = _indent(line)
        if pad < depth:
            break
        if pad > depth:
            index += 1     # 比本层深却没挂在键下：畸形块，跳过
            continue
        found = _KEY_RE.match(stripped)
        if not found:
            index += 1
            continue
        key, rest = found.group(1), found.group(2).strip()
        if rest:
            out[key] = _scalar(rest)
            index += 1
            continue
        child = _peek_block(lines, index + 1, depth)
        if child is None:
            out[key] = ""
            index += 1
            continue
        child_pad, is_list = child
        if is_list:
            values, index = _parse_list(lines, index + 1, child_pad)
            out[key] = values
        else:
            nested, index = _parse_map(lines, index + 1, child_pad)
            out[key] = nested
    return out, index


def _scan_fence(lines: list) -> int:
    """找闭合的那一行 `---`：跳过「引号没关上」的那些行。

    源端用 PyYAML 的事件流定位闭合符（`studio/skill.py:130`），为的就是预设里 `my_variants`
    这一条：它的 `separator` 是一段多行引号串，值里就含一行 `---`。按字面扫会把值里那一行
    当闭合符，正文从此错位在一坨 YAML 上。
    """
    quote = ""
    for index in range(1, min(len(lines), META_SCAN_LINES)):
        line = lines[index]
        if quote:
            if line.count(quote) % 2 == 1:
                quote = ""
            continue
        if line.strip() == "---":
            return index
        head = (line.split(":", 1)[1] if ":" in line else line).strip()
        if head[:1] in ("'", '"') and head.count(head[0]) % 2 == 1:
            quote = head[0]
    return -1


def split_frontmatter(content: str) -> tuple[dict, str]:
    """skill.md → (元数据, 正文)：frontmatter 是文件开头那一对 `---` 之间的块。

    目标端不引 YAML 依赖（`pyproject.toml` 只有 aiohttp），这一份吃的是源端 frontmatter 实际
    用到的子集：标量、块列表、一层嵌套。**正文永远按原始 Markdown 返回** —— 正文里出现 `---`
    与冒号是常态，按 YAML 解析必炸。没有闭合的 `---` 就当没有 frontmatter：整篇是正文，不猜。
    """
    raw = str(content or "").replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    if raw.split("\n", 1)[0].strip() != "---":
        return {}, raw
    lines = raw.split("\n")
    end = _scan_fence(lines)
    if end < 0:
        return {}, raw
    meta, _ = _parse_map(lines, 1, 0)
    return meta, "\n".join(lines[end + 1:]).lstrip("\n")


def _meta_list(meta: dict, key: str, limit: int, count: int) -> list:
    """frontmatter 里的一项列表（`tags` / `inputs`）：块列表、流式列表、单个标量三种形状都吃得下。"""
    raw = meta.get(key)
    items = raw if isinstance(raw, list) else ([] if raw in (None, "") else [raw])
    out: list = []
    for item in items:
        value = fsutil.text(item, limit)
        if value and value not in out:
            out.append(value)
        if len(out) >= count:
            break
    return out


def _meta_max_tokens(meta: dict) -> int:
    """技能声明的 max_tokens：只作展示，不改 LLM 请求 —— 请求侧的上限在 `llm.py`（8192）。"""
    raw = meta.get("max_tokens")
    if isinstance(raw, bool) or not isinstance(raw, int):
        return 0
    return raw if 0 < raw <= MAX_TOKENS_META else 0


def _category_of(meta: dict, config: dict, source: str) -> str:
    """一条技能落哪个分类：自定义池用户挑的 > frontmatter 写的 > 池的缺省。

    预设池没写 category 落 `image_enhance`（源端 `skill.py:959` 同口径）；自定义池没挑落 `custom`。
    """
    if source == "custom":
        picked = fsutil.text(config.get("category"), CATEGORY_MAX).lower()
        if picked in CATEGORIES:
            return picked
    declared = fsutil.text(meta.get("category"), CATEGORY_MAX).lower()
    if declared in CATEGORIES:
        return declared
    return "custom" if source == "custom" else CATEGORY_FALLBACK


def _read_raw(directory: Path) -> str:
    try:
        return (directory / SKILL_FILE).read_text(encoding="utf-8-sig")
    except OSError:
        return ""


def _read_body(directory: Path) -> str:
    """技能正文：剥掉 frontmatter 的那一份。预设技能的元数据不进系统位，也不进编辑面板。"""
    _, body = split_frontmatter(_read_raw(directory))
    return body


def _row(directory: Path, source: str) -> dict:
    meta, body = split_frontmatter(_read_raw(directory))
    config = fsutil.read_json(directory / CONFIG_FILE, "skill config") or {}
    st = (directory / SKILL_FILE).stat()
    defaults = _clean_defaults(config.get("defaults"))
    # 标题与说明优先 frontmatter（预设技能就写在那儿，源端同一份），config.json 是自定义池的那一份
    title = (fsutil.text(meta.get("cn_name"), TITLE_MAX)
             or fsutil.text(meta.get("name"), TITLE_MAX)
             or fsutil.text(config.get("title"), TITLE_MAX)
             or directory.name)
    return {"id": directory.name, "source": source,
            "title": title,
            "desc": fsutil.text(meta.get("description") or config.get("desc"), DESC_MAX),
            "size": st.st_size, "modified": int(st.st_mtime),
            "chars": len(body), "defaults": defaults,
            "category": _category_of(meta, config, source),
            "tags": _meta_list(meta, "tags", TAG_MAX, TAG_COUNT),
            "inputs": _meta_list(meta, "inputs", INPUT_MAX, INPUT_COUNT),
            "max_tokens": _meta_max_tokens(meta),
            "result_key": fsutil.text(meta.get("result_key"), KEY_MAX),
            "read_only": source == "presets"}


def scan_skills() -> list:
    """两池逐条扫：只认「目录里有 skill.md」的那一些。"""
    rows: list = []
    for source in SOURCES:
        base = pool_dir(source)
        for directory in sorted(base.iterdir()):
            if not directory.is_dir() or not (directory / SKILL_FILE).is_file():
                continue
            try:
                rows.append(_row(directory, source))
            except OSError as exc:
                logger.warning("[skills] 扫不动 %s：%s", directory, exc)
            if len(rows) >= MAX_SKILLS:
                return rows
    return rows



def find_skill_dir(skill_id: str) -> tuple[Path, str] | None:
    """点名一条技能：custom 优先、presets 兜底（与提示词库同一顺序）。"""
    clean = fsutil.safe_id(skill_id)
    if not clean:
        return None
    for source in ("custom", "presets"):
        directory = pool_dir(source) / clean
        if (directory / SKILL_FILE).is_file():
            return directory, source
    return None


def system_prompt(skill_id: str) -> str:
    """技能正文（进 LLM 系统位那一份）：认不出给空串，调用方按「没带技能」走。

    交回的是剥掉 frontmatter 的正文 —— 预设技能的元数据是给人看的，喂进系统位就是让模型
    先读一坨 YAML 再读提示词。
    """
    found = find_skill_dir(skill_id)
    if found is None:
        return ""
    return _read_body(found[0]).strip()[:BODY_MAX]


def load_skill(skill_id: str) -> dict:
    found = find_skill_dir(skill_id)
    if found is None:
        raise SkillError(f"技能不存在：{skill_id}", 404, "skills_not_found")
    directory, source = found
    return {**_row(directory, source), "body": _read_body(directory),
            "path": str(directory / SKILL_FILE)}


def _slug(raw: str, taken: set) -> str:
    """落盘 id：标题里的 ASCII 压成 slug，纯中文标题落 `skill-<时间>`；同名追加序号，不覆盖。"""
    base = re.sub(r"[^a-z0-9]+", "-", str(raw or "").lower()).strip("-")[:40]
    stem = base or f"skill-{int(time.time() * 1000):x}"
    candidate, counter = stem, 1
    while candidate in taken:
        counter += 1
        candidate = f"{stem}-{counter}"
    return candidate


def save_skill(payload: dict) -> dict:
    """写一条自定义技能：正文 + 标题 + 说明 + 默认参数。预设池 403。"""
    if not isinstance(payload, dict):
        raise SkillError("技能请求体必须是对象", 400, "skills_body_invalid")
    source = str(payload.get("source") or "custom")
    if source not in SOURCES:
        source = "custom"
    if source == "presets":
        raise SkillError("预设技能是只读池，不能改", 403, "skills_readonly")
    body = str(payload.get("body") or "").strip()
    if not body:
        raise SkillError("技能正文是空的：skill.md 要有内容", 400, "skills_body_empty")
    if len(body) > BODY_MAX:
        raise SkillError(f"技能正文超过 {BODY_MAX} 字上限（当前 {len(body)} 字）",
                         413, "skills_body_too_large")
    title = fsutil.text(payload.get("title"), TITLE_MAX)
    desc = fsutil.text(payload.get("desc"), DESC_MAX)
    category = fsutil.text(payload.get("category"), CATEGORY_MAX).lower()
    if "category" in payload and category not in CATEGORIES:
        raise SkillError(f"技能分类不认识：{category or '(空)'}（要 {' / '.join(CATEGORIES)}）",
                         400, "skills_category_unknown")
    taken = {row["id"] for row in scan_skills() if row["source"] == "custom"}
    skill_id = fsutil.safe_id(payload.get("id"))
    if skill_id:
        # 点名要写进哪一条（编辑已有技能）：自定义池里就是覆盖，预设池那一名不认
        found = find_skill_dir(skill_id)
        if found is not None and found[1] == "presets":
            raise SkillError(f"「{skill_id}」是预设技能，只读：要改就换一个新的 id",
                             403, "skills_readonly")
    else:
        skill_id = _slug(title or body[:12], taken)
    directory = skill_dir(skill_id, "custom")
    if not category:
        # 没带 category 的整份交回（只改正文那一发）：沿用这条已挑的分类，不抹回 custom
        old = fsutil.read_json(directory / CONFIG_FILE, "skill config") or {}
        category = fsutil.text(old.get("category"), CATEGORY_MAX).lower()
    category = category if category in CATEGORIES else "custom"
    _write_text_atomic(directory / SKILL_FILE, body)
    fsutil.write_json_atomic(directory / CONFIG_FILE,
                             {"title": title or skill_id, "desc": desc, "category": category,
                              "defaults": _clean_defaults(payload.get("defaults"))})
    logger.info("[skills] 保存 custom/%s（%d 字）", skill_id, len(body))
    return {**_row(directory, "custom"), "body": body, "path": str(directory / SKILL_FILE)}


def delete_skill(skill_id: str) -> dict:
    found = find_skill_dir(skill_id)
    if found is None:
        raise SkillError(f"技能不存在：{skill_id}", 404, "skills_not_found")
    directory, source = found
    if source == "presets":
        raise SkillError("预设技能是只读池，不能删", 403, "skills_readonly")
    shutil.rmtree(directory)
    logger.info("[skills] 删除 custom/%s", skill_id)
    return {"id": skill_id, "source": source, "removed": True}


# ---------- 路由 ----------

async def _body(request) -> dict:
    try:
        data = await request.json()
    except Exception:
        raise SkillError("请求体不是 JSON", 400, "skills_body_invalid")
    return data if isinstance(data, dict) else {}


@routes.get("/studio/skills")
async def skills_list(request):
    """两池清单（不含正文）+ 三处落点 + 分类表：列表页铺卡不吃整篇正文，正文由点名那一发才读。

    `categories` 是键名表（顺序就是分组顺序），标签在前端 i18n —— 键名两侧逐字一致，
    判据把这一条钉住（`web/tests/js/m11-skills.test.mjs`）。
    """
    rows = await asyncio.to_thread(scan_skills)
    return web.json_response({"success": True, "skills": rows, "max": MAX_SKILLS,
                              "categories": list(CATEGORIES),
                              "gen_categories": list(GEN_CATEGORIES),
                              "skills_dir": str(skills_root()),
                              "presets_dir": str(pool_dir("presets")),
                              "custom_dir": str(pool_dir("custom"))})


@routes.post("/studio/skills/load")
async def skills_load(request):
    """读一条技能（含正文与默认参数）：编辑面板与画布 LLM 节点取系统位都吃这一发。"""
    try:
        body = await _body(request)
        row = await asyncio.to_thread(load_skill, str(body.get("id") or ""))
    except SkillError as exc:
        return _fail(exc.message, exc.status, exc.code)
    return web.json_response({"success": True, "skill": row})


@routes.post("/studio/skills/save")
async def skills_save(request):
    """写一条自定义技能：新建与编辑同一条口（id 落在自定义池里就是编辑）。"""
    try:
        body = await _body(request)
        row = await asyncio.to_thread(save_skill, body)
    except SkillError as exc:
        return _fail(exc.message, exc.status, exc.code)
    return web.json_response({"success": True, "skill": row}, status=201)


@routes.post("/studio/skills/delete")
async def skills_delete(request):
    """删一条自定义技能（连目录一起收）：预设池 403。界面那一发要按两次才到这里。"""
    try:
        body = await _body(request)
        row = await asyncio.to_thread(delete_skill, str(body.get("id") or ""))
    except SkillError as exc:
        return _fail(exc.message, exc.status, exc.code)
    return web.json_response({"success": True, **row})

