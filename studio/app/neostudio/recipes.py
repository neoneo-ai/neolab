"""配方（recipe）后端：命名组合 = 提示词正文 + 有序素材，一份配方一个目录。

目录形态（`data/recipes/`，与源端同口径，数据根隔离不继承源端资产）：

    data/recipes/custom/<name>/recipe.json     # 用户保存的配方
    data/recipes/custom/<name>/assets/         # 配方素材（首帧 / 尾帧 / 参考）
    data/recipes/custom/<name>/samples/        # 示例结果（只读）
    data/recipes/presets/<name>/               # 内置预设（只读）
    data/recipes/.thumbs/                      # 缩略图缓存（按内容哈希，可整目录删）

`custom` 优先于 `presets`：同名时用户改过的那一份生效。

移植自源端 `studio/recipes.py`（1780 行）。**照搬**：目录优先级、导演 spec 的段形状与
参考上限（`recipes.py:398`）、身份参考上限（`:407`）、时长边界（`:409`）、缩略图缓存键
（`:95-99`）。**砍掉**：`workflow` / `send_to_workflow`（目标端无 ComfyUI 工作流）、
zip 导入导出、LLM 拆段、收藏与云盘。

导演 spec 的素材解析口径照搬源端（`recipes.py:1414-1470`）：段的首帧 / 尾帧 / 多路参考
逐条从 `assets/` **复制进 `input/`** 并交回 input 相对名 —— 引擎的 `first_frame` /
`last_frame` / `ref_images` 只吃磁盘路径，这一层就是配方与引擎之间的桥。
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import shutil
import time
from pathlib import Path

from aiohttp import web

from neostudio import files, fsutil, paths, uploads

logger = logging.getLogger(__name__)

THUMB_SIZE = 256          # 详情网格尺寸；卡片封面用 112
COVER_SIZE = 112

# 参考面上限：与引擎 REF_LIMITS 同值（`engine_api.md:174`），越界的段在载入时就截掉。
DIRECTOR_REF_CAPS = {"images": 9, "videos": 3, "audios": 3}
# 身份参考图上限：与 h3_video_director 的身份继承上限一致（关键帧没脸时靠它保住角色身份）。
DIRECTOR_IDENTITY_CAP = 4
# 段时长边界（整数秒）：导演页「时长（秒）」输入框与画布车厢上那一枚数框同一份 min-max。
DIRECTOR_SEC_MIN = 1
DIRECTOR_SEC_MAX = 3600
DIRECTOR_MODES = ("t2v", "i2v", "l2v", "fl2v", "r2v", "v2v", "rv2v")

SEGMENTS_MAX = 64
PROMPT_MAX = 4000
NAME_MAX = 80

routes = web.RouteTableDef()


def _fail(text: str, status: int = 400, code: str = "recipes_bad_request") -> web.Response:
    return web.json_response({"success": False, "code": code, "error": text}, status=status)


def valid_name(name) -> bool:
    """配方名只认单层安全名：`..` / 斜杠 / 反斜杠一律拒（名字直接拼进目录名）。"""
    text = str(name or "")
    return bool(text) and len(text) <= NAME_MAX and ".." not in text and "/" not in text \
        and "\\" not in text and not text.startswith(".")


def custom_dir() -> Path:
    return paths.recipes_custom_dir()


def presets_dir() -> Path:
    return paths.recipes_presets_dir()


def thumb_dir() -> Path:
    directory = paths.recipes_dir() / ".thumbs"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def ensure_dirs() -> None:
    for directory in (paths.recipes_dir(), custom_dir(), presets_dir(), thumb_dir()):
        directory.mkdir(parents=True, exist_ok=True)


def find_recipe_dir(name) -> Path | None:
    """定位配方目录：用户配方（custom）优先于预设（presets）。"""
    if not valid_name(name):
        return None
    for base in (custom_dir(), presets_dir()):
        candidate = base / str(name)
        if (candidate / "recipe.json").is_file():
            return candidate
    return None


def _recipe_meta(recipe_dir: Path) -> dict:
    meta = fsutil.read_json(recipe_dir / "recipe.json", "recipe")
    if meta is None:
        raise ValueError(f"配方读取失败：{recipe_dir.name}")
    return meta


def _cover_file(recipe_dir: Path, asset: str) -> str | None:
    """封面文件是否存在：hero 指到 assets/ 里的图才算有封面。"""
    if not asset:
        return None
    for base in (recipe_dir / "assets", recipe_dir / "samples"):
        if (base / asset).is_file():
            return asset
    return None


def _recipe_row(recipe_dir: Path, source: str) -> dict | None:
    try:
        meta = _recipe_meta(recipe_dir)
    except ValueError:
        return None
    segments = meta.get("segments") if isinstance(meta.get("segments"), list) else []
    hero = str(meta.get("hero") or "")
    return {"name": recipe_dir.name,
            "source": source,
            "type": str(meta.get("type") or "video_director"),
            "title": str(meta.get("title") or recipe_dir.name)[:NAME_MAX],
            "segments": len(segments),
            "hero": hero,
            "cover": _cover_file(recipe_dir, hero),
            "modified": int((recipe_dir / "recipe.json").stat().st_mtime)}


def list_recipes() -> list:
    """配方清单：custom 在前、presets 在后，同序给前端。"""
    ensure_dirs()
    rows = []
    for source, base in (("custom", custom_dir()), ("presets", presets_dir())):
        try:
            dirs = sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
        except OSError:
            dirs = []
        for recipe_dir in dirs:
            row = _recipe_row(recipe_dir, source)
            if row:
                rows.append(row)
    return rows



def _asset_listing(directory: Path) -> list:
    if not directory.is_dir():
        return []
    out = []
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        st = path.stat()
        out.append({"file": path.name, "kind": uploads.kind_of(path.suffix.lower()),
                    "size": st.st_size, "modified": int(st.st_mtime)})
    return out


def load_recipe(name: str) -> dict:
    """读一份配方：meta + assets + samples，素材名都是配方目录内相对名。"""
    recipe_dir = find_recipe_dir(name)
    if recipe_dir is None:
        raise ValueError(f"配方不存在：{name}")
    meta = _recipe_meta(recipe_dir)
    return {"name": recipe_dir.name,
            "source": "custom" if recipe_dir.parent == custom_dir() else "presets",
            "dir": str(recipe_dir),
            "recipe": meta,
            "assets": _asset_listing(recipe_dir / "assets"),
            "samples": _asset_listing(recipe_dir / "samples")}


def asset_path(recipe_dir: Path, file: str, dir_param: str = "") -> Path | None:
    """配方资产的物理路径：dir=samples 只读示例结果；未指定时 assets 优先、samples 兜底。"""
    base = str(file or "")
    if not base or "/" in base or "\\" in base or ".." in base:
        return None
    search = [recipe_dir / "samples"] if dir_param == "samples" else [recipe_dir / "assets",
                                                                       recipe_dir / "samples"]
    for candidate_dir in search:
        candidate = candidate_dir / base
        if candidate.is_file():
            return candidate
    return None


def _thumb_key(source_path: Path, size: int) -> Path:
    """缩略图缓存路径：源文件绝对路径 + 大小 + mtime 参与哈希，覆盖写入后旧缓存自然失效。"""
    st = source_path.stat()
    key = f"{source_path.resolve().as_posix()}|{size}|{int(st.st_mtime)}"
    return thumb_dir() / f"{hashlib.md5(key.encode()).hexdigest()[:12]}_{size}.jpg"


def make_thumb(source_path: Path, size: int) -> Path:
    """配方素材缩略图：Pillow 出图，缓存键含体积与 mtime。"""
    import os
    from PIL import Image, ImageOps

    cache = _thumb_key(source_path, size)
    if cache.is_file():
        return cache
    with Image.open(source_path) as image:
        image = ImageOps.exif_transpose(image)
        image.thumbnail((size, size))
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.name + ".tmp")
        image.save(tmp, "JPEG", quality=82)
        os.replace(tmp, cache)
    return cache


def copy_asset_to_input(source: Path, label: str = "") -> str:
    """配方素材 → 输入目录：复制一份并交回 input 相对名（引擎的 refs 只吃磁盘路径）。"""
    ext = source.suffix.lower()
    if ext not in uploads.ALLOWED_EXT:
        return ""
    stem, ext = fsutil.drop_name(label or source.name)
    dest = fsutil.unique_path(paths.input_root(), stem, ext)
    shutil.copyfile(source, dest)
    return dest.name


def _safe_asset(value) -> str:
    """配方内素材名：单层、无穿越。"""
    name = fsutil.text(value, 200).strip("/")
    return "" if not name or "/" in name or "\\" in name or ".." in name else name


def _norm_result(ref) -> dict | None:
    """规范化一条配方结果引用：只记产物根内的相对名，不复制文件（配方不替用户搬产物）。"""
    if isinstance(ref, str):
        name = ref
    elif isinstance(ref, dict):
        name = str(ref.get("name") or ref.get("filename") or "")
    else:
        return None
    name = fsutil.text(name, 200).strip("/")
    if not name or ".." in name or "\\" in name:
        return None
    return {"name": name}


def normalize_segments(raw_segments) -> list:
    """段表归一化：草稿允许 prompt 为空（前端只提示不阻止，执行时再校验），越上限截断。"""
    segments = []
    for raw in (raw_segments if isinstance(raw_segments, list) else [])[:SEGMENTS_MAX]:
        if not isinstance(raw, dict):
            continue
        seg = {"prompt": fsutil.text(raw.get("prompt"), PROMPT_MAX),
               "skill_id": fsutil.text(raw.get("skill_id"), 80),
               "duration_sec": int(fsutil.clamp(fsutil.num(raw.get("duration_sec"), 5.0),
                                                DIRECTOR_SEC_MIN, DIRECTOR_SEC_MAX))}
        mode = str(raw.get("mode") or "")
        seg["mode"] = mode if mode in DIRECTOR_MODES else ""
        for key in ("first_frame", "last_frame"):
            asset = _safe_asset(raw.get(key))
            if asset:
                seg[key] = asset
        refs = raw.get("refs") if isinstance(raw.get("refs"), dict) else {}
        kept = {}
        for key, cap in DIRECTOR_REF_CAPS.items():
            vals = [_safe_asset(v) for v in (refs.get(key) or [])]
            vals = [v for v in vals if v][:cap]
            if vals:
                kept[key] = vals
        if kept:
            seg["refs"] = kept
        raw_results = raw.get("results") if isinstance(raw.get("results"), list) else []
        results = [_norm_result(r) for r in raw_results[:12]]
        seg["results"] = [r for r in results if r]
        segments.append(seg)
    return segments


def normalize_shared(raw_shared) -> dict:
    """全局参数：只收白名单键，值做形态钳制（引擎参数校验在引擎侧，这一层只保证形状）。"""
    raw = raw_shared if isinstance(raw_shared, dict) else {}
    shared = {}
    mode = str(raw.get("mode") or "")
    shared["mode"] = mode if mode in DIRECTOR_MODES + ("mixed",) else "mixed"
    for key, limit in (("model", 120), ("resolution", 40), ("skill_id", 80), ("prompt", PROMPT_MAX)):
        value = fsutil.text(raw.get(key), limit)
        if value:
            shared[key] = value
    for key, low, high in (("fps", 1, 120), ("seed", -1, 2 ** 31 - 1)):
        if raw.get(key) is not None:
            shared[key] = int(fsutil.clamp(fsutil.num(raw.get(key), 0), low, high))
    return shared


def save_recipe(payload: dict) -> dict:
    """整份配方校验后原子落盘（只写 custom/）：presets 是随包只读，改不动。"""
    ensure_dirs()
    name = str((payload or {}).get("name") or "").strip()
    if not valid_name(name):
        raise ValueError("配方名不合法：不能含斜杠、`..`、点开头，长度上限 80")
    target = custom_dir() / name
    meta = fsutil.read_json(target / "recipe.json", "recipe") or {}
    title = fsutil.text((payload or {}).get("title") or name, NAME_MAX) or name
    hero = _safe_asset((payload or {}).get("hero") or meta.get("hero"))
    doc = {"type": fsutil.text((payload or {}).get("type") or meta.get("type")
                               or "video_director", 40),
           "title": title,
           "shared": normalize_shared((payload or {}).get("shared")),
           "segments": normalize_segments((payload or {}).get("segments")),
           "updated": time.time()}
    if hero:
        doc["hero"] = hero
    (target / "assets").mkdir(parents=True, exist_ok=True)
    fsutil.write_json_atomic(target / "recipe.json", doc)
    return {"name": name, "source": "custom", "recipe": doc}


def copy_recipe(name: str, new_name: str = "") -> dict:
    """预设 → 用户配方：整目录复制（含 assets/），同名追加序号。"""
    source = find_recipe_dir(name)
    if source is None:
        raise ValueError(f"配方不存在：{name}")
    ensure_dirs()
    base = (new_name.strip() if valid_name(new_name) else "") or f"{source.name}-copy"
    target = custom_dir() / base
    counter = 1
    while target.exists():
        target = custom_dir() / f"{base}-{counter}"
        counter += 1
    shutil.copytree(source, target)
    meta = fsutil.read_json(target / "recipe.json", "recipe") or {}
    meta["title"] = fsutil.text(new_name or target.name, NAME_MAX) or target.name
    fsutil.write_json_atomic(target / "recipe.json", meta)
    return {"name": target.name, "source": "custom"}


def delete_recipe(name: str) -> str:
    """删一份配方：只删 custom/，presets 是随包预设，一张都不删。"""
    recipe_dir = find_recipe_dir(name)
    if recipe_dir is None:
        raise ValueError(f"配方不存在：{name}")
    if recipe_dir.parent != custom_dir():
        raise ValueError("预设配方只读：先「另存为我的配方」再删")
    shutil.rmtree(recipe_dir)
    return recipe_dir.name


def _editable_meta(name: str) -> tuple[Path, dict]:
    """取可改配方的 (目录, meta)：预设只读，改之前必须先另存为自己的配方。"""
    recipe_dir = find_recipe_dir(name)
    if recipe_dir is None:
        raise ValueError(f"配方不存在：{name}")
    if recipe_dir.parent != custom_dir():
        raise ValueError("预设配方只读：先「另存为我的配方」再改")
    return recipe_dir, _recipe_meta(recipe_dir)


def set_hero(name: str, asset: str) -> str:
    """设封面：hero 必须指到 assets/ 或 samples/ 里真实存在的文件。"""
    recipe_dir, meta = _editable_meta(name)
    wanted = _safe_asset(asset)
    if wanted and asset_path(recipe_dir, wanted) is None:
        raise ValueError(f"封面素材不存在：{wanted}")
    if wanted:
        meta["hero"] = wanted
    else:
        meta.pop("hero", None)
    fsutil.write_json_atomic(recipe_dir / "recipe.json", meta)
    return wanted


def delete_sample(name: str, asset: str) -> str:
    """删一条示例结果：只删配方目录里的文件，产物根里的原件不动。"""
    recipe_dir, _meta = _editable_meta(name)
    wanted = _safe_asset(asset)
    target = asset_path(recipe_dir, wanted, "samples")
    if target is None:
        raise ValueError(f"示例结果不存在：{wanted}")
    target.unlink()
    return wanted



def add_results(name: str, segment_index, refs: list) -> int:
    """把产物回填到某一段：只记产物根内的相对名并按名去重，返回该段现有条数。"""
    recipe_dir, meta = _editable_meta(name)
    segments = normalize_segments(meta.get("segments"))
    try:
        index = int(segment_index)
    except (TypeError, ValueError):
        raise ValueError("段序号必须是整数")
    if not 0 <= index < len(segments):
        raise ValueError(f"段序号越界：{index}（共 {len(segments)} 段）")
    existing = [r["name"] for r in segments[index].get("results") or []]
    for ref in (refs if isinstance(refs, list) else []):
        norm = _norm_result(ref)
        if norm and norm["name"] not in existing:
            existing.append(norm["name"])
        if len(existing) >= 12:
            break
    segments[index]["results"] = [{"name": item} for item in existing]
    meta["segments"] = segments
    fsutil.write_json_atomic(recipe_dir / "recipe.json", meta)
    return len(existing)


def set_segment_duration(name: str, segment_index, seconds) -> int:
    """改一段时长（整数秒）：边界与导演页输入框同一份 min-max。"""
    recipe_dir, meta = _editable_meta(name)
    segments = normalize_segments(meta.get("segments"))
    try:
        index = int(segment_index)
    except (TypeError, ValueError):
        raise ValueError("段序号必须是整数")
    if not 0 <= index < len(segments):
        raise ValueError(f"段序号越界：{index}（共 {len(segments)} 段）")
    value = int(fsutil.clamp(fsutil.num(seconds, 5.0), DIRECTOR_SEC_MIN, DIRECTOR_SEC_MAX))
    segments[index]["duration_sec"] = value
    meta["segments"] = segments
    fsutil.write_json_atomic(recipe_dir / "recipe.json", meta)
    return value


def director_spec(name: str) -> dict:
    """导演页要的配方 spec：把每段有效首帧 / 尾帧 / 多路参考解析成 input 相对名。

    照搬源端口径（`recipes.py:1414-1470`）：素材从配方 `assets/` **复制进 `input/`**，
    交回 input 相对名 —— 引擎的 `first_frame` / `last_frame` / `ref_images` 只吃磁盘路径。
    额外交回 `identity_images`：配方「角色参考图」解析出的身份参考（有才写该键），供导演
    运行时给各段注入身份参考（关键帧不含面部时靠它保住角色身份）。
    """
    recipe_dir = find_recipe_dir(name)
    if recipe_dir is None:
        raise ValueError(f"配方不存在：{name}")
    meta = _recipe_meta(recipe_dir)
    if meta.get("type") != "video_director":
        raise ValueError(f"配方不是 video_director 类型：{name}")
    shared = normalize_shared(meta.get("shared"))

    copied: dict[str, str] = {}

    def resolve(asset: str) -> str:
        """同一份素材一次 spec 只复制一次：首帧与 refs.images[0] 是同一张图时交回同一个名字。"""
        key = _safe_asset(asset)
        if not key:
            return ""
        if key in copied:
            return copied[key]
        source = asset_path(recipe_dir, key)
        copied[key] = copy_asset_to_input(source, key) if source else ""
        return copied[key]

    segments = []
    for index, seg in enumerate(normalize_segments(meta.get("segments"))):
        refs = seg.get("refs") or {}
        first = seg.get("first_frame") or (refs.get("images") or [""])[0]
        entry = {"index": index,
                 "prompt": seg.get("prompt") or "",
                 "skill_id": seg.get("skill_id") or shared.get("skill_id") or "",
                 "duration_sec": seg["duration_sec"],
                 "mode": seg.get("mode") or shared.get("mode") or "",
                 "ref_input": resolve(first) if first else None,
                 "last_input": resolve(seg["last_frame"]) if seg.get("last_frame") else None,
                 "refs": {},
                 "results": [r["name"] for r in seg.get("results") or []]}
        resolved = {}
        for key in DIRECTOR_REF_CAPS:
            names = []
            for asset in (refs.get(key) or []):
                got = resolve(asset)
                if got and got not in names:
                    names.append(got)
            if names:
                resolved[key] = names
        if resolved:
            entry["refs"] = resolved
        segments.append(entry)

    identity = []
    raw_identity = meta.get("identity_images") if isinstance(meta.get("identity_images"), list) else []
    for asset in raw_identity:
        got = resolve(_safe_asset(asset))
        if got and got not in identity:
            identity.append(got)
        if len(identity) >= DIRECTOR_IDENTITY_CAP:
            break

    spec = {"name": recipe_dir.name, "title": str(meta.get("title") or recipe_dir.name),
            "shared": shared, "segments": segments}
    if identity:
        spec["identity_images"] = identity
    return spec




async def _json_body(request) -> dict:
    """取 JSON 请求体：读不出来或不是对象都给空对象（写侧一律按缺字段回落处理）。"""
    try:
        data = await request.json()
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


@routes.post("/studio/recipes/list")
async def recipes_list(request):
    """配方清单（custom 在前、presets 在后）。"""
    rows = await asyncio.to_thread(list_recipes)
    return web.json_response({"success": True, "recipes": rows,
                              "recipes_dir": str(paths.recipes_dir())})


@routes.post("/studio/recipes/load")
async def recipes_load(request):
    """读一份配方：meta + assets + samples。"""
    name = str((await _json_body(request)).get("name") or "")
    try:
        return web.json_response({"success": True, **await asyncio.to_thread(load_recipe, name)})
    except ValueError as exc:
        return _fail(str(exc), 404, "recipes_not_found")


@routes.post("/studio/recipes/save")
async def recipes_save(request):
    """保存配方（只写 custom/）。"""
    payload = await _json_body(request)
    try:
        return web.json_response({"success": True, **await asyncio.to_thread(save_recipe, payload)})
    except ValueError as exc:
        return _fail(str(exc), 400, "recipes_save_rejected")


@routes.post("/studio/recipes/copy")
async def recipes_copy(request):
    """预设 → 用户配方。"""
    body = await _json_body(request)
    try:
        done = await asyncio.to_thread(copy_recipe, str(body.get("name") or ""),
                                       str(body.get("new_name") or ""))
        return web.json_response({"success": True, **done}, status=201)
    except ValueError as exc:
        return _fail(str(exc), 400, "recipes_copy_rejected")


@routes.post("/studio/recipes/delete")
async def recipes_delete(request):
    """删一份配方（只删 custom/）：预设只读，409 说清楚为什么删不掉。"""
    body = await _json_body(request)
    try:
        name = await asyncio.to_thread(delete_recipe, str(body.get("name") or ""))
        return web.json_response({"success": True, "name": name})
    except ValueError as exc:
        readonly = "只读" in str(exc)
        return _fail(str(exc), 409 if readonly else 404,
                     "recipes_readonly" if readonly else "recipes_not_found")


@routes.post("/studio/recipes/set_hero")
async def recipes_set_hero(request):
    """设封面。"""
    body = await _json_body(request)
    try:
        hero = await asyncio.to_thread(set_hero, str(body.get("name") or ""),
                                       str(body.get("file") or ""))
        return web.json_response({"success": True, "hero": hero})
    except ValueError as exc:
        return _fail(str(exc), 400, "recipes_hero_rejected")


@routes.post("/studio/recipes/delete_sample")
async def recipes_delete_sample(request):
    """删一条示例结果。"""
    body = await _json_body(request)
    try:
        gone = await asyncio.to_thread(delete_sample, str(body.get("name") or ""),
                                       str(body.get("file") or ""))
        return web.json_response({"success": True, "file": gone})
    except ValueError as exc:
        return _fail(str(exc), 400, "recipes_sample_rejected")


@routes.post("/studio/recipes/add_results")
async def recipes_add_results(request):
    """段产物回填：把出片结果记进配方那一段。"""
    body = await _json_body(request)
    try:
        count = await asyncio.to_thread(add_results, str(body.get("name") or ""),
                                        body.get("index"), body.get("results") or [])
        return web.json_response({"success": True, "index": body.get("index"), "results": count})
    except ValueError as exc:
        return _fail(str(exc), 400, "recipes_results_rejected")


@routes.post("/studio/recipes/set_segment_duration")
async def recipes_set_duration(request):
    """改一段时长（整数秒）。"""
    body = await _json_body(request)
    try:
        seconds = await asyncio.to_thread(set_segment_duration, str(body.get("name") or ""),
                                          body.get("index"), body.get("duration_sec"))
        return web.json_response({"success": True, "index": body.get("index"),
                                  "duration_sec": seconds})
    except ValueError as exc:
        return _fail(str(exc), 400, "recipes_duration_rejected")


@routes.post("/studio/recipes/director_spec")
async def recipes_director_spec(request):
    """导演 spec：段的首帧 / 尾帧 / 参考解析成 input 相对名（素材复制进 input/）。"""
    body = await _json_body(request)
    try:
        spec = await asyncio.to_thread(director_spec, str(body.get("name") or ""))
        return web.json_response({"success": True, "spec": spec})
    except ValueError as exc:
        return _fail(str(exc), 400, "recipes_spec_rejected")


@routes.get("/studio/recipes/asset")
async def recipes_asset(request):
    """配方资产直链：assets 优先、samples 兜底，dir=samples 时只读示例结果。"""
    query = request.rel_url.query
    recipe_dir = find_recipe_dir(query.get("name", ""))
    if recipe_dir is None:
        return _fail("配方不存在", 404, "recipes_not_found")
    target = asset_path(recipe_dir, query.get("file", ""), query.get("dir", ""))
    if target is None:
        return _fail("配方资产不存在", 404, "recipes_asset_missing")
    try:
        ctype = files.media_type(target)
    except files.FileError as exc:
        return _fail(exc.message, 400, exc.code)
    resp = web.FileResponse(target)
    resp.headers["Content-Type"] = ctype
    resp.headers["Cache-Control"] = "no-store"
    return resp


@routes.get("/studio/recipes/thumbnail")
async def recipes_thumbnail(request):
    """配方素材缩略图：只有图片出，缓存键含体积与 mtime。"""
    query = request.rel_url.query
    recipe_dir = find_recipe_dir(query.get("name", ""))
    if recipe_dir is None:
        return _fail("配方不存在", 404, "recipes_not_found")
    target = asset_path(recipe_dir, query.get("file", ""), query.get("dir", ""))
    if target is None:
        return _fail("配方资产不存在", 404, "recipes_asset_missing")
    if target.suffix.lower() not in fsutil.IMAGE_EXT:
        return _fail("这一类素材不出缩略图", 404, "recipes_thumb_unavailable")
    try:
        size = int(query.get("size", str(THUMB_SIZE)))
    except ValueError:
        size = THUMB_SIZE
    size = max(32, min(size, 1024))
    try:
        cached = await asyncio.to_thread(make_thumb, target, size)
    except Exception as exc:
        logger.warning("[recipes] thumbnail failed %s: %s", target.name, exc)
        return _fail(f"缩略图生成失败：{type(exc).__name__}: {exc}", 500, "recipes_thumb_failed")
    resp = web.FileResponse(cached)
    resp.headers["Content-Type"] = "image/jpeg"
    resp.headers["Cache-Control"] = "no-store"
    return resp

    try:
        gone = await asyncio.to_thread(delete_sample, str(body.get("name") or ""),
                                       str(body.get("file") or ""))
        return web.json_response({"success": True, "file": gone})
    except ValueError as exc:
        return _fail(str(exc), 400, "recipes_sample_rejected")

    return dest.name
