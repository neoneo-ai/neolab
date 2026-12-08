"""模型库家族（M16 收口 · 2026-12-03）：家族 = 引擎的 header 签名，认不出就是认不出。

手动规则整层已删除（目录 / 名称 / 单文件规则 + 「自动认家族」开关 + `data/configs/model_families.json`
停读停写）。删除的理由是真机那一屏：`data/cache/engine_model_families.json` 里 **305 条负判定**
（`lora_family_unsupported` 254 · `family_unsupported` 45 · `container_unreadable` 6）—— 规则能把它们
归进「qwen21」「minimax_h3」这些家、把家族卡填满、把徽标点亮，而引擎对同一条文件照旧显式
`family_unsupported`，用户看到的是「分好组了却一条都用不了」。规则唯一能做的事（换家名、加标签、
把变体目录从主模型视图踢掉）换不来这一句误导。

于是展示层不再替引擎猜家族：**认得出的按签名分组，认不出的整堆落「未分类」并把失败码摆出来**
（`fail_codes`）。主模型口径就是引擎的角色口径（`role == "dit"`），没有第二套开关。

代价（用户拍板）：TAE 解码器与潜空间放大器没有签名（`registry._scan_models` 只给 DiT / TE /
VAE / LoRA 跑签名），它们在生成面板的「只看本家族」候选从此为空，走家族 `RoleSpec` 的出厂默认。

唯一能改变「引擎认不认」的入口照旧在这一层：家族签名缓存重扫（`clear_family_cache` +
`POST /studio/models/scan`）。引擎读侧对负判定每次都重判（`registry._cached_positive`），
新家族签名在引擎侧落地后，这一发就是把旧负判定清掉重跑。
"""
import asyncio
import json
import threading
import time
from pathlib import Path

from aiohttp import web

from neostudio import fsutil, model_catalog, paths
from neostudio.keys import engine_api_of

UNCLASSIFIED = "未分类"
MAIN_ROLE = "dit"
# `family_source` 只剩两个值：签名认出来的（engine）与认不出（none）。旧值
# （manual-file / manual-dir / name / meta）随手动规则一起退了。
SOURCE_ENGINE = "engine"
SOURCE_NONE = "none"
FAMILY_LIMIT = 48
# `lite=1` 的字段集（参数面板挑候选要用的那些）：`quantOf` 吃 quant/quant_form，
# `vaeKindOf` 吃 vae_kind，LoRA/TE/VAE 徽标吃 engine_family，adapter 配对预收吃
# adapter_variant，卡片摘要吃 main/family。
LITE_KEYS = ("name", "path", "rel", "dir", "role", "quant", "quant_form", "vae_kind",
             "adapter_variant", "size_gb", "engine_family", "family", "family_source",
             "main", "supported")


def _rel(value) -> str:
    """相对路径归一：反斜杠换正斜杠、去首尾斜杠、去 `./`。空 = 空串。"""
    text = str(value if value is not None else "").strip().replace("\\", "/")
    text = text.replace("./", "").strip("/")
    return text


# 引擎的 `engine_family` 里有占位值：`n/a` = 这一发压根没有家族（LoRA / TE / 图片索引等），
# `unsupported(...)` = 认不出。这些不是家族名 —— 直接落「未分类」，
# 不能让 724 行挂在一张叫 `n/a` 的家族卡上（真机 F:\models 第一发就撞上）。
META_PLACEHOLDERS = {"", "n/a", "na", "none", "null", "unknown", "-"}


def _meta_family(engine_family) -> str:
    """header 反解出来的家族名；占位值与带括号的显式失败串一律收掉。"""
    value = str(engine_family or "").strip().lower()
    if not value or value in META_PLACEHOLDERS or "(" in value:
        return ""
    return value[:FAMILY_LIMIT]


def fail_code(engine_family) -> str:
    """`unsupported(code)` 里的那个 code；认得出家族给空串。

    失败码是「未分类」那一堵墙唯一能说清自己的东西 —— 254 条 LoRA 签名零命中与 6 条容器
    读不动是两件完全不同的事，混成「引擎认不出」四个字就没有下一步了。
    """
    value = str(engine_family or "").strip().lower()
    if not value.startswith("unsupported"):
        return ""
    return value.replace("unsupported(", "").replace(")", "").strip() or "unsupported"


def rel_under(root, target) -> str:
    """绝对路径 -> 模型根下的相对路径；不在根内就退回「类别目录/文件名」两级，不抛。"""
    root, target = Path(str(root)), Path(str(target))
    try:
        return _rel(target.relative_to(root))
    except ValueError:
        return _rel("/".join(target.parts[-2:]))


def _engine_family_set(api) -> set:
    if api is None:
        return set()
    try:
        return set((api.manifest() or {}).get("families") or {})
    except Exception:
        return set()


def _count(rows: list, key: str) -> dict:
    out: dict = {}
    for r in rows:
        values = r.get(key) if isinstance(r.get(key), list) else [r.get(key)]
        for value in values:
            value = str(value or "")
            if not value:
                continue
            out[value] = out.get(value, 0) + 1
    return out


def _engine_member(row: dict) -> bool:
    """这一条是引擎签名认进这一家的（`family == engine_family` 且在 manifest 家族表里）。

    手动规则还在时这一发是「名称匹配不算验收」的守门人；规则层删掉后它与 `supported` 同真 ——
    留着是把家族卡上的「已验收条数」钉在事实上的那把尺。
    """
    family = str(row.get("family") or "").strip().lower()
    engine = str(row.get("engine_family") or "").strip().lower()
    return bool(family) and family == engine and bool(row.get("supported"))



def _family_summary(rows: list) -> list:
    """家族卡汇总。`verified_count` 只数引擎签名认出来的条：整家由签名而来时它等于 `count`，
    「未分类」那一堆永远是 0 —— 卡上的「已验收 3/116」照真话写。"""
    agg: dict = {}
    for r in rows:
        slot = agg.setdefault(r["family"], {
            "family": r["family"], "display": r["display"], "count": 0, "main_count": 0,
            "size_gb": 0.0, "supported": False, "verified_count": 0, "sources": {}, "fail_codes": {}})
        slot["count"] += 1
        slot["main_count"] += 1 if r["main"] else 0
        slot["size_gb"] = round(slot["size_gb"] + r["size_gb"], 2)
        if _engine_member(r):
            slot["supported"] = True
            slot["verified_count"] += 1
        slot["sources"][r["family_source"]] = slot["sources"].get(r["family_source"], 0) + 1
        code = r.get("fail_code") or ""
        if code:
            slot["fail_codes"][code] = slot["fail_codes"].get(code, 0) + 1
    out = sorted(agg.values(), key=lambda s: (-s["main_count"], -s["count"], s["family"]))
    for slot in out:
        slot["display"] = slot["display"] or slot["family"]
    return out


def listing(api=None, lite: bool = False) -> dict:
    """模型库清单：引擎行 + 签名家族 + 汇总。引擎没就绪时出空清单，不假装有模型。

    `lite=True` = 参数面板与首页卡片弹窗那一份：只出挑候选要用的字段，跳过家族汇总、
    角色/码制计数与失败码统计 —— 911 行的全量 JSON 在事件循环里序列化不是零钱。
    """
    root = paths.model_root()
    engine_families = _engine_family_set(api)
    rows: list = []
    if api is not None:
        for e in api.models():
            path = str(e.get("path") or "")
            rel = rel_under(root, path)
            engine_family = str(e.get("engine_family") or "")
            family = _meta_family(engine_family)
            role = str(e.get("role") or "")
            rows.append({
                "name": str(e.get("name") or Path(path).name),
                "path": path,
                "rel": rel,
                "dir": _rel("/".join(Path(rel).parts[:-1])),
                "role": role,
                "quant": str(e.get("quant") or "plain"),
                # header 里判出来的码制形态（引擎 `registry.quant_form_of`）：文件名那串是 hint，
                # 这一串才是事实。两者不吻合时前端要说事实、把 hint 放进提示。
                "quant_form": str(e.get("quant_form") or ""),
                # VAE 的形状 kind（引擎 `registry.vae_kind_of` 那一发）：image / video / audio；
                # 认不出 / 非 VAE 角色 = 空串。前端视频 / 音频 VAE 候选与徽标都吃这一枚。
                "vae_kind": str(e.get("vae_kind") or ""),
                # 蒸馏 adapter 的形态档（引擎 `registry.adapter_variant_of` 那一发）：
                # phase1 / dwd 一类（词表住家族声明）；非 adapter 角色 / 认不出 = 空串。
                # 前端 D7 预收显隐（dwd 与 TAE / 放大不兼容）吃这一枚。
                "adapter_variant": str(e.get("adapter_variant") or ""),
                "size_gb": float(e.get("size_gb") or 0),
                "engine_family": engine_family,
                # 家族这一格从此只有签名一个来源：认得出落家族名，认不出（含 `n/a`）落「未分类」。
                "family": family or UNCLASSIFIED,
                "display": family or UNCLASSIFIED,
                "family_source": SOURCE_ENGINE if family else SOURCE_NONE,
                "fail_code": fail_code(engine_family),
                "tags": [],
                "main": role == MAIN_ROLE,
                "supported": engine_family in engine_families,
            })
    rows.sort(key=lambda r: (r["family"], r["role"], -r["size_gb"], r["name"]))
    identified = sum(1 for r in rows if r["family_source"] == SOURCE_ENGINE)
    if lite:
        return {
            "success": True,
            "model_root": str(root),
            "engine_ready": api is not None,
            "models": [{k: r[k] for k in LITE_KEYS if k in r} for r in rows],
            "engine_families": sorted(engine_families),
            "main_count": sum(1 for r in rows if r["main"]),
            "total": len(rows),
        }
    return {
        "success": True,
        "model_root": str(root),
        "engine_ready": api is not None,
        "models": rows,
        "families": _family_summary(rows),
        "roles": _count(rows, "role"),
        "quants": _count(rows, "quant"),
        "quant_forms": _count(rows, "quant_form"),
        "sources": _count(rows, "family_source"),
        # 认不出的那一堆按码制分：前端「未分类」家族卡与「家族识别」窗都吃这一份。
        "fail_codes": _count(rows, "fail_code"),
        "identified": identified,
        "unrecognized": len(rows) - identified,
        "engine_families": sorted(engine_families),
        "main_count": sum(1 for r in rows if r["main"]),
        "total": len(rows),
    }



def _cache_candidates() -> list:
    """签名缓存的**所有**落点：`registry.FAMILY_CACHE` 是相对路径，跟着进程 CWD 说话。

    真机同时存在三份（monorepo 两子树的 `studio/reports/` 与 `engine/reports/`、
    进程 CWD 下那份），服务端读的是
    它自己 CWD 那一份 —— 只清一处就是"清了一份服务端不读的文件"（`docs/engine_api.md`
    的三根坑）。候选按绝对路径去重，清的时候只动真实存在的那些。

    第一项是**桌面端那条链的权威落点**：桌面端把 `NEO_ENGINE_CACHE` 指到 `<数据根>/cache/`
    后，引擎真的写在这一发（`registry.FAMILY_CACHE` 读同一枚环境变量，见引擎 `registry.py`）。
    其余三份是历史遗留（旧版进程与独立引擎写的相对路径），照清。
    """
    cands = [paths.family_cache_path(),
             Path.cwd() / "reports" / "engine_model_families.json",
             paths.install_root() / "reports" / "engine_model_families.json",
             paths.engine_lab_root() / "reports" / "engine_model_families.json"]
    try:
        from neolab.core import registry
        cands.append(Path(str(registry.FAMILY_CACHE)))
        # 引擎子树自己那份（`<lab>/src/neolab/core/registry.py` 往上三级 = 引擎子树根）
        cands.append(Path(str(registry.__file__)).resolve().parents[3]
                     / "reports" / "engine_model_families.json")
    except Exception:
        pass
    out, seen = [], set()
    for c in cands:
        try:
            rp = Path(c).resolve()
        except (OSError, ValueError):
            continue
        if rp in seen:
            continue
        seen.add(rp)
        out.append(rp)
    return out


def clear_family_cache(root=None, all_entries: bool = False) -> dict:
    """清掉引擎家族签名缓存里属于这个模型根的键：重扫时让 header 反解重新跑一遍。

    只读引擎的公开常量 `registry.FAMILY_CACHE` 拿落点，不碰它的私有函数；
    引擎没 import 成功就显式报码，不假装清了。

    **默认只清认不出的那些**（值以 `unsupported` 打头的）：已认出的签名是全量扫过 header
    才落下的，重扫不一定认得回来 —— 真机 F:\\models 一发全清把 26 张 krea2 扫成 9 张 krea2
    + 17 张 minimax_h3，模型库的家族分组与「引擎已验收」徽标跟着抖。要全清得显式 `all_entries=True`。

    落点是**一组**（`_cache_candidates`）：负签名条目在引擎读侧已可重判（引擎 `_cached_positive`），
    这条刀是把"清缓存"这件事在多根环境下做对 —— 每份都清、返回逐份明细。

    **命名空间条目不动**（`te:` / `vae:` / `vae_kind:` / `qform:`）：这些键不以模型根打头，
    清理按前缀匹配筛 → 一律留下（`all_entries=True` 也一样）。口径与引擎一致：负判定在引擎读侧
    永远当"没缓存"重判，正判定（含量化形态）跨进程复用。要让它们全部重落 = 删掉整份缓存文件。
    """
    root = Path(str(root)) if root else paths.model_root()
    try:
        from neolab.core import registry  # noqa: F401  引擎没就绪 = 显式报码
    except Exception as exc:
        return {"cleared": 0, "kept": 0, "code": "engine_import_failed",
                "message": f"{type(exc).__name__}: {exc}"}
    prefix = str(root).replace("\\", "/").lower().rstrip("/") + "/"
    cleared = kept = 0
    per: list = []
    for path in _cache_candidates():
        if not path.is_file():
            continue
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            stored = {}
        kept_map: dict = {}
        for key, value in stored.items():
            under = str(key).replace("\\", "/").lower().startswith(prefix)
            retry = under and (all_entries or str(value).startswith("unsupported"))
            if retry:
                continue
            kept_map[key] = value
        fsutil.write_json_atomic(path, kept_map)
        cleared += len(stored) - len(kept_map)
        kept += len(kept_map)
        per.append({"path": str(path), "cleared": len(stored) - len(kept_map),
                    "kept": len(kept_map)})
    files = [item["path"] for item in per]
    return {"cleared": cleared, "kept": kept,
            "path": files[0] if files else str(paths.install_root() / "reports" / "engine_model_families.json"),
            "files": files, "details": per, "code": ""}


def _fail(code: str, message: str, status: int = 400) -> web.Response:
    return web.json_response({"success": False, "code": code, "error": message}, status=status)



# ---------------- 清单结果的进程内缓存（首页卡片弹窗与模型页共用同一发扫描） ----------------
# 一次 `listing` = 引擎清单 + 逐行家族判定 + 家族汇总 + 911 行 JSON。
# 桌面端的真实用法是"连着开好几次弹窗"与"开弹窗时同时在打 /engine/manifest"，
# 每一次都全跑一遍 = 用户对着「读取模型家族与 LoRA 清单中…」干等（首扫另说，见下）。
# 键吃的是"会变的东西"：模型根、签名缓存文件指纹、引擎是否就绪、lite 位 ——
# 清签名 / 重扫 / 引擎就绪都立刻过期；写侧（重扫、取件补齐完成）另显式 `invalidate_listing`。
# 首扫那一发（引擎侧要逐发读 header）由 `asyncio.to_thread` 挪出事件循环 + 前端预热/非阻塞铺面板兜住。
LISTING_TTL = 30.0
LISTING_MEMO: dict = {}
LISTING_LOCK = threading.Lock()


def _listing_key(api, lite: bool) -> tuple:
    cache_stamp = []
    for p in _cache_candidates():
        try:
            cs = p.stat()
        except OSError:
            continue
        cache_stamp.append((str(p), int(cs.st_mtime_ns), int(cs.st_size)))
    return (str(paths.model_root()), bool(lite), tuple(cache_stamp), api is not None)


def listing_cached(api=None, lite: bool = False) -> dict:
    """`listing` 的带缓存版（路由只吃这一发）。返回的是**共享引用**：调用侧不许就地改。"""
    key = _listing_key(api, lite)
    now = time.monotonic()
    hit = LISTING_MEMO.get(key)
    if hit is not None and hit[0] > now:
        return hit[1]
    with LISTING_LOCK:
        hit = LISTING_MEMO.get(key)
        if hit is not None and hit[0] > time.monotonic():   # 双检：等锁期间别人扫完了
            return hit[1]
        payload = listing(api, lite=lite)
        if len(LISTING_MEMO) > 4:
            LISTING_MEMO.clear()
        LISTING_MEMO[key] = (time.monotonic() + LISTING_TTL, payload)
        return payload


def invalidate_listing() -> None:
    """写侧落盘后点名作废（清签名重扫 / 取件补齐完成）。"""
    LISTING_MEMO.clear()


routes = web.RouteTableDef()


@routes.get("/studio/models")
async def models_route(request: web.Request) -> web.Response:
    """模型库清单（家族 = 引擎签名）：引擎没就绪回一份空清单 + `engine_ready=false`。

    `?lite=1` = 参数面板/卡片弹窗那一份（见 `listing`）。整发扫描跑在**线程**里
    （`asyncio.to_thread`，与 canvas / media / llm 那批文件 IO 同一条口径）：
    它是同步的扫盘 + header 判定 + 911 行 JSON，挂在事件循环上会把同一时刻的 `/engine/manifest`
    与其余 UI 请求全堵住 —— 首屏一起卡就是这一条。
    """
    lite = str(request.query.get("lite", "")).lower() in ("1", "true", "yes")
    payload = await asyncio.to_thread(listing_cached, engine_api_of(request.app), lite)
    return web.json_response(payload)


@routes.get("/studio/models/gaps")
async def gaps_route(request: web.Request) -> web.Response:
    """缺口清单：引擎侧 catalog × 本机清单。引擎没就绪也回 —— 缺口扫描吃的是文件清单，不吃引擎。"""
    api = engine_api_of(request.app)
    payload = await asyncio.to_thread(lambda: model_catalog.scan(listing_cached(api, False)))
    return web.json_response(payload)


@routes.post("/studio/models/scan")
async def scan_route(request: web.Request) -> web.Response:
    """清家族签名 + 重扫：默认只清认不出的那些（全清要显式 `all=true`，全清会让已认出的签名重跑）。

    这一发是全平台**唯一**能改变「引擎认不认这些权重」的入口 —— 手动家族规则整层已删，
    要让引擎认得新的权重得在引擎侧补家族签名（`neolab/families/*.py`），改规则这条路不再存在。
    """
    raw = await request.text()
    try:
        body = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        body = {}
    all_entries = bool(isinstance(body, dict) and body.get("all"))
    cleared = clear_family_cache(all_entries=all_entries)
    if cleared.get("code"):
        return _fail(cleared["code"], cleared["message"], 409)
    invalidate_listing()
    api = engine_api_of(request.app)
    payload = await asyncio.to_thread(listing_cached, api, False)
    return web.json_response({"success": True, "cleared": cleared["cleared"],
                              "kept": cleared["kept"], "all": all_entries,
                              "listing": payload})
