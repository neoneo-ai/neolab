"""模型库清单的 lite 口径、缓存与非阻塞读取（首页卡片弹窗「初始化很慢」的后端判据）。

背景（实测）：`/studio/models` 一发 = 引擎逐发 header 判定 + 逐行家族判定 + 911 行 JSON，
而且整发跑在 aiohttp 事件循环里 —— 桌面端首屏与 `/engine/manifest` 并发打它时，UI 的每个请求
都排在它后面（"读取模型家族与 LoRA 清单中…"干等）。
本文件钉五条：lite 只出挑候选要用的字段；同指纹命中不重扫；写侧（重扫 / 补齐落位）点名作废；
路由那一发跑在 executor 线程里；**家族只有引擎签名一条腿**（手动规则已删，认不出落「未分类」）。
"""
import asyncio
import time
from pathlib import Path

import aiohttp
from aiohttp import web
from neostudio import model_families, paths, service
from neostudio.engine_link import EngineHandle

LITE_FIELDS = set(model_families.LITE_KEYS)


class FakeApi:
    """最小引擎替身：`models()` 出几行清单，`manifest()` 出家族集（不碰 GPU、不 import 引擎）。"""

    def __init__(self, rows, families=("krea2",)):
        self._rows = rows
        self._families = list(families)

    def models(self):
        return [dict(r) for r in self._rows]

    def manifest(self):
        return {"families": {f: {} for f in self._families}}


def _row(rel="diffusion_models/a.safetensors", role="dit", engine_family="krea2",
         quant="int8", quant_form="int8_convrot", vae_kind="", size_gb=4.0):
    root = Path(str(paths.model_root()))
    return {"name": Path(rel).name, "path": str(root / rel), "role": role,
            "engine_family": engine_family, "vae_kind": vae_kind, "quant": quant,
            "quant_form": quant_form, "size_gb": size_gb}


def _rows():
    return [_row(), _row("diffusion_models/b.safetensors", quant="fp8", quant_form="fp8"),
            _row("text_encoders/te.safetensors", role="te", engine_family="krea2"),
            _row("loras/lora.safetensors", role="lora", engine_family="krea2", quant="plain",
                 quant_form="plain"),
            _row("vae/v.safetensors", role="vae", engine_family="krea2", quant="plain",
                 quant_form="plain", vae_kind="image", size_gb=0.25)]


def _counting(monkeypatch):
    """把 `listing` 换成计数器壳：命中 / 作废 / 过期各跑了几次一目了然。"""
    calls = {"n": 0}
    real = model_families.listing

    def wrapper(api=None, lite=False):
        calls["n"] += 1
        return real(api, lite=lite)
    monkeypatch.setattr(model_families, "listing", wrapper)
    model_families.invalidate_listing()
    return calls


def test_lite_payload_is_compact():
    """lite 只交挑候选要用的字段：目录树 / 家族汇总 / 计数 / 失败码都不在（弹窗不读）。"""
    data = model_families.listing(FakeApi(_rows()), lite=True)
    assert data["success"] is True and data["total"] == 5
    for key in ("dirs", "rules", "tags", "families", "roles", "quants", "quant_forms",
                "sources", "fail_codes", "identified", "unrecognized"):
        assert key not in data, f"lite 不该带 {key}"
    for row in data["models"]:
        assert set(row) <= LITE_FIELDS, "lite 行不许带全量字段"
    assert data["engine_families"] == ["krea2"]
    assert data["main_count"] == 2


def test_full_payload_is_signature_only():
    """全量口径：家族只有签名一条腿，认不出落「未分类」并带失败码。

    手动规则整层已删 —— 这里钉的就是"没有第三条腿"：`n/a`（LoRA / 附属位没有基模键）与
    `unsupported(...)`（签名零命中 / 容器读不动）一律进未分类，卡上给的是码，不是家名。
    """
    rows = _rows() + [
        _row("loras/wan_xl.safetensors", role="lora", engine_family="unsupported(lora_family_unsupported)"),
        _row("diffusion_models/flux.safetensors", engine_family="unsupported(family_unsupported)"),
        _row("diffusion_models/kquant.gguf", quant="q8", quant_form="",
             engine_family="unsupported(container_unreadable)"),
        _row("text_encoders/te2.safetensors", role="te", engine_family="n/a"),
    ]
    data = model_families.listing(FakeApi(rows))
    for key in ("families", "roles", "quants", "quant_forms", "sources", "fail_codes",
                "identified", "unrecognized", "models"):
        assert key in data, f"全量少了 {key}"
    for key in ("dirs", "rules", "tags"):
        assert key not in data, f"手动规则已删，全量不该再有 {key}"
    by_path = {Path(r["path"]).name: r for r in data["models"]}
    assert by_path["wan_xl.safetensors"]["family"] == model_families.UNCLASSIFIED
    assert by_path["wan_xl.safetensors"]["family_source"] == model_families.SOURCE_NONE
    assert by_path["wan_xl.safetensors"]["fail_code"] == "lora_family_unsupported"
    assert by_path["te2.safetensors"]["family"] == model_families.UNCLASSIFIED
    assert by_path["te2.safetensors"]["fail_code"] == ""      # `n/a` 不是失败码，是没家族
    assert data["fail_codes"].get("lora_family_unsupported") == 1
    assert data["fail_codes"].get("family_unsupported") == 1
    assert data["identified"] == 5 and data["unrecognized"] == 4
    krea2 = [f for f in data["families"] if f["family"] == "krea2"][0]
    assert krea2["verified_count"] == krea2["count"] == 5, "签名家：整家都算验收"
    unfam = [f for f in data["families"] if f["family"] == model_families.UNCLASSIFIED][0]
    assert unfam["verified_count"] == 0 and unfam["count"] == 4


def test_main_is_engine_role_only():
    """主模型口径 = 引擎角色（`dit`）：目录规则里那个排除开关随规则一起退了。"""
    data = model_families.listing(FakeApi(_rows()))
    assert data["main_count"] == 2
    assert all(r["main"] == (r["role"] == "dit") for r in data["models"])


def test_listing_cached_hits_within_key(tmp_path, monkeypatch):
    """同指纹第二次不重扫：连开卡片弹窗不再每次付一整发扫描。"""
    calls = _counting(monkeypatch)
    api = FakeApi(_rows())
    first = model_families.listing_cached(api, True)
    second = model_families.listing_cached(api, True)
    assert calls["n"] == 1, "命中缓存不该再扫"
    assert second is first, "命中的就是同一份 payload（调用侧只读）"


def test_listing_cached_separates_lite_and_full(tmp_path, monkeypatch):
    """lite 与全量各占一格：弹窗与模型页互不顶掉对方的缓存。"""
    calls = _counting(monkeypatch)
    api = FakeApi(_rows())
    lite = model_families.listing_cached(api, True)
    full = model_families.listing_cached(api, False)
    model_families.listing_cached(api, True)
    model_families.listing_cached(api, False)
    assert calls["n"] == 2, "lite 与全量各扫一次，互不顶掉"
    assert "families" not in lite and "families" in full


def test_listing_cached_invalidates_on_write(tmp_path, monkeypatch):
    """写侧点名作废：清签名重扫 / 补齐落位之后必须立刻看得见新分组。"""
    calls = _counting(monkeypatch)
    api = FakeApi(_rows())
    model_families.listing_cached(api, True)
    model_families.invalidate_listing()
    model_families.listing_cached(api, True)
    assert calls["n"] == 2, "作废后就要重扫"


def test_listing_cached_expires_by_ttl(tmp_path, monkeypatch):
    """TTL 到期就重扫：缓存不许把模型库冻成只读快照。"""
    calls = _counting(monkeypatch)
    monkeypatch.setattr(model_families, "LISTING_TTL", 0.0)
    api = FakeApi(_rows())
    model_families.listing_cached(api, True)
    model_families.listing_cached(api, True)
    assert calls["n"] == 2, "TTL 到点就要重扫"


def test_listing_cached_key_follows_cache_file_and_root(tmp_path, monkeypatch):
    """键吃"会变的东西"：签名缓存落盘、模型根换掉，缓存立刻不认。

    旧版这一发钉的是「规则文件指纹进键」—— 规则层删了，家族唯一的来源变成签名缓存，
    于是键必须吃缓存文件的指纹：重扫写完缓存，下一发就要看见新分组。
    """
    calls = _counting(monkeypatch)
    stamp_file = tmp_path / "engine_model_families.json"
    stamp_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(model_families, "_cache_candidates", lambda: [stamp_file])
    api = FakeApi(_rows())
    model_families.listing_cached(api, False)
    assert calls["n"] == 1
    model_families.listing_cached(api, False)
    assert calls["n"] == 1, "同指纹命中不重扫"
    stamp_file.write_text('{"k": "krea2"}', encoding="utf-8")
    model_families.listing_cached(api, False)
    assert calls["n"] == 2, "签名缓存写过了就要重扫"
    monkeypatch.setenv("NEO_MODEL_ROOT", str(tmp_path / "另一个根"))
    paths.reset_path_cache()
    model_families.listing_cached(api, False)
    assert calls["n"] == 3, "换了模型根就要重扫"
    paths.reset_path_cache()


def test_routes_run_off_the_event_loop():
    """路由口径：整发扫描在独立线程里跑（挂在事件循环上 = 首屏一起卡）。"""
    import inspect
    for fn in (model_families.models_route, model_families.gaps_route, model_families.scan_route):
        src = inspect.getsource(fn)
        assert "asyncio.to_thread" in src, f"{fn.__name__} 没挪出事件循环"
    assert "listing(engine_api_of" not in inspect.getsource(model_families.models_route), \
        "路由要走带缓存的那一发"


def _app(api=None):
    return service.build_app(EngineHandle(api=api), token="a" * 64)


async def _with_server(app, body):
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    try:
        async with aiohttp.ClientSession() as session:
            await body(session, f"http://127.0.0.1:{port}")
    finally:
        await runner.cleanup()


def test_models_route_lite_and_full_over_http():
    """HTTP 口径：`?lite=1` 出紧凑形状，不带参数出全量（旧前端不受影响）。"""
    async def body(session, base):
        async with session.get(f"{base}/studio/models?lite=1") as r:
            assert r.status == 200
            lite = await r.json()
        assert lite["engine_ready"] is True
        assert "families" not in lite and "fail_codes" not in lite
        assert len(lite["models"]) == 5
        async with session.get(f"{base}/studio/models") as r:
            full = await r.json()
        assert "families" in full and "fail_codes" in full
        assert "rules" not in full and "dirs" not in full
        assert full["models"][0]["family"] == "krea2"
    asyncio.run(_with_server(_app(FakeApi(_rows())), body))


def test_scan_route_invalidate_cache_and_rules_route_gone(monkeypatch):
    """清签名重扫：HTTP 侧落盘后缓存必须作废（下一发就是新分组）；规则写侧路由已删。

    规则路由删了就要**显式不认**（404/405），不许悄悄吞一个 body 回 200 ——
    旧前端带着 `POST /studio/models/rules` 打过来时，沉默的成功比报错更难查。
    """
    # 清签名要吃引擎件（测试环境不 import 引擎）：这一发的判据是"清完要作废缓存"，不是清了几条
    monkeypatch.setattr(model_families, "clear_family_cache",
                        lambda root=None, all_entries=False: {"cleared": 3, "kept": 7, "code": ""})

    async def body(session, base):
        async with session.get(f"{base}/studio/models") as r:
            first = await r.json()
        assert all(m["family_source"] == "engine" for m in first["models"] if m["family"] != "未分类")
        async with session.post(f"{base}/studio/models/rules",
                                json={"op": "add", "kind": "dirs",
                                      "rule": {"path": "diffusion_models", "family": "dirfam"}}) as r:
            assert r.status in (404, 405), f"规则写侧路由要显式不认，实回 {r.status}"
        async with session.get(f"{base}/studio/models") as r:
            second = await r.json()
        assert not any(m["family"] == "dirfam" for m in second["models"]), "规则这一条腿已经没有了"
        async with session.post(f"{base}/studio/models/scan", json={}) as r:
            assert r.status == 200
            scanned = await r.json()
        assert scanned["success"] is True and scanned["cleared"] == 3
        assert "listing" in scanned and "families" in scanned["listing"]
    asyncio.run(_with_server(_app(FakeApi(_rows())), body))


def test_hub_completion_invalidates_listing(monkeypatch):
    """补齐落位 = 模型根多了一发：清单缓存必须点名作废（等 TTL 才看见 = 骗人）。"""
    calls = _counting(monkeypatch)
    model_families.listing_cached(FakeApi(_rows()), False)
    assert calls["n"] == 1
    from neostudio import model_hub
    st = {"state": "", "code": "", "error": "", "speed": 1.0, "updated": time.time()}
    model_hub._finish(st, "done", note="补齐落位")
    assert model_families.LISTING_MEMO == {}, "补齐落位要清空清单缓存"

