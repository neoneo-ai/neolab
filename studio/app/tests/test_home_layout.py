"""首页版式单测：自建卡的形状门，重点是「参数预设」那一份（首页卡的一份配置）。

口径（docs/home-cards.md）：
1. 预设是自建卡的一个字段（`target: "preset"` + `preset`），不是一枚应用——没有 apps/ 目录、没有清单；
2. 落点页只认 image / video，seed 的键名逐字照前端 GenParamSeed，超界显式不收（不夹逼）；
3. 预设收不下时**卡照留、预设照丢**——静默删掉用户排好的格子是最难查的一类坑；
4. 旧版式里的 recipe / skill / app 卡照读照存：一次保存不能把用户排好的卡清掉；
5. LoRA 颗数与强度、提示词长度截到顶；整份版式原子落在 data/configs/home_layout.json 一处。
"""
import asyncio
import json

from neostudio import home_layout, paths


def card(cid="c1", **over):
    base = {"id": cid, "section": "create", "title": "写实半身人像", "sub": "flux2 · 30 步",
            "icon": "image", "target": "preset", "value": "image", "url": "",
            "preset": {"page": "image", "seed": {"family": "flux2-32b-krea-k2", "steps": 30},
                       "prompt": "cinematic portrait"}}
    return {**base, **over}


def one(payload, cid="c1"):
    rows = home_layout.normalize_layout(payload)["custom"]
    return next((c for c in rows if c["id"] == cid), None)


# ---------- 落点类型：写门三种、读门照收旧版式 ----------

def test_custom_targets_holds_preset_and_legacy_app():
    assert "preset" in home_layout.CUSTOM_TARGETS
    # 旧落点留在读门里：从表里删掉等于一次保存把用户排好的卡丢掉
    for legacy in ("url", "recipe", "skill", "page", "app", "edit"):
        assert legacy in home_layout.CUSTOM_TARGETS


def test_legacy_app_card_survives_one_save():
    rows = home_layout.normalize_layout({"custom": [
        {"id": "old_app", "title": "旧版应用卡", "target": "app", "value": "a-outpaint-lab"},
        card(),
    ]})["custom"]
    assert [c["id"] for c in rows] == ["old_app", "c1"]
    assert one({"custom": [card()]})["preset"]["page"] == "image"


# ---------- 参数预设：形状门 ----------

def test_preset_accepts_a_pinned_seed():
    seed = {"family": "h3", "quant": "fp8", "width": 1344, "height": 768, "steps": 8,
            "cfg": 1.0, "seed": 12345, "sampler": "euler", "scheduler": "simple",
            "fps": 24, "frames": 113, "duration": 5, "tae": True, "audio": False,
            "keyframe_noise": 0.999, "upscale": 2, "negative": "blurry",
            "plato_key": "plato_keys/dual.safetensors",
            "step_cache": "tea", "step_cache_threshold": 0.15,
            "models": {"t2v": "m.safetensors"},
            "loras": [{"path": "lora.safetensors", "strength": 0.8}]}
    got = one({"custom": [card(preset={"page": "video", "seed": seed,
                                       "prompt": "一段\n多行\n提示词"})]})
    out = got["preset"]["seed"]
    assert got["preset"]["page"] == "video"
    assert out["family"] == "h3" and out["quant"] == "fp8"
    assert out["steps"] == 8 and out["width"] == 1344
    assert out["seed"] == 12345 and out["frames"] == 113
    assert out["plato_key"] == "plato_keys/dual.safetensors"
    assert out["step_cache"] == "tea" and out["step_cache_threshold"] == 0.15
    assert out["models"] == {"t2v": "m.safetensors"}
    assert out["loras"] == [{"path": "lora.safetensors", "strength": 0.8}]
    # 预填的提示词是一段话：换行留着（与 fsutil.text 唯一的分别）
    assert got["preset"]["prompt"] == "一段\n多行\n提示词"


def test_preset_lands_on_gen_pages_only():
    for page in ("canvas", "settings", "", None):
        got = one({"custom": [card(preset={"page": page, "seed": {"family": "f"}})]})
        assert "preset" not in got, f"落点页 {page} 不收：预设要落在一副吃得下它的参数面板上"
        assert got["title"] == "写实半身人像", "卡照留"


def test_empty_preset_is_dropped_and_card_kept():
    for seed in ({}, None, "nope", [], 0):
        got = one({"custom": [card(preset={"page": "image", "seed": seed})]})
        assert got is not None, "空预设不能把卡一起收掉"
        assert "preset" not in got


def test_out_of_range_number_is_rejected_not_clamped():
    # 超界的预设发出去必失败：显式不收，不静默改数（静默改数 = 按一个他没选过的参数出图）
    for seed in ({"steps": 5000}, {"width": 4096}, {"cfg": 99}, {"quant": "int4"}):
        got = one({"custom": [card(preset={"page": "image", "seed": seed})]})
        assert "preset" not in got, f"{seed} 不在能用的范围，整份预设不收"
        assert got["title"] == "写实半身人像"
    # 在范围内的照收，小数位按声明收掉
    got = one({"custom": [card(preset={"page": "image",
        "seed": {"cfg": 3.14159, "shift": 1.23456}})]})
    assert got["preset"]["seed"]["cfg"] == 3.14
    assert got["preset"]["seed"]["shift"] == 1.235


def test_lora_and_prompt_limits():
    loras = [{"path": f"l{i}.safetensors", "strength": 1} for i in range(home_layout.GEN_LORA_MAX + 3)]
    assert "preset" not in one({"custom": [card(preset={"page": "image",
                                                        "seed": {"family": "f", "loras": loras}})]})
    got = one({"custom": [card(preset={"page": "image", "seed": {
        "family": "f", "loras": [{"path": "a", "strength": 9}, {"path": "", "strength": 1},
                                 {"path": "b", "strength": "nope"}]}})]})
    assert got["preset"]["seed"]["loras"] == [{"path": "a", "strength": 2.0},
                                              {"path": "b", "strength": 1.0}]
    assert "preset" not in one({"custom": [card(preset={"page": "image",
        "seed": {"family": "f", "loras": "not-a-list"}})]})
    long = one({"custom": [card(preset={"page": "image", "seed": {"family": "f"},
        "prompt": "x" * (home_layout.GEN_PROMPT_MAX + 50)})]})
    assert len(long["preset"]["prompt"]) == home_layout.GEN_PROMPT_MAX


def test_models_slots_limit():
    models = {f"r{i}": f"m{i}.safetensors" for i in range(home_layout.GEN_MODELS_MAX + 2)}
    assert "preset" not in one({"custom": [card(preset={"page": "image", "seed": {"models": models}})]})
    got = one({"custom": [card(preset={"page": "image",
        "seed": {"models": {"t2v": "m.safetensors", "": "x"}}})]})
    assert got["preset"]["seed"]["models"] == {"t2v": "m.safetensors"}


def test_card_face_names_the_pinned_dit_file():
    """卡面那一行要说得出钉住的 DiT 模型名：名字长在 60 字以上，旧上限会把它剪尾——
    剪尾就等于「钉住了什么，卡面上没有」。上限与前端 PRESET_SUB_MAX 同值。"""
    sub = "RedCraft2-Krea2RedMix2.1-Int8-Convrot · int8 · 8 步 · 1024×1024"
    assert 60 < len(sub) <= home_layout._MAX_SUB, "上限要装得下一枚模型名（60 字收不下）"
    got = one({"custom": [card(sub=sub, preset={"page": "image", "seed": {
        "family": "krea2", "quant": "int8", "steps": 8,
        "models": {"dit": "RedCraft2-Krea2RedMix2.1-Int8-Convrot.safetensors"}}})]})
    assert got["sub"] == sub, "卡面那一行原样落盘，不被剪尾"
    assert got["preset"]["seed"]["models"]["dit"].endswith(".safetensors"), \
        "钉住的 DiT 文件名照收：卡面要说得出钉的是哪一颗权重"


def test_preset_only_on_preset_cards():
    # 外链卡带预设：不收（版式里不留一格没人吃的参数）
    got = one({"custom": [{"id": "u1", "title": "外链", "target": "url",
                          "url": "https://a.test",
                          "preset": {"page": "image", "seed": {"family": "f"}}}]}, "u1")
    assert "preset" not in got
    assert got["url"] == "https://a.test"


def test_edit_card_keeps_a_pinned_dit():
    """编辑模式卡钉的那一枚 DiT（开这一发用哪一家）照收：与预设卡同一道门，不养第二道。"""
    got = one({"custom": [card(target="edit", value="local",
                               preset={"page": "image", "seed": {"family": "z_image"}})]})
    assert got["target"] == "edit"
    assert got["preset"]["seed"]["family"] == "z_image"


def test_edit_card_drops_a_preset_it_cannot_land():
    """收不下的那一格清干净，卡照留——静默删用户排好的格子是最难查的一类坑。"""
    for preset in ({"page": "image", "seed": {}},
                   {"page": "canvas", "seed": {"family": "f"}},
                   "nope",
                   {"page": "image", "seed": {"family": "f", "steps": 99999}}):
        got = one({"custom": [card(target="edit", value="local", preset=preset)]})
        assert got["target"] == "edit", f"{preset} 收不下不能把卡一起收掉"
        assert "preset" not in got, f"{preset} 过不了预设门"


# ---------- 落盘：一处文件、读回来同形状 ----------

def test_preset_round_trip_through_the_layout_file():
    saved = home_layout.save_layout({"custom": [card()]})
    assert saved["custom"][0]["preset"]["seed"]["family"] == "flux2-32b-krea-k2"
    on_disk = json.loads((paths.configs_dir() / "home_layout.json").read_text(encoding="utf-8"))
    assert on_disk["custom"][0]["preset"]["page"] == "image"
    assert home_layout.get_layout()["custom"][0]["preset"]["seed"]["steps"] == 30
    many = [card(cid=f"c{i}") for i in range(home_layout._MAX_CUSTOM + 6)]
    assert len(home_layout.save_layout({"custom": many})["custom"]) == home_layout._MAX_CUSTOM


def test_reset_layout_clears_the_file():
    home_layout.save_layout({"custom": [card()]})
    assert home_layout.reset_layout()["custom"] == []
    assert home_layout.get_layout()["custom"] == []


# ---------- 路由：一条写口、没有应用那一层 ----------

import aiohttp  # noqa: E402
from aiohttp import web  # noqa: E402

from neostudio import service  # noqa: E402
from neostudio.engine_link import EngineHandle  # noqa: E402


def _run(body):
    async def _with_server():
        app = service.build_app(EngineHandle(api=None, unavailable=None),
                                token="a" * 64, dist=None)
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

    asyncio.run(_with_server())


def test_layout_routes_store_a_preset_card(tmp_path, monkeypatch):
    monkeypatch.delenv("NEO_STUDIO_DATA", raising=False)

    async def body(s, base):
        async with s.post(f"{base}/studio/home/layout", json={"custom": [card()]}) as r:
            assert r.status == 200
            saved = await r.json()
            assert saved["success"] is True
            assert saved["layout"]["custom"][0]["preset"]["seed"]["family"] == "flux2-32b-krea-k2"
        async with s.get(f"{base}/studio/home/layout") as r:
            got = (await r.json())["custom"][0]
            assert got["target"] == "preset" and got["value"] == "image"
            assert got["preset"]["prompt"] == "cinematic portrait"
        # 坏预设：200 + 卡照留 + 预设照丢（不给人一个 400 却不知道自己丢了什么）
        async with s.post(f"{base}/studio/home/layout", json={"custom": [
            card(preset={"page": "image", "seed": {"steps": 99999}})]}) as r:
            assert r.status == 200
            row = (await r.json())["layout"]["custom"][0]
            assert row["id"] == "c1" and "preset" not in row

    _run(body)


def test_apps_layer_is_gone(tmp_path, monkeypatch):
    """A 档应用清单拆干净：路由表里没有 /studio/apps*，/studio/info 里没有 apps_dir。

    读侧那一发只看路由表：SPA 的静态兜底会把 GET /studio/apps 答成 index.html（200），
    拿状态码当「路由不存在」的判据会把这条兜底读成应用层还在。"""
    monkeypatch.delenv("NEO_STUDIO_DATA", raising=False)
    app = service.build_app(EngineHandle(api=None, unavailable=None), token="a" * 64, dist=None)
    registered = [route.resource.canonical for route in app.router.routes()]
    assert not [p for p in registered if p.startswith("/studio/apps")], registered
    assert "/studio/home/layout" in registered
    # paths 那一层也不留应用目录的口
    for gone in ("apps_dir", "apps_custom_dir", "packaged_apps_presets_dir"):
        assert not hasattr(paths, gone), f"paths.{gone} 还留着"

    async def body(s, base):
        # 写侧那三条口一律不在（404，或被 SPA 静态兜底答成 405「只让 GET」——都不是应用层在说话）
        for path in ("/studio/apps", "/studio/apps/save", "/studio/apps/delete"):
            async with s.post(f"{base}{path}", json={}) as r:
                assert r.status in (404, 405), f"{path} 还挂着写侧路由（{r.status}）"
        async with s.get(f"{base}/studio/info") as r:
            info = await r.json()
            assert "apps_dir" not in info
        # 数据根里也不该长出 apps 目录
        assert not (paths.data_dir() / "apps").exists()

    _run(body)
