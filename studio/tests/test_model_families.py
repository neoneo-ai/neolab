"""M16 模型库家族判据（2026-12-03 收口）：家族 = 引擎签名一条腿 / 失败码 / 主模型口径 / 签名缓存。

手动规则那一层（目录 / 名称 / 单文件规则、`auto` 开关、`data/configs/model_families.json`）
整层删除：规则只给权重换家名，改不动引擎的闸门 —— 签名认不出的那批配什么规则都照样显式
`family_unsupported`。本文件钉的就是"只剩一条腿"：签名认得出才算家，认不出（含 `n/a`）落
「未分类」并带失败码。

口径与 tests/test_studio_api.py 一致：自建 aiohttp 测试服 + aiohttp 客户端，
数据根与模型根钉进 tmp_path，不碰开发机的真实模型根。
"""
import asyncio
import json
from pathlib import Path

import aiohttp
from aiohttp import web

from neostudio import model_families as mf
from neostudio import paths, service
from neostudio.engine_link import EngineHandle

TOKEN = "c" * 64

MANIFEST = {"version": "1.1", "families": {
    "krea2": {"display": "Krea2", "media": "image", "capabilities": {"t2i": True}},
    "qwen21": {"display": "Qwen Image 2.1", "media": "image", "capabilities": {"t2i": True}},
}}

# (相对路径, 角色, header 签名认出的家族)
DISK = [
    ("diffusion_models/Krea2/krea2_turbo_nvfp4.safetensors", "dit", "krea2"),
    ("diffusion_models/Krea2/NVFP4/ultra_v15_nvfp4.safetensors", "dit",
     "unsupported(family_unsupported)"),
    ("diffusion_models/WAN2.2/wan22Remix_i2vHigh_NVFP4.safetensors", "dit",
     "unsupported(family_unsupported)"),
    ("diffusion_models/Wanderlust/wanderlust_v1_int8.safetensors", "dit",
     "unsupported(family_unsupported)"),
    ("text_encoders/krea2_clip_l.safetensors", "te", "unsupported(family_unsupported)"),
    ("loras/krea2/my_lora.safetensors", "lora", "n/a"),
    # 引擎的 LoRA header 签名（`registry.lora_family`）：认得出的落家族名，认不出落显式失败串
    ("loras/QwenImage2.1/q21_face_lora.safetensors", "lora", "qwen21"),
    ("loras/QwenImage2512/q21_2512_lora.safetensors", "lora",
     "unsupported(lora_family_unsupported)"),
    ("vae/vae.pt", "vae", "unsupported(family_unsupported)"),
    # 视频 / 音频 VAE（H3 解剖）：认得出家族，靠形状 kind 区分，文件名不算理由
    ("vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae", "minimax_h3"),
    ("vae/minimax_h3_audio_vae_fp32.safetensors", "audio_vae", "minimax_h3"),
    # 真机那一发：`qwen21|qwen` 这条名称规则把 QwenImage2512 全收进 qwen21，引擎逐条认不出
    ("loras/QwenImage2512/qwen_image_2512_fp8.safetensors", "controlnet",
     "unsupported(family_unsupported)"),
]


# header 判出来的码制形态（引擎 `registry.quant_form_of` 那一发）：文件名 hint 与事实可以不吻合
QUANT_FORM = {
    "diffusion_models/Krea2/krea2_turbo_nvfp4.safetensors": "nvfp4",
    "diffusion_models/Krea2/NVFP4/ultra_v15_nvfp4.safetensors": "nvfp4",
    "diffusion_models/WAN2.2/wan22Remix_i2vHigh_NVFP4.safetensors": "nvfp4",
    "diffusion_models/Wanderlust/wanderlust_v1_int8.safetensors": "plain",
    "diffusion_models/QwenImage2512/qwen_image_2512_fp8.safetensors": "fp8",
}

# VAE 的形状 kind（引擎 `registry.vae_kind_of` 那一发）：image / video / audio；
# 认不出 / 非 VAE 角色 = 空串。视频 / 音频两格的候选与徽标只吃这一枚
VAE_KIND = {
    "vae/minimax_h3_video_vae_int8_convrot.safetensors": "video",
    "vae/minimax_h3_audio_vae_fp32.safetensors": "audio",
}


class FakeAPI:
    def manifest(self):
        return json.loads(json.dumps(MANIFEST))

    def models(self):
        root = str(paths.model_root()) + "/"
        return [{"name": rel.rsplit("/", 1)[-1], "path": root + rel, "role": role,
                 "engine_family": fam,
                 "quant": ("nvfp4" if "nvfp4" in rel else
                           "int8" if "int8" in rel else "plain"),
                 "quant_form": QUANT_FORM.get(rel, ""),
                 "vae_kind": VAE_KIND.get(rel, ""),
                 "size_gb": 6.5}
                for rel, role, fam in DISK]


def _data(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    monkeypatch.setenv("NEO_MODEL_ROOT", str(tmp_path / "models"))
    paths.reset_path_cache()
    paths.ensure_dirs()
    root = paths.model_root()
    for rel, _role, _fam in DISK:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x" * (60 * 1024 * 1024))   # 过体量下限 50MB
    return tmp_path


def _row(rows, name):
    return next(r for r in rows if r["name"] == name)


# ---------------------------------------------------------------------------
# 优先级：手动文件 > 手动目录 > 名称 > 元信息 > 未分类
# ---------------------------------------------------------------------------

def test_family_is_signature_only(tmp_path, monkeypatch):
    """家族只有签名这一条腿：目录名、文件名、单文件都不再给权重安家。"""
    _data(tmp_path, monkeypatch)
    rows = mf.listing(FakeAPI())["models"]

    turbo = _row(rows, "krea2_turbo_nvfp4.safetensors")
    assert (turbo["family"], turbo["family_source"]) == ("krea2", mf.SOURCE_ENGINE), turbo

    # 目录名与文件名都不算理由：`WAN2.2/` 里的 DiT 不会因目录叫 WAN2.2 落进 "wan22"
    wan = _row(rows, "wan22Remix_i2vHigh_NVFP4.safetensors")
    assert (wan["family"], wan["family_source"], wan["fail_code"]) == \
        (mf.UNCLASSIFIED, mf.SOURCE_NONE, "family_unsupported"), wan
    wander = _row(rows, "wanderlust_v1_int8.safetensors")
    assert wander["family"] == mf.UNCLASSIFIED, wander
    assert _row(rows, "q21_2512_lora.safetensors")["fail_code"] == "lora_family_unsupported"

    # 规则层删除 = 模块里没有那几条写侧，也不读那个配置文件
    for gone in ("save_rules", "load_rules", "normalize_rules", "classify",
                 "dir_tree", "seed_rules", "family_pattern", "RuleError", "_rules_file"):
        assert not hasattr(mf, gone), f"规则层的 {gone} 还留在模块里"


def test_fail_codes_are_counted(tmp_path, monkeypatch):
    """认不出的那一堆按码分开数：LoRA 签名零命中与容器读不动是两件不同的事。"""
    _data(tmp_path, monkeypatch)
    payload = mf.listing(GGUF_API())
    assert payload["fail_codes"].get("lora_family_unsupported") == 1, payload["fail_codes"]
    assert payload["fail_codes"].get("family_unsupported") == 7, payload["fail_codes"]
    assert payload["fail_codes"].get("container_unreadable") == 1, payload["fail_codes"]
    assert payload["identified"] + payload["unrecognized"] == payload["total"], payload
    assert mf.fail_code("n/a") == "", "没有家族 ≠ 失败：`n/a` 不产码"
    assert mf.fail_code("krea2") == ""
    assert mf.fail_code("unsupported(lora_family_ambiguous)") == "lora_family_ambiguous"


def test_meta_placeholder_is_not_a_family(tmp_path, monkeypatch):
    """引擎的 `n/a` 不是家族名：真机 F:\\models 第一发就撞上 —— 724 行挂在一张叫 `n/a` 的卡上。"""
    _data(tmp_path, monkeypatch)
    assert mf._meta_family("n/a") == ""
    assert mf._meta_family("N/A") == ""
    assert mf._meta_family("unsupported(family_unsupported)") == ""
    assert mf._meta_family("") == ""
    assert mf._meta_family("KREA2") == "krea2"

    rows = mf.listing(FakeAPI())["models"]
    lora = _row(rows, "my_lora.safetensors")          # DISK 里 engine_family == "n/a"
    assert (lora["family"], lora["family_source"]) == (mf.UNCLASSIFIED, "none"), lora
    assert "n/a" not in [f["family"] for f in mf.listing(FakeAPI())["families"]]


def test_main_is_all_dit(tmp_path, monkeypatch):
    """主模型口径 = 引擎角色：`role == "dit"` 全部进主模型，没有第二套排除开关。"""
    _data(tmp_path, monkeypatch)
    payload = mf.listing(FakeAPI())
    assert payload["main_count"] == 4, payload["main_count"]
    for row in payload["models"]:
        assert row["main"] == (row["role"] == "dit"), row
    assert payload["roles"].get("te") == 1 and payload["roles"].get("lora") == 3
    # 引擎认不出的 DiT 也在主模型里：靠行上的「引擎认不出」徽标说真相，不靠藏起来
    assert _row(payload["models"], "ultra_v15_nvfp4.safetensors")["main"] is True
    assert _row(payload["models"], "ultra_v15_nvfp4.safetensors")["supported"] is False


def test_supported_flag_follows_manifest(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)
    rows = mf.listing(FakeAPI())["models"]
    assert _row(rows, "krea2_turbo_nvfp4.safetensors")["supported"] is True
    assert _row(rows, "ultra_v15_nvfp4.safetensors")["supported"] is False
    fams = {f["family"]: f for f in mf.listing(FakeAPI())["families"]}
    assert fams["krea2"]["supported"] is True
    assert fams["krea2"]["count"] >= 1 and fams["krea2"]["main_count"] >= 1


def test_lora_engine_family_is_the_filter_source(tmp_path, monkeypatch):
    """LoRA 的家族事实 = 引擎的 header 键签名（`registry.lora_family`），且只有这一条来源。

    认出来的落家族名，认不出落 `unsupported(lora_family_unsupported)` —— 前端 LoRA 下拉按
    这一串过滤。真机那 254 条就是这一码：它们在库里就是「未分类」，没有任何规则能把它们
    送进 `qwen21` 的候选（那条路 2026-12-03 删了）。
    """
    _data(tmp_path, monkeypatch)
    rows = mf.listing(FakeAPI())["models"]

    signed = _row(rows, "q21_face_lora.safetensors")
    assert (signed["engine_family"], signed["supported"]) == ("qwen21", True), signed
    assert (signed["family"], signed["family_source"]) == ("qwen21", mf.SOURCE_ENGINE), signed

    unsigned = _row(rows, "q21_2512_lora.safetensors")
    assert unsigned["engine_family"] == "unsupported(lora_family_unsupported)", unsigned
    assert unsigned["supported"] is False, unsigned
    assert (unsigned["family"], unsigned["family_source"], unsigned["fail_code"]) == \
        (mf.UNCLASSIFIED, mf.SOURCE_NONE, "lora_family_unsupported"), unsigned
    assert not mf._engine_member(unsigned), "签名没认出来就不算验收：LoRA 下拉不吃这一条"


def test_vae_kind_passes_through(tmp_path, monkeypatch):
    """VAE 的形状 kind（引擎 `registry.vae_kind_of`）透传到清单里：视频 / 音频两格的候选与徽标
    都靠这一枚区分，不靠文件名。"""
    _data(tmp_path, monkeypatch)
    rows = mf.listing(FakeAPI())["models"]

    video = _row(rows, "minimax_h3_video_vae_int8_convrot.safetensors")
    assert (video["role"], video["engine_family"], video["vae_kind"]) == ("vae", "minimax_h3", "video"), video
    audio = _row(rows, "minimax_h3_audio_vae_fp32.safetensors")
    assert (audio["role"], audio["engine_family"], audio["vae_kind"]) == ("audio_vae", "minimax_h3", "audio"), audio

    # 认不出 / 非 VAE 行的 kind = 空串（与引擎口径一致：kind 是形状事实，不是文件名 hint）
    image = _row(rows, "vae.pt")
    assert image["engine_family"] == "unsupported(family_unsupported)", image
    assert image["vae_kind"] == "", image
    te = _row(rows, "krea2_clip_l.safetensors")
    assert te["vae_kind"] == "", te


def test_family_verified_counts_only_engine_signature(tmp_path, monkeypatch):
    """验收数只数签名认出来的条：签名家整家算验收，「未分类」永远 0 条。

    旧口径是「名称规则把 `QwenImage2512` 全收进 `qwen21`，卡上报 已验收 1/3」—— 规则层删除后
    不再有这种事：签名认不出的根本进不了那一家，于是卡上的比值退化成一个真数。
    """
    _data(tmp_path, monkeypatch)
    fams = {f["family"]: f for f in mf.listing(FakeAPI())["families"]}

    qwen = fams["qwen21"]
    assert (qwen["count"], qwen["verified_count"], qwen["supported"]) == (1, 1, True), qwen
    krea = fams["krea2"]
    assert (krea["count"], krea["verified_count"], krea["supported"]) == (1, 1, True), krea
    assert krea["sources"] == {mf.SOURCE_ENGINE: 1}, krea

    unfam = fams[mf.UNCLASSIFIED]
    assert unfam["verified_count"] == 0 and unfam["supported"] is False, unfam
    assert unfam["sources"] == {mf.SOURCE_NONE: unfam["count"]}, unfam
    assert unfam["fail_codes"].get("family_unsupported") == 6, unfam
    assert unfam["fail_codes"].get("lora_family_unsupported") == 1, unfam


# ---------------------------------------------------------------------------
# 路由：/studio/models · /studio/models/scan · 规则写侧显式不认 · 引擎没就绪
# ---------------------------------------------------------------------------

def _app(api=None):
    return service.build_app(EngineHandle(
        api=api, unavailable=None if api else
        {"code": "engine_unavailable", "message": "测试：引擎未启动"}), token=TOKEN, dist=None)


def _run(app, body):
    asyncio.run(_with_server(app, body))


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


def test_routes(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(session, base):
        async with session.get(f"{base}/studio/models") as resp:
            assert resp.status == 200
            data = await resp.json()
        assert data["engine_ready"] is True and data["total"] == len(DISK), data["total"]
        assert data["model_root"].endswith("models")
        assert "rules" not in data and "dirs" not in data and "tags" not in data, "规则表与目录树已退场"
        assert data["sources"] == {mf.SOURCE_ENGINE: 4, mf.SOURCE_NONE: 8}, data["sources"]
        assert data["identified"] == 4 and data["unrecognized"] == 8, data

        wan = _row(data["models"], "wan22Remix_i2vHigh_NVFP4.safetensors")
        assert (wan["family"], wan["display"], wan["family_source"], wan["tags"]) == \
            (mf.UNCLASSIFIED, mf.UNCLASSIFIED, mf.SOURCE_NONE, []), wan

        # 规则写侧路由显式不认：旧前端带着这条打过来要拿到状态码，不是沉默的 200
        async with session.post(f"{base}/studio/models/rules", json={
                "kind": "dirs", "rule": {"path": "diffusion_models/WAN2.2", "family": "wan22"}}) as resp:
            assert resp.status in (404, 405), resp.status

    _run(_app(FakeAPI()), body)


def test_rules_route_is_gone_and_scan_route_survives(tmp_path, monkeypatch):
    """清签名重扫这条路由是唯一的写侧；`op: seed`（按引擎家族生成名称规则）整条没了。"""
    _data(tmp_path, monkeypatch)
    monkeypatch.setattr(mf, "clear_family_cache",
                        lambda root=None, all_entries=False: {"cleared": 2, "kept": 3, "code": ""})

    async def body(session, base):
        async with session.post(f"{base}/studio/models/scan", json={"all": True}) as resp:
            assert resp.status == 200
            data = await resp.json()
        assert data["cleared"] == 2 and data["kept"] == 3 and data["all"] is True, data
        assert "families" in data["listing"] and "fail_codes" in data["listing"], data["listing"].keys()

    _run(_app(FakeAPI()), body)


def test_scan_route_reports_engine_import_failure(tmp_path, monkeypatch):
    """引擎 import 不成 → 显式 `engine_import_failed` + 409，不假装清了。"""
    _data(tmp_path, monkeypatch)
    monkeypatch.setattr(mf, "clear_family_cache", lambda root=None, all_entries=False: {
        "cleared": 0, "kept": 0, "code": "engine_import_failed", "message": "ModuleNotFoundError: neolab"})

    async def body(session, base):
        async with session.post(f"{base}/studio/models/scan", json={}) as resp:
            assert resp.status == 409
            data = await resp.json()
        assert data["code"] == "engine_import_failed" and data["success"] is False, data

    _run(_app(FakeAPI()), body)


def test_clear_family_cache_keeps_identified(tmp_path, monkeypatch):
    """重扫默认只清认不出的那些：已认出的签名是全量扫 header 才落下的，全清会让家族分组抖。

    真机口径：一发全清把 26 张 krea2 扫成 9 张 krea2 + 17 张 minimax_h3 —— 引擎的签名缓存
    不是「随时可重跑」的派生数据，清它必须按值挑。
    """
    import sys
    import types

    cache = tmp_path / "engine_model_families.json"
    cache.write_text(json.dumps({
        r"F:/models/diffusion_models/a.safetensors": "krea2",
        r"F:/models/diffusion_models/b.safetensors": "unsupported(family_unsupported)",
        r"G:/other/c.safetensors": "unsupported(family_unsupported)",
    }), encoding="utf-8")
    stub = types.SimpleNamespace(FAMILY_CACHE=cache)
    pkg = types.ModuleType("neolab.engine")
    pkg.registry = stub
    monkeypatch.setitem(sys.modules, "neolab", types.ModuleType("neolab"))
    monkeypatch.setitem(sys.modules, "neolab.engine", pkg)
    monkeypatch.setitem(sys.modules, "neolab.engine.registry", stub)
    monkeypatch.setattr(paths, "model_root", lambda: Path(r"F:/models"))
    monkeypatch.setattr(mf, "_cache_candidates", lambda: [cache])

    res = mf.clear_family_cache()
    assert (res["cleared"], res["kept"], res["code"]) == (1, 2, ""), res
    left = json.loads(cache.read_text(encoding="utf-8"))
    assert left == {r"F:/models/diffusion_models/a.safetensors": "krea2",
                    r"G:/other/c.safetensors": "unsupported(family_unsupported)"}, left

    res = mf.clear_family_cache(all_entries=True)
    assert (res["cleared"], res["kept"]) == (1, 1), res
    assert json.loads(cache.read_text(encoding="utf-8")) == \
        {r"G:/other/c.safetensors": "unsupported(family_unsupported)"}


def test_clear_family_cache_covers_every_root(tmp_path, monkeypatch):
    """签名缓存是**多根**的：清了服务端不读的那一份 = 重扫了但什么都没变。

    `registry.FAMILY_CACHE` 是相对路径（跟进程 CWD 说话），真机同时存在 Neo-Studio 根与
    引擎仓库根两份（`docs/engine_api.md` 的三根坑）。旧实现只动 import 侧那一份，
    桌面端/服务端各自清到自己才有效 —— 这一条钉"逐份清 + 绝对路径去重 + 逐份明细"。
    """
    import sys
    import types

    cwd_root = tmp_path / "cwd"
    lab_root = tmp_path / "lab"
    install_root = tmp_path / "install"
    data_root = tmp_path / "data"
    payload = json.dumps({r"F:/models/diffusion_models/a.safetensors": "krea2",
                          r"F:/models/diffusion_models/b.safetensors": "unsupported(family_unsupported)"})
    # 桌面端那条链的权威落点：<数据根>/cache/（引擎读 NEO_ENGINE_CACHE 写的就是这一发）
    (data_root / "cache").mkdir(parents=True)
    (data_root / "cache" / "engine_model_families.json").write_text(payload, encoding="utf-8")
    for base in (cwd_root, lab_root):
        (base / "reports").mkdir(parents=True)
        (base / "reports" / "engine_model_families.json").write_text(payload, encoding="utf-8")
    stub = types.SimpleNamespace(FAMILY_CACHE=cwd_root / "reports" / "engine_model_families.json")
    pkg = types.ModuleType("neolab.engine")
    pkg.registry = stub
    monkeypatch.setitem(sys.modules, "neolab", types.ModuleType("neolab"))
    monkeypatch.setitem(sys.modules, "neolab.engine", pkg)
    monkeypatch.setitem(sys.modules, "neolab.engine.registry", stub)
    monkeypatch.setattr(paths, "model_root", lambda: Path(r"F:/models"))
    monkeypatch.setattr(paths, "data_dir", lambda: data_root)
    monkeypatch.setattr(paths, "install_root", lambda: install_root)
    monkeypatch.setattr(paths, "engine_lab_root", lambda: lab_root)
    monkeypatch.chdir(cwd_root)

    assert paths.family_cache_path() in mf._cache_candidates(), \
        "数据根 cache 那份不在候选里 = 重扫了但什么都没变"
    res = mf.clear_family_cache()
    assert res["code"] == "" and res["cleared"] == 3, res
    files = sorted(Path(f).resolve() for f in res["files"])
    assert files == sorted([(cwd_root / "reports" / "engine_model_families.json").resolve(),
                            (data_root / "cache" / "engine_model_families.json").resolve(),
                            (lab_root / "reports" / "engine_model_families.json").resolve()]), res["files"]
    for f in res["files"]:
        assert json.loads(Path(f).read_text(encoding="utf-8")) == \
            {r"F:/models/diffusion_models/a.safetensors": "krea2"}, f
    # 逐份明细：清了哪几份、各清掉几条（「重扫了但什么都没变」要能在返回里看出来）
    assert sum(d["cleared"] for d in res["details"]) == 3
    assert all(d["kept"] == 1 for d in res["details"]), res["details"]


def test_routes_engine_offline(tmp_path, monkeypatch):
    """引擎没就绪：回一份空清单 + `engine_ready=false`，不 503、不假装有模型（也没有规则可配）。"""
    _data(tmp_path, monkeypatch)

    async def body(session, base):
        async with session.get(f"{base}/studio/models") as resp:
            assert resp.status == 200
            data = await resp.json()
        assert data["engine_ready"] is False and data["models"] == [] and data["total"] == 0
        assert data["identified"] == 0 and data["unrecognized"] == 0 and data["fail_codes"] == {}
        assert "rules" not in data and "dirs" not in data

    _run(_app(None), body)


# ---------------------------------------------------------------------------
# 码制形态：header 判出来的事实（文件名那串只是 hint）
# ---------------------------------------------------------------------------

def test_quant_form_passes_through_and_counts(tmp_path, monkeypatch):
    """行上的 `quant_form` 原样来自引擎行；`quant_forms` 是它的计数，与文件名 hint 的 `quants` 分开。"""
    _data(tmp_path, monkeypatch)
    payload = mf.listing(FakeAPI())
    row = _row(payload["models"], "wanderlust_v1_int8.safetensors")
    assert (row["quant"], row["quant_form"]) == ("int8", "plain")   # 文件名写着 int8，header 是 plain
    nv = _row(payload["models"], "krea2_turbo_nvfp4.safetensors")
    assert (nv["quant"], nv["quant_form"]) == ("nvfp4", "nvfp4")
    assert payload["quant_forms"]["nvfp4"] == 3, payload["quant_forms"]
    assert payload["quant_forms"]["plain"] == 1, payload["quant_forms"]
    assert payload["quants"]["int8"] >= 1, payload["quants"]


def test_quant_form_missing_is_empty_string(tmp_path, monkeypatch):
    """引擎没给形态（TE / LoRA / 非 DiT）就是空串：前端拿它兜回文件名 hint，不编造事实。"""
    _data(tmp_path, monkeypatch)
    rows = mf.listing(FakeAPI())["models"]
    assert _row(rows, "krea2_clip_l.safetensors")["quant_form"] == ""
    assert _row(rows, "my_lora.safetensors")["quant_form"] == ""


def test_verified_count_counts_repacked_files(tmp_path, monkeypatch):
    """引擎签名认得出的 repack 一样算验收：验收数跟着 header 签名走，不看文件名与目录。"""
    _data(tmp_path, monkeypatch)
    fams = {f["family"]: f for f in mf.listing(H3_API())["families"]}
    h3 = fams["minimax_h3"]
    # 七发 H3 签名家（int4 / w4a8 / nvfp4 / quantfunc / 裸签名 + 视频与音频 VAE）整家算验收；
    # 同一目录里那发签名是 krea2 的混种落 krea2，不掺进 minimax_h3
    assert h3["verified_count"] == h3["count"] == 7, h3
    assert h3["main_count"] == 5, h3
    assert h3["supported"] is True, h3
    assert _row(mf.listing(H3_API())["models"],
                "moodyKrea2Mix_v70_nvfp4.safetensors")["family"] == "krea2"


# ---------------------------------------------------------------------------
# GGUF：角色由目录定，不由扩展名定（引擎 `quant/model_index.classify` 的口径）
# ---------------------------------------------------------------------------

class GGUF_API(FakeAPI):
    """引擎行里多了 GGUF 那几发（真机 `F:/models` 全库 26 发的形态）：
    扩展名不再抢角色 —— `diffusion_models/` 下的 GGUF 是 DiT，TE / LoRA 目录下的照旧。"""

    ROWS = [
        # 真机那一发：Q8_0 码制，引擎装载期重量化成 int8_convrot 直挂（stats.requant）
        ("diffusion_models/QwenImage2.1/qwen-image-2.1-Q8_0.gguf", "dit", "qwen21", "gguf_q8"),
        # 真机那一发：K-quant 码制，容器层显式拒绝 -> 家族签名读不动，清单必须活着
        ("diffusion_models/WAN2.1/wan2.1-i2v-14b-480p-Q6_K.gguf", "dit",
         "unsupported(container_unreadable)", ""),
        ("text_encoders/Qwen3.5-4B_Abliterated.f16.gguf", "te",
         "unsupported(family_unsupported)", "gguf_fp"),
        ("loras/QwenImage2.1/q21_style_lora.gguf", "lora", "n/a", ""),
    ]

    def models(self):
        root = str(paths.model_root()) + "/"
        rows = super().models()
        for rel, role, fam, form in self.ROWS:
            target = paths.model_root() / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x" * (60 * 1024 * 1024))
            rows.append({"name": rel.rsplit("/", 1)[-1], "path": root + rel, "role": role,
                         "engine_family": fam, "quant": "gguf", "quant_form": form, "size_gb": 6.5})
        return rows


class H3_API(FakeAPI):
    """引擎行里多了 MiniMaxH3 目录那几发（真机 `F:/models/diffusion_models/MiniMaxH3` 的码制面）：
    int4 / w4a8 / nvfp4 混合 / quantfunc 都是**目录里的 DiT**，形态由 header 说。"""

    ROWS = [
        ("diffusion_models/MiniMaxH3/minimax_h3_ref2va_int8_convrot.safetensors",
         "dit", "minimax_h3", "int8_convrot"),
        ("diffusion_models/MiniMaxH3/int4/MiniMax_H3_FL2VA_pruned_int4_convrot.safetensors",
         "dit", "minimax_h3", "convrot_w4a4"),
        ("diffusion_models/MiniMaxH3/int4/minimax_h3_fl2va_pruned_w4a8_mixed.safetensors",
         "dit", "minimax_h3", "w4a8_int8"),
        ("diffusion_models/MiniMaxH3/NVFP4/minimax_h3_fl2va_pruned_nvfp4_convrot_int8.safetensors",
         "dit", "minimax_h3", "nvfp4"),
        # quantfunc：家族签名认得出（骨架是 H3），码制没有装载路 —— 形态要说真话
        ("diffusion_models/MiniMaxH3/turbo/minimax_h3_ref2va_8steps_quantfunc_int4_r128.safetensors",
         "dit", "minimax_h3", "quantfunc"),
        # 放在 H3 目录里的 Krea2 混种：引擎签名是 krea2，目录规则归 minimax_h3 -> 不算验收
        ("diffusion_models/MiniMaxH3/NSW/moodyKrea2Mix_v70_nvfp4.safetensors",
         "dit", "krea2", "nvfp4"),
    ]

    def manifest(self):
        manifest = super().manifest()
        # 引擎侧 minimax_h3 家族在位（视频家族，请求档 int8/int4/nvfp4/bf16）：
        # `supported` 由引擎签名与家族词表共同决定，fixture 里得让这个词表真的包含它
        manifest["families"]["minimax_h3"] = {
            "display": "MiniMax H3", "media": "video",
            "capabilities": {"t2va": True, "video": True},
            "quant_formats": ["int8", "int4", "nvfp4", "bf16"]}
        return manifest

    def models(self):
        root = str(paths.model_root()) + "/"
        rows = super().models()
        for rel, role, fam, form in self.ROWS:
            target = paths.model_root() / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x" * (60 * 1024 * 1024))
            rows.append({"name": rel.rsplit("/", 1)[-1], "path": root + rel, "role": role,
                         "engine_family": fam, "quant": "int4", "quant_form": form,
                         "size_gb": 11.5})
        return rows


def test_minimaxh3_int4_forms_are_dits(tmp_path, monkeypatch):
    """MiniMaxH3 的 int4 / w4a8 / quantfunc 都是 DiT：形态由 header 报，主模型口径不变。"""
    _data(tmp_path, monkeypatch)
    payload = mf.listing(H3_API())
    rows = payload["models"]

    w4 = _row(rows, "MiniMax_H3_FL2VA_pruned_int4_convrot.safetensors")
    assert (w4["role"], w4["engine_family"], w4["quant_form"]) == \
        ("dit", "minimax_h3", "convrot_w4a4"), w4
    assert w4["main"] is True and w4["supported"] is True, w4

    w8 = _row(rows, "minimax_h3_fl2va_pruned_w4a8_mixed.safetensors")
    assert (w8["role"], w8["engine_family"], w8["quant_form"]) == \
        ("dit", "minimax_h3", "w4a8_int8"), w8
    assert w8["main"] is True and w8["supported"] is True, w8

    # quantfunc：签名认得出（supported True），形态要说"这发没有装载路"
    qf = _row(rows, "minimax_h3_ref2va_8steps_quantfunc_int4_r128.safetensors")
    assert (qf["role"], qf["engine_family"], qf["quant_form"]) == \
        ("dit", "minimax_h3", "quantfunc"), qf
    assert qf["main"] is True, qf

    # 目录里的 Krea2 混种：引擎签名是 krea2（不是 minimax_h3），主模型口径不变
    mix = _row(rows, "moodyKrea2Mix_v70_nvfp4.safetensors")
    assert (mix["role"], mix["engine_family"], mix["main"]) == ("dit", "krea2", True), mix

    assert payload["quant_forms"].get("convrot_w4a4") == 1, payload["quant_forms"]
    assert payload["quant_forms"].get("w4a8_int8") == 1, payload["quant_forms"]
    assert payload["quant_forms"].get("quantfunc") == 1, payload["quant_forms"]
    for row in rows:
        assert row["main"] == (row["role"] == "dit"), row


def test_gguf_role_is_directory_not_extension(tmp_path, monkeypatch):
    """`.gguf` 不许把 DiT 扫成 LLM：主模型口径 = `role == "dit"`，角色由目录定。"""
    _data(tmp_path, monkeypatch)
    payload = mf.listing(GGUF_API())
    rows = payload["models"]

    dit = _row(rows, "qwen-image-2.1-Q8_0.gguf")
    assert (dit["role"], dit["engine_family"], dit["quant_form"]) == \
        ("dit", "qwen21", "gguf_q8"), dit
    assert (dit["family"], dit["family_source"]) == ("qwen21", mf.SOURCE_ENGINE), dit
    assert dit["main"] is True and dit["supported"] is True, dit

    # K-quant：仍是主模型（目录说了算），但引擎认不出 -> 卡上不钉「已验收」
    kq = _row(rows, "wan2.1-i2v-14b-480p-Q6_K.gguf")
    assert kq["role"] == "dit" and kq["main"] is True, kq
    assert kq["supported"] is False and kq["quant_form"] == "", kq
    assert (kq["family"], kq["family_source"]) == (mf.UNCLASSIFIED, "none"), kq

    # 附属权重目录下的 GGUF 照旧是附属权重：TE 的形态是 gguf_fp，LoRA 没有形态
    te = _row(rows, "Qwen3.5-4B_Abliterated.f16.gguf")
    assert (te["role"], te["main"], te["quant_form"]) == ("te", False, "gguf_fp"), te
    lora = _row(rows, "q21_style_lora.gguf")
    assert (lora["role"], lora["main"], lora["quant_form"]) == ("lora", False, ""), lora

    # 主模型计数：DISK 的 4 发 DiT + GGUF 的 2 发
    assert payload["main_count"] == 6, payload["main_count"]
    assert payload["quant_forms"].get("gguf_q8") == 1, payload["quant_forms"]
    assert payload["quant_forms"].get("gguf_fp") == 1, payload["quant_forms"]
    for row in rows:
        assert row["main"] == (row["role"] == "dit"), row



