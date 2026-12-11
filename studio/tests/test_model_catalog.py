"""缺口清单判据：引擎侧 catalog（真源）的家族 id 吃内核那一形，扫描吃「文件名 + 目录 + 家族」三条闸门。

钉的是 `app/neostudio/model_catalog.py`（清单数据经 `paths.engine_src_root()` 解析到引擎仓库，
引擎仓库不在位时整文件跳过 —— 真源不在，判据无处可钉）：
1) 引擎侧清单读得出来、家族 id 不许造新的家（造出来的缺口永远补不上）；
2) 命中口径：文件名对 + 目录对 + 家族对，任一条不对就是缺（目录里的同名别家文件不算本机有）；
3) 备选文件名算命中并标 `alt`（低显存档顶正选档）；同一发命中多条时报最大的一发；
4) 汇总口径：必需项缺失 = 阻塞（首启向导据此自动进入），体积按缺的那几条累加；
5) 清单读不到 / 解析不了 = 显式报码，不装「没缺口」；
6) `GET /studio/models/gaps` 在引擎离线时也回（扫描吃的是文件清单）。
"""
import asyncio
import json
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

from neostudio import model_catalog as mc
from neostudio import paths, service
from neostudio.engine_link import EngineHandle

TOKEN = "0" * 64
# 内核 `families:ids()` 那一形（`neolab.families/__init__.py` 注册的五家）
KERNEL_FAMILIES = ["krea2", "minimax_h3", "moss", "qwen21", "z_image"]


@pytest.fixture(autouse=True)
def _pinned_dirs(tmp_path, monkeypatch):
    """安装目录与锚点都钉进 tmp（照 app/tests/conftest 那一发）：本文件的判据不碰真实 %APPDATA% 与安装目录。"""
    monkeypatch.setenv("NEO_STUDIO_INSTALL_DIR", str(tmp_path / "install"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    paths.reset_path_cache()
    yield tmp_path / "install"
    paths.reset_path_cache()


@pytest.fixture
def engine_catalog():
    """缺口清单真源：引擎仓库的 `catalog/models.json`（`mc.catalog_path()` 解析出来的那份）。

    引擎仓库不在位就整条跳过：清单住在引擎仓库里是迁移后的事实 —— 跳过比拿随包副本
    假装数据在强。gaps 路由那两条也吃这份守卫（路由的扫描默认读同一份真源）。
    """
    file = mc.catalog_path()
    if not file.is_file():
        pytest.skip(f"引擎仓库清单不在位（缺口清单真源）：{file}")
    cat = mc.load_catalog()
    assert cat["success"], cat
    return cat


def _row(name, dirn="", role="dit", family="", engine_family="n/a", size_gb=1.0, quant_form=""):
    rel = f"{dirn}/{name}" if dirn else name
    return {
        "name": name, "path": "F:/models/" + rel.replace("/", "\\"), "rel": rel, "dir": dirn,
        "role": role, "quant": "plain", "quant_form": quant_form, "vae_kind": "",
        "size_gb": size_gb, "engine_family": engine_family, "family": family,
        "display": family, "family_source": "meta" if engine_family not in ("n/a", "") else "none",
        "tags": [], "main": role == "dit",
        "supported": engine_family in KERNEL_FAMILIES,
    }


def _listing(rows, engine_families=tuple(KERNEL_FAMILIES)):
    return {"success": True, "model_root": "F:/models", "engine_ready": True, "rules": {},
            "models": rows, "families": [], "tags": {}, "roles": {}, "quants": {},
            "quant_forms": {}, "sources": {}, "dirs": [], "engine_families": list(engine_families),
            "main_count": sum(1 for r in rows if r["main"]), "total": len(rows)}


def _cat(*items):
    return {"success": True, "code": "", "path": "x", "version": 1, "warnings": [], "items": list(items)}


def _item(**over):
    base = {"id": "krea2/dit", "family": "krea2", "role": "dit", "kind": "main",
            "group": "core", "required": True, "category": "diffusion_models/Krea2",
            "files": ["krea2_turbo_int8_convrot.safetensors"],
            "alt_files": ["krea2_turbo_nvfp4.safetensors"], "size_gb": 12.6, "vram_gb": 12,
            "note": "", "sources": [{"source": "modelscope", "repo": "Comfy-Org/Krea-2", "path": ""},
                                    {"source": "huggingface", "repo": "Comfy-Org/Krea-2", "path": ""}]}
    return {**base, **over}


# ---------------------------------------------------------------------------
# 1. 引擎侧清单（真源）
# ---------------------------------------------------------------------------

def test_engine_catalog_loads_with_kernel_family_ids(engine_catalog):
    cat = engine_catalog
    assert cat["success"] is True and cat["code"] == "", cat
    assert cat["warnings"] == [], cat["warnings"]
    assert cat["items"], "引擎侧清单不能是空的"
    assert set(cat["families"]) <= set(KERNEL_FAMILIES), \
        f"清单里的家族 id 必须是内核认得出的那一形：{set(cat['families']) - set(KERNEL_FAMILIES)}"
    assert len({i["id"] for i in cat["items"]}) == len(cat["items"]), "条目 id 要唯一"
    for item in cat["items"]:
        assert item["role"] and item["kind"] and item["category"], item["id"]
        assert item["group"] in mc.GROUPS and item["files"], item["id"]
        assert {s["source"] for s in item["sources"]} == set(mc.SOURCES), \
            f"{item['id']} 必须双源（modelscope + huggingface）"
        for src in item["sources"]:
            assert not src["path"].startswith(("http://", "https://")), \
                f"{item['id']} 的 path 是仓库内相对路径，URL 由源侧构造"
            assert "sha256" in src and "size_bytes" in src, \
                f"{item['id']} 源条目要带校验字段（引擎清单 v2 口径）"
        assert item["size_gb"] > 0 and item["vram_gb"] > 0, item["id"]


def test_engine_catalog_covers_engine_defaults(engine_catalog):
    """内核 RoleSpec 的出厂档要在清单里（缺口面板要能补齐「内核默认那一发」）。"""
    index = {(i["family"], i["role"]): i for i in engine_catalog["items"]}
    defaults = {
        ("krea2", "dit"): "krea2_turbo_int8_convrot.safetensors",
        ("krea2", "te"): "qwen3vl_4b_fp8_scaled.safetensors",
        ("krea2", "vae"): "qwen_image_vae.safetensors",
        ("qwen21", "dit"): "qwen_image_2.1_int8_convrot.safetensors",
        ("qwen21", "te"): "qwen3vl_8b_int8_convrot.safetensors",
        ("qwen21", "vae"): "qwen_image_2.1_vae_bf16.safetensors",
        ("z_image", "dit"): "z_image_turbo_bf16.safetensors",
        ("z_image", "te"): "qwen_3_4b.safetensors",
        ("z_image", "vae"): "ae.safetensors",
        ("moss", "dit"): "moss_image_sft_int8_convrot.safetensors",
        ("moss", "te"): "qwen3.5_9b_int8_convrot.safetensors",
        ("moss", "vae"): "flux2-vae_small.safetensors",
        ("minimax_h3", "dit"): "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        ("minimax_h3", "te"): "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        ("minimax_h3", "video_vae"): "minimax_h3_video_vae_int8_convrot.safetensors",
        ("minimax_h3", "audio_vae"): "minimax_h3_audio_vae_fp32.safetensors",
    }
    for (family, role), filename in defaults.items():
        item = index.get((family, role))
        assert item is not None, f"清单缺 {family}/{role}"
        assert filename in item["files"] + item["alt_files"], \
            f"{family}/{role} 的出厂档 {filename} 不在清单里（内核 RoleSpec default 就是它）"

def test_engine_catalog_urls_match_live_repos(engine_catalog):
    """repo/path 逐条核过线上仓库（2026-08 实测：MS repo/files 文件树 + HF model API）。

    钉住两件事：① 有直链的条目，落位文件名（dest_name 优先、否则 path 末段）必须是清单认的文件名（不编造 URL）；
    ② 公开仓库确实有这一发的条目，仓库名 + 目录层级写死 —— 仓库改版要显式改清单，
       不能让链接悄悄烂掉（MS 走 master、HF 走 main 之外，路径层级就是仓库现状）。
    """
    cat = engine_catalog
    index = {(i["family"], i["role"]): i for i in cat["items"]}
    verified = {
        ("krea2", "dit"): ("Comfy-Org/Krea-2",
                                "diffusion_models/krea2_turbo_int8_convrot.safetensors"),
        ("krea2", "te"): ("Comfy-Org/Krea-2", "text_encoders/qwen3vl_4b_fp8_scaled.safetensors"),
        ("krea2", "vae"): ("Comfy-Org/Krea-2", "vae/qwen_image_vae.safetensors"),
        ("qwen21", "te"): ("Comfy-Org/Qwen3-VL", "text_encoders/qwen3vl_8b_int8_convrot.safetensors"),
        ("z_image", "dit"): ("Comfy-Org/z_image_turbo",
                                  "split_files/diffusion_models/z_image_turbo_bf16.safetensors"),
        ("z_image", "vae"): ("Comfy-Org/z_image", "split_files/vae/ae.safetensors"),
        ("moss", "te"): ("Comfy-Org/Qwen3.5", "text_encoders/qwen3.5_9b_int8_convrot.safetensors"),
        ("minimax_h3", "dit"): ("Comfy-Org/MiniMax-H3",
                                     "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        ("minimax_h3", "video_vae"): ("Comfy-Org/MiniMax-H3",
                                      "vae/minimax_h3_video_vae_int8_convrot.safetensors"),
    }
    for (family, role), (repo, path) in verified.items():
        item = index.get((family, role))
        assert item is not None, f"清单缺 {family}/{role}"
        src = next((s for s in item["sources"] if s["repo"] == repo.lower()), None)
        assert src is not None, f"{family}/{role} 缺 {repo} 这一源：{[s['repo'] for s in item['sources']]}"
        assert src["path"] == path, \
            f"{family}/{role} 在 {repo} 的直链漂了：{src['path']!r} != {path!r}"
    # 公开双源没这一发的引擎侧件：只留整仓浏览口，不许编直链
    browse_only = {("qwen21", "dit"), ("moss", "dit"),
                   ("minimax_h3", "tae"), ("minimax_h3", "upscaler")}
    for key in browse_only:
        item = index[key]
        assert all(not s["path"] for s in item["sources"]), \
            f"{key} 是引擎侧重打包件，公开仓库没有 → 必须是整仓浏览口（path 空）"
    # 目录角色条目豁免尾段落位规则：vdn_stage 记录的是官方发布目录原样（8 条源文件 =
    # 分支主文件 + config/adapter/spec 等配套溯源），路径与哈希逐条核过线上仓库（2026-12
    # MS/HF 两侧复核、八件大小逐字节一致）—— 记的是溯源与配套直链，不是「该角色落位的
    # 那一颗文件」。尾段规则防的是编造直链（落位名清单不认），目录角色本就没有单落位
    # 文件一说（files = 分支主文件，其余七件是官方目录配套），豁免不放松防编造初衷。
    for item in cat["items"]:
        if item["role"] == "vdn_stage":
            continue
        for src in item["sources"]:
            if src["path"]:
                tail = src.get("dest_name") or src["path"].split("/")[-1]
                assert tail in item["files"] + item["alt_files"], \
                    f"{item['id']} 的 {src['source']} 直链落位名 {tail!r} 不在清单认的文件名里"




# ---------------------------------------------------------------------------
# 2. 扫描口径
# ---------------------------------------------------------------------------

def test_scan_marks_missing_and_blocks_on_required():
    cat = _cat(_item(),
               _item(id="krea2/te", role="te", kind="te", category="text_encoders",
                     files=["qwen3vl_4b_fp8_scaled.safetensors"], alt_files=[], size_gb=4.9),
               _item(id="krea2/vae", role="vae", kind="vae", category="vae",
                     files=["qwen_image_vae.safetensors"], alt_files=[], size_gb=0.25,
                     required=False, group="extra"))
    listing = _listing([_row("krea2_turbo_nvfp4.safetensors", "diffusion_models/Krea2",
                             family="krea2", engine_family="krea2", size_gb=7.15, quant_form="nvfp4")])
    out = mc.scan(listing, cat)
    by_id = {i["id"]: i for i in out["items"]}
    assert by_id["krea2/dit"]["present"] is True
    assert by_id["krea2/dit"]["found"]["matched"] == "alt", "备选档顶正选档要标 alt"
    assert by_id["krea2/dit"]["found"]["size_gb"] == 7.15, "报的是本机那一发的真实体积"
    assert by_id["krea2/te"]["present"] is False
    fam = {f["family"]: f for f in out["families"]}["krea2"]
    assert fam["missing"] == 2 and fam["required_missing"] == 1, fam
    assert fam["blocking"] is True, "必需项缺 = 阻塞（首启向导据此自动进入）"
    assert out["missing_total"] == 2 and out["required_missing"] == 1
    assert out["missing_gb"] == round(4.9 + 0.25, 2), out["missing_gb"]


def test_scan_requires_the_directory_not_just_the_filename():
    """同名文件放在别家目录里不算本机有这一条：缺口面板给的是「该放哪一级」。"""
    cat = _cat(_item())
    wrong_dir = _listing([_row("krea2_turbo_int8_convrot.safetensors", "diffusion_models/Other",
                              family="krea2", engine_family="krea2")])
    assert mc.scan(wrong_dir, cat)["items"][0]["present"] is False
    right_dir = _listing([_row("krea2_turbo_int8_convrot.safetensors", "diffusion_models/Krea2",
                              family="krea2", engine_family="krea2")])
    got = mc.scan(right_dir, cat)["items"][0]
    assert got["present"] is True and got["found"]["matched"] == "exact"


def test_scan_family_gate_uses_dir_family_or_signature():
    """家族闸门：`family`（目录 / 名称规则归的）或 `engine_family`（签名认的）任一对上就算本机有。"""
    cat = _cat(_item())
    by_rule = _listing([_row("krea2_turbo_int8_convrot.safetensors", "diffusion_models/Krea2",
                            family="krea2", engine_family="unsupported(family_unsupported)")])
    assert mc.scan(by_rule, cat)["items"][0]["present"] is True
    other = _listing([_row("krea2_turbo_int8_convrot.safetensors", "diffusion_models/Krea2",
                          family="my-stuff", engine_family="unsupported(family_unsupported)")])
    assert mc.scan(other, cat)["items"][0]["present"] is False, \
        "目录规则把别家的东西归进「我的常用」，不能顶本家族缺口"
    off = mc.scan(_listing([], engine_families=()), cat)
    assert off["families"][0]["engine_family_ready"] is False, \
        "引擎不认这一家：缺口面板要说「内核不认」，不让人下载跑不起来的东西"


def test_scan_picks_the_largest_hit_for_one_item():
    cat = _cat(_item())
    listing = _listing([
        _row("krea2_turbo_int8_convrot.safetensors", "diffusion_models/Krea2",
             family="krea2", engine_family="krea2", size_gb=3.0),
        _row("krea2_turbo_int8_convrot.safetensors", "diffusion_models/Krea2",
             family="krea2", engine_family="krea2", size_gb=12.57),
    ])
    assert mc.scan(listing, cat)["items"][0]["found"]["size_gb"] == 12.57


def test_scan_reports_catalog_unavailable_not_no_gaps(tmp_path):
    missing = mc.scan(_listing([]), mc.load_catalog(tmp_path / "nope.json"))
    assert missing["success"] is False and missing["code"] == "catalog_missing"
    broken = tmp_path / "broken.json"
    broken.write_text("{ not json", encoding="utf-8")
    bad = mc.scan(_listing([]), mc.load_catalog(broken))
    assert bad["success"] is False and bad["code"] == "catalog_unreadable" and bad["warnings"]


def test_load_catalog_skips_bad_entries_with_warnings(tmp_path):
    file = tmp_path / "models.json"
    file.write_text(json.dumps({"version": 2, "items": [
        {"id": "ok", "family": "krea2", "role": "dit", "kind": "main",
         "category": "diffusion_models/Krea2", "files": ["a.safetensors"],
         "sources": [{"source": "modelscope", "repo": "Comfy-Org/Krea-2"}]},
        {"id": "no-files", "family": "krea2", "role": "te", "kind": "te", "category": "text_encoders",
         "files": [], "sources": [{"source": "huggingface", "repo": "x/y"}]},
        {"family": "krea2", "role": "vae", "category": "vae", "files": ["c.safetensors"],
         "sources": [{"source": "huggingface", "repo": "x/y"}]},
        {"id": "ok", "family": "krea2", "role": "vae", "kind": "vae", "category": "vae",
         "files": ["d.safetensors"], "sources": [{"source": "huggingface", "repo": "x/y"}]},
    ]}, ensure_ascii=False), encoding="utf-8")
    cat = mc.load_catalog(file)
    assert cat["success"] is True and cat["version"] == 2
    assert [i["id"] for i in cat["items"]] == ["ok"], cat["items"]
    assert len(cat["warnings"]) == 3, cat["warnings"]
    assert cat["items"][0]["sources"] == [
        {"source": "modelscope", "repo": "comfy-org/krea-2", "path": "", "sha256": "", "size_bytes": 0,
         "dest_name": ""},
    ], "源条目归一（repo 小写、path 去斜杠、校验字段缺省为空 / 0、dest_name 缺省空）"


def test_sources_accept_merged_mirror_list(tmp_path):
    """`source` 列表 = 同内容镜像合源：装载展开成逐源条目，与写两条逐字段一致（照引擎同口径）。"""
    file = tmp_path / "models.json"
    file.write_text(json.dumps({"version": 2, "items": [
        {"id": "merged", "family": "krea2", "role": "dit", "kind": "main",
         "category": "diffusion_models/Krea2", "files": ["a.safetensors"],
         "sources": [{"source": ["modelscope", "huggingface"], "repo": "Org/Repo",
                      "path": "d/a.safetensors", "sha256": "b" * 64, "size_bytes": 9,
                      "dest_name": "a.safetensors"}]},
    ]}, ensure_ascii=False), encoding="utf-8")
    cat = mc.load_catalog(file)
    assert cat["success"] and cat["warnings"] == []
    assert cat["items"][0]["sources"] == [
        {"source": "modelscope", "repo": "org/repo", "path": "d/a.safetensors",
         "sha256": "b" * 64, "size_bytes": 9, "dest_name": "a.safetensors"},
        {"source": "huggingface", "repo": "org/repo", "path": "d/a.safetensors",
         "sha256": "b" * 64, "size_bytes": 9, "dest_name": "a.safetensors"},
    ]


# ---------------------------------------------------------------------------
# 3. 双源形状与路由
# ---------------------------------------------------------------------------

def test_sources_shape_is_repo_and_relative_path(engine_catalog):
    """双源口径照参考端：同一 repo 在 ModelScope（resolve/master）与 HF（resolve/main）各解析一次。"""
    for item in engine_catalog["items"]:
        ms = next(s for s in item["sources"] if s["source"] == "modelscope")
        hf = next(s for s in item["sources"] if s["source"] == "huggingface")
        assert ms["repo"] == hf["repo"], f"{item['id']} 两个源要指同一仓库"
        assert not ms["path"].startswith("/") and ".." not in ms["path"].split("/"), \
            f"{item['id']} 的 path 是仓库内相对路径（越界形状直接拒）"


def _run(app, body):
    async def main():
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
    asyncio.run(main())


def _app(api=None):
    return service.build_app(EngineHandle(api=api, unavailable=None if api else
                                          {"code": "engine_unavailable", "message": "测试：引擎未启动"}),
                             token=TOKEN, dist=None)


def test_gaps_route_works_engine_offline(tmp_path, monkeypatch, engine_catalog):
    # engine_catalog 参数是守卫：引擎仓库不在位就整条跳过（gaps 路由的扫描读同一份真源）
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    monkeypatch.setenv("NEO_MODEL_ROOT", str(tmp_path / "models"))
    paths.reset_path_cache()
    paths.ensure_dirs()

    async def body(session, base):
        async with session.get(f"{base}/studio/models/gaps") as resp:
            assert resp.status == 200
            data = await resp.json()
        assert data["success"] is True, data
        assert data["model_root"].replace("\\", "/").endswith("models")
        # 空模型根：清单里每一条都缺，每家都缺必需件
        assert data["missing_total"] == len(data["items"]) and data["items"]
        assert all(f["blocking"] for f in data["families"]), data["families"]
        assert data["missing_gb"] > 0
        assert data["family_of_item"][data["items"][0]["id"]] == data["items"][0]["family"]

    _run(_app(None), body)


class FakeModels:
    """引擎侧的模型扫描回执（离线时 `listing()` 不落 rows —— 缺口扫描要有数据就得给这一发）。"""

    MANIFEST = {"version": "1.1", "families": {
        f: {"display": f, "media": "image", "capabilities": {"t2i": True}} for f in KERNEL_FAMILIES}}

    def __init__(self, rels):
        self.rels = rels

    def manifest(self):
        return json.loads(json.dumps(self.MANIFEST))

    def models(self):
        root = str(paths.model_root()) + "/"
        return [{"name": rel.rsplit("/", 1)[-1], "path": root + rel, "role": "dit",
                 "engine_family": "krea2", "quant": "int8", "quant_form": "int8_convrot",
                 "vae_kind": "", "size_gb": 6.5}
                for rel in self.rels]


def test_gaps_route_counts_real_files(tmp_path, monkeypatch, engine_catalog):
    """引擎侧报了 krea2 三件：那一家的缺口归零、必需项不缺，别家照缺。"""
    # engine_catalog 参数是守卫：引擎仓库不在位就整条跳过（gaps 路由的扫描读同一份真源）
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    root = tmp_path / "models"
    monkeypatch.setenv("NEO_MODEL_ROOT", str(root))
    paths.reset_path_cache()
    paths.ensure_dirs()
    rels = ("diffusion_models/Krea2/krea2_turbo_int8_convrot.safetensors",
            "text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
            "vae/qwen_image_vae.safetensors")
    for rel in rels:
        target = root / rel.replace("/", "\\")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x" * (60 * 1024 * 1024))   # 过体量下限 50MB

    async def body(session, base):
        async with session.get(f"{base}/studio/models/gaps") as resp:
            data = await (resp.json())
        fams = {f["family"]: f for f in data["families"]}
        assert fams["krea2"]["missing"] == 0 and fams["krea2"]["blocking"] is False, fams["krea2"]
        assert fams["krea2"]["engine_family_ready"] is True
        assert fams["qwen21"]["required_missing"] >= 1, fams["qwen21"]
        ids = {i["id"] for i in data["items"] if i["present"]}
        assert ids == {"krea2/dit", "krea2/te", "krea2/vae"}, ids
        assert {i["found"]["rel"] for i in data["items"] if i["present"]} == set(rels)

    _run(_app(FakeModels(rels)), body)

