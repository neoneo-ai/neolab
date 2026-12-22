"""取件链测试（清单校验 / 缺口扫描 / 下载 / CLI download 与 models --gaps）：零网络、零 GPU、零权重。

传输层全用替身（`transport=` 参数注入）；模型根靠 monkeypatch `registry.MODEL_ROOT`
（取件在调用期读它）；重试退避归零（`fast_backoff` fixture）。判据与 `test_engine_cli.py`
同风格：显式错误码 + 盘上事实（`.part` / `.bad` / 正式名各在哪）。
"""
import hashlib
import io
import json
import shutil
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from neolab.core import acquire, catalog as model_catalog, cli, registry
from neolab.errors import EngineError


# ---------------- 替身 ----------------
class FakeResponse:
    """`urlopen` 响应替身：read/status/headers + 上下文管理器。"""

    def __init__(self, body=b"", status=200, headers=None):
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers = headers if headers is not None else {}

    def read(self, n=-1):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        pass


class RecordingTransport:
    """传输层替身：记录每发调用（url/range/method），响应按 (method, range) 剧本回放。"""

    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def __call__(self, url, headers, timeout, range_start=0, method="GET"):
        self.calls.append({"url": url, "range": range_start, "method": method})
        out = self.responder(method, range_start)
        if isinstance(out, Exception):
            raise out
        return out


def make_settings(attempts=2):
    return acquire.AcquireSettings(source="modelscope", attempts=attempts)


@pytest.fixture
def fast_backoff(monkeypatch):
    monkeypatch.setattr(acquire, "RETRY_BACKOFF_S", 0.01)


def fake_item(family="fam1", role="vae", files=("a.safetensors",), category="vae",
              required=True, source="modelscope", repo="org/repo",
              path="vae/a.safetensors", sha256="", size_bytes=0, alt_files=()):
    """清洗后的清单条目（`plan_family` / `gaps` 吃清洗形，不经 loader）。"""
    return {"id": f"{family}/{role}", "family": family, "role": role, "kind": "vae",
            "group": "core", "required": required, "category": category,
            "files": list(files), "alt_files": list(alt_files), "size_gb": 0.1,
            "vram_gb": 1.0,
            "note": "测试条目",
            "sources": [{"source": source, "repo": repo, "path": path,
                         "sha256": sha256, "size_bytes": size_bytes}]}


def fake_catalog(*items, version=2):
    return {"success": True, "code": "", "path": "<fake>", "version": version,
            "items": list(items), "families": sorted({i["family"] for i in items}),
            "warnings": []}


# ---------------- 清单装载与校验 ----------------
def test_real_manifest_loads_clean():
    """随包清单（引擎侧唯一真源）必须整份可读：无警告、每条有来源、v2 口径。"""
    cat = model_catalog.load_catalog()
    assert cat["success"] and cat["code"] == ""
    assert cat["version"] >= 2
    assert len(cat["items"]) >= 15
    assert cat["warnings"] == []
    for item in cat["items"]:
        assert item["family"] and item["role"] and item["files"], item["id"]
        assert item["sources"], f"{item['id']} 没有来源"
        for src in item["sources"]:
            assert src["source"] in ("modelscope", "huggingface")
            assert src["repo"]


def test_real_catalog_includes_requested_quant_variants():
    cat = model_catalog.load_catalog()
    items = {item["id"]: item for item in cat["items"]}
    expected = {
        "minimax_h3/dit_singularity_ref2va_v13_w4a8":
            "Minimax-h3_Singularity_ref2va_v1.3_Pruned_w4a8.safetensors",
        "minimax_h3/dit_singularity_ref2va_v2_int8":
            "Minimax-h3_Singularity_ref2va_v2_pruned_int8.safetensors",
        "minimax_h3/dit_ref2va_int8": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "minimax_h3/dit_ref2va_w6a8": "minimax_h3_ref2va_pruned_w6a8.safetensors",
        "minimax_h3/dit_fl2va_w6a8": "minimax_h3_fl2va_pruned_w6a8.safetensors",
        "minimax_h3/lora_fl2v_turbo_4step":
            "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "minimax_h3/lora_fl2v_turbo_8step":
            "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    }
    for ident, filename in expected.items():
        item = items[ident]
        assert item["files"] == [filename]
        assert item["required"] is False
        assert {s["source"] for s in item["sources"]} == {"modelscope", "huggingface"}
        assert all(s["path"].endswith(filename.lower()) for s in item["sources"])
        assert all(s["sha256"] and s["size_bytes"] for s in item["sources"])


def test_real_catalog_marks_recommended_entry():
    """推荐标识（v4）：Singularity v3 ref2va pruned int8 带 recommended；
    双源逐平台异名（MS DataifyTeam / HF DataifyResearch），sha256 与字节数都在。"""
    cat = model_catalog.load_catalog()
    item = next(i for i in cat["items"]
                if i["id"] == "minimax_h3/dit_singularity_ref2va_v3_pruned_int8")
    assert item["recommended"] is True
    assert item["required"] is False
    by_source = {s["source"]: s for s in item["sources"]}
    assert set(by_source) == {"modelscope", "huggingface"}
    assert by_source["modelscope"]["repo"] == "dataifyteam/minimax-h3_singularity_v3"
    assert by_source["huggingface"]["repo"] == "dataifyresearch/minimax-h3_singularity_v3"
    for src in by_source.values():
        assert src["sha256"] == "3aa181e678330a715906865a68e6189fcc1202498092e9b98fe2e7eec095230c"
        assert src["size_bytes"] == 20967647456


def test_catalog_recommended_passthrough(tmp_path):
    """recommended 透传：有就取值、缺省 False —— 标识缺省不推荐，不隐式推。"""
    def item(ident, **extra):
        base = {"id": ident, "family": "fam1", "role": "dit", "kind": "main",
                "category": "diffusion_models/Fam1", "files": ["a.safetensors"],
                "sources": [{"source": "modelscope", "repo": "R/X", "path": "d/a.safetensors"}]}
        base.update(extra)
        return base

    file = tmp_path / "models.json"
    file.write_text(json.dumps({"version": 4, "items": [
        item("rec", recommended=True), item("plain")]}), encoding="utf-8")
    cat = model_catalog.load_catalog(file)
    assert cat["success"] and cat["warnings"] == []
    by_id = {i["id"]: i for i in cat["items"]}
    assert by_id["rec"]["recommended"] is True
    assert by_id["plain"]["recommended"] is False


def test_catalog_bad_entries_skipped(tmp_path):
    """坏条目跳过并登记 warnings；重复 id 只留首条 —— 缺口面板不能装没缺口。"""
    good = fake_item()
    raw = {"version": 2, "items": [good,
                                   {"id": "broken", "family": "fam2"},
                                   "not-a-dict",
                                   dict(good, id=good["id"])]}
    file = tmp_path / "models.json"
    file.write_text(json.dumps(raw), encoding="utf-8")
    cat = model_catalog.load_catalog(file)
    assert cat["success"]
    assert [item["id"] for item in cat["items"]] == [good["id"]]
    assert len(cat["warnings"]) == 3        # 缺字段 / 非对象 / 重复 id


def test_catalog_merged_source_list_expands(tmp_path):
    """`source` 列表 = 同内容镜像合源：装载展开成逐源条目，与写两条逐字段一致；非法源名滤掉。"""
    sha = "a" * 64
    merged = {"id": "merged", "family": "fam1", "role": "vae", "kind": "vae",
              "category": "vae", "files": ["a.safetensors"],
              "sources": [{"source": ["modelscope", "bogus", "huggingface"],
                           "repo": "Org/Repo", "path": "vae/a.safetensors",
                           "sha256": sha, "size_bytes": 7}]}
    split = {"id": "split", "family": "fam1", "role": "vae", "kind": "vae",
             "category": "vae", "files": ["a.safetensors"],
             "sources": [{"source": "modelscope", "repo": "org/repo",
                          "path": "vae/a.safetensors", "sha256": sha, "size_bytes": 7},
                         {"source": "huggingface", "repo": "org/repo",
                          "path": "vae/a.safetensors", "sha256": sha, "size_bytes": 7}]}
    file = tmp_path / "models.json"
    file.write_text(json.dumps({"version": 2, "items": [merged, split]}), encoding="utf-8")
    cat = model_catalog.load_catalog(file)
    assert cat["success"] and cat["warnings"] == []
    by_id = {i["id"]: i for i in cat["items"]}
    assert by_id["merged"]["sources"] == by_id["split"]["sources"]
    assert [s["source"] for s in by_id["merged"]["sources"]] == ["modelscope", "huggingface"]
    assert all(s["repo"] == "org/repo" and s["sha256"] == sha and s["size_bytes"] == 7
               for s in by_id["merged"]["sources"])


def test_catalog_missing_and_unreadable(tmp_path):
    missing = model_catalog.load_catalog(tmp_path / "nope.json")
    assert missing["success"] is False and missing["code"] == "catalog_missing"
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    unreadable = model_catalog.load_catalog(bad)
    assert unreadable["success"] is False and unreadable["code"] == "catalog_unreadable"


# ---------------- 缺口扫描与报错指引 ----------------
def test_gaps_matching(tmp_path):
    """命中判据 = 文件名（正选或备选）+ 目录；目录不对不算命中，汇总账正确。"""
    item = fake_item(files=("a.safetensors",), alt_files=("alt.safetensors",))
    cat = fake_catalog(item)
    (tmp_path / "vae").mkdir()
    (tmp_path / "vae" / "alt.safetensors").write_bytes(b"x")
    (tmp_path / "text_encoders").mkdir()
    (tmp_path / "text_encoders" / "a.safetensors").write_bytes(b"x")   # 目录不对
    rows = [{"name": "alt.safetensors", "path": str(tmp_path / "vae" / "alt.safetensors"),
             "size_gb": 0.1, "engine_family": "fam1"},
            {"name": "a.safetensors",
             "path": str(tmp_path / "text_encoders" / "a.safetensors"),
             "size_gb": 0.1, "engine_family": ""}]
    out = model_catalog.gaps(rows, catalog=cat, model_root=tmp_path)
    assert out["success"] and out["items"][0]["present"] is True
    assert out["items"][0]["found"]["matched"] == "alt"
    assert out["missing_total"] == 0 and out["required_missing"] == 0


def test_gaps_missing_summary(tmp_path):
    """空机器：全缺、必需缺 = blocking；家族不在内核家族表 = engine_family_ready False。"""
    cat = fake_catalog(fake_item(required=True),
                       fake_item(family="fam1", role="tae", files=("t.safetensors",),
                                 category="vae_approx", required=False))
    out = model_catalog.gaps([], catalog=cat, model_root=tmp_path)
    assert out["missing_total"] == 2 and out["required_missing"] == 1
    fam = out["families"][0]
    assert fam["missing"] == 2 and fam["blocking"] is True
    assert fam["engine_family_ready"] is False        # 测试家族不在内核家族表


def test_hint_for_real_catalog():
    """真实清单可查：指引带文件/来源/建议命令（registry 报错 details.catalog 吃这份）。"""
    cat = model_catalog.load_catalog()
    family = cat["families"][0]
    hint = model_catalog.hint_for(family, catalog=cat)
    assert hint and hint["family"] == family
    assert hint["files"] and hint["sources"]
    if any(src["path"] for src in hint["sources"]):
        assert hint["suggested_command"].startswith("neolab download")
    else:
        assert hint["suggested_command"] == ""        # 整仓条目不编造命令


def test_hint_for_unknown_family():
    assert model_catalog.hint_for("no_such_family") == {}


def test_registry_errors_carry_catalog_hints(tmp_path, monkeypatch):
    """`resolve_models` 的找不到/缺必填报错带清单指引 —— 不再只有一句「找不到文件」。"""
    from neolab.families.base import FAMILIES, get_family
    cat = model_catalog.load_catalog()
    family = next(f for f in cat["families"] if f in FAMILIES)
    spec = get_family(family)

    class FakeReq:
        models = {}
        quant = None

    monkeypatch.setattr(registry, "MODEL_ROOT", tmp_path)   # 空模型根：什么都找不到
    with pytest.raises(EngineError) as excinfo:
        registry.resolve_models(FakeReq(), spec)
    exc = excinfo.value
    assert exc.code in ("model_not_found", "model_required")
    hints = exc.details.get("catalog")
    assert hints and hints.get("files") and hints.get("sources")
    if hints.get("suggested_command"):
        assert hints["suggested_command"].startswith("neolab download")


# ---------------- 取件计划 ----------------
def test_plan_family_not_in_catalog():
    with pytest.raises(EngineError) as excinfo:
        acquire.plan_family("no_such_family")
    assert excinfo.value.code == "not_in_catalog"


def test_plan_family_catalog_unavailable():
    broken = {"success": False, "code": "catalog_missing", "path": "x", "version": 0,
              "items": [], "families": [], "warnings": ["gone"]}
    with pytest.raises(EngineError) as excinfo:
        acquire.plan_family("fam1", catalog=broken)
    assert excinfo.value.code == "catalog_unavailable"


def test_plan_family_source_selection_and_filters(tmp_path):
    """缺省只取必填；--all 连可选；--role 单角色；整仓条目落 repo_only 不编造直链。"""
    dl = fake_item(role="vae", category="vae", path="vae/a.safetensors")
    opt = fake_item(role="tae", category="vae_approx", files=("t.safetensors",),
                    path="vae/t.safetensors", required=False)
    repo = fake_item(role="upscaler", category="latent_upscale_models",
                     files=("u.safetensors",), path="", required=False)
    cat = fake_catalog(dl, opt, repo)
    settings = make_settings()

    plan = acquire.plan_family("fam1", settings=settings, root=tmp_path, catalog=cat)
    assert [e["id"] for e in plan] == ["fam1/vae"]          # 缺省只取必填条目
    assert plan[0]["status"] == "planned"
    assert plan[0]["dest"] == str(tmp_path / "vae" / "a.safetensors")
    assert plan[0]["url"].startswith("https://modelscope.cn/models/org/repo/resolve/master/")

    plan_all = acquire.plan_family("fam1", all_roles=True, settings=settings,
                                   root=tmp_path, catalog=cat)
    statuses = {e["id"]: e["status"] for e in plan_all}
    assert statuses == {"fam1/vae": "planned", "fam1/tae": "planned",
                        "fam1/upscaler": "repo_only"}
    repo_entry = next(e for e in plan_all if e["id"] == "fam1/upscaler")
    assert repo_entry["dest"] == "" and repo_entry["url"] == ""
    assert "guidance" in repo_entry and "org/repo" in repo_entry["guidance"]

    plan_role = acquire.plan_family("fam1", role="tae", settings=settings,
                                    root=tmp_path, catalog=cat)
    assert [e["id"] for e in plan_role] == ["fam1/tae"]     # --role 不受必填过滤


def test_plan_family_hf_source_url(tmp_path):
    """HF 源直链走 resolve/main（不带 /models/ 前缀——该形态实测 404），端点可换镜像。"""
    item = fake_item(source="huggingface", path="vae/a.safetensors")
    settings = acquire.AcquireSettings(source="huggingface",
                                       hf_endpoint="https://hf-mirror.com")
    plan = acquire.plan_family("fam1", settings=settings, root=tmp_path,
                               catalog=fake_catalog(item))
    assert plan[0]["url"] == ("https://hf-mirror.com/org/repo/resolve/main/"
                              "vae/a.safetensors")


def test_catalog_preserves_case_sensitive_url_path(tmp_path):
    raw = {"version": 2, "items": [{
        "id": "fam1/dit", "family": "fam1", "role": "dit", "kind": "main",
        "category": "diffusion_models", "files": ["Minimax-h3_Test.safetensors"],
        "sources": [{"source": ["modelscope", "huggingface"],
                     "repo": "WarmBloodAban/TestRepo", "path": "Minimax-h3_Test.safetensors",
                     "dest_name": "Minimax-h3_Test.safetensors"}],
    }]}
    file = tmp_path / "models.json"
    file.write_text(json.dumps(raw), encoding="utf-8")
    cat = model_catalog.load_catalog(file)
    src = cat["items"][0]["sources"][0]
    assert src["path"] == "minimax-h3_test.safetensors"
    assert src["url_path"] == "Minimax-h3_Test.safetensors"
    plan = acquire.plan_family("fam1", settings=acquire.AcquireSettings(source="huggingface"),
                               root=tmp_path, catalog=cat)
    assert plan[0]["repo_path"] == "Minimax-h3_Test.safetensors"
    assert plan[0]["name"] == "Minimax-h3_Test.safetensors"
    assert plan[0]["url"].endswith("/Minimax-h3_Test.safetensors")


def test_plan_family_dest_guard(tmp_path):
    """清单落点目录不在该角色解析目录里 = 清单写错：显式 catalog_invalid_dest。"""
    bad = fake_item(role="vae", category="loras", path="loras/a.safetensors")
    with pytest.raises(EngineError) as excinfo:
        acquire.plan_family("fam1", settings=make_settings(), root=tmp_path,
                            catalog=fake_catalog(bad))
    assert excinfo.value.code == "catalog_invalid_dest"


def test_acquire_disabled(monkeypatch):
    """NEO_NO_ACQUIRE=1 = 取件总开关关：计划与执行都显式拒。"""
    monkeypatch.setenv("NEO_NO_ACQUIRE", "1")
    with pytest.raises(EngineError) as excinfo:
        acquire.plan_family("fam1")
    assert excinfo.value.code == "acquire_disabled"
    with pytest.raises(EngineError) as excinfo:
        acquire.run_plan([])
    assert excinfo.value.code == "acquire_disabled"


# ---------------- 单发下载：续传 / 校验 / 磁盘 / 重试 ----------------
def test_download_file_fresh(tmp_path):
    """全新下载：探测 -> 流式写 -> 原子落位；完成后不留断点残壳。"""
    body = b"0123456789"
    headers = {"Content-Length": str(len(body)), "ETag": '"e1"'}
    transport = RecordingTransport(
        lambda method, rng: FakeResponse(b"" if method == "HEAD" else body, 200, headers))
    dest = tmp_path / "vae" / "a.safetensors"
    info = acquire.download_file("https://example.test/x", dest, settings=make_settings(),
                                 transport=transport, expected_total=len(body))
    assert dest.read_bytes() == body
    assert info["status"] == "downloaded" and info["bytes"] == len(body)
    part, meta = acquire.part_paths(dest)
    assert not part.exists() and not meta.exists()
    assert transport.calls[0]["method"] == "HEAD"


def test_download_file_resume(tmp_path):
    """断点续传：meta 对得上 -> 从 part 实际大小 Range 接着传，状态 resumed，不从头下。"""
    body = b"0123456789"
    dest = tmp_path / "vae" / "a.safetensors"
    dest.parent.mkdir(parents=True)
    part, meta = acquire.part_paths(dest)
    url = "https://example.test/x"
    part.write_bytes(body[:4])
    meta.write_text(json.dumps({"url": url, "total": len(body), "etag": '"e1"', "done": 4}),
                    encoding="utf-8")

    def responder(method, rng):
        if method == "HEAD":
            return FakeResponse(b"", 200, {"Content-Length": str(len(body)), "ETag": '"e1"'})
        return FakeResponse(body[rng:], 206,
                            {"Content-Length": str(len(body) - rng),
                             "Content-Range": f"bytes {rng}-{len(body) - 1}/{len(body)}",
                             "ETag": '"e1"'})

    transport = RecordingTransport(responder)
    info = acquire.download_file(url, dest, settings=make_settings(), transport=transport)
    assert dest.read_bytes() == body
    assert info["status"] == "resumed" and info["resumed_from"] == 4
    gets = [c for c in transport.calls if c["method"] == "GET"]
    assert [c["range"] for c in gets] == [4]          # 从 4 续传，不从头下


def test_download_file_etag_change_restarts(tmp_path):
    """ETag 变了 = 远端文件换了：清掉断点从头下（不带旧 Range）。"""
    body = b"0123456789"
    dest = tmp_path / "vae" / "a.safetensors"
    dest.parent.mkdir(parents=True)
    part, meta = acquire.part_paths(dest)
    url = "https://example.test/x"
    part.write_bytes(body[:4])
    meta.write_text(json.dumps({"url": url, "total": len(body), "etag": '"old"', "done": 4}),
                    encoding="utf-8")

    def responder(method, rng):
        if method == "HEAD":
            return FakeResponse(b"", 200, {"Content-Length": str(len(body)), "ETag": '"new"'})
        return FakeResponse(body[rng:], 200,
                            {"Content-Length": str(len(body) - rng), "ETag": '"new"'})

    transport = RecordingTransport(responder)
    acquire.download_file(url, dest, settings=make_settings(), transport=transport)
    assert dest.read_bytes() == body
    gets = [c for c in transport.calls if c["method"] == "GET"]
    assert [c["range"] for c in gets] == [0]          # 断点被清，从头下


def test_source_sha256_normalized(tmp_path):
    """sha256 是可选字段：合法 64 位十六进制保留（归一小写），非法值置空（校验退字节数）。"""
    good = fake_item()
    good["sources"][0]["sha256"] = "F" * 64
    second = fake_item(family="fam2", role="te", files=("b.safetensors",),
                       category="text_encoders")
    second["sources"] = [{"source": "huggingface", "repo": "o/r",
                          "path": "b.safetensors", "sha256": "nope", "size_bytes": "x"}]
    file = tmp_path / "models.json"
    file.write_text(json.dumps({"version": 2, "items": [good, second]}), encoding="utf-8")
    cat = model_catalog.load_catalog(file)
    first_item, second_item = cat["items"]
    assert first_item["sources"][0]["sha256"] == "f" * 64
    assert second_item["sources"][0]["sha256"] == ""
    assert second_item["sources"][0]["size_bytes"] == 0
def test_download_file_checksum_mismatch(tmp_path):
    """sha256 不吻合：`.part` 改名 `.bad` 保留现场，正式名不出现，显式报错。"""
    body = b"0123456789"
    headers = {"Content-Length": str(len(body)), "ETag": '"e1"'}
    transport = RecordingTransport(
        lambda method, rng: FakeResponse(b"" if method == "HEAD" else body, 200, headers))
    dest = tmp_path / "a.safetensors"
    with pytest.raises(EngineError) as excinfo:
        acquire.download_file("https://example.test/x", dest, settings=make_settings(),
                              transport=transport, sha256="0" * 64)
    assert excinfo.value.code == "checksum_mismatch"
    bad = dest.with_name(dest.name + acquire.BAD_SUFFIX)
    assert bad.read_bytes() == body                   # 现场保留，不静默删
    assert not dest.exists()


def test_download_file_checksum_ok(tmp_path):
    body = b"0123456789"
    digest = hashlib.sha256(body).hexdigest()
    headers = {"Content-Length": str(len(body)), "ETag": '"e1"'}
    transport = RecordingTransport(
        lambda method, rng: FakeResponse(b"" if method == "HEAD" else body, 200, headers))
    dest = tmp_path / "a.safetensors"
    info = acquire.download_file("https://example.test/x", dest, settings=make_settings(),
                                 transport=transport, sha256=digest)
    assert dest.read_bytes() == body
    assert info["sha256"] == digest


def test_download_file_disk_full(tmp_path, monkeypatch):
    """磁盘对账：总大小已知且剩余不足 = disk_full，一个字节都不写。"""
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda p: type("Usage", (), {"free": 1024, "total": 1, "used": 0}))
    transport = RecordingTransport(lambda method, rng: FakeResponse(b"x" * 10, 200, {}))
    dest = tmp_path / "a.safetensors"
    with pytest.raises(EngineError) as excinfo:
        acquire.download_file("https://example.test/x", dest, settings=make_settings(),
                              transport=transport, expected_total=10 * 2**30)
    assert excinfo.value.code == "disk_full"
    assert not dest.exists()
    assert [c for c in transport.calls if c["method"] == "GET"] == []


def test_download_file_unreachable_after_attempts(tmp_path, fast_backoff):
    """网络类失败重试 attempts 轮后显式报 download_source_unreachable（带代理/镜像提示）。"""
    def responder(method, rng):
        raise URLError("connection refused")

    dest = tmp_path / "a.safetensors"
    with pytest.raises(EngineError) as excinfo:
        acquire.download_file("https://example.test/x", dest, settings=make_settings(attempts=2),
                              transport=RecordingTransport(responder), expected_total=10)
    exc = excinfo.value
    assert exc.code == "download_source_unreachable"
    assert exc.details["attempts"] == 2
    assert "代理" in exc.message or "镜像" in exc.message
    assert not dest.exists()


def test_download_file_http_404_no_retry(tmp_path, fast_backoff):
    """4xx（除 408/429）不重试：显式 http_error，GET 只打一发。"""
    url = "https://example.test/x"

    def responder(method, rng):
        if method == "HEAD":
            return FakeResponse(b"", 200, {})
        raise HTTPError(url, 404, "Not Found", {}, None)

    transport = RecordingTransport(responder)
    dest = tmp_path / "a.safetensors"
    with pytest.raises(EngineError) as excinfo:
        acquire.download_file(url, dest, settings=make_settings(attempts=3),
                              transport=transport, expected_total=10)
    assert excinfo.value.code == "http_error"
    assert excinfo.value.details["status"] == 404
    assert len([c for c in transport.calls if c["method"] == "GET"]) == 1


def test_run_plan_exists_skip_and_force(tmp_path):
    """run_plan：落点已存在 = 跳过（不触网）；--force = 重下覆盖。"""
    item = fake_item()
    plan = acquire.plan_family("fam1", settings=make_settings(), root=tmp_path,
                               catalog=fake_catalog(item))
    dest = Path(plan[0]["dest"])
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"old")
    transport = RecordingTransport(lambda method, rng: FakeResponse(b"new", 200,
                                                                    {"Content-Length": "3"}))
    results = acquire.run_plan(plan, settings=make_settings(), transport=transport)
    assert results[0]["status"] == "exists" and dest.read_bytes() == b"old"
    assert transport.calls == []                     # 跳过就不触网
    results = acquire.run_plan(plan, settings=make_settings(), force=True,
                               transport=transport)
    assert results[0]["status"] == "downloaded" and dest.read_bytes() == b"new"


def test_run_plan_repo_only_passthrough(tmp_path):
    """整仓条目进 results 带指引，不触网、不落盘。"""
    repo = fake_item(role="upscaler", category="latent_upscale_models",
                     files=("u.safetensors",), path="", required=False)
    plan = acquire.plan_family("fam1", role="upscaler", settings=make_settings(),
                               root=tmp_path, catalog=fake_catalog(repo))
    transport = RecordingTransport(lambda method, rng: FakeResponse(b"", 200, {}))
    results = acquire.run_plan(plan, settings=make_settings(), transport=transport)
    assert results[0]["status"] == "repo_only"
    assert transport.calls == []
# ---------------- CLI：download 与 models --gaps ----------------
def run_cli(argv, api=None):
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(argv, api_factory=(lambda a, c: api), stdout=out, stderr=err)
    return code, json.loads(out.getvalue() or "{}"), err.getvalue()


def test_cli_download_dry_run_never_builds_api(tmp_path, monkeypatch):
    """download 不建 EngineAPI（不初始化 GPU session）；--dry-run 只出计划、不触网不写盘。"""
    cat = model_catalog.load_catalog()
    family = cat["families"][0]
    monkeypatch.setattr(registry, "MODEL_ROOT", tmp_path)

    def boom(args, ctx):
        raise AssertionError("download 不应建 EngineAPI")

    out, err = io.StringIO(), io.StringIO()
    code = cli.main(["download", family, "--dry-run", "--token", "secret-token-123"],
                    api_factory=boom, stdout=out, stderr=err)
    assert code == cli.EXIT_OK
    env = json.loads(out.getvalue())
    assert env["ok"] and env["dry_run"] is True and env["command"] == "download"
    assert env["count"] == len(env["plan"])
    for entry in env["plan"]:
        if entry["status"] == "planned":
            assert entry["dest"].startswith(str(tmp_path))
            assert entry["url"].startswith(("http://", "https://"))
    assert "secret-token-123" not in out.getvalue()   # token 不回显进输出
    assert list(tmp_path.iterdir()) == []             # dry-run 一个字节都不写


def test_cli_download_unknown_family():
    code, env, _ = run_cli(["download", "no_such_family", "--dry-run"], api=None)
    assert code == cli.EXIT_REJECTED
    assert env["ok"] is False and env["code"] == "not_in_catalog"


def test_cli_models_gaps(tmp_path, monkeypatch):
    """models --gaps：清单 vs 本机行列表（本地模式），汇总账进 env["gaps"]。"""
    class RowsApi:
        def models(self):
            return []

    monkeypatch.setattr(registry, "MODEL_ROOT", tmp_path)
    code, env, _ = run_cli(["models", "--gaps"], api=RowsApi())
    assert code == cli.EXIT_OK and env["ok"] and env["command"] == "models"
    gaps = env["gaps"]
    assert gaps["success"] and gaps["model_root"] == str(tmp_path)
    assert gaps["missing_total"] == len(gaps["items"]) > 0
    assert gaps["families"] and all("family" in f for f in gaps["families"])


def test_cli_models_gaps_requires_local_mode():
    """--gaps 走客户端 = gaps_local_only：行内绝对路径是服务端那台的，本地对不了目录。"""
    code, env, _ = run_cli(["models", "--gaps", "--base-url", "http://127.0.0.1:9"],
                           api=object())
    assert code == cli.EXIT_REJECTED
    assert env["ok"] is False and env["code"] == "gaps_local_only"