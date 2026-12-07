"""M11 技能层逐路由判据：/studio/skills · /load · /save · /delete。

判据对着三条口径：预设只读（界面挡一半不算挡）、id 是落盘文件名（越界在入口挡）、
正文长度封顶。形状与 tests/test_studio_api.py 一致：自建 aiohttp 测试服 + 客户端。
"""
import asyncio
import json
from pathlib import Path

import aiohttp
from aiohttp import web

from neostudio import paths, service, skills
from neostudio.engine_link import EngineHandle

TOKEN = "b" * 64


class FakeAPI:
    def manifest(self):
        return {"version": "1.1", "families": {}, "ref_limits": {}}


def _data(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    # 预设池是包内资产（仓库根 skills/presets）：判据里指到临时目录，
    # 不然「空库存」那一条扫到的是真随包带的 15 条增强技能。
    monkeypatch.setenv("NEO_STUDIO_PACKAGED_SKILLS", str(tmp_path / "skills"))
    paths.reset_path_cache()
    paths.ensure_dirs()
    return tmp_path


def _app(api=None):
    return service.build_app(EngineHandle(api=api, unavailable=None if api else
                                          {"code": "engine_unavailable", "message": "测试：引擎未启动"}),
                             token=TOKEN, dist=None)


async def _with_server(app, body):
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    port = runner.addresses[0][1]
    try:
        async with aiohttp.ClientSession() as session:
            await body(session, f"http://127.0.0.1:{port}")
    finally:
        await runner.cleanup()


def _run(app, body):
    asyncio.run(_with_server(app, body))


def test_skills_list_starts_empty_with_three_paths(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.get(f"{base}/studio/skills") as r:
            data = await r.json()
            assert data["success"] is True
            assert data["skills"] == []
            assert Path(data["custom_dir"]).name == "custom"
            assert data["skills_dir"].endswith("skills")

    _run(_app(api=FakeAPI()), body)


def test_skills_save_load_roundtrip_keeps_body_and_defaults(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.post(f"{base}/studio/skills/save", json={
            "title": "黑色电影", "desc": "夜景硬光", "body": "只写夜景与硬光。\n主体放画面左下。",
            "defaults": {"family": "qwen21", "width": 1024, "steps": 30, "cfg": 6,
                         "count": 2, "seed": -1, "nonsense": 7}}) as r:
            assert r.status == 201
            row = (await r.json())["skill"]
            assert row["source"] == "custom" and row["read_only"] is False
            skill_id = row["id"]
        async with s.post(f"{base}/studio/skills/load", json={"id": skill_id}) as r:
            skill = (await r.json())["skill"]
            assert skill["body"] == "只写夜景与硬光。\n主体放画面左下。"
            assert skill["title"] == "黑色电影"
            # 默认参数只收白名单键：nonsense 这种自造的键不落盘
            assert skill["defaults"] == {"family": "qwen21", "width": 1024, "steps": 30,
                                         "cfg": 6, "count": 2, "seed": -1}
        async with s.get(f"{base}/studio/skills") as r:
            rows = (await r.json())["skills"]
        assert rows[0]["id"] == skill_id
        assert "body" not in rows[0]   # 列表不铺正文：整篇正文由点名那一发才读

    _run(_app(api=FakeAPI()), body)


def test_skills_save_editing_the_same_id_does_not_duplicate(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.post(f"{base}/studio/skills/save",
                          json={"title": "noir", "body": "第一版"}) as r:
            first = (await r.json())["skill"]
        async with s.post(f"{base}/studio/skills/save",
                          json={"id": first["id"], "title": "noir", "body": "第二版"}) as r:
            second = (await r.json())["skill"]
        assert second["id"] == first["id"]
        async with s.get(f"{base}/studio/skills") as r:
            rows = (await r.json())["skills"]
        assert len(rows) == 1

    _run(_app(api=FakeAPI()), body)



def test_skills_save_rejects_empty_body_and_too_long_body(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.post(f"{base}/studio/skills/save", json={"title": "空", "body": "   "}) as r:
            assert r.status == 400
            assert (await r.json())["code"] == "skills_body_empty"
        async with s.post(f"{base}/studio/skills/save",
                          json={"title": "长", "body": "字" * (skills.BODY_MAX + 1)}) as r:
            assert r.status == 413
            assert (await r.json())["code"] == "skills_body_too_large"

    _run(_app(api=FakeAPI()), body)


def test_skills_preset_pool_is_read_only_on_every_exit(tmp_path, monkeypatch):
    """预设池只读：save / delete 两条出口都挡 —— 界面挡一半不算挡。"""
    _data(tmp_path, monkeypatch)
    preset = skills.pool_dir("presets") / "factory"
    preset.mkdir(parents=True, exist_ok=True)
    (preset / "skill.md").write_text("预设技能正文", encoding="utf-8")
    (preset / "config.json").write_text(json.dumps({"title": "预设技能"}), encoding="utf-8")

    async def body(s, base):
        async with s.get(f"{base}/studio/skills") as r:
            rows = (await r.json())["skills"]
        assert rows[0]["read_only"] is True and rows[0]["source"] == "presets"
        async with s.post(f"{base}/studio/skills/save",
                          json={"id": "factory", "title": "预设技能", "body": "改一点"}) as r:
            assert r.status == 403
            assert (await r.json())["code"] == "skills_readonly"
        async with s.post(f"{base}/studio/skills/save",
                          json={"source": "presets", "title": "x", "body": "y"}) as r:
            assert (await r.json())["code"] == "skills_readonly"
        async with s.post(f"{base}/studio/skills/delete", json={"id": "factory"}) as r:
            assert r.status == 403
            assert (await r.json())["code"] == "skills_readonly"
        assert (preset / "skill.md").read_text(encoding="utf-8") == "预设技能正文"

    _run(_app(api=FakeAPI()), body)


def test_skills_delete_removes_the_directory(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base):
        async with s.post(f"{base}/studio/skills/save", json={"title": "temp", "body": "正文"}) as r:
            skill_id = (await r.json())["skill"]["id"]
        directory = skills.pool_dir("custom") / skill_id
        assert directory.is_dir()
        async with s.post(f"{base}/studio/skills/delete", json={"id": skill_id}) as r:
            assert (await r.json())["removed"] is True
        assert not directory.exists()
        async with s.post(f"{base}/studio/skills/delete", json={"id": skill_id}) as r:
            assert r.status == 404
            assert (await r.json())["code"] == "skills_not_found"
        async with s.post(f"{base}/studio/skills/load", json={"id": "gone"}) as r:
            assert (await r.json())["code"] == "skills_not_found"

    _run(_app(api=FakeAPI()), body)


def test_skills_id_gate_blocks_path_traversal(tmp_path, monkeypatch):
    """id 就是落盘文件名：`..` 与斜杠在入口挡掉，不给它走到文件系统那一层。"""
    _data(tmp_path, monkeypatch)
    assert skills.find_skill_dir("../evil") is None
    assert skills.find_skill_dir("a/b") is None
    assert skills.system_prompt("../evil") == ""
    try:
        skills.skill_dir("..", "custom")
    except skills.SkillError as exc:
        assert exc.code == "skills_id_invalid"
    else:
        raise AssertionError("越界 id 没被挡")


def test_skills_system_prompt_is_the_body_capped(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)
    directory = skills.pool_dir("custom") / "cap"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "skill.md").write_text("字" * (skills.BODY_MAX + 500), encoding="utf-8")
    assert len(skills.system_prompt("cap")) == skills.BODY_MAX
    assert skills.system_prompt("nope") == ""


def test_skills_bom_file_reads_clean(tmp_path, monkeypatch):
    """PowerShell 重定向写出的 skill.md 带 BOM：读侧必须吃得下（fsutil 同一口径）。"""
    _data(tmp_path, monkeypatch)
    directory = skills.pool_dir("custom") / "bom"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "skill.md").write_text("\ufeff带 BOM 的正文", encoding="utf-8")
    assert skills.system_prompt("bom") == "带 BOM 的正文"


# ---------- M11 续：预设技能的 frontmatter 与分类（源端 studio/skill.py 同一口径） ----------

def test_skills_frontmatter_splits_meta_and_keeps_body(tmp_path, monkeypatch):
    """元数据在 frontmatter 里：标题走 cn_name，正文剥掉 YAML 头才进系统位。"""
    _data(tmp_path, monkeypatch)
    directory = skills.pool_dir("presets") / "fm"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "skill.md").write_text(
        "---\nname: fm\ncn_name: 前端元数据\ntags:\n- 增强\n- 普通\n"
        "inputs: [image, text]\nmax_tokens: 16384\nresult_key: prompt\n"
        "description: 说明写在 frontmatter 里\ncategory: video_enhance\n---\n\n正文第一行。\n第二行。\n",
        encoding="utf-8")
    row = skills.load_skill("fm")
    assert row["title"] == "前端元数据"
    assert row["desc"] == "说明写在 frontmatter 里"
    assert row["category"] == "video_enhance"
    assert row["tags"] == ["增强", "普通"]
    assert row["inputs"] == ["image", "text"]
    assert row["max_tokens"] == 16384
    assert row["result_key"] == "prompt"
    assert row["body"].strip() == "正文第一行。\n第二行。"
    assert row["chars"] == len(row["body"])
    # 系统位与编辑面板吃的是同一份正文：frontmatter 不进模型
    assert skills.system_prompt("fm") == "正文第一行。\n第二行。"


def test_skills_frontmatter_without_fence_and_nested_block(tmp_path, monkeypatch):
    """没有闭合 `---` 就当没有 frontmatter；嵌套块与值里的 `---` 不吃错正文（预设 my_variants 就带）。"""
    _data(tmp_path, monkeypatch)
    meta, body = skills.split_frontmatter("没有头的正文\n---\n中间的分隔线\n")
    assert meta == {} and body.startswith("没有头的正文")
    meta, body = skills.split_frontmatter(
        "---\nname: mv\ncn_name: 三变体\nmulti_result:\n  format: separator\n  separator: '\n\n"
        "    ---\n\n    '\ncategory: image_enhance\n---\n\n请用 --- 分隔三个变体\n")
    assert meta.get("cn_name") == "三变体"
    assert meta.get("category") == "image_enhance"
    assert isinstance(meta.get("multi_result"), dict)
    assert body.strip() == "请用 --- 分隔三个变体"


def test_skills_category_falls_back_per_pool(tmp_path, monkeypatch):
    """分类落点：预设池没写落 image_enhance，自定义池没挑落 custom，挑了就认、自造的挡。"""
    _data(tmp_path, monkeypatch)
    preset = skills.pool_dir("presets") / "nocat"
    preset.mkdir(parents=True, exist_ok=True)
    (preset / "skill.md").write_text("---\ncn_name: 没写分类\n---\n正文\n", encoding="utf-8")
    rows = {row["id"]: row for row in skills.scan_skills()}
    assert rows["nocat"]["category"] == skills.CATEGORY_FALLBACK
    saved = skills.save_skill({"title": "自定义", "body": "正文"})
    assert saved["category"] == "custom"
    picked = skills.save_skill({"id": saved["id"], "title": "自定义", "body": "正文",
                                "category": "video_enhance"})
    assert picked["category"] == "video_enhance"
    # 只改正文那一发不带 category：沿用已挑的那一档，不抹回 custom
    kept = skills.save_skill({"id": saved["id"], "title": "自定义", "body": "正文二版"})
    assert kept["category"] == "video_enhance" and kept["body"] == "正文二版"
    try:
        skills.save_skill({"title": "坏", "body": "正文", "category": "nope"})
    except skills.SkillError as exc:
        assert exc.code == "skills_category_unknown"
    else:
        raise AssertionError("自造分类没挡")


def test_skills_shipped_presets_are_the_fifteen_enhance_skills(monkeypatch):
    """预设池真随包带的 15 条：10 条图像增强 + 5 条视频增强，全只读，正文不含 frontmatter。"""
    monkeypatch.delenv("NEO_STUDIO_PACKAGED_SKILLS", raising=False)
    paths.reset_path_cache()
    rows = [row for row in skills.scan_skills() if row["source"] == "presets"]
    assert len(rows) == 15, f"预设技能条数变了：{len(rows)}"
    assert all(row["read_only"] for row in rows)
    counts = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    assert counts == {"image_enhance": 10, "video_enhance": 5}, counts
    assert all(row["title"] and row["title"] != row["id"] for row in rows), "cn_name 没读到标题"
    by_id = {row["id"]: row for row in rows}
    assert by_id["general_enhance"]["title"] == "通用增强"
    assert by_id["general_enhance"]["tags"] == ["增强", "普通"]
    assert by_id["minimax_h3_full_ref"]["max_tokens"] == 26384
    assert by_id["image_to_video"]["inputs"] == ["image", "text"]
    for skill_id in ("general_enhance", "my_variants", "minimax_h3_base"):
        prompt = skills.system_prompt(skill_id)
        assert prompt and not prompt.startswith("---") and "cn_name:" not in prompt
        assert f"{skill_id}\n" not in prompt   # frontmatter 一个键都不带进系统位
