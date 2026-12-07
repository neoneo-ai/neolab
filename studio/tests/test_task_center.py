"""任务中心持久化（M16）：落库、裁剪、重启收失败态、读侧接口 `/studio/tasks`。

口径逐字照参考端 `studio/task_center.py`（`MAX_TASKS=200` / TTL 7 天 / 进行中优先 / 重启收 failed），
差别只在落库点：参考端有 ComfyUI 的执行回调，目标端引擎的 `JobStore` 不带回调
（`neo-engine-lab/src/neolab/engine/jobs.py:38`），落库由 Neo-Studio 读侧承担 —— 这一发判据钉的就是这条链。
"""
import asyncio
import json
import sqlite3
import time

import aiohttp
from aiohttp import web

from neostudio import paths, service, task_center
from neostudio.engine_link import EngineHandle

TOKEN = "b" * 64

MANIFEST = {
    "version": "1.1",
    "families": {
        "sd15": {"display": "SD1.5", "media": "image",
                 "capabilities": {"t2i": True, "edit_multi_ref": True, "negative_cfg": True,
                                  "lora": False, "outpaint": False, "mask_edit": False,
                                  "controlnet": False, "video": False}},
    },
    "ref_limits": {"images": 9, "videos": 3, "audios": 3},
    "nodes_unsupported": [],
}


class FakeAPI:
    """最小引擎替身：按引擎契约的形状交回快照，落库那一发由服务侧读侧负责。"""

    def __init__(self):
        self.store = {}

    def manifest(self):
        return json.loads(json.dumps(MANIFEST))

    def models(self):
        return []

    def _snap(self, job_id, body, kind="image", status="queued"):
        now = time.time()
        return {"id": job_id, "kind": kind, "family": "sd15", "status": status,
                "stage": "denoise" if status == "running" else "queued",
                "step": 0, "steps": 28, "request": dict(body or {}), "artifacts": [],
                "created": now, "started": None, "finished": None,
                "metrics": {}, "code": None, "error": None}

    def submit(self, body):
        snap = self._snap("j1", body)
        self.store["j1"] = snap
        return dict(snap)

    def submit_video(self, body):
        snap = self._snap("v1", body, kind="video")
        self.store["v1"] = snap
        return dict(snap)

    def jobs(self):
        return [dict(s) for s in self.store.values()]

    def job(self, job_id):
        if job_id not in self.store:
            raise KeyError(job_id)
        return dict(self.store[job_id])

    def cancel(self, job_id):
        snap = self.job(job_id)
        snap["status"] = "cancelled"
        self.store[job_id] = snap
        return snap

    def unload(self):
        return {"unloaded": True}


def _pin(tmp_path, monkeypatch):
    """数据根钉进 tmp：历史那份 SQLite 落在这里，不碰开发机的真实数据目录。"""
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    paths.reset_path_cache()
    paths.ensure_dirs()
    task_center.reset_write_cache()
    return tmp_path


def _snapshot(job_id="j1", status="running", prompt="一只在雨里的猫", artifacts=(), created=None):
    now = created if created is not None else time.time()
    return {"id": job_id, "kind": "image", "family": "sd15", "status": status,
            "stage": "denoise", "step": 3, "steps": 28,
            "request": {"prompt": prompt}, "artifacts": list(artifacts),
            "created": now - 60.0, "started": now - 40.0, "finished": None,
            "metrics": {}, "code": None, "error": None}


def _all_ids():
    conn = sqlite3.connect(str(paths.tasks_db()))
    conn.row_factory = sqlite3.Row
    try:
        return {row["job_id"] for row in conn.execute("SELECT job_id FROM studio_tasks")}
    finally:
        conn.close()


def _age(job_ids, seconds):
    """把几条的 `updated` 推到过去：TTL 裁剪判据要的是「过 7 天」，不是「真等 7 天」。"""
    conn = sqlite3.connect(str(paths.tasks_db()))
    try:
        placeholders = ",".join("?" * len(job_ids))
        conn.execute(f"UPDATE studio_tasks SET updated = ? WHERE job_id IN ({placeholders})",
                     (time.time() - seconds, *job_ids))
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 落库与形状
# ---------------------------------------------------------------------------

def test_record_then_list_returns_row_shape(tmp_path, monkeypatch):
    _pin(tmp_path, monkeypatch)
    task_center.record_snapshot(_snapshot(), page="image")
    # 写放大缓存认「状态签名」：面板每 2s 轮一发，签名没动就不写库
    same = _snapshot()
    same["request"] = {"prompt": "改了提示词也不写"}
    task_center.record_snapshot(same, page="image")

    done = _snapshot(artifacts=["out_0001.png", "out_0001.json"])
    done["status"] = "succeeded"
    done["finished"] = time.time()
    task_center.record_snapshot(done)

    rows = task_center.list_tasks()
    assert len(rows) == 1, "同一条作业落两次是一条，不是两条"
    row = rows[0]
    assert row["job_id"] == "j1"
    assert row["status"] == "succeeded"
    assert row["artifacts"] == ["out_0001.png"], "sidecar `.json` 不算产物（api.py:103）"
    assert row["count"] == 1
    assert row["page"] == "image", "提交时带的页落点要跟着这条活到重启之后"
    assert row["label"] == "一只在雨里的猫"
    assert row["started"] and row["finished"] and row["finished"] > row["started"]
    assert "request_json" not in row and "artifacts_json" not in row, "JSON 两列交出去前要拆回对象"


def test_label_truncates_prompt(tmp_path, monkeypatch):
    _pin(tmp_path, monkeypatch)
    task_center.record_snapshot(_snapshot(prompt="猫" * 200))
    row = task_center.list_tasks()[0]
    assert len(row["label"]) == 40
    assert row["request"]["prompt"] == "猫" * 200, "整份请求留着，标签只是行注"


def test_active_rows_come_first(tmp_path, monkeypatch):
    _pin(tmp_path, monkeypatch)
    now = time.time()
    task_center.record_snapshot(_snapshot("old", "succeeded", created=now - 100))
    task_center.record_snapshot(_snapshot("new", "queued", created=now - 50))
    assert [r["job_id"] for r in task_center.list_tasks()] == ["new", "old"], "进行中的排前面"


def test_page_falls_back_to_family_when_not_given(tmp_path, monkeypatch):
    _pin(tmp_path, monkeypatch)
    video = _snapshot("v1")
    video["kind"] = "video"
    task_center.record_snapshot(video)          # 提交时没带 page（重启后读侧轮到的那一发）
    assert task_center.list_tasks()[0]["page"] == "video", "认不到登记过的页就按家族兜底"


def test_artifact_names_normalize_to_leaf(tmp_path, monkeypatch):
    """引擎交回的产物名是**绝对路径**（`api.py` 直接给 `Path` 串）：落库只留产物根内的相对名。

    整条绝对路径进素材坐标 `output/<绝对路径>`，后端 `files.resolve_in` 一句
    `path_forbidden`「文件名不允许是绝对路径」（真机实测踩到）—— 面板的缩略格与灯箱就是破图。
    """
    _pin(tmp_path, monkeypatch)
    done = _snapshot(artifacts=[
        r"D:\Work\projects\Neo-Studio\data\output\cat_0001.png",
        r"D:\Work\projects\Neo-Studio\data\output\cat_0001.json",
    ])
    done["status"] = "succeeded"
    task_center.record_snapshot(done)
    row = task_center.list_tasks()[0]
    assert row["artifacts"] == ["cat_0001.png"], "留末段文件名：反斜杠与盘符都算分隔符"
    assert row["count"] == 1


def test_missing_flag_says_the_files_are_gone(tmp_path, monkeypatch):
    """成片被「删掉这张」删了，历史行还在：`missing` 说真话，面板据此收起破图。"""
    _pin(tmp_path, monkeypatch)
    out = paths.out_root()
    (out / "cat_0001.png").write_bytes(b"png")
    task_center.record_snapshot(_snapshot("live", "succeeded",
                                          artifacts=[str(out / "cat_0001.png")]))
    rows = {r["job_id"]: r for r in task_center.list_tasks()}
    assert rows["live"]["missing"] is False, "文件在就报 False —— 缩略图正常铺"
    (out / "cat_0001.png").unlink()
    rows = {r["job_id"]: r for r in task_center.list_tasks()}
    assert rows["live"]["missing"] is True, "文件没了行还在：要认得出成片已不在磁盘上"
    task_center.record_snapshot(_snapshot("noart", "failed"))
    rows = {r["job_id"]: r for r in task_center.list_tasks()}
    assert rows["noart"]["missing"] is False, "本来就没有成片的行不算 missing（失败 / 排队中）"


# ---------------------------------------------------------------------------
# 裁剪：上限与 TTL
# ---------------------------------------------------------------------------

def test_prune_keeps_active_and_drops_oldest_terminal(tmp_path, monkeypatch):
    _pin(tmp_path, monkeypatch)
    now = time.time()
    for i in range(task_center.MAX_TASKS + 10):
        task_center.record_snapshot(_snapshot(f"t{i}", "succeeded", created=now - 1000 + i))
    task_center.record_snapshot(_snapshot("live", "running", created=now))
    task_center.reset_write_cache()
    task_center.record_snapshot(_snapshot("trigger", "succeeded", created=now))

    rows = task_center.list_tasks(limit=task_center.MAX_TASKS)
    assert len(rows) == task_center.MAX_TASKS, "超上限就从最旧的终态砍"
    ids = {r["job_id"] for r in rows}
    assert "live" in ids, "进行中的一律不砍"
    assert "t0" not in ids, "最旧的终态先走"


def test_ttl_prunes_old_terminal_only(tmp_path, monkeypatch):
    _pin(tmp_path, monkeypatch)
    task_center.record_snapshot(_snapshot("fresh", "succeeded"))
    task_center.record_snapshot(_snapshot("stale", "succeeded"))
    task_center.record_snapshot(_snapshot("run", "running"))
    _age(["stale", "run"], task_center.TTL_SECONDS + 3600)
    task_center.reset_write_cache()
    task_center.record_snapshot(_snapshot("trigger", "succeeded"))   # 写一发顺带裁剪

    ids = _all_ids()
    assert "stale" not in ids, "终态过 TTL 就裁掉"
    assert "run" in ids, "进行中的过 TTL 也不砍"
    assert "fresh" in ids


# ---------------------------------------------------------------------------
# 重启收失败态 / 写库坏了不能把生成带崩
# ---------------------------------------------------------------------------

def test_mark_stale_active_moves_active_into_failed(tmp_path, monkeypatch):
    _pin(tmp_path, monkeypatch)
    task_center.record_snapshot(_snapshot("q", "queued"))
    task_center.record_snapshot(_snapshot("r", "running"))
    task_center.record_snapshot(_snapshot("s", "succeeded"))
    assert task_center.mark_stale_active() == 2
    rows = {r["job_id"]: r for r in task_center.list_tasks()}
    assert rows["q"]["status"] == "failed" and rows["q"]["error"] == task_center.STALE_MESSAGE
    assert rows["r"]["status"] == "failed"
    assert rows["s"]["status"] == "succeeded", "收尾过的不动"
    assert task_center.mark_stale_active() == 0, "第二次没有可收的了"


def test_write_failure_is_swallowed(tmp_path, monkeypatch):
    _pin(tmp_path, monkeypatch)

    def boom():
        raise sqlite3.OperationalError("disk is gone")

    monkeypatch.setattr(task_center, "_connect", boom)
    task_center.record_snapshot(_snapshot())          # 不抛就是全部判据
    assert task_center.list_tasks() == []
    assert task_center.mark_stale_active() == 0



# ---------------------------------------------------------------------------
# 读侧接口与提交链（落库点在服务侧）
# ---------------------------------------------------------------------------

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


def _run(app, body):
    asyncio.run(_with_server(app, body))


def _app(api):
    return service.build_app(EngineHandle(api=api, unavailable=None), token=TOKEN, dist=None)


def test_submit_records_history_and_page(tmp_path, monkeypatch):
    _pin(tmp_path, monkeypatch)
    api = FakeAPI()

    async def body(s, base):
        async with s.post(f"{base}/engine/image/generate?page=image",
                          json={"prompt": "一只在雨里的猫"}) as r:
            assert r.status == 202
        async with s.get(f"{base}/studio/tasks") as r:
            assert r.status == 200
            data = await r.json()
        assert data["limit"] == task_center.LIST_LIMIT
        rows = data["rows"]
        assert [row["job_id"] for row in rows] == ["j1"]
        assert rows[0]["page"] == "image"
        assert rows[0]["status"] == "queued"
        # 作业跑完：读侧轮一发 `/engine/jobs`，终态就跟着落库
        api.store["j1"]["status"] = "succeeded"
        api.store["j1"]["artifacts"] = ["out_0001.png", "out_0001.json"]
        api.store["j1"]["finished"] = time.time()
        async with s.get(f"{base}/engine/jobs") as r:
            assert r.status == 200
        async with s.get(f"{base}/studio/tasks") as r:
            rows = (await r.json())["rows"]
        assert rows[0]["status"] == "succeeded"
        assert rows[0]["artifacts"] == ["out_0001.png"], "sidecar 不进历史也不进计数"
        assert rows[0]["count"] == 1

    _run(_app(api), body)


def test_tasks_route_clamps_limit(tmp_path, monkeypatch):
    _pin(tmp_path, monkeypatch)
    api = FakeAPI()

    async def body(s, base):
        async with s.post(f"{base}/engine/video/generate?page=video",
                          json={"prompt": "一段雨里的猫"}) as r:
            assert r.status == 202
        async with s.get(f"{base}/studio/tasks?limit=0") as r:
            data = await r.json()
        assert data["limit"] == 1, "越下限钳到 1"
        async with s.get(f"{base}/studio/tasks?limit=99999") as r:
            data = await r.json()
        assert data["limit"] == task_center.MAX_TASKS, "越上限钳到 MAX_TASKS"
        async with s.get(f"{base}/studio/tasks?limit=abc") as r:
            data = await r.json()
        assert data["limit"] == task_center.LIST_LIMIT, "认不出数字回落默认"
        assert [row["job_id"] for row in data["rows"]] == ["v1"]
        assert data["rows"][0]["page"] == "video"

    _run(_app(api), body)


def test_startup_marks_stale_rows(tmp_path, monkeypatch):
    _pin(tmp_path, monkeypatch)
    task_center.record_snapshot(_snapshot("q", "queued"))

    async def body(s, base):
        async with s.get(f"{base}/studio/tasks") as r:
            rows = (await r.json())["rows"]
        assert rows[0]["status"] == "failed", "开机就把上次没收尾的收进失败态"
        assert rows[0]["error"] == task_center.STALE_MESSAGE

    _run(_app(FakeAPI()), body)

