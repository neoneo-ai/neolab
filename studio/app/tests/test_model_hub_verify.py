"""model_hub 校验与批量取件（无网络、无 GPU）：sha256 读回、`.bad` 隔离、磁盘对账、批量原子性。

口径对齐引擎 `acquire.py`：校验失败保留现场（`.part` 改名 `.bad`）+ 显式 code；
磁盘不足 = `disk_full`（留 margin）；批量 = 先整批解析 + 放行，再一起入队。
"""
import asyncio
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from neostudio import model_hub
from neostudio.model_hub import HubError

CATALOG = {
    "items": [
        {"id": "i1", "category": "diffusion_models/Stub", "files": ["stub_a.safetensors"],
         "sources": [{"source": "modelscope", "repo": "org/stub",
                      "path": "stub_a.safetensors", "sha256": "a" * 64, "size_bytes": 1000}]},
        {"id": "i2", "category": "text_encoders", "files": ["stub_b.safetensors"],
         "sources": [{"source": "modelscope", "repo": "org/stub2",
                      "path": "sub/stub_b.safetensors", "sha256": "b" * 64, "size_bytes": 2000}]},
        {"id": "b1", "category": "vae", "files": [],
         "sources": [{"source": "modelscope", "repo": "org/browse", "path": "",
                      "sha256": "c" * 64, "size_bytes": 3000}]},
    ]
}
SETTINGS = {"source": "modelscope"}


def _st(dest: Path, sha256: str = "", size_bytes: int = 0) -> dict:
    return {"dest": str(dest), "sha256": sha256, "size_bytes": size_bytes,
            "state": "running", "cancel": False, "note": "", "error": "", "code": ""}


# ---------------------------------------------------------------- 校验位透传
def test_resolve_request_passes_verify_fields():
    plan = model_hub.resolve_request({"item_id": "i1"}, SETTINGS, CATALOG)
    assert plan["sha256"] == "a" * 64 and plan["size_bytes"] == 1000


def test_resolve_request_browse_item_carries_no_digest():
    # 整仓浏览挑的文件：清单摘要安不到它头上（宁可不校验，不可校验错）
    plan = model_hub.resolve_request({"item_id": "b1", "path": "picked.bin"}, SETTINGS, CATALOG)
    assert plan["sha256"] == "" and plan["size_bytes"] == 0


# ---------------------------------------------------------------- 读回校验
def test_verify_part_checksum_mismatch_quarantines(tmp_path):
    dest = tmp_path / "stub_a.safetensors"
    part, meta = model_hub.part_paths(dest)
    part.write_bytes(b"corrupted content")
    st = _st(dest, sha256="a" * 64, size_bytes=13)
    ok = asyncio.run(model_hub._verify_part(st, part, meta))
    assert ok is False
    assert not part.exists()
    bad = dest.with_name(dest.name + model_hub.BAD_SUFFIX)
    assert bad.exists() and bad.read_bytes() == b"corrupted content"   # 保留现场，不静默删
    assert st["state"] == "error" and st["code"] == "checksum_mismatch"
    assert "a" * 64 in st["error"] and ".bad" in st["error"]


def test_verify_part_ok_restores_running(tmp_path):
    dest = tmp_path / "ok.safetensors"
    payload = b"good content"
    part, meta = model_hub.part_paths(dest)
    part.write_bytes(payload)
    st = _st(dest, sha256=hashlib.sha256(payload).hexdigest(), size_bytes=len(payload))
    assert asyncio.run(model_hub._verify_part(st, part, meta)) is True
    assert st["state"] == "running" and part.exists()      # 落位是调用侧的事（os.replace）


def test_verify_part_size_mismatch_without_hash(tmp_path):
    dest = tmp_path / "size.safetensors"
    part, meta = model_hub.part_paths(dest)
    part.write_bytes(b"12345")
    st = _st(dest, size_bytes=999)
    ok = asyncio.run(model_hub._verify_part(st, part, meta))
    assert ok is False
    assert st["state"] == "error" and st["code"] == "size_mismatch"
    assert dest.with_name(dest.name + ".bad").exists()


def test_verify_part_cancel_during_hash(tmp_path):
    dest = tmp_path / "cancel.safetensors"
    part, meta = model_hub.part_paths(dest)
    part.write_bytes(b"x" * 64)
    st = _st(dest, sha256=hashlib.sha256(b"x" * 64).hexdigest())
    st["cancel"] = True                     # 校验期间按的取消：校验完即认
    assert asyncio.run(model_hub._verify_part(st, part, meta)) is False
    assert st["state"] == "cancelled" and not part.exists()   # 取消清断点


# ---------------------------------------------------------------- 磁盘对账
def test_check_disk_full_raises_with_margin(tmp_path, monkeypatch):
    monkeypatch.setattr(model_hub.shutil, "disk_usage",
                        lambda probe: SimpleNamespace(free=1024))
    with pytest.raises(HubError) as exc:
        model_hub._check_disk(tmp_path, 1)
    assert exc.value.code == "disk_full" and exc.value.status == 409
    assert "GB" in exc.value.message


def test_check_disk_ignores_unknown_free(tmp_path, monkeypatch):
    def boom(probe):
        raise OSError("probe failed")
    monkeypatch.setattr(model_hub.shutil, "disk_usage", boom)
    model_hub._check_disk(tmp_path, 2 ** 30)    # 读不到余量：不拦路，让写本身说话


# ---------------------------------------------------------------- 批量取件
def test_start_batch_atomic_reject(monkeypatch):
    """任一条被拒整批不动：未知条目在入队前就炸，队列保持空。"""
    async def fake_loop(settings):        # worker 不真跑（批量在解析期就该被拒）
        return None
    monkeypatch.setattr(model_hub, "_worker_loop", fake_loop)
    with pytest.raises(HubError) as exc:
        asyncio.run(model_hub.start_batch({"item_ids": ["i1", "nope"]}, SETTINGS, CATALOG))
    assert exc.value.code == "item_not_found"
    snap = model_hub.snapshot()
    assert snap["queue"] == [] and snap["active"] is None
    model_hub.reset_hub_state()


def test_start_batch_queues_all(monkeypatch):
    calls = []
    monkeypatch.setattr(model_hub, "_check_disk", lambda root, needed: calls.append(needed))

    async def fake_loop(settings):
        return None
    monkeypatch.setattr(model_hub, "_worker_loop", fake_loop)
    snap = asyncio.run(model_hub.start_batch({"item_ids": ["i1", "i2", "i1"]},
                                             SETTINGS, CATALOG))
    assert len(snap["queue"]) == 2                       # 重复 id 去重
    assert calls == [3000]                              # 批量级对账按 size_bytes 总和
    model_hub.reset_hub_state()


def test_start_batch_empty_rejected():
    with pytest.raises(HubError) as exc:
        asyncio.run(model_hub.start_batch({"item_ids": []}, SETTINGS, CATALOG))
    assert exc.value.code == "batch_empty"


# ---------------------------------------------------------------- 路由
def test_start_batch_route_rejects_empty_body():
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    async def go():
        app = web.Application()
        app.add_routes(model_hub.routes)
        async with TestClient(TestServer(app)) as client:
            r = await client.post("/studio/models/hub/start_batch", json={})
            assert r.status == 400
            body = await r.json()
            assert body["success"] is False and body["code"] == "batch_empty"

    asyncio.run(go())