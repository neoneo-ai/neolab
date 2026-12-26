"""aiohttp 路由契约（M6-P0/P1，无 GPU）：stub api 驱动，验证状态码与错误码映射。

口径：`job_not_found` -> 404，其余 `EngineError` -> 400；入队成功 = 202。
不静默降级：非法 JSON、未知家族、越界 cfg 都必须在入队前挡掉。
"""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pytest  # noqa: E402

aiohttp = pytest.importorskip("aiohttp")
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

from neolab.families.base import EngineError  # noqa: E402
from neolab.core.server import create_app  # noqa: E402


class StubAPI:
    def health(self):
        return {"ok": True, "device": "cpu", "families": ["stub"]}

    def manifest(self):
        return {"version": "1.0", "families": {}, "capabilities": {}, "kernels": ["euler"]}

    def models(self):
        return [{"name": "x.safetensors", "role": "dit", "engine_family": "stub"}]

    def submit(self, payload):
        if payload.get("family") == "bad":
            raise EngineError("family_unsupported", "stub 家族未注册")
        return {"id": "j1", "status": "queued", "kind": "image", "request": payload}

    def submit_video(self, payload):
        if payload.get("family") == "bad":
            raise EngineError("family_unsupported", "stub 家族未注册")
        if payload.get("cfg", 1.0) > 1.0:
            raise EngineError("cfg_out_of_range", "guidance 蒸馏权重无负向分支")
        return {"id": "j2", "status": "queued", "kind": "video", "request": payload}

    def submit_batch_video(self, payload):
        if payload.get("family") == "bad":
            raise EngineError("family_unsupported", "stub 家族未注册")
        if not payload.get("prompts"):
            raise EngineError("request_invalid", "prompts must contain at least one non-empty string")
        return {"id": "j3", "status": "queued", "kind": "batch_video", "request": payload}

    def dry_run(self, payload, kind="image"):
        if payload.get("family") == "bad":
            raise EngineError("family_unsupported", "stub 家族未注册")
        return {"family": "stub", "kind": kind, "resolved": True}

    def job(self, job_id):
        if job_id != "j1":
            raise EngineError("job_not_found", f"作业 {job_id!r} 不存在")
        return {"id": "j1", "status": "succeeded"}

    def jobs(self):
        return [{"id": "j1"}]

    def cancel(self, job_id):
        if job_id != "j1":
            raise EngineError("job_not_found", f"作业 {job_id!r} 不存在")
        return {"id": "j1", "status": "cancelled"}

    def unload(self):
        return {"unloaded": True}


def test_routes():
    async def go():
        async with TestClient(TestServer(create_app(StubAPI()))) as client:
            assert (await client.get("/engine/health")).status == 200
            r = await client.get("/engine/manifest")
            assert r.status == 200 and (await r.json())["kernels"] == ["euler"]
            assert (await client.get("/engine/models")).status == 200
            r = await client.post("/engine/image/generate", json={"prompt": "hi"})
            assert r.status == 202 and (await r.json())["status"] == "queued"
            r = await client.post("/engine/image/generate", json={"prompt": "hi", "family": "bad"})
            assert r.status == 400
            assert (await r.json())["error"]["code"] == "family_unsupported"
            r = await client.post("/engine/image/generate", data=b"not json")
            assert r.status == 400
            assert (await r.json())["error"]["code"] == "request_invalid"
            # 视频路由（M7）：入队 202 + kind=video；能力/参数错误同样在入队前挡掉
            r = await client.post("/engine/video/generate", json={"prompt": "hi", "frames": 17})
            assert r.status == 202 and (await r.json())["kind"] == "video"
            r = await client.post("/engine/video/generate", json={"prompt": "hi", "family": "bad"})
            assert r.status == 400
            assert (await r.json())["error"]["code"] == "family_unsupported"
            r = await client.post("/engine/video/generate", json={"prompt": "hi", "cfg": 4.0})
            assert r.status == 400
            assert (await r.json())["error"]["code"] == "cfg_out_of_range"
            r = await client.post("/engine/video/generate", data=b"not json")
            assert r.status == 400
            assert (await r.json())["error"]["code"] == "request_invalid"
            # 批量视频路由：入队 202 + kind=batch_video；prompts 闸在入队前挡掉
            r = await client.post("/engine/video/batch", json={"prompts": ["a", "b"]})
            assert r.status == 202 and (await r.json())["kind"] == "batch_video"
            r = await client.post("/engine/video/batch", json={"prompts": []})
            assert r.status == 400
            assert (await r.json())["error"]["code"] == "request_invalid"
            r = await client.post("/engine/video/batch", json={"prompts": ["a"], "family": "bad"})
            assert r.status == 400
            assert (await r.json())["error"]["code"] == "family_unsupported"
            # 预览路由（dry-run）：解析校验——不入队、不占显存，kind 走查询位
            r = await client.post("/engine/dry-run?kind=image", json={"prompt": "hi"})
            assert r.status == 200 and (await r.json())["kind"] == "image"
            r = await client.post("/engine/dry-run?kind=video", json={"prompt": "hi"})
            assert r.status == 200 and (await r.json())["kind"] == "video"
            r = await client.post("/engine/dry-run?kind=image", json={"prompt": "hi", "family": "bad"})
            assert r.status == 400 and (await r.json())["error"]["code"] == "family_unsupported"
            r = await client.post("/engine/dry-run?kind=bogus", json={"prompt": "hi"})
            assert r.status == 400 and (await r.json())["error"]["code"] == "request_invalid"
            r = await client.post("/engine/dry-run", data=b"not json")
            assert r.status == 400 and (await r.json())["error"]["code"] == "request_invalid"
            assert (await client.get("/engine/jobs")).status == 200
            r = await client.get("/engine/jobs/j1")
            assert r.status == 200 and (await r.json())["status"] == "succeeded"
            r = await client.get("/engine/jobs/zzz")
            assert r.status == 404 and (await r.json())["error"]["code"] == "job_not_found"
            r = await client.post("/engine/jobs/zzz/cancel")
            assert r.status == 404
            r = await client.post("/engine/jobs/j1/cancel")
            assert r.status == 200 and (await r.json())["status"] == "cancelled"
            r = await client.post("/engine/session/unload")
            assert r.status == 200 and (await r.json())["unloaded"] is True

    asyncio.run(go())


def test_app_routes_are_the_contract():
    """路由集合 = 契约，不多不少（Neo-Studio 的 engine_client.py 只按这张表写翻译）。"""
    app = create_app(StubAPI())
    routes = sorted({(r.method, r.resource.get_info().get("path")
                      or r.resource.get_info().get("formatter"))
                     for r in app.router.routes() if r.method != "HEAD"})
    want = [("GET", "/engine/continuation/record"), ("GET", "/engine/health"),
            ("GET", "/engine/jobs"), ("GET", "/engine/jobs/{job_id}"),
            ("GET", "/engine/manifest"), ("GET", "/engine/models"),
            ("POST", "/engine/dry-run"), ("POST", "/engine/image/batch"),
            ("POST", "/engine/image/generate"),
            ("POST", "/engine/jobs/{job_id}/cancel"),
            ("POST", "/engine/session/load"), ("POST", "/engine/session/unload"),
            ("POST", "/engine/video/batch"), ("POST", "/engine/video/generate")]
    assert routes == want
