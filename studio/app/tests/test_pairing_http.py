"""配对路由 HTTP 单测：出码 / 兑换 / 一次性 / 局域网未开的显式拒绝。

沿用 test_service.py 的自建测试服口径（不引 pytest-aiohttp / pytest-asyncio）。
"""
import asyncio
import socket

import aiohttp
from aiohttp import web

from neostudio import service
from neostudio.engine_link import EngineHandle
from neostudio.keys import HOST_KEY, PORT_KEY

TOKEN = "b" * 64


class FakeAPI:
    def health(self):
        return {"ok": True, "device": "cpu", "cuda": False, "vram_free_mib": 0,
                "session": {}, "families": []}


def _free_port() -> int:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


async def _serve(app, body, lan: bool):
    port = _free_port()
    # 站点起服前把监听档与端口写进 app：起服后改 app 状态是 aiohttp 弃用路径。
    app[HOST_KEY] = "0.0.0.0" if lan else "127.0.0.1"
    app[PORT_KEY] = port
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", port)
    await site.start()
    try:
        async with aiohttp.ClientSession() as session:
            await body(session, f"http://127.0.0.1:{port}")
    finally:
        await runner.cleanup()



def _run(app, body, lan: bool = False):
    asyncio.run(_serve(app, body, lan))


def _app():
    return service.build_app(EngineHandle(api=FakeAPI(), unavailable=None), token=TOKEN)


def test_pair_token_rejected_when_loopback():
    """局域网监听没开 = 显式拒绝出码，不退回 127.0.0.1 的假码。"""
    async def body(s, base):
        async with s.post(f"{base}/studio/pair/token", json={}) as r:
            assert r.status == 409
            data = await r.json()
            assert data["error"]["code"] == "pair_listen_disabled"

    _run(_app(), body)


def test_pair_info_shape():
    async def body(s, base):
        async with s.get(f"{base}/studio/pair") as r:
            assert r.status == 200
            data = await r.json()
            assert data["listen"] == "loopback"
            assert data["lan_ips"] == []
            assert data["ttl"] == 300
            assert data["direct_url"].endswith(f"?neo_token={TOKEN}")

    _run(_app(), body)


def test_pair_token_issue_and_redeem_flow():
    """出码 → 兑换成功（交出握手 token）→ 同码再用 = pair_token_used。"""
    async def body(s, base):
        async with s.post(f"{base}/studio/pair/token", json={}) as r:
            assert r.status == 201
            issued = await r.json()
        assert "/pair?token=" in issued["pair_url"]
        assert issued["single_use"] is True
        token = issued["pair_token"]

        async with s.get(f"{base}/pair?token={token}") as r:
            assert r.status == 200
            page = await r.text()
            assert "pair_ok" in page
            assert f"neo_token={TOKEN}" in page
            assert r.headers["Cache-Control"] == "no-store"

        async with s.get(f"{base}/pair?token={token}") as r:
            assert r.status == 403
            assert "pair_token_used" in await r.text()

    _run(_app(), body, lan=True)


def test_pair_redeem_without_token_is_explicit_error():
    async def body(s, base):
        async with s.get(f"{base}/pair") as r:
            assert r.status == 403
            page = await r.text()
            assert "pair_token_missing" in page
            assert "<!doctype html>" in page

    _run(_app(), body, lan=True)


def test_pair_redeem_unknown_token():
    async def body(s, base):
        async with s.get(f"{base}/pair?token={'f' * 32}") as r:
            assert r.status == 403
            assert "pair_token_invalid" in await r.text()

    _run(_app(), body, lan=True)


def test_pair_token_issue_lists_lan_ip():
    async def body(s, base):
        async with s.post(f"{base}/studio/pair/token", json={}) as r:
            issued = await r.json()
        assert issued["lan_ip"].startswith("192.168.") or issued["lan_ip"].startswith("10.")
        assert issued["pair_url"].startswith(f"http://{issued['lan_ip']}:")

    _run(_app(), body, lan=True)
