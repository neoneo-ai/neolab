"""取件 hub 判据（P1）：断点续传、暂停 / 取消、落点边界、仓库放行、队列接力。

钉的是 `app/neostudio/model_hub.py`。跑法全程**不碰外网**：起一枚本地假 CDN
（aiohttp，支持 `Range` / `206` / 中途掐线 / 换 ETag），把 hub 的 HF 端点指到它身上 ——
断点续传这种东西只在真流上测得出来，桩函数测的是我自己的想象。

判据清单：
1) 落点 = 模型根 / 清单目录 / 期望文件名，`.part` 与 `.part.meta.json` 落定即清；
2) 中途掐线 → 状态 error + 断点保留；重下带 `Range`，最终字节与源逐位一致；
3) 暂停留断点（`.part` + meta 都在），续传从断点字节起；取消清断点；
4) 断点与本次不一致 / 服务端 ETag 变了 → 清掉旧断点重下，且明说是为什么；
5) 完整性只吃字节数：半截的一律不改名落位（模型根里不许出现半文件）；
6) 放行：仓库必须在缺口清单里，路径要么清单声明过、要么在实时文件树里对得上；
   落名必须是引擎认得的期望文件（写歪了引擎看不见）；
7) 队列：一次一条，后点的自动接力，历史留痕；
8) 路由全程不吃引擎就绪。
"""
import asyncio
import hashlib
import json
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from neostudio import model_catalog, model_hub, paths, service
from neostudio.engine_link import EngineHandle

TOKEN = "0" * 64
KB = 1024

# 假 CDN 的文件表：仓库内路径 → 字节内容（真字节，判据逐位比对）
FILES = {
    "vae/qwen_image_vae.safetensors": b"V" * (300 * KB),
    "text_encoders/qwen3vl_4b_fp8_scaled.safetensors": b"T" * (220 * KB),
    "split_files/diffusion_models/qwen_image_2.1_int8_convrot.safetensors": b"D" * (400 * KB),
}


def cdn_app(cdn_state: dict):
    """假 CDN：HF 形状的文件接口 + 带 Range 的 resolve 端点（可掐线、可换 ETag）。"""

    async def resolve(request: web.Request) -> web.Response:
        tail = request.match_info["tail"]
        data = FILES.get(tail)
        if data is None:
            return web.Response(status=404, text="no such file")
        rng = request.headers.get("Range") or ""
        cdn_state["requests"].append({"repo": request.match_info["repo"], "tail": tail, "range": rng,
                                      "auth": request.headers.get("Authorization")})
        etag = cdn_state["etags"].pop(0) if cdn_state.get("etags") else cdn_state["etag"]
        start = 0
        if rng.startswith("bytes=") and cdn_state.get("range_ok", True):
            start = int(rng[len("bytes="):].split("-")[0])
            if start > len(data):
                return web.Response(status=416)
        headers = {"ETag": etag}
        if start:
            headers["Content-Range"] = f"bytes {start}-{len(data) - 1}/{len(data)}"
        abort = cdn_state.get("abort_after")
        if abort and not start and len(data) > abort:
            # 声明了全长再掐线：客户端看到的正是「源断了」（Content-Length 对不上）
            resp = web.StreamResponse(status=200, headers={**headers, "Content-Length": str(len(data))})
            await resp.prepare(request)
            await resp.write(data[:abort])
            await resp.force_close()
            return resp
        delay = cdn_state.get("delay")
        if delay:
            # 慢放：一块一块发，暂停 / 取消才有「中途」可按
            resp = web.StreamResponse(status=206 if start else 200,
                                      headers={**headers, "Content-Length": str(len(data) - start)})
            await resp.prepare(request)
            for at in range(start, len(data), 48 * KB):
                await resp.write(data[at:at + 48 * KB])
                await asyncio.sleep(delay)
            await resp.write_eof()
            return resp
        return web.Response(status=206 if start else 200, body=data[start:],
                            headers={**headers, "Content-Length": str(len(data) - start)})

    async def api_model(request: web.Request) -> web.Response:
        body = {"id": request.match_info["repo"],
                "siblings": [{"rfilename": p, "lfs": {"size": len(d)}} for p, d in FILES.items()]}
        return web.json_response(body)

    app = web.Application()
    app.add_routes([web.get("/models/{repo:[^/]+/[^/]+}/resolve/main/{tail:.*}", resolve),
                    web.get("/api/models/{repo:[^/]+/[^/]+}", api_model)])
    return app


def hub_app():
    """引擎离线也建得起 app：取件路由全程不吃引擎就绪。"""
    return service.build_app(
        EngineHandle(api=None, unavailable={"code": "engine_unavailable", "message": "测试：引擎未启动"}),
        token=TOKEN, dist=None)


async def _serve(app: web.Application) -> tuple:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, f"http://127.0.0.1:{runner.addresses[0][1]}"


async def _state(session, base: str) -> dict:
    async with session.get(f"{base}/studio/models/hub/state") as resp:
        return await resp.json()


async def _post(session, base: str, route: str, payload: dict) -> tuple:
    async with session.post(f"{base}{route}", json=payload) as resp:
        return resp.status, await resp.json()


async def _settle(session, base: str, timeout: float = 40.0) -> dict:
    """轮到队列空、当前条落定为止（done / error / paused / cancelled 都算落定）。"""
    loop = asyncio.get_running_loop()
    data: dict = {}
    until = loop.time() + timeout
    while loop.time() < until:
        data = await _state(session, base)
        active, queue = data.get("active"), data.get("queue") or []
        if active and active.get("state") in ("done", "error", "paused", "cancelled") and not queue:
            return data
        await asyncio.sleep(0.05)
    raise AssertionError(f"取件没在 {timeout}s 内落定：{(data.get('active'), data.get('queue'))}")


async def _running(session, base: str, want_bytes: bool = True, timeout: float = 25.0) -> dict:
    """等当前条进入 running（可选等到已收到字节）：暂停 / 取消要在流上按，不能按在队列里。"""
    loop = asyncio.get_running_loop()
    active: dict = {}
    until = loop.time() + timeout
    while loop.time() < until:
        active = (await _state(session, base)).get("active") or {}
        if active.get("state") == "running" and (not want_bytes or active.get("done", 0) > 0):
            return active
        await asyncio.sleep(0.02)
    raise AssertionError(f"取件没在 {timeout}s 内进入 running：{active}")


async def _both(cdn_state: dict, main) -> None:
    """一把跑完：假 CDN 与 hub 同进程同事件循环，用完就收（hub 状态在 finally 摘干净）。"""
    cdn_runner, cdn_base = await _serve(cdn_app(cdn_state))
    hub_runner, hub_base = await _serve(hub_app())
    async with aiohttp.ClientSession() as session:
        await _post(session, hub_base, "/studio/models/hub/settings",
                    {"hf_endpoint": cdn_base, "source": "huggingface"})
        try:
            await main(session, hub_base, cdn_base)
        finally:
            model_hub.reset_hub_state()
            await hub_runner.cleanup()
            await cdn_runner.cleanup()


def _cdn(**over) -> dict:
    return dict({"requests": [], "etag": "e1", "etags": [], "range_ok": True}, **over)


def _target(rel: str) -> Path:
    return paths.model_root() / Path(*[p for p in rel.split("/") if p])


def _snapshot_of(root: Path) -> dict:
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            out[path.relative_to(root).as_posix()] = path.stat().st_size
    return out


@pytest.fixture(autouse=True)
def _hub_dirs(tmp_path, monkeypatch):
    """模型根与数据根都钉进 tmp，并把 hub 的进程内状态摘干净（跨测试不串进度）。"""
    monkeypatch.setenv("NEO_STUDIO_INSTALL_DIR", str(tmp_path / "install"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path / "data"))
    root = tmp_path / "models"
    monkeypatch.setenv("NEO_MODEL_ROOT", str(root))
    paths.reset_path_cache()
    paths.ensure_dirs()
    root.mkdir(parents=True, exist_ok=True)
    model_hub.reset_hub_state()
    model_hub._file_cache.clear()
    yield root
    model_hub.reset_hub_state()
    model_hub._file_cache.clear()
    paths.reset_path_cache()


@pytest.fixture(autouse=True)
def _engine_catalog_present():
    """放行真源 = 引擎仓库的缺口清单：仓库不在位就整个模块跳过。

    hub 的仓库 / 路径 / 落名放行判据全吃清单（`catalog_index` → `model_catalog.load_catalog`），
    清单不在位就没有放行可言 —— 整条跳过，不拿假想清单测判据。
    """
    file = model_catalog.catalog_path()
    if not file.is_file():
        pytest.skip(f"引擎仓库清单不在位（取件放行真源）：{file}")


@pytest.fixture(autouse=True)
def _catalog_checksums_follow_fake_cdn(monkeypatch):
    """清单校验位换成假 CDN 字节现算的 sha256/size_bytes，校验链路在 HTTP 流里真跑真过。

    hub 落位前读回校验（与引擎 `acquire.download_file` 同口径）吃清单的 sha256 ——
    真清单带的是真文件哈希（几百 MB 级），假 CDN 发的是填充字节，原样透传必得
    `checksum_mismatch`，整条下载流全灭。这里把校验位按 `FILES` 现算：校验真跑、
    真过，坏流判据（掐线 / 换源 / ETag）也仍走完整校验段。`FILES` 对不上的路径
    置空不校验（宁可不校验，不可校验错）。放行判据（仓库 / 路径 / 落名）照吃
    真清单，不拿假想清单。
    """
    real = model_catalog.load_catalog
    by_path = {k.lower(): v for k, v in FILES.items()}

    def patched(path=None):
        cat = real(path)
        for item in cat.get("items", []):
            for src in item.get("sources", []):
                data = by_path.get(str(src.get("path") or "").strip().lower())
                src["sha256"] = hashlib.sha256(data).hexdigest() if data else ""
                src["size_bytes"] = len(data) if data else 0
        return cat

    monkeypatch.setattr(model_catalog, "load_catalog", patched)


# ---------------------------------------------------------------------------
# 1. 取件落盘（模型根 / 清单目录 / 期望文件名）
# ---------------------------------------------------------------------------

def test_hub_download_lands_in_catalog_dir():
    async def main(session, base, cdn_base):
        status, data = await _post(session, base, "/studio/models/hub/start", {"item_id": "krea2/vae"})
        assert status == 202, data
        assert data["active"]["state"] == "queued", data
        settled = await _settle(session, base)
        active = settled["active"]
        assert active["state"] == "done", active
        assert active["dest_rel"] == "vae/qwen_image_vae.safetensors", active
        assert active["pct"] == 100.0 and active["eta_s"] is None, active
        dest = _target(active["dest_rel"])
        assert dest.is_file() and dest.read_bytes() == FILES["vae/qwen_image_vae.safetensors"]
        part, meta = model_hub.part_paths(dest)
        assert not part.exists() and not meta.exists(), "落定即清断点：`.part` 不该留在模型根里"
        assert settled["history"][0]["item_id"] == "krea2/vae", settled["history"]
        assert settled["history"][0]["rel"] == active["dest_rel"]
        # 快照不把内部旗标与绝对路径交给前端
        assert "dest" not in active and "cancel" not in active and "pause" not in active, active
        assert settled["settings"]["hf_endpoint"] == cdn_base, settled["settings"]

    asyncio.run(_both(_cdn(), main))


def test_hub_resume_after_source_interrupt_keeps_part():
    """源中途掐线 → 状态 error + 断点保留；重下必须带 `Range`，最终字节逐位对得上。"""
    abort_at = 100 * KB
    cdn = _cdn(abort_after=abort_at)

    async def main(session, base, cdn_base):
        status, _ = await _post(session, base, "/studio/models/hub/start", {"item_id": "krea2/vae"})
        assert status == 202, status
        first = await _settle(session, base)
        assert first["active"]["state"] == "error", first["active"]
        assert first["active"]["code"] == "source_interrupt", first["active"]
        dest = _target("vae/qwen_image_vae.safetensors")
        part, meta = model_hub.part_paths(dest)
        assert part.is_file() and part.stat().st_size == abort_at, "断点要留在盘上，不白下"
        assert meta.is_file(), "续传要元数据（源 / 仓库 / 路径 / 总长 / ETag）"
        stored = json.loads(meta.read_text(encoding="utf-8"))
        assert stored["total"] == len(FILES["vae/qwen_image_vae.safetensors"]), stored
        assert stored["repo"] == "comfy-org/krea-2" and stored["path"].endswith("qwen_image_vae.safetensors")
        assert not dest.exists(), "半截的文件不许进模型根"

        cdn["abort_after"] = None   # 源修好了：接着上次那截继续
        status, _ = await _post(session, base, "/studio/models/hub/start", {"item_id": "krea2/vae"})
        assert status == 202, status
        settled = await _settle(session, base)
        assert settled["active"]["state"] == "done", settled["active"]
        assert dest.read_bytes() == FILES["vae/qwen_image_vae.safetensors"], "续传拼出来的必须与源逐位一致"
        assert not part.exists() and not meta.exists()
        ranges = [r["range"] for r in cdn["requests"]]
        assert ranges[0] == "" and ranges[1] == f"bytes={abort_at}-", ranges

    asyncio.run(_both(cdn, main))


def test_hub_pause_keeps_part_and_resume_continues_from_offset(monkeypatch):
    """暂停 = 留断点（`.part` + meta 都在）；续传从断点字节起，不多下一遍。"""
    monkeypatch.setattr(model_hub, "CHUNK_SIZE", 64 * KB)   # 小片才切得出「中途」
    cdn = _cdn(delay=0.06)                                  # 慢放：暂停要按在流上

    async def main(session, base, cdn_base):
        status, _ = await _post(session, base, "/studio/models/hub/start", {"item_id": "krea2/vae"})
        assert status == 202, status
        await _running(session, base)
        status, data = await _post(session, base, "/studio/models/hub/pause", {})
        assert status == 200 and data["paused"] is True, data
        settled = await _settle(session, base)
        active = settled["active"]
        assert active["state"] == "paused", active
        dest = _target("vae/qwen_image_vae.safetensors")
        part, meta = model_hub.part_paths(dest)
        assert part.is_file() and meta.is_file(), "暂停是「晚点接着下」，断点必须原样在"
        paused_at = part.stat().st_size
        assert 0 < paused_at < len(FILES["vae/qwen_image_vae.safetensors"])
        assert active["done"] == paused_at, (active, paused_at)

        status, _ = await _post(session, base, "/studio/models/hub/start", {"item_id": "krea2/vae"})
        assert status == 202, status
        settled = await _settle(session, base)
        assert settled["active"]["state"] == "done", settled["active"]
        assert dest.read_bytes() == FILES["vae/qwen_image_vae.safetensors"]
        assert not part.exists() and not meta.exists()
        assert cdn["requests"][-1]["range"] == f"bytes={paused_at}-", cdn["requests"]

    asyncio.run(_both(cdn, main))


def test_hub_cancel_clears_part(monkeypatch):
    """取消 = 「这个不要了」：断点与 `.part` 一起清，模型根里不留半文件。"""
    monkeypatch.setattr(model_hub, "CHUNK_SIZE", 48 * KB)
    cdn = _cdn(delay=0.06)

    async def main(session, base, cdn_base):
        status, _ = await _post(session, base, "/studio/models/hub/start", {"item_id": "krea2/vae"})
        assert status == 202, status
        await _running(session, base)
        status, data = await _post(session, base, "/studio/models/hub/cancel", {})
        assert status == 200 and data["cancelled"] is True, data
        settled = await _settle(session, base)
        assert settled["active"]["state"] == "cancelled", settled["active"]
        dest = _target("vae/qwen_image_vae.safetensors")
        part, meta = model_hub.part_paths(dest)
        assert not dest.exists() and not part.exists() and not meta.exists(), "取消不留占盘垃圾"

    asyncio.run(_both(cdn, main))


def test_hub_queue_advances_and_records_history():
    """补齐面板连点两条：一次一条，前一条落定自动接力，两条都进历史。"""
    cdn = _cdn()

    async def main(session, base, cdn_base):
        status, data = await _post(session, base, "/studio/models/hub/start", {"item_id": "krea2/vae"})
        assert status == 202, status
        status, data = await _post(session, base, "/studio/models/hub/start", {"item_id": "krea2/te"})
        assert status == 202, status
        assert len(data["queue"]) == 1, data      # 后点的那条进队列，不抢当前条的带宽
        settled = await _settle(session, base)
        rels = {item["rel"] for item in settled["history"]}
        assert rels == {"vae/qwen_image_vae.safetensors",
                        "text_encoders/qwen3vl_4b_fp8_scaled.safetensors"}, settled["history"]
        for rel in rels:
            assert _target(rel).read_bytes() == FILES[rel], rel
        assert settled["queue"] == [], settled

    asyncio.run(_both(cdn, main))


def test_hub_existing_file_short_circuits_network():
    """本机已有：不发网络、不落断点，直接报「已就位」—— 缺口面板点重了钮不该重下 13 GB。"""
    cdn = _cdn()

    async def main(session, base, cdn_base):
        dest = _target("vae/qwen_image_vae.safetensors")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"already-here")
        status, _ = await _post(session, base, "/studio/models/hub/start", {"item_id": "krea2/vae"})
        assert status == 202, status
        settled = await _settle(session, base)
        assert settled["active"]["state"] == "done", settled["active"]
        assert "本机已有" in settled["active"]["note"], settled["active"]
        assert dest.read_bytes() == b"already-here", "已有文件不许被覆盖"
        assert cdn["requests"] == [], "这一发根本没联网"

    asyncio.run(_both(cdn, main))


def test_hub_stale_part_from_other_file_is_cleared_with_note():
    """断点是别人家的（换了源 / 换了仓库路径）：清掉重下，并把原因写在快照里，不甩给用户删文件。"""
    cdn = _cdn()

    async def main(session, base, cdn_base):
        dest = _target("vae/qwen_image_vae.safetensors")
        dest.parent.mkdir(parents=True, exist_ok=True)
        part, meta = model_hub.part_paths(dest)
        part.write_bytes(b"x" * (12 * KB))
        model_hub.write_resume_meta(meta, {"source": "huggingface", "repo": "comfy-org/qwen3-vl",
                                          "path": "text_encoders/other.safetensors",
                                          "total": 99 * KB, "etag": "e1", "done": 12 * KB})
        status, _ = await _post(session, base, "/studio/models/hub/start", {"item_id": "krea2/vae"})
        assert status == 202, status
        settled = await _settle(session, base)
        assert settled["active"]["state"] == "done", settled["active"]
        assert "不一致" in settled["active"]["note"], settled["active"]
        assert dest.read_bytes() == FILES["vae/qwen_image_vae.safetensors"]
        assert not part.exists() and not meta.exists()
        assert cdn["requests"][0]["range"] == "", "旧断点清了就得从 0 下，不能带 Range"

    asyncio.run(_both(cdn, main))


def test_hub_source_etag_change_restarts_clean():
    """续传时服务端 ETag 变了（文件被换过）：接着旧断点拼出来的就是坏文件，清断点重下。"""
    cdn = _cdn(abort_after=80 * KB, etags=["e1", "e2", "e2"])

    async def main(session, base, cdn_base):
        status, _ = await _post(session, base, "/studio/models/hub/start", {"item_id": "krea2/vae"})
        assert status == 202, status
        first = await _settle(session, base)
        assert first["active"]["state"] == "error", first["active"]
        dest = _target("vae/qwen_image_vae.safetensors")
        part, meta = model_hub.part_paths(dest)
        assert part.is_file() and meta.is_file()
        cdn["abort_after"] = None
        status, _ = await _post(session, base, "/studio/models/hub/start", {"item_id": "krea2/vae"})
        assert status == 202, status
        settled = await _settle(session, base)
        assert settled["active"]["state"] == "done", settled["active"]
        assert "ETag" in settled["active"]["note"], settled["active"]
        assert dest.read_bytes() == FILES["vae/qwen_image_vae.safetensors"]
        ranges = [r["range"] for r in cdn["requests"]]
        assert ranges[0] == "" and ranges[1].startswith("bytes=") and ranges[2] == "", ranges

    asyncio.run(_both(cdn, main))


# ---------------------------------------------------------------------------
# 2. 放行边界（清单外的仓库 / 路径 / 落名一律不代取）
# ---------------------------------------------------------------------------

BROWSE_PICK = "split_files/diffusion_models/qwen_image_2.1_int8_convrot.safetensors"


def test_hub_browse_only_item_requires_live_tree_pick():
    """整仓浏览条目（清单 `path` 为空）：不编造 URL —— 挑中的文件必须在实时仓库树里对得上。"""
    cdn = _cdn()

    async def main(session, base, cdn_base):
        async with session.get(f"{base}/studio/models/gaps") as resp:
            gaps = await resp.json()
        item = next(i for i in gaps["items"] if i["id"] == "qwen21/dit")
        assert item["sources"][0]["path"] == "", item["sources"]

        # 不挑文件就点取件 → 显式说「清单只认到仓库」
        status, data = await _post(session, base, "/studio/models/hub/start", {"item_id": "qwen21/dit"})
        assert status == 400 and data["code"] == "path_missing", data

        # 挑一个仓库树里不存在的文件 → 拒（放行判据来自实时文件树，不在请求体里）
        status, data = await _post(session, base, "/studio/models/hub/start",
                                   {"item_id": "qwen21/dit",
                                    "path": "split_files/diffusion_models/qwen_image_2.1_bf16.safetensors"})
        assert status == 404 and data["code"] == "path_not_in_repo", data

        # 挑中树里真有的那一发：落名 = 内核认的期望名，落点 = 清单目录
        status, data = await _post(session, base, "/studio/models/hub/start",
                                   {"item_id": "qwen21/dit", "path": BROWSE_PICK})
        assert status == 202, data
        settled = await _settle(session, base)
        active = settled["active"]
        assert active["state"] == "done", active
        assert active["dest_rel"] == f"{item['category']}/{item['files'][0]}", active
        assert _target(active["dest_rel"]).read_bytes() == FILES[BROWSE_PICK]

    asyncio.run(_both(cdn, main))


def test_hub_rejects_requests_outside_the_catalog():
    """这条路由能写盘：清单外的条目 / 路径 / 落名，连同路径穿越的形状，逐条显式拒。"""
    cdn = _cdn()

    async def main(session, base, cdn_base):
        cases = [
            ({"item_id": "not-in-catalog/x"}, 404, "item_not_found"),
            # 精确条目挑别的路径 = 想借这一条的落点下别的文件
            ({"item_id": "krea2/vae", "path": "vae/some_other.safetensors"}, 400, "path_not_declared"),
            # 落名必须是引擎认得的那一个：写歪了文件躺在盘上而引擎看不见
            ({"item_id": "krea2/vae", "filename": "my_favorite_vae.safetensors"}, 400, "name_not_in_catalog"),
            ({"item_id": "krea2/vae", "filename": "../../../windows/system32/evil.safetensors"},
             400, "name_not_in_catalog"),
            ({"item_id": "krea2/vae", "source": "civitai"}, 400, "source_unknown"),
        ]
        for payload, want_status, want_code in cases:
            status, data = await _post(session, base, "/studio/models/hub/start", payload)
            assert (status, data.get("code")) == (want_status, want_code), (payload, status, data)
        # 全程没落盘、没联网
        assert _snapshot_of(paths.model_root()) == {}, _snapshot_of(paths.model_root())
        assert cdn["requests"] == []

    asyncio.run(_both(cdn, main))


def test_hub_files_route_lists_catalog_repo_only():
    """整仓浏览的文件清单：只列缺口清单里的仓库，别的仓库（任意主机）按 403 拒。"""
    cdn = _cdn()

    async def main(session, base, cdn_base):
        status, data = await _post(session, base, "/studio/models/hub/files",
                                   {"source": "huggingface", "repo": "Comfy-Org/Krea-2"})
        assert status == 200, data
        listed = {f["path"] for f in data["files"]}
        assert listed == set(FILES), listed
        by_path = {f["path"]: f for f in data["files"]}
        assert by_path["vae/qwen_image_vae.safetensors"]["item_id"] == "krea2/vae", by_path
        assert by_path["vae/qwen_image_vae.safetensors"]["category"] == "vae", by_path
        assert by_path[BROWSE_PICK]["category"] == "diffusion_models", by_path
        assert by_path["vae/qwen_image_vae.safetensors"]["size"] == len(FILES["vae/qwen_image_vae.safetensors"])

        status, data = await _post(session, base, "/studio/models/hub/files",
                                   {"source": "huggingface", "repo": "openai/gpt-oss"})
        assert status == 403 and data["code"] == "repo_not_allowed", data
        status, data = await _post(session, base, "/studio/models/hub/files",
                                   {"source": "huggingface", "repo": "just-a-name"})
        assert status == 400 and data["code"] == "repo_invalid", data

    asyncio.run(_both(cdn, main))


def test_hub_state_route_shape_without_engine():
    """引擎离线也要答：进度面板一进来就得有一份空快照 + 设置，不能吃了引擎闸门才回。"""
    cdn = _cdn()

    async def main(session, base, cdn_base):
        data = await _state(session, base)
        assert data["success"] is True and data["active"] is None and data["queue"] == []
        assert data["model_root"].replace("\\", "/").endswith("models"), data["model_root"]
        assert data["sources"] == ["modelscope", "huggingface"], data["sources"]
        assert set(data["settings"]) == {"source", "hf_endpoint", "hf_token", "ms_token",
                                         "hf_token_set", "ms_token_set",
                                         "timeout_total", "sock_read"}, data["settings"]
        assert data["settings"]["hf_token"] == "" and data["settings"]["hf_token_set"] is False, \
            "读侧只回「填过没有」：面板每秒重画，明文进页面就是进 devtools"

        # 镜像端点只认 http(s) 绝对地址：垃圾值回落官方端点（拼进 URL 的碎片比空值更难查）
        status, saved = await _post(session, base, "/studio/models/hub/settings",
                                    {"hf_endpoint": "https://hf-mirror.com/", "source": "modelscope"})
        assert status == 200, saved
        assert saved["settings"]["hf_endpoint"] == "https://hf-mirror.com", saved
        assert saved["settings"]["source"] == "modelscope", saved
        _, saved = await _post(session, base, "/studio/models/hub/settings", {"hf_endpoint": "hf-mirror"})
        assert saved["settings"]["hf_endpoint"] == model_hub.HF_DEFAULT_ENDPOINT, saved
        _, saved = await _post(session, base, "/studio/models/hub/settings", {"source": "civitai"})
        assert saved["settings"]["source"] == "modelscope", saved
        assert model_hub.settings_path().parent == paths.configs_dir()

        # 没有进行中任务时，暂停 / 取消都是「没按到东西」，不是错误
        assert (await _post(session, base, "/studio/models/hub/pause", {}))[1]["paused"] is False
        assert (await _post(session, base, "/studio/models/hub/cancel", {}))[1]["cancelled"] is False
        assert (await _post(session, base, "/studio/models/hub/start", {"item_id": "nope"}))[0] == 404

    asyncio.run(_both(cdn, main))


def test_hub_token_saves_to_disk_stays_out_of_the_page_and_on_the_wire():
    """受限仓库那一发的三条边界：Token 落盘要有、回前端要空、出网请求头要带。

    面板每 ~1s 重画一次，读侧回显等于把 Token 摆进 devtools 与 console 历史；面板要的只是
    「这一格填过没有」（`*_set`）。清除必须显式发空串 —— 留空保存不许顺手清（保存源与端点
    那一发不该连带清掉凭证）。
    """
    cdn = _cdn()
    secret = "hf_secret_" + "k" * 24

    async def main(session, base, cdn_base):
        status, saved = await _post(session, base, "/studio/models/hub/settings", {"hf_token": secret})
        assert status == 200, saved
        assert saved["settings"]["hf_token"] == "", saved
        assert saved["settings"]["hf_token_set"] is True, saved
        assert secret not in json.dumps(saved), "Token 明文不许回前端"
        assert model_hub.load_settings()["hf_token"] == secret, "落盘要有，重启才不用重填"

        assert secret not in json.dumps(await _state(session, base)), "快照里也不许带 Token"

        assert (await _post(session, base, "/studio/models/hub/start", {"item_id": "krea2/vae"}))[0] == 202
        settled = await _settle(session, base)
        assert settled["active"]["state"] == "done", settled["active"]
        got = [r.get("auth") for r in cdn["requests"]]
        assert got and all(auth == f"Bearer {secret}" for auth in got), \
            f"受限仓库全靠这一发请求头：{got}"

        # 只发源与端点：凭证连带被清是最难查的坑
        _, saved = await _post(session, base, "/studio/models/hub/settings",
                               {"source": "huggingface", "hf_endpoint": cdn_base})
        assert saved["settings"]["hf_token_set"] is True, saved
        assert model_hub.load_settings()["hf_token"] == secret

        # 清除要显式发空串
        _, saved = await _post(session, base, "/studio/models/hub/settings",
                               {"hf_token": "", "ms_token": ""})
        assert saved["settings"]["hf_token_set"] is False, saved
        assert model_hub.load_settings()["hf_token"] == ""

    asyncio.run(_both(cdn, main))


# ---------------------------------------------------------------------------
# 3. 纯函数层（URL 构造 / 落点边界 / 断点判据 / 进度算式）
# ---------------------------------------------------------------------------

def test_hub_source_urls_follow_the_two_resolver_shapes():
    """双源 URL 口径照参考端：ModelScope 走 `resolve/master`，HF 走 `resolve/main`（端点可换镜像）。"""
    settings = model_hub._coerce_settings({"hf_endpoint": "https://hf-mirror.com"})
    assert model_hub.resolve_url("modelscope", "Comfy-Org/Krea-2", "vae/a.safetensors", settings) \
        == "https://modelscope.cn/models/Comfy-Org/Krea-2/resolve/master/vae/a.safetensors"
    assert model_hub.resolve_url("huggingface", "Comfy-Org/Krea-2", "vae/a.safetensors", settings) \
        == "https://hf-mirror.com/models/Comfy-Org/Krea-2/resolve/main/vae/a.safetensors"
    assert model_hub.hf_api_model_url("https://hf-mirror.com/", "a/b") == "https://hf-mirror.com/api/models/a/b"
    assert model_hub.ms_files_url("a/b", "split_files") == \
        "https://modelscope.cn/api/v1/models/a/b/repo/files?Revision=master&Root=split_files"
    assert model_hub.clean_endpoint("") == model_hub.HF_DEFAULT_ENDPOINT
    assert model_hub.clean_endpoint("ftp://x") == model_hub.HF_DEFAULT_ENDPOINT
    assert model_hub.clean_endpoint("https://hf-mirror.com///") == "https://hf-mirror.com"
    assert model_hub.source_headers("huggingface", {"hf_token": " tok "})["Authorization"] == "Bearer tok"
    assert "Authorization" not in model_hub.source_headers("modelscope", {"ms_token": ""})
    # 源连不通的报错要给出路（换镜像端点 / 查本机代理），不能留一行 gaierror
    assert "hf-mirror.com" in model_hub.unreachable_hint("huggingface")
    assert "代理" in model_hub.unreachable_hint("modelscope")


def test_hub_target_stays_inside_the_model_root():
    """落点边界：目录里的 `..` 段丢掉，文件名只取最后一段，越出模型根显式拒。"""
    root = paths.model_root()
    dest = model_hub.target_for("diffusion_models/Krea2", "krea2_turbo_int8_convrot.safetensors")
    assert dest == root / "diffusion_models" / "Krea2" / "krea2_turbo_int8_convrot.safetensors"
    assert model_hub.target_for("../../escape/../vae", "a.safetensors") == root / "escape" / "vae" / "a.safetensors"
    assert model_hub.target_for("../..", "a.safetensors").parent == root   # 穿越段丢光就落模型根
    assert model_hub.target_for("vae", "..\\..\\windows\\system32\\evil.safetensors").name == "evil.safetensors"
    for filename, label in (("nul.safetensors", "Windows 保留名"), ("notes.txt", "非模型扩展名"), ("", "空名")):
        with pytest.raises(model_hub.HubError) as exc:
            model_hub.target_for("vae", filename)
        assert exc.value.code == "name_invalid", label
    assert model_hub.sanitize_filename("../../a/b/../c.safetensors") == "c.safetensors"
    assert model_hub.sanitize_rel_dir("..\\..\\x\\y") == "x/y"
    assert model_hub.validate_repo("Comfy-Org/Krea-2") == "Comfy-Org/Krea-2"
    for bad in ("evil", "..", "a/../b", "a/b/.."):
        with pytest.raises(model_hub.HubError):
            model_hub.validate_repo(bad)
    for bad in ("", "..", "a/../b.safetensors", "/"):
        with pytest.raises(model_hub.HubError):
            model_hub.validate_repo_path(bad)


def test_hub_resume_meta_and_progress_helpers():
    """断点判据与进度算式：源 / 仓库 / 路径三者全对得上才续，速度算不出就别装 ETA。"""
    st = {"source": "huggingface", "repo": "comfy-org/krea-2", "path": "vae/a.safetensors"}
    meta = {"source": "huggingface", "repo": "comfy-org/krea-2", "path": "vae/a.safetensors",
            "total": 1000, "etag": "e1", "done": 400}
    assert model_hub.resume_reason(meta, st, 400) == "resume"
    assert model_hub.resume_reason(meta, st, 1000) == "complete"
    assert model_hub.resume_reason(meta, st, 200) == "resume"
    assert model_hub.resume_reason({}, st, 10) == "stale_part"
    assert model_hub.resume_reason({}, st, 0) == "fresh"
    assert model_hub.resume_reason(dict(meta, repo="comfy-org/z_image"), st, 400) == "mismatch"
    assert model_hub.resume_reason(dict(meta, source="modelscope"), st, 400) == "mismatch"
    assert model_hub.pct_of(500, 1000) == 50.0 and model_hub.pct_of(0, 0) == 0.0
    assert model_hub.eta_of(500, 1000, 100.0) == 5.0
    assert model_hub.eta_of(500, 1000, 0.0) is None and model_hub.eta_of(1000, 1000, 10.0) is None
    # 类别推断：split_files 前缀优先，仓库根散放的按文件名关键词兜底
    assert model_hub.infer_category("split_files/text_encoders/x.safetensors") == "text_encoders"
    assert model_hub.infer_category("split_files/latent_upscale_models/x.safetensors") == "upscale_models"
    assert model_hub.infer_category("vae/qwen_image_vae.safetensors") == "vae"
    assert model_hub.infer_category("qwen3vl_8b_fp8.safetensors") == "text_encoders"
    assert model_hub.infer_category("mystery_thing.safetensors") == "diffusion_models"
    assert model_hub.is_model_file("a/b.gguf") and not model_hub.is_model_file("a/README.md")