"""M11 LLM 链逐路由判据：/studio/llm/config · /test · /models · /enhance · /reverse · /stream。

口径与 tests/test_studio_api.py 一致：自建 aiohttp 测试服 + aiohttp 客户端，不引 pytest-aiohttp。
远程那一发打给谁？测试里挂一台**假 OpenAI 兼容端点**（同进程、127.0.0.1:0），把接口地址指过去
—— 真发 HTTP 请求，测的是我们这一侧的解析与错误码，不是打桩之后的自证。

判据对着 M11 的三条口径：密钥只进不出（掩码 + 空串保留原值）、没密钥显式 409、
SSE 帧格式逐字（thinking / content / meta / [DONE] / [ERROR]）。
"""
import asyncio
import base64
import json

import aiohttp
from aiohttp import web
from neostudio import llm, paths, service, skills
from neostudio.engine_link import EngineHandle

TOKEN = "b" * 64
# 1×1 PNG：图片反推要输入根里有一条真文件，用现成的最小 PNG，不为测试引 Pillow 造图
PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


class FakeAPI:
    def manifest(self):
        return {"version": "1.1", "families": {}, "ref_limits": {}}


def _data(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    paths.reset_path_cache()
    paths.ensure_dirs()
    return tmp_path


def _app(api=None):
    return service.build_app(EngineHandle(api=api, unavailable=None if api else
                                          {"code": "engine_unavailable", "message": "测试：引擎未启动"}),
                             token=TOKEN, dist=None)


# ---------- 假 OpenAI 兼容端点：非流式一发 + 流式一发 + 模型清单一发 ----------

FAKE_ROUTES = web.RouteTableDef()


@FAKE_ROUTES.post("/v1/chat/completions")
async def fake_completions(request):
    body = await request.json()
    auth = request.headers.get("Authorization")
    if auth == "Bearer bad":
        return web.json_response({"error": {"message": "invalid api key"}}, status=401)
    if auth == "Bearer boom":
        return web.Response(text="<html>502 Bad Gateway</html>", status=502)
    if auth == "Bearer noimg":
        # 一发不吃图的端点回的那一句英文原文：反推带了图时后端要翻成一句人话
        return web.json_response({"error": {"message": "The requested model does not support image input"}},
                                 status=400)
    if body.get("stream"):
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for kind, text in (("thinking", "先想一下"), ("content", "夜里的"), ("content", "霓虹街道")):
            delta = {"reasoning_content": text} if kind == "thinking" else {"content": text}
            frame = {"choices": [{"delta": delta}]}
            await resp.write(f"data: {json.dumps(frame)}\n\n".encode())
        await resp.write(f"data: {json.dumps({'model': 'fake-1', 'usage': {'total_tokens': 9}})}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        return resp
    return web.json_response({"choices": [{"message": {"content": "收到"}}],
                              "model": body.get("model") or "fake-1", "usage": {"total_tokens": 3}})


@FAKE_ROUTES.get("/v1/models")
async def fake_models(request):
    return web.json_response({"data": [{"id": "fake-1"}, {"id": "fake-vision"}, {"id": "fake-1"}]})


async def _with_servers(app, body):
    """假端点与 Neo 服务同时挂起来：接口地址指过去，走的是真 HTTP。"""
    fake = web.Application()
    fake.add_routes(FAKE_ROUTES)
    frunner = web.AppRunner(fake)
    await frunner.setup()
    await web.TCPSite(frunner, "127.0.0.1", 0).start()
    fake_base = f"http://127.0.0.1:{frunner.addresses[0][1]}/v1"
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    port = runner.addresses[0][1]
    try:
        async with aiohttp.ClientSession() as session:
            await body(session, f"http://127.0.0.1:{port}", fake_base)
    finally:
        await runner.cleanup()
        await frunner.cleanup()


def _run(app, body):
    asyncio.run(_with_servers(app, body))


# ---------------------------------------------------------------------------
# 配置：掩码、空串保留原值、白名单
# ---------------------------------------------------------------------------

def test_llm_config_starts_blank_and_masked(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base, fake_base):
        async with s.get(f"{base}/studio/llm/config") as r:
            data = await r.json()
            assert data["success"] is True
            assert data["api_key_set"] is False
            assert data["api_key_masked"] == ""
            # 明文密钥这一键根本不在响应里：读侧只有掩码那一条口
            assert "api_key" not in data
            assert any(row["id"] == "deepseek" for row in data["providers"])

    _run(_app(api=FakeAPI()), body)


def test_llm_providers_list_carries_local_services():
    """供应商名单里要有本机两档：下拉是照这份名单铺的，摘掉 lmstudio 就等于「看不到 LM Studio」。

    两档只预填端口、不预填模型名 —— 本机模型名各家不同，填一发多半认不出，空着让取列表那一发填。
    """
    assert [row["id"] for row in llm.PROVIDERS] == [
        "deepseek", "openai", "openrouter", "moonshot", "siliconflow",
        "lmstudio", "ollama", "custom",
    ]
    by_id = {row["id"]: row for row in llm.PROVIDERS}
    assert by_id["lmstudio"]["base_url"] == "http://127.0.0.1:1234/v1"
    assert by_id["ollama"]["base_url"] == "http://127.0.0.1:11434/v1"
    assert by_id["lmstudio"]["model"] == "" and by_id["ollama"]["model"] == ""
    # 这两档的地址要过本机那道闸：取列表与发请求都不吃密钥
    assert llm.is_local_endpoint(by_id["lmstudio"]["base_url"])
    assert llm.is_local_endpoint(by_id["ollama"]["base_url"])
    # 换档时后端认得这两档（`save_config` 只认 PROVIDER_IDS）
    assert llm.PROVIDER_IDS == [row["id"] for row in llm.PROVIDERS]


def test_llm_provider_specs_carry_reference_metadata():
    """每档带参考端那三枚元数据（show_api_key / requires_api_key / model_mode）：
    前端照它铺表单 —— 本机档收起密钥格、模型名只出下拉，云厂商档逼 key。

    参考端出处：studio/llm.py 的 provider 定义 + studio/web/llm-setting.js 的 applyApiKeyHint /
    handleProviderChange。前端不写死供应商名单，名单改了形态跟着走。
    """
    by_id = {row["id"]: row for row in llm.PROVIDERS}
    for pid in ("deepseek", "openai", "openrouter", "moonshot", "siliconflow"):
        assert by_id[pid]["show_api_key"] is True, pid
        assert by_id[pid]["requires_api_key"] is True, pid
        assert by_id[pid]["model_mode"] == "hybrid", pid
    for pid in ("lmstudio", "ollama"):
        assert by_id[pid]["show_api_key"] is False, pid
        assert by_id[pid]["requires_api_key"] is False, pid
        assert by_id[pid]["model_mode"] == "dropdown", pid
    # 自建档：密钥格要显（远端网关要 key），但不逼 key（局域网自建 / vLLM 常见无鉴权）
    assert by_id["custom"]["show_api_key"] is True
    assert by_id["custom"]["requires_api_key"] is False
    assert by_id["custom"]["model_mode"] == "hybrid"


def test_llm_key_gate_is_per_provider(tmp_path, monkeypatch):
    """密钥闸门按档与端点判，不是一句「没密钥就全挡」：参考端口径
    「自建/本地服务（lmstudio / ollama / vllm / OpenAI Compatible）不要求 key」。"""
    _data(tmp_path, monkeypatch)

    # 云厂商档 + 远程端点：要 key
    assert llm.requires_api_key(llm.load_config()) is True
    assert llm.is_ready() is False

    # 本机档 + 本机端点：不收 key，闸门放行（模型名与端点齐了就算就位）
    llm.save_config({"provider": "lmstudio", "base_url": "http://127.0.0.1:1234/v1", "model": "lm-loaded"})
    cfg = llm.load_config()
    assert llm.requires_api_key(cfg) is False
    assert llm.is_ready(cfg) is True
    llm._require_key(cfg)   # 不抛：本机端点这一发不该挡在密钥上

    # 自建档配局域网地址：按端点放行
    llm.save_config({"provider": "custom", "base_url": "http://192.168.1.20:8000/v1"})
    assert llm.requires_api_key(llm.load_config()) is False
    # 云厂商档配远程地址：照旧要 key
    llm.save_config({"provider": "deepseek", "base_url": "https://api.deepseek.com/v1"})
    assert llm.requires_api_key(llm.load_config()) is True
    # 端点是空的：谁都发不出去，闸门不亮
    llm.save_config({"provider": "lmstudio", "base_url": ""})
    assert llm.is_ready(llm.load_config()) is False


def test_llm_local_provider_caps_gate_and_models_route_skip_key(tmp_path, monkeypatch):
    """本机档没密钥：caps 亮（增强/反推出控件），取列表不被 409 挡在密钥上 ——
    服务没起报的是「连不上」（502），不是「没密钥」（409）。"""
    _data(tmp_path, monkeypatch)
    # 端口 1 上没有服务：这一发要落到「连不上」，不拿一次真外网请求换这一句
    llm.save_config({"provider": "lmstudio", "base_url": "http://127.0.0.1:1/v1"})

    async def body(s, base, fake_base):
        async with s.get(f"{base}/studio/caps") as r:
            assert (await r.json())["features"]["llm"] is True
        async with s.post(f"{base}/studio/llm/models", json={}) as r:
            data = await r.json()
            status = r.status
        assert status == 502 and data["code"] == "llm_models_unreachable", (status, data)

    _run(_app(api=FakeAPI()), body)


def test_llm_config_masks_key_and_keeps_it_on_empty_write(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base, fake_base):
        async with s.post(f"{base}/studio/llm/config",
                          json={"api_key": "sk-secret123456", "model": "fake-1"}) as r:
            data = await r.json()
            assert data["config"]["api_key_masked"] == "sk-…3456"
            assert data["config"]["api_key_set"] is True
            assert "api_key" not in data["config"]
        # 表单整份交回、密钥那一格留空：原值必须还在（盘上那份是唯一真值）
        async with s.post(f"{base}/studio/llm/config", json={"model": "fake-2"}) as r:
            assert (await r.json())["config"]["api_key_masked"] == "sk-…3456"
        disk_file = paths.configs_dir() / "llm_config.json"
        raw = disk_file.read_text(encoding="utf-8")
        on_disk = json.loads(raw)
        # 盘上就是明文：这条钉的是「原值读得回来」，git 侧防线见 tests/test_git_hygiene.py
        assert on_disk["api_key"] == "sk-secret123456"
        assert on_disk["model"] == "fake-2"

    _run(_app(api=FakeAPI()), body)


def test_llm_config_rejects_unknown_field_and_bad_urls(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base, fake_base):
        async with s.post(f"{base}/studio/llm/config", json={"api_keyy": "x"}) as r:
            assert r.status == 400
            assert (await r.json())["code"] == "llm_config_field_unknown"
        # 旧版前端还发 vision_model：白名单显式拒绝，不静默收下（配置里不再有这一格）
        async with s.post(f"{base}/studio/llm/config", json={"vision_model": "gpt-4o"}) as r:
            assert r.status == 400
            assert (await r.json())["code"] == "llm_config_field_unknown"
        async with s.post(f"{base}/studio/llm/config", json={"base_url": "ftp://x/v1"}) as r:
            assert r.status == 400
            assert (await r.json())["code"] == "llm_config_base_url_invalid"
        async with s.post(f"{base}/studio/llm/config", json={"provider": "nope"}) as r:
            assert (await r.json())["code"] == "llm_config_provider_unknown"
        async with s.post(f"{base}/studio/llm/config", json={"reasoning_effort": "ultra"}) as r:
            assert (await r.json())["code"] == "llm_config_reasoning_invalid"

    _run(_app(api=FakeAPI()), body)


# ---------------------------------------------------------------------------
# 没密钥 = 没这一发：闸门与 409
# ---------------------------------------------------------------------------

def test_llm_without_key_is_409_and_caps_says_no(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base, fake_base):
        async with s.get(f"{base}/studio/caps") as r:
            caps = await r.json()
            assert caps["features"]["llm"] is False
            assert any("LLM" in note for note in caps["notes"])
        for path in ("/studio/llm/test", "/studio/llm/enhance", "/studio/llm/reverse",
                     "/studio/llm/models"):
            async with s.post(f"{base}{path}", json={"prompt": "x", "id": "input/a.png"}) as r:
                assert r.status == 409, path
                assert (await r.json())["code"] == "llm_key_missing", path
        # 流式那一条的失败写在流里之前先给 HTTP 409 —— 不给前端一条空流
        async with s.post(f"{base}/studio/llm/stream", json={"prompt": "x"}) as r:
            assert r.status == 409
            assert (await r.json())["code"] == "llm_key_missing"

    _run(_app(api=FakeAPI()), body)


def test_llm_key_flips_caps_gate(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)
    llm.save_config({"api_key": "sk-x1234567"})

    async def body(s, base, fake_base):
        async with s.get(f"{base}/studio/caps") as r:
            assert (await r.json())["features"]["llm"] is True

    _run(_app(api=FakeAPI()), body)


# ---------------------------------------------------------------------------
# 真发请求：test / models / enhance 走假端点
# ---------------------------------------------------------------------------

def test_llm_test_models_and_enhance_hit_the_endpoint(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base, fake_base):
        llm.save_config({"base_url": fake_base, "api_key": "sk-good123456",
                         "model": "fake-1"})
        async with s.post(f"{base}/studio/llm/test", json={}) as r:
            data = await r.json()
            assert data["success"] is True
            assert data["reply"] == "收到"
            assert data["model"] == "fake-1"
            assert data["latency_ms"] >= 0
        async with s.post(f"{base}/studio/llm/models", json={}) as r:
            data = await r.json()
        # 归一化后的行（M15）：id 进请求体，name 给人看
        assert [row["id"] for row in data["models"]] == ["fake-1", "fake-vision"], data
        assert data["source"] == "openai" and data["endpoint"].endswith("/v1/models"), data
        async with s.post(f"{base}/studio/llm/enhance", json={"prompt": "夜里下雨的街"}) as r:
            data = await r.json()
            assert data["text"] == "收到"
            assert data["usage"]["total_tokens"] == 3

    _run(_app(api=FakeAPI()), body)


def test_llm_http_status_and_body_go_into_the_message(tmp_path, monkeypatch):
    """网关给什么就说什么：上游 5xx 透传成 502、4xx 落 400，状态码与响应体尾巴进消息。"""
    _data(tmp_path, monkeypatch)

    async def body(s, base, fake_base):
        llm.save_config({"base_url": fake_base, "api_key": "boom", "model": "fake-1"})
        async with s.post(f"{base}/studio/llm/test", json={}) as r:
            assert r.status == 502
            data = await r.json()
            assert data["code"] == "llm_http_error"
            assert "502" in data["error"]
        llm.save_config({"api_key": "bad"})
        async with s.post(f"{base}/studio/llm/enhance", json={"prompt": "x"}) as r:
            assert r.status == 400
            assert (await r.json())["code"] == "llm_http_error"

    _run(_app(api=FakeAPI()), body)


def test_llm_base_url_missing_is_said_plainly(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base, fake_base):
        llm.save_config({"api_key": "sk-good123456", "base_url": ""})
        async with s.post(f"{base}/studio/llm/test", json={}) as r:
            assert r.status == 400
            assert (await r.json())["code"] == "llm_base_url_missing"

    _run(_app(api=FakeAPI()), body)


# ---------------------------------------------------------------------------
# 流式：帧格式逐字（thinking / content / meta / [DONE]，失败给 [ERROR]）
# ---------------------------------------------------------------------------

def _sse_frames(text: str) -> list:
    return [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]


def test_llm_stream_frames_match_the_source_shape(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base, fake_base):
        llm.save_config({"base_url": fake_base, "api_key": "sk-good123456",
                         "model": "fake-1", "thinking": True})
        async with s.post(f"{base}/studio/llm/stream",
                          json={"prompt": "夜里的霓虹", "task": "storyboard"}) as r:
            assert r.status == 200
            assert r.headers["Content-Type"].startswith("text/event-stream")
            raw = await r.text()
        frames = _sse_frames(raw)
        assert frames[-1] == "[DONE]"
        metas = [json.loads(f) for f in frames if f.startswith("{") and "meta" in f]
        assert metas[-1]["meta"]["model"] == "fake-1"
        assert metas[-1]["meta"]["usage"]["total_tokens"] == 9
        texts = [json.loads(f) for f in frames if f.startswith("{") and "text" in f]
        # 思考单独一条 kind，正文两条 —— 顺序照假端点给的那一份
        assert texts[0] == {"text": "先想一下", "kind": "thinking"}
        assert "".join(row["text"] for row in texts if row["kind"] == "content") == "夜里的霓虹街道"

    _run(_app(api=FakeAPI()), body)


def test_llm_stream_error_goes_into_the_stream(tmp_path, monkeypatch):
    """流里的失败不是 HTTP 状态能表达的：帧里给 `[ERROR] 码 · 人话`，末尾照旧 [DONE]。"""
    _data(tmp_path, monkeypatch)

    async def body(s, base, fake_base):
        llm.save_config({"base_url": fake_base, "api_key": "boom", "model": "fake-1"})
        async with s.post(f"{base}/studio/llm/stream", json={"prompt": "x"}) as r:
            assert r.status == 200
            frames = _sse_frames(await r.text())
        assert any(frame.startswith("[ERROR] llm_http_error") for frame in frames)
        assert frames[-1] == "[DONE]"

    _run(_app(api=FakeAPI()), body)


def test_llm_stream_rejects_bad_requests_before_opening_the_stream(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)

    async def body(s, base, fake_base):
        llm.save_config({"base_url": fake_base, "api_key": "sk-good123456", "model": "fake-1"})
        async with s.post(f"{base}/studio/llm/stream", json={"prompt": "x", "task": "nope"}) as r:
            assert r.status == 400
            assert (await r.json())["code"] == "llm_task_unknown"
        async with s.post(f"{base}/studio/llm/stream", json={"prompt": "   "}) as r:
            assert (await r.json())["code"] == "llm_prompt_missing"

    _run(_app(api=FakeAPI()), body)


# ---------------------------------------------------------------------------
# 图片反推：模型名闸门 + 素材坐标寻址
# ---------------------------------------------------------------------------

def test_llm_reverse_falls_back_to_the_config_model(tmp_path, monkeypatch):
    """反推吃哪一发：请求体点名优先，没点名落配置档的「模型名」—— 没有单独的视觉那一发。"""
    _data(tmp_path, monkeypatch)
    (paths.input_root() / "shot.png").write_bytes(PNG_1PX)

    async def body(s, base, fake_base):
        llm.save_config({"base_url": fake_base, "api_key": "sk-good123456", "model": "cfg-model"})
        # 语言档换一发就换一次缓存标记：两次都要真打端点，才看得见发出去的是哪一发
        async with s.post(f"{base}/studio/llm/reverse", json={"id": "input/shot.png"}) as r:
            data = await r.json()
        assert data["model"] == "cfg-model", data
        async with s.post(f"{base}/studio/llm/reverse",
                          json={"id": "input/shot.png", "model": "body-model", "language": "en"}) as r:
            data = await r.json()
        assert data["model"] == "body-model", data

    _run(_app(api=FakeAPI()), body)


def test_llm_reverse_needs_a_model_name(tmp_path, monkeypatch):
    """模型名是空的：409 说清去哪一格填（不再要一发「视觉模型名」）。"""
    _data(tmp_path, monkeypatch)
    (paths.input_root() / "shot.png").write_bytes(PNG_1PX)

    async def body(s, base, fake_base):
        llm.save_config({"base_url": fake_base, "api_key": "sk-good123456", "model": ""})
        async with s.post(f"{base}/studio/llm/reverse", json={"id": "input/shot.png"}) as r:
            assert r.status == 409
            assert (await r.json())["code"] == "llm_model_missing"
        async with s.post(f"{base}/studio/llm/reverse-video", json={"id": "input/shot.png"}) as r:
            assert (await r.json())["code"] == "llm_model_missing"

    _run(_app(api=FakeAPI()), body)


def test_llm_reverse_sends_the_image_and_returns_the_text(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)
    (paths.input_root() / "shot.png").write_bytes(PNG_1PX)

    async def body(s, base, fake_base):
        llm.save_config({"base_url": fake_base, "api_key": "sk-good123456",
                         "model": "fake-1"})
        async with s.post(f"{base}/studio/llm/reverse",
                          json={"id": "input/shot.png", "prompt": "反推一下"}) as r:
            assert r.status == 200
            data = await r.json()
            assert data["text"] == "收到"
            assert data["image"] == "shot.png"
        # 源端形状（filename + subfolder）同一条口
        async with s.post(f"{base}/studio/llm/reverse",
                          json={"filename": "shot.png", "subfolder": "input"}) as r:
            assert (await r.json())["success"] is True

    _run(_app(api=FakeAPI()), body)


def test_llm_reverse_media_coordinates_are_said_explicitly(tmp_path, monkeypatch):
    _data(tmp_path, monkeypatch)
    (paths.input_root() / "shot.png").write_bytes(PNG_1PX)
    (paths.input_root() / "clip.mp4").write_bytes(b"not a real mp4")

    async def body(s, base, fake_base):
        llm.save_config({"base_url": fake_base, "api_key": "sk-good123456",
                         "model": "fake-1"})
        async with s.post(f"{base}/studio/llm/reverse", json={"id": "nope/shot.png"}) as r:
            assert r.status == 400
            assert (await r.json())["code"] == "llm_media_id_invalid"
        async with s.post(f"{base}/studio/llm/reverse", json={"id": "input"}) as r:
            assert (await r.json())["code"] == "llm_media_id_invalid"
        async with s.post(f"{base}/studio/llm/reverse", json={"id": "input/gone.png"}) as r:
            assert r.status == 404
            assert (await r.json())["code"] == "file_not_found"
        # 视频坐标走图片反推：说清该走哪一条，不给视觉模型一段字节流
        async with s.post(f"{base}/studio/llm/reverse", json={"id": "input/clip.mp4"}) as r:
            assert (await r.json())["code"] == "llm_media_type_unsupported"
        # 图片坐标走视频反推：同一口径反过来
        async with s.post(f"{base}/studio/llm/reverse-video", json={"id": "input/shot.png"}) as r:
            assert (await r.json())["code"] == "llm_media_type_unsupported"

    _run(_app(api=FakeAPI()), body)


def test_llm_skill_body_goes_into_the_system_slot(tmp_path, monkeypatch):
    """技能正文进系统位：`system_for` 把任务模板与技能正文叠在一起，画布与设置页共用这一条。"""
    _data(tmp_path, monkeypatch)
    skills.save_skill({"id": "noir", "title": "黑色电影", "body": "只写夜景与硬光。"})
    merged = llm.system_for("enhance", "noir", "额外要求：竖构图")
    assert "提示词工程师" in merged
    assert "只写夜景与硬光。" in merged
    assert "额外要求：竖构图" in merged
    assert llm.system_for("enhance", "gone-skill") == llm.TASK_SYSTEMS["enhance"]
    messages = llm.build_messages("正文", "系统位")
    assert messages[0]["role"] == "system" and messages[1]["content"] == "正文"


# ---------------------------------------------------------------------------
# M15 反推两条：旁车落点、语言档与帧数缓存、前端帧的时间戳、流式那一条也落盘
# ---------------------------------------------------------------------------

def test_llm_reverse_writes_the_sidecar_and_caches_by_language(tmp_path, monkeypatch):
    """图片反推落 `.txt` + `.rp-lang`：旁车在、语言档对得上才吃缓存。"""
    _data(tmp_path, monkeypatch)
    (paths.input_root() / "shot.png").write_bytes(PNG_1PX)

    async def body(s, base, fake_base):
        llm.save_config({"base_url": fake_base, "api_key": "sk-good123456",
                         "model": "fake-1"})
        async with s.post(f"{base}/studio/llm/reverse", json={"id": "input/shot.png"}) as r:
            data = await r.json()
        assert data["cached"] is False and data["language"] == "zh"
        # 旁车名照参考端：with_suffix(".txt") 换掉整个扩展名（shot.png → shot.txt）
        assert data["txt_file"] == "shot.txt"
        assert (paths.input_root() / "shot.txt").read_text(encoding="utf-8") == "收到"
        assert (paths.input_root() / "shot.rp-lang").read_text(encoding="utf-8").strip() == "zh"
        # 第二次吃缓存：model 是空串 —— 这一发根本没打端点
        async with s.post(f"{base}/studio/llm/reverse", json={"id": "input/shot.png"}) as r:
            data = await r.json()
        assert data["cached"] is True and data["model"] == ""
        # 语言档换了 = 标记对不上：重跑一次，标记跟着改
        async with s.post(f"{base}/studio/llm/reverse",
                          json={"id": "input/shot.png", "language": "en"}) as r:
            assert (await r.json())["cached"] is False
        assert (paths.input_root() / "shot.rp-lang").read_text(encoding="utf-8").strip() == "en"

    _run(_app(api=FakeAPI()), body)


def test_llm_reverse_video_uses_frontend_frames_and_keeps_the_params_sidecar(tmp_path, monkeypatch):
    """视频反推吃前端抽好的帧，落 `.rp.txt`；同名 `.txt` 是生成参数旁车，反推不能覆盖它。"""
    _data(tmp_path, monkeypatch)
    (paths.input_root() / "clip.mp4").write_bytes(b"not a real mp4")
    (paths.input_root() / "clip.txt").write_text("生成参数：12 秒", encoding="utf-8")
    frame = base64.b64encode(PNG_1PX).decode("ascii")

    async def body(s, base, fake_base):
        llm.save_config({"base_url": fake_base, "api_key": "sk-good123456",
                         "model": "fake-1"})
        async with s.post(f"{base}/studio/llm/reverse-video", json={
                "id": "input/clip.mp4",
                "frames": [{"t": 0, "data": frame}, {"t": 7.35, "data": frame}],
                "range": {"start": 0, "end": 12, "duration": 12}}) as r:
            data = await r.json()
        assert data["frames"] == 2 and data["txt_file"] == "clip.rp.txt"
        assert (paths.input_root() / "clip.rp.txt").read_text(encoding="utf-8") == "收到"
        # 标记带帧数：帧数换了就是换了一次采样，旧结果不再对得上这一发
        assert (paths.input_root() / "clip.rp-lang").read_text(encoding="utf-8").strip() == "zh|2"
        assert (paths.input_root() / "clip.txt").read_text(encoding="utf-8") == "生成参数：12 秒"
        async with s.post(f"{base}/studio/llm/reverse-video",
                          json={"id": "input/clip.mp4", "frames": [{"t": 0, "data": frame}]}) as r:
            assert (await r.json())["cached"] is False
        # 空帧列表说清「先抽帧」：不静默退回 ffmpeg —— 页上抽过帧就该用页上那一份
        async with s.post(f"{base}/studio/llm/reverse-video",
                          json={"id": "input/clip.mp4", "frames": []}) as r:
            assert r.status == 400
            assert (await r.json())["code"] == "llm_reverse_frames_missing"

    _run(_app(api=FakeAPI()), body)


def test_llm_reverse_video_user_text_labels_every_frame():
    """正文逐帧写时刻（分:秒.毫秒三位）：没有时间标签的多张图在模型眼里互不相关。"""
    zh = llm.reverse_video_user_text([0, 7.35, 65.5], "zh", 70)
    assert "帧1@00:00.000" in zh and "帧2@00:07.350" in zh and "帧3@01:05.500" in zh
    assert "整片时长 01:10.000" in zh
    en = llm.reverse_video_user_text([0, 7.35], "en")
    assert "frame 1 at 00:00.000" in en and "frame 2 at 00:07.350" in en
    assert "The full video is" not in en
    assert "输出用中文" in llm.reverse_system("reverse", "zh")
    assert "Write the prompt in English" in llm.reverse_system("reverse_video", "en")


def test_llm_stream_reverse_streams_the_text_and_writes_the_sidecar(tmp_path, monkeypatch):
    """流式反推：正文逐段交回，收尾那条 meta 报出旁车名 —— 两条反推同一份落点。"""
    _data(tmp_path, monkeypatch)
    (paths.input_root() / "shot.png").write_bytes(PNG_1PX)

    async def body(s, base, fake_base):
        llm.save_config({"base_url": fake_base, "api_key": "sk-good123456",
                         "model": "fake-1", "thinking": True})
        async with s.post(f"{base}/studio/llm/stream",
                          json={"task": "reverse", "id": "input/shot.png", "language": "en"}) as r:
            assert r.status == 200
            assert r.headers["Content-Type"].startswith("text/event-stream")
            raw = await r.text()
        frames = _sse_frames(raw)
        assert frames[-1] == "[DONE]"
        texts = [json.loads(f) for f in frames if f.startswith("{") and "text" in f]
        assert texts[0] == {"text": "先想一下", "kind": "thinking"}
        assert "".join(row["text"] for row in texts if row["kind"] == "content") == "夜里的霓虹街道"
        metas = [json.loads(f) for f in frames if f.startswith("{") and "meta" in f]
        assert metas[-1]["meta"]["txt_file"] == "shot.txt"
        assert (paths.input_root() / "shot.txt").read_text(encoding="utf-8") == "夜里的霓虹街道"
        # 流式落的旁车，非流式那一条认得：同一份落点、同一个标记
        async with s.post(f"{base}/studio/llm/reverse",
                          json={"id": "input/shot.png", "language": "en"}) as r:
            data = await r.json()
        assert data["cached"] is True and data["text"] == "夜里的霓虹街道"

    _run(_app(api=FakeAPI()), body)




# ---------- M15 自动获取模型名：本机端点、候选顺序、归一化 ----------

def test_llm_local_endpoint_detection_and_candidates():
    """本机端点认 host（与 provider 名无关）；候选按 LM Studio → Ollama → OpenAI 兼容顺序试。

    只看 OpenAI 兼容口时，未加载的模型在部分服务上会缺失 —— 用户就看不到可选模型。
    整条 `…/v1/models` 贴进地址栏是常态，服务根要剥干净。"""
    for url in ["http://localhost:1234/v1", "http://127.0.0.1:11434", "http://192.168.1.9:1234/v1",
                "http://10.0.0.5:8000/v1", "http://172.20.3.4:8000/v1", "http://169.254.1.1/v1",
                "http://box.local:1234/v1", "http://host.docker.internal:1234/v1"]:
        assert llm.is_local_endpoint(url), url
    for url in ["https://api.openai.com/v1", "http://172.15.0.5:8000/v1", "http://8.8.8.8/v1", ""]:
        assert not llm.is_local_endpoint(url), url

    assert llm._service_root("http://localhost:1234/v1/models/") == "http://localhost:1234"
    assert llm._service_root("http://localhost:1234/api/v1") == "http://localhost:1234"
    assert llm._service_root("http://localhost:1234/v1") == "http://localhost:1234"

    rows = llm.list_endpoints("http://localhost:1234/v1")
    assert [kind for kind, _ in rows] == ["lmstudio", "ollama", "openai"]
    assert [url for _, url in rows] == ["http://localhost:1234/api/v1/models",
                                         "http://localhost:1234/api/tags",
                                         "http://localhost:1234/v1/models"]
    # 远程端点不探别人家的管理口
    assert [kind for kind, _ in llm.list_endpoints("https://api.openai.com/v1")] == ["openai"]


def test_llm_parse_service_models_three_shapes():
    """三家响应形状归一化成 [{id, name, vision?, loaded?}]：视觉档与「已加载」要认得出来。"""
    lm = llm.parse_service_models("lmstudio", {"models": [
        {"key": "kimi-v", "display_name": "Kimi V", "size_bytes": 123,
         "capabilities": {"vision": True}, "loaded_instances": [{"x": 1}]},
        {"key": "lm-cold", "display_name": "LM Cold", "capabilities": {}},
        {"key": "emb", "type": "embedding"},
        {"key": "", "display_name": "没名字"},
    ]})
    assert lm == [{"id": "kimi-v", "name": "Kimi V", "size": 123, "vision": True, "loaded": True},
                  {"id": "lm-cold", "name": "LM Cold", "loaded": False}]

    ol = llm.parse_service_models("ollama", {"models": [{"name": "qwen:7b"}, {"model": "llama3"}, {}]},
                                  {"models": [{"name": "llama3"}]})
    assert ol == [{"id": "qwen:7b", "name": "qwen:7b", "loaded": False},
                  {"id": "llama3", "name": "llama3", "loaded": True}]

    oa = llm.parse_service_models("openai", {"data": [{"id": "gpt-x", "loaded": True},
                                                      "bare-id", {"id": ""}, {"name": "named-one"}]})
    assert oa == [{"id": "gpt-x", "name": "gpt-x", "loaded": True},
                  {"id": "bare-id", "name": "bare-id"},
                  {"id": "named-one", "name": "named-one"}]
    assert llm.parse_service_models("ollama", {}) == []
    assert llm.parse_service_models("openai", {"data": "不是列表"}) == []
    # 同名出现两次：下拉里重复一项就是噪声
    assert [row["id"] for row in llm.parse_service_models(
        "openai", {"data": [{"id": "dup"}, {"id": "dup"}, {"id": "other"}]})] == ["dup", "other"]


def _fake_local_llm_app(state: dict) -> web.Application:
    """本机服务的模型列表口：LM Studio / Ollama / OpenAI 兼容三条都开，按 state 决定哪几条有货。"""
    async def lm_models(request):
        state["lm_hits"] = state.get("lm_hits", 0) + 1
        if not state.get("lm"):
            return web.json_response({"error": "no route"}, status=404)
        return web.json_response({"models": [
            {"key": "lm-loaded", "display_name": "LM Loaded", "size_bytes": 10,
             "capabilities": {"vision": True}, "loaded_instances": [{"x": 1}]},
            {"key": "lm-cold", "display_name": "LM Cold", "capabilities": {}},
            {"key": "lm-emb", "type": "embedding"},
        ]})

    async def ollama_tags(request):
        state["ollama_hits"] = state.get("ollama_hits", 0) + 1
        if not state.get("ollama"):
            return web.json_response({"error": "no route"}, status=404)
        return web.json_response({"models": [{"name": "qwen:7b"}]})

    async def ollama_ps(request):
        return web.json_response({"models": [{"name": "qwen:7b"}]})

    async def openai_models(request):
        state["openai_hits"] = state.get("openai_hits", 0) + 1
        if not state.get("openai"):
            return web.json_response({"error": "no route"}, status=404)
        return web.json_response({"data": [{"id": "oa-1"}]})

    app = web.Application()
    app.router.add_get("/api/v1/models", lm_models)
    app.router.add_get("/api/tags", ollama_tags)
    app.router.add_get("/api/ps", ollama_ps)
    app.router.add_get("/v1/models", openai_models)
    return app


def test_llm_models_endpoint_lists_local_service_without_key(tmp_path, monkeypatch):
    """设置页自动那一发：本机端点不吃密钥、地址随请求走、候选按顺序试、全空逐条报出。

    出厂档没有密钥 —— LM Studio / Ollama 本来就不鉴权，按远程闸门挡密钥等于把本地用户挡在门外
    （他们永远看不到可选模型，而这三条链最常用的一发就是本机模型）。"""
    _data(tmp_path, monkeypatch)

    async def body(s, base, fake_base):
        async def serve(state: dict, port_hint: str) -> dict:
            runner = web.AppRunner(_fake_local_llm_app(state))
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]
            async with s.post(f"{base}/studio/llm/models",
                              json={"base_url": f"http://127.0.0.1:{port}/v1"}) as r:
                data = await r.json()
            await runner.cleanup()
            if data.get("success"):
                assert data.get("endpoint", "").endswith(port_hint), data
            return data

        async with s.post(f"{base}/studio/llm/config", json={"base_url": "", "api_key": ""}) as r:
            await r.json()
        # 地址是空的：说清去哪一格填，不猜
        async with s.post(f"{base}/studio/llm/models", json={}) as r:
            data = await r.json()
        assert data["success"] is False and data["code"] == "llm_base_url_missing", data

        for state, want in [({"lm": True, "ollama": True, "openai": True},
                             ("lmstudio", "lm-loaded", "/api/v1/models")),
                            ({"ollama": True, "openai": True}, ("ollama", "qwen:7b", "/api/tags")),
                            ({"openai": True}, ("openai", "oa-1", "/v1/models"))]:
            data = await serve(state, want[2])
            assert data["success"] is True and data["source"] == want[0], (state, data)
            assert data["models"][0]["id"] == want[1], (state, data)

        # LM Studio 那一条认得出「已加载」与「视觉档」（挑模型名靠这两枚）
        data = await serve({"lm": True}, "/api/v1/models")
        assert [row["id"] for row in data["models"]] == ["lm-loaded", "lm-cold"], data
        assert data["models"][0]["loaded"] is True and data["models"][0]["vision"] is True, data
        assert data["models"][1].get("vision") is None, data

        # 三条全空：逐条报出为什么空，不写「获取失败」
        data = await serve({}, "/api/v1/models")
        assert data["success"] is False and data["code"] == "llm_models_unreachable", data
        for kind in ("lmstudio", "ollama", "openai"):
            assert kind in data["error"], data

        # 远程端点没密钥：闸门在发请求之前（不拿一次真网络请求换这一句）
        async with s.post(f"{base}/studio/llm/models",
                          json={"base_url": "https://api.openai.com/v1"}) as r:
            data = await r.json()
            status = r.status
        assert status == 409 and data["code"] == "llm_key_missing", (status, data)

    _run(_app(api=FakeAPI()), body)


# ---------------------------------------------------------------------------
# 视觉能力：只上报端点声明的，不猜名字、不当闸门
# ---------------------------------------------------------------------------

def test_llm_parse_service_models_vision_is_declared_only():
    """视觉能力三态：声明了才带 `vision`（true / false 都算声明），没声明就不带这一键。

    没有统一标准 —— OpenAI 兼容端点普遍不声明这一位，猜模型名会把能用的模型说成不能用。
    认两种常见写法：`capabilities.vision`（LM Studio 与部分网关）与 `supported_input_modalities`。
    """
    rows = llm.parse_service_models("openai", {"data": [
        {"id": "declared-yes", "capabilities": {"vision": True}},
        {"id": "declared-no", "capabilities": {"vision": False}},
        {"id": "modality-image", "supported_input_modalities": ["text", "image"]},
        {"id": "modality-text", "supported_input_modalities": ["text"]},
        {"id": "silent"},
    ]})
    by_id = {row["id"]: row for row in rows}
    assert by_id["declared-yes"]["vision"] is True
    assert by_id["declared-no"]["vision"] is False
    assert by_id["modality-image"]["vision"] is True
    assert by_id["modality-text"]["vision"] is False
    assert "vision" not in by_id["silent"], "没声明就不带这一键（未声明 ≠ 不支持）"
    # 名字里带 vision 不算声明：猜一次就把不能用的模型说成能用
    assert "vision" not in llm.parse_service_models("openai", {"data": [{"id": "qwen2.5-vl-7b"}]})[0]
    # LM Studio 的 capabilities 空着 = 没声明：不写 False
    lm = llm.parse_service_models("lmstudio", {"models": [
        {"key": "v", "capabilities": {"vision": True}},
        {"key": "plain", "capabilities": {}},
    ]})
    assert lm[0]["vision"] is True and "vision" not in lm[1], lm


def test_llm_image_request_failure_appends_a_human_hint(tmp_path, monkeypatch):
    """端点回 4xx 且这一发带了图：错误码与状态码不动，消息尾巴补一句「可能不吃图片输入」。

    只补一句人话，不新增错误码、不拦请求 —— 视觉能力没有统一标准，端点自己说出来的才算数。
    """
    _data(tmp_path, monkeypatch)
    (paths.input_root() / "shot.png").write_bytes(PNG_1PX)

    async def body(s, base, fake_base):
        llm.save_config({"base_url": fake_base, "api_key": "noimg", "model": "fake-1"})
        async with s.post(f"{base}/studio/llm/reverse", json={"id": "input/shot.png"}) as r:
            data = await r.json()
            status = r.status
        assert status == 400 and data["code"] == "llm_http_error", (status, data)
        assert "不吃图片输入" in data["error"], data
        # 同一发密钥、不带图的那一发（增强是纯文本）：那句人话不该出现
        async with s.post(f"{base}/studio/llm/enhance", json={"prompt": "写细一点"}) as r:
            data = await r.json()
            status = r.status
        assert status == 400 and data["code"] == "llm_http_error", (status, data)
        assert "不吃图片输入" not in data["error"], data

    _run(_app(api=FakeAPI()), body)
