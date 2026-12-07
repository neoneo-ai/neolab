"""预装载（`POST /engine/session/load` + `EngineAPI.submit_preload/run_preload`，无 GPU）。

口径：解析在入队前（缺件 = 显式 code，不进队列不装载）；显存预算只是预估提醒
（`budget_advisory` 不拒绝，不够显存表现为运行期 `vram_oom`）；预装载与生成同一条
串行队列（`kind="preload"`，`PreloadRequest` 与生成请求同形进 `JobStore.submit`）；
**永不取件**（缺件报 `model_required`/`model_not_found`，`details.catalog` 给取件指引）。
零 GPU、零权重、零网络：解析链与传输全走桩。
"""
import asyncio
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pytest  # noqa: E402

from neolab.engine import registry
from neolab.engine.api import EngineAPI
from neolab.engine.families.base import EngineError
from neolab.engine.jobs import Job
from neolab.engine.schema import PreloadRequest


class StubSpec:
    """家族声明替身：预装载只吃声明位（角色集/媒体/码制/注意力档），不碰真权重。"""
    id = "stub_family"
    media = "image"
    condition_roles = ("te",)
    sampling_roles = ("dit",)
    decode_roles = ("vae",)
    ref_condition_roles = ()
    video_condition_roles = ()
    video_sampling_roles = ()
    video_decode_roles = ()
    decode_role_flags = {}
    attn_modes = ("flex", "sdpa")
    quant_formats = ("int8", "bf16")
    budget_peak_mib = 100


FAKE_PATHS = {"te": "F:/models/te.safetensors", "dit": "F:/models/d.safetensors",
              "vae": "F:/models/v.safetensors"}


class RecordingSession:
    """EngineSession 替身：只记 budget_advisory / get_assets / status（不碰显存）。"""

    def __init__(self, advisory=None):
        self.checked = []
        self.loaded = []
        self.advisory = advisory

    def budget_advisory(self, spec, options=None):
        self.checked.append(spec.id)
        return self.advisory

    def get_assets(self, spec, paths, options=None, roles=None, progress=None):
        self.loaded.append({"roles": tuple(roles or ()), "options": dict(options or {}),
                            "paths": dict(paths)})
        if progress is not None:
            progress("load", 0, 0)
        return dict(paths)

    def status(self):
        return {"resident_bytes": {"stub": 1}}


class FakeStore:
    """JobStore 替身：记录 submit 调用并返回快照桩（不起队列线程）。"""

    def __init__(self):
        self.calls = []
        self.progress_calls = []

    def submit(self, req, kind="image"):
        self.calls.append((req, kind))
        return SimpleNamespace(snapshot=lambda: {
            "id": "p1", "kind": kind, "family": req.family, "steps": req.steps,
            "status": "queued", "request": req.to_dict()})

    def progress(self, job, stage, step, total):
        self.progress_calls.append((stage, step, total))


def make_api(monkeypatch, session=None, store=None, resolve_error=None):
    """EngineAPI + 解析链桩：家族定位/角色解析/出厂档全走桩（零 GPU、零权重）。"""
    monkeypatch.setattr(registry, "family_of_request", lambda pre: StubSpec())

    def _resolve(pre, spec):
        if resolve_error:
            raise resolve_error
        return dict(FAKE_PATHS)

    monkeypatch.setattr(registry, "resolve_models", _resolve)
    import neolab.engine.api as api_mod
    monkeypatch.setattr(api_mod, "default_quant_for", lambda spec: "int8")
    return EngineAPI(device="cpu", session=session or RecordingSession(),
                     store=store or FakeStore())


# ---------------------------------------------------------------- 契约
def test_preload_request_contract():
    pre = PreloadRequest.from_dict({"family": "stub_family"})
    assert pre.family == "stub_family" and pre.models == {}
    assert pre.quant == "" and pre.attn == ""
    assert pre.steps == 0                      # 作业快照同形位：预装载没有步数
    assert pre.to_dict() == {"family": "stub_family", "models": {}, "quant": "", "attn": ""}
    with pytest.raises(EngineError) as exc:
        PreloadRequest.from_dict({"family": "x", "bogus": 1})
    assert exc.value.code == "request_field_unknown"
    with pytest.raises(EngineError) as exc:
        PreloadRequest.from_dict({})
    assert exc.value.code == "request_invalid"


# ---------------------------------------------------------------- 角色集
def test_preload_roles_union_and_filters(monkeypatch):
    """角色集 = 三段声明 ∩ paths，ref/开关角色不预载，视频家族走 video_* 声明。
    经执行体驱动（不 import 私有函数名 —— R4 架构守卫口径）。"""
    import neolab.engine.api as api_mod
    monkeypatch.setattr(api_mod, "default_quant_for", lambda spec: "int8")
    api = EngineAPI(device="cpu", session=RecordingSession(), store=FakeStore())

    def roles_for(spec, paths):
        monkeypatch.setattr(registry, "family_of_request", lambda pre: spec)
        monkeypatch.setattr(registry, "resolve_models", lambda pre, sp: dict(paths))
        job = Job(id="p9", request={"family": "x"}, kind="preload")
        return tuple(api._preload_job(job)["metrics"]["roles"])

    spec = SimpleNamespace(
        id="stub_family", media="image", condition_roles=("te", "vae"),
        sampling_roles=("dit",), decode_roles=("vae", "tae"),
        ref_condition_roles=("vae_ref",), video_condition_roles=(),
        video_sampling_roles=(), video_decode_roles=(),
        decode_role_flags={"tae": "tae_preview"}, attn_modes=("flex",))
    paths = {"te": "/t", "dit": "/d", "vae": "/v", "tae": "/tae", "vae_ref": "/r"}
    # 参考专用角色与请求开关角色（预览解码）不预载；多段重复出现的角色不重复计
    assert roles_for(spec, paths) == ("te", "vae", "dit")
    # 不在 paths 里的声明角色不进预装载集
    assert roles_for(spec, {"te": "/t"}) == ("te",)
    # 视频家族走 video_* 声明
    vspec = SimpleNamespace(
        id="stub_video", media="video", condition_roles=("te",),
        sampling_roles=("dit",), decode_roles=("vae",), ref_condition_roles=(),
        video_condition_roles=("te",), video_sampling_roles=("dit",),
        video_decode_roles=("video_vae",), decode_role_flags={}, attn_modes=("flex",))
    assert roles_for(vspec, {"te": "/t", "dit": "/d", "video_vae": "/vv"}) == \
        ("te", "dit", "video_vae")


# ---------------------------------------------------------------- 入队执法
def test_submit_preload_defaults_and_enqueue(monkeypatch):
    session, store = RecordingSession(), FakeStore()
    api = make_api(monkeypatch, session=session, store=store)
    snap = api.submit_preload({"family": "stub_family"})
    assert snap["kind"] == "preload" and snap["status"] == "queued"
    # 缺省档落值：quant = 家族出厂档（桩）、attn = 首个合法档；回写进作业请求
    assert snap["request"]["quant"] == "int8" and snap["request"]["attn"] == "flex"
    assert session.checked == ["stub_family"]          # 预估提醒在入队前（非门槛）
    assert store.calls and store.calls[0][1] == "preload"


def test_submit_preload_explicit_options_kept(monkeypatch):
    api = make_api(monkeypatch)
    snap = api.submit_preload({"family": "stub_family", "quant": "bf16", "attn": "sdpa"})
    assert snap["request"]["quant"] == "bf16" and snap["request"]["attn"] == "sdpa"


def test_submit_preload_budget_is_advisory(monkeypatch):
    """预算已降级为预估提醒：会话记了 overage 也照常入队（旧 vram_budget 预拒绝已退役）。"""
    session = RecordingSession(advisory={"tier": "int8", "predicted_peak_mib": 18000,
                                         "usable_mib": 4000, "over_mib": 14000})
    store = FakeStore()
    api = make_api(monkeypatch, session=session, store=store)
    snap = api.submit_preload({"family": "stub_family"})
    assert snap["status"] == "queued"                 # 提醒不拦入队
    assert session.checked == ["stub_family"]        # 提醒照常打（入队前）
    assert store.calls and store.calls[0][1] == "preload"


def test_submit_preload_missing_model_not_fetched(monkeypatch):
    store = FakeStore()
    api = make_api(monkeypatch, store=store,
                   resolve_error=EngineError(
                       "model_not_found", "权重找不到",
                       details={"catalog": {"source": "modelscope"}}))
    with pytest.raises(EngineError) as exc:
        api.submit_preload({"family": "stub_family"})
    assert exc.value.code == "model_not_found"
    assert exc.value.details["catalog"]["source"] == "modelscope"   # 取件指引原样给向导
    assert store.calls == []          # 永不取件：被拒不入队不装载


# ---------------------------------------------------------------- 执行体
def test_preload_job_loads_all_roles(monkeypatch):
    session = RecordingSession()
    api = make_api(monkeypatch, session=session)
    job = Job(id="p9", request={"family": "stub_family"}, kind="preload")
    res = api._preload_job(job)
    assert session.loaded[0]["roles"] == ("te", "dit", "vae")
    assert session.loaded[0]["options"] == {"quant": "int8", "attn": "flex"}
    assert res["metrics"]["family"] == "stub_family"
    assert res["metrics"]["roles"] == ["te", "dit", "vae"]
    assert res["metrics"]["loaded_seconds"] >= 0.0
    assert res["artifacts"] == []


def test_run_preload_blocking(monkeypatch):
    session = RecordingSession()
    api = make_api(monkeypatch, session=session)
    out = api.run_preload({"family": "stub_family"})
    assert out["job"]["status"] == "succeeded" and out["job"]["kind"] == "preload"
    assert out["job"]["steps"] == 0
    assert session.checked == ["stub_family"]
    assert len(session.loaded) == 1


# ---------------------------------------------------------------- 路由契约
def test_session_load_route():
    aiohttp = pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestClient, TestServer

    from neolab.engine.server import create_app

    class StubAPI:
        def submit_preload(self, payload):
            if payload.get("family") == "bad":
                raise EngineError("family_unsupported", "stub 家族未注册")
            return {"id": "p1", "kind": "preload", "status": "queued", "request": payload}

    async def go():
        async with TestClient(TestServer(create_app(StubAPI()))) as client:
            r = await client.post("/engine/session/load", json={"family": "z_image"})
            assert r.status == 202 and (await r.json())["kind"] == "preload"
            r = await client.post("/engine/session/load", json={"family": "bad"})
            assert r.status == 400
            assert (await r.json())["error"]["code"] == "family_unsupported"
            r = await client.post("/engine/session/load", data=b"not json")
            assert r.status == 400
            assert (await r.json())["error"]["code"] == "request_invalid"

    asyncio.run(go())


# ---------------------------------------------------------------- 命令行
class PreloadStubApi:
    """CLI 传输层桩：submit_preload 记 payload，job 按 statuses 剧本回放。"""

    def __init__(self, statuses=("queued", "succeeded")):
        self.statuses = list(statuses)
        self.payloads = []
        self.polls = 0

    def submit_preload(self, payload):
        self.payloads.append(payload)
        return {"id": "p0", "kind": "preload", "family": "stub", "status": "queued",
                "stage": "queued", "step": 0, "steps": 0, "request": payload,
                "metrics": {}, "artifacts": [], "details": {}, "code": None, "error": None}

    def job(self, job_id):
        status = self.statuses[min(self.polls, len(self.statuses) - 1)]
        self.polls += 1
        snap = {"id": "p0", "kind": "preload", "family": "stub", "status": status,
                "stage": "done" if status == "succeeded" else status,
                "step": 0, "steps": 0, "request": {}, "metrics": {}, "artifacts": [],
                "details": {}, "code": None, "error": None}
        if status == "succeeded":
            snap["metrics"] = {"family": "stub", "roles": ["dit"],
                               "loaded_seconds": 1.25}
        if status == "failed":
            snap.update({"code": "model_not_found", "error": "权重找不到",
                         "details": {"role": "dit"}})
        return snap


def run_cli(stub, argv):
    from neolab.engine.cli import main
    out, err = io.StringIO(), io.StringIO()
    code = main(argv, api_factory=lambda args, ctx: stub, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_cli_preload_payload_and_poll():
    stub = PreloadStubApi(statuses=("queued", "queued", "succeeded"))
    code, text, _ = run_cli(stub, [
        "preload", "z_image", "--base-url", "http://127.0.0.1:8765",
        "--model", "dit=aaa.safetensors", "--model", "te=bbb.safetensors",
        "--quant", "int8", "--attn", "flex", "--poll", "0"])
    assert code == 0
    assert stub.payloads == [{"family": "z_image",
                              "models": {"dit": "aaa.safetensors",
                                         "te": "bbb.safetensors"},
                              "quant": "int8", "attn": "flex"}]
    body = json.loads(text)
    assert body["ok"] is True and body["command"] == "preload"
    assert body["job"]["status"] == "succeeded"
    assert body["metrics"]["loaded_seconds"] == 1.25


def test_cli_preload_defaults_omitted():
    stub = PreloadStubApi()
    code, text, _ = run_cli(stub, ["preload", "z_image", "--base-url", "http://h:1",
                                   "--poll", "0"])
    assert code == 0
    # 档不给 = 服务端落值，CLI 不猜（payload 里不出现 quant/attn 位）
    assert stub.payloads == [{"family": "z_image", "models": {}}]


def test_cli_preload_failed_terminal():
    stub = PreloadStubApi(statuses=("queued", "failed"))
    code, text, _ = run_cli(stub, ["preload", "z_image", "--base-url", "http://h:1",
                                   "--poll", "0"])
    assert code == 3                      # EXIT_JOB_FAILED：作业终态失败
    body = json.loads(text)
    assert body["ok"] is False and body["code"] == "model_not_found"


def test_cli_preload_detach():
    stub = PreloadStubApi()
    code, text, _ = run_cli(stub, ["preload", "z_image", "--base-url", "http://h:1",
                                   "--detach"])
    assert code == 0 and stub.polls == 0
    assert json.loads(text)["detached"] is True
    # 本地模式 --detach = 预装载白做（进程退出即收），显式拒
    code, text, _ = run_cli(PreloadStubApi(), ["preload", "z_image", "--detach"])
    assert code == 2
    assert json.loads(text)["code"] == "detach_requires_base_url"