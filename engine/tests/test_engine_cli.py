"""命令行入口（`engine/cli.py`）的离线测试：零 GPU、零权重、零网络。

三条腿都测到，且只测 CLI 自己的契约：
  · 参数装配：flag -> payload 字段（逐字对齐 `schema` 的契约字段名）；
  · 本地传输：`StubAPI` 鸭子桩（方法面与 `EngineAPI` 同名，状态机照剧本走）；
  · HTTP 传输：`StubTransport` 回放 `/engine/*` 的契约响应（含 400/404 错误体）。
判据是「stdout 那份 JSON + 退出码 + code」—— 这条测试红/绿说的是 CLI 契约，不碰引擎数值路径。
"""
import io
import json

import pytest

from neolab.core import cli
from neolab.core.cli import (EXIT_INTERRUPTED, EXIT_INTERNAL, EXIT_JOB_FAILED, EXIT_OK,
                               EXIT_REJECTED, EXIT_TIMEOUT, EXIT_TRANSPORT, CliError, HttpEngine,
                               lora_entries, main, normalize_base_url, size_pair)
from neolab.errors import EngineError


# ---------------- 桩：作业状态机 + HTTP 响应回放 ----------------
class StubApi:
    """`EngineAPI` 的鸭子桩：方法名同名，作业按 `statuses` 剧本推进（不碰显存）。"""

    def __init__(self, statuses=("queued", "running", "succeeded"), kind="image"):
        self.statuses = list(statuses)
        self.kind = kind
        self.payloads = []
        self.dry_runs = []
        self.plans = []
        self.cancels = []
        self.polls = 0
        self.out_root = "reports/stub-out"

    def snapshot(self, status):
        snap = {"id": "j0", "kind": self.kind, "family": "stub", "status": status,
                "stage": status, "step": 1, "steps": 2, "request": {},
                "metrics": {}, "artifacts": [], "details": {}}
        if status == "succeeded":
            snap["metrics"] = {"png": "reports/stub-out/a.png", "sigmas": [1.0, 0.5],
                               "trajectory": [[0.0], [1.0]], "spans": [{"name": "load", "seconds": 1.0}],
                               "stage_seconds": {"load": 1.0}, "session": {"loaded": None},
                               "load_counts": {"dit": 1}, "peak_bytes": 123,
                               "mean_step_seconds": 0.5,
                               "lora": {"targets": 2, "baked": 0, "bypass": 2, "unmapped": [],
                                        "forms": {"lora": 2},
                                        "entries": [{"param": "blocks.0.attn.wq.weight", "rank": 32},
                                                    {"param": "blocks.0.mlp.up.weight", "rank": 32}]}}
            snap["artifacts"] = ["reports/stub-out/a.png"]
        if status == "failed":
            snap.update({"code": "image_flat", "error": "出图平坦（最大通道 std=0.0）",
                         "details": {"worst_std": 0.0}})
        if status == "cancelled":
            snap.update({"code": "job_cancelled", "error": "作业已取消"})
        return snap

    def submit(self, payload):
        self.payloads.append(("image", payload))
        return self.snapshot("queued")

    def submit_video(self, payload):
        self.payloads.append(("video", payload))
        return self.snapshot("queued")

    def dry_run(self, payload, kind="image"):
        self.dry_runs.append((kind, payload))
        return {"family": "stub", "kind": kind, "media": "image",
                "models": {}, "grid": [2, 2], "tokens": 4,
                "params": {"quant": payload.get("quant")}, "detail": {}, "request": payload}

    def plan(self, payload, kind="image"):
        self.plans.append((kind, payload))
        return {"resolved": {"family": "stub", "kind": kind,
                             "params": {"quant": payload.get("quant")}},
                "decisions": {"sim": {"cap_mib": None, "source": "unset"},
                              "roles": {}, "residency": {}}}

    def job(self, job_id):
        index = min(self.polls, len(self.statuses) - 1)
        self.polls += 1
        return self.snapshot(self.statuses[index])

    def jobs(self):
        return [self.snapshot("running"), self.snapshot("succeeded")]

    def cancel(self, job_id):
        self.cancels.append(job_id)
        return self.snapshot("cancelled")

    def unload(self):
        return {"unloaded": True}

    def health(self):
        return {"ok": True, "device": "cuda", "cuda": True, "vram_free_mib": 1000,
                "session": {"loaded": None}, "families": ["stub"], "out_root": "reports/stub-out"}

    def manifest(self):
        return {"schema_version": "test", "families": {"stub": {"id": "stub"},
                                                       "other": {"id": "other"}}}

    def models(self):
        return [{"name": "a.safetensors", "role": "dit", "engine_family": "stub"},
                {"name": "B.safetensors", "role": "dit", "engine_family": "other"},
                {"name": "vae.safetensors", "role": "vae", "engine_family": "stub"}]


class StubTransport:
    """`transport(method, path, body) -> (status, text)`：按路由表回放契约响应（无网络）。

    路由值 = `(status, data)`；任一项写成**列表**就按调用次数逐格推进（越界停在最后一格），
    用来演一发作业从 queued 走到终态的轮询序列。`data` 是 dict 自动 JSON 编码，
    是 str 原样吐 —— 用来演「响应体违约」那两条（非 JSON、无 error 结构）。
    """

    def __init__(self, routes):
        self.routes = dict(routes)
        self.calls = []
        self.seen = {}

    def _pick(self, value, index):
        return value[min(index, len(value) - 1)] if isinstance(value, list) else value

    def __call__(self, method, path, body=None):
        self.calls.append((method, path, body))
        key = (method, path)
        index = self.seen.get(key, 0)        # 每次调用只推进一格（status 与 data 共用这一格）
        self.seen[key] = index + 1
        if key not in self.routes:
            return 404, json.dumps({"error": {"code": "job_not_found",
                                              "message": f"无此路由 {path}"}})
        status, data = self.routes[key]
        status = self._pick(status, index)
        if isinstance(data, str):
            return status, data        # 原样吐：演「响应体不是 JSON」那一条
        return status, json.dumps(self._pick(data, index))



def run(argv, api=None, factory=None, stdin_text=""):
    """跑一次 CLI，返回 (退出码, stdout 那份 JSON, stderr 全文)。"""
    out, err = io.StringIO(), io.StringIO()
    api_factory = factory or (lambda args, ctx: api if api is not None else StubApi())
    code = main(argv, api_factory=api_factory, stdout=out, stderr=err,
                stdin=io.StringIO(stdin_text))
    return code, json.loads(out.getvalue()), err.getvalue()


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """轮询测试不真睡觉（`cli.time.sleep` 在模块内调用，替换后由 monkeypatch 自动还原）。"""
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)


# ---------------- 参数装配：flag -> 契约字段（CLI 不发明字段） ----------------
def test_image_flags_map_onto_generate_request_fields():
    api = StubApi()
    code, env, _ = run(["image", "--prompt", "一只猫", "--family", "stub", "--size", "832x480",
                        "--seed", "7", "--steps", "6", "--cfg", "1.0", "--sampler", "euler",
                        "--scheduler", "simple", "--shift", "3.0", "--negative", "糊",
                        "--ref", "E:/refs/1.png", "--ref", "E:/refs/2.png",
                        "--ref-resolution", "512", "--ref-method", "index_timestep_zero",
                        "--attn", "sdpa", "--quant", "bf16",
                        "--residency", "cpu", "--dit-residency", "vram",
                        "--model", "dit=x.safetensors",
                        "--lora", "E:/lora/a.safetensors:0.8",
                        "--out-prefix", "cli", "--check-determinism"], api=api)
    assert code == EXIT_OK
    kind, payload = api.payloads[0]
    assert kind == "image"
    assert payload["width"] == 832 and payload["height"] == 480
    assert payload["seed"] == 7 and payload["steps"] == 6 and payload["shift"] == 3.0
    assert payload["refs"] == ["E:/refs/1.png", "E:/refs/2.png"]
    assert payload["ref_resolution"] == 512 and payload["ref_method"] == "index_timestep_zero"
    assert payload["attn"] == "sdpa" and payload["quant"] == "bf16"
    assert payload["residency"] == "cpu" and payload["dit_residency"] == "vram"
    assert payload["models"] == {"dit": "x.safetensors"}
    assert payload["lora"] == [{"path": "E:/lora/a.safetensors", "strength": 0.8}]
    assert payload["out_prefix"] == "cli" and payload["check_determinism"] is True
    from neolab.core.schema import GenerateRequest
    assert set(payload) <= set(GenerateRequest.__dataclass_fields__)


def test_role_shorthand_flags_fill_models():
    """`--dit` / `--te` / `--vae` = `--model 角色=路径` 的等价写法（哪个槽放哪个文件）。

    简写只收**跨家族公共角色**；家族专有角色（`video_vae` / `audio_vae` / `tae` / `upscaler`）照旧走
    `--model`。两处同写同一角色 → 简写位赢（它是更近的显式意图）。
    `--quant` 显式给：桩没有真权重，缺省档那条路要读盘（`test_quant_default_*` 三件专管它）。
    """
    api = StubApi()
    code, _, _ = run(["image", "--prompt", "p", "--quant", "bf16",
                      "--dit", "a_d.safetensors",
                      "--te", "a_te.safetensors",
                      "--vae", "a_vae.safetensors"], api=api)
    assert code == EXIT_OK
    assert api.payloads[0][1]["models"] == {"dit": "a_d.safetensors",
                                            "te": "a_te.safetensors",
                                            "vae": "a_vae.safetensors"}

    run(["image", "--prompt", "p", "--quant", "bf16",
         "--model", "dit=m_d.safetensors", "--model", "vae=m_vae.safetensors",
         "--te", "m_te.safetensors"], api=api)
    assert api.payloads[-1][1]["models"] == {"dit": "m_d.safetensors",
                                             "vae": "m_vae.safetensors",
                                             "te": "m_te.safetensors"}

    run(["image", "--prompt", "p", "--quant", "bf16",
         "--model", "dit=m_d.safetensors", "--dit", "s_d.safetensors"], api=api)
    assert api.payloads[-1][1]["models"]["dit"] == "s_d.safetensors"   # 简写位赢

    run(["video", "--prompt", "p", "--frames", "9", "--quant", "bf16",
         "--dit", "v_d.safetensors", "--model", "video_vae=vv.safetensors"], api=api)
    assert api.payloads[-1][1]["models"] == {"dit": "v_d.safetensors",
                                             "video_vae": "vv.safetensors"}


def test_video_flags_map_onto_video_request_fields():
    api = StubApi(kind="video")
    code, env, _ = run(["video", "--prompt", "p", "--frames", "39", "--fps", "24",
                        "--first-frame", "E:/a.png", "--last-frame", "E:/b.png",
                        "--keyframe-noise", "0.999", "--ref-image", "E:/r1.png",
                        "--ref-video", "E:/v1.mp4", "--ref-audio", "E:/a1.wav",
                        "--tae", "--upscale", "1.5", "--no-audio", "--quant", "int8",
                        "--attn", "sage"],
                       api=api)
    assert code == EXIT_OK
    kind, payload = api.payloads[0]
    assert kind == "video"
    assert payload["frames"] == 39 and payload["fps"] == 24
    assert payload["first_frame"] == "E:/a.png" and payload["keyframe_noise"] == 0.999
    assert payload["ref_images"] == ["E:/r1.png"]
    assert payload["ref_videos"] == ["E:/v1.mp4"] and payload["ref_audios"] == ["E:/a1.wav"]
    assert payload["tae"] is True and payload["upscale"] == 1.5
    assert payload["audio"] is False
    assert payload["attn"] == "sage"                 # 视频侧有 attn 位（MiniMaxH3 sage/sol 接入）
    assert "residency" not in payload                # 视频契约没有 residency / dit_residency
    from neolab.core.schema import VideoRequest
    assert set(payload) <= set(VideoRequest.__dataclass_fields__)


def test_json_request_body_is_the_base_and_flags_override_it():
    body = json.dumps({"prompt": "from-body", "steps": 20, "seed": 3,
                       "width": 640, "height": 640, "negative": "糊"})
    api = StubApi()
    code, env, _ = run(["image", "--request-json", body, "--steps", "5", "--quant", "bf16"],
                       api=api)
    assert code == EXIT_OK
    _, payload = api.payloads[0]
    assert payload["prompt"] == "from-body"      # 请求体打底，flag 覆盖它
    assert payload["steps"] == 5 and payload["seed"] == 3
    assert payload["width"] == 640 and payload["negative"] == "糊"


def test_request_body_from_stdin_and_file(tmp_path):
    body = json.dumps({"prompt": "from-stdin", "steps": 9})
    api = StubApi()
    code, env, _ = run(["image", "--request", "-", "--quant", "bf16"], api=api,
                       stdin_text=body)
    assert code == EXIT_OK
    assert api.payloads[0][1]["steps"] == 9
    path = tmp_path / "req.json"
    path.write_text(body, encoding="utf-8")
    other = StubApi()
    code, env, _ = run(["image", "--request", str(path), "--quant", "bf16"], api=other)
    assert code == EXIT_OK and other.payloads[0][1]["prompt"] == "from-stdin"


def test_contract_is_enforced_before_submit_on_both_legs():
    """未知字段 / 空 prompt = 退出码 2 + 逐字 code，**作业根本没入队**（两条腿同一份执法）。"""
    api = StubApi()
    code, env, _ = run(["image", "--request-json", json.dumps({"prompt": "p", "nope": 1}),
                        "--quant", "bf16"], api=api)
    assert (code, env["code"]) == (EXIT_REJECTED, "request_field_unknown")
    assert api.payloads == []
    code, env, _ = run(["image", "--prompt", "  ", "--quant", "bf16"], api=api)
    assert (code, env["code"]) == (EXIT_REJECTED, "request_invalid")
    code, env, _ = run(["image", "--request-json", "{不是JSON", "--quant", "bf16"], api=api)
    assert (code, env["code"]) == (EXIT_REJECTED, "request_invalid")
    assert api.payloads == []



# ---------------- --quant 缺省 = 问家族侧要出厂档（CLI 不写码制词表） ----------------
def test_quant_flag_beats_family_default(monkeypatch):
    """显式给了 `--quant` 就不碰家族档（家族档函数被换成一枪炸响的哨兵）。"""
    def boom(req, is_client):
        raise AssertionError("显式给了 --quant 不该落家族出厂档")
    monkeypatch.setattr(cli, "family_default_quant", boom)
    api = StubApi()
    code, env, _ = run(["image", "--prompt", "p", "--quant", "nvfp4"], api=api)
    assert code == EXIT_OK and api.payloads[0][1]["quant"] == "nvfp4"


def test_quant_default_asks_family_side(monkeypatch):
    """没给 `--quant`：落值取自家族侧，并落进 payload（哨兵只记录调用形状）。"""
    seen = []

    def fake(req, is_client):
        seen.append((req.family, is_client))
        return "bf16"
    monkeypatch.setattr(cli, "family_default_quant", fake)
    api = StubApi()
    code, env, _ = run(["image", "--prompt", "p", "--family", "stub"], api=api)
    assert code == EXIT_OK
    assert seen == [("stub", False)]
    assert api.payloads[0][1]["quant"] == "bf16"


def test_quant_default_failure_is_explicit(monkeypatch):
    """家族定位失败**不静默换档**：透传 code（这里是 model_required）+ 退出码 2。"""
    def boom(req, is_client):
        raise EngineError("model_required", 'family="auto" 需要 models.dit')
    monkeypatch.setattr(cli, "family_default_quant", boom)
    code, env, _ = run(["image", "--prompt", "p"], api=StubApi())
    assert (code, env["code"]) == (EXIT_REJECTED, "model_required")


def test_family_default_quant_client_mode_says_it_reads_local_disk(monkeypatch):
    """客户端模式的家族定位吃**本地**模型根：失败消息必须把这条说破，不让人猜。"""
    from neolab.core import registry

    def boom(req):
        raise EngineError("model_not_found", "本机找不到这发权重")
    monkeypatch.setattr(registry, "family_of_request", boom)
    req = cli.request_from_payload({"prompt": "p", "models": {"dit": "x.safetensors"}},
                                   "image")
    with pytest.raises(CliError) as got:
        cli.family_default_quant(req, True)
    assert got.value.exit_code == EXIT_REJECTED
    assert got.value.code == "model_not_found"
    assert "local model root" in got.value.message   # 客户端模式吃本地模型根，消息说破（cli.py 包装已英文化）


def test_family_of_request_is_the_same_resolution_as_enqueue(monkeypatch):
    """CLI 的家族定位与入队执法**同一条**：`family_of_request` 就是 `resolve_request` 的前半段。

    桩掉 `resolve_models`（不碰盘），两条路径给出同一个 spec —— 执法只有一处落点。
    """
    from neolab.core import registry
    from neolab.core.schema import GenerateRequest

    monkeypatch.setattr(registry, "resolve_models", lambda req, spec: {})
    req = GenerateRequest(prompt="p", family="z_image")
    assert registry.family_of_request(req) is registry.resolve_request(req)[0]


# ---------------- 装配小工具的判据 ----------------
def test_size_lora_and_role_pair_shapes():
    assert size_pair("1024x576") == (1024, 576)
    with pytest.raises(CliError):
        size_pair("1024*576")
    # Windows 盘符自带冒号：强度按最后一个冒号切，不把盘符切成空 path
    assert lora_entries(["E:/m/a.safetensors:0.8"]) == [{"path": "E:/m/a.safetensors",
                                                         "strength": 0.8}]
    assert lora_entries(["a.safetensors"]) == [{"path": "a.safetensors", "strength": 1.0}]
    assert lora_entries(["E:/m/b.safetensors:-1.5"])[0]["strength"] == -1.5
    with pytest.raises(CliError):
        cli.role_pairs(["没有等号"], "--model")


def test_base_url_shape_is_enforced():
    assert normalize_base_url("http://127.0.0.1:8765/") == "http://127.0.0.1:8765"
    with pytest.raises(CliError):
        normalize_base_url("127.0.0.1:8765")
    with pytest.raises(CliError):
        normalize_base_url("ftp://x")



# ---------------- 运行控制：轮询·超时·中断·detach·指标瘦不瘦·退出码 ----------------
def test_local_generation_runs_to_succeeded_with_full_metrics():
    api = StubApi()
    code, env, _ = run(["image", "--prompt", "p", "--quant", "bf16"], api=api)
    assert code == EXIT_OK
    assert env["ok"] is True and env["command"] == "image" and env["transport"] == "local"
    assert env["job"]["status"] == "succeeded"
    assert env["artifacts"] == ["reports/stub-out/a.png"]
    # 默认出口 = 作业快照的指标**逐字**（不删字段、不改名、不压平）
    assert env["metrics"] == api.snapshot("succeeded")["metrics"]
    assert "metrics_brief" not in env["metrics"]
    assert env["wall_seconds"] >= 0


def test_brief_drops_debug_evidence_and_says_what_it_dropped():
    api = StubApi()
    code, env, _ = run(["image", "--prompt", "p", "--quant", "bf16", "--brief"], api=api)
    metrics = env["metrics"]
    full = api.snapshot("succeeded")["metrics"]
    assert metrics["metrics_brief"] is True
    # 剔了什么必须**明说**：BRIEF_DROP 里在场的 + 逐条 LoRA 注入表
    assert metrics["metrics_dropped"] == [k for k in cli.BRIEF_DROP if k in full] + ["lora.entries"]
    assert "sigmas" not in metrics and "trajectory" not in metrics and "spans" not in metrics
    assert "session" not in metrics
    assert metrics["png"] == full["png"] and metrics["peak_bytes"] == full["peak_bytes"]
    # LoRA 侧只剔逐条表：targets/baked/bypass/unmapped 是判据，留着
    assert "entries" not in metrics["lora"]
    assert metrics["lora"]["targets"] == 2 and metrics["lora"]["bypass"] == 2
    assert "entries" in full["lora"]        # 默认出口不瘦（逐条注入表在）


def test_failed_job_is_exit_3_with_engine_code_and_snapshot():
    api = StubApi(statuses=("queued", "running", "failed"))
    code, env, _ = run(["image", "--prompt", "p", "--quant", "bf16"], api=api)
    assert code == EXIT_JOB_FAILED
    assert env["ok"] is False and env["code"] == "image_flat"
    assert env["details"]["job_id"] == "j0" and env["details"]["status"] == "failed"
    assert env["details"]["job"]["metrics"] == {}


def test_cancelled_job_is_exit_3_with_job_cancelled_code():
    api = StubApi(statuses=("queued", "cancelled"))
    code, env, _ = run(["image", "--prompt", "p", "--quant", "bf16"], api=api)
    assert code == EXIT_JOB_FAILED and env["code"] == "job_cancelled"


def test_timeout_cancels_the_job_and_exits_4(monkeypatch):
    ticks = [100.0, 100.0, 200.0]        # t0 → 第一格未到限 → 第二格过限

    def fake_time():
        return ticks.pop(0) if ticks else 200.0
    monkeypatch.setattr(cli.time, "time", fake_time)
    api = StubApi(statuses=("queued", "running", "running", "succeeded"))
    code, env, _ = run(["image", "--prompt", "p", "--quant", "bf16", "--timeout", "1"], api=api)
    assert code == EXIT_TIMEOUT and env["code"] == "cli_timeout"
    assert api.cancels == ["j0"]        # **先发取消**再退出，不给队列留挂着的作业
    assert env["details"]["last_status"] == "running"


def test_ctrl_c_cancels_the_job_and_exits_130():
    class InterruptApi(StubApi):
        def job(self, job_id):
            self.polls += 1
            if self.polls == 2:
                raise KeyboardInterrupt
            return self.snapshot("running")
    api = InterruptApi()
    code, env, _ = run(["image", "--prompt", "p", "--quant", "bf16"], api=api)
    assert code == EXIT_INTERRUPTED and env["code"] == "interrupted"
    assert api.cancels == ["j0"]


def test_detach_local_is_rejected():
    code, env, _ = run(["image", "--prompt", "p", "--quant", "bf16", "--detach"], api=StubApi())
    assert (code, env["code"]) == (EXIT_REJECTED, "detach_requires_base_url")


def test_dry_run_local_resolves_without_touching_the_queue():
    api = StubApi()
    code, env, _ = run(["image", "--prompt", "p", "--family", "stub", "--quant", "bf16",
                        "--dry-run"], api=api)
    assert code == EXIT_OK
    assert env["command"] == "dry_run" and env["resolved"]["family"] == "stub"
    assert api.payloads == [] and api.polls == 0      # 不入队、不轮询


# ---------------- 容量决策预览（plan）与模拟旋钮参数化（--sim-vram-mib） ----------------
def test_plan_subcommand_surface():
    """plan 的参数面：kind 位置参（缺省 image）+ 图/片并集 flag + `--sim-vram-mib`。"""
    parser = cli.build_parser()
    args = parser.parse_args(["plan", "--prompt", "p"])
    assert args.kind == "image" and args.sim_vram_mib is None
    args = parser.parse_args(["plan", "video", "--prompt", "p", "--frames", "9",
                              "--residency", "cpu", "--sim-vram-mib", "12288"])
    assert args.kind == "video" and args.frames == 9
    assert args.residency == "cpu"                    # 并集面：两种契约字段都在
    assert args.sim_vram_mib == "12288"
    with pytest.raises(SystemExit):                   # kind 词表外显式拒（argparse 2）
        parser.parse_args(["plan", "audio"])


def test_plan_run_passes_payload_and_kind_through():
    api = StubApi()
    code, env, _ = run(["plan", "image", "--prompt", "p", "--quant", "int8",
                        "--sim-vram-mib", "12288"], api=api)
    assert code == EXIT_OK
    assert env["command"] == "plan" and env["kind"] == "image"
    assert env["resolved"]["family"] == "stub" and env["decisions"]["sim"]["source"] == "unset"
    kind, payload = api.plans[0]
    assert kind == "image" and payload["quant"] == "int8" and payload["prompt"] == "p"
    assert api.payloads == []                         # plan 不入队

    code, env, _ = run(["plan", "video", "--prompt", "p", "--frames", "9",
                        "--quant", "int8"], api=api)
    assert code == EXIT_OK and env["kind"] == "video"
    assert api.plans[-1][0] == "video" and api.plans[-1][1]["frames"] == 9


def test_plan_and_sim_are_local_only():
    """验证旋钮不进请求契约：plan 无服务端路由、--sim-vram-mib 不发往常驻服务 —— 都显式拒。"""
    code, env, _ = client({}, ["plan", "--prompt", "p"] + BASE)
    assert (code, env["code"]) == (EXIT_REJECTED, "plan_local_only")
    code, env, _ = client({}, ["image", "--prompt", "p", "--sim-vram-mib", "100"] + BASE)
    assert (code, env["code"]) == (EXIT_REJECTED, "sim_vram_local_only")


def test_sim_vram_flag_wires_into_the_default_api():
    """`--sim-vram-mib` 的装配腿：默认工厂把显式参数送进会话（显式参数 > env > 未设）。"""
    args = cli.build_parser().parse_args(["image", "--prompt", "p", "--sim-vram-mib", "16384"])
    api = cli.default_api_factory(args, {"device": "cpu"})
    assert api.session.sim_vram_mib == 16384
    assert api.session.sim_vram_state()["source"] == "param"
    # 非法显式参数：构造期即 residency_unsupported（与 env 同口径，不静默）
    bad = cli.build_parser().parse_args(["image", "--prompt", "p", "--sim-vram-mib", "nope"])
    with pytest.raises(EngineError) as got:
        cli.default_api_factory(bad, {"device": "cpu"})
    assert got.value.code == "residency_unsupported"


def test_progress_lines_go_to_stderr_and_stdout_stays_one_json():
    api = StubApi(statuses=("queued", "running", "running", "succeeded"))
    code, env, err = run(["image", "--prompt", "p", "--quant", "bf16", "--progress"], api=api)
    assert code == EXIT_OK
    lines = [line for line in err.splitlines() if line.strip()]
    assert lines and all(line.startswith("[neolab]") for line in lines)
    assert any("status=running" in line for line in lines)


def test_stdout_is_exactly_one_json_document():
    out, err = io.StringIO(), io.StringIO()
    code = main(["image", "--prompt", "p", "--quant", "bf16"],
                api_factory=lambda args, ctx: StubApi(), stdout=out, stderr=err)
    text = out.getvalue()
    assert code == EXIT_OK and text.endswith("\n") and text.count("\n") == 1
    assert json.loads(text)["ok"] is True


def test_engine_error_from_the_facade_is_exit_2_with_code_and_details():
    class RejectApi(StubApi):
        def submit(self, payload):
            raise EngineError("attn_unsupported", "家族只验收 flex", {"want": ["flex"]})
    code, env, _ = run(["image", "--prompt", "p", "--quant", "bf16"], api=RejectApi())
    assert code == EXIT_REJECTED and env["code"] == "attn_unsupported"
    assert env["details"] == {"want": ["flex"]}


def test_unexpected_exception_is_exit_1_and_stack_is_opt_in():
    class ExplodingApi(StubApi):
        def submit(self, payload):
            raise RuntimeError("未预期的一发")
    code, env, _ = run(["image", "--prompt", "p", "--quant", "bf16"], api=ExplodingApi())
    assert code == EXIT_INTERNAL and env["code"] == "internal"
    assert env["details"]["exception"] == "RuntimeError"
    assert "traceback" not in env["details"]
    code, env, _ = run(["image", "--prompt", "p", "--quant", "bf16", "--traceback"],
                       api=ExplodingApi())
    assert "Traceback" in env["details"]["traceback"]
    assert "RuntimeError" in env["details"]["traceback"]
    assert "test_engine_cli" in env["details"]["traceback"]


def test_argparse_shape_errors_exit_2_without_json():
    out, err = io.StringIO(), io.StringIO()
    with pytest.raises(SystemExit) as got:
        main(["image", "--no-such-flag"], api_factory=lambda args, ctx: StubApi(),
             stdout=out, stderr=err)
    assert got.value.code == EXIT_REJECTED
    assert out.getvalue() == ""      # argparse 自己的诊断走它自己的流，stdout 不掺



# ---------------- 只读查询：models / manifest / health ----------------
def test_models_filters_locally_and_reports_both_counts():
    api = StubApi()
    code, env, _ = run(["models", "--role", "dit", "--match", "a."], api=api)
    assert code == EXIT_OK
    # count = 过滤后的总数，returned = 切片后的条数（两个数都给，agent 不用猜被截没有）
    assert env["count"] == 1 and env["returned"] == 1
    assert env["models"][0]["name"] == "a.safetensors"
    code, env, _ = run(["models", "--family", "stub", "--limit", "1"], api=api)
    assert env["count"] == 2 and env["returned"] == 1
    assert env["models"][0]["name"] == "a.safetensors"


def test_manifest_family_slice_and_unknown_family_names_the_registered_ones():
    api = StubApi()
    code, env, _ = run(["manifest", "--family", "stub"], api=api)
    assert code == EXIT_OK and list(env["manifest"]["families"]) == ["stub"]
    code, env, _ = run(["manifest", "--family", "nope"], api=api)
    assert (code, env["code"]) == (EXIT_REJECTED, "family_unsupported")
    assert "stub" in env["message"]        # 拒的时候要给出可用值，不让人猜


def test_health_reports_the_out_root_of_the_engine_that_ran_it():
    code, env, _ = run(["health"], api=StubApi())
    assert code == EXIT_OK
    assert env["health"]["out_root"] == "reports/stub-out"
    assert env["out_root"] == "reports/stub-out"


def test_local_only_commands_demand_base_url():
    for argv in (["jobs"], ["job", "j0"], ["cancel", "j0"], ["unload"]):
        code, env, _ = run(argv, api=StubApi())
        assert (code, env["code"]) == (EXIT_REJECTED, "client_mode_required"), argv


# ---------------- 客户端腿：`/engine/*` 路由·契约错误体·传输故障 ----------------
BASE = ["--base-url", "http://127.0.0.1:8765", "--quant", "bf16"]


def client(routes, argv):
    transport = StubTransport(routes)
    api = HttpEngine("http://127.0.0.1:8765", transport=transport)
    code, env, _ = run(argv, api=api)
    return code, env, transport


def test_http_leg_walks_the_contract_routes_and_polls_to_terminal():
    done = {"id": "j7", "kind": "image", "status": "succeeded", "stage": "done",
            "metrics": {"png": "E:/out/a.png", "sigmas": [1.0]},
            "artifacts": ["E:/out/a.png"]}
    code, env, transport = client(
        {("POST", "/engine/image/generate"): (202, {"id": "j7", "status": "queued"}),
         ("GET", "/engine/jobs/j7"): ([200, 200, 200],
                                      [{"id": "j7", "status": "queued"},
                                       {"id": "j7", "status": "running"},
                                       done])},
        ["image", "--prompt", "一只猫"] + BASE)
    assert code == EXIT_OK
    assert env["transport"] == "http" and env["base_url"] == "http://127.0.0.1:8765"
    assert env["job"]["status"] == "succeeded" and env["metrics"]["png"] == "E:/out/a.png"
    method, path, body = transport.calls[0]
    assert (method, path) == ("POST", "/engine/image/generate")
    assert body["prompt"] == "一只猫" and body["quant"] == "bf16"
    assert [call[1] for call in transport.calls[1:]] == ["/engine/jobs/j7"] * 3


def test_http_400_contract_error_maps_to_exit_2_with_server_code():
    code, env, _ = client(
        {("POST", "/engine/image/generate"): (400, {"error": {
            "code": "quant_file_mismatch", "message": "请求档与权重码制不吻合",
            "details": {"form": "plain"}}})},
        ["image", "--prompt", "p"] + BASE)
    assert code == EXIT_REJECTED and env["code"] == "quant_file_mismatch"
    assert env["details"] == {"form": "plain"}
    assert env["transport"] == "http"


def test_http_404_is_a_rejected_lookup_not_a_transport_failure():
    code, env, _ = client({}, ["job", "ghost", "--base-url", "http://127.0.0.1:8765"])
    assert code == EXIT_REJECTED and env["code"] == "job_not_found"



def test_non_contract_response_bodies_are_transport_failures():
    code, env, _ = client({("GET", "/engine/health"): (200, "<html>网关插了一发")},
                          ["health", "--base-url", "http://127.0.0.1:8765"])
    assert code == EXIT_TRANSPORT and env["code"] == "engine_response_invalid"
    assert "网关" in env["message"]
    code, env, _ = client({("GET", "/engine/health"): (500, {"detail": "无 error 结构"})},
                          ["health", "--base-url", "http://127.0.0.1:8765"])
    assert code == EXIT_TRANSPORT and env["details"]["http_status"] == 500


def test_http_timeout_path_cancels_through_the_contract_route(monkeypatch):
    ticks = [100.0, 100.0, 200.0]

    def fake_time():
        return ticks.pop(0) if ticks else 200.0
    monkeypatch.setattr(cli.time, "time", fake_time)
    code, env, transport = client(
        {("POST", "/engine/image/generate"): (202, {"id": "j8", "status": "queued"}),
         ("GET", "/engine/jobs/j8"): (200, {"id": "j8", "status": "running"}),
         ("POST", "/engine/jobs/j8/cancel"): (200, {"id": "j8", "status": "cancelled"})},
        ["image", "--prompt", "p", "--timeout", "1"] + BASE)
    assert code == EXIT_TIMEOUT and env["code"] == "cli_timeout"
    assert ("POST", "/engine/jobs/j8/cancel", None) in transport.calls


def test_http_readonly_commands_unwrap_the_contract_envelope():
    routes = {("GET", "/engine/models"): (200, {"models": [{"name": "a", "role": "dit"}]}),
              ("GET", "/engine/jobs"): (200, {"jobs": [{"id": "j1", "status": "running"}]}),
              ("POST", "/engine/session/unload"): (200, {"unloaded": True}),
              ("POST", "/engine/jobs/j1/cancel"): (200, {"id": "j1", "status": "cancelled"}),
              ("GET", "/engine/manifest"): (200, {"families": {"stub": {"id": "stub"}}}),
              ("GET", "/engine/health"): (200, {"ok": True, "out_root": "E:/data/output"})}
    base = ["--base-url", "http://127.0.0.1:8765"]
    code, env, _ = client(routes, ["models"] + base)
    assert code == EXIT_OK and env["models"] == [{"name": "a", "role": "dit"}]
    code, env, _ = client(routes, ["jobs"] + base)
    assert env["count"] == 1 and env["jobs"][0]["id"] == "j1"
    code, env, _ = client(routes, ["cancel", "j1"] + base)
    assert code == EXIT_OK and env["job"]["status"] == "cancelled"
    code, env, _ = client(routes, ["unload"] + base)
    assert env["unload"] == {"unloaded": True}
    code, env, _ = client(routes, ["manifest"] + base)
    assert list(env["manifest"]["families"]) == ["stub"]
    code, env, _ = client(routes, ["health"] + base)
    # 客户端模式的产物根由服务端那台给（CLI 不臆造本地路径）
    assert env["health"]["out_root"] == "E:/data/output"
    assert "out_root" not in env


def test_http_dry_run_is_refused_loudly():
    code, env, _ = client({}, ["image", "--prompt", "p", "--dry-run"] + BASE)
    assert (code, env["code"]) == (EXIT_REJECTED, "dry_run_local_only")


def test_default_api_factory_picks_transport_from_base_url():
    args = cli.build_parser().parse_args(["image", "--base-url", "http://127.0.0.1:9999/",
                                          "--header", "X-Api-Key=abc", "--http-timeout", "7"])
    api = cli.default_api_factory(args, {"transport": "http"})
    assert isinstance(api, HttpEngine)
    assert api.base_url == "http://127.0.0.1:9999"
    assert api.headers == {"X-Api-Key": "abc"}
    assert api.timeout == 7.0


def test_video_leg_uses_the_video_route():
    done = {"id": "v1", "kind": "video", "status": "succeeded", "metrics": {"mp4": "E:/o.mp4"},
            "artifacts": ["E:/o.mp4"]}
    code, env, transport = client(
        {("POST", "/engine/video/generate"): (202, {"id": "v1", "status": "queued"}),
         ("GET", "/engine/jobs/v1"): (200, done)},
        ["video", "--prompt", "p", "--frames", "39"] + BASE)
    assert code == EXIT_OK and env["metrics"]["mp4"] == "E:/o.mp4"
    assert transport.calls[0][:2] == ("POST", "/engine/video/generate")


# ---------------- 出处复用：--from 打底腿 + provenance 子命令 ---------------- #
def _png_with_request(tmp_path, name="a.png"):
    """一张内嵌了出处的 PNG（与产物落盘同一条写入路径）。"""
    from PIL import Image
    from neolab.core import provenance
    from neolab.core.schema import GenerateRequest
    req = GenerateRequest(prompt="一只在雨里的猫，写实", seed=42, steps=8)
    p = tmp_path / name
    Image.new("RGB", (8, 8)).save(p, pnginfo=provenance.png_info(req))
    return p


def test_from_flag_replays_embedded_request(tmp_path):
    api = StubApi()
    png = _png_with_request(tmp_path)
    code, env, _ = run(["image", "--from", str(png), "--quant", "bf16"], api=api)
    assert code == EXIT_OK and env["ok"] is True and env["command"] == "image"
    kind, body = api.payloads[0]
    assert kind == "image"
    assert body["prompt"] == "一只在雨里的猫，写实" and body["seed"] == 42 and body["steps"] == 8
    assert body["quant"] == "bf16"


def test_from_flag_lets_field_flags_win(tmp_path):
    api = StubApi()
    png = _png_with_request(tmp_path)
    code, env, _ = run(["image", "--from", str(png), "--quant", "bf16", "--seed", "999"], api=api)
    assert code == EXIT_OK
    body = api.payloads[0][1]
    assert body["seed"] == 999 and body["prompt"] == "一只在雨里的猫，写实"


def test_from_flag_is_mutually_exclusive_with_request_body(tmp_path):
    api = StubApi()
    png = _png_with_request(tmp_path)
    code, env, _ = run(["image", "--from", str(png), "--request-json", "{}"], api=api)
    assert (code, env["code"]) == (EXIT_REJECTED, "cli_flag_invalid")
    assert api.payloads == []


def test_from_flag_rejects_unreadable_provenance(tmp_path):
    from PIL import Image
    api = StubApi()
    plain = tmp_path / "plain.png"
    Image.new("RGB", (8, 8)).save(plain)
    for arg in (str(plain), str(tmp_path / "nope.png")):
        code, env, _ = run(["image", "--from", arg, "--quant", "bf16"], api=api)
        assert (code, env["code"]) == (EXIT_REJECTED, "request_invalid")
    assert api.payloads == []


def test_from_flag_replays_video_request(tmp_path):
    import torch
    from neolab.core import provenance
    from neolab.core.schema import VideoRequest
    from neolab.core.video import write_mp4
    api = StubApi()
    req = VideoRequest(prompt="一只在雨里的猫", seed=5)
    mp4 = tmp_path / "v.mp4"
    frames = torch.linspace(0.0, 1.0, 3 * 4 * 32 * 32).reshape(3, 4, 32, 32)
    write_mp4(mp4, frames, torch.zeros(2, 2048), fps=24, sample_rate=32000,
              provenance_json=provenance.request_json(req))
    code, env, _ = run(["video", "--from", str(mp4), "--quant", "bf16"], api=api)
    assert code == EXIT_OK
    kind, body = api.payloads[0]
    assert kind == "video" and body["prompt"] == "一只在雨里的猫" and body["seed"] == 5


def test_provenance_subcommand_reads_and_saves(tmp_path):
    png = _png_with_request(tmp_path)
    code, env, _ = run(["provenance", str(png)])
    assert code == EXIT_OK and env["ok"] is True and env["command"] == "provenance"
    assert env["v"] == 1 and env["saved"] is None
    assert env["request"]["prompt"] == "一只在雨里的猫，写实" and env["request"]["seed"] == 42
    saved = tmp_path / "r.json"
    code, env2, _ = run(["provenance", str(png), "--save", str(saved)])
    assert code == EXIT_OK and env2["saved"] == str(saved)
    assert json.loads(saved.read_text(encoding="utf-8")) == env["request"]
    # 落的文件直接喂回 --request：导出/回放闭环
    api = StubApi()
    code, env3, _ = run(["image", "--request", str(saved), "--quant", "bf16"], api=api)
    assert code == EXIT_OK
    assert api.payloads[0][1]["seed"] == 42


def test_provenance_subcommand_rejects_unreadable(tmp_path):
    from PIL import Image
    code, env, _ = run(["provenance", str(tmp_path / "nope.png")])
    assert (code, env["code"]) == (EXIT_REJECTED, "request_invalid")
    plain = tmp_path / "plain.png"
    Image.new("RGB", (8, 8)).save(plain)
    code, env, _ = run(["provenance", str(plain)])
    assert (code, env["code"]) == (EXIT_REJECTED, "request_invalid")

