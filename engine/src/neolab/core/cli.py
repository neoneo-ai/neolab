"""命令行入口（agent 工具口径）：一条命令 = 一次出图/出片/一次查询，stdout 恒为一份 JSON。

四条口径（改这个文件前先读）：
  1. **只做参数装配、传输、轮询与退出码**，不碰数值路径 —— 生成逻辑一律经 `EngineAPI` 门面
     或引擎 HTTP 契约路由（`docs/engine_api.md`），与进程内直调、桌面端逐位同源。
  2. **双传输同一命令面**：不给 `--base-url` = 进程内 `EngineAPI`（跑完退进程，显存自动释放，
     代价是每次重装载权重）；给了 = 派给常驻服务（连已起的 `neolab serve` / 桌面端引擎，
     不为一次出图重装载，并可 `--detach` 后拿 `job` 查）。
  3. **机器读优先**：stdout 只有一份 JSON（进度与诊断走 stderr），成败用退出码判，
     错误带 `code` / `details`（与 HTTP 侧同源），不抛裸 traceback（`--traceback` 才附栈）。
  4. **家族中立**（R1）：本文件不出现家族名，也不写角色词表 —— `--model 角色=名` 原样进 payload，
     「这族出厂是哪档码制」经 `registry.family_of_request` + `families.base.default_quant_for` 问家族侧。
  5. **本地取件**（`download`）：清单驱动的下载（断点续传 + 校验 + 落位），不建 EngineAPI、
     不初始化 GPU session；生成路径永不自动取件 —— 缺模型显式报错，报错带清单指引
     （registry 的 `details.catalog`）。
  6. **出处复用**（`--from` / `provenance` 子命令）：读产物内嵌的 request（provenance）
     复跑或导出 —— 同样不建 EngineAPI、不占显存；`--from` 是请求打底腿，与
     `--request`/`--request-json` 互斥（两个打底来源 = 意图不明，显式拒不猜）。
  7. **容量决策预览**（`plan` / `--sim-vram-mib`）：`plan` = dry_run 的解析账 + 逐条档位
     决策（与装载期同一套决策函数，只预测不拦请求，本地 only）；`--sim-vram-mib` 是
     `NEO_VRAM_SIM_MIB` 模拟旋钮的 CLI 显式参数（优先级 = 显式参数 > env > 未设），
     不进请求契约、仅本地进程级（serve 场景继续用 env）。

退出码（agent 判成败不解析文案）：
  0 成功（含 `--detach` 入队成功） / 1 未预期异常 / 2 入队前被拒（家族、能力、码制、路径、
  参数、CLI 参数自相矛盾；argparse 自身也是 2） / 3 作业终态 failed|cancelled /
  4 CLI 超时（已发取消） / 5 传输层失败（连不上、非契约响应） / 130 Ctrl-C（已发取消）。
"""
import argparse
import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

from neolab.families.base import EngineError

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_REJECTED = 2
EXIT_JOB_FAILED = 3
EXIT_TIMEOUT = 4
EXIT_TRANSPORT = 5
EXIT_INTERRUPTED = 130

TERMINAL_STATUSES = ("succeeded", "failed", "cancelled")

# `--brief` 剔掉的重字段：逐 token 轨迹、sigma 表、逐段计时账、会话装载明细是「门」与调试的
# 证据（`m6_engine_smoke.py` 那类脚本吃它们），不是 agent 判成败要读的东西 —— 真发一发里
# 它们占指标体积的九成。留下的都是判据与产物：png / image 通道统计 / peak_bytes / 各段秒数。
BRIEF_DROP = ("trajectory", "sigmas", "spans", "stage_seconds", "step_seconds",
              "session", "load_counts", "promote_counts", "residency", "latent_shape",
              "vram_telemetry")


class CliError(Exception):
    """CLI 层的显式失败：带 `code` 与退出码，stdout 落结构化 JSON，不抛裸 traceback。

    `code` 词表与引擎/HTTP 侧同源（`EngineError.code` 原样透传）；CLI 自己只新增
    `cli_timeout` / `interrupted` / `client_mode_required` / `detach_requires_base_url` /
    `dry_run_local_only` / `plan_local_only` / `sim_vram_local_only` / `base_url_invalid` /
    `cli_flag_invalid` / `request_invalid` / `engine_unreachable` / `engine_response_invalid`
    这些「调用侧才有的事」。
    """

    def __init__(self, code, message, exit_code=EXIT_REJECTED, details=None):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.exit_code = exit_code
        self.details = dict(details or {})


class TransportError(CliError):
    """传输层失败（退出码 5）：连不上、超时、非 JSON、非契约响应体。"""

    def __init__(self, code, message, details=None):
        super().__init__(code, message, EXIT_TRANSPORT, details)


# ---------------- 参数装配的小工具（形状问题在这层判，语义问题交给 schema/registry） ----------------
def normalize_base_url(value):
    """`--base-url` 的形状执法：必须是带 scheme 与 netloc 的 http(s) 前缀，尾部斜杠吃掉。

    函数名不叫 `base_url`：`HttpEngine.__init__(self, base_url, ...)` 里参数会遮蔽同名模块函数
    （首测就撞在这条上，见 `tests/test_engine_cli.py` 的 `test_base_url_shape_is_enforced`）。
    """
    v = str(value).strip()
    parsed = urlparse(v)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise CliError("base_url_invalid",
                       f"--base-url requires http(s)://host:port, got {value!r}")
    return v.rstrip("/")


def header_pairs(items):
    out = {}
    for item in items or []:
        key, sep, value = str(item).partition("=")
        if not sep or not key.strip():
            raise CliError("cli_flag_invalid", f"--header requires key=value form, got {item!r}")
        out[key.strip()] = value.strip()
    return out


def size_pair(value):
    parts = str(value).strip().lower().split("x")
    if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
        raise CliError("cli_flag_invalid",
                       f"--size requires widthxheight (e.g. 1024x576), got {value!r}")
    return int(parts[0]), int(parts[1])


def role_pairs(items, flag):
    """`--model 角色=名`（可重复）-> payload 的 `models` 字典。角色名**不在这层解释**。"""
    out = {}
    for item in items or []:
        key, sep, value = str(item).partition("=")
        if not sep or not key.strip() or not value.strip():
            raise CliError("cli_flag_invalid",
                           f"{flag} requires role=model form (e.g. {flag} dit=xxx.safetensors), "
                           f"got {item!r}")
        out[key.strip()] = value.strip()
    return out


def lora_entries(items):
    """`--lora 路径[:强度]`（可重复）-> `[{path, strength}]`。

    强度用 `rsplit`：Windows 路径自带盘符冒号（`E:\\models\\a.safetensors:0.8`），
    按第一个冒号切会把盘符切成空 path。强度范围/形状由 `schema.lora_entries` 执法。
    """
    out = []
    for item in items or []:
        raw = str(item)
        if ":" in raw and raw.rsplit(":", 1)[1].strip().lstrip("-").replace(".", "", 1).isdigit():
            path, strength = raw.rsplit(":", 1)
            out.append({"path": path.strip(), "strength": float(strength)})
        else:
            out.append({"path": raw.strip(), "strength": 1.0})
    if any(not e["path"] for e in out):
        raise CliError("cli_flag_invalid", "--lora received an empty path")
    return out


# ---------------- HTTP 客户端传输（stdlib，不引第三方 HTTP 依赖） ----------------
class HttpEngine:
    """CLI 的常驻服务客户端：**方法面与 `EngineAPI` 鸭子同形**，只走 `/engine/*` 契约路由。

    口径：
      · 请求体/响应体逐字复用 `docs/engine_api.md` 的 HTTP 契约（入队 202 + 作业快照）；
      · 400/404 的 `{"error": {code, message, details}}` 还原成 `EngineError` 交回主流程，
        于是「被拒 = 退出码 2、code 逐字」这条与本地模式**共用同一个出口**；
      · 连不上 / 超时 / 非 JSON / 非契约响应体 = `TransportError`（退出码 5），不抛裸 traceback；
      · `dry_run` 是服务端没有的动作（引擎无预览路由）—— 显式拒，不假装支持。
    注入 `transport(method, path, body) -> (status, text)` 可在无网络条件下测完这条腿。
    """

    def __init__(self, base_url, headers=None, timeout=30.0, transport=None):
        self.base_url = normalize_base_url(base_url)
        self.headers = dict(headers or {})
        self.timeout = float(timeout)
        self.transport = transport
        self.out_root = None      # 客户端模式的产物根由服务端定（见 `health()` 的 `out_root`）

    def _urlopen(self, method, path, body):
        data = json.dumps(body).encode("utf-8") if body is not None else b""
        url = self.base_url + path
        req = Request(url, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        req.add_header("Accept", "application/json")
        for key, value in self.headers.items():
            req.add_header(key, value)
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                return int(resp.status), resp.read().decode("utf-8", "replace")
        except HTTPError as exc:        # 4xx/5xx：响应体就是契约里的错误体，交给 _call 判
            return int(exc.code), exc.read().decode("utf-8", "replace")
        except (URLError, TimeoutError, OSError) as exc:
            raise TransportError("engine_unreachable",
                                 f"{method} {url} unreachable ({type(exc).__name__}: {exc}); "
                                 f"confirm the engine service is up (neolab serve) and the --base-url port",
                                 {"url": url, "timeout_seconds": self.timeout}) from exc

    def _call(self, method, path, body=None):
        if self.transport is not None:
            status, raw = self.transport(method, path, body)
        else:
            status, raw = self._urlopen(method, path, body)
        try:
            data = json.loads(raw)
        except ValueError as exc:
            raise TransportError("engine_response_invalid",
                                 f"{method} {path} -> {status} response is not JSON: {str(raw)[:200]!r}",
                                 {"url": self.base_url + path, "http_status": int(status)}) from exc
        if 200 <= int(status) < 300:
            return data
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict) and err.get("code"):
            raise EngineError(str(err["code"]), str(err.get("message", "")), err.get("details"))
        raise TransportError("engine_response_invalid",
                             f"{method} {path} -> {status} response body has no contract error structure: "
                             f"{str(data)[:200]!r}",
                             {"url": self.base_url + path, "http_status": int(status)})

    def health(self):
        return self._call("GET", "/engine/health")

    def manifest(self):
        return self._call("GET", "/engine/manifest")

    def models(self):
        return self._call("GET", "/engine/models").get("models", [])

    def submit(self, payload):
        return self._call("POST", "/engine/image/generate", payload)

    def submit_video(self, payload):
        return self._call("POST", "/engine/video/generate", payload)

    def job(self, job_id):
        return self._call("GET", f"/engine/jobs/{quote(str(job_id), safe='')}")

    def jobs(self):
        return self._call("GET", "/engine/jobs").get("jobs", [])

    def cancel(self, job_id):
        return self._call("POST", f"/engine/jobs/{quote(str(job_id), safe='')}/cancel")

    def unload(self):
        return self._call("POST", "/engine/session/unload")

    def submit_preload(self, payload):
        return self._call("POST", "/engine/session/load", payload)

    def dry_run(self, payload, kind="image"):
        raise CliError("dry_run_local_only",
                       f"--dry-run is a local parse action (engine service has no preview route): drop --base-url "
                       f"to parse locally, or submit the {kind} job directly")



# ---------------- 请求体装配（打底腿：--from 内嵌出处 / --request 文件 / --request-json；flag 覆盖） ----------------
# 逐字段 flag 的落点 = 请求契约字段名（`schema.GenerateRequest` / `VideoRequest`），
# 对应表见 docs/engine_api.md。子命令只声明自己契约里存在的字段：视频侧有 --attn
# （`VideoRequest` 有 attn 位），但没有 --residency / --dit-residency（视频契约无这两字段），
# 越契约的 flag 从结构上就不存在。
_VALUE_FLAGS = {
    "prompt": "prompt", "negative": "negative", "family": "family",
    "seed": "seed", "steps": "steps", "cfg": "cfg",
    "sampler": "sampler", "scheduler": "scheduler", "shift": "shift",
    "out_prefix": "out_prefix", "out_name": "out_name", "quant": "quant",
    "ref_method": "ref_method", "ref_resolution": "ref_resolution",
    "attn": "attn", "residency": "residency", "dit_residency": "dit_residency",
    "frames": "frames", "fps": "fps", "upscale": "upscale",
    "first_frame": "first_frame", "last_frame": "last_frame",
    "keyframe_noise": "keyframe_noise",
    "step_cache": "step_cache", "step_cache_threshold": "step_cache_threshold",
    "plato_key": "plato_key", "continue_from": "continue_from",
}
_MULTI_FLAGS = {
    "ref": "refs", "ref_image": "ref_images", "ref_video": "ref_videos",
    "ref_audio": "ref_audios",
}
# 角色简写位：常用三件的权重直给（ComfyUI 侧就是「哪个槽放哪个文件」的口径）。
# 其余角色（video_vae / audio_vae / tae / upscaler / first_frame_vae …）一律走 `--model 角色=路径`
# —— 简写只收**跨家族都存在的公共角色**，不在此处硬写家族专有词表。
_ROLE_SHORTHANDS = ("dit", "te", "vae")


def load_request_body(args, stdin=None):
    """`--from 产物`（内嵌出处）/ `--request 文件` / `--request -`（stdin）/ `--request-json` -> 请求体字典。

    三条打底腿互斥（`--from` 与另两条同给 = 意图不明，显式拒不猜优先级）；
    逐字段 flag 覆盖任何打底腿（flag 是显式意图）。
    """
    from_artifact = getattr(args, "from_artifact", None)
    if from_artifact:
        if getattr(args, "request", None) or getattr(args, "request_json", None):
            raise CliError("cli_flag_invalid",
                           "--from is mutually exclusive with --request/--request-json: two base request sources, intent unclear")
        from neolab.core import provenance
        path = Path(from_artifact)
        if not path.is_file():
            raise CliError("request_invalid", f"--from artifact does not exist: {from_artifact}",
                           EXIT_REJECTED, {"artifact": str(path)})
        env = provenance.read_request(path)
        if env is None:
            raise CliError("request_invalid",
                           f"--from artifact has no readable provenance (not embedded or carrier unreadable): {from_artifact}",
                           EXIT_REJECTED, {"artifact": str(path)})
        return dict(env["request"])
    raw = None
    if getattr(args, "request", None):
        if args.request == "-":
            raw = (stdin or sys.stdin).read()
        else:
            path = Path(args.request)
            if not path.is_file():
                raise CliError("request_invalid", f"--request file does not exist: {args.request}")
            raw = path.read_text(encoding="utf-8")
    elif getattr(args, "request_json", None):
        raw = args.request_json
    if raw is None:
        return {}
    try:
        body = json.loads(raw)
    except ValueError as exc:
        raise CliError("request_invalid", f"request body is not valid JSON: {exc}") from exc
    if not isinstance(body, dict):
        raise CliError("request_invalid", "request body must be a JSON object ({...})")
    return body


def build_payload(args, stdin=None):
    """请求体 = 打底腿（`--from` 出处 / JSON 请求体）+ 逐字段 flag 覆盖（flag 是显式意图，赢）。"""
    payload = load_request_body(args, stdin=stdin)
    for dest, field in _VALUE_FLAGS.items():
        value = getattr(args, dest, None)
        if value is not None:
            payload[field] = value
    for dest, field in _MULTI_FLAGS.items():
        items = getattr(args, dest, None)
        if items:
            payload[field] = [str(item) for item in items]
    if getattr(args, "size", None):
        payload["width"], payload["height"] = size_pair(args.size)
    models = role_pairs(args.model, "--model") if getattr(args, "model", None) else {}
    for role in _ROLE_SHORTHANDS:
        value = getattr(args, role, None)
        if value is not None:
            models[role] = str(value)      # 简写位是更近的显式意图 → 覆盖 --model 同角色
    if models:
        payload["models"] = models
    if getattr(args, "lora", None):
        payload["lora"] = lora_entries(args.lora)
    for dest in ("check_determinism", "tae", "hide_tail", "two_pass"):
        if getattr(args, dest, False):
            payload[dest] = True
    if getattr(args, "no_audio", False):
        payload["audio"] = False
    return payload


def request_from_payload(payload, kind):
    """payload -> 请求对象：**入队前先把契约过一遍**（未知字段 / 空 prompt 显式失败）。

    为什么 CLI 自己发这一枪：本地模式 `EngineAPI.submit` 也会校验，但客户端模式若把垃圾发过去，
    失败要绕一趟 HTTP 才回来。两条腿共用 `schema.from_dict` 这同一份执法（不复制校验逻辑），
    code 与逐字消息在两种模式下**完全一致**。
    """
    from neolab.core.schema import GenerateRequest, VideoRequest
    return (VideoRequest if kind == "video" else GenerateRequest).from_dict(payload)


def family_default_quant(req, is_client):
    """`--quant` 未显式给时的**出厂档落值**：家族定位 + 家族侧码制事实。

    为什么必须问家族侧、不在 CLI 里猜：请求契约的默认档是 `int8`，而「这族出厂是哪一发、
    什么码制」是家族自己的事 —— plain bf16 的出厂件按 int8 档请求，会在解析期被
    `registry.check_role_quant` 显式拒（`quant_file_mismatch`，拒得对，是填值错）。
    口径与解析期执法同源：`registry.family_of_request` 定位家族，
    `families.base.default_quant_for` 读出厂件的码制事实。

    定位失败**不静默跳过**：跳过 = 替调用方猜一档（多半就撞上面那发拒）。显式要 `--quant`
    才是可诊断的失败。客户端模式下家族定位吃**本地**模型根，消息里把这条明说。
    """
    from neolab.core import registry
    from neolab.families.base import default_quant_for

    try:
        spec = registry.family_of_request(req)
    except EngineError as exc:
        if is_client:
            raise CliError(exc.code,
                           f"{exc.message} (client-mode family resolution uses the local model root: "
                           f"if this run's weights are not on this machine, pass --quant explicitly)",
                           EXIT_REJECTED, exc.details) from exc
        raise
    stage = default_quant_for(spec)
    if not stage:
        raise CliError("quant_default_unresolved",
                       f"family {spec.id} declares no quant_formats; cannot resolve factory default, pass --quant explicitly")
    return stage




# ---------------- 参数面（argparse；子命令 = 契约动作，flag = 契约字段） ----------------
# 控制台输出（含 --help）一律英文 ASCII：Windows 控制台代码页在管道/捕获下把中文变乱码。
# 中文只进注释、文档与落盘数据（AGENTS.md 硬口径）。
def _add_request_input(sp):
    sp.add_argument("--request", help="JSON request body file (same contract as the HTTP body); '-' reads stdin")
    sp.add_argument("--request-json", dest="request_json",
                    help="JSON request body string (per-field flags override it)")
    sp.add_argument("--from", dest="from_artifact",
                    help="artifact path (.png/.mp4): start from its embedded request (provenance), "
                         "per-field flags override it; mutually exclusive with --request/--request-json")


def _add_sim_flag(sp):
    """`--sim-vram-mib`：模拟显存容量的 CLI 显式参数（验证旋钮，不进请求契约）。

    优先级 = 显式参数 > env `NEO_VRAM_SIM_MIB` > 未设；只模拟决策不模拟物理（钳制
    决策端读数，分配仍落真卡）。非法值 = `residency_unsupported` 显式失败。
    仅本地进程级：客户端模式（`--base-url`）显式拒 —— serve 场景继续用 env。
    """
    sp.add_argument("--sim-vram-mib", dest="sim_vram_mib", default=None, metavar="N",
                    help="simulate total VRAM (MiB, verification knob, not a request field): "
                         "priority = explicit param > env NEO_VRAM_SIM_MIB > unset; gates, "
                         "downgrades and pool returns follow the small-card decision path "
                         "(decision only, not physics); local process only")


def _add_model_root_flag(sp):
    """`--model-root`：显式模型根（优先级 = 显式参数 > env `NEO_MODEL_ROOT` > 派生缺省）。

    派生缺省 = `<仓库根>/models`（marker 上溯，自动建；见 `registry.resolve_model_root`）。
    显式参数在分派前经 `registry.set_model_root` 落地，消费侧调用期读、即刻生效。
    """
    sp.add_argument("--model-root", dest="model_root", default=None, metavar="PATH",
                    help="model root override (priority: --model-root > env NEO_MODEL_ROOT > "
                         "derived default <repo root>/models, auto-created)")


def _add_generation_flags(sp, video=False):
    """请求面 flag。`video=None` = 图/片并集面（`plan` 用：两种契约字段都在，
    跨 kind 混用由 schema 显式拒 —— 如给 video 请求带 `--residency`）。"""
    _add_request_input(sp)
    sp.add_argument("--prompt")
    sp.add_argument("--negative")
    sp.add_argument("--family", help="family id; default auto = resolved from the weight header root-key signature")
    sp.add_argument("--size", help="width x height (e.g. 1024x576)")
    sp.add_argument("--seed", type=int)
    sp.add_argument("--steps", type=int)
    sp.add_argument("--cfg", type=float)
    sp.add_argument("--sampler")
    sp.add_argument("--scheduler")
    sp.add_argument("--shift", type=float, help="sigma shift; default = the family factory shift")
    sp.add_argument("--model", action="append", default=None, metavar="ROLE=MODEL",
                    help="per-role model (repeatable; name = filename under the model root or an absolute path)")
    for role in _ROLE_SHORTHANDS:
        sp.add_argument(f"--{role}", dest=role, default=None, metavar="PATH",
                        help=f"{role} weight path (same as --model {role}=PATH; this one wins if both are given)")
    sp.add_argument("--lora", action="append", default=None, metavar="PATH[:STRENGTH]",
                    help="LoRA injection (repeatable; strength defaults to 1.0, window [-2, 2])")
    sp.add_argument("--out-prefix", dest="out_prefix")
    sp.add_argument("--out-name", dest="out_name",
                    help="explicit output file name (plain name only; empty = engine default "
                         "{prefix}_{family}_{geometry}_{seed}_{timestamp}; taken name increments _2/_3)")
    sp.add_argument("--quant", help="DiT load tier; default = the family factory tier (read from the factory file)")
    sp.add_argument("--attn", help="attention implementation; legal values are that family's attn_modes")
    sp.add_argument("--step-cache", help="step cache tier (TeaCache); legal values are that family's step_cache_modes (off/tea)")
    sp.add_argument("--step-cache-threshold", dest="step_cache_threshold", type=float,
                    help="step cache threshold (0 = family default; higher skips more aggressively: cheaper but rougher)")
    sp.add_argument("--check-determinism", dest="check_determinism", action="store_true",
                    help="double forward on the first step as a self-check (off by default)")
    # 条件塔驻留档：图/片契约都有这一位（GenerateRequest.residency / VideoRequest.residency），
    # 所以加在共用段 —— 放任何一侧都会让 `plan`（video=None，两侧都加）撞 argparse 重名。
    sp.add_argument("--residency",
                    help="condition tower residency tier: off / cpu / vram "
                         "(empty string = the family default; \"off\" frees host RAM after encoding)")
    if video is None or video:
        sp.add_argument("--frames", type=int, help="decoded frames (duration window comes from the family)")
        sp.add_argument("--fps", type=int)
        sp.add_argument("--tae", action="store_true",
                        help="TAE preview decode (skip the video VAE; needs the family's tae_preview acceptance)")
        sp.add_argument("--upscale", type=float, help="latent-space upscale factor (0 = no upscale)")
        sp.add_argument("--two-pass", dest="two_pass", action="store_true",
                        help="two-pass refine (first pass at half canvas -> 2x latent upscale -> "
                             "re-noise -> N-step refine at target; needs capabilities.two_pass; "
                             "v1 route: simple / 8 steps / %%64 canvas)")
        sp.add_argument("--no-audio", dest="no_audio", action="store_true",
                        help="request a silent stream (dual-stream families reject it explicitly)")
        sp.add_argument("--first-frame", dest="first_frame", help="first-frame anchor")
        sp.add_argument("--last-frame", dest="last_frame", help="last-frame anchor")
        sp.add_argument("--keyframe-noise", dest="keyframe_noise", type=float)
        sp.add_argument("--ref-image", dest="ref_image", action="append", default=None,
                        help="ordered reference images (<=9, repeatable)")
        sp.add_argument("--ref-video", dest="ref_video", action="append", default=None,
                        help="ordered reference videos (<=3, the first one is the source video)")
        sp.add_argument("--ref-audio", dest="ref_audio", action="append", default=None,
                        help="ordered reference audio (<=3)")
        sp.add_argument("--plato-key", dest="plato_key",
                        help="Plato Keys donor TE projection calibration key (absolute path / relative to the "
                             "model root / bare name resolved under the model root plato_keys/ subdirectory; needs "
                             "the family's plato_keys capability; the donor tower is resolved from key metadata, "
                             "which stores a model-root-relative path so it is portable across machines)")
        sp.add_argument("--continue-from", dest="continue_from",
                        help="continuation chain source: record id (64-hex) or a finished mp4 path (the engine "
                             "hashes the media pack to get the id); no record = explicit rejection (external video "
                             "continuation is not supported yet); needs the family's continuation capability")
        sp.add_argument("--hide-tail", dest="hide_tail", action="store_true",
                        help="hide-tail (continuation): generate 17 extra frames and drop the tail so the model "
                             "cannot run away at the segment end; output and record tail keep only the retained range")
    if video is None or not video:
        sp.add_argument("--ref", action="append", default=None,
                        help="reference image path (repeatable; order is the condition order)")
        sp.add_argument("--ref-method", dest="ref_method")
        sp.add_argument("--ref-resolution", dest="ref_resolution", type=int)
        sp.add_argument("--dit-residency", dest="dit_residency",
                        help="DiT tier before decode: off / cpu / vram (empty string = the family default)")


def _add_output_flags(sp):
    sp.add_argument("--pretty", action="store_true", help="indent JSON by 2 (single line by default)")
    sp.add_argument("--traceback", action="store_true",
                    help="put the traceback into details.traceback on unexpected exceptions")


def _add_client_flags(sp):
    sp.add_argument("--base-url", dest="base_url",
                    help="dispatch to a resident service (e.g. http://127.0.0.1:8765); unset = in-process engine")
    sp.add_argument("--header", action="append", default=None, metavar="K=V",
                    help="extra request header (repeatable; for auth / gateway hooks)")
    sp.add_argument("--http-timeout", dest="http_timeout", type=float, default=30.0,
                    help="per-request HTTP deadline in seconds")


def _add_run_flags(sp, dry_run=True):
    sp.add_argument("--timeout", type=float, default=0.0,
                    help="deadline waiting for the job to finish (seconds); 0 = unlimited. "
                         "Timeout cancels the job and exits 4")
    sp.add_argument("--poll", type=float, default=0.5, help="poll interval in seconds")
    sp.add_argument("--progress", action="store_true",
                    help="write progress lines to stderr (stdout stays pure JSON)")
    sp.add_argument("--brief", action="store_true",
                    help="slim metrics: drop per-token traces, sigma tables, per-stage timings and the "
                         "per-entry LoRA injection table; also sets metrics_brief=true and metrics_dropped")
    sp.add_argument("--detach", action="store_true",
                    help="enqueue and return immediately (needs --base-url: the job lives in the resident service)")
    if dry_run:
        sp.add_argument("--dry-run", dest="dry_run", action="store_true",
                        help="parse and validate only: no enqueue, no VRAM use (local mode)")
    sp.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                    help="local-mode device; auto = CUDA when available")
    sp.add_argument("--out", help="local-mode output root; default = env NEO_OUT_ROOT, then reports/engine")



def build_parser():
    p = argparse.ArgumentParser(
        prog="neolab",
        description="Neo engine CLI: stdout is always one JSON document, exit code is the verdict "
                    "(0 ok / 2 rejected / 3 job failed / 4 timeout / 5 unreachable / 130 Ctrl-C)",
        epilog="e.g.: neolab image --prompt \"...\" --size 1024x1024 --steps 8 --brief\n"
               "    neolab plan image --prompt \"...\" --sim-vram-mib 12288   "
               "# capacity decision preview (which tier a small card takes, with reasons)\n"
               "    neolab serve --port 8765  then  neolab image "
               "--base-url http://127.0.0.1:8765 ...")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    img = sub.add_parser("image", help="one-shot image (submit the job and poll to a terminal state)")
    _add_generation_flags(img)
    _add_run_flags(img)
    _add_model_root_flag(img)
    _add_sim_flag(img)
    _add_client_flags(img)
    _add_output_flags(img)

    vid = sub.add_parser("video", help="one-shot video (same serial queue, multi-stream video pipeline)")
    _add_generation_flags(vid, video=True)
    _add_run_flags(vid)
    _add_model_root_flag(vid)
    _add_sim_flag(vid)
    _add_client_flags(vid)
    _add_output_flags(vid)

    plan_cmd = sub.add_parser(
        "plan",
        help="capacity decision preview: dry_run resolution plus a simulated-VRAM tier decision "
             "(stream tier / partial budget / residency); no load, no enqueue (the decision side reads the real card)")
    plan_cmd.add_argument("kind", nargs="?", choices=("image", "video"), default="image",
                          help="request contract kind (default image)")
    _add_generation_flags(plan_cmd, video=None)
    _add_model_root_flag(plan_cmd)
    _add_sim_flag(plan_cmd)
    plan_cmd.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                          help="local device; auto = CUDA when available")
    _add_client_flags(plan_cmd)      # 声明了才轮得到 `plan_local_only` 显式拒（同 --dry-run 口径）
    _add_output_flags(plan_cmd)

    models = sub.add_parser("models", help="model library listing (disk scan plus family signature detection)")
    models.add_argument("--role", help="filter by role directory (DiT / condition tower / VAE ...)")
    models.add_argument("--family", help="filter by engine_family")
    models.add_argument("--match", help="filter by name substring (case-insensitive)")
    models.add_argument("--limit", type=int, help="max rows to return (count still gives the filtered total)")
    models.add_argument("--gaps", action="store_true",
                        help="scan gaps against the manifest (local mode): per family, how many items are "
                             "missing, how many GB, and whether a required one is missing")
    _add_model_root_flag(models)
    _add_client_flags(models)
    _add_output_flags(models)

    dl = sub.add_parser("download",
                        help="fetch model assets (manifest-driven local download: resume + verify + place; "
                             "the generation path never fetches automatically)")
    dl.add_argument("family", help="family id (the manifest comes from the families registry)")
    dl.add_argument("--role", help="fetch only this role (default = every required entry of that family)")
    dl.add_argument("--all", dest="all_roles", action="store_true",
                    help="also fetch optional entries (preview decode / latent upscale: missing ones do not block video)")
    dl.add_argument("--source", choices=("modelscope", "huggingface"), default="modelscope",
                    help="fetch source (default modelscope; a failure does not switch source automatically)")
    dl.add_argument("--hf-endpoint", dest="hf_endpoint", default=None,
                    help="HF endpoint / mirror (default = env NEO_HF_ENDPOINT, then huggingface.co)")
    dl.add_argument("--token", default=None,
                    help="source token (default = env HF_TOKEN / MODELSCOPE_TOKEN per source; never echoed into output)")
    dl.add_argument("--force", action="store_true",
                    help="re-download even when the target exists (atomic overwrite, the old file is not kept)")
    dl.add_argument("--dry-run", dest="dry_run", action="store_true",
                    help="print the fetch plan only (target / source / direct link / size); no network, no writes")
    dl.add_argument("--quiet", action="store_true", help="do not write progress to stderr")
    _add_model_root_flag(dl)
    _add_output_flags(dl)

    prov = sub.add_parser("provenance",
                          help="read the request embedded in an artifact (provenance): the basis for a rerun; "
                               "--save writes the request body file")
    prov.add_argument("artifact", help="artifact path (.png/.mp4; readable only if provenance was embedded)")
    prov.add_argument("--save",
                      help="write the request to this JSON file (same contract as the --request body, editable and replayable)")
    _add_output_flags(prov)

    manifest_cmd = sub.add_parser("manifest", help="capability matrix (family -> capability flags / legal tiers / defaults)")
    manifest_cmd.add_argument("--family", help="return only this family (a slice, saves caller tokens)")
    _add_client_flags(manifest_cmd)
    _add_output_flags(manifest_cmd)

    health = sub.add_parser("health", help="device / free VRAM / session / registered families / output root")
    _add_client_flags(health)
    _add_output_flags(health)

    knobs = sub.add_parser(
        "knobs",
        help="every knob in one place: environment variables plus CLI parameters, defaults and current values "
             "(pure local, never touches the GPU)")
    knobs.add_argument("--scope", choices=("engine", "serve", "harness", "scripts", "credential"),
                       help="return only this group (default = the full table)")
    knobs.add_argument("--set-only", dest="set_only", action="store_true",
                       help="return only the knobs actually set in the environment (what is set on this machine)")
    _add_output_flags(knobs)

    jobs = sub.add_parser("jobs", help="job list (needs --base-url: the job table lives in the resident service)")
    _add_client_flags(jobs)
    _add_output_flags(jobs)

    job = sub.add_parser("job", help="inspect one job (needs --base-url)")
    job.add_argument("job_id")
    _add_client_flags(job)
    _add_output_flags(job)

    cancel = sub.add_parser("cancel", help="cancel one job (needs --base-url)")
    cancel.add_argument("job_id")
    _add_client_flags(cancel)
    _add_output_flags(cancel)

    unload = sub.add_parser("unload", help="release the resident session's VRAM (needs --base-url)")
    _add_client_flags(unload)
    _add_output_flags(unload)

    preload = sub.add_parser(
        "preload",
        help="preload family weights into the resident session (client = warm the service and poll to a terminal "
             "state; local = cold-load baseline)")
    preload.add_argument("family", help="family id (auto = needs --model to resolve the DiT path)")
    preload.add_argument("--model", action="append", default=None, metavar="ROLE=MODEL",
                         help="override weights per role (repeatable; default = the family factory files)")
    preload.add_argument("--quant", help="codec tier; default = the family factory tier (read from the factory file)")
    preload.add_argument("--attn", help="attention implementation; default = the family's first legal tier")
    _add_run_flags(preload, dry_run=False)
    _add_model_root_flag(preload)
    _add_client_flags(preload)
    _add_output_flags(preload)

    serve = sub.add_parser("serve", help="start the engine HTTP service (delegates to neolab.core.server)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    serve.add_argument("--out", help="output root; default = env NEO_OUT_ROOT, then reports/engine")
    _add_model_root_flag(serve)
    serve.add_argument("--yield", dest="yield_mode", choices=("on", "off"), default="on",
                       help="card yielding while idle or when another program needs the card: "
                            "on = yield (default); off = keep the weights resident and never give the card back")
    serve.add_argument("--yield-idle-s", dest="yield_idle_s", type=float, default=None, metavar="N",
                       help="yield after this many idle seconds (default 60; 0 = yield only under pressure)")
    serve.add_argument("--yield-other-mib", dest="yield_other_mib", type=float, default=None,
                       metavar="N", help="yield once another program has taken this many MiB on the card (default 512)")
    serve.add_argument("--yield-poll-s", dest="yield_poll_s", type=float, default=None, metavar="N",
                       help="card-yield watch poll interval in seconds (default 1.0)")
    return p



# ---------------- 执行层（本地 = EngineAPI / 客户端 = HttpEngine；分派·轮询·落账同一套） ----------------
def resolve_device(name):
    """`--device=auto` 的落值：`torch.cuda.is_available()` 是唯一判据（解析结果回写进输出）。"""
    if name in ("cuda", "cpu"):
        return name
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def default_api_factory(args, ctx):
    """按 `--base-url` 选传输：给了 = 常驻服务的客户端；没给 = 进程内 `EngineAPI`。

    `--sim-vram-mib` 只走本地腿（验证旋钮不进请求契约）：显式参数经 EngineAPI 进会话，
    优先级 = 显式参数 > env `NEO_VRAM_SIM_MIB` > 未设。
    """
    if getattr(args, "base_url", None):
        return HttpEngine(args.base_url, headers=header_pairs(getattr(args, "header", None)),
                          timeout=getattr(args, "http_timeout", 30.0))
    from neolab.core.api import DEFAULT_OUT_ROOT, EngineAPI
    return EngineAPI(device=ctx.get("device") or "cuda",
                     out_root=getattr(args, "out", None) or DEFAULT_OUT_ROOT,
                     sim_vram_mib=getattr(args, "sim_vram_mib", None))


def metrics_for(snap, brief):
    """指标出口：默认**完整**（与 `/engine/jobs/{id}` 的快照逐位一致）。

    `--brief` 的口径是「剔调试证据、留判据与产物」，并显式打 `metrics_brief` + 剔了什么
    （`metrics_dropped`）—— 让调用方知道这份是瘦过的，不假装指标天生就这么短。
    """
    metrics = dict(snap.get("metrics") or {})
    if not brief:
        return metrics
    dropped = [key for key in BRIEF_DROP if key in metrics]
    for key in dropped:
        metrics.pop(key, None)
    lora = metrics.get("lora")
    if isinstance(lora, dict) and "entries" in lora:
        slim = {k: v for k, v in lora.items() if k != "entries"}
        metrics["lora"] = slim          # 逐条注入表（几十~几百条）是调试证据；计数与 unmapped 留着
        dropped.append("lora.entries")
    metrics["metrics_brief"] = True
    metrics["metrics_dropped"] = dropped
    return metrics


def emit(stream, payload, pretty=False):
    """stdout 只写这一行 JSON（`default=str` 兜住 Path/np 之类的边缘值，不砸在输出上）。"""
    stream.write(json.dumps(payload, ensure_ascii=False, default=str,
                            indent=2 if pretty else None) + "\n")
    stream.flush()


def error_envelope(ctx, code, message, details=None):
    payload = dict(ctx)
    payload.update({"ok": False, "code": code, "message": message})
    if details:
        payload["details"] = details
    return payload


def _poll_loop(api, job_id, args, err, t0):
    deadline = None if float(args.timeout) <= 0 else t0 + float(args.timeout)
    seen = None
    while True:
        snap = api.job(job_id)
        status = str(snap.get("status"))
        if status in TERMINAL_STATUSES:
            return snap
        if getattr(args, "progress", False):
            mark = (status, snap.get("stage"), snap.get("step"))
            if mark != seen:
                seen = mark
                err.write(f"[neolab] job={job_id} status={status} stage={snap.get('stage')} "
                          f"step={snap.get('step')}/{snap.get('steps')} "
                          f"t={round(time.time() - t0, 1)}s\n")
                err.flush()
        if deadline is not None and time.time() >= deadline:
            api.cancel(job_id)
            raise CliError("cli_timeout",
                           f"waited for job {job_id} past --timeout={args.timeout}s, cancel sent "
                           f"(final state per job snapshot; recheck with the job subcommand)",
                           EXIT_TIMEOUT,
                           {"job_id": job_id, "last_status": status,
                            "last_stage": snap.get("stage")})
        time.sleep(max(0.0, float(args.poll)))


def poll_job(api, snap, args, err, t0):
    """轮询到终态。`--timeout` 吃**整发墙钟**（含排队与装载，不只是去噪）。

    超时与 Ctrl-C 都**先发取消**再退出：串行队列里挂着不发取消的作业 = 后面每一发排队的人
    都为这发已死的心智买单（`jobs.py` 的取消在步间生效）。
    """
    job_id = snap.get("id")
    try:
        return _poll_loop(api, job_id, args, err, t0)
    except KeyboardInterrupt:
        try:
            api.cancel(job_id)
        except Exception:
            pass
        raise CliError("interrupted",
                       f"Ctrl-C: cancel sent for job {job_id} (local mode frees VRAM on process exit)",
                       EXIT_INTERRUPTED, {"job_id": job_id}) from None



def require_client(args, command):
    """作业表与常驻会话住在**常驻服务进程**里：一次性进程看不见，显式要 `--base-url`。"""
    if not getattr(args, "base_url", None):
        raise CliError("client_mode_required",
                       f"{command} requires --base-url: job table and resident session live in the engine service process; "
                       f"a one-shot process has no cross-process jobs to query (start neolab serve first)")


def run_generation(api, args, kind, ctx, err, stdin, t0):
    if getattr(args, "sim_vram_mib", None) is not None and ctx.get("transport") == "http":
        raise CliError("sim_vram_local_only",
                       "--sim-vram-mib is a local-process verification knob (not part of the request contract): "
                       "drop --base-url to simulate locally, or set env NEO_VRAM_SIM_MIB in the server process")
    payload = build_payload(args, stdin=stdin)
    is_client = ctx.get("transport") == "http"
    req = request_from_payload(payload, kind)
    if getattr(args, "quant", None) is None:
        payload["quant"] = family_default_quant(req, is_client)
    if getattr(args, "dry_run", False):
        return {"ok": True, "command": "dry_run", "kind": kind,
                "resolved": api.dry_run(payload, kind), "request": payload}, EXIT_OK
    if getattr(args, "detach", False) and not is_client:
        raise CliError("detach_requires_base_url",
                       "--detach requires --base-url: in local mode the queue thread dies with the process, "
                       "the job won't survive to the next query")
    snap = api.submit(payload) if kind == "image" else api.submit_video(payload)
    if getattr(args, "detach", False):
        return {"ok": True, "command": kind, "detached": True, "job": snap,
                "job_id": snap.get("id"),
                "wall_seconds": round(time.time() - t0, 3)}, EXIT_OK
    snap = poll_job(api, snap, args, err, t0)
    status = str(snap.get("status"))
    if status != "succeeded":
        code = snap.get("code") or ("job_cancelled" if status == "cancelled" else "job_failed")
        raise CliError(code, snap.get("error") or f"job {snap.get('id')} reached terminal state {status}",
                       EXIT_JOB_FAILED,
                       {"job_id": snap.get("id"), "status": status,
                        "stage": snap.get("stage"),
                        "details": dict(snap.get("details") or {}),
                        "job": snap})
    return {"ok": True, "command": kind, "job": snap,
            "metrics": metrics_for(snap, getattr(args, "brief", False)),
            "artifacts": list(snap.get("artifacts") or []),
            "wall_seconds": round(time.time() - t0, 3)}, EXIT_OK


def run_plan(api, args, ctx, stdin):
    """`plan` = 本地容量决策预览：解析账（与 dry_run 逐字同源）+ 逐条档位决策与理由。

    仅本地（引擎服务没有预览路由，验证旋钮不进请求契约）：决策端读真实卡
    （模拟旋钮钳制），不装载不生成不占作业队列。
    """
    if ctx.get("transport") == "http":
        raise CliError("plan_local_only",
                       "plan is a local decision preview (engine service has no preview route): drop --base-url "
                       "to preview locally, or use health / manifest to query the resident service")
    payload = build_payload(args, stdin=stdin)
    req = request_from_payload(payload, args.kind)
    if getattr(args, "quant", None) is None:
        payload["quant"] = family_default_quant(req, False)
    body = api.plan(payload, args.kind)
    return {"ok": True, "command": "plan", "kind": args.kind, **body}, EXIT_OK


def run_preload(api, args, ctx, err, t0):
    """预装载：客户端模式 = 给常驻服务预热（与生成同一条串行队列，轮询到终态）；
    本地模式 = 本机冷装载基准（`metrics.loaded_seconds` 是这一发的装载墙钟，
    进程退出即释放显存）。解析链与服务端同源（`schema.PreloadRequest`），
    `--quant` / `--attn` 缺省由服务端落家族出厂档 / 首个合法档 —— CLI 不猜档。
    """
    payload = {"family": args.family, "models": role_pairs(args.model, "--model")}
    if getattr(args, "quant", None):
        payload["quant"] = args.quant
    if getattr(args, "attn", None):
        payload["attn"] = args.attn
    is_client = ctx.get("transport") == "http"
    if getattr(args, "detach", False) and not is_client:
        raise CliError("detach_requires_base_url",
                       "--detach requires --base-url: in local mode the queue thread dies with the process, "
                       "preloading is wasted")
    snap = api.submit_preload(payload)
    if getattr(args, "detach", False):
        return {"ok": True, "command": "preload", "detached": True, "job": snap,
                "job_id": snap.get("id"),
                "wall_seconds": round(time.time() - t0, 3)}, EXIT_OK
    snap = poll_job(api, snap, args, err, t0)
    status = str(snap.get("status"))
    if status != "succeeded":
        code = snap.get("code") or ("job_cancelled" if status == "cancelled" else "job_failed")
        raise CliError(code, snap.get("error") or f"job {snap.get('id')} reached terminal state {status}",
                       EXIT_JOB_FAILED,
                       {"job_id": snap.get("id"), "status": status,
                        "stage": snap.get("stage"),
                        "details": dict(snap.get("details") or {}),
                        "job": snap})
    return {"ok": True, "command": "preload", "job": snap,
            "metrics": metrics_for(snap, getattr(args, "brief", False)),
            "wall_seconds": round(time.time() - t0, 3)}, EXIT_OK


def run_gaps(rows):
    """`models --gaps`：清单 vs 本机文件列表。清单不可用显式报码 —— 不能装没缺口。"""
    from neolab.core import catalog as model_catalog
    gaps = model_catalog.gaps(rows)
    if not gaps["success"]:
        raise CliError(gaps["code"] or "catalog_unavailable",
                       f"model catalog unavailable: {gaps['path']} {gaps['warnings']}",
                       EXIT_REJECTED, {"path": gaps["path"], "warnings": gaps["warnings"]})
    return {"ok": True, "command": "models", "gaps": gaps}, EXIT_OK


def run_models(api, args):
    if getattr(args, "gaps", False):
        if getattr(args, "base_url", None):
            raise CliError("gaps_local_only",
                           "--gaps requires local mode: inline absolute paths must be resolved against the local model root")
        return run_gaps(list(api.models()))
    rows = list(api.models())
    if getattr(args, "role", None):
        rows = [r for r in rows if str(r.get("role")) == args.role]
    if getattr(args, "family", None):
        rows = [r for r in rows if str(r.get("engine_family")) == args.family]
    if getattr(args, "match", None):
        needle = str(args.match).lower()
        rows = [r for r in rows if needle in str(r.get("name", "")).lower()]
    total = len(rows)
    limit = getattr(args, "limit", None)
    if limit is not None:
        rows = rows[:max(0, int(limit))]
    return {"ok": True, "command": "models", "count": total,
            "returned": len(rows), "models": rows}, EXIT_OK


def run_manifest(api, args):
    data = api.manifest()
    family = getattr(args, "family", None)
    if family:
        families = dict(data.get("families") or {})
        if family not in families:
            raise CliError("family_unsupported",
                           f"family {family!r} not in capability matrix; registered: {sorted(families)}")
        data = {"families": {family: families[family]}}
    return {"ok": True, "command": "manifest", "manifest": data}, EXIT_OK


def run_query(api, args, command):
    if command == "health":
        return {"ok": True, "command": command, "health": api.health()}, EXIT_OK
    require_client(args, command)
    if command == "jobs":
        rows = list(api.jobs())
        return {"ok": True, "command": command, "count": len(rows), "jobs": rows}, EXIT_OK
    if command == "job":
        return {"ok": True, "command": command, "job": api.job(args.job_id)}, EXIT_OK
    if command == "cancel":
        return {"ok": True, "command": command, "job": api.cancel(args.job_id)}, EXIT_OK
    return {"ok": True, "command": command, "unload": api.unload()}, EXIT_OK


def run_serve(args, ctx):
    """转接 `neolab.core.server.main`：服务侧的参数口径与独立入口**逐位不变**。

    让卡旋钮只在**显式给了**时才透传 —— 没给 = 服务侧缺省，不拿 CLI 的 None 去压它。
    """
    from neolab.core import server
    argv = ["--host", str(args.host), "--port", str(args.port),
            "--device", ctx.get("device") or "cuda"]
    if getattr(args, "out", None):
        argv += ["--out", str(args.out)]
    if getattr(args, "yield_mode", None) and args.yield_mode != "on":
        argv += ["--yield", str(args.yield_mode)]
    for flag, value in (("--yield-idle-s", getattr(args, "yield_idle_s", None)),
                        ("--yield-other-mib", getattr(args, "yield_other_mib", None)),
                        ("--yield-poll-s", getattr(args, "yield_poll_s", None))):
        if value is not None:
            argv += [flag, str(value)]
    server.main(argv)
    return {"ok": True, "command": "serve", "host": args.host, "port": args.port}, EXIT_OK


def run_download(args, ctx, err):
    """本地取件（清单驱动）：不建 EngineAPI、不占显存；stdout 一份 JSON，进度走 stderr。

    取件失败显式（fail-fast）：已下载的发是原子落位的，重跑断点续传；
    网络类码映射退出码 5（TransportError），其余退出码 2（CliError）。
    """
    from neolab.core import acquire
    from neolab.errors import EngineError
    try:
        settings = acquire.resolve_settings(source=getattr(args, "source", None),
                                            hf_endpoint=getattr(args, "hf_endpoint", None),
                                            token=getattr(args, "token", None))
        plan = acquire.plan_family(args.family,
                                   role=str(getattr(args, "role", "") or ""),
                                   all_roles=bool(getattr(args, "all_roles", False)),
                                   settings=settings,
                                   root=getattr(args, "model_root", None) or None)
        if getattr(args, "dry_run", False):
            return {"ok": True, "command": "download", "dry_run": True,
                    "source": settings.source, "hf_endpoint": settings.hf_endpoint,
                    "count": len(plan), "plan": plan}, EXIT_OK
        progress = None
        if not getattr(args, "quiet", False):
            t0 = time.time()

            def progress(done, total):
                pct = f"{done * 100 / total:.1f}%" if total else "?"
                rate = done / max(1e-9, time.time() - t0)
                print(f"[download] {done / 2**20:.1f}/{(total or 0) / 2**20:.1f} MiB"
                      f" ({pct}, {rate / 2**20:.1f} MiB/s)", file=err, flush=True)
        results = acquire.run_plan(plan, settings=settings,
                                   force=bool(getattr(args, "force", False)),
                                   progress=progress)
    except EngineError as exc:
        details = dict(exc.details or {})
        if exc.code in acquire.TRANSPORT_CODES:
            raise TransportError(exc.code, exc.message, details)
        raise CliError(exc.code, exc.message, EXIT_REJECTED, details)
    return {"ok": True, "command": "download", "source": settings.source,
            "count": len(results), "results": results}, EXIT_OK


def run_provenance(args):
    """读产物内嵌的 request（出处）：stdout 恒一份 JSON；`--save` 落一份请求体文件。

    纯本地读文件：不建 EngineAPI、不占显存（与 download 同一条纪律）。
    `--save` 落的是**裸 request 字典**（与 HTTP 请求体同一契约）—— 可直接喂回
    `--request` / `neolab image --request`，导出与回放闭环。读不出显式拒
    （`request_invalid`，退出码 2）：未内嵌 / 载体读不回 / 文件不存在，不猜不静默。
    """
    from neolab.core import provenance
    path = Path(args.artifact)
    if not path.is_file():
        raise CliError("request_invalid", f"artifact does not exist: {args.artifact}",
                       EXIT_REJECTED, {"artifact": str(path)})
    env = provenance.read_request(path)
    if env is None:
        raise CliError("request_invalid",
                       f"artifact has no readable provenance (not embedded or carrier unreadable): {args.artifact}",
                       EXIT_REJECTED, {"artifact": str(path)})
    saved = None
    if getattr(args, "save", None):
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(env["request"], ensure_ascii=False, indent=2),
                             encoding="utf-8")
        saved = str(save_path)
    return {"ok": True, "command": "provenance", "artifact": str(path),
            "v": env.get("v"), "request": env["request"], "saved": saved}, EXIT_OK


def run_knobs(args):
    """旋钮快照：目录全表（环境变量 + CLI 参数 + 缺省）+ 本机实际值。

    纯本地：不建 EngineAPI、不碰 GPU、不读盘模型库 —— 与 `download` / `provenance`
    同一条纪律（查询类命令不该占显存）。`unregistered_env` 非空 = 环境里有目录没登记的
    旋钮，该补登记（不静默忽略）。
    """
    from neolab.core import knobs
    snap = knobs.snapshot(scope=getattr(args, "scope", None))
    rows = snap["knobs"]
    if getattr(args, "set_only", False):
        rows = [row for row in rows if row["set"]]
    return {"ok": True, "command": "knobs", "count": len(rows),
            "knobs": rows, "unregistered_env": snap["unregistered_env"]}, EXIT_OK


def dispatch(api, args, command, ctx, err, stdin, t0):
    if command == "serve":
        return run_serve(args, ctx)
    if command == "download":
        return run_download(args, ctx, err)
    if command == "provenance":
        return run_provenance(args)
    if command == "knobs":
        return run_knobs(args)
    if command in ("image", "video"):
        return run_generation(api, args, command, ctx, err, stdin, t0)
    if command == "plan":
        return run_plan(api, args, ctx, stdin)
    if command == "preload":
        return run_preload(api, args, ctx, err, t0)
    if command == "models":
        return run_models(api, args)
    if command == "manifest":
        return run_manifest(api, args)
    return run_query(api, args, command)



def main(argv=None, api_factory=None, stdout=None, stderr=None, stdin=None):
    """CLI 入口：返回进程退出码（console script 与 `python -m neolab.core` 共用这一份）。

    测试接缝就是这四个注入位：`api_factory(args, ctx)` 换掉传输（无需 GPU/无需网络），
    `stdout/stderr/stdin` 换掉流。默认路径与手工调用 `EngineAPI` 逐位同源。
    """
    # Windows 管道 std 流默认 locale 编码（cp936/gbk），UTF-8 终端/Kilo 按 UTF-8 解码 → 中文日志乱码。
    # 重配为 UTF-8（控制台走 WriteConsoleW 宽字符路径，不受影响；只改管道捕获）。全局兜底 = env
    # PYTHONIOENCODING=utf-8；此为入口级双保险。幂等、best-effort（流不可重配也不阻断）。
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    parser = build_parser()
    args = parser.parse_args(argv)        # 参数不合法 = argparse 自身退出码 2
    command = args.command
    # 显式模型根（--model-root）在分派前落地：优先级 = 显式参数 > env > 派生缺省。
    # 消费侧（registry / acquire）调用期读 MODEL_ROOT，改完即生效（serve 同进程照走）。
    model_root_flag = getattr(args, "model_root", None)
    if model_root_flag:
        from neolab.core import registry
        registry.set_model_root(model_root_flag)
    ctx = {"command": command,
           "transport": "http" if getattr(args, "base_url", None) else "local"}
    try:
        if ctx["transport"] == "http":
            ctx["base_url"] = normalize_base_url(args.base_url)
        elif getattr(args, "device", None):
            ctx["device"] = resolve_device(args.device)
        # download / provenance / knobs = 纯本地：不建 EngineAPI（不初始化 GPU session，也不走 api 门面 import 链）
        api = None if command in ("download", "provenance", "knobs") else (api_factory or default_api_factory)(args, ctx)
        if ctx["transport"] == "local" and getattr(api, "out_root", None):
            ctx["out_root"] = str(api.out_root)   # 客户端模式看 health 的 out_root（服务端那台的）
        body, code = dispatch(api, args, command, ctx, err, stdin, time.time())
        envelope = dict(ctx)
        envelope.update(body)
    except CliError as exc:
        code = exc.exit_code
        envelope = error_envelope(ctx, exc.code, exc.message, exc.details)
    except EngineError as exc:
        code = EXIT_REJECTED
        envelope = error_envelope(ctx, exc.code, exc.message,
                                  dict(getattr(exc, "details", None) or {}))
    except KeyboardInterrupt:
        code = EXIT_INTERRUPTED
        envelope = error_envelope(ctx, "interrupted",
                                  "Ctrl-C interrupted (client-mode jobs still run on the server; send cancel if needed)")
    except SystemExit:
        raise                             # serve 转接里的 argparse 退出照原样抛
    except Exception as exc:
        code = EXIT_INTERNAL
        details = {"exception": type(exc).__name__}
        if getattr(args, "traceback", False):
            import traceback
            details["traceback"] = "".join(traceback.format_exception(type(exc), exc,
                                                                      exc.__traceback__))
        envelope = error_envelope(ctx, "internal", f"{type(exc).__name__}: {exc}", details)
    emit(out, envelope, getattr(args, "pretty", False))
    return code


if __name__ == "__main__":
    sys.exit(main())

