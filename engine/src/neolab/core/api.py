"""进程内引擎门面（M6-P1 / M7）：测试与脚本直调，GPU 服务（server.py）复用同一个 api 对象。

`api.py` 是纯 Python 门面，`server.py` 是 aiohttp GPU 服务（计划里的双入口口径）。
校验在入队前做：家族认不出、能力位不足、模型找不到，一律显式 `EngineError`，不排队。
作业类型（`Job.kind`）= image / video / preload：同一串行队列、同一 GPU session。
"""
import os
import sys
import threading
import time
from pathlib import Path

import torch

import neolab.families  # noqa: F401  import 即注册家族插件
from neolab.core import registry
from neolab.core import vram_telemetry
from neolab.core.batch import BatchRunner
from neolab.families.base import FAMILIES, EngineError, default_attn_for, default_quant_for
from neolab.core import timing as timing_mod
from neolab.core.image import generate
from neolab.core.jobs import Job, JobStore
from neolab.core.manifest import manifest
from neolab.core.perflog import PerfLog
from neolab.core.schema import (BatchImageRequest, BatchVideoRequest, GenerateRequest,
                                PreloadRequest, VideoRequest, validate, validate_video)
from neolab.core.session import (EngineSession, HOST_FLOOR_MIN_MIB, HOST_FLOOR_PCT,
                                 YIELD_LEDGER_CAP, YIELD_OTHER_GROWTH_MIB, yield_trigger)
from neolab.core.timing_log import append_job_timing
from neolab.core.video import generate_video


# 产物根可配（与 registry 的 MODEL_ROOT 同一口径：import 期读 env，不设环境变量时逐位保持现状）。
# Neo-Studio 桌面端进程内直连时是显式传 `out_root=<数据根>/output`，这一发是给独立服务与脚本用的。
DEFAULT_OUT_ROOT = os.environ.get("NEO_OUT_ROOT") or "reports/engine"

# ---- 闲置让卡旋钮（serve 弹性，FreeVideo §4 同形；plan §4.7 落点） ----
# 旋钮只走参数，不开 env（参数面是 CLI 契约，一处能读全；env 会漏进脚本与桌面端两处）。
# 缺省值即判据常数：要改由调用侧显式给（`neolab serve --yield-*` 经 server.main 透传）。
# 非法值显式失败（与 `sim_vram_mib` 同纪律，不静默换缺省）。
#
# 闲置缺省 60 s（2026-12-16 实测后从 300 s 收下来）：同机常驻的 LLM 引擎与本机引擎
# **争的是宿主内存，不是显存** —— 实测引擎闲置持有时 LLM 掉到 3.97 tok/s（TTFT 14.4 s），
# 让卡后回到 61.56 tok/s（TTFT 0.33 s），空会话基线 94.69 tok/s。300 s 对交互式使用
# 等于「让卡之前先饿三分钟」；60 s 把饿的窗口压到可接受，代价是下一发冷装载
# （实测 9-20 s）。要更积极或更保守都由 `--yield-idle-s` 显式定。
DEFAULT_YIELD_IDLE_S = 60.0
DEFAULT_YIELD_OTHER_MIB = YIELD_OTHER_GROWTH_MIB
DEFAULT_YIELD_POLL_S = 1.0


def yield_knob_float(value, name, default, minimum=None):
    """旋钮归一：显式参数 > 缺省；非数字或越界 = 显式失败（`yield_knob_invalid`）。

    不给 = 缺省（`default`）；给了坏值不悄悄退回缺省 —— 构造/起观察期就炸，
    让调用侧知道参数没生效，而不是带着看不见的口径跑。
    """
    if value is None:
        return float(default)
    try:
        num = float(str(value).strip())
    except (TypeError, ValueError):
        raise EngineError("yield_knob_invalid", f"{name}={value!r} is not a number") from None
    if num < 0:
        raise EngineError("yield_knob_invalid", f"{name}={value!r} cannot be negative")
    if minimum is not None and num < minimum:
        raise EngineError("yield_knob_invalid", f"{name}={value!r} is below {minimum}")
    return num


def _preload_roles(spec, paths):
    """预装载角色集 = 家族声明的条件/采样/解码三段角色 ∩ 已解析路径（出图侧走 image 声明，
    视频家族走 video_* 声明）。口径与 `StageRunner` 对齐：
      · 采样常驻角色不在条件段重复计；
      · 参考图专用角色（`ref_condition_roles`）不预载 —— 预装载服务的是无参考的探测/首发出图；
      · 请求开关角色（`decode_role_flags`：预览解码 / latent 升档这类）不预载 —— 开关打开时
        解码阶段按需装，预装载只保主干路径。
    角色名只从家族声明来，核心不写角色字面量（R1 守卫口径）。
    """
    video = spec.media == "video"
    sampling = tuple(spec.video_sampling_roles if video else spec.sampling_roles)
    declared = tuple(spec.video_condition_roles if video else spec.condition_roles)
    decode = tuple(spec.video_decode_roles if video else spec.decode_roles)
    ref = tuple(spec.ref_condition_roles)
    flags = dict(spec.decode_role_flags)
    roles = []
    for role in declared:
        if role in paths and role not in sampling and role not in ref and role not in roles:
            roles.append(role)
    for role in sampling:
        if role in paths and role not in roles:
            roles.append(role)
    for role in decode:
        if role in paths and role not in roles and role not in flags:
            roles.append(role)
    return tuple(roles)


def is_groups_payload(payload):
    """分组批 Payload 识别：顶层带 groups 键（各组是完整的批量视频请求）。"""
    return isinstance(payload, dict) and "groups" in payload


def group_payloads(payload):
    """解析分组批：groups 必须是非空列表，每组是完整的 BatchVideoRequest Payload。
    顶层多出的键 / 嵌套 groups 都显式拒（不静默忽略）。"""
    if not isinstance(payload, dict):
        raise EngineError("request_invalid", "batch groups payload must be an object")
    extra = sorted(k for k in payload if k != "groups")
    if extra:
        raise EngineError("request_field_unknown",
                          f"unknown request field(s) alongside groups: {extra}")
    groups = payload.get("groups")
    if not isinstance(groups, list) or not groups:
        raise EngineError("request_invalid", "groups must be a non-empty list of batch requests")
    reqs = []
    for i, group in enumerate(groups):
        if not isinstance(group, dict):
            raise EngineError("request_invalid", f"groups[{i}] must be an object")
        reqs.append(BatchVideoRequest.from_dict(group))  # 嵌套 groups 会被未知字段拒
    return reqs


def _resolve_group_requests(payload):
    """分组批入队前校验：每组独立 from_dict → resolve_video_request → validate_video。"""
    resolved = []
    for req in group_payloads(payload):
        spec, paths = registry.resolve_video_request(req)
        v = validate_video(req, spec)
        _check_lora_files(req, spec.id)
        resolved.append((req, spec, paths, v))
    return resolved


def _check_lora_files(req, family=""):
    """LoRA 件在盘执法（解析期，与装载期同一出口）：任一条目缺件 = `model_not_found`。

    出厂配对 LoRA（validate 自动挂的那一条）与用户点名 LoRA 同一条出口 —— 预览期
    （dry_run）就看得见缺件，取件链拿得到可执行的码与出处，不必烧到装载段才显式拒。
    """
    for entry in (getattr(req, "lora", None) or []):
        path = str(entry.get("path", "") if isinstance(entry, dict) else entry)
        if path and not Path(path).is_file():
            raise EngineError(
                "model_not_found",
                f"lora 角色下找不到 '{path}'",
                details={"role": "lora", "name": Path(path).name,
                         "catalog": registry._catalog_hints(family, "lora") if family else {}},
            )


class GroupedBatchRequest:
    """分组批的适配器：JobStore.submit 只吃 to_dict() / steps / family 三个同形位。
    steps = 全部分组的「镜数 × 步数」之和；family = "mixed」（分组作业没有单一家族）。"""

    def __init__(self, groups):
        self.groups = list(groups)

    def to_dict(self):
        return {"groups": [g.to_dict() for g in self.groups]}

    @property
    def steps(self):
        return sum(g.steps * len(g.prompts) for g in self.groups)

    @property
    def family(self):
        return "mixed"


def _batch_options(batch, timing):
    """批量执行体共用的装载 options：quant / lora / 计时注入（单批与分组批同口径）。"""
    return {"quant": batch.quant, "lora": batch.lora, timing_mod.TIMING_OPTION: timing}


class EngineAPI:
    def __init__(self, device="cuda", dtype=torch.bfloat16, out_root=DEFAULT_OUT_ROOT,
                 session=None, store=None, sim_vram_mib=None):
        # `sim_vram_mib`：模拟显存容量显式参数（验证旋钮，不进请求契约）——
        # 优先级 = 显式参数 > env NEO_VRAM_SIM_MIB > 未设；非法值构造期即显式失败。
        self.session = session or EngineSession(device, dtype, sim_vram_mib=sim_vram_mib)
        self.out_root = Path(out_root)
        self.store = store or JobStore(self._run_job)
        # 闲置让卡观察线程（serve 弹性；start_yield_watch 起、stop_yield_watch 收）。
        self._yield_stop = None
        self._yield_thread = None
        self._yield_knobs = None

    def health(self):
        # `out_root` 是客户端调用侧要读的字段：HTTP 侧的产物路径由服务端这台机器决定，
        # 拿不到产物根就不知道 metrics.png / artifacts 落在哪（CLI 客户端模式、外部监控都吃这条）。
        # `yield_watch` 回当前让卡口径（null = 没起观察：显式关或非 cuda）—— 参数生效没生效，
        # 从健康面就能读，不用靠日志或环境变量猜。
        return {"ok": True, "device": self.session.device, "cuda": torch.cuda.is_available(),
                "vram_free_mib": self.session.free_vram_mib(),
                "session": self.session.status(), "families": sorted(FAMILIES),
                "out_root": str(self.out_root),
                # 模型根与出处（env / param / default）：默认兜底要看得见，不靠猜环境变量。
                "model_root": str(registry.MODEL_ROOT),
                "model_root_source": registry.model_root_source(),
                "yield_watch": dict(self._yield_knobs) if self._yield_knobs else None}

    def manifest(self):
        return manifest()

    def models(self):
        return registry.list_models()

    def submit(self, payload):
        """入队并返回作业快照。参数/能力错误 = 显式失败（HTTP 侧 400），不进队列。"""
        req = GenerateRequest.from_dict(payload)
        spec, paths = registry.resolve_request(req)
        validate(req, spec)
        _check_lora_files(req, spec.id)
        return self.store.submit(req).snapshot()

    def submit_video(self, payload):
        """视频作业入队（M7）：同一串行队列，`kind="video"` 走多流出片管线。"""
        req = VideoRequest.from_dict(payload)
        spec, paths = registry.resolve_video_request(req)
        validate_video(req, spec)
        _check_lora_files(req, spec.id)
        return self.store.submit(req, kind="video").snapshot()

    def submit_batch_video(self, payload):
        """批量视频作业入队：一作业承载 N 发（prompts[] 1..8），同一串行队列，
        `kind="batch_video"` 走批量出片管线。

        校验与单发视频同一条（validate_video）：共享参数位校验一次（批量模式 prompt 为空，
        validate_video 不吃 prompt）。缺件 / 能力不足 = 入队前显式失败，不排队。
        """
        if is_groups_payload(payload):
            resolved = _resolve_group_requests(payload)
            grouped = GroupedBatchRequest([req for req, _, _, _ in resolved])
            return self.store.submit(grouped, kind="batch_video").snapshot()
        req = BatchVideoRequest.from_dict(payload)
        spec, paths = registry.resolve_video_request(req)
        validate_video(req, spec)
        _check_lora_files(req, spec.id)
        return self.store.submit(req, kind="batch_video").snapshot()

    def submit_batch_image(self, payload):
        """图像批作业入队：一作业承载 N 发（prompts[] 1..8），`kind="batch_image"`。
        共享参数进会话缓存键；逐发只有 prompts[] / seeds[] / refs 组。
        缺件 / 能力不足 = 入队前显式失败，不排队。"""
        req = BatchImageRequest.from_dict(payload)
        spec, paths = registry.resolve_request(req)
        validate(req, spec)
        _check_lora_files(req, spec.id)
        return self.store.submit(req, kind="batch_image").snapshot()

    def _resolve(self, payload, kind):
        """dry_run / plan 共用的解析链（`from_dict` → `resolve_*` → `validate*`）：
        两条面共用同一份执法，拒绝码与逐字消息一致。"""
        if kind == "batch_video":
            req = BatchVideoRequest.from_dict(payload)
            spec, paths = registry.resolve_video_request(req)
            v = validate_video(req, spec)
        elif kind == "video":
            req = VideoRequest.from_dict(payload)
            spec, paths = registry.resolve_video_request(req)
            v = validate_video(req, spec)
        elif kind == "batch_image":
            req = BatchImageRequest.from_dict(payload)
            spec, paths = registry.resolve_request(req)
            v = validate(req, spec)
        else:
            req = GenerateRequest.from_dict(payload)
            spec, paths = registry.resolve_request(req)
            v = validate(req, spec)
        _check_lora_files(req, spec.id)
        return req, spec, paths, v

    def _resolved_view(self, req, spec, paths, v, kind):
        """解析账视图（dry_run 与 plan 的 `resolved` 逐字同一份）。"""
        if kind in ("video", "batch_video"):
            detail = {"anchors": list(v["anchors"]), "keyframe_noise": v["keyframe_noise"],
                      "refs": v["refs"], "fps": v["fps"], "shift_audio": v["shift_audio"],
                      "decoded_frames": v["decoded_frames"], "lora": list(req.lora),
                      "tae": req.tae, "upscale": float(req.upscale), "audio": bool(req.audio)}
            if kind == "batch_video":
                detail["prompts"] = list(req.prompts)
                detail["seeds"] = list(req.seeds)
        elif kind == "batch_image":
            detail = {"lora": list(v["lora"]), "refs": list(req.refs), "attn": req.attn,
                      "residency": getattr(req, "residency", ""),
                      "dit_residency": getattr(req, "dit_residency", ""),
                      "prompts": list(req.prompts), "seeds": list(req.seeds)}
        else:
            detail = {"lora": list(v["lora"]), "refs": list(req.refs), "attn": req.attn,
                      "residency": req.residency, "dit_residency": req.dit_residency}
        return {"family": spec.id, "kind": kind, "media": spec.media,
                "models": {r: str(p) for r, p in paths.items()},
                "grid": list(v["grid"]), "tokens": v["tokens"],
                "params": {"width": req.width, "height": req.height, "steps": req.steps,
                           "cfg": req.cfg, "sampler": req.sampler, "seed": req.seed,
                           "scheduler": req.scheduler, "quant": req.quant, "shift": v["shift"]},
                "detail": detail, "request": req.to_dict()}

    def dry_run(self, payload, kind="image"):
        """入队前的全套解析 + 校验，**不入队、不占显存**：返回「这一发会怎么跑」的解析账。

        与 `submit`/`submit_video` 共用同一条解析链（`from_dict` → `resolve_*` → `validate*`），
        差别只在不进队列 —— 冒烟脚本与 CLI 的 `--dry-run` 靠它先判「家族/能力/码制/参数过不过」，
        判过再去烧显存。`models` 给解析后的绝对路径（角色键由家族声明给，核心不写角色名）。
        """
        if kind == "batch_video" and is_groups_payload(payload):
            resolved = _resolve_group_requests(payload)
            views = [self._resolved_view(req, spec, paths, v, "batch_video")
                     for req, spec, paths, v in resolved]
            grouped = GroupedBatchRequest([req for req, _, _, _ in resolved])
            return {"family": "mixed", "kind": "batch_video", "media": "video",
                    "groups": views, "request": grouped.to_dict()}
        req, spec, paths, v = self._resolve(payload, kind)
        return self._resolved_view(req, spec, paths, v, kind)

    def plan(self, payload, kind="image"):
        """容量决策预览（`neolab plan`）：dry_run 的解析账 + `session.plan_decisions` 的逐条决策。

        不入队、不装载：决策函数与装载期同源（流式档 / partial 预算 / 预算提醒 / 驻留档），
        读数经模拟旋钮钳制（显式参数 > env `NEO_VRAM_SIM_MIB` > 未设）。决策端读真实卡
        （`probe_vram`），不生成任何东西。
        """
        if kind == "batch_video" and is_groups_payload(payload):
            resolved = _resolve_group_requests(payload)
            views, decisions = [], []
            for req, spec, paths, v in resolved:
                views.append(self._resolved_view(req, spec, paths, v, "batch_video"))
                options = {"quant": req.quant, "width": req.width, "height": req.height,
                           "frames": req.frames, "residency": getattr(req, "residency", ""),
                           "dit_residency": getattr(req, "dit_residency", "")}
                decisions.append(self.session.plan_decisions(spec, paths, options))
            grouped = GroupedBatchRequest([req for req, _, _, _ in resolved])
            return {"resolved": {"family": "mixed", "kind": "batch_video", "media": "video",
                                 "groups": views, "request": grouped.to_dict()},
                    "decisions": decisions}
        req, spec, paths, v = self._resolve(payload, kind)
        options = {"quant": req.quant, "width": req.width, "height": req.height}
        if kind in ("video", "batch_video"):
            options["frames"] = req.frames
        # 驻留档的请求位覆盖（plan 预测 want 档要吃；家族声明兜底在会话侧）
        options["residency"] = getattr(req, "residency", "")
        options["dit_residency"] = getattr(req, "dit_residency", "")
        return {"resolved": self._resolved_view(req, spec, paths, v, kind),
                "decisions": self.session.plan_decisions(spec, paths, options)}

    def job(self, job_id):
        return self.store.get(job_id).snapshot()

    def continuation_record_for(self, name):
        """成片名 → 续接记录 id（None = 没记录 / 已逐出）。

        Web 恢复卡预解析「续接此段」凭这一发：不依赖引擎内存里的作业快照
        （引擎重启后快照没了、记录还在盘上），也不摆死按钮（没记录 = None）。
        """
        from neolab.core import continuation
        return {"record_id": continuation.record_lookup(self.out_root, name)}

    def jobs(self):
        return self.store.list_jobs()

    def cancel(self, job_id):
        return self.store.cancel(job_id)

    def unload(self):
        self.session.unload()
        return {"unloaded": True}

    # ---- 闲置让卡观察（serve 弹性；FreeVideo §4 同形，plan §4.7 落点） ----

    def start_yield_watch(self, *, enabled=True, idle_limit_s=None, other_growth_mib=None,
                          poll_s=None, clock=time.monotonic, sleep=time.sleep):
        """起闲置/压力让卡观察（daemon 线程；只对 cuda 设备起 —— 卡上没有可让的东西就不起）。

        三纪律（FreeVideo §4.6 / plan §4.7）：**无读数不持有**（读不到卡 = 立即让）；
        **baseline 在持有开始时刻取**（队列排空、会话有驻留的那一刻）；**让完必实测**
        （`session.yield_release` 内平台/封顶口径，永不虚构）。作业在飞（queued/running）
        = 不让卡不评估，下一发排空再取 baseline。判据 = `session.yield_trigger`（纯函数）。

        旋钮全走参数：`enabled`（关 = 不起观察）、`idle_limit_s`、`other_growth_mib`、`poll_s`；
        不给 = `DEFAULT_YIELD_*` 缺省。非法值显式失败 `yield_knob_invalid`。
        返回观察线程（None = 显式关或非 cuda 设备）。
        """
        if not self.session.cuda():
            return None
        idle_limit_s = yield_knob_float(idle_limit_s, "idle_limit_s", DEFAULT_YIELD_IDLE_S)
        other_growth_mib = yield_knob_float(other_growth_mib, "other_growth_mib",
                                             float(DEFAULT_YIELD_OTHER_MIB))
        poll_s = yield_knob_float(poll_s, "poll_s", DEFAULT_YIELD_POLL_S, minimum=0.01)
        if not enabled:
            return None
        self._yield_knobs = {"idle_limit_s": idle_limit_s, "other_growth_mib": other_growth_mib,
                             "poll_s": poll_s}
        stop = threading.Event()
        thread = threading.Thread(target=self._yield_loop,
                                  args=(stop, idle_limit_s, other_growth_mib, poll_s, clock, sleep),
                                  daemon=True, name="neolab-yield")
        thread.start()
        self._yield_stop, self._yield_thread = stop, thread
        return thread

    def stop_yield_watch(self, timeout: float = 2.0):
        """收观察线程（serve 关停口；没起过 = 空操作）。"""
        stop = self._yield_stop
        thread = self._yield_thread
        if stop is not None:
            stop.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout)
        self._yield_stop = None
        self._yield_thread = None

    def _yield_loop(self, stop, idle_limit_s, other_growth_mib, poll_s, clock, sleep):
        """观察主循环：排空 + 有驻留 = 持有开始（取 baseline）；每轮按判据评估；
        作业在飞 = 暂停评估。读不到不拦——按读到的让（无读数不持有）。"""
        holding = False
        baseline = None
        hold_since = 0.0
        while not stop.is_set():
            stop.wait(poll_s)
            if stop.is_set():
                break
            jobs = list(self.store.jobs.values())
            if any(j.status in ("queued", "running") for j in jobs):
                holding = False            # 作业在飞：不让卡不评估（下一发排空再取 baseline）
                continue
            if not self.session.info:
                holding = False            # 没驻留：没卡可让
                continue
            if not holding:
                readable = self.session.cuda()
                try:
                    baseline = int(self.session.free_vram_mib()) if readable else None
                except Exception:          # noqa: BLE001 - 读不到 = 无读数，走立即让
                    baseline = None
                hold_since = clock()
                holding = True
                if baseline is None:
                    self._yield_now("gpu_unreadable")   # 无读数不持有
                continue
            readable = self.session.cuda()
            current = None
            if readable:
                try:
                    current = int(self.session.free_vram_mib())
                except Exception:          # noqa: BLE001 - 读不到按不可读判
                    readable = False
            snap = None
            try:
                snap = self.session._host_ram_snapshot()
            except Exception:              # noqa: BLE001 - 读数尽力而为
                snap = None
            # 内存轴命名一律 ram（与让卡账的 vram_* / ram_* 同口径，不混 host 词）。
            ram_available = None
            ram_floor = HOST_FLOOR_MIN_MIB
            if snap is not None and snap.get("physical_free_mib") is not None:
                ram_available = int(snap["physical_free_mib"])
                total = int(snap.get("total_physical_mib") or 0)
                ram_floor = (max(HOST_FLOOR_MIN_MIB, int(HOST_FLOOR_PCT * total))
                             if total else HOST_FLOOR_MIN_MIB)
            reason = yield_trigger(readable=readable, idle_seconds=clock() - hold_since,
                                   idle_limit_s=idle_limit_s, baseline_free_mib=baseline,
                                   current_free_mib=current,
                                   other_growth_mib=int(other_growth_mib),
                                   ram_available_mib=ram_available,
                                   ram_floor_mib=ram_floor)
            if reason is not None:
                self._yield_now(reason)
                holding = False

    def _yield_now(self, reason: str):
        """执行一次让卡 + 落账。让失败也落账（不静默吞）：ledger 带 error + stderr 一行。"""
        try:
            self.session.yield_release(reason)
        except Exception as exc:          # noqa: BLE001 - 让卡失败也要留证据
            entry = {"at": time.time(), "reason": reason,
                     "error": f"{type(exc).__name__}: {str(exc)[:160]}"}
            ledger = getattr(self.session, "yield_ledger", None)
            if isinstance(ledger, list):
                ledger.append(entry)
                del ledger[:-YIELD_LEDGER_CAP]
            try:
                sys.stderr.write(f"[neolab] yield reason={reason} error={entry['error']}\n")
                sys.stderr.flush()
            except Exception:             # noqa: BLE001 - 账在 ledger，stderr 尽力而为
                pass

    def submit_preload(self, payload):
        """预装载入队（202 + 作业快照）：与生成作业**同一条串行队列**（显存不打架、可取消、
        监控页可见），`kind="preload"`。

        解析在入队前：缺件 = 显式 `model_required` / `model_not_found`（`details.catalog`
        给取件指引）—— 不进队列不装载。显存预算只是**预估提醒**（`budget_advisory`，
        非门槛）：不够显存表现为运行期 `vram_oom` 作业失败（带诊断 + 完整卸载）。
        预装载**永不取件**：取件与启动显式分离（与 `neolab download` 同一条纪律）。
        """
        pre, spec, _ = self._prepare_preload(payload)
        self.session.budget_advisory(spec, {"quant": pre.quant})
        return self.store.submit(pre, kind="preload").snapshot()

    def run_preload(self, payload):
        """阻塞预装载（冒烟脚本与测试用）：与 `submit_preload` 共用解析链与执行体。"""
        pre, spec, _ = self._prepare_preload(payload)
        self.session.budget_advisory(spec, {"quant": pre.quant})
        return self._run_sync(pre, spec, kind="preload")

    def _prepare_preload(self, payload):
        """预装载解析链（入队与执行共用）：契约 -> 家族定位 -> 出厂档落值 -> 角色解析。

        `quant` / `attn` 缺省落家族出厂档 / 首个合法注意力档（`default_quant_for` 的码制事实
        口径，与 `cli.family_default_quant` 同源），落值回写进 `pre` —— 作业请求里存的是
        解析后的档，执行体重解析时逐位一致。任何一步失败 = 显式 EngineError。
        """
        pre = PreloadRequest.from_dict(payload)
        spec = registry.family_of_request(pre)
        if not pre.quant:
            pre.quant = default_quant_for(spec)
        if not pre.attn and spec.attn_modes:
            pre.attn = default_attn_for(spec)   # 首个可用档（与生成请求缺省落值同一条）
        paths = registry.resolve_models(pre, spec)
        return pre, spec, paths

    def _preload_job(self, job):
        """预装载执行体：把家族权重装进常驻会话（全角色同驻；预算只是预估提醒，不够显存 = 运行期 `vram_oom`）。

        会话缓存键含 quant/attn —— 与生成请求**同档**才命中复用（复用实证 = 生成作业的
        装载次数不涨）。缺件显式失败（`details.catalog` 给指引），不取件不兜底。
        """
        pre, spec, paths = self._prepare_preload(job.request)
        roles = _preload_roles(spec, paths)
        progress = self._progress_cb(job)
        perf = self._perf_log(job)
        try:
            t0 = time.perf_counter()
            self.session.get_assets(spec, paths, options={"quant": pre.quant, "attn": pre.attn},
                                    roles=roles, progress=progress)
            loaded_seconds = round(time.perf_counter() - t0, 3)
            perf.done(loaded_seconds, family=spec.id, roles=len(roles))
        except Exception as exc:
            perf.fail(getattr(exc, "code", type(exc).__name__), str(exc))
            raise
        return {"artifacts": [],
                "metrics": {"family": spec.id, "roles": list(roles),
                            "quant": pre.quant, "attn": pre.attn,
                            "loaded_seconds": loaded_seconds,
                            "session": self.session.status()}}

    def run(self, payload):
        """阻塞执行（冒烟脚本与测试用）。返回 {job, metrics, artifacts}。"""
        req = GenerateRequest.from_dict(payload)
        spec, paths = registry.resolve_request(req)
        validate(req, spec)
        return self._run_sync(req, spec, kind="image")

    def run_video(self, payload):
        """阻塞执行视频作业（冒烟脚本与测试用）。返回 {job, metrics, artifacts}。"""
        req = VideoRequest.from_dict(payload)
        spec, paths = registry.resolve_video_request(req)
        validate_video(req, spec)
        return self._run_sync(req, spec, kind="video")

    def run_batch_video(self, payload):
        """阻塞执行批量视频作业（冒烟脚本与测试用）。返回 {job, metrics, artifacts}。"""
        if is_groups_payload(payload):
            resolved = _resolve_group_requests(payload)
            grouped = GroupedBatchRequest([req for req, _, _, _ in resolved])
            return self._run_sync(grouped, None, kind="batch_video", family="mixed")
        req = BatchVideoRequest.from_dict(payload)
        spec, paths = registry.resolve_video_request(req)
        validate_video(req, spec)
        return self._run_sync(req, spec, kind="batch_video")

    def run_batch_image(self, payload):
        """阻塞执行图像批作业（冒烟脚本与测试用）。返回 {job, metrics, artifacts}。"""
        req = BatchImageRequest.from_dict(payload)
        spec, paths = registry.resolve_request(req)
        validate(req, spec)
        return self._run_sync(req, spec, kind="batch_image")

    def _run_sync(self, req, spec, kind, family=None):
        job = Job(id=f"sync-{time.time_ns():x}", request=req.to_dict(), steps=req.steps,
                  family=family or spec.id, kind=kind, status="running", started=time.time())
        res = self._run_job(job)
        job.status, job.stage, job.finished = "succeeded", "done", time.time()
        job.metrics, job.artifacts = res["metrics"], res["artifacts"]
        return {"job": job.snapshot(), "metrics": res["metrics"], "artifacts": res["artifacts"]}

    def _log_timing(self, job, metrics):
        """计时账落一行：路径回写进 metrics 供监控页显示；写失败只留 warning，不砸作业。"""
        path = append_job_timing(self.out_root, job, metrics)
        if path is not None:
            metrics["timing_log"] = str(path)
        self._log_spill(job, metrics)
        return path

    def _log_spill(self, job, metrics):
        """溢页明账：这一发峰值显存超卡物理容量 = 走过 WDDM 溢页（宿主内存代存，
        装载/步时会慢得不明不白）。一行英文 ASCII 进 stderr —— 宿主诊断日志环收走，
        监控页日志面板与搜索直接可见；读不到卡 / 没峰值就不落（同读数失败纪律）。"""
        try:
            peak = int(metrics.get("peak_bytes") or 0)
            device = getattr(self.session, "device", None)
            if peak <= 0 or not torch.cuda.is_available():
                return
            total = int(torch.cuda.mem_get_info(device)[1])
            if peak <= total:
                return
            sys.stderr.write(f"[spill] job={getattr(job, 'id', '')} peak_mib={peak // 2**20} "
                             f"card_mib={total // 2**20} wddm_spill=true\n")
            sys.stderr.flush()
        except Exception:                      # noqa: BLE001 - 明账尽力而为，不砸作业
            pass

    def _publish_live(self, job, timing=None):
        """运行中的部分账（监控页即时读数）：作业快照在跑动期间带 stage_seconds / spans /
        驻留三本账 / 峰值 —— 分阶段与每步时间一步一给出，不等上一发跑完。
        只读拷贝、不碰政策；终态由 runner 的 metrics 整份覆盖（`jobs._loop` / `_run_sync`）。
        桩会话没有账（无 `info` / `stage_seconds`）就不拷，不编数。"""
        info = getattr(self.session, "info", None) or {}
        metrics = job.metrics
        stage_fn = getattr(self.session, "stage_seconds", None)
        metrics["stage_seconds"] = stage_fn() if callable(stage_fn) else {}
        if timing is not None:
            metrics["spans"] = [dict(item) for item in timing.spans]
        peak = info.get("peak_bytes")
        if peak:
            metrics["peak_bytes"] = int(peak)
        metrics["load_counts"] = dict(info.get("load_counts") or {})
        metrics["promote_counts"] = dict(info.get("promote_counts") or {})
        metrics["residency"] = dict(info.get("residency") or {})
        metrics["resident_bytes"] = dict(info.get("resident_bytes") or {})
        log = getattr(self.session, "residency_log", None)
        if log is not None:
            metrics["residency_log"] = list(log)

    def _progress_cb(self, job, timing=None):
        """执行体的进度回调（出图/出片/预装载共用一份）：阶段/步快照走 `JobStore.progress`；
        第四位 `seconds` = 本步墙钟，一步完成即追加进 `job.metrics`（逐步账 + 累计均值）；
        每次回调顺带把部分账拷进快照（监控页即时，不等终态）。"""
        def progress(stage, step, total, seconds=None):
            self.store.progress(job, stage, step, total)
            if seconds is not None:
                steps = job.metrics.setdefault("step_seconds", [])
                steps.append(round(float(seconds), 3))
                job.metrics["mean_step_seconds"] = round(sum(steps) / len(steps), 3)
            self._publish_live(job, timing)
        return progress

    def _perf_log(self, job):
        """作业级 stderr 计时账：t0 对齐入队时刻（`queue=` 秒与作业时间轴同轴）。

        `device` 用 getattr 兜底：测试桩 session（RecordingSession 之类）没有 device 属性，
        计时日志不该因为桩缺属性就砸作业（perflog 对读不到峰值的设备落 0.0）。
        会话侧的策略/资源行（流式档判定、驻留落地……）走同一本账：`session.perf` 注入
        当前作业的账 —— 串行队列一发一账，作业开始覆盖、作业间不残留。
        """
        created = getattr(job, "created", None)
        t0 = time.perf_counter() - (time.time() - float(created)) if created else None
        perf = PerfLog(job_id=getattr(job, "id", ""),
                       device=getattr(self.session, "device", None), t0=t0)
        self.session.perf = perf
        if created:
            req = getattr(job, "request", None)
            req = req if isinstance(req, dict) else {}
            perf.mark("job.start", queue=round(time.time() - float(created), 3),
                      kind=getattr(job, "kind", None) or None,
                      family=getattr(job, "family", None) or None,
                      quant=req.get("quant") or None, attn=req.get("attn") or None)
        return perf

    def _run_tracked(self, job, body):
        """遥测窗口（`NEO_VRAM_TELEMETRY=1`，默认关）：一发作业 = 一个窗口（执行 → settle）。

        报告进 metrics（`vram_telemetry`）+ 追加一行 `<out_root>/telemetry.jsonl` 账本；
        失败也收口落账（status=failed，取消单独记 cancelled —— 账本词表与 JobStore 的
        权威账对齐，标定数据恰恰在失败时最需要、也最要干净）。关着时 `body()`
        直穿，零行为变化（与 `spill_watch` 的 env 门禁同口径）。遥测只读数不碰政策。
        """
        sampler = vram_telemetry.telemetry_hook(device=getattr(self.session, "device", None))
        if sampler is None:
            return body()
        sampler.start()
        result = None
        status = "failed"
        try:
            result = body()
            status = "succeeded"
            return result
        except BaseException as exc:
            if getattr(exc, "code", None) == "job_cancelled":
                status = "cancelled"
            raise
        finally:
            report = sampler.close()
            self._augment_telemetry_residency(report)
            if isinstance(result, dict):
                result.setdefault("metrics", {})["vram_telemetry"] = report
            vram_telemetry.append_window(self.out_root, job, report, status=status)

    def _augment_telemetry_residency(self, report):
        """驻留计数器写进 L7 窗口（plan §9 Phase 2 item 3）：档命中（stream_decisions）+
        pin 记账（pinned_bytes/degraded_blocks/bound_limit），与 session.info 同源（Phase 1 落账）。
        与显存/宿主峰同窗 co-locate——Strata 共卡诊断不必再对两份文件。遥测只读数不碰政策；
        角色中立（扫 `*_pin_accounting` 键，不写死角色/家族名，R1）。增补失败不砸作业（同
        读数失败纪律：尽力而为）。
        """
        try:
            info = getattr(self.session, "info", None) or {}
            decisions = info.get("stream_decisions")
            if decisions:
                report["stream_decisions"] = decisions
            suffix = "_pin_accounting"
            pin = {k[:-len(suffix)]: v for k, v in info.items()
                   if k.endswith(suffix) and v}
            if pin:
                report["pin_accounting"] = pin
        except Exception:                      # noqa: BLE001 - 增补尽力而为，失败不阻断作业/账本
            pass

    def _run_job(self, job):
        """串行队列的执行体入口：遥测窗口包全程，分派见 `_dispatch_job`。"""
        return self._run_tracked(job, lambda: self._dispatch_job(job))

    def _dispatch_job(self, job):
        """按 `job.kind` 分派出图 / 出片 / 批量出片管线 / 预装载（家族中立）。"""
        if job.kind == "video":
            return self._run_video_job(job)
        if job.kind in ("batch_video", "batch_image"):
            return self._run_batch_job(job)
        if job.kind == "preload":
            return self._preload_job(job)
        perf = self._perf_log(job)
        timing = timing_mod.Timing(perf=perf)
        try:
            req = GenerateRequest.from_dict(job.request)
            spec, paths = registry.resolve_request(req)
            progress = self._progress_cb(job, timing)
            cancel = lambda: self.store.is_cancelled(job.id)
            out = generate(req, spec, self.session, paths, out_dir=self.out_root,
                           progress=progress, cancel=cancel, perf=perf,
                           options={"attn": req.attn, "quant": req.quant,
                                    timing_mod.TIMING_OPTION: timing})
            self._log_timing(job, out["metrics"])
            perf.done(time.time() - float(job.started or job.created),
                      family=spec.id, steps=req.steps)
            return {"artifacts": [out["metrics"]["png"]], "metrics": out["metrics"]}
        except Exception as exc:
            perf.fail(getattr(exc, "code", type(exc).__name__), str(exc))
            raise

    def _run_video_job(self, job):
        perf = self._perf_log(job)
        timing = timing_mod.Timing(perf=perf)
        try:
            req = VideoRequest.from_dict(job.request)
            spec, paths = registry.resolve_video_request(req)
            progress = self._progress_cb(job, timing)
            cancel = lambda: self.store.is_cancelled(job.id)
            out = generate_video(req, spec, self.session, paths, out_dir=self.out_root,
                                 progress=progress, cancel=cancel, perf=perf,
                                 options={"quant": req.quant, "lora": req.lora,
                                          "save_latents": True,
                                          timing_mod.TIMING_OPTION: timing})
            self._log_timing(job, out["metrics"])
            perf.done(time.time() - float(job.started or job.created),
                      family=spec.id, frames=req.frames, steps=req.steps)
            # 链全片（续接发写侧拼的 <stem>.chain.mp4）也是一等产物：独立结果卡，
            # 不在段卡上切换播放（用户定案：新生成一个结果更直观）
            artifacts = [out["metrics"]["mp4"]]
            chain_full = (out["metrics"].get("continuation_record") or {}).get("chain_full") or {}
            if chain_full.get("mp4"):
                artifacts.append(chain_full["mp4"])
            return {"artifacts": artifacts, "metrics": out["metrics"]}
        except Exception as exc:
            perf.fail(getattr(exc, "code", type(exc).__name__), str(exc))
            raise

    def _run_batch_job(self, job):
        """批量执行体（M2-M4）：图像批 / 出片批 / 分组批，整批走 BatchRunner.run()。

        条件批（TE 一次装载、逐条编码、缓存写满、落档一次）→ 采样批（DiT 装一次全程驻留、
        逐条采样、潜变量落宿主、LoRA/插件批级 apply/release 一次）→ 解码批（DiT 只散一次、
        VAE 装一次、逐条解码写盘、逐条判据独立一败不砸整批）→ settle 一次。

        会话缓存键全批一致（共享参数），发间不重读磁盘。采样段硬错（OOM/取消）掀整批；
        解码段逐条判据独立。取消整批生效（步间生效，与单发同口径）。
        """
        perf = self._perf_log(job)
        timing = timing_mod.Timing(perf=perf)
        progress = self._progress_cb(job, timing)
        cancel = lambda: self.store.is_cancelled(job.id)
        if isinstance(job.request, dict) and "groups" in job.request:
            return self._run_grouped_batch_job(job, progress=progress, cancel=cancel,
                                               timing=timing, perf=perf)
        try:
            if job.kind == "batch_image":
                batch = BatchImageRequest.from_dict(job.request)
                spec, paths = registry.resolve_request(batch)
                shots = [image_shot_request(batch, i) for i in range(len(batch.prompts))]
            else:
                batch = BatchVideoRequest.from_dict(job.request)
                spec, paths = registry.resolve_video_request(batch)
                shots = [_shot_request(batch, i) for i in range(len(batch.prompts))]
            runner = BatchRunner(batch, spec, self.session, paths, shots,
                                 out_root=self.out_root,
                                 options=_batch_options(batch, timing),
                                 progress=progress, perf=perf)
            out = runner.run(cancel=cancel)
            metrics = out["metrics"]
            self._log_timing(job, metrics)
            perf.done(time.time() - float(job.started or job.created),
                      family=spec.id,
                      frames=(shot_frames(batch) if job.kind == "batch_video" else 0),
                      steps=batch.steps)
            return {"artifacts": out["artifacts"], "metrics": metrics}
        except Exception as exc:
            perf.fail(getattr(exc, "code", type(exc).__name__), str(exc))
            raise

    def _run_grouped_batch_job(self, job, progress, cancel, timing, perf):
        """分组批执行体：job.request = {"groups": [完整批量视频请求...]}。
        每组独立解析 / 校验后走 BatchRunner，组间共享同一个串行会话；
        组内仍是“一次装载 + 一次 settle”的批量口径，组间按缓存键自然分开。
        任一组的采样硬错 / 取消 = 整作业失败；解码段逐条判据仍在组内独立。
        返回聚合指标：groups[] 里每组完整 metrics，顶层给计数 /产物 / 会话账。"""
        try:
            artifacts, reports = [], []
            total = succeeded = failed = 0
            peak = 0
            settle = 0.0
            for i, payload in enumerate(job.request["groups"]):
                batch = BatchVideoRequest.from_dict(payload)
                spec, paths = registry.resolve_video_request(batch)
                validate_video(batch, spec)
                shots = [_shot_request(batch, j) for j in range(len(batch.prompts))]
                runner = BatchRunner(batch, spec, self.session, paths, shots,
                                     out_root=self.out_root,
                                     options=_batch_options(batch, timing),
                                     progress=progress, perf=perf)
                out = runner.run(cancel=cancel)
                m = out["metrics"]
                artifacts.extend(out["artifacts"])
                total += int(m.get("count", len(batch.prompts)))
                succeeded += int(m.get("succeeded", 0))
                failed += int(m.get("failed", 0))
                peak = max(peak, int(m.get("peak_bytes", 0) or 0))
                settle += float(m.get("settle_seconds", 0) or 0)
                reports.append({"index": i, "family": spec.id, "metrics": m})
            info = self.session.info
            metrics = {"batch": True, "family": "mixed", "groups": reports,
                       "count": total, "succeeded": succeeded, "failed": failed,
                       "peak_bytes": peak, "settle_seconds": round(settle, 3),
                       "load_counts": dict(info.get("load_counts", {})),
                       "promote_counts": dict(info.get("promote_counts", {})),
                       "residency": dict(info.get("residency", {})),
                       "residency_log": list(getattr(self.session, "residency_log", []) or []),
                       "session": self.session.status()}
            self._log_timing(job, metrics)
            perf.done(time.time() - float(job.started or job.created),
                      family="mixed", steps=job.steps)
            return {"artifacts": artifacts, "metrics": metrics}
        except Exception as exc:
            perf.fail(getattr(exc, "code", type(exc).__name__), str(exc))
            raise


def image_shot_request(batch, index):
    """图像批量请求 -> 单发 GenerateRequest：prompt=prompts[index]、seed=seeds[index]（给了才换），
    refs 嵌套（list[list[str]]）取第 index 组、共享（list[str]）照旧，其余位逐字拷贝。"""
    base = batch.to_dict()
    base.pop("prompts", None)
    base.pop("seeds", None)
    base["prompt"] = batch.prompts[index]
    if batch.seeds:
        base["seed"] = int(batch.seeds[index])
    refs = batch.refs or []
    if refs and isinstance(refs[0], list):
        base["refs"] = list(refs[index])
    return GenerateRequest.from_dict(base)


def _shot_request(batch, index):
    """批量请求 -> 单发 VideoRequest：prompt=prompts[index]、seed=seeds[index]（给了才换），
    首尾帧取 first_frames[index] / last_frames[index]（给了才换，空串 = 该发无此锚点），
    参考面嵌套（list[list[str]]）取第 index 组、共享（list[str]）照旧，
    其余位逐字拷贝批量请求（共享参数；attn/lora 已在入队前解析归一）。"""
    base = batch.to_dict()
    base.pop("prompts", None)
    base.pop("seeds", None)
    base.pop("first_frames", None)
    base.pop("last_frames", None)
    base["prompt"] = batch.prompts[index]
    if batch.seeds:
        base["seed"] = int(batch.seeds[index])
    if batch.first_frames:
        base["first_frame"] = batch.first_frames[index]
    if batch.last_frames:
        base["last_frame"] = batch.last_frames[index]
    for fname in ("ref_images", "ref_videos", "ref_audios"):
        val = getattr(batch, fname) or []
        if val and isinstance(val[0], list):
            base[fname] = list(val[index])
    return VideoRequest.from_dict(base)


def shot_frames(batch):
    """批作业 perf 用的帧数账：批内共享 frames，取第一发的即可（全批同形）。"""
    return getattr(batch, "frames", 0)

