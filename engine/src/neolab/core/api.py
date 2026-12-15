"""进程内引擎门面（M6-P1 / M7）：测试与脚本直调，GPU 服务（server.py）复用同一个 api 对象。

`api.py` 是纯 Python 门面，`server.py` 是 aiohttp GPU 服务（计划里的双入口口径）。
校验在入队前做：家族认不出、能力位不足、模型找不到，一律显式 `EngineError`，不排队。
作业类型（`Job.kind`）= image / video / preload：同一串行队列、同一 GPU session。
"""
import os
import time
from pathlib import Path

import torch

import neolab.families  # noqa: F401  import 即注册家族插件
from neolab.core import registry
from neolab.core import vram_telemetry
from neolab.families.base import FAMILIES, EngineError, default_attn_for, default_quant_for
from neolab.core.image import generate
from neolab.core.jobs import Job, JobStore
from neolab.core.manifest import manifest
from neolab.core.perflog import PerfLog
from neolab.core.schema import (GenerateRequest, PreloadRequest, VideoRequest, validate,
                                  validate_video)
from neolab.core.session import EngineSession
from neolab.core.timing_log import append_job_timing
from neolab.core.video import generate_video


# 产物根可配（与 registry 的 MODEL_ROOT 同一口径：import 期读 env，不设环境变量时逐位保持现状）。
# Neo-Studio 桌面端进程内直连时是显式传 `out_root=<数据根>/output`，这一发是给独立服务与脚本用的。
DEFAULT_OUT_ROOT = os.environ.get("NEO_OUT_ROOT") or "reports/engine"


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


class EngineAPI:
    def __init__(self, device="cuda", dtype=torch.bfloat16, out_root=DEFAULT_OUT_ROOT,
                 session=None, store=None, sim_vram_mib=None):
        # `sim_vram_mib`：模拟显存容量显式参数（验证旋钮，不进请求契约）——
        # 优先级 = 显式参数 > env NEO_VRAM_SIM_MIB > 未设；非法值构造期即显式失败。
        self.session = session or EngineSession(device, dtype, sim_vram_mib=sim_vram_mib)
        self.out_root = Path(out_root)
        self.store = store or JobStore(self._run_job)

    def health(self):
        # `out_root` 是客户端调用侧要读的字段：HTTP 侧的产物路径由服务端这台机器决定，
        # 拿不到产物根就不知道 metrics.png / artifacts 落在哪（CLI 客户端模式、外部监控都吃这条）。
        return {"ok": True, "device": self.session.device, "cuda": torch.cuda.is_available(),
                "vram_free_mib": self.session.free_vram_mib(),
                "session": self.session.status(), "families": sorted(FAMILIES),
                "out_root": str(self.out_root)}

    def manifest(self):
        return manifest()

    def models(self):
        return registry.list_models()

    def submit(self, payload):
        """入队并返回作业快照。参数/能力错误 = 显式失败（HTTP 侧 400），不进队列。"""
        req = GenerateRequest.from_dict(payload)
        spec, paths = registry.resolve_request(req)
        validate(req, spec)
        return self.store.submit(req).snapshot()

    def submit_video(self, payload):
        """视频作业入队（M7）：同一串行队列，`kind="video"` 走多流出片管线。"""
        req = VideoRequest.from_dict(payload)
        spec, paths = registry.resolve_video_request(req)
        validate_video(req, spec)
        return self.store.submit(req, kind="video").snapshot()

    def _resolve(self, payload, kind):
        """dry_run / plan 共用的解析链（`from_dict` → `resolve_*` → `validate*`）：
        两条面共用同一份执法，拒绝码与逐字消息一致。"""
        if kind == "video":
            req = VideoRequest.from_dict(payload)
            spec, paths = registry.resolve_video_request(req)
            return req, spec, paths, validate_video(req, spec)
        req = GenerateRequest.from_dict(payload)
        spec, paths = registry.resolve_request(req)
        return req, spec, paths, validate(req, spec)

    def _resolved_view(self, req, spec, paths, v, kind):
        """解析账视图（dry_run 与 plan 的 `resolved` 逐字同一份）。"""
        if kind == "video":
            detail = {"anchors": list(v["anchors"]), "keyframe_noise": v["keyframe_noise"],
                      "refs": v["refs"], "fps": v["fps"], "shift_audio": v["shift_audio"],
                      "decoded_frames": v["decoded_frames"], "lora": list(req.lora),
                      "tae": req.tae, "upscale": float(req.upscale), "audio": bool(req.audio)}
        else:
            detail = {"lora": v["lora"], "refs": list(req.refs), "attn": req.attn,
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
        req, spec, paths, v = self._resolve(payload, kind)
        return self._resolved_view(req, spec, paths, v, kind)

    def plan(self, payload, kind="image"):
        """容量决策预览（`neolab plan`）：dry_run 的解析账 + `session.plan_decisions` 的逐条决策。

        不入队、不装载：决策函数与装载期同源（流式档 / partial 预算 / 预算提醒 / 驻留档），
        读数经模拟旋钮钳制（显式参数 > env `NEO_VRAM_SIM_MIB` > 未设）。决策端读真实卡
        （`probe_vram`），不生成任何东西。
        """
        req, spec, paths, v = self._resolve(payload, kind)
        options = {"quant": req.quant, "width": req.width, "height": req.height}
        if kind == "video":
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
        progress = lambda stage, step, total: self.store.progress(job, stage, step, total)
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

    def _run_sync(self, req, spec, kind):
        job = Job(id=f"sync-{time.time_ns():x}", request=req.to_dict(), steps=req.steps,
                  family=spec.id, kind=kind, status="running", started=time.time())
        res = self._run_job(job)
        job.status, job.stage, job.finished = "succeeded", "done", time.time()
        job.metrics, job.artifacts = res["metrics"], res["artifacts"]
        return {"job": job.snapshot(), "metrics": res["metrics"], "artifacts": res["artifacts"]}

    def _log_timing(self, job, metrics):
        """计时账落一行：路径回写进 metrics 供监控页显示；写失败只留 warning，不砸作业。"""
        path = append_job_timing(self.out_root, job, metrics)
        if path is not None:
            metrics["timing_log"] = str(path)
        return path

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
        """按 `job.kind` 分派出图 / 出片管线 / 预装载（家族中立）。"""
        if job.kind == "video":
            return self._run_video_job(job)
        if job.kind == "preload":
            return self._preload_job(job)
        perf = self._perf_log(job)
        try:
            req = GenerateRequest.from_dict(job.request)
            spec, paths = registry.resolve_request(req)
            progress = lambda stage, step, total: self.store.progress(job, stage, step, total)
            cancel = lambda: self.store.is_cancelled(job.id)
            out = generate(req, spec, self.session, paths, out_dir=self.out_root,
                           progress=progress, cancel=cancel, perf=perf,
                           options={"attn": req.attn, "quant": req.quant})
            self._log_timing(job, out["metrics"])
            perf.done(time.time() - float(job.started or job.created),
                      family=spec.id, steps=req.steps)
            return {"artifacts": [out["metrics"]["png"]], "metrics": out["metrics"]}
        except Exception as exc:
            perf.fail(getattr(exc, "code", type(exc).__name__), str(exc))
            raise

    def _run_video_job(self, job):
        perf = self._perf_log(job)
        try:
            req = VideoRequest.from_dict(job.request)
            spec, paths = registry.resolve_video_request(req)
            progress = lambda stage, step, total: self.store.progress(job, stage, step, total)
            cancel = lambda: self.store.is_cancelled(job.id)
            out = generate_video(req, spec, self.session, paths, out_dir=self.out_root,
                                 progress=progress, cancel=cancel, perf=perf,
                                 options={"quant": req.quant, "lora": req.lora,
                                          "save_latents": True})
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

