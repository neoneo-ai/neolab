"""批量出片阶段机（M2-M4）：一作业承载 N 发，共享一套会话与家族钩子，编排与单发不同。

批路径与单发路径（`video.py`）共用同一套会话与家族钩子，差别只在编排：
  · **条件批**（M2）：条件角色装一次（TE 升回/装载只付一次）→ 逐条调家族 `condition` 钩子
    → 家族条件缓存（磁盘 embeds / 会话条件缓存）逐条写满 → 条件塔按 `te_residency` 落档一次；
  · **采样批**（M3）：DiT 装一次、全程驻留（批内不散）→ 逐条 `prepare_streams + sample_streams`，
    潜变量落宿主（MB 级）→ LoRA / 插件批级 apply 一次、finally 批级 release 一次；
  · **解码批**（M4）：解码前 DiT 只散一次（`dit_residency`）→ VAE 装一次 → 逐条解码写盘；
    逐条出片判据独立（一败记 error 不砸整批）；
  · **settle 一次**（M4）：批末尾统一交还缓存池，批内不发不清池。

家族中立（R1）：批阶段机只调 spec 钩子（`condition` / `condition_role_filter` /
`prepare_streams` / `predict_streams` / `decode_video` / `apply_loras` / `release_loras` /
驻留与卸载政策位），不写家族名、不写角色词表——角色集与单发 `StageRunner` 同口径，
全部从家族声明来。
"""
import time
from pathlib import Path

import torch

from neolab.core import provenance
from neolab.core import timing as timing_mod
from neolab.core.outnames import artifact_path, artifact_stamp
from neolab.core.pipeline import (ENSURE_OPTION, lora_stats_empty, plugin_stats_empty,
                                  step_trace)
from neolab.core.sampler import sample_streams, time_shift_sigma
from neolab.core.schema import validate_video
from neolab.core.spill_watch import spill_hook
from neolab.core.video import video_stats, write_mp4
from neolab.families.base import EngineError


class BatchRunner:
    """批量出片阶段机：条件批 → 采样批（DiT 全程驻留）→ 解码批（settle 一次）。

    `shots` 是逐发的 `VideoRequest` 列表（共享参数一致、prompt 逐发不同）。
    `run()` 是整批入口；`condition_batch` / `sample_batch` / `decode_batch` 是三段，
    各自可单测。采样段硬错（OOM / 取消）掀整批；解码段逐条判据独立，一败记 error 不砸整批。
    """

    def __init__(self, batch, spec, session, paths, shots, out_root="reports/engine",
                 options=None, progress=None, perf=None):
        self.batch = batch
        self.spec = spec
        self.session = session
        self.paths = paths
        self.shots = list(shots)
        self.out_root = Path(out_root)
        # 装载 options 与单发出片同口径（core/video.py）：形状/码制/LoRA/plato 进 options
        # 供足迹感知钩子；cache_key 白名单不吃它们（session.cache_key）。
        self.options = dict(options or {})
        self.options.setdefault("quant", batch.quant)
        self.options.setdefault("attn", batch.attn)
        self.options.setdefault("lora", batch.lora)
        self.options.setdefault("width", batch.width)
        self.options.setdefault("height", batch.height)
        self.options.setdefault("frames", batch.frames)
        self.options.setdefault("plato_key", getattr(batch, "plato_key", ""))
        self.progress = progress
        self.perf = perf
        self.timing = timing_mod.Timing(perf=perf)
        self.options.setdefault(timing_mod.TIMING_OPTION, self.timing)
        self.assets = None
        self.te_residency = "off"
        self.te_freed = 0
        self.dit_residency = "off"
        self.dit_freed = 0
        self.lora_stats = lora_stats_empty()
        # 请求面插件（与 StageRunner 同口径）：角色词表全住家族声明
        self.plugins = tuple(getattr(self.spec, "plugins", ()) or ())
        self.plugin_paths = {p.role: str((self.paths or {}).get(p.role) or "")
                             for p in self.plugins if p.role}
        self.plugin_stats = {p.role: plugin_stats_empty(p) for p in self.plugins}

    @property
    def device(self):
        return self.session.device

    @property
    def dtype(self):
        return self.session.dtype

    # ---- 角色集（与 StageRunner 同口径，全从家族声明来，R1）----
    def condition_roles(self):
        video = self.spec.media == "video"
        declared = tuple(self.spec.video_condition_roles if video else self.spec.condition_roles)
        sampling = tuple(self.spec.video_sampling_roles if video else self.spec.sampling_roles)
        ref = tuple(self.spec.ref_condition_roles)
        return tuple(r for r in declared if r not in sampling and r not in ref)

    def sampling_roles(self):
        return tuple(self.spec.video_sampling_roles if self.spec.media == "video"
                      else self.spec.sampling_roles)

    def decode_roles(self):
        declared = tuple(self.spec.video_decode_roles if self.spec.media == "video"
                          else self.spec.decode_roles)
        flags = dict(self.spec.decode_role_flags)
        return tuple(r for r in declared
                     if r in self.paths and (r not in flags or bool(getattr(self.batch, flags[r],
                                                                            False))))

    def _condition_roles_for_load(self):
        """按家族 `condition_role_filter` 逐发探测取并集：任一发命中条件产物缓存就裁掉
        重角色（如磁盘 embeds 命中裁 te），有任一发未命中则保留。钩子缺席/探测失败 = 原样。"""
        roles = self.condition_roles()
        hook = getattr(self.spec, "condition_role_filter", None)
        if hook is None:
            return roles
        keep = set()
        for shot in self.shots:
            try:
                filtered = hook(shot, self.paths, self.options, roles, self.dtype)
            except Exception:                  # noqa: BLE001 - 探测失败不砸批，原样装载
                filtered = roles
            keep.update(filtered if filtered is not None else roles)
        return tuple(r for r in roles if r in keep)

    def _attach_timing(self):
        if isinstance(self.assets, dict):
            self.assets[timing_mod.TIMING_OPTION] = self.timing
            self.assets[ENSURE_OPTION] = self._ensure_role

    def _ensure_role(self, role):
        """角色在场保证（与 StageRunner 同口径）：被让卡逐出后按已解析路径重读。"""
        if not isinstance(self.assets, dict):
            return None
        if self.assets.get(role) is not None:
            return self.assets.get(role)
        if not (self.paths or {}).get(role):
            return None
        self.assets = self.session.get_assets(self.spec, self.paths, options=self.options,
                                              roles=(role,))
        value = self.assets.get(role) if isinstance(self.assets, dict) else None
        if value is not None and self.perf is not None:
            self.perf.strategy("role_ensure", role=role, reason="evicted_reload")
        return value

    # ---- 条件批（M2）：TE 一次装载、逐条编码、条件塔落档一次 ----
    def condition_batch(self):
        roles = self._condition_roles_for_load()
        with self.timing.span("load.condition_batch"):
            self.assets = self.session.get_assets(self.spec, self.paths, options=self.options,
                                                 roles=roles, progress=self.progress)
            self._attach_timing()
            self.session.snapshot("condition_batch_load")
        conds = []
        for shot in self.shots:
            if self.progress is not None:
                self.progress("condition", 0, shot.steps)
            with torch.no_grad(), self.timing.span("condition"):
                cond = self.spec.condition(self.assets, shot, self.device, self.dtype)
            conds.append(cond)
        self.session.snapshot("condition_batch")
        if self.spec.te_unload_after_condition:
            with self.timing.span("release.te"):
                mode, freed, pinned = self.session.keep_role(
                    self.spec.release_role_after_condition,
                    getattr(self.batch, "residency", "") or getattr(self.spec, "te_residency", "off"))
            self.te_freed, self.te_residency = freed, mode
        for role in getattr(self.spec, "offload_after_condition", ()):
            with self.timing.span(f"offload.{role}"):
                self.session.keep_role(role, "cpu")
        self.session.fragmentation_guard("post_condition")
        return conds

    # ---- 采样批（M3）：DiT 装一次、全程驻留、逐条采样、潜变量落宿主 ----
    def load_dit(self):
        if getattr(self.spec, "condition_before_dit", False):
            self.session.fragmentation_guard("pre_dit_load")
        roles = self.sampling_roles()
        with self.timing.span("load.dit"):
            self.assets = self.session.get_assets(self.spec, self.paths, options=self.options,
                                                 roles=roles)
            self._attach_timing()
            self.session.snapshot("dit_load")
        return self.assets

    def _apply_loras(self, req):
        state = None
        if req.lora and self.spec.apply_loras is not None:
            with self.timing.span("lora.apply"):
                state = self.spec.apply_loras(self.assets, req, self.device, self.dtype)
            self.session.snapshot("lora_apply")
            self.lora_stats = state["stats"] if state is not None else lora_stats_empty()
        return state

    def _release_loras(self, state):
        if state is not None and self.spec.release_loras is not None:
            with self.timing.span("lora.release"):
                self.spec.release_loras(self.assets, state, self.device, self.dtype)

    def sample_batch(self, conds, cancel=None):
        """DiT 装一次 → LoRA/插件批级 apply 一次 → 逐条采样（潜变量住宿主）→ finally 批级 release。

        硬错（OOM 由 run_guarded 落 vram_oom + 整卸、取消由 cancel）掀整批——共享 DiT 下
        单发硬错无法在批内隔离；解码段的逐条判据独立另见 decode_batch。
        """
        self.load_dit()
        representative = self.shots[0]
        lora_state = self._apply_loras(representative)
        plugin_states = {}
        for plugin in self.plugins:
            path = self.plugin_paths.get(plugin.role, "")
            if not path:
                continue
            with self.timing.span(f"{plugin.role}.apply"):
                plugin_states[plugin.role] = plugin.apply(self.assets, path,
                                                          self.device, self.dtype)
            self.session.snapshot(f"{plugin.role}_apply")
            self.plugin_stats[plugin.role] = dict(
                (plugin_states[plugin.role] or {}).get("stats") or plugin_stats_empty(plugin))
        results = []
        try:
            for i, (shot, cond) in enumerate(zip(self.shots, conds)):
                if cancel is not None and cancel():
                    raise EngineError("job_cancelled", "batch job cancelled")
                v = validate_video(shot, self.spec)
                if bool(getattr(shot, "two_pass", False)):
                    raise EngineError("capability_unsupported",
                                      f"{self.spec.id} 批量路径暂不支持 two_pass（拆单发提交）")
                prep = self.spec.prepare_streams(self.assets, shot, cond,
                                                self.device, self.dtype)
                self.session.snapshot("streams")
                sigmas_fn = ((self.spec.sampling.sigmas_by_scheduler or {}).get(shot.scheduler)
                             or self.spec.sampling.sigmas)
                sigmas_v = sigmas_fn(shot.steps, v["tokens"], v["shift"])
                sigmas_a = [time_shift_sigma(s, v["shift"], v["shift_audio"]) for s in sigmas_v]
                _cond, _shot = cond, shot
                res = self.session.run_guarded(
                    lambda: sample_streams(
                        lambda ii, sig, xs: self.spec.predict_streams(
                            self.assets, xs, ii, sig, _cond, _shot, self.device, self.dtype),
                        prep["streams"], [sigmas_v, sigmas_a], _shot.sampler,
                        progress=self.progress, check_determinism=_shot.check_determinism,
                        device=self.device, cancel=cancel, trace=step_trace(self.session),
                        step_cache_threshold=v["step_cache_threshold"],
                        step_hook=spill_hook(device=self.device)),
                    f"sample:{i}", family=self.spec.id)
                # 与单发同口径（core/video.py）：sigma 表与 meta 在采样后回填进 res
                res["sigmas_video"], res["sigmas_audio"], res["meta"] = sigmas_v, sigmas_a, prep["meta"]
                results.append({"x": res["x"], "meta": res["meta"], "v": v, "res": res,
                                "sigmas_video": res["sigmas_video"],
                                "sigmas_audio": res["sigmas_audio"]})
                self.session.snapshot(f"sample_{i}")
        finally:
            for plugin in reversed(self.plugins):
                ps = plugin_states.get(plugin.role)
                if ps is not None and plugin.release is not None:
                    with self.timing.span(f"{plugin.role}.release"):
                        plugin.release(self.assets, ps, self.device, self.dtype)
            self._release_loras(lora_state)
        peaks = [int(r["res"].get("peak_bytes", 0) or 0) for r in results]
        self.session.info["peak_bytes"] = max(self.session.info.get("peak_bytes", 0),
                                              max(peaks, default=0))
        return results

    # ---- 解码批（M4）：DiT 只散一次、VAE 装一次、逐条解码写盘 ----
    def demote_dit(self):
        role = getattr(self.spec, "release_role_before_decode", "")
        if self.spec.unload_dit_before_decode and role:
            want = (getattr(self.batch, "dit_residency", "")
                    or getattr(self.spec, "dit_residency", "off"))
            with self.timing.span("release.dit"):
                mode, freed, pinned = self.session.keep_role(role, want)
            self.dit_freed, self.dit_residency = freed, mode

    def load_decode_roles(self):
        roles = self.decode_roles()
        with self.timing.span("load.decode"):
            self.assets = self.session.get_assets(self.spec, self.paths, options=self.options,
                                                 roles=roles)
            self._attach_timing()
            self.session.snapshot("decode_load")

    def decode_batch(self, results, cancel=None):
        """解码前 DiT 只散一次 → VAE 装一次 → 逐条解码写盘。逐条出片判据独立：
        一败记 error 不砸整批（解码逐条无状态，VAE 共享不受影响）。"""
        self.demote_dit()
        with self.timing.span("trim.pool"):
            self.session.trim_pool("decode")
        self.load_decode_roles()
        for role in self.decode_roles():
            self.session.keep_role(role, "vram")
        self.out_root.mkdir(parents=True, exist_ok=True)
        artifacts = []
        for i, (shot, r) in enumerate(zip(self.shots, results)):
            if cancel is not None and cancel():
                raise EngineError("job_cancelled", "batch job cancelled")
            try:
                dec = self.spec.decode_video(self.assets, r["x"], shot,
                                            self.device, self.dtype, meta=r["meta"])
                st = video_stats(dec["frames"], dec["waveform"])
                if st["nan"] or st["inf"]:
                    raise EngineError("video_nonfinite", f"批出片第 {i} 帧含 nan/inf")
                if st["flat"]:
                    raise EngineError("video_flat", f"批出片第 {i} 帧平坦")
                if st["static"]:
                    raise EngineError("video_static", f"批出片第 {i} 帧静止（逐帧全等）")
                if shot.audio and st["audio_silent"]:
                    raise EngineError("audio_silent", f"批出片第 {i} 音轨全零")
                frames, waveform = dec["frames"], (dec["waveform"] if shot.audio
                                                   else torch.zeros_like(dec["waveform"]))
                fps, sample_rate = int(dec["fps"]), int(dec["sample_rate"])
                mp4 = artifact_path(self.out_root, shot.out_name,
                                    f"{shot.out_prefix}_{self.spec.id}_{shot.width}x{shot.height}"
                                    f"x{shot.frames}_{shot.seed}_{artifact_stamp()}.mp4")
                write_mp4(mp4, frames, waveform, fps, sample_rate,
                          provenance_json=provenance.request_json(shot))
                r["mp4"] = str(mp4)
                r["video"] = st
                artifacts.append(str(mp4))
            except EngineError as exc:
                r["error"] = {"code": exc.code, "message": exc.message}
            self.session.snapshot(f"decode_{i}")
        return artifacts

    # ---- 整批入口 ----
    def run(self, cancel=None):
        """整批：条件批 → 采样批 → 解码批 → settle 一次。返回 {artifacts, results, metrics}。"""
        self.session.start_job()
        self.session.info["stages"] = []
        self.session.info["peak_bytes"] = 0
        try:
            conds = self.condition_batch()
            results = self.sample_batch(conds, cancel)
            artifacts = self.decode_batch(results, cancel)
            return {"artifacts": artifacts, "results": results,
                    "metrics": self._collect_metrics(results, artifacts)}
        finally:
            t0 = time.perf_counter()
            self.session.settle()
            self.session.info["settle_seconds"] = round(time.perf_counter() - t0, 3)

    def _collect_metrics(self, results, artifacts):
        shots = []
        for i, (shot, r) in enumerate(zip(self.shots, results)):
            shots.append({"index": i, "prompt": shot.prompt, "seed": shot.seed,
                          "mp4": r.get("mp4"), "video": r.get("video", {}),
                          "error": r.get("error"), "steps": shot.steps, "frames": shot.frames})
        succeeded = sum(1 for r in results if r.get("mp4"))
        return {"batch": True, "count": len(self.shots), "succeeded": succeeded,
                "failed": len(results) - succeeded, "shots": shots,
                "te_residency": self.te_residency, "te_freed_bytes": self.te_freed,
                "dit_residency": self.dit_residency, "dit_freed_bytes": self.dit_freed,
                "lora": self.lora_stats, **self.plugin_stats,
                "peak_bytes": self.session.info.get("peak_bytes", 0),
                "stage_seconds": self.session.stage_seconds(),
                "spans": [dict(item) for item in self.timing.spans],
                "load_counts": dict(self.session.info.get("load_counts", {})),
                "promote_counts": dict(self.session.info.get("promote_counts", {})),
                "residency": dict(self.session.info.get("residency", {})),
                # 驻留流水账（会话级累积、跨发跨 unload）：装载/升回/落档/卸除/流式/让卡时间线
                "residency_log": list(getattr(self.session, "residency_log", []) or []),
                "settle_seconds": self.session.info.get("settle_seconds", 0),
                "session": self.session.status()}