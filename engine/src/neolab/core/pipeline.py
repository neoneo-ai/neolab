"""出片阶段骨架（P3）：出图与出片共用同一套阶段机。

两条管线在 M6/M7 是各自手写的，阶段序列与快照名逐条相同（`dit_load / condition_load /
condition / lora_apply / stepN / sampling / decode_load / decode`），LoRA 生命周期、TE 卸载、
DiT 卸载政策也各自实现了一遍——两份实现漂移只是时间问题。P3 把骨架收进这里：
**核心只有一份阶段机**，媒体侧只留"算子 + 判据 + 产物"。

阶段顺序的口径（24G 卡的显存账）：
  1. 全空卡先装 DiT：骨架整块实体化的家族，装载瞬态 = 整副 bf16 参数体积（≈ 2x 常驻），
     空卡才吸收得住；骨架走 meta 逐张量落地的家族，瞬态 = 单张量（`quant/mount.py`），不需要空卡
     → `condition_before_dit=True` 时反向：条件先装 TE→编码→卸 TE→再装 DiT，避免 DiT+TE
     同驻顶高 allocated 峰值（TE 先行家族实测 22873→13146 MiB，−42.5%，证据见 reports/engine-core/comfyui-loading-comparison.md）。
     量化请求档与此无关——int8 档全程不反量化（量化码直挂 GEMM），只有 bf16 档反量化，
     且反量化逐张量流式、瞬态只多一张量；
  2. 条件阶段只装 TE/VAE，编完即卸 TE（`te_unload_after_condition`）；
  3. 采样期只留 DiT，LoRA 只在这段生效（apply → 采样 → `finally` release）；
  4. 解码前散 DiT（`unload_dit_before_decode`），再装解码角色。
`reserved` 高于 `allocated` 是 CUDA 段取整（Windows 无 expandable_segments，实测 2~3.7x），
不是数据量（reports/engine-core/families-api.md §3/§4）。
"""
import time

import torch

from neolab.core import timing
from neolab.families.base import EngineError

# 核心往 assets 挂的「角色在场保证」回调键（与 timing.TIMING_OPTION 同构）：家族钩子在
# `assets.get(role)` 为空时经它重读被让卡全放逐出的角色（核心不写角色名，家族递自己的角色名）。
ENSURE_OPTION = "_ensure_role"


def step_trace(session):
    """采样循环的显存轨迹回调：每 5 步记一条（全记会淹掉快照表，24G 卡要逐段可见）。

    带 `t`（相对会话起点的秒）：`session.stage_seconds()` 差分逐段墙钟时，采样期也要有刻度。
    """
    def trace(i, allocated, reserved):
        if i % 5 == 0:
            # setdefault 兜底：缓存重铺 / 取消清场都会换掉 info 字典，trace 跨拍取键不裸取
            session.info.setdefault("stages", []).append({"stage": f"step{i}", "allocated": int(allocated),
                                                          "reserved": int(reserved), "free": 0,
                                                          "t": round(time.perf_counter() - session.t0, 3)})
    return trace



class StageRunner:
    """一次出片的阶段机：装载 → 条件 → 采样（LoRA 生命周期）→ 解码，逐阶段显存快照。

    媒体侧只传算子闭包与角色集；阶段顺序、快照名、LoRA 的 apply/release 配对、TE 与 DiT
    的卸载政策由这里保证——出图与出片共用同一份实现，判据与产物写盘留在各自核心里。
    """

    def __init__(self, req, spec, session, paths, options=None, progress=None, loras=None,
                 perf=None):
        self.req, self.spec, self.session, self.paths = req, spec, session, paths
        self.options = dict(options or {})
        # 计时账：一发一本。阶段 span 由阶段机在边界上打；家族要自己打点就走
        # `timing.span(options, "<名字>")`（没有 collector 时那一发是空操作）。
        # `perf` 给了 = 每段同步落一行 stderr（实时定位）；不给 = 只记账本（零 stderr）。
        # 调用侧（api）可经 options 预置 collector（运行中把部分账拷进作业快照用）；
        # 没预置 = 本发自己建一本（既往行为）。
        injected = timing.collector(self.options)
        self.timing = injected if isinstance(injected, timing.Timing) else timing.Timing(perf=perf)
        self.perf = perf          # 策略行（条件缓存命中这类）直接走它；None = 不落
        self.options.setdefault(timing.TIMING_OPTION, self.timing)
        self.progress = progress
        # LoRA 条目：出图侧传 validate 归一化后的列表，出片侧走 req.lora（同一份注入口径）
        self.loras = list(loras if loras is not None else (req.lora or []))
        self.assets = None
        self.cond_sec = 0.0
        self.cond_cache_hit = False   # 本发条件是否走会话缓存命中（metrics 落账）
        self.te_freed = 0
        self.te_residency = "off"      # 条件塔落档（会话按余量降级后的事实，写进 metrics）
        self.te_pinned = False
        self.dit_freed = 0             # 解码前那个角色（DiT）的落档账（M21 批次 3）
        self.dit_residency = "off"
        self.dit_pinned = False
        self.lora_stats = lora_stats_empty()
        # 请求面插件表（家族声明，见 families.base.PluginSpec）：阶段机按声明迭代——
        # 角色解析路径、声明序 apply → 采样 → finally 逆序 release；装载前的配对校验
        # 由家族 `validate_request` 经 `validate_plugins` 调 check 钩子（阶段机不管）。
        # 角色词表/钩子/账形全住声明表（R1：核心零插件词表）。
        self.plugins = tuple(getattr(self.spec, "plugins", ()) or ())
        self.plugin_paths = {p.role: str((self.paths or {}).get(p.role) or "")
                             for p in self.plugins if p.role}
        self.plugin_stats = {p.role: plugin_stats_empty(p) for p in self.plugins}

        self.session.info["stages"] = []
        self.session.info["peak_bytes"] = 0

    @property
    def device(self):
        return self.session.device

    @property
    def dtype(self):
        return self.session.dtype

    @property
    def peak_bytes(self):
        """全程显存峰值（装载/采样逐段取最大，出图/出片 metrics 的同一本账）。"""
        return int(self.session.info.get("peak_bytes", 0))

    def sampling_roles(self):
        """采样常驻角色集（家族声明）：出片侧走 video_sampling_roles。"""
        return tuple(self.spec.video_sampling_roles if self.spec.media == "video"
                     else self.spec.sampling_roles)

    def condition_roles(self):
        """条件阶段的角色集（显存账，全部由家族声明）：
          1 采样期常驻的角色不在条件阶段重复装；
          2 参考图专用角色（`ref_condition_roles`）只在请求带 refs 时装 —— 无参考不装 VAE。
        """
        video = self.spec.media == "video"
        declared = tuple(self.spec.video_condition_roles if video else self.spec.condition_roles)
        sampling = tuple(self.spec.video_sampling_roles if video else self.spec.sampling_roles)
        ref = tuple(self.spec.ref_condition_roles)
        base = tuple(r for r in declared if r not in sampling and r not in ref)
        return base + ref if getattr(self.req, "refs", None) else base

    def _condition_roles_for_load(self, roles):
        """装载条件角色前按家族钩子裁剪（可选，纯装载优化；会话 cond 缓存命中时不走这里）。"""
        hook = getattr(self.spec, "condition_role_filter", None)
        if hook is None:
            return tuple(roles)
        filtered = hook(self.req, self.paths, self.options, tuple(roles), self.dtype)
        return tuple(filtered) if filtered is not None else tuple(roles)

    def decode_roles(self):
        """解码阶段的角色集：家族声明的角色 ∩ 已解析的路径，再按请求开关裁剪
        （`decode_role_flags`：TAE 预览 / latent 升档是请求级开关，核心只查声明的开关字段）。"""
        declared = (tuple(self.spec.video_decode_roles if self.spec.media == "video"
                          else self.spec.decode_roles))
        flags = dict(self.spec.decode_role_flags)
        return tuple(r for r in declared
                     if r in self.paths and (r not in flags or bool(getattr(self.req, flags[r],
                                                                            False))))

    def _attach_timing(self):
        """把本发计时账与角色在场保证缝挂进 assets：家族钩子（condition / prepare_streams /
        decode_video）不收 options，家族经 `timing.span(assets, "<名>")` 打内部段（无 collector =
        空操作）、经 `assets[ENSURE_OPTION](role)` 重读被逐出的角色。会话复用命中缓存时 assets
        可能是上一发的 —— 每次家族钩子调用前都重挂本发的账。"""
        if isinstance(self.assets, dict):
            self.assets[timing.TIMING_OPTION] = self.timing
            self.assets[ENSURE_OPTION] = self._ensure_role

    def _ensure_role(self, role):
        """角色在场保证：被让卡全放（host_ram 闸 `yield_release` 整卸）逐出后，按已解析路径重读
        并按驻留政策落回。家族钩子（锚点 / 参考行）在 `assets.get(role)` 为空时调它 —— 否则
        整卸把 CPU 常驻的 VAE 一并丢掉，锚点编码拿不到 video_vae 显式 `model_required`（实测
        8d515afe：显式带 models.video_vae 也救不回，逐出发生在装载期、与请求是否明说无关）。
        重读走会话 get_assets（同 cache_key = 会话复用命中）；落策略行明账，不静默。"""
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

    def load(self, roles, stage):
        """按角色分阶段装载 + 显存快照（角色集由家族声明，核心不写家族角色名）。

        计时：`load.<stage>` 这一段是整组角色的装载墙钟（单角色秒数不在这一层拆 ——
        阶段级足够做「装载/条件/采样/解码/释放」的横向比）。
        """
        with self.timing.span(f"load.{stage}"):
            self.assets = self.session.get_assets(self.spec, self.paths, options=self.options,
                                                  roles=roles, progress=self.progress)
            self._attach_timing()
            self.session.snapshot(stage)
        return self.assets

    def load_dit(self):
        """装载采样常驻角色（DiT）。阶段名由阶段机持有：媒体侧不自报共享阶段名。

        TE 先行家族（`condition_before_dit`）在装载前先过碎片守卫：TE 刚卸，池里留的是
        按 TE 权重形状切的大段，DiT 要的是一批形状完全不同的段 —— 缓存块超阈值时先交还 OS
        再全新 malloc（不守卫的实测：reserved 峰 16692 vs allocated 13146 MiB，16G 卡必 OOM）。
        DiT 先行家族不在这里触发（DiT 在条件之前已装）；它们的池边界在 `condition()` 末尾——
        `post_condition` 守卫（实测：不 trim 则采样期 reserved 顶过物理显存走 WDDM 溢页，
        reports/engine-core/comfyui-loading-comparison.md §7.4）。
        解码边界的池政策另走 `trim_pool`（实测口径不同，不混用）。
        """
        if getattr(self.spec, "condition_before_dit", False):
            self.session.fragmentation_guard("pre_dit_load")
        return self.load(self.sampling_roles(), "dit_load")

    def condition(self, roles):
        """条件阶段：缓存键查询 →（命中）还原 /（未命中）装条件角色 → 家族 `condition`
        → 快照 → 按政策安置条件塔。返回 cond。

        安置口径（`FamilySpec.te_residency`）："off" = 当场卸（出厂政策）；"vram"/"cpu" = 常驻换时间，
        会话按余量自动降级。落档进 `te_residency` / `te_freed`，家族侧不自己卸塔。

        条件缓存（家族钩子 `condition_cache_key` 声明键，会话级 LRU 保管）：命中即跳过条件
        角色的升回/编码/安置整段（z_image int8 实测 ~0.77 s/发），未命中走原路并写入缓存。
        缓存条目住宿主内存（不占卡上显存），命中时升回卡上（MB 级，~ms）。守卫调用点两条路
        都保留（阈值自闸是会话的事，调用点是执法契约）。
        """
        cache_key = self._cond_cache_key()
        if cache_key is not None:
            cached = self.session.cond_cache_get(cache_key)
            if cached is not None:
                return self._condition_from_cache(cached)
        roles = self._condition_roles_for_load(roles)
        self.load(roles, "condition_load")
        if self.progress is not None:
            self.progress("condition", 0, self.req.steps)
        t0 = time.perf_counter()
        # 条件阶段统一 no_grad（2026-12-09 内存专项）：家族 condition 里的 VAE encode 若裸跑
        # 会建 autograd 图，.mode() 落出的潜变量把整图中间产物（像素级特征图）拖到采样期驻留
        # （普查实测 +20 GiB、24G 卡必溢页）。条件构造按定义不需要梯度，核心兜底全家族统一。
        with torch.no_grad(), self.timing.span("condition"):
            cond = self.spec.condition(self.assets, self.req, self.device, self.dtype)
        self.cond_sec = time.perf_counter() - t0
        self.session.snapshot("condition")
        if self.spec.te_unload_after_condition:
            with self.timing.span("release.te"):
                mode, freed, pinned = self.session.keep_role(
                    self.spec.release_role_after_condition,
                    getattr(self.req, "residency", "") or getattr(self.spec, "te_residency", "off"))

            self.te_freed, self.te_residency, self.te_pinned = freed, mode, bool(pinned)
        for role in getattr(self.spec, "offload_after_condition", ()):
            with self.timing.span(f"offload.{role}"):
                self.session.keep_role(role, "cpu")
        # 条件边界的碎片守卫（512² 步时回归修复，reports/engine-core/comfyui-loading-comparison.md §7.4
        # 实测）：M21 的 `release_role` 不再 `empty_cache` 后，池留住 TE 大段 + 装载瞬态，
        # 采样期 reserved 会顶过物理显存（实测 31.5GB > 24.4GB）→ WDDM 溢页系统内存 →
        # 逐 GEMM 走 PCIe（步时 0.08→4.6 s/step）。TE 安置后、采样前把段交还 OS，工作集
        # 回到物理显存（实测采样 reserved 31534→7172 MiB、逐 leg 150.9→27.6s / 103.6→16.9s，
        # PNG 与基线逐位同——清池不动张量值）。25% 阈值门控自闸：子显存家族碎片不到阈值
        # 不触发，连发提速面（cpu/vram 驻留档）不受影响。
        self.session.fragmentation_guard("post_condition")
        if cache_key is not None:
            self.session.cond_cache_put(cache_key, self._cond_to_host(cond))
        return cond

    def _cond_cache_key(self):
        """条件缓存键（家族钩子声明）：无钩子 / 钩子给 None = 本发不缓存（零行为变化）。"""
        hook = getattr(self.spec, "condition_cache_key", None)
        if hook is None:
            return None
        return hook(self.req, self.paths, self.options)

    @staticmethod
    def _cond_to_host(cond):
        """缓存条目形态：张量搬住宿主内存（缓存跨发驻留，不占卡上显存）。"""
        if torch.is_tensor(cond):
            return cond.to("cpu")
        if not isinstance(cond, dict):
            return cond
        return dict((k, v.to("cpu") if torch.is_tensor(v) else v) for k, v in cond.items())

    def _cond_from_host(self, cached):
        """命中还原：张量升回卡上（dtype 不变，MB 级 ~ms）。"""
        if torch.is_tensor(cached):
            return cached.to(self.device)
        if not isinstance(cached, dict):
            return cached
        return dict((k, v.to(self.device) if torch.is_tensor(v) else v)
                    for k, v in cached.items())

    def _condition_from_cache(self, cached):
        """命中：张量升回卡上（MB 级 ~ms），快照照落 `condition`（阶段名契约不变，代价 ~0）。

        本发不装任何条件角色、不动 TE 安置；守卫调用点保留（命中路径池是上一发 `settle`
        后的干净池，阈值自闸不触发——调用契约不因缓存而变）。
        """
        if self.progress is not None:
            self.progress("condition", 0, self.req.steps)
        t0 = time.perf_counter()
        cond = self._cond_from_host(cached)
        self.cond_sec = time.perf_counter() - t0
        self.cond_cache_hit = True
        if self.perf is not None:
            # 命中即跳过条件角色升回/编码/安置整段：这发 condition 为什么近零，行上说得清
            self.perf.strategy("cond_cache", hit=True)
        self.session.snapshot("condition")
        self.session.fragmentation_guard("post_condition")
        return cond


    def sampling(self, run):
        """采样阶段：`run(assets)` 由媒体侧给（出图 = prepare_latent + sample，出片 =
        prepare_streams + sample_streams）。LoRA 与请求面插件只在这段生效，
        卸钩由 `finally` 保证（插件按声明逆序卸 = apply 的逆）。"""
        state = None
        if self.loras and self.spec.apply_loras is not None:
            with self.timing.span("lora.apply"):
                state = self.spec.apply_loras(self.assets, self.req, self.device, self.dtype)
            self.session.snapshot("lora_apply")
        self.lora_stats = state["stats"] if state is not None else lora_stats_empty()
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
                (plugin_states[plugin.role] or {}).get("stats")
                or plugin_stats_empty(plugin))
        try:
            with self.timing.span("sampling"):
                # 运行期显存兜底：预门槛已降为预估提醒，采样期 OOM 由 run_guarded 落结构化
                # 诊断（vram_oom）+ 完整卸载；非 OOM 异常原样穿透（LoRA/插件的 finally 照走）
                res = self.session.run_guarded(lambda: run(self.assets), "sampling",
                                               family=self.spec.id)
        finally:
            for plugin in reversed(self.plugins):
                plugin_state = plugin_states.get(plugin.role)
                if plugin_state is not None and plugin.release is not None:
                    with self.timing.span(f"{plugin.role}.release"):
                        plugin.release(self.assets, plugin_state,
                                       self.device, self.dtype)
            if state is not None and self.spec.release_loras is not None:
                with self.timing.span("lora.release"):
                    self.spec.release_loras(self.assets, state, self.device, self.dtype)
        self.session.snapshot("sampling")
        self.session.info["peak_bytes"] = max(self.session.info.get("peak_bytes", 0),
                                              int(res.get("peak_bytes", 0)))
        return res

    def decode(self, roles, run):
        """解码阶段：按政策安置/散 DiT → 装解码角色 → `run(assets)` → 快照。

        政策（`FamilySpec.dit_residency`，请求位 `dit_residency` 覆盖）：
        `unload_dit_before_decode` 打开时那个角色的去向由落档决定 ——
        "off" = 当场卸（既往行为，下一发重读磁盘）、"cpu" = 落 CPU 常驻（下一发 pinned 升回）、
        "vram" = 留卡上。落档进 `dit_residency` / `dit_freed_bytes` / `dit_pinned`，
        与条件塔那本账对称：政策兑现与否由装载/升回计数说话，不靠声明。
        """
        role = getattr(self.spec, "release_role_before_decode", "")
        if self.spec.unload_dit_before_decode and role:
            want = (getattr(self.req, "dit_residency", "")
                    or getattr(self.spec, "dit_residency", "off"))
            with self.timing.span("release.dit"):
                mode, freed, pinned = self.session.keep_role(role, want)
            self.dit_freed, self.dit_residency, self.dit_pinned = freed, mode, bool(pinned)
        # 解码是最后一个 GPU 阶段：先把池交还再装解码角色（M21 批次 3 实测：bf16 档不清池，
        # 解码的分配会撞进碎片慢路径，同步等待从 0.14 s 涨到 4.8-5.7 s）。
        with self.timing.span("trim.pool"):
            self.session.trim_pool("decode")
        self.load(roles, "decode_load")
        # 2026-12-25 真机账（队列里一成一败交替）：驻留政策把解码权重留在宿主
        # （上一发成功后会话持着 cpu 常驻那份），这一发解码输入在卡上、权重在宿主 ——
        # RuntimeError 设备不一致，decode_failed。解码前统一升回卡上：keep_role 的
        # "vram" 对已在卡的是空操作，对 pinned 常驻是升回；失败腿的会话本就卸净，同一条路。
        for role in roles:
            self.session.keep_role(role, "vram")
        if self.progress is not None:
            self.progress("decode", self.req.steps, self.req.steps)
        with self.timing.span("decode"):
            out = self.session.run_guarded(lambda: run(self.assets), "decode",
                                           family=self.spec.id)
        self.session.snapshot("decode")
        return out


def require_media_hooks(spec, *hooks):
    """媒体钩子缺失 = 显式 `capability_unsupported`（核心不猜"没有钩子就当图像跑"）。"""
    missing = [h for h in hooks if getattr(spec, h, None) is None]
    if missing:
        raise EngineError("capability_unsupported",
                          f"{spec.id} 未实现多流钩子（{'/'.join(missing)}）")


def lora_stats_empty():
    return {"targets": 0, "baked": 0, "bypass": 0, "unmapped": [], "forms": {}, "entries": []}


def plugin_stats_empty(plugin):
    """插件的空账形（`PluginSpec.stats_empty` 声明；未声明 = 空 dict——
    没挂该插件的请求账本页显式 0，不藏状态）。"""
    return dict(plugin.stats_empty()) if callable(plugin.stats_empty) else {}