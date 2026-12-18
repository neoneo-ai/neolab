"""家族插件层契约（M6-P0）：一个家族 = 一个 spec 文件，核心只读 spec。

家族侧必须实现的 7 个钩子（6 道门逐条对应）：
  detect(keys) -> bool                                   根键签名识别
  cfg_from_header(shapes) -> dict                        骨架参数反解（G1）
  load_assets(paths, device, dtype) -> dict              装载：量化直挂 + 常驻字节（G2）
  condition(assets, req, device, dtype) -> dict          条件构造，只读参照公式（G3）
  prepare_latent(assets, req, cond, device, dtype) -> Tensor
  predict(assets, x, sigma, cond, req, device, dtype) -> Tensor（速度场，与 x 同形）
  decode(assets, x, req, device, dtype) -> Tensor [1,C,H,W]（值域 [-1,1]）

`load_assets` 返回的 assets 里有两个核心会读的契约键（其余键家族自用，核心不认）：
  `stats`   —— 每角色的 {resident_bytes, file_bytes, quantized}，进会话显存账
  `variant` —— 家族自报的训练变体名（家族认自己的权重名，核心不嗅探文件名；
               核心只把它记进 metrics，变体相关的拒绝由家族在 condition 里自己判）

视频家族（`media="video"`，M7）在此之上加 3 个多流钩子：`prepare_streams` /
`predict_streams` / `decode_video`（签名见 FamilySpec 注释）。核心 `sample_streams` 只认
"N 条流 + N 张 sigma 表"，条件行（首尾帧锚点、参考）由家族前置，核心不认条件行语义。

数据侧 4 份口径：`LatentSpec`（潜空间，含视频帧网格）、`SamplingSpec`（sigma 表 + kernel
集合，G4）、`Capabilities`（能力位，G6）、`FamilySpec.media`（image/video 分派位）。
`scripts/m6_family_<id>.py` 用同一套 runner 跑三族门。

硬约束：`engine/` 核心（除 `families/`）不得出现家族名，也不得 import ComfyUI。
"""
from collections.abc import Callable
from dataclasses import dataclass, field

from neolab.errors import EngineError  # 叶子层共用异常：见 docs/architecture.md §2
from neolab.quant.header import (
    FORM_QUANT,  # 码制事实表（出厂档判据与解析期 `check_role_quant` 同源）
)


@dataclass(frozen=True)
class RoleSpec:
    role: str               # dit / te / vae / tae / lora
    required: bool = True
    default: str = ""       # F:\models 下的相对文件名（registry 解析成绝对路径）
    quant_ok: tuple = ()    # 该角色可接受的量化格式标记（文件名格式串）


@dataclass(frozen=True)
class LatentSpec:
    latent_channels: int
    spatial_down: int       # VAE 空间下采样倍率
    patch: int              # patchify 边长（1 = 不 patchify）
    align: int              # 像素边长必须整除（32 = 编码器只吃 32 的倍数）
    tokens_per_slot: int = 1  # 参考图槽对目标 token 的展开倍数（img_mask 用）
    temporal_down: int = 1  # 视频 VAE 每个编码块保留的 latent 帧数（1 = 图像家族；H3 是 5）
    frames_chunk: int = 0   # 出厂视频 VAE 的 clip_length（0 = 走 temporal_down*(lt-1)+1 简单网格）
    frames_base: int = 1    # 官方网格余数：frames = frames_chunk*n + frames_base

    def grid(self, height, width):
        if height % self.align or width % self.align:
            raise EngineError("size_not_aligned",
                              f"{height}x{width} 不能被 {self.align} 整除")
        lh, lw = height // self.spatial_down, width // self.spatial_down
        if lh % self.patch or lw % self.patch:
            raise EngineError("latent_grid_indivisible",
                              f"潜变量格 {lh}x{lw} 不能被 patch={self.patch} 整除")
        return lh, lw

    def tokens(self, height, width):
        lh, lw = self.grid(height, width)
        return lh * lw // self.patch ** 2

    # ---- 视频格（M7）：帧网格口径由家族 latent 规格定，核心不认家族 ----
    def video_grid(self, frames, height, width):
        """(latent_t, lh, lw)。

        口径写死、不静默降级：出厂视频 VAE 的 encode/decode 是 `clip_length*n + base` 像素帧
        <-> `tokens_chunk*n + 2` latent 帧（H3 是 17n+5 <-> 5n+2）。收到 17/21/40 这类越格值
        直接 `frames_invalid`，绝不向下取整——静默改帧数会让 UI 显示的时长与真实产物不一致。
        `n = 0`（latent 2）在 VAE 的 `_decode` 里得到 0 个 chunk，所以网格下沿是 n=1。
        """
        lh, lw = self.grid(height, width)
        f = int(frames)
        if f < 1:
            raise EngineError("frames_invalid", f"frames={f} 必须 >= 1")
        if self.frames_chunk:
            n = (f - self.frames_base) // self.frames_chunk
            if f != self.frames_chunk * n + self.frames_base or n < 1:
                raise EngineError("frames_invalid",
                                  f"frames={f} 不在帧网格 {self.frames_chunk}n+{self.frames_base} 上"
                                  f"（n>=1，合法：{self.frames_chunk + self.frames_base}, "
                                  f"{2 * self.frames_chunk + self.frames_base}, ...）")
            return self.temporal_down * n + 2, lh, lw
        if (f - 1) % self.temporal_down:
            raise EngineError("frames_invalid",
                              f"frames={f} 不在帧网格 {self.temporal_down}n+1 上"
                              f"（合法：1, {self.temporal_down + 1}, {2 * self.temporal_down + 1}, ...）")
        return (f - 1) // self.temporal_down + 1, lh, lw

    def video_frames(self, latent_t):
        """latent 帧数 -> 解码帧数（video_grid 的逆，解码侧用它对账）。"""
        lt = int(latent_t)
        if self.frames_chunk:
            return self.frames_chunk * ((lt - 2) // self.temporal_down) + self.frames_base
        return (lt - 1) * self.temporal_down + 1

    def video_tokens(self, frames, height, width):
        lt, lh, lw = self.video_grid(frames, height, width)
        return lt * lh * lw // self.patch ** 2


@dataclass(frozen=True)
class SamplingSpec:
    shift: float            # 家族出厂 shift（Krea2 1.0 / Q21 0.69 的模板真值由家族自己定）
    kernels: tuple          # 已实现的 sampler kernel（必须在 core 的 STEP_KERNELS 里）
    schedulers: tuple       # 已实现的 scheduler（v1 只有 simple）
    sigmas: Callable        # (steps, latent_tokens, shift) -> [sigma...]，末端补 0
    cfg_min: float = 1.0
    cfg_max: float = 12.0
    # 家族出厂步数（UI 的出厂档，0 = 家族没声明，页面落请求契约的默认）。
    # 为什么放在家族侧：少步蒸馏模型（Krea2 Turbo 实测 8 步出片）与常规家族（Q21 25 步）的
    # 出厂档不是一回事，写死在前端就是每个家族一张卡。`GenerateRequest.steps` 是**请求契约**的
    # 默认（不填步数时的值），UI 的出厂档是**这一族的实测值**，两份口径不混用。
    default_steps: int = 0
    # 出厂档默认/推荐 LoRA（模型根相对路径，如 "loras/MMH3/pika_xxx.safetensors"；空串 =
    # 家族没声明）。随 manifest 透出，UI 照它预填默认配方；引擎不自动挂 —— `req.lora` 保持
    # 请求级（不静默替用户加权重）。用途 = 出厂少步档配 LoRA 的家族（H3 8 步 = pika fl2va）；
    # turbo/蒸馏档家族（krea2/z_image）出厂即少步、无需配 = 空串。
    default_lora: str = ""
    # 按 scheduler 分表的 sigma 口径（家族声明）：核心按 `req.scheduler` 取表，取不到落
    # 回 `sigmas`。用途 = 少步蒸馏格（pi-Flow 均匀 raw 格）与出厂格（simple 1000 步表）
    # 共存于一族：kernel 不变（euler），变的只是表形。scheduler 名是通用词表（家族自报），
    # 核心不写表内容也不写调度器语义。
    sigmas_by_scheduler: dict = field(default_factory=dict)
    # 每 scheduler 的步数白名单（家族声明，manifest 透出）：scheduler -> 收的步数列表。
    # 配对的执法权威在家族 `validate_request`（装载前显式拒越界步数）；这一枚只是把那条
    # 规则透出到 manifest —— 前端（Neo-Studio）据此预收步数格与调度器选项，不发引擎要拒的
    # 值。不声明 = 空 dict = 没有预收面（前端落引擎显式拒兜底）。
    steps_by_scheduler: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Capabilities:
    t2i: bool = True
    edit_multi_ref: bool = False
    img2img: bool = False
    negative_cfg: bool = False
    lora: bool = False
    tae_preview: bool = False
    controlnet: bool = False
    outpaint: bool = False
    mask_edit: bool = False
    video: bool = False
    # ---- 视频能力位（M7）：参考面拆两条独立机制，不合成一个 ref2v ----
    audio: bool = False             # 家族出音轨（H3 是双流；图像家族 False）
    t2va: bool = False              # 文本 -> 视频（+ 音频）
    keyframe_anchors: bool = False  # 首/尾帧锚点：VAE 编码 + 0.999 噪声 + 前置条件行
    references: bool = False        # 全参考总开关（ref2va）：视觉塔 presentation + VAE 条件行
    ref_images: bool = False        # 图参考（≤9）：短边重采样 -> VAE 单帧条件行 + <Picture i> 视觉块
    ref_videos: bool = False        # 视频参考（≤3）：24fps/17n+5 -> VAE 条件行 + 时间戳视觉块
    ref_audios: bool = False        # 音频参考（≤3）：audio VAE mode -> 音频条件行
    latent_upscale: bool = False    # latent 空间上采样后再解码
    # two-pass 精修（plan .kilo/plans/1797589013243）：首遍半画布采样 -> 2x latent 上采样 ->
    # 重噪 -> N 步精修 @目标画布。机制住家族 refine_streams 钩子（core 只按能力位验收 + 调钩子）；
    # 路线细则（画布对齐、scheduler/steps、参考面互斥）住家族 _check_two_pass_route。
    two_pass: bool = False
    # continuation 分钟级链（plan §10）：家族能存/取尾部潜变量记录（前缀钉扎跨段续接）。
    # False 时带 continue_from 的请求由核心显式拒（capability_unsupported）；记录 store
    # 机制住 core/continuation.py（家族中立），尾部几何/时钟/钉扎全住家族侧。
    continuation: bool = False
    # 蒸馏 adapter（pi-H3 一类：rank LoRA + 整权重覆盖 + 配对校验）。与 `lora` 分开立位：
    # adapter 带基座架构绑定（pruned 档）与调度/步数配对（家族 `validate_request` 执法），
    # 不是"任意权重可挂"的通用注入。角色名住家族声明（`FamilySpec.plugins` 表 + roles 表），
    # 核心只按声明取路径、调钩子。
    distill_adapter: bool = False
    # VDN-H3 运行时补丁（stage-dmd hybrid attention：窗口注意力 + 线性支，merge-only）。
    # 与 distill_adapter 分开立位：补丁带采样契约（er_sde/beta/8 步）与基座变体配对
    # （全量/pruned 各一套 adapter 件，家族 `validate_request` 执法）。角色名住家族声明
    # （`FamilySpec.plugins` 表），核心只按声明迭代、调钩子。
    vdn: bool = False
    # Plato Keys（donor TE 投影）：请求带 plato_key（标定 key 文件路径）时，条件段改装
    # key metadata 记录的小号 donor 塔、hidden 投影回目标条件空间（机制住家族 parts，
    # 账目住 docs/plato_keys.md）。不支持的家族保持 False —— 请求带 plato_key 就显式拒
    # （与 attn_modes/step_cache_modes 同口径：核心不写词表、只按声明验收）。
    plato_keys: bool = False

    def to_dict(self):
        return {f: getattr(self, f) for f in self.__dataclass_fields__}


@dataclass(frozen=True)
class PluginSpec:
    """请求面插件声明（通用槽）——新增插件面的唯一声明处。

    加一个新插件面 = 家族声明一枚 PluginSpec（角色 + check/apply/release 钩子 + 空账形）+
    插件模块承载请求面规则（配对校验/挂载/卸载）——阶段机按声明表迭代
    （装载前 check → 声明序 apply → 采样 → finally 逆序 release），核心机制零改动。

    与 LoRA 的分工：LoRA 是 `req.lora` 条目面（apply_loras/release_loras 独立槽）；
    插件是**角色**面（`models.<role>` / `--model 角色=名` 进请求，`resolve_models`
    按家族 roles 表解析路径）——插件带基座架构绑定与调度/步数配对（`check` 钩子
    执法，经 `validate_plugins` 调用），语义不是"任意权重可挂"。角色名必须住家族
    roles 表。

      check(req, v, models, **family_knowledge) -> None
              配对校验（家族 `validate_request` 经 `validate_plugins` 按声明序调用，
              装载前；拒 = 抛 EngineError）。家族知识（dit 默认名/变体判定等）由
              家族在调用点注入；None = 这插件没有请求面配对规则。
      apply(assets, path, device, dtype) -> {"stats": {...}, "state": ...}
      release(assets, state, device, dtype) -> None
      stats_empty() -> dict   空账形（没挂该插件的请求账本页显式 0，不藏状态；
              默认 {}）
    """

    role: str
    apply: Callable
    release: Callable
    check: Callable | None = None
    stats_empty: Callable | None = None


def validate_plugins(spec, req, v, models, **knowledge):
    """通用校验入口：按声明序迭代 `spec.plugins`，逐插件调 `check` 钩子。

    家族 `validate_request` 委托到这里（家族专属知识经 `**knowledge` 注入）；
    `check=None` 的插件跳过。拒 = EngineError 原样上抛——拒绝发生在装载前，
    不白装几十 GB 权重再拒。
    """
    for plugin in spec.plugins:
        if plugin.check is not None:
            plugin.check(req, v, models, **knowledge)


@dataclass
class FamilySpec:
    id: str
    display: str
    roles: tuple                      # tuple[RoleSpec, ...]
    latent: LatentSpec
    sampling: SamplingSpec
    capabilities: Capabilities
    quant_formats: tuple              # **请求档词表**（req.quant 的合法值：int8/bf16/fp8）
                                      # 文件名格式串在 RoleSpec.quant_ok，两份词表不混用
    budget_peak_mib: int              # 开窗实测峰值预估（**提醒基准，非门槛**：执法 = session 的碎片守卫 + vram_oom 兜底）
    detect: Callable
    cfg_from_header: Callable
    load_assets: Callable
    condition: Callable
    prepare_latent: Callable
    predict: Callable
    decode: Callable
    # 显存政策：TE 只用于编码，编完即卸（计划口径）。放在末尾 = 带默认的字段不能夹在必填字段前
    te_unload_after_condition: bool = False
    # 分阶段装载的角色集（显存账：条件阶段只装 TE/VAE，采样阶段才装 DiT）
    condition_roles: tuple = ("te", "vae")
    sampling_roles: tuple = ("dit",)
    decode_roles: tuple = ("vae",)
    # 可自动降档流式的角色集（显存不足时块级流式，见 core/session.py 的降档判据）：
    # 默认两个大角色（DiT + 条件塔）；VAE 小件不流。家族可收窄（如视频家族已常开流式、
    # 无需核心决策时给 ()）。**角色词表住家族声明**——核心只遍历这个集合，不写角色字面量
    # （tests/test_engine_pipeline.py::test_core_has_zero_role_literals 执法）。
    stream_roles: tuple = ("dit", "te")
    # 流式降档余量钩子（callable(role, options) -> MiB | None）：None = 核心默认余量
    # STREAM_MARGIN_MIB。足迹感知的采样瞬态模型住家族声明（核心不写家族角色/形状知识）。
    stream_margin_mib: object = None
    # 显存政策：采样完卸 DiT 再解码（24G 卡上量化权重保留 20 GiB，解码要腾位）
    unload_dit_before_decode: bool = False
    offload_after_condition: tuple = ()
    # ---- 视频家族字段（M7）：图像家族保持默认值，核心按 media 位分派，不写家族分支 ----
    media: str = "image"                 # image / video
    video_sampling: dict = field(default_factory=dict)
    # 多流采样钩子（核心 sample_streams 只认"N 条流 + N 张 sigma 表"，条件行对它透明）：
    #   prepare_streams(assets, req, cond, device, dtype) -> {"streams":[x...], "sigmas":[σ表...],
    #       "meta":{...}}  —— 流顺序即 predict_streams 返回顺序；条件行由家族前置
    #   predict_streams(assets, xs, step, sigmas, cond, req, device, dtype) -> [v...]（与 xs 同序同形，
    #       速度场符号约定 = 核心 euler `x += (σ_next-σ)·v`，家族侧负责换算）
    #   decode_video(assets, xs, req, device, dtype, meta) -> {"frames":(3,T,H,W)[0,1],
    #       "waveform":(2,n),"fps":int,"sample_rate":int,"meta":{...}}
    prepare_streams: Callable | None = None
    predict_streams: Callable | None = None
    decode_video: Callable | None = None
    # ---- two-pass 精修钩子（capabilities.two_pass）：首遍采样完由核心在采样段内调用 ----
    #   refine_streams(assets, res, req, v, device, dtype, runner=None) -> streams | None
    # 返回精修后的流（同 prepare_streams 流序），并就地换 res["meta"] 为目标画布 meta
    # （grid/n_cond 等解码侧读它）；None = 不改流。缺钩子而请求带 two_pass = 核心显式拒。
    refine_streams: Callable | None = None
    # ---- 视频家族可选钩子：continuation 记录写侧（plan §10.4 Phase 1）----
    #   save_continuation(assets, req, res, mp4_path, session_info) -> dict | None
    # 核心在 mp4 写成功后可选调用（钩子缺席 = 零行为变化）：家族从最终 streams 提取尾部
    # 潜变量 + overlap 音频，组 geometry/clock/identity 存进内容寻址记录 store
    # （core/continuation.py）。记录是缓存副产物：失败只 warning 并落
    # metrics.continuation_record_error，不砸作业（与出处注入同口径；缺记录时下一段
    # continuation 走 tail 兜底，显式落账）。
    save_continuation: Callable | None = None
    video_condition_roles: tuple = ("te",)
    video_sampling_roles: tuple = ("dit",)
    video_decode_roles: tuple = ("video_vae", "audio_vae")
    # ---- LoRA 注入钩子（M9）：家族给 apply/release，核心只在采样前后调用，不认注入数学 ----
    #   apply_loras(assets, req, device, dtype) -> {"stats":{targets,baked,bypass,unmapped,entries},
    #       "hooks":[...],"restores":[...]}  —— 量化权重走前向旁路、普通权重 bake（口径在家族件里）
    #   release_loras(assets, state, device, dtype) -> None —— 卸钩子 + 还原 baked 权重（会话复用）
    # 生命周期硬口径：**注入只准发生在 apply_loras，卸钩只准发生在 release_loras**。
    # 在 load_assets 里注入 = LoRA 随会话缓存跨请求残留（下一发 lora=[] 静默继承上一发的 LoRA），
    # 永久改权重（bake）与缓存复用天然冲突 —— 引擎路径不认 bake，bake 留在 tools/ 脚本。
    apply_loras: Callable | None = None
    release_loras: Callable | None = None
    # ---- 请求面插件表（通用槽，见 PluginSpec）：蒸馏 adapter / VDN stage-dmd 补丁一类 ----
    # 核心 pipeline 按这张表迭代（声明序 apply → 采样 → finally 逆序 release），角色名/
    # 钩子/账形全住这里——核心零插件词表，新增插件面 = 家族声明 + 插件模块，核心机制
    # 零改动。（历史沿革：adapter_role/apply_adapters/release_adapters 与
    # vdn_stage_role/apply_vdn/release_vdn 的逐插件字段已并入本表，2026-12-09。）
    # 注入数学全在插件模块/零件件（两阶段校验、可还原 state 表、会话复用纪律同 LoRA）；
    # 配对规则（基座架构档、调度/步数窗、互斥面）住各插件的 `check` 钩子——家族
    # `validate_request` 经 `validate_plugins` 按声明序调用（装载前显式拒）。
    plugins: tuple = ()
    # ---- 请求级配对校验钩子：核心在 `validate_video` 声明式检查之后、**装载之前**调用 ----
    #   validate_request(req, v) -> None（不合 = 抛 EngineError）
    # 配对规则是家族知识（哪个 scheduler 配哪种 adapter、步数收哪几档、基座须什么架构档、
    # 哪些条件面没验收），核心不写规则、只保证调用时机——拒绝发生在装载前，不白装几十 GB
    # 权重再拒。图像侧暂不接（媒体家族按需自接）。
    validate_request: Callable | None = None
    # ---- LoRA 家族签名（只识别，不注入）：家族自己认自己的 LoRA 键形 ----
    #   lora_detect(keys) -> bool —— 前缀、尾巴、族间互斥的负标记全在家族件里
    #   （`parts/<资产>/lora.py`），核心侧只遍历已注册家族收集命中（`registry.lora_family`），
    #   零命中 = lora_family_unsupported、多命中 = lora_family_ambiguous，都不猜。
    # 与 `capabilities.lora` 是两件事：能力位管"这族能不能注入 LoRA"，签名管"这发文件是哪族的"
    # —— 能力位关着的家族照样可以声明签名（识别用于筛选，不用于注入）。
    lora_detect: Callable | None = None
    # ---- 蒸馏 adapter 家族签名（只识别，不注入）：家族自己认自己的 adapter 键形 ----
    #   adapter_detect(keys) -> bool —— 判据是 header 键：家族原生块路径键（pi-H3 原生名
    #   `transformer_blocks.N.<模块>.lora_A/B.weight` + adaln 覆盖）与 ComfyUI/kohya LoRA 键形
    #   互斥（负标记住家族件）。实现住在 `parts/<资产>/adapter.py`（`adapter_signature`），
    #   核心侧只遍历已注册家族收集命中（`registry.adapter_family`），零命中 =
    #   adapter_family_unsupported、多命中 = adapter_family_ambiguous，都不猜。
    #   adapter 文件与 LoRA 文件同目录（loras/）：`list_models` 对 LoRA 签名零命中的发再跑
    #   这一枚，命中即把该行 role 改标成家族声明的 `adapter` 角色（plugins 表同名列候选；
    #   前端 adapter 格靠它列候选），否则 adapter 永远落「认不出的 LoRA」、家族的 adapter 格空着。
    adapter_detect: Callable | None = None
    # ---- 蒸馏 adapter 变体（只识别，不注入）：家族自己认自己的 adapter 形态档 ----
    #   adapter_variant(keys) -> str —— 如 "phase1" / "dwd"（像素精修替代解码路径）；认不出 = 空串。
    #   `list_models` 把它落进该行 `adapter_variant` 字段，前端据此预收显隐（D7：dwd 与
    #   TAE/放大不兼容），执法权威仍在家族 `validate_request`（装载前读 header 判变体显式拒）。
    adapter_variant: Callable | None = None
    # ---- TE / VAE 家族签名（识别 + 解析期执法）：家族自己认自己的条件件解剖 ----
    #   te_detect(shapes) -> bool / vae_detect(shapes) -> bool —— 判据是**形状档位**
    #   （hidden/ffn/层数/视觉塔在不在/conv 通道/嵌套档），不是键名尾巴：同一族的量化变体
    #   （fp8/int8/nvfp4）键名会变、形状不变。实现住在 `parts/<资产>/te.py|vae.py`
    #   （`te_signature` / `vae_signature`），核心侧只遍历已注册家族收集命中
    #   （`registry.te_family` / `vae_family`），零命中 = `*_family_unsupported`、
    #   多命中 = `*_family_ambiguous`，都不猜。
    # 与 `lora_detect` 的差别：LoRA 只识别（注入能力位另执法），条件件在 `registry.resolve_models`
    #   真执法（`component_family_mismatch`）—— 装错 TE/VAE 现在是装载期才炸，早失败拿的是族名
    #   不是堆栈。口径 = **装载兼容**（签名通过 = 本族的 `load_*` 装得下），不是"出处"：
    #   同一解剖的微调/量化共用签名（q1 VAE 谱系就是 Wan2.1 / Qwen-Image 1.0 / Krea2 三支共用）。
    te_detect: Callable | None = None
    vae_detect: Callable | None = None
    # ---- VAE 形状 kind（只识别，不注入）：家族自己认"这发 VAE 到底是哪种" ----
    #   vae_kind(shapes) -> str —— "image" | "video" | "audio"（图像家族 VAE 返回 "image"）
    #   判据 = header 的形状（conv 通道 / 嵌套档 / quant_conv 形状 / dec_in_proj 形状），
    #   实现住在 `parts/<资产>/vae.py` 的 `vae_kind`，核心侧只在 `list_models` 里读
    #   （`registry.vae_kind_of`），挑不出给空串 —— 文件名用来区分视频/音频 = hint 不是事实。
    #   口径 = 装载兼容：同一解剖的量化/微调变体共用 kind（q1 谱系 = 三支图像家族共用的 image）。
    vae_kind: Callable | None = None
    # ---- 请求档词表：核心只按声明验收，核心自己不写词表 ----
    # req.attn 的合法值。不消费 attn 的家族保持默认 ("flex",) —— 请求 segmented 就显式失败，
    # 而不是"收下、忽略、metrics 里记着 segmented"（那是让 metrics 说谎）。
    attn_modes: tuple = ("flex",)
    # ---- attn 档环境探测（可选）：mode -> 当前环境是否可用 ----
    # `to_dict` 按它过滤 `attn_modes`（manifest 透出 = 本环境真跑得动的档）；None = 全量透出。
    # 探测必须是**便宜检查**（find_spec / 包元数据，不触发重 import）—— manifest 跑在 HTTP
    # 事件循环里；权威检查（真能 import / 版本够）由家族请求侧（validate + load）做，
    # 不可用 = 显式 `attn_unsupported`，不静默回退。词表（attn_modes）与透出（本钩子）分离：
    # 核心 schema 按全量词表验收，环境可用性是家族自己的事。
    attn_probe: Callable | None = None
    # ---- TeaCache 步间缓存词表（可移植 sampler 封装，机制在 core/sampler.py）----
    # req.step_cache 的合法值。不支持步间缓存的家族保持默认 ("off",) —— 请求 tea 就显式失败，
    # 而不是"收下、静默跑满步"（与 attn_modes 同口径：核心不写词表、只按声明验收）。
    # "tea" = 输入侧相邻潜变量相对 L1 距离逐步累积，低于阈值则跳步复用上一速度场（首末步恒算，
    # 累积过阈强制重算）。阈值取 req.step_cache_threshold，0 = 落 step_cache_default_threshold
    # （本族实测默认档，需开窗标定——机制可移植，阈值是家族知识）。
    step_cache_modes: tuple = ("off",)
    step_cache_default_threshold: float = 0.0
    # ---- 阶段机的角色名声明（P3）：核心/阶段机不写角色字面量，只读这里 ----
    # 参考图专用条件角色：请求带 refs 才装（VAE 编码参考潜变量），无参考时不装（显存账）。
    # 家族没有参考编码能力就给空元组 —— 核心不猜"vae 大概是编码用的"。
    ref_condition_roles: tuple = ("vae",)
    # 解码角色的请求开关：role -> req 上的开关字段名（真值才装）。
    # 例：{"tae": "tae", "upscaler": "upscale"} —— TAE 预览与 latent 升档是请求级开关，
    # 核心只按声明查开关字段，不写"tae 只在 tae=True 时装"这种家族知识。
    decode_role_flags: dict = field(default_factory=dict)
    # 卸载政策的角色名：条件后卸谁、解码前卸谁（政策位是 True/False，角色名是家族声明）。
    release_role_after_condition: str = "te"
    release_role_before_decode: str = "dit"
    # ---- 条件角色的驻留档（M21 性能对标）：编完条件之后那个角色留在哪里 ----
    # "off" = 当场卸（出厂默认 = 既往政策，数值与显存行为与既往逐条一致）；
    # "vram" = 留在卡上（下一发不再重读磁盘，代价是常驻那份权重）；
    # "cpu" = 落 CPU 常驻（pinned 上传升回卡上，代价是 CPU 内存 + 一次上传）。
    # 会话按余量自动降级（vram → cpu → off，`session.keep_role`），**落档**写进 metrics 的
    # `te_residency` —— 政策兑现与否有证据，不靠声明。
    te_residency: str = "off"
    # ---- 解码前那个角色的落档（M21 批次 3）：`unload_dit_before_decode` 打开时，
    # `release_role_before_decode` 不是只能"当场卸"，也可以搬到别的档（词表与 `te_residency` 同一套）：
    # "off" = 当场卸（出厂默认 = 既往政策：解码前腾显存，下一发从磁盘重读 6.5-13 GiB）；
    # "cpu" = 落 CPU 常驻（解码期显存照旧腾空，下一发 pinned 上传升回 —— 换来"每发不重读磁盘"）；
    # "vram" = 留卡上（零搬运，解码期显存不腾；是否划算按该族解码峰值自己量）。
    # 会话按余量自动降级（vram → cpu → off），**落档**写进 metrics 的 `dit_residency`。
    dit_residency: str = "off"
    # ---- 装载顺序政策：默认"DiT 先装"（吸收整块 bf16 骨架的 2x 装载瞬态，见 pipeline 模块
    # docstring）。meta 骨架家族（逐张量落地、瞬态=单张量）置 True，改走"条件先装 TE→编码→
    # 卸 TE→再装 DiT"，避免 DiT+TE 同驻把 allocated 峰值顶高（krea2 目标 ~13G）。
    # 判据 = 骨架实体化模式（家族级），与量化请求档无关（pipeline docstring 同口径）。----
    condition_before_dit: bool = False
    # ---- 分档实测峰值预估（动态显存调度）：请求档 -> 该档预估峰值 MiB ----
    # `session.budget_advisory` 的提醒基准按档取值（缺档回退 `budget_peak_mib` 标量）——
    # 整发峰值随档位差数 GB（int8 码直挂 vs bf16 反量化常驻），单一标量提醒必有一档失真。
    # 值必须**开窗实测**（reserved 峰 + 余量）：advisory 不是门槛，但假数字会让提醒失信，
    # Studio 靠它预估"这张卡跑不跑得动这一族这一档"。
    budget_by_quant: dict = field(default_factory=dict)
    # ---- 形状感知瞬态项钩子（advisory 形状感知，借 ComfyUI `estimate_memory` 的概念）----
    #   budget_transient_mib(options) -> MiB | None —— None/无钩子 = 0（档基准自足，行为不变）。
    # `session.budget_advisory` 的预估 = 档基准 + 本钩子值：激活随分辨率/帧数变化的线性模型是
    # 家族知识（与 `stream_margin_mib` 同构：核心不写形状词表，R1）。钩子值是家族对"该形状
    # 采样瞬态（非权重开销）"的预估；档基准的实测足迹通常是典型形状，钩子值给相对该基准的
    # 增量（瞬态可忽略的族给 None）。advisory 永是提醒不是门槛：越界形状只抬预估、不拒请求。
    budget_transient_mib: Callable | None = None
    # ---- 条件缓存键钩子（性能对标 2026-12-10）：家族声明"什么决定条件产出" ----
    #   condition_cache_key(req, paths, options) -> str | None —— None = 本发不缓存。
    # 阶段机在装条件角色**之前**查会话级缓存（`session.cond_cache`，LRU）：命中即跳过
    # 条件角色的升回/编码/安置整段（z_image int8 实测 ~0.77 s/发：promote 0.29 + 编码
    # 0.05 + 落档 0.43），未命中走原路并把条件写入缓存。缓存张量住宿主内存（不占卡上
    # 显存），命中时升回卡上（MB 级，~ms）。
    # **缓存正确性是家族的责任**：影响条件张量的全部输入（prompt、refs、条件模型路径与
    # 量化档等）都必须进键；拿不准就给 None（宁可不缓存，不可缓存错）。会话换模型集 /
    # 整卸（`unload`）都会清缓存，跨请求不残留。
    condition_cache_key: Callable | None = None
    # 装载条件角色前的裁剪钩子（可选）：`condition_role_filter(req, paths, options, roles, dtype)
    # -> roles`。用于「命中条件产物缓存就跳过重角色」的优化（如命中 TE 磁盘 embeds 缓存时不装
    # 32B TE）。正确性由家族负责，拿不准就原样返回 roles；阶段机只在 `load(..., "condition_load")`
    # 之前调用一次（会话级 cond 缓存命中时不调用）。
    condition_role_filter: Callable | None = None


    def role(self, name):
        for r in self.roles:
            if r.role == name:
                return r
        return None

    def to_dict(self):
        attn_modes = list(self.attn_modes)
        if self.attn_probe is not None:
            attn_modes = [m for m in attn_modes if self.attn_probe(m)]
        return {"id": self.id, "display": self.display, "media": self.media,
                "roles": [{"role": r.role, "required": r.required, "default": r.default,
                           "quant_ok": list(r.quant_ok)} for r in self.roles],
                "latent": {k: getattr(self.latent, k) for k in self.latent.__dataclass_fields__},
                 "sampling": {"shift": self.sampling.shift, "kernels": list(self.sampling.kernels),
                              "schedulers": list(self.sampling.schedulers),
                              "steps_by_scheduler": dict(self.sampling.steps_by_scheduler),
                              "cfg_min": self.sampling.cfg_min, "cfg_max": self.sampling.cfg_max,
                              "default_steps": self.sampling.default_steps,
                              "default_lora": self.sampling.default_lora},
                "video_sampling": dict(self.video_sampling),
                "capabilities": self.capabilities.to_dict(),
                "quant_formats": list(self.quant_formats),
                "attn_modes": attn_modes,
                "step_cache_modes": list(self.step_cache_modes),
                "step_cache_default_threshold": self.step_cache_default_threshold,
                "budget_peak_mib": self.budget_peak_mib,
                "budget_by_quant": dict(self.budget_by_quant)}


FAMILIES: dict[str, FamilySpec] = {}


def register(spec):
    FAMILIES[spec.id] = spec
    return spec


def get_family(family_id):
    if family_id in FAMILIES:
        return FAMILIES[family_id]
    raise EngineError("family_unsupported",
                      f"家族 {family_id!r} 未注册；已注册：{sorted(FAMILIES)}")


def detect_family(keys):
    """按权重键集合识别家族（`family="auto"` 的路径）。多命中/零命中都显式报错。"""
    hits = [spec for spec in FAMILIES.values() if spec.detect(keys)]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        roots = sorted({k.split(".")[0] for k in keys})[:12]
        raise EngineError("family_unsupported",
                          f"权重键签名无匹配家族（根键 {roots}）；"
                          f"已注册：{sorted(FAMILIES)}，可用 models/family 显式指定")
    raise EngineError("family_ambiguous",
                      f"权重键同时命中 {[s.id for s in hits]}，请用 family 显式指定")


# plain / 无码制事实的出厂件该落哪一档：整权重直载的通名优先。各家 `quant_formats` 的出现
# 顺序不表意（第一项一律 int8），拿 `quant_formats[0]` 当出厂档就是让 UI 首发填一份与出厂件
# 码制不吻合的档 —— 引擎会在解析期显式拒（`quant_file_mismatch`），拒得对，是填值错。
PLAIN_STAGE_ORDER = ("bf16", "fp8", "int8", "int4", "nvfp4")


def default_attn_for(spec):
    """家族首个可用 attn 档（按 `attn_modes` 优先级序，`attn_probe` 过滤环境不可用）。

    请求 `attn` 留空 = 走这里（schema 校验前落值；与 `default_quant_for` 同一条「缺省落
    家族事实」口径）。词表与探测都住家族：核心只按序取第一个探测通过的档，不写档名字面量；
    家族没声明 `attn_probe` 就取 `attn_modes[0]`。环境缺档 = manifest 本就不透出，显式请求
    不可用档仍由家族 `validate_request` 显式拒（本函数只管缺省落值，不做请求面执法）。
    """
    modes = list(getattr(spec, "attn_modes", ()) or ())
    if not modes:
        return ""
    probe = getattr(spec, "attn_probe", None)
    if probe is not None:
        for mode in modes:
            try:
                if probe(mode):
                    return str(mode)
            except Exception:
                continue
    return str(modes[0])


def default_quant_for(spec):
    """出厂档：家族出厂 DiT 文件的**码制事实** -> 请求档词表里的那一档。

    口径与解析期执法同源（`registry.check_role_quant` 吃 `FORM_QUANT[header 形态]`）：
    出厂件是 int8_convrot 就是 int8 档，是 fp8_scaled 就是 fp8 档；
    plain / gguf_fp（整权重无码制事实）就落 `PLAIN_STAGE_ORDER` 里家族声明的第一档
    （Z-Image 的出厂件是 plain bf16 -> bf16 档）。
    出厂件**不在盘上**（CI 机器、模型库换根）或 header 判不出形态 -> 落 `quant_formats[0]`
    （与旧行为逐位一致，不猜码制）。

    家族侧算这条是硬约束：`quant_formats` 是合法词表、不表意出厂值，而"出厂件是哪一发、
    什么码制"是家族自己的事（核心侧连角色名都不该出现，见 `tests/test_engine_pipeline.py`
    的 `test_core_has_zero_role_literals`）。registry 只借两步：出厂件定位 + 形态事实。
    """
    from neolab.core import registry
    stages = tuple(spec.quant_formats or ())
    if not stages:
        return ""
    path = registry.family_default_file(spec)
    if path is None:
        return stages[0]
    form = registry.quant_form_of(path)
    want = FORM_QUANT.get(form, "")
    if form in ("plain", "gguf_fp"):
        want = next((s for s in PLAIN_STAGE_ORDER if s in stages), "")
    return want if want in stages else stages[0]


def capability_matrix():
    return {spec.id: spec.capabilities.to_dict() for spec in FAMILIES.values()}


__all__ = [
    "FAMILIES",
    "PLAIN_STAGE_ORDER",
    "Capabilities",
    "EngineError",
    "FamilySpec",
    "LatentSpec",
    "RoleSpec",
    "SamplingSpec",
    "capability_matrix",
    "default_quant_for",
    "detect_family",
    "get_family",
    "register",
]
