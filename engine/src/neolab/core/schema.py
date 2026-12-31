"""引擎请求契约（M6-P0）：JSON 进出、能力校验、Neo-Studio 不支持节点清单。

校验口径：能力位不足 = 显式 `EngineError`，绝不静默降级（计划里写了"节点在核心里是显式失败，
不是静默降级"）。`family="auto"` 时由 registry 读权重 header 反解家族，认不出 = `family_unsupported`。
"""
from dataclasses import dataclass, field
from pathlib import Path

from neolab.families.base import EngineError, default_attn_for, get_family

# Neo-Studio 里存在、引擎 v1 明确不接的 ComfyUI 节点。翻译表命中即报 node_unsupported，
# 不做"悄悄丢掉这个节点"的降级（v1 能力矩阵是唯一真值）。
UNSUPPORTED_NODES = [
    "CheckpointLoaderSimple",   # 引擎用 role 拆分装载（dit/te/vae 各一），不认合并 checkpoint
    "CheckpointsLoader",
    "LoraLoader",
    "LoraLoaderModelOnly",
    "ControlNetLoader",
    "ControlNetApply",
    "ControlNetApplyAdvanced",
    "TAESDLoader",
    "VAEDecodeTiled",
    "VAEEncodeTiled",
    "PostprocessImage",
    "HiResFix",
    "UpsampleImage",
]

# LoRA 是通用能力，不是出图模式：引擎只认 `lora: [{path, strength}]` 这张表，不预设
# 「扩图 / 换头 / 换身」这类模式标签 —— 模式 = LoRA 集合 + 参考顺序 + 提示词模板 +（可选）
# 备图，全部由调用方（Neo-Studio）用通用原语组合，引擎不感知。
# 源端判据：face_swap / body_swap 的 workflow.json 与基础多参考编辑逐字节相同（2232B、
# 节点集合一致），差异只在 config.json 的 `loras` 与 `default_prompt`；identity_swap 干脆
# 没有 `loras` 字段（走 PE 扩写）。引擎一旦枚举模式，就会开始拒绝它没预设的合法组合。
LORA_STRENGTH_LIMIT = 2.0    # 源端 LoraLoader 的 strength 窗口 [-2, 2]

# 条件塔 / 解码前 DiT 的驻留档（M21 性能政策位，纯装载/驻留政策，不进数值路径）：
# "" = 用家族声明的默认档（`FamilySpec.te_residency` / `FamilySpec.dit_residency`）；
# 其余三档 = 显式要求。会话按显存余量自动降级（vram → cpu → off），**落档**在 metrics 的
# `te_residency` / `dit_residency` 里，声明与实际分离记录
# （政策兑现与否要有证据）。两位共用同一套词表：off / cpu / vram。
RESIDENCY_STAGES = ("", "off", "cpu", "vram")



def lora_entries(lora):
    """LoRA 请求项归一 + 显式校验：`[{"path","strength"}]` -> 同形列表（默认 strength 1.0）。

    核心只校验形状与范围，注入数学在家族 LoRA 件里（`neolab/parts/*/lora.py`）。
    相对路径按候选落绝对（原样 → CWD → 模型根，与 plato_key 同口径）：引擎子进程的
    CWD 不是模型根，裸相对路径在这里认出来，家族件拿到的就是能 is_file 的路径。
    """
    out = []
    for item in lora:
        if not isinstance(item, dict):
            raise EngineError("lora_entry_invalid",
                              f"lora entry must be a {{path, strength}} dict, got {type(item).__name__}")
        unknown = [k for k in item if k not in ("path", "strength")]
        if unknown:
            raise EngineError("lora_field_unknown", f"lora entry has unknown field(s): {sorted(unknown)}")
        path = str(item.get("path", "")).strip()
        if not path:
            raise EngineError("lora_not_found", "lora entry is missing path")
        strength = float(item.get("strength", 1.0))
        if abs(strength) > LORA_STRENGTH_LIMIT:
            raise EngineError("lora_strength_invalid",
                              f"strength={strength} not in [{-LORA_STRENGTH_LIMIT}, {LORA_STRENGTH_LIMIT}]")
        out.append({"path": _resolve_lora_path(path), "strength": strength})
    return out


def _resolve_lora_path(path: str) -> str:
    """相对 LoRA 路径落绝对：原样 → CWD → 模型根，第一个 is_file 的算数。

    都不在就原样回（家族件的 lora_not_found 照旧报调用方给的名字，不编路径）。
    """
    p = Path(path)
    if p.is_absolute():
        return str(p)
    from neolab.core import registry
    for cand in (p, Path.cwd() / p, registry.MODEL_ROOT / p):
        if cand.is_file():
            return str(cand)
    return str(p)


def _apply_default_lora(req, spec):
    """出厂档 LoRA 自动挂：请求不带 lora 时，照家族 `sampling.default_lora` 挂出厂配对。

    API/CLI 与 UI 同口径 —— UI 照 default_lora 预填，引擎对不带 lora 的请求照同一格自动挂，
    两条面不再各挂各的。三条同时成立才挂，缺一不挂（不静默替用户做主）：
      1. `req.lora` 空 —— 无显式意图才代挂；显式给了就原样尊重，引擎不叠。
      2. 家族声明了 `default_lora`（空串 = 没声明；turbo 档家族出厂即少步、无需配）。
      3. 请求不在已加速的步数档上 —— `req.scheduler` 落在家族 `steps_by_scheduler` 表里 =
         该调度自带步数契约（少步蒸馏档，如 adapter / VDN 一类）；蒸馏档自带步数与配对，
         再叠出厂 LoRA 是口径外（用户口径：步数已加速则不能加）。
    路径：`default_lora` 是模型根相对路径（含目录）→ `registry.MODEL_ROOT / dl` 绝对路径
    （LoRA 注入按原样读文件，不做二次解析）。
    """
    if req.lora:
        return
    default_lora = str(getattr(spec.sampling, "default_lora", "") or "").strip()
    if not default_lora:
        return
    if req.scheduler in spec.sampling.steps_by_scheduler:
        return
    from neolab.core import registry
    req.lora = [{"path": str(registry.MODEL_ROOT / default_lora), "strength": 1.0}]


def _from_dict(cls, d):
    """JSON -> 请求：未知字段显式失败（不静默丢字段），prompt 必填。"""
    known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
    unknown = [k for k in d if k not in cls.__dataclass_fields__]
    if unknown:
        raise EngineError("request_field_unknown", f"unknown request field(s): {sorted(unknown)}")
    if not str(known.get("prompt", "")).strip():
        raise EngineError("request_invalid", "prompt must not be empty")
    return cls(**known)


@dataclass
class GenerateRequest:
    prompt: str
    family: str = "auto"          # auto = 由权重 header 反解
    negative: str = ""
    width: int = 1024
    height: int = 576
    seed: int = 0
    steps: int = 25
    cfg: float = 1.0
    sampler: str = "euler"
    scheduler: str = "simple"
    shift: float | None = None    # None = 用家族出厂 shift
    models: dict = field(default_factory=dict)   # role -> 相对文件名（相对 F:\models）
    refs: list = field(default_factory=list)      # 参考图路径（a4 的多参考口径）
    ref_method: str = "index_timestep_zero"
    ref_resolution: int = 1024
    lora: list = field(default_factory=list)      # [{"path":..., "strength":1.0}]，通用注入表
    out_prefix: str = "neolab"
    # 显式产物文件名（2026-12-23 用户口径）：空 = 引擎默认名（{prefix}_{family}_{几何}_{seed}_{时间戳}）；
    # 只收纯文件名（check_out_name 执法），被占撞名递增——永不覆盖。
    out_name: str = ""
    # 首步双前向自检（M6 的自证开关）：M21 起出厂**关**（默认关）。
    # 既往默认开 = 每一步出图都为自检多跑一次 DiT 前向（首步 2x 计算），是"引擎比 ComfyUI 慢"
    # 的账面成本之一。关掉不改任何数值路径（`first_step_bitwise` 只是不再自检，轨迹逐位不变）；
    # 需要自证的脚本与测试显式传 `check_determinism=True`。
    check_determinism: bool = False
    attn: str = ""              # 注意力实现：合法值在家族 attn_modes 里（核心不写词表）；空 = 家族首个可用档
    quant: str = "int8"         # DiT 装载档：合法值在家族 quant_formats 里（核心不写词表）
    # 条件塔驻留档（M21 性能，纯政策位、不改数值）："" = 用家族声明的默认档；
    # "off" = 编完即卸（既往行为）/ "cpu" = 落 CPU 常驻 / "vram" = 留在卡上。
    # 会话按余量自动降级，落档进 `metrics.te_residency`（响应 JSON / 作业快照）。
    residency: str = ""
    # 解码前 DiT 的落档（M21 批次 3，纯政策位、不改数值）："" = 用家族声明的默认档；
    # "off" = 解码前卸掉（既往行为，下一发重读磁盘）/ "cpu" = 落 CPU 常驻（下一发 pinned 升回）/
    # "vram" = 留卡上（零搬运，解码期显存不腾；是否划算按该族解码峰值自己量）。落档进 metrics 的
    # `dit_residency`。
    dit_residency: str = ""
    # TeaCache 步间缓存（可移植 sampler 封装，机制在 core/sampler.py）："off" = 跑满步
    # （数值路径逐位同既往）/ "tea" = 输入侧潜变量距离累积跳步、命中复用上一速度场。合法档在
    # 家族 step_cache_modes；threshold=0 = 落家族 step_cache_default_threshold（需开窗标定）。
    step_cache: str = "off"
    step_cache_threshold: float = 0.0


    def to_dict(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d):
        return _from_dict(cls, d)


@dataclass
class VideoRequest:
    """视频请求（M7）：t2va + 首尾帧锚点。字段契约一次定死，M8 全参考只加能力位不改字段。"""
    prompt: str
    family: str = "auto"
    negative: str = ""
    width: int = 480
    height: int = 256
    frames: int = 22              # 解码帧数（帧网格口径见 LatentSpec.video_grid）
    fps: int = 24                 # 出厂帧率由家族声明给；核心只写进容器，不改采样
    seed: int = 0
    # 视频出厂步数默认 20：8 步只对少步蒸馏档（turbo 权重）或加 LoRA 的跑法成立，
    # 常规权重 8 步会明显欠步（画面与提示词对不上）。家族声明的 sampling.default_steps
    # 是 UI 出厂档（随 manifest 透出）；这一格管的是请求不填步数时的引擎默认。
    steps: int = 20
    cfg: float = 1.0              # guidance 蒸馏权重：官方无负向分支，cfg 必须落在家族窗口
    sampler: str = "euler"
    scheduler: str = "simple"
    shift: float | None = None    # None = 家族 video_sampling.shift_video
    models: dict = field(default_factory=dict)
    lora: list = field(default_factory=list)
    out_prefix: str = "engine"
    # 显式产物文件名（口径与出图请求同一条，见 GenerateRequest.out_name / check_out_name）。
    out_name: str = ""
    # 首步双前向自检：出厂关（口径与出图请求同一条，见 GenerateRequest.check_determinism）
    check_determinism: bool = False
    quant: str = "int8"           # int8 / bf16（DiT 装载档，家族 quant_formats 验收）
    attn: str = ""                # 注意力实现：合法值在家族 attn_modes 里（核心不写词表）；
                                  # 空 = 家族首个可用档（validate 前落值，与出图同一条词表口径）
    tae: bool = False             # 预览解码（跳过视频 VAE）；需家族验收 tae_preview
    upscale: float = 0.0          # latent 空间上采样倍数（0 = 不升）
    audio: bool = True            # 家族出音轨（双流）；False 需要家族支持静音出流
    # ---- 参考面（M7 只接锚点；全参考 = M8，字段先定契约）----
    first_frame: str = ""         # 首帧锚点（i2v / fl2v）
    last_frame: str = ""          # 尾帧锚点（l2v / fl2v）
    keyframe_noise: float = 0.999  # 锚点噪声档（官方钉 t=0.999；随快照落盘）
    ref_images: list = field(default_factory=list)   # 有序参考图（<=9）
    ref_videos: list = field(default_factory=list)   # 有序参考视频（<=3，第一个即源视频）
    ref_audios: list = field(default_factory=list)   # 有序参考音频（<=3）
    # TeaCache 步间缓存（与出图请求同一条词表/口径，见 GenerateRequest.step_cache）
    step_cache: str = "off"
    step_cache_threshold: float = 0.0
    # Plato Keys donor TE 投影（能力位：家族 capabilities.plato_keys）：标定 key 文件路径。
    # 解析规则住家族（绝对路径 > 模型根相对 > 模型根 plato_keys/ 子目录找裸名）；donor 塔
    # 由 key metadata 记录的文件解析。空 = 生产目标塔（32B TE）。
    plato_key: str = ""
    # 条件塔驻留档（与出图请求同一套词表/口径，见 GenerateRequest.residency）：
    # "" = 家族默认档；"off" = 编完即卸（宿主不常驻，下一发重读磁盘）。
    # 宿主内存是约束时（DiT 整副已占十几 GiB）用这一位把条件塔让出去。
    # 落档进 metrics.te_residency。
    residency: str = ""
    # continuation 链（能力位：家族 capabilities.continuation）：源 = 记录 id（64-hex）
    # 或成片 mp4 路径（引擎算媒体包哈希得 id）。空 = 常规作业。链限制（≤8 段 / <10s 段
    # ≤4 段）住调用方（D8），引擎只管单段续接；尾部几何/钉扎/校验全住家族侧。
    continue_from: str = ""
    # 链标识（Studio 一键链编排）：同一条链的各段共用 —— 进出处与任务账本 request_json，
    # 任务中心据此分组显示链；引擎不解释语义（只透传落账）。
    chain_id: str = ""
    # hide-tail（plan §10.4 Phase 4 相干性件）：多生成 17 帧（一个帧网格单元）再丢尾 ——
    # 段末不让模型「跑飞」；只对 continuation 发有意义（链段头被钉扎，尾是自由发挥区）。
    # 采样按 frames+17 走，输出与记录尾只取保留区。
    hide_tail: bool = False
    # two-pass 精修（plan .kilo/plans/1797589013243）：首遍半画布 -> 2x latent 上采样 ->
    # 重噪 -> N 步精修 @目标画布。能力位 capabilities.two_pass；路线细则（画布 %64、
    # scheduler/steps、参考面互斥）住家族 _check_two_pass_route，核心只查能力位。
    two_pass: bool = False

    def to_dict(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d):
        return _from_dict(cls, d)


# 批量上限（视频批：一作业承载 N 发；超出拆批不囤队列——与宿主 BATCH_SHOTS_MAX 同口径）。
BATCH_SHOTS_MAX = 8


@dataclass
class BatchVideoRequest(VideoRequest):
    """批量视频请求：`prompts[]` 替代单发 `prompt`，其余位与 VideoRequest 逐字同形。

    一作业承载 N 发（1..8）：共享参数（family / models / quant / attn / lora / 几何 / frames /
    参考面）全批一致——这些位进会话缓存键（`session.cache_key`），差一条整会话逐出重读；
    `prompts[]` 是唯一逐发变化位。`seeds[]` 可选（长度 = prompts 数），缺省全批用 `seed`。

    **逐段首尾帧**（故事板：上一段尾帧 ≈ 下一段首帧，或每段各自关键帧）：`first_frames[]` /
    `last_frames[]` 可选（长度 = prompts 数），给了则逐发取用（空串 = 该发无此锚点）；
    缺省全批用共享 `first_frame` / `last_frame`。锚点是媒体路径、不进会话缓存键（不逐出），
    逐段锚点各自进该发条件编码与家族条件缓存键（磁盘 embeds / 会话条件缓存）。

    **逐段参考面**：`ref_images` / `ref_videos` / `ref_audios` 收 `list[str]`（全批共享，与单发
    同形）或 `list[list[str]]`（逐发组，长度 = prompts 数）。逐发组由 `_shot_request` 逐发取用；
    上限/空判在 `validate_video` 逐组查。参考同样不进会话缓存键。

    `prompt` 与 `prompts` 互斥：给了 `prompts` 时 `prompt` 必须为空（显式拒，不静默偏袒）。
    画幅 / 帧数批内一致是调用方纪律（故事板天然如此；几何进条件缓存键与流式余量判据）。
    """
    prompts: list = field(default_factory=list)
    seeds: list = field(default_factory=list)
    first_frames: list = field(default_factory=list)
    last_frames: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, d):
        """JSON -> 批量请求：未知字段显式失败；prompts 必填（1..8 非空）；prompt 与 prompts 互斥；
        seeds / first_frames / last_frames 给则长度必须等于 prompts 数。

        不复用 `_from_dict`：那条强制 prompt 必填，批量模式 prompt 为空、内容由 prompts 承载。
        """
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        unknown = [k for k in d if k not in cls.__dataclass_fields__]
        if unknown:
            raise EngineError("request_field_unknown", f"unknown request field(s): {sorted(unknown)}")
        known.setdefault("prompt", "")
        if str(known.get("prompt", "")).strip():
            raise EngineError("request_invalid",
                              "prompt and prompts are mutually exclusive: batch mode uses prompts[] (drop prompt)")
        prompts = known.get("prompts") or []
        if not isinstance(prompts, list):
            raise EngineError("request_invalid", "prompts must be a list of strings")
        prompts = [str(p).strip() for p in prompts]
        prompts = [p for p in prompts if p != ""]
        if len(prompts) == 0:
            raise EngineError("request_invalid", "prompts must contain at least one non-empty string")
        if len(prompts) > BATCH_SHOTS_MAX:
            raise EngineError("batch_prompts_overflow",
                              f"batch carries at most {BATCH_SHOTS_MAX} shots (got {len(prompts)}): "
                              f"split the batch, do not hoard the queue")
        known["prompts"] = prompts
        seeds = known.get("seeds") or []
        if seeds:
            if not isinstance(seeds, list) or len(seeds) != len(prompts):
                raise EngineError("request_invalid",
                                  f"seeds must be a list with the same length as prompts ({len(prompts)})")
            known["seeds"] = [int(s) for s in seeds]
        # 逐段首尾帧：给了（非空列表）则长度必须等于 prompts 数；空串 = 该发无此锚点。
        # 缺省（空/缺席）= 全批用共享 first_frame / last_frame。
        for fname in ("first_frames", "last_frames"):
            arr = known.get(fname) or []
            if arr:
                if not isinstance(arr, list) or len(arr) != len(prompts):
                    raise EngineError("request_invalid",
                                      f"{fname} must be a list with the same length as prompts ({len(prompts)})")
                known[fname] = [str(p).strip() for p in arr]
        # 逐段参考面：ref_images / ref_videos / ref_audios 收 list[str]（全批共享，与单发同形）
        # 或 list[list[str]]（逐发组，长度 = prompts 数）。判据 = 元素是否 list。逐发组由
        # `_shot_request` 逐发取用；共享组照旧。上限/空判在 validate_video 逐组查（嵌套感知）。
        for fname in ("ref_images", "ref_videos", "ref_audios"):
            arr = known.get(fname) or []
            if arr and isinstance(arr[0], list):
                if len(arr) != len(prompts):
                    raise EngineError("request_invalid",
                                      f"{fname} per-shot groups must have the same length as prompts "
                                      f"({len(prompts)})")
                known[fname] = [[str(p).strip() for p in inner] for inner in arr]
            else:
                known[fname] = [str(p).strip() for p in arr]
        if str(known.get("continue_from", "") or "").strip():
            raise EngineError("capability_unsupported",
                              "batch_video 暂不支持 continue_from Continuation 生成；"
                              "请改用单发 video 作业（故事板记录走 decode 批写侧）")
        return cls(**known)


@dataclass
class BatchImageRequest(GenerateRequest):
    """图像批请求：`prompts[]` 替代单发 `prompt`，其余位与 GenerateRequest 逐字同形。

    一作业承载 N 发（1..8）：共享参数（family / models / quant / attn / lora / 几何）全批一致；
    逐发变化位是 `prompts[]`、可选 `seeds[]`、`refs`（list[str] 全批共享或
    list[list[str]] 逐发组，长度 = prompts 数）。`prompt` 与 `prompts` 互斥。
    """
    prompts: list = field(default_factory=list)
    seeds: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, d):
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        unknown = [k for k in d if k not in cls.__dataclass_fields__]
        if unknown:
            raise EngineError("request_field_unknown", f"unknown request field(s): {sorted(unknown)}")
        known.setdefault("prompt", "")
        if str(known.get("prompt", "")).strip():
            raise EngineError("request_invalid",
                              "prompt and prompts are mutually exclusive: batch mode uses prompts[]")
        prompts = known.get("prompts") or []
        if not isinstance(prompts, list):
            raise EngineError("request_invalid", "prompts must be a list of strings")
        prompts = [str(p).strip() for p in prompts]
        prompts = [p for p in prompts if p != ""]
        if not prompts:
            raise EngineError("request_invalid", "prompts must contain at least one non-empty string")
        if len(prompts) > BATCH_SHOTS_MAX:
            raise EngineError("batch_prompts_overflow",
                              f"batch carries at most {BATCH_SHOTS_MAX} shots (got {len(prompts)})")
        known["prompts"] = prompts
        seeds = known.get("seeds") or []
        if seeds:
            if not isinstance(seeds, list) or len(seeds) != len(prompts):
                raise EngineError("request_invalid",
                                  f"seeds must be a list with the same length as prompts ({len(prompts)})")
            known["seeds"] = [int(s) for s in seeds]
        refs = known.get("refs") or []
        if refs and isinstance(refs[0], list):
            if len(refs) != len(prompts):
                raise EngineError("request_invalid",
                                  f"refs per-shot groups must have the same length as prompts ({len(prompts)})")
            known["refs"] = [[str(p).strip() for p in inner] for inner in refs]
        else:
            known["refs"] = [str(p).strip() for p in refs]
        return cls(**known)


@dataclass
class PreloadRequest:
    """预装载请求（常驻会话预热，`POST /engine/session/load`）：家族必填，其余是可选覆盖位。

    精简契约：预装载只做「把家族权重装进常驻会话」，不出图 —— 不吃 prompt / 尺寸 / 步数。
    `models` / `quant` / `attn` 与生成请求同词表同口径；缺省位由 api 侧落家族出厂档 /
    首个合法注意力档（解析后回写进作业请求，执行体重解析逐位一致）。
    `family="auto"` 照生成请求的口径：要靠 `models` 给出 DiT 权重路径供 header 反解家族
    （`registry.family_of_request` 的同一条路）。
    """
    family: str = ""
    models: dict = field(default_factory=dict)
    quant: str = ""
    attn: str = ""

    @property
    def steps(self):
        """作业快照同形位：预装载没有步数概念（快照的 steps 恒 0，队列与快照结构不变）。"""
        return 0

    def to_dict(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d):
        """JSON -> 请求：未知字段显式失败（与生成请求同一条哲学）；家族必填。

        不复用 `_from_dict`：那条强制 prompt 必填，预装载没有 prompt 这一说。
        """
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        unknown = [k for k in d if k not in cls.__dataclass_fields__]
        if unknown:
            raise EngineError("request_field_unknown", f"unknown request field(s): {sorted(unknown)}")
        if not str(known.get("family", "")).strip():
            raise EngineError("request_invalid",
                              "preload requires family (auto families resolve it from model weight paths, see the models field)")
        return cls(**known)


def resolve_step_cache_threshold(req, spec):
    """step_cache 档 + 阈值 -> 采样器消费的阈值（None = 关，跑满步、数值逐位同既往）。

    档位词表执法（在不在家族 step_cache_modes）由 validate / validate_video 做；这里只落阈值：
    请求 step_cache_threshold>0 优先，否则落家族 step_cache_default_threshold；
    要 tea 而两边都给不出 >0 阈值 = 显式拒（不静默跑满步、让 metrics 说谎）。
    """
    mode = str(getattr(req, "step_cache", "off") or "off")
    if mode == "off":
        return None
    req_t = float(getattr(req, "step_cache_threshold", 0.0) or 0.0)
    fam_t = float(getattr(spec, "step_cache_default_threshold", 0.0) or 0.0)
    thresh = req_t if req_t > 0 else fam_t
    if thresh <= 0:
        raise EngineError("step_cache_threshold_invalid",
                          f"step_cache={mode!r} requires a >0 threshold: request step_cache_threshold and family "
                          f"step_cache_default_threshold both give none (threshold is family knowledge, needs window calibration)")
    return thresh


def check_out_name(req):
    """out_name = 显式产物文件名（2026-12-23 用户口径）：只收纯文件名——路径分隔符 /
    遍历 / 绝对路径显式拒（产物永远平铺在产物根下，名字不承载路径语义）；空 = 引擎默认名。"""
    name = str(getattr(req, "out_name", "") or "").strip()
    if name == "":
        return
    if ("/" in name or "\\" in name or ":" in name or name in (".", "..")):
        raise EngineError(
            "request_invalid",
            f"out_name={name!r} must be a plain file name (no path separators / traversal; "
            f"artifacts land flat under the output root)")


def validate(req, spec):
    """请求 + 家族 spec -> 归一化的可执行参数。能力位不足 = 显式失败。"""
    check_out_name(req)
    if spec.media != "image":
        raise EngineError("capability_unsupported",
                          f"{spec.id} is a {spec.media} family; image requests not accepted (video goes to /engine/video/generate)")
    if req.family != "auto" and req.family != spec.id:
        raise EngineError("family_unsupported",
                          f"request family {req.family!r} does not match weight family {spec.id!r}")
    lh, lw = spec.latent.grid(req.height, req.width)
    if not 1 <= req.steps <= 150:
        raise EngineError("request_invalid", f"steps={req.steps} not in 1..150")
    if req.sampler not in spec.sampling.kernels:
        raise EngineError("sampler_unsupported",
                          f"{spec.id} implements kernels {list(spec.sampling.kernels)}, got {req.sampler!r}")
    if req.scheduler not in spec.sampling.schedulers:
        raise EngineError("scheduler_unsupported",
                          f"{spec.id} implements schedulers {list(spec.sampling.schedulers)}, got {req.scheduler!r}")
    if not req.attn:                     # 空 = 家族首个可用档（显式给定的档原样验收）
        req.attn = default_attn_for(spec)
    if req.attn not in spec.attn_modes:
        raise EngineError("attn_unsupported",
                          f"{spec.id} certified attn modes {list(spec.attn_modes)}, got {req.attn!r}")
    if req.quant not in spec.quant_formats:
        raise EngineError("quant_unsupported",
                          f"{spec.id} certified quant formats {list(spec.quant_formats)}, got {req.quant!r}")
    if req.residency not in RESIDENCY_STAGES:
        raise EngineError("residency_unsupported",
                          f"residency valid values {list(RESIDENCY_STAGES)} (empty = family default), "
                          f"got {req.residency!r}")
    # 解码前 DiT 的落档与条件塔同一套词表：越表显式失败（不静默当"没写"）
    if getattr(req, "dit_residency", "") not in RESIDENCY_STAGES:
        raise EngineError("residency_unsupported",
                          f"dit_residency valid values {list(RESIDENCY_STAGES)}"
                          f" (empty = family default), got {req.dit_residency!r}")
    if req.step_cache not in spec.step_cache_modes:
        raise EngineError("step_cache_unsupported",
                          f"{spec.id} certified step_cache modes {list(spec.step_cache_modes)}, "
                          f"got {req.step_cache!r}")
    if float(req.step_cache_threshold) < 0:
        raise EngineError("request_invalid",
                          f"step_cache_threshold={req.step_cache_threshold} must not be negative (0 = family default)")
    shift = spec.sampling.shift if req.shift is None else float(req.shift)

    if not spec.sampling.cfg_min <= req.cfg <= spec.sampling.cfg_max:
        raise EngineError("cfg_out_of_range",
                          f"cfg={req.cfg} not in [{spec.sampling.cfg_min}, {spec.sampling.cfg_max}]")
    if req.cfg > spec.sampling.cfg_min and not spec.capabilities.negative_cfg:
        raise EngineError("capability_unsupported",
                          f"{spec.id} CFG/negative-prompt capability not certified (cfg>1 requires negative_cfg=True)")
    if req.negative and not spec.capabilities.negative_cfg:
        raise EngineError("capability_unsupported",
                          f"{spec.id} negative_cfg capability not certified")
    if req.refs:
        if not spec.capabilities.edit_multi_ref:
            raise EngineError("capability_unsupported",
                              f"{spec.id} multi-reference editing not certified (edit_multi_ref)")
        for p in req.refs:
            if not str(p).strip():
                raise EngineError("request_invalid", "reference image path is empty")
    _apply_default_lora(req, spec)
    if req.lora and not spec.capabilities.lora:
        raise EngineError("capability_unsupported",
                          f"{spec.id} LoRA injection not certified")
    loras = lora_entries(req.lora)
    for node in UNSUPPORTED_NODES:
        pass  # 翻译表在 Neo-Studio 侧查；这里只作为 manifest 的清单出口
    return {"req": req, "spec": spec, "shift": shift, "grid": (lh, lw),
            "tokens": spec.latent.tokens(req.height, req.width), "lora": loras,
            "quant": req.quant, "attn": req.attn,
            "step_cache_threshold": resolve_step_cache_threshold(req, spec)}


def resolve_family(req, header_keys):
    """`family="auto"`：用权重 header 的根键签名认家族；显式指定则直接取 spec。"""
    if req.family == "auto":
        from neolab.families.base import detect_family
        return detect_family(header_keys)
    return get_family(req.family)


# 生产侧参考面上限（视频生成口径：参考图 <=9 / 参考视频 <=3 / 参考音频 <=3）。
REF_LIMITS = {"ref_images": 9, "ref_videos": 3, "ref_audios": 3}


def validate_video(req, spec):
    """视频请求 + 家族 spec -> 归一化可执行参数。能力位不足 = 显式失败，绝不静默降级。

    三条硬口径：
      1 CFG：guidance 蒸馏权重官方无负向分支，cfg 必须落在家族窗口（家族 cfg 范围声明）；
      2 参考面拆两条能力位——首尾帧锚点 `keyframe_anchors`（M7）与全参考 `references`（M8），
         请求带锚点/参考而家族没验收 = `capability_unsupported`，不静默丢参考；
      3 帧网格/时长窗由家族 `video_sampling` 给，越界 = `frames_invalid`。
    """
    check_out_name(req)
    if spec.media != "video":
        raise EngineError("capability_unsupported",
                          f"{spec.id} is a {spec.media} family; video requests not accepted (image goes to /engine/image/generate)")
    if not spec.capabilities.video:
        raise EngineError("capability_unsupported", f"{spec.id} video generation not certified (video=False)")
    if not spec.video_sampling:
        raise EngineError("capability_unsupported",
                          f"{spec.id} declares video=True but provides no video_sampling spec")
    if req.family != "auto" and req.family != spec.id:
        raise EngineError("family_unsupported",
                          f"request family {req.family!r} does not match weight family {spec.id!r}")
    vs = spec.video_sampling
    if not 1 <= req.steps <= 150:
        raise EngineError("request_invalid", f"steps={req.steps} not in 1..150")
    if req.sampler not in spec.sampling.kernels:
        raise EngineError("sampler_unsupported",
                          f"{spec.id} implements kernels {list(spec.sampling.kernels)}, got {req.sampler!r}")
    if req.scheduler not in spec.sampling.schedulers:
        raise EngineError("scheduler_unsupported",
                          f"{spec.id} implements schedulers {list(spec.sampling.schedulers)}, got {req.scheduler!r}")
    if req.quant not in spec.quant_formats:
        raise EngineError("quant_unsupported",
                          f"{spec.id} certified quant formats {list(spec.quant_formats)}, got {req.quant!r}")
    if not req.attn:                     # 空 = 家族首个可用档（显式给定的档原样验收）
        req.attn = default_attn_for(spec)
    if req.attn not in spec.attn_modes:
        raise EngineError("attn_unsupported",
                          f"{spec.id} certified attn modes {list(spec.attn_modes)}, got {req.attn!r}")
    if req.step_cache not in spec.step_cache_modes:
        raise EngineError("step_cache_unsupported",
                          f"{spec.id} certified step_cache modes {list(spec.step_cache_modes)}, "
                          f"got {req.step_cache!r}")
    if float(req.step_cache_threshold) < 0:
        raise EngineError("request_invalid",
                          f"step_cache_threshold={req.step_cache_threshold} must not be negative (0 = family default)")
    if str(getattr(req, "plato_key", "") or "").strip() and not spec.capabilities.plato_keys:
        raise EngineError("plato_unsupported",
                          f"{spec.id} plato_key not certified (donor TE projection calibration key; capability = "
                          f"capabilities.plato_keys; vocab/mechanism/ledger live on the family side)")
    shift = float(req.shift) if req.shift is not None else float(vs.get("shift_video",
                                                                        spec.sampling.shift))
    shift_audio = float(vs.get("shift_audio", shift))
    if not spec.sampling.cfg_min <= req.cfg <= spec.sampling.cfg_max:
        raise EngineError("cfg_out_of_range",
                          f"cfg={req.cfg} not in [{spec.sampling.cfg_min}, {spec.sampling.cfg_max}]"
                          f" ({spec.id} is guidance-distilled weights, no official CFG/negative branch)")
    if req.negative and not spec.capabilities.negative_cfg:
        raise EngineError("capability_unsupported",
                          f"{spec.id} negative_cfg capability not certified (no official negative branch, one forward per step)")
    lt, lh, lw = spec.latent.video_grid(req.frames, req.height, req.width)
    fmin, fmax = int(vs.get("frames_min", 1)), int(vs.get("frames_max", 10 ** 9))
    if not fmin <= req.frames <= fmax:
        raise EngineError("frames_invalid",
                          f"frames={req.frames} not in {spec.id}'s duration window {fmin}..{fmax}"
                          f" ({vs.get('duration_seconds', '')})")
    if not 1 <= int(req.fps) <= 240:
        raise EngineError("request_invalid", f"fps={req.fps} not in 1..240")
    if not 0.0 <= float(req.keyframe_noise) <= 1.0:
        raise EngineError("request_invalid",
                          f"keyframe_noise={req.keyframe_noise} not in 0..1 (official value 0.999)")
    anchors = tuple(a for a, p in (("first", req.first_frame), ("last", req.last_frame))
                    if str(p).strip())
    if anchors and not spec.capabilities.keyframe_anchors:
        raise EngineError("capability_unsupported",
                          f"{spec.id} keyframe anchors not certified (keyframe_anchors), got {list(anchors)}")
    # 参考面：共享（list[str]）或逐发嵌套（list[list[str]]，批量）。嵌套逐组查空与上限——
    # 批级预校验按组判，逐发上限不拿发数顶替；共享照旧直接查。
    refs = {k: list(getattr(req, k) or []) for k in REF_LIMITS}
    for k, items in refs.items():
        nested = bool(items) and isinstance(items[0], list)
        groups = items if nested else [items]
        for group in groups:
            for p in group:
                if not str(p).strip():
                    raise EngineError("request_invalid", f"{k} path is empty")
            if len(group) > REF_LIMITS[k]:
                raise EngineError("refs_limit",
                                  f"{k} allows at most {REF_LIMITS[k]}"
                                  f"{' per shot' if nested else ''}, got {len(group)}")
    if any(items for items in refs.values()) and not spec.capabilities.references:
        raise EngineError("capability_unsupported",
                          f"{spec.id} full-reference input not certified (references; "
                          f"requires DiT weights with conditional projection slots + TE visual tower)")
    for key in REF_LIMITS:
        if refs[key] and not getattr(spec.capabilities, key):
            raise EngineError("capability_unsupported",
                              f"{spec.id} {key} reference not certified (got {len(refs[key])})")
    if req.tae and not spec.capabilities.tae_preview:
        raise EngineError("capability_unsupported", f"{spec.id} TAE preview decode not certified")
    if float(req.upscale) < 0:
        raise EngineError("request_invalid", f"upscale={req.upscale} must not be negative (0 = no upscale)")
    if float(req.upscale) > 0 and not spec.capabilities.latent_upscale:
        raise EngineError("capability_unsupported", f"{spec.id} latent upscale not certified (latent_upscale)")
    if bool(getattr(req, "two_pass", False)) and not spec.capabilities.two_pass:
        raise EngineError("capability_unsupported",
                          f"{spec.id} two-pass refine not certified (capability = "
                          f"capabilities.two_pass; route rules live on the family side)")
    if str(getattr(req, "continue_from", "") or "").strip() and not spec.capabilities.continuation:
        raise EngineError("capability_unsupported",
                          f"{spec.id} continuation chain not certified (continue_from; capability = "
                          f"capabilities.continuation; record-store mechanism is family-neutral, tail geometry/"
                          f"pinning live on the family side)")
    _apply_default_lora(req, spec)
    if req.lora and not spec.capabilities.lora:
        raise EngineError("capability_unsupported", f"{spec.id} LoRA injection not certified")
    if req.audio and not spec.capabilities.audio:
        raise EngineError("capability_unsupported",
                          f"{spec.id} produces no audio track (audio=False); audio=True requested")
    if not req.audio and spec.capabilities.audio:
        raise EngineError("capability_unsupported",
                          f"{spec.id} is a dual-stream family; audio track always produced (audio=False is meaningless)")
    # 条件塔驻留档与出图请求同一套词表（"" = 家族默认）。越表显式失败，不静默当"没写"。
    if req.residency not in RESIDENCY_STAGES:
        raise EngineError("residency_unsupported",
                          f"residency valid values {list(RESIDENCY_STAGES)} (empty = family default), "
                          f"got {req.residency!r}")
    video_tokens = lt * lh * lw // spec.latent.patch ** 2
    v = {"req": req, "spec": spec, "shift": shift, "shift_audio": shift_audio,
         "grid": (lt, lh, lw), "tokens": video_tokens,
         "decoded_frames": spec.latent.video_frames(lt), "fps": int(req.fps),
         "anchors": anchors, "keyframe_noise": float(req.keyframe_noise),
         "refs": refs, "step_cache_threshold": resolve_step_cache_threshold(req, spec)}
    # 家族级配对校验（adapter ⇔ scheduler ⇔ steps ⇔ 基座架构档）：规则住家族声明，
    # 核心只保证在装载前调用——拒绝不白装权重。
    validate = getattr(spec, "validate_request", None)
    if validate is not None:
        validate(req, v)
    return v
