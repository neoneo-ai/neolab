"""能力闸门：把引擎 manifest 的能力位翻成前端唯一可读的开关表。

口径（`docs/migration-plan.md` 第 4 节）：
1. 前端只读 `/studio/info` 的 `caps` **这一张表**，各页不各自判断能力位。
2. 能力位为假的功能**不出控件**，并在 `notes` 里写明原因 —— 不给用户一个只会报错的按钮
   （源端 `AGENTS.md` 产品不变量）。
3. 引擎能力位（`manifest.families[].capabilities`）是**权威来源**，本项目只在其上叠加
   「这条腿在 Neo-Studio 里到底做没做」的落地开关（`FEATURES`），不覆盖引擎的 False。

引擎侧的拒绝口径（`neo-engine-lab/src/neolab/engine/schema.py`）：带 `refs` 而家族无
`edit_multi_ref`、带 `lora` 而无 `lora`、带 `negative`/`cfg>1` 而无 `negative_cfg`、带锚点
或参考而家族无对应位 —— 全是 `capability_unsupported` 显式拒绝。闸门的作用就是让这几种
请求**在前端根本发不出去**。

M14 加的一张表：`loras`（扩图 / 换头 / 换身三发要的 LoRA 文件）。源端把 LoRA 钉在技能 config 里，
目标端没有技能层，LoRA 路径与强度由 `LORA_PRESETS` 给；探测只读 `<模型根>/loras/` 的磁盘，
`features.outpaint` 就跟着扩图那颗 LoRA 在不在盘上翻。
"""
from __future__ import annotations

from pathlib import Path

CAPS_VERSION = 2

# 视频帧数网格：H3 的时间切片是 17n+5（22 / 39 / 56 / 73 …），越格引擎直接拒。
FRAMES_GRID_N = 17
FRAMES_GRID_OFFSET = 5
FRAMES_GRID_NOTE = "17n+5"

# 本项目落地开关：引擎能力位**之外**的「这条腿在 Neo-Studio 里做没做」。
# 只用于把「引擎支持但我们还没接」与「引擎就不支持」分开表述，不把 False 翻成 True。
FEATURES = {
    "outpaint": False,      # 运行时按扩图 LoRA 在不在盘上填（probe_loras，M14）
    "mask_edit": False,     # 引擎 mask_edit 全家族 False
    "controlnet": False,    # 引擎 controlnet 全家族 False
    "sam3": False,          # SAM3 分割服务未迁（源端 studio/sam3_seg.py）：删除走遮罩那条腿
    "pose_3d": False,       # 运行时按姿势包在不在填（pose.is_installed()，两级落点都缺就是 False）
    "llm": False,           # 运行时按 key 可用性填
    "ffmpeg": False,        # 运行时按本机 ffmpeg 可用性填（视频预览小片 / 首帧封面）
    # 任务中心的持久历史（M16）：引擎队列是进程内存的，历史由 Neo-Studio 落一份 SQLite
    # （task_center.py，照参考端 studio/task_center.py）。这一位为真 = `/studio/tasks` 读得到。
    "task_history": True,
}

# 引擎能力位里前端要读的那几项：缺项按 False 处理（旧版 manifest 少字段也不崩）。
IMAGE_CAP_KEYS = ("t2i", "edit_multi_ref", "negative_cfg", "lora", "tae_preview")
VIDEO_CAP_KEYS = ("video", "t2va", "keyframe_anchors", "references", "ref_images",
                  "ref_videos", "ref_audios", "lora", "latent_upscale", "tae_preview")

DEFAULT_REF_LIMITS = {"images": 9, "videos": 3, "audios": 3}

# 编辑页要 LoRA 文件才发得出去的那几发（M14）。逐字照源端三张 preset 技能 config.json 的
# `loras`（data/skills/presets/qwen_image_21_{outpaint,face_swap,body_swap}/config.json）：
# 强度都是 1，路径是相对 `<模型根>/loras/` 的相对名。源端把 LoRA 钉在技能里，目标端没有技能层
# —— LoRA 与强度由这张表给，前端按 `caps.loras[mode]` 注入请求体（引擎 `lora` 字段）。
# 源端 `qwen_image_21_face_swap` 吃的就是「换头」那颗 LoRA（prompt 写的是换头），
# 盘上没有独立的换脸 LoRA：这里只列 换头 / 换身，不自创第三发。
LORA_PRESETS = (
    {"id": "outpaint", "mode": "outpaint", "label": "扩图",
     "path": "QwenImage2.1/qwen-image-2.1-outpaint-v2.safetensors", "strength": 1.0},
    {"id": "head_swap", "mode": "head_swap", "label": "换头",
     "path": "QwenImage2.1/Qwen21-换头bfs_head_v1.1_qwen_2.1.safetensors", "strength": 1.0},
    {"id": "body_swap", "mode": "body_swap", "label": "换身",
     "path": "QwenImage2.1/Qwen21-换身bfs_body_swap_v1.0_qwen_2.1.safetensors", "strength": 1.0},
)


def probe_loras(model_root) -> dict:
    """逐张探测 LoRA 在不在盘上：`<model_root>/loras/<preset.path>`。

    纯本地探测，不发网络请求。模型根没挂 / 目录不存在 → 全部不在（available=False），
    前端据此不出控件并在 notes 里点名缺的是哪几个文件——不给用户一个只会报错的按钮。
    `abs_path` 只在文件真在盘上时给：引擎吃的是绝对路径，给一条不存在的路径就是吃一次显式拒。
    `family` = 引擎 `registry.lora_family` 按 header 键签名认出来的那一族（与模型面板筛 LoRA
    用的是同一个签名，不吃目录 / 名称规则）：引擎没起、读不动文件、签名零命中都照空串给 ——
    这一族是编辑页钉家族的根据（LoRA 选错家族 = 内核显式 lora_family_unsupported），
    认不出就是"没有这条根据"，前端落回按能力位挑家族，不猜。
    """
    base = Path(str(model_root)) / "loras" if model_root else None
    out = {}
    for preset in LORA_PRESETS:
        target = base / preset["path"] if base is not None else None
        available = bool(target is not None and target.is_file())
        out[preset["id"]] = {
            "id": preset["id"],
            "mode": preset["mode"],
            "label": preset["label"],
            "path": preset["path"],
            "abs_path": str(target) if available else "",
            "strength": float(preset["strength"]),
            "available": available,
            "family": engine_lora_family(str(target) if available else ""),
        }
    return out


def engine_lora_family(abs_path: str) -> str:
    """问引擎这颗 LoRA 属于哪一族（header 键签名，缓存走引擎自己的家族缓存）。

    引擎侧口径（`neolab/engine/registry.py:111 lora_family`）：零命中 = `lora_family_unsupported`、
    多命中 = `lora_family_ambiguous`，两种都照空串给 —— 这一枚是"没有根据"，不是"某一族"。
    引擎没装（sys.path 里没有 neolab）同样给空串：能力表在离线档也要能答（caps 的既有口径）。
    """
    if not abs_path:
        return ""
    try:
        from neolab.engine import registry
        return str(registry.lora_family(abs_path))
    except Exception:
        return ""


def _caps_of(raw: dict, keys: tuple) -> dict:
    return {key: bool(raw.get(key)) for key in keys}


def frames_for_seconds(seconds) -> int | None:
    """时长（秒）→ 引擎帧数：落在 17n+5 网格上才给值，越格给 None（调用方显式拒绝上屏）。"""
    try:
        fps = 24.0
        frames = int(round(float(seconds) * fps))
    except (TypeError, ValueError):
        return None
    if frames < FRAMES_GRID_OFFSET:
        return None
    if (frames - FRAMES_GRID_OFFSET) % FRAMES_GRID_N:
        return None
    return frames


def seconds_for_frames(frames) -> float | None:
    """帧数 → 时长（秒）：不在网格上给 None。"""
    try:
        value = int(frames)
    except (TypeError, ValueError):
        return None
    if value < FRAMES_GRID_OFFSET or (value - FRAMES_GRID_OFFSET) % FRAMES_GRID_N:
        return None
    return round(value / 24.0, 3)


def build(manifest: dict | None, llm_ready: bool = False) -> dict:
    """能力表：引擎就绪时逐家族照抄能力位，未就绪时给显式空表（前端据此整页自述不可用）。"""
    features = dict(FEATURES)
    features["llm"] = bool(llm_ready)
    # 本机 ffmpeg：预览小片与首帧封面全靠它（PATH 上那份或 imageio-ffmpeg 自带的二进制）。
    # 运行时探测、软依赖：探测不到就是 False，前端据此不铺预览位，卡片落静封面。
    from neostudio import preview

    features["ffmpeg"] = preview.ffmpeg_available()
    # 3D 姿势页：闸门是「随包/数据根里有没有那份 three.js 产物」，纯本地探测，不发网络请求。
    # 缺包时姿势页自己出安装指引（参考端同口径），能力表这里只把这件事报给设置页与 /studio/info。
    from neostudio import pose as pose_mod

    features["pose_3d"] = pose_mod.is_installed()
    # LoRA 三发（扩图 / 换头 / 换身，M14）：探测的是模型根里那三个文件在不在，与引擎就绪无关——
    # 引擎没起来时也要能告诉用户「LoRA 齐了，缺的是引擎」，引擎起来而 LoRA 缺了则要能点名缺哪个。
    from neostudio import paths

    model_root = paths.model_root()
    loras = probe_loras(model_root)
    features["outpaint"] = bool(loras["outpaint"]["available"])

    if not manifest:
        return {
            "version": CAPS_VERSION,
            "engine_ready": False,
            "image_families": {},
            "video_families": {},
            "frames_grid": FRAMES_GRID_NOTE,
            "ref_limits": dict(DEFAULT_REF_LIMITS),
            "features": features,
            "loras": loras,
            "notes": ["引擎未就绪：生成类页面全部自述不可用，不出控件。"] + _lora_notes(loras, model_root),
        }

    families = manifest.get("families") or {}
    image_families, video_families = {}, {}
    for family_id, spec in sorted(families.items()):
        caps = _caps_of((spec or {}).get("capabilities") or {}, IMAGE_CAP_KEYS + VIDEO_CAP_KEYS)
        entry = {"display": (spec or {}).get("display") or family_id,
                 "media": (spec or {}).get("media") or "image",
                 "caps": caps}
        if entry["media"] == "video":
            video_families[family_id] = entry
        else:
            image_families[family_id] = entry

    ref_limits = {**DEFAULT_REF_LIMITS,
                  **{k: v for k, v in (manifest.get("ref_limits") or {}).items()
                     if k in DEFAULT_REF_LIMITS}}

    return {
        "version": CAPS_VERSION,
        "engine_ready": True,
        "engine_version": manifest.get("version") or "",
        "image_families": image_families,
        "video_families": video_families,
        "frames_grid": FRAMES_GRID_NOTE,
        "frames_grid_note": f"帧数必须落在 {FRAMES_GRID_NOTE} 网格上（24fps）",
        "ref_limits": ref_limits,
        "nodes_unsupported": list(manifest.get("nodes_unsupported") or []),
        "features": features,
        "loras": loras,
        "notes": _notes(image_families, video_families, features, loras, model_root),
    }


def _lora_notes(loras: dict, model_root) -> list:
    """缺 LoRA 文件时的自述：点名缺的是哪几颗、该放进哪。引擎在不在都照说（探测与引擎无关）。"""
    missing = [v["path"] for v in loras.values() if not v["available"]]
    if not missing:
        return []
    where = Path(str(model_root)) / "loras" if model_root else Path("设置 → 模型根 / loras")
    return [(f"扩图 / 换头 / 换身这三发要 LoRA 文件，本机缺：{'、'.join(missing)}"
             f"（放进 {where} 下即出控件）。")]


def _notes(image_families: dict, video_families: dict, features: dict,
           loras: dict | None = None, model_root=None) -> list:
    """不可用功能的自述：每条说清「哪一发没了」与「为什么」，页面原样显示。"""
    notes = []
    loras = loras or {}
    lora_families = [fid for fid, entry in {**image_families, **video_families}.items()
                     if entry["caps"].get("lora")]
    if not any(entry["caps"].get("lora") for entry in image_families.values()):
        notes.append("出图家族未验收 LoRA 注入能力：扩图 / 换头 / 换身三发不出控件"
                     "（引擎 capability_unsupported）。"
                     + (f"已验收 LoRA 的家族：{', '.join(lora_families)}（视频）。"
                        if lora_families else ""))
    notes.extend(_lora_notes(loras, model_root))
    if not any(entry["caps"].get("edit_multi_ref") for entry in image_families.values()):
        notes.append("出图家族未验收多图编辑：编辑页全部模式不出控件。")
    if not features["mask_edit"]:
        notes.append("引擎无 mask_edit 能力位：局部重绘与删除走「遮罩当第二张参考图」这条腿，"
                     "不是 VAE 局部去噪。")
    if not features["sam3"]:
        notes.append("SAM3 分割服务未迁：删除模式不铺点选分割，要删的自己涂抹出来。")
    if not features["controlnet"]:
        notes.append("引擎无 controlnet 能力位：姿势走「控制图当第二张参考图」这条腿。")
    if not video_families:
        notes.append("引擎无视频家族：导演页与出视频页自述不可用。")
    elif not any(entry["caps"].get("keyframe_anchors") for entry in video_families.values()):
        notes.append("视频家族未验收首/尾帧锚点：导演页首尾帧控件不出。")
    if not features["llm"]:
        notes.append("未配置 LLM 密钥：提示词增强 / 图片反推 / 画布的增强·反推·故事板三条链自述"
                     "不可用，不出按钮（设置 → 模型（LLM）里填接口地址与密钥）。")
    if not features.get("ffmpeg"):
        notes.append("本机没有 ffmpeg（PATH 上那份与 imageio-ffmpeg 自带的都没有）：视频卡不出"
                     "预览小片与首帧封面，卡片落一片静封面。")
    if not features.get("pose_3d"):
        notes.append("本机没有 3D 姿势包（随包 pose/dist 与数据根 data/pose/dist 两级都缺）："
                     "姿势页只出安装指引，画布与导出控件都不出。")
    return notes
