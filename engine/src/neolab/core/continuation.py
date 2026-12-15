"""continuation 记录 store（plan §10.4 Phase 1；借 FreeVideo `continuation_store.py` 骨架）。

记录 = 一段产出的**尾部**潜变量 + geometry/clock/identity 元数据，内容寻址
（record id = 媒体包哈希，`media/refs.py:media_package_id`）：成片改名/移动/remux 保 id、
重编码失效。store 只认张量 + metadata + 身份骨架（R1）：尾部几何/时钟/overlap 常量由
家族侧供给，本模块只做结构与自洽校验。

纪律（与 FreeVideo 同口径）：
  · fp16 打包 + 逐键最大绝对误差落 metadata（`storage_max_abs_error`）——打包代价显式落账；
  · 非有限值 = 拒存（显式失败 `continuation_invalid`，不静默丢）；
  · 原子写（temp + `os.replace`）；单记录上限 64 MiB；
  · LRU 逐出 keep 64（按 mtime）；load 成功 touch mtime（retention 跟随成功使用）；
  · 读侧失败一律 None（fail-closed：调用方显式走 tail 兜底，不抛）。
"""
import json
import os
import re
from pathlib import Path

import torch

from neolab.families.base import EngineError

RECORD_VERSION = 1
MAX_RECORD_BYTES = 64 * 1024 * 1024
PRUNE_KEEP = 64
_ID_RE = re.compile(r"[0-9a-f]{64}")
_META_KEY = "neolab_continuation"


def continuation_root(root=None):
    """记录 store 根目录：显式参数 > `NEO_CONTINUATION_ROOT` > `NEO_ENGINE_CACHE` 文件的
    同级目录（`continuations/`，与 registry 签名缓存同一「一个数据根装下一切」口径）；
    未设 env 时随 registry 默认值的父目录（reports/）。调用期读 env（测试可注入）。"""
    if root is not None:
        return Path(root)
    override = os.environ.get("NEO_CONTINUATION_ROOT")
    if override:
        return Path(override)
    cache = os.environ.get("NEO_ENGINE_CACHE") or "reports/engine_model_families.json"
    return Path(cache).parent / "continuations"


def save_record(record_id, tensors, metadata, root=None):
    """存一条 continuation 记录，返回记录路径。

    显式拒（`continuation_invalid`）：id 非 64 位 hex / 无张量 / 张量非浮点·空·含非有限值 /
    metadata 不可 JSON 序列化 / 超过 `MAX_RECORD_BYTES`。输入 fp32/bf16 打包成 fp16，
    逐键最大绝对误差落 `metadata["storage_max_abs_error"]`。写完跑一次 LRU 逐出。
    """
    record_id = str(record_id)
    if not _ID_RE.fullmatch(record_id):
        raise EngineError("continuation_invalid",
                          f"continuation 记录 id 非法（须 64 位 hex）：{record_id!r}")
    if not tensors:
        raise EngineError("continuation_invalid", "continuation 记录没有张量")
    packed, errors = {}, {}
    for key, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            raise EngineError("continuation_invalid", f"continuation 张量 {key} 不是浮点张量")
        if tensor.numel() == 0 or not bool(torch.isfinite(tensor).all()):
            raise EngineError("continuation_invalid", f"continuation 张量 {key} 为空或含非有限值")
        original = tensor.detach().to("cpu")
        packed[key] = original.to(torch.float16).contiguous()
        errors[key] = round(float((original.float() - packed[key].float()).abs().max()), 8)
    meta = dict(metadata or {})
    meta["version"] = RECORD_VERSION
    meta["storage_max_abs_error"] = errors
    try:
        blob = json.dumps(meta, ensure_ascii=True, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise EngineError("continuation_invalid",
                          f"continuation 记录 metadata 不可 JSON 序列化：{exc}") from exc
    from safetensors.torch import save_file
    directory = continuation_root(root)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{record_id}.safetensors"
    tmp = directory / f".{record_id}.tmp{os.getpid()}"
    try:
        save_file(packed, str(tmp), metadata={_META_KEY: blob})
        if tmp.stat().st_size > MAX_RECORD_BYTES:
            raise EngineError(
                "continuation_invalid",
                f"continuation 记录超过上限 {MAX_RECORD_BYTES // (1024 * 1024)} MiB")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    prune(root)
    return target


def load_record(record_id, root=None):
    """读一条 continuation 记录，返回 {"record_id","path","tensors","metadata"}；
    任何失败一律 None（fail-closed，调用方显式走 tail 兜底，不抛）。

    校验（穷尽，任一不过即 None）：id 格式 / 文件可解析 / 版本一致 / metadata 必备节
    （geometry·chain·identity 非空 dict）/ 张量非空·fp16·有限 / 与
    `metadata["tensor_shapes"]` 声明一致（若声明）/ 链规则（segment>=1、origins>=0、
    segment 1 要求两 origin 为 0）/ 时钟自洽（audio_origin == round(frame_origin *
    audio_ticks_per_second / fps)，取值 = 记录自身声明——核心只做算术自洽，语义归家族）。
    成功 touch mtime（retention 跟随成功使用）。
    """
    record_id = str(record_id or "")
    if not _ID_RE.fullmatch(record_id):
        return None
    path = continuation_root(root) / f"{record_id}.safetensors"
    tensors, meta = None, None
    try:
        from safetensors import safe_open
        with safe_open(str(path), framework="pt") as handle:
            blob = (handle.metadata() or {}).get(_META_KEY)
            tensors = {key: handle.get_tensor(key) for key in handle.keys()}
        meta = json.loads(blob) if blob else None
        if not isinstance(meta, dict) or meta.get("version") != RECORD_VERSION:
            return None
        if not all(isinstance(meta.get(name), dict) and meta[name]
                   for name in ("geometry", "chain", "identity")):
            return None
        if not tensors:
            return None
        shapes = meta.get("tensor_shapes")
        if isinstance(shapes, dict):
            for key, tensor in tensors.items():
                want = shapes.get(key)
                if not isinstance(want, list) or list(tensor.shape) != [int(v) for v in want]:
                    return None
        for tensor in tensors.values():
            if (tensor.dtype != torch.float16 or tensor.numel() == 0
                    or not bool(torch.isfinite(tensor).all())):
                return None
        chain = meta["chain"]
        segment, frame_origin = chain.get("segment"), chain.get("frame_origin")
        audio_origin = chain.get("audio_origin")
        if any(isinstance(v, bool) or not isinstance(v, int)
               for v in (segment, frame_origin, audio_origin)):
            return None
        if segment < 1 or frame_origin < 0 or audio_origin < 0:
            return None
        if segment == 1 and (frame_origin != 0 or audio_origin != 0):
            return None
        geometry = meta["geometry"]
        fps, ticks = geometry.get("fps"), geometry.get("audio_ticks_per_second")
        if fps and ticks and audio_origin != int(round(frame_origin * float(ticks) / float(fps))):
            return None
        os.utime(path, None)
    except Exception:
        return None
    return {"record_id": record_id, "path": str(path), "tensors": tensors, "metadata": meta}


def prune(root=None, keep=None):
    """LRU 逐出：按 mtime 保留最近 `keep` 条（缺省 `PRUNE_KEEP`，调用期解析），
    删多余的，返回被删 id 列表。"""
    keep = PRUNE_KEEP if keep is None else int(keep)
    directory = continuation_root(root)
    if not directory.is_dir():
        return []
    records = sorted(directory.glob("*.safetensors"), key=lambda p: p.stat().st_mtime)
    removed = []
    for path in records[:max(0, len(records) - int(keep))]:
        try:
            path.unlink()
            removed.append(path.stem)
        except OSError:
            pass
    return removed


def record_lookup(out_root, name):
    """成片名 → 记录 id（没记录 = None）。Web 恢复卡预解析「续接此段」凭这一发。

    `name` = 产物根内相对名（可带日期子目录；裸段名 / 分隔符 / `..` 越界显式拒）。
    媒体包哈希现算（与写侧同口径），记录存在性查 store —— **引擎重启不影响这一发**：
    记录在盘上不在内存里；记录被逐出 = None（Web 据此不摆死按钮）。
    """
    from neolab.media.refs import media_package_id

    raw = str(name or "")
    if not raw:
        raise EngineError("request_invalid", "artifact name empty")
    norm = raw.replace("\\", "/")
    # Windows 上 PureWindowsPath("/x").is_absolute() 是 False —— 前导斜杠 / 盘符自己拦
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":" and norm[0].isalpha()):
        raise EngineError("request_invalid", f"artifact name not in root: {raw!r}")
    rel = Path(norm)
    if rel.is_absolute() or ".." in rel.parts:
        raise EngineError("request_invalid", f"artifact name not in root: {raw!r}")
    path = Path(out_root).joinpath(*rel.parts)
    if not path.is_file():
        return None
    record_id = media_package_id(path)
    return record_id if load_record(record_id) is not None else None


def chain_mp4s(continue_from_raw, current_mp4):
    """一条链的 mp4 有序清单（链头 → 当前段），供全片拼接用。

    `continue_from_raw` 可以是记录 id（64-hex）或成片 mp4 路径（先算媒体包哈希得 id）。
    续接段自身的 mp4：路径形原样；id 形 = 当前成片目录 / 该记录 source_id（各段同写
    一个产物根）。再走记录的 `prev` 指针（家族写侧落：{record_id, mp4}）回溯到链头。
    防御：记录缺失 / prev.mp4 不在盘上 / 成环（seen 集合）/ 续接段 mp4 解析不到 ——
    走到哪算哪，能拼几段拼几段（拼接是便利产物，缺段好于错链）；一段都回溯不到时
    返回 [当前段]（调用方据此跳过拼接：全片 = 本段没有意义）。
    """
    from neolab.media.refs import media_package_id

    current = Path(current_mp4)
    raw = str(continue_from_raw or "").strip()
    if not raw:
        return [current]
    is_hex = len(raw) == 64 and all(c in "0123456789abcdef" for c in raw)
    if is_hex:
        head_record = load_record(raw)
        if head_record is None:
            return [current]
        head_id = raw
        cand = Path(current).parent / str((head_record.get("metadata") or {}).get("source_id") or "")
        head_mp4 = cand if cand.is_file() else None
    else:
        head_path = Path(raw)
        if not head_path.is_file():
            return [current]
        head_id = media_package_id(head_path)
        head_mp4 = head_path
    if head_mp4 is None:
        return [current]
    ordered: list[Path] = [head_mp4]
    seen: set[str] = {head_id}
    cur = head_id
    while True:
        record = load_record(cur)
        if record is None:
            break
        prev = (record.get("metadata") or {}).get("prev") or {}
        prev_mp4 = str(prev.get("mp4") or "")
        prev_id = str(prev.get("record_id") or "")
        if (not prev_mp4 or not Path(prev_mp4).is_file()
                or not prev_id or prev_id in seen):
            break
        ordered.append(Path(prev_mp4))
        seen.add(prev_id)
        cur = prev_id
    ordered.reverse()
    return [*ordered, current]