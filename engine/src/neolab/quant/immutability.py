"""运行期不可变校验（plan §9 Phase 2 item 2；借 FreeVideo `streamed_weights.py` 的 5 元组
身份 + 内容指纹，适配 neolab 的**装载期物化**语义）。

neolab 装载期把模型物化进宿主 RAM（不是 FreeVideo 的逐块读盘），「每读前后验」不直接映射；
适配 = **装载期捕获文件身份 + 内容指纹**（as-loaded 记录，补「`models.json` 有下载期 sha256
但无运行期校验」的空白），**同进程重载时校验身份未漂移**（serve 长驻切请求会重载同一文件；
中途被换/被写 = 显式失败，不静默混读新旧权重）。

身份 5 元组（`st_dev/st_ino/st_size/st_mtime_ns/st_ctime_ns`）分强弱：
  · 前 4 个 = **强字段**——任一变化 = 文件被换（新 inode）或被写（size/mtime）→ 立即失败；
  · 第 5 个 `st_ctime_ns` = **弱字段**——仅元数据变化（硬链接增删 / 权限 / 扫描器写属性）也会
    动它；仅弱字段变时**复验内容指纹**（header + 4×64 KiB 采样 sha256），内容同则放行（基线由
    调用方更新），内容不同则失败。

内容指纹口径与 FreeVideo `_fingerprint` 逐位同：safetensors 8 字节长度前缀 + JSON header +
数据区 4 个固定采样块（起 / 1/3 / 2/3 / 尾，共读 256 KiB）。非 safetensors（gguf/pt/bin）
header 读不出 → 指纹 None（只验强身份，不猜内容）。

家族中立（R1）、无上层 import（R3）。进程级注册表是**校验缓存**（非业务状态）：同进程内
同一路径首次装载捕获、重载校验；进程退出即清。
"""
import hashlib
import struct
from pathlib import Path

IDENTITY_FIELDS = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
STRONG_FIELDS = 4                 # 前 4 = 强字段（被换/被写即失败）；第 5（ctime）= 弱字段
SAMPLE = 64 * 1024                # 内容指纹采样块大小（4 块共 256 KiB）
_MAX_HEADER = 100_000_000         # safetensors header 上限（与 FreeVideo 同口径，防坏文件）


class CheckpointChanged(Exception):
    """文件身份漂移（被换 / 被写）。映射成 EngineError code=`checkpoint_changed`（§2.2-4 中央表）。

    `changed_fields` = 漂移的身份字段名；`content_mismatch` = 仅弱字段漂但内容指纹也不同
    （= 内容真被改写，不只是元数据）。
    """

    def __init__(self, path, changed_fields, content_mismatch=False):
        self.path = str(path)
        self.changed_fields = list(changed_fields)
        self.content_mismatch = bool(content_mismatch)
        detail = f"{path}：身份字段变化 {self.changed_fields}"
        detail += ("，且内容指纹不符（权重被改写）" if content_mismatch
                   else "，内容指纹相符或无内容基线（仅元数据漂移）")
        super().__init__(detail)


def file_identity(path):
    """5 元组文件身份（stat）。文件不存在 = OSError（调用方显式失败，不静默）。"""
    st = Path(path).stat()
    return tuple(getattr(st, name) for name in IDENTITY_FIELDS)


def content_fingerprint(path):
    """safetensors header + 4 个固定采样块的 sha256（共读 256 KiB）。

    采样块 = 数据区起点 / 1/3 / 2/3 / 尾（去重排序）；每块前缀 8 字节偏移（防「同内容换位置」
    漏检）。header 读不出（非 safetensors / 坏文件）= ValueError（调用方降级为只验强身份）。
    """
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        head = stream.read(8)
        if len(head) != 8:
            raise ValueError("Invalid safetensors header size")
        length = struct.unpack("<Q", head)[0]
        if not 2 <= length <= min(_MAX_HEADER, size - 8):
            raise ValueError("Invalid safetensors header size")
        digest.update(head)
        digest.update(stream.read(length))
        start = 8 + length
        span = max(0, size - start)
        for offset in sorted({start, start + span // 3, start + 2 * span // 3,
                              max(start, size - SAMPLE)}):
            stream.seek(offset)
            digest.update(offset.to_bytes(8, "little"))
            digest.update(stream.read(SAMPLE))
    return digest.hexdigest()


def verify_identity(path, expected_identity, expected_fingerprint=None):
    """当前文件 vs 基线身份。相符 / 仅弱字段漂且内容同 → 返回 None（基线更新由调用方负责）；
    漂移 → 抛 `CheckpointChanged`。

    强字段（前 4）变 = 文件被换/被写 → 立即抛；仅弱字段（ctime）变 → 复验内容指纹：有基线
    指纹且不符 = 内容真被改写 → 抛（content_mismatch=True）；指纹相符或无基线指纹 = 放行。
    """
    observed = file_identity(path)
    if observed == expected_identity:
        return None
    changed = [name for name, before, after
               in zip(IDENTITY_FIELDS, expected_identity, observed) if before != after]
    if observed[:STRONG_FIELDS] != expected_identity[:STRONG_FIELDS]:
        raise CheckpointChanged(path, changed, content_mismatch=False)
    # 仅弱字段（st_ctime_ns）漂：有内容基线才复验；无基线（非 safetensors）= 无法验内容，放行
    if expected_fingerprint is not None:
        try:
            same = content_fingerprint(path) == expected_fingerprint
        except (OSError, ValueError):
            same = False
        if not same:
            raise CheckpointChanged(path, changed, content_mismatch=True)
    return None


# ---------------- 进程级校验缓存（首次捕获、重载校验） ----------------
_REGISTRY = {}    # resolved path -> (identity, fingerprint|None)


def capture_or_verify(path):
    """装载期不可变校验：同进程首次见该路径 = 捕获身份 + 指纹（as-loaded 基线）；
    重载 = 校验未漂移，漂移抛 `CheckpointChanged`。

    返回 (identity, fingerprint)（首次捕获的或既有的基线）——调用方可落 session.info 作
    as-loaded 记录。指纹读不出（非 safetensors）= None（只验强身份）。
    """
    key = str(Path(path).resolve())
    identity = file_identity(path)
    baseline = _REGISTRY.get(key)
    if baseline is None:
        try:
            fingerprint = content_fingerprint(path)
        except (OSError, ValueError):
            fingerprint = None
        _REGISTRY[key] = (identity, fingerprint)
        return identity, fingerprint
    expected_identity, expected_fingerprint = baseline
    verify_identity(path, expected_identity, expected_fingerprint)
    return expected_identity, expected_fingerprint


def reset_registry():
    """清空校验缓存（测试用；生产进程级常驻，退出即清）。"""
    _REGISTRY.clear()