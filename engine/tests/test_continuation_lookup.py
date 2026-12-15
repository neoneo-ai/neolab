"""continuation 记录查询路由（`/engine/continuation/record` → record_lookup）Tier A 测试：零 GPU。

Web 恢复卡预解析「续接此段」凭这一发：成片名 → 记录 id；没记录 / 已逐出 = None
（不摆死按钮）；名字越界显式拒。引擎重启不影响（记录在盘上不在内存里）。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import continuation
from neolab.families.base import EngineError
from neolab.media.refs import media_package_id


def _make_mp4(path, frames=4, size=32, seed=0):
    import av
    import numpy as np
    rng = np.random.default_rng(seed)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width = stream.height = size
        stream.pix_fmt = "yuv420p"
        for _ in range(frames):
            arr = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _tensors():
    import torch
    return {"video_hi": torch.zeros(1, 24, 7, 2, 2, dtype=torch.float16),
            "audio": torch.zeros(2, 32, 37, dtype=torch.float16)}


def _meta():
    return {
        "geometry": {"frames": 39, "fps": 24, "height": 32, "width": 32,
                     "grid": [12, 2, 2], "latent_channels": 24, "audio_channels": 32,
                     "overlap_frames": 22, "overlap_latent_frames": 7,
                     "audio_ticks_per_second": 40, "audio_overlap_ticks": 37},
        "chain": {"segment": 1, "frame_origin": 0, "audio_origin": 0},
        "identity": {"family": "f", "quant": "int8", "engine": "test", "dit": None},
        "source_id": "seg.mp4",
    }


def test_record_lookup(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path / "store"))
    out = tmp_path / "out"
    (out / "nested").mkdir(parents=True)
    seg = out / "seg.mp4"
    _make_mp4(seg)
    _make_mp4(out / "other.mp4", seed=1)   # 不同种子：内容寻址哈希不能撞（撞了 lookup 就假绿）
    rid = media_package_id(seg)
    continuation.save_record(rid, _tensors(), _meta())
    # 有记录 → id；没记录 / 没文件 → None（Web 据此不摆死按钮）
    assert continuation.record_lookup(out, "seg.mp4") == rid
    assert continuation.record_lookup(out, "other.mp4") is None
    assert continuation.record_lookup(out, "nested/seg.mp4") is None
    assert continuation.record_lookup(out, "nested/missing.mp4") is None
    # 越界显式拒：`..` / 绝对路径 / 空名
    for bad in ("../seg.mp4", "nested/../seg.mp4", "/abs/seg.mp4", "C:/seg.mp4", ""):
        with pytest.raises(EngineError):
            continuation.record_lookup(out, bad)