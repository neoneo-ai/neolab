"""链全片拼接 + 链回溯（plan §10.4 Phase 4）Tier A 测试：零 GPU。

覆盖：concat_mp4s 单趟重编码拼接（帧数相加、画布保持）、chain_mp4s 记录 prev 指针
回溯（id 形 / 路径形 / 断链 / 缺件 / 成环 / 空源 六态）。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import continuation
from neolab.core.concat import concat_mp4s
from neolab.media.refs import media_package_id


def _make_mp4(path, frames=4, size=32):
    import av
    import numpy as np
    rng = np.random.default_rng(0)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width = stream.height = size
        stream.pix_fmt = "yuv420p"
        astream = container.add_stream("aac", rate=32000)
        astream.layout = "stereo"
        for _ in range(frames):
            arr = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                container.mux(packet)
        for start in range(0, frames * 32000 // 24, 1024):
            chunk = np.zeros((1024, 2), dtype=np.int16)
            frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16",
                                               layout="stereo")
            frame.sample_rate = 32000
            for packet in astream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        for packet in astream.encode():
            container.mux(packet)


def _frame_count(path):
    import av
    with av.open(str(path)) as container:
        return sum(1 for _ in container.decode(video=0))


def _meta(source_id, segment, frame_origin, audio_origin, prev=None):
    base = {
        "geometry": {"frames": 39, "fps": 24, "height": 32, "width": 32,
                     "grid": [12, 2, 2], "latent_channels": 24, "audio_channels": 32,
                     "overlap_frames": 22, "overlap_latent_frames": 7,
                     "audio_ticks_per_second": 40, "audio_overlap_ticks": 37},
        "chain": {"segment": segment, "frame_origin": frame_origin,
                  "audio_origin": audio_origin},
        "identity": {"family": "f", "quant": "int8", "engine": "test", "dit": None},
        "source_id": source_id,
    }
    if prev is not None:
        base["prev"] = prev
    return base


def _tensors():
    import torch
    return {"video_hi": torch.zeros(1, 24, 7, 2, 2, dtype=torch.float16),
            "audio": torch.zeros(2, 32, 37, dtype=torch.float16)}


def test_concat_frame_counts_add(tmp_path):
    a, b, out = tmp_path / "a.mp4", tmp_path / "b.mp4", tmp_path / "full.mp4"
    _make_mp4(a, frames=6)
    _make_mp4(b, frames=4)
    concat_mp4s([a, b], out)
    assert _frame_count(out) == 10
    import av
    with av.open(str(out)) as container:
        assert container.streams.video[0].width == 32
        assert container.streams.audio, "音轨丢了（链全片要带声）"
    # 空清单 / 缺件显式炸（调用方兜住落账，不静默拼半截）
    import pytest
    from neolab.core.concat import concat_mp4s as cc
    with pytest.raises(ValueError):
        cc([], tmp_path / "x.mp4")
    with pytest.raises(FileNotFoundError):
        cc([tmp_path / "gone.mp4"], tmp_path / "x.mp4")


def test_chain_walk_orders_segments(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path / "store"))
    a, b, c = tmp_path / "a.mp4", tmp_path / "b.mp4", tmp_path / "c.mp4"
    for p in (a, b, c):
        _make_mp4(p, frames=4)
    id0 = "0" * 64
    id1 = media_package_id(b)
    continuation.save_record(id0, _tensors(), _meta("a.mp4", 1, 0, 0))
    continuation.save_record(id1, _tensors(),
                             _meta("b.mp4", 2, 17, 28, prev={"record_id": id0, "mp4": str(a)}))
    # id 形：续接段自身 mp4 = 当前成片目录 / 该记录 source_id，再走 prev 回溯
    assert continuation.chain_mp4s(id1, c) == [a, b, c]
    # 路径形：先算媒体包哈希，回溯同路
    assert continuation.chain_mp4s(str(b), c) == [a, b, c]
    # 断链 / 缺件 / 空源：走到哪算哪
    assert continuation.chain_mp4s("9" * 64, c) == [c]
    assert continuation.chain_mp4s(str(tmp_path / "gone.mp4"), c) == [c]
    assert continuation.chain_mp4s("", c) == [c]
    # prev.mp4 不在盘上：回溯停（宁缺段不错链），续接段自身仍在
    id3 = "3" * 64
    continuation.save_record(id3, _tensors(),
                             _meta("b.mp4", 2, 17, 28,
                                   prev={"record_id": id0, "mp4": str(tmp_path / "gone.mp4")}))
    assert continuation.chain_mp4s(id3, c) == [b, c]
    # 成环防御：prev 指回自己 → 一圈就停
    id4 = "4" * 64
    continuation.save_record(id4, _tensors(),
                             _meta("b.mp4", 2, 17, 28, prev={"record_id": id4, "mp4": str(a)}))
    assert continuation.chain_mp4s(id4, c) == [b, c]