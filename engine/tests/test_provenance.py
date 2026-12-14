"""出处内嵌（core/provenance.py）：request 进产物自己的元数据，产物旁的 sidecar `.json` 退役。

判据（对应 provenance 模块 docstring 的三条口径）：
- 载体：PNG = zTXt/iTXt 文本 chunk（键 `neolab`）；MP4 = moov/udta 下的 uuid
  user-data box（PyAV 容器元数据只读，走盒级注入）；
- 往返：写完 `read_request` 读得回 `{"v": 1, "request": {...}}`；内嵌不改像素/帧
  （PNG 与不内嵌版解码逐位同、mp4 注入后音视频流仍完整可解）；
- 失败不砸作业：moov 不是最后一个盒 / 64 位 size = 放弃返回 False 且原文件不动；
  读不回 = None，永不抛。
"""
import json
import struct

import numpy as np
import torch

from neolab.core import provenance
from neolab.core.schema import GenerateRequest
from neolab.core.video import write_mp4


def _req():
    return GenerateRequest(prompt="一只在雨里的猫，写实", seed=7, steps=4)


# ---------------- PNG（zTXt/iTXt 文本 chunk） ---------------- #

def test_png_roundtrip_and_pixels_untouched(tmp_path):
    from PIL import Image
    p = tmp_path / "a.png"
    arr = (np.random.default_rng(0).random((16, 16, 3)) * 255).astype("uint8")
    Image.fromarray(arr).save(p, pnginfo=provenance.png_info(_req()))
    env = provenance.read_request(p)
    assert env is not None and env["v"] == 1
    assert env["request"]["prompt"] == "一只在雨里的猫，写实"
    assert env["request"]["seed"] == 7
    # 内嵌不改像素：与不内嵌版解码逐位同
    plain = tmp_path / "b.png"
    Image.fromarray(arr).save(plain)
    assert np.array_equal(np.array(Image.open(p).convert("RGB")),
                          np.array(Image.open(plain).convert("RGB")))


def test_png_without_embedding_reads_none(tmp_path):
    from PIL import Image
    p = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(p)
    assert provenance.read_request(p) is None


# ---------------- MP4（moov/udta 的 uuid box） ---------------- #

def _tiny_video(tmp_path, name="v.mp4", provenance_json=None):
    frames = torch.linspace(0.0, 1.0, 3 * 4 * 32 * 32).reshape(3, 4, 32, 32)
    wave = torch.zeros(2, 2048)
    path = tmp_path / name
    write_mp4(path, frames, wave, fps=24, sample_rate=32000, provenance_json=provenance_json)
    return path


def test_mp4_roundtrip_and_playable(tmp_path):
    import av
    p = _tiny_video(tmp_path, provenance_json=provenance.request_json(_req()))
    env = provenance.read_request(p)
    assert env is not None and env["v"] == 1
    assert env["request"]["prompt"] == "一只在雨里的猫，写实"
    # 注入后文件仍完整可解：音视频流都在、视频帧数对
    with av.open(str(p)) as c:
        assert {s.type for s in c.streams} == {"video", "audio"}
        n = sum(1 for _ in c.decode(video=0))
    assert n == 4


def test_mp4_without_embedding_reads_none(tmp_path):
    assert provenance.read_request(_tiny_video(tmp_path)) is None


def test_inject_creates_udta_when_missing(tmp_path):
    """moov 里没有 udta（ffmpeg 常规产物有）：新建 udta 装 uuid box，读回一致。"""
    free = struct.pack(">I", 8) + b"free"
    moov = struct.pack(">I", 8 + len(free)) + b"moov" + free
    data = struct.pack(">I", 8 + 4) + b"ftyp" + b"isom" + moov
    p = tmp_path / "noudta.mp4"
    p.write_bytes(data)
    payload = '{"v":1,"request":{"seed":3}}'
    assert provenance.inject_mp4_metadata(p, payload) is True
    assert provenance.read_request(p) == {"v": 1, "request": {"seed": 3}}
    # 原有 child 不丢：free 盒还在 moov 里
    assert free in p.read_bytes()


def test_inject_bails_when_moov_not_last_or_64bit(tmp_path):
    """moov 后面还有盒 / moov 用 64 位 size 字段 = 放弃（原文件一字节不动）。"""
    ftyp = struct.pack(">I", 8 + 4) + b"ftyp" + b"isom"
    moov = struct.pack(">I", 8) + b"moov"
    trailing = struct.pack(">I", 8) + b"free"
    p1 = tmp_path / "trailing.mp4"
    p1.write_bytes(ftyp + moov + trailing)
    assert provenance.inject_mp4_metadata(p1, "{}") is False
    assert p1.read_bytes() == ftyp + moov + trailing

    moov64 = struct.pack(">I", 1) + struct.pack(">Q", 16) + b"moov"
    p2 = tmp_path / "moov64.mp4"
    p2.write_bytes(ftyp + moov64)
    assert provenance.inject_mp4_metadata(p2, "{}") is False
    assert p2.read_bytes() == ftyp + moov64


# ---------------- 信封与读侧边界 ---------------- #

def test_request_json_envelope_compact_and_utf8():
    s = provenance.request_json(_req())
    env = json.loads(s)
    assert env["v"] == 1 and env["request"]["seed"] == 7
    assert "一只在雨里的猫" in s        # ensure_ascii=False：非 ASCII 原样 UTF-8
    assert ", " not in s                # 紧凑串：分隔符后无空格


def test_read_request_unsupported_or_missing(tmp_path):
    assert provenance.read_request(tmp_path / "nope.png") is None
    txt = tmp_path / "a.txt"
    txt.write_text("x", encoding="utf-8")
    assert provenance.read_request(txt) is None