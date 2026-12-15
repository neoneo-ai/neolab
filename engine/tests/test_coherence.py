"""相干性件（plan §10.4 Phase 4：首帧参考 / voice reference / hide-tail）Tier A 测试：零 GPU。

覆盖：首帧 PNG 缩放口径（短边 384、scale 不低于 0.5×）、voice WAV 口径（≤6 s 立体声
PCM16、无音轨 = None）、hide-tail 的记录尾只取保留区、相干性件沿链接力。
"""
import base64
import io
import sys
import wave
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from neolab.core import continuation
from neolab.core.schema import VideoRequest
from neolab.families.minimaxh3 import (COHERENCE_FF_SHORT_EDGE, _first_frame_png_b64,
                                       _voice_wav_b64, save_continuation)
from test_continuation_pinning import _make_small_mp4


def _mp4_with_audio(path, frames=24, size=32):
    """带 6 s 音轨的小 mp4（voice 捕获用）。"""
    import av
    import numpy as np
    rng = np.random.default_rng(0)
    with av.open(str(path), "w") as c:
        v = c.add_stream("libx264", rate=24)
        v.width = v.height = size
        v.pix_fmt = "yuv420p"
        a = c.add_stream("aac", rate=32000)
        a.layout = "stereo"
        for _ in range(frames):
            arr = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
            for pkt in v.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                c.mux(pkt)
        for start in range(0, 6 * 32000, 1024):
            chunk = np.zeros((1024, 2), dtype=np.int16)
            fr = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="stereo")
            fr.sample_rate = 32000
            for pkt in a.encode(fr):
                c.mux(pkt)
        for pkt in v.encode():
            c.mux(pkt)
        for pkt in a.encode():
            c.mux(pkt)


def test_first_frame_shrink_short_edge(tmp_path):
    """短边 > 384：缩到 384；短边 < 384：不放大（scale 钳 1）；scale 钳 0.5 下限。"""
    big = tmp_path / "big.mp4"
    _make_small_mp4(big, frames=4, size=800)          # 短边 800 > 384 → scale 0.48 → 钳 0.5
    img = _decode_png(_first_frame_png_b64(big))
    assert img.size[1] == 400                          # 800 * 0.5（scale 下限钳住）
    small = tmp_path / "small.mp4"
    _make_small_mp4(small, frames=4, size=64)          # 短边 64 < 384 → scale 1（不放大）
    assert _decode_png(_first_frame_png_b64(small)).size == (64, 64)


def _decode_png(b64):
    from PIL import Image
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def test_voice_wav_roundtrip_and_none(tmp_path):
    with_audio = tmp_path / "with.mp4"
    _mp4_with_audio(with_audio)
    wav = wave.open(io.BytesIO(base64.b64decode(_voice_wav_b64(with_audio))))
    assert wav.getnchannels() == 2 and wav.getsampwidth() == 2
    assert wav.getframerate() == 32000
    assert wav.getnframes() == 6 * 32000               # ≤6 s 截断
    no_audio = tmp_path / "silent.mp4"
    _make_small_mp4(no_audio, frames=4)
    assert _voice_wav_b64(no_audio) is None


def test_hide_tail_record_tail_is_kept_region(tmp_path, monkeypatch):
    """hide-tail 发：采样 56 帧（39+17），记录尾 = 保留区（39 帧 = 12 潜帧）最后 7 潜帧。"""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents
    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path / "store"))
    # 上一段记录（prev 指针解析要它的 mp4 在盘上）
    seg1 = tmp_path / "seg1.mp4"
    _make_small_mp4(seg1)
    continuation.save_record("f" * 64, {
        "video_hi": torch.zeros(1, 24, 7, 4, 4, dtype=torch.float16),
        "audio": torch.zeros(2, 32, 37, dtype=torch.float16),
    }, {
        "geometry": {"frames": 39, "fps": 24, "height": 64, "width": 64,
                     "grid": [12, 4, 4], "latent_channels": 24, "audio_channels": 32,
                     "overlap_frames": 22, "overlap_latent_frames": 7,
                     "audio_ticks_per_second": 40, "audio_overlap_ticks": 37},
        "chain": {"segment": 1, "frame_origin": 0, "audio_origin": 0},
        "identity": {"family": "minimax_h3", "quant": "int8", "engine": "test", "dit": None},
        "source_id": "seg1.mp4",
    })
    req = VideoRequest(prompt="t", width=64, height=64, frames=39, fps=24,
                       quant="int8", hide_tail=True, continue_from="f" * 64)
    gen_lt, lh, lw = 17, 4, 4                          # video_grid(56)
    kept_lt = 12                                       # video_grid(39)
    # 逐潜帧可辨的值（帧号广播到全通道/空间）——切片校验凭它认保留区
    latents = (torch.arange(gen_lt, dtype=torch.float32)
               .view(1, 1, gen_lt, 1, 1)
               .expand(1, 24, gen_lt, lh, lw).contiguous())
    rows = patchify_video_latents(latents, (1, 2, 2))
    num_audio = 93                                     # round(56*40/24)
    audio = torch.randn(2, num_audio, 32)
    res = {"x": [rows, audio.reshape(-1, 32)],
           "meta": {"grid": [gen_lt, lh, lw], "num_audio": num_audio,
                    "n_cond_v": 0, "n_cond_a": 0,
                    "continuation": {"chain": {"segment": 2, "frame_origin": 17,
                                               "audio_origin": 28},
                                     "source": "record"}}}
    mp4 = tmp_path / "seg2.mp4"
    _make_small_mp4(mp4)
    out = save_continuation({}, req, res, mp4, {})
    loaded = continuation.load_record(out["id"])
    want = latents[:, :, kept_lt - 7:kept_lt].half()
    got = loaded["tensors"]["video_hi"]
    assert got.shape == (1, 24, 7, lh, lw)
    assert torch.allclose(got, want, atol=2e-2)        # fp16 打包口径
    md = loaded["metadata"]
    assert md["hide_tail"] == {"generated_frames": 56, "kept_frames": 39}
    # 音频尾 = 保留区（39 帧 = 65 ticks）最后 37 ticks
    kept_ticks = 65
    want_audio = audio[:, kept_ticks - 37:kept_ticks].permute(0, 2, 1)
    assert torch.allclose(loaded["tensors"]["audio"].half(), want_audio.half(), atol=2e-2)


def test_coherence_relay_along_chain(tmp_path, monkeypatch):
    """segment 1 存首帧/人声；continuation 发从上一段记录接力（同 b64 落账）。"""
    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path / "store"))
    from neolab.media.refs import media_package_id
    seg1 = tmp_path / "seg1.mp4"
    _mp4_with_audio(seg1)
    rid1 = media_package_id(seg1)
    ff = _first_frame_png_b64(seg1)
    voice = _voice_wav_b64(seg1)
    continuation.save_record(rid1, {
        "video_hi": torch.zeros(1, 24, 7, 4, 4, dtype=torch.float16),
        "audio": torch.zeros(2, 32, 37, dtype=torch.float16),
    }, {
        "geometry": {"frames": 39, "fps": 24, "height": 64, "width": 64,
                     "grid": [12, 4, 4], "latent_channels": 24, "audio_channels": 32,
                     "overlap_frames": 22, "overlap_latent_frames": 7,
                     "audio_ticks_per_second": 40, "audio_overlap_ticks": 37},
        "chain": {"segment": 1, "frame_origin": 0, "audio_origin": 0},
        "identity": {"family": "minimax_h3", "quant": "int8", "engine": "test", "dit": None},
        "source_id": "seg1.mp4",
        "first_frame_png": ff,
        "voice_wav_b64": voice,
    })
    req = VideoRequest(prompt="t", width=64, height=64, frames=39, fps=24,
                       quant="int8", continue_from=rid1)
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents
    latents = torch.randn(1, 24, 12, 4, 4)
    num_audio = 65
    audio = torch.randn(2, num_audio, 32)
    res = {"x": [patchify_video_latents(latents, (1, 2, 2)), audio.reshape(-1, 32)],
           "meta": {"grid": [12, 4, 4], "num_audio": num_audio, "n_cond_v": 0, "n_cond_a": 0,
                    "continuation": {"chain": {"segment": 2, "frame_origin": 17,
                                               "audio_origin": 28},
                                     "source": "record"}}}
    seg2 = tmp_path / "seg2.mp4"
    _make_small_mp4(seg2)
    out = save_continuation({}, req, res, seg2, {})
    md = continuation.load_record(out["id"])["metadata"]
    assert md["first_frame_png"] == ff                 # 接力：同 b64
    assert md["voice_wav_b64"] == voice