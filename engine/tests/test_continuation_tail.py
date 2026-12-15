"""tail 兜底（plan §10.4 Phase 3）的 Tier A 测试：零 GPU、假 VAE（编码形状/归一化/缓存口径可验，
真 VAE 数值留给 Tier C）。

覆盖面：守卫（尾帧不足 / 帧率 / 画布）、编码+缓存（命中零重编码、损坏自愈、补零、LRU）、
记录优先于 tail、编码器身份键。
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import continuation
from neolab.core.manifest import ENGINE_VERSION
from neolab.core.schema import VideoRequest
from neolab.families.base import EngineError
from neolab.media.refs import media_package_id


def _make_small_mp4(path, frames=24, size=64, seed=0):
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


def _cond(num_audio=65):
    return {"grid": (12, 4, 4), "num_audio": num_audio, "n_cond_v": 0, "n_cond_a": 0,
            "layout": {"video_indices": torch.arange(12),
                       "audio_indices": torch.arange(12, 12 + 2 * num_audio)}}


def _req(**kw):
    base = dict(prompt="t", frames=39, fps=24, quant="int8", width=64, height=64)
    base.update(kw)
    return VideoRequest(**base)


class _FakeDist:
    def __init__(self, lat):
        self.lat = lat

    def mode(self):
        return self.lat


class _FakeVideoVAE(torch.nn.Module):
    """encode -> (1,24,7,h/16,w/16) 全 0.5（mean=0/std=1 -> 归一化后仍 0.5，fp16 精确）。
    子类 nn.Module：生产码的 module_to_device/module_to_cpu 升落卡动作对空壳是 no-op。"""

    def __init__(self):
        super().__init__()
        self.calls = 0
        self.config = SimpleNamespace(latents_mean=[0.0] * 24, latents_std=[1.0] * 24)

    def encode(self, px):
        self.calls += 1
        _, _, _, h, w = px.shape
        return SimpleNamespace(latent_dist=_FakeDist(
            torch.full((1, 24, 7, h // 16, w // 16), 0.5)))


class _FakeAudioVAE(torch.nn.Module):
    """encode((2,1,n)) -> posterior.mode() = (2,32,n/800) 全 0.25；记录输入形状（补零判据）。"""

    def __init__(self):
        super().__init__()
        self.calls = 0
        self.last_waveform = None
        self.config = SimpleNamespace(latents_mean=[0.0] * 32, latents_std=[1.0] * 32,
                                      sampling_rate=32000)

    def encode(self, waveform, return_dict=False):
        self.calls += 1
        self.last_waveform = waveform
        _, _, n = waveform.shape
        return (_FakeDist(torch.full((2, 32, n // 800), 0.25)),)


def _assets(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path / "store"))
    vae_file = tmp_path / "video_vae.safetensors"
    aoa_file = tmp_path / "audio_vae.safetensors"
    vae_file.write_bytes(b"v" * 128)
    aoa_file.write_bytes(b"a" * 256)
    fv, fa = _FakeVideoVAE(), _FakeAudioVAE()
    assets = {"dit_fingerprint": "fp1", "video_vae": fv, "audio_vae": fa,
              "video_vae_path": str(vae_file), "audio_vae_path": str(aoa_file)}
    return assets, fv, fa


# ---------------- 守卫 ----------------
def test_tail_guards(tmp_path, monkeypatch):
    from neolab.families.minimaxh3 import _resolve_continuation
    assets, _, _ = _assets(tmp_path, monkeypatch)
    short = tmp_path / "short.mp4"
    _make_small_mp4(short, frames=4)
    with pytest.raises(EngineError) as exc:
        _resolve_continuation(assets, _req(continue_from=str(short)), _cond(), "cpu")
    assert exc.value.code == "continuation_missing"          # 尾帧不足（无记录可兜）
    other = tmp_path / "other.mp4"
    _make_small_mp4(other, frames=24, size=32)
    with pytest.raises(EngineError) as exc:
        _resolve_continuation(assets, _req(continue_from=str(other)), _cond(), "cpu")
    assert exc.value.code == "geometry_mismatch"             # 画布不符（32 != 64）
    with pytest.raises(EngineError) as exc:
        _resolve_continuation(assets, _req(continue_from=str(other), fps=30), _cond(), "cpu")
    assert exc.value.code == "geometry_mismatch"             # 帧率不符（30 != 24）


# ---------------- 编码 + 缓存 ----------------
def test_tail_encode_and_cache(tmp_path, monkeypatch):
    from neolab.families.minimaxh3 import _resolve_continuation
    assets, fv, fa = _assets(tmp_path, monkeypatch)
    mp4 = tmp_path / "seg1.mp4"
    _make_small_mp4(mp4, frames=24)
    rid = media_package_id(mp4)
    ctx = _resolve_continuation(assets, _req(continue_from=str(mp4)), _cond(), "cpu")
    assert ctx["source"] == "tail" and ctx["record_id"] == rid
    assert ctx["chain"] == {"segment": 1, "frame_origin": 0, "audio_origin": 0}
    assert ctx["dit_fingerprint"] == "fp1"
    assert ctx["overlap_rows"] == 28 and ctx["trim_frames"] == 22   # 7 潜帧 × 4 行/潜帧
    assert ctx["trim_audio_ticks"] == 37
    assert ctx["video_rows"].shape == (28, 96)
    assert torch.allclose(ctx["video_rows"], torch.full((28, 96), 0.5), atol=1e-6)
    assert ctx["audio_rows"].shape == (2, 37, 32)
    assert torch.allclose(ctx["audio_rows"], torch.full((2, 37, 32), 0.25), atol=1e-6)
    # 无音轨 mp4 = 前端补零到 37 ticks × 800 样本
    assert fa.last_waveform is not None and fa.last_waveform.shape == (2, 1, 29600)
    assert fv.calls == 1 and fa.calls == 1
    cache_dir = tmp_path / "store" / "tail_cache"
    assert len(list(cache_dir.glob("*.pt"))) == 1
    # 缓存命中：零重编码
    ctx2 = _resolve_continuation(assets, _req(continue_from=str(mp4)), _cond(), "cpu")
    assert fv.calls == 1 and fa.calls == 1
    assert torch.equal(ctx2["video_rows"], ctx["video_rows"])


def test_tail_corrupt_cache_reencodes(tmp_path, monkeypatch):
    from neolab.families.minimaxh3 import _resolve_continuation
    assets, fv, fa = _assets(tmp_path, monkeypatch)
    mp4 = tmp_path / "seg1.mp4"
    _make_small_mp4(mp4, frames=24)
    _resolve_continuation(assets, _req(continue_from=str(mp4)), _cond(), "cpu")
    cache = next((tmp_path / "store" / "tail_cache").glob("*.pt"))
    cache.write_bytes(b"garbage")
    ctx = _resolve_continuation(assets, _req(continue_from=str(mp4)), _cond(), "cpu")
    assert fv.calls == 2 and fa.calls == 2                   # 损坏 = 重编码自愈，不当失败
    assert torch.allclose(ctx["video_rows"], torch.full((28, 96), 0.5), atol=1e-6)


def test_tail_record_priority(tmp_path, monkeypatch):
    """记录在 = 记录路（source="record"，零编码）；记录不在 = tail 兜底。"""
    from neolab.families.minimaxh3 import _resolve_continuation
    assets, fv, fa = _assets(tmp_path, monkeypatch)
    mp4 = tmp_path / "seg1.mp4"
    _make_small_mp4(mp4, frames=24)
    rid = media_package_id(mp4)
    torch.manual_seed(1)
    continuation.save_record(rid, {"video_hi": torch.randn(1, 24, 7, 4, 4),
                                   "audio": torch.randn(2, 32, 37)}, {
        "geometry": {"frames": 39, "fps": 24, "height": 64, "width": 64,
                     "grid": [12, 4, 4], "latent_channels": 24, "audio_channels": 32,
                     "overlap_frames": 22, "overlap_latent_frames": 7,
                     "audio_ticks_per_second": 40, "audio_overlap_ticks": 37},
        "chain": {"segment": 1, "frame_origin": 0, "audio_origin": 0},
        "identity": {"dit": {"identity": [1, 2, 3, 4, 5], "fingerprint": "fp1"},
                     "quant": "int8", "family": "minimax_h3", "engine": ENGINE_VERSION},
        "source_id": "seg1.mp4"})
    ctx = _resolve_continuation(assets, _req(continue_from=str(mp4)), _cond(), "cpu")
    assert ctx["source"] == "record"
    assert ctx["chain"] == {"segment": 2, "frame_origin": 17, "audio_origin": 28}
    assert fv.calls == 0 and fa.calls == 0                   # 记录路零编码


# ---------------- 缓存键与 LRU ----------------
def test_tail_source_identities_and_prune(tmp_path):
    from neolab.families.minimaxh3 import _tail_prune, _tail_source_identities
    f1, f2 = tmp_path / "v.safetensors", tmp_path / "a.safetensors"
    f1.write_bytes(b"x" * 64)
    f2.write_bytes(b"y" * 32)
    ident = _tail_source_identities({"video_vae_path": str(f1), "audio_vae_path": str(f2)})
    assert f"video_vae={f1.name}:64:" in ident and f"audio_vae={f2.name}:32:" in ident
    assert "?" in _tail_source_identities({"video_vae_path": str(tmp_path / "gone")})

    cache = tmp_path / "tail_cache"
    cache.mkdir()
    for i in range(10):
        p = cache / f"{i:04d}.pt"
        p.write_bytes(b"z")
        import os
        os.utime(p, (time.time() - 100 + i, time.time() - 100 + i))
    _tail_prune(cache)
    remaining = sorted(p.name for p in cache.glob("*.pt"))
    assert remaining == [f"{i:04d}.pt" for i in range(2, 10)]   # keep 8，逐出最旧 2