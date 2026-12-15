"""continuation 记录 store + 写侧钩子（plan §10.4 Phase 1）的 Tier A 测试：零 GPU、零真实模型。

覆盖面：store schema（fp16 打包 / 最大绝对误差落账 / 原子写 / 上限 / LRU 逐出 / fail-closed 读 /
链与时钟自洽）、媒体包 id 稳定性（改名/移动/remux 保 id、重编码失效）、minimaxh3 写侧钩子的
尾提取（条件行不进记录、unpatchify 无损、identity/geometry/chain 元数据齐）。
"""
import json
import sys
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import continuation
from neolab.core.schema import VideoRequest
from neolab.families.base import EngineError
from neolab.media.refs import media_package_id

_META_KEY = "neolab_continuation"     # 与 core/continuation.py 同值（测试不引下划线私有名）


def _meta(**overrides):
    base = {
        "geometry": {"frames": 22, "fps": 24, "height": 64, "width": 64,
                     "grid": [7, 4, 4], "latent_channels": 24, "audio_channels": 32,
                     "overlap_frames": 22, "overlap_latent_frames": 7,
                     "audio_ticks_per_second": 40, "audio_overlap_ticks": 37},
        "chain": {"segment": 1, "frame_origin": 0, "audio_origin": 0},
        "identity": {"family": "f", "quant": "int8", "engine": "test", "dit": None},
        "source_id": "seg1.mp4",
    }
    base.update(overrides)
    return base


def _tensors():
    torch.manual_seed(0)
    return {"video_hi": torch.randn(1, 24, 7, 4, 4), "audio": torch.randn(2, 32, 37)}


def _make_small_mp4(path, frames=4, size=32, seed=0):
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


def _write_raw(path, tensors, meta_dict):
    """手工造记录文件（fail-closed 读侧的坏档用例；不经 save_record 的校验）。"""
    from safetensors.torch import save_file
    save_file(tensors, str(path), metadata={_META_KEY: json.dumps(meta_dict)})


# ---------------- store 根解析（D3） ----------------
def test_root_resolution(monkeypatch, tmp_path):
    monkeypatch.delenv("NEO_CONTINUATION_ROOT", raising=False)
    monkeypatch.delenv("NEO_ENGINE_CACHE", raising=False)
    assert continuation.continuation_root() == Path("reports/continuations")
    monkeypatch.setenv("NEO_ENGINE_CACHE", str(tmp_path / "cache" / "engine_model_families.json"))
    assert continuation.continuation_root() == tmp_path / "cache" / "continuations"
    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path / "other"))
    assert continuation.continuation_root() == tmp_path / "other"
    assert continuation.continuation_root(tmp_path / "explicit") == tmp_path / "explicit"


# ---------------- 存/读 roundtrip 与 fp16 打包 ----------------
def test_save_load_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path))
    rid = "a" * 64
    tensors = _tensors()
    meta = _meta(tensor_shapes={"video_hi": [1, 24, 7, 4, 4], "audio": [2, 32, 37]})
    path = continuation.save_record(rid, tensors, meta)
    assert path.is_file() and path.parent == tmp_path
    loaded = continuation.load_record(rid)
    assert loaded is not None
    for key, want in tensors.items():
        got = loaded["tensors"][key]
        assert got.dtype == torch.float16
        assert list(got.shape) == list(want.shape)
        assert torch.allclose(got.float(), want, atol=1e-2)
    out = loaded["metadata"]
    assert out["version"] == continuation.RECORD_VERSION
    assert out["geometry"]["frames"] == 22
    assert out["chain"] == {"segment": 1, "frame_origin": 0, "audio_origin": 0}
    assert out["identity"]["family"] == "f"
    assert out["source_id"] == "seg1.mp4"
    errors = out["storage_max_abs_error"]
    assert set(errors) == {"video_hi", "audio"}
    assert all(0.0 <= v < 0.05 for v in errors.values())    # fp16 打包误差量级


# ---------------- 写侧显式拒 ----------------
def test_bad_inputs_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path))
    rid = "b" * 64
    with pytest.raises(EngineError) as exc:
        continuation.save_record(rid, {"x": torch.tensor([float("nan")])}, _meta())
    assert exc.value.code == "continuation_invalid"
    with pytest.raises(EngineError):
        continuation.save_record(rid, {"x": torch.tensor([float("inf")])}, _meta())
    with pytest.raises(EngineError):
        continuation.save_record(rid, {"x": torch.tensor([1], dtype=torch.int64)}, _meta())
    with pytest.raises(EngineError):
        continuation.save_record(rid, {}, _meta())
    with pytest.raises(EngineError):
        continuation.save_record("../evil", {"x": torch.tensor([1.0])}, _meta())
    with pytest.raises(EngineError):
        continuation.save_record(rid, {"x": torch.tensor([1.0])}, {**_meta(), "bad": torch.tensor([1.0])})
    assert continuation.load_record("../evil") is None
    assert continuation.load_record("zz") is None
    assert continuation.load_record("") is None


def test_size_cap_and_atomicity(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path))
    monkeypatch.setattr(continuation, "MAX_RECORD_BYTES", 64)
    with pytest.raises(EngineError) as exc:
        continuation.save_record("c" * 64, _tensors(), _meta())
    assert exc.value.code == "continuation_invalid"
    assert list(tmp_path.iterdir()) == []      # 失败无残留：无 temp、无半截记录


# ---------------- LRU 逐出与 mtime 语义 ----------------
def test_lru_prune_and_load_touches_mtime(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path))
    monkeypatch.setattr(continuation, "PRUNE_KEEP", 2)
    ids = [f"{i:064x}" for i in range(1, 4)]
    for rid in ids:
        continuation.save_record(rid, {"x": torch.tensor([1.0])}, _meta())
        time.sleep(0.01)
    assert not (tmp_path / f"{ids[0]}.safetensors").exists()   # 第 3 条写入触发逐出最旧
    assert (tmp_path / f"{ids[1]}.safetensors").exists()
    assert (tmp_path / f"{ids[2]}.safetensors").exists()
    assert continuation.load_record(ids[1]) is not None        # load 成功 touch mtime
    assert continuation.prune(keep=1) == [ids[2]]              # ids[1] 已是最新，逐出 ids[2]
    assert not (tmp_path / f"{ids[2]}.safetensors").exists()


# ---------------- 读侧 fail-closed（穷尽校验） ----------------
def test_load_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path))
    rid = "d" * 64
    assert continuation.load_record(rid) is None                       # 不存在
    (tmp_path / f"{rid}.safetensors").write_bytes(b"not a safetensors file")
    assert continuation.load_record(rid) is None                       # 坏文件
    tensors = {"video_hi": torch.zeros(1, 24, 7, 4, 4, dtype=torch.float16),
               "audio": torch.zeros(2, 32, 37, dtype=torch.float16)}
    shapes = {"video_hi": [1, 24, 7, 4, 4], "audio": [2, 32, 37]}
    _write_raw(tmp_path / f"{rid}.safetensors", tensors,
               {**_meta(tensor_shapes=shapes), "version": 99})
    assert continuation.load_record(rid) is None                       # 版本不符
    _write_raw(tmp_path / f"{rid}.safetensors", tensors,
               {**_meta(tensor_shapes=shapes), "version": 1, "chain": {}})
    assert continuation.load_record(rid) is None                       # 必备节缺失/空
    _write_raw(tmp_path / f"{rid}.safetensors", tensors,
               {**_meta(tensor_shapes=shapes), "version": 1,
                "chain": {"segment": 1, "frame_origin": 5, "audio_origin": 8}})
    assert continuation.load_record(rid) is None                       # segment 1 要求 origins=0
    _write_raw(tmp_path / f"{rid}.safetensors", tensors,
               {**_meta(tensor_shapes=shapes), "version": 1,
                "chain": {"segment": 2, "frame_origin": 17, "audio_origin": 99}})
    assert continuation.load_record(rid) is None                       # 时钟不自洽（应 28）
    _write_raw(tmp_path / f"{rid}.safetensors", tensors,
               {**_meta(tensor_shapes={"video_hi": [1, 24, 7, 4, 5], "audio": [2, 32, 37]}),
                "version": 1})
    assert continuation.load_record(rid) is None                       # 形状与声明不符
    nan = tensors["video_hi"].clone()
    nan[0, 0, 0, 0, 0] = float("nan")
    _write_raw(tmp_path / f"{rid}.safetensors", {"video_hi": nan, "audio": tensors["audio"]},
               {**_meta(tensor_shapes=shapes), "version": 1})
    assert continuation.load_record(rid) is None                       # 非有限值
    good = {**_meta(tensor_shapes=shapes), "version": 1,
            "chain": {"segment": 2, "frame_origin": 17, "audio_origin": 28}}
    _write_raw(tmp_path / f"{rid}.safetensors", tensors, good)
    assert continuation.load_record(rid) is not None                   # 合法链段放行


# ---------------- 媒体包 id 稳定性（D4） ----------------
def test_media_package_id(tmp_path):
    pa, pb = tmp_path / "a.mp4", tmp_path / "b.mp4"
    _make_small_mp4(pa, seed=0)
    _make_small_mp4(pb, seed=1)
    id_a = media_package_id(pa)
    moved = tmp_path / "moved.mp4"
    pa.rename(moved)
    assert media_package_id(moved) == id_a                     # 移动/改名保 id
    copied = tmp_path / "copy.mp4"
    copied.write_bytes(moved.read_bytes())
    assert media_package_id(copied) == id_a                    # 字节拷贝保 id
    assert media_package_id(pb) != id_a                        # 重编码（不同内容）失效
    with pytest.raises(ValueError):
        media_package_id(tmp_path / "missing.mp4")
    # remux 保 id 是结构性性质：id 只吃流参数 + 包元数据（pts/dts/size/关键帧），
    # remux 原样拷贝这些——pyav 19 的输出 API 无包拷贝 remux 路径，不在此造容器测。


# ---------------- minimaxh3 写侧钩子 ----------------
def test_family_write_side_hook(tmp_path, monkeypatch):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents
    from neolab.families.minimaxh3 import save_continuation

    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path))
    req = VideoRequest(prompt="t", width=64, height=64, frames=22, fps=24, quant="int8")
    lt, lh, lw = 7, 4, 4
    rows_per_frame = (lh // 2) * (lw // 2)
    latents = torch.randn(1, 24, lt, lh, lw)
    video_rows = patchify_video_latents(latents, (1, 2, 2))
    cond_video = torch.full((rows_per_frame, 96), 999.0)        # 条件行不进记录
    audio = torch.randn(2, 37, 32)
    audio_rows = audio.reshape(-1, 32)                          # channel-major 行表
    cond_audio = torch.full((2, 32), 999.0)
    res = {"x": [torch.cat([cond_video, video_rows]),
                 torch.cat([cond_audio, audio_rows])],
           "meta": {"grid": [lt, lh, lw], "num_audio": 37,
                    "n_cond_v": rows_per_frame, "n_cond_a": 2}}
    mp4 = tmp_path / "seg1.mp4"
    _make_small_mp4(mp4)
    info = {"model_identities": {"dit": {"identity": [1, 2, 3, 4, 5], "fingerprint": "fp"}}}
    out = save_continuation({}, req, res, mp4, info)
    assert out["id"] == media_package_id(mp4)
    loaded = continuation.load_record(out["id"])
    assert loaded is not None
    got = loaded["tensors"]["video_hi"]
    assert list(got.shape) == [1, 24, 7, 4, 4]
    assert torch.allclose(got.float(), latents, atol=1e-2)      # unpatchify 无损 + 条件行排除
    got_audio = loaded["tensors"]["audio"]
    assert list(got_audio.shape) == [2, 32, 37]
    assert torch.allclose(got_audio.float(), audio.permute(0, 2, 1), atol=1e-2)
    meta = loaded["metadata"]
    assert meta["identity"]["dit"] == info["model_identities"]["dit"]
    assert meta["identity"]["quant"] == "int8"
    assert meta["geometry"]["audio_overlap_ticks"] == 37        # round(22*40/24)
    assert meta["geometry"]["grid"] == [7, 4, 4]
    assert meta["chain"] == {"segment": 1, "frame_origin": 0, "audio_origin": 0}


def test_family_hook_rejects_short_target(tmp_path, monkeypatch):
    from neolab.families.minimaxh3 import save_continuation

    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path))
    req = VideoRequest(prompt="t", width=64, height=64, frames=22, fps=24)
    mp4 = tmp_path / "seg1.mp4"
    _make_small_mp4(mp4)
    res = {"x": [torch.zeros(4, 96), torch.zeros(74, 32)],
           "meta": {"grid": [7, 4, 4], "num_audio": 37, "n_cond_v": 0, "n_cond_a": 0}}
    with pytest.raises(EngineError) as exc:
        save_continuation({}, req, res, mp4, {})
    assert exc.value.code == "continuation_invalid"