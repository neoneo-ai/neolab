"""continuation 前缀钉扎 + 请求面（plan §10.4 Phase 2）的 Tier A 测试：零 GPU、零真实模型。

覆盖面：hook 纯函数语义（overlap 行覆写 / clone 不污染流 / 时钟 unique+inverse 重建 /
失活纯放行）、记录解析与校验（missing/geometry/identity 显式拒 + 链时钟接力）、
路线校验（pi_flow 拒 / overlap 外无新内容拒）、能力位闸、写侧记录链接力。
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import continuation
from neolab.core.manifest import ENGINE_VERSION
from neolab.core.schema import VideoRequest, validate_video
from neolab.families import KREA2, MINIMAXH3
from neolab.families.base import (Capabilities, EngineError, FamilySpec, LatentSpec,
                                  RoleSpec, SamplingSpec)
from neolab.media.refs import media_package_id
from neolab.parts.h3.continuation import CLEAN_T, CONTINUATION_ATTR, attach_continuation_hook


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


# ---------------- hook 纯函数语义 ----------------
class _Probe(torch.nn.Module):
    def forward(self, **kw):
        return kw


def _hook_case():
    torch.manual_seed(0)
    model = _Probe()
    state = attach_continuation_hook(model)
    v_rows = torch.arange(4 * 96, dtype=torch.float32).reshape(4, 96)
    a_rows = torch.arange(2 * 2 * 32, dtype=torch.float32).reshape(2, 2, 32)
    hidden = torch.randn(1, 12, 96)          # n_v=2 + 10 目标行，overlap = 行 2..5
    audio = torch.randn(1, 13, 32)           # n_a=1 + 2*6 目标行；overlap = 行 1..2 与 7..8
    hidden0, audio0 = hidden.clone(), audio.clone()
    ts = torch.tensor([0.25, 0.75])
    seq = 25
    idx = torch.tensor([i % 2 for i in range(seq)])
    state["payload"] = {"n_cond_v": 2, "n_cond_a": 1, "overlap_rows": 4,
                        "audio_ticks": 2, "num_audio": 6,
                        "video_rows": v_rows, "audio_rows": a_rows,
                        "video_packed": torch.arange(2, 6),
                        "audio_packed": torch.tensor([13, 14, 19, 20])}
    state["active"] = True
    return model, state, hidden, audio, hidden0, audio0, ts, idx, v_rows, a_rows


def test_hook_pins_overlap_rows_and_rebuilds_clock():
    model, state, hidden, audio, hidden0, audio0, ts, idx, v_rows, a_rows = _hook_case()
    got = model(hidden_states=hidden, audio_hidden_states=audio,
                timestep=ts, timestep_indices=idx)
    # ① overlap 行覆写（视频连续头部 / 音频逐声道）
    assert torch.equal(got["hidden_states"][0, 2:6], v_rows)
    assert torch.equal(got["audio_hidden_states"][0, 1:3], a_rows[0])
    assert torch.equal(got["audio_hidden_states"][0, 7:9], a_rows[1])
    # 非 overlap 行原样
    assert torch.equal(got["hidden_states"][:, :2], hidden0[:, :2])
    assert torch.equal(got["hidden_states"][:, 6:], hidden0[:, 6:])
    assert torch.equal(got["audio_hidden_states"][:, 0], audio0[:, 0])
    assert torch.equal(got["audio_hidden_states"][:, 3:7], audio0[:, 3:7])
    assert torch.equal(got["audio_hidden_states"][:, 9:], audio0[:, 9:])
    # clone 纪律：原流存储零污染
    assert torch.equal(hidden, hidden0) and torch.equal(audio, audio0)
    # ③ 时钟重建：overlap packed 位置 = CLEAN_T，其余行 timestep 不变
    row_t = got["timestep"].index_select(0, got["timestep_indices"])
    pinned = torch.cat([torch.arange(2, 6), torch.tensor([13, 14, 19, 20])])
    others = torch.tensor([i for i in range(25) if i not in set(pinned.tolist())])
    assert torch.all(row_t[pinned] == CLEAN_T)
    assert torch.allclose(row_t[others], ts.index_select(0, idx)[others])
    assert got["timestep_indices"].shape == idx.shape


def test_hook_inactive_is_passthrough_and_attach_idempotent():
    model, state, hidden, audio, *_ = _hook_case()
    state["active"] = False
    got = model(hidden_states=hidden, audio_hidden_states=audio,
                timestep=torch.tensor([0.5]), timestep_indices=torch.zeros(25, dtype=torch.long))
    assert got["hidden_states"] is hidden          # 失活 = 纯放行（同一对象，零行为变化）
    assert attach_continuation_hook(model) is state
    assert len(model._forward_pre_hooks) == 1      # 重复 attach 不叠 hook


# ---------------- 记录解析与校验 ----------------
def _save_record(rid, *, fps=24, grid=(12, 2, 2), frames=39, ticks=37,
                 fingerprint="fp1", quant="int8", family="minimax_h3", engine=ENGINE_VERSION,
                 segment=1, frame_origin=0, audio_origin=0):
    torch.manual_seed(1)
    video_hi = torch.randn(1, 24, 7, grid[1], grid[2])
    audio = torch.randn(2, 32, ticks)
    continuation.save_record(rid, {"video_hi": video_hi, "audio": audio}, {
        "geometry": {"frames": frames, "fps": fps, "height": 64, "width": 64,
                     "grid": list(grid), "latent_channels": 24, "audio_channels": 32,
                     "overlap_frames": 22, "overlap_latent_frames": 7,
                     "audio_ticks_per_second": 40, "audio_overlap_ticks": ticks},
        "chain": {"segment": segment, "frame_origin": frame_origin, "audio_origin": audio_origin},
        "identity": {"dit": {"identity": [1, 2, 3, 4, 5], "fingerprint": fingerprint},
                     "quant": quant, "family": family, "engine": engine},
        "source_id": "seg1.mp4"})
    return video_hi, audio


def _cond(num_audio=65, n_cond_v=0, n_cond_a=0):
    n_v_rows, n_a_rows = 12, 2 * num_audio
    return {"grid": (12, 2, 2), "num_audio": num_audio, "n_cond_v": n_cond_v,
            "n_cond_a": n_cond_a,
            "layout": {"video_indices": torch.arange(n_v_rows),
                       "audio_indices": torch.arange(n_v_rows, n_v_rows + n_a_rows)}}


def _req(**kw):
    base = dict(prompt="t", frames=39, fps=24, quant="int8", continue_from="e" * 64)
    base.update(kw)
    return VideoRequest(**base)


def test_resolve_continuation_happy_and_chain_relay(tmp_path, monkeypatch):
    from neolab.families.minimaxh3 import _resolve_continuation
    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path))
    rid = "e" * 64
    video_hi, audio = _save_record(rid)
    ctx = _resolve_continuation({"dit_fingerprint": "fp1"}, _req(continue_from=rid),
                                _cond(), "cpu")
    # 链时钟接力：segment+1；origin = 记录 origin + 记录段长 − overlap；audio = round(×40/24)
    assert ctx["chain"] == {"segment": 2, "frame_origin": 17, "audio_origin": 28}
    assert ctx["video_rows"].shape == (7, 96)        # 7 潜帧 × 1 行/潜帧（2x2 网格）
    assert ctx["audio_rows"].shape == (2, 37, 32)
    assert ctx["overlap_rows"] == 7 and ctx["trim_frames"] == 22
    ai = _cond()["layout"]["audio_indices"]
    assert torch.equal(ctx["video_packed"], torch.arange(7))
    assert torch.equal(ctx["audio_packed"],
                       torch.cat([ai[:37], ai[65:102]]))   # 两声道各自头部 ticks
    # 存尾行表 = 记录张量的 patchify / channel-major 展开（fp16 打包口径）
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents
    want_v = patchify_video_latents(video_hi.float(), (1, 2, 2))
    assert torch.allclose(ctx["video_rows"], want_v, atol=0.01)
    assert torch.allclose(ctx["audio_rows"], audio.float().permute(0, 2, 1), atol=0.01)


def test_resolve_continuation_errors(tmp_path, monkeypatch):
    from neolab.families.minimaxh3 import _resolve_continuation
    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path))
    assets = {"dit_fingerprint": "fp1"}
    # 记录缺失 / 源路径不存在
    with pytest.raises(EngineError) as exc:
        _resolve_continuation(assets, _req(continue_from="e" * 64), _cond(), "cpu")
    assert exc.value.code == "continuation_missing"
    with pytest.raises(EngineError) as exc:
        _resolve_continuation(assets, _req(continue_from=str(tmp_path / "nope.mp4")),
                              _cond(), "cpu")
    assert exc.value.code == "continuation_missing"
    # 几何不符：fps / 画布 / ticks 放不下
    rid = "a1" + "0" * 62
    _save_record(rid, fps=30)
    with pytest.raises(EngineError) as exc:
        _resolve_continuation(assets, _req(continue_from=rid), _cond(), "cpu")
    assert exc.value.code == "geometry_mismatch"
    rid = "b2" + "0" * 62
    _save_record(rid, grid=(12, 4, 2))
    with pytest.raises(EngineError) as exc:
        _resolve_continuation(assets, _req(continue_from=rid), _cond(), "cpu")
    assert exc.value.code == "geometry_mismatch"
    rid = "c3" + "0" * 62
    _save_record(rid, ticks=80)
    with pytest.raises(EngineError) as exc:
        _resolve_continuation(assets, _req(continue_from=rid), _cond(num_audio=65), "cpu")
    assert exc.value.code == "geometry_mismatch"
    # 身份不符：指纹 / quant / 家族 / 引擎版本 / 当前指纹缺席
    rid = "d4" + "0" * 62
    _save_record(rid)
    for bad_assets, bad_req in (
            ({"dit_fingerprint": "other"}, _req(continue_from=rid)),
            (assets, _req(continue_from=rid, quant="bf16"))):
        with pytest.raises(EngineError) as exc:
            _resolve_continuation(bad_assets, bad_req, _cond(), "cpu")
        assert exc.value.code == "checkpoint_changed"
    rid = "77" + "0" * 62
    _save_record(rid, family="other_family")
    with pytest.raises(EngineError) as exc:
        _resolve_continuation(assets, _req(continue_from=rid), _cond(), "cpu")
    assert exc.value.code == "checkpoint_changed"
    rid = "e5" + "0" * 62
    _save_record(rid, engine="0.0")
    with pytest.raises(EngineError) as exc:
        _resolve_continuation(assets, _req(continue_from=rid), _cond(), "cpu")
    assert exc.value.code == "checkpoint_changed"
    rid = "f6" + "0" * 62
    _save_record(rid)
    with pytest.raises(EngineError) as exc:
        _resolve_continuation({}, _req(continue_from=rid), _cond(), "cpu")
    assert exc.value.code == "checkpoint_changed"


def test_resolve_continuation_via_mp4_path(tmp_path, monkeypatch):
    from neolab.families.minimaxh3 import _resolve_continuation
    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path))
    mp4 = tmp_path / "seg1.mp4"
    _make_small_mp4(mp4)
    rid = media_package_id(mp4)
    _save_record(rid)
    ctx = _resolve_continuation({"dit_fingerprint": "fp1"}, _req(continue_from=str(mp4)),
                                 _cond(), "cpu")
    assert ctx["record_id"] == rid


# ---------------- 路线校验（装载前） ----------------
def test_check_continuation_route():
    from neolab.families.minimaxh3 import _check_continuation_route
    _check_continuation_route(_req(continue_from=""), {"grid": (7, 2, 2)})   # 空 = 常规作业
    with pytest.raises(EngineError) as exc:
        _check_continuation_route(_req(scheduler="pi_flow"), {"grid": (12, 2, 2)})
    assert exc.value.code == "continuation_unsupported"
    with pytest.raises(EngineError) as exc:
        _check_continuation_route(_req(frames=22), {"grid": (7, 2, 2)})
    assert exc.value.code == "frames_invalid"
    _check_continuation_route(_req(frames=39), {"grid": (12, 2, 2)})         # 合法腿不拒


# ---------------- 能力位闸（核心 schema） ----------------
def _stub_video_family(cid, **caps):
    """最小视频家族桩（同 test_plato_wiring 口径；不 register，免污染全局家族集）。"""
    capabilities = Capabilities(t2i=False, video=True, **caps)
    return FamilySpec(
        id=cid, display="stub", media="video",
        roles=(RoleSpec("dit", True, "stub.safetensors"),),
        latent=LatentSpec(16, 8, 2, 32),
        sampling=SamplingSpec(1.0, ("euler",), ("simple",),
                              lambda steps, tokens, shift: [1.0, 0.0]),
        video_sampling={"frames_min": 1, "frames_max": 1000},
        capabilities=capabilities, quant_formats=("int8",), budget_peak_mib=1,
        detect=lambda k: False, cfg_from_header=lambda s: {},
        load_assets=lambda *a, **k: {}, condition=lambda *a, **k: {},
        prepare_latent=lambda *a, **k: {}, predict=lambda *a, **k: {},
        decode=lambda *a, **k: {})


def test_continue_from_capability_gate():
    r = VideoRequest.from_dict({"prompt": "x", "continue_from": "e" * 64})
    assert r.continue_from == "e" * 64 and VideoRequest.from_dict(r.to_dict()) == r
    fam = _stub_video_family("stubvid_nocont")
    with pytest.raises(EngineError) as exc:
        validate_video(VideoRequest(prompt="x", family="stubvid_nocont",
                                    continue_from="e" * 64, audio=False), fam)
    assert exc.value.code == "capability_unsupported"
    fam2 = _stub_video_family("stubvid_cont", continuation=True)
    v = validate_video(VideoRequest(prompt="x", family="stubvid_cont",
                                    continue_from="e" * 64, audio=False), fam2)
    assert v["req"].continue_from == "e" * 64
    # 空 continue_from 不触闸
    validate_video(VideoRequest(prompt="x", family="stubvid_nocont", audio=False), fam)


def test_manifest_exposes_continuation_capability():
    assert MINIMAXH3.to_dict()["capabilities"]["continuation"] is True
    assert KREA2.to_dict()["capabilities"]["continuation"] is False


# ---------------- 写侧记录链接力 ----------------
def test_save_continuation_chain_relay(tmp_path, monkeypatch):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents
    from neolab.families.minimaxh3 import save_continuation
    monkeypatch.setenv("NEO_CONTINUATION_ROOT", str(tmp_path))
    req = VideoRequest(prompt="t", width=64, height=64, frames=39, fps=24, quant="int8")
    lt, lh, lw = 12, 4, 4
    latents = torch.randn(1, 24, lt, lh, lw)
    video_rows = patchify_video_latents(latents, (1, 2, 2))
    num_audio = 65
    audio = torch.randn(2, num_audio, 32)
    res = {"x": [video_rows, audio.reshape(-1, 32)],
           "meta": {"grid": [lt, lh, lw], "num_audio": num_audio, "n_cond_v": 0,
                    "n_cond_a": 0,
                    "continuation": {"chain": {"segment": 2, "frame_origin": 17,
                                               "audio_origin": 28}}}}
    mp4 = tmp_path / "seg2.mp4"
    _make_small_mp4(mp4)
    out = save_continuation({}, req, res, mp4, {})
    loaded = continuation.load_record(out["id"])
    assert loaded is not None
    # 接力链随记录落账（且过核心 store 的时钟自洽校验：round(17*40/24)=28）
    assert loaded["metadata"]["chain"] == {"segment": 2, "frame_origin": 17,
                                           "audio_origin": 28}
    assert loaded["metadata"]["geometry"]["frames"] == 39
    assert loaded["metadata"]["geometry"]["audio_overlap_ticks"] == 37
    assert loaded["tensors"]["video_hi"].shape == (1, 24, 7, 4, 4)
    assert loaded["tensors"]["audio"].shape == (2, 32, 37)