"""视频引擎契约验收（M7 门 G1/G3/G4）：请求校验、帧网格、多流采样、锚点几何、出片统计。

全部 CPU 侧：不装载权重、不碰 GPU。GPU 侧判据在 `scripts/m7_video_smoke.py`（G5）。
口径重点：能力位不足必须显式失败（锚点/参考/CFG/TAE/上采样各自独立 code），
多流采样对条件行透明，锚点几何 = 官方首帧拉伸 / 尾帧 cover-crop。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neolab.core.api import EngineAPI  # noqa: E402
from neolab.families import KREA2, MINIMAXH3, QWEN21  # noqa: E402
from neolab.families.base import EngineError  # noqa: E402
from neolab.families.minimaxh3 import anchor_pixels  # noqa: E402
from neolab.core.jobs import JobStore  # noqa: E402
from neolab.core.sampler import (sample, sample_streams, simple_sigmas, time_shift_sigma)  # noqa: E402
from neolab.core.schema import GenerateRequest, VideoRequest, validate, validate_video  # noqa: E402
from neolab.core.video import video_stats, write_mp4  # noqa: E402


def vreq(**kw):
    base = dict(prompt="a cat walking on the beach", width=480, height=256, frames=22,
                steps=8, seed=0, family="minimax_h3")
    base.update(kw)
    return VideoRequest(**base)


def test_video_request_round_trip_and_unknown_field():
    r = vreq()
    d = r.to_dict()
    assert VideoRequest.from_dict(d) == r
    assert {"prompt", "frames", "fps", "first_frame", "last_frame", "keyframe_noise",
            "ref_images", "ref_videos", "ref_audios", "tae", "upscale", "quant"} <= set(d)
    with pytest.raises(EngineError) as exc:
        VideoRequest.from_dict({"prompt": "x", "nope": 1})
    assert exc.value.code == "request_field_unknown"
    with pytest.raises(EngineError) as exc:
        VideoRequest.from_dict({"prompt": "  "})
    assert exc.value.code == "request_invalid"


def test_video_grid_is_the_frame_rule():
    """帧网格 = 出厂视频 VAE 的 17n+5 <-> 5n+2，与 video_frames 互逆、越格显式失败。"""
    ls = MINIMAXH3.latent
    assert ls.video_grid(22, 256, 480) == (7, 16, 30)
    assert ls.video_grid(39, 256, 480) == (12, 16, 30)
    assert ls.video_frames(7) == 22 and ls.video_frames(12) == 39
    assert ls.video_tokens(22, 256, 480) == 7 * 16 * 30 // 4
    with pytest.raises(EngineError) as exc:
        ls.video_grid(22, 254, 480)
    assert exc.value.code == "size_not_aligned"
    # 越格帧数绝不向下取整（静默改帧数会让 UI 时长与产物不一致）；n=0 的 5 帧 VAE 解不出
    for f in (1, 5, 17, 21, 40, 400):
        with pytest.raises(EngineError) as exc:
            ls.video_grid(f, 256, 480)
        assert exc.value.code == "frames_invalid", f
    # 图像家族 frames_chunk=0：帧网格退化成单帧
    assert KREA2.latent.video_grid(1, 576, 1024)[0] == 1


def test_video_validation_is_exp_failure():
    """能力位/参数不足逐条显式失败，绝不静默降级。"""
    cases = [
        (dict(cfg=4.0), "cfg_out_of_range"),                      # guidance 蒸馏权重无负向分支
        (dict(negative="ugly"), "capability_unsupported"),
        (dict(frames=3), "frames_invalid"),                       # 越格：不在 17n+5 网格上
        (dict(frames=5), "frames_invalid"),                       # n=0：latent 2 解不出（VAE 0 chunk）
        (dict(frames=17), "frames_invalid"),                      # 越格：17 不在 17n+5 上
        (dict(frames=400), "frames_invalid"),                     # 越窗：> 362
        (dict(audio=False), "capability_unsupported"),            # 双流恒出音轨，不静默丢
        (dict(quant="fp4"), "quant_unsupported"),
        (dict(keyframe_noise=1.5), "request_invalid"),
        # er_sde/beta 已声明为家族能力面（VDN 8 步契约）——裸用不再死于 schema 门，
        # 死于 validate_request 的配对拒（契约面只对带 vdn_stage 的请求成立）
        (dict(sampler="er_sde"), "vdn_pairing_violation"),
        (dict(scheduler="beta"), "vdn_pairing_violation"),
        (dict(fps=0), "request_invalid"),
    ]
    for kw, code in cases:
        with pytest.raises(EngineError) as exc:
            validate_video(vreq(**kw), MINIMAXH3)
        assert exc.value.code == code, kw
    # 参考面上限（9/3/3）
    with pytest.raises(EngineError) as exc:
        validate_video(vreq(ref_images=[f"{i}.png" for i in range(10)]), MINIMAXH3)
    assert exc.value.code == "refs_limit"
    with pytest.raises(EngineError) as exc:
        validate_video(vreq(ref_videos=["a.mp4", "b.mp4", "c.mp4", "d.mp4"]), MINIMAXH3)
    assert exc.value.code == "refs_limit"
    # 空路径 = 参数错，不是能力位
    with pytest.raises(EngineError) as exc:
        validate_video(vreq(ref_images=[""]), MINIMAXH3)
    assert exc.value.code == "request_invalid"


def test_image_family_rejects_video_request():
    """出图家族收到视频请求 = 显式失败（媒体位分派，不静默走出图管线）。"""
    for spec in (KREA2, QWEN21):
        with pytest.raises(EngineError) as exc:
            validate_video(vreq(family=spec.id), spec)
        assert exc.value.code == "capability_unsupported"
    # 反向：视频家族收到出图请求也显式失败
    with pytest.raises(EngineError) as exc:
        validate(GenerateRequest(prompt="x", family="minimax_h3"), MINIMAXH3)
    assert exc.value.code == "capability_unsupported"


def test_anchor_capability_gate_is_per_feature():
    """锚点与全参考是两条独立能力位：锚点在 M7 验收，全参考在 M8 前必须显式失败。"""
    v = validate_video(vreq(first_frame="a.png"), MINIMAXH3)
    assert v["anchors"] == ("first",)
    v = validate_video(vreq(first_frame="a.png", last_frame="b.png"), MINIMAXH3)
    assert v["anchors"] == ("first", "last") and v["keyframe_noise"] == 0.999
    for spec in (KREA2, QWEN21):
        with pytest.raises(EngineError) as exc:
            validate_video(vreq(family=spec.id, first_frame="a.png"), spec)
        assert exc.value.code == "capability_unsupported"
    # TAE / latent 上采样同样走能力位
    assert validate_video(vreq(tae=True), MINIMAXH3)["req"].tae is True
    assert validate_video(vreq(upscale=2.0), MINIMAXH3)["req"].upscale == 2.0


def test_validate_video_normalizes_the_plan():
    v = validate_video(vreq(), MINIMAXH3)
    assert v["shift"] == 12.0 and v["shift_audio"] == 3.0
    assert v["grid"] == (7, 16, 30) and v["tokens"] == 840
    assert v["decoded_frames"] == 22 and v["fps"] == 24
    assert v["anchors"] == () and "variant_hint" not in v
    assert v["req"].quant == "int8"
    assert validate_video(vreq(shift=8.0), MINIMAXH3)["shift"] == 8.0


def test_variant_is_family_reported_not_filename_sniffed():
    """训练变体单一真源 = 家族自报的契约键 `assets["variant"]`（P1-b）。

    核心侧零变体名、零文件名嗅探；家族侧是唯一生产者。三条来源里核心文件名嗅探与
    schema 的 `variant_hint` 死键都已删除 —— 变体名是家族知识，只准住在 families/。
    """
    core = (ROOT / "src/neolab/core/video.py").read_text(encoding="utf-8")
    assert "fl2va" not in core and "ref2va" not in core
    assert '.get("variant")' in core
    family = (ROOT / "src/neolab/families/minimaxh3.py").read_text(encoding="utf-8")
    assert 'assets["variant"] = variant_of(' in family
    schema = (ROOT / "src/neolab/core/schema.py").read_text(encoding="utf-8")
    assert "variant_hint" not in schema



def test_streams_sigmas_match_validated_h3_baseline():
    """sigma 表逐位对齐已验脚本：视频 shift 12 的 simple 表 + 音频 shift 3 的平移表。"""
    from neolab.parts.h3.sigmas import comfy_simple_sigmas

    for steps in (4, 8, 25):
        assert simple_sigmas(steps, 12.0) == comfy_simple_sigmas(steps, shift=12.0)
    a = [time_shift_sigma(s, 12.0, 3.0) for s in simple_sigmas(8, 12.0)]
    assert a[0] == 1.0 and a[-1] == 0.0 and a == sorted(a, reverse=True)
    assert simple_sigmas(8, 12.0)[1] != a[1]  # 两条流确实是两张表


def test_stream_rows_match_packed_indices(tmp_path, monkeypatch):
    """流行数必须等于打包索引长度：模型 forward 用 index_copy 把行散射进序列，两者不等直接崩。
    `build_packed_sequence` 的 audio_channels 是声道数（2），当 32 通道传会让 audio_indices 放大 16 倍。
    """
    import neolab.families.minimaxh3 as m7

    req = vreq()
    monkeypatch.setattr(m7, "EMBEDS_CACHE", tmp_path)
    # 缓存键含锚点/画布/视觉归一化指纹（M7 锚点腿与纯文本腿不能共用 embeds），
    # 测试直接走家族自己的键函数，不复制哈希口径。
    cache = m7._embeds_cache_path({}, req.prompt, (), req.height, req.width)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"embeds": torch.zeros(1, 7, 5120),
                "tags": torch.ones(7, dtype=torch.long),
                "ids": list(range(7))}, cache)
    cond = MINIMAXH3.condition({}, req, "cpu", torch.float32)
    prep = MINIMAXH3.prepare_streams({}, req, cond, "cpu", torch.float32)
    assert cond["embeds_source"] == "cache" and cond["num_text"] == 7
    assert cond["num_audio"] == 37 and cond["n_cond_v"] == 0 and cond["n_cond_a"] == 0
    assert len(cond["layout"]["video_indices"]) == prep["streams"][0].shape[0] == 840
    assert len(cond["layout"]["audio_indices"]) == prep["streams"][1].shape[0] == 74
    # 打包序列长度 = text + 条件视频行 + 音频行 + 目标视频行
    assert len(cond["layout"]["position_ids"]) == 7 + 74 + 840
    # TE 身份进键：换 TE 文件 / dtype / 装载档 / 取层，缓存必须失效（命中会完全跳过 TE）
    other = {"te_path": "F:\\models\\text_encoders\\other_te.safetensors",
             "te_dtype": "torch.float16", "te_layer": 64}
    assert m7._embeds_cache_path(other, req.prompt, (), req.height, req.width) != cache
    # 装载档单独一例：同一份 TE 文件、同一 dtype，int8 码直挂与 bf16 反量化的 hidden 不同，
    # 键里少了这一位就会拿旧档的 embeds 喂新档（静默错条件）
    quant_only = {"te_path": "F:\\models\\text_encoders\\other_te.safetensors",
                  "te_dtype": "torch.float16", "te_layer": 64, "te_quant": "bf16"}
    assert m7._embeds_cache_path(quant_only, req.prompt, (), req.height, req.width) != cache
    assert m7._te_fingerprint({}) == "|te=?|dt=?|q=?|layer=?"
    assert m7._te_fingerprint({"te_quant": "int8"}) == "|te=?|dt=?|q=int8|layer=?"


def test_condition_role_filter_skips_te_on_embeds_cache_hit(tmp_path, monkeypatch):
    """命中 embeds 磁盘缓存 → 条件阶段不装 TE（省冷启 ~11s+ 与 32B 内存争用）。

    保守边界：未命中 / 带参考（ref2va 的 ref 缓存另算）/ plato donor 都保留 TE。"""
    import neolab.families.minimaxh3 as m7

    req = vreq()
    monkeypatch.setattr(m7, "EMBEDS_CACHE", tmp_path)
    ident = {"te_path": "te"}
    monkeypatch.setattr(m7, "_te_identity", lambda paths, options, dtype: ident)
    opts = {"quant": "int8"}
    roles = ("te", "video_vae")
    # 未命中：保留 TE
    assert m7.condition_role_filter(req, {}, opts, roles, torch.float32) == roles
    # 写入缓存（同一 _embeds_cache_path 键）→ 命中：丢 te，只留其它条件角色
    cache = m7._embeds_cache_path(ident, req.prompt, (), req.height, req.width)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"embeds": torch.zeros(1, 1, 8), "tags": torch.zeros(1, dtype=torch.long),
                "ids": [0]}, cache)
    assert m7.condition_role_filter(req, {}, opts, roles, torch.float32) == ("video_vae",)
    # 带参考（ref2va）：ref 缓存另算，保守保留 TE
    monkeypatch.setattr(m7, "_ref_specs", lambda r: [{"kind": "image", "path": "x"}])
    assert m7.condition_role_filter(req, {}, opts, roles, torch.float32) == roles
    # plato donor：身份走 key 元数据，保留 TE
    monkeypatch.setattr(m7, "_ref_specs", lambda r: [])
    assert m7.condition_role_filter(req, {}, {"plato_key": "k"}, roles, torch.float32) == roles


def test_sample_streams_is_family_agnostic():
    """多流循环：N 条流共用一次 step_fn，每流独立 sigma 表，首步速度场逐位判自洽。"""
    g = torch.Generator().manual_seed(0)
    video = torch.randn(1, 1, 5, 8, 10, 24, generator=g)
    audio = torch.randn(1, 10, 32, generator=g)
    sv, sa = [1.0, 0.8, 0.4, 0.0], [1.0, 0.6, 0.3, 0.0]
    calls = []

    def step_fn(i, sig, xs):
        calls.append((i, list(sig), [x.shape for x in xs]))
        return [torch.full(xs[0].shape, float(i + sig[0])),
                torch.full(xs[1].shape, float(i + sig[1]))]

    res = sample_streams(step_fn, [video, audio], [sv, sa], "euler", check_determinism=True)
    assert len(res["x"]) == 2 and res["x"][0].shape == video.shape
    assert res["first_step_bitwise"] is True
    assert len(res["trajectory"]) == 3 and len(res["trajectory"][0]) == 2
    # check_determinism 会让第 0 步多跑一次前向：calls = [step0, step0, step1, step2]
    assert len(calls) == 4 and calls[0][1] == [1.0, 1.0] and calls[3][1] == [0.4, 0.3]
    # 条件行式冻结：速度场为 0 的行必须逐位不动
    def step_fn2(i, sig, xs):
        v = torch.full(xs[0].shape, 0.5)
        v[:, :, 0] = 0.0          # 第 0 行 = 条件行
        return [v]

    res2 = sample_streams(step_fn2, [video], [sv], "euler")
    assert torch.equal(res2["x"][0][0, :, 0], video[0, :, 0])
    assert not torch.equal(res2["x"][0][0, :, 1], video[0, :, 1])


def test_sample_streams_contract_errors():
    x = torch.zeros(1, 4)
    sg = [1.0, 0.0]
    with pytest.raises(EngineError) as exc:
        sample_streams(lambda i, s, xs: [torch.zeros(1, 4)], [], [], "euler")
    assert exc.value.code == "streams_empty"
    with pytest.raises(EngineError) as exc:
        sample_streams(lambda i, s, xs: [torch.zeros(1, 4)], [x], [sg, sg], "euler")
    assert exc.value.code == "streams_mismatch"
    with pytest.raises(EngineError) as exc:
        sample_streams(lambda i, s, xs: [torch.zeros(1, 4)], [x, x], [sg, [1.0, 0.5, 0.0]], "euler")
    assert exc.value.code == "streams_steps_mismatch"
    with pytest.raises(EngineError) as exc:
        sample_streams(lambda i, s, xs: [], [x], [sg], "euler")
    assert exc.value.code == "streams_mismatch"
    with pytest.raises(EngineError) as exc:
        sample_streams(lambda i, s, xs: [torch.zeros(1, 4)], [x], [[1.0]], "euler")
    assert exc.value.code == "sigmas_empty"
    with pytest.raises(EngineError) as exc:
        sample_streams(lambda i, s, xs: [torch.zeros(1, 4)], [x], [sg], "dpmpp")
    assert exc.value.code == "kernel_unsupported"


def test_single_stream_sample_is_unchanged():
    """出图管线（N=1）与多流循环逐位同：M6 的出图口径不因 M7 改动。"""
    g = torch.Generator().manual_seed(7)
    x = torch.randn(1, 16, 8, 8, generator=g)
    sg = simple_sigmas(6, 1.0)
    fn = lambda xx, s: torch.sin(xx) * s
    a = sample(fn, x, sg, "euler", check_determinism=True)
    b = sample_streams(lambda i, s, xs: [fn(xs[0], s[0])], [x], [sg], "euler",
                       check_determinism=True)
    assert torch.equal(a["x"], b["x"][0])
    assert a["trajectory"] == [row[0] for row in b["trajectory"]]
    assert a["first_step_bitwise"] is True and b["first_step_bitwise"] is True



def test_anchor_geometry_is_official_first_and_last(tmp_path):
    """首帧 = 等比拉伸填满；尾帧 = 等比放大后中心裁剪（官方 cover crop）。"""
    from PIL import Image

    src = tmp_path / "anchor.png"
    arr = np.zeros((100, 200, 3), dtype=np.uint8)
    arr[:, :, 0] = 255          # 纯红，便于检查值域
    Image.fromarray(arr, "RGB").save(src)
    first = anchor_pixels(str(src), 256, 480, "first")
    last = anchor_pixels(str(src), 256, 480, "last")
    assert first.shape == last.shape == (1, 3, 1, 256, 480)
    # 值域是官方 `encode_vae_condition` 的像素约定（ImageNet 归一化），不是 [-1,1]
    assert [round(float(first[0, c].mean()), 4) for c in range(3)] == [2.2489, -2.0357, -1.8044]
    assert torch.equal(first, last)  # 纯色图两条几何路径必然同值
    with pytest.raises(EngineError) as exc:
        anchor_pixels(str(tmp_path / "missing.png"), 256, 480, "first")
    assert exc.value.code == "anchor_not_found"
    with pytest.raises(EngineError) as exc:
        anchor_pixels(str(src), 256, 480, "middle")
    assert exc.value.code == "anchor_invalid"


def test_video_stats_flags_flat_static_silent():
    frames = torch.zeros(3, 5, 16, 16)
    st = video_stats(frames, torch.zeros(2, 1000))
    assert st["flat"] and st["static"] and st["audio_silent"] and st["motion"] == 0.0
    g = torch.Generator().manual_seed(1)
    frames = torch.rand(3, 5, 16, 16, generator=g)
    st = video_stats(frames, torch.randn(2, 1000, generator=g) * 0.1)
    assert not st["flat"] and not st["static"] and not st["audio_silent"]
    assert st["motion"] > 0 and st["audio_rms"] > 0
    st = video_stats(frames, torch.zeros(2, 1000))
    assert st["audio_silent"] and not st["flat"]


def test_mp4_container_is_written(tmp_path):
    """容器封装走 pyav（x264 + aac）：产物存在且非空。"""
    g = torch.Generator().manual_seed(2)
    frames = torch.rand(3, 9, 32, 32, generator=g)
    out = tmp_path / "probe.mp4"
    write_mp4(out, frames, torch.randn(2, 2048, generator=g) * 0.2, 24, 44100)
    assert out.is_file() and out.stat().st_size > 1000


def test_jobs_carry_kind():
    """作业类型进快照：同一串行队列跑 image / video 两条管线。"""
    seen = []
    store = JobStore(lambda job: (seen.append(job.kind),
                                  {"artifacts": [], "metrics": {"kind": job.kind}})[1])
    vid = store.submit(vreq(), kind="video")
    for _ in range(200):
        if store.get(vid.id).status in ("succeeded", "failed"):
            break
        time.sleep(0.05)
    snap = store.get(vid.id).snapshot()
    assert snap["kind"] == "video" and snap["metrics"]["kind"] == "video"
    assert seen == ["video"]


def test_ref_images_pass_validation_and_geometry(tmp_path):
    """图参考（M8a）：能力位分位校验、短边重采样几何、ref2va 布局行数。"""
    from PIL import Image

    from neolab.families.minimaxh3 import _ref_layout
    from neolab.parts.h3.visual import reference_pixels

    v = validate_video(vreq(ref_images=["a.png"]), MINIMAXH3)
    assert v["refs"]["ref_images"] == ["a.png"]
    # 视频/音频参考（M8b/M8c）也过校验
    v = validate_video(vreq(ref_videos=["b.mp4"], ref_audios=["c.wav"]), MINIMAXH3)
    assert v["refs"]["ref_videos"] == ["b.mp4"] and v["refs"]["ref_audios"] == ["c.wav"]
    # 参考图不绑定目标画布：短边 512、两轴 32 对齐、LANCZOS。
    src = tmp_path / "ref.png"
    arr = np.zeros((100, 200, 3), dtype=np.uint8)
    arr[:, :, 0] = 255
    Image.fromarray(arr, "RGB").save(src)
    px = reference_pixels(str(src))
    assert px.shape == (1, 3, 1, 512, 1024)
    assert 0.0 <= float(px.min()) and float(px.max()) <= 1.0
    # ref2va 布局：1 张 512x512 参考 = 256 条视频条件行，音频条件行 0，目标 840+74。
    pos, _tags, video_idx, audio_idx, _text_idx, n_cv, n_ca = _ref_layout(
        [{"kind": "image", "path": "a.png"}], [(1, 32, 32)], [], 7, 16, 30, 37, [1] * 7)
    assert n_cv == 256 and n_ca == 0
    assert pos.shape == (7 + 256 + 74 + 840, 3)
    assert video_idx.shape[0] == 256 + 840 and audio_idx.shape[0] == 74
    assert torch.equal(pos[7:7 + 256, 0], torch.full((256,), 7.0, dtype=torch.float64))


def test_ref_media_normalization_contract(tmp_path):
    """M8b/c：24fps -> 17n+5、2fps 时间戳块、参考音频行数、mono 上混 stereo。"""
    from neolab.families.minimaxh3 import _ref_audio_rows
    from neolab.media.refs import decode_audio, normalize_video_frames, sample_video_blocks

    frames = np.zeros((60, 64, 96, 3), dtype=np.uint8)
    out = normalize_video_frames(frames, 30.0, 60)      # 30fps -> 24fps -> 17*2+5
    assert out.shape[0] == 39 and out.shape[1] % 32 == 0 and out.shape[2] % 32 == 0
    sampled, stamps = sample_video_blocks(out)          # 2 fps -> 4 帧 -> 2 块
    assert len(sampled) == 4 and len(stamps) == 2
    assert stamps[0] == 0.25 and stamps[1] == 1.25
    assert _ref_audio_rows({"kind": "audio", "audio": torch.zeros(2, 29333)}) == 74
    assert _ref_audio_rows({"kind": "video", "audio": None}) == 0
    # mono 上混 stereo：音频条件行数公式固定按双声道算（单声道文件也出 2 行/帧）
    import wave

    mono = tmp_path / "mono.wav"
    with wave.open(str(mono), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(32000)
        f.writeframes(np.zeros(32000, dtype=np.int16).tobytes())
    assert tuple(decode_audio(mono).shape) == (2, 32000)


def test_ensure_asset_reloads_evicted_role():
    """`_ensure_asset`：读角色资产，空（被 host_ram 闸整卸逐出）→ 经核心 ensure 缝重读；
    仍空 → None（调用方显式报，不静默回落）。条件阶段的 VAE 在 DiT 装载期可能被让卡逐出，
    锚点 / 参考行在采样期才消费 —— 不经这条缝就拿到 None 显式 `model_required`（实测 8d515afe）。"""
    from neolab.core.pipeline import ENSURE_OPTION
    from neolab.families.minimaxh3 import _ensure_asset

    calls = []

    def ensure(role):
        calls.append(role)
        return "reloaded-" + role

    assert _ensure_asset({ENSURE_OPTION: ensure}, "video_vae") == "reloaded-video_vae"
    assert calls == ["video_vae"], "空角色经 ensure 缝重读"
    assert _ensure_asset({"video_vae": "obj", ENSURE_OPTION: ensure}, "video_vae") == "obj"
    assert calls == ["video_vae"], "在场角色不走缝"
    assert _ensure_asset({}, "video_vae") is None, "无缝且空 -> None（调用方显式报）"


def test_ref_media_error_paths(tmp_path):
    """M8b/c：参考视频/音频的解码失败是显式错误（不静默丢参考）。"""
    from PIL import Image

    import neolab.families.minimaxh3 as mh3
    from neolab.core.video import write_mp4
    from neolab.media.refs import decode_audio, decode_video_frames, normalize_video_frames

    with pytest.raises(ValueError, match="ref_video_not_found"):
        decode_video_frames(tmp_path / "nope.mp4")
    with pytest.raises(ValueError, match="ref_audio_not_found"):
        decode_audio(tmp_path / "nope.wav")
    # 有效帧数不足 17n+5 下界（n>=1 -> 22 帧）：显式失败，绝不产出负的 latent 帧数
    short = tmp_path / "short.mp4"
    write_mp4(short, torch.zeros(3, 9, 32, 32), torch.zeros(2, 800), 24, 32000)
    frames, fps = decode_video_frames(short)
    assert 3 <= frames.shape[0] < 22          # x264 会补齐时间轴，但远不到 17*1+5
    with pytest.raises(ValueError, match="ref_video_invalid"):
        normalize_video_frames(frames, fps, 22)
    # 没有音轨的文件当音频参考 = 显式失败（视频参考允许无音轨：音频条件行 0）
    png = tmp_path / "ref.png"
    Image.fromarray(np.zeros((64, 64, 3), np.uint8), "RGB").save(png)
    assert decode_audio(png) is None
    with pytest.raises(ValueError, match="ref_audio_invalid"):
        mh3._prepare_ref_media(vreq(ref_audios=[str(png)]), [{"kind": "audio", "path": str(png)}])


def test_pure_audio_reference_is_rejected(tmp_path):
    """M8c：纯音频参考必须伴随图/视频（官方校验）= capability_unsupported。"""
    import wave

    import neolab.families.minimaxh3 as mh3

    wav = tmp_path / "ref.wav"
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(32000)
        f.writeframes(np.zeros((32000, 2), dtype=np.int16).tobytes())
    with pytest.raises(EngineError) as exc:
        mh3.condition({"variant": "ref2va"}, vreq(ref_audios=[str(wav)]), "cpu",
                      torch.float32)
    assert exc.value.code == "capability_unsupported"
    assert "纯音频" in str(exc.value)


def test_api_video_submit_validates_before_queueing():
    api = EngineAPI(device="cpu", out_root="reports/engine")
    for payload, code in (
            ({"prompt": "x", "family": "krea2", "frames": 17}, "capability_unsupported"),
            ({"prompt": "x", "family": "minimax_h3", "cfg": 3.0}, "cfg_out_of_range"),
            ({"prompt": "x", "family": "minimax_h3", "frames": 3}, "frames_invalid"),
            ({"prompt": "x", "family": "minimax_h3", "sampler": "dpm"}, "sampler_unsupported"),
            ({"prompt": "", "family": "minimax_h3"}, "request_invalid")):
        with pytest.raises(EngineError) as exc:
            api.submit_video(payload)
        assert exc.value.code == code, payload
    assert api.jobs() == []  # 校验失败的请求不进队列
