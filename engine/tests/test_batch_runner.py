"""BatchRunner 验收（无 GPU）：条件批 TE 一次、采样批 DiT 全程驻留、解码批逐条隔离、settle 一次。

口径：批路径与单发共用家族钩子，编排不同——条件角色装一次、DiT 装一次批内不散、
解码前 DiT 只散一次、settle 只一次。桩 spec 与桩会话，不碰真权重、不碰卡。
"""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from neolab.core.batch import BatchRunner  # noqa: E402
from neolab.core.schema import BatchVideoRequest  # noqa: E402
from neolab.families.base import EngineError  # noqa: E402


class RecordingSession:
    """EngineSession 替身：记 get_assets / keep_role / settle / trim_pool 调用（不碰显存）。

    device=None：采样器在 GPU 机器上对 device="cpu" 会走 torch.cuda.synchronize("cpu") 炸
    （sampler 判据是机器级 cuda.is_available 而非 device 前缀）；None 让它跳过同步，桩钩子本就不读 device。
    """

    def __init__(self, assets=None):
        self.device = None
        self.dtype = torch.float32
        self.get_assets_calls = []
        self.keep_role_calls = []
        self.snapshots = []
        self.settle_calls = 0
        self.trim_pool_calls = []
        self.info = {}
        self._assets = assets if assets is not None else {"te": object(), "dit": object(),
                                                          "video_vae": object()}

    def get_assets(self, spec, paths, options=None, roles=None, progress=None):
        self.get_assets_calls.append(tuple(roles or ()))
        merged = dict(self._assets)
        for r in (roles or ()):
            merged.setdefault(r, object())
        return merged

    def keep_role(self, role, mode):
        self.keep_role_calls.append((role, mode))
        return (mode, 1024, False)

    def snapshot(self, stage):
        self.snapshots.append(stage)

    def fragmentation_guard(self, note="", threshold=0.25):
        return False

    def run_guarded(self, fn, context, **extra):
        return fn()

    def trim_pool(self, note="", fraction=0.75):
        self.trim_pool_calls.append(note)
        return True

    def start_job(self):
        self.info["stages"] = []

    def settle(self):
        self.settle_calls += 1

    def stage_seconds(self):
        return {}

    def status(self):
        return {}


def _sigmas(steps, tokens, shift):
    return [float(1.0 - i / steps) for i in range(steps + 1)]


def make_video_spec(decode_video=None, prepare_streams=None, predict_streams=None,
                    condition=None, condition_roles=("te", "video_vae"),
                    sampling_roles=("dit",), decode_roles=("video_vae",),
                    te_residency="cpu", dit_residency="cpu",
                    unload_dit_before_decode=True, te_unload_after_condition=True,
                    release_role_after_condition="te", release_role_before_decode="dit",
                    offload_after_condition=("video_vae",), condition_before_dit=True,
                    role_filter=None, apply_loras=None, release_loras=None, plugins=()):
    caps = SimpleNamespace(video=True, t2i=False, edit_multi_ref=False, negative_cfg=False,
                           plato_keys=False, keyframe_anchors=True, references=False,
                           ref_images=False, ref_videos=False, ref_audios=False,
                           tae_preview=False, latent_upscale=False, two_pass=False,
                           continuation=False, audio=True, lora=True)
    latent = SimpleNamespace(patch=2,
                            video_grid=lambda f, h, w: (max(1, (f - 5) // 17 + 1), 16, 30),
                            video_frames=lambda lt: (lt - 1) * 17 + 5,
                            tokens=lambda h, w: h * w // 4)
    sampling = SimpleNamespace(kernels=("euler",), schedulers=("simple",), cfg_min=1.0,
                              cfg_max=1.0, shift=1.0, sigmas=_sigmas, sigmas_by_scheduler={},
                              default_lora="", steps_by_scheduler={}, shift_video=1.0)

    def _prepare(assets, req, cond, device, dtype):
        return {"streams": [torch.zeros(1, 4, 8, 8), torch.zeros(1, 4)], "meta": {"k": 1}}

    def _predict(assets, xs, i, sig, cond, req, device, dtype):
        return [torch.zeros_like(x) for x in xs]

    def _decode(assets, x, req, device, dtype, meta=None):
        t, h, w = 22, 64, 64
        frames = torch.stack([torch.stack([torch.full((h, w), 0.2 + c * 0.1 + fi * 0.01)
                                           for fi in range(t)]) for c in range(3)])
        return {"frames": frames.clamp(0, 1), "waveform": torch.full((2, 1000), 0.1),
                "fps": 24, "sample_rate": 44100}

    return SimpleNamespace(
        id="stub_video", media="video", capabilities=caps, latent=latent, sampling=sampling,
        video_sampling={"shift_video": 1.0, "shift_audio": 1.0, "frames_min": 1,
                        "frames_max": 1000, "duration_seconds": ""},
        quant_formats=("int8",), attn_modes=("flex",), step_cache_modes=("off",),
        step_cache_default_threshold=0.0,
        condition_roles=condition_roles, sampling_roles=sampling_roles, decode_roles=decode_roles,
        video_condition_roles=condition_roles, video_sampling_roles=sampling_roles,
        video_decode_roles=decode_roles, ref_condition_roles=(), decode_role_flags={},
        te_residency=te_residency, te_unload_after_condition=te_unload_after_condition,
        release_role_after_condition=release_role_after_condition,
        offload_after_condition=offload_after_condition,
        dit_residency=dit_residency, unload_dit_before_decode=unload_dit_before_decode,
        release_role_before_decode=release_role_before_decode,
        condition_before_dit=condition_before_dit,
        condition_role_filter=role_filter, apply_loras=apply_loras, release_loras=release_loras,
        plugins=plugins, validate_request=None,
        condition=condition or (lambda assets, req, device, dtype: {"embeds": req.prompt}),
        prepare_streams=prepare_streams or _prepare,
        predict_streams=predict_streams or _predict,
        decode_video=decode_video or _decode,
    )


def make_batch(prompts, **kw):
    return BatchVideoRequest.from_dict({"prompts": prompts, "frames": 22,
                                        "width": 480, "height": 256, **kw})


def _shot(batch, i):
    from neolab.core.schema import VideoRequest
    base = {k: v for k, v in batch.to_dict().items()
            if k not in ("prompts", "seeds", "first_frames", "last_frames")}
    base["prompt"] = batch.prompts[i]
    if batch.seeds:
        base["seed"] = int(batch.seeds[i])
    if batch.first_frames:
        base["first_frame"] = batch.first_frames[i]
    if batch.last_frames:
        base["last_frame"] = batch.last_frames[i]
    return VideoRequest.from_dict(base)


# ---- 条件批（M2）----

def test_condition_batch_loads_te_once_and_encodes_all():
    calls = []
    spec = make_video_spec(condition=lambda a, r, d, dt: calls.append(r.prompt) or {"embeds": r.prompt})
    session = RecordingSession()
    batch = make_batch(["shot one", "shot two", "shot three"])
    shots = [_shot(batch, i) for i in range(len(batch.prompts))]
    runner = BatchRunner(batch, spec, session, {"te": "t", "video_vae": "v", "dit": "d"}, shots)
    conds = runner.condition_batch()
    assert len(session.get_assets_calls) == 1
    assert set(session.get_assets_calls[0]) == {"te", "video_vae"}
    assert calls == ["shot one", "shot two", "shot three"]
    assert len(conds) == 3
    assert session.keep_role_calls == [("te", "cpu"), ("video_vae", "cpu")]
    assert runner.te_residency == "cpu"


def test_condition_role_filter_union_skips_te_when_all_cached():
    spec = make_video_spec(role_filter=lambda req, paths, options, roles, dtype:
                           tuple(r for r in roles if r != "te"))
    session = RecordingSession()
    batch = make_batch(["a", "b"])
    shots = [_shot(batch, i) for i in range(len(batch.prompts))]
    runner = BatchRunner(batch, spec, session, {"te": "t", "video_vae": "v"}, shots)
    runner.condition_batch()
    assert session.get_assets_calls[0] == ("video_vae",)


# ---- 采样批（M3）：DiT 装一次、批内不散 ----

def test_sample_batch_loads_dit_once_and_keeps_it_resident():
    session = RecordingSession()
    spec = make_video_spec()
    batch = make_batch(["a", "b", "c"])
    shots = [_shot(batch, i) for i in range(len(batch.prompts))]
    runner = BatchRunner(batch, spec, session, {"te": "t", "dit": "d", "video_vae": "v"}, shots)
    conds = [{"embeds": s.prompt} for s in shots]
    results = runner.sample_batch(conds)
    # DiT 只装一次
    dit_loads = [c for c in session.get_assets_calls if "dit" in c]
    assert len(dit_loads) == 1
    assert "dit" in dit_loads[0]
    # 采样循环内不散 DiT（keep_role 不出现 dit）
    assert not any(role == "dit" for role, _ in session.keep_role_calls)
    assert len(results) == 3


def test_sample_batch_applies_lora_once():
    applied, released = [], []
    spec = make_video_spec(
        apply_loras=lambda assets, req, d, dt: (applied.append(req.prompt) or {"stats": {"targets": 1}}),
        release_loras=lambda assets, state, d, dt: released.append(state))
    session = RecordingSession()
    batch = make_batch(["a", "b"], lora=[{"path": "x.safetensors", "strength": 1.0}])
    shots = [_shot(batch, i) for i in range(len(batch.prompts))]
    runner = BatchRunner(batch, spec, session, {"te": "t", "dit": "d"}, shots)
    conds = [{"embeds": s.prompt} for s in shots]
    runner.sample_batch(conds)
    # LoRA 批级 apply 一次（不是逐发）
    assert len(applied) == 1
    assert len(released) == 1


# ---- 解码批（M4）：DiT 只散一次、逐条隔离 ----

def test_decode_batch_demotes_dit_once():
    session = RecordingSession()
    spec = make_video_spec()
    batch = make_batch(["a", "b"])
    shots = [_shot(batch, i) for i in range(len(batch.prompts))]
    runner = BatchRunner(batch, spec, session, {"dit": "d", "video_vae": "v"}, shots)
    results = [{"x": torch.zeros(1, 4), "meta": {}} for _ in shots]
    artifacts = runner.decode_batch(results)
    dit_demotes = [c for c in session.keep_role_calls if c[0] == "dit"]
    assert len(dit_demotes) == 1
    assert len(artifacts) == 2


def test_decode_batch_isolates_per_shot_failure():
    def bad_decode(assets, x, req, device, dtype, meta=None):
        # 第二条流平坦 -> video_flat；其余正常
        if "bad" in req.prompt:
            frames = torch.stack([torch.stack([torch.full((64, 64), 0.5)
                                               for _ in range(22)]) for _ in range(3)])
            return {"frames": frames, "waveform": torch.full((2, 1000), 0.1),
                    "fps": 24, "sample_rate": 44100}
        frames = torch.stack([torch.stack([torch.full((64, 64), 0.2 + c * 0.1 + fi * 0.01)
                                           for fi in range(22)]) for c in range(3)])
        return {"frames": frames.clamp(0, 1), "waveform": torch.full((2, 1000), 0.1),
                "fps": 24, "sample_rate": 44100}
    session = RecordingSession()
    spec = make_video_spec(decode_video=bad_decode)
    batch = make_batch(["good one", "bad flat", "good two"])
    shots = [_shot(batch, i) for i in range(len(batch.prompts))]
    runner = BatchRunner(batch, spec, session, {"dit": "d", "video_vae": "v"}, shots)
    results = [{"x": torch.zeros(1, 4), "meta": {}} for _ in shots]
    artifacts = runner.decode_batch(results)
    # 平坦那条记 error，其余两条照出
    assert len(artifacts) == 2
    assert results[1].get("error", {}).get("code") == "video_flat"
    assert results[0].get("mp4") and results[2].get("mp4")


# ---- 整批（M4）：settle 一次 ----

def test_run_settles_once():
    session = RecordingSession()
    spec = make_video_spec()
    batch = make_batch(["a", "b"])
    shots = [_shot(batch, i) for i in range(len(batch.prompts))]
    runner = BatchRunner(batch, spec, session, {"te": "t", "dit": "d", "video_vae": "v"}, shots)
    out = runner.run()
    assert session.settle_calls == 1
    assert out["metrics"]["batch"] is True
    assert out["metrics"]["succeeded"] == 2
    assert len(out["artifacts"]) == 2