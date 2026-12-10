r"""pi-H3 DWD 家族接线单测（DWD 四面 + D7 配对拒 + 请求面拆分接线）。

请求面规则住 `families/minimaxh3_adapter.py`（2026-12-09 插件专属代码分离，与
`minimaxh3_vdn.py` 同模式）；家族主文件 `minimaxh3.py` 只 import 接线——本测试
钉住两条：钩子函数同一性（fam.apply_adapters is 适配模块的 apply_adapters）+
load_adapter 替身打在适配模块命名空间（钩子体内引用的是它）。

覆盖（计划 T3.3，全部 CPU 假件、零真权重）：
  · prepare_streams：meta 载体挂 `cond["_dwd_meta"]`（与返回值同对象）+ 上一发
    refiner 暂存清理（会话复用零残留，D6）；
  · predict_streams：末步捕获位换算 features（norm_out 入参 → dwd_norm_out →
    index_select(video_indices) → 切条件行）挂 meta、捕获存储即清；非末步不挂；
    捕获位/meta 半缺 = dwd_capture_missing 显式拒；无 dwd_norm_out（phase1 骨架）
    照常走旧路；
  · decode_video：DWD 分支（refiner 上卡 → Sol 精修 → affine RGB codec → [0,1]）
    + 几何闭环拒 + 半缺拒 + upscale/tae 内部不一致拒；features/refiner 从原 meta /
    assets pop（核心 latents 存档与 sidecar 不得见张量）；out_meta JSON 可序列化；
  · release_adapters：dwd_module 条目 → refiner 摘下暂存 assets（采样 finally 先卸
    adapter、解码才用，pipeline.py:199 的时序差）；无 DWD 条目不暂存；
  · apply_adapters：dtype 透传（DWD 新建模块 bf16 档）+ 空模型短路；
  · validate_request D7：DWD 变体 + upscale/tae = request_invalid（只读文件头判
    变体）；phase1 变体 + upscale/tae 不误伤。

假件口径：_FakeDit 的 packed 序列 = [text | video | audio]（n_all = num_text +
rows_v + rows_a），norm_out 挂捕获 pre-hook（与 `_apply_dwd` 同存储位
`model.__dict__[DWD_CAPTURE_ATTR]`），forward 里真调 `norm_out(hs, temb, ti)` 触发；
_FakeRefiner 返回 (B, t*5, 3, h*4, w*4)（SolDWDHead.decode 出口形），经
`forward_dwd_pixels` 的 transpose(1,2) 后 = (B, 3, t*5, h*4, w*4)，与请求几何
(frames=10, 8, 8) 闭环。
"""
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.core.schema import VideoRequest                          # noqa: E402
from neolab.errors import EngineError                                 # noqa: E402
from neolab.families import minimaxh3 as fam                          # noqa: E402
from neolab.families import minimaxh3_adapter as fam_ad               # noqa: E402
from neolab.parts.h3.adapter import DWD_CAPTURE_ATTR                  # noqa: E402
from neolab.parts.h3.dwd import RGB_AFFINE_MEAN, RGB_AFFINE_STD       # noqa: E402


def write_f32_safetensors(path, tensors):
    """最小 safetensors 写者（F32 only，与 units/pruned/adapter/pi_flow 测试同一条读侧口径）。"""
    offset, header = 0, {}
    for key, tensor in tensors.items():
        tensor = tensor.contiguous()
        nbytes = tensor.numel() * tensor.element_size()
        header[key] = {"dtype": "F32", "shape": list(tensor.shape),
                       "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        for tensor in tensors.values():
            fh.write(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return path


# ---------------- 假件 ----------------

class _NoOpNorm(nn.Module):
    """`norm_out` 替身：只当捕获 pre-hook 的挂载点（forward 返回值没人用）。"""

    def forward(self, hidden_states, temb, timestep_indices):
        return None


class _FakeDwdNorm(nn.Module):
    """`dwd_norm_out` 替身：features = hidden * 2（数值可手算对拍）。"""

    def forward(self, hidden_states, temb, timestep_indices):
        return hidden_states * 2.0


class _FakeDit(nn.Module):
    """packed 序列 [text | video | audio] 的替身：hs = arange，forward 里真调
    `norm_out(hs, temb, ti)` 触发捕获钩子；速度场 vp/ap = 确定性 arange。"""

    def __init__(self, rows_v, rows_a, num_text=0, dim=8, with_dwd=True):
        super().__init__()
        self.norm_out = _NoOpNorm()
        if with_dwd:
            self.dwd_norm_out = _FakeDwdNorm()
        self.rows_v, self.rows_a, self.num_text, self.dim = rows_v, rows_a, num_text, dim

    def forward(self, hidden_states, audio_hidden_states, encoder_hidden_states,
                timestep, timestep_indices, return_dict=True):
        n_all = self.num_text + self.rows_v + self.rows_a
        hs = torch.arange(n_all * self.dim, dtype=torch.float32).view(1, n_all, self.dim)
        temb = torch.zeros(timestep.shape[0], 4)
        self.norm_out(hs, temb, timestep_indices)
        vp = torch.arange(self.rows_v * self.dim, dtype=torch.float32) \
            .view(1, self.rows_v, self.dim)
        ap = torch.arange(self.rows_a * self.dim, dtype=torch.float32) \
            .view(1, self.rows_a, self.dim)
        return vp, ap


class _FakeRefiner(nn.Module):
    """SolDWDHead 替身：出口 (B, t*5, 3, h*4, w*4)（decode 的 (B, F, 3, H, W) 形）。"""

    def forward(self, pixels, features, token_grid_size, global_tokens=None):
        assert pixels is None
        t, h, w = token_grid_size
        assert features.shape[1] == t * h * w
        b = features.shape[0]
        n = b * (t * 5) * 3 * (h * 4) * (w * 4)
        return torch.sin(torch.arange(n, dtype=torch.float32)).view(
            b, t * 5, 3, h * 4, w * 4)


class _FakeAudioVAE(nn.Module):
    """audio VAE 替身：config 三件套 + decode 出 (2,1,16) 波形潜。"""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(latents_mean=[0.0] * 32, latents_std=[1.0] * 32,
                                      sampling_rate=32000)

    def decode(self, x, return_dict=True):
        return (torch.zeros(2, 1, 16),)


# ---------------- prepare_streams：meta 载体 + 零残留 ----------------

def test_prepare_streams_meta_carrier():
    req = SimpleNamespace(seed=0)
    cond = {"grid": (5, 32, 32), "anchors": (), "ref_media": [], "n_cond_v": 0,
            "n_cond_a": 0, "num_audio": 2, "keyframe_noise": 0.999}
    assets = {"_dwd_refiner": "stale-sentinel"}     # 上一发的暂存：这一发必须清掉
    out = fam.prepare_streams(assets, req, cond, "cpu", torch.float32)
    # meta 与 cond["_dwd_meta"] 同对象：predict 挂 features / decode pop 都走它
    assert out["meta"] is cond["_dwd_meta"]
    assert "_dwd_refiner" not in assets
    video, audio = out["streams"]
    assert tuple(video.shape) == (5 * 16 * 16, fam.VIDEO_CHANNELS * 4)
    assert tuple(audio.shape) == (2 * 2, fam.AUDIO_CHANNELS)
    assert out["meta"]["video_rows"] == 5 * 16 * 16
    assert out["meta"]["audio_rows"] == 2 * 2


# ---------------- predict_streams：末步捕获 → features ----------------

def _make_capture_model(rows_v=4, rows_a=2, num_text=2, with_dwd=True):
    """假 DiT + 捕获 pre-hook（与 `_apply_dwd` 同存储位）：返回 (model, capture)。"""
    model = _FakeDit(rows_v, rows_a, num_text=num_text, with_dwd=with_dwd)
    capture = {}

    def _cap(mod, inputs):
        capture["inputs"] = inputs

    model.norm_out.register_forward_pre_hook(_cap)
    model.__dict__[DWD_CAPTURE_ATTR] = capture
    return model, capture


def _predict_cond(meta, rows_v=4, rows_a=2, num_text=2):
    """packed 布局：[text(2) | video(4) | audio(2)]，条件行视频/音频各 1。"""
    vi = torch.tensor([num_text, num_text + 1, num_text + 2, num_text + 3])
    ai = torch.tensor([num_text + rows_v, num_text + rows_v + 1])
    return {"video_indices": vi, "audio_indices": ai, "n_cond_v": 1, "n_cond_a": 1,
            "num_text": num_text, "embeds": torch.randn(1, num_text, 8),
            "layout": {"video_indices": vi, "audio_indices": ai},
            "layout_kwargs": None, "keyframe_noise": 0.999, "_dwd_meta": meta}


_SIGMAS = [1.0, 0.9, 0.5, 0.2, 0.0]
_REQ = SimpleNamespace(steps=4)


def test_predict_streams_captures_features_on_last_step():
    model, capture = _make_capture_model()
    meta = {}
    cond = _predict_cond(meta)
    xs = [torch.randn(4, 96), torch.randn(2, 32)]
    # 非末步（step=2）：照常出速度场，meta 不挂 features
    v2, a2 = fam.predict_streams({"dit": model}, xs, 2, _SIGMAS, cond, _REQ, "cpu",
                                 torch.float32)
    assert "_dwd_features" not in meta
    assert tuple(v2.shape) == (4, 8) and tuple(a2.shape) == (2, 8)
    # 末步（step=3）：features = dwd_norm_out(hs) → index_select(video) → 切条件行
    v, a = fam.predict_streams({"dit": model}, xs, 3, _SIGMAS, cond, _REQ, "cpu",
                               torch.float32)
    feats = meta["_dwd_features"]
    assert tuple(feats.shape) == (1, 3, 8)          # 4 视频行 - 1 条件行
    assert not feats.requires_grad
    hs = torch.arange(64, dtype=torch.float32).view(1, 8, 8)
    want = hs.index_select(1, torch.tensor([2, 3, 4, 5]))[:, 1:] * 2.0
    assert torch.equal(feats, want)
    assert "inputs" not in capture                   # 捕获存储即清（不扣着 ~0.4GiB 引用）
    # 速度场：条件行置零 + 官方 x0 = x + (1-t)·v 的取负
    assert torch.equal(v[0], torch.zeros(8))
    assert torch.equal(v[1], -torch.arange(8, 16, dtype=torch.float32))
    assert torch.equal(a[0], torch.zeros(8))
    assert torch.equal(a[1], -torch.arange(8, 16, dtype=torch.float32))


def test_predict_streams_dwd_capture_missing_rejected():
    # 捕获位缺失：dwd_norm_out 在、但钩子没挂（__dict__ 无存储位）→ 显式拒
    model = _FakeDit(4, 2, num_text=2)
    meta = {}
    cond = _predict_cond(meta)
    xs = [torch.randn(4, 96), torch.randn(2, 32)]
    with pytest.raises(EngineError) as ei:
        fam.predict_streams({"dit": model}, xs, 3, _SIGMAS, cond, _REQ, "cpu",
                            torch.float32)
    assert ei.value.code == "dwd_capture_missing"
    assert "_dwd_features" not in meta
    # meta 载体缺失：钩子在、但 cond 没挂 _dwd_meta → 同样显式拒
    model2, _capture = _make_capture_model()
    cond2 = _predict_cond({})
    del cond2["_dwd_meta"]
    with pytest.raises(EngineError) as ei:
        fam.predict_streams({"dit": model2}, xs, 3, _SIGMAS, cond2, _REQ, "cpu",
                            torch.float32)
    assert ei.value.code == "dwd_capture_missing"


def test_predict_streams_phase1_model_skips_dwd():
    """无 dwd_norm_out（phase1 骨架）：末步也不走捕获分支，旧路照常。"""
    model, capture = _make_capture_model(with_dwd=False)
    meta = {}
    cond = _predict_cond(meta)
    xs = [torch.randn(4, 96), torch.randn(2, 32)]
    out = fam.predict_streams({"dit": model}, xs, 3, _SIGMAS, cond, _REQ, "cpu",
                              torch.float32)
    assert "_dwd_features" not in meta
    assert tuple(out[0].shape) == (4, 8) and tuple(out[1].shape) == (2, 8)
    assert "inputs" in capture                       # 钩子照触，只是没人换算


# ---------------- decode_video：DWD 像素精修分支 ----------------

def _decode_req(**over):
    base = {"frames": 10, "height": 8, "width": 8, "fps": 24.0, "upscale": 0.0,
            "tae": False}
    base.update(over)
    return SimpleNamespace(**base)


def _dwd_meta():
    """grid (2,4,4) → token_grid (2,2,2) → 假 refiner 出 (1,10,3,8,8) → 请求几何 (10,8,8)。"""
    return {"grid": (2, 4, 4), "n_cond_v": 0, "n_cond_a": 0, "num_audio": 2,
            "_dwd_features": torch.randn(1, 8, 16)}


def test_decode_video_dwd_branch():
    refiner = _FakeRefiner()
    assets = {"_dwd_refiner": refiner, "audio_vae": _FakeAudioVAE()}
    meta = _dwd_meta()
    xs = [torch.randn(8, 96), torch.randn(4, 32)]
    out = fam.decode_video(assets, xs, _decode_req(), "cpu", torch.float32, meta=meta)
    frames = out["frames"]
    assert tuple(frames.shape) == (3, 10, 8, 8)
    assert float(frames.min()) >= 0.0 and float(frames.max()) <= 1.0
    assert torch.isfinite(frames).all()
    # 张量载体零残留：原 meta 对象（核心 latents 存档序列化它）与 assets 都不得再见
    assert "_dwd_features" not in meta
    assert "_dwd_refiner" not in assets
    dwd = out["meta"]["dwd"]
    assert dwd["token_grid"] == [2, 2, 2]
    assert dwd["features_shape"] == [1, 8, 16]
    assert dwd["pixels_shape"] == [1, 3, 10, 8, 8]
    assert dwd["rgb_mean"] == list(RGB_AFFINE_MEAN)
    assert dwd["rgb_std"] == list(RGB_AFFINE_STD)
    # sidecar 契约：out_meta 必须 JSON 可序列化（metrics.decode_meta 直落盘）
    json.dumps(out["meta"])
    assert tuple(out["waveform"].shape) == (2, 16)
    assert out["sample_rate"] == 32000


def test_decode_video_dwd_incomplete_rejected():
    xs = [torch.randn(8, 96), torch.randn(4, 32)]
    # features 在、refiner 缺
    with pytest.raises(EngineError) as ei:
        fam.decode_video({"audio_vae": _FakeAudioVAE()}, xs, _decode_req(), "cpu",
                         torch.float32, meta=_dwd_meta())
    assert ei.value.code == "dwd_incomplete"
    # refiner 在、features 缺
    meta = _dwd_meta()
    del meta["_dwd_features"]
    with pytest.raises(EngineError) as ei:
        fam.decode_video({"_dwd_refiner": _FakeRefiner(),
                          "audio_vae": _FakeAudioVAE()}, xs, _decode_req(), "cpu",
                         torch.float32, meta=meta)
    assert ei.value.code == "dwd_incomplete"


def test_decode_video_dwd_geometry_mismatch_rejected():
    assets = {"_dwd_refiner": _FakeRefiner(), "audio_vae": _FakeAudioVAE()}
    with pytest.raises(EngineError) as ei:
        fam.decode_video(assets, [torch.randn(8, 96), torch.randn(4, 32)],
                         _decode_req(frames=11), "cpu", torch.float32, meta=_dwd_meta())
    assert ei.value.code == "dwd_geometry_mismatch"


def test_decode_video_dwd_upscale_rejected():
    """D7 的内部不一致兜底：validate_request 应已拒，真走到这里也显式拒。"""
    assets = {"_dwd_refiner": _FakeRefiner(), "audio_vae": _FakeAudioVAE()}
    with pytest.raises(EngineError) as ei:
        fam.decode_video(assets, [torch.randn(8, 96), torch.randn(4, 32)],
                         _decode_req(upscale=2.0), "cpu", torch.float32,
                         meta=_dwd_meta())
    assert ei.value.code == "request_invalid"


# ---------------- release_adapters / apply_adapters ----------------

def test_release_adapters_stashes_refiner():
    """采样 finally 先卸 adapter（pipeline.py:199）、解码才用 refiner——
    dwd_module 条目触发暂存：refiner 摘下进 assets，decode_video pop 它用完即弃。"""
    model = nn.Module()
    refiner = nn.Linear(4, 4)
    model.dwd_pixel_refiner = refiner
    model.dwd_norm_out = nn.Linear(4, 4)
    assets = {"dit": model}
    entries = [{"kind": "dwd_module", "model": model, "name": "dwd_norm_out"},
               {"kind": "dwd_module", "model": model, "name": "dwd_pixel_refiner"}]
    n = fam.release_adapters(assets, {"state": entries}, "cpu", torch.float32)
    assert n == 2
    assert assets["_dwd_refiner"] is refiner
    assert "dwd_pixel_refiner" not in model._modules
    assert "dwd_norm_out" not in model._modules


def test_release_adapters_no_stash_without_dwd():
    """phase1 条目（无 dwd_module）：不暂存，旧路照常。"""
    model = nn.Module()
    assets = {"dit": model}
    n = fam.release_adapters(assets, {"state": []}, "cpu", torch.float32)
    assert n == 0
    assert "_dwd_refiner" not in assets


def test_apply_adapters_passes_dtype_and_state(monkeypatch):
    captured = {}

    def fake_load(path, model, device=None, state=None, scale=1.0, dtype=None):
        captured.update(path=path, model=model, device=device, scale=scale, dtype=dtype)
        state.append({"kind": "dwd_module", "model": model, "name": "dwd_norm_out"})
        return {"file": "fake.safetensors", "lora": 9, "overrides": 15, "scale": scale,
                "dwd": {"module_keys": 23, "capture_hooks": 1}}

    # 钩子体住适配模块——load_adapter 替身打它的命名空间（家族侧是 re-export 接线）
    monkeypatch.setattr(fam_ad, "load_adapter", fake_load)
    model = nn.Linear(2, 2)
    out = fam.apply_adapters({"dit": model}, "fake.safetensors", "cpu", torch.bfloat16)
    # dtype 透传（DWD 新建模块与 QT 覆盖的 bf16 档）+ state 同表产出（release 逆序还原）
    assert captured["dtype"] is torch.bfloat16
    assert captured["scale"] == 1.0 and captured["device"] == "cpu"
    assert out["stats"]["dwd"] == {"module_keys": 23, "capture_hooks": 1}
    assert out["state"] == [{"kind": "dwd_module", "model": model, "name": "dwd_norm_out"}]


def test_apply_adapters_empty_without_model():
    out = fam.apply_adapters({}, "fake.safetensors", "cpu", torch.bfloat16)
    assert out["stats"]["file"] == "" and out["state"] == []


# ---------------- 请求面拆分接线（minimaxh3_adapter.py / minimaxh3_vdn.py） ----------------

def test_request_surface_split_wiring():
    """拆分接线守卫：家族主文件 re-export / FamilySpec.plugins 表接的都是适配模块的
    函数本身（身份断 = 接线漂）。"""
    assert fam.apply_adapters is fam_ad.apply_adapters
    assert fam.release_adapters is fam_ad.release_adapters
    from neolab.families import minimaxh3_vdn as fam_vdn
    assert fam.apply_vdn is fam_vdn.apply_vdn
    assert fam.release_vdn is fam_vdn.release_vdn
    plugins = {p.role: p for p in fam.MINIMAXH3.plugins}
    assert set(plugins) == {"adapter", "vdn_stage"}
    assert plugins["adapter"].check is fam_ad.check_adapter_request
    assert plugins["adapter"].apply is fam_ad.apply_adapters
    assert plugins["adapter"].release is fam_ad.release_adapters
    assert plugins["adapter"].stats_empty is fam_ad.adapter_stats_empty
    assert plugins["vdn_stage"].check is fam_vdn.check_request_surface
    assert plugins["vdn_stage"].apply is fam_vdn.apply_vdn
    assert plugins["vdn_stage"].release is fam_vdn.release_vdn
    assert plugins["vdn_stage"].stats_empty is fam_vdn.vdn_stats_empty


def test_adapter_surface_bare_pi_flow_rejected():
    """适配模块请求面直接单测：裸 pi_flow（无 adapter）显式拒——零文件依赖。"""
    req = SimpleNamespace(scheduler="pi_flow")
    with pytest.raises(EngineError) as ei:
        fam_ad.check_adapter_request(req, {"shift": 12.0}, {},
                                     dit_default="", variant_of=lambda p: "fl2va")
    assert ei.value.code == "request_invalid"
    assert "pi_flow" in ei.value.message


def test_dwd_refiner_accessors():
    """DWD refiner 存放约定（take/clear 访问点）：pop 即弃 / 残留清理。"""
    refiner = object()
    assets = {"_dwd_refiner": refiner}
    assert fam_ad.take_dwd_refiner(assets) is refiner
    assert "_dwd_refiner" not in assets
    assets["_dwd_refiner"] = "stale"
    fam_ad.clear_stale_dwd_refiner(assets)
    assert "_dwd_refiner" not in assets


# ---------------- validate_request D7：DWD 变体 × upscale/tae ----------------

# 变体判定只读键名（adapter_variant 三态）：原生 LoRA 键 + rank-8 adaln 键同时在 =
# pi-H3 原生名；其内出现 dwd_norm_out 标记 = 'dwd'，否则 'phase1'。
DWD_ADAPTER_KEYS = ("transformer_blocks.0.attn.to_out.0.lora_A.weight",
                    "transformer_blocks.0.adaln_proj.linear.weight",
                    "dwd_norm_out.linear.weight")
PHASE1_ADAPTER_KEYS = DWD_ADAPTER_KEYS[:2]


@pytest.fixture(scope="module")
def dwd_files(tmp_path_factory):
    root = tmp_path_factory.mktemp("dwd_d7")
    pruned = write_f32_safetensors(root / "minimax_h3_fl2va_pruned_fake.safetensors", {
        "adaln_t_table": torch.zeros(1025, 8),
        "blocks.0.adaln_proj.linear.weight": torch.zeros(16, 8),
        "video_patch_proj.weight": torch.zeros(4, 4),
    })
    dwd = write_f32_safetensors(root / "pi_h3_dwd_fake.safetensors",
                                {k: torch.zeros(2) for k in DWD_ADAPTER_KEYS})
    phase1 = write_f32_safetensors(root / "pi_h3_phase1_fake.safetensors",
                                   {k: torch.zeros(2) for k in PHASE1_ADAPTER_KEYS})
    return {"pruned": str(pruned), "dwd": str(dwd), "phase1": str(phase1)}


def _dwd_req(dit, adapter, **over):
    base = {"prompt": "t", "steps": 4, "scheduler": "pi_flow",
            "models": {"dit": dit, "adapter": adapter}}
    base.update(over)
    return VideoRequest(**base)


def test_d7_rejects_dwd_with_upscale(dwd_files):
    with pytest.raises(EngineError) as ei:
        fam.validate_request(_dwd_req(dwd_files["pruned"], dwd_files["dwd"],
                                      upscale=2.0), {"shift": 12.0})
    assert ei.value.code == "request_invalid"
    assert "DWD" in ei.value.message and "upscale>0" in ei.value.message


def test_d7_rejects_dwd_with_tae(dwd_files):
    with pytest.raises(EngineError) as ei:
        fam.validate_request(_dwd_req(dwd_files["pruned"], dwd_files["dwd"],
                                      tae=True), {"shift": 12.0})
    assert ei.value.code == "request_invalid"
    assert "tae=True" in ei.value.message


def test_d7_phase1_adapter_with_upscale_passes(dwd_files):
    """phase1 变体不误伤：upscale/tae 与蒸馏 adapter 的既有配对照常放行。"""
    fam.validate_request(_dwd_req(dwd_files["pruned"], dwd_files["phase1"],
                                  upscale=2.0), {"shift": 12.0})   # 不抛 = 过
    fam.validate_request(_dwd_req(dwd_files["pruned"], dwd_files["phase1"],
                                  tae=True), {"shift": 12.0})


def test_d7_no_adapter_upscale_untouched(dwd_files):
    """不带 adapter：D7 不触发（基座 + upscale 是既有合法跑法）。"""
    fam.validate_request(VideoRequest(prompt="t", steps=20, scheduler="simple",
                                      upscale=2.0, models={"dit": dwd_files["pruned"]}),
                         {"shift": 12.0})