"""TE / VAE 家族识别单测（M9c）：`registry.te_family` / `vae_family` 的三条出口、
解析期的条件件执法（`component_family_mismatch`）与 `list_models` 的条件件家族列。

真机文件只读 header（不载权重、不要 GPU）；文件不在本机就 skip，不炸 CI。
判据事实来源 = header 的**形状**（不是键名、不是文件名）：本机 `wan2.1_vae` 与 `qwen_image_vae`
逐键同形（q1 解剖本来就是 Wan2.1 / Qwen-Image 1.0 / Krea2 三支共用的谱系），而
`qwen3vl_4b` 与纯文本 `qwen_3_4b` 的文本塔形状也完全相同 —— 只有视觉塔的有无分得开。
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import registry
from neolab.families.base import (
    FAMILIES,
    Capabilities,
    FamilySpec,
    LatentSpec,
    SamplingSpec,
    register,
)
from neolab.families.krea2 import KREA2
from neolab.families.minimaxh3 import MINIMAXH3
from neolab.families.qwen21 import QWEN21
from neolab.core.registry import (
    list_models,
    resolve_model,
    resolve_models,
    te_family,
    vae_family,
    vae_kind_of,
)
from neolab.core.schema import GenerateRequest, VideoRequest
from neolab.errors import EngineError

MODELS = registry.MODEL_ROOT          # 模型根派生（不钉死机器盘符位）
TE_DIR = MODELS / "text_encoders"
VAE_DIR = MODELS / "vae"

TE_4B = TE_DIR / "qwen3vl_4b_fp8_scaled.safetensors"
TE_8B = TE_DIR / "qwen3vl_8b_int8_convrot.safetensors"
TE_8B_NVFP4 = TE_DIR / "qwen3vl_8b_nvfp4.safetensors"
TE_32B = TE_DIR / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
TE_32B_INT4 = TE_DIR / "qwen3vl_32b_minimax_h3_int4_convrot.safetensors"
TE_PLAIN_4B = TE_DIR / "qwen_3_4b.safetensors"
TE_PLAIN_8B = TE_DIR / "qwen_3_8b_fp8mixed.safetensors"
TE_V5_LAYOUT = TE_DIR / "qwen3VLInstruct4bHeretic_v10.safetensors"

VAE_Q1 = VAE_DIR / "qwen_image_vae.safetensors"
VAE_KREA2_HD = VAE_DIR / "Krea2-HD-vae.safetensors"
VAE_KREA2_REAL = VAE_DIR / "krea2RealVae_v10.safetensors"
VAE_WAN21 = VAE_DIR / "wan2.1_vae.safetensors"
VAE_Q21 = VAE_DIR / "qwen_image_2.1_vae_bf16.safetensors"
VAE_WAN22 = VAE_DIR / "wan2.2_vae.safetensors"
VAE_FLUX2 = VAE_DIR / "flux2-vae.safetensors"
VAE_AE = VAE_DIR / "ae.safetensors"
VAE_H3_VIDEO = VAE_DIR / "minimax_h3_video_vae_int8_convrot.safetensors"
VAE_H3_VIDEO_FP16 = VAE_DIR / "minimax_h3_video_vae_fp16.safetensors"
VAE_H3_AUDIO = VAE_DIR / "minimax_h3_audio_vae_fp32.safetensors"
VAE_MUSIC3 = VAE_DIR / "minimax_music3_dav.safetensors"


def _need(*paths):
    for p in paths:
        if not Path(p).is_file():
            pytest.skip(f"权重文件不在本机：{p}")


@pytest.mark.parametrize("path,want", [
    (TE_4B, "krea2"), (TE_8B, "qwen21"), (TE_8B_NVFP4, "qwen21"),
    (TE_32B, "minimax_h3"), (TE_32B_INT4, "minimax_h3"),
])
def test_real_te_files_resolve_to_a_family(path, want):
    """真机 TE 的形状签名各自命中唯一家族（4B/8B/32B 三档 + 量化变体：键名会变、形状不变）。"""
    _need(path)
    assert te_family(path, cache=False) == want


@pytest.mark.parametrize("path,want", [
    (VAE_Q1, "krea2"), (VAE_KREA2_HD, "krea2"), (VAE_KREA2_REAL, "krea2"),
    (VAE_WAN21, "krea2"),
    (VAE_Q21, "qwen21"),
    (VAE_H3_VIDEO, "minimax_h3"), (VAE_H3_VIDEO_FP16, "minimax_h3"),
    (VAE_H3_AUDIO, "minimax_h3"),
])
def test_real_vae_files_resolve_to_a_family(path, want):
    """真机 VAE 判族：q1 解剖（Wan2.1 谱系，三支共用）判 krea2，q21 判 qwen21，H3 双 VAE 判 minimax_h3。"""
    _need(path)
    assert vae_family(path, cache=False) == want


@pytest.mark.parametrize("path", [TE_PLAIN_4B])
def test_plain_qwen3_4b_text_model_is_zimage_te(path):
    """纯文本 Qwen3-4B（无视觉塔）= Z-Image 的条件塔（M-Z2 接线后由 z_image 认领）。

    与 Qwen3-VL 4B 的区分就在视觉塔负标记上：VL 判 krea2，纯文本判 z_image，互不认领。
    """
    _need(path)
    assert te_family(path, cache=False) == "z_image"


@pytest.mark.parametrize("path", [TE_PLAIN_8B])
def test_plain_qwen3_text_model_is_not_a_component_te(path):
    """纯文本 Qwen3 的**其它宽度档**（8B）不是任何族的 TE：显式 `te_family_unsupported`。

    Z-Image 的签名只认 4B 出厂档（DiT 的 cap_feat_dim=2560 写死在权重里），
    宽度对不上就不认领 —— 判族不靠"看着像 Qwen3"，靠装载兼容。
    """
    _need(path)
    with pytest.raises(EngineError) as exc:
        te_family(path, cache=False)
    assert exc.value.code == "te_family_unsupported"
    assert exc.value.details["registered"] == sorted(FAMILIES)
    assert exc.value.details["keys"] > 0


def test_v5_layout_te_is_unsupported():
    """`model.language_model.*` 前缀（transformers v5 布局）不是 `map_te_key` 认的键：判族显式拒绝，不猜。"""
    _need(TE_V5_LAYOUT)
    with pytest.raises(EngineError) as exc:
        te_family(TE_V5_LAYOUT, cache=False)
    assert exc.value.code == "te_family_unsupported"


@pytest.mark.parametrize("path", [VAE_WAN22, VAE_MUSIC3])
def test_non_component_vaes_are_unsupported(path):
    """wan2.2（conv1=96 + 两级嵌套）与 music3_dav（dec_in_proj 64ch）：谁都不命中。

    Flux2 AE 不在这张负例表里：官方 MOSS 模板的 `VAELoader` 就是 `flux2-vae*`，
    它判成 `moss` 是正例（见下一条）。`ae.safetensors`（Flux.1 AE）同理已从负例转正
    —— M-Z2 起由 `z_image` 认领（见 `test_flux1_ae_maps_to_zimage`）。
    """
    _need(path)
    with pytest.raises(EngineError) as exc:
        vae_family(path, cache=False)
    assert exc.value.code == "vae_family_unsupported"
    assert exc.value.details["keys"] > 0


def test_flux1_ae_maps_to_zimage():
    """Flux.1 官方 AE 判族落到 `z_image`，kind = `image`（Z-Image 出图路径的解码件）。"""
    _need(VAE_AE)
    assert vae_family(VAE_AE, cache=False) == "z_image"
    assert vae_kind_of(VAE_AE, cache=False) == "image"


def test_flux2_ae_maps_to_moss():
    """官方 MOSS AE（Flux2 小号 AE）判族必须落到 `moss`，不能落到别族或 unsupported。"""
    _need(VAE_FLUX2)
    assert vae_family(VAE_FLUX2, cache=False) == "moss"


def test_component_family_cache_roundtrip(tmp_path, monkeypatch):
    """缓存命中：第二次调用读 `reports/engine_model_families.json`，不再读 header；键带 `te:` 命名空间。"""
    _need(TE_4B)
    cache = tmp_path / "engine_model_families.json"
    monkeypatch.setattr(registry, "FAMILY_CACHE", cache)
    assert te_family(TE_4B) == "krea2"
    assert json.loads(cache.read_text(encoding="utf-8"))[f"te:{TE_4B}"] == "krea2"

    def boom(_):
        raise OSError("header 不该被再读一次")

    monkeypatch.setattr(registry, "header_shapes", boom)
    assert te_family(TE_4B) == "krea2"


def test_component_cache_does_not_leak_into_dit_family(tmp_path, monkeypatch):
    """同一张缓存的维度隔离：TE 命中的 krea2 不能当成"这发文件是 krea2 DiT"（`family_of` 仍拒绝）。"""
    _need(TE_4B)
    cache = tmp_path / "engine_model_families.json"
    monkeypatch.setattr(registry, "FAMILY_CACHE", cache)
    assert te_family(TE_4B) == "krea2"
    assert str(TE_4B) not in json.loads(cache.read_text(encoding="utf-8"))
    with pytest.raises(EngineError) as exc:
        registry.family_of(TE_4B, cache=False)
    assert exc.value.code == "family_unsupported"


def test_component_multi_hit_is_ambiguous():
    """多命中 = `te_family_ambiguous`：注册一发"什么 TE 都认"的临时家族，4B 的 TE 就撞两家。"""
    _need(TE_4B)
    probe = FamilySpec(
        id="zzz_probe_family", display="TE 签名出口探针（临时）", roles=(),
        latent=LatentSpec(latent_channels=1, spatial_down=1, patch=1, align=1),
        sampling=SamplingSpec(shift=1.0, kernels=("euler",), schedulers=("simple",),
                              sigmas=lambda steps, tokens, shift: []),
        capabilities=Capabilities(), quant_formats=(), budget_peak_mib=1,
        detect=lambda keys: False, cfg_from_header=lambda shapes: {},
        load_assets=lambda *a: {}, condition=lambda *a: {}, prepare_latent=lambda *a: None,
        predict=lambda *a: None, decode=lambda *a: None,
        te_detect=lambda shapes: True)
    register(probe)
    try:
        with pytest.raises(EngineError) as exc:
            te_family(TE_4B, cache=False)
        assert exc.value.code == "te_family_ambiguous"
        assert set(exc.value.details["hits"]) == {"krea2", "zzz_probe_family"}
    finally:
        FAMILIES.pop("zzz_probe_family", None)
        assert "zzz_probe_family" not in FAMILIES


def test_list_models_reports_component_family(tmp_path, monkeypatch):
    """`/engine/models` 的 TE/VAE 条目不再是清一色 unsupported：命中给族 id，未命中给 unsupported(code)；
    tae 等非条件件角色仍是 `n/a`（不归任何一族的条件件验收）。VAE 条目带形状 kind（image / video / audio），
    认不出给空串 —— 选择器看视频/音频两格的候选就靠这一枚字段。"""
    _need(TE_8B, VAE_Q21, VAE_WAN22)
    entries = [
        {"path": str(TE_8B), "family": "te", "format_hint": "int8_convrot", "size_gb": 8.7},
        {"path": str(VAE_Q21), "family": "vae", "format_hint": "bf16", "size_gb": 0.4},
        {"path": str(VAE_WAN22), "family": "vae", "format_hint": "plain", "size_gb": 0.2},
        {"path": str(VAE_WAN22), "family": "tae", "format_hint": "plain", "size_gb": 0.0},
    ]
    monkeypatch.setattr(registry, "scan", lambda root=None, **kw: entries)
    monkeypatch.setattr(registry, "FAMILY_CACHE", tmp_path / "cache.json")
    by_key = {(e["path"], e["role"]): e for e in list_models()}
    assert by_key[(str(TE_8B), "te")]["engine_family"] == "qwen21"
    assert by_key[(str(VAE_Q21), "vae")]["engine_family"] == "qwen21"
    assert by_key[(str(VAE_WAN22), "vae")]["engine_family"] == "unsupported(vae_family_unsupported)"
    assert by_key[(str(VAE_WAN22), "tae")]["engine_family"] == "n/a"
    # VAE 的形状 kind：q21 图像解剖 = image，wan2.2 认不出 = 空串；非 VAE 角色不带 kind
    assert by_key[(str(VAE_Q21), "vae")]["vae_kind"] == "image"
    assert by_key[(str(VAE_WAN22), "vae")]["vae_kind"] == ""
    assert by_key[(str(TE_8B), "te")]["vae_kind"] == ""


def test_vae_kind_of_reports_real_files(tmp_path, monkeypatch):
    """`vae_kind_of` 直接验真机文件：q1/q21 图像解剖 = image，H3 双 VAE = video/audio，认不出 = 空串。"""
    from neolab.core.registry import vae_kind_of

    _need(VAE_Q1, VAE_Q21, VAE_H3_VIDEO, VAE_H3_AUDIO, VAE_WAN22)
    assert vae_kind_of(VAE_Q1, cache=False) == "image"
    assert vae_kind_of(VAE_Q21, cache=False) == "image"
    assert vae_kind_of(VAE_H3_VIDEO, cache=False) == "video"
    assert vae_kind_of(VAE_H3_AUDIO, cache=False) == "audio"
    assert vae_kind_of(VAE_WAN22, cache=False) == ""

    # 缓存键带 `vae_kind:` 命名空间：第二次读缓存不再读 header
    cache = tmp_path / "engine_model_families.json"
    monkeypatch.setattr(registry, "FAMILY_CACHE", cache)
    assert vae_kind_of(VAE_H3_VIDEO) == "video"
    assert json.loads(cache.read_text(encoding="utf-8"))[f"vae_kind:{VAE_H3_VIDEO}"] == "video"

    def boom(_):
        raise OSError("header 不该被再读一次")

    monkeypatch.setattr(registry, "header_shapes", boom)
    assert vae_kind_of(VAE_H3_VIDEO) == "video"


def test_resolve_models_rejects_foreign_components():
    """解析期执法：TE/VAE 的解剖不是本族的 = `component_family_mismatch`，不等装载期才炸。"""
    _need(TE_8B, TE_4B, VAE_Q21, VAE_Q1)
    with pytest.raises(EngineError) as exc:
        resolve_models(GenerateRequest(prompt="x", family="krea2",
                                       models={"te": TE_8B.name}), KREA2)
    assert exc.value.code == "component_family_mismatch"
    assert exc.value.details["role"] == "te" and exc.value.details["family"] == "krea2"
    assert exc.value.details["detected"] == "qwen21"

    with pytest.raises(EngineError) as exc:
        resolve_models(GenerateRequest(prompt="x", family="krea2",
                                       models={"vae": VAE_Q21.name}), KREA2)
    assert exc.value.code == "component_family_mismatch"
    assert exc.value.details["detected"] == "qwen21"

    with pytest.raises(EngineError) as exc:
        resolve_models(GenerateRequest(prompt="x", family="qwen21",
                                       models={"vae": VAE_Q1.name}), QWEN21)
    assert exc.value.code == "component_family_mismatch"
    assert exc.value.details["detected"] == "krea2"

    with pytest.raises(EngineError) as exc:
        resolve_models(VideoRequest(prompt="x", family="minimax_h3",
                                    models={"te": TE_4B.name}), MINIMAXH3)
    assert exc.value.code == "component_family_mismatch"
    assert exc.value.details["role"] == "te" and exc.value.details["family"] == "minimax_h3"


def test_resolve_models_accepts_family_defaults_and_variants():
    """三族默认件 + 已验收变体全部通过（同一解剖的量化/微调变体不因文件名不同被拒）。"""
    _need(TE_4B, TE_8B_NVFP4, VAE_KREA2_HD, VAE_H3_VIDEO_FP16)
    paths = resolve_models(GenerateRequest(prompt="x", family="krea2",
                                           models={"vae": VAE_KREA2_HD.name}), KREA2)
    assert paths["vae"] == VAE_KREA2_HD

    paths = resolve_models(GenerateRequest(prompt="x", family="qwen21",
                                           models={"te": TE_8B_NVFP4.name}), QWEN21)
    assert paths["te"] == TE_8B_NVFP4

    paths = resolve_models(VideoRequest(prompt="x", family="minimax_h3",
                                        models={"video_vae": VAE_H3_VIDEO_FP16.name}), MINIMAXH3)
    assert paths["video_vae"] == VAE_H3_VIDEO_FP16


def test_tae_role_is_not_family_gated():
    """tae/upscaler 不在条件件表里：`taeh3.safetensors` 不是任何 VAE 解剖，照常解析（不闸）。"""
    # 真件按模型根解析；缺件优雅 skip（resolve_model 直接抛，先查在盘再解）。
    _need(MODELS / "vae_approx" / MINIMAXH3.role("tae").default)
    tae = resolve_model("tae", MINIMAXH3.role("tae").default)
    paths = resolve_models(VideoRequest(prompt="x", family="minimax_h3",
                                         models={"tae": tae.name}), MINIMAXH3)
    assert paths["tae"] == tae


def test_stale_negative_te_entry_is_reprobed(tmp_path, monkeypatch):
    """`te:` 命名空间里负判定同样不粘：家族落地后重判，正判定照旧只读一次 header。"""
    _need(TE_4B)
    cache = tmp_path / "engine_model_families.json"
    cache.write_text(json.dumps({f"te:{TE_4B}": "unsupported(te_family_unsupported)"}), encoding="utf-8")
    monkeypatch.setattr(registry, "FAMILY_CACHE", cache)
    assert te_family(TE_4B) == "krea2"
    assert json.loads(cache.read_text(encoding="utf-8"))[f"te:{TE_4B}"] == "krea2"

    def boom(_):
        raise OSError("header 不该被再读一次")

    monkeypatch.setattr(registry, "header_shapes", boom)
    assert te_family(TE_4B) == "krea2"
