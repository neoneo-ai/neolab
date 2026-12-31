"""家族插件层验收（M6 门 G1/G4/G6）：header 签名、cfg 反解、sigma 表、能力矩阵、核心不认家族名。

`core_no_family_names` 守计划的硬约束：`engine/` 核心模块（除 `families/`）不得出现家族名，
"加家族 = 加一个 spec 文件" 必须是唯一扩展路径。
sigma 表直接对账已验基线（`reports/M5_b12_int8.json`、`reports/M5_a3_e2e_int8.json`）。
"""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neolab.families import moss as moss_mod
from neolab.families.base import (
    FAMILIES,
    EngineError,
    capability_matrix,
    detect_family,
)
from neolab.families.krea2 import KREA2
from neolab.families.minimaxh3 import (
    MINIMAXH3,
    video_vae_default,
    VIDEO_VAE_FILE,
)
from neolab.families.qwen21 import QWEN21
from neolab.core import registry
from neolab.core.registry import header_shapes, resolve_model

# 真件按模型根解析（R6 口径外溢到测试：不钉死机器盘符位；缺件由 `_need` 优雅 skip）。
_ROOT = registry.MODEL_ROOT
KREA2_FILE = _ROOT / "diffusion_models" / "Krea2" / "krea2_turbo_int8_convrot.safetensors"
Q21_FILE = _ROOT / "diffusion_models" / "QwenImage2.1" / "qwen_image_2.1_int8_convrot.safetensors"
H3_FILE = _ROOT / "diffusion_models" / "MiniMaxH3" / "minimax_h3_ref2va_int8_convrot.safetensors"
MOSS_DIT_FILE = _ROOT / "diffusion_models" / "MOSS" / "moss_image_base_int8_convrot.safetensors"
MOSS_LORA_FILE = _ROOT / "loras" / "MOSS" / "Moss-RealismEnhancer-V1.safetensors"
TE4_FILE = _ROOT / "text_encoders" / "qwen3vl_4b_fp8_scaled.safetensors"
TE8_FILE = _ROOT / "text_encoders" / "qwen3vl_8b_int8_convrot.safetensors"
VAE1_FILE = _ROOT / "vae" / "qwen_image_vae.safetensors"
VAE21_FILE = _ROOT / "vae" / "qwen_image_2.1_vae_bf16.safetensors"
H3_VIDEO_VAE_FILE = _ROOT / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors"
H3_AUDIO_VAE_FILE = _ROOT / "vae" / "minimax_h3_audio_vae_fp32.safetensors"

MOSS_KEYS = {"layers.0.q_norm.weight", "layers.0.comfy_attention.config",
             "text_embedder.in_layer.weight", "video_embedder.proj.weight",
             "final_linear_video.weight", "shared_block_modulation.weight",
             "rope.bands"}  # M6 时代照 H3 猜的 MOSS 键集（真件是 video_embedder.weight / text_embedder.proj.*）


def test_family_registry_snapshot():
    """注册表快照：三族 stable + `moss`/`z_image` preview（M10：MOSS 全链；M-Z1：Z-Image DiT-only）。"""
    assert sorted(FAMILIES) == ["krea2", "minimax_h3", "moss", "qwen21", "z_image"]
    assert moss_mod.status == "preview"
    assert FAMILIES["moss"].capabilities.lora is True   # M10 第三刀：注入刀落地，能力位开
    assert FAMILIES["z_image"].capabilities.lora is True   # M-Z2：注入刀落地（bake + 旁路），能力位开


def test_moss_legacy_key_guess_is_explicit_failure():
    """照 H3 猜出来的 MOSS 键集不在真签名里：命中不了就显式 `family_unsupported`（核心不猜族）。"""
    with pytest.raises(EngineError) as exc:
        detect_family(MOSS_KEYS)
    assert exc.value.code == "family_unsupported"


@pytest.mark.disk
def test_moss_signature_hits_registered_preview():
    """M10 第一刀：真件 header 命中 `moss`（本机 5 发 DiT 全中，reports/spike/m10_probe_families.txt）。"""
    _need(MOSS_DIT_FILE)
    assert detect_family(set(header_shapes(MOSS_DIT_FILE))).id == "moss"


def test_family_of_te_and_vae_is_not_a_dit_family():
    """TE/VAE 的 header 不能冒充 DiT 家族（检测器必须只认 DiT 根键）。"""
    _need(TE4_FILE, TE8_FILE, VAE1_FILE, VAE21_FILE, H3_VIDEO_VAE_FILE, H3_AUDIO_VAE_FILE)
    for f in (TE4_FILE, TE8_FILE, VAE1_FILE, VAE21_FILE, H3_VIDEO_VAE_FILE, H3_AUDIO_VAE_FILE):
        with pytest.raises(EngineError) as exc:
            detect_family(set(header_shapes(f)))
        assert exc.value.code == "family_unsupported"


def test_video_vae_factory_default_is_the_int8_file():
    """视频 VAE 出厂档 = int8 码制那发文件（2.95GB），且**码直挂**：144 条 2D 权重
    （to_qkv/to_out/w1/w2）保持 int8 前向，不反量化；conv/norm 等非量化项照常 fp16。
    出厂档与锚点编码兜底路径必须同源（写死两处是漂移温床）。
    """
    spec = next(r for r in MINIMAXH3.roles if r.role == "video_vae")
    assert spec.default == "minimax_h3_video_vae_int8_convrot.safetensors"
    assert spec.default == VIDEO_VAE_FILE
    assert Path(video_vae_default()).name == spec.default
    # 家族行不闸码制（quant_ok 空 = 不执法）：int8 与 fp16 两发都吃得下
    assert not spec.quant_ok


def test_krea2_cfg_snapshot():
    _need(KREA2_FILE)
    assert KREA2.cfg_from_header(header_shapes(KREA2_FILE)) == {
        "layers": 28, "features": 6144, "patch": 2, "channels": 16, "heads": 48,
        "kvheads": 12, "tdim": 256, "txtdim": 2560, "txtheads": 20, "txtlayers": 12,
        "multiplier": 4, "theta": 1000}


def test_q21_cfg_snapshot():
    _need(Q21_FILE)
    assert QWEN21.cfg_from_header(header_shapes(Q21_FILE)) == {
        "layers": 32, "hidden": 4096, "heads": 32, "head_dim": 128,
        "in_channels": 64, "out_channels": 64, "mlp_ratio": 3,
        "context_in_dim": 4096, "patch_size": 1, "time_factor": 1000,
        "causal_condition": True}


def test_krea2_sigmas_match_validated_baseline():
    rep_path = ROOT / "reports" / "M5_b12_int8.json"
    if not rep_path.is_file():
        pytest.skip(f"历史 e2e 基线不在本机：{rep_path}（不可再生，见 reports/index.md 证据件表）")
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    dit = rep["sections"]["dit"]
    got = [round(s, 6) for s in KREA2.sampling.sigmas(rep["steps"], dit["tokens"], rep["shift"])]
    assert got == dit["sigmas"]


def test_q21_sigmas_match_validated_baseline():
    rep_path = ROOT / "reports" / "M5_a3_e2e_int8.json"
    if not rep_path.is_file():
        pytest.skip(f"历史 e2e 基线不在本机：{rep_path}（不可再生，见 reports/index.md 证据件表）")
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    dit = rep["sections"]["dit"]
    got = [round(s, 6) for s in QWEN21.sampling.sigmas(rep["steps"], dit["tokens"], 0.0)]
    assert got == dit["sched_sigmas"]
    # 固定 shift（ComfyUI ModelSamplingDiscreteFlow，shift 取 exp）必须是另一条表
    fixed = [round(s, 6) for s in QWEN21.sampling.sigmas(rep["steps"], dit["tokens"], 0.69)]
    assert fixed != got and fixed[0] == 1.0 and fixed[-1] == 0.0


def test_latent_grid_and_align():
    assert KREA2.latent.grid(576, 1024) == (72, 128) and KREA2.latent.tokens(576, 1024) == 2304
    assert QWEN21.latent.grid(512, 512) == (32, 32) and QWEN21.latent.tokens(512, 512) == 1024
    with pytest.raises(EngineError) as exc:
        KREA2.latent.grid(580, 1024)
    assert exc.value.code == "size_not_aligned"
    assert QWEN21.latent.tokens_per_slot == 4 and KREA2.latent.tokens_per_slot == 1


def test_capability_matrix_snapshot():
    assert capability_matrix() == {
        "krea2": {"t2i": True, "edit_multi_ref": False, "img2img": False,
                  "negative_cfg": False, "lora": True, "tae_preview": False,
                  "controlnet": False, "outpaint": False, "mask_edit": False, "video": False,
                  "audio": False, "t2va": False, "keyframe_anchors": False,
                  "references": False, "ref_images": False, "ref_videos": False,
                  "ref_audios": False, "latent_upscale": False, "continuation": False,
                  "distill_adapter": False, "two_pass": False,
                  "vdn": False, "plato_keys": False},
        # minimax_h3：pi-Flow 蒸馏 adapter 刀落地（pi_flow 调度 + adapter 角色 + 配对校验）
        # → `distill_adapter` 位开（LoRA 面照旧）；Plato Keys donor TE 投影接线 → `plato_keys` 位开
        "minimax_h3": {"t2i": False, "edit_multi_ref": False, "img2img": False,
                       "negative_cfg": False, "lora": True, "tae_preview": True,
                       "controlnet": False, "outpaint": False, "mask_edit": False,
                       "video": True, "audio": True, "t2va": True, "keyframe_anchors": True,
                       "references": True, "ref_images": True, "ref_videos": True,
                       "ref_audios": True, "latent_upscale": True, "continuation": True,
                       "distill_adapter": True, "two_pass": True,
                       "vdn": True, "plato_keys": True},
        "qwen21": {"t2i": True, "edit_multi_ref": True, "img2img": False,
                   "negative_cfg": True, "lora": True, "tae_preview": False,
                   "controlnet": False, "outpaint": False, "mask_edit": False, "video": False,
                   "audio": False, "t2va": False, "keyframe_anchors": False,
                   "references": False, "ref_images": False, "ref_videos": False,
                   "ref_audios": False, "latent_upscale": False, "continuation": False,
                   "distill_adapter": False, "two_pass": False,
                   "vdn": False, "plato_keys": False},
        # MOSS（M10 第三刀）：识别/装载/前向/条件已落地 + LoRA 注入刀落地 → `lora` 位开
        "moss": {"t2i": True, "edit_multi_ref": False, "img2img": True,
                 "negative_cfg": True, "lora": True, "tae_preview": False,
                 "controlnet": False, "outpaint": False, "mask_edit": False, "video": False,
                 "audio": False, "t2va": False, "keyframe_anchors": False,
                 "references": False, "ref_images": False, "ref_videos": False,
                 "ref_audios": False, "latent_upscale": False, "continuation": False,
                 "distill_adapter": False, "two_pass": False,
                 "vdn": False, "plato_keys": False},
        # Z-Image（M-Z2）：DiT-only + LoRA 注入刀落地（bake + 旁路，双钩齐）→ `lora` 位开；
        # 出图全链仍要 TE/AE 的面（图生图 / 高清 / 补画 / refiner）未接，其余位关
        "z_image": {"t2i": True, "edit_multi_ref": False, "img2img": False,
                    "negative_cfg": False, "lora": True, "tae_preview": False,
                    "controlnet": False, "outpaint": False, "mask_edit": False, "video": False,
                    "audio": False, "t2va": False, "keyframe_anchors": False,
                    "references": False, "ref_images": False, "ref_videos": False,
                    "ref_audios": False, "latent_upscale": False, "continuation": False,
                    "distill_adapter": False, "two_pass": False,
                    "vdn": False, "plato_keys": False}}


def test_video_family_declares_video_contract():
    """视频家族的媒体位/双流口径/CFG 窗口是契约的一部分（Neo-Studio 只读这张表）。"""
    d = MINIMAXH3.to_dict()
    assert d["media"] == "video"
    assert d["sampling"]["cfg_min"] == 1.0 and d["sampling"]["cfg_max"] == 1.0
    assert d["video_sampling"]["shift_video"] == 12.0
    assert d["video_sampling"]["shift_audio"] == 3.0
    assert d["video_sampling"]["keyframe_noise"] == 0.999
    assert d["video_sampling"]["anchor_encode_seed"] == 42
    assert d["video_sampling"]["frames_rule"] == "17n+5"
    assert MINIMAXH3.latent.temporal_down == 5 and MINIMAXH3.latent.frames_chunk == 17
    # 图像家族的媒体位默认 image，视频能力位全 False
    assert KREA2.media == "image" and not KREA2.capabilities.video
    assert QWEN21.media == "image" and not QWEN21.capabilities.t2va


def test_core_modules_have_no_family_names():
    """core/ 不得出现家族名（家族声明住 families/，天然不在扫描面）：加家族只能加插件文件。"""
    core = (ROOT / "src" / "neolab" / "core").rglob("*.py")
    names = re.compile(r"krea2|qwen21|qwen2\.1|moss|minimax", re.IGNORECASE)
    offenders = []
    for p in core:
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if names.search(line):
                offenders.append(f"{p.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not offenders, "核心里出现家族名：\n" + "\n".join(offenders)


def test_default_roles_resolve_on_disk():
    # MOSS（M10 家族默认）一起进遍历：家族无默认时这一发等于没门（`if not r.default: continue`
    # 会把空 default 静默放过），三族 + preview 族的出厂档都要落得到盘。
    # 缺件优雅 skip（模型根可移植：出厂档按 registry.MODEL_ROOT 解析，不钉死机器位）。
    for spec in (KREA2, QWEN21, MINIMAXH3, moss_mod.MOSS):
        for r in spec.roles:
            if not r.default:
                continue
            try:
                path = resolve_model(r.role, r.default)
            except EngineError:
                pytest.skip(f"出厂件不在本机：{spec.id}/{r.role}/{r.default}")
            # 目录角色（DIR_ROLES：vdn_stage）解析对象是目录，收 is_dir；其余角色收 is_file。
            if r.role in registry.DIR_ROLES:
                assert path.is_dir(), (spec.id, r.role, r.default)
            else:
                assert path.is_file(), (spec.id, r.role, r.default)
# ---------------- ComfyUI repack 形态：前缀归一 + header 量化形态（真机文件） ----------------
# 真机事实（26 发 Krea2 全扫）：17 发是 ComfyUI repack（整副键挂 `model.diffusion_model.`），
# 4 发是 nvfp4；文件名标记与 header 码制不吻合的有 3 发（写 fp8 实为 plain 等）。
# `solordzZITZIBKrea2_kr2HybridV40Int8conv` 是**层表系 int8 + 前缀**：层表按裸基键记账，
# 旧口径按带前缀的键查层表落空 → 默认 fp8_scaled = 把 int8 码当 fp8 反量化（静默错值）。
# 层表查询剥前缀后，这发的形态就是它文件名写着的 int8_convrot（I8 码 224 张 + 逐行 F32 scale）。
KREA2_PACKED = _ROOT / "diffusion_models" / "Krea2" / "redcraft2KREA2RedMix_2Krea2Edition.safetensors"
KREA2_NVFP4 = _ROOT / "diffusion_models" / "Krea2" / "NVFP4" / "krea2_turbo_nvfp4.safetensors"
KREA2_MOODY_NVFP4 = _ROOT / "diffusion_models" / "Krea2" / "NVFP4" / "Krea2-moodyKrea2Mix_v20_nvfp4.safetensors"
KREA2_NAME_FP8_HEADER_PLAIN = _ROOT / "diffusion_models" / "Krea2" / "Moody" / \
    "Krea2-moodyKrea2Mix_有料东方版_fp8.safetensors"
KREA2_PREFIXED_LAYER_TABLE_INT8 = _ROOT / "diffusion_models" / "Krea2" / \
    "solordzZITZIBKrea2_kr2HybridV40Int8conv.safetensors"
Q2512_FILE = _ROOT / "diffusion_models" / "QwenImage2512" / "qwen_image_2512_fp8_e4m3fn.safetensors"


def _need(*paths):
    for p in paths:
        if not p.exists():
            pytest.skip(f"权重文件不在本机：{p}")


def test_comfyui_packed_header_is_the_same_skeleton():
    """整副 `model.diffusion_model.` 前缀的 repack：剥前缀后与裸键文件逐键等、形状逐键等。"""
    _need(KREA2_FILE, KREA2_PACKED)
    bare, packed = header_shapes(KREA2_FILE), header_shapes(KREA2_PACKED)
    assert set(bare) == set(packed), (sorted(set(bare) - set(packed))[:4],
                                      sorted(set(packed) - set(bare))[:4])
    assert bare == packed
    assert detect_family(set(packed)).id == "krea2"


def test_packed_header_cfg_matches_bare():
    """前缀归一后 cfg 反解逐字相同：repack 不是新架构，只是键名换了外衣。"""
    _need(KREA2_FILE, KREA2_PACKED)
    assert KREA2.cfg_from_header(header_shapes(KREA2_PACKED)) == \
        KREA2.cfg_from_header(header_shapes(KREA2_FILE))


def test_prefix_normalization_does_not_invent_families():
    """2512 带前缀、剥完仍谁都不像：前缀归一不会把外家族文件判成已验家族（键名差在层名，不是前缀）。"""
    _need(Q2512_FILE)
    with pytest.raises(EngineError) as exc:
        detect_family(set(header_shapes(Q2512_FILE)))
    assert exc.value.code == "family_unsupported"


def test_quant_form_is_read_from_header():
    """码制形态从 header 判：文件名写着 fp8/int8conv 都不算数。"""
    from neolab.core.registry import quant_form_of

    _need(KREA2_FILE, KREA2_NVFP4, KREA2_MOODY_NVFP4, KREA2_NAME_FP8_HEADER_PLAIN,
          KREA2_PREFIXED_LAYER_TABLE_INT8)
    assert quant_form_of(KREA2_FILE) == "int8_convrot"
    assert quant_form_of(KREA2_PACKED) == "int8_convrot"        # repack 后形态不变
    assert quant_form_of(KREA2_NVFP4) == "nvfp4"
    assert quant_form_of(KREA2_MOODY_NVFP4) == "nvfp4"          # 无层表版：靠 weight_scale_2 认
    assert quant_form_of(KREA2_NAME_FP8_HEADER_PLAIN) == "plain"
    # 层表按裸基键记账 + 整副前缀：剥前缀才查得到 int8_tensorwise/convrot（旧口径落空 = 误判 fp8）
    assert quant_form_of(KREA2_PREFIXED_LAYER_TABLE_INT8) == "int8_convrot"


def test_check_role_quant_enforces_header_form():
    """档与码制对账按 header 执法：文件名标记只在 header 判不出时才说话。"""
    from neolab.core.registry import check_role_quant

    _need(KREA2_NVFP4, KREA2_NAME_FP8_HEADER_PLAIN, KREA2_PREFIXED_LAYER_TABLE_INT8)
    role = KREA2.role("dit")
    check_role_quant(role, KREA2_NVFP4, "nvfp4")                # 形态吻合 -> 通过
    check_role_quant(role, KREA2_PREFIXED_LAYER_TABLE_INT8, "int8")   # 层表 int8 -> int8 档通过
    with pytest.raises(EngineError) as exc:                      # 同一发按 nvfp4 档要拦
        check_role_quant(role, KREA2_PREFIXED_LAYER_TABLE_INT8, "nvfp4")
    assert exc.value.code == "quant_file_mismatch"
    assert exc.value.details["header_form"] == "int8_convrot"
    with pytest.raises(EngineError) as exc:                      # header 无码 -> 文件名执法
        check_role_quant(role, KREA2_NAME_FP8_HEADER_PLAIN, "int8")
    assert exc.value.code == "quant_file_mismatch"
    check_role_quant(role, KREA2_NAME_FP8_HEADER_PLAIN, "bf16")  # 反量化档不设码制要求


def test_nvfp4_is_a_declared_krea2_quant_format():
    """nvfp4 进了家族词表：请求档能过 schema，直挂实现由家族装载侧消费。"""
    assert "nvfp4" in KREA2.quant_formats
    assert "nvfp4" in KREA2.role("dit").quant_ok


@pytest.mark.heavy
def test_nvfp4_request_on_non_blackwell_is_explicit(monkeypatch):
    """非 Blackwell 卡请求 `quant=nvfp4`：装载侧显式报码，不静默反量化（静默 = 24 GiB 级 OOM）。

    本机是 Blackwell，真硬件那一发跑不到，就把闸门钉在装载入口：`nvfp4_supported()` 判假时
    `load_assets` 必须在碰权重文件之前抛 `quant_unsupported`（抛在装载前 = 不占显存、不落半截会话）。
    """
    from neolab.families import krea2 as krea2_mod

    monkeypatch.setattr(krea2_mod, "nvfp4_supported", lambda: False)
    with pytest.raises(EngineError) as exc:
        krea2_mod.load_assets({"dit": "krea2_turbo_nvfp4.safetensors"},
                              roles=("dit",), options={"quant": "nvfp4"})
    assert exc.value.code == "quant_unsupported"
    assert "Blackwell" in str(exc.value)


@pytest.mark.heavy
def test_nvfp4_load_enables_w4a4(monkeypatch):
    """家族装载 nvfp4 档时把 W4A4 快路装上；int8 档不装（int8 核自己吃 bf16 激活）。

    装载本体打桩：这一条判的是「家族装载侧在 nvfp4 档装了快路 + 统计里带出快路在位」，
    不该为此把 12.1B 权重搬上卡。
    """
    from neolab.families import krea2 as krea2_mod

    seen = []
    monkeypatch.setattr(krea2_mod, "enable_nvfp4_activation_quant",
                        lambda: seen.append("w4a4") or True)
    monkeypatch.setattr(krea2_mod, "nvfp4_activation_quant_enabled", lambda: "w4a4" in seen)
    monkeypatch.setattr(krea2_mod, "load_krea2_dit",
                        lambda path, **kw: (object(), {}, {"quantized": 1}))

    assets = krea2_mod.load_assets({"dit": "krea2_turbo_nvfp4.safetensors"},
                                   roles=("dit",), options={"quant": "nvfp4"})
    assert seen == ["w4a4"]
    assert assets["stats"]["dit"]["w4a4"] is True

    seen.clear()
    assets = krea2_mod.load_assets({"dit": "krea2_turbo_int8_convrot.safetensors"},
                                   roles=("dit",), options={"quant": "int8"})
    assert seen == []
    assert assets["stats"]["dit"]["w4a4"] is False
    assert seen == []
    assert assets["stats"]["dit"]["w4a4"] is False


def test_load_assets_stores_models_under_role_names(monkeypatch):
    """资产键 = 角色名（dit/te/vae）：会话机制（复用判定/驻留安置/装载计数）全按角色名查。

    键名与角色名漂移就会让 `keep_role` 空转（卸载政策失效、`dit_freed_bytes` 恒 0），
    复用判定永远落空（连发第二发新旧权重同瞬态：实测峰 26017 > 卡总量 24455 MiB，
    WDDM 溢到系统内存、步时劣化 8 倍；krea2/qwen21 历史上真踩过）。装载本体打桩，
    这一条只判键名契约：键漂了 `assets["dit"]` 直接 KeyError。
    """
    from neolab.families import krea2 as krea2_mod
    from neolab.families import qwen21 as qwen21_mod

    monkeypatch.setattr(krea2_mod, "load_krea2_dit",
                        lambda path, **kw: (object(), {}, {"resident_bytes": 1}))
    monkeypatch.setattr(krea2_mod, "nvfp4_activation_quant_enabled", lambda: False)
    assets = krea2_mod.load_assets({"dit": "d.safetensors"}, roles=("dit",))
    assert assets["dit"] is not None        # 角色名键：会话机制看得见

    monkeypatch.setattr(qwen21_mod, "load_q21_dit", lambda path, **kw: (object(), {}))
    assets = qwen21_mod.load_assets({"dit": "d.safetensors"}, roles=("dit",))
    assert assets["dit"] is not None


LORA_SAMPLES = {
    "qwen21": _ROOT / "loras" / "QwenImage2.1" / "qwen-image-2.1-outpaint-v2.safetensors",
    "minimax_h3": _ROOT / "loras" / "MMH3" / "VBVR_H3_attn_only.safetensors",
    "krea2": _ROOT / "loras" / "krea2" / "Official" / "krea2_turbo_lora_rank_64_bf16.safetensors",
    "krea2_packed": _ROOT / "loras" / "krea2" / "Official" / "krea2_coolblue.safetensors",
    "moss": MOSS_LORA_FILE,
}


def test_families_declare_component_signatures():
    """契约位：五族都声明 `te_detect` / `vae_detect` / `vae_kind`，未声明的不参与判族。

    M-Z2 把 `z_image` 从"只声明 DiT"推进到"声明条件件"（Qwen3-4B 文本塔 + Flux.1 AE）。
    """
    declared = ("qwen21", "minimax_h3", "krea2", "moss", "z_image")
    assert all(callable(FAMILIES[i].te_detect) and callable(FAMILIES[i].vae_detect)
               and callable(FAMILIES[i].vae_kind)
               for i in declared)
    assert all(s.te_detect is None and s.vae_detect is None and s.vae_kind is None
               for s in FAMILIES.values() if s.id not in declared)


def test_component_signatures_are_mutually_exclusive():
    """四族 TE/VAE 形状签名互斥：真机样本每发只命中它自己那族（4B/8B/32B 与 q1/q21/H3 双 VAE）。

    互斥靠**形状负标记**执法（`parts/*/te.py|vae.py`）：纯文本 Qwen3 与 VL 文本塔同形状但没视觉塔、
    `model.language_model.` 前缀（v5 布局）不是装载器认的键、wan2.2 VAE 是 conv1=96 + 两级嵌套、
    flux2 是 quant_conv 64 -> 32 —— 4B/8B/32B 之间靠 hidden/ffn 档位。
    MOSS（M10 第一刀）也在扫描列表里：q1/q21/H3 的 TE/VAE 真件不得被 MOSS 签名认领。
    """
    _need(TE4_FILE, TE8_FILE, VAE1_FILE, VAE21_FILE, H3_VIDEO_VAE_FILE, H3_AUDIO_VAE_FILE)
    te_samples = ((TE4_FILE, "krea2"), (TE8_FILE, "qwen21"))
    vae_samples = ((VAE1_FILE, "krea2"), (VAE21_FILE, "qwen21"),
                   (H3_VIDEO_VAE_FILE, "minimax_h3"), (H3_AUDIO_VAE_FILE, "minimax_h3"))
    specs = (QWEN21, MINIMAXH3, KREA2, moss_mod.MOSS)
    for path, want in te_samples:
        shapes = header_shapes(path)
        hits = [s.id for s in specs
                if s.te_detect is not None and s.te_detect(shapes)]
        assert hits == [want], (path.name, hits)
    for path, want in vae_samples:
        shapes = header_shapes(path)
        hits = [s.id for s in specs
                if s.vae_detect is not None and s.vae_detect(shapes)]
        assert hits == [want], (path.name, hits)


def test_lora_signatures_are_mutually_exclusive():
    """五族的 LoRA 签名互斥：真机样本每发至多命中一族，且命中的就是它自己的族。

    互斥靠各族签名里的**负标记**执法（`parts/*/lora.py`）：2.1 的 `img_mlp.gate_up` 含子串
    `mlp.gate`（Krea2 的 MLP 标记），Krea2 的 repack 也有 `transformer_blocks.N.attn.to_q`
    （2.1 的 attn 尾巴）—— 末段精确匹配 + 正/负双判才让各族互不越界。
    Z-Image（M-Z1）与 MOSS 同为 `layers.N` 前缀，靠层内键形互斥（`attention.*`/`proj.*`）。
    """
    _need(*LORA_SAMPLES.values())
    declared = [s for s in FAMILIES.values() if s.lora_detect is not None]
    for want, path in LORA_SAMPLES.items():
        keys = set(header_shapes(path))
        hits = [s.id for s in declared if s.lora_detect(keys)]
        assert hits == [want.replace("_packed", "")], (path.name, hits)
    # 未声明签名的家族不参与判族（核心只遍历 lora_detect 非空的家族）
    assert {s.id for s in declared} == {"qwen21", "minimax_h3", "krea2", "moss", "z_image"}


def test_manifest_declares_factory_quant_for_every_family():
    """契约位：每族在 manifest 里点名出厂档（`default_quant`），且必在自家词表内。

    为什么是契约位而不是前端约定：`quant_formats` 是**合法词表**（装载侧的验收集），
    各家第一项都写 int8 —— 它不表意出厂值。前端曾经一律拿 `quant_formats[0]` 当出厂值，
    Z-Image（出厂件 plain bf16）首发就撞 `quant_file_mismatch`。出厂值的事实来源只有一个：
    出厂 DiT 文件的 header 码制形态。
    """
    from neolab.families.base import default_quant_for
    from neolab.core.manifest import manifest

    fams = manifest()["families"]
    assert fams, "manifest 没有家族"
    for spec in FAMILIES.values():
        row = fams[spec.id]
        dq = row.get("default_quant")
        assert isinstance(dq, str), (spec.id, dq)
        assert dq == default_quant_for(spec), spec.id
        if spec.quant_formats:
            assert dq in spec.quant_formats, (spec.id, dq, list(spec.quant_formats))
        else:
            assert dq == "", spec.id


def test_factory_quant_follows_the_factory_file_form():
    """出厂档 = 出厂件的 header 形态（与解析期执法同一张 `FORM_QUANT` 表），不是词表第一项。

    MOSS 出厂件是 int8_convrot -> int8 档（与旧行为逐位一致）；Z-Image 出厂件是 plain -> bf16 档
    （旧行为给 int8 = 引擎显式拒的那一发）。出厂件不在盘上时落词表第一项（不猜）。
    """
    from neolab.families.base import PLAIN_STAGE_ORDER, default_quant_for
    from neolab.core.registry import family_default_file, quant_form_of
    from neolab.quant.header import FORM_QUANT

    seen = 0
    for spec in FAMILIES.values():
        stages = tuple(spec.quant_formats or ())
        if not stages:
            continue
        path = family_default_file(spec)
        if path is None:
            assert default_quant_for(spec) == stages[0], spec.id
            continue
        seen += 1
        form = quant_form_of(path)
        want = FORM_QUANT.get(form, "")
        if form in ("plain", "gguf_fp"):
            want = next((s for s in PLAIN_STAGE_ORDER if s in stages), "")
        assert default_quant_for(spec) == (want if want in stages else stages[0]), (spec.id, form)
    if seen < 4:
        pytest.skip(f"真机出厂件样本太少（{seen}）—— 模型根无出厂件，判据空转（缺件优雅 skip）")


