"""Z-Image 家族面单测（M-Z1 + M-Z2）：注册表可见性、契约声明、请求闸门、角色接线状态。

M-Z1 的口径是 **DiT-only**（探测 / header 反解 / 装载 / 前向 / 采样链）；M-Z2 把出图路径接上：
`te`（Qwen3-4B 模板编码 + `hidden_states[-2]` 单抽头，编完卸塔）与 `vae`（Flux.1 16 通道 AE，
后验均值 + scale/shift 常数）两个角色必填且点名，`condition` / `decode` 钩子落地，条件件签名
（`te_detect` / `vae_detect` / `vae_kind`）进解析期执法 —— 装错件在装载期就显式失败。
LoRA 面：`lora_detect` = 家族可见性（header-only），`apply_loras` / `release_loras` = 注入刀
（M-Z2 已落地，`tests/test_z_image_lora_inject.py` 执法）；识别与注入在 `describe_ready()`
里分开报真状态（`lora_detect` / `lora_apply` / `lora_inject_ready`）。
全程 CPU + 只读 header（`disk` 件不在本机就 skip，无 `gpu` 标记）。
"""
import itertools
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import neolab.families  # noqa: F401  import 即注册
from neolab.core import registry
from neolab.families import z_image as zf
from neolab.families.base import FAMILIES, capability_matrix, get_family
from neolab.core.manifest import manifest
from neolab.core.sampler import STEP_KERNELS
from neolab.core.schema import GenerateRequest, validate
from neolab.errors import EngineError
from neolab.parts.z_image import keymap as zk
from neolab.parts.z_image import lora as zl

MODELS = registry.MODEL_ROOT          # 模型根派生（不钉死机器盘符位）；缺件由 _need 优雅 skip
ZIMAGE_DIR = MODELS / "diffusion_models" / "zimage"
POS_FILES = (ZIMAGE_DIR / "z_image_turbo_int8_convrot.safetensors",
             ZIMAGE_DIR / "z_image_turbo_bf16.safetensors",
             ZIMAGE_DIR / "NS/ZIT-NSW_Photorealistic_90_fp8.safetensors")
Z = zf.ZIMAGE


def _need(path, label):
    if not path.is_file():
        pytest.skip(f"{label} 不在本机：{path}")
    return path


def _req(**over):
    base = {"prompt": "a red fox", "height": 832, "width": 1216}
    base.update(over)
    return GenerateRequest(**base)


# ---- 注册表可见性 ----

def test_family_is_registered_and_visible_everywhere():
    assert "z_image" in FAMILIES
    assert get_family("z_image") is Z
    assert Z.id == "z_image" and Z.media == "image"
    assert Z.display == "Z-Image (Turbo)"
    m = manifest()
    assert "z_image" in m["families"] and m["media"]["z_image"] == "image"
    assert m["capabilities"]["z_image"]["t2i"] is True
    assert m["capabilities"]["z_image"]["lora"] is True
    assert m["capabilities"]["z_image"]["negative_cfg"] is False
    row = m["families"]["z_image"]
    assert row["quant_formats"] == list(zf.QUANT_STAGES)
    assert row["budget_peak_mib"] == Z.budget_peak_mib
    roles = {r["role"]: r for r in row["roles"]}
    assert set(roles) == {"dit", "lora", "te", "vae"}
    # manifest 的 default 是相对模型根的路径（含角色子目录），前端要点名到文件
    assert roles["dit"]["default"] == zf.DIT_DEFAULT


@pytest.mark.disk
def test_registry_classifies_real_dit_files_as_zimage():
    for path in POS_FILES:
        path = _need(path, "Z-Image DiT")
        assert registry.family_of(path, cache=False) == "z_image", path.name


@pytest.mark.disk
def test_list_models_reports_zimage_family(tmp_path, monkeypatch):
    """`/engine/models` 的家族列要看得见 z_image（前端选择器唯一的事实源）。"""
    files = [p for p in POS_FILES if p.is_file()]
    if not files:
        pytest.skip("本机无 Z-Image DiT")
    entries = [{"path": str(p), "family": "dit", "format_hint": "plain",
                "size_gb": round(p.stat().st_size / 2**30, 2)} for p in files]
    monkeypatch.setattr(registry, "scan", lambda root=None, **kw: list(entries))
    monkeypatch.setattr(registry, "FAMILY_CACHE", tmp_path / "cache.json")
    by_path = {e["path"]: e for e in registry.list_models()}
    for p in files:
        assert by_path[str(p)]["engine_family"] == "z_image", p.name


def test_describe_ready_reports_detection_and_injection_separately():
    ready = zf.describe_ready()
    assert ready["id"] == "z_image" and ready["status"] == "preview"
    assert ready["dit_forward"] is True and ready["lora_detect"] is True
    assert ready["lora_apply"] is True and ready["lora_release"] is True
    # M-Z2：TE / AE 装载与出图路径已接（探测与装载同板报真状态）
    assert ready["te"] is True and ready["ae"] is True
    assert ready["te_loadable"] is True and ready["vae_loadable"] is True
    assert ready["lora_inject_ready"] is True and zl.LORA_INJECT_READY is True
    assert ready["img2img"] is False and ready["inpaint"] is False and ready["hi_res"] is False
    assert ready["video"] is False and ready["tae"] is False and ready["refiner"] is False
    assert ready["stage"] == zf.NOT_READY_STAGE
    assert ready["blocked"] == list(zf.BLOCKED_COMPONENTS)
    assert ready["blockers"] == list(zf.NOT_READY_BLOCKERS)
    assert ready["ready"] == list(zf.READY_COMPONENTS)
    for wired in ("predict", "dit_forward_t2i", "condition", "decode",
                  "load_assets:te", "load_assets:vae", "qwen3_te_encode",
                  "lora_pairing", "lora_width_enforce", "lora_injection"):
        assert wired in ready["ready"], wired
    for blocked in ("preprocess_refs", "img2img", "hi_res", "inpaint", "refiner"):
        assert blocked in ready["blocked"], blocked
        assert blocked not in ready["ready"]
    assert capability_matrix()["z_image"] == Z.capabilities.to_dict()


# ---- 契约声明：量化档 / CFG 窗 / 采样出厂档 / 潜变量格 / 角色 ----

def test_quant_vocabulary_has_no_unproven_formats():
    """`nvfp4` / `int4` / `mxfp4` 在 Z-Image 侧无取证件 -> 不进请求档词表（无证据不承诺）。"""
    assert set(Z.quant_formats) == {"int8", "fp8", "bf16"}
    for banned in ("nvfp4", "int4", "mxfp4", "fp16", "gguf_q8"):
        assert banned not in Z.quant_formats
    markers = {m.lower() for m in Z.roles[0].quant_ok}
    assert {"int8_convrot", "int8_tensorwise", "int8", "fp8_scaled", "fp8", "bf16",
            "plain"} <= markers
    assert not any(m.startswith(("nvfp4", "int4")) for m in markers)


def test_cfg_window_is_a_single_point_one():
    """Turbo 出厂无 CFG 分支：`cfg_min == cfg_max == 1.0`，负向能力位关。"""
    assert Z.sampling.cfg_min == Z.sampling.cfg_max == 1.0
    assert zf.CFG_MIN == zf.CFG_MAX == zk.ZIMAGE_CFG_DEFAULT
    assert Z.capabilities.negative_cfg is False
    assert Z.capabilities.t2i is True and Z.capabilities.img2img is False


def test_sampling_defaults_are_the_turbo_recipe():
    assert Z.sampling.shift == 3.0 and zf.SHIFT == zk.ZIMAGE_SHIFT
    assert Z.sampling.default_steps == 9 == zf.DEFAULT_STEPS == zk.ZIMAGE_STEPS_DEFAULT
    assert Z.sampling.kernels == ("euler",) and Z.sampling.schedulers == ("simple",)
    assert set(Z.sampling.kernels) <= set(STEP_KERNELS)


def test_sigma_table_shape_and_monotonicity():
    sig = Z.sampling.sigmas(9, 3952, Z.sampling.shift)
    assert len(sig) == 10 and sig[0] == 1.0 and sig[-1] == 0.0
    assert all(a > b for a, b in itertools.pairwise(sig))
    assert Z.sampling.sigmas(20, 3952, Z.sampling.shift)[0] == 1.0
    assert len(Z.sampling.sigmas(1, 3952, Z.sampling.shift)) == 2
    # sigma 表逐位 parity 已证（参照 `model_sampling.py:ModelSamplingDiscreteFlow`，
    # 逐位件在 `tests/test_z_image_dit.py::test_sigma_table_bitwise_parity_with_comfy_flow_shift`）；
    # 挂账的是参照侧 token 距离加权采样层（本机参照源无此类）与 TE 塔的逐位等价
    assert "sampling_chain_reference_parity" in zf.NOT_READY_BLOCKERS
    assert "te_reference_parity_unproven" in zf.NOT_READY_BLOCKERS
    assert "flowrms_shift_token_weighting" in zf.BLOCKED_COMPONENTS


def test_latent_grid_is_ae_grid_with_patch_inside_model():
    assert (Z.latent.latent_channels, Z.latent.spatial_down, Z.latent.patch) == (16, 8, 2)
    assert Z.latent.align == 16 == zf.LATENT_ALIGN
    assert Z.latent.grid(832, 1216) == (104, 152)
    assert Z.latent.grid(1024, 1408) == (128, 176)
    assert Z.latent.tokens(1024, 1408) == 64 * 88 == 5632
    assert zf.PACKED_CHANNELS == 64 and zf.COND_WIDTH == 2560
    for bad in ((1000, 1000), (832, 834)):
        with pytest.raises(EngineError) as exc:
            Z.latent.grid(*bad)
        assert exc.value.code == "size_not_aligned"


def test_roles_are_three_required_plus_optional_lora():
    """角色面（M-Z2）：dit/te/vae 全必填且点名，lora 可选；条件件签名钩子已接。

    阶段角色集与卸载政策是显存账的口径：条件只装 TE、采样只装 DiT、解码只装 AE，
    编完安置条件塔 + 解码前卸器（`te_unload_after_condition` / `unload_dit_before_decode`）。
    条件塔落哪一档是 M21 的驻留政策（`te_residency`），由阶段机落地、metrics 记落档。
    """
    roles = {r.role: r for r in Z.roles}
    assert set(roles) == {"dit", "lora", "te", "vae"}
    assert roles["dit"].required is True and roles["dit"].default
    for role in ("te", "vae"):
        assert roles[role].required is True and roles[role].default, role
    assert roles["lora"].required is False
    assert roles["te"].default == zf.TE_DEFAULT and roles["vae"].default == zf.VAE_DEFAULT
    assert Z.sampling_roles == ("dit",)
    assert Z.condition_roles == ("te",) and Z.decode_roles == ("vae",)
    assert Z.te_unload_after_condition is True and Z.unload_dit_before_decode is True
    assert Z.release_role_after_condition == "te" and Z.release_role_before_decode == "dit"
    # 驻留档 = "cpu"：连发复用条件塔（pinned 升回卡上），采样期显存峰值一位不长
    # —— "vram" 会把 bf16 档 TE 7.5 GiB 压进采样期，24G 卡顶穿（政策与显存账同时成立才是政策）
    assert Z.te_residency == "cpu"
    # 解码前 DiT（批次 3）：出厂 "vram" 起手 + 自动降级链 —— int8 留在卡上（零搬运），
    # bf16 卡上付不起 11.5 GB 时退 "cpu"（pinned 升回 0.43 s，仍比磁盘重读快 20 倍）。
    assert Z.dit_residency == "vram"
    assert Z.ref_condition_roles == ()          # 参考编码面未接（不猜"vae 大概是编码用的"）

    for hook in ("te_detect", "vae_detect", "vae_kind"):
        assert callable(getattr(Z, hook)), hook


@pytest.mark.disk
def test_condition_component_signatures_classify_real_files():
    """条件件签名对真件执法：TE/AE 判本族，异族件判非（装错在装载期就炸，不静默）。"""
    te = MODELS / "text_encoders" / "qwen_3_4b.safetensors"
    ae = MODELS / "vae" / "ae.safetensors"
    other_te = MODELS / "text_encoders" / "qwen3vl_4b_fp8_scaled.safetensors"
    other_ae = MODELS / "vae" / "flux2-vae_small.safetensors"
    assert registry.te_family(_need(te, "Z-Image TE"), cache=False) == "z_image"
    assert registry.vae_family(_need(ae, "Flux.1 AE"), cache=False) == "z_image"
    assert registry.vae_kind_of(_need(ae, "Flux.1 AE"), cache=False) == "image"
    for path, hook in ((other_te, Z.te_detect), (other_ae, Z.vae_detect)):
        if Path(path).is_file():
            assert hook(registry.header_shapes(path)) is False, path.name



# ---- 请求闸门（`schema.validate`）：越档逐项显式失败，正常档放行 ----

GATES = [
    ({}, None),
    ({"quant": "int8"}, None),
    ({"quant": "fp8"}, None),
    ({"quant": "nvfp4"}, "quant_unsupported"),
    ({"quant": "int4"}, "quant_unsupported"),
    ({"quant": "mxfp4"}, "quant_unsupported"),
    ({"quant": "fp16"}, "quant_unsupported"),
    ({"attn": "segmented"}, "attn_unsupported"),
    ({"cfg": 1.5}, "cfg_out_of_range"),
    ({"cfg": 0.5}, "cfg_out_of_range"),
    ({"negative": "ugly"}, "capability_unsupported"),
    ({"sampler": "er_sde"}, "sampler_unsupported"),
    ({"sampler": "ddim"}, "sampler_unsupported"),
    ({"scheduler": "karras"}, "scheduler_unsupported"),
    ({"height": 1000, "width": 1000}, "size_not_aligned"),
    ({"height": 832, "width": 834}, "size_not_aligned"),
    ({"steps": 0}, "request_invalid"),
    ({"steps": 151}, "request_invalid"),
    ({"refs": ["x.png"]}, "capability_unsupported"),
    ({"lora": [{"path": "loras/zimage/any.safetensors", "strength": 1.0}]}, None),
    ({"lora": ["loras/zimage/any.safetensors"]}, "lora_entry_invalid"),
    ({"family": "moss"}, "family_unsupported"),
]


@pytest.mark.parametrize("kw,code", GATES, ids=[str(k) for k, _ in GATES])
def test_request_gates(kw, code):
    req = _req(**kw)
    if code is None:
        out = validate(req, Z)
        assert out["grid"] == Z.latent.grid(req.height, req.width)
        assert out["quant"] == req.quant and out["shift"] == zf.SHIFT
        return
    with pytest.raises(EngineError) as exc:
        validate(req, Z)
    assert exc.value.code == code, (kw, exc.value.code)


def test_turbo_text_to_image_request_is_accepted():
    out = validate(_req(steps=9, sampler="euler", scheduler="simple", cfg=1.0, quant="bf16"), Z)
    assert out["tokens"] == 3952 and out["grid"] == (104, 152)
    assert out["shift"] == 3.0 and out["quant"] == "bf16"


@pytest.mark.disk
def test_default_models_are_named_and_self_family():
    """家族默认（请求不给模型时的落点）：三角色全点名、在盘、解析期签名认得回本族。"""
    req = _req(family="z_image", quant="bf16")
    try:
        resolved = registry.resolve_models(req, Z)
    except EngineError as exc:
        pytest.skip(f"Z-Image 出厂件不在本机（{exc.code}）：缺件优雅 skip")
    assert set(resolved) == {"dit", "te", "vae"}, sorted(resolved)
    for role, path in resolved.items():
        assert Path(path).is_file(), (role, path)
    assert registry.family_of(resolved["dit"], cache=False) == "z_image"
    assert registry.te_family(resolved["te"], cache=False) == "z_image"
    assert registry.vae_family(resolved["vae"], cache=False) == "z_image"
    roles = {r["role"]: r for r in manifest()["families"]["z_image"]["roles"]}
    assert roles["dit"]["default"] == zf.DIT_DEFAULT
    assert roles["te"]["default"] == zf.TE_DEFAULT
    assert roles["vae"]["default"] == zf.VAE_DEFAULT
    assert Path(zf.DIT_DEFAULT) == Path(*Path(resolved["dit"]).parts[-2:])


def test_condition_and_decode_are_wired_with_explicit_handles():
    """出图路径已接：缺角色句柄是 `model_required`（不再是 `component_not_ready`）。"""
    req = _req()
    with pytest.raises(EngineError) as e:
        zf.condition({"te": None}, req, "cpu", "bfloat16")
    assert e.value.code == "model_required"
    with pytest.raises(EngineError) as e:
        zf.condition({"te": object(), "tokenizer": None}, req, "cpu", "bfloat16")
    assert e.value.code == "model_required"
    with pytest.raises(EngineError) as e:
        zf.decode({}, torch.zeros(1, 16, 4, 4), req, "cpu", "bfloat16")
    assert e.value.code == "model_required"
    assert zf.NOT_READY_STAGE == "refiner_faces"
    assert "lora_injection_not_wired" not in zf.NOT_READY_BLOCKERS
    assert "te_qwen3_not_wired" not in zf.NOT_READY_BLOCKERS
    assert "ae_flux1_not_wired" not in zf.NOT_READY_BLOCKERS



@pytest.mark.disk
def test_real_loras_are_family_visible_and_injection_hooks_wired():
    """识别 + 注入同板：真件 LoRA 判族可见，能力位开、注入/卸钩钩子都在（M-Z2）。"""
    files = sorted((MODELS / "loras" / "zimage").rglob("*.safetensors"))
    if not files:
        pytest.skip(f"本机无 Z-Image LoRA：{MODELS / 'loras' / 'zimage'}")
    assert registry.lora_family(files[0], cache=False) == "z_image"
    assert Z.capabilities.lora is True
    assert callable(Z.apply_loras) and callable(Z.release_loras)
    assert callable(Z.lora_detect)
    assert Z.lora_detect(list(registry.lora_keys(files[0]))) is True


@pytest.mark.disk
def test_stale_negative_cache_does_not_hide_the_family(tmp_path, monkeypatch):
    """负签名缓存不粘读侧：家族落地后，旧进程写下的 `unsupported(...)` 必须自己重判回来。

    真机症状：Studio 的 DiT 下拉只剩「自动（家族默认）」、LoRA 列表整条空 —— 签名缓存里
    `F:\\models\\diffusion_models\\zimage\\*` 与 `loras\\zimage\\**` 全写着 `unsupported(...)`，
    读侧 `if key in fam` 让负条目永不重判（服务重启也没用：重启只重读缓存）。
    这一条把"清缓存"从人工步骤改成引擎自己会翻篇。
    """
    dit = [p for p in POS_FILES if p.is_file()]
    loras = sorted((MODELS / "loras" / "zimage").rglob("*.safetensors"))[:5]
    if not dit or not loras:
        pytest.skip("本机无 Z-Image DiT / LoRA")
    cache = tmp_path / "engine_model_families.json"
    stale = {str(p): "unsupported(family_unsupported)" for p in dit}
    stale.update({str(p): "unsupported(lora_family_unsupported)" for p in loras})
    cache.write_text(json.dumps(stale, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(registry, "FAMILY_CACHE", cache)
    for p in dit:
        assert registry.family_of(p) == "z_image", p.name
    for p in loras:
        assert registry.lora_family(p) == "z_image", p.name
    # 重判后写回 = 正判定落地，之后扫盘不再读 header（成本不翻倍）
    left = json.loads(cache.read_text(encoding="utf-8"))
    assert [left[str(p)] for p in dit] == ["z_image"] * len(dit)
    assert [left[str(p)] for p in loras] == ["z_image"] * len(loras)


@pytest.mark.disk
def test_list_models_reprobes_stale_negatives(tmp_path, monkeypatch):
    """扫盘侧同口径：`key not in cache` 的旧读法会把负条目永久留在 `/engine/models` 清单上。"""
    files = [p for p in POS_FILES if p.is_file()]
    if not files:
        pytest.skip("本机无 Z-Image DiT")
    entries = [{"path": str(p), "family": "dit", "format_hint": "plain",
                "size_gb": round(p.stat().st_size / 2 ** 30, 2)} for p in files]
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({str(p): "unsupported(family_unsupported)" for p in files}),
                     encoding="utf-8")
    monkeypatch.setattr(registry, "scan", lambda root=None, **kw: list(entries))
    monkeypatch.setattr(registry, "FAMILY_CACHE", cache)
    by_path = {e["path"]: e for e in registry.list_models()}
    assert [by_path[str(p)]["engine_family"] for p in files] == ["z_image"] * len(files)


def test_factory_quant_is_bf16_not_the_first_vocabulary_entry():
    """出厂档走契约（`manifest.families[].default_quant`），不是 `quant_formats[0]`。

    Z-Image 的词表第一项是 int8，出厂件 `zimage/z_image_turbo_bf16.safetensors` 是 plain ——
    前端拿词表第一项当出厂值，等于首发一份与文件码制不吻合的档，引擎显式
    `quant_file_mismatch`（Studio 页上那张红卡）。出厂值的事实来源 = 出厂件的 header 形态。
    """
    # 出厂件不在盘上时 default_quant 退词表第一项（不猜）：缺件优雅 skip，不钉死机器位。
    path = _need(ZIMAGE_DIR / Path(zf.DIT_DEFAULT).name, "Z-Image 出厂件")
    row = manifest()["families"]["z_image"]
    assert row["quant_formats"] == list(zf.QUANT_STAGES)
    assert row["quant_formats"][0] == "int8"      # 词表第一项 = 装载最省那档，不表意出厂值
    assert row["default_quant"] == "bf16"
    assert row["default_quant"] in row["quant_formats"]
    # 出厂档必须与出厂件码制相容（与解析期执法同一口径：引擎不会自己拒自己声明的出厂档）
    registry.check_role_quant(Z.role("dit"), path, row["default_quant"])


