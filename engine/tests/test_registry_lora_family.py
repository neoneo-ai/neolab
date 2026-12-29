"""LoRA 家族识别单测（M9b）：`registry.lora_family` 的三条出口 + `list_models` 的 LoRA 家族列。

真机 LoRA 只读 header（不载权重、不要 GPU）；文件不在本机就 skip，不炸 CI。
判据事实来源 = header 的键：目录名与文件名里的族名是 hint，测试里专门有一条按键判的样本
（`QwenImage2511` 目录里那发键形是 2.1 的 LoRA，按目录名分会判错）。
"""
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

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
from neolab.core.registry import list_models, lora_family, lora_keys, resolve_model
from neolab.errors import EngineError
from neolab.parts.h3.lora import lora_signature as h3_sig
from neolab.parts.krea2.lora import lora_signature as krea2_sig
from neolab.parts.moss.lora import lora_signature as moss_sig
from neolab.parts.q21.lora import lora_signature as q21_sig
from neolab.parts.z_image.lora import lora_signature as zimage_sig

LORA_ROOT = registry.MODEL_ROOT / "loras"          # 模型根派生（不钉死机器盘符位）
Q21_LORA = LORA_ROOT / "QwenImage2.1" / "qwen-image-2.1-outpaint-v2.safetensors"
Q21_LORA_SPLIT = LORA_ROOT / "QwenImage2.1" / "Qwen21-换身bfs_body_swap_v1.0_qwen_2.1.safetensors"
H3_LORA = LORA_ROOT / "MMH3" / "VBVR_H3_attn_only.safetensors"
H3_LORA_KOHYA = LORA_ROOT / "MMH3" / "W" / "sagging-h3-v0.2ref.safetensors"
KREA2_LORA = LORA_ROOT / "krea2" / "Official" / "krea2_turbo_lora_rank_64_bf16.safetensors"
KREA2_LORA_PACKED = LORA_ROOT / "krea2" / "Official" / "krea2_coolblue.safetensors"
SDXL_LORA = LORA_ROOT / "SDXL" / "sdxl_lightning_4step_lora.safetensors"
DUAL_LORA = LORA_ROOT / "QwenImage2511" / "2511-AnyPose-base-000006250.safetensors"


def _need(path):
    if not path.is_file():
        pytest.skip(f"LoRA 不在本机：{path}")
    return path


def _keys_of(path):
    with safe_open(str(path), framework="pt") as f:
        return list(f.keys())


def _write_lora(path, bases, rank=4, dim=8):
    """合成 LoRA：`<基模权重键> + .lora_A/.lora_B`（签名只吃键名，张量给零）。"""
    tensors = {}
    for base in bases:
        tensors[f"{base}.lora_A.weight"] = torch.zeros(rank, dim)
        tensors[f"{base}.lora_B.weight"] = torch.zeros(dim, rank)
    save_file(tensors, str(path))
    return path


Q21_BASES = ("diffusion_model.transformer_blocks.0.attn.to_q",
             "diffusion_model.transformer_blocks.0.attn.to_out.0",
             "diffusion_model.transformer_blocks.0.img_mlp.gate_up")
Q21_BASES_SPLIT = ("diffusion_model.transformer_blocks.0.attn.to_q",
                   "diffusion_model.transformer_blocks.0.img_mlp.gate_layer",
                   "diffusion_model.transformer_blocks.0.img_mlp.proj")
DUAL_BASES = ("diffusion_model.transformer_blocks.0.attn.to_q",
              "diffusion_model.transformer_blocks.0.attn.add_k_proj",
              "diffusion_model.transformer_blocks.0.attn.to_add_out",
              "diffusion_model.transformer_blocks.0.img_mlp.net.0.proj")
H3_BASES = ("diffusion_model.blocks.0.attn.qkv_proj", "diffusion_model.blocks.0.attn.out_proj",
            "diffusion_model.blocks.0.mlp.fc1", "diffusion_model.blocks.0.mlp.fc2")
H3_BASES_KOHYA = ("lora_unet_blocks_0_attn_qkv_proj", "lora_unet_blocks_0_mlp_fc1",
                  "lora_unet_blocks_0_mlp_fc2")
KREA2_BASES = ("diffusion_model.blocks.0.attn.wq", "diffusion_model.blocks.0.attn.gate",
               "diffusion_model.blocks.0.mlp.gate")
KREA2_BASES_PACKED = ("transformer.transformer_blocks.0.attn.to_gate",
                      "transformer.transformer_blocks.0.attn.to_q",
                      "transformer.text_fusion.layerwise_blocks.0.attn.to_q",
                      "transformer.text_fusion.layerwise_blocks.0.ff.gate")
ZIMAGE_BASES = ("layers.0.attention.to_q", "layers.0.feed_forward.w1",
                "layers.0.adaLN_modulation.1")
MOSS_BASES = ("diffusion_model.layers.0.proj.q", "diffusion_model.layers.0.proj.qkv",
              "diffusion_model.layers.0.proj.ffn_up_gate")
WAN_BASES = ("blocks.0.self_attn.q", "blocks.0.cross_attn.q", "blocks.0.ffn.0")
SDXL_BASES = ("lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn_q",
              "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn_k")


@pytest.mark.parametrize("path,want", [
    (Q21_LORA, "qwen21"), (Q21_LORA_SPLIT, "qwen21"),
    (H3_LORA, "minimax_h3"), (H3_LORA_KOHYA, "minimax_h3"),
    (KREA2_LORA, "krea2"), (KREA2_LORA_PACKED, "krea2"),
])
def test_real_lora_files_resolve_to_a_family(path, want):
    """真机 LoRA 的键签名各自命中唯一家族（融合形/拆开形、点号档/kohya 平铺档、两套 repack 前缀）。"""
    assert lora_family(_need(path), cache=False) == want


def test_sdxl_kohya_lora_is_explicitly_unsupported():
    """SDXL 的 kohya LoRA 没有已注册家族：显式 `lora_family_unsupported`，不猜、不塞给别的族。"""
    path = _need(SDXL_LORA)
    with pytest.raises(EngineError) as exc:
        lora_family(path, cache=False)
    assert exc.value.code == "lora_family_unsupported"
    assert exc.value.details["registered"] == sorted(FAMILIES)
    assert exc.value.details["keys"] > 0


def test_dual_stream_lora_is_not_q21():
    """双流（1.x 系）LoRA 判不成 2.1：键形同为 `transformer_blocks`，靠双流负标记互斥。

    旧 header 口径只看前缀与块号，本机这发曾报 mapped == pairs（840/840）的假阳性。
    """
    from neolab.parts.q21.lora import read_q21_lora_header

    path = _need(DUAL_LORA)
    rep = read_q21_lora_header(path)
    assert rep["pairs"] > 0 and rep["mapped"] < rep["pairs"], rep
    assert {u["reason"] for u in rep["unmapped"]} == {"lora_target_unsupported"}
    assert q21_sig(lora_keys(path)) is False


def test_lora_family_cache_roundtrip(tmp_path, monkeypatch):
    """缓存命中：第二次调用读 `reports/engine_model_families.json`，不再读 header。"""
    path = _need(Q21_LORA)
    cache = tmp_path / "engine_model_families.json"
    monkeypatch.setattr(registry, "FAMILY_CACHE", cache)
    assert lora_family(path) == "qwen21"
    assert json.loads(cache.read_text(encoding="utf-8"))[str(path)] == "qwen21"

    def boom(_):
        raise OSError("header 不该被再读一次")

    monkeypatch.setattr(registry, "lora_keys", boom)
    assert lora_family(path) == "qwen21"


def test_list_models_reports_lora_family(tmp_path, monkeypatch):
    """`/engine/models` 的 LoRA 条目不再是 `n/a`：命中家族给家族 id，未命中给 unsupported(code)。"""
    q21, sdxl = _need(Q21_LORA), _need(SDXL_LORA)
    entries = [{"path": str(q21), "family": "lora", "format_hint": "plain", "size_gb": 0.3},
               {"path": str(sdxl), "family": "lora", "format_hint": "plain", "size_gb": 0.2}]
    monkeypatch.setattr(registry, "scan", lambda root=None, **kw: entries)
    monkeypatch.setattr(registry, "FAMILY_CACHE", tmp_path / "cache.json")
    by_path = {e["path"]: e for e in list_models()}
    assert by_path[str(q21)]["role"] == "lora"
    assert by_path[str(q21)]["engine_family"] == "qwen21"
    assert by_path[str(sdxl)]["engine_family"] == "unsupported(lora_family_unsupported)"


def test_dit_file_is_not_a_lora():
    """DiT 文件送进 `lora_family` = 零命中：LoRA 签名只认带 LoRA 尾巴的键，不认整权重。"""
    from neolab.families.qwen21 import QWEN21

    path = resolve_model("dit", QWEN21.roles[0].default)
    if not path.is_file():
        pytest.skip(f"DiT 不在本机：{path}")
    with pytest.raises(EngineError) as exc:
        lora_family(path, cache=False)
    assert exc.value.code == "lora_family_unsupported"


def test_families_declare_lora_signature_hook():
    """契约位：五族都声明 `lora_detect`，未声明的家族不参与判族；识别 ≠ 注入。"""
    declared = ("qwen21", "minimax_h3", "krea2", "moss", "z_image")
    assert all(callable(FAMILIES[i].lora_detect) for i in declared)
    assert all(s.lora_detect is None for s in FAMILIES.values() if s.id not in declared)
    # 识别 ≠ 注入：三族都声明签名；krea2 的注入钩子也已实现（能力位随注入打开）
    assert callable(FAMILIES["krea2"].lora_detect)
    assert FAMILIES["krea2"].capabilities.lora
    assert callable(FAMILIES["krea2"].apply_loras) and callable(FAMILIES["krea2"].release_loras)
    # MOSS（M10 第三刀）：签名 + 解析期验宽 + 注入刀都已落地，能力位随注入开
    assert callable(FAMILIES["moss"].lora_detect)
    assert FAMILIES["moss"].capabilities.lora is True
    assert callable(FAMILIES["moss"].apply_loras) and callable(FAMILIES["moss"].release_loras)
    # Z-Image（M-Z2）：签名 + 装载侧逐条验表 + 注入刀（拆开形 q/k/v 行切三段进 `attention.qkv`）
    # 都已落地 -> 能力位随注入开（识别 ≠ 注入这条口径不变，只是注入现在真的在了）
    assert callable(FAMILIES["z_image"].lora_detect)
    assert FAMILIES["z_image"].capabilities.lora is True
    assert callable(FAMILIES["z_image"].apply_loras) and callable(FAMILIES["z_image"].release_loras)
    # 仍未实现的是参图条件面：`predict` 的 ref 路显式 not_ready（不许静默降级）
    with pytest.raises(EngineError) as exc:
        FAMILIES["moss"].predict({}, None, 1.0, {"ref_latents": [object()]}, None, "cpu", None)
    assert exc.value.code == "component_not_ready"


def test_lora_capability_bit_tracks_injection_hooks():
    """能力位 `lora` 只随注入刀开：位开 = 双钩齐，且家族集合钉死（防"签名落地就顺带开位"）。

    口径（`docs/engine_api.md` 的「识别 ≠ 注入」）：`lora_detect` 管"这发文件是哪族的"，
    `capabilities.lora` 管"这族能不能注入"，后者的唯一凭据 = `apply_loras` + `release_loras`
    双钩齐（成对由阶段机 `StageRunner.sampling` 的 `finally` 强制）。签名先落地、注入刀后落地
    是既定顺序（Krea2、MOSS 都走的这条），能力位不许抢在注入刀前面，也不许有钩子却不报能力。
    """
    baked_hooks = {s.id for s in FAMILIES.values() if s.apply_loras is not None}
    release_hooks = {s.id for s in FAMILIES.values() if s.release_loras is not None}
    assert baked_hooks == release_hooks, (sorted(baked_hooks), sorted(release_hooks))
    opened = {s.id for s in FAMILIES.values() if s.capabilities.lora}
    assert opened == {"qwen21", "minimax_h3", "krea2", "moss", "z_image"}
    assert opened == baked_hooks
    for i in opened:
        spec = FAMILIES[i]
        assert callable(spec.apply_loras) and callable(spec.release_loras)
        assert callable(spec.lora_detect), f"{i} 能力位开了却没有签名（LoRA 选择器无从筛族）"
    for i, spec in FAMILIES.items():
        if i not in opened:
            assert spec.apply_loras is None and spec.release_loras is None
            assert not spec.capabilities.lora, f"{i} 无注入钩子却声明了 lora 能力位"


def test_synthetic_signatures_are_mutually_exclusive(tmp_path):
    """合成键形逐族对账：每族只命中自己，双流/Z-Image 层形/WAN/SDXL 谁都不命中。

    Z-Image 与 MOSS 同为 `layers.N` 前缀，靠层内键形互斥（本族 `attention.*`/`feed_forward.*`
    /`adaLN_modulation.0` 对 MOSS 的 `proj.*`）—— 这条互锁由本测试钉住。
    """
    cases = {"q21": (Q21_BASES, (q21_sig,)),
             "q21_split": (Q21_BASES_SPLIT, (q21_sig,)),
             "h3": (H3_BASES, (h3_sig,)),
             "h3_kohya": (H3_BASES_KOHYA, (h3_sig,)),
             "krea2": (KREA2_BASES, (krea2_sig,)),
             "krea2_packed": (KREA2_BASES_PACKED, (krea2_sig,)),
             "moss": (MOSS_BASES, (moss_sig,)),
             "dual": (DUAL_BASES, ()),
             "zimage": (ZIMAGE_BASES, (zimage_sig,)),
             "wan": (WAN_BASES, ()),
             "sdxl": (SDXL_BASES, ())}
    sigs = (q21_sig, h3_sig, krea2_sig, moss_sig, zimage_sig)
    for name, (bases, want) in cases.items():
        path = _write_lora(tmp_path / f"{name}.safetensors", bases)
        keys = _keys_of(path)
        hits = tuple(s for s in sigs if s(keys))
        assert hits == want, (name, [s.__module__ for s in hits])


def test_multi_hit_is_ambiguous(tmp_path):
    """多命中 = `lora_family_ambiguous`：注册一发"什么都认"的临时家族，2.1 的 LoRA 就撞两家。

    真族之间靠互斥负标记撞不起来（上一条测试执法），这里验的是出口的执法本身。
    """
    probe = FamilySpec(
        id="zzz_probe_family", display="签名出口探针（临时）", roles=(),
        latent=LatentSpec(latent_channels=1, spatial_down=1, patch=1, align=1),
        sampling=SamplingSpec(shift=1.0, kernels=("euler",), schedulers=("simple",),
                              sigmas=lambda steps, tokens, shift: []),
        capabilities=Capabilities(), quant_formats=(), budget_peak_mib=1,
        detect=lambda keys: False, cfg_from_header=lambda shapes: {},
        load_assets=lambda *a: {}, condition=lambda *a: {}, prepare_latent=lambda *a: None,
        predict=lambda *a: None, decode=lambda *a: None,
        lora_detect=lambda keys: True)
    register(probe)
    try:
        path = _write_lora(tmp_path / "q21.safetensors", Q21_BASES)
        with pytest.raises(EngineError) as exc:
            lora_family(path, cache=False)
        assert exc.value.code == "lora_family_ambiguous"
        assert set(exc.value.details["hits"]) == {"qwen21", "zzz_probe_family"}
    finally:
        FAMILIES.pop("zzz_probe_family", None)
        assert "zzz_probe_family" not in FAMILIES


def test_stale_negative_lora_entry_is_reprobed(tmp_path, monkeypatch):
    """负签名条目不粘读侧：缓存里写着 `unsupported(lora_family_unsupported)` 的发必须重判。

    真机症状（M-Z2 后）：Studio 的 LoRA 列表整条空 —— 家族落地前旧引擎进程把
    `F:\\models\\loras\\zimage\\**` 全记成 `unsupported(...)`，读侧 `if key in fam` 让它永不重判，
    连服务重启都不翻篇（重启只重读缓存）。读侧口径 = 只吃正判定，与清缓存的默认口径一致。
    """
    path = _need(Q21_LORA)
    cache = tmp_path / "engine_model_families.json"
    cache.write_text(json.dumps({str(path): "unsupported(lora_family_unsupported)"}), encoding="utf-8")
    monkeypatch.setattr(registry, "FAMILY_CACHE", cache)
    assert lora_family(path) == "qwen21"
    assert json.loads(cache.read_text(encoding="utf-8"))[str(path)] == "qwen21"


