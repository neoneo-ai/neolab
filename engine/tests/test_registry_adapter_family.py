"""蒸馏 adapter 家族识别单测：`registry.adapter_family` 的三条出口 + `list_models` 的
adapter 改标列 + `adapter_variant` 形态档 + manifest 的 `steps_by_scheduler` 透出。

口径：adapter 文件与 LoRA 文件同目录（loras/），判族的唯一事实来源是 header 键 ——
LoRA 签名（ComfyUI / kohya 键形）零命中后再跑 `adapter_detect`（pi-H3 原生名键形），
命中即把清单行 role 改标成 `adapter`。真机文件不在本机就 skip，不炸 CI。
"""
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import registry
from neolab.core.registry import adapter_family, adapter_variant_of, list_models, lora_family
from neolab.errors import EngineError
from neolab.families.base import (
    FAMILIES,
    Capabilities,
    FamilySpec,
    LatentSpec,
    SamplingSpec,
    register,
)
from neolab.parts.h3.adapter import adapter_signature, adapter_variant

LORA_ROOT = registry.MODEL_ROOT / "loras"          # 模型根派生（不钉死机器盘符位）
PI_H3_2STEP = LORA_ROOT / "pi_h3" / "pi_h3_1_5_2step_adapter.safetensors"
PI_H3_4STEP = LORA_ROOT / "pi_h3" / "pi_h3_1_5_4step_adapter.safetensors"
PI_H3_2STEP_DWD = LORA_ROOT / "pi_h3" / "pi_h3_1_5_2step_dwd_adapter.safetensors"
PI_H3_4STEP_DWD = LORA_ROOT / "pi_h3" / "pi_h3_1_5_4step_dwd_adapter.safetensors"
H3_COMFY_LORA = LORA_ROOT / "MMH3" / "VBVR_H3_attn_only.safetensors"
SDXL_LORA = LORA_ROOT / "SDXL" / "sdxl_lightning_4step_lora.safetensors"


def _need(path):
    if not path.is_file():
        pytest.skip(f"文件不在本机：{path}")
    return path


def _write(path, keys):
    """合成 header-only 文件：签名只吃键名，张量给零。"""
    tensors = {k: torch.zeros(1) for k in keys}
    save_file(tensors, str(path))
    return path


def _phase1_keys(num_blocks=2):
    """pi-H3 原生名 phase1 形态：三模块 lora_A/B + rank-8 adaln 覆盖（块路径键）。"""
    keys = set()
    for n in range(num_blocks):
        keys.add(f"transformer_blocks.{n}.adaln_proj.linear.weight")
        for mod in ("attn.to_out.0", "ff.net.0.proj", "ff.net.2"):
            keys.add(f"transformer_blocks.{n}.{mod}.lora_A.weight")
            keys.add(f"transformer_blocks.{n}.{mod}.lora_B.weight")
    return keys


def _dwd_keys(num_blocks=2):
    """phase1 形态 + DWD 标记（dwd_norm_out 新建模块键）。"""
    return _phase1_keys(num_blocks) | {"dwd_norm_out.linear.weight", "dwd_norm_out.linear.bias"}


@pytest.mark.parametrize("path,want", [
    (PI_H3_2STEP, "minimax_h3"), (PI_H3_4STEP, "minimax_h3"),
    (PI_H3_2STEP_DWD, "minimax_h3"), (PI_H3_4STEP_DWD, "minimax_h3"),
])
def test_real_pi_h3_adapters_resolve_to_family(path, want):
    """真机 pi-H3 四发 adapter（phase1 / dwd × 2 / 4 步）键签名各自命中唯一家族。"""
    assert adapter_family(_need(path), cache=False) == want


@pytest.mark.parametrize("path,want", [
    (PI_H3_2STEP, "phase1"), (PI_H3_4STEP, "phase1"),
    (PI_H3_2STEP_DWD, "dwd"), (PI_H3_4STEP_DWD, "dwd"),
])
def test_real_pi_h3_adapter_variants(path, want):
    """形态档由 header 键判（文件名里的 `2step` / `dwd` 是 hint 不是事实）。"""
    assert adapter_variant_of(_need(path), cache=False) == want


def test_comfyui_lora_is_not_an_adapter():
    """ComfyUI 键形的 H3 LoRA：`adapter_detect` 显式不认（负标记互斥），别抢 LoRA 的活。"""
    path = _need(H3_COMFY_LORA)
    assert adapter_signature is not None
    with pytest.raises(EngineError) as exc:
        adapter_family(path, cache=False)
    assert exc.value.code == "adapter_family_unsupported"
    # 同一发在 LoRA 维度照旧认得出（两条签名腿互斥不互相吞）
    assert lora_family(path, cache=False) == "minimax_h3"


def test_sdxl_lora_is_unsupported_on_both_legs():
    """SDXL kohya LoRA：LoRA 与 adapter 两条签名都不认 —— 显式 unsupported，不猜。"""
    path = _need(SDXL_LORA)
    with pytest.raises(EngineError) as exc:
        adapter_family(path, cache=False)
    assert exc.value.code == "adapter_family_unsupported"


def test_synthetic_adapter_keys_hit_and_are_mutually_exclusive(tmp_path):
    """合成原生名键：adapter 签名认得出，LoRA 签名零命中（改标判据 = 两条腿互斥）。"""
    p1 = _write(tmp_path / "phase1.safetensors", _phase1_keys())
    assert adapter_family(p1, cache=False) == "minimax_h3"
    assert adapter_variant_of(p1, cache=False) == "phase1"
    with pytest.raises(EngineError) as exc:
        lora_family(p1, cache=False)
    assert exc.value.code == "lora_family_unsupported"
    dwd = _write(tmp_path / "dwd.safetensors", _dwd_keys())
    assert adapter_variant_of(dwd, cache=False) == "dwd"
    # 家族钩子与 parts 实现同一口径
    assert adapter_variant(list(_dwd_keys())) == "dwd"


def test_adapter_family_ambiguous_exit(tmp_path):
    """多命中 = `adapter_family_ambiguous`：注册一发"什么都认"的临时家族就撞两家。"""
    probe = FamilySpec(
        id="zzz_adapter_probe", display="adapter 签名出口探针（临时）", roles=(),
        latent=LatentSpec(latent_channels=1, spatial_down=1, patch=1, align=1),
        sampling=SamplingSpec(shift=1.0, kernels=("euler",), schedulers=("simple",),
                              sigmas=lambda steps, tokens, shift: []),
        capabilities=Capabilities(), quant_formats=(), budget_peak_mib=1,
        detect=lambda keys: False, cfg_from_header=lambda shapes: {},
        load_assets=lambda *a: {}, condition=lambda *a: {}, prepare_latent=lambda *a: None,
        predict=lambda *a: None, decode=lambda *a: None,
        adapter_detect=lambda keys: True)
    register(probe)
    try:
        path = _write(tmp_path / "phase1.safetensors", _phase1_keys())
        with pytest.raises(EngineError) as exc:
            adapter_family(path, cache=False)
        assert exc.value.code == "adapter_family_ambiguous"
        assert set(exc.value.details["hits"]) == {"minimax_h3", "zzz_adapter_probe"}
    finally:
        FAMILIES.pop("zzz_adapter_probe", None)


def test_adapter_family_cache_roundtrip(tmp_path, monkeypatch):
    """缓存命中：第二次调用读 `adapter:` 命名空间键，不再读 header。"""
    path = _need(PI_H3_4STEP)
    cache = tmp_path / "engine_model_families.json"
    monkeypatch.setattr(registry, "FAMILY_CACHE", cache)
    assert adapter_family(path) == "minimax_h3"
    stored = json.loads(cache.read_text(encoding="utf-8"))
    assert stored[f"adapter:{path}"] == "minimax_h3"

    def boom(_):
        raise OSError("header 不该被再读一次")

    monkeypatch.setattr(registry, "lora_keys", boom)
    assert adapter_family(path) == "minimax_h3"


def _scan_with(tmp_path, monkeypatch, paths):
    entries = [{"path": str(p), "family": "lora", "format_hint": "plain", "size_gb": 0.1}
               for p in paths]
    monkeypatch.setattr(registry, "scan", lambda root=None, **kw: entries)
    monkeypatch.setattr(registry, "FAMILY_CACHE", tmp_path / "cache.json")
    return {e["path"]: e for e in list_models()}


def test_list_models_retags_adapters(tmp_path, monkeypatch):
    """loras/ 目录里的 adapter：LoRA 签名零命中 -> adapter 签名命中 -> role 改标 `adapter`。

    前端的 adapter 格（manifest roles 里的 `adapter`）靠这一枚改标列候选；不改标它们
    永远落「认不出的 LoRA」，家族 adapter 格空着。
    """
    p1 = _write(tmp_path / "phase1.safetensors", _phase1_keys())
    dwd = _write(tmp_path / "dwd.safetensors", _dwd_keys())
    by_path = _scan_with(tmp_path, monkeypatch, [p1, dwd])
    assert by_path[str(p1)]["role"] == "adapter"
    assert by_path[str(p1)]["engine_family"] == "minimax_h3"
    assert by_path[str(p1)]["adapter_variant"] == "phase1"
    assert by_path[str(dwd)]["role"] == "adapter"
    assert by_path[str(dwd)]["adapter_variant"] == "dwd"


def test_list_models_keeps_real_loras_on_lora_role(tmp_path, monkeypatch):
    """ComfyUI 键形的 LoRA 照旧落 `lora` 角色（两条签名腿互斥，adapter 改标不吞 LoRA）。"""
    lora = _need(H3_COMFY_LORA)
    by_path = _scan_with(tmp_path, monkeypatch, [lora])
    assert by_path[str(lora)]["role"] == "lora"
    assert by_path[str(lora)]["engine_family"] == "minimax_h3"
    assert by_path[str(lora)]["adapter_variant"] == ""


def test_list_models_unsupported_lora_stays_lora(tmp_path, monkeypatch):
    """两条签名都不认的发：role 留在 `lora`、负判定照旧落 `unsupported(...)`（可重判）。"""
    lora = _need(SDXL_LORA)
    by_path = _scan_with(tmp_path, monkeypatch, [lora])
    assert by_path[str(lora)]["role"] == "lora"
    assert by_path[str(lora)]["engine_family"] == "unsupported(lora_family_unsupported)"
    assert by_path[str(lora)]["adapter_variant"] == ""


def test_list_models_cached_adapter_retag_without_header_reread(tmp_path, monkeypatch):
    """改标判定跨进程复用：`adapter:` 正判定在缓存里时不再读 header（与 LoRA 同纪律）。"""
    p1 = _write(tmp_path / "phase1.safetensors", _phase1_keys())
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({f"adapter:{p1}": "minimax_h3"}), encoding="utf-8")
    monkeypatch.setattr(registry, "scan",
                        lambda root=None, **kw: [{"path": str(p1), "family": "lora",
                                                  "format_hint": "plain", "size_gb": 0.1}])
    monkeypatch.setattr(registry, "FAMILY_CACHE", cache)

    def boom(*a, **kw):
        raise OSError("正判定在缓存里，header 不该被再读")

    monkeypatch.setattr(registry, "lora_keys", boom)
    by_path = {e["path"]: e for e in list_models()}
    assert by_path[str(p1)]["role"] == "adapter"
    assert by_path[str(p1)]["engine_family"] == "minimax_h3"


def test_manifest_exposes_steps_by_scheduler():
    """manifest 透出配对档：pi_flow（蒸馏 adapter）与 beta（stage-dmd 补丁）的步数
    白名单都住家族声明（前端预收面）。

    执法权威在 `validate_request`（装载前显式拒）；`steps_by_scheduler` 只是同一规则的
    manifest 投影 —— 两处必须同源（都从家族常量来），不许各写一份。
    """
    from neolab.families.minimaxh3 import PI_FLOW_STEPS, VDN_STEPS
    d = FAMILIES["minimax_h3"].to_dict()
    assert d["sampling"]["steps_by_scheduler"] == {"pi_flow": list(PI_FLOW_STEPS),
                                                   "beta": list(VDN_STEPS)}
    # 没声明的家族 = 空 dict（没有预收面，不是缺字段）
    assert FAMILIES["qwen21"].to_dict()["sampling"]["steps_by_scheduler"] == {}
    # adapter 角色与能力位照旧在 manifest 里（改标列候选的消费端）
    assert any(r["role"] == "adapter" for r in d["roles"])
    assert d["capabilities"]["distill_adapter"] is True
    # stage-dmd 补丁的角色与能力位同理（vdn_stage 目录角色 + vdn 能力位）
    assert any(r["role"] == "vdn_stage" for r in d["roles"])
    assert d["capabilities"]["vdn"] is True