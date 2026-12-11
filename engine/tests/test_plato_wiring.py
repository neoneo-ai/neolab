"""Plato Keys 生产接线契约守卫：请求面 -> 能力闸 -> 会话缓存键 -> 家族 donor 分支 -> CLI。

全 CPU（零编码器装载、零显存）—— 数值路径（donor 编码 + tag 路由投影）的保真度账已由
GPU 标定落账（docs/plato_keys.md §5），这里只钉契约面与缓存隔离。

六条硬口径：
  1 请求面：VideoRequest.plato_key 往返；未声明 capabilities.plato_keys 的家族收到
    plato_key = 显式拒 plato_unsupported（不静默忽略）；H3 声明 True 且 manifest 透出。
  2 会话资产缓存键：plato_key 不同键必不同（否则 plato 请求复用目标塔资产 = 静默走错路）；
    空串与缺席同键（生产路缓存不变）。
  3 key 路径解析：绝对路径 > 模型根相对 > 裸名落模型根 plato_keys/；找不到 = 显式拒。
  4 embeds 缓存身份：donor 分支与目标分支、不同 key、原地重标（大小变）任一不同 -> 路径不同。
  5 投影路由：dual key 按 tag 路由（tag==0 走 vision 仿射）；纯文本 key 遇视觉块 =
    EngineError；无 plato = 原样直通（数值逐位同既往）。
  6 CLI：--plato-key 落 payload 字段并过 VideoRequest 契约（图像子命令结构上无此旗）。
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import registry
from neolab.core.cli import build_payload, request_from_payload
from neolab.core.schema import VideoRequest, validate_video
from neolab.core.session import EngineSession
from neolab.errors import EngineError
from neolab.families import KREA2, MINIMAXH3
from neolab.families.base import (Capabilities, FamilySpec, LatentSpec, RoleSpec,
                                  SamplingSpec)
from neolab.families.minimaxh3 import (_apply_plato, _embeds_cache_path,
                                       _resolve_plato_key, _te_fingerprint)


def _stub_video_family(cid, **caps):
    """最小视频家族桩（validate_video 全链过得了的最小声明）。

    不 register()：spec 对象直接喂 validate_video 就够，注册会漏进全局 FAMILIES
    污染 manifest/health 的家族集合断言。
    """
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


# ---- 口径 1：请求面能力闸 ----

def test_plato_key_gate_follows_family_declaration():
    # H3 声明 plato_keys=True：带 key 的请求全链过校验
    v = validate_video(VideoRequest(prompt="x", family="minimax_h3",
                                    plato_key="plato_keys/h3_qwen3vl_8b_dual.safetensors"),
                       MINIMAXH3)
    assert v["req"].plato_key.endswith("dual.safetensors")
    # 未声明的家族：显式拒（不静默忽略、不静默走目标塔）
    fam = _stub_video_family("stubvid_noplat")
    with pytest.raises(EngineError) as exc:
        validate_video(VideoRequest(prompt="x", family="stubvid_noplat",
                                    plato_key="k.safetensors", audio=False), fam)
    assert exc.value.code == "plato_unsupported"
    # 声明了的桩家族：过
    fam2 = _stub_video_family("stubvid_plat", plato_keys=True)
    validate_video(VideoRequest(prompt="x", family="stubvid_plat",
                                plato_key="k.safetensors", audio=False), fam2)
    # 空 key 不触闸（默认生产路）
    validate_video(VideoRequest(prompt="x", family="stubvid_noplat", audio=False), fam)


def test_manifest_exposes_plato_capability():
    assert MINIMAXH3.to_dict()["capabilities"]["plato_keys"] is True
    assert KREA2.to_dict()["capabilities"]["plato_keys"] is False


def test_video_request_plato_key_round_trip():
    r = VideoRequest.from_dict({"prompt": "x", "plato_key": "E:/plato/dual.safetensors"})
    assert r.plato_key == "E:/plato/dual.safetensors"
    assert r.to_dict()["plato_key"] == "E:/plato/dual.safetensors"
    assert VideoRequest(prompt="x").plato_key == ""


# ---- 口径 2：会话资产缓存键 ----

def test_session_cache_key_separates_plato():
    s = EngineSession(device="cpu", dtype=torch.float32, cache=False)
    paths = {"te": "F:/models/te.safetensors", "dit": "F:/models/dit.safetensors"}
    base = s.cache_key(MINIMAXH3, paths, {"quant": "int8"})
    with_key = s.cache_key(MINIMAXH3, paths, {"quant": "int8", "plato_key": "k.safetensors"})
    empty = s.cache_key(MINIMAXH3, paths, {"quant": "int8", "plato_key": ""})
    assert base != with_key      # plato 请求不得复用目标塔已装资产
    assert base == empty         # 空串 = 缺席：生产路缓存键不变


# ---- 口径 3：key 路径解析 ----

def test_resolve_plato_key_candidates(monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "MODEL_ROOT", tmp_path)
    (tmp_path / "plato_keys").mkdir()
    bare = tmp_path / "plato_keys" / "dual_xyz.safetensors"
    bare.write_bytes(b"k")
    assert _resolve_plato_key("dual_xyz.safetensors") == bare     # 裸名落 plato_keys/
    assert _resolve_plato_key(str(bare)) == bare                  # 绝对路径
    rel = tmp_path / "rel_xyz.safetensors"
    rel.write_bytes(b"k")
    assert _resolve_plato_key("rel_xyz.safetensors") == rel       # 模型根相对
    with pytest.raises(EngineError) as exc:
        _resolve_plato_key("definitely_missing_xyz.safetensors")
    assert exc.value.code == "plato_key_missing"


# ---- 口径 4：embeds 缓存身份 ----

def test_embeds_cache_identity_separates_plato(tmp_path):
    target = {"te_path": "x/qwen3vl_32b.safetensors", "te_dtype": "torch.bfloat16",
              "te_quant": "int8", "te_layer": 50}
    donor = {"te_path": "x/qwen3vl_8b.safetensors", "te_dtype": "torch.bfloat16",
             "te_quant": "donor", "te_layer": 36}
    assert _te_fingerprint(target) != _te_fingerprint(donor)
    k1 = tmp_path / "k1_xyz.safetensors"
    k1.write_bytes(b"aaaa")
    k2 = tmp_path / "k2_xyz.safetensors"
    k2.write_bytes(b"bbbb")
    d1 = dict(donor, plato={"schema": "ridge"}, plato_path=str(k1))
    d2 = dict(donor, plato={"schema": "ridge"}, plato_path=str(k2))
    assert _te_fingerprint(d1) != _te_fingerprint(d2)     # 不同 key 隔离
    assert _te_fingerprint(d1) != _te_fingerprint(donor)  # donor 分支 vs 目标分支隔离
    p1 = _embeds_cache_path(d1, "prompt", (), 256, 480)
    p2 = _embeds_cache_path(donor, "prompt", (), 256, 480)
    assert p1 != p2
    k1.write_bytes(b"aaaaaaaaaa")                          # 原地重标（大小变）
    p3 = _embeds_cache_path(d1, "prompt", (), 256, 480)
    assert p3 != p1                                        # 旧缓存自动作废


# ---- 口径 5：投影路由 ----

def test_apply_plato_routes_tags_and_gates():
    torch.manual_seed(3)
    d = 6
    hidden = torch.randn(2, 5, d)
    tags = [1, 0, 1, 0, 1]
    dual = {"schema": "ridge",
            "weight": torch.eye(d), "mu_x": torch.zeros(d), "mu_y": torch.zeros(d),
            "weight_vision": 2 * torch.eye(d), "mu_x_vision": torch.zeros(d),
            "mu_y_vision": torch.ones(d)}
    out = _apply_plato({"plato": dual}, hidden, tags)
    assert out.shape == (2, 5, d)
    for i, t in enumerate(tags):
        expect = hidden[:, i] if t else 2 * hidden[:, i] + 1
        assert torch.allclose(out[:, i], expect, atol=1e-5)
    assert _apply_plato({}, hidden, tags) is hidden        # 无 plato = 直通（目标塔路）
    text_only = {k: v for k, v in dual.items() if not k.endswith("_vision")}
    with pytest.raises(EngineError) as exc:
        _apply_plato({"plato": text_only}, hidden, tags)   # 纯文本 key 遇视觉块
    assert exc.value.code == "plato_key_invalid"


# ---- 口径 6：CLI ----

def test_cli_plato_key_lands_in_payload():
    payload = build_payload(SimpleNamespace(prompt="p", plato_key="E:/plato/dual.safetensors"))
    assert payload["plato_key"] == "E:/plato/dual.safetensors"
    assert set(payload) <= set(VideoRequest.__dataclass_fields__)
    req = request_from_payload(payload, "video")
    assert req.plato_key == "E:/plato/dual.safetensors"