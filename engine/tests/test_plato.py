"""Plato Keys 的数学/IO 口径守卫（A2）：ridge 解、仿射投影、key 落读、保真度、donor 配置反解、视觉支。

全程 CPU 合成数据（不装编码器、不占显存）—— GPU 真标定（donor+32B 跑语料）是后续步骤
（见 tools/calibrate_plato_key.py 的 GPU 路），这里只钉死可移植的数学与格式。

十一条硬口径：
  1 ridge_solve 无噪线性数据下复原仿射映射（投影逐位回到 target，fidelity ~1）。
  2 apply_plato_key = (h - mu_x) @ weight.T + mu_y（维数不合显式拒）。
  3 save/load 往返：张量逐位同、schema/contrast 落 metadata 认得回。
  4 procrustes schema 的 apply 是后续面 => 显式 NotImplementedError（不静默投错）。
  5 donor_config_from_header 从真 8B donor header 反解出正确配置（件不在盘上则 skip）。
  6 视觉支 tag 路由：tag==0 行走 weight_vision 仿射、其余走文本仿射；key 无 vision 分量
    而 tags 含 0 = 显式拒（视觉行不静默投错，与 tela 的静默行为相反）；tag 数不齐显式拒。
  7 dual key 落读：标准名 weight_vision/mu_x_vision/mu_y_vision（tela/ComfyUI 互通）；
    残缺三元组显式拒；has_vision 认张量在场。
  8 calibrate_holdout 视觉支：独立 ridge + train/holdout 两档读数落 metadata；
    N_vis_train < d_source = 欠定显式拒；视觉支 d_source 与文本支不齐显式拒。
  9 语料 reference_images 字段：相对路径按语料目录解析、不进 prompt 文本；缺件在收数前显式退。
 10 donor_vision_cfg / donor_full_config 从真 8B header 反解（件不在盘上则 skip；纯 header）。
 11 元数据路径可分发记/解：模型根下记根相对（跨机器移植）、不在根下记绝对原样；装载侧
    相对 = 按当前模型根解析、绝对 = 原样，件不在显式拒（不猜不抄）。
"""
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from neolab.parts.h3.plato import (  # noqa: E402
    SCHEMA_PROCRUSTES, SCHEMA_RIDGE, apply_plato_key, cosine_fidelity, has_vision,
    record_meta_path, resolve_meta_path, ridge_solve, save_plato_key, load_plato_key,
)


def test_ridge_solve_recovers_affine_noiseless():
    """无噪线性：Y = (X - mu_x_true) @ W_true + mu_y_true => 投影逐位回 Y、fidelity ~1。"""
    torch.manual_seed(0)
    n, d_source, d_target = 512, 64, 32
    x = torch.randn(n, d_source)
    w_true = torch.randn(d_source, d_target) * 0.1
    mu_x_true = torch.randn(d_source) * 0.5
    mu_y_true = torch.randn(d_target) * 0.5
    y = (x - mu_x_true) @ w_true + mu_y_true

    weight, mu_x, mu_y = ridge_solve(x, y, lam=1e-6)
    key = {"schema": SCHEMA_RIDGE, "weight": weight, "mu_x": mu_x, "mu_y": mu_y}
    proj = apply_plato_key(x, key)
    assert torch.allclose(proj, y, atol=1e-3)
    assert cosine_fidelity(proj, y) > 0.999
    assert weight.shape == (d_target, d_source)
    assert mu_x.shape == (d_source,) and mu_y.shape == (d_target,)


def test_ridge_solve_validates_inputs():
    x = torch.randn(8, 16)
    with pytest.raises(ValueError):
        ridge_solve(x, torch.randn(7, 32))          # 行数不齐
    with pytest.raises(ValueError):
        ridge_solve(torch.randn(1, 16), torch.randn(1, 32))   # N<=1 解不出仿射


def test_apply_plato_key_affine_formula():
    torch.manual_seed(1)
    d_source, d_target, n = 16, 8, 5
    hidden = torch.randn(n, d_source)
    weight = torch.randn(d_target, d_source)
    mu_x = torch.randn(d_source)
    mu_y = torch.randn(d_target)
    key = {"schema": SCHEMA_RIDGE, "weight": weight, "mu_x": mu_x, "mu_y": mu_y}
    proj = apply_plato_key(hidden, key)
    expected = (hidden - mu_x) @ weight.T + mu_y
    assert torch.allclose(proj, expected, atol=1e-5)
    assert proj.shape == (n, d_target)


def test_apply_plato_key_dim_mismatch_rejected():
    key = {"schema": SCHEMA_RIDGE, "weight": torch.randn(8, 16),
           "mu_x": torch.randn(16), "mu_y": torch.randn(8)}
    with pytest.raises(ValueError):
        apply_plato_key(torch.randn(1, 32), key)    # d_source 32 != 16


def test_apply_procrustes_explicitly_rejected():
    key = {"schema": SCHEMA_PROCRUSTES, "weight": torch.randn(8, 16),
           "mu_x": torch.randn(16), "mu_y": torch.randn(8)}
    with pytest.raises(NotImplementedError):
        apply_plato_key(torch.randn(1, 16), key)


def test_save_load_roundtrip(tmp_path):
    weight = torch.randn(8, 16)
    mu_x = torch.randn(16)
    mu_y = torch.randn(8)
    p = tmp_path / "key.safetensors"
    save_plato_key(p, weight, mu_x, mu_y, contrast=0.987654)
    key = load_plato_key(p)
    assert key["schema"] == SCHEMA_RIDGE
    assert torch.allclose(key["weight"], weight)
    assert torch.allclose(key["mu_x"], mu_x)
    assert torch.allclose(key["mu_y"], mu_y)
    assert key["contrast"] == "0.987654"            # metadata 是字符串
    # 落读的 key 能直接投影
    hidden = torch.randn(3, 16)
    proj = apply_plato_key(hidden, key)
    assert proj.shape == (3, 8)


def test_load_rejects_missing_tensor(tmp_path):
    from safetensors.torch import save_file
    p = tmp_path / "bad.safetensors"
    save_file({"weight": torch.randn(8, 16)}, str(p))   # 缺 mu_x / mu_y
    with pytest.raises(ValueError):
        load_plato_key(p)


def test_cosine_fidelity_identity_and_shape():
    a = torch.randn(10, 32)
    assert abs(cosine_fidelity(a, a) - 1.0) < 1e-5
    with pytest.raises(ValueError):
        cosine_fidelity(torch.randn(10, 32), torch.randn(9, 32))


def test_calibrate_and_save_end_to_end(tmp_path):
    """数学路全链：合成 X/Y -> ridge -> 保真度 -> 落 key -> 报告。"""
    import calibrate_plato_key as cpk

    torch.manual_seed(3)
    n, d_source, d_target = 256, 40, 5120 // 16      # 缩维 target（5120/16=320）跑得快
    x = torch.randn(n, d_source)
    w_true = torch.randn(d_source, d_target) * 0.05
    y = x @ w_true + torch.randn(n, d_target) * 1e-3  # 轻噪
    out = tmp_path / "sub" / "key.safetensors"
    report = cpk.calibrate_and_save(x, y, out, lam=1e-4, save_dtype=torch.float32)
    assert report["n_tokens"] == n
    assert report["d_source"] == d_source
    assert report["d_target"] == d_target
    assert report["contrast"] > 0.9
    assert out.exists()
    key = load_plato_key(out)
    assert key["schema"] == SCHEMA_RIDGE
    # 用落读的 key 投影 X，应贴近 Y
    proj = apply_plato_key(x, key)
    assert cosine_fidelity(proj, y) > 0.9


def test_donor_config_from_real_header():
    """从真 8B donor header 反解配置（件不在盘上则 skip；纯 CPU 读 header）。"""
    from neolab.core import registry
    from neolab.parts.h3.te import donor_config_from_header
    from neolab.quant.header import read_header

    donor = os.path.join(str(registry.MODEL_ROOT), "text_encoders",
                         "qwen3vl_8b_int8_convrot.safetensors")
    if not os.path.exists(donor):
        pytest.skip("8B donor 件不在盘上（NEO_MODEL_ROOT）")
    header = read_header(donor)
    shapes = {k: tuple(v["shape"]) for k, v in header.items() if k != "__metadata__"}
    cfg = donor_config_from_header(shapes)
    assert cfg["hidden_size"] == 4096
    assert cfg["vocab_size"] == 151936
    assert cfg["num_hidden_layers"] == 36
    assert cfg["num_attention_heads"] == 32          # q_proj[4096,*] / head_dim 128
    assert cfg["num_key_value_heads"] == 8           # k_proj[1024,*] / 128
    assert cfg["head_dim"] == 128
    assert cfg["intermediate_size"] == 12288


# ---- 口径 6：视觉支 tag 路由 + 显式闸 ----

def _dual_key(d=6):
    return {"schema": SCHEMA_RIDGE,
            "weight": torch.eye(d), "mu_x": torch.zeros(d), "mu_y": torch.zeros(d),
            "weight_vision": 2 * torch.eye(d), "mu_x_vision": torch.zeros(d),
            "mu_y_vision": torch.ones(d)}


def test_apply_tag_routing_vis_rows_use_vision_affine():
    torch.manual_seed(7)
    d, n = 6, 6
    h = torch.randn(n, d)
    tags = [1, 0, 1, 0, 1, 0]
    out = apply_plato_key(h, _dual_key(d), tags)
    for i in range(n):
        expect = h[i] if tags[i] else 2 * h[i] + 1
        assert torch.allclose(out[i], expect, atol=1e-5), f"row {i}"
    # 生产形状 (1, N, d) 同口径
    out3d = apply_plato_key(h.unsqueeze(0), _dual_key(d), tags)
    assert out3d.shape == (1, n, d)
    assert torch.allclose(out3d[0], out, atol=1e-6)


def test_apply_vis_rows_without_vision_component_rejected():
    torch.manual_seed(8)
    h = torch.randn(4, 6)
    text_only = {k: v for k, v in _dual_key(6).items() if not k.endswith("_vision")}
    with pytest.raises(ValueError, match="vision"):
        apply_plato_key(h, text_only, [1, 0, 1, 1])     # 视觉行在、key 无 vision => 显式拒
    # 纯文本 tags（全 1）不触闸
    apply_plato_key(h, text_only, [1, 1, 1, 1])
    # tag 数与行数不齐 => 显式拒
    with pytest.raises(ValueError):
        apply_plato_key(h, _dual_key(6), [1, 0])


def test_apply_tags_none_is_all_text_legacy():
    torch.manual_seed(9)
    h = torch.randn(5, 6)
    out = apply_plato_key(h, _dual_key(6))              # tags=None = v1 口径：全走文本仿射
    assert torch.allclose(out, h, atol=1e-5)


# ---- 口径 7：dual key 落读 ----

def test_save_load_roundtrip_with_vision(tmp_path):
    key = _dual_key(6)
    p = tmp_path / "dual.safetensors"
    save_plato_key(p, key["weight"], key["mu_x"], key["mu_y"], contrast=0.5,
                   vision=(key["weight_vision"], key["mu_x_vision"], key["mu_y_vision"]))
    loaded = load_plato_key(p)
    assert has_vision(loaded)
    for name in ("weight_vision", "mu_x_vision", "mu_y_vision"):
        assert torch.allclose(loaded[name], key[name])
    # 残缺三元组显式拒
    with pytest.raises(ValueError):
        save_plato_key(p, key["weight"], key["mu_x"], key["mu_y"],
                       vision=(key["weight_vision"],))


# ---- 口径 8：calibrate_holdout 视觉支 ----

def _synthetic_dual(n_text=40, n_vis=60, d_source=8, d_target=6):
    torch.manual_seed(11)
    x = torch.randn(n_text, d_source)
    y = x @ (torch.randn(d_source, d_target) * 0.1)
    xv = torch.randn(n_vis, d_source)
    yv = xv @ (torch.randn(d_source, d_target) * 0.1)
    return x, y, xv, yv


def test_calibrate_holdout_dual_modality(tmp_path):
    import calibrate_plato_key as cpk

    x, y, xv, yv = _synthetic_dual()
    counts = [10] * 4
    counts_v = [15] * 4
    p = tmp_path / "dual_key.safetensors"
    report = cpk.calibrate_holdout(x, y, counts, p, lam=1e-4, holdout_every=2,
                                   xv=xv, yv=yv, counts_v=counts_v)
    assert report["contrast_holdout"] > 0.99 and report["vision_contrast_holdout"] > 0.99
    key = load_plato_key(p)
    assert has_vision(key)
    assert "vision_contrast_holdout" in key["metadata"]
    # 落读的 dual key 按 tag 路由能同时投两支
    tags = [1, 0] * 5
    h = torch.randn(10, x.shape[1])
    proj = apply_plato_key(h, key, tags)
    assert proj.shape == (10, y.shape[1])


def test_calibrate_holdout_vision_underdetermined_rejected(tmp_path):
    import calibrate_plato_key as cpk

    x, y, _, _ = _synthetic_dual()
    counts = [10] * 4
    xv = torch.randn(8, 8)                              # holdout_every=2 => train 4 行 < d_source 8
    yv = torch.randn(8, 6)
    with pytest.raises(ValueError, match="欠定"):
        cpk.calibrate_holdout(x, y, counts, tmp_path / "k.safetensors", holdout_every=2,
                              xv=xv, yv=yv, counts_v=[2] * 4)


def test_calibrate_holdout_vision_d_source_mismatch_rejected(tmp_path):
    import calibrate_plato_key as cpk

    x, y, xv, yv = _synthetic_dual()
    with pytest.raises(ValueError, match="d_source"):
        cpk.calibrate_holdout(x, y, [10] * 4, tmp_path / "k.safetensors", holdout_every=2,
                              xv=torch.randn(60, 10), yv=yv, counts_v=[15] * 4)


# ---- 口径 9：语料 reference_images 字段 ----

def test_corpus_reference_images_field(tmp_path):
    import types
    import calibrate_plato_key as cpk

    (tmp_path / "a.png").write_bytes(b"fake")
    corpus = tmp_path / "c.txt"
    corpus.write_text("field1: hello\nreference_images: a.png\n"
                      "===\nfield1: world\n", encoding="utf-8")
    entries = cpk._load_prompts(types.SimpleNamespace(prompts=str(corpus), prompt=None))
    assert len(entries) == 2
    assert entries[0]["images"] == [tmp_path / "a.png"]      # 相对路径按语料目录解析
    assert entries[0]["text"] == "field1: hello"             # 字段行不进 prompt 文本
    assert entries[1]["images"] == [] and entries[1]["text"] == "field1: world"
    # 缺件在收数前显式退
    bad = tmp_path / "bad.txt"
    bad.write_text("t\nreference_images: nope.png\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        cpk._load_prompts(types.SimpleNamespace(prompts=str(bad), prompt=None))


# ---- 口径 10：donor 视觉配置反解（真 8B header）----

def _donor_path():
    from neolab.core import registry
    donor = os.path.join(str(registry.MODEL_ROOT), "text_encoders",
                         "qwen3vl_8b_int8_convrot.safetensors")
    if not os.path.exists(donor):
        pytest.skip("8B donor 件不在盘上（模型根）")
    return donor


def test_donor_vision_cfg_from_real_header():
    from neolab.parts.h3.visual import donor_vision_cfg

    cfg = donor_vision_cfg(_donor_path())
    assert cfg["depth"] == 27 and cfg["hidden_size"] == 1152
    assert cfg["patch_size"] == 16 and cfg["temporal_patch_size"] == 2
    assert cfg["spatial_merge_size"] == 2                 # merger fc1 4608 = 1152 * 2^2
    assert cfg["out_hidden_size"] == 4096                 # == donor 文本 hidden
    assert cfg["num_heads"] == 16
    assert cfg["deepstack_visual_indexes"] == [8, 16, 24]


def test_donor_full_config_from_real_header():
    from neolab.parts.h3.visual import donor_full_config

    cfg = donor_full_config(_donor_path())
    assert cfg.text_config.hidden_size == 4096
    assert cfg.text_config.num_hidden_layers == 36
    assert cfg.vision_config.out_hidden_size == 4096
    assert cfg.image_token_id == 151655 and cfg.video_token_id == 151656


def test_check_vision_geometry_mismatch_rejected():
    from neolab.parts.h3.visual import check_vision_geometry

    ok = {"patch_size": 16, "temporal_patch_size": 2, "in_channels": 3, "spatial_merge_size": 2}
    check_vision_geometry(ok, dict(ok))                   # 全同不响
    bad = dict(ok, spatial_merge_size=4)
    with pytest.raises(ValueError, match="视觉几何不合"):
        check_vision_geometry(ok, bad)


# ---- 口径 11：元数据路径可分发记/解 ----

def test_record_meta_path_under_root_relative(tmp_path):
    root = tmp_path / "root"
    f = root / "text_encoders" / "d.safetensors"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x")
    assert record_meta_path(f, root) == "text_encoders/d.safetensors"
    assert record_meta_path("text_encoders/d.safetensors", root) == "text_encoders/d.safetensors"
    outside = tmp_path / "elsewhere" / "d.safetensors"
    assert record_meta_path(outside, root) == str(outside)


def test_resolve_meta_path_relative_against_root(tmp_path):
    root = tmp_path / "root"
    f = root / "text_encoders" / "d.safetensors"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x")
    assert resolve_meta_path("text_encoders/d.safetensors", root) == f
    assert resolve_meta_path(str(f), root) == f
    assert resolve_meta_path("nope/d.safetensors", root) is None
    assert resolve_meta_path("", root) is None
    assert resolve_meta_path(None, root) is None


def test_meta_path_record_resolve_roundtrip(tmp_path):
    root = tmp_path / "root"
    f = root / "text_encoders" / "d.safetensors"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x")
    assert resolve_meta_path(record_meta_path(f, root), root) == f