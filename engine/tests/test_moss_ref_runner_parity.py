"""MOSS 前向的参照运行器 parity（M10 第二刀·第三层）：把上游 `MOSSImage` 类**真跑起来**逐位比。

与 `tests/test_moss_dit_forward.py` 的"独立转写"互补：
  · 转写 = 我自己照参照抄一遍公式（能抓公式错，抓不到"接线/键序"错）；
  · 本文件 = 上游类的 `forward` / `Block.forward` / `rope` / `TextEmbedder` 原样执行
    （垫片见 `scripts/spike/moss_ref_runner.py`：只补 ComfyUI 管道件，数学件逐行重写并对账）。

上游源件是**本机只读拷贝且不入库**（`reports/spike/upstream/ldm_moss_image_model.py`），
缺件时整组 skip。判据是**逐位**（`torch.equal`）：两侧同一 fp32 CPU、同一运算顺序。
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "spike"))

try:
    import moss_ref_runner as ref  # noqa: E402
except ModuleNotFoundError:
    # spike 目录不入库（.gitignore `engine/scripts/spike/`）—— 参照运行器不在本机 = 判不了。
    pytest.skip("scripts/spike 参照运行器不在本机", allow_module_level=True)

from neolab.parts.moss import dit  # noqa: E402

ARCH = {"dim": 64, "ffn_dim": 128, "heads": 4, "head_dim": 16, "layers": 2,
        "fused_qkv": True, "qkv_width": 192, "up_gate_width": 256,
        "text_dim": 32, "text_blocks": 2, "time_in": 256, "latent_in": 128,
        "unpatch_out": 128, "latent_channels": 32, "patch": 2,
        "mod_tokens": 6, "head_mod_tokens": 2, "eps": 1e-6}


@pytest.fixture(scope="module")
def upstream():
    if not ref.UPSTREAM.is_file():
        pytest.skip(f"上游源件不在本机：{ref.UPSTREAM}")
    return ref.load_upstream()


def _pair(upstream, fused=True, seed=0):
    arch = dict(ARCH, fused_qkv=fused)
    torch.manual_seed(seed)
    ours = dit.MossDiT(arch, dtype=torch.float32).eval()
    theirs = ref.build_reference(upstream, arch, dtype=torch.float32)
    theirs.load_state_dict(ours.state_dict(), strict=True)
    return arch, ours, theirs


def test_math_primitives_are_bitwise_comfy_ports(upstream):
    """三个数学件：引擎实现 vs ComfyUI 口径（`timestep_embedding` / `rope` / `situ` 切半）。"""
    t = torch.tensor([0.0, 1.0, 250.0, 999.0, 1000.0])
    assert torch.equal(dit.timestep_embedding(t, 256), ref.comfy_timestep_embedding(t * 1000.0, 256))

    pos = torch.tensor([0.0, 1.0, -1.5, 3.25, 7.0], dtype=torch.float32)
    assert torch.equal(dit.rope_axis(pos, 16, 10000.0), ref.comfy_rope(pos, 16, 10000.0))

    x = torch.randn(2, 3, 8)
    assert torch.equal(dit.situ(x[..., :4], x[..., 4:]), ref.situ_eager(x))


def test_rope_table_matches_upstream_rope(upstream):
    """四轴坐标 + pe：`rope_ids`/`rope_pe` vs 上游 `MOSSImage.rope`（含文本段与居中坐标）。"""
    _arch, ours, theirs = _pair(upstream)
    for (h, w, text_len) in ((4, 4, 7), (3, 5, 5), (1, 1, 3)):
        mine = dit.rope_pe(dit.rope_ids(h, w, text_len, device="cpu"), ours.rope_axes_dim)
        theirs_pe = theirs.rope(h, w, text_len, torch.device("cpu"))
        assert mine.shape == theirs_pe.shape
        assert torch.equal(mine, theirs_pe), (h, w, text_len)


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("seed", [0, 1])
def test_forward_is_bitwise_upstream_model(upstream, fused, seed):
    """整条 T2I 主路：同一份 state_dict，引擎 vs 上游类，输出逐位同（非方形 latent + 7 token）。"""
    arch, ours, theirs = _pair(upstream, fused=fused, seed=seed)
    x = torch.randn(1, arch["latent_in"], 4, 6)
    ctx = torch.randn(1, 7, arch["text_dim"])
    sigma = torch.tensor([0.37])
    with torch.no_grad():
        mine = ours(x, sigma, ctx)                 # 引擎：sigma 本体，内部乘 time_factor=1000
        ref_out = theirs(x, sigma * 1000.0, ctx)   # 上游调用方口径：t = sigma * 1000
    assert mine.shape == ref_out.shape == (1, arch["latent_in"], 4, 6)
    assert torch.equal(mine, ref_out)


def test_forward_time_embedding_path_matches_upstream(upstream):
    """时间路单独钉：`time_embedding(sinusoid(t*1000))` 与上游 `time_embedding(sinusoid(t))` 逐位同。"""
    arch, ours, theirs = _pair(upstream)
    for sigma in (0.0, 0.25, 1.0):
        t = torch.tensor([sigma])
        mine = ours.time_embedding(dit.timestep_embedding(t, arch["time_in"]))
        theirs_vec = theirs.time_embedding(ref.comfy_timestep_embedding(t * 1000.0, arch["time_in"]))
        assert torch.equal(mine, theirs_vec)
